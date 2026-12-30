"""The proof run (proofs run --parallel N, N=1 by default)

N workers share one DAG, one version-3 checkpoint, and one possible-lemma
buffer, and N is every model call the run makes at once: there is no
planner or generator thread. Each worker, between lemmas, takes the most
urgent task there is (ParallelState.next_task):

  plan      review the run's strategy on startup without one, after
            run.replan_every results from it, when an important lemma
            becomes unavailable, on a new direct obstruction, or when
            the operator asks
  generate  restock the buffer with up to k fresh candidate lemmas
            (batch_size) — when the stock falls to one batch, or when
            workers have nothing to claim. A single worker therefore keeps
            one lemma in reserve: a failed generate call, held back for
            STEERING_RETRY_DELAY, does not stop it proving
  prove     claim the oldest lemma in the buffer, run the shared proof
            engine (run_proof_loop) on it, record the outcome

When --mode manual, loop 0 is the operator's loop: each fresh start goes
to the menu with the buffer as its candidate list, and the hotkey toggles
it between the menu and automation. It takes plan and generate
tasks like any other worker. Every write to the shared state goes through
ParallelState, and every write to the DAG goes through commit_lemma_to_dag
under the DAG lock, each lemma under the id its candidate was given, so a
reader can never see a half-state.
"""

from __future__ import annotations

import copy
import json
import math
import re
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Set, Tuple

from .. import llm
from .. import tools as tools_mod
from ..core import merkle, resolution, streams
from ..core.audits import CitationCommitError
from ..core.refresh import publish as publication
from ..planning.decisions import PlanningDecision, require_responses, revalidate, validate_write
from ..planning.graph import PlanGraph
from ..planning.obstructions import Assessment
from ..planning.records import Annotation, Plan
from ..planning.state import PlanningState, Review
from ..planning.storage import DIR_NAME as PLANS_DIR, PlanStore
from ..workspace import settings as settings_mod
from ..core.checkpoint import (
    CitationCheckpointError, RunError, _atomic_write_checkpoint_file, clean_rejected, discard_checkpoint,
    drop_rejection, load_checkpoint, note_rejection, report_checkpoint_stop,
)
from ..core.dag import (
    _committed_in_run, _committed_uncertified, _settled, _uncertified_message,
    describe_suspension,
    commit_lemma_to_dag, load_file, new_lemma_id, writer,
)
from ..core.interrupts import _commit_section, wait_for_workers
from ..validity.steps import VERIFIER_AGENTS
from .manual import Choice, _operator_citation_check, _verify_operator_proof, choose
from .json_repair import complete_items, parse_json_or_none
from .mode import check_mode_toggle
from . import strategies
from .prompts import (
    REVISER_ACTIONS, _build_comments_block, _build_axiom_blocks, _fit_prompt,
    agent_tools, candidate, planning_view, rejected_block, replan_note,
    reviser_system,
)
from ..core.cancel import Cancel
from .citation_checks import recover_checks
from .proof import run_proof_loop
from .reasoning import (
    Cancelled, _fail_context_length, _fail_terminal, _served_model, extract, reason,
)
from .schemas import LEMMA_GENERATOR_SCHEMA, PLANNER_SCHEMA

LOOP_RESTART_DELAY = 10

# How long a plan or generate task waits before it is tried again after a
# round that came back with nothing usable.
STEERING_RETRY_DELAY = 10
MAX_PLANNER_REJECTIONS = 3


@dataclass(frozen=True)
class _PlanRetry:
    """Scheduler state, not an operator message or a published decision."""
    failures: int = 0
    feedback: str = ''
    paused_at: int | None = None  # proof snapshot, not buffer or reject-list activity


def batch_size(ctx_budget: int, loops: int) -> int:
    """k, the most candidate lemmas one generator call is asked for: 4 at a
    64K window, two more for each doubling and two fewer for each halving
    (2 at 32K, 6 at 128K), at least 1 and at most the loops. Each candidate
    in a call shares its thinking and its searches with the others, so a
    larger window affords a few more, and a few good candidates beat many
    thin ones."""
    k = round(4 + 2 * math.log2(max(ctx_budget, 1) / 65536))
    return max(1, min(k, loops))



class LemmaBuffer:
    """The shared possible-lemma list: exactly N+2k fixed slots (k is
    batch_size) — room for the N claimed lemmas and two batches, one being
    used up while the next is written.

    The generate tasks fill the empty slots; the proof loops claim them. A
    generate task reserves the slots its batch will take before it calls
    the model (reserve), so generators running at once never ask for more
    than the slots can take. The unattended claim treats the buffer as a
    queue: the oldest unclaimed lemma goes first, by arrival order rather
    than slot position (a freed slot is refilled by whatever arrives next).
    Claiming is atomic, so two loops never work on one id.
    """

    def __init__(self, size: int, marked_cap: int = 0) -> None:
        # Each slot is {"lemma": candidate, "claimed_by": loop id or None,
        # "seq": arrival number}, or None while the slot is empty. seq is
        # what makes the buffer a queue; a released claim keeps its place.
        self.slots: List[Optional[Dict[str, Any]]] = [None] * size
        self._next_seq = 0
        # Reentrant: ParallelState schedules under this same condition and
        # calls the _locked helpers from inside it.
        self.cond = threading.Condition()
        # The empty slots each running generate task has reserved, by the
        # worker running it.
        self.reservations: Dict[str, int] = {}
        # A lemma marked "computation" (a run with --tools) is
        # claimed only by a loop that may run code, and at most marked_cap
        # of them — one per coding loop — sit in the slots at once. One
        # beyond that is discarded, as any candidate without a slot is.
        self.marked_cap = marked_cap
        # Called after every change to the slots, with
        # self.cond released: requesting a checkpoint can take it again
        # under the checkpoint lock (checkpoint_entries).
        self.on_change: Callable[[], None] = lambda: None

    def __len__(self) -> int:
        with self.cond:
            return len(self.slots)

    def snapshot(self) -> List[Dict[str, Any]]:
        """The current contents in slot order — what the menu renders and
        the generator's prompt carries."""
        with self.cond:
            return [
                {"lemma": e["lemma"], "claimed_by": e["claimed_by"]}
                for e in self.slots
                if e is not None
            ]

    def _room_locked(self) -> int:
        """How many new candidates the slots can take: the empty slots no
        generate task has reserved. Call with self.cond held."""
        empty = sum(1 for e in self.slots if e is None)
        return max(0, empty - sum(self.reservations.values()))

    def _stock_locked(self, code: bool) -> int:
        """The lemmas waiting for a loop that may (code) or may not run
        code, and those on their way: the unclaimed slots it could claim,
        and the reserved slots, whatever their batches turn out to hold. A
        loop without code does not count the marked lemmas it can never
        take. Call with self.cond held."""
        return (len(self._claimable_locked(code))
                + sum(self.reservations.values()))

    def _reserve_locked(self, owner: str, n: int) -> int:
        """Reserve up to n empty slots for owner's generate task; returns
        how many. Call with self.cond held."""
        n = min(n, self._room_locked())
        if n > 0:
            self.reservations[owner] = self.reservations.get(owner, 0) + n
        return n

    def release(self, owner: str) -> None:
        """Drop owner's reservation, if it still has one: its generate task
        ended without filling (a failed call, a crash)."""
        with self.cond:
            if self.reservations.pop(owner, 0):
                self.cond.notify_all()

    def _marked_locked(self) -> int:
        return sum(1 for e in self.slots
                   if e is not None and e["lemma"].get("computation"))

    def _place_locked(self, cand: Dict[str, Any]) -> bool:
        for i, e in enumerate(self.slots):
            if e is None:
                self.slots[i] = {
                    "lemma": cand, "claimed_by": None, "seq": self._next_seq,
                }
                self._next_seq += 1
                return True
        return False

    def _statements_locked(self) -> Set[str]:
        """The normalized statements of every lemma in the slots. Call
        with self.cond held."""
        return {
            merkle.normalize(e["lemma"]["statement"])
            for e in self.slots if e is not None
        }

    def fill(
        self, candidates: List[Dict[str, Any]],
        taken: Collection[str] = (),
        owner: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Tuple[int, int]:
        """Put fresh candidates into the empty slots, first come first
        served, in place of owner's reservation (released here, so the
        slots it held are the ones the candidates take), stopping once
        limit have landed: the slots owner reserved, so a long batch never
        takes slots another generator holds. The limit counts candidates
        placed, not offered, so a duplicate early in the batch never
        crowds out a new one after it. A candidate whose
        statement (up to merkle.normalize's whitespace) is already in the
        buffer, or in taken, the normalized statements the loops hold in
        flight, is dropped: every candidate has a new id, so only the
        statement can tell that two loops would be proving the same
        thing. A marked candidate past the cap is discarded (see
        __init__). Returns (how many landed in the slots, how many were
        dropped as duplicates)."""
        added = duplicates = 0
        with self.cond:
            if owner is not None:
                self.reservations.pop(owner, None)
            for cand in candidates:
                if limit is not None and added >= limit:
                    break
                statement = merkle.normalize(cand["statement"])
                if statement in taken or statement in self._statements_locked():
                    duplicates += 1
                    continue
                if cand.get("computation") and \
                        self._marked_locked() >= self.marked_cap:
                    continue
                if self._place_locked(cand):
                    added += 1
            if added or owner is not None:
                self.cond.notify_all()
        if added:
            self.on_change()
        return added, duplicates

    def _claimable_locked(self, code: bool) -> List[Dict[str, Any]]:
        return [
            e for e in self.slots
            if e is not None and e["claimed_by"] is None
            and (code or not e["lemma"].get("computation"))
        ]

    def claim_oldest(self, loop_id: str, code: bool = True) -> Optional[Dict[str, Any]]:
        """The unattended pick: claim the unclaimed lemma that entered the
        buffer first. A loop that may run code takes a lemma marked
        "computation" first, the oldest of them — no other loop can; a loop
        that may not never takes one. None when nothing is claimable."""
        with self.cond:
            claimed = self._claim_oldest_locked(loop_id, code)
        if claimed is not None:
            self.on_change()
        return claimed

    def _claim_oldest_locked(self, loop_id: str, code: bool) -> Optional[Dict[str, Any]]:
        """claim_oldest's claim, without its checkpoint: the caller holds
        self.cond, and calls on_change once it has let go of it."""
        waiting = self._claimable_locked(code)
        if not waiting:
            return None
        marked = [e for e in waiting if e["lemma"].get("computation")]
        oldest = min(marked or waiting, key=lambda e: e["seq"])
        oldest["claimed_by"] = loop_id
        self.cond.notify_all()
        return oldest["lemma"]

    def claim_id(self, loop_id: str, lemma_id: str) -> Optional[Dict[str, Any]]:
        """Claim a named lemma — the manual loop's pick. Same atomicity as
        claim_oldest(): None when the id is not in the buffer unclaimed."""
        claimed = None
        with self.cond:
            for e in self.slots:
                if (
                    e is not None
                    and e["lemma"]["id"] == lemma_id
                    and e["claimed_by"] is None
                ):
                    e["claimed_by"] = loop_id
                    self.cond.notify_all()
                    claimed = e["lemma"]
                    break
        if claimed is not None:
            self.on_change()
        return claimed

    def release_claims(
        self, loop_id: str, keep: Optional[str] = None
    ) -> List[str]:
        """Unclaim every slot loop_id holds except keep: the claims a
        crashed loop left without a published round. Returns the ids
        released."""
        released: List[str] = []
        with self.cond:
            for e in self.slots:
                if (
                    e is not None
                    and e["claimed_by"] == loop_id
                    and e["lemma"]["id"] != keep
                ):
                    e["claimed_by"] = None
                    released.append(e["lemma"]["id"])
            if released:
                self.cond.notify_all()
        if released:
            self.on_change()
        return released

    def consume(self, lemma_id: str) -> None:
        """Free the slot a settled lemma occupied. Proved, replaced by a
        new or revised statement, or abandoned, the lemma has left the list
        either way; the id's territory is the generator's to offer again.
        No-op when the id is not in the buffer (a written lemma)."""
        with self.cond:
            for i, e in enumerate(self.slots):
                if e is not None and e["lemma"]["id"] == lemma_id:
                    self.slots[i] = None
                    self.cond.notify_all()
                    break
            else:
                return
        self.on_change()

    def restore(self, entries: List[Dict[str, Any]]) -> int:
        """Put a checkpoint's buffer back (core/checkpoint.py): each
        {"lemma", "claimed_by"} into a slot in its saved order, the claimed
        ones first, an unclaimed marked lemma past the cap discarded, the
        way fill() would. The slots are sized by this run's batch
        (batch_size), so a buffer saved with a larger window may not fit:
        returns how many unclaimed lemmas were dropped for want of a
        slot."""
        dropped = 0
        with self.cond:
            ordered = ([e for e in entries if e.get("claimed_by")]
                       + [e for e in entries if not e.get("claimed_by")])
            for e in ordered:
                cand = e["lemma"]
                if cand.get("computation") and not e.get("claimed_by") and \
                        self._marked_locked() >= self.marked_cap:
                    continue
                if self._place_locked(cand):
                    for slot in self.slots:
                        if slot is not None and slot["lemma"] is cand:
                            slot["claimed_by"] = e.get("claimed_by")
                else:
                    dropped += 1
            self.cond.notify_all()
        return dropped

    def checkpoint_entries(self) -> List[Dict[str, Any]]:
        """The buffer as the checkpoint keeps it: the slots in arrival
        order."""
        with self.cond:
            slots = sorted((e for e in self.slots if e is not None),
                           key=lambda e: e["seq"])
            return [{"lemma": e["lemma"], "claimed_by": e["claimed_by"]}
                    for e in slots]


class ParallelState:
    """Everything the parallel workers share, the scheduler that hands them
    their tasks, and the checkpoint writer.

    One lock per concern, never held across an LLM call:
      cond          the buffer's condition (LemmaBuffer.cond): the slots,
                    the reservations, and the scheduler's own state — the
                    plan, the running plan and generate tasks, the waiting
                    workers; every worker with nothing to do waits on it
      decision_lock serializes plan publication with operator replan, before cond
      state_lock    the per-loop slots, the first pending checkpoint change
      rejected_lock the shared reject list
      run.dag_lock  the commits to the run's streams (Context.run)
      run.checkpoint_lock  the checkpoint's snapshot-then-replace
    cond is taken before state_lock or rejected_lock, never after, and is
    never held during file I/O. Workers publish every change in memory.
    The main thread flushes ordinary changes together; a plan, commit or
    citation transaction takes a synchronous snapshot of the whole run.
    """

    def __init__(
        self, ctx, loop_ids: List[str], max_iterations: int,
        conjecture: str, verbose: bool,
    ) -> None:
        self.ctx = ctx
        self.conjecture = conjecture
        self.verbose = verbose
        # Sized by the window of the model the generator is routed to:
        # the batch is its call's to write.
        self.batch = batch_size(
            ctx.models.for_role("lemma_generator").ctx_budget,
            len(loop_ids))
        self.buffer = LemmaBuffer(len(loop_ids) + 2 * self.batch,
                                  marked_cap=self.ctx.code.loops)
        self.buffer.on_change = self._checkpoint_changed
        self._dirty_since: Optional[float] = None
        self.cond = self.buffer.cond
        self.loops: Dict[str, Dict[str, Any]] = {
            lid: {"in_flight": None, "iterations_used": 0} for lid in loop_ids
        }
        # How many tasks each worker has completed this run — lemmas
        # settled, plans installed, batches offered: the crash-restart count
        # resets when this moves, so the restart bound is on crashes with
        # no finished task between them. Run-local, not checkpointed.
        self.progress: Dict[str, int] = {lid: 0 for lid in loop_ids}
        self.max_iterations = max_iterations
        self.feedback = PlanningState()  # protected by cond
        self.plan_store = PlanStore(Path(ctx.paths.conjecture_root), writer(ctx, PLANS_DIR),
                                    ctx.run.independent, lambda msg: ctx.ui.log(f'warning: {msg}', err=True))
        self.decision_lock = threading.Lock()
        self.durable_origins: set[str] = set()  # last successful checkpoint, under checkpoint_lock
        # A proof can already have been credited while its loop still has
        # the candidate in flight. Retain a receipt only until the slot goes.
        self.credited: set[str] = set()  # under cond
        # The running plan task's epoch and cancel event: the operator's
        # replan supersedes a plan being written (request_replan) by moving
        # the epoch on, and a plan from an older epoch is never installed.
        self.plan_epoch = 0
        self.plan_cancel: Optional[Cancel] = None
        # The scheduler's state, under cond: whether a worker is planning,
        # the focus (a priority's index) of each running generate task by
        # its worker, how many workers are waiting for a task, and the plan
        # and generate tasks held back — until a time (a round that gave
        # nothing usable), or until their inputs change (a prompt too
        # large to send).
        self.planning = False
        self.generators: Dict[str, int] = {}
        self.idle = 0
        self.not_before: Dict[str, float] = {}
        self.hold: Dict[str, Tuple[Any, ...]] = {}
        self.plan_retry = _PlanRetry()
        self.write_failed = threading.Event()
        self.rejected_lemmas: List[Dict[str, str]] = []
        self.rejected_lock = threading.Lock()
        # Messages and replan reasons for the next successful review only
        # (under cond; saved in the private checkpoint).
        self.operator_note = ""
        # Only one reader owns the terminal. The one-shot menu can ask for
        # work but never runs a model: its picks go to available workers.
        self.menu_open = False  # under cond, like picks
        self.picks: List[Choice] = []
        self.stop_event = threading.Event()
        self.resolution: Optional[str] = None
        self.state_lock = threading.Lock()
        # Keeps two commits from checking the DAG at once.
        self.dag_check_lock = threading.Lock()
        # The workers still inside their loops, each with whether it may
        # run code. The run stops when none is left: a worker that has
        # spent its budget may still be running the engine on its final
        # claim, and stopping it mid-engine would orphan a lemma that was
        # claimed, budgeted, and never proved.
        self.live: Dict[str, bool] = {
            lid: _may_run_code(ctx, i) for i, lid in enumerate(loop_ids)
        }

    # -- run control ------------------------------------------------------

    def running(self) -> bool:
        return not self.stop_event.is_set()

    def note_loop_exit(self, loop_id: str) -> bool:
        """A worker left its loop. True if it was the last one out."""
        with self.state_lock:
            self.live.pop(loop_id, None)
            last = not self.live
        # The workers still waiting may now be all that is left: wake them
        # to ask whether the run can still move (_stuck_locked).
        with self.cond:
            self.cond.notify_all()
        return last

    def has_work(self) -> bool:
        """Whether a live worker has work, or can get some without a new
        batch: a lemma it holds (claimed, or in flight), or one in the
        buffer it may claim. A
        given-up worker's round stays in flight for the next run, and a
        marked lemma waits for a coding loop: neither counts once no live
        worker can take it."""
        with self.cond:
            with self.state_lock:
                live = dict(self.live)
                if any(self.loops[lid]["in_flight"] is not None for lid in live):
                    return True
            return any(
                e is not None and e["claimed_by"] in live
                for e in self.buffer.slots
            ) or bool(self.buffer._claimable_locked(any(live.values())))

    def request_stop(self) -> None:
        self._stop_all()

    def stop_on_write_error(self, message: str) -> None:
        """Don't try to publish more evidence on a possibly partial batch."""
        self.write_failed.set()
        self.ctx.run.failed = True
        self.request_stop()
        self.ctx.ui.log(message, err=True)

    def set_resolution(self, kind: str) -> None:
        with self.state_lock:
            if self.resolution is not None:
                return
            self.resolution = kind
        self._stop_all()

    def _stop_all(self) -> None:
        """Stop the run: no task is handed out again, every waiting worker
        wakes to see it, and the work in flight on every worker — a model
        call, a retry or outage wait, a script — is abandoned (the run's
        root cancel scope). What a worker abandons is no loss: its round
        stays as its last on_round published it, for the checkpoint."""
        self.stop_event.set()
        with self.cond:
            self.cond.notify_all()
        self.ctx.run.cancel.set("the run is stopping")

    # -- the scheduler -----------------------------------------------------

    def next_task(
        self, loop_id: str, code: bool, manual: bool,
        on_wait: Callable[[], None] = lambda: None,
    ) -> Optional[Tuple[str, Any]]:
        """The worker's next task, the most urgent first; None on a stop.

          ("plan", (epoch, cancel))  a plan is due (_plan_due_locked) and
                               nobody is writing one: the task's epoch, and
                               the event the operator's replan sets to
                               supersede it (request_replan)
          ("generate", (n, focus))  the buffer needs restocking (_restock):
                               n slots are reserved for this worker's
                               batch; focus is the priority it is pointed
                               at when other generate tasks are running,
                               else None
          ("pick", choice)     a proof requested by the one-time menu
          ("menu", None)       the manual loop's pick, once there is a plan
                               and none is being written
          ("prove", lemma)     the oldest lemma this worker may claim,
                               claimed

        A worker with none of these waits — on_wait is told, once — until
        something changes. No new batch is written while a new plan is
        being written: it would be steered by the plan on its way out."""
        # Work from the last planning snapshot. A checkout in progress
        # must not interrupt workers claiming ordinary tasks.
        claimed = None
        waited = False
        with self.cond:
            self.idle += 1
            try:
                while True:
                    if self.stop_event.is_set():
                        return None
                    now = time.monotonic()
                    wake: Optional[float] = None
                    if not self.planning and self._plan_due_locked():
                        ready, wake = self._ready_locked("planner", now, wake)
                        if ready:
                            self.planning = True
                            self.plan_cancel = Cancel()
                            return ("plan", (self.plan_epoch, self.plan_cancel))
                    for i, pick in enumerate(self.picks):
                        if code or not (pick.lemma or {}).get('computation'):
                            return ('pick', self.picks.pop(i))
                    if self.plan is not None and not self.planning:
                        n = self._restock_locked(code)
                        if n:
                            ready, wake = self._ready_locked("generator", now, wake)
                            if ready:
                                n = self.buffer._reserve_locked(loop_id, n)
                                focus = self._focus_locked()
                                self.generators[loop_id] = focus if focus is not None else 0
                                return ("generate", (n, focus))
                    if manual:
                        # Once the plan being written, if any, is in, and
                        # the buffer has a lemma or none is on its way.
                        if self.plan is not None and not self.planning and (
                                self.buffer._claimable_locked(code)
                                or not self.generators):
                            return ("menu", None)
                    else:
                        claimed = self.buffer._claim_oldest_locked(loop_id, code)
                        if claimed is not None:
                            break
                    if self._stuck_locked():
                        self._stop_stuck_locked()
                        return None
                    if not waited:
                        waited = True
                        on_wait()
                    self.cond.wait(None if wake is None else max(0.0, wake - now))
            finally:
                self.idle -= 1
        self.buffer.on_change()
        return ("prove", claimed)

    def _plan_due_locked(self) -> bool:
        if self.plan_retry.paused_at is not None:
            if self.plan_retry.paused_at == self.ctx.run.snapshot_number:
                return False
            # Fresh evidence earns another attempt, still with the last diagnostic.
            self.plan_retry = _PlanRetry(feedback=self.plan_retry.feedback)
        return self.feedback.due(self.ctx.settings.replan_every, self.ctx.run.dag)

    def _restock_locked(self, code: bool) -> int:
        """How many candidates a generate task should be asked for now, 0
        for none. The stock is the asking worker's own
        (LemmaBuffer._stock_locked: what it could claim, and what is on its
        way), so the workers without code restock when the lemmas they can
        take run low, however many marked ones wait for the coding loops.
        It is restocked when it falls to one batch, so that a batch is still
        there to be used while the next one is written — and also while it
        is short of the workers waiting with nothing to claim, which is what
        starts more than one generate task at once (at the start, or after
        a failed call). Call with cond held."""
        stock = self.buffer._stock_locked(code)
        starved = not self.buffer._claimable_locked(code) and stock < self.idle
        if stock > self.batch and not starved:
            return 0
        return min(self.batch, self.buffer._room_locked())

    def _focus_locked(self) -> Optional[int]:
        """The priority a new generate task is pointed at: None when it is
        the only one (it reads the whole plan), else the first priority no
        running task has — the first running task counts as having the
        first, the one a whole-plan reading starts from. Call with cond
        held."""
        if not self.generators or self.plan is None:
            return None
        count = len(self.plan.priorities)
        if count < 2:
            return None
        taken = set(self.generators.values())
        free = [i for i in range(count) if i not in taken]
        return free[0] if free else len(self.generators) % count

    def _ready_locked(
        self, name: str, now: float, wake: Optional[float],
    ) -> Tuple[bool, Optional[float]]:
        """Whether the plan or generate task (name) may run now, and the
        earliest time a held-back one may (to wait until). Call with cond
        held."""
        until = self.not_before.get(name, 0.0)
        if until > now:
            return False, until if wake is None else min(wake, until)
        held = self.hold.get(name)
        if held is not None:
            if _steering_inputs(self) == held:
                return False, wake
            del self.hold[name]
        return True, wake

    def end_planning(self, epoch: int) -> None:
        """The plan task of epoch ended, a plan installed or not. A task the
        operator superseded no longer holds the planning flag: the plan
        written in its place may be under way."""
        with self.cond:
            if epoch == self.plan_epoch:
                self.planning = False
                self.plan_cancel = None
            self.cond.notify_all()

    def request_replan(self, note: str) -> bool:
        """The operator's replan, with the note the next plan is told: due
        at once, held back by nothing. A plan being written when it comes
        in is superseded — written without the note, it would answer a
        question the operator has moved past — so it is cancelled at its
        next model request and never installed, and the new plan may start
        on the next free worker. True when a plan was superseded."""
        with self.decision_lock, self.cond:
            self.operator_note = '\n\n'.join(filter(None, (self.operator_note, note)))
            superseded = self._request_review_locked()
        self._checkpoint_changed()
        return superseded

    def clear_operator_note(self) -> bool:
        """Withdraw pending feedback, not a decision that already used it."""
        with self.decision_lock, self.cond:
            if not self.operator_note:
                return False
            self.operator_note = ''
            self._request_review_locked()
        self._checkpoint_changed()
        return True

    def _request_review_locked(self) -> bool:
        """Changing feedback invalidates both in-flight and held reviews.
        Called with decision_lock and cond, in the same order as install_plan."""
        superseded = self.planning
        if superseded:
            self.plan_epoch += 1
            if self.plan_cancel is not None:
                self.plan_cancel.set()
            self.plan_cancel = None
            self.planning = False
        self.not_before.pop('planner', None)
        self.hold.pop('planner', None)
        self.plan_retry = _PlanRetry()
        self.feedback.requested = True
        self.cond.notify_all()
        return superseded

    def end_generating(self, loop_id: str) -> None:
        """loop_id's generate task ended: its reservation, if it did not
        fill, goes back."""
        with self.cond:
            self.generators.pop(loop_id, None)
            self.cond.notify_all()
        self.buffer.release(loop_id)

    def retry_later(self, name: str, epoch: Optional[int] = None) -> None:
        """The plan or generate task (name) came back with nothing usable:
        hold it back for STEERING_RETRY_DELAY, so a model that keeps
        failing is not called in a tight loop. A plan task passes its
        epoch: one the operator superseded holds nothing back, since the
        replan cleared the hold for the plan written in its place."""
        with self.cond:
            if epoch is not None and epoch != self.plan_epoch:
                return
            self.not_before[name] = time.monotonic() + STEERING_RETRY_DELAY
            self.cond.notify_all()

    def reject_plan(self, epoch: int, snapshot: int, reason: str) -> None:
        """Limit paid retries of unusable decisions without consuming the review.
        A change during the last call counts: pause on its inputs, not today's."""
        with self.cond:
            if epoch != self.plan_epoch or not self.running() or (self.plan_cancel and self.plan_cancel.is_set()):
                return
            failures = self.plan_retry.failures + 1
            feedback = (f'Previous planner decision rejected (attempt {failures}): {reason}\n'
                        'Nothing from that answer was published. Return a complete corrected decision, '
                        'including all required responses and any notes you still intend to publish.\n\n')
            paused = failures >= MAX_PLANNER_REJECTIONS
            self.plan_retry = _PlanRetry(failures, feedback, snapshot if paused else None)
            if paused:
                action = 'Pausing automatic retries until the proof DAG changes or you request a review.'
            else:
                self.retry_later('planner', epoch)
                action = f'Retrying in {STEERING_RETRY_DELAY}s.'
        self.ctx.ui.log(f'Planner decision rejected ({failures}/{MAX_PLANNER_REJECTIONS}): '
                        f'{reason}. {action}', err=True)

    def hold_until_changed(
        self, name: str, inputs: Tuple[Any, ...], epoch: Optional[int] = None,
    ) -> None:
        """The plan or generate task's prompt (name) was too large to
        send: hold it back until what it is built from changes, since the
        same inputs build the same prompt. inputs are the ones the prompt
        was built from (_steering_inputs, taken before it was built), not
        the ones now: a change made while the call was on the server frees
        the task at once. epoch as for retry_later."""
        with self.cond:
            if epoch is not None and epoch != self.plan_epoch:
                return
            self.hold[name] = inputs
            self.cond.notify_all()

    def stuck(self, inputs: Tuple[Any, ...]) -> bool:
        """Whether a steering prompt built from inputs that was too large
        to send can never be built again any smaller: nothing has changed
        since (_steering_inputs), and no live worker has work to change
        anything (has_work). A run is stopped on this alone."""
        return not self.has_work() and _steering_inputs(self) == inputs

    def _stuck_locked(self) -> bool:
        """Whether the run can never move again: every live worker is
        waiting here for a task, and the only one any of them could take is
        a held steering task — the generator, or the planner while there
        is no plan to steer by. Nothing left running could
        change those inputs, so the wait would be for ever. Call with cond
        held; every worker that comes back here asks it, and one leaving
        its loop wakes the rest to ask (note_loop_exit)."""
        no_plan = self.plan is None and self.plan_retry.paused_at is not None
        if self.planning or self.generators or not (self.hold or no_plan):
            return False
        with self.state_lock:
            if self.idle < len(self.live):
                return False
        if no_plan:
            return not self.has_work()
        inputs = _steering_inputs(self)
        held = [name for name, was in self.hold.items()
                if was == inputs and (name == "generator" or self.plan is None)]
        return bool(held) and not self.has_work()

    def _stop_stuck_locked(self) -> None:
        if self.plan is None and self.plan_retry.paused_at is not None:
            self.ctx.ui.log('Stopping: no usable initial plan and no work left that could '
                            'change the proof DAG. Resume to retry planning.', err=True)
        else:
            held = "planner's" if "planner" in self.hold and self.plan is None else "lemma generator's"
            self.ctx.ui.log(
                f"The {held} prompt does not fit the context window even with no "
                f"lemmas shown in full, and no loop has work left that could "
                f"change it. Stopping the run: re-run with a larger budget "
                f"(--ctx-budget, up to the server's window) or a smaller part.",
                self.verbose)
        self.ctx.run.failed = True
        self._stop_all()

    def note_progress(self, loop_id: str) -> None:
        """loop_id completed a task: a lemma settled, a plan installed, a
        batch offered."""
        with self.state_lock:
            self.progress[loop_id] += 1

    def progress_of(self, loop_id: str) -> int:
        with self.state_lock:
            return self.progress[loop_id]

    # -- the plan ----------------------------------------------------------

    @property
    def plan(self) -> Plan | None:
        return self.feedback.active

    def plan_snapshot(self) -> Optional[Dict[str, Any]]:
        with self.cond:
            return self.plan.view() if self.plan else None

    def load_plans(self, active: Plan | None) -> PlanGraph:
        """Reviews and installations need the active plan on disk. Ordinary
        workers only use the last snapshot. Call under decision_lock, not cond."""
        graph = self.plan_store.load()
        if active and active.id not in graph.plans:
            raise RunError(f'Active plan {active.id} is missing; restore its plan stream.')
        return graph

    def publish_results(self, plan: Plan | None = None, model: str = '',
                        annotations: tuple[Annotation, ...] = ()) -> None:
        """Only at a review or clean shutdown. Don't clear work that arrived
        while the batch was being appended, or any work on a failed write."""
        with self.cond:
            batch = self.feedback.unpublished.copy()
        try:
            self.plan_store.publish(batch, plan, model, annotations)
        except OSError as e:
            raise RunError(f'Could not publish planning progress: {e}') from e
        with self.cond:
            for lid in batch:
                self.feedback.unpublished.pop(lid, None)

    def flush_interrupted_results(self) -> None:
        """Called after the interrupt checkpoint, once commits have drained.
        On failure the saved pending associations remain recoverable."""
        if self.write_failed.is_set() or self.ctx.run.commits_in_progress:
            return
        with self.cond:
            if not self.feedback.unpublished:
                return
        try:
            with _commit_section(self.ctx):
                self.publish_results()
                self.write_checkpoint()
        except (RunError, streams.StreamError, CitationCheckpointError) as exc:
            self.ctx.ui.log(f'{exc}. Resume to reconcile pending plan results.', err=True)

    def install_plan(self, plan: Plan, epoch: int, review: Review, shown: set[str],
                     write: bool, model: str, annotations: tuple[Annotation, ...] = (),
                     responses: frozenset[str] = frozenset()) -> bool:
        # Once we start appending, an operator request must follow this
        # decision, not supersede it. No scheduler lock across the I/O.
        with self.decision_lock, _commit_section(self.ctx):
            with self.cond:
                if epoch != self.plan_epoch or not self.running():
                    return False
            # A pull or another worker's citation check may have invalidated
            # the proposal. Recheck under the normal publication locks, not
            # against the model's (potentially much older) prompt snapshot.
            with publication(self.ctx) as dag:
                graph = self.load_plans(review.active)
                if write:
                    validate_write(plan, graph, dag)
                elif plan.id not in graph.plans:
                    raise ValueError('the chosen plan is no longer available')
                notes = revalidate(annotations, graph, dag, lambda msg: self.ctx.ui.log(msg, err=True))
                # A challenge that lost its support cannot satisfy a required
                # response. New, unseen warnings will trigger their own review.
                responses = require_responses(plan, graph, dag, notes, responses,
                                              review.obstruction_ids if plan == review.active else None)
                if not self.running() or (self.plan_cancel and self.plan_cancel.is_set()):
                    return False
                new = plan if write and plan.id not in graph.plans else None
                self.publish_results(new, model, notes)
                if notes or new:
                    graph = self.plan_store.load()
                with self.cond:
                    self.feedback.graph = graph
                    self.feedback.apply(plan, review, shown, dag, responses, notes)
                    self.feedback.prune(dag)
                    self.plan_retry = _PlanRetry()
                    self.operator_note = ''
            if not self.write_checkpoint():
                raise RunError('Could not checkpoint the new plan')
            with self.cond:
                # Close the task before releasing decision_lock. Its finally
                # block must not clear a new task started in the meantime.
                if self.planning:
                    self.plan_epoch += 1
                    self.planning = False
                    self.plan_cancel = None
                self.cond.notify_all()
        return True

    # -- per-loop slots -----------------------------------------------------

    def iterations_used(self, loop_id: str) -> int:
        with self.state_lock:
            return self.loops[loop_id]["iterations_used"]

    def begin_lemma(self, loop_id: str) -> None:
        """A fresh lemma starts: spend one of the loop's iterations and
        checkpoint the spend, so a cancelled run does not re-spend it."""
        with self.state_lock:
            self.loops[loop_id]["iterations_used"] += 1
        self._checkpoint_changed()

    def set_in_flight(
        self, loop_id: str, state: Optional[Dict[str, Any]]
    ) -> None:
        """The engine's round boundary: publish this loop's resumable
        position (None when its lemma is settled)."""
        with self.state_lock:
            self.loops[loop_id]["in_flight"] = copy.deepcopy(state)
        if state is not None and state.get("stage") == "citations":
            # The selection (even an empty one), replacement check IDs and
            # outcomes are transaction records, not just progress updates.
            self.write_checkpoint()
        else:
            self._checkpoint_changed()

    def take_in_flight(self, loop_id: str) -> Optional[Dict[str, Any]]:
        """This loop's pending round at start-of-run.

        Deliberately not cleared: the engine's first on_round replaces the
        published state, and until then the position stays visible — the
        generator's duplicate check sees the lemma is taken, and a crash
        before the first on_round leaves the old round to re-take, losing
        nothing. The budget was already spent when the lemma was claimed,
        so re-taking it never spends an iteration twice."""
        with self.state_lock:
            pending = self.loops[loop_id]["in_flight"]
            return copy.deepcopy(pending)

    def in_flight_statements(self) -> Set[str]:
        """The normalized statements the loops are proving right now — each
        in-flight target as the reviser last left it, whose statement the
        buffer may not hold: its slot keeps the statement the loop claimed.
        The generator drops a candidate that restates one
        (LemmaBuffer.fill): a resumed run's buffer starts without the
        lemmas its loops resume, and a new or revised statement is in no
        slot at all."""
        with self.state_lock:
            return {
                merkle.normalize(d["in_flight"]["target"]["statement"])
                for d in self.loops.values()
                if d.get("in_flight") is not None
            }

    # -- the DAG -------------------------------------------------------------

    def add_lemma(
        self, lemma_id: str, node: Dict[str, Any],
        verified_hash: Optional[str], verbose: bool = True,
        checks: Sequence[Dict[str, Any]] = (), *, origin: str | None = None,
    ) -> str:
        """Commit mathematical evidence first, then credit the generating plan."""
        if origin:
            # Recoverable even if the process stops after appending the proof
            # but before the post-commit checkpoint. Usually already durable.
            with self.ctx.run.checkpoint_lock:
                if lemma_id not in self.durable_origins and (
                    not self._write_checkpoint_locked() or lemma_id not in self.durable_origins
                ):
                    raise RunError(f'Could not checkpoint plan of {lemma_id}')
        try:
            committed = commit_lemma_to_dag(self.ctx, lemma_id, node, verified_hash, verbose, checks)
        except Exception as exc:
            if checks:
                raise CitationCommitError(str(exc)) from exc
            raise
        with self.cond:
            self.feedback.record(committed, origin)
            if origin:
                self.credited.add(committed)
        with self.rejected_lock:
            drop_rejection(self.rejected_lemmas, node["statement"])
        self.check_dag()
        with self.cond:
            self.cond.notify_all()
        try:
            self.write_checkpoint()
        except CitationCheckpointError as exc:
            # The in-flight slot still says 'citations' until the worker
            # returns from on_proof, but publication has already succeeded.
            raise CitationCheckpointError(f"Lemma {committed} was committed to the DAG. {exc}") from exc
        return committed

    def external_update(self, old, dag) -> None:
        """An external batch is visible to all workers. Wake tasks held
        for changed input even if only the evidence has changed (the new
        snapshot_number frees them); it never counts toward a replan."""
        with self.cond:
            self.cond.notify_all()
        self.ctx.ui.log(f'Workspace refreshed: {len(dag.lemmas):,} lemmas, '
                        f'{len(dag.suspension().suspended):,} suspended.', self.verbose)
        for warning in dag.warnings:
            if warning not in old.warnings:
                self.ctx.ui.log(f'warning: {warning}', err=True)
        if dag.suspension().suspended != old.suspension().suspended:
            line = describe_suspension(dag, dag.root.name)
            if line:
                self.ctx.ui.log(line, self.verbose)
        self.check_dag()

    def check_dag(self) -> None:
        """After every change to the DAG, and once at the start: stop the
        run when the DAG settles the conjecture — a loop's proof, the
        operator's, or another user's pulled file. No
        model's opinion ever settles it (resolution.py)."""
        with self.dag_check_lock:
            dag = self.ctx.dag
            kind = _settled(self.ctx, dag, dag.suspension().suspended,
                            self.conjecture, self.verbose, announce=False)
            with self.cond:
                changed = dag is self.ctx.run.dag and self.feedback.observe(dag)
                if changed:
                    self.cond.notify_all()
        if changed:
            self._checkpoint_changed()
        if kind is not None:
            self.ctx.ui.log("Possible resolution; stopping the loops for the final DAG check.", self.verbose)
            self.set_resolution(kind)

    # -- the shared reject list -----------------------------------------------

    def record_rejection(self, lemma_id: str, statement: str) -> None:
        with self.rejected_lock:
            note_rejection(self.ctx, self.rejected_lemmas, lemma_id, statement)
        with self.cond:
            self.cond.notify_all()
        self._checkpoint_changed()

    def rejected_snapshot(self) -> List[Dict[str, str]]:
        with self.rejected_lock:
            return [dict(e) for e in self.rejected_lemmas]

    def superseded(self, epoch: int) -> bool:
        """Whether the operator's replan has superseded the plan task of
        epoch (request_replan)."""
        with self.cond:
            return epoch != self.plan_epoch

    # -- checkpoint -------------------------------------------------------------

    def apply_checkpoint(self, cp: Dict[str, Any]) -> int:
        """Take a checkpoint's state. Returns how many buffered lemmas did
        not fit this run's buffer (LemmaBuffer.restore)."""
        with self.state_lock:
            for lid, slot in self.loops.items():
                entry = cp["loops"].get(lid) or {}
                slot["in_flight"] = entry.get("in_flight")
                slot["iterations_used"] = int(entry.get("iterations_used") or 0)
        with self.rejected_lock:
            self.rejected_lemmas = clean_rejected(self.ctx, cp.get("rejected_lemmas"))
        graph = self.plan_store.load()
        try:
            self.feedback = PlanningState.restore(cp['planning'], graph)
        except (ValueError, TypeError) as exc:
            raise RunError(f'Cannot restore planning checkpoint: {exc}') from exc
        self.operator_note = cp['planning'].get('operator_note', '')
        self.credited = set(cp['planning'].get('credited', ()))
        for lid, pid in cp['committed_origins'].items():
            # Only the private receipt proves we processed this commit.
            # A concurrent review could have published it without seeing it.
            if lid not in self.credited:
                self.feedback.record(lid, pid)
                self.credited.add(lid)
            if lid in graph.results.get(pid, ()):
                self.feedback.unpublished.pop(lid, None)
        self.feedback.prune(self.ctx.dag)
        self.feedback.observe(self.ctx.dag)
        # A claim survives only where its loop holds the lemma in flight;
        # any other claim (taken, but no round published) is released.
        held = {
            lid: (slot["in_flight"] or {}).get("lemma_id")
            for lid, slot in self.loops.items()
        }
        return self.buffer.restore([
            {"lemma": e["lemma"],
             "claimed_by": e["claimed_by"]
             if e["claimed_by"] and held.get(e["claimed_by"]) == e["lemma"]["id"]
             else None}
            for e in cp.get("buffer") or []
        ])

    def _checkpoint_changed(self) -> None:
        """Start one run-wide timer. Later changes never postpone the flush."""
        if self.ctx.settings.checkpoint_interval == 0:
            self.write_checkpoint()
            return
        with self.state_lock:
            if self._dirty_since is None:
                self._dirty_since = time.monotonic()

    def flush_checkpoint_if_due(self) -> None:
        """Polled by the main thread even while every worker is in a call.
        Don't wait behind a worker already writing a snapshot."""
        lock = self.ctx.run.checkpoint_lock
        if not lock.acquire(blocking=False):
            return
        try:
            interval = self.ctx.settings.checkpoint_interval
            with self.state_lock:
                if self._dirty_since is None or time.monotonic() - self._dirty_since < interval:
                    return
            self._write_checkpoint_locked()
        finally:
            lock.release()

    def write_checkpoint(self) -> bool:
        """Flush synchronously, regardless of the timer or dirty state."""
        with self.ctx.run.checkpoint_lock:
            return self._write_checkpoint_locked()

    def _write_checkpoint_locked(self) -> bool:
        # Serialize snapshot through replace, but release the state locks
        # before I/O. Clear the timer *before* writing: updates racing the
        # write start a new timer and cannot be cleared by its completion.
        with self.cond, self.state_lock:
            self._dirty_since = None
            data = {
                "version": 3,
                # Published in-flight records are replaced, never edited.
                "loops": {lid: dict(slot) for lid, slot in self.loops.items()},
                "rejected_lemmas": self.rejected_snapshot(),
                'planning': {**self.feedback.checkpoint(self.ctx.run.independent),
                             'operator_note': self.operator_note},
                "buffer": self.buffer.checkpoint_entries(),
            }
            origins = {e['lemma']['id'] for e in data['buffer'] if e['lemma'].get('origin_plan')}
            for slot in data['loops'].values():
                flight = slot['in_flight']
                if flight and flight.get('origin_plan'):
                    origins.add(flight['lemma_id'])
            self.credited.intersection_update(origins)
            data['planning']['credited'] = sorted(self.credited)
        saved = _atomic_write_checkpoint_file(self.ctx, data)
        if saved:
            self.durable_origins = origins
        elif self.ctx.settings.checkpoint_interval:
            self._checkpoint_changed()  # retry after an interval, not every poll
        return saved


def _may_run_code(ctx, i: int) -> bool:
    """Whether worker i may run code: the first code.loops workers may
    (see Code.loops), and every worker in a run without code tools."""
    return ctx.code.runner is None or i < ctx.code.loops


def _clean_candidate(ctx, raw: Any, conjecture: str) -> Optional[Dict[str, Any]]:
    """A generated lemma entry, taken the way the planner's candidates
    are (prompts.candidate: a new id, the statement, pinned when it settles
    the conjecture), with its computation mark in a run with code loops.
    An entry without a statement is dropped, not repaired, unless it
    settles the conjecture, whose statement the code writes — the prompt
    tells the generator the shape, and a dropped entry costs one generator
    round, not a proof."""
    cand = candidate(ctx, raw, conjecture)
    if cand is not None and raw.get("computation") is True and ctx.code.loops > 0:
        cand["computation"] = True
    return cand


def _steering_inputs(state: ParallelState) -> Tuple[Any, ...]:
    """What the steering prompts are built from, in a comparable form: the
    DAG snapshot, the plan, the reject list and the buffer."""
    return (
        state.ctx.run.snapshot_number,
        json.dumps(state.plan_snapshot(), sort_keys=True, default=str),
        json.dumps(state.rejected_snapshot(), sort_keys=True, default=str),
        json.dumps(state.buffer.snapshot(), sort_keys=True, default=str),
    )


# What the steering planner is told about the axioms and the operator's
# comments, each only while its prompt carries them (_planner_system): an
# instruction about a section that is not there invites the model to
# imagine one.
_PLANNER_AXIOMS_NOTE = """\
If "Axioms" are provided, they are established results the provers are
allowed to cite by id without proving them. Priorities should build on them
rather than re-prove them."""

_PLANNER_COMMENTS_NOTE = """\
Human comments and operator messages are suggestions, not evidence. They
may suggest approaches to a proof or a counterexample,
objects or theorems worth trying, or routes worth avoiding. Weigh them: when
a comment suggests a viable route and the state of the proof allows it, make
one of your priorities a concrete version of that route. They are
suggestions, not instructions — a comment may be mistaken or stale."""


# The line in planner.md the notes take the place of, so that the
# output format stays the last thing the planner reads.
_PLANNER_NOTES_MARKER = "{{axioms_and_comments}}"


def _planner_system(planner_sys: str, plan_axiom_block: str, comments_block: str) -> str:
    """Replace the marker with notes only for the inputs present in this review."""
    notes = "\n\n".join(note for note, block in (
        (_PLANNER_AXIOMS_NOTE, plan_axiom_block),
        (_PLANNER_COMMENTS_NOTE, comments_block),
    ) if block)
    return re.sub(r"\n*" + re.escape(_PLANNER_NOTES_MARKER) + r"\n*",
                  f"\n\n{notes}\n\n" if notes else "\n\n", planner_sys)


def _plan_round(
    ctx,
    state: ParallelState,
    verbose: bool,
    planner_sys: str,
    conjecture: str,
    plan_axiom_block: str,
    epoch: int,
) -> bool:
    """One plan task: write the shared strategy and install it. True when
    a plan was installed.

    See PlanningState.due for review triggers. The buffer is left as it
    is: loops still take candidates generated under older plans. A review
    superseded by the operator before publication consumes no feedback."""
    inputs = _steering_inputs(state)
    # Snapshot the comments once, outside both the scheduler lock and
    # the prompt builder (which may run repeatedly for one review).
    comments_block = _build_comments_block(ctx)
    with state.decision_lock:
        if state.superseded(epoch):
            return False
        graph = state.load_plans(state.plan)
        with state.cond:
            snapshot = ctx.run.snapshot_number
            dag = ctx.dag
            state.feedback.graph = graph
            changed = state.feedback.observe(dag)
            state.feedback.prune(dag)
            review = state.feedback.snapshot()
            operator_note = state.operator_note
            correction = state.plan_retry.feedback
            legacy = state.feedback.legacy
            pending = state.feedback.unpublished.copy()
    if changed:
        state._checkpoint_changed()
    if pending:
        overlay = PlanGraph()
        for lid, pid in pending.items():
            overlay.results[pid].add(lid)
        graph = graph.merged(overlay)
    susp = dag.suspension()
    plan = review.active.view() if review.active else legacy
    if review.active:
        plan.update(Assessment(graph, dag.lemmas, susp.suspended).summary(
            review.active.id, priority=review.obstruction_ids))
    current = (f'Current plan:\n{json.dumps(plan, indent=2)}\n\n' if plan else '')
    notices = ''.join(f'Lemma {lid} is no longer available. Reassess the strategy in light '
                      'of this change.\n' for lid in sorted(review.unavailable))
    rejected = rejected_block(ctx, state.rejected_snapshot())
    strategies.for_planning(ctx, dag, susp.suspended, strategies.plan_query(conjecture, plan), review)
    shown: set[str] = set()

    def ask_planner(note: str) -> Tuple[str, str]:
        system = _planner_system(planner_sys, plan_axiom_block, comments_block or note)

        def build_plan() -> Tuple[str, Optional["tools_mod.ToolSet"]]:
            return (
                f"Conjecture:\n{conjecture}\n\n"
                f"{current}{notices}{correction}Proved lemmas so far:\n{planning_view(ctx, dag, susp.suspended, shown)}"
                f"{plan_axiom_block}{comments_block}\n\n"
                f"{rejected}\n"
                + (f"\n{note}\n" if note else ""),
                agent_tools(ctx, "planner", dag, susp.suspended, plans=graph),
            )

        plan_user, plan_tools = _fit_prompt(
            ctx, "planner", system, build_plan, verbose,
            parts={
                "the conjecture": conjecture,
                "the axioms block": plan_axiom_block,
                "the comments": comments_block,
                "operator feedback": note,
                "the previous decision error": correction,
                "the plan": current,
                "the rejected lemmas": rejected,
            },
        )
        text, status, _ = reason(ctx, system, plan_user, 'planner', verbose, tools=plan_tools)
        return text, status

    try:
        try:
            text, _status = ask_planner(operator_note)
        except llm.ContextLengthError:
            # A server may reject a prompt that passed the local estimate.
            if not operator_note:
                raise
            text, _status = '', 'too_large'
        if _status == 'too_large' and operator_note:
            if state.superseded(epoch) or not state.running():
                return False
            # Retry once with the same snapshot. Do not edit shared feedback:
            # only a successful decision for this epoch may consume it.
            ctx.ui.log('Warning: the planner prompt does not fit. Retrying without '
                       'pending messages and replan reasons. If this succeeds, '
                       'resend any needed feedback in shorter form.', err=True)
            text, _status = ask_planner('')
    finally:
        # The fallback builder captures this call's entire graph and DAG.
        ctx.loop.fitted.pop('planner', None)
        ctx.loop.window = None
    check_mode_toggle(ctx, verbose)
    if state.superseded(epoch):
        # The operator asked for a new plan while this call was on the
        # server: whatever it returned, the plan written in its place is
        # the one that counts — this round neither installs, nor holds the
        # plan task back, nor stops the run.
        ctx.ui.log("The operator asked for a new plan while this one was "
                   "being written; it is dropped.", verbose)
        return False
    if _status == "too_large":
        # The same prompt would not fit any better: hold the task until
        # what it is built from changes. With no plan yet, nothing changed
        # since the prompt was built, and no live worker holding or able to
        # claim a lemma, nothing can — nothing is generated without a plan
        # — so the run stops instead of hanging.
        if state.plan_snapshot() is None and state.stuck(inputs):
            ctx.ui.log(
                "The parallel planner's prompt does not fit the context "
                "window even with no lemmas shown in full (its largest "
                "parts are logged above), and there is no plan to steer "
                "by. Stopping the run: re-run with a larger budget "
                "(--ctx-budget, up to the server's window) or a smaller part.",
                verbose,
            )
            ctx.run.failed = True
            state.request_stop()
            return False
        ctx.ui.log(
            "The parallel planner's prompt does not fit the context "
            "window even with no lemmas shown in full; planning again "
            "once the DAG, the reject list or the buffer changes.",
            verbose,
        )
        state.hold_until_changed("planner", inputs, epoch)
        return False
    if not state.running() or (ctx.loop.cancel and ctx.loop.cancel.is_set()):
        return False
    if _status == 'ceiling':
        state.reject_plan(epoch, snapshot, 'the reply ran out of context; give a shorter complete decision')
        return False
    if _status:
        # A server outage is not a rejected decision.
        state.retry_later('planner', epoch)
        return False
    plan_res = parse_json_or_none(text, expect=('action',)) if text else None
    if plan_res is None and text:
        plan_res = extract(
            ctx,
            'Extract the final action: keep_current_plan, select_plan with id, or '
            'write_plan with the full strategy, parents and ordered priorities. '
            'Preserve obstructions, challenges, supports, uses_proof flags and obstruction_responses. '
            'Never infer an action, annotation, response or ID not supplied.',
            text,
            PLANNER_SCHEMA,
            "planner",
            verbose,
        )
    try:
        decision = PlanningDecision.parse(
            plan_res if isinstance(plan_res, dict) else {}, graph, review.active, dag,
            lambda msg: ctx.ui.log(msg, err=True), shown=review.obstruction_ids)
        chosen = decision.plan
        installed = state.install_plan(chosen, epoch, review, shown, decision.write,
                                       _served_model(ctx, 'planner'), decision.annotations, decision.responses)
    except ValueError as exc:
        state.reject_plan(epoch, snapshot, str(exc))
        return False
    if not installed:
        ctx.ui.log('Dropping the review: ' + ('superseded by the operator.' if state.superseded(epoch)
                                            else 'the run is stopping.'), verbose)
        return False
    state.note_progress(ctx.loop.agent)
    every = ctx.settings.replan_every
    ctx.ui.log(
        f'Active plan {chosen.id}: {chosen.title}'
        + ('' if every < 0 else f' (review every {every} result(s) from this plan).'),
        verbose,
    )
    return True


def _generate_round(
    ctx,
    state: ParallelState,
    verbose: bool,
    generator_sys: str,
    conjecture: str,
    plan_axiom_block: str,
    needed: int,
    focus: Optional[int],
) -> None:
    """One generate task: ask the generator for `needed` candidate lemmas
    — the slots reserved for them (ParallelState.next_task) — and fill the
    slots with the ones that are new: a statement already in the buffer or
    in flight on a loop is dropped (LemmaBuffer.fill), so no two loops
    prove the same statement at once. The DAG and the reject list are not
    checked here: the prompt shows the reject list and the lemma window,
    the generator reaches the rest of the DAG through the search and
    lookup tools, and a statement proved again, or tried again, is the
    generator's call to make. With other generate tasks running, focus
    points this one at a priority of its own, so their batches overlap
    less."""
    # Before anything the prompt is built from is read (as for the plan).
    inputs = _steering_inputs(state)
    with state.cond:
        dag = ctx.dag
        state.feedback.prune(dag)
        progress = state.feedback.progress()
    assert progress.active is not None
    plan = progress.active.view()
    susp = dag.suspension()
    plan['unavailable'] = [lid for lid in progress.important
                           if lid not in dag.lemmas or lid in susp.suspended]
    buffer_snapshot = state.buffer.snapshot()
    rejected = rejected_block(ctx, state.rejected_snapshot())
    strategies.for_planning(ctx, dag, susp.suspended, strategies.plan_query(conjecture, plan), progress,
                            generator=True)
    priorities = plan.get("priorities") or []
    focus_note = (
        f"\nAnother lemma generator is working from the same plan at the "
        f"same time. To overlap it less, concentrate this round on priority "
        f"{focus + 1}: {priorities[focus]}\n"
        if focus is not None and focus < len(priorities) else ""
    )

    def build_gen() -> Tuple[str, Optional["tools_mod.ToolSet"]]:
        return (
            f"Conjecture:\n{conjecture}\n\n"
            f"Current plan (follow its priorities; these are the lemmas the "
            f"loops are working toward):\n{json.dumps(plan, indent=2)}\n\n"
            f"Proved lemmas so far (already in the DAG; never restate "
            f"them):\n{planning_view(ctx, dag, susp.suspended)}"
            f"{plan_axiom_block}\n\n"
            f"Possible lemmas currently in the buffer (claimed_by marks the "
            f"loop that has picked one up; never duplicate any of "
            f"these):\n{json.dumps(buffer_snapshot, indent=2)}\n\n"
            f"{rejected}\n"
            + _computation_note(ctx, state)
            + focus_note
            + f"\nPropose exactly {needed} candidate lemma(s) this "
            f"round.\n",
            agent_tools(ctx, "lemma_generator", dag, susp.suspended),
        )
    gen_user, gen_tools = _fit_prompt(
        ctx,
        "lemma_generator", generator_sys, build_gen, verbose,
        parts={
            "the conjecture": conjecture,
            "the axioms block": plan_axiom_block,
            "the plan": json.dumps(plan, indent=2),
            "the buffer": json.dumps(buffer_snapshot, indent=2),
            "the rejected lemmas": rejected,
        },
    )
    try:
        text, _status, _partial = reason(
            ctx, generator_sys, gen_user, 'lemma_generator', verbose, tools=gen_tools,
        )
    finally:
        ctx.loop.fitted.pop('lemma_generator', None)
        ctx.loop.window = None
    check_mode_toggle(ctx, verbose)
    if _status == "too_large":
        # As for the planner: hold the task until the prompt's inputs
        # change rather than re-send it — and stop only when they have not
        # changed since it was built and nothing can change them: no live
        # worker holds a lemma or can claim one.
        if state.stuck(inputs):
            ctx.ui.log(
                "The lemma generator's prompt does not fit the context "
                "window even with no lemmas shown in full (its largest "
                "parts are logged above), and no loop has work. "
                "Stopping the run: re-run with a larger budget "
                "(--ctx-budget, up to the server's window) or a smaller part.",
                verbose,
            )
            ctx.run.failed = True
            state.request_stop()
            return
        ctx.ui.log(
            "The lemma generator's prompt does not fit the context "
            "window even with no lemmas shown in full; generating again "
            "once the DAG, the plan, the reject list or the buffer "
            "changes.",
            verbose,
        )
        state.hold_until_changed("generator", inputs)
        return
    if _status == "ceiling":
        batch = {"candidate_lemmas": _salvaged_candidates(ctx, _partial, verbose)}
    else:
        batch = (parse_json_or_none(text, expect=("candidate_lemmas",))
                 if text else None)
    if batch is None and text:
        batch = extract(
            ctx,
            "Extract the candidate lemmas: an object with a "
            "candidate_lemmas list; each lemma has a statement.",
            text,
            LEMMA_GENERATOR_SCHEMA,
            "lemma_generator",
            verbose,
        )
    lemmas = (batch or {}).get("candidate_lemmas") or []
    fresh: List[Dict[str, Any]] = []
    for raw in lemmas:
        cand = _clean_candidate(ctx, raw, conjecture)
        if cand is not None:
            cand['origin_plan'] = progress.active.id
            fresh.append(cand)
    added, duplicates = state.buffer.fill(
        fresh, taken=state.in_flight_statements(), owner=ctx.loop.agent,
        limit=needed)
    state.note_progress(ctx.loop.agent)
    ctx.ui.log(
        f"Lemma generator offered {len(fresh)} new candidate(s); "
        + (f"{duplicates} restated a buffered or in-flight lemma and "
           f"were dropped; " if duplicates else "")
        + f"{added} entered the buffer "
        f"({len(state.buffer.snapshot())}/{len(state.buffer)} slots full).",
        verbose,
    )
    if added == 0:
        # Nothing landed (no offer, or every offer a duplicate or a marked
        # lemma past the cap): hold the task back, so a generator that keeps failing does not take
        # worker after worker.
        state.retry_later("generator")


def _salvaged_candidates(
    ctx, partial: Optional[Dict[str, str]], verbose: bool,
) -> List[Dict[str, Any]]:
    """The candidate lemmas a generator call that ran out of its context
    window wrote out in full before the cut (json_repair.complete_items):
    its partial answer is handed on to the buffer, like any batch, instead
    of being thrown away. A candidate cut off mid-way is dropped, never
    completed. Only the answer is read: the summary and the trace are
    reasoning, not candidates."""
    answer = str((partial or {}).get("answer") or "")
    found = complete_items(answer, "candidate_lemmas") if answer.strip() else []
    if found:
        ctx.ui.log(
            f"The lemma generator ran out of its context window; handing "
            f"on the {len(found)} "
            f"candidate(s) its partial answer wrote out in full (any cut "
            f"off mid-way is dropped).",
            verbose,
        )
    else:
        ctx.ui.log(
            "The lemma generator ran out of its context window with no "
            "candidate written out in full; its partial work is discarded.",
            verbose,
        )
    return found


def _computation_note(ctx, state: ParallelState) -> str:
    """What the lemma generator is told about marking a lemma for
    computation: nothing in a run without code tools."""
    if ctx.code.loops == 0:
        return ""
    marked = sum(1 for e in state.buffer.snapshot() if e["lemma"].get("computation"))
    return (
        f"\n{ctx.code.loops} of the proof loops can run code "
        f"({', '.join(ctx.code.runner.languages)}). Add \"computation\": true to "
        f"a candidate only when proving it needs a computer search or an "
        f"exact finite check; only those loops take a marked candidate. At "
        f"most {ctx.code.loops} marked candidate(s) sit in the buffer at "
        f"once, and {marked} do now; a marked candidate beyond that is "
        f"discarded. Leave the field out otherwise.\n"
        # This round restocks the loops without code (ctx is the worker
        # running it): a marked lemma is no use to them.
        + (f"This round restocks the loops that cannot run code, and the "
           f"coding loops already have {marked} marked lemma(s) waiting: "
           f"prefer lemmas any loop can prove.\n"
           if not ctx.loop.code_loop and marked else "")
    )


def _log_claim(ctx, loop_id: str, claimed: Dict[str, Any], verbose: bool) -> None:
    """An unattended claim, as the log tells it."""
    ctx.ui.log(f"[{loop_id}] Took {claimed['id']}, "
        + ("marked for computation." if claimed.get("computation")
           else "the oldest in the buffer."), verbose)


def _menu_step(ctx, state: ParallelState, axiom_ids: Set[str], *, once: bool) -> Optional[Choice]:
    """One visit, from loop-0 or the menu hotkey. Only proof work needs a worker."""
    verbose = state.verbose
    with state.cond:
        if not state.running() or (not once and ctx.run.mode != 'manual'):
            return None
        if state.menu_open:
            # Coalesce duplicate hotkeys. Loop-0 must reschedule after the
            # visit (it may have requested a review) or wake on shutdown.
            if not once:
                state.cond.wait_for(lambda: not state.menu_open or not state.running())
            return None
        state.menu_open = True
    try:
        dag = ctx.dag
        susp = dag.suspension()
        snapshot = state.buffer.snapshot()
        shortlist = [
            (
                entry["lemma"],
                [f"claimed by {entry['claimed_by']}"]
                if entry["claimed_by"]
                else [],
            )
            for entry in snapshot
        ]
        plan = state.plan_snapshot() or {}
        summary = str(plan.get("plan_summary") or "")
        me = threading.current_thread().name
        ctx.run.at_menu.add(me)
        try:
            choice = choose(
                ctx,
                shortlist, lambda: new_lemma_id(ctx), ctx.run.hotkey, summary,
                check_citations=_operator_citation_check(
                    dag, axiom_ids, susp.suspended
                ),
                once=once,
            )
        finally:
            ctx.run.at_menu.discard(me)
        if not state.running() or choice.action == 'cancel':
            return None
        if choice.action == "quit":
            ctx.ui.log(
                "\nStopped by the operator; the DAG and the checkpoint "
                f"are kept — use --resume {ctx.run_id}{' --independent' if ctx.run.independent else ''}.",
                verbose,
            )
            state.request_stop()
            return None
        if choice.action == 'clear':
            if state.clear_operator_note():
                ctx.ui.log('Pending messages and replan reasons cleared. Reviewing without them.')
            else:
                ctx.ui.log('No pending planner feedback to clear.')
            return None
        if choice.action == 'message':
            state.request_replan('Message from the operator:\n' + choice.notes[0])
            ctx.ui.log('Message received. Planning review requested.')
            return None
        if choice.action == "replan":
            # For the next plan only: the buffer was turned down, not
            # tried, so none of it goes on the reject list. A plan being
            # written right now is superseded by this one.
            superseded = state.request_replan(
                replan_note([cand for cand, _ in shortlist], choice.notes)
            )
            ctx.ui.log(
                "Buffer rejected; the planner is asked again"
                + (" (the plan being written is dropped for it)."
                   if superseded else "."),
                verbose,
            )
            return None
        if choice.action == 'auto':
            ctx.run.mode = 'auto'
            ctx.ui.log(f'Automation resumed. {ctx.run.hotkey.hint()}', verbose)
            return None
        if not once:
            return choice
        with state.cond:
            state.picks.append(choice)
        ctx.ui.log('Selection queued for an available worker.', verbose)
        return None
    finally:
        with state.cond:
            state.menu_open = False
            state.cond.notify_all()


def _one_time_menus(ctx, state: ParallelState, axiom_ids: Set[str]) -> None:
    """Wait independently of the proof workers, not on the keyboard listener
    itself: it must be free to pause before the menu takes over stdin."""
    requested = ctx.run.hotkey.menu_requested
    while state.running():
        requested.wait()
        requested.clear()
        if not state.running():
            return
        try:
            _menu_step(ctx, state, axiom_ids, once=True)
        except CitationCheckpointError as exc:
            state.stop_on_write_error(str(exc))
        except Exception as exc:
            ctx.ui.log(f'Manual menu failed: {exc}', err=True)
        finally:
            ctx.ui.done(ctx.loop.agent)


def _manual_target(ctx, state: ParallelState, choice: Choice, axioms, axiom_ids,
                   verifier_sys) -> Optional[Dict[str, Any]]:
    """Run a menu pick on a worker. Never treat a stale buffer id as a new lemma."""
    loop_id = ctx.loop.agent
    lemma = choice.lemma or {}
    if choice.buffered:
        claimed = state.buffer.claim_id(loop_id, lemma['id'])
        if claimed is None:
            ctx.ui.log(f"{lemma['id']} is no longer available; pick another.")
            return None
        lemma = claimed
    if choice.action == 'prove':
        return resolution.pin(lemma, state.conjecture)
    dag = ctx.dag
    verified = _verify_operator_proof(
        ctx, choice, dag, axioms, axiom_ids, dag.suspension().suspended,
        state.conjecture, verifier_sys, state.verbose,
    )
    if verified is None:
        if choice.buffered:
            state.buffer.release_claims(loop_id)
        return None
    lid, node, vh = verified
    with _commit_section(ctx):
        state.add_lemma(lid, node, vh, state.verbose, origin=lemma.get('origin_plan'))
        state.buffer.consume(lid)
    return None


def _run_plan(ctx, state: ParallelState, verbose: bool, steering: Dict[str, str],
              conjecture: str, epoch: int, cancel: Cancel) -> None:
    """A plan task, as the worker runs it: under a scope cancelled by
    either the worker's own (a stop of the run) or the task's, which the
    operator's replan sets (its model call in flight is then abandoned,
    and Cancelled raised), with the scheduler's planning flag cleared
    however the round ends. Only installing a decision consumes the
    pending operator notes."""
    worker_cancel = ctx.loop.cancel
    ctx.loop.cancel = Cancel(worker_cancel, cancel)
    try:
        _plan_round(
            ctx, state, verbose, steering["planner_sys"], conjecture,
            steering["plan_axiom_block"], epoch)
    except Cancelled:
        if worker_cancel is not None and worker_cancel.is_set():
            raise           # the run is stopping, not just this plan
        ctx.ui.log("The operator asked for a new plan; the one being written "
                   "is dropped.", verbose)
    finally:
        ctx.loop.cancel = worker_cancel
        state.end_planning(epoch)


def _run_generate(ctx, state: ParallelState, verbose: bool, steering: Dict[str, str],
                  conjecture: str, needed: int, focus: Optional[int]) -> None:
    """A generate task, as the worker runs it: its reservation goes back
    however the round ends, if the round did not fill it."""
    try:
        _generate_round(ctx, state, verbose, steering["generator_sys"],
                        conjecture, steering["plan_axiom_block"], needed, focus)
    finally:
        state.end_generating(ctx.loop.agent)


def _parallel_worker(
    ctx,
    state: ParallelState,
    loop_id: str,
    loop_index: int,
    verbose: bool,
    conjecture: str,
    prover_sys: str,
    reviser_sys: str,
    axiom_block: str,
    reviser_axiom_block: str,
    axioms: List[Dict[str, Any]],
    verifier_sys: Dict[str, str],
    axiom_ids: Set[str],
    steering: Dict[str, str],
) -> None:
    """One of the N workers: finish the lemma it holds in flight, if any,
    then take task after task from the scheduler (ParallelState.next_task)
    — write a plan, write a batch of candidates, or claim a lemma and run
    the shared proof engine on it — until the worker spends its iteration
    budget, the run resolves, or it is stopped. steering holds the plan and
    generate tasks' prompts: planner_sys, generator_sys and
    plan_axiom_block (the axioms both the planner and the generator are
    shown).

    Loop 0 is the operator's while --mode manual: each lemma it proves is
    picked at the menu (the buffer is the shortlist), and the hotkey still
    toggles it between the menu and automation. The engine's callbacks are
    the loop's share of the shared state: on_round publishes the resumable
    position, on_proof commits a lemma to the DAG, and a lemma that spends
    every prover round joins the shared reject list under its lock."""
    is_manual = lambda: loop_index == 0 and ctx.run.mode == "manual"
    ctx.ui.log(
        f"{loop_id} starts"
        + (" (the manual loop — it asks before each lemma)."
           if is_manual() else " (automatic)."),
        verbose,
    )
    while state.running():
        dag_now = ctx.refresh()
        if not state.running():
            break
        susp_now = dag_now.suspension()
        pending = state.take_in_flight(loop_id)
        if pending is not None:
            # A prover round a previous run cancelled mid-flight: re-run
            # exactly that round. It does not spend a new iteration — the
            # one it started under was already spent — so the resume is
            # checked before the budget: a loop that exhausted its budget
            # still finishes the lemma it died holding.
            uncertified = _committed_uncertified(dag_now, susp_now, pending)
            if uncertified is not None:
                state.set_in_flight(loop_id, None)
                state.buffer.consume(
                    pending["lemma_id"]
                )
                ctx.ui.log(_uncertified_message(ctx, uncertified))
                continue
            if _committed_in_run(dag_now, pending) is not None:
                # The stop landed after the lemma was proved: on_proof had
                # already committed it. Nothing
                # to resume; drop the position and the buffer claim, and go
                # about the next lemma (the spent iteration is spent).
                state.set_in_flight(loop_id, None)
                state.buffer.consume(
                    pending["lemma_id"]
                )
                ctx.ui.log(
                    f"{loop_id}'s in-flight {pending['lemma_id']} is "
                    f"already in the DAG; resuming is moot.",
                    verbose,
                )
                continue
            initial = pending
            fresh_target = None
            ctx.ui.log(
                f"{loop_id} resumes {pending['lemma_id']} at prover round "
                f"{settings_mod.of_limit(pending['attempt'], ctx.settings.max_proof_attempts)}, "
                f"{pending['stage']} step.",
                verbose,
            )
        else:
            if (state.max_iterations >= 0
                    and state.iterations_used(loop_id) >= state.max_iterations):
                ctx.ui.log(
                    f"{loop_id} has spent its budget "
                    f"({state.max_iterations}/{state.max_iterations}).",
                    verbose,
                )
                # The run's stop is sent from the last worker's exit (the
                # thread wrapper in run_parallel), not here: this worker has
                # spent its budget, but a sibling may still be proving the
                # lemma it claimed on its last iteration, and a stop now
                # would kill that engine before its lemma was ever proved.
                # The siblings take the plan and generate tasks from here.
                break
            task = state.next_task(
                loop_id, ctx.loop.code_loop, is_manual(),
                on_wait=lambda: ctx.status(role="waiting for work", lemma="",
                                           attempt=""),
            )
            if task is None:
                break
            kind, payload = task
            if kind == "plan":
                epoch, cancel = payload
                _run_plan(ctx, state, verbose, steering, conjecture, epoch,
                          cancel)
                continue
            if kind == "generate":
                needed, focus = payload
                _run_generate(ctx, state, verbose, steering, conjecture,
                              needed, focus)
                continue
            if kind in ('menu', 'pick'):
                choice = _menu_step(ctx, state, axiom_ids, once=False) if kind == 'menu' else payload
                if choice is None:
                    continue
                fresh_target = _manual_target(ctx, state, choice, axioms, axiom_ids, verifier_sys)
                if fresh_target is None:
                    continue
            else:
                fresh_target = payload
                _log_claim(ctx, loop_id, fresh_target, verbose)
            initial = None
            # The iteration is spent the moment the lemma is claimed: a
            # run cancelled mid-lemma resumes it without
            # charging the budget again.
            state.begin_lemma(loop_id)
        origin = (initial or fresh_target).get('origin_plan')

        def on_proof(
            lid: str, node: Dict[str, Any], verified_hash: Optional[str],
            checks: Sequence[Dict[str, Any]] = (), *, origin=origin,
        ) -> str:
            # The generating plan stays fixed across all proof rounds.
            with _commit_section(ctx):
                return state.add_lemma(lid, node, verified_hash, verbose, checks, origin=origin)
        result = run_proof_loop(
            ctx,
            verbose=verbose,
            conjecture=conjecture,
            prover_sys=prover_sys,
            reviser_sys=reviser_sys,
            axiom_block=axiom_block,
            reviser_axiom_block=reviser_axiom_block,
            axioms=axioms,
            verifier_sys=verifier_sys,
            axiom_ids=axiom_ids,
            initial=initial,
            fresh_target=fresh_target,
            on_round=lambda state_dict, origin=origin: state.set_in_flight(
                loop_id, {**state_dict, 'origin_plan': origin}
            ),
            audit_citations=True,
            on_proof=on_proof,
            get_dag=ctx.refresh,
            toggle_hotkey=lambda: check_mode_toggle(ctx, verbose),
            should_stop=lambda: not state.running(),
        )
        if result["stopped"]:
            # A stop landed mid-round: the engine's last on_round already
            # published the resumable position, and the buffer claim is
            # kept — the lemma is still this loop's to finish.
            state.request_stop()
            break
        # The lemma is settled one way or another: clear the resumable
        # position (the engine's last on_round may still hold it), free the
        # buffer slot the claim occupied, and record the failure where the
        # planner and the other loops can see it. The loop keeps its id
        # from claim to settle, so the slot is freed by it; the rejection
        # records the final statement, which a new or revised statement
        # may have replaced — that is the statement that was actually
        # tried.
        state.set_in_flight(loop_id, None)
        state.buffer.consume(result["lemma_id"])
        state.note_progress(loop_id)
        if result["exhausted"]:
            state.record_rejection(
                result["lemma_id"], result["target"]["statement"]
            )
            ctx.status(event=f"gave up {result['lemma_id']}")
        # A proved lemma is already in the DAG (on_proof committed it, which
        # bumped the version the next re-plan waits on): the worker simply
        # goes for its next task.
        if not state.running():
            break


    # The worker's exit is announced by its thread wrapper (_worker_thread
    # in run_parallel), in a finally, so a crash announces it too.


def run_parallel(ctx, parallel_loops: int, verbose: bool = True) -> Dict[str, Any]:
    """The entry point of proofs run: N workers around one shared DAG.

    Each worker runs the shared proof engine (run_proof_loop) on the
    lemmas it claims; around it are the shared state (ParallelState), the
    buffer that feeds the loops, and the scheduler that hands each worker
    its next task — a plan, a batch of candidates, or a lemma to prove — so
    that the run never has more than N model calls in flight. Loop 0 is the
    operator's while --mode manual. Returns the DAG, so callers running
    with --no-verbose still get a result."""

    conjecture = load_file(ctx.paths.conjecture_file)
    if not conjecture:
        ctx.ui.log(
            f"{ctx.paths.conjecture_file} is empty — write your conjecture there "
            f"first.",
            verbose,
        )
        return ctx.dag

    planner_sys = load_file(ctx.paths.prompt_paths["planner.md"])
    generator_sys = load_file(ctx.paths.prompt_paths["lemma_generator.md"])
    prover_sys = load_file(ctx.paths.prompt_paths["prover.md"])
    # One prompt per verification step; VERIFIER_AGENTS names the three.
    verifier_sys = {name: load_file(ctx.paths.prompt_paths[name]) for name in VERIFIER_AGENTS}
    reviser_sys = load_file(ctx.paths.prompt_paths["reviser.md"])
    empty = [
        name
        for name, text in (
            ("planner.md", planner_sys),
            ("lemma_generator.md", generator_sys),
            ("prover.md", prover_sys),
            *verifier_sys.items(),
            ("reviser.md", reviser_sys),
        )
        if not text
    ]
    if empty:
        ctx.ui.log(f"Missing or empty prompt files: {', '.join(empty)}. Aborting.", verbose)
        return ctx.dag
    try:
        # Its {{if ...}} markers are rendered per round; checked once here.
        reviser_system(reviser_sys, REVISER_ACTIONS)
    except ValueError as e:
        ctx.ui.log(f"{e}. Aborting.", verbose)
        return ctx.dag

    axioms, axiom_block, planner_axiom_block, reviser_axiom_block = (
        _build_axiom_blocks(ctx)
    )
    # The planner and the generator share one block, every axiom in full,
    # framed as what the prover may cite; the prover in each loop gets its
    # own framing of the same list through axiom_block.
    plan_axiom_block = planner_axiom_block
    axiom_ids = {str(a["id"]) for a in axioms}
    loop_ids = [f"loop-{i}" for i in range(parallel_loops)]
    state = ParallelState(ctx, loop_ids, ctx.settings.max_iterations,
                          conjecture, verbose)
    every = ctx.settings.replan_every
    ctx.ui.log(
        f"\n{parallel_loops} worker(s), each planning, "
        f"generating or proving as the run needs; up to {state.batch} "
        f"candidate(s) per generator call, {len(state.buffer)} buffer slots, "
        + (f"up to {ctx.settings.parallel_verifiers} verifier check(s) of a "
           f"proof at once, " if ctx.settings.parallel_verifiers > 1 else "")
        + ("periodic reviews disabled." if every < 0 else
           f"reviewing every {every} result(s) from the active plan."),
        verbose,
    )
    cp, unresumed = load_checkpoint(ctx, loop_ids, verbose)
    # Before anything replaces the file: finished checks of rounds this run
    # will not resume are written now, or they would be lost with it.
    recover_checks(ctx, unresumed)
    if cp is not None:
        recover_checks(ctx, (slot['in_flight'] for slot in cp['loops'].values()), keep_staged=True)
        dropped = state.apply_checkpoint(cp)
        pending = sum(
            1
            for lid in loop_ids
            if (cp["loops"].get(lid) or {}).get("in_flight") is not None
        )
        used = sum(
            (cp["loops"].get(lid) or {}).get("iterations_used", 0)
            for lid in loop_ids
        )
        ctx.ui.log(
            f"Resumed the checkpoint: {used} lemma(s) spent"
            + ("" if ctx.settings.unlimited_iterations()
               else f" of {ctx.settings.max_iterations} each")
            + f", {pending} lemma(s) in flight, {len(cp.get('buffer') or [])} "
            f"in the buffer"
            + (f", and plan {state.plan.id}." if state.plan else ".")
            + (f" {dropped} buffered candidate(s) did not fit this run's "
               f"{len(state.buffer)} slots (a smaller window means smaller "
               f"batches) and were dropped." if dropped else ""),
            verbose,
        )
    elif ctx.run.initial_plan:
        state.feedback.graph = state.plan_store.load()
        state.feedback.active = state.feedback.graph.plans.get(ctx.run.initial_plan)
        if state.plan is None:
            raise RunError(f'No such plan: {ctx.run.initial_plan}')
        ctx.ui.log(f'Active plan {state.plan.id}: {state.plan.title}', verbose)
    try:
        if not state.write_checkpoint():
            raise RunError('Could not save initial planning state')
    except CitationCheckpointError as e:
        report_checkpoint_stop(ctx, e)
        ctx.run.failed = True
        return ctx.dag
    steering = {"planner_sys": planner_sys, "generator_sys": generator_sys,
                "plan_axiom_block": plan_axiom_block}

    # A worker is restarted after a crash. A server context 400 (a
    # mis-sized --ctx-budget) is not a crash — every restart would 400 the
    # same way — and turns into the one loud message plus a stop of the
    # shared state, so the run ends cleanly with its checkpoint intact. A
    # worker that crashes run.max_loop_restarts times in a row without
    # completing a task is given up for the run.
    crashed_out: Set[str] = set()
    crash_lock = threading.Lock()

    def _worker_thread(i: int, lid: str) -> None:
        # Each thread works on its own copy of the context.
        lctx = ctx.for_loop(
            agent=lid,
            code_loop=_may_run_code(ctx, i),
            cancel=ctx.run.cancel.child(),
        )
        restarts = 0
        progress_at_start = state.progress_of(lid)
        try:
            while True:
                try:
                    _parallel_worker(
                        lctx,
                        state, lid, i, verbose, conjecture, prover_sys,
                        reviser_sys, axiom_block, reviser_axiom_block,
                        axioms, verifier_sys, axiom_ids, steering,
                    )
                    return
                except (RunError, CitationCheckpointError) as e:
                    state.stop_on_write_error(f'{lid}: {e}. Stopping; resume from checkpoint.')
                    return
                except CitationCommitError as e:
                    # A batch might be partly on disk. Reconcile against a
                    # fresh load, not a worker restart on the old snapshot.
                    state.stop_on_write_error(
                        f'{lid}: could not publish citation checks: {e}. Stopping; resume from checkpoint.')
                    return
                except streams.StreamError as e:
                    # A stream file this run cannot append to (a record cut
                    # off part-way, a conflict marker): every restart would
                    # fail the same way, after spending its model calls.
                    # The round stays in the checkpoint, to commit on resume
                    # once a person has fixed the file. write_failed: the
                    # shutdown saves the checkpoint without recovering
                    # checks, which would append to the same broken file.
                    state.stop_on_write_error(f"{lid}: {e}. Stopping the run.")
                    return
                except llm.ContextLengthError as e:
                    # A mis-sized window, not a crash: every restart would
                    # 400 the same way.
                    lctx.run.failed = True
                    _fail_context_length(lctx, e, stop=state.request_stop)
                    return
                except llm.TerminalError as e:
                    # A refusal retrying cannot fix (a spent quota, a
                    # rejected key, an unknown model, a rejection nothing
                    # rescued) with nothing to fall back to: every restart
                    # would be refused the same way. A clean stop, with the
                    # round kept for the checkpoint.
                    lctx.run.failed = True
                    _fail_terminal(lctx, e, stop=state.request_stop)
                    return
                except Cancelled:
                    # The run is stopping (its root scope was set): the
                    # worker leaves with its round as last published.
                    return
                except Exception as e:
                    # Logged unconditionally: a crash the operator must see
                    # is not verbose noise.
                    lctx.ui.log(
                        f"{lid} crashed: {type(e).__name__}: {e}\n"
                        + traceback.format_exc().rstrip()
                    )
                    # The bound is on crashes in a row: a worker that
                    # finished a task since its last (re)start was making
                    # progress, so this crash starts the count again.
                    if state.progress_of(lid) > progress_at_start:
                        restarts = 0
                    if not settings_mod.below(restarts, ctx.settings.max_loop_restarts):
                        lctx.ui.log(
                            f"{lid} crashed {restarts + 1} times in a row "
                            f"without finishing a task; giving it "
                            f"up for this run. Its in-flight round stays in "
                            f"the checkpoint for the next run."
                        )
                        with crash_lock:
                            crashed_out.add(lid)
                        return
                    restarts += 1
                    progress_at_start = state.progress_of(lid)
                    # The restart resumes the round the worker last
                    # published (take_in_flight), and its claim with it; any
                    # other claim the crash left behind (claimed, but no
                    # round published yet) goes back to the buffer, or its
                    # slot would stay claimed for the rest of the run.
                    pending = state.take_in_flight(lid)
                    keep = (
                        pending["lemma_id"]
                        if pending is not None else None
                    )
                    released = state.buffer.release_claims(lid, keep=keep)
                    lctx.ui.log(
                        f"{lid}: restart "
                        f"{settings_mod.of_limit(restarts, ctx.settings.max_loop_restarts)} in "
                        f"{LOOP_RESTART_DELAY}s"
                        + (f", resuming {pending['lemma_id']}"
                           if pending is not None else "")
                        + (f"; released {', '.join(released)} to the buffer"
                           if released else "")
                        + "."
                    )
                    if state.stop_event.wait(LOOP_RESTART_DELAY):
                        return
        finally:
            # Every exit path (budget spent, human quit, a stop, an
            # unexpected exception) funnels here: announce this worker is
            # out, and if it was the last, stop the run — nothing more will
            # ever be claimed or added. Without the finally, a worker that
            # crashed would never be counted out and the run would hang at
            # join().
            lctx.ui.done(lid)
            if state.note_loop_exit(lid):
                with crash_lock:
                    all_crashed = len(crashed_out) == len(loop_ids)
                if all_crashed:
                    # No worker ended in the ordinary way: the run stopped
                    # because of its crashes, which proofs run reports by
                    # its exit status as well as in the log.
                    lctx.ui.log("Every worker gave up after repeated crashes; "
                                "stopping the run.")
                    lctx.run.failed = True
                state.request_stop()

    threads = [
        threading.Thread(
            target=_worker_thread,
            args=(i, lid),
            name=f"parallel-{lid}",
            daemon=True,
        )
        for i, lid in enumerate(loop_ids)
    ]
    ctx.run.parallel = state
    menu_thread = None
    try:
        # The DAG may settle the conjecture already (another user's pulled
        # file); after this, every commit is checked as it lands.
        state.check_dag()
        if state.running():
            if ctx.run.hotkey.available and ctx.run.hotkey.menu_key:
                menu_thread = threading.Thread(
                    target=_one_time_menus, args=(ctx.for_loop(agent='menu'), state, axiom_ids),
                    name='one-time-menu', daemon=True,
                )
                menu_thread.start()
            for t in threads:
                t.start()
            # Joined here, on the main thread, which also answers a Ctrl-C
            # (core/interrupts.py: the handler only counts it).
            wait_for_workers(ctx, threads, state)
        # Save before the final workspace reads and lock waits. Once the
        # workers' progress is safe, the first Ctrl-C can interrupt those.
        saved = _save_final_checkpoint(state)
    finally:
        if menu_thread is not None:
            ctx.run.hotkey.menu_requested.set()
            menu_thread.join(timeout=1.0)
        ctx.run.parallel = None
    if ctx.run.sigint_count:
        # SIGINT raced the last worker's exit or the final checkpoint.
        if saved:
            state.flush_interrupted_results()
        raise SystemExit(130)
    if saved and not state.write_failed.is_set():
        _finish_run(state)
    return ctx.dag


def _save_final_checkpoint(state: ParallelState) -> bool:
    try:
        if state.write_checkpoint():
            return True
    except CitationCheckpointError as e:
        report_checkpoint_stop(state.ctx, e)
    state.ctx.run.failed = True
    return False


def _finish_run(state: ParallelState) -> None:
    """Reconcile citation evidence before clearing the saved checkpoint."""
    ctx, conjecture, verbose = state.ctx, state.conjecture, state.verbose
    try:
        ctx.refresh()  # pick up outside changes already on disk
        # A sibling may have received a rejection while the settling loop
        # was asking workers to stop. Never clear it with the checkpoint.
        pending = [slot['in_flight'] for slot in state.loops.values()]
        published = recover_checks(ctx, pending, keep_staged=True)
        dag = ctx.dag
        if any(f and f.get('checks') for f in pending) and _settled(
                ctx, dag, dag.suspension().suspended, conjecture, False):
            # About to discard these parents: publish any staged acceptances too.
            published |= recover_checks(ctx, pending)
            dag = ctx.dag
        state.resolution = _settled(ctx, dag, dag.suspension().suspended, conjecture, verbose)
    except (CitationCommitError, streams.StreamError, OSError) as e:
        state.stop_on_write_error(f'Could not finish the final DAG check: {e}. Resume from checkpoint.')
        return
    if state.feedback.unpublished:
        try:
            with _commit_section(ctx):
                state.publish_results()
                published = True
        except (RunError, streams.StreamError) as e:
            state.stop_on_write_error(f'{e}. Resume from checkpoint.')
            return
    if state.resolution is not None:
        # Nothing is written to the DAG: the settling lemma is the record,
        # and the resolution is recomputed from it (resolution.py).
        with _commit_section(ctx):
            if not discard_checkpoint(ctx):
                ctx.run.failed = True
                return
        ctx.ui.log(
            f"\nConjecture {state.resolution}; the checkpoint is cleared.",
            verbose,
        )
        return
    if published:
        # Mark published receipts and plan results. If interrupted first,
        # resume reconciles them by check ID and lemma ID respectively.
        with _commit_section(ctx):
            if not _save_final_checkpoint(state):
                return
    buffer_snapshot = state.buffer.snapshot()
    ctx.ui.log(
        f"\nRun finished without settling the conjecture: "
        f"the buffer still holds {len(buffer_snapshot)} candidate(s). "
        f"The checkpoint keeps every loop's budget position and in-flight "
        f"round: use --resume {ctx.run_id}{' --independent' if ctx.run.independent else ''} "
        "to continue, or --fresh to restart. The DAG is kept either way.",
        verbose,
    )
