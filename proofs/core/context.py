"""The explicit context every part of a run is handed, in place of module
globals.

One Context per command invocation, made by the entry point (proofs run,
verify, repair, status, prune, export) and passed to whatever needs it.
Its pieces:

    user      the user.id the command acts as
    run_id    the run this command is (core.checkpoint)
    paths     the conjecture's files (Paths), set once the conjecture
              is resolved
    settings  the tunables: flags over the --settings file over the
              defaults (workspace.settings.Settings)
    models    the models the command talks to and the role each serves,
              with what the run has learned about each
              (llm.routing.Models: models.for_role(role)); None for the
              commands that call no model
    code      the run_code machinery, when the command was given --tools
              (Code)
    run       state the whole process shares and mutates: the mode, the
              hotkey, the interrupt bookkeeping, the locks (RunState)
    loop      the calling thread's own state (LoopState): each worker
              thread of proofs run works on its own copy of the Context, made
              by for_loop(), which shares every other piece
    ui        where output goes (ui.plain.PlainUI unless a renderer is
              installed)

The pieces are created as the command needs them: a command that calls no
model never makes Models, one without --tools never fills Code.
"""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Set, Tuple

from ..ui.plain import PlainUI
from ..workspace.settings import Settings
from .cancel import Cancel


@dataclass
class Paths:
    """The conjecture's files, as the run reads and writes them."""

    conjecture_root: str = ""
    conjecture_file: str = ""
    checkpoint_file: str = ""
    comments_file: Optional[Path] = None  # run --comments, never inferred from DIR
    prompt_paths: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_run_paths(cls, paths: Any, checkpoint_file: str = "") -> "Paths":
        """From workspace.resolve()'s RunPaths."""
        return cls(
            conjecture_root=str(paths.root),
            conjecture_file=str(paths.conjecture),
            checkpoint_file=checkpoint_file,
            prompt_paths={name: str(p) for name, p in paths.prompts.items()},
        )


@dataclass
class Code:
    """The run_code machinery (setup_code): empty without --tools."""

    # The runner every run_code call goes through.
    runner: Any = None
    # What makes the run_code tool for each role that is offered it
    # ("prover", "reviser", "verifier"), given the agent's directory
    # (tools/run_code/tool.py: run_code with all but scripts bound).
    tools: Dict[str, Any] = field(default_factory=dict)
    # How many proof loops may run code: code.loops, at most the loops (or
    # parallel verifiers) the command has.
    loops: int = 0
    # The note the prover's task carries on how to cite a computation.
    answer_note: str = ""
    # proofs verify --run-code: re-execute a lemma's scripts first.
    run_code: bool = False


def _null_hotkey() -> Any:
    from ..ui.input import NullHotKey
    return NullHotKey()


@dataclass
class RunState:
    """What the whole process shares and mutates while it runs."""

    # "auto" or "manual"; the hotkey and the menu retarget it mid-run.
    mode: str = "auto"
    # Run-local plan visibility and optional starting strategy (proofs run).
    independent: bool = False
    resuming: bool = False
    initial_plan: Optional[str] = None
    # Set when the run stopped on something a re-run must fix first (a
    # spent quota, a mis-sized context window, a file that cannot be
    # written): proofs run then exits 1 once the checkpoint is saved.
    failed: bool = False
    # The mode toggle (ui.input.HotKey); a listener that never fires
    # until proofs run starts one.
    hotkey: Any = field(default_factory=_null_hotkey)
    # The live ParallelState, or None before proofs run starts its loops
    # (and in verify and repair).
    parallel: Any = None
    # The run's root cancellation scope (core.cancel): every worker's scope
    # is a child of it, so setting it — on a stop, or Ctrl-C — abandons the
    # model calls, waits and scripts in flight on every worker thread.
    cancel: Cancel = field(default_factory=Cancel)
    # The interrupt bookkeeping (core.interrupts): Ctrl-Cs counted by the
    # signal handler, which does nothing else for proofs run; the main
    # thread acts on them (interrupts.wait_for_workers).
    sigint_count: int = 0
    # The worker threads waiting on the operator at the manual menu (by
    # thread name): no cancel reaches a read of the terminal, so a
    # shutdown does not wait for them (interrupts.shutdown).
    at_menu: Set[str] = field(default_factory=set)
    commit_cond: threading.Condition = field(default_factory=threading.Condition)
    commits_in_progress: int = 0
    sigint_pending: bool = False
    deferred_interrupt: Any = None
    # Latest complete snapshot and its proof-free stream index. A verify
    # or repair walk fixes its dependency order before starting workers.
    dag: Any = None
    stream_index: Any = None
    # Bumped each time a new snapshot is installed, from any source.
    snapshot_number: int = 0
    fixed_walk: Set[str] = field(default_factory=set)
    # Lemmas of that walk an outside change moved while it ran: skipped.
    # Replaced, never changed in place, so it can be read without the lock.
    walk_changed: Set[str] = field(default_factory=set)
    # Whether the walk also skips what stands on a changed lemma (verify
    # --uncertified, repair: refresh.walk_blocked), and that test's cache.
    walk_dependents: bool = False
    walk_blocked_cache: Any = None
    # What that walk knew to be blocked when it started (and so may be
    # cited by what it settles: refresh.unusable_citation).
    walk_known_blocked: frozenset = frozenset()
    # The search index over the DAG's statements (tools/search_lemmas),
    # started the first time search_lemmas is offered and kept up to date
    # by the commits; None until then.
    search_index: Any = None
    # Proof text is read from disk only on demand. The first search builds
    # the index; subsequent searches reconcile it to the caller's snapshot.
    proof_index: Any = None
    proof_index_lock: Any = field(default_factory=threading.Lock)
    # Whether the conjecture's library can be searched (tools/search_library),
    # looked up the first time an agent could be offered it; None until then.
    library: Any = None
    # The once-a-run notes already given (by what each is about), under
    # said_lock: workers on several threads give them.
    said: Set[str] = field(default_factory=set)
    said_lock: Any = field(default_factory=threading.Lock)
    # The run's stream writers, by kind (core.dag.writer), and every lemma id
    # the run has handed out (core.dag.new_lemma_id), committed or not.
    writers: Dict[str, Any] = field(default_factory=dict)
    # Under writers_lock: two threads asking for a new kind at once must
    # get one Writer, whose lock is what keeps their appends apart.
    writers_lock: Any = field(default_factory=threading.Lock)
    issued_ids: Set[str] = field(default_factory=set)
    id_lock: Any = field(default_factory=threading.Lock)
    # The DAG lock (commits, one at a time) and the checkpoint lock (see core.dag and
    # core.checkpoint).
    dag_lock: Any = field(default_factory=threading.Lock)
    checkpoint_lock: Any = field(default_factory=threading.Lock)


@dataclass
class LoopState:
    """The calling thread's own state."""

    # The agent this thread is, as the status board names its row: "main"
    # for verify or repair; "loop-N" for the workers of proofs run.
    agent: str = "main"
    # Whether this thread's loop may run code (the first code.loops loops
    # of proofs run).
    code_loop: bool = True
    # The code directory of the proof loop this thread is running
    # (tools/run_code/files.py); None outside one.
    code_dir: Optional[Path] = None
    # The lemma window this thread's agents are shown (loops/strategies.py,
    # Window), chosen when its planner or prover starts; and _fit_prompt's
    # smaller sizes for its parts while it rebuilds a prompt too large for
    # the context window.
    window: Any = None
    window_override: Optional[Tuple[int, ...]] = None
    # The thread's cancellation scope (core.cancel.Cancel): a worker's of
    # proofs run (a child of RunState.cancel), narrowed for a plan task
    # (the operator's replan sets it) and for each verifier thread of a
    # parallel verification (fan_out, once its verdict is in). Once set,
    # the thread's model call in flight is abandoned and its next check
    # raises Cancelled. None on the main thread of verify and repair,
    # where Ctrl-C reaches the call directly.
    cancel: Any = None
    # Model fallback (--with-fallback, loops/reasoning.py): the roles this
    # thread's calls are pinned to another model for, by role — a call
    # failed over, or a verification check restarted on the fallback
    # (fan_out hands a check's pins to its verifier threads); the model
    # that served each role's latest answer, which is the one its record
    # names; and how to fit each role's prompt again for another model's
    # window (prompts._fit_prompt): (the prompt it fitted, a refit).
    pinned: Dict[str, Any] = field(default_factory=dict)
    served: Dict[str, Any] = field(default_factory=dict)
    fitted: Dict[str, Any] = field(default_factory=dict)
    # How to build a role's fitted prompt again with only given lemmas in
    # its lemma window (prompts._fit_prompt; for the prover alone): (the
    # prompt it fitted, a rebuild taking the lemma ids). A compaction
    # continuation uses it to show only the lemmas its summary relies on.
    rebuild_with_lemmas: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Context:
    user: str = ""
    # The run this command is (core.checkpoint): its id names the run's
    # directory, checkpoint and scratch. Empty for the commands that call
    # no model.
    run_id: str = ""
    paths: Paths = field(default_factory=Paths)
    settings: Settings = field(default_factory=Settings)
    models: Any = None
    code: Code = field(default_factory=Code)
    run: RunState = field(default_factory=RunState)
    loop: LoopState = field(default_factory=LoopState)
    ui: Any = field(default_factory=PlainUI)

    @property
    def dag(self) -> Any:
        """Cheap snapshot access. Only writers need a live stream index."""
        if self.run.dag is None:
            if self.run_id:
                return self.refresh()
            from .dag import Dag
            self.run.dag = Dag.load(self)
        return self.run.dag

    def refresh(self) -> Any:
        from .refresh import refresh
        return refresh(self)

    def status(self, **fields: str) -> None:
        """Update this thread's row on the status board (ui.status): role,
        lemma, attempt, event."""
        self.ui.status(self.loop.agent, **fields)

    def for_loop(self, **loop_fields: Any) -> "Context":
        """A copy for one thread: its own LoopState, every other piece
        shared."""
        clone = copy.copy(self)
        clone.loop = LoopState(**loop_fields)
        return clone
