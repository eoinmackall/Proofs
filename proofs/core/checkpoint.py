"""Runs and their checkpoints: where each loop stopped, so an interrupted
run resumes there instead of re-running what it had finished.

Every command that calls a model is a run, with a run id of its own: 16
random hex digits, drawn when the run starts. A run's directory is local
to the machine and gitignored:

    conjectures/NAME/checkpoints/<user_id>/<run_id>/
        checkpoint.json     the checkpoint (proofs run only)
        run.lock            held by the process running it, for as long
                            as it runs (locking.hold)

The lock is a sidecar rather than the checkpoint file itself because the
checkpoint is replaced whole on every write (temp file, os.replace), and a
lock on the old inode would exclude nobody. Two processes can therefore
never run the same run, while separate runs of one user on one conjecture
go side by side, each with its own checkpoint.

Which run proofs run continues (open_run): with --resume RUN_ID, that run;
with --fresh, a new run with an empty checkpoint; with neither, the user's
most recent run on the conjecture — the newest checkpoint — unless another
process holds it, in which case a new run starts. proofs verify and proofs
repair always start a new run (open_fresh_run), with a lock and no
checkpoint. A run that settles the conjecture deletes its checkpoint, so
the next proofs run starts a new run; any other exit keeps it, with no
loop in flight after a clean one, so the next run starts from its plan.

Every step updates the in-memory checkpoint. ParallelState batches ordinary
changes across all loops for run.checkpoint_interval seconds, but writes
immediately at startup, plan installation, lemma commit, citation checks
and controlled shutdown. This is private, gitignored operational state:

    {"version": 3,
     "loops": {"loop-0": {"in_flight": {...} or null,
                          "iterations_used": n}, ...},
     "rejected_lemmas": [...],
     "planning": {"active_plan", "independent", "unreviewed", "unpublished", ...},
     "buffer": [{"lemma": {...}, "claimed_by": "loop-0" or null}, ...]}

rejected_lemmas is the planner's reject list; planning is local feedback
and a pointer into plans/ (a version-2 plan remains private); buffer
the waiting candidates and which loop has claimed each. Unsupported or
unreadable checkpoints are preserved: explicit resume refuses them, while
implicit resume warns and starts a different run. Every candidate carries
the permanent id it was given when proposed
(core.dag.new_lemma_id); a resumed run reserves all of them, so it never
draws one again. An in-flight record is one loop's lemma:

    lemma_id, target                  the lemma, and its statement as the
                                      reviser last left it
    attempt                           the prover round
    prev_attempt, prev_kind,          what the next prover round is shown:
    prev_statement, review, feedback  the previous attempt, its kind
                                      ("proof", "investigation" or
                                      "partial") and the statement it was
                                      an attempt at; the verifier's
                                      rejection of it; the reviser's
                                      feedback
    new_lemmas                        times the reviser has replaced the
                                      lemma with a new one
    overflows                         rounds of the lemma, since it was
                                      last replaced, that ran out of
                                      context (the prover's call, or a
                                      verifier's with no verdict); see
                                      run.split_after_overflows
    lemmas_relied_on                  the lemma ids the reviser named for
                                      the next prover round: its whole
                                      lemma window ([]: the strategy
                                      chooses)
    attempt_notes                     the log of the lemma's attempts
    last_result                       the prover's latest output, for the
                                      operator to read (no code reads it):
                                      {result, kind ("proof",
                                      "investigation" or "partial"),
                                      statement: the statement it
                                      answered}, or null before the first;
                                      never cleared while the loop runs
    last_code_runs                    the script ids the last result cited
                                      (the carry-over the next prover round
                                      is shown)
    code_dir                          the loop's code directory under the
                                      run's scratch (tools/run_code/files.py)
    stage                             "prove", "verify", "citations" or "revise": the
                                      step the loop resumes at
    result                            the prover's parsed output for this
                                      round (result: its text; status:
                                      "proved", or "other" for a result
                                      reported not proved, which resumes
                                      at the reviser; cited_lemmas,
                                      cited_axioms, code_runs: script
                                      ids), published in memory when
                                      the prover returns
    prover_model                      the model that wrote result, which the
                                      committed lemma names (a resumed run
                                      may use another)
    verdicts                          each finished verifier's verdict:
                                      {agent, decision, justification,
                                       model, requested, hash}, published
                                      together when the check ends

The citations stage keeps the accepted proof's hash and its selected
checks (including an empty selection), their receipt IDs, per-agent
verdicts and completed outcomes until the batch is committed. A check list
that does not validate is not resumed (the loop goes back to "verify"),
but its finished, unwritten results are handed on as abandoned_checks and
written by recovery, so a received rejection is never dropped.

A loop resuming at "verify" runs only the verifiers missing from verdicts,
and at "revise" goes straight to the reviser. A saved verdict counts only
while the hash it checked is the proof's hash now and it came from the
model this run uses (loops.proof); otherwise it is dropped and its
verifier runs again. A certificate is issued at the commit, from the
accepting verdicts.
"""

from __future__ import annotations

import errno
import json
import os
import re
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from ..planning.records import valid_id
from ..planning.state import validate_planning
from . import locking

CHECKPOINTS_DIRNAME = "checkpoints"
CHECKPOINT_FILENAME = "checkpoint.json"
RUN_LOCK_FILENAME = "run.lock"

STAGES = ("prove", "verify", "revise", "citations")


class CitationCheckpointError(OSError):
    """Checkpoint durability is uncertain for a batch of verification evidence."""


def report_checkpoint_stop(ctx, err: CitationCheckpointError) -> None:
    """Stop rather than advance a citation check without a durable snapshot."""
    ctx.ui.log(
        f"{err}. Stopping the run. "
        "Fix the storage problem and re-run to resume from the last saved state.",
        err=True,
    )


class RunError(Exception):
    """The run asked for cannot be run: missing, or running elsewhere."""


class InvalidCheckpoint(RunError):
    """Unsafe to overwrite. Auto-resume may start a different run instead."""


@dataclass
class Run:
    id: str
    dir: Path
    # The descriptor holding run.lock: kept open for the life of the process.
    lock_fd: int
    # Whether this run continues one that has a checkpoint.
    resumed: bool

    @property
    def checkpoint_file(self) -> Path:
        return self.dir / CHECKPOINT_FILENAME


def attach_run(ctx, run: Run, checkpoint: bool = True) -> None:
    """Make run the command's run: its id, its checkpoint (none for verify
    and repair), and the scratch directory its code executions write under
    (scratch/<user_id>/<run_id>/)."""
    ctx.run_id = run.id
    ctx.paths.checkpoint_file = str(run.checkpoint_file) if checkpoint else ""
    if ctx.code.runner is not None:
        ctx.code.runner.scratch_dir = ctx.code.runner.scratch_dir / run.id


def runs_dir(conjecture_root: Path, user_id: str) -> Path:
    return Path(conjecture_root) / CHECKPOINTS_DIRNAME / user_id


def new_run_id() -> str:
    return secrets.token_hex(8)


def _take(directory: Path) -> Optional[int]:
    return locking.hold(directory / RUN_LOCK_FILENAME)


def open_fresh_run(conjecture_root: Path, user_id: str) -> Run:
    """A new run: a new run id, its directory, and its lock."""
    while True:
        run_id = new_run_id()
        directory = runs_dir(conjecture_root, user_id) / run_id
        if directory.exists():
            continue
        directory.mkdir(parents=True)
        fd = _take(directory)
        if fd is not None:
            return Run(run_id, directory, fd, resumed=False)


def open_run(
    conjecture_root: Path,
    user_id: str,
    fresh: bool = False,
    resume: Optional[str] = None,
) -> Run:
    """The run proofs run continues (see the module docstring)."""
    base = runs_dir(conjecture_root, user_id)
    if resume is not None:
        if not re.fullmatch(r'[0-9a-f]{16}', resume):
            raise RunError('--resume requires a 16-digit hexadecimal run ID')
        directory = base / resume
        if not (directory / CHECKPOINT_FILENAME).is_file():
            known = ", ".join(
                d.name for d in sorted(base.iterdir())
                if (d / CHECKPOINT_FILENAME).is_file()
            ) if base.is_dir() else ""
            raise RunError(
                f"there is no run {resume} with a checkpoint in {base}"
                + (f"; the runs with one are {known}" if known else "")
            )
        fd = _take(directory)
        if fd is None:
            raise RunError(
                f"run {resume} is running in another process; it cannot be "
                f"resumed twice"
            )
        return Run(resume, directory, fd, resumed=True)
    if not fresh and base.is_dir():
        with_checkpoint = [
            d for d in base.iterdir()
            if (d / CHECKPOINT_FILENAME).is_file()
        ]
        if with_checkpoint:
            latest = max(
                with_checkpoint,
                key=lambda d: (d / CHECKPOINT_FILENAME).stat().st_mtime,
            )
            fd = _take(latest)
            if fd is not None:
                return Run(latest.name, latest, fd, resumed=True)
    return open_fresh_run(conjecture_root, user_id)


def note_rejection(
    ctx,
    rejected: List[Dict[str, str]], lemma_id: str, statement: str
) -> None:
    """Put a lemma on the reject list, in place: most recent last, an
    earlier entry with the same id or statement replaced, and the list cut
    to the newest run.max_rejected_lemmas."""
    rejected[:] = [
        e for e in rejected
        if e["id"] != lemma_id and e["statement"] != statement
    ]
    rejected.append({"id": lemma_id, "statement": statement})
    excess = len(rejected) - ctx.settings.max_rejected_lemmas
    if excess > 0:
        del rejected[:excess]


def drop_rejection(rejected: List[Dict[str, str]], statement: str) -> None:
    """Take a statement off the reject list, in place: it is proved now.
    By statement, since a rejected lemma proposed again comes back under a
    new id."""
    rejected[:] = [e for e in rejected if e["statement"] != statement]


def clean_rejected(ctx, raw: Any) -> List[Dict[str, str]]:
    """A checkpoint's reject list, validated and cut to the cap. Anything
    that is not an {"id", "statement"} entry is dropped."""
    out: List[Dict[str, str]] = []
    for e in raw if isinstance(raw, list) else []:
        if not isinstance(e, dict):
            continue
        lid = str(e.get("id") or "").strip()
        stmt = str(e.get("statement") or "").strip()
        if lid and stmt:
            note_rejection(ctx, out, lid, stmt)
    return out


def _read(path: str | Path, *, required: bool) -> dict[str, Any] | None:
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError) as e:
        if not required and isinstance(e, FileNotFoundError):
            return None
        raise InvalidCheckpoint(f'Cannot read checkpoint {path}: {e}') from e
    if not isinstance(data, dict) or type(data.get('version')) is not int or data['version'] not in (2, 3):
        raise InvalidCheckpoint(f'Malformed or unsupported checkpoint {path}')
    if data['version'] == 3:
        try:
            validate_planning(data.get('planning'))
        except ValueError as e:
            raise InvalidCheckpoint(f'Invalid checkpoint {path}: {e}') from e
    return data


def start_run(ctx, root: Path, *, fresh: bool, resume: str | None,
              independent: bool, make_dependent: bool) -> Run:
    """Resolve visibility under the run lock. Never overwrite a damaged
    checkpoint or attach its ID to a run with possibly different visibility."""
    run = open_run(root, ctx.user, fresh=fresh, resume=resume)
    ctx.paths.checkpoint_file = str(run.checkpoint_file)
    try:
        configure_planning(ctx, run, independent, make_dependent)
    except InvalidCheckpoint as exc:
        os.close(run.lock_fd)
        if resume is not None:
            raise RunError(f'{exc}. Restore the file or use --fresh for a separate run.') from exc
        ctx.ui.log(f'warning: {exc}. Preserving run {run.id} and starting a new run.', err=True)
        run = open_fresh_run(root, ctx.user)
    except (RunError, CitationCheckpointError):
        os.close(run.lock_fd)
        raise
    attach_run(ctx, run)
    ctx.run.resuming = run.resumed
    return run


def configure_planning(ctx, run: Run, independent: bool, make_dependent: bool) -> None:
    """After taking run.lock, before reading plans. Never infer visibility
    from loop compatibility or silently downgrade a damaged checkpoint."""
    ctx.run.independent = independent
    if not run.resumed:
        return
    data = _read(run.checkpoint_file, required=True)
    planning = data['planning'] if data['version'] == 3 else {'independent': False}
    if not planning['independent']:
        if independent or make_dependent:
            raise RunError(f'run {run.id} is not independent; resume without a visibility flag')
    elif make_dependent:
        planning['independent'] = False
        if not _atomic_write_checkpoint_file(ctx, data):
            raise RunError('could not save the change of plan visibility')
    elif not independent:
        raise RunError(f'run {run.id} is independent; use --resume {run.id} --independent, '
                       f'--resume {run.id} --make-dependent (permanent), or --fresh')


def _reserve_ids(ctx, in_flight: List[Any], rejected: List[Dict[str, str]],
                 candidates: List[Dict[str, Any]]) -> None:
    """Mark every lemma id a resumed checkpoint still holds as handed out
    (ctx.run.issued_ids), so core.dag.new_lemma_id never draws one again."""
    ids = [str(e.get("id") or "") for e in [*rejected, *candidates]]
    for f in in_flight:
        if f is not None:
            ids.append(f["lemma_id"])
    with ctx.run.id_lock:
        ctx.run.issued_ids.update(i for i in ids if i)


def _validate_plan(raw: Any) -> Optional[Dict[str, Any]]:
    """A saved plan, or None: a plan_summary and the planner's priorities
    (strings)."""
    if not isinstance(raw, dict):
        return None
    items = raw.get("priorities")
    if not isinstance(items, list):
        return None
    items = [p for p in items if isinstance(p, str) and p.strip()]
    return {"plan_summary": str(raw.get("plan_summary") or ""), "priorities": items}


def _validate_verdicts(raw: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for v in raw if isinstance(raw, list) else []:
        if not isinstance(v, dict) or not isinstance(v.get("agent"), str):
            continue
        out.append({
            "agent": v["agent"],
            "decision": str(v.get("decision") or ""),
            "justification": str(v.get("justification") or ""),
            "model": str(v.get("model") or ""),
            "requested": str(v.get("requested") or ""),
            "hash": v.get("hash") if isinstance(v.get("hash"), str) else None,
        })
    return out


def flights_in(data: Any) -> Iterator[Dict[str, Any]]:
    """The in-flight records in a checkpoint (also used by prune). A
    version-1 file left by the removed serial run is still read, so prune
    keeps what its in-flight record needs."""
    if not isinstance(data, dict):
        return
    loops = data.get('loops')
    slots = loops.values() if isinstance(loops, dict) else (data,)
    for slot in slots:
        if isinstance(slot, dict) and isinstance(slot.get('in_flight'), dict):
            yield slot['in_flight']


_CHECK_ID = re.compile(r'[0-9a-f]{32}')
_CHECK_KEYS = ('lemma_id', 'hash', 'file', 'check_id')


def _well_formed_check(check: Any) -> bool:
    """The fields every check carries, and that its record would be written from."""
    return (isinstance(check, dict)
            and all(isinstance(check.get(k), str) and check[k] for k in _CHECK_KEYS)
            and bool(_CHECK_ID.fullmatch(check['check_id'])))


def _salvage_checks(raw: Any) -> List[Dict[str, Any]]:
    """The finished, unwritten results in a check list that cannot be
    resumed, each cut down to what its record needs: lemma_id, hash, file,
    check_id, outcome, model, and a rejection's justification. Objections
    are left out, so a salvaged acceptance dismisses no refutation."""
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for check in raw if isinstance(raw, list) else []:
        if (not _well_formed_check(check) or check['check_id'] in seen
                or check.get('published')
                or check.get('outcome') not in ('accepted', 'rejected')
                or not isinstance(check.get('model'), str)
                or (check['outcome'] == 'rejected'
                    and not isinstance(check.get('justification'), str))):
            continue
        seen.add(check['check_id'])
        keys = (*_CHECK_KEYS, 'outcome', 'model') + (
            ('justification',) if check['outcome'] == 'rejected' else ())
        out.append({k: check[k] for k in keys})
    return out


def _validate_checks(raw: Any) -> Optional[List[Dict[str, Any]]]:
    """A selected (possibly empty) queue; None if it must be selected anew."""
    if not isinstance(raw, list):
        return None
    checks: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for check in raw:
        if (not _well_formed_check(check)
                or check['lemma_id'] in seen
                or check.get('outcome') not in (None, 'accepted', 'rejected')
                or not isinstance(check.get('objections', {}), dict)):
            return None
        seen.add(check['lemma_id'])
        if check.get('outcome') and not isinstance(check.get('model'), str):
            return None
        if check.get('outcome') == 'rejected' and not isinstance(check.get('justification'), str):
            return None
        restored = dict(check, verdicts=_validate_verdicts(check.get('verdicts')))
        restored.pop('version', None)  # Don't re-emit a superseded per-check field.
        checks.append(restored)
    return checks


def _validate_in_flight(ctx, raw: Any) -> Optional[Dict[str, Any]]:
    """The in-flight state a resuming loop is handed, or None (see the
    module docstring for the fields). Every field but the lemma, its
    statement and the prover round falls back to "nothing done yet": a
    record without a usable stage resumes at the prover."""
    if not isinstance(raw, dict):
        return None
    lemma_id = str(raw.get("lemma_id") or "")
    target = raw.get("target")
    attempt = raw.get("attempt")
    statement = (
        str(target.get("statement") or "").strip() if isinstance(target, dict) else ""
    )
    if not (
        lemma_id
        and statement
        and isinstance(attempt, int)
        and 1 <= attempt
        and (ctx.settings.max_proof_attempts < 0
             or attempt <= ctx.settings.max_proof_attempts)
    ):
        return None
    stage = raw.get("stage") if raw.get("stage") in STAGES else "prove"
    result = raw.get("result") if isinstance(raw.get("result"), dict) else None
    if result is None:
        stage = "prove"
    checks = _validate_checks(raw.get('checks')) if stage == 'citations' else None
    if stage == 'citations':
        cited = result.get('cited_lemmas')
        if (checks is None or not isinstance(cited, list) or
                not {c['lemma_id'] for c in checks}.issubset(str(lid) for lid in cited)):
            stage, checks = 'verify', None
    # A list that cannot be resumed may still hold finished results nobody
    # wrote; recovery writes them (citation_checks.recover_checks).
    abandoned = _salvage_checks(raw.get('checks')) if checks is None else []
    return {
        **({'checks': checks, 'audit_hash': raw.get('audit_hash')} if checks is not None else {}),
        **({'abandoned_checks': abandoned} if abandoned else {}),
        "lemma_id": lemma_id,
        "origin_plan": raw.get('origin_plan') if valid_id(raw.get('origin_plan')) else None,
        "target": {"id": lemma_id, "statement": statement},
        "attempt": attempt,
        "prev_attempt": str(raw.get("prev_attempt") or ""),
        "prev_kind": str(raw.get("prev_kind") or ""),
        "prev_statement": str(raw.get("prev_statement") or ""),
        "review": str(raw.get("review") or ""),
        "feedback": str(raw.get("feedback") or ""),
        "new_lemmas": (raw.get("new_lemmas")
                       if isinstance(raw.get("new_lemmas"), int)
                       and raw.get("new_lemmas") >= 0 else 0),
        "lemmas_relied_on": [
            i for i in (raw.get("lemmas_relied_on") or []) if isinstance(i, str)
        ],
        "overflows": (raw.get("overflows")
                      if isinstance(raw.get("overflows"), int)
                      and raw.get("overflows") >= 0 else 0),
        "attempt_notes": [
            n for n in (raw.get("attempt_notes") or []) if isinstance(n, str)
        ],
        "last_result": _validate_last_result(raw.get("last_result")),
        "last_code_runs": [
            r for r in (raw.get("last_code_runs") or []) if isinstance(r, str)
        ],
        "code_dir": str(raw.get("code_dir") or ""),
        "stage": stage,
        "result": result,
        "prover_model": str(raw.get("prover_model") or "") if result else "",
        "verdicts": _validate_verdicts(raw.get("verdicts")) if result else [],
    }


def _validate_last_result(raw: Any) -> Optional[Dict[str, str]]:
    """An in-flight record's last_result as the proof loop keeps it, or
    None when it is missing or not that shape."""
    if not isinstance(raw, dict) or not isinstance(raw.get("result"), str):
        return None
    kind = raw.get("kind")
    return {
        "result": raw["result"],
        "kind": kind if kind in ("proof", "investigation", "partial") else "",
        "statement": str(raw.get("statement") or ""),
    }


def _unresumed(raw: Any) -> Optional[Dict[str, Any]]:
    """An in-flight record this run will not resume, cut down to its
    finished, unwritten citation checks ({"lemma_id", "abandoned_checks"},
    as citation_checks.recover_checks takes it), or None when it has none.
    Its scheduling state may be dropped; a verdict it holds must not be."""
    if not isinstance(raw, dict):
        return None
    lemma_id = str(raw.get("lemma_id") or "")
    checks = _salvage_checks(raw.get("checks"))
    return {"lemma_id": lemma_id, "abandoned_checks": checks} if lemma_id and checks else None


def load_checkpoint(
    ctx, loop_ids: List[str], verbose: bool = True
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read versions 2 and 3. Return (checkpoint, rounds not resumed).

    A changed worker count resets loop slots, not run-level planning state:
    per-loop slots are not transferable
    between runs of different shape. The rounds not resumed — every one of
    an ignored checkpoint's, and any whose record is unusable — come back
    as their finished, unwritten citation checks (_unresumed), for the
    caller to write before the file is replaced: a completed rejection is
    evidence, whatever happens to the run's scheduling.
    """
    data = _read(ctx.paths.checkpoint_file, required=ctx.run.resuming)
    if data is None:
        return None, []
    name = os.path.basename(ctx.paths.checkpoint_file)
    planning = (data['planning'] if data['version'] == 3 else
                {'independent': False, 'legacy': _validate_plan(data.get('plan'))})
    if planning['independent'] != ctx.run.independent:
        raise RunError('Checkpoint plan visibility changed; restart the command.')
    # Capture origins before discarding committed slots. The proof stream
    # may be one commit ahead of the last durable checkpoint.
    committed = {}

    def recover(lid, origin):
        if valid_id(origin) and isinstance(lid, str) and lid in ctx.dag.lemmas:
            committed[lid] = origin

    for flight in flights_in(data):
        recover(flight.get('lemma_id'), flight.get('origin_plan'))
    raw_loops = data.get('loops')
    unresumed: List[Dict[str, Any]] = []
    if not isinstance(raw_loops, dict) or set(raw_loops) != set(loop_ids):
        ctx.ui.log(f"Run {ctx.run_id}'s {name} has a different set of loops; "
                   "resetting loop slots but keeping planning state.", verbose)
        unresumed = [u for f in flights_in(data) if (u := _unresumed(f)) is not None]
        raw_loops = {}
    loops: Dict[str, Dict[str, Any]] = {}
    for lid in loop_ids:
        raw = raw_loops.get(lid)
        if not isinstance(raw, dict):
            raw = {}
        in_flight = _validate_in_flight(ctx, raw.get("in_flight"))
        if in_flight is None and raw.get("in_flight") is not None:
            salvaged = _unresumed(raw.get("in_flight"))
            if salvaged is not None:
                unresumed.append(salvaged)
            ctx.ui.log(f"{name} has a malformed in-flight record for {lid}; "
                       f"that loop starts fresh.", verbose)
        iterations_used = raw.get("iterations_used", 0)
        if not isinstance(iterations_used, int) or iterations_used < 0:
            iterations_used = 0
        loops[lid] = {"in_flight": in_flight, "iterations_used": iterations_used}
    buffer = []
    entries = data.get('buffer')
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict) or not isinstance(e.get("lemma"), dict):
            continue
        lemma = e["lemma"]
        if not all(isinstance(lemma.get(k), str) and lemma[k].strip() for k in ('id', 'statement')):
            continue
        if not valid_id(lemma.get('origin_plan')):
            lemma.pop('origin_plan', None)
        if lemma["id"] in ctx.dag.lemmas:
            recover(lemma['id'], lemma.get('origin_plan'))
            continue  # committed before the checkpoint caught up: spent
        claimed = e.get("claimed_by")
        buffer.append({
            "lemma": lemma,
            "claimed_by": claimed if isinstance(claimed, str) and claimed in loops else None,
        })
    out = {
        "loops": loops,
        "rejected_lemmas": clean_rejected(ctx, data.get("rejected_lemmas")),
        'planning': planning, 'committed_origins': committed,
        "buffer": buffer,
    }
    _reserve_ids(ctx, [lp["in_flight"] for lp in loops.values()],
                 out["rejected_lemmas"], [e["lemma"] for e in buffer])
    return out, unresumed


def _sync_parent(path: str) -> None:
    """Make the rename (or deletion) durable where directories can be synced.
    Ignore unsupported operations, not storage errors such as EIO."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    fd = None
    try:
        fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY | os.O_DIRECTORY)
        os.fsync(fd)
    except OSError as exc:
        # Some remote filesystems refuse fsync on a read-only directory
        # descriptor with EBADF. Don't mask a bad open, close or file sync.
        if fd is not None and exc.errno == errno.EBADF:
            return
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
    finally:
        if fd is not None:
            os.close(fd)


def _atomic_write_checkpoint_file(ctx, data: Dict[str, Any]) -> bool:
    """The shared atomic write: temp file beside the checkpoint, then
    os.replace over it. Readers see either the whole old file or the whole
    new one, never a half-written mix. On failure, raise for a citation
    transaction and return False for ordinary progress so it can be retried.

    The temp file is named per writer (pid + thread id), not shared: two
    writers opening one .tmp truncate each other's in-progress dump, and
    the first replace to land would promote the intermixed bytes to the
    checkpoint file itself. With a private tmp, os.replace alone keeps the
    file whole for readers; the run's checkpoint lock (RunState), held by
    the callers that snapshot shared state, is what stops an older
    snapshot from landing over a newer one."""
    path = ctx.paths.checkpoint_file
    if not path:
        return True
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    replaced = False
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
            # On disk before the rename: after a power cut, the replace can
            # otherwise land ahead of the data and leave an empty file — and
            # a citations-stage checkpoint is the record of what to recover.
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        replaced = True
        _sync_parent(path)
        return True
    except OSError as e:
        if replaced:
            message = f"Replaced checkpoint {path}, but directory sync failed: {e}"
        else:
            message = f"Could not write checkpoint {path}: {e}"
            try:
                os.remove(tmp)
            except OSError:
                pass
        if any(f.get('stage') == 'citations' for f in flights_in(data)):
            # This is also the transaction intent: don't call agents or
            # append receipts if recovery wouldn't know their check IDs.
            raise CitationCheckpointError(message) from e
        ctx.ui.log(message, err=True)
        return False


def discard_checkpoint(ctx) -> bool:
    """Remove the resolved run's checkpoint, if present."""
    path = ctx.paths.checkpoint_file
    if not path:
        return True
    try:
        os.remove(path)
    except FileNotFoundError:
        return True
    except OSError as exc:
        ctx.ui.log(f"Could not clear checkpoint {path}: {exc}", err=True)
        return False
    try:
        _sync_parent(path)
    except OSError as exc:
        ctx.ui.log(f"Removed checkpoint {path}, but directory sync failed: {exc}", err=True)
        return False
    return True
