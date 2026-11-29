"""proofs prune: the garbage collector of the append-only files.

A lemma whose refutation still counts — the refutation's hash is the lemma's
current hash, so the proof in the files is the one a verification rejected,
and no repair has replaced it — is wrong as it stands. proofs prune removes
it: every record of it (its original and any reproofs) from the dags/
streams, every certificate of it from the certificates/ streams, and its
refutation files. The lemmas citing it stay, suspended — proofs repair can
still revive them — unless --with-dependents is given, which removes them
too, transitively. The computations/ streams and code/ are left alone.

Prune also compacts what it keeps. A lemma repaired one or more times has
its current version — a reproof, possibly in another run's stream —
rewritten in place, in the same file and line, as a plain lemma record
with no "supersedes", and every other version of it (the original, the
reproofs between, the losers of a fork) is deleted. The stream header of
that file still records who wrote the proof. And every certificate whose
hash is not the current hash of its lemma is deleted: it covers a proof
that is no longer in the files, or a lemma that is gone.

Prune is the one writer that rewrites a stream (streams.rewrite), and it
never touches a stream a live run is appending to: a run whose lock is held
on this machine (core/checkpoint.py) is skipped, and so is any lemma with a
record in one of its streams — it is neither removed nor compacted. The next prune, once the run has ended,
finishes the job. Every other run on this machine has its lock held by the
prune from before it reads the DAG until it is done (_Runs), so none can
resume part-way through and append to a stream the prune planned from; a
proofs run started meanwhile starts a fresh run, and --resume of a held
run is refused as running. A run on another machine holds no lock here; if it
appends to a stream this prune rewrote, git reports a conflict in that
file, resolved by hand (keep every record line both sides have).

Prune also clears the machine's scratch: everything under scratch/ except a
live run's, and, for a run that is not live, the code directories its
checkpoint's in-flight loops will resume in (tools/run_code/files.py).
Nothing is kept by age. The run directories under checkpoints/ with nothing to resume go too.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from ..workspace import layout as workspace
from . import certificates, locking, refutations, streams
from .checkpoint import CHECKPOINT_FILENAME, CHECKPOINTS_DIRNAME, RUN_LOCK_FILENAME, flights_in
from .context import Context
from .dag import DIR_NAME as DAGS_DIRNAME
from .dag import LEMMA, REPROOF, dependents


def live_runs(root: Path) -> Set[Tuple[str, str]]:
    """The (user_id, run_id) of every run a process on this machine is
    running now: its run lock is held."""
    out: Set[Tuple[str, str]] = set()
    for user_id, run_id, directory in streams.run_dirs(root / CHECKPOINTS_DIRNAME):
        if locking.is_held(directory / RUN_LOCK_FILENAME):
            out.add((user_id, run_id))
    return out


class _Runs:
    """Which runs prune must leave alone, fixed for the whole prune.

    Prune takes the run lock of every run on this machine that is not
    running (hold) before it reads anything, and keeps them until it is
    done: none of those runs can resume and append while the prune plans
    and rewrites, so what it read is what it rewrites. The runs whose lock
    it could not take (or could not try: a file it cannot open, or too
    many open) are live, and left alone.

    It also notes which runs have streams at all (known), before the DAG
    is read. A run that appears after that is one whose records the prune
    never read — a new run, started and perhaps already finished while the
    prune worked — and is live too, whatever its lock says now: rewritten
    from a snapshot without its lemmas, its certificates would read as
    stale and be deleted. A run with no directory under checkpoints/ here
    (another machine's, pulled) has no lock, and is not live."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.held: Dict[Tuple[str, str], int] = {}
        self.running: Set[Tuple[str, str]] = set()
        # Runs whose lock could not even be tried (an OSError: permissions,
        # or too many files open at once): left alone like a live run.
        self.untried: List[str] = []
        self.known: Set[Tuple[str, str]] = {
            (u, r) for base in (root / DAGS_DIRNAME, certificates.dir_for(root))
            for u, r, _d in streams.run_dirs(base)
        }
        for user_id, run_id, directory in streams.run_dirs(root / CHECKPOINTS_DIRNAME):
            try:
                fd = locking.hold(directory / RUN_LOCK_FILENAME)
            except OSError as e:
                self.untried.append(f"{user_id}/{run_id} ({e.strerror or e})")
                fd = None
            if fd is None:
                self.running.add((user_id, run_id))
            else:
                self.held[(user_id, run_id)] = fd

    def live(self, user_id: str, run_id: str) -> bool:
        """Whether the run's streams are off limits: running, or never read."""
        key = (user_id, run_id)
        return key not in self.known or key in self.running

    def busy(self, user_id: str, run_id: str) -> bool:
        """Whether the run's local directories (its scratch, its directory
        under checkpoints/) may be in use: not held here, and running —
        when the prune started, or now (one started since)."""
        key = (user_id, run_id)
        if key in self.held:
            return False
        return key in self.running or locking.is_held(
            self.root / CHECKPOINTS_DIRNAME / user_id / run_id / RUN_LOCK_FILENAME)

    def release(self) -> None:
        for fd in self.held.values():
            os.close(fd)
        self.held.clear()


def _pending_check_ids(root: Path) -> Set[str]:
    """Do not compact away the receipt of an interrupted citation batch."""
    protected = set()
    for _, _, directory in streams.run_dirs(root / CHECKPOINTS_DIRNAME):
        try:
            data = json.loads((directory / CHECKPOINT_FILENAME).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        for flight in flights_in(data):
            if isinstance(flight.get('checks'), list):
                protected.update(c['check_id'] for c in flight['checks'] if
                                 isinstance(c, dict) and isinstance(c.get('check_id'), str))
    return protected


def _needed_scratch(checkpoint: Path) -> Set[str]:
    """The code directories a run's checkpoint still needs: each in-flight
    loop's (a version-1 file the removed serial run left is read too)."""
    try:
        data = json.loads(checkpoint.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    flights: List[Any] = []
    if isinstance(data, dict):
        flights.append(data.get("in_flight"))
        for loop in (data.get("loops") or {}).values():
            if isinstance(loop, dict):
                flights.append(loop.get("in_flight"))
    out: Set[str] = set()
    for f in flights:
        name = f.get("code_dir") if isinstance(f, dict) else None
        if isinstance(name, str) and name.strip():
            out.add(name.strip())
    return out


def _clear_scratch(root: Path, runs: _Runs) -> Tuple[int, int]:
    """Remove the scratch a run no longer needs (see the module
    docstring). Returns (code directories removed, run directories
    removed)."""
    removed_dirs = removed_runs = 0
    for user_id, run_id, directory in streams.run_dirs(root / workspace.SCRATCH_DIRNAME):
        if runs.busy(user_id, run_id):
            continue
        keep = _needed_scratch(
            root / CHECKPOINTS_DIRNAME / user_id / run_id / CHECKPOINT_FILENAME)
        if not keep:
            shutil.rmtree(directory, ignore_errors=True)
            removed_runs += 1
            continue
        for d in directory.iterdir():
            if d.name in keep:
                continue
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
            else:
                d.unlink()
            removed_dirs += 1
    return removed_dirs, removed_runs


def _clear_runs(root: Path, runs: _Runs) -> int:
    """Remove the run directories under checkpoints/ that hold nothing to
    resume — no checkpoint (a verify or repair, or a settled run) — and no
    live run. Returns how many went."""
    removed = 0
    for user_id, run_id, directory in streams.run_dirs(root / CHECKPOINTS_DIRNAME):
        if (directory / CHECKPOINT_FILENAME).exists() or runs.busy(user_id, run_id):
            continue
        shutil.rmtree(directory, ignore_errors=True)
        removed += 1
    return removed


def _rewrite(base: Path, runs: _Runs, edit) -> int:
    """Rewrite every stream under base that is not a live run's through
    edit(path, line, record) (see streams.rewrite). Returns how many records
    went."""
    removed = 0
    for user_id, run_id, directory in streams.run_dirs(base):
        if runs.live(user_id, run_id):
            continue
        for path in streams.stream_files(directory):
            removed += streams.rewrite(
                path, lambda line, rec, path=path: edit(path, line, rec))
    return removed


def _dependents_through(dag: Any, start: Set[str], kept: Set[str]) -> Tuple[Set[str], Set[str]]:
    """(the lemmas standing on start, directly or transitively, through no
    lemma of kept; the lemmas of kept the walk reached and stopped at)."""
    cited_by = dag.cited_by_map()
    found: Set[str] = set()
    blocked: Set[str] = set()
    queue = list(start)
    while queue:
        for dep in cited_by.get(queue.pop(), ()):
            if dep in kept:
                blocked.add(dep)
            elif dep not in found and dep not in start:
                found.add(dep)
                queue.append(dep)
    return found, blocked


def prune_entry(
    *,
    dir: str,
    user_id: str,
    parser: argparse.ArgumentParser,
    with_dependents: bool = False,
) -> int:
    """proofs prune NAME [--with-dependents] (see the module docstring).
    No model is involved. Returns the exit code: 0 when the prune ran
    (including a no-op), 1 when a file could not be read or rewritten."""
    ctx = Context(user=user_id)
    try:
        paths = workspace.resolve(dir)
    except workspace.ConjectureNotFound as e:
        parser.error(str(e))
    ctx.paths.conjecture_root = str(paths.root)
    ctx.ui.log(workspace.describe(paths))
    root = Path(paths.root)
    # Before the DAG is read: the runs held here cannot append while the
    # prune works from what it read (see _Runs).
    try:
        runs = _Runs(root)
    except OSError as e:
        ctx.ui.log(f"Could not read the runs under {root}: {e}")
        return 1
    if runs.untried:
        ctx.ui.log(f"Could not take the lock of {len(runs.untried):,} run(s) on this "
                   f"machine (e.g. {runs.untried[0]}); their streams are left "
                   f"alone, as a running run's are.")
    try:
        dag = ctx.dag

        refuted = {
            lid for lid in dag.lemmas
            if dag.hashes.get(lid) is not None and any(
                refutations.is_counting(ref, dag.hashes[lid])
                for _path, ref in dag.refutations_for(lid)
            )
        }
        protected = _pending_check_ids(root)

        def certified(lid: str) -> bool:
            h = dag.hashes.get(lid)
            return bool(h) and any(
                c.get("lemma_id") == lid and certificates.is_valid(c, h)
                for c in dag.certificates
            )

        # A lemma with a record in a live run's stream is left for the next
        # prune: that stream may not be rewritten now.
        live_ids: Set[str] = set()
        record_count: Dict[str, int] = {}
        for u, r, _p, _n, rec in streams.records(root / DAGS_DIRNAME):
            if rec.get("type") not in (LEMMA, REPROOF):
                continue
            lid = str(rec.get("id") or "")
            record_count[lid] = record_count.get(lid, 0) + 1
            if runs.live(u, r):
                live_ids.add(lid)
        # Lemmas this prune leaves whatever else holds of them: one whose
        # versions state different things (a person's to settle; its
        # certificates and refutations are left too), one a citation check
        # in a checkpoint is still deciding, and one in a live run's stream.
        conflicted = set(dag.conflicts)
        pending = {r['lemma_id'] for _, r in dag.refutations if r.get('check_id') in protected}
        kept = conflicted | pending | live_ids
        remove = refuted - kept
        held = refuted & kept
        if with_dependents:
            # A lemma citing one an earlier prune removed (an id no stream
            # holds) depends on a removed lemma all the same. Only what
            # stands on a lemma that goes is removed: a kept lemma keeps
            # the lemmas citing it, and the walk does not pass through it.
            gone = {
                c for node in dag.lemmas.values()
                for c in node.get("cited_lemmas", []) if c not in dag.lemmas
            }
            deps, blocked = _dependents_through(dag, remove | gone, kept)
            remove |= deps
            held |= blocked
        in_live = held & live_ids
        # What compaction rewrites: every lemma kept with more than its one
        # record, or whose one record is a reproof (its original gone) —
        # but a fork only once the version it keeps is certified.
        compact = {
            lid for lid, node in dag.lemmas.items()
            if lid not in remove and lid not in live_ids and lid not in conflicted
            and (record_count.get(lid, 0) > 1 or node.get("type") == REPROOF)
            and (lid not in dag.forked or certified(lid))
        }
        # Every other record of a compacted lemma goes, so its current one
        # must be exactly where the DAG says; a lemma whose is not (a file
        # changed since the load) is left for the next prune.
        current: Set[Tuple[Path, int]] = set()
        moved: Set[str] = set()
        files: Dict[Path, Dict[int, Dict[str, Any]]] = {}
        for lid in sorted(compact):
            where = ((root / dag.lemmas[lid]["file"]).resolve(), dag.lemmas[lid]["line"])
            if where[0] not in files:
                files[where[0]] = dict(streams.read_file(where[0])[1]) if where[0].exists() else {}
            if str(files[where[0]].get(where[1], {}).get("id") or "") != lid:
                moved.add(lid)
                continue
            current.add(where)
        compact -= moved

        def edit_lemma(path: Path, line: int, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            lid = rec.get("id")
            if rec.get("type") not in (LEMMA, REPROOF) or (lid not in remove and lid not in compact):
                return rec
            if lid in remove:
                return None
            if (path.resolve(), line) not in current:
                return None
            out = {k: v for k, v in rec.items() if k != "supersedes"}
            out["type"] = LEMMA
            return out

        lemma_records = _rewrite(root / DAGS_DIRNAME, runs, edit_lemma)
        # A certificate stays only while its hash is its lemma's current
        # hash: one of a removed lemma, of a lemma no stream holds, or of a
        # proof no longer current goes. Of the duplicates that stay (same
        # lemma, hash, verifier, model), the earliest is kept with the count
        # of them all, and the rest go. Live runs' streams are not touched.
        kept_ids = set(dag.lemmas) - remove

        def current_cert(rec: Mapping[str, Any]) -> bool:
            lid = rec.get("lemma_id")
            return (lid in kept_ids and bool(dag.hashes.get(lid))
                    and rec.get("hash") == dag.hashes[lid])

        groups: Dict[tuple, List[Tuple[str, int, Path, int, Dict[str, Any]]]] = {}
        stale_certs = 0
        for order, (u, r, path, line, rec) in enumerate(
                streams.records(certificates.dir_for(root))):
            if runs.live(u, r) or rec.get('check_id') in protected or rec.get("type") != certificates.TYPE \
                    or rec.get("lemma_id") in conflicted:
                continue
            if not current_cert(rec):
                stale_certs += 1
                continue
            groups.setdefault(certificates.key(rec), []).append(
                (str(rec.get("date") or ""), order, path.resolve(), line, rec))
        # Merging takes two passes, duplicates deleted first and the total
        # written after: the files are rewritten one at a time, and a prune
        # stopped between them must not leave the total beside the
        # duplicates it counts, for the next prune to count them again. Cut
        # off this way round, a count can only come out low — the lemma is
        # rechecked more often (citation_checks.selected), never less. The
        # record keeping the total is found again by its file and content:
        # the first pass moves its line.
        totals: Dict[Path, List[Tuple[Dict[str, Any], int]]] = {}
        duplicates: Set[Tuple[Path, int]] = set()
        for members in groups.values():
            first, *rest = sorted(members, key=lambda m: m[:2])
            if rest:
                totals.setdefault(first[2], []).append(
                    (first[4], sum(certificates.count(m[4]) for m in members)))
            duplicates |= {(m[2], m[3]) for m in rest}

        def drop_cert(path: Path, line: int, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            if (rec.get("type") != certificates.TYPE or rec.get("lemma_id") in conflicted
                    or rec.get('check_id') in protected):
                return rec
            if not current_cert(rec) or (path.resolve(), line) in duplicates:
                return None
            return rec

        def count_cert(path: Path, line: int, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            for first, total in totals.get(path.resolve(), ()):
                if rec == first and total != certificates.count(rec):
                    return {**rec, "count": total}
            return rec

        _rewrite(certificates.dir_for(root), runs, drop_cert)
        _rewrite(certificates.dir_for(root), runs, count_cert)
        # A refutation goes with its lemma, and once it no longer counts
        # while the lemma's current version is certified: the proof it
        # rejected is not the one in the files any more.
        refutation_files = stale_refutations = 0
        for path, ref in dag.refutations:
            lid = ref.get("lemma_id")
            if lid in conflicted or lid in in_live or ref.get('check_id') in protected:
                continue
            if lid in remove or lid not in dag.lemmas:
                refutations.delete(path)
                refutation_files += 1
            elif (not refutations.is_counting(ref, dag.hashes.get(lid) or "")
                    and certified(lid)):
                refutations.delete(path)
                stale_refutations += 1
        scratch_dirs, scratch_runs = _clear_scratch(root, runs)
        _clear_runs(root, runs)
    except (OSError, streams.StreamError) as e:
        ctx.ui.log(f"Could not read or rewrite the conjecture's files: {e}")
        return 1
    finally:
        runs.release()

    # Counts, never lists of ids: a prune can touch tens of thousands of
    # lemmas. A fork left alone is the one case a person must act on, so
    # one of them is named with where its versions are.
    if moved:
        ctx.ui.log(f"Kept {len(moved):,} lemma(s) uncompacted for now: the "
                   f"current version is not where the DAG read it. Prune again.")
    if in_live:
        ctx.ui.log(f"Kept {len(in_live):,} lemma(s) for now: a run on this "
                   f"machine is writing to a stream that holds them. Prune "
                   f"again once it has ended.")
    if not with_dependents and remove:
        left = dependents(dag, remove) - remove
        if left:
            ctx.ui.log(
                f"{len(left):,} lemma(s) citing what was removed stay, "
                f"suspended (proofs repair can revive them; --with-dependents "
                f"removes them).")
    if conflicted:
        first = min(conflicted)
        ctx.ui.log(f"Left {len(conflicted):,} lemma(s) alone: their versions "
                   f"state different things; delete all but one version of "
                   f"each by hand (e.g. {first}: "
                   f"{', '.join(dag.conflicts[first])}).")
    merged = len(duplicates)
    did = (remove or compact or stale_certs or merged or refutation_files
           or stale_refutations or scratch_runs or scratch_dirs)
    ctx.ui.log(
        f"Pruned {len(remove):,} lemma(s) ({len(remove & refuted):,} whose "
        f"refutation counts, {len(remove - refuted):,} depending on a removed "
        f"lemma) and compacted {len(compact):,} "
        f"({lemma_records} record(s) removed); removed {stale_certs} stale "
        f"certificate(s) and merged {merged} duplicate(s); removed "
        f"{refutation_files} refutation file(s) with their lemmas and "
        f"{stale_refutations} stale; cleared {scratch_runs} scratch run(s) "
        f"and {scratch_dirs} code director(ies)."
        if did else "Nothing to prune."
    )
    return 0
