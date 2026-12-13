"""proofs prune: the garbage collector of the append-only files.

A lemma whose refutation still counts — the refutation's hash is the lemma's
current hash, so the proof in the files is the one a verification rejected,
and no repair has replaced it — is wrong as it stands. proofs prune removes
it: every record of it (its original and any reproofs) from the dags/
streams, every certificate of it from the certificates/ streams, and its
refutation files. The lemmas citing it stay, suspended — a lemma citing a
removed one is dangling, and proofs repair DIR --all --dangling (or --lemma
ID, one at a time) re-proves it without what was removed; the lemmas above
come back with it — unless --with-dependents is given, which removes them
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
import hashlib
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
from .dag import Dag, LEMMA, REPROOF, _record_id, _version, dependents, version_of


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



def _digest(rec: Mapping[str, Any]) -> str:
    """A record's identity by content, in place of the record itself (its
    proof text is not kept): earlier rounds move the lines."""
    return hashlib.sha256(json.dumps(rec, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


class _Occurrences:
    """Which record of a stream file is which, across the prune's rewrites.

    A record is known by its line when the prune read the file (its
    occurrence: two identical records are not interchangeable, since the
    load keeps the first record of each version) and its digest. A rewrite
    keeps the records' order, so after one the i-th record left is the
    i-th survivor; each file's survivors are kept here, and every record a
    later rewrite meets is checked against them before anything is
    written."""

    def __init__(self) -> None:
        self.survivors: Dict[Path, List[Tuple[int, Optional[str]]]] = {}

    def drop(self, path: Path, doomed: Dict[int, str]) -> int:
        """Rewrite path without the records at those original lines (each
        with its digest). Returns how many went."""
        prior = self.survivors.get(path)
        kept: List[Tuple[int, Optional[str]]] = []
        position = [0]

        def edit(line: int, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            i = position[0]
            position[0] += 1
            if prior is None:
                original, expected = line, None      # the file as the prune read it
            elif i < len(prior):
                original, expected = prior[i]
            else:
                raise streams.StreamError(path, line, _CHANGED_UNDER_PRUNE)
            digest = None
            if expected is not None or original in doomed:
                digest = _digest(rec)
                if expected is not None and digest != expected:
                    raise streams.StreamError(path, line, _CHANGED_UNDER_PRUNE)
            if original in doomed:
                if digest != doomed[original]:
                    raise streams.StreamError(path, line, _CHANGED_UNDER_PRUNE)
                return None
            kept.append((original, digest or _digest(rec)))
            return rec

        removed = streams.rewrite(path, edit)
        self.survivors[path] = kept
        return removed


_CHANGED_UNDER_PRUNE = ("this stream changed while the prune was rewriting it "
                        "(git does not take the workspace lock); nothing more was "
                        "written to it. Prune again")


def _deletion_order(
    root: Path, recs: List[Tuple[Path, int, str, Dict[str, Any]]],
    at: Tuple[Path, int], current_version: str,
) -> Optional[List[Tuple[Path, int, str]]]:
    """An order to delete every record of one lemma but its current one
    (recs in load order, as (path, line, digest, version node); the
    current one at `at`), returned as (path, line, digest) — the very
    occurrence, as identical records are not interchangeable — such that after each
    deletion the load (_leaves, which keeps the first record of each
    version) still has the current version among its candidates and no
    candidate it did not have before. Deleting a version's only superseder
    first would make that older version a candidate again. None when the
    current record is not at `at`, or no such order is found."""
    from .dag import _leaves
    nodes = recs
    if not any((path, line) == at and version_of(node) == current_version
               for path, line, _rec, node in nodes):
        return None
    chain = _chain_order(nodes, at, current_version)
    if chain is not None:
        return chain

    # Anything else (a version recorded twice, a fork, a circle): check
    # every step against the load itself. The oldest remaining record (one
    # whose superseded version is no longer there) is tried first, which
    # is the safe choice in an ordinary history.
    def candidates(items) -> Set[str]:
        return {version_of(v) for v in _leaves([n for *_, n in items])}

    def oldest_first(items):
        present = {version_of(n) for *_, n in items}
        return sorted(items, key=lambda r: r[3].get("type") == REPROOF
                      and r[3].get("supersedes") in present)

    allowed = candidates(nodes)
    if current_version not in allowed:
        return None
    order: List[Tuple[Path, int, str]] = []
    remaining = nodes
    while len(remaining) > 1:
        for item in oldest_first(remaining):
            if (item[0], item[1]) == at:
                continue
            trial = [r for r in remaining if r is not item]
            got = candidates(trial)
            if current_version in got and got <= allowed:
                order.append((item[0], item[1], item[2]))
                remaining, allowed = trial, got
                break
        else:
            return None
    return order


def _chain_order(nodes, at: Tuple[Path, int],
                 current_version: str) -> Optional[List[Tuple[Path, int, str]]]:
    """The deletion order of a plain history in O(K): every record a version
    of its own, each superseded by at most one reproof, and one path of
    supersedes from a single root to the current record through all of
    them. Root first is then safe at every step: what remains is a chain
    ending at the current version, every other version in it superseded
    by the next, so the current version is the load's one candidate
    throughout. None for any other history (_deletion_order checks each
    step of those against the load)."""
    by_version: Dict[str, Any] = {}
    for item in nodes:
        v = version_of(item[3])
        if v in by_version:
            return None                          # a version recorded twice
        by_version[v] = item

    def target(item) -> Optional[str]:
        node = item[3]
        t = node.get("supersedes")
        if node.get("type") != REPROOF or t == version_of(node) or t not in by_version:
            return None
        return t

    successor: Dict[str, Any] = {}
    roots = []
    for item in nodes:
        t = target(item)
        if t is None:
            roots.append(item)
        elif t in successor:
            return None                          # two versions supersede one: a fork
        else:
            successor[t] = item
    if len(roots) != 1:
        return None
    walk = [roots[0]]
    while len(walk) <= len(nodes):
        nxt = successor.get(version_of(walk[-1][3]))
        if nxt is None:
            break
        walk.append(nxt)
    last = walk[-1]
    if (len(walk) != len(nodes) or (last[0], last[1]) != at
            or version_of(last[3]) != current_version):
        return None
    return [(item[0], item[1], item[2]) for item in walk[:-1]]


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
    with locking.workspace(root, write=True):
        return _prune(ctx, root, with_dependents)


def _prune(ctx: Context, root: Path, with_dependents: bool) -> int:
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

        refuted = {ref['lemma_id'] for _, ref in dag.refutations
                   if refutations.is_counting(ref, dag.hashes.get(ref['lemma_id']))}
        protected = _pending_check_ids(root)

        def certified(lid: str) -> bool:
            return bool(dag.lemmas[lid].get('verified_count'))

        # A lemma with a record in a live run's stream is left for the next
        # prune: that stream may not be rewritten now.
        live_ids: Set[str] = set()
        record_count: Dict[str, int] = {}
        for u, r, _p, _n, rec in streams.records(root / DAGS_DIRNAME):
            if rec.get("type") not in (LEMMA, REPROOF):
                continue
            lid = _record_id(rec)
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
        # Every other record of a compacted or removed lemma goes before its
        # current one, so its current one must be exactly where the DAG
        # says; a lemma whose is not (a file changed since the load) is left
        # for the next prune. The streams are rewritten one at a time, and a
        # prune can stop between any two: every state it can stop in must
        # resolve each lemma as before (_deletion_order), never to an older
        # version (certified, its refutation then stale).
        targets = compact | remove
        # Proof-free, as the DAG keeps them: each record's version node (its
        # hashes and what it supersedes) and a digest to find it again by.
        # No proof text is held past the line it is read from.
        records: Dict[str, List[Tuple[Path, int, str, Dict[str, Any]]]] = {}
        for _u, _r, path, line, rec in streams.records(root / DAGS_DIRNAME):
            lid = _record_id(rec)
            if lid in targets and rec.get("type") in (LEMMA, REPROOF):
                records.setdefault(lid, []).append(
                    (path, line, _digest(rec), _version(rec, path, line, '', '', root, '')))
        moved = set()
        # Each lemma's deletions as steps: a run of consecutive ones in the
        # same file is one rewrite (every prefix of the order is safe, so
        # several at once are too).
        orders: Dict[str, List[Tuple[Path, List[Tuple[int, str]]]]] = {}
        current_files: Set[Path] = set()
        for lid in targets:
            node = dag.lemmas[lid]
            order = _deletion_order(root, records.get(lid, []),
                                    (root / node['file'], node['line']), version_of(node))
            if order is None:
                moved.add(lid)
                continue
            steps: List[Tuple[Path, List[Tuple[int, str]]]] = []
            for path, line, digest in order:
                if steps and steps[-1][0] == path:
                    steps[-1][1].append((line, digest))
                else:
                    steps.append((path, [(line, digest)]))
            orders[lid] = steps
            current_files.add(root / node['file'])
        compact -= moved
        remove -= moved
        rounds = max((len(o) for o in orders.values()), default=0)

        def edit_current(path: Path, line: int, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            # After the rounds, a record of these lemmas is its current one
            # (the lines have moved, so it is known by being left).
            lid = _record_id(rec)
            if rec.get("type") not in (LEMMA, REPROOF) or lid not in orders:
                return rec
            if lid in remove:
                return None
            out = {k: v for k, v in rec.items() if k != "supersedes"}
            out["type"] = LEMMA
            return out

        # Round k takes the k-th step of each lemma's order, at most one per
        # lemma and in one file, so a stop mid-round leaves every lemma in a
        # state _deletion_order checked. Then the current records: a removed
        # lemma just goes (what cites it is suspended), a compacted one
        # loses its supersedes.
        lemma_records = 0
        occurrences = _Occurrences()
        for k in range(rounds):
            doomed: Dict[Path, Dict[int, str]] = {}
            for order in orders.values():
                if k < len(order):
                    path, items = order[k]
                    doomed.setdefault(path, {}).update(items)
            for path, lines in sorted(doomed.items()):
                lemma_records += occurrences.drop(path, lines)
        for path in sorted(current_files):
            if path.exists():
                lemma_records += streams.rewrite(
                    path, lambda line, rec, path=path: edit_current(path, line, rec))
        # A certificate stays only while its hash is its lemma's current
        # hash: one of a removed lemma, of a lemma no stream holds, or of a
        # proof no longer current goes. Of the duplicates that stay (same
        # lemma, hash, verifier, model), the earliest is kept with the count
        # of them all, and the rest go. Live runs' streams are not touched.
        # Judged against the DAG the lemma rewrites left, not the one read
        # before them: removing or compacting one lemma can change which
        # version of another wins (a citation cycle the load settles across
        # lemmas), and a certificate valid for the new winner is kept. Every
        # certificate of a lemma still forked is kept: a fork ranks its
        # certified versions first, so dropping one could move the winner.
        rewritten = Dag.load(ctx)
        left_alone = conflicted | set(rewritten.conflicts)

        def current_cert(rec: Mapping[str, Any]) -> bool:
            lid = certificates.normalized(rec).get("lemma_id")
            if lid not in rewritten.lemmas:
                return False
            if lid in rewritten.forked:
                return True
            h = rewritten.hashes.get(lid)
            return bool(h) and rec.get("hash") == h

        groups: Dict[tuple, List[Tuple[str, int, Path, int, Dict[str, Any]]]] = {}
        stale_certs = 0
        for order, (u, r, path, line, rec) in enumerate(
                streams.records(certificates.dir_for(root))):
            if runs.live(u, r) or rec.get('check_id') in protected or rec.get("type") != certificates.TYPE \
                    or certificates.normalized(rec).get("lemma_id") in left_alone:
                continue
            if not current_cert(rec):
                stale_certs += 1
                continue
            groups.setdefault(certificates.key(rec), []).append(
                (str(rec.get("date") or ""), order, path, line, rec))
        # Merging takes two passes, duplicates deleted first and the total
        # written after: the files are rewritten one at a time, and a prune
        # stopped between them must not leave the total beside the
        # duplicates it counts, for the next prune to count them again. Cut
        # off this way round, a count can only come out low — the lemma is
        # rechecked more often (citation_checks.selected), never less. The
        # record keeping the total is found again by its file and content:
        # the first pass moves its line.
        totals = {}
        duplicates: Set[Tuple[Path, int]] = set()
        for key, members in groups.items():
            if len(members) > 1:
                first = min(members, key=lambda m: m[:2])
                totals[key] = (first[2], first[4], sum(certificates.count(m[4]) for m in members))
                duplicates.update((m[2], m[3]) for m in members if m is not first)
        del groups

        def drop_cert(path: Path, line: int, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            if (rec.get("type") != certificates.TYPE
                    or certificates.normalized(rec).get("lemma_id") in left_alone
                    or rec.get('check_id') in protected):
                return rec
            if not current_cert(rec) or (path, line) in duplicates:
                return None
            return rec

        def count_cert(path: Path, line: int, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            group = totals.get(certificates.key(rec))
            if group and group[:2] == (path, rec):
                merged = {**rec, 'count': group[2]}
                merged.pop('version', None)  # The count can span multiple content versions.
                return merged
            return rec

        _rewrite(certificates.dir_for(root), runs, drop_cert)
        if totals:
            _rewrite(certificates.dir_for(root), runs, count_cert)
        # A refutation goes with its lemma, and once it no longer counts
        # while the lemma's current version is certified: the proof it
        # rejected is not the one in the files any more. Both judged against
        # the DAG the rewrites left, not the one read before them: removing
        # or compacting one lemma can change which version of another wins
        # (a citation cycle the load settles across lemmas), and an
        # objection that counts against the result is never discarded. Nor
        # is one of a fork (its winner can still change), or of a lemma a
        # live run's stream holds a record of (the next prune decides).
        after = Dag.load(ctx)
        refutation_files = stale_refutations = 0
        for path, ref in dag.refutations:
            lid = ref.get("lemma_id")
            if (lid in conflicted or lid in after.conflicts or lid in live_ids
                    or ref.get('check_id') in protected):
                continue
            if lid not in after.lemmas:
                if lid in remove or lid not in dag.lemmas:
                    refutation_files += refutations.dismiss(path, ref)
            elif (lid not in after.forked
                    and not refutations.is_counting(ref, after.hashes.get(lid) or "")
                    and after.lemmas[lid].get('verified_count')):
                stale_refutations += refutations.dismiss(path, ref)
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
        ctx.ui.log(f"Kept {len(moved):,} lemma(s) as they are for now: the "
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
                f"suspended. proofs repair {root.name} --all --dangling "
                f"re-proves those whose proof cites a removed lemma, and the "
                f"rest come back with them (or --lemma ID, one at a time); "
                f"proofs prune --with-dependents removes them instead.")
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
