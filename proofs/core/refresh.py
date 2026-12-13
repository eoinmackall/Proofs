"""Reconcile a running command with the conjecture's on-disk streams.

The filesystem, not a second database or a run's own write log, is the
source of truth. One index per command, shared by its workers. The index
retains references to proof-free nodes and certificates by source file so
that even a destructive update can reuse every untouched file. We publish
only complete snapshots, and never advance the index past a failed read.
"""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from .. import axioms
from . import audits, certificates, locking, refutations, streams
from .dag import (
    DIR_NAME, LEMMA, REPROOF, Dag, dependents, load_file, read_versions, version_of,
)

# A checkout can replace a file with one of exactly the same size and mtime.
Stamp = streams.Stamp
_stamp_of = streams.stamp_of


# One Path per file name seen, reused by every inventory: a refresh stats
# every file each time, and building and hashing a fresh Path for each
# (thousands of refutation files) cost far more than the stat itself.
_paths: dict[str, Path] = {}


def _path(name: str) -> Path:
    path = _paths.get(name)
    if path is None:
        path = _paths[name] = Path(name)
    return path


def _indexed(root: Path, path: Path) -> bool:
    """Whether path is a file the index reads (what _inventory covers): a
    dags/ or certificates/ stream file, or a refutation. A publication also
    writes others (computations/ streams, scripts), which are no input to
    the DAG and never ingested."""
    if path.suffix == '.json':
        return path.parent == refutations.dir_for(root)
    return (path.suffix == '.jsonl' and len(path.parents) > 3
            and path.parents[2] in (root / DIR_NAME, certificates.dir_for(root))
            and streams.is_stream_name(path.name))


def _trusted(appends, path: Path, indexed: Stamp | None, now: Stamp | None) -> bool:
    """Whether path's change is exactly this process's own appends to the
    version the index holds (streams.Journal): stamps match end to end."""
    if not appends or path not in appends or indexed is None:
        return False
    before, after, end_on_end = appends[path]
    return end_on_end and before == indexed and after == now


def _stamp_or_none(path: Path) -> Stamp | None:
    try:
        return _stamp_of(os.stat(path))
    except FileNotFoundError:
        return None


def _inventory(root: Path) -> dict[Path, Stamp]:
    """Every input file's stamp, by path. A directory that cannot be
    listed, or a file that cannot be statted, raises (never read as gone);
    only a file that vanished mid-listing is a race (FileNotFoundError,
    which update retries)."""
    files = {}
    for base in (root / DIR_NAME, certificates.dir_for(root)):
        for _, _, directory in streams.run_dirs(base):
            for entry in streams.entries(directory):
                if streams.is_stream_name(entry.name):
                    files[_path(entry.path)] = _stamp_of(entry.stat())
    for entry in streams.entries(refutations.dir_for(root)):
        if entry.name.endswith('.json'):
            files[_path(entry.path)] = _stamp_of(entry.stat())
    for name in (axioms.AXIOMS_FILENAME, axioms.LOCK_FILENAME, 'conjecture.md'):
        path = root / name
        try:
            st = os.stat(path)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            files[path] = _stamp_of(st)
    return files


@dataclass
class _File:
    reader: streams.Reader
    rows: list[dict[str, Any]]


def _read(root: Path, path: Path, old: _File | None, trusted: bool = False) -> _File:
    reader = streams.Reader(path)
    previous = old.reader if old else None
    if path.parents[2] == root / DIR_NAME:
        rows = list(read_versions(root, reader, previous, trusted=trusted))
    else:
        rows = [certificates.normalized(r) for _, _, r in reader.records(previous, trusted=trusted)
                if r.get('type') == certificates.TYPE]
    return _File(reader, rows)


def _incremental(old: Dag, nodes: list[dict], certs: list[dict], local: bool) -> bool:
    # A certificate can change which side of a fork wins. A new statement
    # can even change the hash of a *losing* candidate, absent from citers.
    if old.forked and any(c.get('lemma_id') in old.forked for c in certs):
        return False
    if local and len(nodes) == 1 and nodes[0]['type'] == REPROOF:
        # Removing edges from an acyclic, unambiguous version cannot
        # introduce a cycle. New edges get the full cycle check.
        node = nodes[0]
        previous = old.lemmas.get(node['id'])
        return bool(not old.forked and previous and previous['type'] == LEMMA and old.hashes[node['id']]
                    and set(node['cited_lemmas']) <= set(previous['cited_lemmas'])
                    and node.get('supersedes') == version_of(previous)
                    and version_of(node) != version_of(previous))
    return (len({n['id'] for n in nodes}) == len(nodes)
            and all(n['type'] == LEMMA and n['id'] not in old.lemmas
                    and n['id'] not in old.cited_by_map() and n['id'] not in old.fork_missing
                    for n in nodes))


def _changed_in_walk(old: Dag, dag: Dag, walk: set[str]) -> set[str]:
    """The lemmas of a scheduled walk (verify, repair) that an outside
    change removed, re-versioned, re-hashed or forked: the walk skips
    them (RunState.walk_changed). Pure relocation/compaction is harmless."""
    changed = set()
    for lid in walk:
        node = old.lemmas.get(lid)
        if node is None:
            continue                    # already gone in an earlier refresh
        if (lid not in dag.lemmas or dag.hashes[lid] != old.hashes[lid]
                or (lid in dag.forked) != (lid in old.forked)
                or (node is not dag.lemmas[lid] and version_of(node) != version_of(dag.lemmas[lid]))):
            changed.add(lid)
    return changed


class StreamIndex:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.conjecture = ''
        self.stamps: dict[Path, Stamp] = {}
        self.files: dict[Path, _File] = {}
        # New search entries, or None for a structural rebuild.
        self.added: list[dict] | None = None
        # Walk lemmas the last update found changed from outside.
        self.walk_changed: set[str] = set()

    def _inputs(self, old: Dag | None, changes: set[Path]):
        # The prompts are fixed. A checkout that merely touched the
        # inputs doesn't invalidate them.
        inputs = {p for p in changes if p.parent == self.root}
        if old is not None and not inputs:
            return self.conjecture, old.axioms
        conjecture = load_file(self.root / 'conjecture.md')
        try:
            pinned = axioms.load(self.root)
        except axioms.AxiomsError as exc:
            if old is None:
                raise
            raise streams.StreamError(min(inputs), 0, str(exc)) from exc
        if old is not None and (conjecture != self.conjecture or pinned != old.axioms):
            raise streams.StreamError(min(inputs), 0,
                                      'conjecture or axiom inputs changed; restart the command')
        return conjecture, pinned

    def update(self, old: Dag | None, *, local: bool, fixed_walk: set[str],
               scope: Callable[[Path], bool] | None = None,
               only: set[Path] | None = None,
               inventory: dict[Path, Stamp] | None = None,
               appends: dict[Path, tuple[Stamp, Stamp, bool]] | None = None) -> Dag:
        """Retry a checkout that raced a read. A stable broken stream is
        an error, never a reason to silently keep using a stale DAG.

        scope, when given, limits the update to the files it accepts: a
        change to any other file is left for a later update, as if it had
        not happened yet (publish ingests its own writes apart from an
        outside change that landed at the same moment). only is a scope
        of exactly those files, so that only they are checked again after
        the read. inventory, when given, stands for the first look at the
        files (publish takes one for both of its updates after a write).
        appends (streams.Journal) are this process's own appends: a file
        whose stamp before them is the one indexed, whose stamp now is the
        one after them, appended to end on end, is read past its indexed
        prefix without hashing that prefix again. Any doubt reads it the
        careful way."""
        ref_dir = refutations.dir_for(self.root)
        if only is not None:
            scope = only.__contains__

        def stable(before: dict[Path, Stamp]) -> bool:
            # The files read did not change while they were read.
            if only is not None:
                return all(_stamp_or_none(p) == before.get(p) for p in only)
            return before == _inventory(self.root)

        for attempt in range(3):
            try:
                before = (inventory if inventory is not None and attempt == 0
                          else _inventory(self.root))
                if scope is None:
                    view = before
                else:
                    view = {p: st for p, st in before.items() if scope(p)}
                    view.update((p, st) for p, st in self.stamps.items() if not scope(p))
                if old is not None and view == self.stamps:
                    return old
                changed = {p for p in view if view[p] != self.stamps.get(p)}
                gone = self.stamps.keys() - view.keys()
                try:
                    conjecture, pinned = self._inputs(old, changed | gone)
                    updates = {p: _read(self.root, p, self.files.get(p),
                                        _trusted(appends, p, self.stamps.get(p), view.get(p)))
                               for p in sorted(changed) if p.suffix == '.jsonl'}
                    if old is None:
                        refs = refutations.load_all(self.root)
                    elif any(p.parent == ref_dir for p in changed | gone):
                        refs = refutations.in_order(
                            [(p, r) for p, r in old.refutations if p not in changed and p not in gone]
                            + [(p, refutations.load_checked(p))
                               for p in sorted(changed) if p.parent == ref_dir])
                    else:
                        refs = old.refutations
                except (streams.StreamError, axioms.AxiomsError):
                    if not stable(before):
                        continue
                    raise
                if not stable(before):
                    continue
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise streams.StreamError(self.root, 0, str(exc)) from exc
            break
        else:
            raise streams.StreamError(self.root, 0, 'files keep changing; try again')

        files = {p: f for p, f in self.files.items() if p not in gone}
        rebuild = old is None or any(p in self.files for p in gone)
        nodes, certs = [], []
        for path, part in updates.items():
            target = nodes if path.parents[2] == self.root / DIR_NAME else certs
            target.extend(part.rows)
            if part.reader.extended:
                part.rows = self.files[path].rows + part.rows
            elif path in self.files:
                rebuild = True
            files[path] = part

        # A structural change needs the full resolution rules, once per
        # batch. Reuse proof-free records, never reopen unchanged streams.
        if rebuild or not _incremental(old, nodes, certs, local):
            ordered = sorted(files)
            versions = (row for p in ordered if p.parents[2] == self.root / DIR_NAME
                        for row in files[p].rows)
            lines = [row for p in ordered if p.parents[2] == certificates.dir_for(self.root)
                     for row in files[p].rows]
            dag = Dag.from_records(self.root, pinned, versions, lines, refs, shared=old is not None)
            self.walk_changed = (_changed_in_walk(old, dag, fixed_walk)
                                 if old is not None and fixed_walk and not local else set())
            self.added = None
        else:
            self.walk_changed = set()   # no rebuild: no existing version moved
            evidence = audits.Evidence(certificates=certs)
            if refs is not old.refutations:
                previous, current = dict(old.refutations), dict(refs)
                evidence.dismissed = [p for p in previous if previous[p] != current.get(p)]
                evidence.refutations = [(p, r) for p, r in refs if previous.get(p) != r]
            if not nodes:
                dag = old.with_evidence(evidence)
            elif len(nodes) == 1 and nodes[0]['id'] not in nodes[0]['cited_lemmas']:
                dag = old.with_node(nodes[0], evidence)
            else:
                dag = old.with_additions(nodes, evidence)
            self.added = nodes
            if refs is not old.refutations and dag is not old:
                dag.refutations = refs  # preserve date order, including pulled objections
        self.files, self.stamps, self.conjecture = files, view, conjecture
        return dag


def _update_search(search, old: Dag, dag: Dag, added: list[dict] | None) -> None:
    """Bring the search index up to date with the new snapshot instead of
    discarding it. After a structural rebuild compare every id (lemmas from
    unchanged files are the same objects, so mostly an identity check);
    otherwise only the batch just added. A failed index ignores both."""
    if added is None:
        candidates = dag.lemmas.items()
        for lid in old.lemmas.keys() - dag.lemmas.keys():
            search.remove(lid)
    else:
        candidates = ((node['id'], node) for node in added)
    for lid, node in candidates:
        before = old.lemmas.get(lid)
        if before is not node and (before is None
                                   or before['statement_hash'] != node['statement_hash']):
            search.put(lid, node['statement'])


def _refresh_locked(ctx, *, local: bool = False,
                    scope: Callable[[Path], bool] | None = None,
                    only: set[Path] | None = None,
                    inventory: dict[Path, Stamp] | None = None,
                    appends=None) -> tuple[Dag, Dag | None]:
    """Install the latest snapshot (of the files scope accepts, if given).
    Returns it, and the snapshot it replaced when that change came from
    outside this run (for _announce, which the caller makes once the locks
    are released), else None."""
    run = ctx.run
    old = run.dag
    if run.stream_index is None:
        run.stream_index = StreamIndex(Path(ctx.paths.conjecture_root))
        old = None
    index = run.stream_index
    dag = index.update(old, local=local, fixed_walk=run.fixed_walk, scope=scope,
                       only=only, inventory=inventory, appends=appends)
    if old is dag:
        return dag, None
    # walk_changed before the snapshot (readers take the snapshot first),
    # and both before anything that can fail: the stream index has already
    # consumed these files, so a snapshot not installed now never would be.
    if index.walk_changed - run.walk_changed:
        run.walk_changed = run.walk_changed | index.walk_changed
    run.dag = dag
    run.snapshot_number += 1
    if old is not None and run.search_index is not None:
        try:
            _update_search(run.search_index, old, dag, index.added)
        except Exception as exc:
            # The search index is optional: drop it, and the next use
            # rebuilds it from the snapshot (search_lemmas.run_index).
            run.search_index = None
            ctx.ui.log(f'note: the lemma search index is rebuilt after a failed '
                       f'update ({exc})', err=True)
    return dag, (old if old is not None and not local else None)


def unusable_citation(ctx, dag: Dag, node, *, replacement: bool = False) -> str | None:
    """Under the publication lock: a lemma node cites that is gone or
    suspended in dag (refuted, uncertified or removed from outside
    meanwhile). A result resting on it would be suspended the moment it was
    written. None when every citation is usable.

    A stored proof's existing citations (replacement=False) are checked
    only in a walk that skips what stands on a change (verify --uncertified,
    repair), and not those the walk started out knowing were blocked
    (RunState.walk_known_blocked): proofs repair --lemma may repair a lemma
    whatever it cites. A replacement proof's citations (replacement=True)
    are always checked, with no exemption: its prover could cite only
    lemmas usable at the time, so one suspended now was suspended since."""
    run = ctx.run
    cited = node.get('cited_lemmas') or []
    if not cited or (not replacement and not run.walk_dependents):
        return None
    known = frozenset() if replacement else run.walk_known_blocked
    suspended = dag.suspension()
    for c in cited:
        c = str(c)
        if c not in known and (c not in dag.lemmas or suspended.has(c)):
            return c
    return None


def walk_blocked(ctx, dag: Dag, lemma_id: str) -> bool:
    """Whether the running walk must leave lemma_id alone: an outside
    change moved it, or (verify --uncertified, repair) a lemma it stands
    on, even one the walk already settled. dag is the caller's snapshot,
    taken before this call (see _refresh_locked)."""
    run = ctx.run
    changed = run.walk_changed
    if lemma_id in changed:
        return True
    if not changed or not run.walk_dependents:
        return False
    cached = run.walk_blocked_cache
    if cached is None or cached[0] is not dag or cached[1] is not changed:
        cached = run.walk_blocked_cache = (dag, changed, dependents(dag, changed))
    return lemma_id in cached[2]


def _announce(ctx, replaced: Dag | None, dag: Dag | None) -> None:
    """Tell the run about an outside change: logs, the suspension line and
    the resolution check. Never under the locks, which would make every
    other worker and process wait on it."""
    if replaced is not None and dag is not None and ctx.run.parallel is not None:
        ctx.run.parallel.external_update(replaced, dag)


def refresh(ctx) -> Dag:
    """Refresh at a safe boundary, never halfway through building a prompt.
    Lazy: called only where a worker needs a current snapshot (a new task,
    a proof round, a publish), never on a timer."""
    with ctx.run.dag_lock:
        with locking.workspace(Path(ctx.paths.conjecture_root), write=False):
            dag, replaced = _refresh_locked(ctx)
    _announce(ctx, replaced, dag)
    return dag


@contextmanager
def publish(ctx) -> Iterator[Dag]:
    """Validate against the latest snapshot, write, then ingest exactly
    what landed. Never hold these locks over a verifier or prover call.

    Git doesn't take the workspace lock, so a pull can land while the body
    writes. Only the files the body itself wrote or deleted (the journal,
    streams.note_write) are ingested as local; any other change is ingested
    first, as an outside one, with the walk's change detection."""
    announcements = []
    try:
        with ctx.run.dag_lock, locking.workspace(Path(ctx.paths.conjecture_root), write=True):
            dag, replaced = _refresh_locked(ctx)
            announcements.append((replaced, dag))
            journal = streams.Journal()
            written = journal.written
            token = streams._journal.set(journal)
            try:
                yield dag
            finally:
                streams._journal.reset(token)
            # Of what the body wrote, what the index reads: a computations
            # stream is written too, but is no input to the DAG.
            root = Path(ctx.paths.conjecture_root)
            ingest = {p for p in written if _indexed(root, p)}
            if written:
                # One look at the files for both: outside changes first,
                # then exactly what the body wrote.
                try:
                    seen = _inventory(Path(ctx.paths.conjecture_root))
                except FileNotFoundError:
                    seen = None             # a race: each update looks again
                _, replaced = _refresh_locked(ctx, scope=lambda p: p not in written,
                                              inventory=seen)
                final, _ = _refresh_locked(ctx, local=True, only=ingest, inventory=seen,
                                           appends=journal.appends)
                # Announced with the snapshot the run now has, this commit in it.
                announcements.append((replaced, final))
    except BaseException:
        # An outside change already installed is announced even when the
        # body failed, but never in place of the body's own exception.
        for replaced, dag in announcements:
            try:
                _announce(ctx, replaced, dag)
            except Exception as exc:
                ctx.ui.log(f'Could not report a workspace refresh: {exc}', err=True)
        raise
    for replaced, dag in announcements:
        _announce(ctx, replaced, dag)
