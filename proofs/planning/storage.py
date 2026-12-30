"""Run-owned planning streams, indexed only at planning boundaries.

Foreign strategies are optional research notes. Damage to our own stream is
fatal; never append past it. The proof refresh index sees none of these files.
"""
from __future__ import annotations

import threading
import warnings
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..core import locking, streams
from .graph import PlanGraph
from .records import VERSION, Annotation, Obstruction, Plan, annotation, strings, valid_id

DIR_NAME = 'plans'
_Row = tuple[Plan, str] | tuple[str, tuple[str, ...]] | Annotation


@dataclass
class _File:
    stamp: streams.Stamp
    reader: streams.Reader
    rows: list[_Row]


def _parse(row: dict) -> _Row:
    if type(row.get('version')) is not int or row['version'] != VERSION:
        raise ValueError('unsupported plan record version')
    if row.get('type') == 'plan':
        plan = Plan.parse(row)
        if row.get('id') != plan.id:
            raise ValueError('plan content does not match its hash')
        created = row.get('created_at')
        return plan, created if isinstance(created, str) else ''
    if row.get('type') in ('obstruction', 'challenge'):
        note = annotation(row)
        if row.get('id') != note.id:
            raise ValueError('annotation content does not match its hash')
        return note
    if row.get('type') == 'results' and valid_id(row.get('plan_id')):
        if 'lemma_ids' not in row:
            raise ValueError('missing lemma_ids')
        return row['plan_id'], strings(row, 'lemma_ids')
    raise ValueError('invalid plan stream record')


class PlanStore:
    def __init__(self, root: Path, writer: streams.Writer, independent: bool,
                 warn: Callable[[str], None] = warnings.warn):
        self.root, self.writer, self.independent = root, writer, independent
        self._warn = warn
        self._reported: set[str] = set()
        self._lock = threading.Lock()
        self._files: dict[Path, _File] = {}
        self._graph = PlanGraph()

    def _problem(self, exc: streams.StreamError) -> None:
        own = self.writer.directory
        if exc.path == own or exc.path in own.parents or own in exc.path.parents:
            raise exc
        message = str(exc)
        if message not in self._reported:
            self._reported.add(message)
            self._warn(f'Skipping unreadable external planning data: {message}')

    def _paths(self, directory: Path, levels: int):
        try:
            entries = streams.entries(directory)
        except OSError as exc:
            self._problem(streams.StreamError(directory, 0, str(exc)))
            return
        for entry in entries:
            path = Path(entry.path)
            try:
                if levels:
                    if entry.is_dir():
                        yield from self._paths(path, levels - 1)
                elif streams.is_stream_name(entry.name):
                    yield path, streams.stamp_of(entry.stat())
            except OSError as exc:
                self._problem(streams.StreamError(path, 0, str(exc)))

    def _read(self, reader: streams.Reader, old: _File | None) -> list[_Row]:
        rows = []
        for line, _, row in reader.records(old.reader if old else None, on_bad_line=self._problem):
            if row.get('type') == streams.HEADER:
                continue
            try:
                rows.append(_parse(row))
            except ValueError as exc:
                self._problem(streams.StreamError(reader.path, line, str(exc)))
        return rows

    def load(self) -> PlanGraph:
        """Reuse unchanged files; parse and index only new rows on append.
        Replacements and deletions rebuild from the retained per-file rows.
        A reader already using a previous snapshot never sees it change."""
        with locking.workspace(self.root, write=False), self._lock:
            # Independent runs never even list another user's or run's directory.
            paths = (self._paths(self.writer.directory, 0) if self.independent
                     else self._paths(self.root / DIR_NAME, 2))
            files = {}
            additions = []
            rebuild = False
            for path, stamp in paths:
                old = self._files.get(path)
                if old and stamp == old.stamp:
                    files[path] = old
                    continue
                reader = streams.Reader(path)
                try:
                    rows = self._read(reader, old)
                except streams.StreamError as exc:
                    self._problem(exc)
                    continue
                additions.extend(rows)
                if old and reader.extended:
                    rows = old.rows + rows
                elif old:
                    rebuild = True
                files[path] = _File(stamp, reader, rows)
            if rebuild or self._files.keys() - files.keys():
                rebuild = True
                additions = [row for part in files.values() for row in part.rows]
            if rebuild or additions:
                delta = PlanGraph()
                for row in additions:
                    if isinstance(row, Annotation):
                        delta.annotate(row)
                        continue
                    key, value = row
                    if isinstance(key, Plan):
                        delta.add(key, value)
                    else:
                        delta.results[key].update(value)
                self._graph = delta if rebuild else self._graph.merged(delta)
            self._files = files
            return self._graph

    def publish(self, results: dict[str, str], plan: Plan | None = None, model: str = '',
                annotations: tuple[Annotation, ...] = ()) -> None:
        """results maps candidate ID to origin. Replaying an interrupted batch is harmless."""
        if not results and plan is None and not annotations:
            return
        groups = defaultdict(list)
        for lid, pid in results.items():
            groups[pid].append(lid)
        with locking.workspace(self.root, write=True), self._lock:
            # Shutdown may be the first write after a checkout. Check our
            # stream before appending, without re-inventorying all users.
            for path, stamp in self._paths(self.writer.directory, 0):
                old = self._files.get(path)
                if not old or old.stamp != stamp:
                    self._read(streams.Reader(path), old)
            for pid, ids in groups.items():
                self.writer.append({'type': 'results', 'version': VERSION,
                                    'plan_id': pid, 'lemma_ids': ids})
            metadata = {'version': VERSION, 'created_at': datetime.now(UTC).isoformat(), 'model': model}
            if plan is not None:
                self.writer.append({'type': 'plan', **metadata, **plan.view()})
            for note in annotations:
                kind = 'obstruction' if isinstance(note, Obstruction) else 'challenge'
                self.writer.append({'type': kind, **metadata, **asdict(note)})
