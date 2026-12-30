"""Immutable mathematical content. Publication metadata and results never change an ID."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass

VERSION = 1


def valid_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _text(record: dict, key: str, required: bool = False) -> str:
    value = record.get(key, '')
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f'invalid {key}')
    return value.strip()


def strings(record: dict, key: str) -> tuple[str, ...]:
    values = record.get(key, [])
    if not isinstance(values, list) or not all(isinstance(s, str) and s.strip() for s in values):
        raise ValueError(f'invalid {key}: expected a list of nonempty strings')
    return tuple(s.strip() for s in values)


def _digest(content: dict) -> str:
    canonical = json.dumps({'version': VERSION, **content}, default=asdict,
                           ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class ImportantLemma:
    id: str
    role: str


@dataclass(frozen=True)
class Plan:
    id: str
    parents: tuple[str, ...]
    title: str
    plan_summary: str
    priorities: tuple[str, ...]
    important_lemmas: tuple[ImportantLemma, ...]
    progress: str
    rationale: str
    obstacles: tuple[str, ...]
    alternatives: tuple[str, ...]

    @classmethod
    def parse(cls, raw: dict) -> Plan:
        parents = tuple(sorted(set(strings(raw, 'parents'))))
        if 'parents' not in raw or not all(map(valid_id, parents)):
            raise ValueError('parents must list full plan hashes (or [] for a new root)')
        priorities = strings(raw, 'priorities')
        if not priorities:
            raise ValueError('a plan needs at least one priority')
        important = raw.get('important_lemmas', [])
        if not isinstance(important, list) or not all(isinstance(x, dict) for x in important):
            raise ValueError('invalid important_lemmas')
        lemmas = {}
        for entry in important:
            lid = _text(entry, 'id', True)
            lemmas.setdefault(lid, ImportantLemma(lid, _text(entry, 'role', True)))
        content = {
            'parents': parents, 'title': _text(raw, 'title', True),
            'plan_summary': _text(raw, 'plan_summary', True), 'priorities': priorities,
            'important_lemmas': tuple(lemmas.values()), 'progress': _text(raw, 'progress'),
            'rationale': _text(raw, 'rationale'), 'obstacles': strings(raw, 'obstacles'),
            'alternatives': strings(raw, 'alternatives'),
        }
        return cls(_digest(content), **content)

    def view(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Support:
    id: str
    role: str
    statement_hash: str
    proof_hash: str | None = None


@dataclass(frozen=True)
class Obstruction:
    id: str
    plan_id: str
    explanation: str
    supports: tuple[Support, ...]


@dataclass(frozen=True)
class Challenge:
    id: str
    obstruction_id: str
    explanation: str
    supports: tuple[Support, ...]


Annotation = Obstruction | Challenge


def annotation(raw: dict, dag=None) -> Annotation:
    """Bind a proposal to the prompt snapshot, or decode an already pinned
    stream record (no DAG). Never take a hash from the planner or rebind a
    stored observation to newer evidence."""
    kind = raw.get('type')
    if kind not in ('obstruction', 'challenge'):
        raise ValueError('unknown annotation type')
    target = 'plan_id' if kind == 'obstruction' else 'obstruction_id'
    if not valid_id(raw.get(target)):
        raise ValueError(f'invalid {target}')
    items = raw.get('supports', [])
    if not isinstance(items, list) or (kind == 'obstruction' and not items):
        raise ValueError('invalid or missing supports')
    supports = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('invalid support')
        lid, role = _text(item, 'id', True), _text(item, 'role', True)
        if lid in supports:
            raise ValueError(f'duplicate support {lid}')
        if dag is None:
            statement, proof = item.get('statement_hash'), item.get('proof_hash')
        else:
            node = dag.lemmas.get(lid)
            if node is None or lid in dag.suspension().suspended:
                raise ValueError(f'unavailable support {lid}')
            uses_proof = item.get('uses_proof', False)
            if type(uses_proof) is not bool:
                raise ValueError('uses_proof must be boolean')
            statement = node['statement_hash']
            proof = node['proof_hash'] if uses_proof else None
        if not valid_id(statement) or (proof is not None and not valid_id(proof)):
            raise ValueError(f'invalid support hashes for {lid}')
        supports[lid] = Support(lid, role, statement, proof)
    content = {target: raw[target], 'explanation': _text(raw, 'explanation', True),
               'supports': tuple(supports[lid] for lid in sorted(supports))}
    # Early records hashed a separate hypothesis. Verify the original ID
    # (challenges still refer to it), but expose one explanation to readers.
    legacy = kind == 'obstruction' and dag is None and 'hypothesis' in raw
    if legacy:
        content['hypothesis'] = _text(raw, 'hypothesis', True)
    aid = _digest({'type': kind, **content})
    if legacy:
        content['explanation'] = content.pop('hypothesis') + '\n' + content['explanation']
    if kind == 'obstruction':
        return Obstruction(aid, **content)
    return Challenge(aid, **content)
