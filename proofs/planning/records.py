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
        canonical = json.dumps({'version': VERSION, **content}, default=asdict,
                               ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        return cls(hashlib.sha256(canonical.encode()).hexdigest(), **content)

    def view(self) -> dict:
        return asdict(self)
