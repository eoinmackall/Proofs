"""Strategic warnings derived from a plan graph and a single proof snapshot.

These never change the proof DAG, block a plan or propagate a mathematical
conclusion along a plan edge. A descendant may have dropped the hypothesis.
"""
from __future__ import annotations

from .graph import PlanGraph
from .records import Annotation, Obstruction

DIRECT_LIMIT = 4


def unavailable(note: Annotation, lemmas, suspended) -> list[str]:
    """Every support is necessary. A reproof matters only if cited as such."""
    missing = []
    for support in note.supports:
        node = lemmas.get(support.id)
        if (not node or support.id in suspended
                or node.get('statement_hash') != support.statement_hash
                or (support.proof_hash is not None and node.get('proof_hash') != support.proof_hash)):
            missing.append(support.id)
    return missing


class Assessment:
    def __init__(self, graph: PlanGraph, lemmas, suspended):
        self.graph = graph
        self.lemmas = lemmas
        self.suspended = suspended
        self._statuses: dict[str, str] = {}
        self._plans: dict[str, str] = {}

    def status(self, note: Annotation) -> str:
        if note.id not in self._statuses:
            if unavailable(note, self.lemmas, self.suspended):
                state = 'inactive'
            elif isinstance(note, Obstruction) and any(
                    self.status(self.graph.challenges[cid]) == 'active'
                    for cid in self.graph.by_obstruction.get(note.id, ())):
                state = 'disputed'
            else:
                state = 'active'
            self._statuses[note.id] = state
        return self._statuses[note.id]

    def active(self, pid: str) -> set[str]:
        return {oid for oid in self.graph.by_plan.get(pid, ())
                if self.status(self.graph.obstructions[oid]) == 'active'}

    def inherited(self, pid: str):
        if self.graph.obstructions and pid in self.graph.plans:
            for parent in self.graph.traverse(pid, 'ancestors', len(self.graph.plans)):
                yield from sorted(self.active(parent))

    def plan_status(self, pid: str) -> str:
        # A tool page may be rendered repeatedly as the result budget changes.
        if pid not in self._plans:
            if self.active(pid):
                self._plans[pid] = 'obstructed'
            elif next(self.inherited(pid), None):
                self._plans[pid] = 'ancestor_obstructed'
            else:
                self._plans[pid] = 'open'
        return self._plans[pid]

    def direct(self, pid: str) -> list[str]:
        order = {'active': 0, 'disputed': 1, 'inactive': 2}
        return sorted(self.graph.by_plan.get(pid, ()),
                      key=lambda oid: (order[self.status(self.graph.obstructions[oid])], oid))

    def view(self, note: Annotation) -> dict:
        missing = unavailable(note, self.lemmas, self.suspended)
        out = {'id': note.id, 'status': self.status(note), 'explanation': note.explanation,
               'supports': [{'id': s.id, 'role': s.role, 'uses_proof': s.proof_hash is not None}
                            for s in note.supports]}
        if missing:
            out['unavailable'] = missing
        if isinstance(note, Obstruction):
            out.update(plan_id=note.plan_id, challenge_count=len(self.graph.by_obstruction.get(note.id, ())))
        else:
            out['obstruction_id'] = note.obstruction_id
        return out

    def summary(self, pid: str, *, priority=()) -> dict:
        """Bound the planner's prompt. Full notes and challenges are paged by lookup_plan."""
        if not self.graph.obstructions:
            return {}
        direct = self.direct(pid)
        if priority:
            direct = list(priority) + [oid for oid in direct if oid not in priority]
        inherited = list(self.inherited(pid))
        if not direct and not inherited:
            return {}

        def excerpt(text: str, n: int) -> str:
            return text if len(text) <= n else text[:n] + '…'

        out = {'status': self.plan_status(pid)}
        for key, ids, limit in (('obstructions', direct, DIRECT_LIMIT),
                                ('ancestor_obstructions', inherited, 2)):
            if not ids:
                continue
            rows = []
            for oid in ids[:limit]:
                note = self.graph.obstructions[oid]
                row = {'id': oid, 'plan_id': note.plan_id, 'status': self.status(note),
                       'explanation': excerpt(note.explanation, 360),
                       'support_ids': [s.id for s in note.supports[:4]]}
                if row['status'] == 'disputed':
                    for cid in sorted(self.graph.by_obstruction[oid]):
                        challenge = self.graph.challenges[cid]
                        if self.status(challenge) == 'active':
                            row['applicable_challenge'] = excerpt(challenge.explanation, 240)
                            break
                rows.append(row)
            out[key] = rows
            if len(ids) > limit:
                out[key + '_omitted'] = len(ids) - limit
        return out
