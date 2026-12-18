"""Run-local feedback. The scheduler holds its condition for changes, never for I/O."""
from __future__ import annotations

from dataclasses import dataclass, field

from .records import Plan, valid_id

# A keep decision doesn't rewrite the plan's progress. Give the generator a
# little continuity without putting the reviewed results back in the queue.
RECENT_RESULTS = 5


def validate_planning(raw: object) -> dict:
    """Validate the private v3 section, before using its visibility or any
    of its contents. Plan existence is checked later, in the scoped graph."""
    if not isinstance(raw, dict) or type(raw.get('independent')) is not bool:
        raise ValueError('expected a planning object with a boolean independent flag')
    pid = raw.get('active_plan')
    if pid is not None and not valid_id(pid):
        raise ValueError('invalid active_plan')
    for name in ('unreviewed', 'unpublished'):
        mapping = raw.get(name, {})
        if not isinstance(mapping, dict) or not all(
                isinstance(lid, str) and lid.strip() and valid_id(p) for lid, p in mapping.items()):
            raise ValueError(f'invalid {name} plan result associations')
    for name in ('unavailable', 'since_review', 'recent', 'credited'):
        ids = raw.get(name, [])
        if not isinstance(ids, list) or not all(isinstance(lid, str) and lid.strip() for lid in ids):
            raise ValueError(f'invalid {name} lemma IDs')
    if any(not pid or raw.get('unreviewed', {}).get(lid) != pid for lid in raw.get('since_review', [])):
        raise ValueError('since_review must refer to pending results from the active plan')
    if type(raw.get('requested', False)) is not bool or not isinstance(raw.get('operator_note', ''), str):
        raise ValueError('invalid planner request or operator note')
    # Early v3 checkpoints used an offset into the pending queue.
    deferred = raw.get('deferred', 0)
    if type(deferred) is not int or deferred < 0:
        raise ValueError('invalid deferred count')
    legacy = raw.get('legacy')
    if legacy is not None and not (
            isinstance(legacy, dict) and isinstance(legacy.get('plan_summary'), str)
            and isinstance(legacy.get('priorities'), list)
            and all(isinstance(p, str) for p in legacy['priorities'])):
        raise ValueError('invalid legacy plan')
    return raw


@dataclass(frozen=True)
class Review:
    active: Plan | None
    current: tuple[str, ...]
    earlier: tuple[str, ...]
    unavailable: frozenset[str]
    revision: int
    recent: tuple[str, ...] = ()

    @property
    def important(self) -> tuple[str, ...]:
        return tuple(i.id for i in self.active.important_lemmas) if self.active else ()


@dataclass
class PlanningState:
    active: Plan | None = None
    # Ordered candidate ID -> originating plan. Publishing is not reviewing.
    unreviewed: dict[str, str] = field(default_factory=dict)
    unpublished: dict[str, str] = field(default_factory=dict)
    # Only fresh results count towards the next review. Unshown feedback
    # persists across reviews without repeatedly triggering the scheduler.
    since_review: set[str] = field(default_factory=set)
    recent: tuple[str, ...] = ()
    unavailable: frozenset[str] = frozenset()
    revision: int = 0
    requested: bool = False
    # Version 2: local context for the first review, never automatically published.
    legacy: dict | None = None

    def record(self, lid: str, origin: str | None) -> None:
        if not origin or lid in self.unreviewed:
            return
        self.unreviewed[lid] = self.unpublished[lid] = origin
        if self.active and origin == self.active.id:
            self.since_review.add(lid)
            self.recent = (lid, *self.recent[:RECENT_RESULTS - 1])

    def due(self, every: int, dag=None) -> bool:
        if not self.active or self.requested:
            return True
        if every < 0 or len(self.since_review) < every:
            return False
        if dag is not None:
            # Only inspect the counter at threshold, not on every DAG refresh.
            # Suspended statements stay pending in case they become usable.
            suspended = dag.suspension().suspended
            for lid in tuple(self.since_review):
                if lid not in dag.lemmas:
                    self.unreviewed.pop(lid, None)
                    self.since_review.remove(lid)
                elif lid in suspended:
                    self.since_review.remove(lid)
        return len(self.since_review) >= every

    def observe(self, dag) -> bool:
        if not self.active:
            return False
        suspended = dag.suspension().suspended
        missing = frozenset(item.id for item in self.active.important_lemmas
                            if item.id not in dag.lemmas or item.id in suspended)
        if missing == self.unavailable:
            return False
        if missing - self.unavailable:
            self.requested = True
            self.revision += 1
        self.unavailable = missing
        return True

    def prune(self, dag) -> None:
        """At planning boundaries, forget removed statements, not their publication."""
        for lid in tuple(self.unreviewed):
            if lid not in dag.lemmas:
                del self.unreviewed[lid]
                self.since_review.discard(lid)
        self.recent = tuple(lid for lid in self.recent if lid in dag.lemmas)

    def snapshot(self) -> Review:
        pid = self.active.id if self.active else None
        return Review(self.active, tuple(k for k, v in self.unreviewed.items() if v == pid),
                      tuple(k for k, v in self.unreviewed.items() if v != pid),
                      self.unavailable, self.revision, self.recent)

    def apply(self, plan: Plan, review: Review, shown: set[str], dag) -> None:
        # A fallback may have fitted a smaller prompt. Only acknowledge the
        # results that made it into the successful call, never concurrent ones.
        for lid in (*review.current, *review.earlier):
            if lid in shown:
                self.unreviewed.pop(lid, None)
        self.requested = False
        if plan == self.active:
            self.since_review.difference_update(review.current)
            if self.revision != review.revision and self.unavailable:
                self.requested = True
        else:
            self.since_review.clear()
            self.recent = ()
            self.unavailable = frozenset()
        self.active = plan
        self.legacy = None
        self.observe(dag)

    def checkpoint(self, independent: bool) -> dict:
        return {'independent': independent, 'active_plan': self.active.id if self.active else None,
                'unreviewed': self.unreviewed.copy(), 'unpublished': self.unpublished.copy(),
                'unavailable': sorted(self.unavailable), 'requested': self.requested,
                'since_review': sorted(self.since_review), 'recent': list(self.recent),
                'legacy': self.legacy}

    @classmethod
    def restore(cls, raw: dict, graph) -> PlanningState:
        raw = validate_planning(raw)
        pid = raw.get('active_plan')
        if pid is not None and pid not in graph.plans:
            raise ValueError(f'active plan {pid} is missing; restore its plan stream to resume')
        pending = raw.get('unreviewed', {})
        fresh = raw.get('since_review')
        if fresh is None:
            fresh = [lid for lid, p in pending.items() if p == pid][raw.get('deferred', 0):]
        return cls(active=graph.plans.get(pid), unreviewed=pending.copy(),
                   unpublished={lid: p for lid, p in raw.get('unpublished', {}).items()
                                if lid not in graph.results.get(p, ())},
                   unavailable=frozenset(raw.get('unavailable', ())),
                   requested=raw.get('requested', False), since_review=set(fresh),
                   recent=tuple(raw.get('recent', ())[:RECENT_RESULTS]), legacy=raw.get('legacy'))
