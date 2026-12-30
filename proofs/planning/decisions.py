"""Validate the planner's terminal response without publishing anything."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .graph import PlanGraph
from .obstructions import Assessment, unavailable
from .records import Annotation, Challenge, Obstruction, Plan, annotation, valid_id


def _target_visible(note: Annotation, graph: PlanGraph) -> bool:
    if isinstance(note, Obstruction):
        return note.plan_id in graph.plans
    target = graph.obstructions.get(note.obstruction_id)
    return target is not None and target.plan_id in graph.plans


def require_responses(plan: Plan, graph: PlanGraph, dag, notes: tuple[Annotation, ...],
                      responses: frozenset[str], shown: tuple[str, ...] | None) -> frozenset[str]:
    """Check against both the prompt and publication snapshots. A plan being
    adopted has its own direct warnings; for a continuation consider only
    those shown this round. A response doesn't change the shared graph."""
    required = Assessment(graph, dag.lemmas, dag.suspension().suspended).active(plan.id)
    if shown is not None:
        required.intersection_update(shown)
    challenged = {n.obstruction_id for n in notes if isinstance(n, Challenge)}
    missing = required - challenged - responses
    if missing:
        raise ValueError(f'unanswered direct obstructions on plan {plan.id}: {", ".join(sorted(missing))}. '
                         'To use this plan, address each with a challenge or an obstruction_responses entry')
    return responses.intersection(required)


@dataclass(frozen=True)
class PlanningDecision:
    plan: Plan
    write: bool
    annotations: tuple[Annotation, ...] = ()
    responses: frozenset[str] = frozenset()

    @classmethod
    def parse(cls, raw: dict, graph: PlanGraph, current: Plan | None, dag,
              warn: Callable[[str], None], *, shown: tuple[str, ...] | None = None) -> PlanningDecision:
        plan = decide(raw, graph, current, dag)
        notes = {}
        for key, kind in (('obstructions', 'obstruction'), ('challenges', 'challenge')):
            values = raw.get(key, [])
            if not isinstance(values, list):
                warn(f'Ignoring {key}: expected an array')
                continue
            for i, item in enumerate(values):
                try:
                    if not isinstance(item, dict):
                        raise ValueError('expected an object')
                    note = annotation({**item, 'type': kind}, dag)
                    if not _target_visible(note, graph):
                        raise ValueError('unknown or inaccessible target')
                    notes[note.id] = note
                except ValueError as exc:
                    warn(f'Ignoring {key}[{i}]: {exc}')
        replies = raw.get('obstruction_responses', [])
        if not isinstance(replies, list):
            warn('Ignoring obstruction_responses: expected an array')
            replies = []
        answered = frozenset(r['obstruction_id'] for r in replies if isinstance(r, dict)
                             and valid_id(r.get('obstruction_id'))
                             and isinstance(r.get('explanation'), str) and r['explanation'].strip())
        annotations = tuple(notes.values())
        # Re-selecting or writing the identical plan is still a continuation.
        responses = require_responses(plan, graph, dag, annotations, answered,
                                      shown if plan == current else None)
        return cls(plan, raw['action'] == 'write_plan', annotations, responses)


def revalidate(notes: tuple[Annotation, ...], graph: PlanGraph, dag,
               warn: Callable[[str], None]) -> tuple[Annotation, ...]:
    """Under the publication locks. Never silently repin changed support."""
    fresh = []
    for note in notes:
        if note.id in graph.obstructions or note.id in graph.challenges:
            continue
        if not _target_visible(note, graph) or unavailable(note, dag.lemmas, dag.suspension().suspended):
            warn(f'Ignoring annotation {note.id}: target or supporting evidence changed')
            continue
        fresh.append(note)
    return tuple(fresh)


def decide(raw: dict, graph: PlanGraph, current: Plan | None, dag) -> Plan:
    action = raw.get('action')
    if action == 'keep_current_plan' and current is not None:
        return current
    if action == 'select_plan':
        pid = raw.get('id')
        if isinstance(pid, str) and pid in graph.plans:
            return graph.plans[pid]
        raise ValueError('unknown or inaccessible plan ID')
    if action != 'write_plan':
        raise ValueError('expected a valid write_plan, select_plan or keep_current_plan decision')
    plan = Plan.parse(raw)
    validate_write(plan, graph, dag)
    return plan


def validate_write(plan: Plan, graph: PlanGraph, dag) -> None:
    """For a new node only. Historical strategies can be reassessed on adoption."""
    for pid in plan.parents:
        if pid not in graph.plans:
            raise ValueError(f'unknown or inaccessible parent {pid}')
    suspended = dag.suspension().suspended
    for item in plan.important_lemmas:
        if item.id not in dag.lemmas or item.id in suspended:
            raise ValueError(f'unavailable important lemma {item.id}')
