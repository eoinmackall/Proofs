"""Validate the planner's terminal response without publishing anything."""
from __future__ import annotations

from .graph import PlanGraph
from .records import Plan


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
