"""Planner-only, read-only navigation on the call's fixed, visibility-scoped graph."""
from __future__ import annotations

import json

from ...planning.obstructions import Assessment
from ..base import Tool, fit_entries

_ID = {'type': 'string', 'description': 'Full plan hash.'}
_OFFSET = {'type': 'integer', 'minimum': 0, 'description': 'Continue at next_offset.'}
_SPECS = {
    'list_plans': (
        'List recent plans, or traverse from id nearest first (depth in edges).',
        {'id': _ID, 'direction': {'type': 'string', 'enum': ['ancestors', 'descendants']},
         'depth': {'type': 'integer', 'minimum': 1}}, []),
    'search_plans': (
        'Search strategies, obstructions and challenges by words; returns plans and short summaries.',
        {'query': {'type': 'string'}}, ['query']),
    'lookup_plan': (
        'Read a strategy, obstructions and challenges with current status, parents, children and results.',
        {'id': _ID}, ['id']),
}


def _number(args, name, default):
    n = args.get(name, default)
    if type(n) is not int or n < (0 if name == 'offset' else 1):
        raise ValueError(f'invalid {name}')
    return n


class PlanTool:
    def __init__(self, name: str):
        self.name = name

    def offer(self, ctx, call):
        graph = call.plans
        if call.role != 'planner' or graph is None or not graph.plans:
            return None
        description, fields, required = _SPECS[self.name]
        lemmas = call.lemmas or {}
        assessment = Assessment(graph, lemmas, call.suspended)

        def unavailable(lid):
            return lid not in lemmas or lid in call.suspended

        def handler(args, budget):
            offset = _number(args, 'offset', 0)
            limit = min(100, _number(args, 'limit', 20))
            pid = args.get('id')
            if (pid is not None or self.name == 'lookup_plan') and (
                    not isinstance(pid, str) or pid not in graph.plans):
                return 'error: unknown plan ID'
            if self.name == 'lookup_plan':
                plan = graph.plans[pid]
                entries = [('parents', p) for p in plan.parents]
                for oid in assessment.direct(pid):
                    entries.append(('obstructions', oid))
                    entries.extend(('challenges', cid) for cid in sorted(graph.by_obstruction.get(oid, ())))
                entries.extend(('ancestor_obstructions', oid) for oid in assessment.inherited(pid))
                entries.extend(('children', p) for p in sorted(graph.children.get(pid, ())))
                entries.extend(('results', lid) for lid in sorted(graph.results.get(pid, ())))
            elif self.name == 'search_plans':
                query = args.get('query')
                if not isinstance(query, str) or not query.strip():
                    return 'error: give a search query'
                entries = graph.search(query)
            elif pid is not None:
                entries = graph.traverse(pid, args.get('direction', 'ancestors'),
                                         _number(args, 'depth', 3))
            elif 'direction' in args or 'depth' in args:
                return 'error: direction and depth require a starting plan id'
            else:
                entries = graph.recent()

            def render(page, omitted):
                if self.name == 'lookup_plan':
                    out = plan.view()
                    out.update(status=assessment.plan_status(pid), obstructions=[], challenges=[],
                               ancestor_obstructions=[], parents=[], children=[], results=[], unavailable=[
                        item.id for item in plan.important_lemmas if unavailable(item.id)])
                    for kind, ref in page:
                        if kind in ('obstructions', 'ancestor_obstructions'):
                            out[kind].append(assessment.view(graph.obstructions[ref]))
                        elif kind == 'challenges':
                            out[kind].append(assessment.view(graph.challenges[ref]))
                        elif kind == 'results':
                            out[kind].append(ref)
                            if unavailable(ref) and ref not in out['unavailable']:
                                out['unavailable'].append(ref)
                        else:
                            target = graph.plans.get(ref)
                            out[kind].append({'id': ref, 'title': target.title if target else None})
                else:
                    out = {'plans': []}
                    for ref in page:
                        p = graph.plans[ref]
                        row = {'id': p.id, 'title': p.title, 'parents': p.parents,
                               'status': assessment.plan_status(ref)}
                        if self.name == 'search_plans':
                            row['summary'] = p.plan_summary[:200]
                        out['plans'].append(row)
                if offset + len(page) < len(entries):
                    out['next_offset'] = offset + len(page)
                return json.dumps(out, ensure_ascii=False)

            return fit_entries(entries[offset:offset + limit], render, budget)

        return Tool(name=self.name, description=description, takes_budget=True,
                    parameters={'type': 'object', 'properties': {
                        **fields, 'offset': _OFFSET, 'limit': {'type': 'integer', 'minimum': 1,
                                                              'maximum': 100}}, 'required': required},
                    hint=description, handler=handler)
