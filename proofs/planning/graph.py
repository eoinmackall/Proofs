"""One planning call's view of the accessible streams, independent of the proof DAG."""
from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from copy import copy

from .records import Plan


def _words(text: str) -> set[str]:
    return set(re.findall(r'\w+', text.casefold()))


class PlanGraph:
    def __init__(self) -> None:
        self.plans: dict[str, Plan] = {}
        self.children: dict[str, set[str]] = defaultdict(set)
        self.results: dict[str, set[str]] = defaultdict(set)
        self.created: dict[str, str] = {}
        self.index: dict[str, set[str]] = defaultdict(set)

    def add(self, plan: Plan, created: str) -> None:
        pid = plan.id
        self.created[pid] = max(created, self.created.get(pid, ''))
        if pid in self.plans:
            return
        self.plans[pid] = plan
        for parent in plan.parents:
            self.children[parent].add(pid)
        text = ' '.join((plan.title, plan.plan_summary, plan.progress, plan.rationale,
                         *plan.priorities, *plan.obstacles, *plan.alternatives,
                         *(item.role for item in plan.important_lemmas)))
        for word in _words(text):
            self.index[word].add(pid)

    def merged(self, additions: PlanGraph) -> PlanGraph:
        """Copy only changed indexes and postings. In-flight calls keep their
        old graph, including when new results are overlaid for just one call."""
        def union(old, new):
            if not new:
                return old
            out = old.copy()
            for key, ids in new.items():
                out[key] = old.get(key, set()) | ids
            return out

        out = copy(self)
        if additions.plans:
            out.plans = self.plans | additions.plans
            out.created = self.created.copy()
            for pid, created in additions.created.items():
                out.created[pid] = max(created, self.created.get(pid, ''))
            out.children = union(self.children, additions.children)
            out.index = union(self.index, additions.index)
        out.results = union(self.results, additions.results)
        return out

    def recent(self) -> list[str]:
        return sorted(self.plans, key=lambda p: (self.created[p], p), reverse=True)

    def search(self, query: str) -> list[str]:
        hits = Counter(pid for word in _words(query) for pid in self.index.get(word, ()))
        return sorted(hits, key=lambda p: (hits[p], self.created[p], p), reverse=True)

    def traverse(self, start: str, direction: str, depth: int) -> list[str]:
        """Nearest first, once per visible node even when several paths reach it."""
        if direction not in ('ancestors', 'descendants'):
            raise ValueError('direction must be ancestors or descendants')
        seen = {start}
        queue = deque([(start, 0)])
        out = []
        while queue:
            pid, distance = queue.popleft()
            if distance >= depth:
                continue
            neighbours = (self.plans[pid].parents if direction == 'ancestors'
                          else sorted(self.children.get(pid, ())))
            for other in neighbours:
                if other in self.plans and other not in seen:
                    seen.add(other)
                    out.append(other)
                    queue.append((other, distance + 1))
        return out
