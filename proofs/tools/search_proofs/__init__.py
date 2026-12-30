"""Global full-text search over the proofs available to one agent call.

Reconcile the run's index on demand, not in the publication lock: reading
proofs can involve a stream rescan. Two workers can search different DAG
snapshots in either order, including different proofs of the same statement.
Only changed proofs and the requested page need reading after the build.
"""

from __future__ import annotations

import json
from typing import Any, Iterator
from weakref import ref

from ..base import Tool, fit_entries
from ..search_lemmas.index import LemmaIndex


class ProofIndex:
    """One contentless index and the proof versions it actually holds."""

    def __init__(self) -> None:
        self.index: LemmaIndex | None = None
        self.hashes: dict[str, str] = {}
        self._snapshot = None

    def _sync(self, dag) -> LemmaIndex:
        # DAGs are immutable. Don't scan the same one twice or keep it alive.
        if self._snapshot is not None and self._snapshot() is dag:
            return self.index
        suspended = dag.suspension().suspended
        versions = {lid: node["proof_hash"] for lid, node in dag.lemmas.items()
                    if lid not in suspended}
        changed = [lid for lid, h in versions.items() if self.hashes.get(lid) != h]

        def updates() -> Iterator[tuple[str, str]]:
            # Bound transient proof storage while still sharing file opens.
            for start in range(0, len(changed), 512):
                batch = changed[start:start + 512]
                proofs = dag.proofs(batch, missing_ok=True)
                for lid in batch:
                    if lid in proofs:
                        yield lid, proofs[lid]
                    else:
                        del versions[lid]

        if self.index is None:
            self.index = LemmaIndex.build(updates())
            if self.index.error:
                raise RuntimeError(self.index.error)
        else:
            for lid, text in updates():
                self.index.put(lid, text)
            # Includes a replaced version whose successor is no longer on disk.
            for lid in self.hashes.keys() - versions.keys():
                self.index.remove(lid)
        self.hashes = versions
        self._snapshot = ref(dag)
        return self.index

    def page(self, call, query: str, offset: int, limit: int) -> tuple[list[dict], bool]:
        index = self._sync(call.dag)
        want = None if limit < 0 else offset + limit + 1
        while True:
            ranked = index.search(query, want, call.can_read_proof)
            ids = ranked[offset:] if limit < 0 else ranked[offset:offset + limit]
            proofs = call.dag.proofs(ids, missing_ok=True)
            if len(proofs) == len(ids):
                entries = [{"id": lid, "proof": proofs[lid]} for lid in ids]
                return entries, len(ranked) > offset + len(ids)
            # A prune removed a hit after indexing. Drop it before refilling
            # so that the next page counts from the same surviving matches.
            for lid in set(ids) - proofs.keys():
                index.remove(lid)
                del self.hashes[lid]


class SearchProofs:
    name = "search_proofs"

    def offer(self, ctx: Any, call: Any) -> Tool | None:
        if not call.offers_proofs():
            return None
        limit = ctx.settings.max_search_proofs

        def handler(args: dict, budget: int | None = None) -> str:
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return 'error: pass "query", words or phrases from a proof'
            offset = args.get("offset", 0)
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                return 'error: "offset" must be a whole number, 0 or more'
            run = ctx.run
            with run.proof_index_lock:
                if run.proof_index is None:
                    run.proof_index = ProofIndex()
                try:
                    entries, more = run.proof_index.page(call, query.strip(), offset, limit)
                except Exception:
                    # Never reuse a partially updated index. Lookup is independent.
                    run.proof_index = None
                    raise

            def render(kept, left_out):
                out = {"proofs": kept}
                if not entries:
                    out["note"] = "No more results." if offset else "No proof matched."
                if more or left_out:
                    out.update(more=True, next_offset=offset + len(kept))
                return json.dumps(out, ensure_ascii=False)

            return fit_entries(entries, render, budget, partial_field="proof")

        per_call = "" if limit < 0 else f" At most {limit} proofs per call."
        return Tool(
            name=self.name,
            description=("Search proof text across the entire available DAG, best match "
                         "first. Returns lemma ids and proofs, not statements." + per_call
                         + " For more, pass next_offset as offset."),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description":
                              'Words or "quoted phrases" from a proof; use * for a prefix.'},
                    "offset": {"type": "integer", "minimum": 0},
                },
                "required": ["query"],
            },
            handler=handler,
            takes_budget=True,
            hint=("Find arguments or techniques not named in statements. Check the "
                  "statement in your prompt or with lookup_lemmas before citing a hit."),
        )
