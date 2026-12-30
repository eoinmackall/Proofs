"""Read one proof from the prompt's DAG, without building a search index."""

from __future__ import annotations

import json
from typing import Any

from ..base import Tool, fit_entries


class LookupProof:
    name = "lookup_proof"

    def offer(self, ctx: Any, call: Any) -> Tool | None:
        if not call.offers_proofs():
            return None

        def handler(args: dict, budget: int | None = None) -> str:
            from ...core.dag import RecordMissing

            lid = args.get("lemma_id")
            if not isinstance(lid, str) or not lid.strip():
                return 'error: pass "lemma_id", a non-empty lemma id'
            lid = lid.strip()
            if lid not in call.lemmas or lid not in call.dag.lemmas:
                return "error: no such proved lemma"
            if not call.can_read_proof(lid):
                return "error: suspended: not available to build on"
            try:
                proof = call.dag.proof(lid)
            except RecordMissing:
                return "error: the proof in this snapshot is no longer available"

            def render(kept, left_out):
                return json.dumps(kept[0], ensure_ascii=False)

            return fit_entries([{"id": lid, "proof": proof}], render, budget,
                               partial_field="proof")

        return Tool(
            name=self.name,
            description="Read one available lemma's proof by its full lemma id.",
            parameters={
                "type": "object",
                "properties": {"lemma_id": {"type": "string"}},
                "required": ["lemma_id"],
            },
            handler=handler,
            takes_budget=True,
            hint=("Inspect how a lemma was proved, even if its statement is already "
                  "shown. A proof marked truncated is only its beginning."),
        )
