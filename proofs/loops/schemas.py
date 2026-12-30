"""Response schemas (llama.cpp builds a grammar from these, so required keys
and enum values are guaranteed rather than hoped for).
"""

from __future__ import annotations

from typing import Any, Dict

# No dependencies field: the generator proposes statements, and which proved
# lemmas a proof leans on is settled by the prover while it writes the proof.
# No id either: the code gives every candidate its id (core.dag.new_lemma_id).
_LEMMA_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "statement": {"type": "string"},
        # The candidate attempts the conjecture (or its negation); its
        # statement is then the code's (resolution.pin).
        "settles": {"type": "string", "enum": ["conjecture", "conjecture_negation"]},
        # Runs with --tools: the lemma needs a computation, so only
        # a loop that may run code takes it (LemmaBuffer).
        "computation": {"type": "boolean"},
    },
    "required": ["statement"],
}


_SUPPORTS = {"type": "array", "items": {
    "type": "object", "properties": {
        "id": {"type": "string"}, "role": {"type": "string"}, "uses_proof": {"type": "boolean"}},
    "required": ["id", "role"],
}}

# The planner does not propose lemmas (the lemma generator does): it writes
# a summary and the ordered priorities the generator works from. The
# generator uses _LEMMA_SCHEMA for its batch.
PLANNER_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["write_plan", "keep_current_plan", "select_plan"]},
        "id": {"type": "string"},
        "title": {"type": "string"},
        "plan_summary": {"type": "string"},
        "progress": {"type": "string"},
        "rationale": {"type": "string"},
        **{k: {"type": "array", "items": {"type": "string"}}
           for k in ("parents", "priorities", "obstacles", "alternatives")},
        "obstructions": {"type": "array", "items": {
            "type": "object", "properties": {
                "plan_id": {"type": "string"}, "explanation": {"type": "string"}, "supports": _SUPPORTS},
            "required": ["plan_id", "explanation", "supports"],
        }},
        "obstruction_responses": {"type": "array", "items": {
            "type": "object", "properties": {
                "obstruction_id": {"type": "string"}, "explanation": {"type": "string"}},
            "required": ["obstruction_id", "explanation"],
        }},
        "challenges": {"type": "array", "items": {
            "type": "object", "properties": {
                "obstruction_id": {"type": "string"}, "explanation": {"type": "string"},
                "supports": _SUPPORTS},
            "required": ["obstruction_id", "explanation"],
        }},
        "important_lemmas": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}, "role": {"type": "string"}},
            "required": ["id", "role"],
        }},
    },
    "required": ["action"],
}


# minItems/maxItems are deliberately absent: llama.cpp's schema support does
# not cover array cardinality, so writing them here would look like an
# enforced guarantee while enforcing nothing.
#
# No flag says the conjecture is settled: that is computed from the DAG
# (resolution.find), and the generator attempts the conjecture by proposing
# a candidate with a "settles" field (resolution.SETTLES).
LEMMA_GENERATOR_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidate_lemmas": {"type": "array", "items": _LEMMA_SCHEMA},
    },
    "required": ["candidate_lemmas"],
}


VERIFIER_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["accept", "reject"]},
        "justification": {"type": "string"},
    },
    "required": ["decision", "justification"],
}


# new_statement is a string, not nullable: the reviser writes the
# empty string when a field does not apply to the chosen action, which a
# grammar can enforce but a ["string", "null"] union is fiddlier to ask one
# for. action is an enum so a grammar can force one of the three choices.
REVISER_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        # Which of the three revisions the reviser has chosen.
        #   keep              -> the statement is kept; the prover re-tries it,
        #                        shown its previous attempt, the verdict (if
        #                        a verifier ran) and the feedback.
        #   revise_statement  -> the statement is corrected (same id); the
        #                        prover is shown the same as for keep.
        #   new_lemma         -> the target is not worth pursuing as
        #                        stated; a different lemma (new_statement)
        #                        replaces it under the same id, with a
        #                        fresh attempt budget.
        "action": {
            "type": "string",
            "enum": ["keep", "revise_statement", "new_lemma"],
        },
        "feedback": {"type": "string"},
        "new_statement": {"type": "string"},
        # The proved lemmas the next prover round is shown in full (its
        # whole lemma window); optional, none leaving the strategy to choose.
        "lemmas_relied_on": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["action", "feedback", "new_statement"],
}
