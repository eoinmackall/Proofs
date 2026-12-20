"""The proof loop shared by every worker of proofs run and by proofs repair:
prover -> verifiers -> reviser.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .. import tools as tools_mod
from ..core.dag import Dag, _verified_hash
from ..tools.run_code import computations, files
from ..validity import verdicts
from ..validity.citations import check_citations, scan_citations
from ..validity.steps import role_of, verifier_steps
from ..workspace import settings as settings_mod
from . import citation_checks, model_errors, strategies
from .json_repair import parse_failure, parse_json_or_none
from .prompts import (
    REVISER_ACTIONS, _fit_prompt, agent_tools, check_comments_block,
    computations_block,
    planner_dag_view, prover_context, reviser_system, verifier_context,
)
from .reasoning import (
    VERIFIER_ROLE, _incomplete_report, _reason_until_answered, lemmas_relied_on,
    _recorded_model, _requested_model, _same_model, _served_model,
    Cancelled, _wait_for_server, extract, pinned,
)
from .schemas import REVISER_SCHEMA
from .verifiers import (
    _run_verifier, fan_out, stopping, unpin_verifiers, verifier_prompt,
    with_verifier_failover,
)


# How the prover is shown its previous attempt, by kind (prev_kind).
_PREVIOUS_HEADS = {
    "proof": "Previous attempt (a proof the verifier rejected)",
    "investigation": "Previous attempt (reported not proved)",
    "partial": ("Previous attempt (cut off when it ran out of context; "
                "not verified)"),
    # proofs repair: the lemma's stored proof, accepted once, which cites
    # lemmas that no longer stand (the opening reviser round).
    "superseded": ("Previous proof (accepted before, but it cites lemmas "
                   "that no longer stand)"),
}

# How the prover is shown review, by prev_kind: a verifier's rejection,
# except for a superseded proof, whose review says why it no longer stands.
_REVIEW_HEADS = {
    "superseded": "Why the previous proof no longer stands",
}


# How the extraction fallback tells each reviser action apart.
_ACTION_CLAUSES = {
    "keep": "'keep' if the statement is kept unchanged",
    "revise_statement": "'revise_statement' only if the text proposes a "
                        "changed statement for the same lemma",
    "new_lemma": "'new_lemma' only if the text proposes a different lemma "
                 "to prove instead",
}


def _parse_reviser_decision(ctx, revision_text: str, verbose: bool,
                            actions: Tuple[str, ...] = REVISER_ACTIONS,
                            ) -> Dict[str, Any]:
    """Parse a reviser's JSON decision, with an extraction fallback.

    reviser.md demands raw JSON; when the model wraps it in prose, extract()
    recovers the fields, its action limited to `actions`, the ones the
    reviser was offered. Returns {} when there is nothing to recover — the
    caller treats that as "no usable decision".
    """
    if not revision_text:
        return {}
    res = parse_json_or_none(
        revision_text, expect=("action", "new_statement"))
    if res is None:
        schema = {**REVISER_SCHEMA, "properties": {
            **REVISER_SCHEMA["properties"],
            "action": {"type": "string", "enum": list(actions)},
        }}
        res = extract(
            ctx,
            "Extract the revision decision. action is one of "
            + ", ".join(f"'{a}'" for a in actions) + ": "
            + "; ".join(_ACTION_CLAUSES[a] for a in actions)
            + ". Copy new_statement and feedback verbatim"
            + ("; new_statement is the empty string when the statement is "
               "kept." if "keep" in actions else "."),
            revision_text,
            schema,
            "reviser",
            verbose,
        )
    return res or {}


def _relied_on(revision_res: Dict[str, Any]) -> List[str]:
    """The lemma ids a reviser's decision names for the next prover round
    (lemmas_relied_on); [] when it names none."""
    ids = revision_res.get("lemmas_relied_on")
    if not isinstance(ids, list):
        return []
    return [str(i).strip() for i in ids if str(i).strip()]


def _restore_failed(ctx, flight, why: str, verbose: bool) -> None:
    """A resumed loop's saved prover result does not stand any more: say
    so. The caller re-runs the prover round, at no cost to the budget."""
    citation_checks.recover_checks(ctx, [flight])
    ctx.ui.log(
        f"The saved result of {flight['lemma_id']} no longer stands ({why}); re-running "
        f"the prover round.",
        verbose,
    )


def run_proof_loop(ctx, **kwargs) -> Dict[str, Any]:
    """_run_proof_loop, with the thread's model pins (--with-fallback) put
    back as they were when it returns."""
    with pinned(ctx, {}):
        return _run_proof_loop(ctx, **kwargs)


def _run_proof_loop(ctx, **kwargs) -> Dict[str, Any]:
    """_proof_loop (which documents the loop), in the loop's own code
    directory (tools/run_code/files.py): the one the resumed round saved,
    or a new one. The directory goes when the lemma settles — proved, out
    of attempts, or given up — and stays for a loop that stopped or was
    interrupted, whose checkpoint resumes in it. When on_proof takes a
    verified proof for later publication, it takes its directory too."""
    if ctx.code.runner is None:
        return _proof_loop(ctx, **kwargs)
    name = str((kwargs.get("initial") or {}).get("code_dir") or "")
    if not re.fullmatch(r"[0-9a-f]{8}", name):
        name = files.new_loop_dir_name()
    code_dir = ctx.code.runner.scratch_dir / name
    prev, ctx.loop.code_dir = ctx.loop.code_dir, code_dir
    try:
        result = _proof_loop(ctx, **kwargs)
    finally:
        ctx.loop.code_dir = prev
    retained = result['proved'] and result['committed_id'] is None
    if not result.get("stopped") and not retained:
        shutil.rmtree(code_dir, ignore_errors=True)
    return result


def _as_list(raw: Any) -> List[Any]:
    if not raw:
        return []
    return list(raw) if isinstance(raw, list) else [raw]


# The prover's "status" (prover.md): "Proved" sends its result to the
# verifiers, "Other" — the prover did not claim a proof, and the result is
# its investigation — skips them and goes straight to the reviser.
PROVED, OTHER = "proved", "other"


def _prover_status(reply: Dict[str, Any]) -> str:
    """The prover's status, read in any case. A missing or empty status
    counts as Proved: that costs at most one verifier call when the reply
    was an investigation, where counting it as Other would cost a reviser
    and a prover call when it was a proof — and either way nothing is
    accepted unverified. Any other value the prover wrote ("Not Proved",
    "Disproved") disclaims a proof, so it counts as Other."""
    raw = str(reply.get("status") or "").strip().lower()
    return PROVED if raw in ("", PROVED) else OTHER


@dataclass
class _ProverReply:
    """A prover reply that passed _check_prover_reply: its result (a proof,
    or an investigation when status is OTHER), the lemmas and axioms it
    cites, and the computations it rests on, read back from the prover's
    directory (code, with code_sources where their scripts are; code_runs
    the script ids as cited)."""

    result: str
    status: str
    cited_lemmas: List[str]
    cited_axioms: List[str]
    code: List[Dict[str, Any]]
    code_sources: Dict[str, Path]
    code_runs: List[Any]


@dataclass
class _Overflow:
    """A prover call that ran out of its context window, with partial work
    worth handing on: report is that work, compacted (_incomplete_report)."""

    report: str


# What the prover is told when its reply is not the JSON object its
# instructions ask for.
_JSON_FIX = (
    "Reply with exactly that object and nothing else (no markdown fences, "
    "no text before or after it). Inside its strings, write every double "
    'quote as \\" and every backslash as \\\\ (LaTeX \\frac becomes '
    "\\\\frac)."
)


def _check_prover_reply(
    ctx,
    text: str,
    status: str,
    partial: Optional[Dict[str, str]],
    *,
    verbose: bool,
    dag: Any,
    axioms: List[Dict[str, Any]],
    axiom_ids: Set[str],
    suspended: Any,
    cite_suspended: Any,
) -> Any:
    """The prover's reply checked before anything reads it: a _ProverReply,
    an _Overflow, or model_errors.Rejected with what the prover must
    correct.

    A reply is rejected when it is not the JSON object prover.md asks for,
    when its result is empty, when it cites a lemma or axiom that does not
    exist or a lemma that may not be built on (cite_suspended; the
    complete DAG, not only the lemmas the prompt showed), or when its
    computations do not stand: [code:...] references with no code_runs, a
    script id that is not the current text of one of its files, a script
    whose last run is not ok or that is not deterministic, or a reference
    to a script it does not cite. The citation and computation problems
    are reported together, so one correction can fix them all. An
    overflow is an _Overflow when it left partial work, and rejected when
    it left none.

    A reply with neither citation list ignored its format; its citations
    are recovered from the text (scan_citations, against suspended),
    which only ever names something that exists."""
    if status == "ceiling":
        report = _incomplete_report(ctx, "prover", partial or {}, verbose)
        if report:
            return _Overflow(report)
        return model_errors.Rejected(
            ["You ran out of your context window before writing anything "
             "that could be kept. Keep your reasoning and your answer within "
             "the room you have."],
            summary="ran out of context and left no work",
        )

    res = parse_json_or_none(text, expect=("result",))
    if res is None:
        # Never taken as the result itself: the verifiers would be shown
        # the JSON, wrapper and all, and the DAG would store it.
        why = parse_failure(text, ("result",))
        return model_errors.Rejected(
            [f"It could not be read as the JSON object your instructions "
             f"ask for: {why}. {_JSON_FIX}"],
            summary=f"not readable as the JSON object asked for: {why}",
        )
    # "result" is the prover's field, and the field a restored round's
    # saved output keeps it under. An object without a usable result is a
    # reply with no result, never the object's own text taken as one.
    candidate = res.get("result")
    result = candidate.strip() if isinstance(candidate, str) else ""
    if not result:
        return model_errors.Rejected(
            ['Its "result" is empty. Write your proof, or the result of '
             'your investigation, in "result".'],
            summary="an empty result",
        )
    raw_cited_lemmas: Any = res.get("cited_lemmas")
    raw_cited_axioms: Any = res.get("cited_axioms")
    raw_code_runs: Any = res.get("code_runs")
    errors: List[str] = []
    summaries: List[str] = []

    # The DAG's edges come from here, in the two stored fields.
    if not (isinstance(raw_cited_lemmas, list) or isinstance(raw_cited_axioms, list)):
        cited_lemmas, cited_axioms = scan_citations(result, dag, axioms, suspended)
        if cited_lemmas or cited_axioms:
            ctx.ui.log(
                f"  Prover declared no citations; recovered "
                f"{', '.join(str(d) for d in [*cited_lemmas, *cited_axioms])} "
                f"from the result text.",
                verbose,
            )
    else:
        cited_lemmas, cited_axioms, unmatched = check_citations(
            raw_cited_lemmas, raw_cited_axioms, dag, axiom_ids, cite_suspended,
        )
        suspended_labels = [label for label, kind in unmatched if kind == "suspended"]
        unknown_labels = [label for label, kind in unmatched if kind != "suspended"]
        missing_axioms = [label for label, kind in unmatched if kind == "axiom"]
        if unknown_labels:
            errors.append(
                f"It cites result(s) that are neither a proved lemma nor an "
                f"axiom: {', '.join(unknown_labels)}. Cite only proved lemmas "
                f"and axioms you were given (or found with your lemma tools), "
                f"each by its exact id; cited_lemmas holds only lemma ids, "
                f"cited_axioms only axiom ids."
            )
            summaries.append(f"cites unknown {', '.join(unknown_labels)}")
        if suspended_labels:
            errors.append(
                f"It cites lemma(s) that are suspended — refuted, "
                f"uncertified, or standing on one that is — and may not be "
                f"built on: {', '.join(suspended_labels)}. Prove what you need "
                f"from them yourself, or use other results."
            )
            summaries.append(f"cites suspended {', '.join(suspended_labels)}")
        if missing_axioms:
            ctx.ui.log(
                f"  none of these is in axioms.toml: "
                f"{', '.join(missing_axioms)} — this run cannot add axioms. "
                f"If one is needed, ask the conjecture's maintainer to add "
                f"it, or have it proved as a lemma.",
                verbose,
            )

    # The computations the result rests on: each cited script id read back
    # from the prover's directory (files.Scripts.resolve), so what the node
    # records as a script's output is the harness's record, never the
    # model's.
    code: List[Dict[str, Any]] = []
    code_sources: Dict[str, Path] = {}
    if not raw_code_runs and computations.unknown_references(result, []):
        errors.append(
            "It refers to computations ([code:...]) but lists no script in "
            "code_runs. List the script id of every script the result rests "
            "on, or remove the references."
        )
        summaries.append("refers to computations it does not cite")
    elif raw_code_runs:
        if ctx.loop.code_dir is None:
            code_problems = ["this run has no code tools, so it can cite no scripts"]
        else:
            code, code_sources, code_problems, _names = files.Scripts(
                ctx.loop.code_dir / "prover"
            ).resolve(_as_list(raw_code_runs))
        if not code_problems:
            code_problems = computations.unknown_references(result, code)
        if code_problems:
            errors.append(
                f"Its code_runs: {'; '.join(code_problems)}. List only the "
                f"script ids of scripts whose last run is ok, as run_code "
                f"reported them."
            )
            summaries.append(f"code_runs: {'; '.join(code_problems)}")

    if errors:
        return model_errors.Rejected(errors, summary="; ".join(summaries))
    if code:
        ctx.ui.log(
            f"  The result rests on {len(code)} computation(s): "
            + ", ".join(f"{computations.short(e)} ({e['lang']})" for e in code),
            verbose,
        )
    return _ProverReply(
        result=result,
        status=_prover_status(res),
        cited_lemmas=list(cited_lemmas or []),
        cited_axioms=list(cited_axioms or []),
        code=code,
        code_sources=code_sources,
        code_runs=_as_list(raw_code_runs),
    )


def _proof_loop(
    ctx,
    *,
    verbose: bool,
    conjecture: str,
    prover_sys: str,
    reviser_sys: str,
    axiom_block: str,
    reviser_axiom_block: str,
    axioms: List[Dict[str, Any]],
    verifier_sys: Dict[str, str],
    axiom_ids: Set[str],
    initial: Optional[Dict[str, Any]],
    fresh_target: Optional[Dict[str, Any]],
    on_round,
    on_proof,
    get_dag,
    toggle_hotkey,
    should_stop=None,
    audit_citations: bool = False,
    never_cite=None,
    objections_for: Callable[[Dag, str], str] | None = None,
    opening: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Steps 2-5 of the proof loop: prover -> verifiers -> reviser, shared
    by every worker of proofs run and by proofs repair.

    The prover investigates the statement and sets its status: "Proved",
    and its result goes to the verifiers; or "Other" — reported not proved
    by the prover — and its result, the investigation, skips the verifiers
    and goes straight to the reviser. Either way the reply is checked
    first (_check_prover_reply): its format, its citations and its
    computations. A reply that fails the check is a model error, which the
    prover corrects within the round (model_errors.ask) at no cost to the
    budget; a usable reply's round counts as an attempt.

    The loop keeps one lemma id from start to finish. The reviser's
    revise_statement and new_lemma both replace the statement under that
    id: a revision keeps the attempt budget, a new lemma starts it again
    from 1 with a clean slate — at most run.max_new_lemmas times; past that
    the reviser is told new_lemma is not available, and one it chooses
    anyway is taken as a revised statement. Once the lemma has run out of
    context run.split_after_overflows times since it was last replaced (the
    prover's call, or a verifier's with no verdict), a round that overflows
    may only be answered with a new lemma; with none left, the lemma is
    given up for this pass. The reviser's prompt shows only the actions it
    is offered (prompts.reviser_system). The reviser is not called
    after the last prover round, where nothing it decided would be tried.
    In proofs run the id is a candidate's, which nothing cites; in proofs
    repair it is the repaired lemma's, and the caller publishes a proof of
    the stored statement as a reproof under it and a proof of any other
    statement as a new lemma under a new id (a statement never changes
    under an id).

    `should_stop`, when given, is polled before every prover round,
    between the prover's corrections, and while an unreachable server is
    waited out: the
    run's workers pass its stop test so a resolution or a Ctrl-C
    stops a loop between rounds instead of letting it spend the rest of its
    prover budget on a lemma no one will keep. A stop returns the current
    position marked "stopped" — the last on_round already published the
    resumable round, so the caller keeps it for the next run. proofs repair
    passes nothing (its stop is the KeyboardInterrupt).

    `initial` is the in-flight state a cancelled prover round left behind
    (None for a fresh start); when given, the engine re-runs that round with
    that feedback instead of starting from attempt 1. `fresh_target` is the
    lemma the caller picked for a fresh start; it is ignored when resuming.

    When audit_citations is enabled (agent-produced proofs in proofs run),
    the post-acceptance stage checkpoints the sampled direct citations and
    passes their completed checks to on_proof for publication with the node.

    The engine never touches the DAG or the checkpoint itself: `on_round` is
    called at the start of each prover round and at each step within it
    (the prover's output, an overflow's partial work, a verifier batch, the
    citation audit) with the in-flight state as it then stands (the caller
    publishes it in memory and schedules or forces a checkpoint), and `on_proof`
    is called with the lemma's DAG node when a proof survives all three
    verifier checks, and with the node's hash as the verifiers checked it
    (_verified_hash), which the caller hands to commit_lemma_to_dag (the
    caller returns the committed id, or None to take ownership of the proof
    and its scratch directory until publication).
    The reject list is the caller's too: the engine only reports, in
    "exhausted", whether the lemma it ended on spent every prover round.

    The suspension (see suspension.py) is recomputed at every round from
    the DAG get_dag() returns: the prover's context and the reviser's
    view of the DAG omit the suspended lemmas, so the proof cannot build on
    them. A target that restates a suspended lemma's statement is a fresh
    proof, not a build on the suspended lemma: it is committed under a new
    id of its own, and the suspended lemma is lifted only by proofs verify
    or proofs
    repair re-accepting it.

    `never_cite`, when given, is called with each round's DAG and returns
    lemmas withheld from the round as if suspended: proofs repair passes the
    repaired lemma and everything above it, which a live refresh can bring
    back from suspension (another process re-verifies the lemma) and which
    its new proof would close a citation cycle through.

    `objections_for` lets a repair supply the verifier prompt block for
    this candidate's hash on the round's snapshot. A repeat that fails
    these checks goes to the reviser like any other rejected attempt.

    `opening`, when given (proofs repair, on a lemma whose stored proof
    cites lemmas the repair replaced), runs a reviser round before the
    first prover round, on a failure the reviser is not otherwise shown: a
    proof that no longer stands. Its keys: "proof", the stored proof;
    "review", why it no longer stands (each lemma it cites that the repair
    replaced, and what replaced it), which the next prover round is shown
    with the proof; and "cited", the lemma ids the reviser is shown in full.
    The reviser's decision sets up the first prover round, as any reviser
    decision sets up the next, and costs no prover round.

    Returns {"proved", "exhausted", "lemma_id", "committed_id", "target",
    "result", "attempt_notes", "rounds", "stopped"}. result is the prover's
    last result (a proof or an investigation; on a stop, the text of
    last_result). rounds is the number of prover rounds the call ran, over
    every statement it tried. exhausted is True when the final target
    (after any new or revised statements) went through all
    run.max_proof_attempts prover rounds unproved — the one outcome the
    caller puts on the reject list, whatever ended the last round (a
    rejected proof, a report of no proof, or an overflow). A lemma given up
    early (run.max_model_errors unusable replies in a row, or a prompt too
    large to send) or stopped is not. committed_id is the id the
    proof was committed under (None when uncommitted); the caller's on_proof
    decides it. lemma_id is the id the loop started with, and the caller
    frees its buffer slot by it. The caller records the final target when
    exhausted and clears its in-flight state; the engine leaves no other
    traces.
    """
    resuming = initial is not None
    in_flight = initial if initial is not None else {}
    result = ""  # bound before the return; the overflow-break paths skip the assignment
    committed_id: Optional[str] = None  # set when on_proof commits

    if resuming:
        lemma_id = in_flight["lemma_id"]
        target: Dict[str, Any] = in_flight["target"]
    else:
        lemma_id = fresh_target["id"]
        # The target is the statement only: the candidate's other fields
        # (priority, notes) steer the loops, not the prover.
        target: Dict[str, Any] = {
            "id": lemma_id,
            "statement": fresh_target["statement"],
        }
    # What the next prover round is shown besides the statement, only ever
    # from the most recent failure, never the history of every attempt:
    # prev_attempt, the previous round's result — a proof the verifiers
    # rejected, an investigation reported not proved, or the partial work of
    # an overflow (prev_kind) — with prev_statement, the statement it was an
    # attempt at (an earlier one, after a revision); review, the verifier's
    # rejection of it ("" when no verifier ran); and feedback, the
    # reviser's message (apply_revision()). A new lemma clears all but the
    # feedback. new_lemmas counts the times the reviser has replaced the
    # lemma (run.max_new_lemmas); overflows, the rounds since then that ran
    # out of context (run.split_after_overflows); relied_on, the lemmas the
    # reviser named for the next prover round, its whole lemma window ([]:
    # the strategy chooses). An unusable prover reply never reaches
    # any of this: the prover corrects it within its round (model_errors).
    if resuming:
        prev_attempt = str(in_flight.get("prev_attempt") or "")
        prev_kind = str(in_flight.get("prev_kind") or "")
        prev_statement = str(in_flight.get("prev_statement") or "")
        review = str(in_flight.get("review") or "")
        feedback = str(in_flight.get("feedback") or "")
        new_lemmas = int(in_flight.get("new_lemmas") or 0)
        overflows = int(in_flight.get("overflows") or 0)
        relied_on: List[str] = [str(i) for i in _as_list(
            in_flight.get("lemmas_relied_on"))]
        attempt_notes: List[str] = list(in_flight.get("attempt_notes") or [])
        first_attempt = in_flight["attempt"]
        last_result: Optional[Dict[str, str]] = in_flight.get("last_result")
        # The scripts the last result cited (their ids), which the next
        # prover round is shown again (the carry-over), until the reviser
        # replaces the lemma with a new one.
        last_code_runs: List[Any] = _as_list(in_flight.get("last_code_runs"))
    else:
        prev_attempt = prev_kind = prev_statement = ""
        review = ""
        feedback = ""
        new_lemmas = 0
        overflows = 0
        relied_on = []
        attempt_notes: List[str] = []
        first_attempt = 1
        last_result = None
        last_code_runs: List[Any] = []
    # A loop resuming past its prover call (stage verify or revise; see
    # core/checkpoint.py): the prover's saved output stands in for the
    # call, once, and the verdicts saved with it for the verifiers that
    # had finished. If the saved result no longer stands — a citation that
    # stopped resolving, a script gone from the scratch directory — the
    # round is re-run from the prover, at no cost to the lemma's budget.
    restore: Optional[Dict[str, Any]] = None
    if resuming and in_flight.get("stage") in ("verify", "revise", "citations") \
            and in_flight.get("result"):
        restore = dict(in_flight, prover_model=str(in_flight.get('prover_model') or ''),
                       verdicts=list(in_flight.get('verdicts') or []))
    proved = False
    attempt = first_attempt
    # The prover rounds this call has run (a usable reply or an overflow
    # each; corrections are not rounds), across every statement the loop
    # tried, for the caller's report.
    rounds = 0
    # `attempt` is a while-loop counter rather than a for-range because the
    # reviser can reset it: a new lemma starts its own prover rounds from 1
    # (apply_revision()).

    def record_result(text: str, kind: str) -> None:
        """Keep the prover's latest output for the operator, who reads it
        in the checkpoint (last_result): its text, its kind ("proof",
        "investigation" or "partial") and the statement it answered. Set in
        this round's in-flight state; the caller's next on_round saves it.
        No code reads it, and it is never cleared while the loop runs."""
        nonlocal last_result
        last_result = {"result": text, "kind": kind,
                       "statement": target["statement"]}
        in_flight_state["last_result"] = last_result

    def last_round() -> bool:
        """Whether this is the lemma's last prover round: a reviser's
        decision on it would never be tried, so none is asked for."""
        return not settings_mod.below(attempt, ctx.settings.max_proof_attempts)

    def must_split(overflowed: bool) -> bool:
        """Whether this round may only be answered with a new lemma: it
        overflowed (the prover's call, or a verifier's with no verdict) and
        the lemma has overflowed run.split_after_overflows times since it
        was last replaced, this round included."""
        return overflowed and not settings_mod.below(
            overflows, ctx.settings.split_after_overflows)

    def offered_actions(overflowed: bool) -> Tuple[str, ...]:
        """The reviser's actions this round, the only ones its prompt shows
        (prompts.reviser_system): "keep" and "revise_statement" unless the
        round must be split (must_split), "new_lemma" until the loop has used
        up its new lemmas (run.max_new_lemmas). Empty when the round must be
        split and no new lemma is left."""
        split = must_split(overflowed)
        new_left = settings_mod.below(new_lemmas, ctx.settings.max_new_lemmas)
        return tuple(a for a in REVISER_ACTIONS
                     if (new_left if a == "new_lemma" else not split))

    def give_up_unsplit(failed_note: str) -> None:
        """The round must be split but the loop has no new lemma left: note
        it and give the lemma up for this pass, without a reviser call it
        could not answer. The caller breaks out of the loop."""
        ctx.ui.log(
            f"{lemma_id} must be replaced with a new lemma after running out "
            f"of context (run.split_after_overflows), but it has been "
            f"replaced {new_lemmas} time(s) already (run.max_new_lemmas); "
            f"giving it up for this pass.",
            verbose,
        )
        attempt_notes.append(failed_note)
        attempt_notes.append(
            "The lemma had to be replaced with a new one after running out "
            "of context, and no new lemma was left; it was given up for "
            "this pass.")

    def chosen_action(revision_res: Dict[str, Any],
                      offered: Tuple[str, ...]) -> str:
        """The reviser's action: one it was not offered is logged, and one
        that is not an action at all (or none) is taken as "keep"."""
        action = str(revision_res.get("action") or "").strip().lower()
        if action not in offered:
            ctx.ui.log(
                f"The reviser's action {action or '(none)'!r} is not one it "
                f"was offered ({', '.join(offered)}).",
                verbose,
            )
        return action if action in REVISER_ACTIONS else "keep"

    def give_up_without_reviser(note: str) -> None:
        """The last round failed: note it and end the loop, without a
        reviser call whose decision nothing would try."""
        nonlocal attempt
        attempt_notes.append(note)
        ctx.ui.log(
            f"That was the last prover round for {lemma_id}; not asking the "
            f"reviser.",
            verbose,
        )
        attempt += 1

    def apply_revision(action: str, text: str, new_stmt: str, result: str,
               kind: str, verdict: str, lemmas: List[str],
               next_round: bool = True) -> None:
        """Set up the next prover round from the reviser's decision on this
        one (next_round: on the opening, which no prover round came
        before, the first): result (of kind prev_kind), the verdict ("" when
        none ran), and the reviser's feedback, text. keep, or a decision
        with no usable statement: the prover is shown result, the verdict
        and the feedback. revise_statement: the same, result marked as an
        attempt at the earlier statement; the lemma keeps its id and its
        budget. new_lemma: the new statement replaces the target under the
        same id, with a fresh budget, and the prover is shown only the
        feedback. In every case the next round's lemma window is `lemmas`,
        the ones the reviser named, or the strategy's choice for none."""
        nonlocal target, prev_attempt, prev_kind, prev_statement, review
        nonlocal feedback, attempt, attempt_notes, last_code_runs, new_lemmas
        nonlocal overflows, relied_on
        feedback = text
        relied_on = list(lemmas)
        if action == "new_lemma" and new_stmt \
                and not settings_mod.below(new_lemmas, ctx.settings.max_new_lemmas):
            ctx.ui.log(
                f"Reviser chose new_lemma, but {lemma_id} has been replaced "
                f"{new_lemmas} time(s) already (run.max_new_lemmas); taking it "
                f"as a revised statement, with no fresh budget.",
                verbose,
            )
            action = "revise_statement"
        if action == "new_lemma" and new_stmt:
            new_lemmas += 1
            ctx.ui.log(
                f"Reviser replaced the statement of {lemma_id} with a new "
                f"lemma.\nOld:\n{target['statement']}\nNew:\n{new_stmt}",
                verbose,
            )
            target = {"id": lemma_id, "statement": new_stmt}
            prev_attempt = prev_kind = prev_statement = review = ""
            last_code_runs = []
            overflows = 0
            attempt_notes = [
                f"The reviser replaced the statement with a new lemma "
                f"({settings_mod.of_limit(new_lemmas, ctx.settings.max_new_lemmas)})."
            ]
            attempt = 1
            return
        prev_attempt, prev_kind = result, kind
        prev_statement = target["statement"]
        review = verdict
        if action == "revise_statement" and new_stmt and new_stmt != target["statement"]:
            ctx.ui.log(
                f"Reviser revised the statement of {lemma_id}.\nOld:\n"
                f"{target['statement']}\nNew:\n{new_stmt}",
                verbose,
            )
            target = {"id": lemma_id, "statement": new_stmt}
            attempt_notes.append(f"The reviser revised the statement: {new_stmt}")
        elif action != "keep":
            ctx.ui.log(
                f"Reviser chose {action} but gave no usable statement; "
                f"keeping the statement.",
                verbose,
            )
        else:
            ctx.ui.log(
                "The prover re-tries with its previous attempt"
                + (", the verdict" if verdict else "")
                + (" and the reviser's feedback." if text else "."),
                verbose,
            )
        if text:
            attempt_notes.append(f"Reviser's feedback: {text}")
        if next_round:
            attempt += 1

    def ask_reviser(
        dag: Any, suspended: Any, failure_block: str, parts: Dict[str, str],
        result: str, kind: str, verdict: str, cited: List[str],
        failed_note: str, *, overflowed: bool = False, next_round: bool = True,
    ) -> str:
        """Step 5, the reviser: shown the target and failure_block (the
        failed result, of kind prev_kind, and verdict, why it failed), with
        the lemmas cited in full; its decision sets up the next prover
        round (apply_revision; next_round False on the opening, see
        `opening`). parts are failure_block's pieces, for _fit_prompt's
        report should the prompt not fit. Returns "applied"; "given_up"
        when the round had to be split and no new lemma was left
        (give_up_unsplit; the caller ends the loop); "unanswered" when the
        reviser call came back with nothing to apply, a stop among them,
        failed_note not yet noted."""
        offered = offered_actions(overflowed=overflowed)
        if not offered:
            give_up_unsplit(failed_note)
            return "given_up"
        rev_sys = reviser_system(reviser_sys, offered)
        # The reviser is shown the lemmas the failed attempt cited.
        strategies.for_reviser(ctx, cited)

        def build_reviser() -> Tuple[str, Optional["tools_mod.ToolSet"]]:
            return (
                f"Conjecture:\n{conjecture}\n\n"
                f"Proved lemmas so far:\n{json.dumps(planner_dag_view(ctx, dag, suspended), indent=2)}"
                f"{reviser_axiom_block}\n\n"
                f"Target lemma:\n{json.dumps(target, indent=2)}\n\n"
                f"{check_comments_block(ctx, lemma_id)}"
                f"{failure_block}",
                agent_tools(ctx, "reviser", dag, suspended),
            )
        reviser_user, reviser_tools = _fit_prompt(
            ctx,
            "reviser", rev_sys, build_reviser, verbose,
            parts={
                "the conjecture": conjecture,
                "the axioms block": reviser_axiom_block,
                "the lemma": json.dumps(target, indent=2),
                **parts,
            },
        )
        answer = _reason_until_answered(
            ctx,
            should_stop, verbose,
            rev_sys, reviser_user, "reviser",
            tools=reviser_tools,
        )
        if answer is None:
            return "unanswered"
        revision_text, _revision_status, _partial = answer
        toggle_hotkey()

        revision_res: Dict[str, Any] = {}
        if revision_text:
            revision_res = _parse_reviser_decision(
                ctx, revision_text, verbose, offered)
        elif _revision_status == "too_large":
            # Not re-sent: the same prompt would not fit any better. The
            # prover's next round, a different prompt, goes ahead.
            ctx.ui.log(
                "The reviser's prompt does not fit the context window even "
                "with no lemmas shown in full (its largest parts are logged "
                "above); the statement is kept, with no feedback.",
                verbose,
            )
        elif _revision_status == "ceiling":
            ctx.ui.log(
                "The reviser ran out of its context window without "
                "deciding; its partial work is discarded, and the statement "
                "is kept, with no feedback.",
                verbose,
            )
        else:
            ctx.ui.log(
                "Reviser returned nothing; the statement is kept, with no "
                "feedback.",
                verbose,
            )

        # A decision with no usable action keeps the statement.
        action = chosen_action(revision_res, offered)
        attempt_notes.append(failed_note)
        apply_revision(
            action,
            str(revision_res.get("feedback") or "").strip(),
            str(revision_res.get("new_statement") or "").strip(),
            result, kind, verdict,
            _relied_on(revision_res),
            next_round=next_round,
        )
        return "applied"

    if opening is not None and not resuming:
        # proofs repair: the reviser first, on the stored proof and why it
        # no longer stands; its decision sets up the first prover round.
        dag = get_dag()
        suspended = dag.suspension().suspended
        if never_cite is not None:
            suspended = suspended | frozenset(never_cite(dag))
        superseded = str(opening.get("proof") or "")
        why = str(opening.get("review") or "")
        ctx.ui.log(
            f"{lemma_id}: its proof cites lemmas that no longer stand; asking "
            f"the reviser whether the lemmas that replaced them will do.",
            verbose,
        )
        if ask_reviser(
            dag, suspended,
            f"A proof that no longer stands (proofs repair):\n{why}\n\n"
            f"The proof (accepted before; it cites the lemmas that no longer "
            f"stand):\n{superseded}",
            {"the proof": superseded, "why it no longer stands": why},
            superseded, "superseded", why,
            [str(i) for i in opening.get("cited") or []],
            "The stored proof cites lemmas that no longer stand.",
            next_round=False,
        ) == "unanswered":
            # The first prover round is shown the stored proof and why it
            # no longer stands, with no feedback.
            prev_attempt, prev_kind, review = superseded, "superseded", why
            prev_statement = target["statement"]
            attempt_notes.append(
                "The stored proof cites lemmas that no longer stand.")

    while settings_mod.within(attempt, ctx.settings.max_proof_attempts):
        # Each attempt's check starts on the verifiers' own model: a
        # fallback (--with-fallback) lasts one check and its certificate.
        unpin_verifiers(ctx)
        # First: a refresh can stop the run (another run's proof settled
        # the conjecture), and then this round must not begin.
        dag = get_dag()
        if should_stop is not None and should_stop():
            return {
                "proved": False,
                "exhausted": False,
                "lemma_id": lemma_id,
                "committed_id": None,
                "target": target,
                "result": last_result["result"] if last_result else "",
                "attempt_notes": attempt_notes,
                "rounds": rounds,
                "stopped": True,
            }
        # The suspension as this round stands (see suspension.py),
        # recomputed with the DAG rather than taken once per lemma: a
        # sibling loop's commit, or a certificate that failed to
        # land, changes it between rounds, and a lemma suspended since the
        # last round must not be offered to the prover in this one.
        suspended = dag.suspension().suspended
        if never_cite is not None:
            suspended = suspended | frozenset(never_cite(dag))
        # The lemmas this prover round is shown (strategies.py): only the
        # ones the last reviser named, none at first; it finds the rest with
        # the tools.
        strategies.for_prover(ctx, relied_on)
        # Checkpoint: this prover round is now the resumable position, and
        # every step of it below publishes where it got to (stage, the
        # prover's output, each verdict). If the run is cancelled inside
        # it, the next run resumes at that step — the interrupted call is
        # lost, nothing completed before it is.
        saved, restore = restore, None
        restoring = saved is not None
        in_flight_state = {
            "lemma_id": lemma_id,
            "target": target,
            "attempt": attempt,
            "prev_attempt": prev_attempt,
            "prev_kind": prev_kind,
            "prev_statement": prev_statement,
            "review": review,
            "feedback": feedback,
            "new_lemmas": new_lemmas,
            "overflows": overflows,
            "lemmas_relied_on": relied_on,
            "attempt_notes": attempt_notes,
            "last_result": last_result,
            "last_code_runs": last_code_runs,
            "code_dir": ctx.loop.code_dir.name if ctx.loop.code_dir else "",
            "stage": saved["stage"] if restoring else "prove",
            "result": saved["result"] if restoring else None,
            "prover_model": saved["prover_model"] if restoring else "",
            "verdicts": saved["verdicts"] if restoring else [],
        }
        if restoring and saved['stage'] == 'citations':
            in_flight_state.update(audit_hash=saved['audit_hash'], checks=saved['checks'])
        on_round(in_flight_state)
        ctx.status(
            lemma=lemma_id,
            attempt=settings_mod.of_limit(attempt, ctx.settings.max_proof_attempts),
        )
        ctx.ui.log(
            f"Proof attempt "
            f"{settings_mod.of_limit(attempt, ctx.settings.max_proof_attempts)} "
            f"for {lemma_id}.",
            verbose,
        )

        # ---------------- Step 2: Prover ----------------
        # prover.md instructs the model to reply with {"cited_lemmas",
        # "cited_axioms", "result", "status"} — the two
        # citation lists are separate: lemma ids, and axiom ids; status is
        # "Proved" (result is a proof) or "Other" (result is the prover's
        # investigation). We parse that JSON locally
        # rather than via a second model call, so the proof text can never
        # be abridged or paraphrased. Every reply goes through
        # _check_prover_reply: one the code cannot use is a model error,
        # which the prover corrects within this round (model_errors.ask),
        # shown its reply and what was wrong with it; a correction never
        # costs the lemma a round. A restored round's saved output keeps
        # the result under "proof", with its status beside it, and is
        # checked the same way: one that no longer stands re-runs the round
        # from the prover.
        def check(text: str, status: str, partial: Optional[Dict[str, str]]) -> Any:
            return _check_prover_reply(
                ctx, text, status, partial, verbose=verbose, dag=dag,
                axioms=axioms, axiom_ids=axiom_ids, suspended=suspended,
                # A proof resumed at its citation checks already passed its
                # verifiers with these edges, and a suspension since
                # (perhaps from its own recheck) is inherited at commit.
                # Any earlier step re-checks them, so a newly suspended
                # citation sends the round back to the prover.
                cite_suspended=(
                    () if audit_citations and restoring
                    and saved['stage'] == 'citations' else suspended
                ),
            )

        if restoring:
            ctx.ui.log(
                f"Resuming {lemma_id} at its {saved['stage']} step, with "
                f"the prover's saved output.",
                verbose,
            )
            reply = check(json.dumps(saved["result"]), "", None)
            if isinstance(reply, model_errors.Rejected):
                _restore_failed(ctx, in_flight_state, reply.short(), verbose)
                continue
            # The model that wrote this proof, for the lemma record: the
            # one saved with it, which a resumed run on another model did
            # not write ("" when not known).
            prover_model = saved["prover_model"]
        else:
            # The carry-over: the scripts the last result cited, shown again
            # so the prover can cite them unchanged or edit them. They are
            # the only files the prover's directory keeps from earlier
            # rounds — no other file's text is in the new call's context.
            carry = ""
            if ctx.loop.code_dir is not None and ctx.loop.code_loop:
                prover_files = files.Scripts(ctx.loop.code_dir / "prover")
                c_entries, c_sources, _problems, c_names = \
                    prover_files.resolve(last_code_runs)
                prover_files.keep_only(c_names)
                carry = files.carried_block(c_entries, c_names, c_sources)

            # The previous attempt, marked as one at an earlier statement
            # when the reviser has revised it since.
            previous = ""
            if prev_attempt:
                head = _PREVIOUS_HEADS.get(prev_kind, "Previous attempt")
                if prev_statement and prev_statement != target["statement"]:
                    head += (f", at an earlier version of the statement:\n"
                             f"{prev_statement}\n\nThe attempt")
                previous = f"\n{head}:\n{prev_attempt}\n"

            # proofs repair --comments, on the lemma it repairs.
            comments = check_comments_block(ctx, lemma_id)
            review_head = _REVIEW_HEADS.get(
                prev_kind, "The verifier's rejection of the previous attempt")

            def build_prover() -> Tuple[str, Optional["tools_mod.ToolSet"]]:
                return (
                    f"Available proved lemmas:\n"
                    f"{json.dumps(prover_context(ctx, dag, suspended), indent=2)}"
                    f"{axiom_block}\n\n"
                    f"Statement to investigate:\n{json.dumps(target, indent=2)}\n"
                    + previous
                    + (
                        f"\n{review_head}:\n"
                        f"{review}\n"
                        if review
                        else ""
                    )
                    + (f"\nThe reviser's feedback:\n{feedback}\n" if feedback else "")
                    + (f"\n{comments}" if comments else "")
                    + (f"\n\n{carry}" if carry else "")
                    + (f"\n\n{ctx.code.answer_note}" if ctx.code.answer_note else ""),
                    agent_tools(ctx, "prover", dag, suspended),
                )
            # An unreachable server is waited out, not counted; a stop
            # while waiting, or between corrections, re-runs the round from
            # the top, where it is noticed.
            outcome = model_errors.ask(
                ctx, "prover", prover_sys, build_prover, check,
                parts={
                    "the axioms block": axiom_block,
                    "the lemma": json.dumps(target, indent=2),
                    "the previous attempt": previous,
                    "the review": review,
                    "the feedback": feedback,
                    "the comments": comments,
                    "the carried computations": carry,
                },
                recovery=prev_attempt if prev_kind == "partial" else "",
                should_stop=should_stop, verbose=verbose,
                after_call=toggle_hotkey, label=f"for {lemma_id}",
            )
            attempt_notes.extend(
                f"Prover attempt {attempt}: model error ({r.short()})."
                for r in outcome.history
            )
            if outcome.stopped:
                continue
            if outcome.too_large:
                # The prompt, not the lemma, is what does not fit: the
                # lemma was never attempted, so it is not put on the reject
                # list, and re-sending the same prompt would fail the same
                # way. Given up for this pass, with a note that says why.
                ctx.ui.log(
                    f"The prover's prompt for {lemma_id} does not fit the "
                    f"context window even with no lemmas shown in full (its "
                    f"largest parts are logged above); giving the lemma up "
                    f"for now, unattempted.",
                    verbose,
                )
                attempt_notes.append(
                    f"Prover attempt {attempt}: not attempted — the prover's "
                    f"prompt did not fit the context window. This says "
                    f"nothing about the lemma itself."
                )
                break
            if outcome.rejected is not None:
                # No usable reply, corrections and all: the statement was
                # never really tried, so the lemma is given up for this
                # pass and kept off the reject list.
                ctx.ui.log(
                    f"Giving {lemma_id} up for this pass: none of the "
                    f"prover's replies could be used.",
                    verbose,
                )
                attempt_notes.append(
                    f"Prover attempt {attempt}: given up after "
                    f"{len(outcome.history)} unusable replies in a row. This "
                    f"says nothing about the lemma itself."
                )
                break
            reply = outcome.value
            prover_model = _served_model(ctx, "prover")
        rounds += 1

        if isinstance(reply, _Overflow):
            overflows += 1
            # The prover exhausted the window and the compaction rescue
            # (bounded by llm.max_compaction_passes) could not finish it. The
            # partial work, compacted one last time (_check_prover_reply),
            # is still worth reading: the reviser decides from it as from
            # any failure. A new call starts again from its prompt, so
            # keeping the statement and sending the prover back with its
            # partial work is another rescue, not a repeat of the overflow.
            report = reply.report
            # Publish the full partial work for the next checkpoint while
            # the reviser works from a fitted excerpt. The stage stays
            # "prove": a resumed run re-runs this round from the prover.
            record_result(report, "partial")
            on_round(in_flight_state)
            if last_round():
                ctx.ui.log(
                    f"Lemma {lemma_id} overflowed the context window, and "
                    f"compaction could not finish it.",
                    verbose,
                )
                give_up_without_reviser(
                    f"Prover attempt {attempt}: overflowed the context window.")
                continue
            offered = offered_actions(overflowed=True)
            if not offered:
                give_up_unsplit(
                    f"Prover attempt {attempt}: overflowed the context window.")
                break
            rev_sys = reviser_system(reviser_sys, offered)
            # The reviser is shown the lemmas the partial work relied on.
            strategies.for_reviser(ctx, lemmas_relied_on(report) or [])
            ctx.ui.log(
                f"Lemma {lemma_id} overflowed the context window, and "
                f"compaction could not finish it; asking the reviser how to "
                f"go on from the partial work.",
                verbose,
            )
            overflow_block = (
                f"The prover ran out of its context window before it "
                f"finished, and summarising its reasoning to resume from "
                f"the cut did not let it finish. "
                f"Its partial work (not verified):\n\n{report}"
            )

            def build_overflow() -> Tuple[str, Optional["tools_mod.ToolSet"]]:
                return (
                    f"Conjecture:\n{conjecture}\n\n"
                    f"Proved lemmas so far:\n{json.dumps(planner_dag_view(ctx, dag, suspended), indent=2)}"
                    f"{reviser_axiom_block}\n\n"
                    f"Target lemma:\n{json.dumps(target, indent=2)}\n\n"
                    f"{check_comments_block(ctx, lemma_id)}"
                    f"{overflow_block}",
                    agent_tools(ctx, "reviser", dag, suspended),
                )
            overflow_user, overflow_tools = _fit_prompt(
                ctx,
                "reviser", rev_sys, build_overflow, verbose,
                parts={
                    "the conjecture": conjecture,
                    "the axioms block": reviser_axiom_block,
                    "the lemma": json.dumps(target, indent=2),
                    "the partial work": report,
                },
                recovery=report,
            )
            answer = _reason_until_answered(
                ctx,
                should_stop, verbose,
                rev_sys, overflow_user, "reviser",
                tools=overflow_tools,
            )
            if answer is None:
                continue
            revision_text, _revision_status, _revision_partial = answer
            toggle_hotkey()
            if _revision_status == "too_large":
                # Not re-sent: it would not fit any better. With no
                # decision the statement is kept, with no feedback.
                ctx.ui.log(
                    "The reviser's prompt for the overflow does not fit the "
                    "context window even with no lemmas shown in full (its "
                    "largest parts are logged above).",
                    verbose,
                )
            elif _revision_status == "ceiling":
                ctx.ui.log(
                    "The reviser ran out of its context window without "
                    "deciding; its partial work is discarded.",
                    verbose,
                )
            revision_res = _parse_reviser_decision(
                ctx, revision_text, verbose, offered)
            action = chosen_action(revision_res, offered)
            attempt_notes.append(
                f"Prover attempt {attempt}: overflowed the context window."
            )
            apply_revision(
                action,
                str(revision_res.get("feedback") or "").strip(),
                str(revision_res.get("new_statement") or "").strip(),
                report, "partial", "", _relied_on(revision_res),
            )
            continue

        # The reply is usable: the prover's result for this round (a proof,
        # or an investigation when it reported the lemma not proved) — what
        # the verifiers check, or the reviser reads, and what the
        # checkpoint records.
        result = reply.result
        status = reply.status
        reported = status == OTHER
        cited_lemmas, cited_axiom_ids = reply.cited_lemmas, reply.cited_axioms
        code, code_sources = reply.code, reply.code_sources
        last_code_runs = reply.code_runs
        record_result(result, "investigation" if reported else "proof")

        # A proof: the lemma record it would be committed as, and the
        # record's hash over the DAG the verifiers are shown
        # (_verified_hash) — what every verdict records, and what the
        # commit certifies. An investigation is never verified or
        # committed, so it has neither.
        proof_node: Optional[Dict[str, Any]] = None
        verified_hash: Optional[str] = None
        if not reported:
            proof_node = {
                "statement": target["statement"],
                "proof": result,
                "cited_lemmas": list(cited_lemmas or []),
                "cited_axioms": list(cited_axiom_ids or []),
            }
            if code:
                proof_node["code"] = code
                # Not stored: where the scripts are until the commit copies
                # them into code/ (computations.store).
                proof_node["_code_sources"] = code_sources
            # Not hashed: the model the lemma record names (dag._record).
            proof_node["_model"] = prover_model
            verified_hash = _verified_hash(dag, proof_node)

        # Checkpoint: the prover's output for this round, so a cancelled
        # run resumes at the verifiers (or, for a result reported not
        # proved, at the reviser) instead of re-running the prover.
        if not restoring:
            in_flight_state["stage"] = "revise" if reported else "verify"
            in_flight_state["result"] = dict(result=result, status=status, cited_lemmas=cited_lemmas,
                                             cited_axioms=cited_axiom_ids, code_runs=last_code_runs)
            in_flight_state["prover_model"] = prover_model
            in_flight_state["verdicts"] = []
            on_round(in_flight_state)

        all_cited = [*cited_lemmas, *cited_axiom_ids]
        what = "Investigation (reported not proved)" if reported else "Proof"
        if all_cited:
            ctx.ui.log(
                f"{what} generated for {lemma_id} ({len(result)} chars, "
                f"cites: "
                f"{', '.join(str(d) for d in all_cited)}).",
                verbose,
            )
        else:
            ctx.ui.log(
                f"{what} generated for {lemma_id} ({len(result)} chars, "
                f"no citations).",
                verbose,
            )

        # ---------------- Step 3: the three verifier checks -----------
        # Three atomic checks, one per verifier agent, in the order
        # verifier_1, verifier_2, verifier_3. Each is a single call to its
        # own agent; one reject ends the counting and carries its
        # reasoning to the reviser; only a proof that survives all three
        # is accepted.
        objections = (objections_for(dag, verified_hash)
                      if objections_for is not None and verified_hash is not None else "")
        verifier_user = (
            f"Cited results (statements of exactly the lemmas and "
            f"axioms the proof declares it used):\n"
            f"{json.dumps(verifier_context(dag, cited_lemmas, cited_axiom_ids, axioms), indent=2)}\n\n"
            f"{objections}"
            f"{check_comments_block(ctx, lemma_id)}"
            f"Target lemma:\n{json.dumps(target, indent=2)}\n\n"
            f"Proposed proof:\n{result}"
            + computations_block(ctx, {"code": code}, code_sources)
        )
        steps = verifier_steps({"code": code})

        def run_check() -> Tuple[Optional[str], bool, Optional[Tuple[int, str, str]], Set[str]]:
            """The round's verifier checks: (the rejection's justification,
            whether a stop came while waiting, the first missing verdict:
            its step, justification and decision, the verifiers that
            explicitly accepted — saved or new).
            Run again from the start on the fallback model when a
            verifier's call fails over (with_verifier_failover); the
            verdicts the verifiers' own model gave are then dropped by the
            saved-verdict filter, as no longer from the model in use."""
            reject_just: Optional[str] = None
            stopped = False
            # The verdicts a resumed round saved: each counts only while the
            # proof's hash is the one it checked and it came from the model
            # this run uses; any other is dropped and its verifier runs again.
            kept = [
                v for v in in_flight_state["verdicts"]
                if v.get("hash") == verified_hash
                and _same_model(ctx, VERIFIER_ROLE, v.get("model", ""),
                                v.get("requested", ""))
            ]
            if len(kept) < len(in_flight_state["verdicts"]):
                # The parent may now be rejected or revised; do not lose completed
                # checks of its original citations if its batch is abandoned.
                citation_checks.recover_checks(ctx, [in_flight_state])
                ctx.ui.log(
                    f"  {len(in_flight_state['verdicts']) - len(kept)} saved "
                    f"verdict(s) on {lemma_id} no longer apply (the proof's hash "
                    f"or the model changed); those verifiers run again.",
                    verbose,
                )
            in_flight_state["verdicts"] = kept
            saved_verdicts = {v["agent"]: v for v in kept}
            # A saved rejection (or missing verdict) settles the round as it
            # did when it came in; any other saved verdict stands in for its
            # verifier, and the rest run.
            missing: Optional[Tuple[int, str, str]] = None
            accepted: Set[str] = set()
            for step, agent in enumerate(steps, 1):
                prior = saved_verdicts.get(agent)
                if prior is None:
                    continue
                decision, justification = prior["decision"], prior["justification"]
                if decision == verdicts.ACCEPT:
                    accepted.add(agent)
                ctx.ui.log(
                    f"Verifier {step}/{len(steps)} ({role_of(agent)}): "
                    f"{decision.upper() or '???'} (saved) — {justification}",
                    verbose,
                )
                if decision == verdicts.REJECT and reject_just is None:
                    reject_just = justification
                    ctx.status(event=f"verifier {step}/{len(steps)} rejected")
                elif decision != verdicts.ACCEPT and missing is None:
                    missing = (step, justification, decision)
            to_run = [] if reject_just is not None or missing is not None else [
                agent for agent in steps if agent not in saved_verdicts
            ]
            prompts = {agent: verifier_prompt(ctx, verifier_sys, agent)
                       for agent in to_run}

            def run_step(step_ctx, agent: str) -> Optional[Tuple[str, str]]:
                """One verifier, the server's outages waited out: its verdict,
                or None when should_stop fired while waiting. An unreachable
                server is waited out and the same step retried: the proof is
                not at fault, and keeping it saves re-running the prover."""
                step, role = steps.index(agent) + 1, role_of(agent)
                while True:
                    decision, justification = _run_verifier(
                        step_ctx, role, prompts[agent], verifier_user, verbose,
                    )
                    if decision != verdicts.UNAVAILABLE:
                        return decision, justification
                    step_ctx.ui.log(
                        f"Verifier {step}/{len(steps)} ({role}): "
                        f"{decision.upper()} — {justification}",
                        verbose,
                    )
                    if not _wait_for_server(
                        step_ctx, role,
                        lambda: stopping(step_ctx) or (
                            should_stop is not None and should_stop()),
                        verbose,
                    ):
                        return None

            # Parallel verifiers (ctx.settings.parallel_verifiers): the first
            # rejection settles the round, as the first one does in step
            # order, and the rest are not waited for; a missing verdict starts
            # no further verifier but waits for the running ones, since a
            # rejection among them is the better reason to give the reviser.
            with fan_out(ctx, to_run, run_step, ctx.settings.parallel_verifiers) as results:
                if results.parallel:
                    ctx.status(role="verifiers")
                # The verdicts are recorded in in_flight_state as they come
                # and published to the shared run state (on_round) once,
                # when the check ends, however it ends
                # (finally): a rejection, a stop, a missing verdict, a
                # cancel. A Ctrl-C reaches here as a cancel, so it saves
                # them too; only a hard crash loses them, and a resumed
                # run re-runs those verifiers.
                unsaved = False
                try:
                    for agent, outcome in results:
                        if outcome is None:
                            stopped = True
                            break
                        decision, justification = outcome
                        step = steps.index(agent) + 1
                        ctx.ui.log(
                            f"Verifier {step}/{len(steps)} ({role_of(agent)}): "
                            f"{decision.upper() or '???'} — {justification}",
                            verbose,
                        )
                        in_flight_state["verdicts"].append({
                            "agent": agent,
                            "decision": decision,
                            "justification": justification,
                            "model": _recorded_model(ctx, VERIFIER_ROLE),
                            "requested": _requested_model(ctx, VERIFIER_ROLE),
                            "hash": verified_hash,
                        })
                        unsaved = True
                        if decision == verdicts.ACCEPT:
                            accepted.add(agent)
                        else:
                            in_flight_state["stage"] = "revise"
                        if decision == verdicts.REJECT:
                            rest = results.abandoned()
                            if rest:
                                ctx.ui.log(
                                    f"Not waiting for "
                                    f"{', '.join(role_of(a) for a in rest)}.",
                                    verbose,
                                )
                            ctx.status(event=f"verifier {step}/{len(steps)} rejected")
                            reject_just = justification
                            break
                        if decision != verdicts.ACCEPT and missing is None:
                            missing = (step, justification, decision)
                            results.drain()
                finally:
                    if unsaved:
                        on_round(in_flight_state)
            return reject_just, stopped, missing, accepted

        if reported:
            # Nothing to verify: the prover claimed no proof, so its
            # investigation goes straight to the reviser below.
            reject_just, stopped, missing, accepted = None, False, None, set()
        else:
            reject_just, stopped, missing, accepted = with_verifier_failover(
                ctx, run_check, verbose)
            if (reject_just is None and missing is None and not stopped
                    and accepted != set(steps)):
                # A proof is committed on an explicit acceptance from
                # every verifier, never on the absence of a rejection. A
                # check that ended without one from each did not finish
                # (it was cancelled): nothing is committed.
                raise Cancelled(
                    f"the verifier check of {lemma_id} ended with "
                    f"{len(accepted)} of {len(steps)} acceptances")
        no_verdict = reject_just is None and missing is not None
        # A verifier that ran out of context, or whose prompt did not fit
        # (verdicts.OVERFLOWS): an overflow, counted for
        # run.split_after_overflows. Any other missing verdict is not.
        verifier_overflow = no_verdict and missing[2] in verdicts.OVERFLOWS
        if no_verdict and not stopped:
            step, reject_just, _decision = missing
            ctx.status(event=f"verifier {step}/{len(steps)} gave no verdict")
        if stopped:
            # The top of the loop returns the published round as stopped.
            continue
        if verifier_overflow:
            overflows += 1
            # What the reviser, and any next prover, is told in place of a
            # verifier's reasons.
            reject_just = (
                "The verifier exhausted its token budget without reaching a "
                "verdict; the proof is likely too long to review."
                if missing[2] == verdicts.EXHAUSTED else
                "The verifier's prompt did not fit its context window; the "
                "proof and the results it cites are too long to review."
            )

        if reject_just is None and not reported:
            # ---------------- Step 4: DAG update ----------------
            # All three verifier checks accepted the same proof.
            ctx.ui.log(
                f"Lemma {lemma_id} passed all {len(steps)} "
                f"verifier checks.",
                verbose,
            )
            # The model the check ran on, for its certificate: the
            # fallback's, if the check was restarted there.
            proof_node["_verifier_model"] = _recorded_model(ctx, VERIFIER_ROLE)
            if audit_citations and (in_flight_state['stage'] == 'citations' or
                                    (cited_lemmas and ctx.settings.citation_recheck_base != -1)):
                # Canonical edges also for pre-feature prover checkpoints.
                in_flight_state['result'].update(cited_lemmas=cited_lemmas, cited_axioms=cited_axiom_ids)
                ready = citation_checks.run_checks(
                    ctx, in_flight_state, on_round, proof_node, verified_hash,
                    conjecture, verifier_sys, verbose, should_stop,
                )
                if not ready:
                    return dict(proved=False, exhausted=False, stopped=True, lemma_id=lemma_id,
                                committed_id=None, target=target,
                                result=result, attempt_notes=attempt_notes,
                                rounds=rounds)
                committed_id = on_proof(lemma_id, proof_node, verified_hash, in_flight_state['checks'])
            else:
                committed_id = on_proof(lemma_id, proof_node, verified_hash)
            if committed_id is not None:
                ctx.status(event=f"committed {committed_id}")
            proved = True
            break

        # ---------------- Step 5: Reviser ----------------
        # Two kinds of failure reach here: a proof the verifiers rejected
        # (the reviser is shown it and the verifier's reasoning), and a
        # result reported not proved by the prover (shown its investigation,
        # with no verdict, since no verifier ran). After the last round
        # there is no next one for the reviser to set up.
        failed_note = (
            f"Prover attempt {attempt}: reported not proved by the prover."
            if reported else f"Prover attempt {attempt}: rejected. Verifier: {reject_just}"
        )
        if last_round():
            ctx.ui.log(
                f"Prover reported {lemma_id} not proved." if reported
                else f"Proof rejected for {lemma_id}.",
                verbose,
            )
            give_up_without_reviser(failed_note)
            continue
        if reported:
            ctx.ui.log(
                f"Prover reported {lemma_id} not proved. Sending its "
                f"investigation to the reviser, without verification.",
                verbose,
            )
            failure_block = (
                f"The prover's investigation of this lemma (reported not "
                f"proved by the prover; not verified):\n{result}"
            )
        elif verifier_overflow:
            ctx.ui.log(
                f"No verdict on {lemma_id}: a verifier ran out of context. "
                f"Sending the proof to the reviser.",
                verbose,
            )
            failure_block = (
                f"The last proof of this lemma:\n{result}\n\n{reject_just}"
            )
        else:
            ctx.ui.log(
                f"Proof rejected for {lemma_id}. Sending the proof and the "
                f"verdict to the reviser.",
                verbose,
            )
            failure_block = (
                f"The last proof of this lemma (the one just rejected; judge "
                f"the lemma's difficulty from it):\n{result}\n\n"
                f"Verifier's reasoning (why the proof failed):\n{reject_just}"
            )

        step = ask_reviser(
            dag, suspended, failure_block,
            {
                "the investigation" if reported else "the proof": result,
                "the verifier's reasoning": reject_just or "",
            },
            result, "investigation" if reported else "proof",
            reject_just or "", list(cited_lemmas or []), failed_note,
            overflowed=verifier_overflow,
        )
        if step == "given_up":
            break
        if step == "unanswered":
            continue

    return {
        "proved": proved,
        # The while condition is the only exit that leaves attempt past
        # the budget: a proof, a give-up, or a stop leaves it.
        "exhausted": (not proved and not settings_mod.within(
            attempt, ctx.settings.max_proof_attempts)),
        "lemma_id": lemma_id,
        "committed_id": committed_id,
        "target": target,
        "result": result,
        "attempt_notes": attempt_notes,
        "rounds": rounds,
        "stopped": False,
    }
