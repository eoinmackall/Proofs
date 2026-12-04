"""The proof loop shared by every worker of proofs run and by proofs repair:
prover -> verifiers -> reviser.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .. import tools as tools_mod
from ..core.dag import _verified_hash
from ..tools.run_code import computations, files
from ..validity import verdicts
from ..validity.citations import check_citations, scan_citations
from ..validity.steps import role_of, verifier_steps
from ..workspace import settings as settings_mod
from . import citation_checks, strategies
from .json_repair import parse_failure, parse_json_or_none
from .prompts import (
    _fit_prompt, agent_tools, computations_block, planner_dag_view,
    prover_context, verifier_context,
)
from .reasoning import (
    VERIFIER_ROLE, _incomplete_report, _reason_until_answered,
    _recorded_model, _requested_model, _same_model, _served_model,
    _wait_for_server, compaction_passes, extract, pinned,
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
}


def _parse_reviser_decision(ctx, revision_text: str, verbose: bool) -> Dict[str, Any]:
    """Parse a reviser's JSON decision, with an extraction fallback.

    reviser.md demands raw JSON; when the model wraps it in prose, extract()
    recovers the fields. Returns {} when there is nothing to recover — the
    caller treats that as "no usable decision".
    """
    if not revision_text:
        return {}
    res = parse_json_or_none(
        revision_text, expect=("action", "new_statement"))
    if res is None:
        res = extract(
            ctx,
            "Extract the revision decision. action is one of 'keep', "
            "'revise_statement' or 'new_lemma': 'keep' if the statement is "
            "kept unchanged, 'revise_statement' only if the text proposes a "
            "changed statement for the same lemma, 'new_lemma' only if the "
            "text proposes a different lemma to prove instead. Copy "
            "new_statement and feedback verbatim; new_statement is the "
            "empty string when the statement is kept.",
            revision_text,
            REVISER_SCHEMA,
            "reviser",
            verbose,
        )
    return res or {}


def _restore_failed(ctx, flight, why: str, verbose: bool) -> None:
    """A resumed loop's saved proof does not stand any more: say so. The
    caller re-runs the prover round, at no cost to the budget."""
    citation_checks.recover_checks(ctx, [flight])
    ctx.ui.log(
        f"The saved proof of {flight['lemma_id']} no longer stands ({why}); re-running "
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
    interrupted, whose checkpoint resumes in it."""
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
    if not result.get("stopped"):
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
) -> Dict[str, Any]:
    """Steps 2-5 of the proof loop: prover -> verifiers -> reviser, shared
    by every worker of proofs run and by proofs repair.

    The prover investigates the statement and sets its status: "Proved",
    and its result goes to the verifiers; or "Other" — reported not proved
    by the prover — and its result, the investigation, skips the verifiers
    and goes straight to the reviser. Either way the result's citations
    and computations are checked first, and the round counts as an
    attempt.

    The loop keeps one lemma id from start to finish. The reviser's
    revise_statement and new_lemma both replace the statement under that
    id: a revision keeps the attempt budget, a new lemma starts it again
    from 1 with a clean slate — at most run.max_new_lemmas times; past that
    the reviser is told new_lemma is not available, and one it chooses
    anyway is taken as a revised statement. The reviser is not called
    after the last prover round, where nothing it decided would be tried.
    In proofs run the id is a candidate's, which nothing cites; in proofs
    repair it is the repaired lemma's, and the repair re-verifies its
    dependents against whatever statement the loop ends on.

    `should_stop`, when given, is polled before every prover round: the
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
    called at each prover round with the in-flight state that round
    establishes (the caller publishes it and checkpoints it), and `on_proof`
    is called with the lemma's DAG node when a proof survives all three
    verifier checks, and with the node's hash as the verifiers checked it
    (_verified_hash), which the caller hands to commit_lemma_to_dag (the
    caller certifies and commits it under the lemma's id and returns it).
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

    Returns {"proved", "exhausted", "lemma_id", "committed_id", "target",
    "proof", "attempt_notes"}. exhausted is True when the final target
    (after any new or revised statements) went through all
    run.max_proof_attempts prover rounds unproved — the one outcome the
    caller puts on the reject list; a lemma given up early (an overflow the
    reviser could not rescue) or stopped is not. committed_id is the id the
    proof was committed under (None when not proved); the caller's on_proof
    decides it. lemma_id is the id the loop started with, and the caller
    frees its buffer slot by it. The caller records the final target when
    exhausted and clears its in-flight state; the engine leaves no other
    traces.
    """
    resuming = initial is not None
    in_flight = initial if initial is not None else {}
    proof = ""  # bound before the return; the overflow-break paths skip the assignment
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
    # reviser's message (settle()). A new lemma clears all but the
    # feedback. model_errors counts the unusable replies in a row the
    # current round has had (model_error()); new_lemmas, the times the
    # reviser has replaced the lemma (run.max_new_lemmas).
    if resuming:
        prev_attempt = str(in_flight.get("prev_attempt") or "")
        prev_kind = str(in_flight.get("prev_kind") or "")
        prev_statement = str(in_flight.get("prev_statement") or "")
        review = str(in_flight.get("review") or "")
        feedback = str(in_flight.get("feedback") or "")
        model_errors = int(in_flight.get("model_errors") or 0)
        new_lemmas = int(in_flight.get("new_lemmas") or 0)
        attempt_notes: List[str] = list(in_flight.get("attempt_notes") or [])
        first_attempt = in_flight["attempt"]
        last_proof = str(in_flight.get("last_proof") or "")
        # The scripts the last proof cited (their ids), which the next
        # prover round is shown again (the carry-over), until the
        # statement changes.
        last_code_runs: List[Any] = _as_list(in_flight.get("last_code_runs"))
    else:
        prev_attempt = prev_kind = prev_statement = ""
        review = ""
        feedback = ""
        model_errors = 0
        new_lemmas = 0
        attempt_notes: List[str] = []
        first_attempt = 1
        last_proof = ""
        last_code_runs: List[Any] = []
    # A loop resuming past its prover call (stage verify or revise; see
    # core/checkpoint.py): the prover's saved output stands in for the
    # call, once, and the verdicts saved with it for the verifiers that
    # had finished. If the saved proof no longer stands — a citation that
    # stopped resolving, a script gone from the scratch directory — the
    # round is re-run from the prover, at no cost to the lemma's budget.
    restore: Optional[Dict[str, Any]] = None
    if resuming and in_flight.get("stage") in ("verify", "revise", "citations") \
            and in_flight.get("proof"):
        restore = dict(in_flight, prover_model=str(in_flight.get('prover_model') or ''),
                       verdicts=list(in_flight.get('verdicts') or []))
    proved = False
    attempt = first_attempt
    # `attempt` is a while-loop counter rather than a for-range because the
    # reviser can reset it: a new lemma starts its own prover rounds from 1
    # (settle()), and a model error retries the round without advancing it.

    def model_error(why: str) -> bool:
        """An unusable prover reply — unreadable, empty, or citing what it
        may not — is the model's slip, not the lemma's: noted, and the
        round retried with the same prompt, at no cost to the lemma's
        budget. False once run.max_model_errors replies in a row have been
        unusable: the lemma is then given up for this pass, and kept off
        the reject list, since its statement was never really tried."""
        nonlocal model_errors
        model_errors += 1
        attempt_notes.append(f"Prover attempt {attempt}: model error ({why}).")
        count = settings_mod.of_limit(model_errors, ctx.settings.max_model_errors)
        if settings_mod.below(model_errors, ctx.settings.max_model_errors):
            ctx.ui.log(
                f"Prover's reply for {lemma_id} is unusable ({why}); retrying "
                f"(model error {count}).",
                verbose,
            )
            return True
        ctx.ui.log(
            f"Prover's reply for {lemma_id} is unusable ({why}); model error "
            f"{count}, so the lemma is given up for this pass.",
            verbose,
        )
        return False

    def last_round() -> bool:
        """Whether this is the lemma's last prover round: a reviser's
        decision on it would never be tried, so none is asked for."""
        return not settings_mod.below(attempt, ctx.settings.max_proof_attempts)

    def new_lemma_note() -> str:
        """What the reviser is told once the loop has used up its new
        lemmas: "" while new_lemma is still open to it."""
        if settings_mod.below(new_lemmas, ctx.settings.max_new_lemmas):
            return ""
        return (
            "\n\n\"new_lemma\" is not available: this lemma has already "
            "been replaced with a new one "
            f"{new_lemmas} time(s), the most allowed. Choose \"keep\" or "
            "\"revise_statement\"."
        )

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

    def settle(action: str, text: str, new_stmt: str, result: str,
               kind: str, verdict: str) -> None:
        """Set up the next prover round from the reviser's decision on this
        one: result (of kind prev_kind), the verifier's verdict ("" when
        none ran), and the reviser's feedback, text. keep, or a decision
        with no usable statement: the prover is shown result, the verdict
        and the feedback. revise_statement: the same, result marked as an
        attempt at the earlier statement; the lemma keeps its id and its
        budget. new_lemma: the new statement replaces the target under the
        same id, with a fresh budget, and the prover is shown only the
        feedback."""
        nonlocal target, prev_attempt, prev_kind, prev_statement, review
        nonlocal feedback, attempt, attempt_notes, last_code_runs, model_errors
        nonlocal new_lemmas
        model_errors = 0
        feedback = text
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
        attempt += 1

    while settings_mod.within(attempt, ctx.settings.max_proof_attempts):
        # Each attempt's check starts on the verifiers' own model: a
        # fallback (--with-fallback) lasts one check and its certificate.
        unpin_verifiers(ctx)
        if should_stop is not None and should_stop():
            return {
                "proved": False,
                "exhausted": False,
                "lemma_id": lemma_id,
                "committed_id": None,
                "target": target,
                "proof": last_proof,
                "attempt_notes": attempt_notes,
                "stopped": True,
            }
        dag = get_dag()
        # The suspension as this round stands (see suspension.py),
        # recomputed with the DAG rather than taken once per lemma: a
        # sibling loop's commit, or a certificate that failed to
        # land, changes it between rounds, and a lemma suspended since the
        # last round must not be offered to the prover in this one.
        suspended = dag.suspension().suspended
        # The lemmas this prover round, and the reviser after it, are shown
        # (strategies.py), chosen now.
        strategies.for_prover(ctx, dag, suspended, str(target.get("statement") or ""))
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
            "model_errors": model_errors,
            "new_lemmas": new_lemmas,
            "attempt_notes": attempt_notes,
            "last_proof": last_proof,
            "last_code_runs": last_code_runs,
            "code_dir": ctx.loop.code_dir.name if ctx.loop.code_dir else "",
            "stage": saved["stage"] if restoring else "prove",
            "proof": saved["proof"] if restoring else None,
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
        # be abridged or paraphrased; a reply that does not parse is a
        # model error (model_error()), retried, never taken as the proof. A restored round's saved output keeps the result
        # under "proof", with its status beside it.
        if restoring:
            ctx.ui.log(
                f"Resuming {lemma_id} at its {saved['stage']} step, with "
                f"the prover's saved output.",
                verbose,
            )
            answer = (json.dumps(saved["proof"]), "", None)
        else:
            # The carry-over: the scripts the last proof cited, shown again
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

            def build_prover() -> Tuple[str, Optional["tools_mod.ToolSet"]]:
                return (
                    f"Conjecture:\n{conjecture}\n\n"
                    f"Available proved lemmas:\n"
                    f"{json.dumps(prover_context(ctx, dag, suspended), indent=2)}"
                    f"{axiom_block}\n\n"
                    f"Statement to investigate:\n{json.dumps(target, indent=2)}\n"
                    + previous
                    + (
                        f"\nThe verifier's rejection of the previous attempt:\n"
                        f"{review}\n"
                        if review
                        else ""
                    )
                    + (f"\nThe reviser's feedback:\n{feedback}\n" if feedback else "")
                    + (f"\n\n{carry}" if carry else "")
                    + (f"\n\n{ctx.code.answer_note}" if ctx.code.answer_note else ""),
                    agent_tools(ctx, "prover", dag, suspended),
                )
            prover_user, prover_tools = _fit_prompt(
                ctx,
                "prover", prover_sys, build_prover, verbose,
                parts={
                    "the conjecture": conjecture,
                    "the axioms block": axiom_block,
                    "the lemma": json.dumps(target, indent=2),
                    "the previous attempt": previous,
                    "the review": review,
                    "the feedback": feedback,
                    "the carried computations": carry,
                },
            )
            # An unreachable server is waited out, not counted: the round
            # re-runs from the top (where a stop is noticed) once it answers.
            answer = _reason_until_answered(
                ctx,
                should_stop, verbose,
                prover_sys, prover_user, "prover",
                tools=prover_tools,
            )
        if answer is None:
            continue
        proof_text, prover_status, prover_partial = answer
        if not restoring:
            toggle_hotkey()
        # The model that wrote this proof, for the lemma record: a restored
        # round's is the one saved with its proof, which a resumed run on
        # another model did not write ("" from a checkpoint that predates
        # the field: not known).
        prover_model = (saved["prover_model"] if restoring
                        else _served_model(ctx, "prover"))

        if prover_status == "too_large":
            # The prompt, not the lemma, is what does not fit: the lemma
            # was never attempted, so it is not put on the reject list,
            # and re-sending the same prompt would fail the same way. Given
            # up for this pass, with a note that says why.
            ctx.ui.log(
                f"The prover's prompt for {lemma_id} does not fit the "
                f"context window even with no lemmas shown in full (its "
                f"largest parts are logged above); giving the lemma up for "
                f"now, unattempted.",
                verbose,
            )
            attempt_notes.append(
                f"Prover attempt {attempt}: not attempted — the prover's "
                f"prompt did not fit the context window. This says nothing "
                f"about the lemma itself."
            )
            break

        if prover_status == "ceiling":
            # The prover exhausted the window and the compaction rescue
            # (bounded by llm.max_compaction_passes) could not finish it. The
            # partial work is still worth reading: compact it one last time
            # and let the reviser decide from it as from any failure. A new
            # call starts again from its prompt, so keeping the statement
            # and sending the prover back with its partial work is another
            # rescue, not a repeat of the overflow.
            report = _incomplete_report(
                ctx,
                "prover", prover_partial or {}, verbose,
            )
            if not report:
                # An overflow that captured no thinking and no answer says
                # nothing about the lemma: a model error, retried.
                if model_error("ran out of context and left no work"):
                    continue
                break
            model_errors = 0
            if last_round():
                ctx.ui.log(
                    f"Lemma {lemma_id} overflowed the context window after "
                    f"{compaction_passes(ctx)}.",
                    verbose,
                )
                give_up_without_reviser(
                    f"Prover attempt {attempt}: overflowed the context window.")
                continue
            ctx.ui.log(
                f"Lemma {lemma_id} overflowed the context window after "
                f"{compaction_passes(ctx)}; asking the reviser how to go on "
                f"from the partial work.",
                verbose,
            )
            overflow_block = (
                f"The prover ran out of its context window before it "
                f"finished, after "
                f"{compaction_passes(ctx, 'compaction-and-resume passes')}. "
                f"Its partial work (not verified):\n\n{report}"
            )

            def build_overflow() -> Tuple[str, Optional["tools_mod.ToolSet"]]:
                return (
                    f"Conjecture:\n{conjecture}\n\n"
                    f"Proved lemmas so far:\n{json.dumps(planner_dag_view(ctx, dag, suspended), indent=2)}"
                    f"{reviser_axiom_block}\n\n"
                    f"Target lemma:\n{json.dumps(target, indent=2)}\n\n"
                    f"{overflow_block}{new_lemma_note()}",
                    agent_tools(ctx, "reviser", dag, suspended),
                )
            overflow_user, overflow_tools = _fit_prompt(
                ctx,
                "reviser", reviser_sys, build_overflow, verbose,
                parts={
                    "the conjecture": conjecture,
                    "the axioms block": reviser_axiom_block,
                    "the lemma": json.dumps(target, indent=2),
                    "the partial proof": report,
                },
            )
            answer = _reason_until_answered(
                ctx,
                should_stop, verbose,
                reviser_sys, overflow_user, "reviser",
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
            revision_res = _parse_reviser_decision(ctx, revision_text, verbose)
            action = str(revision_res.get("action") or "").strip().lower()
            if action not in ("keep", "revise_statement", "new_lemma"):
                action = "keep"
            attempt_notes.append(
                f"Prover attempt {attempt}: overflowed the context window."
            )
            settle(
                action,
                str(revision_res.get("feedback") or "").strip(),
                str(revision_res.get("new_statement") or "").strip(),
                report, "partial", "",
            )
            continue

        cited_lemmas: List[str] = []
        cited_axiom_ids: List[str] = []
        prover_res = parse_json_or_none(proof_text, expect=("result", "proof"))
        if prover_res is None:
            # A reply that cannot be read as the prover's JSON object is
            # never taken as the proof itself: the verifiers would be shown
            # the JSON, wrapper and all, and the DAG would store it. It is a
            # model error, retried with the same prompt.
            why = parse_failure(proof_text, ("result",))
            if restoring:
                _restore_failed(ctx, in_flight_state,
                                f"its saved reply cannot be read ({why})", verbose)
                continue
            if model_error(f"not readable as the JSON object asked for: {why}"):
                continue
            break
        # "result" is the prover's field; "proof" is where a restored
        # round's saved output keeps it.
        candidate = prover_res.get("result", prover_res.get("proof"))
        # An object without a usable result is a reply with no result
        # (below), never the object's own text taken as one.
        proof = candidate.strip() if isinstance(candidate, str) else ""
        status = _prover_status(prover_res)
        # The prover did not claim a proof: its result is an investigation,
        # checked for its citations and computations like a proof, then
        # taken to the reviser without the verifiers.
        reported = status == OTHER
        raw_cited_lemmas: Any = prover_res.get("cited_lemmas")
        raw_cited_axioms: Any = prover_res.get("cited_axioms")
        raw_code_runs: Any = prover_res.get("code_runs")

        if not proof and restoring:
            _restore_failed(ctx, in_flight_state, "it holds no result", verbose)
            continue
        if not proof:
            # The model's failure, not the server's (an outage was waited
            # out above): a model error, retried with the same prompt.
            if model_error("an empty result"):
                continue
            break

        # The DAG's edges now come from here, in the two stored fields:
        # cited_lemmas, a list of lemma ids, and cited_axioms, a list
        # of axiom ids. A response with neither list means the
        # prover ignored its format, and scanning the text beats recording
        # a lemma as standing on nothing; the scan only ever names
        # something that exists, so what it recovers cannot be a phantom.
        if not (
            isinstance(raw_cited_lemmas, list)
            or isinstance(raw_cited_axioms, list)
        ):
            cited_lemmas, cited_axiom_ids = scan_citations(
                proof, dag, axioms, suspended
            )
            if cited_lemmas or cited_axiom_ids:
                ctx.ui.log(
                    f"  Prover declared no citations; recovered "
                    f"{', '.join(str(d) for d in [*cited_lemmas, *cited_axiom_ids])} "
                    f"from the proof text.",
                    verbose,
                )
        else:
            # Every cited pair is checked against the complete DAG and
            # every id against the axioms; a reply citing anything that
            # matches nothing is a model error, retried, so a proof that
            # claims a result nobody has proved never reaches the verifiers
            # to be rejected there instead.
            cited_lemmas, cited_axiom_ids, unmatched = check_citations(
                raw_cited_lemmas, raw_cited_axioms, dag, axiom_ids,
                # A proof resumed at its citation checks already passed its
                # verifiers with these edges, and a suspension since (perhaps
                # from its own recheck) is inherited at commit. Any earlier
                # step re-checks them, so a newly suspended citation sends
                # the round back to the prover.
                () if audit_citations and restoring and saved['stage'] == 'citations' else suspended,
            )
            if unmatched and restoring:
                _restore_failed(
                    ctx, in_flight_state,
                    "it cites " + ", ".join(label for label, _ in unmatched)
                    + ", which can no longer be cited",
                    verbose,
                )
                continue
            if unmatched:
                unmatched_labels = [label for label, _ in unmatched]
                suspended_labels = [
                    label for label, kind in unmatched if kind == "suspended"
                ]
                unknown_labels = [
                    label for label, kind in unmatched if kind != "suspended"
                ]
                if unknown_labels:
                    ctx.ui.log(
                        f"  Prover cited {len(unknown_labels)} result(s) "
                        f"that match no lemma and no axiom: "
                        f"{', '.join(unknown_labels)}.",
                        verbose,
                    )
                if suspended_labels:
                    ctx.ui.log(
                        f"  Prover cited {len(suspended_labels)} "
                        f"suspended lemma(s): {', '.join(suspended_labels)} "
                        f"— not to be built on.",
                        verbose,
                    )
                missing_axioms = [
                    label for label, kind in unmatched
                    if kind == "axiom"
                ]
                if missing_axioms:
                    ctx.ui.log(
                        f"  none of these is in axioms.toml: "
                        f"{', '.join(missing_axioms)} — this run cannot add "
                        f"axioms. If one is needed, ask the conjecture's "
                        f"maintainer to add it, or have it proved as a lemma.",
                        verbose,
                    )
                if model_error(
                    f"cites {len(unmatched)} unknown or suspended result(s): "
                    f"{', '.join(unmatched_labels)}"
                ):
                    continue
                break

        # The computations the proof rests on: each cited script id read
        # back from the prover's directory (files.Scripts.resolve), so what
        # the node records as a script's output is the harness's record,
        # never the model's. A bad citation is a model error, like a bad
        # lemma citation, before any verifier sees the proof.
        code: List[Dict[str, Any]] = []
        code_sources: Dict[str, Path] = {}
        if restoring and not raw_code_runs \
                and computations.unknown_references(proof, []):
            _restore_failed(ctx, in_flight_state, "its computations are not cited", verbose)
            continue
        if not raw_code_runs and computations.unknown_references(proof, []):
            if model_error("refers to computations ([code:...]) but cites "
                           "no run in code_runs"):
                continue
            break
        if raw_code_runs:
            if ctx.loop.code_dir is None:
                code_problems = ["this run has no code tools, so it can cite no scripts"]
            else:
                code, code_sources, code_problems, _names = files.Scripts(
                    ctx.loop.code_dir / "prover"
                ).resolve(_as_list(raw_code_runs))
            if not code_problems:
                code_problems = computations.unknown_references(proof, code)
            if code_problems and restoring:
                _restore_failed(ctx, in_flight_state, "; ".join(code_problems), verbose)
                continue
            if code_problems:
                if model_error(f"code_runs: {'; '.join(code_problems)}"):
                    continue
                break
            ctx.ui.log(
                f"  The proof rests on {len(code)} computation(s): "
                + ", ".join(f"{computations.short(e)} ({e['lang']})" for e in code),
                verbose,
            )

        # The reply is usable: the round's model errors are over, and this
        # is the last proof of the lemma — what the verifiers are about to
        # check, what the reviser will judge, and what the checkpoint
        # records beside the in-flight state.
        model_errors = 0
        last_proof = proof
        last_code_runs = _as_list(raw_code_runs)

        # The proof as the verifiers will check it, and its hash over the
        # DAG they are shown (_verified_hash): what every verdict records,
        # and what the commit certifies.
        proved_node = {
            "statement": target["statement"],
            "proof": proof,
            "cited_lemmas": list(cited_lemmas or []),
            "cited_axioms": list(cited_axiom_ids or []),
        }
        if code:
            proved_node["code"] = code
            # Not stored: where the scripts are until the commit copies
            # them into code/ (computations.store).
            proved_node["_code_sources"] = code_sources
        # Not hashed: the model the lemma record names (dag._record).
        proved_node["_model"] = prover_model
        verified_hash = _verified_hash(dag, proved_node)

        # Checkpoint: the prover's output for this round, so a cancelled
        # run resumes at the verifiers (or, for a result reported not
        # proved, at the reviser) instead of re-running the prover.
        if not restoring:
            in_flight_state["stage"] = "revise" if reported else "verify"
            in_flight_state["proof"] = dict(proof=proof, status=status, cited_lemmas=cited_lemmas,
                                            cited_axioms=cited_axiom_ids, code_runs=last_code_runs)
            in_flight_state["prover_model"] = prover_model
            in_flight_state["verdicts"] = []
            on_round(in_flight_state)

        all_cited = [*cited_lemmas, *cited_axiom_ids]
        what = "Investigation (reported not proved)" if reported else "Proof"
        if all_cited:
            ctx.ui.log(
                f"{what} generated for {lemma_id} ({len(proof)} chars, "
                f"cites: "
                f"{', '.join(str(d) for d in all_cited)}).",
                verbose,
            )
        else:
            ctx.ui.log(
                f"{what} generated for {lemma_id} ({len(proof)} chars, "
                f"no citations).",
                verbose,
            )

        # ---------------- Step 3: the three verifier checks -----------
        # Three atomic checks, one per verifier agent, in the order
        # verifier_1, verifier_2, verifier_3. Each is a single call to its
        # own agent; one reject ends the counting and carries its
        # reasoning to the reviser; only a proof that survives all three
        # is accepted.
        verifier_user = (
            f"Conjecture:\n{conjecture}\n\n"
            f"Cited results (statements of exactly the lemmas and "
            f"axioms the proof declares it used):\n"
            f"{json.dumps(verifier_context(dag, cited_lemmas, cited_axiom_ids, axioms), indent=2)}\n\n"
            f"Target lemma:\n{json.dumps(target, indent=2)}\n\n"
            f"Proposed proof:\n{proof}"
            + computations_block(ctx, {"code": code}, code_sources)
        )
        steps = verifier_steps({"code": code})

        def run_check() -> Tuple[Optional[str], bool, Optional[Tuple[int, str]]]:
            """The round's verifier checks: (the rejection's justification,
            whether a stop came while waiting, the first missing verdict).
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
            missing: Optional[Tuple[int, str]] = None
            for step, agent in enumerate(steps, 1):
                prior = saved_verdicts.get(agent)
                if prior is None:
                    continue
                decision, justification = prior["decision"], prior["justification"]
                ctx.ui.log(
                    f"Verifier {step}/{len(steps)} ({role_of(agent)}): "
                    f"{decision.upper() or '???'} (saved) — {justification}",
                    verbose,
                )
                if decision == verdicts.REJECT and reject_just is None:
                    reject_just = justification
                    ctx.status(event=f"verifier {step}/{len(steps)} rejected")
                elif decision != verdicts.ACCEPT and missing is None:
                    missing = (step, justification)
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
                    ctx.status(role=f"{results.workers} verifiers")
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
                    # Checkpoint: the verdict, as soon as it is in.
                    in_flight_state["verdicts"].append({
                        "agent": agent,
                        "decision": decision,
                        "justification": justification,
                        "model": _recorded_model(ctx, VERIFIER_ROLE),
                        "requested": _requested_model(ctx, VERIFIER_ROLE),
                        "hash": verified_hash,
                    })
                    if decision != verdicts.ACCEPT:
                        in_flight_state["stage"] = "revise"
                    on_round(in_flight_state)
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
                        missing = (step, justification)
                        results.drain()
            return reject_just, stopped, missing

        if reported:
            # Nothing to verify: the prover claimed no proof, so its
            # investigation goes straight to the reviser below.
            reject_just, stopped, missing = None, False, None
        else:
            reject_just, stopped, missing = with_verifier_failover(
                ctx, run_check, verbose)
        if reject_just is None and missing is not None and not stopped:
            step, reject_just = missing
            ctx.status(event=f"verifier {step}/{len(steps)} gave no verdict")
        if stopped:
            # The top of the loop returns the published round as stopped.
            continue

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
            proved_node["_verifier_model"] = _recorded_model(ctx, VERIFIER_ROLE)
            if audit_citations and (in_flight_state['stage'] == 'citations' or
                                    (cited_lemmas and ctx.settings.citation_recheck_base != -1)):
                # Canonical edges also for pre-feature prover checkpoints.
                in_flight_state['proof'].update(cited_lemmas=cited_lemmas, cited_axioms=cited_axiom_ids)
                ready = citation_checks.run_checks(
                    ctx, in_flight_state, on_round, proved_node, verified_hash,
                    conjecture, verifier_sys, verbose, should_stop,
                )
                if not ready:
                    return dict(proved=False, exhausted=False, stopped=True, lemma_id=lemma_id,
                                committed_id=None, target=target,
                                proof=proof, attempt_notes=attempt_notes)
                committed_id = on_proof(lemma_id, proved_node, verified_hash, in_flight_state['checks'])
            else:
                committed_id = on_proof(lemma_id, proved_node, verified_hash)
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
                f"proved by the prover; not verified):\n{proof}"
            )
        else:
            ctx.ui.log(
                f"Proof rejected for {lemma_id}. Sending the proof and the "
                f"verdict to the reviser.",
                verbose,
            )
            failure_block = (
                f"The last proof of this lemma (the one just rejected; judge "
                f"the lemma's difficulty from it):\n{proof}\n\n"
                f"Verifier's reasoning (why the proof failed):\n{reject_just}"
            )

        def build_reviser() -> Tuple[str, Optional["tools_mod.ToolSet"]]:
            return (
                f"Conjecture:\n{conjecture}\n\n"
                f"Proved lemmas so far:\n{json.dumps(planner_dag_view(ctx, dag, suspended), indent=2)}"
                f"{reviser_axiom_block}\n\n"
                f"Target lemma:\n{json.dumps(target, indent=2)}\n\n"
                f"{failure_block}{new_lemma_note()}",
                agent_tools(ctx, "reviser", dag, suspended),
            )
        reviser_user, reviser_tools = _fit_prompt(
            ctx,
            "reviser", reviser_sys, build_reviser, verbose,
            parts={
                "the conjecture": conjecture,
                "the axioms block": reviser_axiom_block,
                "the lemma": json.dumps(target, indent=2),
                "the investigation" if reported else "the proof": proof,
                "the verifier's reasoning": reject_just or "",
            },
        )
        answer = _reason_until_answered(
            ctx,
            should_stop, verbose,
            reviser_sys, reviser_user, "reviser",
            tools=reviser_tools,
        )
        if answer is None:
            continue
        revision_text, _revision_status, _partial = answer
        toggle_hotkey()

        revision_res: Dict[str, Any] = {}
        if revision_text:
            revision_res = _parse_reviser_decision(ctx, revision_text, verbose)
        elif _revision_status == "too_large":
            # Not re-sent: the same prompt would not fit any better. The
            # prover's next round, a different prompt, goes ahead.
            ctx.ui.log(
                "The reviser's prompt does not fit the context window even "
                "with no lemmas shown in full (its largest parts are logged "
                "above); the statement is kept, with no feedback.",
                verbose,
            )
        else:
            ctx.ui.log(
                "Reviser returned nothing; the statement is kept, with no "
                "feedback.",
                verbose,
            )

        # A decision with no usable action keeps the statement.
        action = str(revision_res.get("action") or "").strip().lower()
        if action not in ("keep", "revise_statement", "new_lemma"):
            action = "keep"
        attempt_notes.append(failed_note)
        settle(
            action,
            str(revision_res.get("feedback") or "").strip(),
            str(revision_res.get("new_statement") or "").strip(),
            proof, "investigation" if reported else "proof", reject_just or "",
        )

    return {
        "proved": proved,
        # The while condition is the only exit that leaves attempt past
        # the budget: a proof, a give-up, or a stop leaves it.
        "exhausted": (not proved and not settings_mod.within(
            attempt, ctx.settings.max_proof_attempts)),
        "lemma_id": lemma_id,
        "committed_id": committed_id,
        "target": target,
        "proof": proof,
        "attempt_notes": attempt_notes,
        "stopped": False,
    }
