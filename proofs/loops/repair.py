"""proofs repair: re-verify, and if need be re-prove, a refuted lemma (or
re-prove one whose proof cites a lemma or axiom that is not there), then
re-work the lemmas above it that its repair leaves standing on nothing.
proofs repair DIR --lemma ID repairs one lemma; proofs repair DIR --all
every refuted one, and with --dangling every dangling one too.

A statement never changes under an id. A re-proof of a lemma's own
statement is a new version under its id; a proof of a revised or new
statement is an ordinary new lemma under a new id, and the lemma the repair
started from stays as it was. The lemmas citing that one are re-worked
against the new lemma, and the climb goes on through each of them that
needs a revised statement in turn.
"""

from __future__ import annotations

import argparse
import shutil
import signal
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .. import llm
from ..core import merkle, refutations, resolution
from ..core.context import Code, Context
from ..core.refresh import walk_blocked
from ..core.dag import (
    Dag, LemmaChanged, RecordMissing, ReproofRefused, _dependency_order, commit_lemma_to_dag,
    commit_reproof, dependents, describe_suspension, load_file, new_lemma_id,
    suspension_kinds,
)
from ..core.interrupts import (
    _commit_section, _on_sigint_repair, _raise_interrupt,
)
from ..validity import verdicts
from ..workspace.settings import (
    DEFAULT_TOOL_MODE, DEFAULT_WINDOW_SIZE, REPAIR_STRATEGY,
)
from .prompts import REVISER_ACTIONS, _build_axiom_blocks, refutations_block, reviser_system
from .reasoning import VERIFIER_ROLES
from .proof import run_proof_loop
from .schedule import DagScheduler, run_workers
from .verify import (
    EXIT_NO_VERDICT, _verifier_prompts, _verify_session, verify_stored_lemma,
)


def _fork_refusal(dag: Any, lemma_id: str) -> Optional[str]:
    """Why a repair may not re-prove lemma_id, or None: a forked lemma
    (core/dag.py) is refused, since a reproof supersedes only the current
    version and the others would stay beside it. What to do first depends
    on the fork: one whose versions agree and one of which is certified,
    proofs prune resolves; any other, a person settles by deleting all but
    one version."""
    if lemma_id not in dag.forked:
        return None
    certified = lemma_id not in dag.conflicts and dag.lemmas[lemma_id].get('verified_count')
    if certified:
        todo = ("one of its versions is certified, so proofs prune resolves "
                "the fork (it keeps that version and deletes the rest); "
                "prune, then repair again if the refutation still stands")
    else:
        todo = (f"delete all but one of its versions by hand "
                f"({', '.join(dag.forked[lemma_id])}), then repair")
    return f"{lemma_id} has more than one current version (a fork): {todo}."


def _dangling_review(dag: Any, lemma_id: str) -> str:
    """What the re-prover of a dangling lemma is told in place of a
    verifier's rejection: the results its proof cites that are not there."""
    missing_lemmas, missing_axioms = dag.missing_citations(dag.lemmas[lemma_id])
    named = ([f"lemma {lid}" for lid in missing_lemmas]
             + [f"axiom {aid}" for aid in missing_axioms])
    return (
        "This proof cites results that are no longer available: "
        + ", ".join(named) + ". It cannot be verified or built on as it "
        "stands. Write a proof that does not rely on them: cite only the "
        "lemmas and axioms you are shown, or prove what you need."
    )


def execution_refutations(dag, lid: str) -> list[Path]:
    """Current objections only a re-execution of the stored scripts can answer."""
    h = dag.hashes.get(lid) or ""
    return [path for path, ref in dag.refutations_for(lid)
            if verdicts.is_execution_refutation(ref) and refutations.is_counting(ref, h)]


@dataclass
class RepairProof:
    """Verified but not yet published. Keep the exact inputs to the guarded
    commit, including only the objections this repair actually addressed."""

    lid: str
    original: Dag
    node: dict[str, Any]
    verified_hash: str | None
    objections: list[tuple[Path, dict[str, Any]]]
    reworked: bool
    code_dir: Path | None
    why: str = ''  # for the citers if a pending proof restates lid

    def discard_scripts(self) -> None:
        if self.code_dir is not None:
            shutil.rmtree(self.code_dir, ignore_errors=True)


class Repairer:
    """The steps shared by repair and verify --full --repair: re-verification
    of a refuted lemma with its objection on the table, the re-proof of a
    rejected one, and the re-work of a lemma above one the repair could
    prove only under a revised statement. The walk decides which lemma gets
    which, and when; every step takes the context of the thread running
    it (a worker's, with --parallel N), and holds only what the steps
    share."""

    def __init__(self, ctx, verbose: bool, parser: argparse.ArgumentParser) -> None:
        self.verbose = verbose
        self.parser = parser
        self.conjecture_text = load_file(ctx.paths.conjecture_file)
        if not self.conjecture_text:
            ctx.ui.log(
                f"{ctx.paths.conjecture_file} is empty; the re-verification and the "
                f"re-proof go on without the conjecture, the lemma's "
                f"statement and the DAG being the substance.",
                verbose,
            )
        self.verifier_sys = _verifier_prompts(ctx, parser)
        # The prover's and reviser's prompts are checked here, before the
        # walk, as the verifiers' are: a parser.error inside it would be
        # written under the live block (ui.live), and lost.
        self._prompts = self._load_prompts(ctx)
        self._proof_inputs: Optional[Dict[str, Any]] = None
        self._inputs_lock = threading.Lock()
        # Only a full audit can discover a dependency still under review.
        self.defer: Callable[[RepairProof], bool] | None = None
        # Under _failures_lock: each failed re-proof's report (its summary
        # and attempt notes), for the walk to log once it is over
        # (_repair_walk) — under the live block, its few lines would keep
        # only the last notes, not the summary.
        self._failures: List[List[str]] = []
        self._failures_lock = threading.Lock()

    def report_failures(self, ctx) -> None:
        """Print reports after the walk, when the live block is down."""
        with self._failures_lock:
            reports, self._failures = self._failures, []
        for report in reports:
            ctx.ui.log("", self.verbose)
            for line in report:
                ctx.ui.log(line, self.verbose)

    def _load_prompts(self, ctx) -> Dict[str, str]:
        prover_sys = load_file(ctx.paths.prompt_paths["prover.md"])
        reviser_sys = load_file(ctx.paths.prompt_paths["reviser.md"])
        empty = [
            name for name, text in (
                ("prover.md", prover_sys), ("reviser.md", reviser_sys),
            ) if not text
        ]
        if empty:
            self.parser.error(f"no prompt text for: {', '.join(empty)}")
        try:
            # Its {{if ...}} markers are rendered per round.
            reviser_system(reviser_sys, REVISER_ACTIONS)
        except ValueError as e:
            self.parser.error(str(e))
        return {"prover_sys": prover_sys, "reviser_sys": reviser_sys}

    def _inputs(self, ctx) -> Dict[str, Any]:
        """The prompts and the axiom blocks, the blocks built the first
        time a lemma has to be re-proved."""
        with self._inputs_lock:
            if self._proof_inputs is None:
                axioms, axiom_block, _planner_axiom_block, reviser_axiom_block = (
                    _build_axiom_blocks(ctx)
                )
                self._proof_inputs = {
                    **self._prompts,
                    "axioms": axioms,
                    "axiom_block": axiom_block,
                    "reviser_axiom_block": reviser_axiom_block,
                    "axiom_ids": {str(a["id"]) for a in axioms},
                }
            return self._proof_inputs

    def verify(
        self, ctx, lid: str, run_code: bool = False,
        evidence: Optional[List[Tuple[Path, Dict[str, Any]]]] = None,
    ) -> Tuple[str, Optional[str]]:
        """verify_stored_lemma on lid, re-running its scripts when run_code
        (a lemma refuted by a re-execution). ctx.code is the thread's own
        under --parallel N (schedule.run_workers), so the flag reaches only
        this lemma. evidence receives the objections the verifiers were
        shown and the rejection's own refutation (verify_stored_lemma)."""
        ctx.code.run_code = run_code
        try:
            return verify_stored_lemma(
                ctx,
                ctx.dag, ctx.dag.axioms, lid, self.conjecture_text,
                self.verifier_sys, self.verbose, evidence,
            )
        finally:
            ctx.code.run_code = False

    def reprove(
        self, ctx, lid: str, justification: Optional[str],
        objections: List[Tuple[Path, Dict[str, Any]]],
        replaced: Optional[Dict[str, Tuple[str, str]]] = None,
        own: Optional[str] = None,
        prior: RepairProof | None = None,
    ) -> Tuple[str, Optional[str]]:
        """The repair's re-proof of the stored lemma lid: the engine's
        prover -> verifier -> reviser rounds, the reviser with all of its
        choices (keep, revise the statement, or a new lemma).

        A seed's (replaced None): the prover first shown the stored proof
        and the rejection's justification, as after any rejected proof the
        reviser has not yet answered. A lemma above (replaced: each lemma
        its proof cites that this walk proved only under a revised
        statement, old id -> (the new lemma's id, why the old one no longer
        stands)): the reviser first (the loop's opening), shown the stored
        proof and the lemmas proved in place of those it cites, and asked
        whether the proof needs them at all, whether the new lemmas will
        do, or whether the proof or the statement has to change; own, when
        given, is what is wrong with the stored proof besides (a seed's
        refutation, or the results it cites that are not there), shown
        with them.

        A statement never changes under an id. A proof of lid's own
        statement is committed as a reproof under lid, certified the way an
        acceptance certifies, and objections dismissed: the refutations the
        re-verification was shown and the one it wrote, never one filed
        since, which no verifier has answered. A proof of any other
        statement is committed as an ordinary new lemma under a new id
        (commit_lemma_to_dag): lid stays as it was, with its refutations,
        and nothing records the new lemma as replacing it — only this walk
        knows, and re-works the lemmas citing lid against it.

        In an audit, prior can be a verified but unpublished proof whose
        own citation was restated. Re-work that proof, not the stored one.

        Returns ("reproved", lid); ("restated", the new lemma's id);
        ("pending", None) if the audit took the proof for later publication;
        ("failed", None) (lid keeps its stored proof, suspended as it was:
        its refutation counting, or what it cites); or ("changed", None)
        (the lemma changed from outside before the commit: nothing
        written).
        """
        verbose = self.verbose
        dag = ctx.refresh()
        node = dag.lemmas.get(lid)
        if node is None or walk_blocked(ctx, dag, lid):
            ctx.ui.log(
                f"{lid} changed from outside during the walk (a pull, another "
                f"run or a prune); not re-proving it.",
                verbose,
            )
            return "changed", None
        # A dependent the walk reaches may be forked too.
        refusal = _fork_refusal(dag, lid)
        if refusal is not None:
            ctx.ui.log(f"Not re-proving: {refusal}", verbose)
            return "failed", None
        if prior is not None:
            node = prior.node
        try:
            previous_proof = node['proof'] if prior else dag.proof(lid)
        except RecordMissing:
            # A prune or a pull took the version away since the refresh.
            ctx.ui.log(f"{lid} changed from outside during the walk; not "
                       f"re-proving it.", verbose)
            return "changed", None
        statement = str(node.get("statement") or "")
        inputs = self._inputs(ctx)
        # The engine recomputes the suspension every round, and withholds
        # the lemma and everything above it (never_cite) whether suspended
        # or not: another process can re-verify the lemma while it is
        # being re-proved, lifting the suspension of what stands on it,
        # and a proof citing one of those would close a cycle.
        # commit_reproof checks again under the lock.
        initial: Optional[Dict[str, Any]] = None
        fresh_target: Optional[Dict[str, Any]] = None
        opening: Optional[Dict[str, Any]] = None
        if replaced is None:
            initial = {
                "lemma_id": lid,
                "target": {"id": lid, "statement": statement},
                "attempt": 1,
                # The stored proof and the rejection's justification are
                # what the prover is shown first, as after any rejected
                # proof the reviser has not yet answered.
                "prev_attempt": previous_proof,
                "prev_kind": "proof",
                "prev_statement": statement,
                "review": justification or "",
                "feedback": "",
                "attempt_notes": [],
                "last_result": None,
            }
        else:
            fresh_target = {"id": lid, "statement": statement}
            new_ids = [new for new, _why in replaced.values()]
            review = _replaced_review(dag, replaced)
            if own:
                review += "\n\n" + own
            opening = {
                "proof": previous_proof,
                "review": review,
                # The reviser is shown in full what the proof cites still
                # and what replaced the rest.
                "cited": [str(c) for c in node.get("cited_lemmas") or []
                          if str(c) not in replaced] + new_ids,
            }

        def objections_for(snapshot: Dag, h: str) -> str:
            # A repeated argument gets its objections back, not a different
            # proof (even a paraphrase). Use the verifier round's snapshot,
            # without expanding the set this repair may dismiss at commit.
            matching = [(path, ref) for path, ref in snapshot.refutations_for(lid)
                        if refutations.is_counting(ref, h)]
            return refutations_block(matching, h)

        proof: RepairProof | None = None

        def on_proof(_proof_lid: str, proof_node: dict[str, Any], verified_hash: str | None) -> None:
            nonlocal proof
            proof = RepairProof(lid, dag, proof_node, verified_hash, objections,
                                replaced is not None, ctx.loop.code_dir)

        result = run_proof_loop(
            ctx,
            verbose=verbose,
            conjecture=self.conjecture_text,
            prover_sys=inputs["prover_sys"],
            reviser_sys=inputs["reviser_sys"],
            axiom_block=inputs["axiom_block"],
            reviser_axiom_block=inputs["reviser_axiom_block"],
            axioms=inputs["axioms"],
            verifier_sys=self.verifier_sys,
            axiom_ids=inputs["axiom_ids"],
            initial=initial,
            fresh_target=fresh_target,
            on_round=lambda state: None,
            on_proof=on_proof,
            get_dag=ctx.refresh,
            toggle_hotkey=lambda: None,
            never_cite=lambda d: dependents(d, [lid]) | {lid},
            objections_for=objections_for,
            opening=opening,
        )
        if proof is None:
            # Logged after the walk (report_failures); the caller's own line
            # says the repair failed as it happens.
            report = [
                f"{lid} could not be re-proved in {result['rounds']} prover "
                f"round(s)"
                + ("" if result["exhausted"]
                   else ", given up before its rounds ran out (see the notes "
                        "below)")
                + ("; the stored proof stays, with its refutation counting "
                   "against it." if replaced is None else
                   "; the stored proof stays, suspended with the lemmas it "
                   "cites.")
            ]
            report += [f"   · {note}" for note in result["attempt_notes"]]
            with self._failures_lock:
                self._failures.append(report)
            return "failed", None
        if self.defer is not None and self.defer(proof):
            return 'pending', None
        return self.publish(ctx, proof)

    def publish(self, ctx, proof: RepairProof) -> tuple[str, str | None]:
        """The same locked validation and publication, immediate or deferred."""
        lid, dag, node = proof.lid, proof.original, proof.node
        verbose = self.verbose
        try:
            with _commit_section(ctx):
                if _same_statement(node['statement'], dag.lemmas[lid]['statement']):
                    commit_reproof(ctx, lid, node, proof.verified_hash, verbose,
                                   original=dag, objections=proof.objections)
                    committed = lid
                else:
                    committed = new_lemma_id(ctx)
                    commit_lemma_to_dag(ctx, committed, node, proof.verified_hash,
                                        verbose, restates=lid, original=dag)
        except LemmaChanged as e:
            ctx.ui.log(f"{e}; skipped.", verbose)
            return "changed", None
        except ReproofRefused as e:
            ctx.ui.log(f"{e}.", verbose)
            return "failed", None
        finally:
            proof.discard_scripts()
        ctx.status(event=f"committed {committed}")
        if committed != lid:
            ctx.ui.log(
                f"{lid} could not be proved as it stands; a revised statement "
                f"was proved and committed as the new lemma {committed}. "
                f"{lid} stays as it was"
                + (", suspended." if proof.reworked else ", its refutations counting."),
                verbose,
            )
            return "restated", committed
        ctx.ui.log(
            f"{lid} re-proved; the new version stands under its id.",
            verbose,
        )
        return "reproved", lid

    def repair(
        self, ctx, lemma_id: str, from_execution: bool,
    ) -> Tuple[str, Optional[str], str]:
        """Repair the refuted lemma_id: re-verify it with its refutations on
        the table (re-running its scripts when from_execution), and re-prove
        it when that rejects it (reprove). The lemmas above it are the
        walk's (_repair_walk), not this step's.

        A dangling lemma — its proof cites a lemma or an axiom that is not
        there — is never put to the verifiers (verify_stored_lemma), so it
        has no rejection: it is re-proved straight away, the prover told
        which results are missing, and no refutation is dismissed.

        Returns (outcome, new id, why): outcome "accepted" (the
        re-verification accepted it), "reproved", "restated" (a revised
        statement was proved, as the new lemma new id), "pending" (the
        audit will publish it once its citations settle), "failed" (it could
        not be re-proved, or its hash could not be computed), "refused" (a
        fork), "no_verdict" (a verifier gave none: nothing was written for
        it) or "changed" (it changed from outside during the walk: skipped,
        nothing written); why, for "restated", why lemma_id no longer
        stands, which the lemmas citing it are told."""
        verbose = self.verbose
        # The snapshot first, then walk_changed: a refresh records the
        # change before it installs the snapshot (refresh._refresh_locked),
        # so a lemma a refresh moved is flagged in one or missing from the
        # other, never neither.
        dag = ctx.dag
        if lemma_id not in dag.lemmas or walk_blocked(ctx, dag, lemma_id):
            ctx.ui.log(f"{lemma_id} changed from outside during the walk; "
                       f"skipped, nothing written.", verbose)
            return "changed", None, ""
        refusal = _fork_refusal(dag, lemma_id)
        if refusal is not None:
            ctx.ui.log(f"Not repairing: {refusal}", verbose)
            return "refused", None, ""
        evidence: List[Tuple[Path, Dict[str, Any]]] = []
        try:
            outcome, just = self.verify(ctx, lemma_id, from_execution, evidence)
        except merkle.MerkleCycleError as e:
            ctx.ui.log(f"{e}", verbose)
            return "failed", None, ""
        if outcome == "changed":
            return "changed", None, ""
        if outcome == "dangling":
            # Not a rejection, and nothing was written: the proof cites a
            # lemma or axiom that is not there (verify_stored_lemma logged
            # which). Only a new proof brings it back.
            ctx.ui.log(
                f"{lemma_id} cites missing results; re-proving it through "
                f"the prover, verifier and reviser.",
                verbose,
            )
            outcome, new_id = self.reprove(
                ctx, lemma_id, _dangling_review(dag, lemma_id), evidence)
            if outcome == "failed":
                ctx.ui.log(
                    f"The repair of {lemma_id} failed; it and the lemmas "
                    f"that depend on it stay suspended.",
                    verbose,
                )
            return outcome, new_id, _dangling_why(dag, lemma_id)
        if outcome == "no_verdict":
            # Not a rejection: re-proving would replace a proof nobody
            # rejected.
            ctx.ui.log(
                f"{lemma_id} got no verdict; the repair stops "
                f"with nothing written for it. Re-run it once the server "
                f"answers.",
                verbose,
            )
            return "no_verdict", None, ""
        if outcome == "accepted":
            # The acceptance already dismissed the lemma's refutations
            # (the addressed file among them) and re-issued its
            # certificate.
            ctx.ui.log(f"{lemma_id} accepted on re-verification.", verbose)
            return "accepted", None, ""
        # The re-verification rejected the stored proof and wrote a new
        # refutation for the rejection. The repair's next step: re-prove
        # the lemma through the prover, verifier and reviser, the prover
        # first shown the stored proof and the rejection.
        ctx.ui.log(
            f"{lemma_id} rejected on re-verification; "
            f"re-proving it through the prover, verifier and reviser.",
            verbose,
        )
        outcome, new_id = self.reprove(ctx, lemma_id, just, evidence)
        if outcome == "failed":
            ctx.ui.log(
                f"The repair of {lemma_id} failed; it and the "
                f"lemmas that depend on it stay suspended.",
                verbose,
            )
        return outcome, new_id, (
            f"it was refuted. The verifier's reasoning:\n{just}" if just
            else "it was refuted.")

    def rework(
        self, ctx, lid: str, replaced: Dict[str, Tuple[str, str]], *,
        own: Optional[str] = None,
        objections: Sequence[Tuple[Path, Dict[str, Any]]] = (),
    ) -> Tuple[str, Optional[str]]:
        """A lemma whose proof cites lemmas this walk proved only under a
        revised statement (replaced, as in reprove), once everything it
        cites in the walk is settled: its stored proof is valid only given
        lemmas that no longer stand, so it is re-proved (reprove), the
        reviser deciding first what the lemmas proved in their place
        change. A lemma citing none of them needs nothing: its certificate
        covers the statements it cites, not their proofs (merkle.py), and
        those statements have not changed. own and objections: a seed's,
        from repair_reworked; none for a lemma above the seeds."""
        verbose = self.verbose
        dag = ctx.dag       # before walk_changed: see repair()
        if lid not in dag.lemmas or walk_blocked(ctx, dag, lid):
            ctx.ui.log(f"{lid} changed from outside during the walk; "
                       f"skipped, nothing written.", verbose)
            return "changed", None
        ctx.ui.log(
            f"\n{lid}: it cites {', '.join(sorted(replaced))}, proved in this "
            f"repair only under a revised statement; re-working its proof.",
            verbose,
        )
        return self.reprove(ctx, lid, None, list(objections),
                            replaced=replaced, own=own)

    def rework_dependent(
        self, ctx, lid: str, replaced: dict[str, tuple[str, str]],
    ) -> tuple[str, str | None, str]:
        """A citer with no objection of its own. As in repair(), explain a
        restatement to the next citer if the climb must continue."""
        outcome, new_id = self.rework(ctx, lid, replaced)
        why = ""
        if outcome in ("restated", "pending"):
            why = (f"its proof cites {', '.join(sorted(replaced))}, which no "
                   f"longer {'stands' if len(replaced) == 1 else 'stand'}, and "
                   f"it could not be proved as it stands with what was "
                   f"proved in {'its' if len(replaced) == 1 else 'their'} place.")
        return outcome, new_id, why

    def repair_reworked(
        self, ctx, lid: str, replaced: Dict[str, Tuple[str, str]],
        from_execution: bool,
    ) -> Tuple[str, Optional[str], str]:
        """A seed of proofs repair --all — refuted, or dangling under
        --dangling — whose proof also cites lemmas this walk proved only
        under a revised statement (replaced): re-worked against them
        (rework), with what is wrong with it besides, and returned as
        repair() returns.

        A dangling one is not verified, as in repair(): the reviser and the
        prover are told which results are not there. A refuted one is not
        re-verified first — an acceptance would leave it standing on
        lemmas that no longer stand — except one refuted by a re-execution
        (from_execution), whose scripts only a re-execution answers
        (repair_entry): its stored proof is re-verified with its scripts
        re-run, as repair() does, and only what that re-verification was
        shown and wrote is dismissed by a reproof. Otherwise its counting
        refutations (never an execution's) are shown with the rest, and
        dismissed by a reproof."""
        verbose = self.verbose
        dag = ctx.dag       # before walk_changed: see repair()
        if lid not in dag.lemmas or walk_blocked(ctx, dag, lid):
            ctx.ui.log(f"{lid} changed from outside during the walk; "
                       f"skipped, nothing written.", verbose)
            return "changed", None, ""
        refusal = _fork_refusal(dag, lid)
        if refusal is not None:
            ctx.ui.log(f"Not repairing: {refusal}", verbose)
            return "refused", None, ""
        cites = (f"its proof cites {', '.join(sorted(replaced))}, which no "
                 f"longer {'stands' if len(replaced) == 1 else 'stand'}")
        if any(dag.missing_citations(dag.lemmas[lid])):
            outcome, new_id = self.rework(
                ctx, lid, replaced, own=_dangling_review(dag, lid))
            return outcome, new_id, f"{_dangling_why(dag, lid)} Besides, {cites}."
        objections: List[Tuple[Path, Dict[str, Any]]] = []
        just: Optional[str] = None
        if from_execution:
            try:
                outcome, just = self.verify(ctx, lid, True, objections)
            except merkle.MerkleCycleError as e:
                ctx.ui.log(f"{e}", verbose)
                return "failed", None, ""
            if outcome in ("changed", "no_verdict"):
                if outcome == "no_verdict":
                    ctx.ui.log(f"{lid} got no verdict; the repair stops with "
                               f"nothing written for it.", verbose)
                return outcome, None, ""
            if outcome == "accepted":
                # Its scripts reproduced, and the acceptance dismissed its
                # refutations; what it cites is left.
                objections, just = [], None
        else:
            h = dag.hashes.get(lid) or ""
            objections = [
                (path, ref) for path, ref in dag.refutations_for(lid)
                if refutations.is_counting(ref, h)
                and not verdicts.is_execution_refutation(ref)
            ]
            just = "\n\n".join(
                str(ref.get("justification") or "").strip()
                for _path, ref in objections) or None
        own = (f"The stored proof was itself refuted, besides. The "
               f"verifier's reasoning:\n{just}" if just else None)
        outcome, new_id = self.rework(ctx, lid, replaced, own=own,
                                      objections=objections)
        return outcome, new_id, f"it was refuted, and {cites}."


def _same_statement(a: Any, b: Any) -> bool:
    """Whether two statements are the same up to whitespace
    (merkle.normalize): the test for a reproof rather than a new lemma."""
    return merkle.normalize(a) == merkle.normalize(b)


def _dangling_why(dag: Any, lemma_id: str) -> str:
    """Why a dangling lemma no longer stands, for the lemmas citing it."""
    missing_lemmas, missing_axioms = dag.missing_citations(dag.lemmas[lemma_id])
    named = ([f"lemma {lid}" for lid in missing_lemmas]
             + [f"axiom {aid}" for aid in missing_axioms])
    return f"its proof cites results that are not there ({', '.join(named)})."


def _replaced_review(dag: Any, replaced: Dict[str, Tuple[str, str]]) -> str:
    """What a lemma citing lemmas this walk replaced is told (the proof
    loop's opening): each one, why it no longer stands, its statement, and
    the lemma proved in its place. Nothing says the new lemma will serve:
    the reviser decides."""
    blocks = []
    for old, (new, why) in sorted(replaced.items()):
        blocks.append(
            f"Lemma {old} no longer stands: {why}\n"
            f"Its statement:\n{(dag.lemmas.get(old) or {}).get('statement', '')}\n"
            f"Proved in its place, as lemma {new}:\n"
            f"{(dag.lemmas.get(new) or {}).get('statement', '')}"
        )
    return (
        "The proof cites lemmas that no longer stand. For each, the repair "
        "could prove only a revised statement, as a new lemma, which may or "
        "may not serve this proof.\n\n"
        + "\n\n".join(blocks)
    )


def _citers_closure(dag: Any, start: Set[str], exempt: Set[str]) -> Set[str]:
    """start and every lemma citing one of them, directly or transitively,
    except through a lemma of exempt: one is neither added nor followed."""
    cited_by = dag.cited_by_map()
    out = set(start) - set(exempt)
    queue = list(out)
    while queue:
        for citer in cited_by.get(queue.pop(), []):
            if citer not in out and citer not in exempt:
                out.add(citer)
                queue.append(citer)
    return out


def _repair_walk(
    ctx, repairer: Repairer, seeds: Set[str], *, parallel: int,
    verbose: bool, by_execution: Set[str], counts: Counter,
    exempt: Set[str] = frozenset(),
    restated: Optional[Dict[str, str]] = None,
) -> None:
    """Repair the refuted lemmas seeds, and re-work what above them needs
    it, as one walk (loops/schedule.py): the work set is seeds and all
    their transitive dependents, each lemma handed out once, and only when
    every lemma it cites in the set is settled — up to parallel
    (--parallel) at once. A seed is repaired (Repairer.repair). A lemma
    that cites one this walk proved only under a revised statement is
    re-worked (Repairer.rework) against the new lemmas instead — a seed
    among them, its own refutation on the table too; any other lemma above
    keeps its certificate, which covers the statements it cites, and no
    statement changes under an id. So a lemma citing two refuted ones is
    looked at once, after both, with what replaced either there for its
    reviser and prover; never twice, and never by two workers at once.

    A seed is a refuted lemma, or a dangling one (its proof cites what is
    not there), which is re-proved without a re-verification.

    The climb goes on through every lemma proved under a revised
    statement: the lemmas citing it are re-worked in turn, and a lemma
    whose re-work keeps its statement ends the climb on that branch. A
    lemma left behind by a revision (the seed, or a re-worked lemma) stays
    as it was, suspended; nothing records what replaced it, so a later
    proofs repair --all, which takes every refuted lemma, repairs it again
    from scratch.

    A lemma is skipped, and so is everything above it, when it cites one
    that stays suspended whatever this walk does: forked, on a cycle,
    citing what is not there, refuted but not a seed, uncertified at the
    start (proofs verify --uncertified is its way back) — or, as the walk
    goes, one it could not repair or re-work, a fork it refused, or a
    seed refuted by a re-execution with no --tools to re-run it. Lemmas in
    exempt (the one lemma proofs repair --lemma names) are repaired
    whatever they cite.

    A missing verdict stops the walk: nothing new is started, the lemmas
    in flight finish. A lemma changed from outside while the walk runs
    (RunState.walk_changed) does not: it is skipped, with what stands on
    it, and the walk goes on. counts is filled in as the walk goes (so it
    is right after a Ctrl-C too), by outcome: for seeds accepted, reproved,
    restated (proved under a revised statement, as a new lemma),
    unstanding (so proved, but the new lemma is suspended: its certificate
    could not be written, say), failed, refused, skipped, needs_tools,
    no_verdict, changed; for the lemmas above them dep_current (nothing
    they cite was replaced), dep_reproved, dep_restated, dep_unstanding,
    dep_failed, dep_skipped, dep_changed; unreached_deps;
    and late_changed, walk lemmas an outside change moved only after the
    walk had settled them (run again for those). restated, when given,
    receives each lemma proved under a revised statement and the new
    lemma's id, as the walk goes."""
    dag = ctx.dag
    work_set = set(seeds) | dependents(dag, seeds)
    kinds = suspension_kinds(dag)
    stuck = (kinds["conflict"] | kinds["cycle"]
             | (kinds["dangling"] - set(seeds))
             | (kinds["refuted"] - set(seeds)) | kinds["uncertified"])
    # Under lock: what no step of this walk brings back. A lemma citing one
    # is skipped and joins them. Not through an exempt lemma: its repair
    # may drop the citation that held it (a re-proof cannot cite a
    # suspended lemma), and whether it stays held is known once it settles.
    blocked = _citers_closure(dag, stuck, exempt)
    # Under lock: the lemmas this walk proved only under a revised
    # statement: old id -> (the new lemma's id, why the old one no longer
    # stands). Only a lemma citing one of these is re-worked.
    replaced: Dict[str, Tuple[str, str]] = {}
    # Under lock: the lemmas this walk blocked as it went (a failure, a
    # refusal, a missing verdict, no --tools, a seed it could not repair,
    # and what stands on those) — unlike what was stuck from the start. A
    # skipped dependent is counted only when this walk caused the skip:
    # it cites one of these.
    blocked_here: Set[str] = set()
    lock = threading.Lock()
    total = len(seeds)
    sched = DagScheduler(dag, _dependency_order(dag, work_set))
    if len(work_set) > total:
        ctx.ui.log(
            f"{len(work_set) - total:,} lemma(s) depend on "
            f"{'it' if total == 1 else 'them'}: each one citing a lemma the "
            f"repair can prove only under a revised statement is re-worked "
            f"against the new lemma, once everything it cites is settled.",
            verbose,
        )
    # The lemmas of the walk that would settle the conjecture once they
    # stand (resolution.find, the suspension aside): one the walk can
    # prove only under a revised statement leaves the conjecture open.
    settling = {
        r.lemma_id: r.kind for r in resolution.find(
            {lid: dag.lemmas[lid] for lid in work_set if lid in dag.lemmas},
            (), repairer.conjecture_text)
    }

    # Under lock: the lemmas above the seeds this walk got to, whatever
    # came of each.
    reached = [0]
    # Under lock: the lemmas counted as changed from outside.
    changed_ids: Set[str] = set()
    # Under lock: the lemmas this walk brought back (accepted, re-proved,
    # or found current), and the new lemmas it proved in place of others;
    # after the walk, those of them still suspended though not held by
    # anything the walk knew of are counted as "undone": a certificate
    # that could not be written, or something they stand on changed from
    # outside.
    settled_ok: Set[str] = set()
    # Under lock: the lemmas of settling proved only under a revised
    # statement, with what was proved in their place; whether that leaves
    # the conjecture open is known only from the final DAG.
    unsettled: List[Tuple[str, str, str]] = []

    def work(wctx, lid: str) -> None:
        seed = lid in seeds
        dag = wctx.dag      # before walk_blocked: see Repairer.repair
        current = dag.lemmas.get(lid)
        if current is None or walk_blocked(wctx, dag, lid):
            # Changed from outside during the walk: skipped, and what
            # stands on it with it.
            with lock:
                if not seed:
                    reached[0] += 1
                blocked.add(lid)
                blocked_here.add(lid)
                changed_ids.add(lid)
                counts["changed" if seed else "dep_changed"] += 1
            return
        cited = [str(c) for c in current.get("cited_lemmas") or []]
        with lock:
            if not seed:
                reached[0] += 1
            if lid not in exempt and (
                    lid in blocked or any(c in blocked for c in cited)):
                blocked.add(lid)
                if seed:
                    # A refuted lemma this run was asked to repair and
                    # could not: what stands on it is this walk's skip too.
                    blocked_here.add(lid)
                    counts["skipped"] += 1
                elif any(c in blocked_here for c in cited):
                    # Held by something this walk failed at: so is what
                    # stands on it.
                    blocked_here.add(lid)
                    counts["dep_skipped"] += 1
                return
            if seed and lid in by_execution and wctx.code.runner is None:
                blocked.add(lid)
                blocked_here.add(lid)
                counts["needs_tools"] += 1
                return
            if seed:
                counts["started"] += 1
                n = counts["started"]
            mine = {c: replaced[c] for c in cited if c in replaced}
            if not seed and not mine:
                # Nothing it cites was replaced: its certificate matches as
                # it did.
                counts["dep_current"] += 1
                settled_ok.add(lid)
                return
        if seed and not mine:
            if total > 1:
                wctx.ui.log(f"\n[{n:,}/{total:,}] Repairing {lid}", verbose)
            outcome, new_id, why = repairer.repair(wctx, lid, lid in by_execution)
            key = outcome
        elif seed:
            # Refuted (or dangling), and citing lemmas this walk replaced:
            # re-worked against them, what else is wrong with it on the
            # table too.
            if total > 1:
                wctx.ui.log(f"\n[{n:,}/{total:,}] Repairing {lid}", verbose)
            outcome, new_id, why = repairer.repair_reworked(
                wctx, lid, mine, lid in by_execution)
            key = outcome
        else:
            outcome, new_id, why = repairer.rework_dependent(wctx, lid, mine)
            key = {"reproved": "dep_reproved", "restated": "dep_restated",
                   "failed": "dep_failed", "changed": "dep_changed"}[outcome]
        after = wctx.dag
        node = after.lemmas.get(lid) or {}
        # A new lemma committed without its certificate (one that could not
        # be written, say) is suspended from the start: nothing is re-worked
        # against it, and what cites lid is held, as after a failure.
        unusable = outcome == "restated" and (
            new_id not in after.lemmas or after.suspension().has(new_id))
        if unusable:
            # Not a repair: counted apart, so no summary calls it one.
            key = "unstanding" if seed else "dep_unstanding"
            wctx.ui.log(
                f"{new_id}, proved in place of {lid}, is suspended (see "
                f"above): proofs verify --lemma {new_id} can certify it. The "
                f"lemmas citing {lid} are left alone, suspended.",
                verbose,
            )
        # An exempt lemma whose stored proof was accepted stays held only by
        # a blocker the walk tolerated that is still unusable now (another
        # process may have certified it since). A re-proof is never held by
        # its citations: they were checked usable when it was published
        # (commit_reproof, commit_lemma_to_dag), and one refuted since
        # leaves it suspended, which the walk's last check counts as undone.
        held_by = (
            [c for c in node.get("cited_lemmas") or []
             if c in blocked and (c not in after.lemmas or after.suspension().has(c))]
            if lid in exempt and outcome == "accepted" else [])
        with lock:
            counts[key] += 1
            if outcome == "changed":
                changed_ids.add(lid)
            if outcome in ("accepted", "reproved"):
                settled_ok.add(lid)
            if outcome == "restated" and new_id:
                settled_ok.add(new_id)
                if restated is not None:
                    restated[lid] = new_id
                if lid in settling:
                    unsettled.append((lid, settling[lid], new_id))
            if outcome == "restated" and new_id and not unusable:
                # lid stays suspended, but is not blocked: what cites it is
                # re-worked against new_id. Nor is it a change the checks
                # of a stored proof citing it (refresh.unusable_citation,
                # in a re-verification under repair_reworked) should take
                # for one from outside: it is suspended by this walk's own
                # design, as the lemmas known blocked at the start are.
                # The run state is shared by the walk's workers.
                replaced[lid] = (new_id, why)
                ctx.run.walk_known_blocked = ctx.run.walk_known_blocked | {lid}
            if outcome in ("failed", "refused", "no_verdict", "changed") or unusable:
                blocked.add(lid)
                blocked_here.add(lid)
            elif held_by:
                # Repaired, but still citing a lemma that stays suspended:
                # suspended itself, and so is what stands on it.
                blocked.add(lid)
        if outcome == "no_verdict":
            sched.stop()

    try:
        moved = run_workers(ctx, sched, work, parallel, verbose,
                            dependents_of_changed=True,
                            known_blocked=frozenset(blocked))
        late = moved - changed_ids
        counts["late_changed"] = len(late)
        if late:
            ctx.ui.log(
                f"{len(late):,} lemma(s) changed from outside after this walk "
                f"settled them (e.g. {min(late)}); run again for those.",
                verbose,
            )
        final = ctx.dag.suspension()     # run_workers refreshed it last
        undone = {lid for lid in settled_ok - blocked if final.has(lid)}
        counts["undone"] = len(undone)
        if undone:
            ctx.ui.log(
                f"{len(undone):,} lemma(s) this walk brought back or proved "
                f"are still suspended (e.g. {min(undone)}): a certificate "
                f"that could not be written, or something they stand on "
                f"changed from outside; see above, and run again.",
                verbose,
            )
        found = resolution.find(ctx.dag.lemmas, final.suspended,
                                repairer.conjecture_text)
        for r in found:
            if r.lemma_id in settled_ok:
                ctx.ui.log(f"After this repair, {resolution.describe(r)}.",
                           verbose)
        if not found:
            for lid, kind, new_id in sorted(unsettled):
                ctx.ui.log(
                    f"{lid} would have {kind} the conjecture, but could be "
                    f"proved only under a revised statement ({new_id}), which "
                    f"does not settle it: the conjecture is open.",
                    verbose,
                )
    finally:
        counts["unreached_deps"] = len(work_set) - total - reached[0]
        repairer.report_failures(ctx)


def _incomplete_walk(counts: Counter) -> bool:
    # A replacement certified by another process before the final refresh
    # no longer counts as undone, but we already skipped its dependents.
    return any(counts[k] for k in ("unstanding", "dep_unstanding", "changed",
                                   "dep_changed", "late_changed", "undone"))


def _dependents_line(counts: Counter) -> str:
    """The lemmas above the seeds, counted: what the walk did with them."""
    parts = [
        f"{counts[key]:,} {what}"
        for key, what in (
            ("dep_reproved", "re-proved"),
            ("dep_restated", "proved only under a revised statement, as new "
                             "lemma(s)"),
            ("dep_unstanding", "proved only under a revised statement, but "
                               "the new lemma is suspended (see above)"),
            ("dep_failed", "could not be re-proved"),
            ("dep_skipped", "skipped, citing a lemma that stays suspended"),
            ("dep_changed", "changed from outside and skipped"),
        )
        if counts[key]
    ]
    return ("Of the lemmas above: " + "; ".join(parts) + ".") if parts else ""


def guarded_repair(ctx, verbose: bool, body) -> int:
    """Run body() with the repair's Ctrl-C handling: a KeyboardInterrupt,
    except while a re-proof is committed and certified, which waits for
    both. (With --parallel N the workers' own handling takes over while
    they run: schedule.run_workers.)"""
    previous_handler = signal.signal(
        signal.SIGINT, lambda signum, frame: _on_sigint_repair(ctx, signum, frame)
    )
    ctx.run.deferred_interrupt = _raise_interrupt
    try:
        return body()
    except KeyboardInterrupt:
        ctx.ui.log(
            "\nInterrupted; completed checks and repairs stand. "
            "Unresolved refutations remain on file.",
            verbose,
        )
        return 130
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        ctx.run.deferred_interrupt = None


def repair_session(
    ctx, *, root: Path, user_id: str, model_flags: "llm.Flags",
    verbose: bool, parser: argparse.ArgumentParser, lemmas_all: Optional[int],
    my_lemmas: Optional[int], tool_mode: str, strategy: Tuple[str, float],
    window_size: int, verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    ui: Any = None,
    comments: str = "",
    comments_lemma: Optional[str] = None,
) -> None:
    """The verify session, with the re-proof's lemma window and tool mode."""
    _verify_session(
        ctx,
        conjecture_dir=str(root), user_id=user_id, model_flags=model_flags,
        # A repair re-verifies, and re-proves what fails: the prover's and
        # the reviser's models as well as the verifiers'.
        roles=(*VERIFIER_ROLES, "prover", "reviser"),
        verbose=verbose, parser=parser, verifiers=verifiers,
        settings_flags=settings_flags,
        settings_file=settings_file, ui=ui,
        comments=comments, comments_lemma=comments_lemma,
    )
    ctx.settings.lemmas_all, ctx.settings.my_lemmas = lemmas_all, my_lemmas
    ctx.settings.strategy, ctx.settings.strategy_dial = strategy
    ctx.settings.window_size = window_size
    ctx.settings.tool_mode = tool_mode


def repair_entry(
    *,
    root: str,
    lemma_id: str,
    user_id: str,
    model_flags: "llm.Flags",
    verbose: bool,
    parser: argparse.ArgumentParser,
    lemmas_all: Optional[int] = None,
    my_lemmas: Optional[int] = None,
    tool_mode: str = DEFAULT_TOOL_MODE,
    strategy: Tuple[str, float] = REPAIR_STRATEGY,
    window_size: int = DEFAULT_WINDOW_SIZE,
    code: Optional[Code] = None,
    parallel: int = 1,
    verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    ui: Any = None,
    comments: str = "",
) -> int:
    """proofs repair DIR --lemma ID: repair the lemma lemma_id of the
    conjecture root.

    The first step is to re-verify the existing proof with the lemma's
    refutations as input — the verification a stored lemma gets from
    proofs verify, in which every refutation of the lemma is on the table
    with its justification. If the proof is accepted, the refutations are
    dismissed and their files deleted (the acceptance re-issues its
    certificate). A lemma whose proof cites a lemma or an axiom that is
    not there (a dangling lemma: a prune removed what it cites, say) is
    not re-verified — no verifier can judge a step resting on a statement
    it is not shown — and goes straight to the re-proof, the prover told
    which results are missing.

    If it is rejected, a new refutation file is written for the new
    rejection, and the lemma is re-proven through the prover, verifier
    and reviser, the prover first shown the stored proof and the
    rejection's justification. The reviser may keep the statement, revise
    it or replace it with a new lemma, but a statement never changes under
    an id (core/dag.py): a proof of the lemma's own statement is committed
    as a reproof — a new version under the same id, superseding the one
    rejected, in this run's own stream — certified, and the lemma's
    refutations dismissed; a proof of any other statement is committed as
    an ordinary new lemma under a new id, certified, and the lemma stays
    as it was, refuted. Nothing records the new lemma as replacing it: a
    later repair of the same lemma may prove yet another.

    A reproof under the same statement changes only the lemma's own hash
    — a dependent's hash covers the statements it cites, not their proofs
    (see merkle.py) — so its dependents keep their certificates and the
    walk leaves them alone. A new lemma leaves the lemmas citing the old
    one standing on a lemma that no longer stands. The repair therefore
    walks the lemmas above it (_repair_walk), each once everything it
    cites there is settled, and re-works each one citing a lemma the walk
    replaced: the reviser first, shown its stored proof and the new
    lemmas, decides whether the proof needs the old lemma at all, whether
    a new one will do, or whether the proof or the statement must change,
    and the loop goes on as any re-proof does, committing the same way. A
    re-worked lemma proved only under a revised statement is replaced in
    turn, and the climb goes on through the lemmas citing it; one that
    keeps its statement ends the climb on its branch. A lemma that cannot
    be re-proved keeps the proof it had, and the walk goes on around it:
    it and its dependents stay suspended. So does a lemma above that cites
    another lemma that stays suspended (another refuted one among them:
    proofs repair --all repairs those together), which is skipped.

    Returns the exit code: 0 when the lemma was re-verified or re-proved,
    or a revised statement proved in its place, and every lemma above
    needing it re-worked; 1 when a re-proof failed (its lemma and its
    dependents stay suspended), a re-verification could not hash the
    lemma, or the lemma is forked; EXIT_NO_VERDICT on an incomplete walk
    (including a replacement found suspended), or when a verifier gave no
    verdict on the named lemma's re-verification. A missing verdict is not a rejection: no
    refutation is written, nothing is re-proved, and the repair stops
    there; the same command can be re-run. (Inside a re-proof's rounds a
    missing verdict is the loop's own business, as in proofs run.)

    parallel (--parallel) re-works up to that many of the lemmas above
    at once; verifiers (--parallel-verifiers) runs up to that many of a
    lemma's verifiers at once — in the re-verifications and in the
    re-proof's rounds — and the first rejection ends the check.
    """
    ctx = Context(user=user_id, code=code if code is not None else Code())
    repair_session(
        ctx, root=Path(root), user_id=user_id, model_flags=model_flags,
        verbose=verbose,
        parser=parser, lemmas_all=lemmas_all, my_lemmas=my_lemmas,
        tool_mode=tool_mode, strategy=strategy, window_size=window_size,
        verifiers=verifiers,
        settings_flags=settings_flags,
        settings_file=settings_file, ui=ui,
        comments=comments, comments_lemma=lemma_id,
    )
    dag = ctx.dag
    if lemma_id not in dag.lemmas:
        parser.error(
            f"{lemma_id} is not a lemma of the DAG {root}; there is nothing "
            f"to repair"
        )
    refusal = _fork_refusal(dag, lemma_id)
    if refusal is not None:
        ctx.ui.log(f"Not repairing: {refusal}", verbose)
        return 1
    dangling = any(dag.missing_citations(dag.lemmas[lemma_id]))
    # A counting refutation written by a re-execution (proofs verify
    # --run-code: its model is exec:<tool>) is a script that did not
    # reproduce, a fact no reading can answer. The re-verification re-runs
    # the lemma's scripts too, so only a re-execution that reproduces
    # dismisses it. A dangling lemma is re-proved without one.
    by_execution = execution_refutations(dag, lemma_id)
    if by_execution and not dangling and ctx.code.runner is None:
        parser.error(
            f"{lemma_id} has a refutation written by a re-execution of its "
            f"scripts ({by_execution[0].name}); repairing it re-runs them, "
            f"so pass --tools"
        )
    from_execution = bool(by_execution) and not dangling
    ctx.ui.log(f"Repairing {lemma_id}", verbose)
    susp = dag.suspension()
    if dangling:
        ctx.ui.log(
            f"{lemma_id} is suspended ({'; '.join(susp.reasons(lemma_id))}); "
            f"the repair re-proves it. If what it cites is only not pulled "
            f"yet, stop here and pull instead: the re-proof replaces its "
            f"proof.",
            verbose,
        )
    elif susp.has(lemma_id):
        # The repair is precisely the case the suspension warns about
        # (see suspension.py).
        ctx.ui.log(
            f"{lemma_id} is suspended ({'; '.join(susp.reasons(lemma_id))}); "
            f"the repair re-verifies it anyway — an acceptance re-issues the "
            f"certificate and lifts the suspension.",
            verbose,
        )
    repairer = Repairer(ctx, verbose, parser)
    counts: Counter = Counter()
    restated: Dict[str, str] = {}

    def body() -> int:
        _repair_walk(
            ctx, repairer, {lemma_id}, parallel=parallel, verbose=verbose,
            by_execution={lemma_id} if from_execution else set(),
            counts=counts, exempt={lemma_id}, restated=restated,
        )
        line = _dependents_line(counts)
        if counts["no_verdict"]:
            ctx.ui.log(
                "The repair stopped on a missing verdict; nothing was "
                "written for " + lemma_id + "." + (f" {line}" if line else ""),
                verbose,
            )
            return EXIT_NO_VERDICT
        if counts["failed"] or counts["refused"]:
            return 1
        if counts["changed"]:
            ctx.ui.log(
                f"{lemma_id} changed from outside during the repair; nothing "
                f"was written for it. Run the repair again on its current "
                f"version." + (f" {line}" if line else ""),
                verbose,
            )
            return EXIT_NO_VERDICT
        if counts["unstanding"]:
            ctx.ui.log(
                f"The repair is not done: {lemma_id} could not be proved as "
                f"it stands, and the new lemma proved in its place, "
                f"{restated.get(lemma_id, '?')}, is suspended (see above); "
                f"the lemmas citing {lemma_id} were left alone."
                + (f" {line}" if line else ""),
                verbose,
            )
            return EXIT_NO_VERDICT
        if counts["restated"]:
            done = (f"{lemma_id} could not be proved as it stands; a revised "
                    f"statement was proved as the new lemma "
                    f"{restated.get(lemma_id, '?')}, and {lemma_id} stays "
                    f"as it was, suspended")
        else:
            done = lemma_id + (" accepted" if counts["accepted"] else " re-proved")
        ctx.ui.log(
            f"The repair is done: {done}." + (f" {line}" if line else ""),
            verbose,
        )
        if counts["dep_failed"]:
            return 1
        return EXIT_NO_VERDICT if _incomplete_walk(counts) else 0

    return guarded_repair(ctx, verbose, body)


def repair_all_entry(
    *,
    root: str,
    user_id: str,
    model_flags: "llm.Flags",
    verbose: bool,
    parser: argparse.ArgumentParser,
    lemmas_all: Optional[int] = None,
    my_lemmas: Optional[int] = None,
    tool_mode: str = DEFAULT_TOOL_MODE,
    strategy: Tuple[str, float] = REPAIR_STRATEGY,
    window_size: int = DEFAULT_WINDOW_SIZE,
    code: Optional[Code] = None,
    parallel: int = 1,
    verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    ui: Any = None,
    dangling: bool = False,
    comments: str = "",
) -> int:
    """proofs repair DIR --all: repair every lemma a refutation counts
    against, each the way proofs repair --lemma repairs one, cited lemmas
    first, and re-work what above them needs it — all as one walk
    (_repair_walk), so a lemma above two refuted ones is looked at once,
    after both. A refuted lemma citing one the walk could prove only under
    a revised statement is re-worked against the new lemma, rather than
    re-verified.

    A lemma proved only under a revised statement stays refuted beside
    the new lemma, and nothing records the one as replacing the other: the
    next proofs repair --all repairs it again, which may prove yet another
    statement in its place.

    With dangling (--dangling), the dangling lemmas too — those whose
    proof cites a lemma or an axiom that is not there — each re-proved
    without a re-verification. Opt-in: a result that is only not pulled
    yet also reads as missing, and a re-proof would replace a proof that
    needed only a pull.

    The refuted lemmas are read once, at the start, one per lemma however
    many refutation files it has; a refutation written during the run —
    a re-verification's rejection — waits for the next run. Every lemma
    is tried at most once. A refuted lemma citing one that stays
    suspended — forked, on a cycle, citing what is not there, uncertified
    (proofs verify --uncertified is its way back), or one this run could
    not repair — is skipped, and so is everything above it: the prover
    could not cite what it rests on. A lemma refuted by a re-execution
    needs --tools to be repaired, and is skipped without it.

    A missing verdict stops the run, as it stops a repair: nothing new is
    started, the lemmas in flight finish. The log has a repair's lines for
    each lemma repaired and counts otherwise, never a list of ids. Returns
    0 when nothing failed, 1 when a lemma could not be re-proved or was
    refused, EXIT_NO_VERDICT on a missing verdict or an incomplete walk
    (including a replacement found suspended), 130 on Ctrl-C.

    parallel (--parallel) works on up to that many lemmas at once, each
    only once everything it cites is settled; verifiers
    (--parallel-verifiers) runs up to that many of a lemma's verifiers at
    once, as in proofs repair.
    """
    ctx = Context(user=user_id, code=code if code is not None else Code())
    repair_session(
        ctx, root=Path(root), user_id=user_id, model_flags=model_flags,
        verbose=verbose,
        parser=parser, lemmas_all=lemmas_all, my_lemmas=my_lemmas,
        tool_mode=tool_mode, strategy=strategy, window_size=window_size,
        verifiers=verifiers,
        settings_flags=settings_flags,
        settings_file=settings_file, ui=ui,
        comments=comments,
    )
    name = Path(ctx.paths.conjecture_root).name
    dag = ctx.dag
    kinds = suspension_kinds(dag)
    refuted = kinds["refuted"]
    seeds = set(refuted) | (kinds["dangling"] if dangling else set())
    line = describe_suspension(dag, name)
    ctx.ui.log(line or "No lemma is suspended.", verbose)
    if kinds["dangling"] and not dangling:
        ctx.ui.log(
            f"{len(kinds['dangling']):,} lemma(s) cite a lemma or axiom that "
            f"is not there and are left alone: pull if what they cite is "
            f"only not pulled yet, or add --dangling to re-prove them.",
            verbose,
        )
    if not seeds:
        if line:
            ctx.ui.log("No refutation counts"
                       + (" and no lemma is dangling" if dangling else "")
                       + ": nothing to repair.", verbose)
        return 0
    by_execution = {
        str(r.get("lemma_id")) for _path, r in dag.refutations
        if str(r.get("lemma_id")) in refuted
        and verdicts.is_execution_refutation(r)
        and refutations.is_counting(r, dag.hashes.get(str(r.get("lemma_id"))) or "")
    }
    total = len(seeds)
    what = ("refuted or dangling lemma(s)" if dangling and kinds["dangling"]
            else "refuted lemma(s)")
    repairer = Repairer(ctx, verbose, parser)
    counts: Counter = Counter()
    if dangling and kinds["dangling"]:
        ctx.ui.log(
            f"{len(kinds['dangling']):,} dangling lemma(s) will be re-proved "
            f"(--dangling), each replacing its proof.",
            verbose,
        )
    ctx.ui.log(f"Repairing up to {total:,} {what}, cited lemmas first.",
               verbose)

    def summary() -> None:
        settled = sum(counts[k] for k in (
            "accepted", "reproved", "restated", "unstanding", "failed",
            "refused", "skipped", "needs_tools", "changed"))
        parts = [
            f"{counts[key]:,} {what}"
            for key, what in (
                ("unstanding", "proved only under a revised statement, but "
                               "the new lemma is suspended (see above)"),
                ("failed", "could not be re-proved"),
                ("refused", "forked (settle by hand)"),
                ("skipped", "skipped, citing a lemma that stays suspended"),
                ("needs_tools", "refuted by a re-execution (pass --tools)"),
                ("changed", "changed from outside and skipped (run again)"),
                ("no_verdict", "got no verdict"),
            )
            if counts[key]
        ]
        if total - settled - counts["no_verdict"]:
            parts.append(f"{total - settled - counts['no_verdict']:,} not reached")
        deps = _dependents_line(counts)
        ctx.ui.log(
            f"\nRepaired {counts['accepted'] + counts['reproved'] + counts['restated']:,} of "
            f"{total:,} {what} ({counts['accepted']:,} accepted on "
            f"re-verification, {counts['reproved']:,} re-proved"
            + (f", {counts['restated']:,} proved only under a revised "
               f"statement, as new lemma(s), the old left refuted"
               if counts["restated"] else "") + ")"
            + ("; " + "; ".join(parts) if parts else "") + "."
            + (f" {deps}" if deps else ""),
            verbose,
        )
        ctx.ui.log(describe_suspension(ctx.dag, name) or
                   "No lemma is suspended now.", verbose)

    def body() -> int:
        try:
            _repair_walk(
                ctx, repairer, seeds, parallel=parallel,
                verbose=verbose, by_execution=by_execution, counts=counts,
            )
        finally:
            summary()
        if counts["no_verdict"]:
            return EXIT_NO_VERDICT
        failed_any = counts["failed"] or counts["refused"] or counts["dep_failed"]
        if failed_any:
            return 1
        return EXIT_NO_VERDICT if _incomplete_walk(counts) else 0

    return guarded_repair(ctx, verbose, body)
