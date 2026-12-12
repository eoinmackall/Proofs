"""proofs verify: the verifier checks on a stored proof."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import llm
from ..core import cancel as cancel_mod
from ..core import certificates, merkle, refutations
from ..core.checkpoint import attach_run, open_fresh_run
from ..core.context import Code, Context, Paths
from ..core.dag import (
    Dag, _citation_closure, _dependency_order, describe_suspension, load_file,
    suspension_kinds, swap_dag, writer,
)
from ..tools.run_code import computations, execution, files
from ..validity import verdicts
from ..validity.steps import VERIFIER_AGENTS, role_of, verifier_steps
from ..workspace import layout as workspace
from ..workspace import settings as settings_mod
from .prompts import computations_block, verifier_context
from . import models as models_mod
from .reasoning import (
    VERIFIER_ROLE, VERIFIER_ROLES, _recorded_model, _wait_for_server, pinned,
)
from .schedule import DagScheduler, run_workers
from .verifiers import (
    _run_verifier, fan_out, stopping, verifier_prompt, with_verifier_failover,
)

# proofs verify / proofs repair: the exit code when a verifier gave no
# verdict (the server failed, or the reply could not be read). Distinct from
# 1, a real rejection, and from argparse's 2; nothing was written.
EXIT_NO_VERDICT = 3


def _verifier_prompts(ctx, parser: argparse.ArgumentParser) -> Dict[str, str]:
    """The three verifier prompts as the prompt paths give them, each
    checked non-empty: a verifier with an empty system prompt is not a
    verifier, and a missing prompt file is a setup error, not a verdict."""
    verifier_sys = {name: load_file(ctx.paths.prompt_paths[name]) for name in VERIFIER_AGENTS}
    missing = [name for name in verifier_sys if not verifier_sys[name]]
    if missing:
        parser.error(f"no prompt text for: {', '.join(missing)}")
    return verifier_sys


# Limit kills (a timeout, the memory cap) say nothing about a script's
# claim, only about this machine: such a re-execution is inconclusive.
# One re-execution at a time: each shows its scripts and asks on the
# terminal, which the workers of --parallel N must not do at once.
_REEXECUTE_LOCK = threading.Lock()


def _reexecute(
    ctx,
    lemma_id: str, node: Dict[str, Any], verbose: bool,
) -> Tuple[str, str, str]:
    """_reexecute_locked, one lemma at a time (_REEXECUTE_LOCK)."""
    if not ctx.code.run_code or not computations.entries(node):
        return "skip", "", ""
    ctx.status(role="waiting to show its scripts")
    # A worker waiting for the lock through a Ctrl-C, or a sibling's crash,
    # leaves at once (Cancelled) without showing or asking anything: a plain
    # acquire would hold up the shutdown behind the one at the prompt.
    cancel_mod.acquire(_REEXECUTE_LOCK, ctx.loop.cancel)
    try:
        return _reexecute_locked(ctx, lemma_id, node, verbose)
    finally:
        _REEXECUTE_LOCK.release()


def _reexecute_locked(
    ctx,
    lemma_id: str, node: Dict[str, Any], verbose: bool,
) -> Tuple[str, str, str]:
    """proofs verify --run-code: run the lemma's scripts again and compare.

    Every script is shown in full and the operator asked to confirm before
    anything runs — the scripts are other people's code, and the sandbox
    is a second line, not the first. Returns (outcome, message, tool):
    outcome is "skip" (nothing to run, or --run-code not given), "match"
    (every script exited 0 with the RESULT the lemma records; each
    execution is recorded in the run's computations stream), "mismatch" (one did not: message says
    how, and is the refutation's justification) or "inconclusive" (the
    operator declined, a script is missing or needs a tool this run does
    not have, or a run hit this machine's limits: nothing is recorded
    either way). tool names the tool of a mismatching run."""
    code = computations.entries(node)
    if not ctx.code.run_code or not code:
        return "skip", "", ""
    root = Path(ctx.paths.conjecture_root)
    scripts = []
    for e in code:
        text = computations.load_script(root, e)
        if text is None:
            return ("inconclusive",
                    f"script {computations.short(e)} has no intact copy on "
                    f"disk, so it cannot be re-run", "")
        if e["lang"] not in ctx.code.runner.tools:
            return ("inconclusive",
                    f"script {computations.short(e)} is {e['lang']}, and this "
                    f"verification was not given that tool (--tools)", "")
        scripts.append((e, text))
    ctx.status(role="waiting for you")
    # The scripts are shown with the live block off (paused), as the
    # question is: under it a log line shows only its first line, and the
    # operator is asked to read them in full.
    with ctx.ui.paused():
        ctx.ui.log(f"\n{lemma_id} rests on {len(scripts)} computation(s). "
                   f"Read them before running them:")
        for e, text in scripts:
            ctx.ui.log(f"\n----- [code:{computations.short(e)}] {e['lang']}, "
                       f"recorded RESULT: {json.dumps(e.get('produced_output'), sort_keys=True)}")
            ctx.ui.log(text.rstrip("\n"))
            ctx.ui.log("-----")
        if not sys.stdin.isatty():
            return ("inconclusive",
                    "--run-code asks before running anything, and there is "
                    "no terminal to ask on", "")
        # At the terminal: no cancel reaches a read of it, so a shutdown
        # does not wait for this thread (RunState.at_menu,
        # schedule.run_workers).
        me = threading.current_thread().name
        ctx.run.at_menu.add(me)
        try:
            answer = input(f"Run these {len(scripts)} script(s) in the sandbox? [y/N] ")
        except EOFError:
            answer = ""
        finally:
            ctx.run.at_menu.discard(me)
    # Answered after a Ctrl-C: nothing runs.
    cancel_mod.check(ctx.loop.cancel)
    if answer.strip().lower() not in ("y", "yes"):
        return "inconclusive", "the operator declined to run the scripts", ""
    # The re-runs' files go when the comparison is done: nothing cites them.
    rerun_dir = files.loop_dir(ctx) / "rerun"
    ctx.status(role="re-running scripts")
    try:
        return _rerun(ctx, scripts, rerun_dir, verbose)
    finally:
        shutil.rmtree(rerun_dir, ignore_errors=True)


def _rerun(ctx, scripts, rerun_dir: Path, verbose: bool) -> Tuple[str, str, str]:
    """_reexecute's re-runs, each in rerun_dir."""
    for e, text in scripts:
        sid = computations.short(e)
        try:
            # cancel: a script killed by a Ctrl-C (or a sibling worker's
            # crash) raises Cancelled, and is never read as a run that did
            # not reproduce — which would write a refutation.
            res = ctx.code.runner.run(e["lang"], text, rerun_dir, sid,
                                      cancel=ctx.loop.cancel)
        except execution.HarnessError as ex:
            return "inconclusive", f"script {sid}: {ex}", ""
        found = ctx.code.runner.tools[e["lang"]]
        tool = f"{found.spec.name} {found.version}"
        ctx.ui.log(f"  [code:{sid}] re-run with {tool}: {res.status}"
            + (f" — {res.failure}" if res.failure else
               f", RESULT {json.dumps(res.result, sort_keys=True)}"),
            verbose)
        if res.limit_killed:
            return ("inconclusive",
                    f"script {sid} hit this machine's limits ({res.failure}); "
                    f"raise them (proofs limits) and re-run", "")
        recorded = e.get("produced_output")
        if res.status == "ok" and computations.result_hash(res.result) == \
                computations.result_hash(recorded):
            computations.record_run(writer(ctx, computations.DIR_NAME), res.log)
            continue
        if res.status == "ok":
            how = (f"it printed RESULT {json.dumps(res.result, sort_keys=True)}, "
                   f"but the lemma records "
                   f"{json.dumps(recorded, sort_keys=True)}")
        else:
            how = res.failure
            if res.stderr_tail:
                how += "\nstderr (tail):\n" + res.stderr_tail
        return ("mismatch",
                f"Re-execution of script [code:{sid}] with {tool} "
                f"({found.path}) does not reproduce the computation the proof "
                f"rests on: {how}.", tool)
    return "match", "", ""


def verify_stored_lemma(
    ctx,
    dag: Any,
    axioms: List[Dict[str, Any]],
    lemma_id: str,
    conjecture_text: str,
    verifier_sys: Dict[str, str],
    verbose: bool,
) -> Tuple[str, Optional[str]]:
    """_verify_stored_lemma, with any verifier pins a failed-over check
    (--with-fallback) sets kept for its refutation or certificate and
    dropped after it: the next lemma starts on the verifiers' own model."""
    with pinned(ctx, {}):
        return _verify_stored_lemma(ctx, dag, axioms, lemma_id,
                                    conjecture_text, verifier_sys, verbose)


def _verify_stored_lemma(
    ctx,
    dag: Any,
    axioms: List[Dict[str, Any]],
    lemma_id: str,
    conjecture_text: str,
    verifier_sys: Dict[str, str],
    verbose: bool,
) -> Tuple[str, Optional[str]]:
    """The three verifier checks on a lemma that is already in the DAG,
    with the refutation bookkeeping around them (see refutations.py).

    The lemma's current Merkle hash is recomputed from the DAG and
    axioms as they stand now, and every refutation file the lemma has
    is loaded. A refutation counts while its hash matches the current
    one (refutations.is_counting); the ones that do not are stale —
    objections to versions of the lemma that are no longer in the files —
    and their justifications are passed to the verifiers all the same,
    so a known objection is not forgotten. The
    counting ones go on the table as well, marked as such: an objection
    to the proof as it stands now is the one a re-verification is
    answering, and proofs repair runs on exactly that case. A lemma with
    a counting refutation is warned about before the checks start.

    A rejection ends the count, the run loop's rule, and the rejecting
    verifier's justification is what the new refutation file records,
    under the user who ran the verification and the model under which it
    happened. An acceptance issues the certificate — in this run's own
    certificate stream, the verifier recorded the way a certificate
    records it — and
    dismisses the refutations whose justifications were on the table: the
    stale ones, and the counting ones, answered.

    A step that gives no verdict at all (_run_verifier's "" or
    "unavailable": the server failed or replied with nothing, the reply
    could not be read, or the pass hit the context wall) ends the count too, but writes nothing: a
    refutation is the record of a verifier's rejection, and a missing
    verdict is not one — written, it would suspend the lemma and everything
    above it for a server outage. Nothing is issued or dismissed either;
    the lemma stands exactly as it did, and the verification can be re-run.
    An acceptance whose certificate cannot be written ends the same way:
    the refutations are kept rather than dismissed with no record of the
    acceptance in their place.

    Returns (outcome, justification): ("accepted", None), ("rejected", the
    rejecting justification), or ("no_verdict", why there was none).
    """
    node = dag.lemmas.get(str(lemma_id))
    if node is None:
        raise KeyError(f"{lemma_id!r} is not a lemma of the DAG")
    h = dag.hash(lemma_id)

    on_file = dag.refutations_for(lemma_id)
    stale = 0
    # A counting refutation from a re-execution (model exec:<tool>) says a
    # script did not reproduce; only a re-execution that does can answer
    # it, so the verifiers' reading alone may not dismiss it.
    exec_counting = [
        path for path, ref in on_file
        if refutations.is_counting(ref, h)
        and verdicts.is_execution_refutation(ref)
    ]
    for path, ref in on_file:
        if refutations.is_counting(ref, h):
            ctx.ui.log(
                f"{lemma_id} has a refutation that counts ({path.name}): "
                f"the proof it rejects is the proof in the file now.",
                verbose,
            )
        else:
            stale += 1
    if stale:
        ctx.ui.log(
            f"{lemma_id} has {stale} stale refutation(s); their "
            f"justifications go to the verifiers.",
            verbose,
        )

    # --run-code: the computations first. A script that no longer gives
    # what the lemma records is a rejection on its own, before any
    # verifier reads the proof; an inconclusive re-run leaves the reading
    # verification to decide.
    exec_name = exec_counting[0].name if exec_counting else None
    why = verdicts.unanswerable_without_reexecution(
        lemma_id, exec_name, ctx.code.run_code,
    )
    if why is not None:
        ctx.ui.log(why, verbose)
        return "no_verdict", why
    outcome, message, tool = _reexecute(ctx, lemma_id, node, verbose)
    why = verdicts.unsettled_by_reexecution(lemma_id, exec_name, outcome, message)
    if why is not None:
        ctx.ui.log(why, verbose)
        return "no_verdict", why
    if outcome == "mismatch":
        path = refutations.record(
            ctx.paths.conjecture_root, lemma_id, h, ctx.user,
            verdicts.execution_model(tool), "reject", message, node["file"],
        )
        ref = refutations.load(path)
        swap_dag(ctx, lambda dag: dag.with_refutation(path, ref))
        ctx.status(event="a script did not reproduce")
        ctx.ui.log(f"{message}\nRefutation for {lemma_id} written: {path}", verbose)
        return "rejected", message
    if outcome == "inconclusive":
        ctx.ui.log(f"  Re-execution inconclusive: {message}. Nothing is recorded "
            f"for it; the verifiers read the proof as usual.", verbose)
    elif outcome == "match":
        ctx.ui.log(f"  Every computation of {lemma_id} reproduced; recorded in "
            f"the run's computations stream.", verbose)

    outcome, justification = with_verifier_failover(ctx, lambda: review_stored(
        ctx, dag, axioms, lemma_id, conjecture_text, verifier_sys, verbose, on_file,
    ), verbose)
    if outcome == "no_verdict":
        return outcome, justification
    if outcome == "rejected":
        path = refutations.record(
            ctx.paths.conjecture_root, lemma_id, h, ctx.user,
            _recorded_model(ctx, VERIFIER_ROLE),
            "reject", justification, node["file"],
        )
        ref = refutations.load(path)
        swap_dag(ctx, lambda dag: dag.with_refutation(path, ref))
        ctx.ui.log(f"Refutation for {lemma_id} written: {path}", verbose)
        return outcome, justification
    return _accept_stored(ctx, lemma_id, h, on_file, verbose)


def review_stored(
    ctx, dag: Dag, axioms: List[Dict[str, Any]], lemma_id: str,
    conjecture_text: str, verifier_sys: Mapping[str, str], verbose: bool,
    on_file: List[Tuple[Path, Dict[str, Any]]], *,
    accepted: Collection[str] = (),
    on_verdict: Optional[Callable[[str, str, str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Tuple[str, Optional[str]]:
    """Read one stored proof on a fixed snapshot. No evidence is written or
    dismissed here. A citation audit can checkpoint each completed agent and
    supply its already-accepted agents on resume. Never re-executes scripts."""
    node = dag.lemmas[lemma_id]
    h = dag.hash(lemma_id)
    cited_lemmas = [str(c) for c in node.get("cited_lemmas", [])]
    cited_axioms = [str(r) for r in node.get("cited_axioms", [])]
    statement = str(node.get("statement") or "")
    proof = dag.proof(lemma_id)

    notes = [
        {
            "verifier": str(ref.get("verifier") or ""),
            "model": str(ref.get("model") or ""),
            "date": str(ref.get("date") or ""),
            "verdict": str(ref.get("verdict") or ""),
            "hash": str(ref.get("hash") or ""),
            "hash_matches_current": refutations.is_counting(ref, h),
            "justification": str(ref.get("justification") or ""),
        }
        for _path, ref in on_file
    ]
    refutation_block = ""
    if notes:
        refutation_block = (
            "Known refutations (rejections of this lemma on record, oldest "
            "first; each carries the verifier's justification. A hash that "
            "no longer matches the lemma's is an objection to an earlier "
            "version of it, kept so the objection is not lost when the "
            "lemma changes; one that still matches is an objection to the "
            "proof as it stands):\n"
            f"{json.dumps(notes, indent=2)}\n\n"
        )

    verifier_user = (
        "Cited results (statements of exactly the lemmas and axioms "
        "the proof declares it used):\n"
        f"{json.dumps(verifier_context(dag, cited_lemmas, cited_axioms, axioms), indent=2)}\n\n"
        f"{refutation_block}"
        "Target lemma:\n"
        f"{json.dumps({'id': lemma_id, 'statement': statement}, indent=2)}\n\n"
        f"Proposed proof:\n{proof}"
        + computations_block(ctx, node)
    )
    steps = verifier_steps(node)
    ctx.status(lemma=lemma_id, attempt="")
    prompts = {agent: verifier_prompt(ctx, verifier_sys, agent) for agent in steps}

    def run_step(step_ctx, agent: str) -> Tuple[str, str]:
        """One verifier. A citation recheck (should_stop given) waits out an
        unreachable server and retries, as the proof loop's verifiers do: an
        outage is not a missing verdict, and must not pause a long run. It
        gives up only when should_stop fires during the wait, and the
        UNAVAILABLE it then returns counts as no verdict. proofs verify
        (no should_stop) reports an outage at once, as before."""
        role = role_of(agent)
        while True:
            decision, justification = _run_verifier(
                step_ctx, role, prompts[agent], verifier_user, verbose,
            )
            if decision != verdicts.UNAVAILABLE or should_stop is None:
                return decision, justification
            step_ctx.ui.log(
                f"Verifier {steps.index(agent) + 1}/{len(steps)} ({role}): "
                f"{decision.upper()} — {justification}",
                verbose,
            )
            if not _wait_for_server(
                step_ctx, role,
                lambda: stopping(step_ctx) or should_stop(), verbose,
            ):
                return decision, justification

    # --parallel-verifiers: the verifiers run at once. The first rejection settles
    # it, as the first one does in step order, and the rest are not waited
    # for; a missing verdict starts no further verifier but waits for the
    # running ones, since a rejection among them is a verdict to record.
    missing: Optional[Tuple[int, str, str]] = None
    remaining = [agent for agent in steps if agent not in accepted]
    with fan_out(ctx, remaining, run_step, ctx.settings.parallel_verifiers) as results:
        if results.parallel:
            ctx.status(role="verifiers")
            ctx.ui.log(
                f"Running {len(steps)} verifier checks on {lemma_id}, "
                f"{results.workers} at a time.",
                verbose,
            )
        completed = 0
        for agent, (decision, justification) in results:
            completed += 1
            kind = verdicts.record_kind(decision)
            if on_verdict and kind != verdicts.NOTHING:
                on_verdict(agent, decision, justification)
            step, role = steps.index(agent) + 1, role_of(agent)
            ctx.ui.log(
                f"Verifier {step}/{len(steps)} ({role}): "
                f"{decision.upper() or '???'} — {justification}",
                verbose,
            )
            if kind == verdicts.REFUTATION:
                rest = results.abandoned()
                if rest:
                    ctx.ui.log(
                        f"Not waiting for {', '.join(role_of(a) for a in rest)}.",
                        verbose,
                    )
                ctx.status(event=f"verifier {step}/{len(steps)} rejected")
                return "rejected", justification
            if kind == verdicts.NOTHING and missing is None:
                missing = (step, role, justification)
                results.drain()
            elif should_stop and should_stop() and completed < len(remaining):
                results.drain()
        if missing is None and completed < len(remaining):
            return 'no_verdict', 'check interrupted'
    if missing is not None:
        step, role, justification = missing
        ctx.status(event=f"verifier {step}/{len(steps)} gave no verdict")
        ctx.ui.log(
            f"No verdict on {lemma_id} from {role}; no refutation is "
            f"written and nothing is certified. Re-run once the server "
            f"is answering.",
            verbose,
        )
        return "no_verdict", justification
    return "accepted", None


def _accept_stored(
    ctx, lemma_id: str, h: str, on_file: List[Tuple[Path, Dict[str, Any]]],
    verbose: bool,
) -> Tuple[str, Optional[str]]:
    """Publish a successful manual verification; dismiss only objections read."""
    try:
        line = certificates.record(
            writer(ctx, certificates.DIR_NAME), lemma_id, h, ctx.user,
            _recorded_model(ctx, VERIFIER_ROLE),
        )
    except OSError as e:
        # The acceptance is only as good as its record: without the
        # certificate the lemma stays suspended, and dismissing the
        # refutations now would delete the objections while leaving
        # nothing in their place. Keep them, and say the verification has
        # to be re-run — the no-verdict outcome: nothing was written.
        ctx.ui.log(
            f"{lemma_id} passed the verifier checks, but the certificate "
            f"could not be written ({e}); its refutations are kept and "
            f"nothing is recorded. Re-run the verification once the "
            f"certificate file is writable.",
            verbose,
        )
        ctx.status(event="certificate not written")
        return "no_verdict", f"the certificate could not be written: {e}"
    swap_dag(ctx, lambda dag: dag.with_certificate(line))
    ctx.status(event=f"certified {lemma_id}")
    ctx.ui.log(
        f"Certificate for {lemma_id}: accepted by {ctx.user} "
        f"(model {_recorded_model(ctx, VERIFIER_ROLE)}).",
        verbose,
    )
    dismissed = []
    for path, _ref in on_file:
        try:
            refutations.delete(path)
            dismissed.append(path)
            ctx.ui.log(f"Refutation dismissed: {path}", verbose)
        except OSError as e:
            ctx.ui.log(f"Could not delete the refutation {path}: {e}", verbose)
    swap_dag(ctx, lambda dag: dag.without_refutations(dismissed))
    ctx.ui.log(
        f"Lemma {lemma_id} passed all verifier checks.",
        verbose,
    )
    return "accepted", None


def _verify_session(
    ctx,
    *,
    conjecture_dir: str,
    user_id: str,
    model_flags: "llm.Flags",
    verbose: bool,
    parser: argparse.ArgumentParser,
    verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    roles: Sequence[str] = VERIFIER_ROLES,
    ui: Any = None,
) -> None:
    """The shared setup of proofs verify and proofs repair: the backend
    and the conjecture's paths, the run's, minus the run's — no
    checkpoint, no hotkey, no SIGINT handler. A verify or repair writes
    only refutation files and its own run's streams (certificates,
    reproofs, executions). Fills the context main() fills, so
    the in-memory DAG (ctx.dag) and the verifier plumbing below run
    unchanged. user_id is the user running the verification: the verifier
    of record in any certificate issued and any refutation written.

    The certificates and refutations this session writes name the model
    _recorded_model() reports for the verifiers, not the request.
    model_flags is the command's backend flags (cli/flags.py, model_flags),
    routed with the --settings file (loops/models.py). verifiers is
    --parallel-verifiers: how many of a lemma's verifiers run at once.
    settings_flags is settings_mod.flag_values of the command's args: the
    settings flags passed, over settings_file (--settings, None when not
    passed), over the built-in defaults. roles are
    the roles the command calls, whose models are connected: the
    verifiers for proofs verify; repair adds the prover and the reviser.
    ui is the command's UI (--ui, chosen by cli/main.py before
    setup_code, which reports through it too), None for ctx's own: a
    live block is drawn for the walk alone (schedule.run_workers); the
    setup before it and the counts after it print as plain lines.
    """
    if ui is not None:
        ctx.ui = ui
    conjecture = Path(conjecture_dir).resolve()
    try:
        ctx.settings = settings_mod.resolve(settings_file, settings_flags)
        models_mod.connect(ctx, ctx.settings, model_flags, verbose, roles)
    except (settings_mod.SettingsError, llm.RoutingError,
            llm.ProbeError) as e:
        parser.error(str(e))
    ctx.settings.parallel_verifiers = verifiers
    ctx.user = user_id
    try:
        paths = workspace.resolve(conjecture_dir)
    except workspace.ConjectureNotFound as e:
        parser.error(str(e))
    ctx.paths = Paths.from_run_paths(paths)
    # A run of its own, with a lock and no checkpoint (core/checkpoint.py).
    run = open_fresh_run(paths.root, user_id)
    attach_run(ctx, run, checkpoint=False)
    ctx.ui.log(workspace.describe(paths), verbose)
    ctx.ui.header(conjecture=paths.root.name, model=ctx.models.summary(),
                  run=run.id)


def verify_entry(
    *,
    lemma_id: str,
    root: str,
    full: bool,
    user_id: str,
    model_flags: "llm.Flags",
    verbose: bool,
    parser: argparse.ArgumentParser,
    run_code: bool = False,
    code: Optional[Code] = None,
    parallel: int = 1,
    verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    ui: Any = None,
) -> int:
    """proofs verify NAME LEMMA_ID [--full]: the three verifier checks on
    the stored proof of a lemma that is already in the DAG, with the
    refutation and certificate bookkeeping that verify carries — a
    rejection writes a refutation file, an acceptance issues a certificate
    and dismisses the refutations whose justifications were on the table.

    root is the conjecture directory. With --full the lemma's cited lemmas
    are verified first, in dependency order, the target last: each lemma
    once every lemma it cites is verified (loops/schedule.py), up to
    parallel (--parallel) of them at once. A rejection anywhere stops the
    verification: nothing new is started, and the lemmas already being
    verified finish, their verdicts recorded. Returns the exit code: 0
    when every lemma verified was accepted, 1 when one was rejected (its
    refutation written), EXIT_NO_VERDICT when a verifier gave no verdict
    and none rejected (nothing written for that lemma; re-run once the
    server answers).

    run_code (--run-code, which needs --tools) re-executes each lemma's
    scripts before its verifiers read it (_reexecute), asking first, one
    lemma at a time. verifiers (--parallel-verifiers) runs up to that many
    of a lemma's verifiers at once; the first rejection ends its check.
    """
    ctx = Context(user=user_id, code=code if code is not None else Code())
    ctx.code.run_code = run_code
    _verify_session(
        ctx,
        conjecture_dir=root, user_id=user_id, model_flags=model_flags,
        verbose=verbose, parser=parser, verifiers=verifiers,
        settings_flags=settings_flags,
        settings_file=settings_file, ui=ui,
    )
    dag = ctx.dag
    if lemma_id not in dag.lemmas:
        parser.error(f"{lemma_id} is not a lemma of the DAG {root}")
    order = _citation_closure(dag, lemma_id) if full else [lemma_id]
    # Suspension is computed, not stored, and it does not reach in here:
    # verify loads the suspended lemmas too (see suspension.py) —
    # it is the path back to them. The warning names a lemma the run must
    # not build on as one.
    susp = dag.suspension()
    if not full and susp.has(lemma_id):
        ctx.ui.log(
            f"{lemma_id} is suspended ({'; '.join(susp.reasons(lemma_id))}); "
            f"it is loaded and verified anyway — the verification is how "
            f"the suspension is lifted.",
            verbose,
        )
    conjecture_text = load_file(ctx.paths.conjecture_file)
    verifier_sys = _verifier_prompts(ctx, parser)
    if full:
        # Counted, not listed: a closure can run to thousands of lemmas.
        held = sum(1 for lid in order if susp.has(lid))
        ctx.ui.log(
            f"Verifying {len(order):,} lemma(s), cited lemmas first, "
            f"{lemma_id} last"
            + (f"; {held:,} of them suspended, verified anyway — the "
               f"verification is how a suspension is lifted" if held else "")
            + ".",
            verbose,
        )
    sched = DagScheduler(dag, order)
    lock = threading.Lock()
    # The first rejection, else the first missing verdict, else a cycle.
    stops: Dict[str, str] = {}

    def work(wctx, lid: str) -> None:
        try:
            outcome, _just = verify_stored_lemma(
                wctx,
                wctx.dag, wctx.dag.axioms, lid, conjecture_text,
                verifier_sys, verbose,
            )
        except merkle.MerkleCycleError as e:
            wctx.ui.log(f"{e}", verbose)
            outcome = "cycle"
        if outcome == "accepted":
            return
        sched.stop()
        with lock:
            stops.setdefault(outcome, lid)

    try:
        run_workers(ctx, sched, work, parallel, verbose)
    finally:
        # After the walk, with the live block down: logged under it, these
        # would push the verdict's own line out of the few it shows.
        if "rejected" in stops:
            ctx.ui.log(f"{stops['rejected']} rejected; verification stops "
                       f"here.", verbose)
        if "no_verdict" in stops:
            ctx.ui.log(
                f"{stops['no_verdict']} got no verdict; verification stops "
                f"here, with nothing written.",
                verbose,
            )
    if "rejected" in stops or "cycle" in stops:
        return 1
    if "no_verdict" in stops:
        return EXIT_NO_VERDICT
    return 0


def verify_uncertified_entry(
    *,
    root: str,
    run_code: bool,
    user_id: str,
    model_flags: "llm.Flags",
    verbose: bool,
    parser: argparse.ArgumentParser,
    code: Optional[Code] = None,
    parallel: int = 1,
    verifiers: int = 1,
    settings_flags: Optional[Dict[str, Any]] = None,
    settings_file: Optional[Path] = None,
    ui: Any = None,
) -> int:
    """proofs verify NAME --uncertified: bring back, from the roots up,
    every suspended lemma that only a verification stands between and the
    DAG — the "uncertified" and "cites" kinds of core.dag.suspension_kinds.

    The two kinds are walked together in dependency order, cited lemmas
    first: each lemma once every lemma it cites among them is settled
    (loops/schedule.py), up to parallel (--parallel) at once. An
    uncertified lemma gets the three verifier checks of
    verify_stored_lemma: an acceptance issues its certificate, a rejection
    writes its refutation, for proofs repair. A lemma of the cites kind
    has a certificate that stands, so it is not verified: it comes back by
    itself once what it cites is certified. A lemma citing one that stays
    suspended — refuted, forked, on a cycle, citing what is not there, or
    rejected here — is skipped,
    since a certificate would not lift its suspension; so is everything
    above it. A rejection does not stop the walk; a missing verdict does,
    with nothing written for that lemma, as in verify_entry: nothing new
    is started, and the lemmas already being verified finish.

    The log has a line per lemma verified and counts otherwise, never a
    list of ids. Returns 0 when nothing was rejected, 1 when a lemma was
    (its refutation written), EXIT_NO_VERDICT on a missing verdict.
    """
    ctx = Context(user=user_id, code=code if code is not None else Code())
    ctx.code.run_code = run_code
    _verify_session(
        ctx,
        conjecture_dir=root, user_id=user_id, model_flags=model_flags,
        verbose=verbose, parser=parser, verifiers=verifiers,
        settings_flags=settings_flags,
        settings_file=settings_file, ui=ui,
    )
    name = Path(ctx.paths.conjecture_root).name
    kinds = suspension_kinds(ctx.dag)
    walk = kinds["uncertified"] | kinds["cites"]
    # The suspended lemmas no certificate brings back: what cites one stays
    # suspended whatever it is given. A rejection here joins them.
    stuck = set(kinds["refuted"] | kinds["conflict"] | kinds["cycle"]
                | kinds["dangling"])
    line = describe_suspension(ctx.dag, name)
    ctx.ui.log(line or "No lemma is suspended.", verbose)
    if not kinds["uncertified"]:
        if line:
            ctx.ui.log("None is uncertified: nothing to verify.", verbose)
        return 0
    conjecture_text = load_file(ctx.paths.conjecture_file)
    verifier_sys = _verifier_prompts(ctx, parser)
    total = len(kinds["uncertified"])
    ctx.ui.log(
        f"Verifying up to {total:,} uncertified lemma(s), cited lemmas first.",
        verbose,
    )
    lock = threading.Lock()
    counts = {"certified": 0, "rejected": 0, "skipped": 0, "started": 0,
              "no_verdict": 0, "cycle": 0}
    # The first lemma that got no verdict, which stops the walk.
    no_verdict: Dict[str, str] = {}

    def summary() -> None:
        done = counts["certified"] + counts["rejected"] + counts["cycle"]
        ctx.ui.log(
            f"\nCertified {counts['certified']:,}; rejected "
            f"{counts['rejected']:,} (each with a refutation for proofs "
            f"repair); skipped {counts['skipped']:,} citing a lemma that "
            f"stays suspended; "
            + (f"{counts['no_verdict']:,} got no verdict; "
               if counts["no_verdict"] else "")
            + f"{total - done - counts['skipped'] - counts['no_verdict']:,} "
            f"not reached.",
            verbose,
        )
        ctx.ui.log(describe_suspension(ctx.dag, name) or
                   "No lemma is suspended now.", verbose)

    sched = DagScheduler(ctx.dag, _dependency_order(ctx.dag, walk))

    def work(wctx, lid: str) -> None:
        cited = wctx.dag.lemmas[lid].get("cited_lemmas") or []
        with lock:
            if any(c in stuck for c in cited):
                stuck.add(lid)
                if lid in kinds["uncertified"]:
                    counts["skipped"] += 1
                return
            if lid in kinds["cites"]:
                return
            counts["started"] += 1
            n = counts["started"]
        wctx.ui.log(f"\n[{n:,}/{total:,}] {lid}", verbose)
        try:
            outcome, _just = verify_stored_lemma(
                wctx,
                wctx.dag, wctx.dag.axioms, lid, conjecture_text,
                verifier_sys, verbose,
            )
        except merkle.MerkleCycleError as e:
            wctx.ui.log(f"{e}", verbose)
            outcome = "cycle"
        with lock:
            if outcome == "accepted":
                counts["certified"] += 1
                return
            stuck.add(lid)
            if outcome == "rejected":
                counts["rejected"] += 1
                return
            if outcome == "cycle":
                counts["cycle"] += 1
                return
            counts["no_verdict"] += 1
            no_verdict.setdefault("lid", lid)
        sched.stop()

    try:
        run_workers(ctx, sched, work, parallel, verbose)
    finally:
        # After the walk, with the live block down (as in verify_entry).
        if no_verdict:
            ctx.ui.log(
                f"{no_verdict['lid']} got no verdict; the verification stops "
                f"here, with nothing written for it. Re-run once the server "
                f"answers.",
                verbose,
            )
        summary()
    if counts["no_verdict"]:
        return EXIT_NO_VERDICT
    return 1 if counts["rejected"] or counts["cycle"] else 0
