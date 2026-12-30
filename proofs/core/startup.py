"""Multi-agent proof loop: planner -> lemma generator -> prover -> verifier
-> reviser -> DAG.

Design note on thinking vs. structured output
---------------------------------------------
llama.cpp's `json_schema` response_format is *ignored* while reasoning is on,
so the model is free to wrap its JSON in a markdown fence, and the
server's own JSON parser then 500s (ggml-org/llama.cpp#20345). The fix has
two halves:

  * `llm/openai_compat.py` neutralizes the conflict per call: thinking is turned
    off for exactly the calls that carry a schema (the extraction stage),
    and left on everywhere else.
  * `extract()` additionally degrades to prompt-only with a JSON repair
    pipeline in `clean_json_text()`, in case the model still wraps the
    output in a fence or emits stray prose.

The reasoning stage stays schema-free, because that is exactly where the
model needs to think.

The agent prompts (planner.md, lemma_generator.md,
prover.md, verifier_1.md, verifier_2.md, verifier_3.md and reviser.md)
instruct the model to emit strict JSON directly, so each response is first
parsed as-is; the extraction stage only runs as a fallback when the model
fails to comply. The prover never round-trips through a second model call at
all: its JSON is parsed locally and, failing that, the reasoning content is
taken verbatim, so the proof text can't be abridged or paraphrased.

Cancelling and resuming
-----------------------
Every proofs run is a run with an id of its own and a checkpoint, kept in
conjectures/NAME/checkpoints/<user_id>/<run_id>/ (local and gitignored;
see core/checkpoint.py). The checkpoint holds what the DAG files do not:
the position of the iteration budget, the latest plan, the planner's reject
list (`rejected_lemmas`: the statements of the last run.max_rejected_lemmas
lemmas that went through every prover round unproved), and each loop's
lemma in flight — its statement as the reviser last left it, the prover
round, the step it is at (prove, verify, citations, revise), the prover's
output for that round and the verdicts of the verifiers that have finished.
Ordinary changes are batched in memory for run.checkpoint_interval seconds;
plans, commits and citation transactions are written immediately. Ctrl-C
asks the main thread to flush the last step's state and exit 130; a second
Ctrl-C force-exits. --resume RUN_ID (plus --independent for an independent
run) continues from its checkpoint: the budget goes on where it stopped, the saved plan
stands in for the planner, and a loop cancelled mid-lemma picks up at the
step it was on — the verifiers that had not finished, or the reviser — so a
Ctrl-C costs the interrupted call and nothing before it. --fresh starts a
new run instead, and --resume RUN_ID continues a given one. When the
conjecture is settled (resolution.py) the run's checkpoint is deleted.

Planning is a strategy, not a lemma
-----------------------------------
proofs run is N workers (--parallel N, 1 by default) around one shared DAG
(loops/parallel.py). The planner reviews the active strategy after
run.replan_every results from it, on loss of an important lemma or at
the operator's request. The generator turns the plan's priorities into
candidate lemmas in a shared buffer; and in --mode auto each worker proves
the oldest candidate it may claim. Every candidate is given its permanent
id by the code when it is proposed (core.dag.new_lemma_id), so no two can
collide and none needs screening.

Proving is a loop, not a single pass
------------------------------------
A lemma enters the DAG only after all three verifier agents have accepted the
same proof. Verification is three atomic steps rather than one: verifier_1,
verifier_2 and verifier_3 are separate agents — separate prompt files and
separate roles — each a single call, so each step can grow its own focus:
the prompts are already specialized — verifier_1 checks logic and
computations, verifier_2 specializes in logic (definitions, cited results,
the conclusion), and verifier_3 in computations and completeness. Any single
reject ends the counting and sends the proof to the reviser with the
verifier's reasoning about the failure, along with the rejected proof itself
(the last proof), the lemmas already proved, and the axioms. The prover
may instead report the lemma not proved (status "Other"): its
investigation then skips the verifiers and goes to the reviser in place of
a rejected proof, with no verdict. The
reviser decides where the fault lies and writes feedback for the prover: a
fault in the argument keeps the statement, and the prover is shown its
previous attempt, the verdict and the feedback; a fault in the statement
comes back as a revised statement, which becomes the prover's new target,
with the same shown, the attempt marked as one at the earlier statement;
and a lemma not worth pursuing as stated is replaced by a new lemma the
reviser chooses (under the same id), which the prover then starts on with
a fresh budget and only the feedback — at most run.max_new_lemmas times
per loop. The reviser is not called after the last prover round: nothing
it decided there would be tried. A loop keeps one id from start to
finish, in proofs run and proofs repair alike. The loop allows
run.max_proof_attempts prover rounds per lemma per iteration
(--max-proof-attempts), then gives the lemma up and asks the planner again;
the statement it gave up on goes on the reject list the planner reads. A
reply the code cannot use (unreadable, empty, citing what it may not) is a
model error (loops/model_errors.py): the prover is shown its reply and what
was wrong with it, and corrects it within the round, at no cost to the
lemma's budget; after run.max_model_errors unusable replies in a row the
lemma is given up for the pass.

When a call runs into the context wall
--------------------------------------
The server is stateless, so a truncated exchange — prompt, thinking trace,
answer-so-far, summing to about ctx_budget — cannot be re-sent whole. reason()
therefore gets pi-style compaction rescues before reporting "ceiling":
the thinking trace (scratch, regenerable) is summarised into a structured
summary — Work established so far, Critical context, Next step, plus a
<lemmas-relied-on> block — in chunked passes if it is big; the task
prompt and the answer written so far are kept verbatim, the answer ending
exactly where it was cut; and the model is asked to resume from the cut with
the whole headroom of the now-smaller prompt. A continuation that hits the
wall itself is not a failure but the next pass: its trace folds into the
summary, its text extends the verbatim answer, and the model resumes from
the new cut. The rescue is bounded to llm.max_compaction_passes passes (two:
the first usually finishes an answer that merely ran long, the second
covers the genuinely long proofs). Still unfinished after that many — or a
pass that leaves nothing to build on, or no headroom left — degrades to the
"ceiling" with the partial work ({"summary", "thinking", "answer"}) for the
caller to hand on: the proof loop compacts it a final time via
_incomplete_report() and sends the summary plus the partial answer to the
reviser (the overflow case of reviser.md), which decides as for any
failure: keeping or revising the statement sends the prover back with the
partial work. An overflow that captured no work at all is a model error,
for the prover to correct.

Room for the reply
------------------
The window is shared by the prompt and the reply, and the server is told
only the max_tokens reason() asks for, so the room for thinking and
answering is kept here. Every agent prompt that shows the lemma window is
fitted before it is sent (_fit_prompt): one that would leave less than the
reply's reserve (a quarter of the role's effective window) plus room for
lookups (up to LOOKUP_ROOM) is rebuilt with a smaller lemma window — the
lemmas moved out of it are one search away. Lookups close when another
useful result is unlikely to fit. The closed prompt is counted where
possible, and the latest unsent results can be trimmed without running
tools again. A long reasoning turn may itself spend the reserve: for a
large shortfall reason() tries a fold, keeping a usable conversation if
compaction doesn't help. The reserve is a target, not a generation limit.
A prompt leaving less than COMPACT_MIN_ROOM is never sent: fold the tool
history, return partial work or report an initial prompt as "too_large".

In --mode manual the picker is a person, and picking is two decisions rather
than one: which lemma, and who proves it. A number and Enter means you prove
that candidate yourself: you paste or type your proof and its citations, and
the three verifiers check it exactly as they check the prover's — accepted, it
enters the DAG with you as its last prover; rejected, the objection is shown
and the menu comes back. Nothing enters the DAG on anyone's say-so. A trailing
'p' — "3p" — sends it down the ordinary pipeline instead, the prover writing
the proof. You can also write your own lemma ('w' to prove it yourself, 'wp'
to have it proved), or send the planner back to think again.

You can cross between them mid-run, in either direction, without restarting.
'h' toggles: press it during a planner, prover, verifier or reviser call and
the mode flips at the next planning step, which is the earliest a change of
mode can mean anything. 'a' at the menu does the same thing for the case where the
menu is already up and the listener is therefore paused. 'm' opens the menu
once without changing mode, including during model calls. See ui/input.py
for why one of these is a keystroke and the other is a line of input.

Usage
-----
    proofs run conjectures/algebra_example --host http://localhost:8081 --model qwen3.8-27b
    proofs run conjectures/algebra_example --host http://localhost:8081 --model qwen3.8-27b --mode manual
    proofs verify algebra_example --lemma alice/3f9a2c1b4d5e6f70/42 --full
    proofs repair algebra_example --lemma alice/3f9a2c1b4d5e6f70/42
    proofs status algebra_example --lemma alice/3f9a2c1b4d5e6f70/42
    proofs export algebra_example --format latex -o ~/tex
    proofs export algebra_example --lemma alice/3f9a2c1b4d5e6f70/42 --format html -o ~/graphs

proofs run calls main() with DIR as --conjecture; verify, repair, prune,
status and export call the *_entry functions below.

The axioms (proofs/axioms) are the conjecture's short, hand-written list of
results its proofs may cite without proving: conjectures/<name>/axioms.toml,
which the maintainer writes and pins with proofs axioms lock (or update),
committing it with axioms.lock. Every command checks the two agree before it
reads the DAG. The run shows every axiom in full to the planner, the lemma
generator, the prover and the reviser on every call (the list is capped, so
it always fits), and the verifiers the statements of the ones a proof cites.

Only --comments FILE supplies standing suggestions. Each planning round
rereads that file. The menu's 'm' requests one review with a message.
Neither form of guidance is evidence, and only the planner sees it.

Sharing a conjecture
--------------------
Several users work on one conjecture by committing, pushing and pulling its
directory through git; nothing here runs git itself. Every run appends to
streams of its own, conjectures/<name>/dags/<user_id>/<run_id>/ (user_id
from the config file, never emitted by a model; see core/streams.py), and
every command reads every run's streams to see the complete DAG. A lemma's
id, <user_id>/<run_id>/<hex>, is drawn when the candidate is proposed and
is unique everywhere; no hashes are stored in the streams.

Trust is recorded beside the DAG, never in it. Each acceptance of a lemma
is a certificate in the accepting run's stream under
conjectures/<name>/certificates/ (certificates.py); each rejection
by proofs verify or proofs repair is a file in conjectures/<name>/
refutations/ (refutations.py). Both carry the lemma's Merkle hash
(merkle.py), so either one lapses on its own when the lemma, or anything it
cites, changes. A lemma without a valid certificate, with a refutation
that still matches it, or citing such a lemma is suspended (suspension.py):
hidden from the planner and the prover until proofs verify or
proofs repair re-accepts it. The conjecture is settled by an unsuspended
lemma stating it, or its negation, verbatim (resolution.py).

"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path
from typing import List, Optional

from .. import llm
from ..axioms import AxiomsError
from ..cli.flags import (
    add_backend_flags, add_lemma_window_flags, add_settings_file_flag,
    add_settings_flags,
    add_tool_flags, command_line, model_flags,
)
from ..loops.mode import DEFAULT_MODE, HOTKEY_KEYS
from ..loops.models import attach as attach_models
from ..loops.models import build as build_models
from ..loops.parallel import run_parallel
from ..loops.reasoning import _fail_context_length, _fail_terminal
from ..planning.records import valid_id
from ..tools.run_code import sandbox
from ..tools.run_code.setup import add_code_flags, setup_code
from ..ui import live
from ..ui.input import HotKey
from ..workspace import config
from ..workspace import layout as workspace
from ..workspace import settings as settings_mod
from . import streams
from .checkpoint import CitationCheckpointError, RunError, start_run
from .context import Context, Paths
from .dag import _warn_suspended
from .interrupts import _on_sigint


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{n} is not a positive count")
    return n


def _hotkeys(toggle: str | None, menu: str | None) -> tuple[str, str, str]:
    """Explicit shortcuts outrank defaults. An empty toggle disables both."""
    if menu and (len(menu) != 1 or menu.isspace()):
        raise ValueError('--menu-hotkey must be a single key or empty')
    if toggle == '':
        return '', '', ''
    keys = HOTKEY_KEYS if toggle is None else toggle
    key = 'm' if menu is None else menu
    if not key or key.lower() not in keys.lower():
        return keys, key, ''
    if menu is None:
        return keys, '', f"--hotkey uses '{key}'; disabling the default menu shortcut."
    if toggle is None:
        return '', key, f"--menu-hotkey uses '{key}'; disabling the default mode shortcut."
    raise ValueError('--menu-hotkey and --hotkey must be different')


def main(
    argv: Optional[List[str]] = None,
    prog: Optional[str] = None,
    root: Optional[Path] = None,
) -> None:
    """Run the main proof loop.

    argv is the argument list (defaults to sys.argv[1:]); prog is the name
    usage lines show; root is the workspace root a bare --conjecture NAME
    is looked up under (workspace.resolve), None outside a workspace. The
    proofs command calls this as main(argv=["--conjecture", DIR, ...],
    prog="proofs run", root=...).
    """
    ctx = Context()

    parser = argparse.ArgumentParser(
        prog=prog, description="Run the multi-agent theorem prover."
    )
    # Adds --verbose / --no-verbose flags (defaults to True)
    parser.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable console logging (default: --verbose)",
    )
    add_backend_flags(parser)
    parser.add_argument(
        "--conjecture", required=True,
        help=f"A conjecture directory containing "
             f"{workspace.CONJECTURE_FILENAME}: a name under the workspace "
             f"root's {workspace.CONJECTURES_ROOT}/, or a path to it "
             "(required)",
    )
    parser.add_argument(
        '--comments', dest='comments_file', type=Path, metavar='FILE',
        help='UTF-8 file of suggestions for the planner only. Reread at every '
             'planning step during this invocation; no default file.',
    )
    add_settings_file_flag(parser)
    add_settings_flags(parser)
    which = parser.add_mutually_exclusive_group()
    which.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "Start a new run, with an empty checkpoint, instead of "
            "continuing the most recent one. The DAG files are kept."
        ),
    )
    which.add_argument(
        "--resume", default=None, metavar="RUN_ID",
        help=(
            "Continue the given run (by default the most recent one is "
            "continued, or a new one started if it is running elsewhere)."
        ),
    )
    which.add_argument('--plan', metavar='HASH',
                       help='Start a new run using an existing plan (full SHA-256 hash).')
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument('--independent', action='store_true',
                            help='Start a new run or explicitly resume one with access only '
                                 'to its own plans. Proved lemmas are still shared.')
    visibility.add_argument('--make-dependent', action='store_true',
                            help='With --resume, permanently enable access to shared plans.')
    parser.add_argument(
        "--parallel",
        type=_positive,
        default=1,
        metavar="N",
        help=(
            "Run N workers around one shared DAG, each planning, generating "
            "candidate lemmas or proving as the run needs, so the run makes "
            "at most N model calls at once (N x V with --parallel-verifiers "
            "V; default: 1). The manual mode, when set, takes the place of "
            "one of the workers (loop-0)."
        ),
    )
    parser.add_argument(
        "--parallel-verifiers",
        type=_positive,
        default=1,
        metavar="V",
        help=(
            "Run up to V of a proof's verifier checks at once (there are 3, "
            "or 4 for a proof that rests on a computation). The first "
            "rejection ends the check without waiting for the rest; an "
            "acceptance needs them all. With --parallel N, up to N x V "
            "model calls may be in flight. Default: 1, one after another."
        ),
    )
    parser.add_argument(
        "--mode", choices=("auto", "manual"), default=DEFAULT_MODE,
        help="auto: each worker takes the oldest candidate lemma in the "
             "buffer and runs unattended (default). manual: loop-0 puts the "
             "buffer to you before each lemma it starts. Switchable mid-run "
             "either way.",
    )
    parser.add_argument(
        "--hotkey",
        help=f"Key that toggles between manual and automatic mid-run "
             f"(default: {HOTKEY_KEYS!r}). Pass '' to disable both shortcuts.",
    )
    parser.add_argument(
        '--menu-hotkey', metavar='KEY',
        help="Open the manual menu once without changing mode (default: 'm'; '' disables it). "
             "An explicit shortcut overrides a conflicting default.",
    )
    parser.add_argument(
        "--ui", choices=("auto", "live", "plain"), default="auto",
        help=(
            "How the run reports: live keeps a status board of every agent, "
            "under the last few log lines, on the terminal's alternate "
            "screen; plain "
            "prints the log lines only. auto (default): live on a terminal, "
            "plain otherwise."
        ),
    )
    add_lemma_window_flags(parser, planning=True)
    add_tool_flags(parser)
    add_code_flags(parser)
    args = parser.parse_args(argv)
    try:
        args.hotkey, args.menu_hotkey, hotkey_warning = _hotkeys(args.hotkey, args.menu_hotkey)
    except ValueError as exc:
        parser.error(str(exc))
    if args.comments_file is not None:
        args.comments_file = args.comments_file.absolute()
        try:
            sandbox.read_comments(args.comments_file)
        except (OSError, UnicodeError) as exc:
            parser.error(f'--comments {args.comments_file}: {exc}')
    if args.plan is not None and not valid_id(args.plan):
        parser.error('--plan requires a complete 64-character lowercase SHA-256 hash')
    if args.plan and args.independent:
        parser.error('--plan cannot be combined with --independent')
    if args.make_dependent and not args.resume:
        parser.error('--make-dependent requires --resume RUN_ID')
    ctx.run.initial_plan = args.plan
    ctx.ui, ui_note = live.choose(args.ui, args.verbose)
    if ui_note:
        ctx.ui.log(f"note: {ui_note}", err=True)
    # The settings first: flags over the --settings file over the
    # defaults (the conjecture checked before them) — and the model routing, which is checked (offline) before
    # anything slow: a typo in a route is reported before the sandbox
    # relaunch and the probes.
    try:
        workspace.conjecture_dir(args.conjecture, root)
        ctx.settings = settings_mod.resolve(
            args.settings, settings_mod.flag_values(args))
        models = build_models(ctx.settings, model_flags(args))
    except (workspace.ConjectureNotFound, settings_mod.SettingsError,
            llm.RoutingError) as e:
        parser.error(str(e))
    # Before the backend probe: with --tools this re-execs the command
    # inside the sandbox, and the probe is the relaunched process's to make.
    ctx.code = setup_code(args, parser, root, ui=ctx.ui)
    ctx.settings.lemmas_all = args.lemmas_all
    ctx.settings.my_lemmas = args.my_lemmas
    ctx.settings.strategy, ctx.settings.strategy_dial = args.strategy
    ctx.settings.window_size = args.window_size
    ctx.settings.tool_mode = args.tool_mode
    ctx.settings.parallel_verifiers = args.parallel_verifiers

    ctx.run.mode = args.mode

    # The models next: each probe tells the real context ceiling, which an
    # explicit window is clamped to (llm.connect), and a dead server is
    # reported before the run's files are touched.
    try:
        attach_models(ctx, models, args.verbose)
    except (llm.ProbeError, llm.RoutingError) as e:
        parser.error(str(e))

    # The run's user, before the paths: the run's streams are named after it,
    # and every lemma the run commits is stored under it. The model never
    # emits a user_id; this is the one that goes in (see config.py).
    try:
        ctx.user = config.ensure_user_id()
        paths = workspace.resolve(args.conjecture, root)
    except config.UserConfigError as e:
        parser.error(str(e))
        return  # unreachable; parser.error exits, but keeps type checkers calm
    except workspace.ConjectureNotFound as e:
        parser.error(str(e))
        return  # unreachable; parser.error exits, but keeps type checkers calm

    ctx.paths = Paths.from_run_paths(paths)
    ctx.paths.comments_file = args.comments_file
    ctx.ui.log(workspace.describe(paths), args.verbose)
    if args.comments_file is not None:
        ctx.ui.log(f'  comments={args.comments_file} (reread at each planning step)', args.verbose)
    try:
        fresh = args.fresh or bool(args.plan) or (args.independent and not args.resume)
        run = start_run(ctx, paths.root, fresh=fresh, resume=args.resume,
                        independent=args.independent, make_dependent=args.make_dependent)
    except (RunError, CitationCheckpointError) as e:
        parser.error(str(e))
    ctx.ui.log(
        f"run {run.id}" + (" (continuing it)" if run.resumed else " (new)"),
        args.verbose,
    )
    ctx.ui.header(conjecture=paths.root.name, model=ctx.models.summary(),
                  run=run.id)
    ctx.ui.command("proofs run", command_line("run", args, paths.root.name))
    # Build the first snapshot; subsequent refreshes report new warnings.
    try:
        dag = ctx.dag
    except (streams.StreamError, AxiomsError) as e:
        parser.error(str(e))
    for warning in dag.warnings:
        ctx.ui.log(f"warning: {warning}", err=True)
    # Build the initial suspension cache. A citation recheck can later
    # refute a stored lemma and invalidate this cache for the new snapshot.
    _warn_suspended(ctx, args.verbose)

    # The listener puts the terminal in cbreak mode, so it has to be stopped on
    # every exit path — including a traceback — or the shell you return to has
    # no echo. Hence try/finally rather than a stop() at the end of the run.
    if hotkey_warning:
        ctx.ui.log(f'warning: {hotkey_warning}', err=True)
    ctx.run.hotkey = HotKey(
        args.hotkey,
        enabled=bool(args.hotkey or args.menu_hotkey),
        menu_key=args.menu_hotkey,
        on_press=lambda: ctx.ui.log(
            f"\nMode change queued: "
            f"{'automatic' if ctx.run.mode == 'manual' else 'manual'} "
            f"from the next planning step."
        ),
        # The live block's scroll keys, read by the same listener.
        on_scroll=getattr(ctx.ui, "scroll", None),
    ).start()
    ctx.ui.listen(ctx.run.hotkey)
    if ctx.run.hotkey.hint() or ctx.run.mode == 'manual':
        ctx.ui.log(f'mode={ctx.run.mode} {ctx.run.hotkey.hint()}'.rstrip(), args.verbose)

    # Ctrl-C writes the checkpoint from the shared state (ctx.run.parallel)
    # and exits 130; a second Ctrl-C force-quits. The handler only counts
    # it while the workers run (the main thread shuts down); installed
    # now, once the paths exist, so the shutdown can always write.
    signal.signal(
        signal.SIGINT, lambda signum, frame: _on_sigint(ctx, signum, frame)
    )

    ctx.ui.start()
    try:
        run_parallel(ctx, args.parallel, verbose=args.verbose)
        if ctx.run.failed:
            sys.exit(1)
    except (RunError, streams.StreamError) as e:
        ctx.ui.log(str(e), err=True)
        sys.exit(1)
    except llm.ContextLengthError as e:
        _fail_context_length(ctx, e)
        sys.exit(1)
    except llm.TerminalError as e:
        _fail_terminal(ctx, e)
        sys.exit(1)
    except KeyboardInterrupt:
        # A Ctrl-C with no worker running (before they start, or after
        # they end): what is on disk is the last checkpoint and every
        # record that landed.
        ctx.ui.log("\nInterrupted with no loop running; nothing new to "
                   "checkpoint.", err=True)
        sys.exit(130)
    finally:
        ctx.ui.close()
        ctx.run.hotkey.stop()
