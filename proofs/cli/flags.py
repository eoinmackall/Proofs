"""Flags shared by more than one command: the model and transport flags
of every command that calls a model, and the flags of the commands whose
agents are shown the proved lemmas."""

from __future__ import annotations

import argparse
import os

from pathlib import Path
from typing import Iterable

from ..llm import routing
from ..workspace import settings as settings_mod
from ..workspace.settings import (
    DEFAULT_CTX_BUDGET, DEFAULT_TOOL_MODE, DEFAULT_WINDOW_SIZE,
)

# What each settings flag sets (workspace/settings.py), before its default.
_SETTINGS_HELP = {
    "run.max_iterations":
        "Loop iterations before the run stops, per loop; "
        "-1 runs until the conjecture is settled or you interrupt it. Counted "
        "from the run's checkpoint, so a resumed run goes on toward the same "
        "total",
    "run.max_proof_attempts":
        "How many prover rounds the proof loop may spend on one lemma per "
        "iteration",
    "run.max_model_errors":
        "How many unusable prover replies in a row (unreadable, empty, bad "
        "citations) one round may have before the lemma is given up for the "
        "pass; each is sent back to the prover to correct, and none counts "
        "as a round",
    "run.max_new_lemmas":
        "How many times the reviser may replace a loop's lemma with a new "
        "one, each replacement restarting the prover rounds; 0 never",
    "run.split_after_overflows":
        "Overflows on one lemma (the prover, or a verifier, running out of "
        "context) after which the reviser may no longer keep a round that "
        "overflows: it must revise the statement or replace it with a new "
        "lemma",
    "run.max_rejected_lemmas":
        "How many of the most recently rejected lemmas (lemmas that went "
        "through every prover round unproved) the planner is shown",
    "run.max_loop_restarts":
        "Restarts in a row of a crashed loop before it is "
        "given up for the run",
    "run.replan_every":
        "New results from the active plan before review; -1 disables periodic reviews "
        "(active obstructions, important lemma loss and operator requests still trigger reviews)",
    "run.checkpoint_interval":
        "Seconds to batch ordinary checkpoint changes across all workers; "
        "0 writes each change immediately. Plans, commits, citation checks "
        "and shutdown always flush immediately",
    "run.citation_recheck_base":
        "Recheck each direct lemma citation with probability N^(-d), where d "
        "is its current number of acceptances; 1 always, -1 disables",
    "tools.max_rounds":
        "Tool rounds (lemma, proof, plan and library tools) one agent call may "
        "spend before it must answer",
    "tools.code_rounds":
        "Tool rounds one agent call offered run_code may spend",
    "tools.max_lookup":
        "Lemmas one lookup_lemmas call may return",
    "tools.max_search":
        "Lemmas one search_lemmas call may return",
    "tools.max_search_proofs":
        "Proofs one search_proofs call may return",
    "tools.max_library":
        "Passages one search_library call may return",
    "llm.max_retries":
        "Attempts at one model call",
    "llm.max_compaction_passes":
        "Compaction-and-resume passes one truncated call may get before it "
        "stops with its partial work",
    "llm.read_timeout":
        "Seconds a model call's reply may stay silent before the call "
        "counts as failed and is retried",
    "llm.connect_timeout":
        "Seconds a model server may take to accept a connection",
}


def _window_size(text: str) -> int:
    """A lemma-window size: a count, or -1 for no limit."""
    n = int(text)
    if n < -1:
        raise argparse.ArgumentTypeError(f"{n} is neither a count nor -1")
    return n


def _temperature(text: str) -> float:
    """--temperature's value: a number of at least 0."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"{value} is below 0")
    return value


def _settings_file(text: str) -> Path:
    """--settings's value: a file, from the current directory or absolute,
    kept absolute so it names the same file wherever it is read."""
    path = Path(os.path.abspath(os.path.expanduser(text)))
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"{text}: no such file")
    return path


def add_settings_file_flag(parser: argparse.ArgumentParser) -> None:
    """--settings FILE: the settings file for this command (code limits,
    run settings, model routes), between the built-in defaults and the
    command's flags. Read back as args.settings, None when not passed."""
    parser.add_argument(
        "--settings", type=_settings_file, default=None, metavar="FILE",
        help="A JSON settings file, relative to the current directory or "
             "absolute, holding only the keys it overrides: code limits "
             "(code.*), run settings (run.*, tools.*, llm.*) and model "
             "routes (llm.models, llm.routes). It overrides the built-in "
             "defaults, and flags override it. Without it, the defaults "
             "and flags alone apply.",
    )


def add_backend_flags(parser: argparse.ArgumentParser) -> None:
    """--host, --api-key, --model, --backend, --ctx-budget, --temperature,
    --effort and --route: which models the command talks to, over which
    dialect, with how large a budget per call.
    Taken by proofs run, parse, verify and repair; model_flags reads them
    back. The first five describe one model, the default route; the
    --settings file can route roles to others (llm/routing.py), and one
    that routes a default makes them optional."""
    parser.add_argument(
        "--host", default=None,
        help="The API's base URL as its docs give it, version path "
             "included; nothing is appended but the route "
             "(chat/completions): http://localhost:8080/v1 for a "
             "llama-server or vLLM, https://api.openai.com/v1, "
             "https://openrouter.ai/api/v1, "
             "https://generativelanguage.googleapis.com/v1beta/openai for "
             "Gemini. With --backend anthropic it defaults to "
             "https://api.anthropic.com. Needed with --model, unless "
             "the --settings file routes a default model "
             "(llm.routes.default).",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="API key sent as 'Authorization: Bearer <key>'. Needed for a "
             "hosted API; with none given, no key is sent. Leave unset for a "
             "plain local llama-server (or one launched without --api-key). "
             "A model in llm.models names an environment variable instead "
             "(api_key_env).",
    )
    parser.add_argument(
        "--model", default=None,
        help="Model name: the --alias llama-server was launched with, or the "
             "provider's model id (e.g. gpt-4o). With --host, it serves "
             "every role the --settings file does not route elsewhere.",
    )
    parser.add_argument(
        "--backend", choices=routing.BACKENDS, default=None,
        help=(
            "Which dialect of the OpenAI-compatible endpoint to speak. "
            "auto (default): probe /props — an answer means llama.cpp (full "
            "option set, template thinking controls), no answer "
            "means a generic endpoint (standard OpenAI fields). llamacpp / "
            "openai force one side of that decision, for when the probe "
            "can't see the real server (a proxy in front of llama-server, a "
            "provider that happens to serve /props). anthropic: the "
            "Anthropic Messages API instead (--host defaults to "
            "https://api.anthropic.com)."
        ),
    )
    parser.add_argument(
        "--ctx-budget", type=int, default=None, metavar="TOKENS",
        help=(
            "The most one call may take, prompt plus generation, in tokens: "
            "each loop's share of the server, and how long a model may "
            f"think before its trace is compacted. Default "
            f"{DEFAULT_CTX_BUDGET}. Never sent to the server: each call's "
            "max_tokens is sized from it, the prompt counted by the server "
            "where it can (/tokenize). The server's own window (llama.cpp's "
            "-c per slot, vLLM's --max-model-len) is read at startup and "
            "caps it; it is never the default. A model in llm.models takes "
            "a ctx_budget field instead."
        ),
    )
    parser.add_argument(
        "--temperature", type=_temperature, default=None, metavar="T",
        help=(
            "Sampling temperature sent with every call to the --model "
            "model. By default none is sent and the server's own applies, "
            "which is almost always what you want; a model in llm.models "
            "takes a temperature field instead."
        ),
    )
    parser.add_argument(
        "--effort", default=None, metavar="LEVEL",
        help=(
            "Effort for reasoning calls to --model, not extraction or "
            "compaction: low, medium, high, xhigh or max with --backend "
            "anthropic (checked against what the model takes at startup); "
            "none, minimal, low, medium, high, xhigh or max where supported "
            "otherwise. If omitted, the server's own reasoning default "
            "applies; a model in llm.models takes an effort field instead."
        ),
    )
    parser.add_argument(
        "--with-fallback", action="store_true",
        help=(
            "When a call's model cannot serve it — its quota or credit used "
            "up, or no answer through the retries — send the call to the "
            "fallback model: llm.routes.fallback (or --route "
            "fallback=NAME), else the default route's. Per call: the next "
            "call tries its own model first. A verification check restarts "
            "on the fallback, so its certificate names one model. Without "
            "it, a spent quota stops the command."
        ),
    )
    parser.add_argument(
        "--route", action="append", default=[], metavar="ROLE=NAME",
        help=(
            "Route ROLE (planner, prover, verifier_1, ..., a glob over them "
            "such as verifier_*, the extract or compact stage, or the "
            "fallback of --with-fallback) to the "
            "model NAME in llm.models, for this command; repeatable. Every "
            "verifier must route to one model: routing any of them (e.g. "
            "verifier_*) routes the rest, coding_verifier included."
        ),
    )


def model_flags(args: argparse.Namespace) -> routing.Flags:
    """The backend flags of parsed args (add_backend_flags), as the
    routing table takes them."""
    return routing.Flags(
        host=args.host, model=args.model, api_key=args.api_key,
        backend=args.backend, ctx_budget=args.ctx_budget,
        temperature=args.temperature, effort=args.effort,
        routes=tuple(args.route or ()), with_fallback=args.with_fallback,
    )


def add_tool_flags(parser: argparse.ArgumentParser) -> None:
    """--tool-mode: taken by proofs run and proofs repair, beside the
    lemma window's flags."""
    parser.add_argument(
        "--tool-mode", choices=("auto", "json"), default=DEFAULT_TOOL_MODE,
        help=(
            "How agents call tools such as search_lemmas. auto (default): "
            "the server's native tool calling, falling back to a JSON "
            "protocol if the server refuses it (llama-server needs --jinja "
            "for native calls). json: the JSON protocol from the start."
        ),
    )


def _strategy(text: str):
    """--strategy's value (settings_mod.parse_strategy)."""
    try:
        return settings_mod.parse_strategy(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def add_lemma_window_flags(parser: argparse.ArgumentParser, *, planning: bool = False) -> None:
    """--strategy and the lemma window's sizes: taken by proofs run and by
    proofs repair, the two commands whose agents are shown the proved
    lemmas (loops/strategies.py)."""
    parser.add_argument(
        "--strategy", type=_strategy,
        default=settings_mod.DEFAULT_STRATEGY if planning else settings_mod.REPAIR_STRATEGY,
        metavar="NAME[,DIAL]",
        help=(
            "Which proved lemmas the agents are shown in full; the rest are "
            "found with the search_lemmas tool. "
            + ("none (default): no supplements to progress and important lemmas. recent: the "
               if planning else "none: no supplementary lemmas. recent (default): the ") +
            "--lemmas-all newest lemmas and your --my-lemmas newest, half "
            "of --window-size each by default. "
            "random,BETA: a sample weighted toward deep lemmas, BETA from 0 "
            "(uniform) to 1 (the deepest). depth,JITTER: lemmas nothing "
            "cites yet with the longest citation chains beneath them, "
            "JITTER from 0 (the deepest only) to 1 (any of them, uniformly). "
            "breadth: lemmas nothing cites yet whose ancestries overlap "
            "least. relevance: the lemmas a search finds for the agent's "
            "task (the lemma being proved; the conjecture, or the latest "
            "plan, for the planner). popular: the most cited lemmas. "
            "The planner and generator choose their supplementary windows anew on each call."
        ),
    )
    parser.add_argument(
        "--window-size", type=_window_size, default=DEFAULT_WINDOW_SIZE,
        metavar="N",
        help=(
            "Size of the supplementary lemma window (default: "
            f"{DEFAULT_WINDOW_SIZE}; -1 for all); recent shows at most half "
            "of it, rounded down, from each of --lemmas-all and --my-lemmas."
        ),
    )
    parser.add_argument(
        "--lemmas-all", type=_window_size, default=None, metavar="N",
        help=(
            "--strategy recent: show the N most recently proved lemmas, "
            "anyone's (default: half of --window-size, rounded down; -1 "
            "for all)."
        ),
    )
    parser.add_argument(
        "--my-lemmas", type=_window_size, default=None, metavar="N",
        help=(
            "--strategy recent: also show the N most recently proved of "
            "your own lemmas (default: half of --window-size, rounded "
            "down; -1 for all). "
            "Overlap with --lemmas-all is shown once."
        ),
    )


def add_settings_flags(parser: argparse.ArgumentParser,
                       keys: Iterable[str] = settings_mod.KEYS) -> None:
    """A flag for each of keys (settings_mod.FLAGS), overriding the
    --settings file for this command; settings_mod.flag_values reads
    them back. The flags in settings_mod.BOUNDED do not take -1."""
    for key in keys:
        parser.add_argument(
            settings_mod.FLAGS[key], dest=settings_mod.flag_dest(key),
            type=int, default=None, metavar="N",
            help=f"{_SETTINGS_HELP[key]}"
                 + ("" if key in settings_mod.BOUNDED or key in ("run.max_iterations", "run.citation_recheck_base", "run.replan_every")
                    else "; -1 for no limit")
                 + f" (default: {key} in the --settings file, "
                 f"{settings_mod.DEFAULTS[key]} built in)",
        )


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def command_line(command: str, args: argparse.Namespace, conjecture: str) -> list:
    """What a command was asked to do, from its flags, as the live block's
    first line shows it after "proofs COMMAND" (ui.command): the
    conjecture, the lemmas, how much runs at once, and the choices that
    change how it goes. Flags a command does not take are left out."""
    parts = [f"conjecture {conjecture}"]
    get = lambda name, default=None: getattr(args, name, default)  # noqa: E731
    if command == "verify":
        if get("uncertified"):
            parts.append("every uncertified lemma")
        else:
            parts.append(f"lemma {get('lemma', '').strip()}"
                         + (" and everything it cites" if get("full") else ""))
            if get("repair"):
                parts.append("repairing rejected proofs")
    elif command == "repair":
        if get("all"):
            parts.append("every refuted lemma"
                         + (" and every dangling one" if get("dangling") else ""))
        else:
            parts.append(f"lemma {get('lemma', '').strip()}")
    if command == "run":
        parts.append(_count(get("parallel", 1), "loop", "loops") + " in parallel")
    elif get("parallel_lemmas", 1) > 1:
        parts.append(_count(get("parallel_lemmas"), "lemma", "lemmas")
                     + " at a time")
    strategy = get("strategy")
    if strategy:
        name, dial = strategy
        parts.append(f"strategy {name}" + (f",{dial:g}" if dial else ""))
    verifiers = get("parallel_verifiers", 1)
    parts.append(_count(verifiers, "parallel verifier", "parallel verifiers")
                 if verifiers > 1 else "verifiers one at a time")
    if command == "run":
        parts.append(f"mode {get('mode')}")
        if get('independent'):
            parts.append('independent')
        if get('plan'):
            parts.append(f"plan {get('plan')}")
        elif get("fresh"):
            parts.append("fresh run")
        elif get("resume"):
            parts.append(f"resuming {get('resume')}")
    if get("tools"):
        parts.append(f"tools {get('tools')}"
                     + (" (unsandboxed)" if get("unsandboxed_code") else ""))
    if get("run_code"):
        parts.append("re-running recorded code")
    if get("comments_file"):
        parts.append(f"comments {get('comments_file')}")
    if get("comments"):
        parts.append("with comments")
    return parts
