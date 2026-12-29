"""--tools: checking the code tools and limits, the sandbox relaunch, and
the run_code tool each role is offered.
"""

from __future__ import annotations

import argparse
import functools
import re
import signal
import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...core.context import Code
from ...core.dag import load_file
from ...ui.plain import PlainUI
from ...workspace import config
from ...workspace import layout as workspace
from ...workspace import settings as settings_mod
from . import codetools, execution
from . import limits as limits_mod
from . import sandbox
from .tool import run_code


def add_code_flags(parser: argparse.ArgumentParser) -> None:
    """--tools and the --code-* limits (limits.py), for the commands whose
    agents may run code."""
    parser.add_argument(
        "--tools", default=None, metavar="LIST",
        help=(
            "Let the prover and the reviser run code: a comma-separated "
            "list of tools from the conjecture's tools.lock (sage, python), "
            "or all. Each must be on PATH at the declared version. The "
            "whole run is then sandboxed (Linux, bubblewrap)."
        ),
    )
    for key in limits_mod.KEYS:
        name = key.split(".", 1)[1].replace("_", "-")
        parser.add_argument(
            f"--code-{name}", dest=f"code_{key.split('.', 1)[1]}",
            default=None, metavar="N",
            help=f"Override {key} for this run (default "
                 f"{limits_mod.DEFAULTS[key]}; see `proofs limits`).",
        )
    parser.add_argument(
        "--unsandboxed-code", action="store_true",
        help="Run code without the sandbox: only where bubblewrap is "
             "unavailable, and only for code you would run yourself.",
    )


def _prompt_sections(text: str) -> Tuple[str, Dict[str, str]]:
    """(the text before the first "## name" heading, {name: section}) —
    how agents/coding.md holds one shared contract and the parts for each
    role."""
    shared: List[str] = []
    sections: Dict[str, List[str]] = {}
    current: Optional[List[str]] = None
    for line in text.splitlines():
        m = re.match(r"##\s+(\w+)\s*$", line)
        if m:
            current = sections.setdefault(m.group(1).lower(), [])
        elif current is None:
            shared.append(line)
        else:
            current.append(line)
    return ("\n".join(shared).strip(),
            {k: "\n".join(v).strip() for k, v in sections.items()})


def code_limit_flags(args: argparse.Namespace) -> Dict[str, Any]:
    """The --code-* limit flags as limits.resolve() takes them."""
    return {key: getattr(args, f"code_{key.split('.', 1)[1]}", None)
            for key in limits_mod.KEYS}


def setup_code(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    root: Optional[Path],
    conjecture: Optional[str] = None,
    ui: Any = None,
) -> Code:
    """For a run given --tools: check the tools and the limits, relaunch
    the whole command inside the sandbox (sandbox.relaunch, which does not
    return) unless this is already the relaunched process, and set
    return the Code (runner, tools, answer_note). Every problem is a usage
    error, reported before anything runs. proofs run calls it, and so do
    proofs verify and proofs repair (cli/main.py), with conjecture naming the
    directory their DAG or refutation file belongs to."""
    if sandbox.inside():
        # The launcher ignored SIGINT so bwrap would survive a Ctrl-C (see
        # sandbox.py); an ignored signal stays ignored across exec, so put
        # back the default for the stretch before main() installs its own.
        signal.signal(signal.SIGINT, signal.default_int_handler)
    ui = ui or PlainUI()
    code = Code()
    if args.tools is None:
        return code
    # proofs run --parallel N (always set there; absent on verify / repair).
    parallel = getattr(args, "parallel", None)
    # proofs verify / repair --parallel-verifiers: how many of a lemma's
    # verifiers may run at the same time (at most the four steps), and
    # --parallel: how many lemmas (absent on proofs run).
    verifiers = min(max(1, getattr(args, "parallel_verifiers", 1)), 4)
    lemmas = max(1, getattr(args, "parallel_lemmas", 1))
    try:
        user = config.ensure_user_id()
        paths = workspace.resolve(conjecture or args.conjecture, root)
        lock = codetools.load_lock(paths.root)
        names = codetools.requested(args.tools, lock, paths.root)
        found = {n: codetools.find(n, lock, paths.root) for n in names}
        workspace_root = workspace.find_root(paths.root) or paths.root
        settings_file = getattr(args, "settings", None)
        lim = limits_mod.resolve(settings_file, code_limit_flags(args))
        code_rounds = settings_mod.resolve(
            settings_file, settings_mod.flag_values(args)).code_tool_rounds
    except (config.UserConfigError, workspace.ConjectureNotFound,
            codetools.ToolError, limits_mod.LimitsError,
            settings_mod.SettingsError) as e:
        parser.error(str(e))
    warnings = limits_mod.check(lim)
    # How many scripts this command may run at once: one per loop that may
    # run code. proofs run gives its first code.loops loops (at most
    # --parallel) the tool; verify and repair let up to code.loops of the
    # N x V verifiers (and re-provers) of their N lemmas at once run a
    # script at the same time, the rest waiting their turn (Runner's
    # semaphore).
    wanted = max(1, parallel) if parallel is not None else lemmas * verifiers
    code.loops = min(lim.loops, wanted)
    backend: Optional["sandbox.Backend"] = None
    if not args.unsandboxed_code:
        try:
            sandbox.check_mounts(found.values(), workspace_root)
            outer = sandbox.check().outer
        except sandbox.SandboxError as e:
            parser.error(str(e))
        if outer and not sandbox.inside():
            for w in warnings:
                ui.log(f"warning: {w}", err=True)
            try:
                sandbox.relaunch(
                    workspace_root,
                    [config.config_path().parent, *(f.prefix for f in found.values())],
                    limits_mod.total_memory(lim, code.loops),
                    limits_mod.total_tasks(lim, code.loops),
                    files=[settings_file] if settings_file is not None else [],
                    comments=getattr(args, 'comments_file', None),
                )
            except sandbox.SandboxError as e:
                parser.error(str(e))
        try:
            backend = sandbox.check()
        except sandbox.SandboxError as e:
            parser.error(f"inside the sandbox: {e}")
        if not backend.tmp_cap:
            ui.log(f"warning: {backend.exe} is older than bubblewrap 0.10 "
                   f"(no --size): a script's /tmp is not capped at "
                   f"code.memory", err=True)
        if not outer:
            for w in warnings:
                ui.log(f"warning: {w}", err=True)
            ui.log(f"note: {backend.name} confines each script; proofs itself "
                   f"runs unconfined here (a sandbox cannot be nested)",
                   err=True)
    else:
        for w in warnings:
            ui.log(f"warning: {w}", err=True)
        ui.log("warning: --unsandboxed-code: scripts the agents write run "
               "with your permissions, network and files", err=True)
    runner = execution.Runner(
        found, lim, lock.policy,
        paths.root / workspace.SCRATCH_DIRNAME / user, user, backend,
        slots=code.loops,
    )
    text = string.Template(load_file(str(paths.prompts["coding.md"]))).safe_substitute(
        languages=", ".join(runner.languages),
        timeout=lim.timeout,
        memory=limits_mod.format_size(lim.memory),
        threads=lim.threads,
        result_bytes=lock.policy["result_bytes"],
    )
    shared, sections = _prompt_sections(text)
    code.runner = runner
    for role in ("prover", "reviser", "verifier"):
        hint = shared + ("\n\n" + sections[role] if sections.get(role) else "")
        code.tools[role] = functools.partial(
            run_code, runner, hint,
            on_harness_error=lambda m: ui.log(f"run_code: {m}"),
            max_rounds=code_rounds,
        )
    code.answer_note = sections.get("answer", "")
    tools_desc = ", ".join(f"{f.spec.name} {f.version}" for f in found.values())
    if parallel is not None:
        tools_desc += (f"; {code.loops} of {max(1, parallel)} loop(s) may "
                       f"run code")
    elif wanted > 1:
        across = (f"{lemmas} lemma(s) x {verifiers} verifier(s)"
                  if lemmas > 1 else f"{verifiers} parallel verifiers")
        tools_desc += (f"; {code.loops} script(s) at once across {across}"
                       + (f" (code.loops = {lim.loops})"
                          if code.loops < wanted else ""))
    ui.log(
        f"code tools: {tools_desc} "
        f"({'sandboxed: ' + backend.name if backend else 'UNSANDBOXED'}; {lim.timeout} s, "
        f"{limits_mod.format_size(lim.memory)}, {lim.threads} thread(s) "
        f"per run; scripts under {runner.scratch_dir})",
        err=True,
    )
    return code
