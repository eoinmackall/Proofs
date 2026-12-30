"""The run's tunables: the run.*, tools.* and llm.* keys of a settings
file.

A setting is resolved key by key, the first of these that sets it winning:

    flags               this command only (FLAGS names each key's;
                        cli/flags.py adds them)
    --settings FILE     the settings file the command is given
    DEFAULTS            built in

Nothing is read unasked: a command without --settings runs on the
built-in defaults and its flags. FILE is a path from the current
directory, or an absolute one, to a JSON object holding only the keys it
overrides, so several can be kept (per machine, per experiment) and
swapped by naming another; proofs settings --template prints one holding
every key, to start from (template()). The same file holds the code limits
(tools/run_code/limits.py reads its code.* keys) and the model routes
(below). The keys:

    run.max_iterations        loop iterations before the run stops; -1 runs
                              until the conjecture is settled or the run is
                              interrupted. Per loop.
    run.max_proof_attempts    prover rounds one iteration may spend on a
                              lemma before it is given up and re-planned
    run.max_model_errors      unusable prover replies in a row (unreadable,
                              empty, bad citations) one round may have
                              before the lemma is given up for the pass;
                              each is sent back to the prover to correct,
                              not counted as a round
    run.max_new_lemmas        times the reviser may replace a loop's lemma
                              with a new one (each replacement restarts the
                              prover rounds); 0 never
    run.split_after_overflows overflows on one lemma (the prover, or a
                              verifier, running out of context) after
                              which a round that overflows may no longer be
                              kept by the reviser: it must revise the
                              statement or replace it with a new lemma.
                              Counted since the lemma was last replaced
    run.max_rejected_lemmas   how many of the most recently rejected lemmas
                              the planner is shown
    run.max_loop_restarts     restarts in a row of a crashed
                              thread before it is given up for the run
    run.replan_every          new results from the active plan before
                              review; -1 disables periodic reviews
    run.checkpoint_interval   seconds from the first pending change to a
                              shared checkpoint; 0 writes every change
    run.citation_recheck_base probability base for direct citation rechecks
                              in proofs run; 1 always, -1 disabled
    tools.max_rounds          tool rounds one agent call may spend before it
                              must answer (lemma, proof, plan and library
                              tools)
    tools.code_rounds         the same, for a call offered run_code: a
                              computation is written, run, read and
                              corrected, so it needs more
    tools.max_lookup          lemmas one lookup_lemmas call may return
    tools.max_search          lemmas one search_lemmas call may return
    tools.max_search_proofs   proofs one search_proofs call may return
    tools.max_library         passages one search_library call may return
    llm.max_retries           attempts at one model call
    llm.max_compaction_passes compaction-and-resume passes one truncated call
                              may get before its partial work is handed on
    llm.read_timeout          seconds a model call's reply stream may stay
                              silent before the call counts as failed (a
                              thinking model on an API that streams nothing
                              while it thinks is silent until it answers)
    llm.connect_timeout       seconds a server may take to accept a
                              connection

Except for BOUNDED, integer keys take -1 for no limit (for
run.citation_recheck_base, to disable citation checks). within, below,
counts and of_limit read a limit that may be -1.

Two more keys are objects rather than integers, and route the agents'
calls to models (llm/routing.py has their format and how their layers
combine):

    llm.models                the models a run may use, by name
    llm.routes                which model each role is served by
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ..llm.base import DEFAULT_CTX_BUDGET  # noqa: F401  (re-exported for the flags)
from ..tools.run_code import limits

DEFAULTS: Dict[str, int] = {
    "run.max_iterations": -1,
    "run.max_proof_attempts": 3,
    "run.max_model_errors": 3,
    "run.max_new_lemmas": 3,
    "run.split_after_overflows": 1,
    "run.max_rejected_lemmas": 4,
    "run.max_loop_restarts": 3,
    "run.replan_every": 5,
    "run.checkpoint_interval": 60,
    "run.citation_recheck_base": 2,
    "tools.max_rounds": 8,
    "tools.code_rounds": 8,
    "tools.max_lookup": 10,
    "tools.max_search": 5,
    "tools.max_search_proofs": 3,
    "tools.max_library": 3,
    "llm.max_retries": 3,
    "llm.max_compaction_passes": 2,
    "llm.read_timeout": 5400,
    "llm.connect_timeout": 15,
}
KEYS = tuple(DEFAULTS)
# The routing keys (llm/routing.py): objects, layered and checked there
# rather than parsed as integers here.
MODELS_KEY = "llm.models"
ROUTES_KEY = "llm.routes"
ROUTING_KEYS = (MODELS_KEY, ROUTES_KEY)

# The routing keys as proofs settings --template writes them, to be filled
# in rather than written from scratch: two models, one for any server
# (backend auto: a llama-server is recognised by its probe) and one for an
# OpenAI-compatible API with a key, and every route. Everything is blank,
# and llm/routing.py reads a blank value as unset, so the file works
# untouched (with --host and --model) until a model's fields are filled in
# and a route names it. The routes are the roles of loops/reasoning.py's
# ROLES (verifier_* covers every verifier), the two stages, default and
# fallback.
_BLANK_MODEL_FIELDS: Dict[str, Any] = {
    "host": "", "model": "", "api_key_env": "",
    "ctx_budget": None, "temperature": None, "effort": "",
    "rpm": None, "tpm": None, "max_concurrency": None,
}
ROUTING_TEMPLATE: Dict[str, Any] = {
    MODELS_KEY: {
        "local": {"backend": "auto", **_BLANK_MODEL_FIELDS},
        "openai_compatible": {"backend": "openai", **_BLANK_MODEL_FIELDS},
    },
    ROUTES_KEY: {
        "default": "",
        "planner": "",
        "lemma_generator": "",
        "prover": "",
        "verifier_*": "",
        "reviser": "",
        "librarian": "",
        "extract": "",
        "compact": "",
        "fallback": "",
    },
}

# The Settings field each key sets.
FIELDS: Dict[str, str] = {
    "run.max_iterations": "max_iterations",
    "run.max_proof_attempts": "max_proof_attempts",
    "run.max_model_errors": "max_model_errors",
    "run.max_new_lemmas": "max_new_lemmas",
    "run.split_after_overflows": "split_after_overflows",
    "run.max_rejected_lemmas": "max_rejected_lemmas",
    "run.max_loop_restarts": "max_loop_restarts",
    "run.replan_every": "replan_every",
    "run.checkpoint_interval": "checkpoint_interval",
    "run.citation_recheck_base": "citation_recheck_base",
    "tools.max_rounds": "max_tool_rounds",
    "tools.code_rounds": "code_tool_rounds",
    "tools.max_lookup": "max_lookup",
    "tools.max_search": "max_search",
    "tools.max_search_proofs": "max_search_proofs",
    "tools.max_library": "max_library",
    "llm.max_retries": "llm_max_retries",
    "llm.max_compaction_passes": "max_compaction_passes",
    "llm.read_timeout": "read_timeout",
    "llm.connect_timeout": "connect_timeout",
}

# The defaults of the settings that are flags only (proofs run, proofs
# repair): how the lemma window is chosen (loops/strategies.py) and its
# size (-1 is no limit) and how agents call tools. The context budget's
# default, DEFAULT_CTX_BUDGET, is the llm package's (llm/base.py).
DEFAULT_WINDOW_SIZE = 30
# The window's strategies; the two that take a dial (random's beta,
# depth's jitter), a number from 0 to 1, after a comma: random,0.5.
STRATEGIES = ("none", "recent", "random", "depth", "breadth", "relevance", "popular")
DIALS = ("random", "depth")
DEFAULT_STRATEGY: Tuple[str, float] = ("none", 0.0)
REPAIR_STRATEGY: Tuple[str, float] = ("recent", 0.0)
DEFAULT_TOOL_MODE = "auto"


@dataclass
class Settings:
    """The settings a command runs with: the keys above as fields (FIELDS
    names them), and the flag-only ones."""

    max_iterations: int = DEFAULTS["run.max_iterations"]
    max_proof_attempts: int = DEFAULTS["run.max_proof_attempts"]
    max_model_errors: int = DEFAULTS["run.max_model_errors"]
    max_new_lemmas: int = DEFAULTS["run.max_new_lemmas"]
    split_after_overflows: int = DEFAULTS["run.split_after_overflows"]
    max_rejected_lemmas: int = DEFAULTS["run.max_rejected_lemmas"]
    max_loop_restarts: int = DEFAULTS["run.max_loop_restarts"]
    replan_every: int = DEFAULTS["run.replan_every"]
    checkpoint_interval: int = DEFAULTS["run.checkpoint_interval"]
    citation_recheck_base: int = DEFAULTS["run.citation_recheck_base"]
    max_tool_rounds: int = DEFAULTS["tools.max_rounds"]
    code_tool_rounds: int = DEFAULTS["tools.code_rounds"]
    max_lookup: int = DEFAULTS["tools.max_lookup"]
    max_search: int = DEFAULTS["tools.max_search"]
    max_search_proofs: int = DEFAULTS["tools.max_search_proofs"]
    max_library: int = DEFAULTS["tools.max_library"]
    llm_max_retries: int = DEFAULTS["llm.max_retries"]
    max_compaction_passes: int = DEFAULTS["llm.max_compaction_passes"]
    read_timeout: int = DEFAULTS["llm.read_timeout"]
    connect_timeout: int = DEFAULTS["llm.connect_timeout"]
    # The lemma window (loops/strategies.py): the strategy and its dial,
    # its size, and recent's two sizes, None for half the window each.
    strategy: str = DEFAULT_STRATEGY[0]
    strategy_dial: float = DEFAULT_STRATEGY[1]
    window_size: int = DEFAULT_WINDOW_SIZE
    lemmas_all: Optional[int] = None
    my_lemmas: Optional[int] = None
    # How agents call tools: "auto" or "json" (see --tool-mode).
    tool_mode: str = DEFAULT_TOOL_MODE
    # The routing keys as the settings file holds them (none without
    # one), as (source, value) pairs: llm/routing.py combines them with
    # the backend flags. The context
    # budget is each model's own (llm.routing.Model.ctx_budget).
    model_layers: List[Tuple[str, Any]] = field(default_factory=list)
    route_layers: List[Tuple[str, Any]] = field(default_factory=list)
    # How many of a proof's verifiers run at once (--parallel-verifiers,
    # on proofs run, proofs verify and proofs repair); 1 runs
    # them one after another.
    parallel_verifiers: int = 1
    # proofs verify and proofs repair --comments: the operator's comments,
    # put to every agent that checks or re-proves comments_lemma (None:
    # every lemma the command works on). "" when not given
    # (prompts.check_comments_block).
    comments: str = ""
    comments_lemma: Optional[str] = None

    def unlimited_iterations(self) -> bool:
        return self.max_iterations < 0


# The flag that sets each key for one command (cli/flags.py,
# add_settings_flags); its argparse dest is the name in snake case.
FLAGS: Dict[str, str] = {
    "run.max_iterations": "--max-iterations",
    "run.max_proof_attempts": "--max-proof-attempts",
    "run.max_model_errors": "--max-model-errors",
    "run.max_new_lemmas": "--max-new-lemmas",
    "run.split_after_overflows": "--split-after-overflows",
    "run.max_rejected_lemmas": "--max-rejected-lemmas",
    "run.max_loop_restarts": "--max-loop-restarts",
    "run.replan_every": "--replan-every",
    "run.checkpoint_interval": "--checkpoint-interval",
    "run.citation_recheck_base": "--citation-recheck-base",
    "tools.max_rounds": "--max-tool-rounds",
    "tools.code_rounds": "--max-code-rounds",
    "tools.max_lookup": "--max-lookup",
    "tools.max_search": "--max-search",
    "tools.max_search_proofs": "--max-search-proofs",
    "tools.max_library": "--max-library",
    "llm.max_retries": "--max-retries",
    "llm.max_compaction_passes": "--max-compaction-passes",
    "llm.read_timeout": "--read-timeout",
    "llm.connect_timeout": "--connect-timeout",
}


def parse_strategy(text: str) -> Tuple[str, float]:
    """--strategy's value: a strategy, and for random and depth a dial from
    0 to 1 after a comma (random,0.5); a missing dial is 0. ValueError for
    anything else."""
    name, _, dial = (part.strip() for part in str(text).partition(","))
    name = name.lower()
    if name not in STRATEGIES:
        raise ValueError(f"{name!r} is not a strategy; the strategies are "
                         f"{', '.join(STRATEGIES)}")
    if not dial:
        return name, 0.0
    if name not in DIALS:
        raise ValueError(f"{name} takes no dial; only {' and '.join(DIALS)} do")
    try:
        value = float(dial)
    except ValueError:
        raise ValueError(f"{name}'s dial must be a number, not {dial!r}") from None
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name}'s dial must be from 0 to 1, not {value}")
    return name, value


def flag_dest(key: str) -> str:
    return FLAGS[key][2:].replace("-", "_")


def flag_values(args: Any) -> Dict[str, Any]:
    """The settings flags of parsed args, as resolve() takes them: a key
    for each flag the command has, None for one not passed."""
    return {k: getattr(args, flag_dest(k), None) for k in KEYS}


# The smallest value each key takes, -1 (no limit) aside.
_MINIMUM: Dict[str, int] = {
    "run.max_rejected_lemmas": 0, "run.max_new_lemmas": 0, "run.checkpoint_interval": 0,
}
# Neither the reject list nor the wait for a checkpoint or a connection
# may be unbounded.
BOUNDED = frozenset({"run.max_rejected_lemmas", "run.checkpoint_interval", "llm.connect_timeout"})


def within(count: int, limit: int) -> bool:
    """count <= limit, for a limit that may be -1 (no limit)."""
    return limit < 0 or count <= limit


def below(count: int, limit: int) -> bool:
    """count < limit, for a limit that may be -1 (no limit)."""
    return limit < 0 or count < limit


def counts(limit: int, start: int = 0) -> Iterable[int]:
    """limit integers from start, or endlessly many for -1."""
    return itertools.count(start) if limit < 0 else range(start, start + limit)


def of_limit(n: int, limit: int) -> str:
    """n against its limit, as the log shows it: "n/limit", or "n" when
    there is none."""
    return str(n) if limit < 0 else f"{n}/{limit}"


class SettingsError(Exception):
    """The settings file is missing or unreadable, or a value is not
    usable."""


def _parse(key: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{key} must be an integer, not {value!r}")
    try:
        n = int(value)
    except ValueError:
        raise ValueError(f"{key} must be an integer, not {value!r}") from None
    if n == -1 and key not in BOUNDED:
        return n
    low = _MINIMUM.get(key, 1)
    if n < low:
        extra = "" if key in BOUNDED else " (or -1, for no limit)"
        if key == "run.citation_recheck_base":
            extra = " (or -1 to disable)"
        raise ValueError(f"{key} must be at least {low}{extra}, not {n}")
    return n


def read(path: Path) -> Dict[str, Any]:
    """The settings and routing keys a settings file holds. Its code.*
    keys are limits.py's; any other key is an error, and so is a missing
    file: one is read only when a command is given it."""
    if not path.is_file():
        raise SettingsError(f"{limits.label(path)}: no such settings file")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SettingsError(f"{limits.label(path)} is not readable: {e}") from e
    if not isinstance(data, dict):
        raise SettingsError(f"{limits.label(path)} must hold a JSON object")
    unknown = sorted(k for k in data
                     if k not in DEFAULTS and k not in ROUTING_KEYS
                     and not k.startswith("code."))
    if unknown:
        raise SettingsError(
            f"{limits.label(path)}: unknown key(s) {', '.join(unknown)}; the "
            f"keys are {' '.join(KEYS + ROUTING_KEYS)} and the code.* limits"
        )
    return {k: v for k, v in data.items()
            if k in DEFAULTS or k in ROUTING_KEYS}


def template() -> Dict[str, Any]:
    """A settings file holding every key: the code limits and the run's
    settings at their built-in defaults, and the routing keys as blank
    fields to fill in (ROUTING_TEMPLATE). proofs settings --template
    prints it, to be saved, edited and passed with --settings."""
    return {**limits.DEFAULTS, **DEFAULTS, **ROUTING_TEMPLATE}


def resolve(
    settings_file: Optional[Path] = None,
    flags: Optional[Mapping[str, Any]] = None,
) -> Settings:
    """The settings in effect (see the module docstring): the defaults,
    under settings_file (--settings) when given, under flags, which maps a
    key to the value a flag gave, None for a flag not passed."""
    values: Dict[str, int] = {}
    layers: List[Tuple[str, Mapping[str, Any]]] = [("default", DEFAULTS)]
    model_layers: List[Tuple[str, Any]] = []
    route_layers: List[Tuple[str, Any]] = []
    if settings_file is not None:
        label = limits.label(settings_file)
        data = read(settings_file)
        layers.append((label, {k: v for k, v in data.items() if k in DEFAULTS}))
        if MODELS_KEY in data:
            model_layers.append((label, data[MODELS_KEY]))
        if ROUTES_KEY in data:
            route_layers.append((label, data[ROUTES_KEY]))
    if flags:
        layers.append(("flag", {k: v for k, v in flags.items() if v is not None}))
    for source, layer in layers:
        for key, raw in layer.items():
            try:
                values[key] = _parse(key, raw)
            except ValueError as e:
                raise SettingsError(f"{source}: {e}") from None
    return Settings(**{FIELDS[k]: v for k, v in values.items()},
                    model_layers=model_layers, route_layers=route_layers)
