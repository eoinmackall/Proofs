"""Model calls: free-form reasoning (reason), extraction into a schema
(extract), and the context-wall rescue between them.
"""

from __future__ import annotations

import contextlib
import json
import random
import re
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from .. import llm
from ..core import cancel as cancel_mod
from .. import tools as tools_mod
from ..workspace import settings as settings_mod
from .json_repair import _loads, clean_json_text, strip_thinking

# The caller stopped waiting for this call: a verifier whose verdict no
# longer matters, a superseded plan, a run being stopped (core.cancel). A
# BaseException: raised from the request in flight, at the checks _chat
# makes after a reply and before each tool runs, and from every wait.
Cancelled = llm.Cancelled


def _chat(ctx, m: "llm.Model", messages: List[Dict[str, Any]],
          **kwargs: Any) -> "llm.Reply":
    """m's backend.chat under the calling thread's cancel scope
    (LoopState.cancel): every request of reason() and extract() goes
    through here, so a cancelled call sends no further tool round, retry
    or compaction pass, and the request in flight is abandoned. A reply
    that arrives after the cancel is dropped (Cancelled), so none of the
    tools it asks for runs.

    A context-length refusal of a prompt that fits the server's window
    with room to spare — its size was estimated, and was a little larger
    than thought — is sent once more with the generation budget the
    server's own numbers leave (_retry_budget). Every LLMError is tagged
    with m, whose server it was (_fail_context_length, _fail_terminal)."""
    cancel = ctx.loop.cancel
    cancel_mod.check(cancel)
    options = kwargs.get("options")
    retried = False
    while True:
        ticket = _admit(ctx, m, messages, cancel,
                        ignore_reasoning=bool((options or {}).get("ignore_reasoning")))
        try:
            reply = m.backend.chat(messages, cancel=cancel, **kwargs)
        except llm.LLMError as e:
            if ticket is not None:
                ticket.failed(e)
            if not isinstance(e, llm.ContextLengthError):
                e.model = m
                raise
            e.model = m
            budget = None if retried else _retry_budget(e, m, options)
            if budget is None:
                raise
            retried = True
            ctx.ui.log(
                f"  {m.label()} refused the call as too long for its "
                f"{e.server_limit:,}-token window (the prompt is "
                f"{e.prompt_tokens:,} tokens); sending it again with "
                f"{budget:,} tokens for the reply.")
            options = kwargs["options"] = {**options, "num_predict": budget}
            continue
        except BaseException:
            # Cancelled, or a bug: the call is abandoned, not failed.
            if ticket is not None:
                ticket.release()
            raise
        if ticket is not None:
            ticket.done(reply.usage)
        cancel_mod.check(cancel)
        return reply


def _admit(ctx, m: "llm.Model", messages: List[Dict[str, Any]],
           cancel: Any, *, ignore_reasoning: bool = False) -> Any:
    """Wait at m's quota-scope gate (llm/limits.py) for room to send a
    call, charging its estimated prompt: the gate's ticket, or None for a
    model with no gate. The gate's breaker error when it is refusing
    calls (tagged with m); Cancelled when the thread is cancelled while it
    waits. A wait is shown on the status board."""
    gate = getattr(m, "gate", None)
    if gate is None:
        return None
    try:
        return gate.admit(
            _estimate_tokens(m, messages, ignore_reasoning=ignore_reasoning), cancel,
            on_wait=lambda why: ctx.status(
                event=f"waiting for {m.name}: {why}"))
    except llm.LLMError as e:
        e.model = m
        raise


# The margin a context-length retry keeps below the server's window: its
# count of the prompt is exact, but templates and stop tokens add a few.
_RETRY_MARGIN_TOKENS = 64


def _retry_budget(e: "llm.ContextLengthError", m: "llm.Model",
                  options: Optional[Dict[str, Any]]) -> Optional[int]:
    """The generation budget to send a refused call again with, or None
    when it should not be sent again: the server named no prompt size,
    its window is smaller than this run's budget (a mis-sized budget,
    which the command stops on with the setting that fixes it), the
    prompt alone does not fit, or what is left is less than
    COMPACT_MIN_ROOM."""
    if (e.prompt_tokens is None or not e.server_limit
            or e.server_limit < int(m.ctx_budget * COMPACT_THRESHOLD)
            or not options or not options.get("num_predict")):
        return None
    room = e.server_limit - e.prompt_tokens - _RETRY_MARGIN_TOKENS
    budget = min(int(options["num_predict"]) - 1, room)
    return budget if budget >= COMPACT_MIN_ROOM else None


def _retry_pause(ctx, attempt: int, e: Exception, label: str,
                 verbose: bool) -> None:
    """Wait before retry number attempt + 1 of a request that failed in
    transport (see RETRY_BASE_SECONDS), saying so first. A cancelled
    call (LoopState.cancel) stops waiting at once: Cancelled."""
    delay = min(RETRY_CAP_SECONDS, RETRY_BASE_SECONDS * 2 ** (attempt - 1))
    asked = getattr(e, "retry_after", None)
    if asked is not None:
        delay = max(delay, min(asked, RETRY_AFTER_CAP_SECONDS))
    # Jitter, after the server's Retry-After too: callers refused together
    # do not come back together.
    delay *= random.uniform(1.0, 1.25)
    ctx.ui.log(f"  {label}: retrying in {delay:.0f}s.", verbose)
    cancel_mod.sleep(ctx.loop.cancel, delay)


def _native_tools(ctx, m: "llm.Model") -> bool:
    return ctx.settings.tool_mode == "auto" and m.native_tools_ok is not False


def _disable_native_tools(ctx, m: "llm.Model", why: str, verbose: bool) -> None:
    if m.learn("native_tools_ok", False):
        ctx.ui.log(
            f"The server of {m.label()} refused native tool calls "
            f"({why[:200]}); using the JSON tool protocol with it for the "
            f"rest of the run. Launch llama-server with --jinja for native "
            f"tool calls.",
            verbose,
        )


# How long the proof loop waits before retrying a call the server never
# answered (reason()'s "unavailable"): an outage is not the model's
# failure, so the round is not counted, and the call is retried until the
# server is back — or the run is stopped (Ctrl-C, or a parallel stop),
# with the round kept in the checkpoint.
SERVER_WAIT_SECONDS = 60

# The pause before retrying a request that failed in transport (a refused
# connection, a 429 or a 503, a reply that was not JSON): RETRY_BASE_SECONDS,
# doubling with each attempt up to RETRY_CAP_SECONDS, or longer when the
# server's Retry-After asks for it, up to RETRY_AFTER_CAP_SECONDS. Retrying
# at once only spends the attempts on a server that is still busy, and the
# parallel verifiers would all come back at the same moment.
RETRY_BASE_SECONDS = 2
RETRY_CAP_SECONDS = 60
RETRY_AFTER_CAP_SECONDS = 300


# Every role reason() and extract() are called with: the roles llm.routes
# routes (llm/routing.py). There is no fallback, so a new agent is listed
# here. And the ones that must share a model: every verifier, since a
# certificate records one model for the whole check. VERIFIER_ROLE stands
# for them all where a verifier's model is recorded or compared.
ROLES = (
    "planner", "lemma_generator", "prover", "verifier_1", "verifier_2",
    "verifier_3", "coding_verifier", "reviser", "librarian",
)
VERIFIER_ROLES = ("verifier_1", "verifier_2", "verifier_3", "coding_verifier")
VERIFIER_ROLE = VERIFIER_ROLES[0]
SAME_MODEL = (
    (VERIFIER_ROLES, "a certificate records one model for the whole check"),
)


# extract()'s sampling: greedy, with every penalty off. The stage copies its
# source — it writes nothing new — and a server's launch-time sampling (a
# model card's presence penalty, say) would push a copy of mathematics,
# which repeats its symbols, to paraphrase. The one exception to leaving
# sampling to the server; sent only where the API takes it, and dropped
# for the rest of the run by a server that refuses it.
_GREEDY_OPTIONS: Dict[str, Any] = {
    "temperature": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repeat_penalty": 1.0,
    "min_p": 0.0,
}


def _call_options(m: "llm.Model", *, think: bool = True) -> Dict[str, Any]:
    """The options of every call on m (reason(), extract(), a compaction
    pass). Sampling is left to the server and the model's own card: no
    temperature, penalty or sampler field is sent unless the model's entry
    sets one (llm.models.NAME.temperature, or --temperature) — a model's
    defaults are tuned for it, and a strict API (current Claude models,
    OpenAI's reasoning models) refuses a field it does not take.
    Reasoning effort (llm.models.NAME.effort, or --effort) is for reasoning
    calls only, not extraction or compaction. num_predict is set per call."""
    options: Dict[str, Any] = {"ctx_budget": m.ctx_budget}
    if m.spec.temperature is not None:
        options["temperature"] = m.spec.temperature
    if think and m.spec.effort is not None:
        options["effort"] = m.spec.effort
    return options


# Pi-style compaction on the context wall: a truncated call is resumed by
# summarising its thinking trace and re-sending task + answer-so-far (see
# _resume_compacted, between _headroom and reason below). A truncated
# continuation is not a failure but the next pass; the passes run until the
# answer completes, nothing is left to build on, or llm.max_compaction_passes is
# spent. COMPACT_SUMMARY_TOKENS is the room a compaction call keeps for the
# summary it writes; the trace fills the rest of the window (_compact_budget),
# so a trace is split into chunks only when it cannot fit one call.
# COMPACT_TAIL_CHARS is what the compactor sees of the answer-so-far,
# COMPACT_MIN_ROOM is the smallest headroom a continuation is worth attempting.
#
# COMPACT_THRESHOLD is the fraction of the window a call is allowed to fill
# (prompt + thinking + answer) before it is cut off and compacted. It is the
# single knob for "how long a role may think before compaction": the generation
# budget is set so that prompt + budget lands on COMPACT_THRESHOLD * ctx_budget,
# leaving (1 - COMPACT_THRESHOLD) of the window as a safety margin rather than
# a fixed 512 tokens. 0.99 leaves a ~1% margin; note the prompt itself eats
# into the window, so the generation budget is really
# (COMPACT_THRESHOLD * ctx_budget) - prompt — a 30k prompt on a 90k window caps
# generation near 60k regardless of this value. Raise toward 1.0 for maximum
# thinking room; lower it only if a run reports the server tripping the wall.
COMPACT_ENABLED = True


COMPACT_THRESHOLD = 0.99


COMPACT_SUMMARY_TOKENS = 16384


COMPACT_TAIL_CHARS = 2000


COMPACT_MIN_ROOM = 2048


# Room kept for the reply. ctx_budget is enforced only through the max_tokens
# reason() asks for — the server never sees it — so nothing but this keeps a
# prompt that grows with tool results from leaving a thinking model too
# little room to think and then answer. RESERVE_TOKENS (Pi's default
# reserveTokens) is the room no lookup may use: once the prompt reaches it,
# reason() closes the tools and the model answers, and a result that would
# cut into it is trimmed to fit (tools.ToolSet.run). LOOKUP_ROOM is room for
# a round or two of lookups on top of that: _fit_prompt shrinks the lemma
# window until a prompt leaves both. Each is clamped to a quarter of a small
# window, so the prompt keeps at least half of it (_reserve, _lookup_room).
RESERVE_TOKENS = 16384


LOOKUP_ROOM = 16384


# What a tool result's framing costs beyond its own text: the tool message
# around it, the room line it ends with, the JSON protocol's instruction.
_RESULT_FRAME_TOKENS = 128


# The least room before the reserve worth offering another lookup for —
# about one lemma statement. Below it, a call could only come back as
# tools.NO_ROOM, so the lookups close a little before the reserve itself.
_MIN_RESULT_TOKENS = 256


def _reserve(ctx_budget: int) -> int:
    return min(RESERVE_TOKENS, ctx_budget // 4)


def _lookup_room(ctx_budget: int) -> int:
    return min(LOOKUP_ROOM, ctx_budget // 4)


def _model_for(ctx, role: str) -> "llm.Model":
    """The model role's calls go to on this thread: the model it is pinned
    to (a failed-over call, a verification check restarted on the
    fallback: LoopState.pinned), else the one it is routed to."""
    return ctx.loop.pinned.get(role) or ctx.models.for_role(role)


def _stage_model(ctx, stage: str, role: str) -> "llm.Model":
    """The model a stage of role's call goes to: the stage's own route,
    else role's model (_model_for)."""
    return ctx.models.stage_route(stage) or _model_for(ctx, role)


class VerifierFailover(Exception):
    """A verifier's call failed over (--with-fallback). A certificate names
    one model for its whole check, so the call is not sent to the fallback
    on its own: the check catches this, pins every verifier to model and
    runs again from the start (verifiers.with_verifier_failover)."""

    def __init__(self, model: "llm.Model", why: str) -> None:
        super().__init__(why)
        self.model = model
        self.why = why


def _fallback_for(ctx, m: "llm.Model") -> Optional["llm.Model"]:
    """The model a call that m could not serve goes to: the fallback
    (--with-fallback), unless there is none or m is it — then there is
    nothing to fall back to, and the call keeps its retry behaviour."""
    fallback = ctx.models.fallback if ctx.models is not None else None
    return None if fallback is None or fallback is m else fallback


@contextlib.contextmanager
def pinned(ctx, pins: Mapping[str, "llm.Model"]) -> Iterator[None]:
    """ctx's thread with pins added to its pinned roles, put back as they
    were on the way out."""
    saved = dict(ctx.loop.pinned)
    ctx.loop.pinned.update(pins)
    try:
        yield
    finally:
        ctx.loop.pinned.clear()
        ctx.loop.pinned.update(saved)


def terminal_message(e: "llm.TerminalError") -> str:
    """What to tell the operator about a call that retrying cannot fix:
    what the API said, and what fixes it."""
    m = e.model
    who = m.label() if m is not None else "the model"
    kind = getattr(e, "kind", "refused")
    if kind == "quota":
        return (f"The API of {who} refused a call: its quota, credit or "
                f"spend limit is used up ({e}). Waiting does not bring it "
                f"back: top it up, or route its roles to another model.")
    if kind == "auth":
        where = (f"the key in ${m.spec.api_key_env}" if m is not None
                 and m.spec.api_key_env else "its API key (--api-key)")
        return (f"The API of {who} refused a call ({e}): the key is "
                f"rejected or not allowed to use this model. Check "
                f"{where}, and that it belongs to {m.spec.host if m else 'this host'}.")
    if kind == "not_found":
        return (f"The API of {who} answered 404 ({e}): the model or the "
                f"route is unknown there. Check the model id and the base "
                f"URL.")
    if kind == "rejected":
        return (f"The server of {who} refused a request it will refuse "
                f"again however often it is sent ({e}). If it names a "
                f"field (an effort level, a parameter), change that "
                f"setting on the model, or route its roles to another "
                f"model.")
    return f"The API of {who} refused a call ({e}); retrying cannot help."


def _fail_terminal(ctx, e: "llm.TerminalError", stop: Any = None) -> None:
    """Run-level handling of a call retrying cannot fix (a spent quota, a
    rejected key, an unknown model, a rejection nothing rescued) with
    nothing to fall back to: one message per model and kind, then the stop
    the caller names. Logged unconditionally, like a context-length
    stop."""
    m = e.model
    said = f"terminal:{getattr(e, 'kind', '')}:{m.name if m is not None else ''}"
    with ctx.run.said_lock:
        first = said not in ctx.run.said
        ctx.run.said.add(said)
    if first:
        ctx.ui.log(f"\n{terminal_message(e)} The checkpoint is safe; "
                   f"re-running resumes from the last safe boundary.")
    if stop is not None:
        stop()


# The name it had while only a spent quota was terminal.
_fail_quota = _fail_terminal


def _served_model(ctx, role: str) -> str:
    """The recorded name of the model that served role's latest answer on
    this thread (a failed-over call's fallback), else _recorded_model."""
    m = ctx.loop.served.get(role)
    return m.recorded() if m is not None else _recorded_model(ctx, role)


def _recorded_model(ctx, role: str) -> str:
    """The model name certificates and refutations record for work role
    did: the model routed to it, as its backend's recorded_model() reads it
    — the file a llama-server loaded, or the model a hosted API's reply
    names — rather than the request, which a llama-server ignores. "" for
    a command that calls no model."""
    return _model_for(ctx, role).recorded() if ctx.models is not None else ""


def _requested_model(ctx, role: str) -> str:
    """The model name role's requests carry, saved beside the recorded one
    (_same_model)."""
    return _model_for(ctx, role).requested if ctx.models is not None else ""


def _same_model(ctx, role: str, model: str, requested: str) -> bool:
    """Whether work recorded with (model, requested) — the recorded model
    and the request of the run that did it — came from the model this run
    routes role to. By the recorded model whenever the server has said
    what it runs (a llama-server ignores the request, so it names nothing
    there); by the request only before it has, when the recorded model is
    the request itself and a hosted API's reply would add a version suffix
    the saved name has."""
    m = _model_for(ctx, role)
    if m.recorded_known():
        return model == m.recorded()
    return requested == m.requested


def _context_length_message(
    e: "llm.ContextLengthError", m: "llm.Model"
) -> str:
    """What to tell the operator when m's server 400s a call as too long.

    The limit in it is the server's own number, read from the body of its
    400 — a measurement, not this run's budget; the budget is what the run
    asked for (m's window). Naming both, and only the setting that fixes
    it, keeps the failure from looking like a model or a network problem."""
    budget = m.ctx_budget
    if e.prompt_tokens is not None and e.prompt_tokens >= e.server_limit:
        return (
            f"\nThe server of {m.label()} rejected a call as too long: the "
            f"prompt alone ({e.prompt_tokens} tokens) already exceeds its "
            f"context window ({e.server_limit} tokens), and this run budgets "
            f"{budget}. No window setting fixes a prompt that no longer fits "
            f"— the DAG has grown past the model's window. Re-run against a "
            f"server launched with a larger --max-model-len, route the role "
            f"to a model with a larger window, or start a fresh DAG for this "
            f"conjecture."
        )
    return (
        f"\nThe server of {m.label()} rejected a call as too long: its "
        f"context window is {e.server_limit} tokens (the server's own "
        f"number, from its 400), but this run budgets {budget}, so every "
        f"call whose prompt plus generation budget outruns the window is "
        f"rejected outright — a rejection the compaction rescue never sees, "
        f"because it only triggers on a truncated reply. To match the "
        f"server's --max-model-len, {m.ctx_budget_fix(e.server_limit)}."
    )


def _fail_context_length(ctx, e: "llm.ContextLengthError",
                         stop: Any = None) -> None:
    """Run-level handling of a server context 400: one loud message per
    run, then the stop the caller names (a worker stops the shared
    state). The checkpoint is untouched — it holds the last safe boundary,
    which is exactly where a re-run with a corrected --ctx-budget should
    resume from. Logged
    unconditionally: a fatal the operator must see is not verbose noise.
    The message names the model whose server refused (e.model, set by
    _chat), once per model."""
    m = e.model
    said = f"context-length:{m.name}" if m is not None else "context-length"
    with ctx.run.said_lock:
        first = said not in ctx.run.said
        ctx.run.said.add(said)
    if first:
        if m is not None:
            ctx.ui.log(_context_length_message(e, m))
        else:
            ctx.ui.log(f"\nThe server rejected a call as too long: {e}")
        ctx.ui.log(
            "The checkpoint is safe; re-running resumes from the last "
            "safe boundary.",
        )
    if stop is not None:
        stop()


def _headroom(m: "llm.Model", messages: List[Dict[str, Any]],
              tools: Optional[List[Dict[str, Any]]] = None,
              cancel: Any = None, *, think: bool = True) -> int:
    """Tokens m's context budget has left for generation after the prompt
    (messages, and the tools field when one is sent).

    ctx_budget caps prompt + generation together, so this is the most a
    response can ever get. The budget is set so that prompt + generation
    lands on COMPACT_THRESHOLD * ctx_budget: the model may think and write
    until the budget is COMPACT_THRESHOLD full, and only then is it cut off
    for compaction. The prompt is counted by the server where it can
    count (_prompt_tokens), estimated only when that fails.
    """
    return _room(_prompt_tokens(m, messages, tools, cancel, think=think), m.ctx_budget)


def _prompt_tokens(m: "llm.Model", messages: List[Dict[str, Any]],
                   tools: Optional[List[Dict[str, Any]]] = None,
                   cancel: Any = None, *, think: bool = True) -> int:
    """The size in tokens of the prompt messages (and tools, the
    OpenAI-style field) make on m: the server's own count, chat template
    included, where it offers one (Backend.count_tokens); else estimated
    from characters (_estimate_tokens). The chat endpoint may apply
    template settings a separate counting endpoint does not support."""
    counted = m.backend.count_tokens(messages, tools, cancel=cancel, think=think,
                                     options=_call_options(m, think=think))
    if counted is not None:
        return counted
    return _estimate_tokens(m, messages, tools)


def _estimate_tokens(m: llm.Model, messages: list[dict[str, Any]],
                     tools: list[dict[str, Any]] | None = None, *,
                     ignore_reasoning: bool = False) -> int:
    """The size in tokens of a list of messages, estimated from their
    characters and m's running chars/token ratio — the fallback where the
    server counts nothing (_prompt_tokens), and the quick measure of a
    prompt's parts. The ratio starts from the model's calibrated seed and
    is revised from every real count and usage the server reports
    (Backend.note_usage)."""
    # A tool-call turn carries its calls beside an often-empty content, and
    # sometimes its reasoning trace (reason()'s Model.echo_reasoning).
    chars = llm.prompt_chars(messages, ignore_reasoning=ignore_reasoning)
    if tools:
        chars += len(json.dumps(tools))
    ratio = m.backend.chars_per_token()
    return int(chars / max(ratio, 1.0)) + 1


def _room(used: int, ctx_budget: int) -> int:
    """The generation budget a prompt of `used` tokens leaves: up to
    COMPACT_THRESHOLD of the window, floored at 0 (see _headroom)."""
    return max(int(ctx_budget * COMPACT_THRESHOLD) - used, 0)


COMPACT_SYSTEM = (
    "You are a compaction pass, not the agent. You are given part of a "
    "mathematician's work from tool turns or an interrupted answer. "
    "Write ONLY the structured summary in the format below — do not continue "
    "the mathematics, do not add claims, no preamble, no fences. If a previous "
    "pass's summary is included, fold it in: the result must cover everything "
    "it covered, plus this part.\n\n"
    "Format (fill every section, 'none' where nothing applies):\n"
    "## Work established so far\n[exact statements of what the trace "
    "established toward its task]\n"
    "## Critical context\n[hard constraints, edge cases, or structural "
    "insights the trace noticed]\n"
    "## Next step\n[the single next step, starting where the trace "
    "stopped]\n"
    "<lemmas-relied-on>\n[comma-separated ids of the lemmas the established "
    "work relies on, or 'none']\n</lemmas-relied-on>"
)


# The parts of a compaction summary code reads: the lemmas the established
# work relies on (point the next pass's lemma list at them), and the work
# itself (all of a recovery summary but that block).
_RELIED_ON = re.compile(r"<lemmas-relied-on>(.*?)</lemmas-relied-on>", re.S)
_ESTABLISHED = re.compile(
    r"^## Work established so far[ \t]*\n(.*?)(?=^## |<lemmas-relied-on>|\Z)",
    re.M | re.S)


def lemmas_relied_on(summary: str) -> Optional[List[str]]:
    """The lemma ids a summary's <lemmas-relied-on> block names, as written
    (a short id is resolved where the lemmas are shown,
    strategies.Window.shown); [] for 'none', None when there is no block or
    no text."""
    m = _RELIED_ON.search(summary or "")
    if m is None:
        return None
    tokens = (t.strip(" .`'\"[]()") for t in re.split(r"[\s,;]+", m.group(1)))
    return [t for t in tokens if t and t.lower() != "none"]


def _split_inline_thinking(content: str, thinking: str) -> Tuple[str, str]:
    """Recover (content, thinking) when the model inlined its reasoning
    instead of separating it. The thinking is everything strip_thinking
    takes out of the content, in order: what comes before a closing
    </think> that has no opening tag (the chat template opened <think> in
    the prompt and the server ran without a reasoning parser), every
    <think>...</think> block, and an unclosed <think> and all after it —
    a reply cut off mid-thought, whose trace is what a compaction rescue
    resumes from."""
    if thinking or ("\u003cthink\u003e" not in content
                    and "\u003c/think\u003e" not in content):
        return content, thinking
    parts: List[str] = []
    rest = content
    first_open, first_close = rest.find("\u003cthink\u003e"), rest.find("\u003c/think\u003e")
    if first_close != -1 and (first_open == -1 or first_close < first_open):
        parts.append(rest[:first_close])
        rest = rest[first_close + len("\u003c/think\u003e"):]
    parts += re.findall(r"\u003cthink\u003e(.*?)\u003c/think\u003e", rest, re.DOTALL)
    tail = re.sub(r"\u003cthink\u003e.*?\u003c/think\u003e", "", rest, flags=re.DOTALL)
    if "\u003cthink\u003e" in tail:
        parts.append(tail.split("\u003cthink\u003e", 1)[1])
    thinking = "\n\n".join(p.strip() for p in parts if p.strip())
    return strip_thinking(content).strip(), thinking


def _summary_room(ctx_budget: int) -> int:
    """The room a compaction call keeps for its summary, clamped like
    _reserve so a small window still leaves most of itself for the trace."""
    return min(COMPACT_SUMMARY_TOKENS, ctx_budget // 4)


def _compact_messages(part: str, prev: str, tail: str, part_no: int,
                      last: bool) -> List[Dict[str, str]]:
    """The messages of one compaction call over part of the trace."""
    which = "the last part" if last else "more parts follow"
    user = (
        f"Part {part_no} of the reasoning trace ({which}):\n"
        f"[Thinking trace]:\n{part}"
    )
    if prev:
        user = (
            "The summary of all previous parts — fold it in, drop nothing "
            f"from it:\n{prev}\n\n" + user
        )
    if tail:
        user += (
            "\n\n[The answer written before the cut, its tail — the work "
            f"ends here, mid-sentence]:\n{tail}"
        )
    return [
        {"role": "system", "content": COMPACT_SYSTEM},
        {"role": "user", "content": user},
    ]


def _compact_budget(m: "llm.Model", prev: str, tail: str) -> int:
    """Tokens of trace one compaction call on m can take: the window left
    after the call's fixed text (system prompt, framing, the summary so
    far, the answer's tail) and the room kept for the summary it writes."""
    fixed = _estimate_tokens(m, _compact_messages("", prev, tail, 1, False))
    return _room(fixed, m.ctx_budget) - _summary_room(m.ctx_budget)


def _take_lines(lines: List[str], start: int, max_chars: int) -> int:
    """The end of the longest run of lines from `start` that fits max_chars.
    Breaking on newlines keeps no LaTeX display cut mid-line; the run is at
    least one line, so one very long line still moves the split on, and the
    summary's room absorbs the overshoot."""
    end, size = start, 0
    while end < len(lines):
        add = len(lines[end]) + (end > start)
        if end > start and size + add > max_chars:
            break
        size += add
        end += 1
    return end


def _rescue_chat(ctx, m: "llm.Model", messages: list, *, think: bool,
                 room: int, label: str, verbose: bool) -> llm.Reply:
    """Retry the same chunk or continuation, not the whole conversation."""
    options = {**_call_options(m, think=think), "num_predict": room}
    attempt = 0
    while True:
        try:
            return _chat(ctx, m, messages, think=think, schema=None, options=options)
        except llm.TransientError as e:
            attempt += 1
            if (getattr(e, "from_breaker", False)
                    or not settings_mod.below(attempt, ctx.settings.llm_max_retries)):
                raise
            _retry_pause(ctx, attempt, e, label, verbose)


def _compact_pass(ctx, m: "llm.Model", part: str, prev: str, tail: str,
                  part_no: int, last: bool, verbose: bool) -> Optional[str]:
    """Fold one chunk into prev. None means this chunk is still outstanding.
    An unavailable model raises for _compact_trace to try the fallback."""
    messages = _compact_messages(part, prev, tail, part_no, last)
    room = _headroom(m, messages, cancel=ctx.loop.cancel, think=False)
    # A chunk is sized to leave _summary_room for the summary (a quarter
    # of a small window); far less than that means the estimate was off
    # and the pass would be cut short or refused.
    if room < min(COMPACT_MIN_ROOM, _summary_room(m.ctx_budget) // 2):
        ctx.ui.log(f"  compaction chunk {part_no} leaves only ~{room} tokens of "
                   f"{m.label()}'s window; keeping the previous summary.",
                   verbose)
        return None
    try:
        reply = _rescue_chat(ctx, m, messages, think=False, room=room,
                             label=f"compaction chunk {part_no}", verbose=verbose)
    except (llm.ContextLengthError, llm.RequestRejected) as e:
        ctx.ui.log(f"  compaction chunk {part_no} failed: {e}", verbose)
        return None
    summary = strip_thinking(reply.content or "").strip()
    if reply.truncated or not summary:
        ctx.ui.log(f"  compaction chunk {part_no} was truncated or "
            f"empty; keeping the previous summary.", verbose)
        return None
    return summary


def _compact_trace(ctx, role: str, thinking: str, tail: str, verbose: bool,
                   prev_summary: str = "") -> Tuple[str, str]:
    """Return (running summary, unsummarised suffix). Only advance past a
    chunk when a complete summary came back. A nonempty summary of earlier
    work is not evidence the latest chunk was covered."""
    if not thinking.strip():
        return prev_summary, ""
    if not COMPACT_ENABLED:
        return prev_summary, thinking
    m = _stage_model(ctx, "compact", role)
    ratio = m.backend.chars_per_token()
    ctx.ui.log(f"  {role}: summarising ~{int(len(thinking) / ratio)} tokens "
               f"of reasoning.", verbose)
    lines = thinking.split("\n")
    summary = prev_summary
    start, part_no = 0, 0
    while start < len(lines):
        # Sized per chunk: the summary folded into the next call grows.
        budget = _compact_budget(m, summary, tail)
        end = _take_lines(lines, start, max(int(budget * ratio), 1000))
        part = "\n".join(lines[start:end])
        part_no += 1
        last = end == len(lines)
        ctx.ui.log(f"  compaction chunk {part_no}: ~{int(len(part) / ratio)} "
            f"tokens of trace{' (last)' if last else ''}.", verbose)
        try:
            updated = _compact_pass(ctx, m, part, summary, tail, part_no,
                                    last, verbose)
        except (llm.TerminalError, llm.TransientError) as e:
            # Re-chunk the outstanding suffix for the fallback's window.
            # Never change the role's route, or the failed stage's options.
            fallback = _fallback_for(ctx, m)
            if fallback is None:
                if isinstance(e, llm.TerminalError):
                    raise
                ctx.ui.log(f"  compaction chunk {part_no} unavailable: {e}", verbose)
                break
            ctx.ui.log(f"  compaction: {m.label()} cannot serve ({e}); "
                       f"summarising the rest on the fallback, "
                       f"{fallback.label()}.", verbose)
            m, ratio = fallback, fallback.backend.chars_per_token()
            part_no -= 1
            continue
        if not updated:
            break
        summary, start = updated, end
    return summary, "\n".join(lines[start:])


def _resume_compacted(
    ctx,
    role: str,
    system_prompt: str,
    user_prompt: str,
    thinking: str,
    content: str,
    verbose: bool,
    max_passes: Optional[int] = None,
    summary: str = "",
) -> Tuple[str, Optional[Dict[str, str]]]:
    """Pi-style overflow recovery after a truncated call.

    One pass: compact the reasoning trace (the scratch, summarised), keep
    the task prompt and the answer-so-far verbatim (the recent work), and
    ask the model to resume from the cut with the whole headroom of the
    now-smaller prompt: P + summary + C is strictly less than P + trace + C
    was.

    A continuation that hits the wall is not a failure but the next pass: its
    trace joins the summary, its content extends the verbatim answer, and the
    model resumes from the new cut. Start from the summary of any already
    folded tool turns, carrying it through the passes and lemma selection.

    Returns (answer, None) once a pass completes the answer, or ("", state)
    when the work is still unfinished after `max_passes` passes (or a pass can
    no longer go on). `state` is {"summary", "thinking", "answer"}, the
    partial work for the caller to hand on — the proof loop compacts it a
    final time and sends it to the reviser, which decides as for any
    failure.
    """
    if max_passes is None:
        max_passes = ctx.settings.max_compaction_passes
    m = _model_for(ctx, role)
    answer = content
    # The prompt again with only the lemmas the summary relies on in full
    # (prompts._fit_prompt registers it for the prover): user_prompt is the
    # registered prompt plus what the call added after it (its tool
    # results), which every rebuilt prompt keeps.
    rebuild, added = None, ""
    registered = ctx.loop.rebuild_with_lemmas.get(role)
    if registered is not None and user_prompt.startswith(registered[0]):
        rebuild, added = registered[1], user_prompt[len(registered[0]):]

    def _partial() -> Dict[str, str]:
        # The work-so-far for a caller to hand on: the running summary, the
        # latest (not-yet-compacted) trace, and the verbatim answer.
        return {"summary": summary, "thinking": thinking, "answer": answer}

    for _pass in settings_mod.counts(max_passes, start=1):
        ctx.ui.log(f"  {role} compaction pass "
            f"{settings_mod.of_limit(_pass, max_passes)}.", verbose)
        tail = answer[-COMPACT_TAIL_CHARS:]
        summary, thinking = _compact_trace(ctx, role, thinking, tail, verbose, summary)
        if thinking:
            # A continuation with only the old summary would silently skip
            # the failed chunk. Leave the outstanding work for recovery.
            return "", _partial()

        task = user_prompt
        relied_on = lemmas_relied_on(summary) if rebuild else None
        if relied_on is not None:
            task = rebuild(relied_on) + added
            ctx.ui.log(f"  {role} continuation shows only the "
                       f"{len(relied_on)} lemma(s) its summary relies on.",
                       verbose)
        parts = [
            task,
            "---",
            "Your previous attempt at this task was cut off by the context "
            "limit.",
        ]
        if summary:
            parts += [
                "Summary of your reasoning trace:",
                f"<compaction-summary>\n{summary}\n</compaction-summary>",
            ]
        if answer.strip():
            parts += [
                "Your answer so far:",
                answer,
                "Resume where it ends and finish the answer. Do not repeat "
                "anything already written.",
            ]
        else:
            parts += [
                "Your previous answer had not started: the limit was hit "
                "during reasoning. Using the summary as your notes, write "
                "the complete answer now.",
            ]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(parts)},
        ]
        # Show where the continuation prompt's tokens go: the original task is
        # re-sent in full, then the compaction (trace summary + verbatim
        # answer-so-far) rides on top. The two are different fixes, so keep
        # them separate in the log.
        _ratio = m.backend.chars_per_token()
        ctx.ui.log(
            f"  {role} continuation prompt: task~{int(len(task)/_ratio)}"
            f" + summary~{int(len(summary)/_ratio)}"
            f" + answer~{int(len(answer)/_ratio)} tokens",
            verbose,
        )
        room = _headroom(m, messages, cancel=ctx.loop.cancel)
        if room < COMPACT_MIN_ROOM:
            ctx.ui.log(f"  {role} compaction left only ~{room} tokens of room; "
                f"not enough to continue.", verbose)
            return "", _partial()
        try:
            reply = _rescue_chat(ctx, m, messages, think=True, room=room,
                                 label=f"{role} continuation", verbose=verbose)
        except (llm.TransientError, llm.RequestRejected) as e:
            ctx.ui.log(f"  {role} continuation failed: {e}", verbose)
            return "", _partial()
        cont_content, cont_thinking = _split_inline_thinking(
            reply.content or "", reply.thinking or "")
        if reply.truncated:
            if not (cont_content.strip() or cont_thinking.strip()):
                ctx.ui.log(f"  {role} continuation was truncated with nothing "
                    f"to build on; the answer does not fit the window.",
                    verbose)
                return "", _partial()
            # The continuation itself hit the wall: not a failure, the next
            # pass. Its trace joins the summary, its content extends the
            # verbatim answer, and the model resumes from the new cut.
            answer += cont_content
            thinking = cont_thinking
            ctx.ui.log(f"  {role} continuation hit the wall; the next pass "
                f"compacts its trace and resumes from the new cut.",
                verbose)
            continue
        if not cont_content.strip():
            ctx.ui.log(f"  {role} continuation returned empty content.", verbose)
            return "", _partial()
        return (answer + cont_content).strip(), None
    # All `max_passes` passes spent and the answer is still unfinished.
    ctx.ui.log(
        f"  {role} still unfinished after {max_passes} compaction passes; "
        f"the call stops here with its partial work.",
        verbose,
    )
    return "", _partial()


_PENDING_WORK = "## Unsummarised work (not verified)"
_PARTIAL_ANSWER = "## Partial answer"


def _recovery_excerpt(report: str, max_chars: int) -> str:
    """A bounded view of a checkpoint report, not a replacement for it.
    Keep the lemma list intact and prefer established results. For anything
    that must be shortened, the tail is where the prover left off."""
    if len(report) <= max_chars:
        return report
    cut = "[Report cut for context; full report in checkpoint.]"
    head = "<recovery-summary>\n## Work established so far\n"
    end = "\n</recovery-summary>"
    body = report.removeprefix(head).removesuffix(end)
    before, _, refs = body.rpartition("\n<lemmas-relied-on>")
    if before and refs.endswith("</lemmas-relied-on>"):
        body, end = before, "\n<lemmas-relied-on>" + refs + end
    body, _, answer = body.partition("\n" + _PARTIAL_ANSWER + "\n")
    work, _, pending = body.partition("\n" + _PENDING_WORK + "\n")
    sections = [("", work)]
    if pending:
        sections.append(("\n" + _PENDING_WORK + "\n", pending))
    if answer:
        sections.append(("\n" + _PARTIAL_ANSWER + "\n", answer))
    head += cut + "\n"
    room = max_chars - len(head) - sum(len(label) for label, _ in sections)
    if len(end) >= room:
        # Don't cut through an id or leave an unclosed dependency block.
        end = "\n</recovery-summary>"
    room -= len(end)
    if room < 4:
        return cut if len(cut) <= max_chars else ""
    # Reserve a quarter for each section that needs it; give spare space
    # to the established results first, then to the outstanding work.
    sizes = [min(len(text), room // 4) for _, text in sections]
    spare = room - sum(sizes)
    parts = [head]
    for (label, text), size in zip(sections, sizes):
        take = min(len(text), size + spare)
        spare -= take - size
        parts.extend((label, text[len(text) - take:]))
    return "".join(parts) + end


def _incomplete_report(
    ctx,
    role: str, partial: Dict[str, str], verbose: bool,
) -> str:
    """The third compaction, for a prover that overflowed the window.

    The two bounded compaction passes left the last (cut-off) trace not yet
    summarised; fold it into the running summary the way a continuation pass
    would have, and keep of it only what the reviser needs: the recovery
    summary, its "Work established so far" verbatim and its
    <lemmas-relied-on> block. The result is the prover's partial work: what
    the reviser reads, and what the next prover round is shown when the
    reviser keeps or revises the statement. Keep outstanding work in
    full for the checkpoint. _fit_prompt fits a separate excerpt for each
    recipient. Returns "" when there is nothing to report.
    """
    thinking = str(partial.get("thinking") or "")
    answer = str(partial.get("answer") or "")
    summary = str(partial.get("summary") or "")
    if not (thinking.strip() or answer.strip() or summary.strip()):
        return ""
    summary, outstanding = _compact_trace(
        ctx, role, thinking, answer[-COMPACT_TAIL_CHARS:], verbose, summary,
    )
    # Keep the answer separate from established results so neither a long
    # answer nor an unsummarised trace can crowd them out of an excerpt.
    m = _ESTABLISHED.search(summary)
    work = (m.group(1) if m else _RELIED_ON.sub("", summary)).strip()
    if not work and not outstanding and not answer.strip():
        return ""
    lines = ["<recovery-summary>", "## Work established so far", work or "none"]
    if outstanding:
        lines.extend([_PENDING_WORK, outstanding])
    if answer.strip() and answer.strip() != work:
        lines.extend([_PARTIAL_ANSWER, answer])
    relied = _RELIED_ON.search(summary)
    if relied is not None:
        lines.append(relied.group(0))
    lines.append("</recovery-summary>")
    return "\n".join(lines)


# How the status board names a role (Context.status): the agent's prompt
# name, shortened where it is long.
_ROLE_LABELS = {
    "lemma_generator": "generator",
}


def role_label(role: str) -> str:
    return _ROLE_LABELS.get(role, role.replace("_", " "))


def reason(
    ctx,
    system_prompt: str,
    user_prompt: str,
    role: str,
    verbose: bool = True,
    tools: Optional["tools_mod.ToolSet"] = None,
) -> Tuple[str, str, Optional[Dict[str, str]]]:
    """_reason, with the tools it was offered closed when the call ends
    (ToolSet.close: a reviser's or a verifier's scripts go with it), and
    the fallback (--with-fallback) taken when the role's model cannot
    serve the call: a refusal retrying cannot fix (llm.TerminalError — a
    spent quota, a rejected key, an unknown model, a rejection no rescue
    fixed — at once), or it never answered through the retries
    ("unavailable"). Per call: the next call goes to the role's own model
    first (unless its breaker is open: llm/limits.py).

    The call is sent again from the start, pinned to the fallback. Its
    prompt is fitted again for the fallback's window when it is the one
    _fit_prompt last fitted for the role on this thread; otherwise it is
    sent as it is, and "too_large" if it does not fit. A verifier's call
    is not sent on: VerifierFailover restarts its whole check on the
    fallback, since a certificate names one model. With no fallback — or
    the role already on it — a terminal refusal is raised to the command
    and a silent server is "unavailable", as without the flag."""
    toolsets = [tools]
    try:
        m = _model_for(ctx, role)
        try:
            result = _reason(ctx, system_prompt, user_prompt, role, verbose, tools)
        except llm.TerminalError as e:
            # Only a refusal by the role's own model fails the call over:
            # a stage's model (compaction) fails over by itself, and one
            # that reaches here had nothing to fall back to.
            fallback = _fallback_for(ctx, m) if e.model in (None, m) else None
            if fallback is None:
                raise
            why = ("its quota is used up" if e.kind == "quota"
                   else "it refused the call") + f" ({e})"
        else:
            fallback = (_fallback_for(ctx, m) if result[1] == "unavailable"
                        else None)
            if fallback is None:
                ctx.loop.served[role] = m
                return result
            why = "it did not answer through its retries"
        if role in VERIFIER_ROLES:
            raise VerifierFailover(fallback, f"{m.label()}: {why}")
        ctx.ui.log(f"  {role}: {m.label()} cannot serve the call ({why}); "
                   f"sending it to the fallback, {fallback.label()}.", verbose)
        with pinned(ctx, {role: fallback}):
            fitted = ctx.loop.fitted.get(role)
            if fitted is not None and fitted[0] == user_prompt:
                user_prompt, tools = fitted[1]()
                toolsets.append(tools)
            result = _reason(ctx, system_prompt, user_prompt, role, verbose, tools)
        ctx.loop.served[role] = fallback
        return result
    finally:
        for toolset in toolsets:
            if toolset:
                toolset.close()


def _reason(
    ctx,
    system_prompt: str,
    user_prompt: str,
    role: str,
    verbose: bool = True,
    tools: Optional["tools_mod.ToolSet"] = None,
) -> Tuple[str, str, Optional[Dict[str, str]]]:
    """Stage 1: free-form reasoning. No `format`, so thinking is preserved.

    Returns (content, status, partial). status is "" on success, or "ceiling"
    when the role exhausted the context window without finishing — a signal
    that the task is too large, not that the call failed — or "unavailable"
    when a transport failure exhausted retries, even after a successful
    lookup: an outage, not the model's failure, which the proof loop
    waits out instead of counting against the lemma, or "too_large" when
    the prompt itself leaves less than COMPACT_MIN_ROOM of the window for
    the reply, so it was never sent (a request for max_tokens 0 is one a
    server refuses): the same prompt can never succeed, and the caller must
    not send it again unchanged. A model that replied
    with nothing, every attempt, is "" with empty content. `partial` is None on
    success; on "ceiling" after a bounded compaction rescue it carries the
    partial work ({"summary", "thinking", "answer"}) for the caller to hand
    on — the proof loop compacts it a final time and sends it to the reviser.

    Truncated output is never returned as if it were complete: `done_reason ==
    "length"` means the model was cut off mid-sentence, and the budget already
    covers the whole window. Before a truncation is reported as "ceiling" the
    exchange gets a pi-style compaction rescue — the thinking trace
    summarised, the answer written so far kept verbatim, the model asked to
    resume from the cut (see _resume_compacted). The rescue is bounded by
    llm.max_compaction_passes passes: a continuation that is itself truncated
    becomes the next pass's input, and once the passes are spent (or a pass
    leaves nothing to build on, or no headroom is left) the partial work is
    returned for the caller to decide what to do — for the prover, handing it
    to the reviser, which decides as for any failure.

    tools, when given, is what the agent may call before it answers
    (tools/): natively, through the request's `tools` field, or — on a
    server that refuses that, or under --tool-mode json — through the JSON
    protocol the system prompt then describes. Both keep the tool turns,
    including reasoning, when the tools close. Stop offering tools after
    max_rounds() or when another result would cut into the reply's reserve
    (_reserve). Keep definitions with tool_choice "none" so the template
    keeps its prefix. If a server mishandles that choice, retry without
    declarations, but never change a signed prefix.

    Only a refusal naming an unsupported reasoning field gets a retry
    without it. Remember that shape only if it works. When
    the history cannot be continued or leaves too little room to answer,
    fold it into a plain task with the results written in and the work on
    those turns summarised. A context-wall rescue needs that work too.
    """
    ctx.status(role=role_label(role))
    # Every reasoning request in the conversation uses this role's model
    # and budget. Checkpoints may go to a separate compaction model.
    m = _model_for(ctx, role)
    base_system = system_prompt
    ctx_budget = m.ctx_budget
    reserve = _reserve(ctx_budget)
    native = bool(tools) and _native_tools(ctx, m)
    specs = tools.specs() if native else None
    if tools and not native:
        system_prompt = base_system + "\n\n" + tools.json_protocol()
    hints = tools.prompt_hints() if tools else ""
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user",
         "content": user_prompt + ("\n\n" + hints if hints else "")},
    ]
    closed = not tools
    folded = False
    finish = "The tools are closed now: give your answer, in the format asked for."
    last_result = ""
    plain_task = user_prompt  # before any lookup, or replaced on a fold

    def _no_lookup_room(room: int) -> bool:
        """Whether a prompt leaving `room` for the reply has no room for
        another lookup result before the reserve."""
        return room - reserve - _RESULT_FRAME_TOKENS < _MIN_RESULT_TOKENS

    max_rounds = tools.max_rounds() if tools else ctx.settings.max_tool_rounds
    base_options = _call_options(m)
    # The tool calls made and their results, as text: what a compaction
    # rescue folds into the task it re-sends.
    tool_notes: List[str] = []
    rounds = 0
    # Keep the wire fields separate from the readable work. The former go
    # back verbatim on their assistant turns. Only readable work belongs in
    # a checkpoint (never signatures, redacted blocks or JSON tool commands).
    traces: Dict[int, Dict[str, Any]] = {}
    work: list[str] = []
    summary = ""
    echo = m.echo_reasoning or m.backend.requires_reasoning
    probing = False  # retrying a refused conversation without its traces
    probing_choice: Optional[bool] = None  # True: explicit, False: empty or late
    checkpointed = 0  # work already carried in a tool result
    checkpoint_cost = 0  # reserved once across all calls in the current turn
    uncompacted_at = -1  # don't exhaust retries twice on the same work
    withdrawal_notes = ""  # work in an empty reply or late tool request
    ignore_reasoning = False  # known absent from the prompt, not necessarily the wire
    fold_failed = False
    # The server's count of the last prompt it was sent, and how many
    # messages that prompt held: the next prompt in this call is that count
    # plus an estimate of only what was appended since (_used). None before
    # any count came back, and again whenever the conversation is reshaped
    # rather than appended to (closing tools, a fold, changing the wire
    # fields or protocol), since the count no longer describes a prefix.
    measured: Optional[Tuple[int, int]] = None

    def _replay() -> Tuple[str, str, Optional[dict]]:
        """Decide before budgeting the result as well as the next call.
        A template may ignore traces in only one of the closure modes."""
        nonlocal ignore_reasoning, measured
        field = ""
        mode = "native" if native else "json"
        options: Optional[dict] = {}
        if traces:
            if native and closed:
                mode = "closed" if specs else "withdrawn"
            elif native and not settings_mod.below(rounds, max_rounds):
                # The last lookup is about to close the conversation.
                mode = ("withdrawn" if m.tool_choice_refused and not m.backend.requires_tool_prefix
                        else "closed")
            latest = next(reversed(traces.values()))
            field = next(iter(latest))
            options = (m.backend.replay_options(field, mode, m.spec.effort, ctx.loop.cancel)
                       if echo else None)
        ignored = echo and options is None
        if ignored != ignore_reasoning:
            ignore_reasoning, measured = ignored, None
        return field, mode, options

    def _used(outgoing: List[Dict[str, Any]]) -> int:
        if ignore_reasoning:
            outgoing = messages  # budget the checkpoint, not also the ignored wire fields
        if measured is None:
            return _estimate_tokens(m, outgoing, specs)
        tokens, sent = measured
        return tokens + (_estimate_tokens(m, outgoing[sent:])
                         if len(outgoing) > sent else 0)

    def _spare() -> int:
        """Tokens the prompt as it now stands has left before the reserve."""
        return _room(_used(_outgoing()) + checkpoint_cost, ctx_budget) - reserve

    def _result_budget(remaining: int) -> int:
        """Leave framing for every outstanding result. Even a tool with
        no space for its output needs a matching result message."""
        return int((_spare() - remaining * _RESULT_FRAME_TOKENS)
                   * m.backend.chars_per_token())

    def _room_line() -> str:
        """The line every tool result ends with: the room the prompt has
        left before lookups close, once this result is in it."""
        left = _spare() - _RESULT_FRAME_TOKENS
        if left < _MIN_RESULT_TOKENS:
            return ("[No room remains for more lookups: give your answer "
                    "now, with what you have.]")
        line = (f"[About {left // 100 * 100:,} tokens of room remain before "
                f"lookups close.]")
        if not native:
            line += ("\n\nCall another tool, or give your answer in the "
                     "format asked for.")
        return line

    def _outgoing() -> List[Dict[str, Any]]:
        if not (echo and traces):
            return messages
        return [{**m, **traces[i]} if i in traces else m
                for i, m in enumerate(messages)]

    def _close(why: str) -> None:
        """Keep the prefix of every assistant turn intact: change only the
        last tool result, which the model hasn't seen yet."""
        nonlocal closed, specs, measured, probing
        closed, measured, probing = True, None, False
        if not tool_notes or (m.tool_choice_refused and not m.backend.requires_tool_prefix):
            specs = None
        if tool_notes:
            messages[-1] = {**messages[-1], "content": last_result + "\n\n" + finish}
            ctx.ui.log(f"  {role} {why}; closing lookups.", verbose)
        else:
            # No room for even one lookup: omit the hints and JSON protocol.
            messages[:] = [
                {"role": "system", "content": base_system},
                {"role": "user", "content": user_prompt},
            ]

    def _withdraw(why: str, *, refused: Optional[bool] = None) -> bool:
        """One retry of a closed conversation; never repeat a tool."""
        nonlocal specs, measured, probing_choice
        if not closed or not specs or m.backend.requires_tool_prefix or probing:
            return False
        specs, measured, probing_choice = None, None, refused
        ctx.ui.log(f"  {role} {why}; retrying with tool declarations removed.", verbose)
        return True

    def _checkpoint_text() -> str:
        """Prepare the work the server can't replay before allocating
        room to tool results. A later refusal can also require one."""
        nonlocal uncompacted_at
        if checkpointed == len(work):
            return ""
        ctx.ui.log(f"  {role}: carrying prior reasoning in the tool result "
                   "because the server cannot replay it.", verbose)
        text, outstanding = _compact_trace(ctx, role, "\n\n".join(work[checkpointed:]),
                                           "", verbose)
        note = f"\n\n<compaction-summary>\n{text}\n</compaction-summary>" if text else ""
        if outstanding:
            # A refusal probe can still succeed without losing the work.
            # Carry only readable text; the normal count below checks fit.
            uncompacted_at = len(work)
            ctx.ui.log(f"  {role}: carrying unsummarised work verbatim.", verbose)
            note += f"\n\n<prior-work>\n{outstanding}\n</prior-work>"
        return note

    def _attach_checkpoint(note: str) -> None:
        """Only the final, unsent result changes, even for parallel calls."""
        nonlocal checkpointed, last_result, measured
        if not note:
            return
        last_result += note
        messages[-1] = {**messages[-1], "content": last_result}
        checkpointed, measured = len(work), None
        messages[-1]["content"] += "\n\n" + (finish if closed else _room_line())

    def _task_without_tools() -> str:
        """The task for a fold or a continuation: no hints, with the tool
        results and what they led to (ToolSet.fold_notes: the agent's files)."""
        task = user_prompt
        if tool_notes:
            task += ("\n\n---\nResults of the tool calls you made:\n\n"
                     + "\n\n".join(tool_notes))
            notes = tools.fold_notes()
            if notes:
                task += "\n\n---\n" + notes
        return task

    def _tool_partial() -> Tuple[str, str, Dict[str, str]]:
        """A failed or overfull fold still has work for the reviser."""
        return "", "ceiling", {"summary": summary, "thinking": "\n\n".join(work),
                               "answer": ""}

    def _fold(why: str) -> None:
        nonlocal closed, specs, folded, probing, probing_choice, measured
        nonlocal summary, plain_task, fold_failed
        if COMPACT_ENABLED and len(work) == uncompacted_at:
            # Already tried compaction and the verbatim checkpoint could
            # not be used. Return the full original work instead of losing it.
            fold_failed = True
            return
        task = _task_without_tools()
        if work and not COMPACT_ENABLED:
            # The plain task may fit even if the tool conversation didn't.
            # Keep work for the partial if the ordinary room check fails.
            task += "\n\n<prior-work>\n" + "\n\n".join(work) + "\n</prior-work>"
        elif work:
            summary, outstanding = _compact_trace(ctx, role, "\n\n".join(work), "", verbose)
            if outstanding:
                # Hand off the covered prefix and the untouched suffix.
                work[:] = [outstanding]
                fold_failed = True
                return
            work.clear()
            task += f"\n\n<compaction-summary>\n{summary}\n</compaction-summary>"
        plain_task = task + "\n\n---\n" + finish
        messages[:] = [
            {"role": "system", "content": base_system},
            {"role": "user", "content": plain_task},
        ]
        traces.clear()
        closed, specs, measured = True, None, None
        folded = True
        probing, probing_choice = False, None
        ctx.ui.log(f"  {role} {why}; asking in one plain message with its "
            f"{len(tool_notes)} tool result(s) written in.", verbose)

    def _run(name: str, arguments: Any, call_id: str | None = None,
             *, remaining: int = 1) -> None:
        """Run once, budgeting for the assistant turn and earlier results
        in the round. Keep the last result without its temporary room line."""
        nonlocal last_result
        cancel_mod.check(ctx.loop.cancel)
        result = tools.run(name, arguments, budget=_result_budget(remaining))
        shown = arguments if isinstance(arguments, str) else json.dumps(arguments)
        ctx.ui.log(f"  {role} called {name}({shown[:200]})", verbose)
        tool_notes.append(f"{name}({shown}) returned:\n{result}")
        if call_id is not None:
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": result})
        else:
            messages.append({"role": "user", "content": f"Result of {name}:\n{result}"})
        last_result = messages[-1]["content"]
        messages[-1]["content"] += "\n\n" + _room_line()

    attempt = 0
    while settings_mod.below(attempt, ctx.settings.llm_max_retries):
        if not closed and not settings_mod.below(rounds, max_rounds):
            _close(f"has used its {max_rounds} rounds of lookups")
        choice = "none" if closed and specs else None
        if fold_failed:
            ctx.ui.log(f"  {role}: could not preserve the tool reasoning; "
                       "returning the partial work.", verbose)
            return _tool_partial()
        replay_field, replay_mode, replay = _replay()
        options = dict(base_options)
        if replay is None:
            # A refusal or change of history shape can first reveal loss
            # after the tools ran. Never run them again for a retry.
            _attach_checkpoint(_checkpoint_text())
            if ignore_reasoning:
                options["ignore_reasoning"] = True
        else:
            options.update(replay)
        outgoing = _outgoing()
        if withdrawal_notes and not folded and replay is not None:
            # No assistant turn for a late call (it has no result). Its
            # readable work still belongs on the retry. When replay is
            # unavailable the checkpoint already included it with the rest.
            note = f"\n\n<prior-work>\n{withdrawal_notes}\n</prior-work>"
            outgoing = [*outgoing[:-1], {**outgoing[-1],
                        "content": last_result + note + "\n\n" + finish}]
        # As much room as the budget has left, recomputed for this prompt:
        # the prompt differs every iteration and every role — and grows
        # with each tool round — and there is no point asking for more than
        # the budget holds or less than it does. The server counts the
        # prompt exactly, tools field included, where it can; that count
        # is then what _used builds on until the conversation is reshaped.
        counted = m.backend.count_tokens(outgoing, specs, cancel=ctx.loop.cancel,
                                         options=options, tool_choice=choice)
        if counted is not None:
            measured = (counted, len(outgoing))
        room = _room(_used(outgoing), ctx_budget)
        if not closed and _no_lookup_room(room):
            _close(f"has reached the reply's reserve (~{room:,} tokens left)")
            continue
        if room < COMPACT_MIN_ROOM:
            if tool_notes and not folded:
                _fold(f"left only ~{room:,} tokens for its answer")
                continue
            # Never a request for (next to) nothing: a server refuses
            # max_tokens 0, and a thinking model cannot answer in less.
            ctx.ui.log(f"  {role}: the prompt leaves only ~{room:,} tokens of the "
                f"{ctx_budget:,}-token window for the reply; not sending it.",
                verbose)
            if folded and (summary or work):
                # The task itself fitted. Treat an overfull fold like an
                # overfull continuation: hand the work on to the reviser.
                return _tool_partial()
            return "", "too_large", None
        options["num_predict"] = room
        try:
            reply = _chat(ctx, m, outgoing, think=True, schema=None,
                          options=options, tools=specs, tool_choice=choice)
        except llm.ToolsUnsupported as e:
            # The server takes no native tools: the JSON protocol from here
            # on, for this call and every later one. Not an attempt spent.
            if _withdraw("could not disable native tools", refused=True):
                continue
            if tool_notes:
                # Never mix native history with the JSON protocol.
                _fold("lost native tool support")
                continue
            _disable_native_tools(ctx, m, str(e), verbose)
            native, specs, measured = False, None, None
            system_prompt = base_system + "\n\n" + tools.json_protocol()
            messages[0] = {"role": "system", "content": system_prompt}
            continue
        except llm.ContextLengthError as e:
            # The server's count can exceed our estimate even after _chat's
            # budget retry. Compact the history, not a misconfigured window.
            if not tool_notes or e.server_limit < int(ctx_budget * COMPACT_THRESHOLD):
                raise
            if folded:
                if (summary or work) and e.prompt_tokens is not None:
                    left = e.server_limit - e.prompt_tokens - _RETRY_MARGIN_TOKENS
                    if left < COMPACT_MIN_ROOM:
                        return _tool_partial()
                raise
            _fold("exceeded the server's window with its tool history")
            continue
        except llm.RequestRejected as e:
            if folded or not tool_notes:
                raise llm.TerminalError.from_rejection(e) from None
            why = f"conversation was refused (HTTP {e.status})"
            said = f"{e.param or ''} {e} {e.body}".lower()
            choice_refused = "tool_choice" in said
            if replay and m.backend.reject_replay_options(
                    e, replay_field, replay_mode, m.spec.effort, replay):
                measured, probing_choice = None, None
                ctx.ui.log(f"  {m.label()} rejected its template override for "
                           f"{replay_mode} turns; checkpointing instead.", verbose)
            elif (echo and traces and not m.backend.requires_reasoning
                  and not choice_refused and m.backend.refuses_reasoning(
                      e, {k for trace in traces.values() for k in trace})):
                echo, probing, measured = False, True, None
                probing_choice = None
                ctx.ui.log(f"  {role} {why}; retrying without its reasoning "
                           f"fields.", verbose)
            elif not _withdraw(why, refused=True if choice_refused else None):
                _fold(why)
            continue
        except llm.TransientError as e:
            # No answer, or "later" (408, 409, 429, 5xx, 529): worth a
            # retry after a pause. Retries spent on these leave the call
            # "unavailable" — waited out (_reason_until_answered) or failed
            # over, never charged to the model as a bad reply. A refusal by
            # the model's open breaker (llm/limits.py) was never sent: the
            # call is unavailable now, with no retries spent on it.
            if getattr(e, "from_breaker", False):
                ctx.ui.log(f"  {role}: {e}", verbose)
                return "", "unavailable", None
            if e.status == 500 and "tool_choice" in f"{e} {e.body}".lower():
                if _withdraw("server failed to disable tools", refused=True):
                    continue
            attempt += 1
            ctx.ui.log(f"  {role} transport error (attempt {attempt}): {e}", verbose)
            if not settings_mod.below(attempt, ctx.settings.llm_max_retries):
                return "", "unavailable", None
            _retry_pause(ctx, attempt, e, role, verbose)
            continue

        prompt_tokens = reply.usage.get("prompt_tokens")
        if isinstance(prompt_tokens, int) and prompt_tokens > 0:
            measured = (prompt_tokens, len(outgoing))
        content = reply.content or ""
        thinking = reply.thinking or ""
        content, thinking = _split_inline_thinking(content, thinking)
        hit_ceiling = reply.truncated
        json_call = (tools.parse_json_call(content)
                     if tools and not native and not hit_ceiling else None)
        calling = (native and bool(reply.tool_calls)) or json_call is not None
        if probing_choice is not None and not hit_ceiling and not calling and content.strip():
            if m.learn_withdrawal(explicit=probing_choice):
                ctx.ui.log(f"{m.label()} could not answer with tool_choice=none; withdrawing "
                           "declarations on closure for the rest of the run.", verbose)
        if (probing and not hit_ceiling and not (calling and closed)
                and (calling or content.strip())):
            probing = False
            if m.learn("echo_reasoning", False):
                ctx.ui.log(f"{m.label()} accepted its tool conversation without "
                           f"reasoning fields; omitting them for the rest of "
                           f"the run.", verbose)

        if calling and not hit_ceiling:
            before = len(work)
            if thinking.strip():
                work.append(thinking)
            if native and content.strip():
                work.append(content)
            if closed:
                # Never execute a late call, or mistake it for an answer.
                if _withdraw("kept calling closed tools", refused=False):
                    withdrawal_notes = "\n\n".join(work[before:])
                    continue
                if tool_notes and not folded:
                    _fold("kept calling closed tools")
                else:
                    attempt += 1
                    ctx.ui.log(f"  {role} asked for a closed tool (attempt {attempt}); "
                               "ignoring the call.", verbose)
                    # A plain task (folded, or tools closed before turn one).
                    # Never append a tool call without a matching result.
                    messages[-1] = {"role": "user", "content": (
                        plain_task + f"\n\nYour last reply requested an unavailable tool "
                        f"(attempt {attempt}). Make no more tool calls. Give your answer "
                        "now in the format asked for.")}
                    measured = None
                continue
            rounds += 1
            if reply.reasoning_field:
                traces[len(messages)] = reply.reasoning_field
            _, _, replay = _replay()
            note = _checkpoint_text() if replay is None else ""
            if note:
                # Count the prepared text on the reasoning model, which
                # need not share the compactor's tokenizer or context size.
                checkpoint_cost = _prompt_tokens(
                    m, [{"role": "user", "content": note}], cancel=ctx.loop.cancel)
            # Parse the stripped text, but replay the original: a server
            # without a reasoning parser leaves <think> inline in content.
            turn: dict[str, Any] = {"role": "assistant",
                                    "content": reply.content or ""}
            messages.append(turn)
            if json_call is not None:
                _run(*json_call)
            else:
                turn["tool_calls"] = [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": c.arguments}}
                    for c in reply.tool_calls
                ]
                for i, c in enumerate(reply.tool_calls):
                    _run(c.name, c.arguments, c.id, remaining=len(reply.tool_calls) - i)
            checkpoint_cost = 0
            _attach_checkpoint(note)
            continue

        if content.strip() and not hit_ceiling:
            return content.strip(), "", None

        if hit_ceiling:
            spent = (reply.usage.get("completion_tokens")
                     or (len(thinking) + len(content)) // 4)
            ctx.ui.log(
                f"  {role} hit the context wall "
                f"(ctx_budget={options['ctx_budget']}, generated {spent} tokens, "
                f"~{len(thinking) // 4} of them thinking).",
                verbose,
            )
            # A pi-style compaction rescue, when there is something to
            # resume from: the trace gets summarised, the answer-so-far
            # is kept verbatim, and the model is asked to finish from the
            # cut. The rescue is bounded by llm.max_compaction_passes passes;
            # if the work is still unfinished then, its partial state is
            # returned so the proof loop can hand it to the reviser. The
            # continuation offers no tools; what was looked up rides along
            # in the task.
            partial: Optional[Dict[str, str]] = None
            if work:
                thinking = "\n\n".join([*work, thinking])
            if not COMPACT_ENABLED:
                partial = {"summary": summary, "thinking": thinking, "answer": content}
            elif thinking.strip() or content.strip() or summary:
                task = _task_without_tools()
                if tool_notes or not closed:
                    task += ("\n\n---\nThe tools are closed now: make no more tool "
                             "calls, and finish with what you have.")
                resumed, partial = _resume_compacted(
                    ctx, role, base_system, task, thinking, content, verbose,
                    summary=summary,
                )
                if resumed:
                    ctx.ui.log(f"  {role} completed after compaction + "
                        f"continuation.", verbose)
                    return resumed, "", None
            return "", "ceiling", partial

        if thinking.strip() and tool_notes and not folded:
            work.append(thinking)
        if _withdraw("returned empty content with tools disabled", refused=False):
            withdrawal_notes = thinking.strip()
            continue
        attempt += 1
        if (tool_notes and not folded
                and settings_mod.below(attempt, ctx.settings.llm_max_retries)):
            # An empty reply does not establish a field incompatibility.
            _fold(f"returned empty content (attempt {attempt})")
        else:
            ctx.ui.log(f"  {role} returned empty content (attempt {attempt}).", verbose)

    # Empty replies or repeated late calls exhausted the attempts.
    return "", "", None


def extract(
    ctx,
    instruction: str,
    source_text: str,
    schema: Dict[str, Any],
    role: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Stage 2: convert stage-1 prose into schema-conformant JSON.

    Ask the backend to disable thinking where supported. On llama.cpp,
    thinking can void the grammar; even without a grammar this stage only
    copies the answer, it does not do new mathematics.

    The call goes to the model the extract stage is routed to, role's by
    default (llm/routing.py). With --with-fallback it is sent once more to
    the fallback when that model refuses it for good (llm.TerminalError)
    or never answered; an extraction records nothing, so it needs no
    restart of anything.
    """
    m = _stage_model(ctx, "extract", role)
    try:
        result, answered = _extract(ctx, m, instruction, source_text, schema,
                                    role, verbose)
    except llm.TerminalError as e:
        fallback = _fallback_for(ctx, m)
        if fallback is None:
            raise
        why = ("its quota is used up" if e.kind == "quota"
               else "it refused the call") + f" ({e})"
    else:
        fallback = None if answered else _fallback_for(ctx, m)
        if fallback is None:
            return result
        why = "it did not answer through its retries"
    ctx.ui.log(f"  {role} extraction: {m.label()} cannot serve it ({why}); "
               f"sending it to the fallback, {fallback.label()}.", verbose)
    # The source fitted the extraction model's window, not necessarily the
    # fallback's: one that leaves no room for the copy is not sent.
    room = _headroom(fallback, [{"role": "user", "content": source_text}],
                     cancel=ctx.loop.cancel, think=False)
    if room < COMPACT_MIN_ROOM:
        ctx.ui.log(f"  {role} extraction: the text leaves only ~{room} tokens "
                   f"of {fallback.label()}'s window; not sending it.", verbose)
        return {}
    return _extract(ctx, fallback, instruction, source_text, schema, role,
                    verbose)[0]


# Words a server's refusal of a structured-output request is likely to
# use (OpenAI: "Invalid schema for response_format 'reply': ...").
_SCHEMA_WORDS = ("response_format", "json_object", "schema", "additionalproperties")


def _prompt_only(messages: List[Dict[str, Any]], schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Put the schema in the prompt for both JSON-object and plain mode."""
    return [
        {
            "role": "system",
            "content": messages[0]["content"]
            + " Respond with ONLY a JSON object matching this schema, "
            "no fences, no commentary: " + json.dumps(schema),
        },
    ] + messages[1:]


def _extract(
    ctx, m: "llm.Model", instruction: str, source_text: str,
    schema: Dict[str, Any], role: str, verbose: bool,
) -> Tuple[Dict[str, Any], bool]:
    """extract() on m: (the object, whether the server ever answered)."""
    answered = False
    system = (
        "You convert a mathematician's written work into JSON. Copy the "
        "content faithfully: do not add claims, do not evaluate the "
        "mathematics, do not summarise beyond what is asked. "
        f"{instruction}"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": source_text},
    ]

    def format_mode() -> str:
        if not m.schema_mode_broken:
            return "json_schema"
        if m.backend.supports_json_object and not m.json_object_broken:
            return "json_object"
        return "prompt"

    def downgrade(mode: str, why: str) -> None:
        flag = "schema_mode_broken" if mode == "json_schema" else "json_object_broken"
        if m.learn(flag, True):
            ctx.ui.log(f"  {role} extraction: {m.label()} {why} with {mode}; "
                       f"using {format_mode()} for the rest of the run.", verbose)

    for attempt in settings_mod.counts(ctx.settings.llm_max_retries, start=1):
        content: Optional[str] = None
        try:
            # Refused extras and empty structured formats each drop one
            # option, without spending the retry for the eventual prompt.
            # Recount when the schema moves into the instructions.
            while True:
                mode = format_mode()
                use_schema = mode == "json_schema"
                call_messages = messages if use_schema else _prompt_only(messages, schema)
                options = _call_options(m, think=False)
                if mode == "json_object":
                    options["json_object"] = True
                greedy = m.backend.accepts_sampling and not m.greedy_refused
                if greedy:
                    options.update(_GREEDY_OPTIONS)
                room = _headroom(m, call_messages, cancel=ctx.loop.cancel, think=False)
                if room < COMPACT_MIN_ROOM:
                    ctx.ui.log(f"  {role} extraction: the text leaves only ~{room} "
                               f"tokens of {m.label()}'s window; not sending it.", verbose)
                    return {}, True
                options["num_predict"] = room
                try:
                    reply = _chat(ctx, m, call_messages, think=False,
                                  schema=schema if use_schema else None, options=options)
                    answered = True
                    if mode != "prompt" and not (reply.content or "").strip():
                        downgrade(mode, "returned empty content")
                        continue
                    break
                except llm.RequestRejected as e:
                    said = f"{e.param} {e.code} {e} {e.body}".lower()
                    names_format = any(w in said for w in _SCHEMA_WORDS)
                    if mode != "prompt" and (names_format or not greedy):
                        downgrade(mode, f"refused the request (HTTP {e.status})")
                    elif greedy:
                        if m.learn("greedy_refused", True):
                            ctx.ui.log(f"  {role} extraction: {m.label()} refused the "
                                       f"request (HTTP {e.status}); omitting greedy "
                                       "sampling for the rest of the run.", verbose)
                    else:
                        raise llm.TerminalError.from_rejection(e) from None
            content = reply.content or ""
            if reply.truncated:
                ctx.ui.log(f"  {role} extraction hit the token ceiling.", verbose)

            parsed = _loads(clean_json_text(
                content, expect=schema.get("required")))
            if not isinstance(parsed, dict):
                # A bare value (a string, a list of strings) is no answer
                # to an object schema; every caller reads the result with
                # .get. Same as a failed extraction: nothing usable.
                ctx.ui.log(
                    f"  {role} extraction returned a JSON "
                    f"{type(parsed).__name__}, not an object; treating it "
                    f"as no answer.",
                    verbose,
                )
                return {}, True
            required = [k for k in schema.get("required") or ()]
            if required and not any(k in parsed for k in required):
                # An object, but not the answer: none of the fields asked
                # for. Asked again, like an unreadable reply.
                ctx.ui.log(f"  {role} extraction returned an object without "
                           f"the fields asked for (attempt {attempt}).", verbose)
                messages = messages[:2] + [
                    {"role": "assistant", "content": content[:1500]},
                    {"role": "user", "content": (
                        f"That object has none of the fields asked for "
                        f"({', '.join(required)}). Reply with ONLY the JSON "
                        f"object, with those fields, no fences and no "
                        f"commentary.")},
                ]
                continue
            return parsed, True
        except (llm.TransientError, KeyError, TypeError) as e:
            ctx.ui.log(f"  {role} extraction transport error (attempt {attempt}): {e}", verbose)
            if getattr(e, "from_breaker", False):
                break       # not sent: the model is held off (llm/limits.py)
            if settings_mod.below(attempt, ctx.settings.llm_max_retries):
                _retry_pause(ctx, attempt, e, f"{role} extraction", verbose)
        except json.JSONDecodeError as e:
            ctx.ui.log(f"  {role} extraction parse error (attempt {attempt}): {e}", verbose)
            if content is not None:
                ctx.ui.log(f"     raw ({len(content)} chars) head: {content[:200]!r}", verbose)
            if content is not None and content.strip():
                messages = messages[:2] + [
                    {"role": "assistant", "content": content[:1500]},
                    {
                        "role": "user",
                        "content": (
                            f"That was not valid JSON ({e}). Reply with ONLY the "
                            "JSON object, no fences and no commentary."
                        ),
                    },
                ]

    ctx.ui.log(f"  {role} extraction failed after all retries.", verbose)
    return {}, answered


def _wait_for_server(ctx, role: str, should_stop, verbose: bool) -> bool:
    """Wait SERVER_WAIT_SECONDS after a call the server never answered.
    True when the caller should retry, False when should_stop fired
    during the wait (the engine then returns its published round as
    stopped). A cancelled thread stops waiting at once (Cancelled).
    Logged unconditionally: a stalled run must say why."""
    ctx.ui.log(
        f"The server did not answer the {role}; this round is not "
        f"counted. Retrying in {SERVER_WAIT_SECONDS}s (Ctrl-C stops the "
        f"run, and a re-run resumes this round)."
    )
    ctx.status(event=f"server unreachable; retrying the {role_label(role)}")
    deadline = time.monotonic() + SERVER_WAIT_SECONDS
    while time.monotonic() < deadline:
        if should_stop is not None and should_stop():
            return False
        cancel_mod.sleep(ctx.loop.cancel, 1)
    return True


def _reason_until_answered(ctx, should_stop, verbose: bool, *args, **kwargs):
    """reason(), retried while the server is unreachable: its result once
    the server answers, or None when should_stop fired while waiting. A
    "too_large" result is returned at once: it was never sent, so there is
    no outage to wait out."""
    role = args[2]
    while True:
        result = reason(ctx, *args, verbose=verbose, **kwargs)
        if result[1] != "unavailable":
            return result
        if not _wait_for_server(ctx, role, should_stop, verbose):
            return None
