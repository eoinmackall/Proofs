"""The interface every model server is spoken to through, and the types
that cross it.

The loops (loops/reasoning.py) never import an HTTP library, never build a
payload, and never know which model is loaded. They hold a Backend and call
a small surface:

    backend.probe() -> Profile            what the server is, read at startup
    backend.chat(messages, think=..., schema=..., options={...},
                 tools=..., tool_choice=..., cancel=...) -> Reply
    backend.recorded_model() -> str       the model certificates record
    backend.recorded_model_known()        whether that is read off the
                                          server yet, or only the request
    backend.count_tokens(messages, tools, cancel=..., think=..., options=...,
                         tool_choice=...)
                                          a prompt's exact size, counted by
                                          the server; None where it cannot
    backend.chars_per_token()             the running chars/token estimate
                                          chat() keeps, for sizing a prompt

Everything that differs between servers — which endpoint, which fields a
request may carry, how thinking is switched off, how a server says a
prompt is too long or that it takes no tools — lives behind it, in the
implementations: openai_compat.py (llama.cpp and the OpenAI-compatible
APIs) and anthropic.py (the Anthropic Messages API), both over the shared
HTTP layer (transport.py: pooled connections, split timeouts, streamed
replies, cancellation). The errors a caller acts on are the ones here
(LLMError and its subclasses: transient, rejected, terminal, and the
two rejections acted on by name, ContextLengthError and ToolsUnsupported).
cancel is a core.cancel.Cancel: set, the call in flight is abandoned and
core.cancel.Cancelled raised.
"""

from __future__ import annotations

import abc
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# The context budget a model runs with when none is configured
# (--ctx-budget, llm.models.NAME.ctx_budget): the most one call — prompt
# plus generation — may take, so the size of each loop's share of a
# server. The server's own window is only a ceiling on it (llm.connect):
# taking a shared server's whole window by default is not fair use, and a
# loop is expected to fill whatever it is offered.
DEFAULT_CTX_BUDGET = 65536


@dataclass
class Profile:
    """What we know about the loaded model. Probed where possible."""
    name: str
    # The file name of the model a llama-server has loaded, read off /props
    # by probe(). None on an endpoint with no /props. Kept apart from name,
    # which is what --model asked for: a llama-server ignores the request's
    # model field and answers with whatever it loaded.
    model_name: Optional[str] = None
    # The server's own per-request window in tokens (llama.cpp's per-slot
    # n_ctx, vLLM's max_model_len, the Anthropic Models API's window),
    # when context_probed; otherwise a placeholder nothing is clamped to.
    context_limit: int = DEFAULT_CTX_BUDGET
    probe_ok: bool = False         # False => everything below is a guess
    # Whether context_limit was read off the server rather than left at
    # its placeholder: the budget is clamped to a probed window only
    # (llm.connect).
    context_probed: bool = False
    # How the server counts a prompt's tokens exactly (count_tokens):
    # "vllm" (POST /tokenize with the chat messages), "llamacpp" (POST
    # /apply-template, then /tokenize), or None when it offers neither and
    # prompt sizes are estimated from characters.
    tokenizer: Optional[str] = None
    # Transport facts, set by probe(). is_llama_cpp decides the option set;
    # key_verified reports that a supplied API key was accepted, and error
    # why the server cannot serve this model at all (unreachable, a wrong
    # base URL, a key rejected or missing, an unknown model): every call
    # would fail the same way, so llm.connect stops the command on it.
    # probed_llama_cpp is what the /props probe found, is_llama_cpp that
    # reconciled with --backend — chat() reads only that.
    probed_llama_cpp: bool = False
    is_llama_cpp: bool = False
    key_verified: bool = False
    error: Optional[str] = None
    # Whether the server's model list names the requested model (None: not
    # checked — a llama-server serves whatever it loaded, whatever the
    # request names); a few of the names it does list, for the warning, and
    # how many it lists in all.
    model_listed: Optional[bool] = None
    listed: List[str] = field(default_factory=list)
    listed_count: int = 0
    # Calibration seed, not capability: how many characters of prompt text
    # one token of context roughly buys. probe() seeds the backend's running
    # estimate with it (Backend.chars_per_token), which note_usage() revises
    # from each call's real usage; the char-based budgets read that running
    # value, not this seed.
    chars_per_token: float = 4.0


# There is deliberately no per-model sampling table here. The sampler values
# a model's card recommends (top_k, top_p, ...) cannot be probed off the
# server, but rather than hardcode a handful we let a model run on its own
# card and defaults: the loops send no sampling field unless a model's entry
# sets its temperature (loops/reasoning.py, _call_options). num_predict is the same idea — a per-call budget sized by
# the workload (loops/reasoning.py), not a model property.


class LLMError(RuntimeError):
    """A model call that failed. Every error a backend raises for a call is
    one of the subclasses below, never a transport library's own, so the
    loops decide what to do by the class alone:

      TransientError   retrying can help: no answer (a refused connection,
                       a timeout, a dropped stream), or an answer that says
                       "later" — 408, 409, 429, 5xx, 529. RateLimited and
                       Overloaded are the two kinds a shared cooldown is
                       tripped by (llm/limits.py).
      RequestRejected  the server is up and refuses this request's shape
                       (400, 413, 422): change the request — the loops'
                       rescues — or give up; never wait for it.
      TerminalError    retrying cannot help: a key rejected (401/403), a
                       model or route unknown (404), a quota spent
                       (QuotaExhausted), a rejection nothing rescued. The
                       call fails over (--with-fallback) or the command
                       stops cleanly.
      ContextLengthError, ToolsUnsupported  two rejections the loops act
                       on by name.

    status is the HTTP status (None for no answer); error_type, code and
    param are the structured fields of the error body where the server
    gave them (OpenAI's error.code/param, the Anthropic API's error.type),
    which classification reads before any wording; body is the start of
    the raw body; retry_after the seconds the server asked to wait.
    model is the routing.Model whose server failed, set by the caller that
    knows it (loops/reasoning.py, _chat)."""

    def __init__(self, message: str, *, status: Optional[int] = None,
                 error_type: Optional[str] = None,
                 code: Optional[str] = None, param: Optional[str] = None,
                 body: str = "", retry_after: Optional[float] = None) -> None:
        super().__init__(message)
        self.status = status
        self.error_type = error_type
        self.code = code
        self.param = param
        self.body = body
        self.retry_after = retry_after
        self.model: Any = None


class TransientError(LLMError):
    """Worth retrying after a pause: no answer, or a 408, 409, 429, 5xx or
    529 (see LLMError). answered says whether the server answered at all:
    a refused connection or a timeout is an outage, a 429 is not."""

    @property
    def answered(self) -> bool:
        return self.status is not None


class RateLimited(TransientError):
    """429: a rate limit, which passes (a spent quota is QuotaExhausted)."""


class Overloaded(TransientError):
    """503 or 529: the server is busy; every caller should back off."""


class RequestRejected(LLMError):
    """400, 413 or 422: this request's shape is refused. The loops change
    it (a rescue) or raise TerminalError.from_rejection."""


class TerminalError(LLMError):
    """Retrying cannot help (see LLMError). kind names why, for the
    message: "auth" (401/403), "not_found" (404), "quota", "rejected" (a
    400/422 no rescue fixed), or "refused" (any other 4xx)."""

    kind = "refused"

    def __init__(self, message: str, *, kind: Optional[str] = None,
                 **fields: Any) -> None:
        super().__init__(message, **fields)
        if kind is not None:
            self.kind = kind

    @classmethod
    def from_rejection(cls, e: LLMError) -> "TerminalError":
        """A rejection no rescue fixed, as the terminal error it now is."""
        out = cls(str(e), kind="rejected", status=e.status,
                  error_type=e.error_type, code=e.code, param=e.param,
                  body=e.body)
        out.model = e.model
        return out


class QuotaExhausted(TerminalError):
    """The API refused a call because the account's quota, credit or spend
    limit is used up — not a rate limit, which passes: waiting does not
    bring this one back, so the call is not retried. The loops fail it
    over to the fallback model (--with-fallback) or stop the command."""

    kind = "quota"


class ContextLengthError(LLMError):
    """The server rejected a call: the prompt plus the requested generation
    outruns its context window.

    server_limit is the server's own number, parsed from its refusal;
    prompt_tokens is the prompt size the server reported, when it gave
    one. When the prompt fits with room to spare, the call is sent once
    more with a smaller generation budget (loops/reasoning.py, _chat): a
    prompt whose size was estimated can be a little larger than thought.
    Otherwise it is a configuration fact, not a transport hiccup: within a
    run the prompt only grows, so a call of this shape cannot succeed on
    retry, and the command stops with the setting that fixes it."""

    def __init__(self, server_limit: int,
                 prompt_tokens: Optional[int] = None, **fields: Any) -> None:
        self.server_limit = server_limit
        self.prompt_tokens = prompt_tokens
        super().__init__(
            f"server rejected the call: its context window is "
            f"{server_limit} tokens"
            + (f" but the prompt alone is {prompt_tokens} tokens"
               if prompt_tokens is not None else ""),
            **fields,
        )


@dataclass
class ToolCall:
    """One native tool call from a reply: its id (echoed back on the
    result), the tool's name, and the arguments as the model wrote them —
    a JSON string, parsed by the ToolSet that runs it."""
    id: str
    name: str
    arguments: str


# The keys a reply's reasoning trace can come under, in the order chat()
# reads them (see the note there).
REASONING_KEYS = ("reasoning_content", "reasoning")
# The key an Anthropic reply's whole content rides under on a tool-call turn
# (anthropic.py): its thinking blocks must go back unchanged.
ANTHROPIC_CONTENT_KEY = "anthropic_content"


def reasoning_chars(message: Dict[str, Any]) -> int:
    """The length of the reasoning trace a message carries back to the
    server with a tool-call turn: prompt text, so a prompt-size count
    must include it. 0 for every other message."""
    n = sum(len(str(message[k])) for k in REASONING_KEYS if message.get(k))
    for block in message.get(ANTHROPIC_CONTENT_KEY) or ():
        if isinstance(block, dict) and block.get("type") == "thinking":
            n += len(str(block.get("thinking") or ""))
    return n


@dataclass
class Reply:
    content: str
    thinking: str = ""
    truncated: bool = False
    usage: Dict[str, Any] = field(default_factory=dict)
    tool_calls: List[ToolCall] = field(default_factory=list)
    # The trace under the key the server sent it ({} when there was none),
    # for a tool-call turn to carry back unchanged (reason()).
    reasoning_field: Dict[str, Any] = field(default_factory=dict)


class ToolsUnsupported(LLMError):
    """The server refused a call because it carried `tools`: a llama-server
    launched without --jinja, or an endpoint without tool support. The
    caller switches to the JSON tool protocol (tools/base.py) and re-sends."""


class Backend(abc.ABC):
    """A model server. Subclasses implement probe, chat and recorded_model;
    the running chars/token estimate is kept here, per backend: chat()
    feeds every call's real usage to note_usage()."""

    #: The model name requests carry (--model).
    model: str
    #: Send a tool turn's reasoning back from the first round. A successful
    #: reply without it does not mean the model didn't need it.
    echoes_reasoning: bool = True
    #: Some protocols forbid retrying a tool turn without its reasoning.
    requires_reasoning: bool = False
    #: Native tools stay in the prompt with tool_choice="none" on closure.
    #: A signed prefix forbids even a compatibility retry without them.
    requires_tool_prefix: bool = False
    #: Can request a JSON object independently of schema enforcement.
    supports_json_object: bool = False
    #: Whether the API takes sampling fields at all (temperature,
    #: penalties): not the Anthropic API's current version, which refuses
    #: them on every model, so extract() sends it no greedy override.
    accepts_sampling: bool = True

    def __init__(self) -> None:
        self._chars_per_token = 4.0
        # Guards what calls on several threads learn about the server: the
        # running estimate, and each backend's learned request shape.
        self._lock = threading.Lock()

    @abc.abstractmethod
    def probe(self) -> Profile:
        """Read what can be read about the server before a run starts."""

    @abc.abstractmethod
    def chat(self, messages: List[Dict[str, Any]], *, think: Any = None,
             schema: Optional[Dict[str, Any]] = None,
             options: Optional[Dict[str, Any]] = None,
             tools: Optional[List[Dict[str, Any]]] = None,
             tool_choice: Optional[str] = None,
             cancel: Any = None) -> Reply:
        """One completion. tools is the OpenAI-style `tools` field (a
        ToolSet's specs()); a server that refuses tools raises
        ToolsUnsupported, a prompt too long for the server's window
        ContextLengthError, and every other failure an LLMError subclass.
        cancel (core.cancel.Cancel) abandons the call: Cancelled."""

    @abc.abstractmethod
    def recorded_model(self) -> str:
        """The name certificates and refutations record for the model that
        did the work."""

    @abc.abstractmethod
    def recorded_model_known(self) -> bool:
        """Whether recorded_model() names what the server runs, rather
        than falling back to the --model request before the server has
        said."""

    def effort_error(self, effort: str) -> Optional[str]:
        """Why the model does not take this effort level, as the probe
        read it; None when it does, or when nothing was probed."""
        return None

    def seed_chars_per_token(self, value: float) -> None:
        """Start the running estimate from a model's calibrated value."""
        with self._lock:
            self._chars_per_token = value

    def note_usage(self, usage: Dict[str, Any], prompt_chars: int) -> None:
        """Fold one call's token usage into the running chars/token
        estimate.

        The estimate starts at the calibrated chars_per_token and is only
        revised as real usage arrives, so a couple of large calls early in
        a run is enough for the compaction budget to be realistic for the
        rest of it."""
        prompt_tokens = usage.get("prompt_tokens") or 0
        if prompt_tokens and prompt_chars:
            ratio = prompt_chars / prompt_tokens
            if 0.5 <= ratio <= 8.0:     # reject anything that smells like a bug
                # exponential moving average toward the fresh measurement
                with self._lock:
                    self._chars_per_token = (0.8 * self._chars_per_token
                                             + 0.2 * ratio)

    def chars_per_token(self) -> float:
        """The running chars/token estimate: the profile's calibrated seed,
        revised by note_usage() as real usage arrives."""
        return self._chars_per_token

    def refuses_reasoning(self, error: RequestRejected, fields: set[str]) -> bool:
        """Whether this rejection explicitly disallows an echoed field."""
        return False

    def replay_options(self, field: str, mode: str, effort: Optional[str],
                       cancel: Any = None) -> Optional[Dict[str, Any]]:
        """Extra call options to render an assistant's reasoning field.
        mode is native, closed (tools declared but disabled), withdrawn
        or json. An inconclusive probe leaves the request alone ({});
        None means known loss: send a readable checkpoint instead."""
        return {}

    def reject_replay_options(self, error: RequestRejected, field: str, mode: str,
                              effort: Optional[str], options: Dict[str, Any]) -> bool:
        """Whether generation refused a replay override the renderer accepted.
        Remember it only for this backend and this replay shape."""
        return False

    def count_tokens(self, messages: List[Dict[str, Any]],
                     tools: Optional[List[Dict[str, Any]]] = None,
                     cancel: Any = None, *, think: bool = True,
                     options: Optional[Dict[str, Any]] = None,
                     tool_choice: Optional[str] = None) -> Optional[int]:
        """The server's own count of the prompt messages (and tools, the
        OpenAI-style field) make, chat template included: what a call's
        generation budget is sized from (loops/reasoning.py,
        _prompt_tokens). None when the server offers no count, or this one
        failed: the caller estimates instead (reasoning._estimate_tokens);
        cancel abandons it (Cancelled). A backend
        that counts also folds each count into the running estimate
        (note_usage), so what is still estimated converges on the truth."""
        return None


def prompt_chars(messages: List[Dict[str, Any]], *, ignore_reasoning: bool = False) -> int:
    """A prompt's size as the loops' estimator counts it
    (reasoning._estimate_tokens: content, tool calls, reasoning), not as
    the JSON sent — its escapes (a doubled backslash for every LaTeX
    command) would inflate the chars/token ratio and make every later
    prompt look smaller than it is. Exclude traces known to be ignored by
    the renderer, even when the protocol still carries them on the wire."""
    import json
    return sum(
        len(str(m.get("content") or ""))
        + (len(json.dumps(m["tool_calls"])) if m.get("tool_calls") else 0)
        + (0 if ignore_reasoning else reasoning_chars(m))
        for m in messages)
