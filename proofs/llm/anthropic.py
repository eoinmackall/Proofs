"""The Anthropic Messages API transport: a Backend (llm/base.py) for Claude,
spoken over plain HTTP (transport.py), as openai_compat.py speaks its own.

Selected with backend "anthropic" (a model's llm.models entry, or
--backend anthropic); the host defaults to https://api.anthropic.com, the
base URL Anthropic documents. The messages and models routes are under
<host>/v1; a host already ending in /v1 is taken as that base itself. The
loops build OpenAI-style messages and options for every backend; this
module translates them, and back:

  * the system message becomes the top-level `system`, one text block with
    a cache breakpoint: an agent's system prompt is the same on every call
    of its role, so a repeated role reads it from the cache. A call that
    offers tools — a conversation that grows round by round — also gets
    the automatic breakpoint on its tail; a one-shot call does not, since
    there it would only pay the write premium on bytes never read back.
  * an assistant turn with tool calls becomes text and tool_use blocks, or,
    when the reply carried thinking, its original content verbatim
    (ANTHROPIC_CONTENT_KEY): thinking blocks go back unchanged with their
    tool calls, as the API requires, even on a retry.
  * tool results become tool_result blocks, consecutive ones in one user
    message.
  * a schema call (extract()) sends output_config.format with the schema
    made strict (additionalProperties false on every object), and no
    thinking request; a reasoning call (think truthy) asks for adaptive
    thinking with a summarized display, so the context-wall rescue has a
    trace to compact.

A configured effort (llm.models.NAME.effort, or --effort) goes in
output_config.effort on reasoning calls; the probe reads which levels the model
takes, and a level it does not take is refused before the first call.

No sampling field is ever sent: on API version 2026-10-21 temperature,
top_p and top_k are refused on every model (routing.py refuses a
temperature on an anthropic model before a call is made). max_tokens is
the loops' num_predict, held to the model's output cap.

The probe reads GET /v1/models/{model}: the context window
(max_input_tokens), the output cap (max_tokens) and whether the model takes
adaptive thinking and structured outputs. A rejected key or an unknown
model is reported there, before a token is spent. Where the probe could
not read them, adaptive thinking and structured outputs are assumed (every
current model takes both), and a max_tokens the API refuses as above the
cap teaches the cap and is sent again.

Every call is streamed (transport.stream): the reply is rebuilt from its
events — text, thinking with its signature, redacted thinking, tool_use
input from its JSON fragments — into the same content blocks a single
response would carry, so a tool-call turn sends them back unchanged. A
prompt's size is counted by POST /v1/messages/count_tokens, over the same
translated system, messages and tools a call sends (count_tokens); the
probe checks that the route answers.

Errors are classified by the API's structured fields first (the status,
error.type, error.details.error_code), and by message wording only where
the API gives nothing better: a context-length refusal's numbers, and the
output cap a too-large max_tokens names.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

from . import transport
from .base import (
    ANTHROPIC_CONTENT_KEY, Backend, ContextLengthError, LLMError, Profile,
    QuotaExhausted, Reply, RequestRejected, ToolCall, TransientError,
    prompt_chars,
)

DEFAULT_HOST = "https://api.anthropic.com"
# The API version every request names. 2026-10-21 refuses temperature,
# top_p and top_k on every model, which is why no sampling field is ever
# sent (accepts_sampling, and routing.py refusing a temperature).
API_VERSION = "2026-10-21"
# The stop reasons that mean the reply was cut off, not finished.
_TRUNCATED = ("max_tokens", "model_context_window_exceeded")
# The output cap assumed before the probe has read the real one, and when
# it could not: a refusal naming the real cap replaces it (chat()).
_FALLBACK_MAX_OUTPUT = 64000

# The API's context-length refusals, two wordings: (prompt tokens, limit).
_PROMPT_TOO_LONG_RE = re.compile(
    r"prompt is too long:\s*(\d+)\s*tokens\s*>\s*(\d+)", re.IGNORECASE)
_EXCEEDS_CONTEXT_RE = re.compile(
    r"exceed context limit:\s*(\d+)\s*\+\s*\d+\s*>\s*(\d+)", re.IGNORECASE)
# A max_tokens above the model's output cap: (asked, cap).
_MAX_TOKENS_RE = re.compile(r"max_tokens:\s*(\d+)\s*>\s*(\d+)", re.IGNORECASE)


def _error_message(r: "transport.Answer") -> str:
    """The error's message from the API's JSON body, else the raw text."""
    return transport.parse_error(r.text).message


# A mid-stream error event carries the error's type, not a status: the
# status the same error has as a response, for its class.
_TYPE_STATUS = {
    "invalid_request_error": 400, "authentication_error": 401,
    "billing_error": 402, "permission_error": 403, "not_found_error": 404,
    "request_too_large": 413, "rate_limit_error": 429, "api_error": 500,
    "timeout_error": 504, "overloaded_error": 529,
}


def strict_schema(schema: Any) -> Any:
    """schema with additionalProperties false on every object, as the
    API's structured outputs require; a schema that sets it already keeps
    its own value."""
    if isinstance(schema, list):
        return [strict_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: strict_schema(v) for k, v in schema.items()}
    if out.get("type") == "object" and "additionalProperties" not in out:
        out["additionalProperties"] = False
    return out


def _tool_specs(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OpenAI-style tool specs (a ToolSet's specs()) as the API's tools."""
    out = []
    for spec in tools:
        fn = spec.get("function") or spec
        out.append({
            "name": fn["name"],
            "description": fn.get("description") or "",
            "input_schema": fn.get("parameters") or {"type": "object",
                                                      "properties": {}},
        })
    return out


def _tool_input(arguments: Any) -> Dict[str, Any]:
    """A tool call's arguments, as the model wrote them, as tool_use input."""
    if isinstance(arguments, dict):
        return arguments
    try:
        value = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def translate(messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """The loops' OpenAI-style messages as (system, messages) for the
    Messages API (see the module docstring)."""
    system: List[str] = []
    out: List[Dict[str, Any]] = []

    def add(role: str, blocks: List[Dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for m in messages:
        role = m.get("role")
        content = m.get("content")
        text = content if isinstance(content, str) else ("" if content is None
                                                          else str(content))
        if role == "system":
            if text:
                system.append(text)
        elif role == "assistant":
            original = m.get(ANTHROPIC_CONTENT_KEY)
            if original:
                add("assistant", [dict(b) for b in original])
                continue
            blocks: List[Dict[str, Any]] = []
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                blocks.append({"type": "tool_use", "id": call.get("id"),
                               "name": fn.get("name"),
                               "input": _tool_input(fn.get("arguments"))})
            add("assistant", blocks)
        elif role == "tool":
            add("user", [{"type": "tool_result",
                          "tool_use_id": m.get("tool_call_id"),
                          "content": text or "(empty)"}])
        else:
            if text:
                add("user", [{"type": "text", "text": text}])
    return "\n\n".join(system), out


class AnthropicBackend(Backend):
    #: Never retry a tool turn with its signed thinking blocks stripped.
    requires_reasoning = True
    #: Tool definitions are part of the signed prefix; tool_choice is not.
    requires_tool_prefix = True
    #: No sampling fields: the API refuses them (module docstring).
    accepts_sampling = False

    def __init__(self, model: str, host: Optional[str] = None,
                 timeout: float = transport.READ_TIMEOUT,
                 api_key: Optional[str] = None,
                 connect_timeout: float = transport.CONNECT_TIMEOUT) -> None:
        super().__init__()
        self.model = model
        self.host = (host or DEFAULT_HOST).rstrip("/")
        # The versioned API base: the documented host plus /v1, or a host
        # given with its /v1 already.
        self.api = self.host if self.host.endswith("/v1") else self.host + "/v1"
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.api_key = api_key
        # The model id as one URL path segment (the models route).
        self._model_path = urllib.parse.quote(model, safe="")
        self._headers = {"anthropic-version": API_VERSION,
                         "content-type": "application/json"}
        if api_key:
            self._headers["x-api-key"] = api_key
        self.profile: Optional[Profile] = None
        self.served_model: Optional[str] = None
        # What the probe read (None: not known, and assumed).
        self.max_output: Optional[int] = None
        self.adaptive_thinking: Optional[bool] = None
        self.structured_outputs: Optional[bool] = None
        # The effort levels the model takes, by level (None: not probed).
        self.efforts: Optional[Dict[str, bool]] = None

    def recorded_model(self) -> str:
        """The model the API names: the Models API's id once probed, the
        latest reply's model field, else the request."""
        if self.profile is not None and self.profile.model_name:
            return self.profile.model_name
        return self.served_model or self.model

    def recorded_model_known(self) -> bool:
        return bool((self.profile is not None and self.profile.model_name)
                    or self.served_model)

    def probe(self) -> Profile:
        """GET /v1/models/{model}: the window, the output cap and the
        capabilities, and a check of the key and the model name. Anything
        but a 200 is fatal (Profile.error): no answer, a 401/403, a 404 —
        every call would fail the same way."""
        prof = Profile(name=self.model)
        try:
            r = transport.request("GET", f"{self.api}/models/{self._model_path}",
                                  headers=self._headers, read=30.0,
                                  connect=self.connect_timeout)
        except TransientError as e:
            prof.error = (f"cannot reach {self.api}/models ({e}): is "
                          f"{self.host} the API's base URL?")
            r = None
        if r is not None:
            if r.status in (401, 403):
                prof.error = (
                    f"API key rejected by {self.api}/models "
                    f"(HTTP {r.status}): {_error_message(r)[:200]}. Check "
                    f"the key (--api-key, or the variable the model's "
                    f"api_key_env names)."
                    if self.api_key else
                    f"{self.host} needs an API key (HTTP {r.status}): "
                    f"name its variable with api_key_env, or pass --api-key."
                )
            elif r.status == 404:
                prof.error = (
                    f"{self.host} has no model {self.model!r} (HTTP 404): "
                    f"check the model id."
                )
            elif 300 <= r.status < 400:
                prof.error = str(transport.redirect_error(
                    r.status, r.headers, f"{self.api}/models/{self._model_path}"))
            elif r.status == 200:
                try:
                    body = r.json()
                except ValueError:
                    body = {}
                self._read_model(body if isinstance(body, dict) else {}, prof)
            else:
                prof.error = (f"{self.api}/models/{self.model} answered HTTP "
                              f"{r.status}: {_error_message(r)[:200]}")
        self.seed_chars_per_token(prof.chars_per_token)
        self.profile = prof
        if prof.error is None and self.count_tokens(
                [{"role": "user", "content": "x"}], probing=True) is not None:
            prof.tokenizer = "anthropic"
        return prof

    def _read_model(self, body: Dict[str, Any], prof: Profile) -> None:
        prof.probe_ok = True
        prof.key_verified = bool(self.api_key)
        if isinstance(body.get("id"), str) and body["id"]:
            prof.model_name = body["id"]
        window = body.get("max_input_tokens")
        if isinstance(window, int) and window > 0:
            prof.context_limit = window
            prof.context_probed = True
        cap = body.get("max_tokens")
        if isinstance(cap, int) and cap > 0:
            self.max_output = cap
        caps = body.get("capabilities") or {}

        def supported(*path: str) -> Optional[bool]:
            node: Any = caps
            for key in path:
                if not isinstance(node, dict) or key not in node:
                    return None
                node = node[key]
            return bool(node.get("supported")) if isinstance(node, dict) else None

        self.adaptive_thinking = supported("thinking", "types", "adaptive")
        self.structured_outputs = supported("structured_outputs")
        if "effort" in caps:
            self.efforts = {
                level: bool(supported("effort")) and bool(supported("effort", level))
                for level in ("low", "medium", "high", "xhigh", "max")
            }

    def effort_error(self, effort: str) -> Optional[str]:
        if self.efforts is None or self.efforts.get(effort):
            return None
        taken = [level for level, ok in self.efforts.items() if ok]
        return (f"{self.model} takes no effort {effort!r} (it takes "
                f"{', '.join(taken) or 'no effort setting'})")

    def _payload(self, messages: List[Dict[str, Any]], think: Any,
                 schema: Optional[Dict[str, Any]],
                 options: Dict[str, Any],
                 tools: Optional[List[Dict[str, Any]]],
                 tool_choice: Optional[str]) -> Dict[str, Any]:
        system, converted = translate(messages)
        if schema is not None and self.structured_outputs is False:
            # No structured outputs on this model: the schema moves into
            # the prompt, as extract()'s own fallback does.
            system += ("\n\nRespond with ONLY a JSON object matching this "
                       "schema, no fences, no commentary: " + json.dumps(schema))
        cap = self.max_output or _FALLBACK_MAX_OUTPUT
        asked = options.get("num_predict")
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(1, min(int(asked), cap)) if asked else cap,
            "messages": converted,
        }
        if system:
            payload["system"] = [{"type": "text", "text": system,
                                  "cache_control": {"type": "ephemeral"}}]
        if think and schema is None and self.adaptive_thinking is not False:
            payload["thinking"] = {"type": "adaptive", "display": "summarized"}
        output_config: Dict[str, Any] = {}
        if schema is not None and self.structured_outputs is not False:
            output_config["format"] = {
                "type": "json_schema", "schema": strict_schema(schema)}
        if think and schema is None and options.get("effort"):
            output_config["effort"] = options["effort"]
        if output_config:
            payload["output_config"] = output_config
        if tools:
            payload["tools"] = _tool_specs(tools)
            if tool_choice in ("auto", "none"):
                payload["tool_choice"] = {"type": tool_choice}
            # A tool conversation grows by rounds: the automatic breakpoint
            # follows its tail, so each round reads the one before.
            payload["cache_control"] = {"type": "ephemeral"}
        return payload

    def count_tokens(self, messages: List[Dict[str, Any]],
                     tools: Optional[List[Dict[str, Any]]] = None,
                     cancel: Any = None, probing: bool = False, *,
                     think: bool = True, options: Optional[Dict[str, Any]] = None,
                     tool_choice: Optional[str] = None) -> Optional[int]:
        """The API's count of this prompt (POST /v1/messages/count_tokens),
        over the system, messages and tools a call sends; None when the
        probe found no count route, or this count failed (the caller
        estimates that one call instead). Counting is free, but has a rate
        limit of its own: a refused count is an estimated prompt, never a
        failed call."""
        if not probing and (self.profile is None
                            or self.profile.tokenizer != "anthropic"):
            return None
        system, converted = translate(messages)
        body: Dict[str, Any] = {"model": self.model, "messages": converted}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = _tool_specs(tools)
            if tool_choice:
                body["tool_choice"] = {"type": tool_choice}
        try:
            r = transport.request(
                "POST", f"{self.api}/messages/count_tokens",
                headers=self._headers, json_body=body,
                read=transport.SHORT_TIMEOUT, connect=self.connect_timeout,
                cancel=cancel)
            count = r.json().get("input_tokens") if r.status == 200 else None
        except (LLMError, ValueError, AttributeError):
            return None
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            return None
        if not probing:
            self.note_usage({"prompt_tokens": count}, prompt_chars(messages))
        return count

    def chat(self, messages: List[Dict[str, Any]], *, think: Any = None,
             schema: Optional[Dict[str, Any]] = None,
             options: Optional[Dict[str, Any]] = None,
             tools: Optional[List[Dict[str, Any]]] = None,
             tool_choice: Optional[str] = None,
             cancel: Any = None) -> Reply:
        """One Messages API call, streamed (see the module docstring). A
        prompt too long for the window raises ContextLengthError, a spent
        balance QuotaExhausted, and any other failure its LLMError class
        for the loops' retry and rescue."""
        payload = self._payload(messages, think, schema, dict(options or {}),
                                tools, tool_choice)
        payload["stream"] = True
        attempts = 2
        for attempt in range(attempts):
            try:
                acc = _Accumulator()
                _headers, ended = transport.stream(
                    f"{self.api}/messages", headers=self._headers,
                    json_body=payload, on_event=acc.feed, read=self.timeout,
                    connect=self.connect_timeout, cancel=cancel)
            except LLMError as e:
                refined = self._refine(e, payload)
                if refined is None and attempt < attempts - 1:
                    continue        # the output cap, learned: sent again
                raise refined or e
            break
        if not ended and acc.stop is None:
            raise TransientError("the reply's stream ended before it was "
                                 "finished")
        if acc.model:
            self.served_model = acc.model
        raw_usage = acc.usage
        prompt_tokens = sum(int(raw_usage.get(k) or 0) for k in (
            "input_tokens", "cache_read_input_tokens",
            "cache_creation_input_tokens"))
        usage = {**raw_usage, "prompt_tokens": prompt_tokens,
                 "completion_tokens": int(raw_usage.get("output_tokens") or 0),
                 # What the API's input-tokens-per-minute limit counts:
                 # cache reads do not (llm/limits.py).
                 "rate_tokens": (int(raw_usage.get("input_tokens") or 0)
                                 + int(raw_usage.get("cache_creation_input_tokens") or 0)
                                 + int(raw_usage.get("output_tokens") or 0))}
        self.note_usage(usage, prompt_chars(messages))
        return acc.reply(usage)

    def _refine(self, e: LLMError, payload: Dict[str, Any]) -> Optional[LLMError]:
        """The error a refusal really is (see the module docstring), or
        None when it taught the output cap and the call should be sent
        again (payload's max_tokens lowered to it)."""
        if e.status is None:
            return e
        body = transport.parse_error(e.body)
        message = body.message
        # A spent balance or spend limit: billing_error (402), the
        # spend-cap 429 (error.details.error_code
        # enforced_spend_limit_reached, no retry-after), or the 400 for a
        # credit balance too low. A rate-limit 429 is not one: it passes.
        if (e.status == 402 or body.type == "billing_error"
                or "enforced_spend_limit_reached" in (body.code, body.detail_code)
                or "enforced_spend_limit_reached" in e.body
                or "credit balance is too low" in message.lower()):
            if isinstance(e, QuotaExhausted):
                return e
            return QuotaExhausted(str(e), status=e.status,
                                  error_type=body.type, code=e.code,
                                  body=e.body)
        if not isinstance(e, RequestRejected):
            return e
        m = _MAX_TOKENS_RE.search(message)
        if m and 0 < int(m.group(2)) < payload["max_tokens"]:
            with self._lock:
                self.max_output = int(m.group(2))
            payload["max_tokens"] = int(m.group(2))
            return None
        m = (_PROMPT_TOO_LONG_RE.search(message)
             or _EXCEEDS_CONTEXT_RE.search(message))
        if m:
            return ContextLengthError(int(m.group(2)), int(m.group(1)),
                                      status=e.status, error_type=body.type,
                                      body=e.body)
        if "prompt is too long" in message.lower():
            return ContextLengthError(
                self.profile.context_limit if self.profile else 0,
                status=e.status, error_type=body.type, body=e.body)
        return e


# The field each kind of content delta extends.
_DELTA_FIELDS = {"text_delta": "text", "thinking_delta": "thinking",
                 "signature_delta": "signature", "input_json_delta": "input"}


class _Accumulator:
    """A streamed Messages API reply, event by event: its content blocks,
    rebuilt as a single response carries them; its stop reason; its usage
    (input counts from message_start, the running output count from each
    message_delta); and the model that answered."""

    def __init__(self) -> None:
        self.blocks: Dict[int, Dict[str, Any]] = {}
        # Each block's deltas by field ("text", "thinking", "signature",
        # "input"), joined once when the block ends (_finish): a long
        # thinking trace arrives in thousands of pieces.
        self.parts: Dict[int, Dict[str, List[str]]] = {}
        self.stop: Optional[str] = None
        self.usage: Dict[str, Any] = {}
        self.model: Optional[str] = None

    def feed(self, event: str, data: str) -> bool:
        try:
            ev = json.loads(data)
        except ValueError:
            return False
        if not isinstance(ev, dict):
            return False
        kind = ev.get("type") or event
        if kind == "json":
            kind = "message"
        if kind == "error":
            err = ev.get("error") or {}
            status = _TYPE_STATUS.get(str(err.get("type")), 500)
            raise transport.status_error(status, {}, data)
        if kind == "message_start":
            msg = ev.get("message") or {}
            self.model = msg.get("model") or self.model
            self.usage.update(msg.get("usage") or {})
        elif kind == "content_block_start":
            index = int(ev.get("index", len(self.blocks)))
            self.blocks[index] = dict(ev.get("content_block") or {})
            self.parts[index] = {}
        elif kind == "content_block_delta":
            index = int(ev.get("index", 0))
            self.blocks.setdefault(index, {"type": "text", "text": ""})
            parts = self.parts.setdefault(index, {})
            delta = ev.get("delta") or {}
            field = _DELTA_FIELDS.get(str(delta.get("type")))
            if field is not None:
                key = "partial_json" if field == "input" else field
                parts.setdefault(field, []).append(str(delta.get(key) or ""))
        elif kind == "content_block_stop":
            self._finish(int(ev.get("index", 0)))
        elif kind == "message_delta":
            delta = ev.get("delta") or {}
            if delta.get("stop_reason"):
                self.stop = delta["stop_reason"]
            self.usage.update({k: v for k, v in (ev.get("usage") or {}).items()
                               if v is not None})
        elif kind == "message_stop":
            for index in list(self.parts):
                self._finish(index)
            return True
        elif kind == "message":
            # A whole response in one body (a server that ignored stream).
            self.model = ev.get("model") or self.model
            self.usage.update(ev.get("usage") or {})
            self.stop = ev.get("stop_reason")
            for i, block in enumerate(ev.get("content") or []):
                self.blocks[i] = dict(block)
            return True
        return False

    def _finish(self, index: int) -> None:
        """Join a block's buffered deltas into its fields."""
        block = self.blocks.get(index)
        parts = self.parts.pop(index, None)
        if block is None or parts is None:
            return
        for field in ("text", "thinking", "signature"):
            if field in parts:
                block[field] = (block.get(field) or "") + "".join(parts[field])
        if block.get("type") in ("tool_use", "server_tool_use"):
            raw = "".join(parts.get("input") or [])
            if raw.strip():
                try:
                    block["input"] = json.loads(raw)
                except ValueError:
                    block["input"] = {}
            else:
                block.setdefault("input", {})

    def reply(self, usage: Dict[str, Any]) -> Reply:
        for index in list(self.parts):
            self._finish(index)
        blocks = [self.blocks[i] for i in sorted(self.blocks)]
        text: List[str] = []
        thinking: List[str] = []
        calls: List[ToolCall] = []
        has_thinking = False
        for b in blocks:
            kind = b.get("type")
            if kind == "text":
                text.append(b.get("text") or "")
            elif kind == "thinking":
                has_thinking = True
                thinking.append(b.get("thinking") or "")
            elif kind == "redacted_thinking":
                has_thinking = True
            elif kind == "tool_use":
                calls.append(ToolCall(id=str(b.get("id")),
                                      name=str(b.get("name")),
                                      arguments=json.dumps(b.get("input") or {})))
        return Reply(
            # A refusal's partial text is no answer: the loops see an empty
            # reply and retry, as for any other empty one.
            content="" if self.stop == "refusal" else "".join(text),
            thinking="\n\n".join(t for t in thinking if t),
            truncated=self.stop in _TRUNCATED,
            usage=usage,
            tool_calls=calls,
            # The whole content, in order, for a tool-call turn to send back
            # verbatim: its thinking blocks must go back unchanged.
            reasoning_field=({ANTHROPIC_CONTENT_KEY: blocks}
                             if has_thinking else {}),
        )
