"""The OpenAI-compatible transport, over the shared HTTP layer.

Everything model-specific has to live in exactly one of two places, in order
of preference:

  * A probe  — read off the server at startup, so it is correct for whatever
    is actually loaded, no matter what the alias is: the context ceiling
    and — on a llama-server — the file name of the model it has loaded,
    from /props. See probe(). Where there is no /props, the
    model that answered is read off each reply instead (recorded_model()).
  * Transport  — HOW to talk to the server. Real code. There is exactly one:
    the OpenAI-compatible chat/completions endpoint, under the base URL
    --host gives as is (http://localhost:8080/v1, https://api.openai.com/v1,
    https://generativelanguage.googleapis.com/v1beta/openai). llama.cpp's
    llama-server serves it locally; a hosted API (OpenAI, OpenRouter,
    DeepSeek, ...) serves it at its base URL. The same transport covers both.
    This module sends `Authorization: Bearer <key>` whenever an API key
    is supplied (--api-key). When a server exposes its template, the first
    replay of each history shape checks whether reasoning survives it.

The dialect of that endpoint — sampling fields and thinking controls —
is a probe decision by default
(/props answers => llama.cpp), overridable with --backend
{auto,llamacpp,openai} for the cases the probe can't see.

The thing to avoid is a third axis of `if model.startswith("qwen3.8")`
branches scattered through loops/reasoning.py. Everything genuinely
model-specific in here is probed; there is no hand-maintained model table, so
a model you have not seen before runs on its own card and its defaults.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from . import transport
from .base import (
    REASONING_KEYS, Backend, ContextLengthError, LLMError, Profile,
    QuotaExhausted, Reply, RequestRejected, ToolCall, ToolsUnsupported,
    TransientError, prompt_chars,
)


# Context-length refusals. Structured where the server says so — OpenAI's
# error.code "context_length_exceeded", llama.cpp's error.type
# "exceed_context_size_error" with n_ctx and n_prompt_tokens — and by the
# wording vLLM and the OpenAI-compatible APIs share otherwise. The body
# names the server's real window; a client that budgets above it gets this
# instead of a truncated reply.
_LIMIT_RE = re.compile(r"maximum context length is (\d+) tokens?", re.IGNORECASE)
_PROMPT_RES = (
    re.compile(r"resulted in (\d+) tokens", re.IGNORECASE),
    re.compile(r"your prompt contains (\d+) input tokens", re.IGNORECASE),
    re.compile(r"request has (\d+) input tokens", re.IGNORECASE),
    re.compile(r"\((\d+) in the messages", re.IGNORECASE),
)


# A budget above the model's output cap, as OpenAI ("max_tokens is too
# large: 100000. This model supports at most 16384 completion tokens"),
# DeepSeek ("the valid range of max_tokens is [1, 8192]") and others word
# it: the cap.
_OUTPUT_CAP_RES = (
    re.compile(r"supports at most (\d+) (?:completion|output) tokens", re.IGNORECASE),
    re.compile(r"valid range of max_(?:completion_)?tokens is \[\d+,\s*(\d+)\]", re.IGNORECASE),
    re.compile(r"max_(?:completion_)?tokens[^.]*?(?:must be (?:less than or equal to|at most|<=)|cannot exceed)\s*(\d+)", re.IGNORECASE),
)


def _output_cap(message: str) -> Optional[int]:
    """The output cap a refusal of a too-large budget names, else None."""
    for pattern in _OUTPUT_CAP_RES:
        m = pattern.search(message)
        if m is not None:
            return int(m.group(1))
    return None


def _int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _context_limit_from_error(text: str) -> Tuple[Optional[int], Optional[int]]:
    """(server_limit, prompt_tokens) out of a refusal's body; (None, None)
    when it is not a context-length refusal. prompt_tokens is None when
    the body does not give it."""
    body = transport.parse_error(text)
    extra = body.extra or {}
    if body.type == "exceed_context_size_error":
        return (_int(extra.get("n_ctx")) or 0,
                _int(extra.get("n_prompt_tokens")))
    m = _LIMIT_RE.search(body.message) or _LIMIT_RE.search(text)
    if m is None and body.code != "context_length_exceeded":
        return None, None
    prompt = None
    for pattern in _PROMPT_RES:
        p = pattern.search(body.message)
        if p is not None:
            prompt = int(p.group(1))
            break
    return (int(m.group(1)) if m is not None else 0), prompt


def _complaint(error: LLMError) -> str:
    """Some proxies put only a container (e.g. 'body') in param."""
    message = transport.parse_error(error.body).message or str(error)
    return f"{error.param or ''} {error.code or ''} {message}".lower()


def _refused_level(message: str, effort: str) -> bool:
    """A template rejected this value, not just an older /tokenize API
    complaining about the name of a field it does not support."""
    return bool(re.search(r"(?:unexpected|invalid|unsupported) reasoning[ _]effort"
                          rf"[\s:=]+['\"`]?{re.escape(effort)}\b", message, re.I))


def _named_controls(said: str, controls: dict) -> set[str]:
    """Only switches actually sent, including a template's inner keys."""
    names = {key for key in controls if re.search(rf"\b{key}\b", said)}
    if "reasoning_effort" in controls and re.search(r"\breasoning[ -]effort\b", said):
        names.add("reasoning_effort")
    if any(re.search(rf"\b{re.escape(key)}\b", said)
           for key in controls.get("chat_template_kwargs", {})):
        names.add("chat_template_kwargs")
    return names


# A validation error can point to the body or an assistant turn while
# naming the actual unsupported field only in the accompanying message.
_CONTAINER = re.compile(r"(?:(?:body|request)\.)?messages(?:\.?\[\d+\]|\.\d+)?|body|request")
_OTHER_OPTIONS = re.compile(
    r"\b(?:response_format|json_object|json_schema|schema|additionalproperties|"
    r"temperature|top_[kp]|min_p|\w+_penalty|stream_options|max_(?:completion_)?tokens)\b")


def _model_name_from_props(body: Dict[str, Any]) -> Optional[str]:
    """The file name of the model a llama-server has loaded, from /props.

    llama.cpp reports the loaded model's path (model_path); the file name of
    that is what gets recorded — not the alias it was launched with, which
    is what --model asks for. model_name / model_alias cover builds that
    report it under those keys instead."""
    path = body.get("model_path")
    if isinstance(path, str) and path:
        name = os.path.basename(path)
        if name:
            return name
    for key in ("model_name", "model_alias"):
        value = body.get(key)
        if isinstance(value, str) and value:
            return value
    return None


# The shapes a refusal of the `tools` field itself takes: llama-server's
# "tools param requires --jinja flag", and the hosted APIs' "does not
# support tools", "tools are not supported", "Unrecognized request argument
# supplied: tools", "Extra inputs are not permitted ... tools". An error that
# merely mentions a tool (tool_call_id, a role "tool" message) does not match.
_TOOLS_UNSUPPORTED_RE = re.compile(
    r"--jinja\b"
    r"|(?:does not|doesn't|do not|don't|not) support\w*\W+(?:\w+\W+){0,3}?"
    r"(?:tools|tool[ _-]?(?:use|call(?:ing|s)?)|function[ _-]?call(?:ing|s)?)"
    r"|\b(?:tools|tool[ _-]?(?:use|call(?:ing|s)?)|function[ _-]?call(?:ing|s)?)"
    r"\b[^.\n]{0,40}?\b(?:not supported|unsupported|not enabled|not available)"
    r"|(?:unrecognized|unknown|unexpected|extra)\W+(?:\w+\W+){0,4}?['\"]?tools\b",
    re.IGNORECASE,
)


class OpenAICompatibleBackend(Backend):
    supports_json_object = True

    # Option names the loops' option dicts use -> request fields, for a
    # llama.cpp server: the standard OpenAI fields *plus* its sampler
    # extensions (top_k, min_p, repeat_penalty), all accepted on /v1.
    _OPTION_MAP = {
        "num_predict": "max_tokens",
        "temperature": "temperature",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "top_p": "top_p",
        "top_k": "top_k",           # llama.cpp extension, accepted on /v1
        "min_p": "min_p",           # ditto
        "repeat_penalty": "repeat_penalty",
        "seed": "seed",
        # ctx_budget is never sent: it is this client's own budget, which
        # the loops spend by sizing num_predict (max_tokens) per call. The
        # server's window is its launch flag (-c, --max-model-len), read
        # by probe() as the ceiling.
    }

    # The standard OpenAI fields only, for a hosted API. The llama.cpp
    # extensions are dropped on purpose: a strict provider (OpenAI included)
    # answers 400 to an unrecognised sampling field, so top_k/min_p there
    # would break the call. Only keys in the chosen map are copied out of
    # `merged`, so the merged options are trimmed to what this endpoint
    # accepts, with no per-field check.
    _STD_OPTION_MAP = {
        "num_predict": "max_tokens",
        "temperature": "temperature",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "top_p": "top_p",
        "seed": "seed",
    }

    def __init__(self, model: str, host: str,
                 timeout: float = transport.READ_TIMEOUT,
                 api_key: Optional[str] = None,
                 backend: str = "auto",
                 connect_timeout: float = transport.CONNECT_TIMEOUT) -> None:
        if backend not in ("auto", "llamacpp", "openai"):
            raise ValueError(f"unknown backend {backend!r}: expected one of "
                             "auto, llamacpp, openai")
        self.model = model
        # The API's base URL, as given: chat/completions and models are
        # under it. /props is llama.cpp's own route, at the server's root,
        # which is the base without a final /v1.
        self.host = host.rstrip("/")
        self.root = (self.host[:-len("/v1")] if self.host.endswith("/v1")
                     else self.host)
        # The read timeout of a chat call (the longest silence in its
        # stream) and the connect timeout of every request.
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.api_key = api_key
        # The request shape, as the server has taught it (chat()): the
        # field that carries the generation budget — max_tokens, or
        # max_completion_tokens on an API that refuses it (OpenAI's
        # reasoning models) — and whether stream_options is taken.
        self.budget_field = "max_tokens"
        self.stream_options = True
        # The most tokens one reply may have (a model whose window is much
        # larger than its output, 128k and 16k say): learned from the
        # refusal of a budget above it, and every later budget held to it.
        self.max_output: Optional[int] = None
        # The dialect to speak. "auto" lets probe() decide from /props; the
        # other two override that decision for when the probe can't see the
        # real server (a proxy that eats /props in front of llama-server, a
        # provider that happens to serve one).
        self.backend = backend
        # Built once; every request — the /props and models probes and the
        # chat call itself — carries it. Empty when no key is supplied: a plain
        # local llama-server wants no Authorization header.
        self._headers = (
            {"Authorization": f"Bearer {api_key}"} if api_key else {}
        )
        super().__init__()
        self.profile: Optional[Profile] = None
        # This hosted protocol has no template endpoint. It requires the
        # trace with tools, and ignores it without them (DeepSeek's Thinking
        # Mode guide). This is a property of the API, not the model name.
        self._deepseek_api = urlsplit(self.host).hostname == "api.deepseek.com"
        self.requires_reasoning = self._deepseek_api
        # Each configured route has its own backend. Even identical model
        # names behind different providers need independent negotiation.
        self._replay: dict[tuple[str, str, Optional[str]], dict | None] = {}
        self._plain_refused: frozenset[str] = frozenset()
        self._tokenize_effort = "both"
        self._effort_rejected: set[str] = set()
        # The "model" field of the latest reply: on a hosted API, the model
        # that actually answered. See recorded_model().
        self.served_model: Optional[str] = None

    def recorded_model(self) -> str:
        """The name certificates and refutations record for the model that
        did the work.

        On a llama-server, the file name /props reports: the request's
        model field is ignored there, and the reply's model field is the
        server's --alias, which says nothing about the weights. Elsewhere,
        the model named in the latest reply, which is the model that
        answered — for a hosted API, the one --model selected, often with
        its version suffix. Before any reply, or when a server names
        nothing, the --model name is the best record there is."""
        if self.profile is not None and self.profile.model_name:
            return self.profile.model_name
        return self.served_model or self.model

    def recorded_model_known(self) -> bool:
        """Known once /props has named the file or a reply has named the
        model; before that, recorded_model() is only the --model request."""
        return bool((self.profile is not None and self.profile.model_name)
                    or self.served_model)

    def _is_llama_cpp(self) -> bool:
        """Full llama.cpp option set + thinking knobs, or standard OpenAI?

        probe() resolves this from /props, or from the forced --backend when
        one was given. Before a probe (profile None) it falls back to the
        request: only a forced "openai" is known to be not-llama.cpp; auto and
        llamacpp keep the primary transport's behaviour, the local
        llama-server's full option set.
        """
        if self.profile is None:
            return self.backend != "openai"
        return self.profile.is_llama_cpp

    def probe(self) -> Profile:
        """Read what we can about the server before a run starts.

        Two independent checks, because they answer different questions:

        * /props is llama.cpp's. If it answers, this is a llama-server and we
          get the real context ceiling and the file name of the model it
          has loaded. A hosted API has no
          /props, so its absence is not an error — it is the signature of
          "not llama.cpp", and we switch to the standard OpenAI option set and
          a default context limit.
        * models (under the base URL) is the universal OpenAI-compatible
          route, and every server answers it: it is the check that this
          base URL serves this model. Anything but a 200 is fatal (error):
          no answer (is the server up?), a 404 (the base URL is wrong —
          usually its version path, /v1, is missing), a 401/403 (the key is
          rejected, or one is needed). A 200 verifies a supplied key; its
          list says whether the model is served (a warning when not: a
          provider's list is not always complete), and on vLLM
          (max_model_len) or OpenRouter (context_length) the model's entry
          gives its real context window.

        The probe's measurements (context ceiling, loaded model) are kept
        either way — they describe the server that is actually there. What
        the probe decides is the dialect, and only when --backend is auto:
        an explicit backend wins over the probe, and a mismatch is flagged in
        describe() rather than silently obeyed.
        """
        prof = Profile(name=self.model)

        try:
            r = self._get(f"{self.root}/props")
            body = r.json() if r.status == 200 else None
        except (TransientError, ValueError):
            body = None
        if not isinstance(body, dict):
            body = None

        if body is not None:
            prof.probed_llama_cpp = True
            prof.context_probed = True
            gen = body.get("default_generation_settings") or {}
            n_ctx = gen.get("n_ctx") or body.get("n_ctx")
            if isinstance(n_ctx, int) and n_ctx > 0:
                prof.context_limit = n_ctx

            # The file name of the model the server has loaded
            # (Profile.model_name).
            prof.model_name = _model_name_from_props(body)
            caps = body.get("chat_template_caps")
            if isinstance(caps, dict):
                rejected = caps.get("reasoning_effort_rejected")
                if isinstance(rejected, list):
                    self._effort_rejected = {x for x in rejected if isinstance(x, str)}
            prof.probe_ok = True

        self._probe_models(prof)

        # Reconcile the dialect: auto takes whatever the probe found, the
        # other backends are taken on faith. describe() flags a mismatch.
        prof.is_llama_cpp = (
            prof.probed_llama_cpp if self.backend == "auto"
            else self.backend == "llamacpp"
        )
        if prof.error is None:
            prof.tokenizer = self._probe_tokenizer(prof.probed_llama_cpp)

        # Seed the running chars/token estimate from this model's calibrated
        # value; note_usage() revises it as real usage arrives this run.
        self.seed_chars_per_token(prof.chars_per_token)

        self.profile = prof
        return prof

    def effort_error(self, effort: str) -> Optional[str]:
        if self._is_llama_cpp() and effort != "none" and effort in self._effort_rejected:
            return f"the server's chat template rejects reasoning effort {effort!r}"
        if self.profile and self.profile.tokenizer == "vllm":
            # The tokenizer can surface a template's own list of accepted
            # levels. An unavailable or older count route is not a veto.
            body = {"model": self.model, "messages": [{"role": "user", "content": "x"}],
                    **self._thinking_fields(True, {"effort": effort})}
            try:
                r = self._vllm_tokenize(body, None)
            except LLMError:
                return None
            if r.status in (400, 422, 500):
                said = transport.parse_error(r.text).message
                if _refused_level(said, effort):
                    return f"the server rejected reasoning effort {effort!r}: {said[:250]}"
        return None

    def _get(self, url: str) -> "transport.Answer":
        return transport.request("GET", url, headers=self._headers,
                                 read=30.0, connect=self.connect_timeout)

    def _post(self, url: str, body: Any, cancel: Any) -> "transport.Answer":
        return transport.request("POST", url, headers=self._headers,
                                 json_body=body, read=self._COUNT_TIMEOUT,
                                 connect=self.connect_timeout, cancel=cancel)

    def _probe_models(self, prof: Profile) -> None:
        """The models route (see probe()): fatal unless it answers 200."""
        url = f"{self.host}/models"
        try:
            rm = self._get(url)
        except TransientError as e:
            prof.error = (f"cannot reach {url} ({e}): is the server up, and "
                          f"is {self.host} its base URL?")
            return
        if rm.status in (401, 403):
            prof.error = (
                f"API key rejected by {url} (HTTP {rm.status}). Check "
                f"the key (--api-key, or the variable the model's "
                f"api_key_env names) and that it matches {self.host}."
                if self.api_key else
                f"{url} needs an API key (HTTP {rm.status}): pass "
                f"--api-key, or name its variable with api_key_env."
            )
            return
        if rm.status == 404:
            prof.error = (
                f"{url} answered 404: {self.host} is not the API's base URL. "
                f"Give it with its version path, as the server's docs do: "
                f"http://localhost:8080/v1, https://api.openai.com/v1, "
                f"https://generativelanguage.googleapis.com/v1beta/openai."
            )
            return
        if 300 <= rm.status < 400:
            prof.error = str(transport.redirect_error(rm.status, rm.headers, url))
            return
        if rm.status != 200:
            prof.error = (f"{url} answered HTTP {rm.status}: "
                          f"{transport.parse_error(rm.text).message[:200]}")
            return
        prof.probe_ok = True
        prof.key_verified = bool(self.api_key)
        try:
            entries = [e for e in (rm.json().get("data") or [])
                       if isinstance(e, dict)]
        except (ValueError, AttributeError):
            entries = []
        ids = [str(e.get("id") or "") for e in entries]
        entry = next((e for e, i in zip(entries, ids)
                      if i == self.model or i.endswith("/" + self.model)), None)
        if prof.probed_llama_cpp or not ids:
            return
        prof.model_listed = entry is not None
        prof.listed = ids[:5]
        prof.listed_count = len(ids)
        window = entry and (entry.get("max_model_len")
                            or entry.get("context_length"))
        if isinstance(window, int) and window > 0:
            prof.context_limit = window
            prof.context_probed = True

    # Token counting: the server's own tokenizer and chat template, which
    # self-hosted servers expose and hosted APIs do not. Neither route
    # runs the model — it is a CPU-side lookup, tens to hundreds of ms
    # even for a full window — so a count before every call is cheap next
    # to the call it sizes.
    #
    #   vllm      POST <root>/tokenize with the chat messages (and tools):
    #             vLLM applies the chat template and answers {"count"}.
    #   llamacpp  POST <root>/apply-template with the messages (and tools)
    #             for the templated prompt, then POST <root>/tokenize
    #             with it as content: {"tokens": [...]}.
    _COUNT_TIMEOUT = 60

    def _probe_tokenizer(self, llama_cpp: bool) -> Optional[str]:
        """Which counting route the server answers (see above), tried on a
        one-message prompt; None when neither does."""
        probe = [{"role": "user", "content": "x"}]
        order = ("llamacpp", "vllm") if llama_cpp else ("vllm", "llamacpp")
        for route in order:
            if self._count(route, probe, None) is not None:
                return route
        return None

    def _thinking_fields(self, think: bool, options: dict,
                         omit: frozenset[str] = frozenset()) -> dict:
        """Use the same template controls for counting and generation.
        An explicit --effort none is not an optional stage hint."""
        effort = options.get("effort")
        refused = frozenset() if think else self._plain_refused | omit
        if think and effort != "none":
            fields = {"reasoning_effort": effort} if effort else {}
            if options.get("chat_template_kwargs"):
                fields["chat_template_kwargs"] = options["chat_template_kwargs"]
            return fields
        if self._deepseek_api:
            # Chat Completions (not the Responses API) has a separate
            # on/off switch; reasoning_effort selects the level only.
            fields = {"thinking": {"type": "disabled"}}
        elif self._is_llama_cpp():
            fields = {"reasoning_effort": "none",
                      "chat_template_kwargs": {"enable_thinking": False}}
        elif (self.profile and self.profile.tokenizer == "vllm"
              and "chat_template_kwargs" not in refused):
            # Some templates accept enable_thinking but reject the literal
            # effort "none". Do not send both to a template renderer.
            fields = {"chat_template_kwargs": {"enable_thinking": False}}
        else:
            fields = {"reasoning_effort": "none"}
        return {k: v for k, v in fields.items() if k not in refused}

    def _vllm_tokenize(self, body: dict, cancel: Any) -> transport.Answer:
        """Older /tokenize silently ignores top-level reasoning_effort;
        its chat route passes it through to the template. Mirror it there
        for counts only. Strict routes may accept just one representation.
        Never strip the other template switches to make a probe succeed."""
        url = f"{self.root}/tokenize"
        effort = body.get("reasoning_effort")
        if effort is None:
            return self._post(url, body, cancel)

        def send(shape: str) -> transport.Answer:
            request = dict(body)
            if shape != "top":
                request["chat_template_kwargs"] = {
                    **body.get("chat_template_kwargs", {}), "reasoning_effort": effort}
            if shape == "nested":
                del request["reasoning_effort"]
            return self._post(url, request, cancel)

        shape = self._tokenize_effort
        result = send(shape)
        if shape == "both" and result.status in (400, 422):
            error = transport.parse_error(result.text)
            said = f"{error.param or ''} {error.message}".lower()
            if _refused_level(said, effort):
                return result  # the template is refusing the level itself
            shapes = ("top", "nested") if "chat_template_kwargs" in said else ("nested", "top")
            for alternative in shapes:
                retry = send(alternative)
                if retry.status == 200:
                    try:
                        count = _int(retry.json().get("count"))
                    except (ValueError, AttributeError):
                        count = None
                    if count and count > 0:
                        with self._lock:
                            self._tokenize_effort = alternative
                        return retry
                    continue
                if _refused_level(transport.parse_error(retry.text).message, effort):
                    return retry
                if retry.status not in (400, 422):
                    return retry
        return result

    def _render(self, route: str, messages: list, tools: Optional[list],
                fields: dict, cancel: Any) -> str | int | None:
        """The rendered text (llama.cpp) or its token count (vLLM)."""
        body = {"messages": messages, **fields}
        if tools:
            body["tools"] = tools
        try:
            if route == "vllm":
                body.update(model=self.model, add_generation_prompt=True)
                r = self._vllm_tokenize(body, cancel)
                n = _int(r.json().get("count")) if r.status == 200 else None
                return n if n and n > 0 else None
            r = self._post(f"{self.root}/apply-template", body, cancel)
            prompt = r.json().get("prompt") if r.status == 200 else None
            return prompt if isinstance(prompt, str) and prompt else None
        except (LLMError, ValueError, AttributeError):
            return None

    def _count(self, route: str, messages: list, tools: Optional[list],
               cancel: Any = None, fields: Optional[dict] = None) -> Optional[int]:
        rendered = self._render(route, messages, tools, fields or {}, cancel)
        if not isinstance(rendered, str):
            return rendered
        try:
            r = self._post(f"{self.root}/tokenize", {"content": rendered}, cancel)
            tokens = r.json().get("tokens") if r.status == 200 else None
            return len(tokens) if isinstance(tokens, list) and tokens else None
        except (LLMError, ValueError, AttributeError):
            return None

    def refuses_reasoning(self, error: RequestRejected, fields: set[str]) -> bool:
        if error.status not in (400, 422) or self.requires_reasoning:
            return False
        # Prefer the structured parameter. A complaint about the reasoning
        # model, its effort, or a *missing* trace is not a field refusal.
        param = (error.param or "").lower()
        message = transport.parse_error(error.body).message or str(error)
        said = f"{error.code or ''} {message}".lower()
        where = param if param and not _CONTAINER.fullmatch(param) else said
        if not any(re.search(rf"\b{re.escape(key)}\b(?![ -](?:effort|model|mode)\b)",
                             where) for key in fields):
            return False
        if re.search(r"\brequired\b|must (?:be provided|pass)|\bmissing\b", said):
            return False
        return bool(re.search(
            r"unsupported|not (?:supported|allowed|permitted|accepted)|does not support|"
            r"unknown (?:parameter|field|argument)|unrecognized|unexpected|extra_forbidden|"
            r"extra (?:inputs|fields)|not a permitted", said))

    def replay_options(self, field: str, mode: str, effort: Optional[str],
                       cancel: Any = None) -> Optional[Dict[str, Any]]:
        route = self.profile.tokenizer if self.profile else None
        if not route or field not in REASONING_KEYS:
            if self.requires_reasoning and mode in ("json", "withdrawn"):
                return None
            return {}
        key = (field, mode, effort)
        with self._lock:
            if key in self._replay:
                return self._replay[key]
        # Never hold the usage lock over a network call. Concurrent first
        # turns can probe independently; the first result wins.
        result = self._probe_replay(route, field, mode, effort, cancel)
        with self._lock:
            return self._replay.setdefault(key, result)

    def reject_replay_options(self, error: RequestRejected, field: str, mode: str,
                              effort: Optional[str], options: Dict[str, Any]) -> bool:
        if (error.status not in (400, 422) or not options.get("chat_template_kwargs")
                or "chat_template_kwargs" not in _named_controls(_complaint(error), options)):
            return False
        # The bare template already dropped the trace. Do not trust the
        # count endpoint's override again after generation rejected it.
        key = (field, mode, effort)
        with self._lock:
            if self._replay.get(key) not in (None, options):
                return False
            self._replay[key] = None
        return True

    def _probe_replay(self, route: str, field: str, mode: str,
                      effort: Optional[str], cancel: Any) -> dict | None:
        """Test the actual history shape, not just HTTP acceptance. Only
        synthetic data goes to these non-generating template probes."""
        fn = {"name": "lookup", "arguments": "{}"}
        assistant = {"role": "assistant", "content": ""}
        result = {"role": "tool", "tool_call_id": "call_1", "content": "result"}
        tools = None
        if mode == "json":
            assistant["content"] = '{"tool":"lookup","arguments":{}}'
            result = {"role": "user", "content": "Result of lookup: result"}
        else:
            assistant["tool_calls"] = [{"type": "function", "id": "call_1", "function": fn}]
            if mode != "withdrawn":
                tools = [{"type": "function", "function": {"name": "lookup",
                          "parameters": {"type": "object", "properties": {}}}}]
        marker = "proofs_replay_7829"

        def check(kwargs: dict, declarations: Optional[list]) -> Optional[bool]:
            fields = self._thinking_fields(True, {"effort": effort,
                                                  "chat_template_kwargs": kwargs})
            if mode == "closed" and route != "vllm":
                fields["tool_choice"] = "none"

            def render(trace: str, query: str = "query") -> str | int | None:
                messages = [{"role": "system", "content": "system"},
                            {"role": "user", "content": query},
                            {**assistant, field: trace}, result]
                return self._render(route, messages, declarations, fields, cancel)

            long = marker + " 17 31 53 79" * 16
            full = render(long)
            if isinstance(full, str):
                return marker in full if "result" in full and "query" in full else None
            if full is None:
                return None
            short = render("x")
            if not isinstance(short, int):
                return None
            if full > short + 8:
                return True
            if full == short and not kwargs:
                # A constant count (or a route ignoring messages) proves
                # nothing. Check the same change in ordinary user text.
                control = render("x", long)
                if isinstance(control, int) and control > short + 8:
                    return False
            return None

        def retained(kwargs: dict) -> Optional[bool]:
            result = check(kwargs, tools)
            # vLLM /tokenize has no tool_choice. Chat can be configured to
            # exclude tools on "none", so check both possible renderings.
            if route == "vllm" and mode == "closed" and result is not False:
                other = check(kwargs, None)
                if other is False or (kwargs and other is None):
                    return other
            return result

        if retained({}) is not False:
            return {}
        if effort != "none":
            for kwargs in ({"drop_thinking": False}, {"preserve_thinking": True},
                           {"enable_thinking": True}):
                if retained(kwargs):
                    return {"chat_template_kwargs": kwargs}
        return None

    def count_tokens(self, messages: List[Dict[str, Any]],
                     tools: Optional[List[Dict[str, Any]]] = None,
                     cancel: Any = None, *, think: bool = True,
                     options: Optional[Dict[str, Any]] = None,
                     tool_choice: Optional[str] = None) -> Optional[int]:
        """The server's count of this prompt (Backend.count_tokens), over
        the route probe() found; None when it found none, or when this
        count failed (the caller estimates that one call instead)."""
        route = self.profile.tokenizer if self.profile is not None else None
        if route is None:
            return None
        fields = self._thinking_fields(think, options or {})
        # vLLM counts the declared-tools variant; /tokenize doesn't
        # implement tool_choice. Its chat route may render a shorter one.
        if tools and tool_choice and route != "vllm":
            fields["tool_choice"] = tool_choice
        count = self._count(route, messages, tools, cancel, fields)
        if count is not None and not (options or {}).get("ignore_reasoning"):
            self.note_usage({"prompt_tokens": count}, prompt_chars(messages))
        return count

    def chat(self, messages: List[Dict[str, Any]], *, think: Any = None,
             schema: Optional[Dict[str, Any]] = None,
             options: Optional[Dict[str, Any]] = None,
             tools: Optional[List[Dict[str, Any]]] = None,
             tool_choice: Optional[str] = None,
             cancel: Any = None) -> Reply:
        """One completion, streamed (transport.stream). tools is the
        OpenAI-style `tools` field (a ToolSet's specs()), and tool_choice
        its companion. Keep tools declared with choice "none" on closure
        unless the server refused or mishandled that combination.
        A server that refuses tools raises ToolsUnsupported; every other
        failure is an LLMError subclass (see _refine)."""
        merged = dict(options or {})

        payload: Dict[str, Any] = {"model": self.model, "messages": messages,
                                   "stream": True}
        # The full llama.cpp map (with top_k/min_p/repeat_penalty) or the
        # standard OpenAI map, depending on what probe() found. Only keys in
        # the chosen map are copied, so the merged options are trimmed to
        # what this endpoint accepts.
        option_map = (self._OPTION_MAP if self._is_llama_cpp()
                      else self._STD_OPTION_MAP)
        for src, dst in option_map.items():
            if src in merged:
                payload[dst] = merged[src]

        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            }
        elif merged.get("json_object"):
            payload["response_format"] = {"type": "json_object"}
        reasoning = bool(think) and "response_format" not in payload

        if tools:
            payload["tools"] = tools
            if tool_choice:
                payload["tool_choice"] = tool_choice

        # A refusal of the request's shape that the server has said how to
        # fix is fixed once, for the rest of the run, and sent again: the
        # budget's field name, stream_options, the model's output cap.
        # Anything else is raised as what it is (_refine) — which is
        # decided first, so a context-length or quota refusal that happens
        # to name max_tokens is never taken for one of these.
        # Allow for two named thinking switches and one ambiguous refusal
        # in addition to the three standard request-shape corrections.
        attempts = 4 if reasoning else 7
        omitted: frozenset[str] = frozenset()
        for attempt in range(attempts):
            with self._lock:
                field, with_usage = self.budget_field, self.stream_options
                cap = self.max_output
            controls = self._thinking_fields(reasoning, merged, omitted)
            body = {**payload, **controls}
            if "max_tokens" in body:
                budget = body.pop("max_tokens")
                body[field] = (min(int(budget), cap) if cap is not None
                               else budget)
            if with_usage:
                # The token usage, in the stream's last chunk.
                body["stream_options"] = {"include_usage": True}
            try:
                reply = self._stream(body, cancel)
            except LLMError as e:
                refined = self._refine(e, bool(tools) and tool_choice != "none")
                if (refined is e and isinstance(e, RequestRejected)
                        and attempt < attempts - 1):
                    if self._relearn(e, field, with_usage, body.get(field)):
                        continue
                    if not reasoning and controls and e.status in (400, 422):
                        said = _complaint(e)
                        refused = _named_controls(said, controls)
                        if refused:
                            omitted = omitted.union(refused)
                            continue
                        # A proxy may say only "this model requires thinking".
                        # Try once with no optional switches before blaming
                        # the schema or sampling. Don't disturb a named refusal.
                        if not _OTHER_OPTIONS.search(said):
                            omitted = omitted.union(controls, {"reasoning_effort"})
                            continue
                raise refined
            if omitted:
                # A failed retry is no evidence about this provider. Also
                # keep explicit reasoning calls independent of stage hints.
                with self._lock:
                    self._plain_refused = self._plain_refused.union(omitted)
            self.note_usage(reply.usage, prompt_chars(
                messages, ignore_reasoning=bool(merged.get("ignore_reasoning"))))
            return reply
        raise RuntimeError("unreachable")  # pragma: no cover

    def _relearn(self, e: LLMError, field: str, with_usage: bool,
                 sent: Any) -> bool:
        """Whether a refusal names a fix to the request's shape, which is
        then made (and kept): stream_options left out; the budget field
        the API wants instead (OpenAI's reasoning models take
        max_completion_tokens, not max_tokens) — only when the refusal
        says the field itself is unsupported, never because it merely
        names it; or the model's output cap, when the refusal says the
        budget sent is above it."""
        body = transport.parse_error(e.body)
        said = body.message.lower()
        param = (e.param or "").lower()
        code = (body.code or "").lower()
        with self._lock:
            if with_usage and ("stream_options" in param
                               or "stream_options" in said
                               or "include_usage" in said):
                self.stream_options = False
                return True
            other = ("max_completion_tokens" if field == "max_tokens"
                     else "max_tokens")
            unsupported = (code == "unsupported_parameter"
                           or "unsupported parameter" in said
                           or "not supported" in said
                           or "unrecognized" in said)
            if unsupported and (param == field or field in said):
                self.budget_field = other
                return True
            cap = _output_cap(body.message)
            if cap is not None and isinstance(sent, int) and 0 < cap < sent:
                self.max_output = cap
                return True
        return False

    def _refine(self, e: LLMError, sent_tools: bool) -> LLMError:
        """The error a refusal really is, beyond its status class: a spent
        quota (OpenAI's insufficient_quota, which comes as a 429; any
        other 429 is a rate limit, which passes), a context-length
        refusal, or a refusal of the tools field itself."""
        if e.status is None:
            return e
        body = transport.parse_error(e.body)
        if "insufficient_quota" in (body.type, body.code) or (
                e.status == 429 and "insufficient_quota" in e.body):
            out: LLMError = QuotaExhausted(str(e), status=e.status,
                                           code="insufficient_quota",
                                           body=e.body)
            return out
        limit, prompt_tokens = _context_limit_from_error(e.body)
        if limit is not None:
            if not limit and self.profile is not None and self.profile.context_probed:
                limit = self.profile.context_limit
            return ContextLengthError(limit, prompt_tokens, status=e.status,
                                      error_type=e.error_type, code=e.code,
                                      body=e.body)
        # llama-server without --jinja answers a tools call with an error
        # naming the flag; other endpoints say the field is not supported.
        # Only that counts: an error that merely mentions tools (a bad
        # tool_call_id, a malformed tool message) is about this
        # conversation, not about the server, and switching the whole run
        # to the JSON protocol over it would be wrong.
        if sent_tools and _TOOLS_UNSUPPORTED_RE.search(body.message):
            return ToolsUnsupported(str(e), status=e.status, body=e.body)
        return e

    def _stream(self, body: Dict[str, Any], cancel: Any) -> Reply:
        """One streamed call: the Reply its chunks add up to."""
        acc = _Accumulator()
        _headers, ended = transport.stream(
            f"{self.host}/chat/completions", headers=self._headers,
            json_body=body, on_event=acc.feed, read=self.timeout,
            connect=self.connect_timeout, cancel=cancel)
        if not ended and acc.finish_reason is None:
            # Cut off before the reply said it was done: not a reply.
            raise TransientError("the reply's stream ended before it was "
                                 "finished")
        if acc.model:
            self.served_model = acc.model
        return acc.reply()


def _finished(call: Dict[str, Any]) -> bool:
    """Whether an accumulated tool call is evidently complete: named, and
    its arguments so far already a whole JSON value."""
    if not call["name"] or not call["arguments"]:
        return False
    try:
        json.loads("".join(call["arguments"]))
    except ValueError:
        return False
    return True


class _Accumulator:
    """A streamed chat completion, chunk by chunk: the text, the reasoning
    trace under the key the server sends it, the tool calls (each built
    from fragments by its index), the finish reason, the usage and the
    model that answered. A server that answered with one JSON body instead
    (a "json" event) fills it in one go."""

    def __init__(self) -> None:
        self.content: List[str] = []
        self.reasoning: List[str] = []
        self.reasoning_key: Optional[str] = None
        # The tool calls, keyed in the order they started (_new_call): never
        # by the provider's index, which _call_key maps to a key like the
        # call's id and its position in a tool_calls array.
        self.calls: Dict[int, Dict[str, Any]] = {}
        self._key_of_index: Dict[int, int] = {}
        self._index_of_key: Dict[int, int] = {}
        self._key_of_id: Dict[str, int] = {}
        self._key_at: Dict[int, int] = {}
        self.finish_reason: Optional[str] = None
        self.usage: Dict[str, Any] = {}
        self.model: Optional[str] = None

    def feed(self, event: str, data: str) -> bool:
        if data.strip() == "[DONE]":
            return True
        try:
            chunk = json.loads(data)
        except ValueError:
            return False
        if not isinstance(chunk, dict):
            return False
        if chunk.get("error") is not None:
            # An error in the middle of the stream: the server's own
            # status where it gives one, else a server error.
            err = chunk["error"]
            code = err.get("code") if isinstance(err, dict) else None
            status = code if isinstance(code, int) and code >= 400 else 500
            raise transport.status_error(status, {}, data)
        if isinstance(chunk.get("model"), str) and chunk["model"]:
            self.model = chunk["model"]
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            self.usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            return False
        choice = choices[0] or {}
        if event == "json":
            # The whole reply in one body: its message is the delta.
            delta = choice.get("message") or {}
        else:
            delta = choice.get("delta") or {}
        if delta.get("content"):
            self.content.append(str(delta["content"]))
        # Which key holds the trace depends on the server: vLLM used
        # `reasoning_content` up through v0.15, renamed it to `reasoning`
        # in v0.16 and dropped the old key from responses, so read both.
        # Either way the field is only populated when the server runs
        # with --reasoning-parser (e.g. `qwen3`); without one the model's
        # think tags stay inline in content and _split_inline_thinking
        # (loops/reasoning.py) splits them out.
        for key in REASONING_KEYS:
            if delta.get(key):
                self.reasoning_key = self.reasoning_key or key
                if key == self.reasoning_key:
                    self.reasoning.append(str(delta[key]))
                break
        for i, tc in enumerate(delta.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            # A whole reply has no fragments: each entry is a call.
            key = self._new_call() if event == "json" else self._call_key(i, tc, fn)
            call = self.calls[key]
            if tc.get("id"):
                call["id"] = str(tc["id"])
            if fn.get("name"):
                call["name"] += str(fn["name"])
            args = fn.get("arguments")
            if args is not None:
                call["arguments"].append(args if isinstance(args, str)
                                         else json.dumps(args))
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]
        return event == "json"

    def _new_call(self) -> int:
        key = len(self.calls)
        self.calls[key] = {"id": None, "name": "", "arguments": []}
        return key

    def _call_key(self, position: int, tc: Dict[str, Any],
                  fn: Dict[str, Any]) -> int:
        """Which call a streamed tool-call fragment belongs to, every
        fragment registered under its index, its id and its position in
        the tool_calls array, so a later fragment can name its call by any
        of them.

        An index decides when there is one: a new index is a new call,
        unless the fragment's id is that of a call begun without an index.
        Without one (some servers, e.g. Gemini's OpenAI-compatible
        endpoint, send each of several parallel calls as its own 1-element
        array with no index): an id seen before continues its call, a new
        id starts one, unless the call at its position has no id yet and
        this fragment names no function (the id came late). With neither,
        the fragment continues the call at its position — a name fragment
        too, since a name may come in pieces — unless that call is
        evidently finished: named, with arguments that already parse as
        complete JSON. Then this is the next call."""
        tid = str(tc.get("id") or "")
        index = tc.get("index")
        if not isinstance(index, int) or isinstance(index, bool):
            index = None
        key: Optional[int] = None
        if index is not None:
            key = self._key_of_index.get(index)
            if (key is None and tid in self._key_of_id
                    and self._key_of_id[tid] not in self._index_of_key):
                key = self._key_of_id[tid]
        elif tid and tid in self._key_of_id:
            key = self._key_of_id[tid]
        elif position in self._key_at:
            here = self.calls[self._key_at[position]]
            if tid:
                if here["id"] is None and not fn.get("name"):
                    key = self._key_at[position]
            elif not (fn.get("name") and _finished(here)):
                key = self._key_at[position]
        if key is None:
            key = self._new_call()
        if index is not None and key not in self._index_of_key:
            self._key_of_index[index] = key
            self._index_of_key[key] = index
        if tid:
            self._key_of_id.setdefault(tid, key)
        self._key_at[position] = key
        return key

    def reply(self) -> Reply:
        calls = [
            ToolCall(id=c["id"] or f"call_{i}", name=c["name"],
                     arguments="".join(c["arguments"]) or "{}")
            for i, (_key, c) in enumerate(sorted(self.calls.items()))
            if c["name"]
        ]
        thinking = "".join(self.reasoning)
        return Reply(
            content="".join(self.content),
            thinking=thinking,
            truncated=self.finish_reason == "length",
            usage=self.usage,
            tool_calls=calls,
            reasoning_field=({self.reasoning_key: thinking}
                             if self.reasoning_key and thinking else {}),
        )
