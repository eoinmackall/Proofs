"""The HTTP layer every backend talks through: one pooled client for the
process, split timeouts, streamed replies, cancellation, and the mapping
from an HTTP failure to the error classes the loops act on (llm/base.py).

Connections. One httpx2.Client, thread-safe, shared by every backend and
thread: a call reuses a kept-alive connection to its host instead of a new
TCP and TLS handshake. Proxies are read from the environment.

Timeouts. Split, because they mean different things: connect (how long a
server may take to accept, short — a dead host is found in seconds), and
read — for a streamed reply, the longest silence between two chunks, not
the whole call. A reasoning model may think for minutes before its first
byte on an API that streams nothing while it thinks, so read is long by
default (llm.read_timeout); a probe or a token count passes its own.

Streaming. A chat call is a Server-Sent Events stream (stream()), read
event by event into the backend's Reply, so a long generation is never one
idle socket for an hour, and a stop closes the stream. Closing it is best
effort: a server that has started generating may finish, and bill, anyway.

Cancellation. A call made under a core.cancel.Cancel runs on a helper
thread while the calling thread waits for either its result or the cancel.
On a cancel the caller is woken at once — even while the server has sent
nothing yet — and raises Cancelled; the helper closes the stream at its
next chunk, or when the server first answers, and its result is dropped. A
call with no scope runs on the calling thread, where Ctrl-C (a
KeyboardInterrupt in the main thread) interrupts it directly.

Errors. status_error() turns a refusal into its class, by the structured
fields of the body first (OpenAI's error.code / error.param, the Anthropic
API's error.type, error.details.error_code) and the status after:
408/409/425/429/5xx/529 and no answer at all are TransientError, 400/413/
422 RequestRejected, 402 QuotaExhausted, every other 4xx TerminalError. A
server's x-should-retry header overrides the status, as Anthropic's SDKs
honour it. Backends refine the result (a context-length refusal, a spent
quota under a 429) before raising it.
"""

from __future__ import annotations

import email.utils
import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Tuple

import httpx2

from ..core.cancel import Cancel, Cancelled
from .base import (
    LLMError, Overloaded, QuotaExhausted, RateLimited, RequestRejected,
    TerminalError, TransientError,
)

# The defaults: llm.connect_timeout and llm.read_timeout (settings.py) set
# a command's own.
CONNECT_TIMEOUT = 15.0
READ_TIMEOUT = 5400.0
# A probe or a token count: a CPU-side lookup on the server, or a small
# GET, which a healthy server answers in well under this.
SHORT_TIMEOUT = 60.0

_client: Optional[httpx2.Client] = None
_client_lock = threading.Lock()


def client() -> httpx2.Client:
    """The process's one pooled client, made on first use."""
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx2.Client(
                limits=httpx2.Limits(max_connections=256,
                                     max_keepalive_connections=64,
                                     keepalive_expiry=60.0),
                follow_redirects=False,
            )
        return _client


# Sending a request body, and waiting for a pooled connection: bounded
# whatever the read timeout is.
WRITE_TIMEOUT = 120.0


def timeout(read: Optional[float],
            connect: float = CONNECT_TIMEOUT) -> httpx2.Timeout:
    """A request's timeouts: connect; read, the longest silence while
    reading (None: no limit); and writing the body and waiting for a
    pooled connection, which stay bounded."""
    return httpx2.Timeout(connect=connect, read=read, write=WRITE_TIMEOUT,
                          pool=WRITE_TIMEOUT)


# ----------------------------------------------------------------------------
# Error bodies and their classes
# ----------------------------------------------------------------------------

@dataclass
class ErrorBody:
    """The parts of an error body classification reads. Every field is
    optional: a body may be plain text, or JSON in any provider's shape."""

    message: str
    type: Optional[str] = None
    code: Optional[str] = None
    param: Optional[str] = None
    # Anthropic: error.details.error_code (the spend-cap 429's
    # enforced_spend_limit_reached).
    detail_code: Optional[str] = None
    # Any further fields of the error object (llama.cpp's n_ctx and
    # n_prompt_tokens on a context-length 400).
    extra: Optional[Dict[str, Any]] = None


def _str(value: Any) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    return str(value)


def parse_error(text: str) -> ErrorBody:
    """The error body's fields, in the shapes servers send them:
    {"error": {"message", "type", "code", "param"}} (OpenAI, llama.cpp,
    OpenRouter), {"type": "error", "error": {...}} (Anthropic),
    {"message", "type", "code", "param"} at the top (vLLM), {"error": "..."}
    (some proxies), or plain text."""
    try:
        data = json.loads(text) if text else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return ErrorBody(message=(text or "").strip())
    err = data.get("error")
    if isinstance(err, str):
        return ErrorBody(message=err)
    node = err if isinstance(err, dict) else data
    details = node.get("details") if isinstance(node.get("details"), dict) else {}
    message = node.get("message")
    if not isinstance(message, str) or not message:
        message = text
    return ErrorBody(
        message=message.strip(),
        type=_str(node.get("type")),
        code=_str(node.get("code")),
        param=_str(node.get("param")),
        detail_code=_str(details.get("error_code")),
        extra=node,
    )


def retry_after(headers: Mapping[str, str]) -> Optional[float]:
    """The seconds a response asks to be waited before a retry: its
    retry-after-ms (OpenAI) or retry-after (seconds, or an HTTP date)."""
    ms = headers.get("retry-after-ms")
    if ms:
        try:
            return max(0.0, float(ms) / 1000.0)
        except ValueError:
            pass
    value = headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() - time.time())


def _should_retry(headers: Mapping[str, str]) -> Optional[bool]:
    value = (headers.get("x-should-retry") or "").strip().lower()
    return {"true": True, "false": False}.get(value)


TRANSIENT_STATUSES = frozenset({408, 409, 425, 429})
REJECTED_STATUSES = frozenset({400, 413, 422})


def status_error(status: int, headers: Mapping[str, str],
                 text: str) -> LLMError:
    """The error class a refusal with this status, headers and body
    belongs to (see the module docstring)."""
    body = parse_error(text)
    fields: Dict[str, Any] = dict(
        status=status, error_type=body.type,
        code=body.code or body.detail_code, param=body.param,
        body=(text or "")[:2000], retry_after=retry_after(headers))
    message = f"HTTP {status}: {body.message[:300]}"
    advice = _should_retry(headers)
    if status == 402:
        return QuotaExhausted(message, **fields)
    transient = status in TRANSIENT_STATUSES or status >= 500
    if advice is not None:
        transient = advice
    if transient:
        if status == 429:
            return RateLimited(message, **fields)
        if status in (503, 529) or body.type == "overloaded_error":
            return Overloaded(message, **fields)
        return TransientError(message, **fields)
    if status in REJECTED_STATUSES:
        return RequestRejected(message, **fields)
    kind = ("auth" if status in (401, 403)
            else "not_found" if status == 404 else "refused")
    return TerminalError(message, kind=kind, **fields)


def redirect_error(status: int, headers: Mapping[str, str],
                   url: str) -> TerminalError:
    """A redirect, which is never followed: a POST is not safely re-sent
    elsewhere, and a base URL that redirects (http to https, a missing
    path) is a base URL to correct."""
    where = headers.get("location") or "elsewhere"
    return TerminalError(
        f"HTTP {status}: {url} redirects to {where}; give the base URL it "
        f"redirects to (--host, or the model's host)",
        kind="not_found", status=status)


def network_error(e: BaseException) -> TransientError:
    """No answer: a refused connection, a timeout, a stream cut off."""
    what = type(e).__name__
    text = str(e) or what
    return TransientError(f"no answer ({what}: {text[:300]})")


# ----------------------------------------------------------------------------
# Cancellable execution
# ----------------------------------------------------------------------------

class _Abort:
    """What a cancelled call's helper thread reads: whether to stop, and
    the response to close."""

    def __init__(self) -> None:
        self.flag = False
        self.response: Optional[httpx2.Response] = None
        self.lock = threading.Lock()

    def attach(self, response: httpx2.Response) -> None:
        with self.lock:
            self.response = response
            closing = self.flag
        if closing:
            response.close()

    def fire(self) -> None:
        with self.lock:
            self.flag = True
            response = self.response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass


def run(fn: Callable[[_Abort], Any], cancel: Optional[Cancel]) -> Any:
    """fn(abort), on this thread when cancel is None, else on a helper
    thread this one waits on (see the module docstring). Cancelled when
    the scope is set first."""
    abort = _Abort()
    if cancel is None:
        return fn(abort)
    cancel.check()
    done = threading.Event()
    box: Dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn(abort)
        except BaseException as e:  # handed to the waiting thread
            box["error"] = e
        finally:
            done.set()

    threading.Thread(target=target, name="llm-call", daemon=True).start()
    unregister = cancel.on_cancel(done.set)
    try:
        done.wait()
    except BaseException:
        # A KeyboardInterrupt on the main thread: the call goes with it.
        abort.fire()
        raise
    finally:
        unregister()
    if cancel.is_set() or ("value" not in box and "error" not in box):
        abort.fire()
        raise Cancelled(cancel.reason)
    if "error" in box:
        raise box["error"]
    return box["value"]


# ----------------------------------------------------------------------------
# Requests
# ----------------------------------------------------------------------------

@dataclass
class Answer:
    """A non-streamed response: its status, headers and body."""

    status: int
    headers: Mapping[str, str]
    text: str

    def json(self) -> Any:
        return json.loads(self.text)


def request(method: str, url: str, *, headers: Mapping[str, str],
            json_body: Any = None, read: float = SHORT_TIMEOUT,
            connect: float = CONNECT_TIMEOUT,
            cancel: Optional[Cancel] = None) -> Answer:
    """One non-streamed request: its Answer, whatever the status (the
    caller reads it); TransientError when no answer came."""

    def call(abort: _Abort) -> Answer:
        try:
            with client().stream(method, url, headers=dict(headers),
                                 json=json_body,
                                 timeout=timeout(read, connect)) as r:
                abort.attach(r)
                r.read()
                return Answer(r.status_code, r.headers, r.text)
        except httpx2.HTTPError as e:
            if abort.flag:
                raise Cancelled() from None
            raise network_error(e) from None
        except (OSError, RuntimeError, ValueError):
            # The stream closed from the cancelling thread mid-read.
            if abort.flag:
                raise Cancelled() from None
            raise

    return run(call, cancel)


def stream(url: str, *, headers: Mapping[str, str], json_body: Any,
           on_event: Callable[[str, str], bool], read: float = READ_TIMEOUT,
           connect: float = CONNECT_TIMEOUT,
           cancel: Optional[Cancel] = None,
           ) -> Tuple[Mapping[str, str], bool]:
    """POST json_body and read the reply as Server-Sent Events, calling
    on_event(event, data) for each, until on_event returns True (the
    stream's own end marker) or the server closes it. A server that
    answers with a plain JSON body instead is handed on as one "json"
    event. Returns (the
    response headers, whether on_event saw the end). A refusal is raised
    as its class (status_error); no answer, or a stream cut off mid-way,
    as TransientError."""

    def call(abort: _Abort) -> Tuple[Mapping[str, str], bool]:
        try:
            with client().stream("POST", url, headers=dict(headers),
                                 json=json_body,
                                 timeout=timeout(read, connect)) as r:
                abort.attach(r)
                if r.status_code >= 400:
                    r.read()
                    raise status_error(r.status_code, r.headers, r.text)
                if 300 <= r.status_code < 400:
                    raise redirect_error(r.status_code, r.headers, url)
                ended = False
                kind = (r.headers.get("content-type", "").split(";")[0]
                        .strip().lower())
                if kind == "application/json":
                    # A server that ignores "stream": the whole reply in one
                    # body, handed on as one "json" event.
                    r.read()
                    return r.headers, bool(on_event("json", r.text))
                for event, data in _events(r.iter_lines()):
                    if abort.flag:
                        raise Cancelled()
                    if on_event(event, data):
                        ended = True
                        break
                return r.headers, ended
        except httpx2.HTTPError as e:
            if abort.flag:
                raise Cancelled() from None
            raise network_error(e) from None
        except (OSError, RuntimeError, ValueError):
            # The stream closed from the cancelling thread mid-read.
            if abort.flag:
                raise Cancelled() from None
            raise

    return run(call, cancel)


def _events(lines: Iterator[str]) -> Iterator[Tuple[str, str]]:
    """(event, data) pairs out of an SSE stream's lines: a blank line ends
    an event; "data:" lines join with newlines; ":" lines are comments
    (keep-alives); the event name defaults to "message"."""
    event = ""
    data: list = []
    for line in lines:
        if not line:
            if data:
                yield event or "message", "\n".join(data)
            event, data = "", []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if name == "event":
            event = value
        elif name == "data":
            data.append(value)
    if data:
        yield event or "message", "\n".join(data)
