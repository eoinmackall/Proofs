"""Admission control for model calls: each llm.models entry's own limits,
and the cooldown and breaker of the deployment behind it.

Two things, kept apart because they answer to different owners:

  An entry's budget (Gate) is yours: the limits a settings file sets on
  one llm.models entry — a route, as the routing table names it — for
  cost or a fair share. Each entry has its own, even when two entries
  name the same server and model:

    rpm              requests admitted in any 60 seconds.
    tpm              tokens charged in any 60 seconds. A call is charged
                     its estimated prompt on admission — not its
                     generation budget, which for a reasoning call is
                     nearly the whole window and would charge a short call
                     as a huge one — and the charge is replaced by what
                     the server reports it used once the call is done
                     (Reply.usage: rate_tokens where a backend says what
                     its limit counts — cache reads are free on the
                     Anthropic API's — else prompt plus completion). A call
                     bigger than the whole budget waits for the window to
                     empty, then goes alone.
    max_concurrency  calls in flight at once.

  A deployment's health (Health) is the provider's: what its server is
  telling every caller. Entries naming the same host, model and API key
  are one deployment to the provider, whatever their budgets, so they
  share it:

    The cooldown.    A 429 or a 529 (RateLimited, Overloaded) on any call
                     holds every call to the deployment until the server's
                     Retry-After has passed — or, without one, a backoff
                     that doubles with each new wave of throttling — so the
                     other workers do not each spend an attempt finding
                     out. Each caller still retries on its own schedule
                     (reasoning._retry_pause); the cooldown only holds it
                     at the gate.

    The breaker.     Opened by a refusal every call would meet — a spent
                     quota, a rejected key, an unknown model
                     (TerminalError, but not a rejection of one request's
                     shape) — or by BREAKER_FAILURES calls in a row that
                     met an outage: no answer, or a 5xx or 529. While open,
                     calls fail at once with the error that opened it, no
                     request sent (its copy is marked from_breaker, so a
                     caller gives up on the model at once instead of
                     spending its retries on it). After a cooldown one call
                     — a probe — is let through; the others still fail at
                     once until it comes back. A probe that gets a real
                     answer closes the breaker; one that meets the outage
                     again opens it for twice as long, up to a cap. A spent
                     quota stays shut QUOTA_COOLDOWN at first: a quota does
                     not come back in seconds.

Every wait at a gate gives up with Cancelled when the caller's scope is
set (core.cancel).
"""

from __future__ import annotations

import collections
import copy
import hashlib
import random
import threading
import time
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Tuple

from ..core.cancel import Cancel
from .base import LLMError, Overloaded, RateLimited, TerminalError, TransientError

WINDOW_SECONDS = 60.0
# The cooldown of a throttle with no Retry-After: doubling with each new
# wave, up to the cap.
THROTTLE_BASE_SECONDS = 2.0
THROTTLE_CAP_SECONDS = 60.0
# A server's Retry-After is honoured up to this.
RETRY_AFTER_CAP_SECONDS = 300.0
# Spread over the end of a cooldown, each waiting caller its own share of
# it, so the callers a cooldown held do not all come back in the same
# instant (Gate.admit).
COOLDOWN_JITTER_SECONDS = 1.0
# The breaker (see the module docstring).
BREAKER_FAILURES = 5
BREAKER_COOLDOWN_SECONDS = 30.0
BREAKER_CAP_SECONDS = 600.0
QUOTA_COOLDOWN_SECONDS = 600.0
# How often a waiting caller looks again (and at its cancel scope).
_POLL_SECONDS = 0.25


@dataclass(frozen=True)
class Limits:
    """An entry's configured limits; None for no limit."""

    rpm: Optional[int] = None
    tpm: Optional[int] = None
    max_concurrency: Optional[int] = None

    def describe(self) -> str:
        parts = [f"{v:,} {k}" for k, v in (
            ("requests/min", self.rpm), ("tokens/min", self.tpm),
            ("at once", self.max_concurrency)) if v is not None]
        return ", ".join(parts)


def _outage(e: BaseException) -> bool:
    """Whether e says the deployment is down: no answer, or a 5xx or 529
    — not a 429, which says it is up and busy."""
    if isinstance(e, RateLimited):
        return False
    if isinstance(e, TransientError):
        return e.status is None or e.status >= 500
    return False


class Health:
    """A deployment's shared state: the cooldown and the breaker (see the
    module docstring). Its lock is taken after a Gate's, never before."""

    def __init__(self, name: str,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.name = name
        self._clock = clock
        self._lock = threading.Lock()
        self.blocked_until = 0.0
        self._throttles = 0
        # The breaker: the error that opened it (None: closed), until when
        # it stays shut, how long it shuts next time, whether a probe is
        # out, and the outages in a row.
        self._open: Optional[LLMError] = None
        self._open_until = 0.0
        self._open_for = BREAKER_COOLDOWN_SECONDS
        self._probing = False
        self._outages = 0

    def gate_check(self, now: float) -> Tuple[Optional[LLMError], bool, float]:
        """(the refusal a call meets now, whether the call would be the
        breaker's probe, the cooldown left). Called under the gate's lock."""
        with self._lock:
            probe = False
            if self._open is not None:
                if now < self._open_until or self._probing:
                    return self._refusal(now), False, 0.0
                probe = True
            return None, probe, max(0.0, self.blocked_until - now)

    def claim_probe(self) -> bool:
        """Become the breaker's probe; False when another call already is."""
        with self._lock:
            if self._probing:
                return False
            self._probing = True
            return True

    def _refusal(self, now: float) -> LLMError:
        """A copy of the error that opened the breaker, marked as not sent,
        so each caller can tag it as its own."""
        err = copy.copy(self._open)
        assert err is not None
        left = max(0.0, self._open_until - now)
        err.args = (f"{self._open} (not sent: calls to {self.name} are "
                    f"held off; tried again in {left:.0f}s)",)
        err.from_breaker = True
        return err

    # -- outcomes -----------------------------------------------------------

    def answered(self, probe: bool) -> None:
        """A call got a real answer: the deployment is up."""
        with self._lock:
            self._throttles = 0
            self._outages = 0
            if probe or self._open is not None:
                self._close()

    def failed(self, e: BaseException, probe: bool) -> None:
        with self._lock:
            now = self._clock()
            if probe:
                self._probing = False
            if isinstance(e, (RateLimited, Overloaded)):
                # A new wave of throttling escalates the backoff; callers
                # throttled together in one wave count once.
                if now >= self.blocked_until:
                    self._throttles += 1
                asked = e.retry_after
                delay = (min(asked, RETRY_AFTER_CAP_SECONDS) if asked is not None
                         else min(THROTTLE_CAP_SECONDS,
                                  THROTTLE_BASE_SECONDS
                                  * 2 ** (max(self._throttles, 1) - 1)))
                self.blocked_until = max(self.blocked_until, now + delay)
            if _outage(e):
                self._outages += 1
                if probe or self._outages >= BREAKER_FAILURES:
                    self._trip(e, None, probe)
            elif isinstance(e, TerminalError) and e.kind != "rejected":
                self._trip(e, QUOTA_COOLDOWN_SECONDS if e.kind == "quota"
                           else None, probe)
            elif isinstance(e, LLMError):
                # A 429, a rejection of this request: the server is there.
                self._outages = 0
                if probe:
                    self._close()

    def released(self, probe: bool) -> None:
        """A call abandoned (a cancel): it says nothing about the server."""
        if probe:
            with self._lock:
                self._probing = False

    def _trip(self, e: LLMError, first: Optional[float], probe: bool) -> None:
        if self._open is not None and probe:
            self._open_for = min(self._open_for * 2, BREAKER_CAP_SECONDS)
        elif self._open is None:
            self._open_for = first or BREAKER_COOLDOWN_SECONDS
        self._open = e
        self._open_until = self._clock() + self._open_for
        self._probing = False

    def _close(self) -> None:
        self._open = None
        self._probing = False
        self._outages = 0
        self._open_for = BREAKER_COOLDOWN_SECONDS

    def is_open(self) -> bool:
        with self._lock:
            return self._open is not None


class Ticket:
    """One admitted call: report how it went with done() or failed(), or
    release() when it was abandoned (a cancel) — exactly one of them."""

    def __init__(self, gate: "Gate", charge: List[float], probe: bool) -> None:
        self._gate = gate
        self._charge = charge
        self._probe = probe
        self._closed = False

    def done(self, usage: Optional[dict] = None) -> None:
        if not self._closed:
            self._closed = True
            self._gate._done(self, usage or {})

    def failed(self, error: BaseException) -> None:
        if not self._closed:
            self._closed = True
            self._gate._failed(self, error)

    def release(self) -> None:
        if not self._closed:
            self._closed = True
            self._gate._release(self)


class Gate:
    """One llm.models entry's admission: its own limits, and its
    deployment's shared health (see the module docstring)."""

    def __init__(self, name: str, limits: Limits = Limits(),
                 health: Optional[Health] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.name = name
        self.limits = limits
        self.health = health if health is not None else Health(name, clock)
        self._clock = clock
        self._cond = threading.Condition()
        self._requests: Deque[float] = collections.deque()
        # [time, tokens] per charge, in admission order; a charge is
        # replaced in place once its call reports what it used.
        self._tokens: Deque[List[float]] = collections.deque()
        self._in_flight = 0

    # -- admission ----------------------------------------------------------

    def admit(self, tokens: int = 0, cancel: Optional[Cancel] = None,
              on_wait: Optional[Callable[[str], None]] = None) -> Ticket:
        """Wait until the entry can take a call estimated at tokens prompt
        tokens, and admit it. The breaker's error when the deployment's
        breaker is open (no request may be sent); Cancelled when cancel is
        set while waiting. on_wait(why) is told once if the call has to
        wait, outside the gate's lock."""
        told = False
        # This caller's own offset past the end of any cooldown it meets.
        stagger = random.uniform(0, COOLDOWN_JITTER_SECONDS)
        release_at = 0.0
        while True:
            why = ""
            with self._cond:
                if cancel is not None:
                    cancel.check()
                now = self._clock()
                refusal, probe, cooldown = self.health.gate_check(now)
                if refusal is not None:
                    raise refusal
                if cooldown > 0:
                    release_at = max(release_at, now + cooldown + stagger)
                self._prune(now)
                wait, why = self._wait_needed(now, tokens)
                if release_at - now > wait:
                    wait, why = release_at - now, "the server asked callers to back off"
                if wait <= 0 and (not probe or self.health.claim_probe()):
                    self._requests.append(now)
                    charge = [now, float(tokens)]
                    self._tokens.append(charge)
                    self._in_flight += 1
                    return Ticket(self, charge, probe)
                if told or on_wait is None:
                    self._cond.wait(min(max(wait, 0.0) or _POLL_SECONDS,
                                        _POLL_SECONDS))
                    continue
            told = True
            on_wait(why or "another call is probing the server")

    def _wait_needed(self, now: float, tokens: int) -> Tuple[float, str]:
        """How long before a call of tokens fits the entry's own limits,
        and why."""
        waits = []
        lim = self.limits
        if lim.max_concurrency is not None and self._in_flight >= lim.max_concurrency:
            waits.append((_POLL_SECONDS, f"{lim.max_concurrency} call(s) "
                          f"already in flight"))
        if lim.rpm is not None and len(self._requests) >= lim.rpm:
            waits.append((self._requests[0] + WINDOW_SECONDS - now,
                          f"{lim.rpm} requests/min"))
        if lim.tpm is not None:
            used = sum(c[1] for c in self._tokens)
            if used > 0 and used + tokens > lim.tpm:
                # The earliest time enough of the window has expired: the
                # oldest charges leave first. A call bigger than the whole
                # budget waits for every charge to leave.
                need = used + min(tokens, lim.tpm) - lim.tpm
                freed = 0.0
                until = now
                for t, n in self._tokens:
                    if n <= 0:
                        continue
                    freed += n
                    until = t
                    if freed >= need:
                        break
                waits.append((until + WINDOW_SECONDS - now,
                              f"{lim.tpm:,} tokens/min"))
        if not waits:
            return 0.0, ""
        return max(waits, key=lambda w: w[0])

    def _prune(self, now: float) -> None:
        edge = now - WINDOW_SECONDS
        while self._requests and self._requests[0] <= edge:
            self._requests.popleft()
        while self._tokens and self._tokens[0][0] <= edge:
            self._tokens.popleft()

    # -- outcomes -----------------------------------------------------------

    def _done(self, ticket: Ticket, usage: dict) -> None:
        used = usage.get("rate_tokens")
        if not isinstance(used, (int, float)):
            used = (int(usage.get("prompt_tokens") or 0)
                    + int(usage.get("completion_tokens") or 0))
        # The deployment's state first, then the waiters woken: a waiter
        # must never see the slot free and the health not yet updated.
        self.health.answered(ticket._probe)
        with self._cond:
            if used:
                ticket._charge[1] = float(used)
            self._in_flight -= 1
            self._cond.notify_all()

    def _failed(self, ticket: Ticket, e: BaseException) -> None:
        self.health.failed(e, ticket._probe)
        with self._cond:
            # A refused call used (almost) no tokens.
            ticket._charge[1] = 0.0
            self._in_flight -= 1
            self._cond.notify_all()

    def _release(self, ticket: Ticket) -> None:
        self.health.released(ticket._probe)
        with self._cond:
            self._in_flight -= 1
            self._cond.notify_all()

    # -- reading --------------------------------------------------------------

    def is_open(self) -> bool:
        return self.health.is_open()

    def in_flight(self) -> int:
        with self._cond:
            return self._in_flight


def deployment(host: str, model: str, key: Optional[str]) -> str:
    """The deployment a model entry's calls go to, as Health is shared:
    its host, model and API key — the key by a short hash, never itself."""
    digest = hashlib.sha256((key or "").encode("utf-8")).hexdigest()[:10]
    return f"{host.rstrip('/')}|{model}|{digest}"


__all__: List[str] = ["Gate", "Health", "Limits", "Ticket", "deployment"]
