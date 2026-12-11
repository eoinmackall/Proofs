"""Cancellation scopes: how a stop reaches the work in flight.

A Cancel is a flag that one owner sets and any number of threads check.
Scopes nest: a child is set whenever any of its parents is, so one root
per run (RunState.cancel) reaches every worker, every plan task under a
worker, and every verifier fan_out under either, while each of those can
still be cancelled on its own (a superseded plan, a verification that has
its verdict).

What a scope reaches:

  * the model calls (llm.transport): a request in flight is abandoned
    — its stream closed, the caller woken at once — and the next one is
    never sent;
  * the loops' own checkpoints (loops/reasoning.py): after a reply comes
    back, and before each tool call it asks for runs;
  * the waits: a retry pause, a server-outage wait, a turn for a code
    runner slot (tools/run_code/execution.py);
  * a script running for the call, which is killed.

Raising Cancelled is how a scope stops work: a BaseException, like
KeyboardInterrupt, so the "the model's call, the model's error" handlers
(tools.ToolSet.run) and the loops' Exception handlers never swallow it.
It is raised only at the points above, never inside a commit section,
which makes no model call.

Setting a scope is cheap and takes only the scope's own lock; it is never
done from a signal handler (core/interrupts.py sets a flag there, and the
main thread sets the root).
"""

from __future__ import annotations

import threading
import weakref
from typing import Callable, Dict, List, Optional


class Cancelled(BaseException):
    """The work was stopped from outside: its scope (Cancel) was set. Not
    an Exception, so no handler meant for a failure catches it."""


class Cancel:
    """A cancellation scope (see the module docstring). Set once, never
    cleared."""

    def __init__(self, *parents: Optional["Cancel"], reason: str = "") -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._children: "weakref.WeakSet[Cancel]" = weakref.WeakSet()
        self._callbacks: Dict[int, Callable[[], None]] = {}
        self._next_id = 0
        self.reason = reason
        for parent in parents:
            if parent is not None:
                parent._adopt(self)

    def child(self) -> "Cancel":
        """A new scope that this one cancels."""
        return Cancel(self)

    def _adopt(self, child: "Cancel") -> None:
        with self._lock:
            already = self._event.is_set()
            if not already:
                self._children.add(child)
        if already:
            child.set(self.reason)

    def set(self, reason: str = "") -> None:
        """Cancel this scope and every scope under it; run the callbacks
        registered on it (on_cancel), once."""
        with self._lock:
            if self._event.is_set():
                return
            self.reason = reason or self.reason
            self._event.set()
            callbacks = list(self._callbacks.values())
            self._callbacks.clear()
            children = list(self._children)
        for fn in callbacks:
            try:
                fn()
            except Exception:  # a callback's failure never stops the cancel
                pass
        for c in children:
            c.set(self.reason)

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait up to timeout seconds for the scope to be set; whether it
        was."""
        return self._event.wait(timeout)

    def check(self) -> None:
        """Raise Cancelled if the scope is set."""
        if self._event.is_set():
            raise Cancelled(self.reason)

    def sleep(self, seconds: float) -> None:
        """Sleep, or raise Cancelled as soon as the scope is set."""
        if self._event.wait(max(0.0, seconds)):
            raise Cancelled(self.reason)

    def on_cancel(self, fn: Callable[[], None]) -> Callable[[], None]:
        """Run fn when the scope is set (at once if it is set already).
        Returns a function that unregisters it."""
        with self._lock:
            if not self._event.is_set():
                key = self._next_id
                self._next_id += 1
                self._callbacks[key] = fn
                return lambda: self._unregister(key)
        try:
            fn()
        except Exception:
            pass
        return lambda: None

    def _unregister(self, key: int) -> None:
        with self._lock:
            self._callbacks.pop(key, None)


def check(cancel: Optional[Cancel]) -> None:
    """cancel.check(), for a scope that may be None."""
    if cancel is not None:
        cancel.check()


def sleep(cancel: Optional[Cancel], seconds: float) -> None:
    """Sleep seconds, cut short by cancel (raising Cancelled) when given."""
    if cancel is not None:
        cancel.sleep(seconds)
    else:
        threading.Event().wait(max(0.0, seconds))


def acquire(lock: "threading.Semaphore", cancel: Optional[Cancel],
            poll: float = 0.25) -> None:
    """Acquire a lock or semaphore, giving up with Cancelled when cancel is
    set while waiting for it."""
    if cancel is None:
        lock.acquire()
        return
    while not lock.acquire(timeout=poll):
        cancel.check()
    if cancel.is_set():
        lock.release()
        cancel.check()


__all__: List[str] = ["Cancel", "Cancelled", "acquire", "check", "sleep"]
