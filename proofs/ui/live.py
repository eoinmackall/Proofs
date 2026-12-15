"""The live terminal block: a compact view of the run, redrawn in place.

While a run is live, the terminal's alternate screen holds, at its top, a
title: the command and what it was asked to do (command(): "proofs run",
the conjecture, how many loops, the strategy, the verifiers, ...). Under it
are the lines the run printed before the block first came up (the startup
lines: the workspace, the run id, the models and the server checks, the
code tools, the mode, the DAG's warnings), and then one block. When the
startup lines do not all fit above the block, the last ones show, with a
line saying which, and the arrows, Page Up/Down, Home and End (and the
wheel, which kitty sends as arrows here) scroll them (scroll(), read by
ui.input.HotKey); the title stays. The block:

    the last few log lines (LOG_LINES), each with the agent that logged
        it and what kind of line it is (tool call, accept, reject, ...),
        between two short rules ("... no events yet ..." until there are)
    one line about the run (the conjecture, the model, the run id, the
        iteration, how long it has been going)
    a table with one row per agent — what it is doing, on which lemma,
        which prover round, for how long, and the last thing that happened
        to it — at most MAX_AGENT_ROWS of them, and fewer on a short
        terminal; the rest are counted by role on a last line

The log does not scroll above the block: each message replaces the oldest
of the lines shown, and the block keeps its place. --ui plain prints every
line instead. When the run ends, the alternate screen goes, the terminal's
own screen comes back as it was, and the lines the block last showed are
printed there, so the terminal is left with how the run ended.

Why the alternate screen: on the terminal's own screen the block is redrawn
by moving the cursor up over it, and a resize breaks that. A terminal that
reflows (kitty) rewraps the block's lines to the new width, so a block drawn
full screen can come out taller than the window once it is back to its
usual size; the rows that go into the scrollback can no longer be reached
to erase, and every resize left another copy of the block's top there. The
alternate screen has no scrollback and is not reflowed: each redraw starts
at its top-left corner and fills it, whatever its size.

The block redraws itself twice a second, so the time column moves while a
call is waiting on the server; nothing is streamed from the model. Only
that redraw writes to the terminal while the block is up — a log() just
records the line, and a stray print from anywhere is caught (_Sink) and
recorded the same way — so no two threads ever race to move the cursor.
Anything that reads the terminal (the manual menu, a pasted proof, a y/N)
runs inside paused(), which takes the block off the screen until it is done
(back to the terminal's own screen, where the prompt prints);
meanwhile only the paused thread's lines print, and the other threads' are
recorded as under the block, so none lands in the middle of what is shown.

rich is imported here only: a run without it (or not on a terminal) uses
ui.plain instead (choose()).
"""

from __future__ import annotations

import collections
import contextlib
import io
import re
import sys
import threading
import time
from typing import Any, Deque, Dict, Iterator, List, Tuple

from .plain import PlainUI

# How many log lines the block shows above the run line.
LOG_LINES = 3
# The most agent rows the board draws, the "+N more" line included; a
# terminal too short for them gets fewer.
MAX_AGENT_ROWS = 12

# A log line's kind, by what it says: the first pattern that matches wins,
# and a line matching none has no kind. An err line is an error unless it
# says it is a warning. The kind is drawn in its colour in a column of its
# own; a leading "warning: " or "error: " is dropped from the text, since
# the column says it.
_KINDS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("warning", re.compile(r"^\s*warning:", re.I)),
    ("tool call", re.compile(r"\bcalled \w+\(")),
    ("accept", re.compile(r": ACCEPT —")),
    ("reject", re.compile(r": REJECT —|\brejected\b")),
    ("commit", re.compile(r"Adding to DAG|\bcommitted\b")),
    ("error", re.compile(r"\b(crashed|error|failed|Traceback)\b", re.I)),
    ("compaction", re.compile(r"\bcompact", re.I)),
)
_KIND_STYLES = {
    "tool call": "#458588",
    "accept": "#b8bb26",
    "reject": "#fe8019",
    "commit": "#8ec07c",
    "error": "#cc241d",
    "warning": "#d3869b",
    "compaction": "#fabd2f",
}
# The title's command name ("proofs run"): the purple of the window
# borders on the author's desktop (Hyprland's col.active_border,
# rgb(118,115,189)). A terminal without truecolor gets the nearest colour.
_TITLE_STYLE = "bold #7673bd"
_LEADING_LABEL = re.compile(r"^\s*(warning|error):\s*", re.I)


def choose(mode: str, verbose: bool) -> Any:
    """The UI a run uses. mode is --ui: "plain", "live", or "auto" — live on
    a terminal, with --verbose, when rich is installed. Returns
    (ui, note): note says why a requested live UI is not used, or "" ."""
    if mode == "plain" or not verbose:
        return PlainUI(), ""
    if mode == "auto" and not sys.stdout.isatty():
        return PlainUI(), ""
    try:
        return LiveUI(), ""
    except ImportError:
        return PlainUI(), ("the live status board needs the rich package "
                           "(pip install rich, or re-enter nix develop); "
                           "printing plain lines instead")


def _elapsed(seconds: float) -> str:
    seconds = int(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _kind(message: str, err: bool) -> str:
    for kind, pattern in _KINDS:
        if pattern.search(message):
            return kind
    return "error" if err else ""


def _one_line(message: str) -> str:
    """A message as the block shows it: its first non-blank line, with
    "..." when lines were left out (a shortlist, a traceback)."""
    lines = [line for line in message.splitlines() if line.strip()]
    if not lines:
        return ""
    text = _LEADING_LABEL.sub("", lines[0].strip(), count=1)
    return text + " ..." if len(lines) > 1 else text


class _Entry:
    __slots__ = ("agent", "kind", "text")

    def __init__(self, agent: str, kind: str, text: str) -> None:
        self.agent, self.kind, self.text = agent, kind, text


def _log_lines(entries: List[_Entry]) -> Any:
    """The log lines as a grid: agent, kind (in its colour), text."""
    from rich.table import Table
    from rich.text import Text

    grid = Table.grid(padding=(0, 2), expand=True)
    grid.add_column(no_wrap=True, style="dim")
    grid.add_column(no_wrap=True)
    grid.add_column(no_wrap=True, overflow="ellipsis", ratio=1)
    for entry in entries:
        # Text, not str: a str cell is rich markup, and a lemma statement
        # full of [brackets] is text.
        grid.add_row(Text(entry.agent),
                     Text(entry.kind, style=_KIND_STYLES.get(entry.kind, "")),
                     Text(entry.text))
    return grid


class _Block:
    """What the block draws, rebuilt on every refresh."""

    # The lines the block always has besides the log and the agent rows:
    # the two rules, the run line and the table's column names. The log
    # between the rules takes at least one line ("no events yet").
    _FIXED = 4

    def __init__(self, ui: "LiveUI") -> None:
        self.ui = ui

    def __rich__(self) -> Any:
        from rich.console import Group
        from rich.table import Table
        from rich.text import Text

        ui = self.ui
        now = time.monotonic()
        head = ui.header_fields()
        parts = []
        for key in ("conjecture", "model", "run"):
            if head.get(key):
                parts.append(f"{key} {head[key]}")
        parts.append(f"up {_elapsed(now - ui.started)}")
        header = Text("  ".join(parts), style="bold", no_wrap=True,
                      overflow="ellipsis")

        log = ui.recent()

        rows = ui.board.snapshot()
        room = (ui.console.size.height - self._FIXED - max(1, len(log))
                - (1 if ui.command_fields() is not None else 0))
        shown, hidden = _cap(rows, max(1, min(MAX_AGENT_ROWS, room)))

        table = Table(box=None, pad_edge=False, expand=True, show_edge=False,
                      header_style="dim")
        table.add_column("agent", no_wrap=True)
        table.add_column("status", no_wrap=True, overflow="ellipsis")
        table.add_column("lemma", no_wrap=True, overflow="ellipsis", max_width=32)
        table.add_column("round", no_wrap=True, justify="right")
        table.add_column("for", no_wrap=True, justify="right")
        table.add_column("last", overflow="ellipsis", no_wrap=True, ratio=1)
        for agent, row in shown:
            table.add_row(
                agent, row.role or "-", row.lemma, row.attempt,
                _elapsed(now - row.since) if row.since else "",
                Text(row.event, style="dim"),
            )
        rule = Text("─" * 8, style="dim")
        events = (_log_lines(log) if log else
                  Text("... no events yet ...", style="dim", justify="center"))
        parts = [rule, events, rule, header, table]
        if hidden:
            parts.append(Text(_more(hidden), style="dim", no_wrap=True,
                              overflow="ellipsis"))
        # The screen's title, on its first line: the command and what it
        # was asked to do (LiveUI.command). Then the startup lines, in the
        # rows the block leaves less one for the blank line between them
        # and the block: each is one row (cut, not wrapped), and those that
        # do not fit are scrolled (LiveUI.scroll).
        command = ui.command_fields()
        title = []
        if command is not None:
            name, details = command
            title = [Text.assemble((name, _TITLE_STYLE), "  ", ", ".join(details),
                                   no_wrap=True, overflow="ellipsis")]
        height = (self._FIXED + max(1, len(log)) + len(shown)
                  + (1 if hidden else 0) + len(title))
        banner = _fit(ui, ui.console.size.height - height - 1)
        top = [*title, *banner]
        if top:
            parts[:0] = [*top, Text("")]
        return Group(*parts)


def _fit(ui: "LiveUI", room: int) -> List[Any]:
    """The startup lines in at most room rows, one row each: all of them
    when they fit. Otherwise a window of room - 1 of them, as far back
    from the last as the operator has scrolled (the last ones until they
    do, as a terminal shows them), and under it a line saying which they
    are and how to scroll."""
    from rich.text import Text

    lines = ui.banner()
    if room <= 0 or not lines:
        ui.scroll_window(0, 0)
        return []
    if len(lines) <= room:
        ui.scroll_window(0, 0)
        tail: List[Any] = []
    else:
        view = room - 1
        back = ui.scroll_window(view, len(lines) - view)
        first = len(lines) - view - back
        hint = f"startup lines {first + 1}-{first + view} of {len(lines)}"
        if ui.scrollable():
            hint += "  (\u2191/\u2193, PgUp/PgDn, Home/End or the wheel to scroll)"
        lines = lines[first:first + view]
        tail = [Text(hint, style="dim", no_wrap=True, overflow="ellipsis")]
    return [Text(line.expandtabs(), no_wrap=True, overflow="ellipsis")
            for line in lines] + tail


def _cap(rows: List[Tuple[str, Any]], limit: int) -> Tuple[list, list]:
    """The rows to draw and the rows to count, in at most limit lines (the
    count's line among them). All of them, in the order the agents first
    reported, when they fit; otherwise the ones longest at what they are
    doing first — a stuck agent stays in view."""
    if len(rows) <= limit:
        return rows, []
    rows = sorted(rows, key=lambda item: item[1].since or float("inf"))
    keep = max(0, limit - 1)
    return rows[:keep], rows[keep:]


def _more(hidden: List[Tuple[str, Any]]) -> str:
    """"+58 more: 41 prover, 12 verifier, 5 waiting" — the hidden rows
    counted by the first word of what they are doing, most first."""
    counts = collections.Counter(
        (row.role.split() or ["-"])[0] for _, row in hidden
    )
    return f"+{len(hidden)} more: " + ", ".join(
        f"{n} {role}" for role, n in counts.most_common()
    )


class _Sink(io.TextIOBase):
    """sys.stdout / sys.stderr while the block is up: a stray print from
    anywhere becomes a log line, by whole lines, instead of writing
    through the block."""

    def __init__(self, ui: "LiveUI", real: Any, err: bool) -> None:
        self._ui, self._real, self._err = ui, real, err
        self._partial = ""
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        with self._lock:
            *lines, self._partial = (self._partial + text).split("\n")
        for line in lines:
            self._ui.log(line, err=self._err)
        return len(text)

    def flush(self) -> None:
        with self._lock:
            line, self._partial = self._partial, ""
        if line:
            self._ui.log(line, err=self._err)

    def fileno(self) -> int:
        return self._real.fileno()

    def isatty(self) -> bool:
        return False

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return getattr(self._real, "encoding", "utf-8")


class LiveUI(PlainUI):
    """PlainUI's surface, drawn as one compact live block."""

    labels_lines = True

    def __init__(self) -> None:
        from rich.console import Console
        from rich.live import Live

        super().__init__()
        self.started = time.monotonic()
        self._header: Dict[str, str] = {}
        # The command line's echo (command()): the block's first line.
        self._command: Any = None
        self._lock = threading.Lock()
        self._recent: Deque[_Entry] = collections.deque(maxlen=LOG_LINES)
        # The lines printed before the block first comes up, which the
        # alternate screen would otherwise hide for the whole run: drawn
        # above the block (_Block). _shown_once: the block has been up, so
        # what prints now (a paused prompt, the end) is not among them.
        self._banner: List[str] = []
        self._shown_once = False
        # Scrolling them, when they do not all fit: how many lines back
        # from the last the window ends (0: at the last), and, from the
        # last draw, the window's height and how far back it can go.
        self._back = 0
        self._view = 0
        self._max_back = 0
        # The key listener (ui.input.HotKey) that calls scroll(), when there
        # is one (listen()): paused() takes the terminal back from it.
        self._keys: Any = None
        # Which agent each thread is, from its status() calls: its log
        # lines are labelled with it.
        self._agents: Dict[int, str] = {}
        # The terminal itself, held before _Sink takes sys.stdout's place.
        self._streams = (sys.stdout, sys.stderr)
        self.console = Console(file=sys.stdout)
        self._live = Live(
            _Block(self), console=self.console, refresh_per_second=2,
            transient=True, redirect_stdout=False, redirect_stderr=False,
            screen=True,
        )
        self._running = False
        # Set by close(), for good: a paused() that ends after it (a worker
        # answering a prompt the run has stopped waiting for) does not
        # bring the block back.
        self._closed = False
        self._pauses = 0
        # Whether the first of the pauses in progress took the block down,
        # so the last to end (on whichever thread) puts it back.
        self._resume = False
        # The threads inside paused(), by how deep: their log lines print,
        # being what the operator was paused for; every other thread's are
        # recorded, as under the block, rather than printed through it.
        self._pausing: Dict[int, int] = {}
        # Serialises taking the block on and off screen (start, close,
        # paused): never held while logging, which takes _lock.
        self._drawing = threading.RLock()

    # -- drawing on and off ------------------------------------------------

    # _running is true whenever a _Sink is sys.stdout or sys.stderr: a
    # log() with _running false prints to sys.stdout, and printed into a
    # sink it would be logged again, and again (RecursionError). So the
    # flag goes up before the sinks go in, and down after they come out.

    def _show(self) -> None:
        self._running = True
        self._shown_once = True
        sys.stdout = _Sink(self, self._streams[0], err=False)
        sys.stderr = _Sink(self, self._streams[1], err=True)
        self._live.start()

    def _hide(self) -> None:
        self._live.stop()
        sinks = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = self._streams
        self._running = False
        # The terminal back before the flush: a sink's flush logs, and
        # with the block off a log prints to sys.stdout.
        for sink in sinks:
            if isinstance(sink, _Sink):
                sink.flush()

    # -- the run's lifetime ------------------------------------------------

    def start(self) -> None:
        with self._drawing:
            if not self._running and not self._closed:
                self._show()

    def close(self) -> None:
        with self._drawing:
            with self._lock:
                # Once is enough: the shutdowns close early (the block down
                # before their notices) and their callers close again.
                # Nothing brings the block back after the first.
                if self._closed:
                    return
                self._closed = True
                # Closed in a pause that took the block down: its last
                # lines, and those held while paused, are nowhere on
                # screen, and the block will not come back to show them.
                paused_block = self._pauses > 0 and self._resume
            if self._running:
                self._hide()
            elif not paused_block:
                return
            # The block is gone (transient); its last lines stay behind.
            log = self.recent()
            if log:
                self.console.print(_log_lines(log))

    # -- PlainUI's surface -------------------------------------------------

    def log(self, message: str, verbose: bool = True, err: bool = False) -> None:
        if not verbose:
            return
        with self._lock:
            # Held only for a block that will come back to show it (or
            # close() to print it): with none, the line prints.
            held = (self._pauses and self._resume and not self._closed
                    and threading.get_ident() not in self._pausing)
        if not self._running and not held:
            super().log(message, verbose, err)
            if not self._shown_once:
                with self._lock:
                    self._banner.extend(message.splitlines())
            return
        text = _one_line(message)
        if not text:
            return
        agent = self._agents.get(threading.get_ident(), "")
        with self._lock:
            self._recent.append(_Entry(agent, _kind(message, err), text))

    def listen(self, keys: Any) -> None:
        """keys (a ui.input.HotKey made with on_scroll=self.scroll) reads
        the terminal while the block is up: paused() pauses it too, so a
        prompt's input() gets every key."""
        self._keys = keys

    def scrollable(self) -> bool:
        return bool(self._keys is not None and self._keys.available)

    def scroll(self, key: str) -> None:
        """A scroll key (ui.input._SCROLL_KEYS), from the listener's thread:
        moves the window over the startup lines and redraws at once."""
        with self._lock:
            step = {"up": 1, "down": -1, "page up": max(1, self._view),
                    "page down": -max(1, self._view)}.get(key, 0)
            if key == "home":
                back = self._max_back
            elif key == "end":
                back = 0
            else:
                back = self._back + step
            self._back = max(0, min(self._max_back, back))
        with self._drawing:
            if self._running:
                self._live.refresh()

    def scroll_window(self, view: int, max_back: int) -> int:
        """Record the window the block draws (view lines, at most max_back
        back from the last) and return how far back it is, kept within."""
        with self._lock:
            self._view, self._max_back = view, max_back
            self._back = max(0, min(max_back, self._back))
            return self._back

    def banner(self) -> List[str]:
        """The startup lines, without the blank lines at either end."""
        with self._lock:
            lines = list(self._banner)
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        return lines

    def recent(self) -> List[_Entry]:
        with self._lock:
            return list(self._recent)

    def status(self, agent: str, **fields: str) -> None:
        self._agents[threading.get_ident()] = agent
        super().status(agent, **fields)

    def done(self, agent: str) -> None:
        # A finished thread's label goes with its row, so the map does not
        # grow for the whole run. Only the thread's own entry, so a caller
        # retiring another thread's row keeps its label.
        self.forget(agent)
        super().done(agent)

    def label(self, agent: str) -> None:
        self._agents[threading.get_ident()] = agent

    def forget(self, agent: str) -> None:
        # Parallel verifiers start new threads for every check (label);
        # each drops its entry on the way out.
        ident = threading.get_ident()
        if self._agents.get(ident) == agent:
            self._agents.pop(ident, None)

    def header(self, **fields: Any) -> None:
        with self._lock:
            for key, value in fields.items():
                self._header[key] = "" if value is None else str(value)

    def command(self, name: str, details: list) -> None:
        with self._lock:
            self._command = (name, [str(d) for d in details])

    def command_fields(self) -> Any:
        """(name, details) from command(), or None before it."""
        with self._lock:
            return self._command

    def header_fields(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._header)

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        ident = threading.get_ident()
        # The key listener first, and outside _drawing: it waits for the
        # listener to be idle, and a scroll() in progress holds _drawing.
        keys = self._keys
        if keys is not None:
            keys.pause()
        try:
            with self._paused(ident):
                yield
        finally:
            if keys is not None:
                keys.resume()

    @contextlib.contextmanager
    def _paused(self, ident: int) -> Iterator[None]:
        with self._drawing:
            with self._lock:
                self._pauses += 1
                self._pausing[ident] = self._pausing.get(ident, 0) + 1
                first = self._pauses == 1
                if first:
                    self._resume = self._running
            if first and self._resume:
                self._hide()
        try:
            yield
        finally:
            with self._drawing:
                with self._lock:
                    last = self._pauses == 1
                    closed = self._closed
                try:
                    # The block back before the pause ends: until it is
                    # up, other threads' lines stay held, rather than
                    # printed to the terminal as it draws.
                    if last and self._resume and not closed:
                        self._show()
                finally:
                    with self._lock:
                        self._pauses -= 1
                        self._pausing[ident] -= 1
                        if not self._pausing[ident]:
                            del self._pausing[ident]
