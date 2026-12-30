"""Terminal input: the hotkey that flips a run between automation and
manual selection, and the readers the manual menu (loops/manual.py) uses.

Two mechanisms, kept separate because they solve opposite problems:

  * The MENU (loops/manual.py) is line-oriented and reads with input()
    (ask). It opens at selection time in manual mode, or on demand via
    the one-time menu key. With the listener paused you get
    editing, backspace, and somewhere to type a lemma of your own. A
    pasted proof is read whole by read_block.

  * The HOTKEY is a single keystroke, for the opposite situation: a run is 900
    seconds into a prover call and you have changed your mind about who should
    be driving. Nothing can be read line-wise there, so a daemon thread
    watches stdin in cbreak mode and sets a flag that the loops check at
    several points per iteration. A separate event wakes the one-time
    menu even while all the workers are busy. The mode key toggles;
    because the loop is blocked on HTTP, the press is acknowledged as soon as
    the current call returns and takes effect at the next planning step.

The same listener reads the keys that scroll the live block's startup lines
(ui/live.py) — the arrows, Page Up/Down, Home and End, which kitty also sends
for the mouse wheel on the alternate screen — when it is given on_scroll, so
verify and repair start one for that alone (loops/schedule.py).

The two cannot both own the terminal, which is what `HotKey.paused()` is for:
it takes stdin out of cbreak mode, waits for the listener thread to actually
be idle, and only then lets the menu call input(). Skipping that wait is the
classic bug — the listener sits inside its 0.2 s read and swallows the first
character typed at the prompt.

Everything degrades quietly. No tty (nohup, a pipe, CI), no termios (Windows
falls back to msvcrt; anything else gets no listener at all): the hotkey
reports itself unavailable, `--mode manual` still works, and `--mode auto`
behaves exactly as it did before this module existed.
"""

from __future__ import annotations

import atexit
import codecs
import contextlib
import contextvars
import sys
import threading
import time
from typing import Any, Callable, List, Optional, Tuple

try:  # POSIX
    import os
    import select
    import termios
    import tty
    _HAVE_TERMIOS = True
except ImportError:  # pragma: no cover - Windows
    _HAVE_TERMIOS = False

try:  # Windows
    import msvcrt
    _HAVE_MSVCRT = True
except ImportError:
    _HAVE_MSVCRT = False


# The keys that scroll the live block's startup lines, by the sequences
# terminals send for them (normal and application cursor mode, and the
# variants for Home and End).
_SCROLL_KEYS = {
    "\x1b[A": "up", "\x1bOA": "up",
    "\x1b[B": "down", "\x1bOB": "down",
    "\x1b[5~": "page up", "\x1b[6~": "page down",
    "\x1b[H": "home", "\x1bOH": "home", "\x1b[1~": "home", "\x1b[7~": "home",
    "\x1b[F": "end", "\x1bOF": "end", "\x1b[4~": "end", "\x1b[8~": "end",
}


class HotKey:
    """Watches stdin for the mode toggle, menu shortcut and scrolling.

    Usage:

        hk = HotKey("h", on_press=lambda: print("manual mode queued"))
        hk.start()
        try:
            ...
            if hk.take():        # true exactly once per press
                go_manual()
        finally:
            hk.stop()
    """

    def __init__(
        self,
        keys: str = "h",
        enabled: bool = True,
        on_press: Optional[Any] = None,
        on_scroll: Optional[Callable[[str], None]] = None,
        menu_key: str = '',
    ) -> None:
        # The toggle keys, none when disabled. on_scroll, when given, is
        # called with a scroll key's name (_SCROLL_KEYS): the listener runs
        # for it even with no toggle keys.
        self.keys = {k.lower() for k in keys if k.strip()} if enabled else set()
        self.menu_key = menu_key.lower() if enabled else ''
        self.menu_requested = threading.Event()
        self.on_press = on_press
        self.on_scroll = on_scroll
        self.available = bool(
            (self.keys or self.menu_key or on_scroll is not None)
            and sys.stdin.isatty()
            and (_HAVE_TERMIOS or _HAVE_MSVCRT)
        )
        self._pressed = threading.Event()
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._idle = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._saved: Any = None
        # pause() / resume(): how many pauses are in progress, on any
        # thread (the menu, a live block's paused(), both at once). The
        # terminal is cooked from the first until the last ends.
        self._pauses = 0
        self._pause_lock = threading.Lock()

    # -- terminal mode -------------------------------------------------------
    def _to_cbreak(self) -> None:
        if not _HAVE_TERMIOS or not self.available:
            return
        fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        # Anything typed while we were in cooked mode is not a hotkey press.
        termios.tcflush(fd, termios.TCIFLUSH)

    def _to_cooked(self) -> None:
        if not _HAVE_TERMIOS or self._saved is None:
            return
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._saved)
        self._saved = None

    # -- key reading ---------------------------------------------------------
    def _read_key(self, timeout: float) -> str:
        """One character, or "" if none arrived within `timeout`.

        The timeout is what makes stop() and paused() possible at all: a bare
        blocking read cannot be interrupted, so the thread would outlive the
        run and keep eating keystrokes belonging to the shell.
        """
        if _HAVE_TERMIOS:
            ready, _, _ = select.select([sys.stdin], [], [], timeout)
            if not ready:
                return ""
            data = os.read(sys.stdin.fileno(), 1)
            if not data:    # end of input (the terminal hung up): ready
                raise EOFError  # at once, for ever, with nothing to read
            return data.decode(errors="ignore")
        if _HAVE_MSVCRT:  # pragma: no cover - Windows
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if msvcrt.kbhit():
                    return msvcrt.getwch()
                time.sleep(0.02)
        return ""

    def _read_escape(self) -> str:
        """The rest of an escape sequence whose ESC has just been read,
        ESC included: a key's bytes arrive together, so a pause between
        them means a bare Esc (returned as it is)."""
        seq = "\x1b"
        while len(seq) < 16:
            if _escape_at(seq, 0) is not None:
                break
            ch = self._read_key(0.05)
            if not ch:
                break
            seq += ch
        return seq

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._pause.is_set():
                self._idle.set()
                time.sleep(0.05)
                continue
            self._idle.clear()
            try:
                ch = self._read_key(0.2)
                if ch == "\x1b":
                    ch = self._read_escape()
            except (OSError, ValueError, EOFError):
                # stdin closed or hung up under us; nothing left to watch.
                break
            if len(ch) > 1:
                # A key's escape sequence: never a toggle key (an arrow
                # ends in a letter), a scroll key when it is one.
                name = _SCROLL_KEYS.get(ch)
                if name and self.on_scroll:
                    try:
                        self.on_scroll(name)
                    except Exception:
                        pass
                continue
            if ch and ch.lower() == self.menu_key:
                self.menu_requested.set()
                # Give the menu a chance to pause us before reading another key.
                self._pause.wait(0.2)
                continue
            if ch and ch.lower() in self.keys and not self._pressed.is_set():
                self._pressed.set()
                if self.on_press:
                    try:
                        self.on_press()
                    except Exception:
                        pass
        self._idle.set()

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> "HotKey":
        if not self.available or self._thread is not None:
            return self
        self._to_cbreak()
        self._thread = threading.Thread(
            target=self._run, name="hotkey", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._to_cooked()

    def take(self) -> bool:
        """True exactly once per press, then rearms."""
        if self._pressed.is_set():
            self._pressed.clear()
            return True
        return False

    def pause(self) -> None:
        """Hand the terminal back to line-oriented input() until the
        matching resume(). Pauses nest, on one thread or several: the
        terminal is cooked from the first until the last ends."""
        with self._pause_lock:
            self._pauses += 1
            if self._pauses > 1 or self._thread is None:
                return
            self._pause.set()
            self._idle.wait(timeout=1.0)   # let the thread finish any pending read
            self._to_cooked()

    def resume(self) -> None:
        with self._pause_lock:
            self._pauses = max(0, self._pauses - 1)
            # Stopped meanwhile: the terminal stays cooked (stop()).
            if self._pauses or self._thread is None or self._stop.is_set():
                return
            self._to_cbreak()
            self._pause.clear()

    @contextlib.contextmanager
    def paused(self):
        """Hand the terminal back to line-oriented input() for a while."""
        self.pause()
        try:
            yield
        finally:
            self.resume()

    def hint(self) -> str:
        if not self.available:
            return ""
        hints = []
        if self.keys:
            keys = "/".join(sorted(self.keys))
            hints.append(f"'{keys}' to switch between manual and auto")
        if self.menu_key:
            hints.append(f"'{self.menu_key}' to open the menu once")
        return f"(press {', '.join(hints)})" if hints else ""


class NullHotKey(HotKey):
    """Stand-in for runs with no terminal: never fires, never grabs stdin."""

    def __init__(self) -> None:
        super().__init__(keys="", enabled=False)


# A run can finish while the user is typing (even with just one worker).
# Apply the same cancellation to every nested prompt, including pasted proofs.
_menu_cancel: contextvars.ContextVar[Any] = contextvars.ContextVar('menu_cancel', default=None)


@contextlib.contextmanager
def menu_input(cancel: Any):
    token = _menu_cancel.set(cancel)
    try:
        yield
    finally:
        _menu_cancel.reset(token)


def _wait_for_input() -> bool:
    cancel = _menu_cancel.get()
    if cancel is None or not _HAVE_TERMIOS or not sys.stdin.isatty():
        return True
    while not cancel.is_set():
        if select.select([sys.stdin], [], [], 0.1)[0]:
            return True
    return False


def _line(prompt: str = '') -> str:
    if prompt:
        print(prompt, end='', flush=True)
    if not _wait_for_input():
        raise EOFError
    return input()


def ask(prompt: str) -> Optional[str]:
    """One line from the operator, stripped — or None at end of input
    (Ctrl-D, a closed stdin) or a KeyboardInterrupt. None is kept apart from
    any typed answer so each prompt decides what giving up means there: a
    "q" stood in for it once, and the statement prompt took it for a
    statement."""
    try:
        return _line(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


# Bracketed paste: a terminal that has it switched on wraps whatever is
# pasted in these markers, so a paste arrives as one block, newlines and
# all, and only a typed Enter submits.
_PASTE_ON, _PASTE_OFF = "\x1b[?2004h", "\x1b[?2004l"
_PASTE_START, _PASTE_END = "\x1b[200~", "\x1b[201~"
# Shift+Enter, in the terminals that report it apart from Enter at all:
# the kitty keyboard protocol and xterm's modifyOtherKeys.
_SHIFT_ENTER = ("\x1b[13;2u", "\x1b[27;2;13~")


# The terminal settings read_block replaced, while it holds the terminal
# raw: restored by read_block itself, or — when the process exits from
# another thread while the read is blocked (Ctrl-C in proofs run exits
# from the main thread) — by the atexit hook below, so the shell is never
# left without echo.
_RAW_SAVED: Optional[Tuple[int, Any]] = None


def _restore_terminal() -> None:
    global _RAW_SAVED
    if _RAW_SAVED is not None:
        fd, saved = _RAW_SAVED
        _RAW_SAVED = None
        try:
            sys.stdout.write(_PASTE_OFF)
            sys.stdout.flush()
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        except (OSError, ValueError, termios.error):
            pass


atexit.register(_restore_terminal)


def read_block(prompt: str, *, end: Optional[str] = None) -> Optional[str]:
    """A block of text, line breaks and all, from the operator — or None
    when they cancel (Ctrl-D on an empty block, or a KeyboardInterrupt
    where Ctrl-C raises one; in a proofs run, Ctrl-C stops the run as it
    does anywhere else).

    On a POSIX terminal the read is raw, with bracketed paste switched on:
    a paste arrives whole, newlines included, and a typed Enter submits.
    A line break is typed as Alt+Enter or Ctrl+J, both of which every
    terminal sends apart from Enter, or as Shift+Enter where the terminal
    sends that apart too (most send it as a plain Enter, which submits).
    Editing is minimal: Backspace, and Ctrl-U to clear the current line;
    other keys that move the cursor are ignored.

    With a single-character end marker, Enter adds a line break until
    the marker is typed on its own line. Ctrl-D cancels the whole message.
    Without a POSIX terminal, read lines up to that marker ('.' for proofs).
    """
    if not (_HAVE_TERMIOS and sys.stdin.isatty()):
        print(prompt, end='', flush=True)
        return _read_block_lines(end or '.')
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    raw = termios.tcgetattr(fd)
    # Characters one at a time and no echo (we echo), Enter (CR) kept apart
    # from Ctrl-J (LF), flow control off so Ctrl-S/Q are just keys. ISIG and
    # output processing stay on: Ctrl-C still interrupts, and "\n" still
    # prints as a new line.
    raw[0] &= ~(termios.ICRNL | termios.INLCR | termios.IXON)
    raw[3] &= ~(termios.ICANON | termios.ECHO | termios.IEXTEN)
    raw[6][termios.VMIN] = 1
    raw[6][termios.VTIME] = 0
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf: List[str] = []
    pending = ""      # undecided bytes of an escape sequence
    in_paste = False
    global _RAW_SAVED
    try:
        _RAW_SAVED = (fd, saved)
        termios.tcsetattr(fd, termios.TCSADRAIN, raw)
        # Leave canonical mode before inviting a paste: its line buffer
        # silently discards input beyond 4095 bytes on Linux.
        sys.stdout.write(_PASTE_ON + prompt)
        sys.stdout.flush()
        while True:
            if not _wait_for_input():
                return None
            data = os.read(fd, 4096)
            if not data:
                # End of input: the terminal hung up (an SSH session that
                # dropped). Read again, it would answer nothing at once,
                # for ever; this is a Ctrl-D.
                sys.stdout.write("\n")
                return None
            chunk = decoder.decode(data)
            text = pending + chunk
            pending = ""
            i = 0
            while i < len(text):
                if text.startswith("\x1b", i):
                    seq = _escape_at(text, i)
                    if seq is None:  # incomplete: wait for the rest
                        pending = text[i:]
                        break
                    i += len(seq)
                    if seq == _PASTE_START:
                        in_paste = True
                    elif seq == _PASTE_END:
                        in_paste = False
                    elif seq in ("\x1b\r", "\x1b\n") or seq in _SHIFT_ENTER:
                        _put(buf, "\n")
                    # any other sequence (arrows, function keys) is ignored
                    continue
                ch = text[i]
                i += 1
                if in_paste:
                    if ch == "\r":
                        if text.startswith("\n", i):
                            i += 1   # CRLF is one line break
                        _put(buf, "\n")
                    else:
                        _put(buf, ch)
                    continue
                if end is not None and ch in ('\r', '\n'):
                    if buf and buf[-1] == end and (len(buf) == 1 or buf[-2] == '\n'):
                        sys.stdout.write('\n')
                        return ''.join(buf[:-2])  # exclude the newline and marker
                    if ch == '\r' and text.startswith('\n', i):
                        i += 1
                    _put(buf, '\n')
                elif ch == "\r":
                    sys.stdout.write("\n")
                    return "".join(buf)
                elif ch == "\n":
                    _put(buf, "\n")
                elif ch == "\x04":   # Ctrl-D
                    if end is not None or not buf:
                        sys.stdout.write("\n")
                        return None
                elif ch in ("\x7f", "\x08"):
                    _backspace(buf)
                elif ch == "\x15":   # Ctrl-U
                    while buf and buf[-1] != "\n":
                        _backspace(buf)
                elif ch == "\t" or ch >= " ":
                    _put(buf, ch)
            sys.stdout.flush()
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        return None
    finally:
        _restore_terminal()


def _escape_at(text: str, i: int) -> Optional[str]:
    """The escape sequence starting at text[i] ("\\x1b"), or None when the
    text ends before the sequence does. Handles CSI sequences (ESC [ ...
    final byte), SS3 (ESC O x) and ESC followed by one character (Alt+key,
    Alt+Enter among them)."""
    if i + 1 >= len(text):
        return None
    nxt = text[i + 1]
    if nxt == "[":
        j = i + 2
        while j < len(text):
            if "\x40" <= text[j] <= "\x7e":
                return text[i:j + 1]
            j += 1
        return None
    if nxt == "O":
        return text[i:i + 3] if i + 2 < len(text) else None
    return text[i:i + 2]


def _put(buf: List[str], ch: str) -> None:
    """Append ch to the block and echo it."""
    buf.append(ch)
    sys.stdout.write(ch)


def _backspace(buf: List[str]) -> None:
    """Remove the last character from the block and from the screen. A
    removed line break moves the cursor back to the end of the line above
    (a line longer than the terminal is wide has wrapped, and the cursor
    lands on its last screen row instead — the text is right either way)."""
    if not buf:
        return
    ch = buf.pop()
    if ch != "\n":
        sys.stdout.write("\b \b")
        return
    line = "".join(buf).rsplit("\n", 1)[-1]
    sys.stdout.write("\x1b[A\r")
    if line:
        sys.stdout.write(f"\x1b[{len(line)}C")


def read_message() -> Optional[str]:
    """Use the proof reader's unbounded lines but require an explicit send."""
    return read_block('Message to the planner. Enter ! alone on a line to send; '
                      'empty message or Ctrl-D cancels.\n', end='!')


def _read_block_lines(end: str = '.') -> Optional[str]:
    """A proof can also end at EOF; never send an unfinished message."""
    if end == '.':
        print('  (end the proof with a line holding a single ".")')
    lines: List[str] = []
    while True:
        try:
            line = _line()
        except (EOFError, KeyboardInterrupt):
            print()
            return "\n".join(lines) if lines and end == '.' else None
        if line.strip() == end:
            return "\n".join(lines)
        lines.append(line)
