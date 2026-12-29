"""Line-by-line output: what the run prints when no live renderer is
installed (not on a terminal, or --no-verbose)."""

from __future__ import annotations

import contextlib
import sys
import threading
from typing import Iterator

from .status import Board


class PlainUI:
    """Every message the run writes goes through log(), so --no-verbose
    silences everything that passes verbose. The status board is kept but
    not drawn: in plain output the log lines are the record."""

    # Whether a log line is shown with the agent that logged it (LiveUI):
    # plain lines are not, so the walks of verify and repair prefix each
    # worker's lines with its name instead (loops/schedule.py).
    labels_lines = False

    def __init__(self) -> None:
        self.board = Board()
        self._output = threading.Lock()
        self._held: list[tuple[str, bool]] = []
        self._reader: int | None = None

    def log(self, message: str, verbose: bool = True, err: bool = False) -> None:
        """One message: to stdout, or to stderr with err (warnings and the
        interrupt notices). verbose False drops it."""
        if verbose:
            with self._output:
                if self._reader is not None and self._reader != threading.get_ident():
                    self._held.append((message, err))
                else:
                    print(message, file=sys.stderr if err else sys.stdout)

    def header(self, **fields: object) -> None:
        """The run-wide line a live renderer draws above the board
        (conjecture, model, run, iteration); not drawn here."""

    def command(self, name: str, details: list) -> None:
        """The command the run is ("proofs run") and what it was asked to
        do (cli.flags.command_line), which a live renderer draws as the
        block's first line; not drawn here, where the command line is in
        the shell's history above."""

    def start(self) -> None:
        """Begin drawing (a live renderer); nothing to do here."""

    def close(self) -> None:
        """Flush output even when shutting down during a menu read."""
        self._flush_held()

    def _flush_held(self) -> None:
        with self._output:
            for message, err in self._held:
                print(message, file=sys.stderr if err else sys.stdout)
            self._held.clear()
            self._reader = None

    def status(self, agent: str, **fields: str) -> None:
        """Update agent's row on the board (ui.status)."""
        self.board.update(agent, **fields)

    def done(self, agent: str) -> None:
        """agent has stopped: its row goes."""
        self.board.remove(agent)

    def label(self, agent: str) -> None:
        """The calling thread's log lines are agent's, though agent has no
        row of its own (a parallel verifier, fan_out). Nothing to do here:
        plain lines carry no label; a live renderer keeps it (LiveUI)."""

    def forget(self, agent: str) -> None:
        """The calling thread, which was agent, is leaving without a row to
        retire (label). Nothing to do here; a live renderer drops the
        thread's label (LiveUI)."""

    def listen(self, keys: object) -> None:
        """The key listener reading the terminal (LiveUI scrolls with it);
        nothing to do here."""

    @contextlib.contextmanager
    def paused(self) -> Iterator[None]:
        """Hold workers' lines while the operator types, without blocking the workers."""
        with self._output:
            outer = self._reader is None
            if outer:
                self._reader = threading.get_ident()
        try:
            yield
        finally:
            if outer:
                self._flush_held()
