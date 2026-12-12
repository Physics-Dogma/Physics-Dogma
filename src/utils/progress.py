"""Progress of long preparation steps: text bars on the command line and a progress file between processes.

* :func:`text_bar`: a fixed-width text bar of a fraction, ``[######------]``.
* :func:`fmt_duration`: a wall time as ``42 s``, ``3:05`` or ``1:02:03``.
* :class:`ProgressLine`: one status line that is rewritten in place (``\\r``) when the stream is a
  terminal, and printed as a new line every ``every`` seconds otherwise (logs, pipes).
* :class:`ProgressFile`: a small JSON status a child process writes (atomically, at most every
  ``every`` seconds) and its parent polls with :func:`read_progress`.

No dependency beyond the standard library.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path


def text_bar(frac: float | None, width: int = 20) -> str:
    """``[####----]`` filled to ``frac`` (clipped to [0, 1]); unknown fraction: ``[ ?? ]`` of the same width."""
    if frac is None:
        return "[" + "?".center(width) + "]"
    n = int(round(width * min(max(float(frac), 0.0), 1.0)))
    return "[" + "#" * n + "-" * (width - n) + "]"


def fmt_duration(seconds: float | None) -> str:
    """Wall time for a status line: ``42 s`` below a minute, then ``m:ss``, then ``h:mm:ss``; ``?`` if unknown."""
    if seconds is None or seconds != seconds or seconds < 0:
        return "?"
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


class ProgressLine:
    """A status line on ``stream`` (default stdout). Terminal: :meth:`update` rewrites the line in
    place (cut to the terminal width); otherwise a line is printed when ``every`` seconds have passed
    since the last one (or with ``force``). :meth:`print` writes a permanent line (above the status
    line on a terminal), :meth:`close` ends the status line."""

    def __init__(self, stream=None, *, every: float = 5.0, tty: bool | None = None, clock=time.monotonic) -> None:
        self.stream = sys.stdout if stream is None else stream
        self.every = float(every)
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)()) if tty is None else bool(tty)
        self.clock = clock
        self._last = -float("inf")  # clock of the last printed line (not a terminal)
        self._shown = 0             # characters of the status line on the terminal
        self.text = ""

    @property
    def width(self) -> int | None:
        """Columns of the terminal (None when not a terminal: lines are not cut)."""
        return shutil.get_terminal_size((100, 24)).columns if self.tty else None

    def update(self, text: str, *, force: bool = False) -> None:
        self.text = text
        if self.tty:
            cols = self.width
            t = text if len(text) < cols else text[: max(cols - 2, 1)] + "…"
            self.stream.write("\r" + t + " " * max(self._shown - len(t), 0))
            self._shown = len(t)
            self.stream.flush()
            return
        now = self.clock()
        if force or now - self._last >= self.every:
            self._last = now
            self.stream.write(text + "\n")
            self.stream.flush()

    def print(self, text: str) -> None:
        if self.tty and self._shown:
            self.stream.write("\r" + " " * self._shown + "\r")
            self.stream.write(text + "\n")
            self.stream.write(self.text[: self._shown])
        else:
            self.stream.write(text + "\n")
        self.stream.flush()

    def close(self, keep: bool = True) -> None:
        """End the status line (terminal: keep its last text and move to a new line, or with
        ``keep=False`` erase it)."""
        if self.tty and self._shown:
            self.stream.write("\n" if keep else "\r" + " " * self._shown + "\r")
            self.stream.flush()
        self._shown = 0


class ProgressFile:
    """JSON status written by a running process for a parent that polls it: :meth:`write` merges the
    given fields into the status and writes it (to a temporary file, then renamed, so a reader never
    sees half a file) when ``every`` seconds have passed since the last write, or with ``force``.
    ``written`` (the wall clock, ``time.time()``) is added to every write."""

    def __init__(self, path, *, every: float = 0.5) -> None:
        self.path = Path(path)
        self.every = float(every)
        self.data: dict = {}
        self._last = -float("inf")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, *, force: bool = False, **fields) -> None:
        self.data.update(fields)
        now = time.monotonic()
        if not force and now - self._last < self.every:
            return
        self._last = now
        self.data["written"] = time.time()
        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.data, default=float))
        os.replace(tmp, self.path)


def read_progress(path) -> dict:
    """The status of a :class:`ProgressFile` (empty if not written yet or unreadable)."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
