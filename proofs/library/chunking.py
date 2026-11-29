"""Splitting a source file into passages.

The library's sources are whatever the maintainer drops into references/:
LaTeX files, markdown notes, long LLM conversations pasted as text, threads
copied from MathOverflow. Few have structure to lean on, so the split is by
size first and by structure where there is some:

  * The text is cut into blocks at blank lines (paragraphs), a heading line
    being a block of its own; inside a code fence nothing splits.
  * A heading — markdown's #..######, LaTeX's \\part..\\subsubsection —
    starts a new passage once the current one has some substance
    (MIN_CHARS), and names the passages under it (their section, as the
    path of headings above them).
  * Blocks are gathered into a passage until the next would carry it past
    TARGET_CHARS. A theorem-like block is kept with the proof that follows
    it, up to MAX_CHARS.
  * A block longer than MAX_CHARS (a conversation turn with no blank lines)
    is cut at line ends, then at sentence ends, then hard.
  * A passage ends with a short block (at most OVERLAP_CHARS) carried into
    the next one, so a sentence that leads into the next passage is read
    with it; never across a heading.

For LaTeX, the preamble (before \\begin{document}) and comments go first.
Sizes are in characters: about 600 tokens a passage at the three
characters a token LaTeX-heavy text runs to, so a search returning three
passages stays well inside the room left for tool results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

TARGET_CHARS = 1800
MAX_CHARS = 2400
MIN_CHARS = 400
OVERLAP_CHARS = 300

_MD_HEADING = re.compile(r"#{1,6}\s+(.+?)\s*#*\s*$")
_TEX_HEADING = re.compile(
    r"\\(part|chapter|section|subsection|subsubsection)\*?\s*(?:\[[^\]]*\])?\s*\{(.+)\}")
_TEX_LEVELS = {"part": 0, "chapter": 1, "section": 2, "subsection": 3, "subsubsection": 4}
_THEOREM_LIKE = re.compile(
    r"\s*(\\begin\{(theorem|lemma|proposition|corollary|claim|conjecture)\*?\}"
    r"|\**(Theorem|Lemma|Proposition|Corollary|Claim)\b)", re.IGNORECASE)
_PROOF_START = re.compile(r"\s*(\\begin\{proof\}|\**Proof\b)", re.IGNORECASE)
_TEX_COMMENT = re.compile(r"(?<!\\)%.*$", re.MULTILINE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    heading: List[str]      # the headings above it, outermost first
    text: str
    # The heading paths of the headings that start inside it (a section too
    # short for a passage of its own), in order: the outline lists them too.
    inner: List[List[str]] = field(default_factory=list)

    @property
    def section(self) -> str:
        return " > ".join(self.heading)


def _is_latex(text: str, suffix: str) -> bool:
    return suffix in (".tex", ".latex") or "\\begin{document}" in text


def _clean(text: str, suffix: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    if _is_latex(text, suffix):
        begin = text.find("\\begin{document}")
        if begin >= 0:
            text = text[begin + len("\\begin{document}"):]
        end = text.find("\\end{document}")
        if end >= 0:
            text = text[:end]
        text = _TEX_COMMENT.sub("", text)
    return text


def _heading(line: str) -> Optional[Tuple[int, str]]:
    """(level, title) when line is a heading."""
    m = _MD_HEADING.match(line)
    if m:
        return len(line) - len(line.lstrip("#")), m.group(1).strip()
    m = _TEX_HEADING.match(line.strip())
    if m:
        return _TEX_LEVELS[m.group(1)], m.group(2).strip()
    return None


def _blocks(text: str) -> List[Tuple[str, Optional[Tuple[int, str]]]]:
    """The text's blocks, each with its heading when it is one: a blank
    line ends a block, and a heading is a block of its own. Inside a code
    fence (``` or ~~~) nothing is a heading and blank lines do not split,
    so a shell comment is not read as a section."""
    out: List[Tuple[str, Optional[Tuple[int, str]]]] = []
    current: List[str] = []
    fence = False

    def end() -> None:
        if current and "".join(current).strip():
            out.append(("\n".join(current), None))
        current.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            fence = not fence
            current.append(line)
            continue
        if fence:
            current.append(line)
            continue
        if not stripped:
            end()
            continue
        h = _heading(line)
        if h is not None:
            end()
            out.append((line, h))
            continue
        current.append(line)
    end()
    return out


def _split_long(block: str) -> List[str]:
    """A block too long for one passage, in pieces of at most TARGET_CHARS
    where line or sentence ends allow, MAX_CHARS where they do not."""
    pieces: List[str] = []
    for unit_re in ("\n", _SENTENCE_END):
        units = block.split(unit_re) if unit_re == "\n" else unit_re.split(block)
        joiner = "\n" if unit_re == "\n" else " "
        if len(units) > 1 and max(len(u) for u in units) <= MAX_CHARS:
            current = ""
            for u in units:
                if current and len(current) + len(joiner) + len(u) > TARGET_CHARS:
                    pieces.append(current)
                    current = u
                else:
                    current = f"{current}{joiner}{u}" if current else u
            if current:
                pieces.append(current)
            return pieces
    # A line and a sentence too long for a passage: fall back to sentences
    # with each overlong one cut hard.
    for s in _SENTENCE_END.split(block):
        while len(s) > MAX_CHARS:
            pieces.append(s[:MAX_CHARS])
            s = s[MAX_CHARS:]
        if s.strip():
            pieces.append(s)
    return pieces


def chunk(text: str, suffix: str = "") -> List[Chunk]:
    """The passages of one source file's text (see the module docstring)."""
    text = _clean(text, suffix)
    blocks: List[Tuple[str, Optional[Tuple[int, str]]]] = []
    for b, h in _blocks(text):
        if h is None and len(b) > MAX_CHARS:
            blocks.extend((piece, None) for piece in _split_long(b))
        else:
            blocks.append((b, h))

    out: List[Chunk] = []
    stack: List[Tuple[int, str]] = []
    current: List[str] = []
    size = 0
    heading: List[str] = []
    inner: List[List[str]] = []

    def flush(carry: bool) -> None:
        nonlocal current, size, inner
        if current:
            out.append(Chunk(list(heading), "\n\n".join(current), inner))
        inner = []
        last = current[-1] if current else ""
        current, size = [], 0
        if carry and last and len(last) <= OVERLAP_CHARS and len(out[-1].text) > len(last):
            current, size = [last], len(last)

    for block, h in blocks:
        if h is not None:
            if size >= MIN_CHARS:
                flush(carry=False)
            level, title = h
            stack = [(lv, t) for lv, t in stack if lv < level] + [(level, title)]
            if not current:
                heading = [t for _lv, t in stack]
        keep_with_proof = (bool(current) and _THEOREM_LIKE.match(current[-1])
                           and _PROOF_START.match(block)
                           and size + len(block) <= MAX_CHARS)
        if current and size + len(block) > TARGET_CHARS and not keep_with_proof:
            flush(carry=True)
        if not current:
            heading = [t for _lv, t in stack]
        current.append(block)
        size += len(block) + 2
        if h is not None and len(current) > 1:
            inner.append([t for _lv, t in stack])
    flush(carry=False)
    return out
