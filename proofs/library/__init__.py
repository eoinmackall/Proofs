"""The library: a conjecture's source material, searchable by the agents as
background, never citable.

    conjectures/NAME/references/             <- the sources: gitignored, this machine's
    conjectures/NAME/library/index.sqlite    <- their index: gitignored, built here
    conjectures/NAME/library/CONTENTS.md     <- the index's table of contents, generated

The sources are whatever the maintainer (or any user, on their own machine)
drops into references/: LaTeX, markdown, plain text — notes, papers, long
LLM conversations, forum threads. proofs library update cuts each into
passages (chunking.py), numbered from 1 in order, and, unless told not to,
asks the librarian model for a sentence or two placing each passage in its
source plus search keywords in standard notation (command.py), which is
what lets a search in one notation find a passage written in another. The
index is SQLite's FTS5 over each passage's text, that context and its
section, ranked by BM25.

The index keeps each source's whole text, so a source stays in the library
after its file is deleted from references/ — a large file can be indexed
and then removed from the disk — and proofs library build can cut it again.
A source leaves the library only by proofs library remove, once its file is
gone. CONTENTS.md (contents.py) is rewritten by every command that changes
the index; it is a view of the index, and editing it changes nothing.

Each machine builds its own index from its own sources; nothing here is
committed or shared, and nothing in it reaches a verifier or the DAG. The
planning agents, the prover and the reviser search and page through it with
search_library (tools/search_library): what they read there is background —
definitions, techniques, arguments, examples — and a result they need from
it is proved, as a lemma or inside a proof, never cited.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..tools.search_lemmas.index import TOKENIZER, _UNIT, _quote

LIBRARY_DIRNAME = "library"
INDEX_FILENAME = "index.sqlite"
CONTENTS_FILENAME = "CONTENTS.md"
SOURCES_DIRNAME = "references"
SCHEMA_VERSION = "3"

# Files the chunker can read. Anything else in references/ (PDFs, images)
# is skipped with a note: the directory is a drop zone.
TEXT_SUFFIXES = (".tex", ".latex", ".md", ".markdown", ".txt", ".text", ".rst")

# BM25 weights of the indexed columns: text, context, section. The context
# is the librarian's, in standard words and notation, so it counts double.
_WEIGHTS = (1.0, 2.0, 1.0)

_HAS_WORD = re.compile(r"\w")


class LibraryError(Exception):
    """The index cannot be read or written."""


def index_path(conjecture_root: Path) -> Path:
    return conjecture_root / LIBRARY_DIRNAME / INDEX_FILENAME


def contents_path(conjecture_root: Path) -> Path:
    return conjecture_root / LIBRARY_DIRNAME / CONTENTS_FILENAME


def sources_dir(conjecture_root: Path) -> Path:
    return conjecture_root / SOURCES_DIRNAME


def is_text(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES or path.suffix == ""


def sources(conjecture_root: Path) -> Tuple[List[Path], List[Path]]:
    """(the readable source files, the ones skipped), under references/
    at any depth, hidden files and directories left out, sorted."""
    base = sources_dir(conjecture_root)
    if not base.is_dir():
        return [], []
    found = sorted(p for p in base.rglob("*")
                   if p.is_file() and not any(part.startswith(".")
                                              for part in p.relative_to(base).parts))
    return [p for p in found if is_text(p)], [p for p in found if not is_text(p)]


def source_name(conjecture_root: Path, path: Path) -> str:
    """How a source is named in the index and to the agents: its path under
    references/."""
    return str(path.relative_to(sources_dir(conjecture_root)))


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# ----------------------------------------------------------------------------
# The index
# ----------------------------------------------------------------------------
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    # One row per source: its whole text and that text's hash, its suffix
    # (how it is cut), and whether every passage of it has the librarian's
    # context (0: some or all were indexed without, so an update with the
    # model will try them again).
    "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, "
    "suffix TEXT NOT NULL, text TEXT NOT NULL, contextualized INTEGER NOT NULL, "
    "passages INTEGER NOT NULL, indexed_at TEXT NOT NULL)",
    # seq numbers a source's passages from 1, in order; heading is the path
    # of headings above the passage, as a JSON list, and section the same
    # joined with " > " (what the search and the agents read); inner, the
    # paths of the headings that start inside it (for the outline).
    "CREATE TABLE IF NOT EXISTS passages(id INTEGER PRIMARY KEY, path TEXT NOT NULL, "
    "seq INTEGER NOT NULL, heading TEXT NOT NULL, inner TEXT NOT NULL, "
    "section TEXT NOT NULL, text TEXT NOT NULL, context TEXT NOT NULL, "
    "UNIQUE(path, seq))",
    f"CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(text, context, section, "
    f"tokenize='{TOKENIZER}')",
)


@dataclass
class Passage:
    source: str
    seq: int        # from 1
    of: int         # the source's passage count
    section: str
    text: str
    context: str


@dataclass
class Source:
    name: str
    sha256: str
    suffix: str
    contextualized: bool
    passages: int
    indexed_at: str


def open_index(conjecture_root: Path, create: bool = False,
               path: Optional[Path] = None) -> sqlite3.Connection:
    """The index's connection: read-only unless create, which makes the
    file and its tables when they are not there. LibraryError when there is
    no index (and not create), or it was built by another version. path:
    another file than the index (a build writes beside it, then swaps)."""
    path = path or index_path(conjecture_root)
    try:
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
            fresh = not path.exists()
            conn = sqlite3.connect(path)
            if fresh:
                for stmt in _SCHEMA:
                    conn.execute(stmt)
                conn.execute("INSERT INTO meta VALUES ('schema', ?)", (SCHEMA_VERSION,))
                conn.commit()
        else:
            if not path.is_file():
                raise LibraryError(f"no library index at {path}; run proofs library update")
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True,
                                   check_same_thread=False)
        have = conn.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
    except sqlite3.OperationalError as e:
        raise LibraryError(
            f"this Python's SQLite has no FTS5 ({e})" if "fts5" in str(e).lower()
            else f"{path} is not a library index this version can read ({e}); run "
                 f"proofs library build to make a new one") from e
    except sqlite3.DatabaseError as e:
        raise LibraryError(f"{path} is not a library index ({e}); run proofs "
                           f"library build to make a new one") from e
    if have is None or have[0] != SCHEMA_VERSION:
        conn.close()
        raise LibraryError(f"{path} was built by another version of proofs; run "
                           f"proofs library build to rebuild it")
    return conn


def indexed(conn: sqlite3.Connection) -> Dict[str, Source]:
    return {r[0]: Source(r[0], r[1], r[2], bool(r[3]), r[4], r[5]) for r in conn.execute(
        "SELECT path, sha256, suffix, contextualized, passages, indexed_at "
        "FROM files ORDER BY path")}


def stored_text(conn: sqlite3.Connection, source: str) -> str:
    row = conn.execute("SELECT text FROM files WHERE path = ?", (source,)).fetchone()
    return row[0] if row else ""


def count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM passages").fetchone()[0]


def missing_context(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM passages WHERE context = ''").fetchone()[0]


def remove_source(conn: sqlite3.Connection, source: str) -> None:
    ids = [i for (i,) in conn.execute("SELECT id FROM passages WHERE path = ?", (source,))]
    conn.executemany("DELETE FROM search WHERE rowid = ?", ((i,) for i in ids))
    conn.execute("DELETE FROM passages WHERE path = ?", (source,))
    conn.execute("DELETE FROM files WHERE path = ?", (source,))


def put_source(conn: sqlite3.Connection, source: str, text: str, suffix: str,
               passages: List[Tuple[List[str], List[List[str]], str, str]],
               contextualized: bool, when: str) -> None:
    """Replace a source and its passages, given as (heading path, the paths
    of the headings starting inside it, text, context), in order."""
    remove_source(conn, source)
    for seq, (heading, inner, body, context) in enumerate(passages, 1):
        section = " > ".join(heading)
        cur = conn.execute(
            "INSERT INTO passages(path, seq, heading, inner, section, text, context) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (source, seq, json.dumps(heading, ensure_ascii=False),
             json.dumps(inner, ensure_ascii=False), section, body, context))
        conn.execute("INSERT INTO search(rowid, text, context, section) VALUES (?, ?, ?, ?)",
                     (cur.lastrowid, body, context, section))
    conn.execute("INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?)",
                 (source, text_hash(text), suffix, text, int(contextualized),
                  len(passages), when))


def known_contexts(conn: sqlite3.Connection, source: str) -> Dict[str, str]:
    """{passage text: its context} for a source's passages that have one."""
    return dict(conn.execute(
        "SELECT text, context FROM passages WHERE path = ? AND context != ''", (source,)))


def expression(query: str) -> Optional[str]:
    """The FTS5 query for a model's query, never in FTS5's own syntax (a
    backslash or a colon would be a syntax error): its units — a "quoted
    phrase", a word, a word ending in * (a prefix) — each quoted, joined
    with OR, as search_lemmas does. A unit with no word character in it (a
    lone $ or =) holds nothing the index has, and is left out. None when
    nothing is left."""
    units = []
    for phrase, chunk in _UNIT.findall(query):
        text, prefix = (phrase, False) if phrase else (
            (chunk[:-1], True) if len(chunk) > 1 and chunk.endswith("*") else (chunk, False))
        if _HAS_WORD.search(text):
            units.append(_quote(text) + ("*" if prefix else ""))
    return " OR ".join(units) if units else None


_PASSAGE_COLUMNS = ("p.path, p.seq, f.passages, p.section, p.text, p.context "
                    "FROM passages p JOIN files f ON f.path = p.path")


def search(conn: sqlite3.Connection, query: str, limit: Optional[int],
           offset: int = 0, source: Optional[str] = None) -> List[Passage]:
    """The passages matching query, best first — in source only, when
    given: limit of them (None, every one) from offset."""
    expr = expression(query)
    if expr is None:
        return []
    where = "search MATCH ?" + (" AND p.path = ?" if source else "")
    params: list = [expr] + ([source] if source else [])
    sql = (f"SELECT {_PASSAGE_COLUMNS} JOIN search ON search.rowid = p.id WHERE {where} "
           f"ORDER BY bm25(search, {', '.join(map(str, _WEIGHTS))}) LIMIT ? OFFSET ?")
    rows = conn.execute(sql, params + [-1 if limit is None else limit, offset])
    return [Passage(*row) for row in rows]


def read(conn: sqlite3.Connection, source: str, first: int, n: int) -> List[Passage]:
    """Passages first .. first + n - 1 of source, those that exist."""
    rows = conn.execute(
        f"SELECT {_PASSAGE_COLUMNS} WHERE p.path = ? AND p.seq >= ? AND p.seq < ? "
        f"ORDER BY p.seq", (source, first, first + n))
    return [Passage(*row) for row in rows]


@dataclass
class OutlineEntry:
    depth: int
    title: str
    first: int
    last: int


def _label(text: str, context: str, width: int = 80) -> str:
    """A passage with no heading, named for the outline: the first sentence
    of its context, or else its first line, cut to width."""
    if context:
        line = context.split("\n", 1)[0]
        line = re.split(r"(?<=[.!?])\s", line, maxsplit=1)[0]
    else:
        line = next((l.strip() for l in text.split("\n") if l.strip()), "")
    line = " ".join(line.split())
    return line if len(line) <= width else line[:width - 1].rstrip() + "…"


def outline(conn: sqlite3.Connection, source: str) -> List[OutlineEntry]:
    """source's table of contents: each heading with the passages under it,
    nested by the path of headings above them; a heading that comes back
    later in the source is a new entry, so every range is unbroken. A
    passage under no heading is an entry of its own, named by _label. A
    heading that starts inside a passage (a section too short for a passage
    of its own) is listed at that passage's number."""
    out: List[OutlineEntry] = []
    open_: List[int] = []

    def enter(path: List[str], seq: int) -> None:
        nonlocal open_
        k = 0
        while k < len(open_) and k < len(path) and out[open_[k]].title == path[k]:
            k += 1
        open_ = open_[:k]
        for depth in range(k, len(path)):
            out.append(OutlineEntry(depth, path[depth], seq, seq))
            open_.append(len(out) - 1)
        for i in open_:
            out[i].last = seq

    for seq, heading, inner, text, context in conn.execute(
            "SELECT seq, heading, inner, text, context FROM passages WHERE path = ? "
            "ORDER BY seq", (source,)):
        path = json.loads(heading)
        if path:
            enter(path, seq)
        else:
            open_ = []
            out.append(OutlineEntry(0, _label(text, context), seq, seq))
        for later in json.loads(inner):
            enter(later, seq)
    return out


def span(first: int, last: int) -> str:
    return str(first) if first == last else f"{first}–{last}"


def on_disk(conjecture_root: Path) -> Dict[str, Path]:
    """{source name: path} for the readable files in references/."""
    files, _skipped = sources(conjecture_root)
    return {source_name(conjecture_root, p): p for p in files}


def stale(conjecture_root: Path, conn: sqlite3.Connection) -> Tuple[int, int, int]:
    """(new, changed, kept) sources: files in references/ not yet indexed,
    files whose contents changed since, and sources kept in the library
    whose file is gone."""
    have = indexed(conn)
    disk = on_disk(conjecture_root)
    new = sum(1 for n in disk if n not in have)
    changed = sum(1 for n, p in disk.items()
                  if n in have and have[n].sha256 != text_hash(read_source(p)))
    kept = sum(1 for n in have if n not in disk)
    return new, changed, kept
