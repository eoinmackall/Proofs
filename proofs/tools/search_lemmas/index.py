"""In-memory SQLite FTS5 indexes for lemma statements and proof text.

Each run builds its own statement index in a background thread when
search_lemmas is first offered. Stream refreshes (core/refresh.py) keep
it up to date. A separate index of proofs is built and updated on demand
by search_proofs. Neither is written to disk.

An index holds row numbers and words, not the texts themselves (a
contentless table). A search reads results from the caller's snapshot,
which may be older than the latest commit.

A query is never handed to FTS5's own query syntax, where a model's
backslash, hyphen or colon is a syntax error. It is split into units — a
"quoted phrase", a word, or a word ending in * (a prefix) — each unit
quoted, and the units joined with OR and ranked by BM25 (_expression), so
a lemma matching more of the rarer words ranks first. A unit is split
into words by the index's own tokenizer, so the query and indexed texts
are read the same way: case and accents folded, LaTeX's backslashes and
braces dropped (\\mathbb{F}_q reads as mathbb f q), English endings
stemmed (curves, curve).

A word found in more than PRUNE_FRACTION of all documents is dropped
from the query — the query's KEEP_RAREST rarest units always stay —
since matching it means visiting most of the index and it does next to
nothing for the ranking. Read frequencies from FTS5's live vocabulary for
the query's words only. Switching between proof snapshots can repeatedly
replace or remove the same document; old versions must not count.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple
from weakref import finalize

TOKENIZER = "porter unicode61"
PRUNE_FRACTION = 0.20
KEEP_RAREST = 3

# A unit of a query: a "quoted phrase", or a run of non-space characters.
_UNIT = re.compile(r'"([^"]*)"|(\S+)')


def _connect() -> sqlite3.Connection:
    """An in-memory database holding the index table (lemmas) and its word
    counts (vocab). Contentless, so the texts are not stored twice,
    where SQLite is new enough (3.43) to delete from such a table; a plain
    table otherwise. sqlite3.OperationalError when SQLite has no FTS5."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        conn.execute(
            f"CREATE VIRTUAL TABLE lemmas USING fts5(body, "
            f"tokenize='{TOKENIZER}', content='', contentless_delete=1)")
    except sqlite3.OperationalError as e:
        if "fts5" in str(e).lower() and "no such module" in str(e).lower():
            conn.close()
            raise
        conn.execute(f"CREATE VIRTUAL TABLE lemmas USING fts5(body, "
                     f"tokenize='{TOKENIZER}')")
    conn.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(lemmas, 'row')")
    return conn


def _scratch() -> sqlite3.Connection:
    """A table with the index's tokenizer, for splitting query units into
    the words the index holds: each word with its position (instance)."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute(f"CREATE VIRTUAL TABLE q USING fts5(s, tokenize='{TOKENIZER}')")
    conn.execute("CREATE VIRTUAL TABLE qv USING fts5vocab(q, 'instance')")
    return conn


def _quote(text: str) -> str:
    return '"' + text.replace('"', '""') + '"'


class LemmaIndex:
    """An index shared by a run's threads. start() returns at once;
    callers wait() before searching. build() is synchronous.
    error says why there is no index — no FTS5 in
    this SQLite, or a build that failed — and None while there is one, or
    may yet be."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._conn: Optional[sqlite3.Connection] = None
        self._scratch: Optional[sqlite3.Connection] = None
        self._ids: List[str] = []           # row number -> lemma id
        self._rows: Dict[str, int] = {}     # lemma id -> row number
        self._size = 0                    # live documents, not allocated row numbers
        # Changes made while the build runs, applied when it ends: a
        # text to put, or None for an id to remove.
        self._pending: Dict[str, Optional[str]] = {}
        self.error: Optional[str] = None
        self.reported = False

    @classmethod
    def start(cls, lemmas: Mapping[str, Mapping[str, object]]) -> "LemmaIndex":
        """An index of lemmas (a DAG's, keyed by id), building in the
        background. The caller holds the DAG lock, so no commit falls
        between the DAG lemmas came from and the first put()."""
        index = cls()
        texts = ((lid, str(node.get("statement") or "")) for lid, node in lemmas.items())
        threading.Thread(target=index._build, args=(texts,),
                         name="search-index", daemon=True).start()
        return index

    @classmethod
    def build(cls, texts: Iterable[tuple[str, str]]) -> "LemmaIndex":
        """Bulk index a stream of (lemma id, text) pairs, once each."""
        index = cls()
        index._build(texts)
        return index

    def failed(self) -> bool:
        """The build has ended without an index."""
        return self._ready.is_set() and self.error is not None

    def wait(self) -> Optional[str]:
        """Wait for the build; the error, when it ended without an index."""
        self._ready.wait()
        return self.error

    def _build(self, texts: Iterable[tuple[str, str]]) -> None:
        ids = []

        def rows():
            for n, (lid, text) in enumerate(texts):
                ids.append(lid)
                yield n, text

        try:
            conn = _connect()
            finalize(self, conn.close)
            conn.executemany("INSERT INTO lemmas(rowid, body) VALUES (?, ?)", rows())
            scratch = _scratch()
            finalize(self, scratch.close)
            with self._lock:
                self._conn, self._scratch = conn, scratch
                self._ids, self._size = ids, len(ids)
                self._rows = {lid: n for n, lid in enumerate(ids)}
                for lid, text in self._pending.items():
                    if text is None:
                        self._remove_locked(lid)
                    else:
                        self._put_locked(lid, text)
                self._pending.clear()
        except sqlite3.OperationalError as e:
            self.error = (f"this Python's SQLite has no FTS5 ({e})"
                          if "fts5" in str(e).lower() else f"the build failed: {e}")
        except Exception as e:  # a failed build loses the tool, not the run
            self.error = f"the build failed: {e}"
        finally:
            self._ready.set()

    # -- commits ------------------------------------------------------------

    def put(self, lemma_id: str, text: str) -> None:
        """Index a new lemma or replace an old version's words."""
        with self._lock:
            if self._conn is None:
                if self.error is None:
                    self._pending[lemma_id] = text
                return
            self._put_locked(lemma_id, text)

    def remove(self, lemma_id: str) -> None:
        """A lemma no longer in the DAG (a prune): its words leave the
        index. Keep its row number for the same id: a search on an older
        snapshot may restore it, and ties should page in the same order."""
        with self._lock:
            if self._conn is None:
                if self.error is None:
                    self._pending[lemma_id] = None
                return
            self._remove_locked(lemma_id)

    def _remove_locked(self, lemma_id: str) -> None:
        row = self._rows.get(lemma_id)
        if row is not None:
            deleted = self._conn.execute("DELETE FROM lemmas WHERE rowid = ?", (row,))
            self._size -= deleted.rowcount

    def _put_locked(self, lemma_id: str, text: str) -> None:
        row = self._rows.get(lemma_id)
        if row is None:
            row = len(self._ids)
            self._ids.append(lemma_id)
            self._rows[lemma_id] = row
        else:
            self._remove_locked(lemma_id)
        self._conn.execute(
            "INSERT INTO lemmas(rowid, body) VALUES (?, ?)", (row, text))
        self._size += 1

    # -- queries ------------------------------------------------------------

    def _units(self, query: str) -> List[Tuple[str, bool, List[str]]]:
        """The query's units as (text, is a prefix, the index words in
        it), those with no word left out (a lone $ or =)."""
        raw: List[Tuple[str, bool]] = []
        for phrase, chunk in _UNIT.findall(query):
            if phrase:
                raw.append((phrase, False))
            elif len(chunk) > 1 and chunk.endswith("*"):
                raw.append((chunk[:-1], True))
            else:
                raw.append((chunk, False))
        if not raw:
            return []
        scratch = self._scratch
        scratch.executemany("INSERT INTO q(rowid, s) VALUES (?, ?)",
                            ((n, text) for n, (text, _p) in enumerate(raw)))
        words: Dict[int, List[Tuple[int, str]]] = {}
        for term, doc, offset in scratch.execute("SELECT term, doc, offset FROM qv"):
            words.setdefault(doc, []).append((offset, term))
        scratch.execute("DELETE FROM q")
        return [(text, prefix, [t for _o, t in sorted(words[n])])
                for n, (text, prefix) in enumerate(raw) if n in words]

    def _expression(self, query: str, prune: bool) -> Optional[str]:
        """The FTS5 query for query (see the module docstring): its units,
        quoted, joined with OR. A unit holding a word no document has
        cannot match and is left out; prune drops the common ones. None
        when nothing is left to search for."""
        counts: dict[str, int] = {}

        def frequency(word: str) -> int:
            if word not in counts:
                row = self._conn.execute("SELECT doc FROM vocab WHERE term = ?", (word,)).fetchone()
                counts[word] = row[0] if row else 0
            return counts[word]

        kept: List[Tuple[str, bool]] = []
        counted: List[Tuple[int, str, bool]] = []
        for text, prefix, words in self._units(query):
            if prefix:              # its count is the sum of every completion
                kept.append((text, True))
                continue
            freq = min(map(frequency, words))
            if freq:
                counted.append((freq, text, False))
        counted.sort(key=lambda c: c[0])
        limit = PRUNE_FRACTION * self._size if prune else float("inf")
        for n, (freq, text, prefix) in enumerate(counted):
            if freq <= limit or n < KEEP_RAREST:
                kept.append((text, prefix))
        if not kept:
            return None
        return " OR ".join(_quote(text) + ("*" if prefix else "")
                           for text, prefix in kept)

    def search(self, query: str, want: Optional[int],
               accept: Callable[[str], bool]) -> List[str]:
        """The ids of the lemmas matching query, best first, that accept
        takes — at least want of them when there are that many (None for
        every one). The ranking is re-run with a larger limit when accept
        turns down too many of a batch."""
        with self._lock:
            expression = self._expression(query, prune=True)
            if expression is None:
                return []
            batch = None if want is None else 2 * want + 10
            while True:
                sql = "SELECT rowid FROM lemmas WHERE lemmas MATCH ? ORDER BY bm25(lemmas)"
                rows = (self._conn.execute(sql, (expression,)).fetchall()
                        if batch is None else
                        self._conn.execute(sql + " LIMIT ?", (expression, batch)).fetchall())
                out = [lid for lid in (self._ids[r] for (r,) in rows) if accept(lid)]
                if batch is None or len(out) >= want or len(rows) < batch:
                    return out
                batch *= 4

    def rank(self, query: str, statements: Mapping[str, str]) -> List[str]:
        """The ids of statements (id -> statement) that match query, best
        first, ranked among themselves: for a search narrowed to a few
        lemmas (the citers of one), where a temporary index of just those
        is quicker than the whole index filtered."""
        with self._lock:
            expression = self._expression(query, prune=False)
        if expression is None or not statements:
            return []
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute(f"CREATE VIRTUAL TABLE t USING fts5(s, tokenize='{TOKENIZER}')")
            ids = list(statements)
            conn.executemany("INSERT INTO t(rowid, s) VALUES (?, ?)",
                             ((n, statements[lid]) for n, lid in enumerate(ids)))
            return [ids[r] for (r,) in conn.execute(
                "SELECT rowid FROM t WHERE t MATCH ? ORDER BY bm25(t)", (expression,))]
        finally:
            conn.close()
