"""search_library: how an agent reads the conjecture's library.

The library (proofs/library) is the conjecture's source material on this
machine — notes, papers, conversations — cut into passages numbered from 1
in each source, and indexed by proofs library update. The tool has three
modes, by which arguments a call passes:

  * query (and optionally source): search by words or phrases, best match
    first, everywhere or in one source;
  * source and passage (and optionally count): read passages by number, to
    page backward or forward from one a search found;
  * source alone: the source's outline, each heading with the numbers of
    the passages under it (library.outline, as CONTENTS.md shows it).

A passage comes back whole: its source, its number and how many the source
has, its section, the librarian's line of context, and the text.

It is offered to the agents that plan and prove (LIBRARY_ROLES) whenever
the index has passages, and never to a verifier: a verifier judges a proof
by the statements it cites, and a library passage is not one. The hint
says so to the agents offered it: a passage is background, it may be
wrong, and it is never cited. The planning agents are told to turn a
result they would use into a candidate lemma, which once proved can be.

The index is opened read-only for each call, so the threads of a parallel
run share nothing but the file, and an update running beside a run is
seen by its next call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ... import library
from ..base import Tool, fit_entries

LIBRARY_ROLES = ("planner", "lemma_generator", "prover", "reviser")
PLANNING_ROLES = ("planner", "lemma_generator")

NO_MATCH = ("No passage matched. Try other words, the standard name of a "
            "result or object, or the other notation (LaTeX or Unicode).")

_HINT = (
    "search_library searches the conjecture's library: notes, papers and "
    "conversations collected for this conjecture, as passages numbered "
    "within each source; when a passage starts or stops mid-argument, read "
    "the ones around it by number, or a source's outline. Use it as "
    "background for your reasoning: definitions, techniques, arguments, "
    "examples. A passage is not a proved result and may be wrong, so check "
    "what you take from it; never cite a passage or a result in it (cite "
    "only proved lemmas and axioms)."
)
_HINT_PLANNING = (
    " When a result in the library would help, propose it as a candidate "
    "lemma, stated so it stands on its own; once proved, it can be cited."
)
_HINT_PROVING = (
    " A result you need from a passage must be proved in full where you "
    "use it."
)


def _whole(value: Any, name: str, least: int) -> Optional[str]:
    """An error when value is not a whole number of at least least."""
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        return f'error: "{name}" must be a whole number, {least} or more'
    return None


def _entry(p: "library.Passage") -> Dict[str, Any]:
    e: Dict[str, Any] = {"source": p.source, "passage": p.seq, "of": p.of}
    if p.section:
        e["section"] = p.section
    if p.context:
        e["context"] = p.context
    e["text"] = p.text
    return e


def library_search(root: Path, role: str, max_library: int = 3) -> Tool:
    """search_library over the index of the conjecture at root, for an agent
    in role. One call returns at most max_library passages
    (tools.max_library; -1, no limit), searching or reading."""

    def handler(args: Dict[str, Any], budget: Optional[int] = None) -> str:
        query = args.get("query")
        query = query.strip() if isinstance(query, str) else ""
        source = args.get("source")
        source = source.strip() if isinstance(source, str) else ""
        offset = args.get("offset", 0)
        passage = args.get("passage")
        n = args.get("count", 1)
        for value, name, least in ((offset, "offset", 0), (n, "count", 1)):
            err = _whole(value, name, least)
            if err:
                return err
        if passage is not None:
            err = _whole(passage, "passage", 1)
            if err:
                return err
        if query and passage is not None:
            return 'error: pass "query" to search, or "source" and "passage" to read; not both'
        if not query and not source:
            return ('error: pass "query" to search, "source" and "passage" to read '
                    'passages, or "source" alone for its outline')
        try:
            conn = library.open_index(root)
        except library.LibraryError as e:
            return f"error: the library is unavailable: {e}"
        try:
            if source and source not in library.indexed(conn):
                return (f'error: no source named {source!r} in the library; use a '
                        'source as a search result names it')
            if not query and passage is None:
                return _outline(conn, source, budget)
            if query:
                want = None if max_library < 0 else max_library + 1
                found = library.search(conn, query, want, offset, source or None)
                page = found if max_library < 0 else found[:max_library]
                more = max_library >= 0 and len(found) > max_library
            else:
                n = n if max_library < 0 else min(n, max_library)
                page = library.read(conn, source, passage, n)
                more = False
                if not page:
                    return f"error: {source} has no passage {passage}"
        finally:
            conn.close()
        entries = [_entry(p) for p in page]

        def render(kept: List[Dict[str, Any]], left_out: int) -> str:
            out: Dict[str, Any] = {"passages": kept}
            if query and not kept and not left_out:
                out["note"] = NO_MATCH if offset == 0 else "No more results."
            if query and (more or left_out):
                out["more"] = True
                out["next_offset"] = offset + len(kept)
            if left_out:
                out["note"] = (
                    f"{left_out} more passages were left out: room in the "
                    "context window is running out. Answer with what you have"
                    + (", or search again from next_offset." if query else "."))
            return json.dumps(out, indent=2, ensure_ascii=False)

        return fit_entries(entries, render, budget)

    per_call = "" if max_library < 0 else f" At most {max_library} passages per call."
    hint = _HINT + (_HINT_PLANNING if role in PLANNING_ROLES else _HINT_PROVING)
    return Tool(
        name="search_library",
        description=(
            "Read the conjecture's library (notes, papers, conversations), cut "
            "into passages numbered from 1 in each source. Pass query to "
            "search, best match first (add source to search one source only); "
            "source and passage to read passages by number, to page backward "
            "or forward from a result (count reads several in a row); or "
            "source alone for its outline: each heading with the numbers of "
            "its passages. Passages are background to read, never to cite, and "
            "possibly wrong." + per_call
            + " For more search results, search again with next_offset as offset."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": 'Words or "quoted phrases"; a word '
                                         "ending in * matches every word it begins."},
                "source": {"type": "string",
                           "description": "A source, named as a result names it."},
                "passage": {"type": "integer", "minimum": 1,
                            "description": "With source: the number of the "
                                           "passage to read."},
                "count": {"type": "integer", "minimum": 1,
                          "description": "With source and passage: how many "
                                         "passages to read from it (default 1)."},
                "offset": {"type": "integer", "minimum": 0,
                           "description": "Skip this many search results: the "
                                          "next_offset of an earlier search."},
            },
        },
        handler=handler,
        takes_budget=True,
        hint=hint,
    )


def _outline(conn: Any, source: str, budget: Optional[int]) -> str:
    """source's outline as the tool returns it, cut to budget at a whole
    entry."""
    of = library.indexed(conn)[source].passages
    entries = [{"passages": library.span(e.first, e.last), "depth": e.depth,
                "title": e.title} for e in library.outline(conn, source)]

    def render(kept: List[Dict[str, Any]], left_out: int) -> str:
        out: Dict[str, Any] = {"source": source, "passages": of, "outline": kept}
        if left_out:
            out["note"] = (f"{left_out} more outline entries were left out: room "
                           "in the context window is running out.")
        return json.dumps(out, indent=2, ensure_ascii=False)

    return fit_entries(entries, render, budget)


class SearchLibrary:
    """The plug-in: offered to the planning and proving agents when the
    conjecture's library index has passages. Whether it has, and whether
    references/ has changed since it was built, is looked up once a run
    (Context.run.library), and the second said once."""

    name = "search_library"

    def offer(self, ctx: Any, call: Any) -> Optional[Tool]:
        if call.role not in LIBRARY_ROLES or not ctx.paths.conjecture_root:
            return None
        root = Path(ctx.paths.conjecture_root)
        state = ctx.run.library
        if state is None:
            state = ctx.run.library = _look(ctx, root)
        if not state:
            return None
        return library_search(root, call.role, max_library=ctx.settings.max_library)


def _look(ctx: Any, root: Path) -> bool:
    """Whether the library can be offered, saying once why not when there
    are sources but no usable index, and when the index is out of date."""
    if not library.index_path(root).is_file():
        files, _ = library.sources(root)
        if files:
            ctx.ui.log(f"note: references/ has {len(files)} source file(s) but no "
                       f"library index; run proofs library update to let the agents "
                       f"search them.", err=True)
        return False
    try:
        conn = library.open_index(root)
    except library.LibraryError as e:
        ctx.ui.log(f"note: search_library is not offered: {e}", err=True)
        return False
    try:
        n = library.count(conn)
        new, changed, _kept = library.stale(root, conn)
    finally:
        conn.close()
    if new or changed:
        ctx.ui.log(f"note: the library index is out of date ({new} new and "
                   f"{changed} changed source(s) in references/); run proofs "
                   f"library update.", err=True)
    return n > 0
