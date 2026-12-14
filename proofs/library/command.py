"""proofs library update|build|remove|search|status DIR: the library's index.

    proofs library update DIR [--no-context] [backend flags]
        Index what is new or changed in DIR's references/. Each source is
        cut into passages (chunking.py), numbered from 1; unless
        --no-context, the librarian model (agents/library.md, the
        "librarian" route) writes a line of context and search keywords for
        each, a few passages per call, and a passage whose text the index
        already has context for keeps it. A source is committed to the index
        as soon as it is done, so an interrupted update loses only the
        source it was on, and the next one picks up from there. A source
        indexed without context (--no-context, or a call that failed) is
        tried again by the next update that has the model, from the text the
        index keeps, even when its file is gone. A source whose file has been
        deleted stays in the library.
    proofs library build DIR [--no-context] [backend flags]
        The same from an empty index, after a change to the chunking or to
        library.md, or to start over: every source is cut again, from its
        file, or from the text the old index kept when the file is gone.
    proofs library remove DIR NAME...
        Take sources whose file is gone out of the library. A source whose
        file is still in references/ is refused: the next update would add
        it back.
    proofs library search DIR QUERY... [-n N] [--source NAME]
        What search_library would give an agent for QUERY, in full, to
        judge the index by.
    proofs library status DIR
        The index's size, and what has changed in references/ since.

update, build and remove rewrite library/CONTENTS.md (contents.py). No
command here touches the DAG, and nothing it writes is committed.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import (LibraryError, contents_path, count, index_path, indexed,
               known_contexts, missing_context, on_disk, open_index, put_source,
               read_source, remove_source, search, source_name, sources, stale,
               stored_text, text_hash)
from . import contents as contents_mod
from .chunking import Chunk, chunk
from .. import llm
from ..cli.flags import add_backend_flags, add_settings_file_flag, model_flags
from ..core import certificates
from ..core.context import Context
from ..core.dag import load_file
from ..loops import models as models_mod
from ..loops import reasoning
from ..loops.json_repair import parse_json_or_none
from ..workspace import layout as workspace
from ..workspace import settings as settings_mod

ROLE = "librarian"
# Passages per librarian call, and the most characters of passage text one
# call carries; with the document's opening (OPENING_CHARS), a call stays
# a few thousand tokens.
BATCH_PASSAGES = 5
BATCH_CHARS = 9000
OPENING_CHARS = 2500

_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "passages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "context": {"type": "string"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["n", "context"],
            },
        },
    },
    "required": ["passages"],
}


def _batches_of(chunks: List[Chunk], todo: List[int]) -> List[List[int]]:
    """The passages numbered in todo, in batches for one call each."""
    out: List[List[int]] = [[]]
    size = 0
    for i in todo:
        c = chunks[i]
        if out[-1] and (len(out[-1]) >= BATCH_PASSAGES or size + len(c.text) > BATCH_CHARS):
            out.append([])
            size = 0
        out[-1].append(i)
        size += len(c.text)
    return [b for b in out if b]


def _opening(chunks: List[Chunk]) -> str:
    text = ""
    for c in chunks:
        if len(text) >= OPENING_CHARS:
            break
        text += ("\n\n" if text else "") + c.text
    return text[:OPENING_CHARS]


def contextualize(ctx: Context, system: str, source: str, chunks: List[Chunk],
                  verbose: bool, known: Optional[Dict[str, str]] = None,
                  ) -> Tuple[List[str], bool]:
    """The librarian's context for each passage ("" where a call gave
    none), and whether every passage got one. known maps a passage's text
    to the context the index already has for it: those are kept, and only
    the rest are asked for."""
    known = known or {}
    contexts = [known.get(c.text, "") for c in chunks]
    todo = [i for i, x in enumerate(contexts) if not x]
    opening = _opening(chunks)
    for batch in _batches_of(chunks, todo):
        user = (f"[Document: {source}]\n\nOpening of the document:\n{opening}\n\n"
                "Passages:\n\n"
                + "\n\n".join(f"[Passage {k}]\n{chunks[i].text}"
                              for k, i in enumerate(batch, 1)))
        content, status, _ = reasoning.reason(ctx, system, user, ROLE, verbose)
        if status or not content:
            why = {"ceiling": "ran out of its context window; its partial "
                              "work is discarded"}.get(status, status or "empty reply")
            ctx.ui.log(f"  {source}: no context for passages {batch[0] + 1}-"
                       f"{batch[-1] + 1} ({why}).", verbose)
            continue
        res = parse_json_or_none(content, expect=("passages",))
        if res is None:
            res = reasoning.extract(
                ctx, 'Copy each passage\'s n, context and keywords into "passages".',
                content, _SCHEMA, ROLE, verbose) or {}
        for item in res.get("passages") or []:
            if not isinstance(item, dict):
                continue
            k = item.get("n")
            if not isinstance(k, int) or not 1 <= k <= len(batch):
                continue
            text = str(item.get("context") or "").strip()
            keywords = [str(w).strip() for w in item.get("keywords") or []
                        if isinstance(w, str) and w.strip()]
            if keywords:
                text += ("\n" if text else "") + "Keywords: " + ", ".join(keywords)
            contexts[batch[k - 1]] = text
    return contexts, all(contexts)


def _index_source(ctx: Context, conn, name: str, text: str, suffix: str,
                  system: Optional[str], verbose: bool) -> None:
    """Cut one source, ask the librarian about the passages that need it,
    and commit it to the index."""
    chunks = chunk(text, suffix)
    if system is not None and chunks:
        known = known_contexts(conn, name)
        ask = sum(1 for c in chunks if c.text not in known)
        if ask:
            ctx.ui.log(f"  {name}: {len(chunks)} passage(s); asking the "
                       f"librarian about {ask} of them…", verbose)
        contexts, complete = contextualize(ctx, system, name, chunks, verbose, known)
    else:
        known = known_contexts(conn, name)
        contexts = [known.get(c.text, "") for c in chunks]
        complete = all(contexts)
    put_source(conn, name, text, suffix,
               [(c.heading, c.inner, c.text, x) for c, x in zip(chunks, contexts)],
               complete, certificates.now_iso())
    conn.commit()
    ctx.ui.log(f"  {name}: {len(chunks)} passage(s) indexed"
               + ("" if complete or system is None else
                  ", some without context (the next update retries them)")
               + ".", verbose)


def _kept_sources(root: Path, disk: Dict[str, Path]) -> Dict[str, Tuple[str, str]]:
    """{name: (text, suffix)} of the sources the current index keeps whose
    file is gone: what build cuts again from the index's copy. Read straight
    from its files table, so an index of another version (which build is
    there to replace) gives up its sources too; empty when there is no
    index. An index that is there but cannot be read (locked by another
    process, damaged) raises LibraryError: it may hold the only copy of a
    source, so build replaces nothing it could not read."""
    path = index_path(root)
    if not path.is_file():
        return {}
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT path, text, suffix FROM files").fetchall()
        finally:
            conn.close()
    except sqlite3.Error as e:
        raise LibraryError(
            f"cannot read the existing index {path} ({e}), which may hold the "
            f"only copy of sources whose files are gone; nothing was changed. "
            f"Try again once nothing else has it open — or, to discard it, "
            f"delete it and build again") from e
    return {n: (text, suffix) for n, text, suffix in rows if n not in disk}


def update(ctx: Context, root: Path, system: Optional[str], verbose: bool,
           rebuild: bool = False) -> int:
    """Bring the index up to date with references/ (see the module
    docstring); system is library.md, None for --no-context."""
    files, skipped = sources(root)
    disk = {source_name(root, p): p for p in files}
    carried: Dict[str, Tuple[str, str]] = {}
    target = index_path(root)
    building = target
    if rebuild:
        # Built beside the index and swapped in only once complete: the
        # sources the index keeps with their file gone exist nowhere else,
        # so an interrupted build must leave the old index whole.
        carried = _kept_sources(root, disk)
        building = target.with_name(target.name + ".building")
        for p in (building, building.with_name(building.name + "-journal")):
            if p.exists():
                p.unlink()
    conn = open_index(root, create=True, path=building)
    try:
        have = indexed(conn)
        for p in skipped:
            ctx.ui.log(f"  skipping {source_name(root, p)}: not a text file "
                       f"(.tex, .md, .txt, ...).", verbose)
        done = 0
        for name, path in disk.items():
            text = read_source(path)
            old = have.get(name)
            if old and old.sha256 == text_hash(text) and (old.contextualized or system is None):
                continue
            _index_source(ctx, conn, name, text, path.suffix.lower(), system, verbose)
            done += 1
        # Sources whose file is gone: cut again from the old index's copy on
        # a build; given their missing context, from this index's, on an
        # update with the model.
        for name, (text, suffix) in carried.items():
            _index_source(ctx, conn, name, text, suffix, system, verbose)
            done += 1
        if system is not None and not rebuild:
            for name, s in have.items():
                if name not in disk and not s.contextualized:
                    _index_source(ctx, conn, name, stored_text(conn, name), s.suffix,
                                  system, verbose)
                    done += 1
        if rebuild:
            conn.commit()
            conn.close()
            os.replace(building, target)
            # The old index's journal, if a write to it was interrupted,
            # would be rolled back into the new file on its next open.
            old_journal = target.with_name(target.name + "-journal")
            if old_journal.exists():
                old_journal.unlink()
            conn = open_index(root, create=True)
        kept = [n for n in indexed(conn) if n not in disk]
        total, missing = count(conn), missing_context(conn)
        n_sources = len(indexed(conn))
        contents = contents_mod.write(root, conn)
    finally:
        conn.close()
    ctx.ui.log(
        f"\n{index_path(root)}: {total} passage(s) from {n_sources} source(s); "
        f"{done} source(s) (re)indexed this time"
        + (f"; {len(kept)} kept with their file gone" if kept else "")
        + (f"; {missing} passage(s) without context" if missing else "")
        + f". Contents: {contents}", verbose)
    return 0


def remove(root: Path, names: List[str]) -> int:
    conn = open_index(root, create=True)
    try:
        have = indexed(conn)
        disk = on_disk(root)
        status = 0
        for name in names:
            if name not in have:
                print(f"{name}: not in the library (see {contents_path(root)}).",
                      file=sys.stderr)
                status = 1
            elif name in disk:
                print(f"{name}: its file is still in references/, so the next "
                      f"update would add it back; delete or move the file first.",
                      file=sys.stderr)
                status = 1
            else:
                remove_source(conn, name)
                conn.commit()
                print(f"{name}: removed from the library ({have[name].passages} passage(s)).")
        contents_mod.write(root, conn)
    finally:
        conn.close()
    return status


def _print_passage(p, label: str) -> None:
    print(f"[{label}] {p.source}, passage {p.seq} of {p.of}"
          + (f" — {p.section}" if p.section else ""))
    if p.context:
        print("    " + p.context.replace("\n", "\n    "))
    print()
    print(p.text)
    print()


def _print_search(root: Path, query: str, limit: int, source: Optional[str]) -> int:
    conn = open_index(root)
    try:
        found = search(conn, query, limit, source=source)
    finally:
        conn.close()
    if not found:
        print("No passage matched.")
        return 1
    for n, p in enumerate(found, 1):
        _print_passage(p, str(n))
    return 0


def _print_status(root: Path) -> int:
    path = index_path(root)
    files, skipped = sources(root)
    if not path.is_file():
        print(f"No library index yet ({len(files)} source file(s) in references/); "
              f"run proofs library update.")
        return 0
    conn = open_index(root)
    try:
        have = indexed(conn)
        total, missing = count(conn), missing_context(conn)
        new, changed, kept = stale(root, conn)
    finally:
        conn.close()
    print(f"{path}: {total} passage(s) from {len(have)} source(s)"
          + (f", {missing} without context" if missing else "") + ".")
    print(f"Contents: {contents_path(root)}")
    if new or changed:
        print(f"Out of date: {new} new and {changed} changed source(s) in "
              f"references/ since the last update; run proofs library update.")
    else:
        print("Up to date with references/.")
    if kept:
        print(f"{kept} source(s) kept with their file gone from references/ "
              f"(proofs library remove takes one out).")
    if skipped:
        print(f"{len(skipped)} file(s) in references/ are not text and are not indexed: "
              + ", ".join(source_name(root, p) for p in skipped[:5])
              + (", ..." if len(skipped) > 5 else ""))
    return 0


def run(action: str, dir_arg: str, rest: List[str], root: Optional[Path],
        user_id: str) -> int:
    prog = f"proofs library {action}"
    ap = argparse.ArgumentParser(prog=prog)
    if action in ("build", "update"):
        ap.add_argument("--no-context", action="store_true",
                        help="Index the passages without the librarian's context: "
                             "no model calls, plainer search.")
        ap.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable or disable console logging (default: --verbose)")
        add_backend_flags(ap)
        add_settings_file_flag(ap)
    elif action == "search":
        ap.add_argument("query", nargs="+", help="Words or \"quoted phrases\".")
        ap.add_argument("-n", "--limit", type=int, default=5,
                        help="How many passages to show (default: 5).")
        ap.add_argument("--source", default=None,
                        help="Search only this source (its name in CONTENTS.md).")
    elif action == "remove":
        ap.add_argument("names", nargs="+", metavar="NAME",
                        help="A source, named as in CONTENTS.md.")
    args = ap.parse_args(rest)

    try:
        conjecture = workspace.conjecture_dir(dir_arg, root)
        workspace.resolve(dir_arg, root)   # refuses an older format
    except workspace.ConjectureNotFound as e:
        ap.error(str(e))
        return 2
    try:
        if action == "search":
            return _print_search(conjecture, " ".join(args.query), max(args.limit, 1),
                                 args.source)
        if action == "status":
            return _print_status(conjecture)
        if action == "remove":
            return remove(conjecture, args.names)
        ctx = Context(user=user_id)
        system = None
        if not args.no_context:
            try:
                ctx.settings = settings_mod.resolve(args.settings)
                models_mod.connect(ctx, ctx.settings, model_flags(args), args.verbose,
                                   roles=(ROLE,))
            except (settings_mod.SettingsError, llm.RoutingError, llm.ProbeError) as e:
                ap.error(f"{e} (or pass --no-context to index without a model)")
                return 2
            paths = workspace.resolve(dir_arg, root)
            system = load_file(paths.prompts["library.md"])
            if not system:
                ap.error(f"prompt file {paths.prompts['library.md']} is missing or empty")
                return 2
        try:
            return update(ctx, conjecture, system, args.verbose,
                          rebuild=(action == "build"))
        except llm.ContextLengthError as e:
            ctx.ui.log(reasoning._context_length_message(e, e.model or ctx.models.for_role(ROLE)))
            return 1
        except llm.TerminalError as e:
            ctx.ui.log(reasoning.terminal_message(e))
            return 1
    except LibraryError as e:
        print(f"{prog}: {e}", file=sys.stderr)
        return 1
