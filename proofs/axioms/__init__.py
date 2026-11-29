"""The axioms: a conjecture's small, hand-written list of results its proofs
may cite without proving, and the lock that pins them.

    conjectures/NAME/axioms.toml     <- committed, written by the maintainer
    conjectures/NAME/axioms.lock     <- committed, written by proofs axioms

axioms.toml holds one table per axiom, keyed by its id:

    [grh]
    slogan = "Generalized Riemann Hypothesis"
    statement = '''
    For every Dirichlet character $\\chi$, every nontrivial zero of
    $L(s, \\chi)$ has real part $\\tfrac12$.'''
    source = "arXiv:XXXX.XXXXX, Theorem 1.1"

statement is required and is what the prover cites, what the verifiers check
a citation against, and what the Merkle hash pins (merkle.axiom_hash): a
lemma citing an axiom is hashed over its statement, so a new statement sends
every lemma citing it back to verification. slogan and source are optional
and never hashed. A literal string ('''...''') takes LaTeX as it is, with no
backslash escaping.

An id is a TOML bare key without dots (letters, digits, _ and -): it can
never look like a lemma id (<user_id>/<run_id>/<hex>).

The lock
--------
axioms.lock records, for every id the conjecture has ever had, the hash of
its statement and whether it is active or retired (removed from
axioms.toml). Every command that reads the DAG checks axioms.toml against
it (load()) and stops on a difference, so an edit to an axiom never reaches
the DAG by accident. Two commands move the lock:

  * proofs axioms lock: takes new axioms, and restores a retired id whose
    statement is the one it had. Neither can invalidate a certificate.
  * proofs axioms update: also takes edited and removed axioms, after
    listing the lemmas that cite them.

A retired id keeps its hash, so it can never come back with a different
statement: a lemma citing it would silently change meaning.

The whole list is shown to the planner, the prover and the reviser on
every call, so its size is capped (BUDGET_TOKENS): both commands refuse a
file over it.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..core import merkle

AXIOMS_FILENAME = "axioms.toml"
LOCK_FILENAME = "axioms.lock"
LOCK_VERSION = 1

# The whole list rides in the planner's, prover's and reviser's prompts on
# every call; this keeps it to a small share of a 65k window. Estimated
# from characters (ESTIMATE_CHARS_PER_TOKEN, deliberately low for LaTeX),
# since no model is involved when the lock is written.
BUDGET_TOKENS = 6000
ESTIMATE_CHARS_PER_TOKEN = 3.0

FIELDS = ("slogan", "statement", "source")
ACTIVE = "active"
RETIRED = "retired"

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")

TEMPLATE = """\
# The axioms of this conjecture: results its proofs may cite without proving.
# One table per axiom, keyed by its id. statement is required; slogan and
# source are optional. Write LaTeX in a literal string ('''...''') to avoid
# escaping backslashes. After editing, run `proofs axioms lock` (new axioms)
# or `proofs axioms update` (edited or removed ones), and commit both files.
#
# [example_id]
# slogan = "One sentence naming the result"
# statement = '''
# The full, self-contained statement, with its hypotheses.'''
# source = "Where it comes from"
"""


class AxiomsError(Exception):
    """axioms.toml or axioms.lock cannot be read, or they disagree."""


# ----------------------------------------------------------------------------
# axioms.toml
# ----------------------------------------------------------------------------
def parse(text: str, where: str = AXIOMS_FILENAME) -> List[Dict[str, str]]:
    """The axioms in a TOML text, in file order, as
    {"id", "slogan", "statement", "source"} dicts. Strict: an unknown key, a
    missing statement or a bad id is an error, so a typo is never a
    silently dropped field."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise AxiomsError(f"{where} is not valid TOML: {e}") from e
    out: List[Dict[str, str]] = []
    for aid, table in data.items():
        if not _ID.match(aid):
            raise AxiomsError(
                f"{where}: {aid!r} is not an axiom id: use letters, digits, "
                f"_ and -, starting with a letter or digit")
        if not isinstance(table, dict):
            raise AxiomsError(
                f"{where}: {aid} is not a table; write it as [{aid}] "
                f"followed by its fields")
        unknown = set(table) - set(FIELDS)
        if unknown:
            raise AxiomsError(
                f"{where}: [{aid}] has unknown field(s) "
                f"{', '.join(sorted(unknown))}; the fields are "
                f"{', '.join(FIELDS)}")
        for k in FIELDS:
            if k in table and not isinstance(table[k], str):
                raise AxiomsError(f"{where}: [{aid}] {k} is not a string")
        statement = str(table.get("statement") or "").strip()
        if not statement:
            raise AxiomsError(f"{where}: [{aid}] has no statement")
        out.append({
            "id": aid,
            "slogan": str(table.get("slogan") or "").strip(),
            "statement": statement,
            "source": str(table.get("source") or "").strip(),
        })
    return out


def read(path: Path) -> List[Dict[str, str]]:
    """The axioms in path; [] when there is no file."""
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise AxiomsError(f"cannot read {path}: {e}") from e
    return parse(text, str(path))


def _basic(s: str) -> str:
    """s as a TOML basic string. JSON's escapes are a subset of TOML's."""
    return json.dumps(s, ensure_ascii=False)


def _literal_block(s: str) -> Optional[str]:
    """s as a TOML multi-line literal string, or None when s cannot be one
    (it holds ''' or a control character TOML forbids there)."""
    if "'''" in s or any(ord(c) < 32 and c not in "\t\n" or c == "\x7f" for c in s):
        return None
    return "'''\n" + s + "'''"


def render(axioms: List[Mapping[str, str]], header: str = TEMPLATE) -> str:
    """A TOML text that parse() reads back as exactly these axioms: the
    statement as a literal string where it can be one, so LaTeX reads as
    written."""
    parts = [header.rstrip("\n") + "\n"] if header else []
    for a in axioms:
        lines = [f"[{a['id']}]"]
        if a.get("slogan"):
            lines.append(f"slogan = {_basic(a['slogan'])}")
        statement = a["statement"]
        lines.append(f"statement = {_literal_block(statement) or _basic(statement)}")
        if a.get("source"):
            lines.append(f"source = {_basic(a['source'])}")
        parts.append("\n".join(lines) + "\n")
    text = "\n".join(parts)
    back = parse(text)
    want = [{"id": a["id"], **{k: str(a.get(k) or "").strip() for k in FIELDS}}
            for a in axioms]
    if back != want:
        raise AxiomsError("internal error: the rendered axioms do not read back unchanged")
    return text


def estimate_tokens(axioms: List[Mapping[str, str]]) -> int:
    """What the list costs in a prompt, roughly: its slogans and
    statements."""
    chars = sum(len(a.get("slogan", "")) + len(a.get("statement", "")) for a in axioms)
    return int(chars / ESTIMATE_CHARS_PER_TOKEN)


# ----------------------------------------------------------------------------
# axioms.lock
# ----------------------------------------------------------------------------
def read_lock(path: Path) -> Optional[Dict[str, Dict[str, str]]]:
    """{id: {"hash", "status"}} from a lock file; None when there is none."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AxiomsError(
            f"{path} is not readable JSON ({e}); restore it with git, or "
            f"delete it and run proofs axioms update") from e
    entries = data.get("axioms") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        raise AxiomsError(f"{path} has no \"axioms\" object")
    out: Dict[str, Dict[str, str]] = {}
    for aid, e in entries.items():
        if (not isinstance(e, dict) or not isinstance(e.get("hash"), str)
                or e.get("status") not in (ACTIVE, RETIRED)):
            raise AxiomsError(f"{path}: the entry for {aid!r} is malformed")
        out[aid] = {"hash": e["hash"], "status": e["status"]}
    return out


def lock_text(entries: Mapping[str, Mapping[str, str]]) -> str:
    return json.dumps({"version": LOCK_VERSION,
                       "axioms": {k: dict(entries[k]) for k in sorted(entries)}},
                      indent=2, sort_keys=True) + "\n"


def write_lock(path: Path, entries: Mapping[str, Mapping[str, str]]) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(lock_text(entries), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class Diff:
    """How axioms.toml differs from the lock."""
    added: List[str] = field(default_factory=list)      # new ids
    restored: List[str] = field(default_factory=list)   # retired ids back with their statement
    changed: List[str] = field(default_factory=list)    # active ids with a new statement
    removed: List[str] = field(default_factory=list)    # active ids gone from the file
    reused: List[str] = field(default_factory=list)     # retired ids back with another statement

    @property
    def safe(self) -> bool:
        """Only what proofs axioms lock may take."""
        return not (self.changed or self.removed or self.reused)

    @property
    def empty(self) -> bool:
        return not (self.added or self.restored or self.changed
                    or self.removed or self.reused)


def diff(axioms: List[Mapping[str, str]],
         lock: Optional[Mapping[str, Mapping[str, str]]]) -> Diff:
    lock = lock or {}
    d = Diff()
    present = set()
    for a in axioms:
        aid = a["id"]
        present.add(aid)
        h = merkle.axiom_hash(a)
        entry = lock.get(aid)
        if entry is None:
            d.added.append(aid)
        elif entry["status"] == RETIRED:
            (d.restored if entry["hash"] == h else d.reused).append(aid)
        elif entry["hash"] != h:
            d.changed.append(aid)
    d.removed = sorted(aid for aid, e in lock.items()
                       if e["status"] == ACTIVE and aid not in present)
    return d


def locked(axioms: List[Mapping[str, str]],
           lock: Optional[Mapping[str, Mapping[str, str]]]) -> Dict[str, Dict[str, str]]:
    """The lock that records axioms: every axiom active with its hash, and
    every other id the old lock knew retired with its last hash."""
    out = {aid: {"hash": e["hash"], "status": RETIRED}
           for aid, e in (lock or {}).items()}
    for a in axioms:
        out[a["id"]] = {"hash": merkle.axiom_hash(a), "status": ACTIVE}
    return out


def check_ids(axioms: List[Mapping[str, str]], where: str) -> None:
    seen = set()
    for a in axioms:
        if a["id"] in seen:
            raise AxiomsError(f"{where}: the id {a['id']} appears twice")
        seen.add(a["id"])


def check_budget(axioms: List[Mapping[str, str]], where: str) -> None:
    n = estimate_tokens(axioms)
    if n > BUDGET_TOKENS:
        raise AxiomsError(
            f"{where}: the axioms come to about {n:,} tokens, over the "
            f"budget of {BUDGET_TOKENS:,}. Every planner, prover and reviser "
            f"call carries all of them; trim or shorten some. A result needed "
            f"only as background belongs in references/ (the library).")


# ----------------------------------------------------------------------------
# What every command reads
# ----------------------------------------------------------------------------
def load(conjecture_root: Path) -> List[Dict[str, str]]:
    """The conjecture's axioms, checked against its lock. No file at all is
    no axioms; anything else that disagrees with the lock stops the
    command, naming the proofs axioms command that settles it."""
    path = conjecture_root / AXIOMS_FILENAME
    lock_path = conjecture_root / LOCK_FILENAME
    axioms = read(path)
    check_ids(axioms, str(path))
    lock = read_lock(lock_path)
    if lock is None and not axioms:
        return []
    d = diff(axioms, lock)
    if d.empty:
        return axioms
    what = []
    for label, ids in (("new", d.added), ("restored", d.restored),
                       ("edited", d.changed), ("removed", d.removed),
                       ("reused retired id", d.reused)):
        if ids:
            what.append(f"{label}: {', '.join(ids)}")
    if d.reused:
        fix = ("a retired id cannot take a new statement; give the axiom "
               "a new id")
    elif d.safe:
        fix = "run proofs axioms lock to accept them"
    else:
        fix = "run proofs axioms update to accept them (it lists the lemmas affected)"
    raise AxiomsError(
        f"{path} does not match {lock_path.name} ({'; '.join(what)}); {fix}.")


def citing(lemmas: Mapping[str, Mapping[str, Any]], ids: List[str]) -> Dict[str, List[str]]:
    """{axiom id: the lemmas citing it directly}, for the ids given."""
    wanted = set(ids)
    out: Dict[str, List[str]] = {aid: [] for aid in ids}
    for lid, node in lemmas.items():
        for aid in node.get("cited_axioms") or []:
            if aid in wanted:
                out[aid].append(lid)
    return {aid: sorted(v) for aid, v in out.items()}
