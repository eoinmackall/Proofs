"""proofs axioms lock|update DIR: pin axioms.toml in axioms.lock.

lock takes only what cannot invalidate a certificate: new axioms, and a
retired id restored with the statement it had. update also takes edited and
removed axioms, after listing the lemmas that cite each one and asking (or
--yes). Both refuse a file that does not parse, repeats an id, gives a
retired id a new statement, or is over the size budget. No model is
involved. See the package docstring for the files.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import (AXIOMS_FILENAME, LOCK_FILENAME, AxiomsError, check_budget,
               check_ids, diff, locked, read, read_lock, write_lock)
from ..core import streams
from ..core.dag import DIR_NAME as DAGS_DIRNAME
from ..core.dag import LEMMA, REPROOF


def _citers(root: Path, ids: List[str]) -> Dict[str, List[str]]:
    """{axiom id: the lemmas with a version citing it}, read from the
    streams directly: the DAG cannot be loaded while axioms.toml and the
    lock disagree, which is exactly when this is asked."""
    wanted = set(ids)
    out: Dict[str, set] = {aid: set() for aid in ids}
    for _u, _r, _p, _l, rec in streams.records(root / DAGS_DIRNAME):
        if rec.get("type") not in (LEMMA, REPROOF):
            continue
        for aid in rec.get("cited_axioms") or []:
            if aid in wanted:
                out[aid].add(str(rec.get("id")))
    return {aid: sorted(v) for aid, v in out.items()}


def run(action: str, root: Path, yes: bool = False,
        ask: Optional[Callable[[str], str]] = None) -> int:
    """proofs axioms lock|update for the conjecture at root. Returns the
    exit code: 0 written or already up to date, 1 refused."""
    path = root / AXIOMS_FILENAME
    lock_path = root / LOCK_FILENAME
    try:
        axioms = read(path)
        check_ids(axioms, str(path))
        check_budget(axioms, str(path))
        lock = read_lock(lock_path)
    except AxiomsError as e:
        print(f"proofs axioms {action}: {e}", file=sys.stderr)
        return 1
    d = diff(axioms, lock)
    if d.reused:
        print(f"proofs axioms {action}: {', '.join(d.reused)}: a retired id cannot "
              f"take a new statement (lemmas citing it would change meaning); "
              f"give the axiom a new id, or restore the statement it had.",
              file=sys.stderr)
        return 1
    if d.empty and lock is not None:
        print(f"{lock_path.name} is up to date ({len(axioms)} axiom(s)).")
        return 0
    if not d.safe and action == "lock":
        what = []
        if d.changed:
            what.append(f"edited: {', '.join(d.changed)}")
        if d.removed:
            what.append(f"removed: {', '.join(d.removed)}")
        print(f"proofs axioms lock: {'; '.join(what)}. Editing or removing an "
              f"axiom changes the lemmas that cite it; run proofs axioms update "
              f"to see which, and accept it.", file=sys.stderr)
        return 1
    if not d.safe:
        citers = _citers(root, d.changed + d.removed)
        for label, ids, effect in (
            ("edited", d.changed, "their certificates no longer hold: "
                                  "proofs verify DIR --uncertified"),
            ("removed", d.removed, "they cite an axiom that is not there and "
                                   "are suspended until it is restored"),
        ):
            for aid in ids:
                n = len(citers[aid])
                print(f"{label} {aid}: cited by {n} lemma(s)"
                      + (f" ({', '.join(citers[aid][:5])}"
                         + (", ..." if n > 5 else "") + f"); {effect}" if n else ""))
        if not yes:
            if ask is None and not sys.stdin.isatty():
                print("proofs axioms update: not a terminal; pass --yes to accept.",
                      file=sys.stderr)
                return 1
            answer = (ask or input)("Accept these changes? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                print("Nothing written.")
                return 1
    write_lock(lock_path, locked(axioms, lock))
    parts = [f"{label}: {', '.join(ids)}" for label, ids in (
        ("added", d.added), ("restored", d.restored),
        ("edited", d.changed), ("removed", d.removed)) if ids]
    print(f"wrote {lock_path.name} ({len(axioms)} axiom(s)"
          + (f"; {'; '.join(parts)}" if parts else "")
          + f"); commit it with {path.name}.")
    return 0
