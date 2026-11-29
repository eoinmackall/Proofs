"""Checking the citations a proof declares against the DAG and the
axioms.
"""

from __future__ import annotations

import re
from typing import Any, Collection, List, Optional, Set, Tuple

from ..core.dag import _citation_display, _lemma_id_from


def check_citations(
    raw_lemmas: Any,
    raw_axioms: Any,
    dag: Any,
    axiom_ids: Set[str],
    suspended: Optional[Collection[str]] = None,
) -> Tuple[List[str], List[str], List[Tuple[str, str]]]:
    """The prover's declared citations, normalized and checked against the
    DAG.

    cited_lemmas is a list of lemma ids, cited_axioms a list of
    axiom ids. Returns (cited_lemmas, cited_axioms, unmatched): the
    surviving lemma ids, the surviving axiom ids, and (label, kind) for
    every entry that matched nothing — kind is "lemma" for an id no lemma
    has, "axiom" for an id that is neither a lemma nor an axiom,
    "suspended" for a suspended lemma, and "other" for an entry that is not
    an id at all. The caller sends the unmatched back to the prover as
    feedback; the "axiom" ones are the maintainer's to supply, since
    axioms.toml is the conjecture's committed list (proofs/axioms).

    Lenient on shape, strict on existence: an id in the wrong list is read
    as the citation it is — a lemma id among the axioms is a lemma, an
    axiom id among the lemmas an axiom — but whatever an entry names
    must exist, or it is unmatched.

    A suspended lemma is unmatched, as "suspended": the prover was not shown
    it and may not build on it (see suspension.py). Let through, it would
    suspend the new lemma the moment it was committed — and in a repair, a
    citation of the lemma being re-proved, or of one of its dependents,
    would close a citation cycle once the new version superseded the old."""
    hidden = set(suspended or ())
    cited_lemmas: List[str] = []
    cited_axioms: List[str] = []
    unmatched: List[Tuple[str, str]] = []
    seen: Set[str] = set()

    def take(ident: str) -> None:
        if ident in seen:
            return
        seen.add(ident)
        if ident in hidden:
            unmatched.append((ident, "suspended"))
        elif ident in dag.lemmas:
            cited_lemmas.append(ident)
        elif ident in axiom_ids:
            cited_axioms.append(ident)
        elif "/" in ident:
            unmatched.append((ident, "lemma"))
        else:
            unmatched.append((ident, "axiom"))

    for raw in (raw_lemmas, raw_axioms):
        for entry in raw if isinstance(raw, list) else []:
            ident = _lemma_id_from(entry)
            if ident is not None:
                take(ident)
            else:
                label = _citation_display(entry)
                if label not in seen:
                    seen.add(label)
                    unmatched.append((label, "other"))
    return cited_lemmas, cited_axioms, unmatched


def scan_citations(
    proof: str, dag: Any, axioms: List[Any],
    suspended: Optional[Collection[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Fallback edge recovery: which known results appear in the proof text.

    Only used when the prover ignored its output format entirely, in which
    case the alternative is a lemma that silently claims to stand on its
    own. Scans lemma ids and axiom ids, matched whole (so .../1 does not
    match inside .../10). Everything it names exists by construction; a
    suspended lemma is never recovered — the verifiers, shown no statement
    for it, see the gap."""
    hidden = set(suspended or ())
    cited_lemmas = [
        lid for lid in sorted(dag.lemmas)
        if lid not in hidden and re.search(rf"(?<![\w/]){re.escape(lid)}(?![\w/])", proof)
    ]
    cited_axioms: List[str] = []
    for axiom in axioms:
        aid = str(axiom.get("id") or "")
        if aid and re.search(rf"(?<![\w-]){re.escape(aid)}(?![\w-])", proof):
            cited_axioms.append(aid)
    return cited_lemmas, cited_axioms
