"""Suspension: the state in which a lemma is not to be built on.

A lemma is suspended if

  * it has a refutation whose hash matches the lemma — the Merkle hash the
    DAG and axioms.toml have now, the way refutations.is_counting checks
    it: the proof in the file is one a verification has rejected;
  * it has no valid certificate — no line in any user's certificate file
    whose hash matches the lemma's current Merkle hash, the way
    certificates.is_valid checks it; or
  * its versions state different things — a fork no reader can decide
    (core/dag.py), until a person deletes all but one; or
  * it cites a lemma id the DAG does not hold, or an axiom id axioms.toml
    lacks (missing_citations) — a dangling citation. However many
    certificates match its hash, the proof stands on a result that is not
    there: a matching certificate is necessary for a lemma to be built on,
    not sufficient; or
  * it cites a suspended lemma — a proof standing on a lemma it must not
    stand on, transitively.

Suspension is never stored in the DAG: compute() derives it from the
in-memory DAG (core/dag.py) — the lemmas, their hashes, the certificates
and the refutations as the command loaded them, plus whatever it has
committed since — and a lemma is suspended exactly while those say so:
until a refutation is dismissed, or a fresh certificate is issued for the
proof that is in the file now.

Suspension is what keeps proofs run from building on a refuted or
unverified lemma: a suspended lemma is hidden from the planner and
the prover (the views and id sets that take the suspension do
the hiding), but proofs verify, proofs repair and proofs status still load
it — suspension hides a lemma from the construction, not from the
verification that is the only way back to it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any, Collection, Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple,
)

from . import certificates, citations, refutations

__all__ = ["Suspension", "axiom_ids", "compute", "missing_citations", "own_reasons",
           "with_certified", "with_lemma", "with_own_changes"]

@dataclass(frozen=True, eq=False)
class Suspension:
    """The suspension of a loaded DAG, with the reason for each lemma.

    Compute it with compute(), the only constructor this module offers,
    and hold it only as long as the DAG, axioms.toml and the two file
    directories it was computed against stand as they stood: suspension is
    recomputed each time the DAG is loaded, and this describes the state
    it was computed for, not the state in between.
    """

    suspended: FrozenSet[str]
    """The ids of the lemmas that are not to be built on."""

    refuted: FrozenSet[str]
    """...of which the suspension carries a counting refutation — a
    refutation whose hash matches the lemma's current Merkle hash, the
    case the run warns about by name."""

    _own: Mapping[str, Tuple[str, ...]]
    """Why each lemma suspended on its own account is (every rule but the
    transitive one: a counting refutation, no valid certificate, no Merkle
    hash, a fork, a dangling citation), one clause per rule, so a warning
    can name the case."""

    _lemmas: Mapping[str, Mapping[str, Any]]
    """The lemmas it describes. A lemma held only by what it cites is
    described from its citations when asked (reasons), never stored: a
    lift would otherwise rewrite the reasons of every lemma above it."""

    _blocked: Optional[Mapping[str, int]] = None
    """For each suspended lemma, how many of the lemmas it cites are
    suspended (with_certified); built the first time it is needed."""

    @property
    def own(self) -> FrozenSet[str]:
        """The lemmas suspended on their own account: what with_certified
        may not lift by itself."""
        return frozenset(self._own)

    def __contains__(self, lemma_id: object) -> bool:
        return lemma_id in self.suspended

    def has(self, lemma_id: str) -> bool:
        """Whether the lemma is suspended."""
        return str(lemma_id) in self.suspended

    def reasons(self, lemma_id: str) -> List[str]:
        """Why the lemma is suspended, one clause per rule that holds of
        it — [] when it is not suspended at all."""
        lemma_id = str(lemma_id)
        if lemma_id in self._own:
            return list(self._own[lemma_id])
        if lemma_id not in self.suspended:
            return []
        node = self._lemmas.get(lemma_id) or {}
        return [f"cites suspended {c}" for c in node.get("cited_lemmas") or []
                if c in self.suspended]


def axiom_ids(axioms: Iterable[Any]) -> FrozenSet[str]:
    """The ids axioms.toml defines, read the way merkle.Merkle reads them
    (a mapping's stripped, non-empty "id"): what a cited axiom id must be
    one of. Build it once per DAG snapshot (Dag.axiom_ids), not per lemma."""
    out: Set[str] = set()
    for axiom in axioms or ():
        if isinstance(axiom, Mapping):
            aid = str(axiom.get("id") or "").strip()
            if aid:
                out.add(aid)
    return frozenset(out)


def missing_citations(
    node: Mapping[str, Any],
    lemmas: Mapping[str, Any],
    axiom_ids: Collection[str],
) -> Tuple[List[str], List[str]]:
    """The lemma ids and the axiom ids node cites that do not resolve: no
    lemma of lemmas, no axiom of axiom_ids (the module's dangling-citation
    rule; the one definition of dangling)."""
    missing_lemmas = [lid for lid in node.get("cited_lemmas") or []
                      if lid not in lemmas]
    missing_axioms = [aid for aid in node.get("cited_axioms") or []
                      if aid not in axiom_ids]
    return missing_lemmas, missing_axioms


def describe_missing(missing_lemmas: Iterable[str],
                     missing_axioms: Iterable[str]) -> str:
    """The clause naming a lemma's dangling citations, or "" when it has
    none."""
    named = ([f"lemma {lid}" for lid in missing_lemmas]
             + [f"axiom {aid}" for aid in missing_axioms])
    if not named:
        return ""
    return ("cites missing results (" + ", ".join(named)
            + "): restore them or repair the proof")


def _index(records: Iterable[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    """Certificate or refutation records, grouped by lemma id. A record for
    a version of the lemma that is no longer in the files drops out of
    compute() of its own accord — compared by hash, it simply stops
    counting."""
    index: Dict[str, List[Mapping[str, Any]]] = {}
    for rec in records:
        lemma_id = str(rec.get("lemma_id") or "").strip()
        if lemma_id:
            index.setdefault(lemma_id, []).append(rec)
    return index


def _own_reasons(
    lemma_id: str,
    h: Optional[str],
    certs: Iterable[Mapping[str, Any]],
    refus: Iterable[Mapping[str, Any]],
    conflicts: Optional[Mapping[str, List[str]]],
    certified: Optional[bool] = None,
    *,
    node: Mapping[str, Any],
    lemmas: Mapping[str, Any],
    axiom_ids: Collection[str],
) -> Tuple[List[str], bool]:
    """Why the lemma is suspended on its own account — every rule but the
    transitive one — given its hash, its own certificates and refutations,
    and its node with the lemmas and axiom ids its citations must resolve
    to; and whether a refutation counts against it. certified, when given,
    says whether a valid certificate exists (the DAG's own count of them)
    in place of looking through certs."""
    why: List[str] = []
    is_refuted = False
    if h is None:
        why.append(
            "no Merkle hash (a citation cycle the hash refuses to cut "
            "through), so no certificate is valid for it"
        )
    else:
        counting = [r for r in refus if refutations.is_counting(r, h)]
        if counting:
            is_refuted = True
            why.append(
                f"{len(counting)} refutation(s) match its hash — the "
                f"proof in the file is one a verification has rejected"
            )
        if not (certified if certified is not None
                else any(certificates.is_valid(c, h) for c in certs)):
            why.append("no valid certificate")
    if conflicts and lemma_id in conflicts:
        why.append(
            "its versions state different things ("
            + ", ".join(conflicts[lemma_id]) + "); delete all but one"
        )
    dangling = describe_missing(*missing_citations(node, lemmas, axiom_ids))
    if dangling:
        why.append(dangling)
    return why, is_refuted


def with_lemma(
    susp: Suspension,
    lemma_id: str,
    node: Mapping[str, Any],
    h: Optional[str],
    certs: Iterable[Mapping[str, Any]],
    refus: Iterable[Mapping[str, Any]],
    conflicts: Optional[Mapping[str, List[str]]] = None,
    *,
    lemmas: Mapping[str, Mapping[str, Any]],
    axiom_ids: Collection[str],
) -> Suspension:
    """susp with a lemma just committed added (lemmas: the lemmas with it
    in; axiom_ids: axioms.toml's ids): its own status, and nothing else,
    since nothing cites it yet. The same rules as compute(), for one lemma
    — a dangling citation among them; the same object back when the lemma
    is not suspended."""
    why, is_refuted = _own_reasons(lemma_id, h, certs, refus, conflicts,
                                   node=node, lemmas=lemmas, axiom_ids=axiom_ids)
    held = {c for c in (node.get("cited_lemmas") or []) if c in susp.suspended}
    if not why and not held:
        return susp
    own = dict(susp._own)
    if why:
        own[lemma_id] = tuple(why)
    blocked = None
    if susp._blocked is not None:
        blocked = dict(susp._blocked)
        blocked[lemma_id] = len(held)
    return Suspension(
        susp.suspended | {lemma_id},
        (susp.refuted | {lemma_id}) if is_refuted else susp.refuted,
        own, lemmas, blocked,
    )


def _blocked_counts(suspended: FrozenSet[str],
                    lemmas: Mapping[str, Mapping[str, Any]]) -> Dict[str, int]:
    """For each suspended lemma, how many distinct lemmas it cites are
    suspended."""
    return {
        lemma_id: len({c for c in lemmas[lemma_id].get("cited_lemmas") or [] if c in suspended})
        for lemma_id in suspended if lemma_id in lemmas
    }


def own_reasons(lemma_id: str, h: Optional[str], certified: bool,
                refus: Iterable[Mapping[str, Any]],
                conflicts: Optional[Mapping[str, List[str]]], *,
                node: Mapping[str, Any],
                lemmas: Mapping[str, Any],
                axiom_ids: Collection[str]) -> Tuple[List[str], bool]:
    """_own_reasons for a lemma whose certification is already known."""
    return _own_reasons(lemma_id, h, (), refus, conflicts, certified=certified,
                        node=node, lemmas=lemmas, axiom_ids=axiom_ids)


def with_own_changes(
    susp: Suspension,
    changed: Mapping[str, Tuple[List[str], bool]],
    lemmas: Mapping[str, Mapping[str, Any]],
    citers: Mapping[str, List[str]],
) -> Suspension:
    """susp after some lemmas' own status changed (changed: id -> (its own
    reasons now, whether a refutation counts against it): a certificate
    came, a counting refutation came or was dismissed), without recomputing
    the DAG. Nothing else changed: the same hashes and citations.

    A lemma newly held on its own account is suspended with everything
    above it. Each suspended lemma keeps a count of the suspended lemmas it
    cites: a lemma whose count is nought and that nothing of its own holds
    any longer is lifted, and a lift takes one off the count of each lemma
    citing it, which may lift that one in turn. A lemma already suspended
    whose reasons merely change (rejected again, say) changes nothing else.
    The same result as compute() on the new evidence; the work is the
    citations of the lemmas whose state changes, not a pass over the DAG."""
    suspended = set(susp.suspended)
    own = dict(susp._own)
    refuted = set(susp.refuted)
    blocked = (dict(susp._blocked) if susp._blocked is not None
               else _blocked_counts(susp.suspended, lemmas))
    changes = False
    added: List[str] = []
    freed: List[str] = []
    for lemma_id, (why, is_refuted) in changed.items():
        if lemma_id not in lemmas:
            continue
        if is_refuted != (lemma_id in refuted):
            (refuted.add if is_refuted else refuted.discard)(lemma_id)
            changes = True
        if why:
            if own.get(lemma_id) != tuple(why):
                own[lemma_id] = tuple(why)
                changes = True
            if lemma_id not in suspended:
                added.append(lemma_id)
        else:
            if own.pop(lemma_id, None) is not None:
                changes = True
            if lemma_id in suspended:
                freed.append(lemma_id)
    # Newly held: suspended, and everything above them.
    new: Set[str] = set()
    queue = list(added)
    for lemma_id in added:
        suspended.add(lemma_id)
        new.add(lemma_id)
    while queue:
        for citer in set(citers.get(queue.pop(), ())):
            if citer not in suspended:
                suspended.add(citer)
                new.add(citer)
                queue.append(citer)
    for lemma_id in new:
        blocked[lemma_id] = len({c for c in lemmas[lemma_id].get("cited_lemmas") or []
                                 if c in suspended})
    for lemma_id in new:
        for citer in set(citers.get(lemma_id, ())):
            if citer in suspended and citer not in new:
                blocked[citer] = blocked.get(citer, 0) + 1
    # Freed of their own reasons: lifted once nothing they cite holds them.
    queue = [lemma_id for lemma_id in freed if not blocked.get(lemma_id)]
    lifted = False
    while queue:
        lemma_id = queue.pop()
        if lemma_id not in suspended:
            continue
        suspended.discard(lemma_id)
        blocked.pop(lemma_id, None)
        lifted = True
        for citer in set(citers.get(lemma_id, ())):
            if citer in suspended:
                left = blocked.get(citer, 0) - 1
                blocked[citer] = left
                if left <= 0 and citer not in own:
                    queue.append(citer)
    if not (changes or new or lifted):
        return susp
    return Suspension(frozenset(suspended), frozenset(refuted), own, lemmas, blocked)


def with_certified(
    susp: Suspension,
    certified: Mapping[str, List[Mapping[str, Any]]],
    lemmas: Mapping[str, Mapping[str, Any]],
    hashes: Mapping[str, Optional[str]],
    refutation_records: Mapping[str, List[Mapping[str, Any]]],
    conflicts: Optional[Mapping[str, List[str]]],
    citers: Mapping[str, List[str]],
    *,
    axiom_ids: Collection[str],
) -> Suspension:
    """susp after lemmas got their first valid certificates (certified: id
    -> those certificates): with_own_changes, each one's own status taken
    again (a refutation, a fork or a dangling citation can still hold
    it)."""
    changed = {
        lemma_id: _own_reasons(lemma_id, hashes.get(lemma_id), certs,
                               refutation_records.get(lemma_id, ()), conflicts,
                               node=lemmas[lemma_id], lemmas=lemmas,
                               axiom_ids=axiom_ids)
        for lemma_id, certs in certified.items() if lemma_id in lemmas
    }
    return with_own_changes(susp, changed, lemmas, citers)


def compute(
    lemmas: Mapping[str, Mapping[str, Any]],
    hashes: Mapping[str, Optional[str]],
    certificate_lines: Iterable[Mapping[str, Any]],
    refutation_records: Iterable[Mapping[str, Any]],
    conflicts: Optional[Mapping[str, List[str]]] = None,
    citers: Optional[Mapping[str, List[str]]] = None,
    *,
    axiom_ids: Collection[str],
) -> Suspension:
    """The suspension of lemmas, from plain data: the DAG's lemmas, keyed by
    id with each node's cited_lemmas and cited_axioms lists of ids; each
    lemma's current Merkle hash (None for a lemma of a citation cycle, which
    has none); every certificate line; every refutation record; and the
    lemmas whose versions state different things, with where those versions
    are. The in-memory DAG (core/dag.py, Dag.suspension) holds them all.
    citers is who cites each lemma (citations.build_cited_by of lemmas),
    built here when not given. axiom_ids is axioms.toml's ids (axiom_ids()),
    built once for the snapshot: a lemma citing one it lacks, or a lemma id
    lemmas lacks, is suspended (missing_citations).
    """
    certificates_by_lemma = _index(certificate_lines)
    refutations_by_lemma = _index(refutation_records)

    refuted: Set[str] = set()
    reasons: Dict[str, List[str]] = {}
    for lemma_id in lemmas:
        why, is_refuted = _own_reasons(
            lemma_id, hashes.get(lemma_id),
            certificates_by_lemma.get(lemma_id, []),
            refutations_by_lemma.get(lemma_id, []), conflicts,
            node=lemmas[lemma_id], lemmas=lemmas, axiom_ids=axiom_ids,
        )
        if is_refuted:
            refuted.add(lemma_id)
        if why:
            reasons[lemma_id] = why
    # The last rule is transitive: a lemma that cites a suspended lemma is
    # suspended itself, and so is one citing that one. Spread it once along
    # who-cites-whom, so each citation is followed once.
    if citers is None:
        citers = citations.build_cited_by(lemmas)
    suspended: Set[str] = set(reasons)
    queue = list(suspended)
    while queue:
        for lemma_id in citers.get(queue.pop(), ()):
            if lemma_id not in suspended:
                suspended.add(lemma_id)
                queue.append(lemma_id)
    # A lemma held only by what it cites is described when asked (reasons).
    own = {lemma_id: tuple(why) for lemma_id, why in reasons.items()}
    return Suspension(frozenset(suspended), frozenset(refuted), own, lemmas)
