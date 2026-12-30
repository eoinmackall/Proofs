"""The DAG: every run's lemma records, read into one in-memory view, and the
commits that add to it.

A lemma is a record in the dags/ stream of the run that proved it
(streams.py):

    conjectures/NAME/dags/<user_id>/<run_id>/000001.jsonl

    {"type": "lemma",
     "id": "<user_id>/<run_id>/<6 hex digits>",
     "statement": "...",
     "proof": "...",
     "cited_lemmas": ["<lemma id>", ...],
     "cited_axioms": ["<axiom id>", ...],
     "code": [{"hash", "lang", "produced_output"}, ...],
     "proved_at": "<ISO 8601 UTC>",
     "model": "<the model that wrote the proof>"}     when known

The statement and proof are stored normalized (merkle.normalize, applied
once by the writer), and the load hashes them as they are stored.

Its id is drawn when the candidate is created (new_lemma_id) — the user,
the run, and six random hex digits, drawn again if the run has used them —
so it is unique everywhere without any coordination, and a lemma is known by
the same id from the moment it is proposed to the moment it is committed.
proofs repair does not touch the original: it appends a reproof to its own
run's stream, the whole new version under the same id and of the same
statement (a statement never changes under an id: a repair that proves a
changed statement commits an ordinary new lemma under a new id, and the
lemma it started from stays as it was),

    {"type": "reproof", "id": "<the lemma's id>",
     "supersedes": "<version hash of the version it replaces>", ...}

and the current version of a lemma is the version no other version
supersedes, whatever order the lines are in. supersedes names a version by
its own content (merkle.version_hash), which does not move when something it
cites changes. proofs prune compacts a chain (core/prune.py): the current
reproof is rewritten in place as a plain lemma record and every other
version is deleted, so the reader meets a repaired lemma as an ordinary one,
in the repairer's stream.

More than one version that nothing supersedes is a fork: two repairs of one
version, or a reproof of a version a prune has since deleted (a repair that
raced the prune), against the current one. Every reader decides a fork the
same way (_resolve):

  * the versions all state the same thing (up to whitespace): the lemma is
    valid if any of them is certified, and the current version is a
    certified one (the smaller lemma hash, if several; the smaller hash of
    all of them, if none is). proofs prune keeps that one, when it is
    certified, and deletes the rest. Nothing citing the lemma moves, since a
    citation pins only the statement.
  * the statements differ: the lemma is suspended (Dag.conflicts), and
    reported on every load until a person deletes all but one version.
    proofs prune leaves it alone.

A command reads a snapshot of all runs. Long-lived commands also refresh
it from the streams (refresh.py), publishing a new snapshot under the same
lock as their own commits. The DAG keeps every lemma's current version without its
proof — the statement and its hash, the proof's hash, the citations, the
computations, who wrote it, where — and every lemma's Merkle hash, computed
at load; a proof is read back from its stream file when one is needed. Who
cites each lemma, each lemma's depth and the sketches of the lemmas'
ancestries (citations.py) are built from them the first time they are
asked for, and carried across the command's commits.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from ..loops.reasoning import VERIFIER_ROLE, _recorded_model
from ..tools.run_code import computations
from ..workspace import config
from . import audits, certificates, citations, locking, merkle, refutations, resolution, streams, suspension

DIR_NAME = "dags"
LEMMA = "lemma"
REPROOF = "reproof"

# What a lemma version keeps in memory besides its statement and citations.
_KEPT = ("statement", "cited_lemmas", "cited_axioms", "code", "proved_at")

class RecordMissing(streams.StreamError):
    """Dag.read: a version of this snapshot is no longer in the streams (a
    prune or a pull moved it away). Not a malformed stream: the caller may
    refresh and treat the lemma as changed from outside."""

    def __init__(self, path: Path, line: int, message: str, lemma_id: str) -> None:
        super().__init__(path, line, message)
        self.lemma_id = lemma_id


# Dag.proofs, when a proof is no longer where the DAG read it.
_CHANGED = (
    "the version of {} in this snapshot cannot be found "
    "after a file change (a proofs prune, or a git pull). "
    "Nothing was checked against it; run the command again"
)


def load_file(filepath: Any) -> str:
    """Read prompt or markdown file contents. Accepts str or Path."""
    if not filepath or not os.path.exists(filepath):
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read().strip()


def owner_of(lemma_id: str) -> str:
    """The user whose run proved a lemma: its id's first part."""
    return str(lemma_id).split("/", 1)[0]


def _lemma_id_from(entry: Any) -> Optional[str]:
    """The lemma id a citation entry declares — a string id, or an object
    with an "id" — or None."""
    if isinstance(entry, dict):
        entry = entry.get("id")
    if isinstance(entry, str) and entry.strip():
        return entry.strip()
    return None


def _citation_display(entry: Any) -> str:
    """How a citation entry reads in a log line."""
    lid = _lemma_id_from(entry)
    if lid is not None:
        return lid
    try:
        return json.dumps(entry, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(entry)


# ----------------------------------------------------------------------------
# The in-memory DAG
# ----------------------------------------------------------------------------
def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _record_id(record: Dict[str, Any]) -> str:
    """A record's lemma id as the DAG keys it: whitespace stripped."""
    return str(record.get("id") or "").strip()


def _version(record: Dict[str, Any], path: Path, line: int, prover: str,
             run_id: str, root: Path, file: Optional[str] = None,
             offset: Optional[int] = None) -> Dict[str, Any]:
    """One lemma version as memory keeps it: the record without its proof,
    with the hashes of its texts and where it is (file, path relative to
    root, when the caller already has it). Its version hash is computed
    only when something needs it (version_of)."""
    node = {k: record.get(k) for k in _KEPT}
    node["cited_lemmas"] = merkle.ids(record.get("cited_lemmas"))
    node["cited_axioms"] = merkle.ids(record.get("cited_axioms"))
    node["code"] = merkle.code_entries(record)
    node["statement"] = str(record.get("statement") or "")
    node["statement_hash"] = merkle.normalized_hash(node["statement"])
    node["proof_hash"] = merkle.normalized_hash(str(record.get("proof") or ""))
    node["id"] = _record_id(record)
    if not node["id"]:
        raise streams.StreamError(path, line, "a lemma record with no id")
    node["offset"] = offset
    node["type"] = record.get("type")
    node["supersedes"] = record.get("supersedes")
    node["prover"] = prover
    node["run_id"] = run_id
    node["file"] = file if file is not None else _relative(path, root)
    node["line"] = line
    return node


def read_versions(root: Path, reader: streams.Reader, previous: Optional[streams.Reader] = None,
                  edit: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
                  *, trusted: bool = False):
    """Proof-free versions with the writer from the header, not the
    lemma id (a repair may have a different author) or a moved path."""
    path = reader.path
    rel = _relative(path, root)
    for line, offset, rec in reader.records(previous, trusted=trusted):
        if rec.get('type') in (LEMMA, REPROOF):
            user = reader.header.get(config.USER_ID_KEY) or path.parent.parent.name
            run = reader.header.get('run_id') or path.parent.name
            yield _version(edit(rec) if edit else rec, path, line, user, run, root, rel, offset)


def version_of(node: Dict[str, Any]) -> str:
    """The version hash of an in-memory version (merkle.version_hash), from
    the text hashes it already holds; computed on first use and kept on the
    node. Only a lemma with more than one record, or a reproof, needs one
    at load; a commit of a reproof needs its current version's."""
    v = node.get("version")
    if v is None:
        v = node["version"] = merkle.version_hash(node)
    return v


def _leaves(versions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The versions of one lemma that no other version supersedes — its
    candidates for current — one per version hash (the first record of
    each), in load order. Every version, should supersedes run in a circle."""
    unique: Dict[str, Dict[str, Any]] = {}
    for v in versions:
        unique.setdefault(version_of(v), v)
    superseded = {
        v.get("supersedes") for v in unique.values()
        if v["type"] == REPROOF and v.get("supersedes") != v["version"]
    }
    leaves = [v for k, v in unique.items() if k not in superseded]
    return leaves or list(unique.values())


def _resolve(
    versions: Dict[str, List[Dict[str, Any]]],
    axioms: List[Dict[str, Any]],
    certs: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[str]], Dict[str, List[str]],
           Dict[str, List[Dict[str, Any]]]]:
    """Every lemma's current version (see the module docstring on forks):
    (lemmas, {forked id: where its versions are}, {conflicted id: the
    same}, {id of a fork whose versions agree: its versions, best first}).

    A forked lemma whose versions state different things takes the version
    with the smaller version hash, so the statement its citers are hashed
    against is the same for every reader; it is suspended all the same.
    Every other statement is then fixed, so each version of a fork whose
    versions agree can be hashed on its own, and the certified one chosen.
    A version that turns out to have no hash (a citation cycle) cannot be
    certified, so it never wins over one that has a hash: the load's cycle
    pass moves such a fork on to its next version (_settle)."""
    lemmas: Dict[str, Dict[str, Any]] = {}
    agreeing: Dict[str, List[Dict[str, Any]]] = {}
    forked: Dict[str, List[str]] = {}
    conflicts: Dict[str, List[str]] = {}
    for lid, vs in versions.items():
        if len(vs) == 1 and not vs[0].get("supersedes"):
            lemmas[lid] = vs[0]         # one record, nothing to decide
            continue
        leaves = _leaves(vs)
        lemmas[lid] = min(leaves, key=version_of)
        if len(leaves) == 1:
            continue
        forked[lid] = sorted({f"{v['file']}:{v['line']}" for v in leaves})
        if len({v["statement_hash"] for v in leaves}) == 1:
            agreeing[lid] = leaves
        else:
            conflicts[lid] = forked[lid]
    ranked: Dict[str, List[Dict[str, Any]]] = {}
    if not agreeing:
        return lemmas, forked, conflicts, ranked
    tree = merkle.Merkle(lemmas, axioms, clean=True)
    certs_of: Dict[str, List[Dict[str, Any]]] = {}
    for c in certs:
        if c.get("lemma_id") in agreeing:
            certs_of.setdefault(c["lemma_id"], []).append(c)
    for lid, leaves in agreeing.items():
        scored = []
        for v in leaves:
            h = tree.node_hash(v, clean=True)
            valid = any(certificates.is_valid(c, h) for c in certs_of.get(lid, []))
            scored.append((not valid, h, version_of(v), v))
        ranked[lid] = [s[3] for s in sorted(scored, key=lambda s: s[:3])]
        lemmas[lid] = ranked[lid][0]
    return lemmas, forked, conflicts, ranked


def _settle(lemmas: Dict[str, Dict[str, Any]],
            ranked: Dict[str, List[Dict[str, Any]]],
            axioms: List[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    """Every lemma's hash (Merkle.all), after moving each agreeing fork
    whose chosen version has none (a citation cycle) on to its next
    version, until each has a hash or no version is left to try. Another
    cycle pass follows each round of moves; without a cycle there is one
    pass and no round."""
    tree = merkle.Merkle(lemmas, axioms, clean=True)
    hashes = tree.all()
    tried = {lid: 0 for lid in ranked}
    while True:
        moved = False
        for lid, versions in ranked.items():
            if hashes[lid] is None and tried[lid] + 1 < len(versions):
                tried[lid] += 1
                lemmas[lid] = versions[tried[lid]]
                moved = True
        if not moved:
            return hashes
        hashes = tree.all()


class Dag:
    """One in-memory snapshot of every run's streams.

    lemmas maps each lemma id to its current version (see _version);
    hashes each id to its Merkle hash (None for a lemma of a citation
    cycle); axioms is axioms.toml; certificates every certificate
    record, and refutations every refutation file as (path, record). The
    suspension is computed from them (suspension()), and so is who cites
    each lemma (cited_by_map()). warnings are what the load found worth
    saying once (forks).

    A Dag is never changed in place: the with_* methods return a new one,
    and the command's context swaps it in (Context.dag) under the DAG lock.
    A reader in another thread keeps the one it holds, whole.
    """

    def __init__(
        self,
        lemmas: Dict[str, Dict[str, Any]],
        hashes: Dict[str, Optional[str]],
        axioms: List[Dict[str, Any]],
        certificate_lines: List[Dict[str, Any]],
        refutation_files: List[Tuple[Path, Dict[str, Any]]],
        root: Path,
        warnings: Optional[List[str]] = None,
        forked: Optional[Dict[str, List[str]]] = None,
        conflicts: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.lemmas = lemmas
        self.hashes = hashes
        self.axioms = axioms
        self.certificates = certificate_lines
        self.refutations = refutation_files
        self.root = root
        self.warnings = warnings or []
        # Forks (see the module docstring): every forked lemma, with where
        # its candidate versions are (file:line), and those of them whose
        # versions state different things.
        self.forked: Dict[str, List[str]] = dict(forked or {})
        self.conflicts: Dict[str, List[str]] = dict(conflicts or {})
        # A future append can fill a gap in a losing fork candidate too,
        # whose citations are not in the current version's reverse index.
        self.fork_missing: Set[str] = set()
        # Only populated for a certificate written just before a crash that
        # prevented its new lemma being appended. Not a second index of the DAG.
        self._orphan_certs: Dict[str, List[Dict[str, Any]]] = {}
        self._suspension: Optional[suspension.Suspension] = None
        self._axiom_ids: Optional[FrozenSet[str]] = None
        self._tree: Optional[merkle.Merkle] = None
        self._cited_by: Optional[Dict[str, List[str]]] = None
        self._depth: Optional[Dict[str, int]] = None
        self._ancestry: Optional[citations.Ancestry] = None

    @classmethod
    def load(cls, ctx) -> "Dag":
        """Read every run's dags/ and certificates/ streams, the
        refutations and axioms.toml, resolve each lemma's current
        version, and hash every lemma."""
        # One-shot readers also need a consistent inventory if a file is
        # replaced during their load. They don't retain the stream index
        # or create a lock file (status and export are read-only), but they
        # wait on an existing one: never half of a prune.
        from .refresh import StreamIndex
        root = Path(ctx.paths.conjecture_root)
        with locking.workspace(root, write=False, create=False):
            return StreamIndex(root).update(None, local=False, fixed_walk=set())

    @classmethod
    def from_files(cls, root: Path, axioms: List[Dict[str, Any]],
                   edit: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
                   ) -> "Dag":
        """The DAG of the streams under root over the axioms given (load()
        reads them from axioms.toml). edit, when given, is applied to every
        lemma record as it is read: proofs migrate builds the DAG a format-2
        workspace had, to check its own result against it."""
        def nodes():
            for _, _, directory in streams.run_dirs(root / DIR_NAME):
                for path in streams.stream_files(directory):
                    yield from read_versions(root, streams.Reader(path), edit=edit)
        return cls.from_records(root, axioms, nodes(), certificates.load_all(root),
                                refutations.load_all(root))

    @classmethod
    def from_records(cls, root, axioms, nodes, certs, refs, *, shared=False) -> "Dag":
        """Cold load and reconciliation use exactly the same fork, cycle
        and evidence rules. On a rebuild, nodes from unchanged files may
        still belong to a reader's old snapshot."""
        versions: Dict[str, List[Dict[str, Any]]] = {}
        for node in nodes:
            versions.setdefault(node['id'], []).append(node)

        lemmas, forked, conflicts, ranked = _resolve(versions, axioms, certs)
        hashes = _settle(lemmas, ranked, axioms)
        # One line however many forks there are, naming one of them, with
        # where its versions are, for the person who has to settle it.
        warnings = []
        if conflicts:
            first = min(conflicts)
            warnings.append(
                f"{len(conflicts):,} lemma(s) have versions that state "
                f"different things, and are suspended until all but one "
                f"version of each is deleted by hand (e.g. {first}: "
                + ", ".join(conflicts[first]) + ")."
            )
        dag = cls(lemmas, hashes, axioms, certs, refs, root, warnings,
                  forked, conflicts)
        dag.fork_missing = {c for candidates in ranked.values() for node in candidates
                            for c in node['cited_lemmas'] if c not in lemmas}
        counts: Dict[str, int] = {}
        for cert in certs:
            lid = cert.get("lemma_id")
            if not isinstance(lid, str):
                continue
            if lid not in lemmas:
                dag._orphan_certs.setdefault(lid, []).append(cert)
            elif certificates.is_valid(cert, hashes[lid]):
                counts[lid] = counts.get(lid, 0) + certificates.count(cert)
        for lid, node in lemmas.items():
            count = counts.get(lid, 0)
            if count != node.get('verified_count', 0):
                if shared:
                    lemmas[lid] = dict(node, verified_count=count)
                else:
                    node['verified_count'] = count
        return dag

    def _replace(self, susp: Optional["suspension.Suspension"] = None,
                 cited_by: Optional[Dict[str, List[str]]] = None,
                 depth: Optional[Dict[str, int]] = None,
                 ancestry: Optional["citations.Ancestry"] = None,
                 **changes: Any) -> "Dag":
        """A new Dag with changes; susp, when given, is its suspension —
        one the caller knows is still right — and otherwise it is computed
        when first asked for. What is read off the citations (who cites
        whom, depths, ancestries) is carried over when the lemmas are
        unchanged; when they change it is the caller's, for the new
        lemmas, or built when first asked for."""
        fields = dict(
            lemmas=self.lemmas, hashes=self.hashes, axioms=self.axioms,
            certificate_lines=self.certificates,
            refutation_files=self.refutations, root=self.root,
            warnings=self.warnings, forked=self.forked, conflicts=self.conflicts,
        )
        fields.update(changes)
        dag = Dag(**fields)
        dag._orphan_certs = self._orphan_certs
        dag.fork_missing = self.fork_missing
        dag._suspension = susp
        if "axioms" not in changes:
            dag._axiom_ids = self._axiom_ids
        if "lemmas" in changes:
            dag._cited_by, dag._depth, dag._ancestry = cited_by, depth, ancestry
        else:
            dag._cited_by, dag._depth, dag._ancestry = (
                self._cited_by, self._depth, self._ancestry)
        return dag

    # -- reading -------------------------------------------------------------

    def suspension(self) -> "suspension.Suspension":
        """The suspension of this DAG (suspension.py), computed once."""
        if self._suspension is None:
            self._suspension = suspension.compute(
                self.lemmas, self.hashes, self.certificates,
                [ref for _path, ref in self.refutations], self.conflicts,
                citers=self.cited_by_map(), axiom_ids=self.axiom_ids(),
            )
        return self._suspension

    def axiom_ids(self) -> FrozenSet[str]:
        """The ids axioms.toml defines (suspension.axiom_ids), built once
        for this snapshot and carried to the Dags its commits make."""
        if self._axiom_ids is None:
            self._axiom_ids = suspension.axiom_ids(self.axioms)
        return self._axiom_ids

    def missing_citations(self, node: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """The lemma ids and axiom ids node cites that this DAG does not
        hold (suspension.missing_citations): a dangling citation, which
        suspends the lemma whatever its certificates."""
        return suspension.missing_citations(node, self.lemmas, self.axiom_ids())

    def cited_by_map(self) -> Dict[str, List[str]]:
        """Every cited id, with the lemmas citing it (citations.py), built
        once. Shared with the Dags this one's commits make, so it is not
        to be changed."""
        if self._cited_by is None:
            self._cited_by = citations.build_cited_by(self.lemmas)
        return self._cited_by

    def cited_by(self, lemma_id: str) -> List[str]:
        """The lemmas that cite lemma_id directly, suspended or not; [] for
        a lemma nothing cites."""
        return list(self.cited_by_map().get(lemma_id, ()))

    def depths(self) -> Dict[str, int]:
        """Every lemma's depth (citations.depths), built once; a lemma of a
        citation cycle has none. Not to be changed."""
        if self._depth is None:
            self._depth = citations.depths(self.lemmas, self.cited_by_map())
        return self._depth

    def ancestry(self) -> "citations.Ancestry":
        """The sketches of every lemma's ancestry (citations.Ancestry),
        built once."""
        if self._ancestry is None:
            self._ancestry = citations.Ancestry.build(self.lemmas, self.cited_by_map())
        return self._ancestry

    def hash(self, lemma_id: str) -> str:
        """The lemma's Merkle hash. KeyError for a lemma the DAG does not
        hold; MerkleCycleError for one of a citation cycle."""
        if lemma_id not in self.lemmas:
            raise KeyError(f"{lemma_id!r} is not a lemma of this DAG")
        h = self.hashes.get(lemma_id)
        if h is None:
            raise merkle.MerkleCycleError(f"{lemma_id} is on a citation cycle")
        return h

    def hash_of(self, lemma_id: str, node: Dict[str, Any]) -> str:
        """The hash node would have under lemma_id, over this DAG and its
        axioms: a proof the command holds (its proof is in node), as
        the verifiers checked it or as it is about to be committed.

        No cycle check beyond what it cites directly: a new lemma is cited
        by nothing, and a reproof cannot cite the lemma it re-proves or
        anything above it (they are suspended, hidden from the prover). It
        does refuse to hash over a cited lemma that has no hash (a cycle
        the load found), as the load would."""
        for c in merkle.ids(node.get("cited_lemmas")):
            if c == lemma_id:
                raise merkle.MerkleCycleError(f"{lemma_id} cites itself")
            if c in self.lemmas and self.hashes.get(c) is None:
                raise merkle.MerkleCycleError(
                    f"{c}, which it cites, is on or above a citation cycle")
        return self._merkle().node_hash(node)

    def _merkle(self) -> "merkle.Merkle":
        if self._tree is None:
            self._tree = merkle.Merkle(self.lemmas, self.axioms, clean=True)
        return self._tree

    def refutations_for(self, lemma_id: str) -> List[Tuple[Path, Dict[str, Any]]]:
        """The lemma's refutations, as (path, record), oldest first."""
        return [
            (path, ref) for path, ref in self.refutations
            if str(ref.get("lemma_id") or "") == str(lemma_id)
        ]

    def proofs(self, lemma_ids: Iterable[str], *, missing_ok: bool = False) -> Dict[str, str]:
        """The proofs of the lemmas' current versions (read)."""
        records = self.read(lemma_ids, ("proof",), missing_ok=missing_ok)
        return {lid: rec["proof"] for lid, rec in records.items()}

    def read(self, lemma_ids: Iterable[str], fields: Sequence[str], *,
             missing_ok: bool = False) -> Dict[str, Dict[str, Any]]:
        """The given fields of the stream records of the lemmas' current
        versions. Seek straight to each record. A path and offset are only
        hints: a record is taken only when its id and proof hash match. On
        a move (a prune, a pull) the streams are scanned again under the
        workspace lock, so a prune in progress is waited for, not raced.
        A search can skip versions no longer on disk (missing_ok); even
        then, never substitute another version or ignore a read error."""
        by_file: Dict[str, List[str]] = {}
        for lid in lemma_ids:
            by_file.setdefault(self.lemmas[lid]['file'], []).append(lid)
        out: Dict[str, Dict[str, Any]] = {}
        missing: Set[str] = set()

        def take(lid, rec):
            if not rec or rec.get('type') not in (LEMMA, REPROOF) or _record_id(rec) != lid:
                return False
            proof = str(rec.get('proof') or '')
            if merkle.normalized_hash(proof) != self.lemmas[lid]['proof_hash']:
                return False
            out[lid] = {k: proof if k == 'proof' else rec.get(k) for k in fields}
            return True

        for rel, lids in by_file.items():
            path = self.root / rel
            try:
                with path.open('rb') as f:
                    for lid in lids:
                        node = self.lemmas[lid]
                        offset = node.get('offset')
                        if offset is not None:
                            f.seek(offset)
                            try:
                                rec = streams.parse_line(path, node['line'], f.readline())
                            except streams.StreamError:
                                # An old offset can point inside a line. A
                                # real parse error is reported by the rescan.
                                rec = None
                            if take(lid, rec):
                                continue
                        missing.add(lid)
            except FileNotFoundError:
                missing.update(lids)
            except OSError as exc:
                raise streams.StreamError(path, 0, f'cannot be read: {exc}') from exc
        if missing:
            try:
                with locking.workspace(self.root, write=False):
                    for _, _, _path, _line, rec in streams.records(self.root / DIR_NAME):
                        rid = _record_id(rec)
                        if rid in missing and take(rid, rec):
                            missing.remove(rid)
                            if not missing:
                                break
            except OSError as exc:
                raise streams.StreamError(self.root / DIR_NAME, 0, f'cannot be read: {exc}') from exc
        if missing and not missing_ok:
            lid = min(missing)
            node = self.lemmas[lid]
            raise RecordMissing(self.root / node['file'], node['line'], _CHANGED.format(lid), lid)
        return out

    def proof(self, lemma_id: str) -> str:
        return self.proofs([lemma_id])[lemma_id]

    # -- the command's own changes ------------------------------------------

    def with_node(self, node: Dict[str, Any], evidence: audits.Evidence) -> "Dag":
        # Apply counts into the same private map that receives the version.
        lemmas = dict(self.lemmas)
        updated = self.with_evidence(evidence, lemmas)
        own = updated._orphan_certs.get(node['id'], [])
        return updated._install_version(lemmas, node, own)

    def with_additions(self, nodes: List[Dict[str, Any]], evidence: audits.Evidence) -> "Dag":
        """Many new ids, none cited by the old DAG. Only this batch can
        contain a new cycle. Process it in dependency order so a cycle in
        either graph also blocks new citers, regardless of file order."""
        added = {node['id']: node for node in nodes}
        citers = citations.build_cited_by(added)
        order = citations.dependency_order(added, citers)
        lemmas = dict(self.lemmas)
        updated = self.with_evidence(evidence, lemmas)
        lemmas.update(added)
        tree = merkle.Merkle(lemmas, self.axioms, clean=True)
        hashes = dict(self.hashes)
        hashes.update(dict.fromkeys(added))  # cycles and everything above them
        for lid in order:
            node = added[lid]
            if not any(c in lemmas and hashes[c] is None for c in node['cited_lemmas']):
                hashes[lid] = tree.node_hash(node, clean=True)
        susp = updated._suspension
        axiom_ids = self.axiom_ids()
        for lid, node in added.items():
            node['verified_count'] = sum(certificates.count(c)
                for c in updated._orphan_certs.get(lid, ()) if certificates.is_valid(c, hashes[lid]))
            # The old suspension stands only while every new lemma is
            # usable: certified, citing nothing suspended, and citing
            # nothing that is not there (in the old DAG or this batch).
            if susp is not None and (
                    not node['verified_count']
                    or any(c in susp for c in node['cited_lemmas'])
                    or any(suspension.missing_citations(node, lemmas, axiom_ids))):
                susp = None
        if susp is not None and any(ref['lemma_id'] in added for _, ref in updated.refutations):
            susp = None
        combined = dict(self.cited_by_map())
        for lid, new in citers.items():
            combined[lid] = [*combined.get(lid, ()), *new]
        result = updated._replace(susp, combined, lemmas=lemmas, hashes=hashes)
        result._orphan_certs = {k: v for k, v in updated._orphan_certs.items() if k not in added}
        return result

    def _install_version(self, lemmas: Dict[str, Dict[str, Any]], node: Dict[str, Any],
                         own: List[Dict[str, Any]]) -> "Dag":
        """Finish a batch in its private lemma map after applying evidence.
        own: the new lemma's certificates (this batch's, and any orphans
        from an interrupted commit of the same lemma)."""
        lid = node['id']
        old = lemmas.get(lid)
        lemmas[lid] = node
        hashes = dict(self.hashes)
        tree = merkle.Merkle(lemmas, self.axioms, clean=True)
        cited = node["cited_lemmas"]
        if lid in cited or any(c in lemmas and hashes.get(c) is None for c in cited):
            hashes[lid] = None
        else:
            hashes[lid] = tree.node_hash(node, clean=True)
        if old is None:
            node['verified_count'] = sum(certificates.count(c) for c in own
                                         if certificates.is_valid(c, hashes[lid]))
            susp = None
            if self._suspension is not None:
                susp = suspension.with_lemma(
                    self._suspension, lid, node, hashes[lid],
                    own,
                    [r for _p, r in self.refutations
                     if str(r.get("lemma_id") or "").strip() == lid],
                    self.conflicts, lemmas=lemmas, axiom_ids=self.axiom_ids(),
                )
            # Nothing cites a new lemma: its depth and ancestry are its
            # own, and no other lemma's moves. One citing a cycle (no hash,
            # possible for a pulled lemma) has neither, as on a cold load,
            # where dependency_order leaves it out.
            depth, ancestry = self._depth, self._ancestry
            if hashes[lid] is not None:
                if depth is not None:
                    depth = dict(depth)
                    depth[lid] = citations.depth_of(lemmas, depth, node)
                if ancestry is not None:
                    ancestry = ancestry.with_lemma(lemmas, node)
            installed = self._replace(susp, self._carried_cited_by(lid, old, node),
                                      depth, ancestry, lemmas=lemmas, hashes=hashes)
            if lid in self._orphan_certs:
                # Counted above; once the lemma is in, they are ordinary
                # certificates (still in certificate_lines), not orphans.
                installed._orphan_certs = {
                    k: v for k, v in self._orphan_certs.items() if k != lid}
            return installed
        changed = {lid}
        if old["statement_hash"] != node["statement_hash"]:
            # A reproof changes what lid cites, never who cites lid.
            for k in self.cited_by_map().get(lid, ()):
                if hashes.get(k) is not None:
                    hashes[k] = tree.node_hash(lemmas[k], clean=True)
                    changed.add(k)
        # A reproof (repair only): old evidence may match the new hashes.
        for k in changed:
            lemmas[k] = dict(lemmas[k], verified_count=0)
        for cert in self.certificates:
            k = cert.get('lemma_id')
            if k in changed and certificates.is_valid(cert, hashes[k]):
                lemmas[k]['verified_count'] += certificates.count(cert)
        # A reproof citing what its old version cited moves no depth and
        # no ancestry; one citing something else moves those of everything
        # above it, so they are built again when next asked for.
        same = set(old["cited_lemmas"]) == set(node["cited_lemmas"])
        return self._replace(cited_by=self._carried_cited_by(lid, old, node),
                             depth=self._depth if same else None,
                             ancestry=self._ancestry if same else None,
                             lemmas=lemmas, hashes=hashes)

    def _carried_cited_by(self, lid: str, old: Optional[Dict[str, Any]],
                          node: Dict[str, Any]) -> Optional[Dict[str, List[str]]]:
        """This DAG's map of who cites whom with lid's version old replaced
        by node (old None for a new lemma); None when the map was never
        built, so the new DAG builds its own when asked."""
        if self._cited_by is None:
            return None
        before = set(old["cited_lemmas"]) if old is not None else set()
        after = set(node["cited_lemmas"])
        if before == after:
            return self._cited_by
        out = dict(self._cited_by)
        for c in before - after:
            kept = [x for x in out.get(c, ()) if x != lid]
            if kept:
                out[c] = kept
            else:
                out.pop(c, None)
        for c in after - before:
            out[c] = [*out.get(c, ()), lid]
        return out

    def with_evidence(self, evidence: audits.Evidence,
                      private_lemmas: Optional[Dict[str, Dict[str, Any]]] = None) -> "Dag":
        """Apply a batch without copying the lemma map per certificate. Only
        a change in validity (not another acceptance) invalidates suspension."""
        lines, added, gone = evidence.certificates, evidence.refutations, set(evidence.dismissed)
        nodes = private_lemmas
        susp = self._suspension
        orphans = self._orphan_certs
        # Lemmas given their first valid certificate: the suspension is
        # brought up to date for them (suspension.with_own_changes), not
        # recomputed over the whole DAG.
        first: Dict[str, List[Dict[str, Any]]] = {}
        for c in lines:
            lid = c.get('lemma_id')
            if not isinstance(lid, str):
                continue
            if lid not in self.lemmas:
                if orphans is self._orphan_certs:
                    orphans = dict(orphans)
                if orphans.get(lid) is self._orphan_certs.get(lid):
                    orphans[lid] = list(orphans.get(lid, ()))
                orphans[lid].append(c)
            elif lid in self.lemmas and certificates.is_valid(c, self.hashes[lid]):
                if nodes is None:
                    nodes = dict(self.lemmas)
                count = nodes[lid].get('verified_count', 0)
                if not count or lid in first:
                    first.setdefault(lid, []).append(c)
                nodes[lid] = dict(nodes[lid], verified_count=count + certificates.count(c))
        changes: Dict[str, Any] = {}
        if nodes is not None:
            changes['lemmas'] = nodes
        if lines:
            changes['certificate_lines'] = [*self.certificates, *lines]
        # Lemmas whose own status may have changed: a first certificate, or
        # a counting refutation added or dismissed. The suspension is
        # brought up to date for them (suspension.with_own_changes), never
        # recomputed over the whole DAG for it.
        affected: Set[str] = set(first)
        if added or gone:
            refs: List[Tuple[Path, Dict[str, Any]]] = []
            for path, ref in self.refutations:
                if path not in gone:
                    refs.append((path, ref))
                elif refutations.is_counting(ref, self.hashes.get(ref['lemma_id'])):
                    affected.add(ref['lemma_id'])
            affected.update(r['lemma_id'] for _, r in added
                            if refutations.is_counting(r, self.hashes.get(r['lemma_id'])))
            changes['refutation_files'] = refs + added
        affected &= self.lemmas.keys()
        if susp is not None and affected:
            current = nodes if nodes is not None else self.lemmas
            refs_of: Dict[str, List[Dict[str, Any]]] = {}
            for _path, ref in changes.get('refutation_files', self.refutations):
                if ref.get('lemma_id') in affected:
                    refs_of.setdefault(ref['lemma_id'], []).append(ref)
            # Every own reason is taken again, a dangling citation among
            # them: a certificate arriving, or a refutation dismissed, never
            # lifts a lemma that cites what is not there.
            axiom_ids = self.axiom_ids()
            susp = suspension.with_own_changes(
                susp,
                {lid: suspension.own_reasons(
                    lid, self.hashes.get(lid), bool(current[lid].get('verified_count')),
                    refs_of.get(lid, ()), self.conflicts,
                    node=current[lid], lemmas=current, axiom_ids=axiom_ids)
                 for lid in affected},
                current, self.cited_by_map())
        if not changes:
            return self
        updated = self._replace(susp, self._cited_by, self._depth, self._ancestry, **changes)
        updated._orphan_certs = orphans
        return updated


# ----------------------------------------------------------------------------
# Writing: the run's streams
# ----------------------------------------------------------------------------
def _user_header(ctx) -> Dict[str, str]:
    """The header every stream file of this run starts with: whose it is
    (the config's user.id, user.name, user.email) and the run. Not the
    model: a resumed run may use another, so each record that depends on
    one names its own."""
    return {
        config.USER_ID_KEY: ctx.user,
        config.USER_NAME_KEY: config.get(config.USER_NAME_KEY) or "",
        config.USER_EMAIL_KEY: config.get(config.USER_EMAIL_KEY) or "",
        "run_id": ctx.run_id,
    }


def writer(ctx, kind: str) -> "streams.Writer":
    """The run's stream of one kind ("dags", "certificates",
    "computations"), made the first time it is asked for."""
    with ctx.run.writers_lock:
        w = ctx.run.writers.get(kind)
        if w is None:
            w = streams.Writer(Path(ctx.paths.conjecture_root) / kind, ctx.user,
                               ctx.run_id, _user_header(ctx))
            ctx.run.writers[kind] = w
        return w


def new_lemma_id(ctx) -> str:
    """A new candidate's permanent id, <user_id>/<run_id>/<6 hex digits>:
    drawn again while the DAG holds it or the run has handed it out before
    (ctx.run.issued_ids, which a resumed run seeds from its checkpoint). No
    other run can draw it, since its run id is in it."""
    prefix = f"{ctx.user}/{ctx.run_id}/"
    with ctx.run.id_lock:
        while True:
            lemma_id = prefix + secrets.token_hex(3)
            if lemma_id not in ctx.run.issued_ids and lemma_id not in ctx.dag.lemmas:
                ctx.run.issued_ids.add(lemma_id)
                return lemma_id


def _record(ctx, kind: str, lemma_id: str, node: Dict[str, Any]) -> Dict[str, Any]:
    """A lemma (or reproof) record, in the order the stream writes it, its
    statement and proof normalized: the one place a lemma's text is
    normalized, so the load can hash it as stored. Its model is the one
    that wrote the proof (node["_model"], which the proof loop sets; this
    run's prover's otherwise), left out when not known; no hash covers it."""
    model = str(node["_model"] if "_model" in node
                else _recorded_model(ctx, "prover"))
    record = {
        "type": kind,
        "id": lemma_id,
        "statement": merkle.normalize(node["statement"]),
        "proof": merkle.normalize(node["proof"]),
        "cited_lemmas": [str(c) for c in node.get("cited_lemmas", [])],
        "cited_axioms": list(node.get("cited_axioms", [])),
        "code": [
            {"hash": e["hash"], "lang": e["lang"],
             "produced_output": e.get("produced_output")}
            for e in computations.entries(node)
        ],
        "proved_at": certificates.now_iso(),
    }
    if model:
        record["model"] = model
    return record


def _store_computations(ctx, node: Dict[str, Any]) -> None:
    """Copy the scripts a node cites into code/<user_id>/<run_id>/ and record
    their executions (computations.store): the first step of a commit, so a
    lemma is never in a stream without its scripts."""
    sources = node.get("_code_sources") or {}
    if computations.entries(node) and sources:
        computations.store(Path(ctx.paths.conjecture_root), ctx.user, ctx.run_id,
                           node, sources, writer(ctx, computations.DIR_NAME))


def commit_lemma_to_dag(
    ctx, lemma_id: str, node: Dict[str, Any], verified_hash: Optional[str],
    verbose: bool = True, checks: Sequence[Dict[str, Any]] = (),
    *, restates: Optional[str] = None, original: Optional["Dag"] = None,
) -> str:
    """Certify node and commit it to the run's dags/ stream under the id
    its candidate was given (new_lemma_id); returns the id.

    The order is certificate, then lemma (_certify_before_write): a reader
    between the two sees a certificate for a lemma not in the DAG yet,
    which counts for nothing, never a lemma without its certificate. Under
    the DAG lock, so the threads of a parallel run commit one at a time.

    restates, when given, is the lemma a repair re-proved under a changed
    statement (proofs repair): the statement never changes under an id, so
    the proof is committed as this new lemma, which nothing records as
    replacing that one. It is guarded as a reproof is (commit_reproof),
    original being the DAG the repair started from: if that lemma changed
    meanwhile — another process repaired, pruned or forked it, or a walk
    saw it or what it stands on move — or a citation of the new proof
    became suspended since the prover's round (refresh.unusable_citation),
    LemmaChanged is raised and nothing is written."""
    from .refresh import publish, unusable_citation, walk_blocked
    original = original or ctx.dag
    with publish(ctx) as dag:
        if lemma_id in dag.lemmas:
            # new_lemma_id never hands out an id the DAG holds, and a lemma
            # is committed once: this is a bug, not a state to recover from.
            raise ValueError(f"{lemma_id} is already in the DAG")
        if restates is not None:
            current = dag.lemmas.get(restates)
            before = original.lemmas.get(restates)
            if (current is None or before is None or restates in dag.forked
                    or walk_blocked(ctx, dag, restates)
                    or original.hashes.get(restates) != dag.hashes.get(restates)
                    or version_of(current) != version_of(before)):
                raise LemmaChanged(f'{restates} changed during its repair; nothing '
                                   f'was written')
            bad = unusable_citation(ctx, dag, node, replacement=True)
            if bad is not None:
                raise LemmaChanged(
                    f'{restates}: {bad}, which the proof of its revised statement '
                    f'cites, became suspended during the repair; nothing was written')
        record = _record(ctx, LEMMA, lemma_id, node)
        if restates is not None:
            _check_repair_hash(dag, lemma_id, record, verified_hash, restates=restates)
        _store_computations(ctx, node)
        audits.write_checks(ctx, dag, checks, writer(ctx, certificates.DIR_NAME))
        _certify_before_write(ctx, dag, lemma_id, node, record, verified_hash, verbose)
        writer(ctx, DIR_NAME).append(record)
        return lemma_id


class ReproofRefused(Exception):
    """A re-proof the streams cannot make the lemma's current version (it
    repeats an earlier version word for word): nothing was written, and the
    refutations stay."""


class LemmaChanged(Exception):
    """The lemma a verification or repair started from was changed from
    outside (a pull, another run, a prune) before its result could be
    written: nothing was written, and the walk skips it."""


def _check_repair_hash(dag: Dag, lemma_id: str, record: Dict[str, Any],
                       verified_hash: Optional[str], *, restates: Optional[str] = None) -> None:
    """Under the publication lock, before writing even scripts or audits.
    A repair must publish the version checked, whether under the old id or
    a fresh one. Failure to *write* a matching certificate is separate."""
    try:
        h = dag.hash_of(lemma_id, record)
    except merkle.MerkleCycleError:
        h = None
    if h is None or h != verified_hash:
        raise LemmaChanged(f'{restates or lemma_id}: a lemma its new proof cites changed during '
                           f'the verification; nothing was written')


def commit_reproof(
    ctx, lemma_id: str, node: Dict[str, Any], verified_hash: Optional[str],
    verbose: bool = True, *, original: Optional[Dag] = None,
    objections: Sequence[Tuple[Path, Dict[str, Any]]] = (),
) -> None:
    """Commit a re-proof of a lemma already in the DAG (proofs repair): a
    reproof record in the run's own stream, superseding the current
    version, certified first the way a new lemma is. The new proof is of
    the lemma's own statement: a proof of another statement is a new lemma
    (commit_lemma_to_dag with restates), and is refused here."""
    from .refresh import publish, unusable_citation, walk_blocked
    original = original or ctx.dag
    before = original.lemmas[lemma_id]
    with publish(ctx) as dag:
        current = dag.lemmas.get(lemma_id)
        # walk_blocked as well: a change the walk saw stays a change, even
        # if the version it moved away from has come back since.
        if (current is None or lemma_id in dag.forked
                or walk_blocked(ctx, dag, lemma_id)
                or original.hashes[lemma_id] != dag.hashes[lemma_id]
                or version_of(current) != version_of(before)):
            raise LemmaChanged(f'{lemma_id} changed during its repair; nothing was written')
        # The last word on cycles: a lemma that started citing lemma_id
        # since the prover's round (another run's commit) may be among the
        # new proof's citations. hash_of cannot see this cycle yet, since
        # what it would pass through still hashes against the old version.
        above = dependents(dag, [lemma_id]) | {lemma_id}
        loop = sorted(above.intersection(str(c) for c in node.get('cited_lemmas') or []))
        if loop:
            raise LemmaChanged(f'{lemma_id} changed during its repair: its new proof cites '
                               f'{loop[0]}, which now stands on it; nothing was written')
        record = _record(ctx, REPROOF, lemma_id, node)
        if record["statement"] != merkle.normalize(str(current.get("statement") or "")):
            # A bug, not a state to recover from: the caller commits a
            # changed statement as a new lemma.
            raise ValueError(f"a reproof of {lemma_id} must keep its statement")
        record["supersedes"] = version_of(current)
        bad = unusable_citation(ctx, dag, record, replacement=True)
        if bad is not None:
            raise LemmaChanged(f'{lemma_id}: {bad}, which its new proof cites, became '
                               f'suspended during the repair; nothing was written')
        fresh = _repeats_current(ctx, dag, lemma_id, current, record)
        _check_repair_hash(dag, lemma_id, record, verified_hash)
        if fresh:
            # The current version word for word: accepted again, as a
            # re-verification accepts. A second record of it would be
            # redundant, and could take the place of its first record at
            # the load (_leaves keeps the first in path order), losing what
            # that one supersedes.
            certified = _certify_before_write(ctx, dag, lemma_id, node, record,
                                              verified_hash, verbose)
            ctx.ui.log(f'{lemma_id}: the new proof is the current one word for word; '
                       f'it is certified again, with no new version.', verbose)
        else:
            _store_computations(ctx, node)
            certified = _certify_before_write(ctx, dag, lemma_id, node, record,
                                              verified_hash, verbose)
            writer(ctx, DIR_NAME).append(record)
        if certified:
            for path, ref in objections:
                try:
                    if refutations.dismiss(path, ref):
                        ctx.ui.log(f'Refutation dismissed: {path}', verbose)
                except OSError as e:
                    ctx.ui.log(f'Could not delete the refutation {path}: {e}', verbose)


def _repeats_current(ctx, dag: "Dag", lemma_id: str, current: Dict[str, Any],
                     record: Dict[str, Any]) -> bool:
    """Whether the reproof is the current version word for word (True:
    accept it again, writing no record). A reproof naming any other
    version the lemma's records know of is refused, whether as a record or
    as what one supersedes (its own record may be gone: a prune stopped
    part-way deletes older versions first). As a record: _leaves keeps one
    record per version, the first in load (path) order, so the copy would
    merge with it and what each supersedes would depend on file names. As
    a target: the record superseding it and the reproof would supersede
    each other, a circle the load settles as a fork, where an old
    certificate of the repeated version can win. Otherwise nothing
    supersedes the reproof and it supersedes the lemma's one candidate (a
    fork is refused before this): it becomes the one candidate, with no
    circle, whatever the file order."""
    new = version_of(_version(record, dag.root / DIR_NAME, 0, ctx.user, ctx.run_id,
                              dag.root, 'pending'))
    if new == version_of(current):
        return True
    if any(row.get('type') in (LEMMA, REPROOF) and row.get('id') == lemma_id
           and new in (version_of(row), row.get('supersedes'))
           for f in ctx.run.stream_index.files.values() for row in f.rows):
        raise ReproofRefused(
            f'{lemma_id}: the new proof repeats an earlier version of the lemma '
            f'word for word, which cannot be made current again; nothing was '
            f'written, and its refutations stay')
    return False


def _certify_before_write(
    ctx, dag: "Dag", lemma_id: str, node: Dict[str, Any],
    record: Dict[str, Any], verified_hash: Optional[str], verbose: bool,
) -> Optional[str]:
    """Record a certificate for a lemma this run just accepted, before the
    lemma is written: the first half of a commit. Returns the certified
    hash, or None if no certificate could be issued.

    The hash is the one the lemma will have once it is written: the
    in-memory DAG with node in place under its id. verified_hash is the
    hash of the version the verifiers checked (_verified_hash); when the
    two differ — something it stands on changed between the verification
    and the commit — the certificate would cover a version nobody verified,
    so none is issued and the lemma stays suspended until proofs verify
    checks it. A certificate that cannot be written does not undo the
    acceptance: the lemma is committed anyway, suspended. Its model is the
    one the check ran on (node["_verifier_model"], which the proof loop
    sets: a check restarted on the fallback ran there), else this run's
    verifiers'."""
    model = str(node.get("_verifier_model") or _recorded_model(ctx, VERIFIER_ROLE))
    try:
        h = dag.hash_of(lemma_id, record)
    except merkle.MerkleCycleError as e:
        ctx.ui.log(f"No certificate for {lemma_id}: {e}", verbose)
        return None
    if h != verified_hash:
        ctx.ui.log(
            f"No certificate for {lemma_id}: something it stands on changed "
            f"between the verification and the commit, so the version "
            f"committed is not the one the verifiers checked. It stays "
            f"suspended until verified again: run proofs verify "
            f"{Path(ctx.paths.conjecture_root).name} --lemma {lemma_id}.",
            verbose,
        )
        return None
    if lemma_id not in dag.lemmas and any(
        certificates.is_valid(c, h) and c.get('verifier') == ctx.user and c.get('model') == model
        for c in dag._orphan_certs.get(lemma_id, ())
    ):
        return h  # interrupted between this certificate and the lemma
    try:
        certificates.record(writer(ctx, certificates.DIR_NAME), lemma_id, h, ctx.user, model)
    except OSError as e:
        ctx.ui.log(f"Could not write the certificate for {lemma_id}: {e}", verbose)
        return None
    how = f"model {model}" if model else "human acceptance"
    ctx.ui.log(f"Certificate for {lemma_id}: accepted by {ctx.user} ({how}).", verbose)
    return h


def _verified_hash(dag: "Dag", node: Dict[str, Any]) -> Optional[str]:
    """The Merkle hash of a proof as the verifiers checked it: the node's
    statement, proof and citations, over the DAG they were shown. The node
    is hashed under a key no lemma can have, so it neither replaces a
    lemma nor depends on the id it will be committed under. None when the
    hash cannot be computed (a citation cycle below it)."""
    try:
        return dag.hash_of("\x00verified", node)
    except merkle.MerkleCycleError:
        return None


# ----------------------------------------------------------------------------
# What the run tells the operator
# ----------------------------------------------------------------------------
def suspension_kinds(dag: "Dag") -> Dict[str, Set[str]]:
    """The suspended lemmas (see suspension.py) sorted by what brings each
    back, every lemma in exactly one kind, the first that holds of it:

      conflict     its versions state different things: a person deletes
                   all but one
      cycle        on a citation cycle, so it has no hash and no
                   certificate can be valid for it
      dangling     cites a lemma id no stream holds (pruned, or not
                   pulled) or an axiom id axioms.toml lacks: its hash
                   covers a statement that is not there
      refuted      a refutation counts against it: proofs repair
      uncertified  no valid certificate, and nothing else of its own:
                   proofs verify --uncertified
      cites        suspended only for citing a suspended lemma: its own
                   certificate stands, so it comes back with what it cites
    """
    susp = dag.suspension()
    kinds: Dict[str, Set[str]] = {
        k: set() for k in
        ("conflict", "cycle", "dangling", "refuted", "uncertified", "cites")
    }
    if not susp.suspended:
        return kinds
    for lid in susp.suspended:
        node = dag.lemmas[lid]
        if lid in dag.conflicts:
            kinds["conflict"].add(lid)
        elif dag.hashes.get(lid) is None:
            kinds["cycle"].add(lid)
        elif any(dag.missing_citations(node)):
            kinds["dangling"].add(lid)
        elif lid in susp.refuted:
            kinds["refuted"].add(lid)
        elif not node.get('verified_count'):
            kinds["uncertified"].add(lid)
        else:
            kinds["cites"].add(lid)
    return kinds


def describe_suspension(dag: "Dag", name: str) -> str:
    """One line counting the suspended lemmas by kind (suspension_kinds),
    each with what brings it back; "" when none is suspended. Counts, never
    ids: a DAG can hold tens of thousands of suspended lemmas."""
    kinds = suspension_kinds(dag)
    total = sum(len(v) for v in kinds.values())
    if not total:
        return ""
    parts = [
        f"{len(kinds[kind]):,} {what}"
        for kind, what in (
            ("refuted", "refuted (proofs repair)"),
            ("uncertified", f"uncertified (proofs verify {name} --uncertified)"),
            ("cites", "only citing a suspended lemma"),
            ("dangling", "citing a lemma or axiom that is not there "
                         "(pull, or proofs prune --with-dependents)"),
            ("conflict", "forked with different statements (delete all but "
                         "one version by hand)"),
            ("cycle", "on a citation cycle"),
        )
        if kinds[kind]
    ]
    return (f"{total:,} lemma(s) are suspended, hidden from the planner and "
            f"the prover: " + "; ".join(parts) + ".")


def _warn_suspended(ctx, verbose: bool) -> None:
    """The run's warning for the suspended lemmas (see suspension.py): one
    line of counts by kind (describe_suspension), never a line per lemma."""
    line = describe_suspension(ctx.dag, Path(ctx.paths.conjecture_root).name)
    if line:
        ctx.ui.log(line, verbose)


def _settled(ctx, dag: "Dag", suspended: Iterable[str], conjecture: str,
             verbose: bool, *, announce: bool = True) -> Optional[str]:
    """Whether the DAG settles the conjecture now (resolution.find): the
    kind, "proved" or "disproved", or None while it is open. A DAG that
    holds both a proof and a disproof settles nothing — it is inconsistent,
    and the run is told so and goes on."""
    found = resolution.find(dag.lemmas, set(suspended), conjecture)
    kinds = {r.kind for r in found}
    if len(kinds) > 1:
        ctx.ui.log(
            "The DAG both proves and disproves the conjecture ("
            + "; ".join(r.lemma_id for r in found)
            + "): at least one of these proofs is wrong. Treating the "
            "conjecture as open; proofs verify --full on each will show where.",
            verbose,
        )
        return None
    if not found:
        return None
    if announce:
        for r in found:
            ctx.ui.log(f"{resolution.describe(r)}.", verbose)
    return found[0].kind


def _committed_in_run(dag: "Dag", in_flight: Optional[Dict[str, Any]]) -> Optional[str]:
    """The in-flight lemma's id when the DAG already holds it, else None:
    how a resumed run tells that the lemma it held in flight was committed
    before it stopped."""
    lid = str((in_flight or {}).get("lemma_id") or "")
    return lid if lid in dag.lemmas else None


def _committed_uncertified(dag: "Dag", susp: "suspension.Suspension",
                           in_flight: Dict[str, Any]) -> Optional[str]:
    """The id of the lemma a checkpoint's in-flight lemma was committed as,
    when it was committed but never certified (the run stopped between the
    two): suspended, not refuted, and with no certificate anywhere. None
    otherwise — and then the resume goes ahead."""
    lid = _committed_in_run(dag, in_flight)
    if lid is None or lid not in susp.suspended or lid in susp.refuted:
        return None
    if any(str(c.get("lemma_id") or "") == lid for c in dag.certificates):
        return None
    return lid


def _uncertified_message(ctx, lemma_id: str) -> str:
    return (
        f"The lemma in flight was committed as {lemma_id} but never certified "
        f"(the last run stopped between the two). It is suspended until "
        f"certified: run proofs verify {Path(ctx.paths.conjecture_root).name} "
        f"--lemma {lemma_id}. Not re-proving it."
    )


# ----------------------------------------------------------------------------
# Walking the citations
# ----------------------------------------------------------------------------
def _citation_closure(dag: "Dag", lemma_id: str) -> List[str]:
    """The lemma's cited-lemma closure in dependency order: every lemma it
    cites, dependencies first, the target last — the order proofs verify
    --full verifies in. A cited id the DAG does not hold is skipped, and a
    citation cycle is cut at the first repeat."""
    return _post_order(dag.lemmas, [lemma_id], dag.lemmas.__contains__)


def dependents(dag: "Dag", start: Iterable[str]) -> Set[str]:
    """Every lemma that cites one of start, directly or transitively."""
    cited_by = dag.cited_by_map()
    out: Set[str] = set()
    queue = list(start)
    while queue:
        for dep in cited_by.get(queue.pop(), []):
            if dep not in out:
                out.add(dep)
                queue.append(dep)
    return out - set(start)


def _dependency_order(dag: "Dag", ids: Set[str]) -> List[str]:
    """The given lemmas in dependency order: every lemma after the lemmas
    it cites that are among them — the order proofs export writes in. A
    citation cycle is cut at the first repeat; sorted start points keep
    the result deterministic."""
    return _post_order(dag.lemmas, sorted(ids), ids.__contains__)


def _post_order(lemmas: Dict[str, Dict[str, Any]], roots: Iterable[str],
                keep) -> List[str]:
    """Depth first from each root in turn, through the cited lemmas keep
    admits, each lemma after everything it cites; a citation cycle is cut
    at the first repeat. Iterative: a citation chain can be far deeper
    than Python's recursion limit."""
    out: List[str] = []
    done: Set[str] = set()
    on_stack: Set[str] = set()
    for root in roots:
        if root in done or not keep(root):
            continue
        on_stack.add(root)
        work = [(root, iter(lemmas[root].get("cited_lemmas", [])))]
        while work:
            lid, cited = work[-1]
            for c in cited:
                if c not in done and c not in on_stack and keep(c):
                    on_stack.add(c)
                    work.append((c, iter(lemmas[c].get("cited_lemmas", []))))
                    break
            else:
                work.pop()
                on_stack.discard(lid)
                done.add(lid)
                out.append(lid)
    return out
