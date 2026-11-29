"""proofs migrate, format 2 to 3: references.md becomes axioms.toml.

Format 2 kept a conjecture's citable results in references.md, a JSON array
of {id, slogan, "formal statement", reference} objects that proofs parse
wrote, and a lemma record cited them in "cited_references". Format 3 keeps
a short, hand-written list in axioms.toml, pinned by axioms.lock
(proofs/axioms), and a lemma cites them in "cited_axioms".

Per conjecture:

  * The references some lemma version cites (in any run's stream) become
    the axioms, under the same ids, their formal statements copied
    verbatim: the Merkle hash pins a citation by its statement's text, so
    every lemma hash, and with it every certificate and refutation, is
    unchanged.
  * The rest are written to references/migrated_references.md (the
    library's source material, gitignored) as readable text, and recorded
    in axioms.lock as retired with their statements' hashes, so one can
    later be restored under its old id, with the same statement, by
    proofs axioms lock.
  * Every lemma record's "cited_references" becomes "cited_axioms", in
    place, in every run's dags/ stream, and so does every key of that name
    in the checkpoints of the machine's runs.
  * A version hash (merkle.version_hash) hashes the cited axioms under the
    new key, so every version hash changes: every reproof's "supersedes",
    which names the version it replaces by that hash, is rewritten to the
    new hash of the same version.
  * references.md is deleted.

The lemma hash has no field names in it, so it does not move, with one
exception: a citation of an axiom id that is not there is hashed as a
marker naming its kind, and the kind is now "axiom" (format 2: "reference").
Such a lemma is suspended before and after (it cites nothing that exists),
and the report counts them.

Nothing is written until the DAG the new files would make has been built in
memory and found to have the same lemmas (each the version at the same
place in the files), hashes, forks and suspensions as the DAG format 2's
hashing makes of the old files; after the rewrite the DAG is read back from
disk and checked again before references.md goes. A run live on this machine stops the
migration before anything is touched: stop the run, migrate, then resume
it. Nothing is committed: the person reviews and commits.
"""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .. import axioms as axioms_mod
from ..workspace import layout as workspace
from . import merkle, streams
from .checkpoint import CHECKPOINT_FILENAME, CHECKPOINTS_DIRNAME
from .dag import DIR_NAME as DAGS_DIRNAME
from .dag import LEMMA, REPROOF, Dag

LEGACY_REFERENCES_FILENAME = "references.md"
OLD_KEY = "cited_references"
NEW_KEY = "cited_axioms"
MIGRATED_FILENAME = "migrated_references.md"

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class MigrationError(Exception):
    """The migration cannot go on; nothing it could not undo was written."""


@dataclass
class AxiomsReport:
    conjecture: Path
    axioms: int = 0
    moved: int = 0
    records: int = 0
    superseded: int = 0
    checkpoints: int = 0
    notes: List[str] = field(default_factory=list)


def _rename(rec: Dict[str, Any]) -> Dict[str, Any]:
    """A lemma record with its old citation key renamed."""
    if OLD_KEY not in rec:
        return rec
    if NEW_KEY in rec:
        raise MigrationError(
            f"lemma {rec.get('id')} has both {OLD_KEY} and {NEW_KEY}")
    return {(NEW_KEY if k == OLD_KEY else k): v for k, v in rec.items()}


def _rename_deep(obj: Any) -> Any:
    """obj with every dict key OLD_KEY renamed, at any depth."""
    if isinstance(obj, dict):
        return {(NEW_KEY if k == OLD_KEY else k): _rename_deep(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_deep(v) for v in obj]
    return obj


def _format2_version_hash(node: Dict[str, Any]) -> str:
    """merkle.version_hash as format 2 computed it: the cited axioms hashed
    under the key "cited_references". node is a record or an in-memory
    version, with its citations under either key."""
    sh, ph = merkle.text_hashes(node)
    cited = node.get(NEW_KEY) if NEW_KEY in node else node.get(OLD_KEY)
    return merkle.sha256_hex(merkle.canonical_json({
        "statement": sh,
        "proof": ph,
        "cited_lemmas": sorted(set(merkle.ids(node.get("cited_lemmas")))),
        OLD_KEY: sorted(set(merkle.ids(cited))),
        "code": merkle.code_entries(node),
    }).encode("utf-8"))


@contextmanager
def _format2_hashing():
    """merkle hashing as format 2 did, for building the DAG a format-2
    workspace had: version hashes under the old key, and an unresolved axiom
    marked "reference"."""
    version_hash, unresolved = merkle.version_hash, merkle._unresolved
    merkle.version_hash = _format2_version_hash
    merkle._unresolved = lambda kind, ident: unresolved(
        "reference" if kind == "axiom" else kind, ident)
    try:
        yield
    finally:
        merkle.version_hash, merkle._unresolved = version_hash, unresolved


def _version_map(root: Path) -> Dict[str, str]:
    """{format 2's version hash: format 3's} for every lemma version in the
    streams: what a reproof's "supersedes" is translated through."""
    out: Dict[str, str] = {}
    for _u, _r, _p, _l, rec in streams.records(root / DAGS_DIRNAME):
        if rec.get("type") in (LEMMA, REPROOF):
            out[_format2_version_hash(rec)] = merkle.version_hash(_rename(rec))
    return out


def _translate(rec: Dict[str, Any], versions: Dict[str, str]) -> Dict[str, Any]:
    """A lemma record as format 3 writes it: the citation key renamed, and
    the version it supersedes named by its format-3 hash. Keys keep their
    order."""
    out = _rename(rec)
    sup = out.get("supersedes")
    if isinstance(sup, str) and sup in versions and versions[sup] != sup:
        out = {**out, "supersedes": versions[sup]}
    return out


def _as_format2(rec: Dict[str, Any], back: Dict[str, str]) -> Dict[str, Any]:
    """A lemma record as format 2 wrote it, whether or not an interrupted
    migration translated it (_translate): its key renamed for the DAG's
    reader, and a supersedes naming a format-3 hash named by format 2's."""
    out = _rename(rec)
    sup = out.get("supersedes")
    if isinstance(sup, str) and sup in back:
        out = {**out, "supersedes": back[sup]}
    return out


def _free_path(directory: Path, name: str, text: str) -> Path:
    """Where to write text as name in directory without losing anything:
    name itself when it is not there or already holds text (a re-run),
    else the first name-2, name-3, ... that is free or holds text."""
    stem, suffix = os.path.splitext(name)
    n = 1
    while True:
        path = directory / (name if n == 1 else f"{stem}-{n}{suffix}")
        if not path.exists():
            return path
        try:
            if path.read_text(encoding="utf-8") == text:
                return path
        except (OSError, UnicodeDecodeError):
            pass
        n += 1


def read_legacy(root: Path) -> Optional[List[Dict[str, Any]]]:
    """references.md's entries, None when there is no file. Strict: a
    file that cannot be read stops the migration, since the hashes the
    DAG's certificates hold were computed over it."""
    path = root / LEGACY_REFERENCES_FILENAME
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text.startswith("```"):
            text = _FENCE.sub("", text).strip()
        data = json.loads(text) if text else []
    except (OSError, ValueError) as e:
        raise MigrationError(
            f"{path} is not readable JSON ({e}); repair it (look for git "
            f"conflict markers) and run proofs migrate again") from e
    if not isinstance(data, list):
        raise MigrationError(f"{path} is not a JSON array")
    return [r for r in data if isinstance(r, dict) and str(r.get("id") or "").strip()]


def needs_migration(root: Path) -> bool:
    """Whether a conjecture still holds anything of format 2's: a
    references.md, a lemma record citing by the old key, or a checkpoint
    holding it."""
    if (root / LEGACY_REFERENCES_FILENAME).exists():
        return True
    for _u, _r, _p, _l, rec in streams.records(root / DAGS_DIRNAME):
        if OLD_KEY in rec:
            return True
    for _u, _r, directory in streams.run_dirs(root / CHECKPOINTS_DIRNAME):
        cp = directory / CHECKPOINT_FILENAME
        if cp.is_file() and f'"{OLD_KEY}"' in cp.read_text(encoding="utf-8", errors="replace"):
            return True
    return False


def _as_axioms(legacy: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """references.md's entries as the DAG takes axioms, the last entry of
    an id winning, as format 2's hash took them; in first-appearance
    order."""
    by_id: Dict[str, Dict[str, str]] = {}
    for r in legacy:
        aid = str(r["id"]).strip()
        by_id[aid] = {
            "id": aid,
            "slogan": str(r.get("slogan") or "").strip(),
            "statement": str(r.get("formal statement") or ""),
            "source": str(r.get("reference") or "").strip(),
        }
    return list(by_id.values())


def _fingerprint(dag: Dag) -> Dict[str, Any]:
    """What must not move: every lemma's current version (by where it is in
    the files, since version hashes change) and hash, the forks, and the
    suspension."""
    return {
        "lemmas": {lid: (n.get("file"), n.get("line"),
                         n.get("statement_hash"), n.get("proof_hash"),
                         sorted(n.get("cited_lemmas") or []),
                         sorted(n.get(NEW_KEY) or []))
                   for lid, n in dag.lemmas.items()},
        "hashes": dict(dag.hashes),
        "forked": dict(dag.forked),
        "conflicts": dict(dag.conflicts),
        "suspended": sorted(dag.suspension().suspended),
    }


def _unresolved_citers(dag: Dag) -> Set[str]:
    """The lemmas citing an axiom id the DAG's axioms lack: the only ones
    whose hash the new marker kind moves."""
    ids = {a["id"] for a in dag.axioms}
    return {lid for lid, n in dag.lemmas.items()
            if any(a not in ids for a in n.get(NEW_KEY) or [])}


def _differences(before: Dict[str, Any], after: Dict[str, Any],
                 loose: Set[str]) -> List[str]:
    """What differs between two fingerprints, the hashes of the lemmas in
    loose (_unresolved_citers) aside."""
    out = []
    for key in before:
        b, a = before[key], after[key]
        if isinstance(b, dict):
            moved = sorted(k for k in set(b) | set(a)
                           if b.get(k) != a.get(k)
                           and not (key == "hashes" and k in loose))
            if moved:
                out.append(f"{key}: {len(moved)} differ (e.g. {', '.join(moved[:3])})")
        elif b != a:
            out.append(f"{key} differ")
    return out


def _migrated_text(entries: List[Dict[str, str]]) -> str:
    lines = [
        "# References migrated from references.md",
        "",
        "These results were in the conjecture's references.md but cited by no",
        "lemma when proofs migrate replaced it with axioms.toml. They are",
        "background now, not citable. To make one citable again, copy it into",
        "axioms.toml under its old id, with its statement unchanged, and run",
        "`proofs axioms lock`.",
        "",
    ]
    for a in entries:
        lines.append(f"## {a['id']}" + (f": {a['slogan']}" if a["slogan"] else ""))
        lines.append("")
        lines.append(a["statement"].strip())
        lines.append("")
        if a["source"]:
            lines.append(f"Source: {a['source']}")
            lines.append("")
    return "\n".join(lines)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def migrate_conjecture(root: Path) -> AxiomsReport:
    """Migrate one conjecture directory (see the module docstring)."""
    report = AxiomsReport(root)
    legacy = read_legacy(root)
    toml_path = root / axioms_mod.AXIOMS_FILENAME
    lock_path = root / axioms_mod.LOCK_FILENAME

    # --- the DAG as format 2 read it -----------------------------------------
    if legacy is None:
        # A re-run after references.md went: the axioms are already written.
        old_axioms = axioms_mod.load(root)
    else:
        old_axioms = _as_axioms(legacy)
    versions = _version_map(root)
    # A migration interrupted part-way has translated some files already:
    # their records cite under the new key (which _rename and
    # _format2_version_hash both take), and a reproof among them names the
    # version it supersedes by its format-3 hash. Read back through this
    # map, every record reads as format 2 wrote it, so the DAG before is
    # the one format 2 had, and the migration picks up where it stopped.
    # (A format-3 hash is never a format-2 one: the key names differ.)
    back = {v3: v2 for v2, v3 in versions.items()}
    with _format2_hashing():
        before_dag = Dag.from_files(root, old_axioms,
                                    edit=lambda rec: _as_format2(rec, back))
    before = _fingerprint(before_dag)
    loose = _unresolved_citers(before_dag)

    # --- the axioms: what some lemma version cites ----------------------------
    cited: Set[str] = set()
    for _u, _r, _p, _l, rec in streams.records(root / DAGS_DIRNAME):
        if rec.get("type") in (LEMMA, REPROOF):
            cited.update(merkle.ids(_rename(rec).get(NEW_KEY)))
    if legacy is not None:
        kept = [a for a in old_axioms if a["id"] in cited]
        moved = [a for a in old_axioms if a["id"] not in cited]
        for a in kept:
            if not a["statement"].strip():
                raise MigrationError(
                    f"{a['id']} in references.md has no formal statement but "
                    f"is cited; give it one (git history may have it) and "
                    f"run proofs migrate again")
            if not axioms_mod._ID.match(a["id"]):
                raise MigrationError(
                    f"{a['id']!r} in references.md cannot be an axiom id "
                    f"(letters, digits, _ and -)")
        toml_text = axioms_mod.render(kept)
        new_axioms = axioms_mod.parse(toml_text)
        lock = axioms_mod.locked(new_axioms, {
            a["id"]: {"hash": merkle.axiom_hash(a), "status": axioms_mod.RETIRED}
            for a in moved if a["statement"].strip() and axioms_mod._ID.match(a["id"])
        })
        report.axioms, report.moved = len(kept), len(moved)
    else:
        new_axioms, moved = old_axioms, []

    # --- the same DAG over the new files, in memory --------------------------
    simulated = _fingerprint(Dag.from_files(
        root, new_axioms, edit=lambda rec: _translate(rec, versions)))
    diffs = _differences(before, simulated, loose)
    if diffs:
        raise MigrationError(
            f"{root.name}: the migrated DAG would differ from the current one "
            f"({'; '.join(diffs)}); nothing was written")

    # --- write ----------------------------------------------------------------
    if legacy is not None:
        _write(toml_path, toml_text)
        _write(lock_path, axioms_mod.lock_text(lock))
        if moved:
            # references/ is this machine's and not in git: a file already
            # there under this name (hand-written, or another migration's)
            # is never overwritten.
            text = _migrated_text(moved)
            dest = _free_path(root / workspace.REFERENCES_DIRNAME, MIGRATED_FILENAME, text)
            _write(dest, text)
            if dest.name != MIGRATED_FILENAME:
                report.notes.append(
                    f"{workspace.REFERENCES_DIRNAME}/{MIGRATED_FILENAME} already held "
                    f"something else, left as it was; the uncited references "
                    f"went to {workspace.REFERENCES_DIRNAME}/{dest.name}")
        tokens = axioms_mod.estimate_tokens(new_axioms)
        if tokens > axioms_mod.BUDGET_TOKENS:
            report.notes.append(
                f"the {len(new_axioms)} axiom(s) come to about {tokens:,} tokens, "
                f"over the budget of {axioms_mod.BUDGET_TOKENS:,}: runs work, but "
                f"proofs axioms lock and update refuse the file until it is trimmed")

    if loose:
        report.notes.append(
            f"{len(loose)} lemma(s) cite an axiom id that is not there; their "
            f"hashes changed with the format, and they stay suspended")

    def edit(_line: int, rec: Dict[str, Any]) -> Dict[str, Any]:
        out = _translate(rec, versions)
        if out is not rec:
            report.records += 1
        if out.get("supersedes") != rec.get("supersedes"):
            report.superseded += 1
        return out

    for _u, _r, directory in streams.run_dirs(root / DAGS_DIRNAME):
        for path in streams.stream_files(directory):
            streams.rewrite(path, edit)

    for _u, _r, directory in streams.run_dirs(root / CHECKPOINTS_DIRNAME):
        cp = directory / CHECKPOINT_FILENAME
        if not cp.is_file():
            continue
        try:
            data = json.loads(cp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report.notes.append(f"{cp} is not readable JSON; left as it is")
            continue
        new = _rename_deep(data)
        if new != data:
            _write(cp, json.dumps(new, indent=2) + "\n")
            report.checkpoints += 1

    # --- read back, then let references.md go -------------------------------
    after = _fingerprint(Dag.from_files(root, axioms_mod.load(root)))
    diffs = _differences(before, after, loose)
    if diffs:
        raise MigrationError(
            f"{root.name}: the DAG read back after the rewrite differs from "
            f"the one before it ({'; '.join(diffs)}). references.md is left in "
            f"place; restore the conjecture with git and report this")
    if legacy is not None:
        (root / LEGACY_REFERENCES_FILENAME).unlink()
    return report
