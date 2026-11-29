"""proofs migrate: an older workspace converted to the current format.

The one conversion is format 2 to 3 (references.md to axioms.toml),
migrate_axioms.py, run on every conjecture that needs it; this module is
the command around it. Format 1 (one file per user and kind) is no longer
converted: a workspace still holding its files is refused, and an earlier
proofs (as of commit 3a912fd, the last to convert it) converts it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from .. import axioms as axioms_mod
from ..workspace import layout as workspace
from . import migrate_axioms, streams


# ----------------------------------------------------------------------------
# The workspace
# ----------------------------------------------------------------------------
def migrate_workspace(root: Path) -> List["migrate_axioms.AxiomsReport"]:
    """Migrate every conjecture of the workspace at root still holding
    format 2's references to axioms (format 3, migrate_axioms.py). Then
    mark the workspace format 3 and rewrite its .gitignore block. A
    conjecture still in format 1 stops it before anything is written.

    A run live on this machine (its run lock held) stops the migration
    before anything is written: its process would go on appending records
    of the old shape."""
    from .prune import live_runs
    conjectures = sorted(d for d in (root / workspace.CONJECTURES_ROOT).iterdir()
                         if d.is_dir())
    live = [f"{c.name} ({u}/{r})" for c in conjectures for u, r in sorted(live_runs(c))]
    if live:
        raise migrate_axioms.MigrationError(
            f"a run is live on {', '.join(live)}; stop it, migrate, then "
            f"resume it")
    format1 = [c.name for c in conjectures if workspace.has_format1_files(c)]
    if format1:
        raise migrate_axioms.MigrationError(
            f"conjecture(s) {', '.join(format1)} still hold format-1 files (one file per user, "
            f"e.g. dags/<user>_dag.json), which this version no longer converts; "
            f"convert the workspace with proofs as of commit 3a912fd first, then run this "
            f"version's proofs migrate")
    axiom_reports = []
    for conjecture in conjectures:
        if migrate_axioms.needs_migration(conjecture):
            axiom_reports.append(migrate_axioms.migrate_conjecture(conjecture))
    marker = root / workspace.MARKER_FILENAME
    marker.write_text(f"format = {workspace.WORKSPACE_FORMAT}\n", encoding="utf-8")
    gitignore = root / ".gitignore"
    text = gitignore.read_text(encoding="utf-8") if gitignore.is_file() else ""
    new = workspace.update_gitignore(text)
    if new != text:
        gitignore.write_text(new, encoding="utf-8")
    return axiom_reports


def migrate_entry(*, dir: Optional[str], parser: Any) -> int:
    """proofs migrate [DIR]: DIR (default: the workspace the current
    directory is in, or the current directory) is the workspace root, the
    directory holding conjectures/."""
    if dir is not None:
        root = Path(dir).resolve()
    else:
        root = workspace.find_root() or Path.cwd().resolve()
    if not (root / workspace.CONJECTURES_ROOT).is_dir():
        parser.error(f"{root} has no {workspace.CONJECTURES_ROOT}/; name the workspace root")
    if workspace.marker_format(root) >= workspace.WORKSPACE_FORMAT and not any(
        workspace.has_format1_files(d) or migrate_axioms.needs_migration(d)
        for d in (root / workspace.CONJECTURES_ROOT).iterdir() if d.is_dir()
    ):
        print(f"{root} is already format {workspace.WORKSPACE_FORMAT}; nothing to migrate.")
        return 0
    try:
        axiom_reports = migrate_workspace(root)
    except (OSError, ValueError, streams.StreamError,
            migrate_axioms.MigrationError, axioms_mod.AxiomsError) as e:
        print(f"proofs migrate: stopped: {e}. Nothing is lost: run it again "
              f"once that is fixed; it picks up where it stopped.")
        return 1
    for r in axiom_reports:
        parts = [f"{r.axioms} cited reference(s) became axioms"]
        if r.moved:
            parts.append(f"{r.moved} uncited moved to {workspace.REFERENCES_DIRNAME}/"
                         f"{migrate_axioms.MIGRATED_FILENAME}")
        parts.append(f"{r.records} lemma record(s) and {r.checkpoints} "
                     f"checkpoint(s) rewritten to cite axioms")
        if r.superseded:
            parts.append(f"{r.superseded} reproof(s) re-pointed at the new "
                         f"version hashes")
        print(f"{r.conjecture.name}: {'; '.join(parts)}.")
        for note in r.notes:
            print(f"  {note}")
    print(f"{root} is now format {workspace.WORKSPACE_FORMAT}. Review the changes "
          f"(git status) and commit them.")
    return 0
