"""The `proofs` command: one entry point for every proofs tool.

    proofs config KEY [VALUE]         get or set the user's config, git-style
    proofs init [DIR]                 make DIR (default: .) a proofs workspace
    proofs new NAME                   lay out a blank conjecture, conjectures/NAME/
    proofs run DIR                    run the proof loop on DIR
    proofs verify DIR --lemma ID      verify one lemma [--full [--repair]]
    proofs verify DIR --uncertified   verify lemmas missing a certificate
    proofs repair DIR --lemma ID      repair one lemma [--all [--dangling]]
    proofs prune DIR                  remove refuted lemmas [--with-dependents]
    proofs migrate [DIR]              convert an older workspace to the current format
    proofs status DIR --lemma ID      a lemma's closure: hashes, certificates
    proofs export DIR [--lemma ID | --user USER_ID] -o OUT_DIR [-n NAME] --format latex|html|png [--theme THEME] [--suspended]
                                    write the DAG as LaTeX, an interactive graph or an image
    proofs limits [--settings FILE]   show the code limits in effect, and their sources
    proofs settings --template        print a settings file holding every key, for --settings
    proofs tools lock DIR             write DIR's tools.lock from its flake (maintainer)
    proofs tools check DIR            check DIR's declared tools and the sandbox
    proofs axioms lock DIR            pin DIR's new axioms in axioms.lock (maintainer)
    proofs axioms update DIR          also pin edited or removed axioms [--yes]
    proofs library update DIR         index DIR's references/ for search_library
    proofs library build DIR          the same, from an empty index
    proofs library remove DIR NAME    drop a source whose file is gone
    proofs library search DIR QUERY   what search_library returns for QUERY
    proofs library status DIR         the index's size, and what has changed

A workspace is the directory proofs init marks with a .proofs file, found
by walking up from the current directory (workspace.find_root); main()
finds it once and hands it to every command that needs it, as
args.workspace_root. conjectures/NAME below is relative to that root.

DIR is a conjecture directory: a directory holding a conjecture.md, given
as a bare NAME (looked up in the workspace's conjectures/) or as a path,
relative to the current directory or absolute. A lemma ID (--lemma) is
<user_id>/<run_id>/<hex>, as the logs and proofs status show it. A path works
outside a workspace; a bare NAME, and proofs new, need one.

This module validates the arguments and hands each command to its entry
point, where the command's own docstring says what it does:

  * run forwards to startup.main() with DIR as --conjecture, and passes
    anything after DIR (--model, --mode, --max-iterations, --parallel, ...)
    through unchanged.
  * verify (loops/verify.py) runs the three verifier checks on a lemma
    that is already in the DAG: a rejection writes a refutation file
    (refutations.py), an acceptance a certificate (certificates.py), and
    the lemma's stale refutations give their justifications to the
    verifiers either way. --full --repair (loops/audit.py) also repairs
    rejections and follows the target's updated citations.
  * repair (loops/repair.py) is addressed to one refutation file by its
    path. It re-verifies the lemma with the refutation's justification as
    input, deleting the file when the proof is accepted; a rejected proof
    is re-proven through the prover, verifier and reviser and committed as
    a reproof under the lemma's id, and the lemmas that depend on it are
    re-verified up the chain, each re-proved if its re-verification
    rejects it.
  * prune (core/prune.py) removes every lemma whose refutation still
    counts, with its certificates and refutation files (and, with
    --with-dependents, everything that cites it), and clears scratch.
  * status (core/status.py) reports, for each lemma in the named lemma's
    dependency closure, its hash and every valid certificate with how many
    times it was issued. It writes nothing.
  * export (export/command.py, export/latex.py) writes the DAG as a LaTeX
    document in dependency order — the complete DAG, one user's lemmas
    (--user), or a lemma and everything it cites — into the directory
    -o/--out names, created if it is not there yet, as -n/--name or a
    name after what is exported. -o/--out is required: the document is the
    user's artifact, not the project's data. Suspended lemmas are left out
    unless --suspended asks for them, marked in red. The axioms the
    exported lemmas cite go in every export: an Axioms section in LaTeX,
    grey nodes in their own row in the graph.
  * init (workspace.init) creates DIR/conjectures/, writes the .proofs
    marker and writes or updates the proofs block of DIR/.gitignore. It
    is safe to re-run, and refuses a DIR inside another workspace.
  * new creates conjectures/NAME/ under the workspace root with an empty
    references/ directory, an empty conjecture.md, and an
    axioms.toml holding only a comment on its format. It refuses a NAME
    that is already there.

None of the commands run git: users share a conjecture's files by
committing, pushing and pulling them by hand. Every run writes streams of
its own (core/streams.py), so two users' work never lands in the same
file. The exceptions are verify and repair, whose acceptance deletes the
lemma's refutations whoever wrote them, and prune, which rewrites the
streams holding what it removes.

Every command except `config`, `init` and `new` acts as the user the config's
user.id names (see config.py): the id is read from the config, and a
run without one fails and names the command that sets it — proofs does not
ask, as git does not. The config lives in ~/.config/proofs/config, outside
the repository, and is never committed; its keys (user.id, user.name,
user.email) are set and read through the config subcommand, git-style:
`proofs config --global user.id ID` sets, `proofs config user.id` prints,
an empty value unsets, and `--list` lists. The resolved id is left on args
as args.user_id.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import flags
from .. import llm
from ..core import migrate, prune, startup, status, streams
from ..export import command as export_command
from ..loops import audit, repair, verify
from ..loops.reasoning import _context_length_message, terminal_message
from ..axioms import AxiomsError
from ..axioms import command as axioms_cmd
from ..library import command as library_cmd
from ..tools.run_code import codetools, sandbox
from ..tools.run_code import setup as code_setup
from ..tools.run_code import limits as limits_mod
from ..ui import live
from ..workspace import config
from ..workspace import layout as workspace
from ..workspace import settings as settings_mod

# Argument errors exit 2, argparse's convention; a command's own exit
# code is what its entry returns (0 accepted, 1 rejected, and so on).



def _add_backend_flags(sp: argparse.ArgumentParser, help_for: str) -> None:
    """The model and transport flags verify and repair take, the run's
    (cli/flags.py), --verbose and --ui. help_for names the work in the
    --verbose help ("the verification", "the re-verification")."""
    flags.add_backend_flags(sp)
    sp.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"log {help_for} to stdout (default: on; --no-verbose silences it)",
    )
    sp.add_argument(
        "--ui", choices=("auto", "live", "plain"), default="auto",
        help=(
            "How the walk reports: live keeps a status board of every "
            "agent, under the last few log lines, on the terminal's "
            "alternate screen; plain prints every log line. auto (default): live on "
            "a terminal, plain otherwise."
        ),
    )


# The settings keys proofs verify takes a flag for: its verifiers' tool
# use and model calls. Repair and verify --full --repair add prover rounds.
_VERIFY_SETTINGS = tuple(k for k in settings_mod.KEYS
                         if k.startswith(("tools.", "llm.")))
_REPROOF_SETTINGS = ("run.max_proof_attempts", "run.max_model_errors",
                     "run.max_new_lemmas", "run.split_after_overflows")
_REPROOF_OPTIONS = ("lemmas_all", "my_lemmas", "strategy", "tool_mode", "window_size")


def _add_reproof_flags(parser: argparse.ArgumentParser, *, optional: bool = False) -> None:
    group = (parser.add_argument_group("Re-proving lemmas (requires --full --repair)")
             if optional else parser)
    flags.add_lemma_window_flags(group)
    flags.add_tool_flags(group)
    flags.add_settings_flags(group, _REPROOF_SETTINGS)
    if optional:
        # Distinguish explicit flags from the repair defaults for validation.
        parser.set_defaults(**dict.fromkeys(_REPROOF_OPTIONS))


def _reproof_options(args: argparse.Namespace) -> dict:
    """Pass explicit overrides; both entry points use the repair defaults."""
    return {name: getattr(args, name) for name in _REPROOF_OPTIONS
            if getattr(args, name) is not None}


_DIR_HELP = (
    "The conjecture directory: a NAME under the workspace root's "
    "conjectures/, or a path to it."
)


def _command_ui(args: argparse.Namespace):
    """verify's and repair's UI (--ui), chosen before setup_code so the
    code harness reports through it too, as proofs run's does."""
    ui, note = live.choose(args.ui, args.verbose)
    if note:
        ui.log(f"note: {note}", err=True)
    return ui


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{n} is not a positive count")
    return n


def _add_comments_flag(parser: argparse.ArgumentParser, scope: str) -> None:
    """--comments TEXT for proofs verify and proofs repair: notes the
    checking agents read beside the proof (prompts.check_comments_block)."""
    parser.add_argument(
        "--comments", default="", metavar="TEXT",
        help=(
            "Comments for the agents, e.g. \"Check line 4 of the proof "
            f"closely\". They go to {scope}. They point the agents at "
            "what to check; they are not evidence, and the certificate or "
            "refutation does not record them."
        ),
    )


def _add_parallel_flags(sp: argparse.ArgumentParser, walk: str) -> None:
    """--parallel N and --parallel-verifiers V, as proofs run has them: how
    many lemmas of a walk (loops/schedule.py) verify and repair work on at
    once, and how many of a lemma's verifiers run at once. --parallel is
    args.parallel_lemmas, not args.parallel, which setup_code reads as proofs
    run's loop count. walk says which walks --parallel applies to."""
    sp.add_argument(
        "--parallel", type=_positive, default=1, metavar="N",
        dest="parallel_lemmas",
        help=(
            f"Work on up to N lemmas at once ({walk}). A lemma starts only "
            f"once every lemma it cites in the walk is settled. Two workers "
            f"never work on the same lemma at once. Up to "
            f"N x V verifier calls may be in flight with "
            f"--parallel-verifiers V. Default: 1, one after another, cited "
            f"lemmas first."
        ),
    )
    sp.add_argument(
        "--parallel-verifiers", type=_positive, default=1, metavar="V",
        dest="parallel_verifiers",
        help=(
            "Run up to V of a lemma's verifier checks at once (there are 3, "
            "or 4 for a proof that rests on a computation). The first "
            "rejection ends the check without waiting for the rest; an "
            "acceptance needs them all. Default: 1, one after another."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="proofs",
        description=(
            "Distributed proof construction, coordinated through git. "
            "DIR is a conjecture directory: a NAME under the workspace "
            "root's conjectures/, or a path to it. A lemma ID (--lemma) is "
            "<user_id>/<run_id>/<hex>. Run proofs init to make a workspace."
        ),
    )
    sub = parser.add_subparsers(dest="command", metavar="command")
    sub.required = True

    p = sub.add_parser(
        "config",
        help="Get or set a key of the user's config, git-style.",
        description=(
            "Get or set a key of the user's config, git-style, as git "
            "config's are. proofs config KEY VALUE sets, proofs config KEY "
            "prints, and an empty value unsets. The keys are user.id, "
            "user.name and user.email; the config lives in "
            "~/.config/proofs/config, outside the repository, and is never "
            "committed."
        ),
    )
    p.add_argument(
        "--global",
        dest="scope",
        action="store_true",
        default=False,
        help=(
            "The global config (~/.config/proofs/config, never committed) — "
            "the only config proofs has, accepted as git accepts it."
        ),
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List every set key, as key=value."
    )
    p.add_argument(
        "key", nargs="?", default=None, metavar="key",
        help="user.id, user.name or user.email.",
    )
    p.add_argument(
        "value", nargs="?", default=None, metavar="value",
        help="The value to set; an empty value unsets the key.",
    )
    p.set_defaults(func=_cmd_config, parser=p)

    p = sub.add_parser(
        "init",
        help="Make DIR (default: the current directory) a proofs workspace.",
        description=(
            "Make DIR a proofs workspace: create DIR/conjectures/, write "
            "the .proofs marker, and "
            "write or update the proofs block of "
            "DIR/.gitignore (lines outside the block are left alone). Safe "
            "to re-run: existing files other than the block are kept. A DIR "
            "inside another workspace is refused."
        ),
    )
    p.add_argument(
        "dir", nargs="?", default=".", metavar="DIR",
        help="The workspace directory, created if it is not there yet "
             "(default: the current directory).",
    )
    p.set_defaults(func=_cmd_init, parser=p)

    p = sub.add_parser(
        "new",
        help="Lay out a blank conjecture, conjectures/NAME/ under the "
             "workspace root.",
        description=(
            "Create conjectures/NAME/, relative to the workspace root, with "
            "an empty references/ directory, an empty conjecture.md, "
            "and an axioms.toml holding only a comment on its "
            "format. An existing NAME is refused. Write the statement into "
            "conjecture.md before proofs run."
        ),
    )
    p.add_argument(
        "name", metavar="NAME",
        help="The conjecture's directory name, e.g. standard_d.",
    )
    p.set_defaults(func=_cmd_new, parser=p)

    p = sub.add_parser(
        "run",
        help="Run the proof loop on DIR.",
        description=(
            "Run the multi-agent proof loop on a conjecture. Anything after "
            "DIR is passed to the loop unchanged (--model, --mode, "
            "--max-iterations, --parallel, ...). Use --comments FILE for "
            "planner suggestions reread at every review. Press m to open "
            "the menu once or h to toggle manual mode. See proofs run DIR --help."
        ),
    )
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    p.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    p.set_defaults(func=_cmd_run, parser=p)

    p = sub.add_parser(
        "limits",
        help="Show the code limits a run would use.",
        description=(
            "Show each code limit (code.timeout, code.memory, code.loops, "
            "...) a run given the same --settings would use, and where it "
            "comes from: the settings file or the built-in default. "
            "--code-* flags override both for one run."
        ),
    )
    flags.add_settings_file_flag(p)
    p.set_defaults(func=_cmd_limits, parser=p)

    p = sub.add_parser(
        "settings",
        help="Print a settings file to start from, for --settings.",
        description=(
            "--template: print a settings file holding every key, as JSON "
            "on stdout: the code limits and run settings at their built-in "
            "defaults, and two model entries and every route as blank "
            "fields to fill in (a blank value is unset, so the file works "
            "as it stands). Save it, edit it, delete the keys you leave at "
            "their defaults if you like, and pass it with --settings FILE: "
            "proofs settings --template > exp.json."
        ),
    )
    p.add_argument(
        "--template", action="store_true", required=True,
        help="Print the template settings file.",
    )
    p.set_defaults(func=_cmd_settings, parser=p)

    p = sub.add_parser(
        "tools",
        help="Write or check DIR's tools.lock.",
        description=(
            "lock: write DIR's tools.lock from the proofsTools output of "
            "its flake.nix, by nix eval (the conjecture maintainer runs "
            "this, and commits both). check: report whether every tool "
            "tools.lock declares is on PATH at its version, and whether "
            "the sandbox can start here."
        ),
    )
    p.add_argument("action", choices=("lock", "check"))
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    p.set_defaults(func=_cmd_tools, parser=p)

    p = sub.add_parser(
        "axioms",
        help="Pin DIR's axioms.toml in axioms.lock.",
        description=(
            "lock: pin new axioms (and retired ids restored with the "
            "statement they had) in axioms.lock; it refuses edited or "
            "removed axioms. update: also pin edited and removed axioms, "
            "after listing the lemmas that cite each one. Both refuse a "
            "retired id with a new statement, and a list over the size "
            "budget. The conjecture's maintainer runs this, and commits "
            "axioms.toml and axioms.lock together."
        ),
    )
    p.add_argument("action", choices=("lock", "update"))
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    p.add_argument("--yes", action="store_true",
                   help="update: accept edited and removed axioms without asking.")
    p.set_defaults(func=_cmd_axioms, parser=p)

    p = sub.add_parser(
        "library",
        help="Index DIR's references/ for search_library, or search the index.",
        description=(
            "update: index what is new or changed in DIR's references/ "
            "(LaTeX, markdown, plain text) into DIR/library/, cut into "
            "passages, each with a line of context and search keywords from "
            "the librarian model (the \"librarian\" route, or the backend "
            "flags after DIR); --no-context indexes without a model. build: "
            "the same from an empty index. A source whose file is deleted stays "
            "in the library; remove NAME... takes it out. search QUERY: what "
            "search_library returns for QUERY. status: the index's size and "
            "what has changed since it was built. update, build and remove "
            "rewrite DIR/library/CONTENTS.md, the table of contents. The index "
            "is this machine's, and gitignored."
        ),
    )
    p.add_argument("action", choices=("update", "build", "remove", "search", "status"))
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    p.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    p.set_defaults(func=_cmd_library, parser=p)

    p = sub.add_parser(
        "verify",
        help="Verify one lemma of DIR (--lemma ID), or every uncertified one "
             "(--uncertified).",
        description=(
            "Verify the lemma --lemma names. With --full, also verify "
            "everything it cites, cited lemmas first. With --uncertified "
            "instead, verify every suspended lemma that lacks only a "
            "certificate, from the roots up."
        ),
    )
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--lemma",
        metavar="ID",
        help="The id of the lemma to verify.",
    )
    which.add_argument(
        "--uncertified",
        action="store_true",
        help=(
            "Verify every suspended lemma whose only fault is a missing "
            "certificate, cited lemmas first, skipping any that cites a "
            "lemma that stays suspended. A rejection writes a refutation "
            "for proofs repair and the run goes on."
        ),
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="With --lemma: also verify everything the lemma cites, cited "
             "lemmas first.",
    )
    p.add_argument(
        "--repair", action="store_true",
        help="With --lemma ID --full: reconsider rejected proofs, then try to "
             "re-prove them and re-work affected dependents. Writes new proofs; "
             "checks any new dependencies before declaring success.",
    )
    _add_backend_flags(p, help_for="the verification")
    _add_parallel_flags(p, "with --full or --uncertified")
    _add_comments_flag(
        p, "the agents checking or repairing the --lemma lemma only (not the lemmas --full adds), "
           "or of every lemma with --uncertified")
    p.add_argument(
        "--run-code",
        action="store_true",
        help=(
            "Re-execute the scripts each lemma's proof rests on, in the "
            "sandbox, after showing them and asking you to confirm: a "
            "result that differs from the recorded one writes a refutation. "
            "Needs --tools. Read other people's code before you run it."
        ),
    )
    flags.add_settings_file_flag(p)
    flags.add_settings_flags(p, _VERIFY_SETTINGS)
    code_setup.add_code_flags(p)
    _add_reproof_flags(p, optional=True)
    p.set_defaults(func=_cmd_verify, parser=p)

    p = sub.add_parser(
        "repair",
        help="Repair one lemma of DIR (--lemma ID), or every refuted one (--all).",
        description=(
            "Repair the lemma --lemma names: re-verify it with its "
            "refutations on the table, and re-prove it if rejected. A lemma "
            "whose proof cites a lemma or axiom that is not there (a prune "
            "removed it, say) is re-proved straight away. With --all, "
            "repair every lemma a refutation counts against, cited lemmas "
            "first, each at most once; --dangling adds every lemma citing "
            "what is not there. A proof of the lemma's own statement is a "
            "new version under its id; a proof of a revised statement is a "
            "new lemma under a new id, the original left as it was. Either "
            "way, the lemmas above that cite a lemma proved only under a "
            "revised statement are then re-worked against the new lemma, "
            "each once everything it cites is settled: the reviser decides "
            "whether its proof needs the old lemma, whether the new one will "
            "do, or whether the proof or its statement must change."
        ),
    )
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--lemma",
        metavar="ID",
        help="The id of the lemma to repair: refuted, dangling, or one to "
             "re-verify whatever it cites.",
    )
    which.add_argument(
        "--all",
        action="store_true",
        help=(
            "Repair every refuted lemma of DIR, cited lemmas first. A lemma "
            "is tried once per run: one rejected again keeps its refutation "
            "for the next run. One citing a lemma that stays suspended is "
            "skipped."
        ),
    )
    p.add_argument(
        "--dangling",
        action="store_true",
        help=(
            "With --all: also re-prove every lemma whose proof cites a lemma "
            "or axiom that is not there. Pull first: a result that is only "
            "not pulled yet reads as missing, and the re-proof replaces the "
            "proof."
        ),
    )
    _add_backend_flags(p, help_for="the re-verification")
    _add_parallel_flags(p, "the refuted lemmas with --all, and the "
                           "lemmas above them that need re-checking")
    _add_comments_flag(
        p, "the agents repairing the --lemma lemma: the verifiers that "
           "re-verify it, and the prover, reviser and verifiers of a "
           "re-proof; not the lemmas above it the repair re-checks. With "
           "--all, to those of every lemma")
    _add_reproof_flags(p)
    flags.add_settings_file_flag(p)
    flags.add_settings_flags(p, _VERIFY_SETTINGS)
    code_setup.add_code_flags(p)
    p.set_defaults(func=_cmd_repair, parser=p)

    p = sub.add_parser(
        "prune",
        help="Remove refuted lemmas from DIR, and clear its scratch.",
        description=(
            "Remove every lemma whose refutation still counts, with its "
            "certificates and refutation files; the lemmas citing one stay, "
            "suspended, unless --with-dependents is given. Streams a run on "
            "this machine is writing to are left for the next prune. Also "
            "clears the scratch no run needs."
        ),
    )
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    p.add_argument(
        "--with-dependents", action="store_true",
        help="Also remove every lemma that cites a removed lemma, transitively.",
    )
    p.set_defaults(func=_cmd_prune, parser=p)

    p = sub.add_parser(
        "migrate",
        help="Convert a format-2 workspace (references.md) to format 3 (axioms).",
        description=(
            "Rewrite every format-2 conjecture's references.md as axioms.toml "
            "(the cited references become axioms; the rest move to "
            "references/migrated_references.md), rename every lemma record's "
            "cited_references to cited_axioms, and mark the workspace format 3. "
            "Every lemma hash, certificate and refutation is unchanged. A "
            "format-1 workspace needs proofs as of commit 3a912fd first. Commit first, then "
            "review and commit the result."
        ),
    )
    p.add_argument(
        "dir", metavar="DIR", nargs="?", default=None,
        help="The workspace root (default: the workspace you are in).",
    )
    p.set_defaults(func=_cmd_migrate, parser=p)

    p = sub.add_parser(
        "status",
        help="A lemma's closure: hashes, certificates, suspension.",
        description=(
            "For each lemma in the citation closure of the lemma --lemma "
            "names, its hash, "
            "every valid certificate with how many times it was issued, and "
            "whether it is suspended."
        ),
    )
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    p.add_argument(
        "--lemma", metavar="ID", required=True,
        help="The id of the lemma whose closure to list.",
    )
    p.set_defaults(func=_cmd_status, parser=p)

    p = sub.add_parser(
        "export",
        help="Write the DAG as a LaTeX document, an interactive graph or an image.",
        description=(
            "Write the DAG — the complete DAG; with --user, the lemmas "
            "that user's runs proved; with --lemma, that lemma and "
            "everything it cites — as a LaTeX document in dependency order "
            "(--format latex), an interactive citation graph "
            "in one self-contained HTML file (--format html), or a static "
            "image of that graph (--format png, needs matplotlib). The file "
            "is written into the -o/--out directory (created if it is not "
            "there yet), named by -n/--name or, without it, after what is "
            "exported. Suspended lemmas are left out unless --suspended "
            "asks for them."
        ),
    )
    p.add_argument("dir", metavar="DIR", help=_DIR_HELP)
    which = p.add_mutually_exclusive_group()
    which.add_argument(
        "--lemma", metavar="ID", default=None,
        help="Write only this lemma and everything it cites.",
    )
    which.add_argument(
        "--user", default=None, metavar="USER_ID",
        help="Write only the lemmas this user's runs proved.",
    )
    p.add_argument(
        "-o", "--out", dest="out", required=True, metavar="OUT_DIR",
        help="The directory the file is written to, created if it is "
             "not there yet. The export never lands in the project on "
             "its own.",
    )
    p.add_argument(
        "-n", "--name", dest="name", default=None, metavar="NAME",
        help="The file's name in OUT_DIR. The format's extension is added "
             "unless NAME already ends in it. Default: proof, "
             "<user_id>_proof, or the lemma id with its slashes as --, "
             "plus _proof.",
    )
    p.add_argument(
        "--format", dest="fmt", choices=export_command.FORMATS, required=True,
        help="latex: the document, in dependency order; html: the "
             "interactive citation graph; png: a static image of the graph.",
    )
    p.add_argument(
        "--theme", choices=export_command.THEMES["png"], default=None,
        help="The colours. For --format png, the image's (default light): "
             "light, dark, or the documentation site's palette — proofs "
             "(its dark variant) or proofs-light. For --format html, the "
             "theme the page opens in until the viewer picks another with "
             "its Light / Dark / Theme switch (default proofs: the docs' "
             "palette, following the viewer's OS setting); proofs-light is "
             "for images only.",
    )
    p.add_argument(
        "--suspended", action="store_true",
        help="Include suspended lemmas, ringed in red in the graph and "
             "marked, with the reasons, in the document. Default: they are "
             "left out.",
    )
    p.set_defaults(func=_cmd_export, parser=p)
    return parser


# ----------------------------------------------------------------------------
# Argument validation: the shapes DIR and PATH must have before a command
# can do anything with them.
# ----------------------------------------------------------------------------
def _require_conjecture_dir(
    dir_arg: str, root: Optional[Path],
    parser: argparse.ArgumentParser,
) -> Path:
    """DIR must be a conjecture directory; resolve it for its root path.

    Accepted in whatever form is convenient (algebra_example,
    conjectures/algebra_example, /abs/path), as workspace.resolve() does;
    a bare name is looked up under the workspace root, and is an error
    without one.
    """
    try:
        return workspace.resolve(dir_arg, root).root
    except workspace.ConjectureNotFound as e:
        parser.error(str(e))


# ----------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------
def _cmd_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """The config subcommand: get and set user identity keys, git-style.

    Get and set are silent successes, as git config's are; a get of a key
    that is not set prints nothing and exits 1, as git's does. A config file
    that is not a JSON object is a one-line error, the way every other
    command reports it, not a traceback.
    """
    try:
        _config_command(args, parser)
    except config.UserConfigError as e:
        print(f"proofs: {e}", file=sys.stderr)
        sys.exit(1)


def _config_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    if args.list and args.key is not None:
        parser.error("--list takes no key")
    if args.list:
        for key, value in config.items().items():
            print(f"{key}={value}")
        return
    if args.key is None:
        parser.error(
            "no key given; usage: proofs config [--global] KEY [VALUE], "
            "where KEY is user.id, user.name or user.email"
        )
    try:
        if args.value is None:  # a bare key is a get
            value = config.get(args.key)
            if value is None:
                sys.exit(1)  # git: a missing key prints nothing, exits 1
            print(value)
            return
        config.set(args.key, args.value)  # an empty value unsets
    except ValueError as e:
        parser.error(str(e))


def _workspace_root(warn: bool = True) -> Optional[Path]:
    """The workspace root for this invocation: workspace.find_root() from
    the current directory, or None outside a workspace.

    During the transition to marked workspaces, a directory with no marker
    above it but a ./conjectures/ of its own is taken as the root, with a
    warning (when warn) that proofs init should be run there. main() calls
    this once, so the warning is printed once.
    """
    root = workspace.find_root()
    if root is not None:
        return root
    cwd = Path.cwd()
    if (cwd / workspace.CONJECTURES_ROOT).is_dir():
        if warn:
            print(
                f"proofs: warning: no {workspace.MARKER_FILENAME} marker "
                f"found; using ./{workspace.CONJECTURES_ROOT}/ in the current "
                f"directory. Run proofs init here to make it a workspace.",
                file=sys.stderr,
            )
        return cwd.resolve()
    return None


def _cmd_init(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        root, in_git = workspace.init(Path(args.dir))
    except workspace.NestedWorkspace as e:
        parser.error(str(e))
    except OSError as e:
        print(f"proofs: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Initialized proofs workspace in {root}")
    if not in_git:
        print(
            "Hint: Not inside a git repository. To share this workspace, "
            "run `git init`"
        )


def _cmd_new(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        root = workspace.create(args.name, args.workspace_root)
    except (ValueError, workspace.ConjectureExists,
            workspace.NotInWorkspace) as e:
        parser.error(str(e))
    print(
        f"Created {root}/: conjecture.md, axioms.toml, "
        f"references/.\n"
        f"Write the statement into {root / workspace.CONJECTURE_FILENAME}, "
        f"then: proofs run {root}"
    )


def _require_workspace_for_name(
    dir_arg: str, root: Optional[Path], parser: argparse.ArgumentParser
) -> None:
    """A bare NAME needs a workspace to look in. Checked before run
    hands off, so the error comes before their backend probe."""
    if root is None and workspace.is_bare_name(dir_arg):
        parser.error(str(workspace.NotInWorkspace()))


def _cmd_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    _require_workspace_for_name(args.dir, args.workspace_root, parser)
    startup.main(
        argv=["--conjecture", args.dir, *args.rest], prog="proofs run",
        root=args.workspace_root,
    )


def _cmd_verify(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.repair and (not args.full or args.uncertified):
        parser.error("--repair requires --lemma ID --full")
    if not args.repair:
        settings = tuple(settings_mod.flag_dest(k) for k in _REPROOF_SETTINGS)
        for name in _REPROOF_OPTIONS + settings:
            if getattr(args, name) is not None:
                parser.error(f"--{name.replace('_', '-')} requires --full --repair")
    if args.full and args.uncertified:
        parser.error("--full goes with --lemma; --uncertified already walks "
                     "from the roots up")
    root = _require_conjecture_dir(args.dir, args.workspace_root, parser)
    if args.run_code and args.tools is None:
        parser.error("--run-code runs the lemma's scripts, so it needs --tools")
    if not (args.full or args.uncertified):
        # One lemma: nothing for --parallel to spread over, so setup_code
        # sizes the code slots for its verifiers alone.
        args.parallel_lemmas = 1
    ui = _command_ui(args)
    ui.command("proofs verify", flags.command_line("verify", args, root.name))
    # --tools: check the tools and re-launch inside the sandbox (tools/run_code/setup.py).
    code = code_setup.setup_code(args, parser, args.workspace_root,
                                 conjecture=str(root), ui=ui)
    common = dict(
        code=code,
        root=str(root),
        run_code=args.run_code,
        user_id=args.user_id,
        model_flags=flags.model_flags(args),
        verbose=args.verbose,
        parser=parser,
        parallel=args.parallel_lemmas,
        verifiers=args.parallel_verifiers,
        settings_flags=settings_mod.flag_values(args),
        settings_file=args.settings,
        ui=ui,
        comments=args.comments,
    )
    if args.repair:
        rc = audit.audit_entry(lemma_id=args.lemma.strip(), **_reproof_options(args), **common)
    elif args.uncertified:
        rc = verify.verify_uncertified_entry(**common)
    else:
        rc = verify.verify_entry(lemma_id=args.lemma.strip(), full=args.full,
                                 **common)
    sys.exit(rc)


def _cmd_repair(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.dangling and not args.all:
        parser.error("--dangling goes with --all; --lemma repairs a dangling "
                     "lemma by itself")
    root = _require_conjecture_dir(args.dir, args.workspace_root, parser)
    # --tools: the re-proving prover and reviser may run code, and the
    # whole repair runs inside the sandbox (tools/run_code/setup.py).
    ui = _command_ui(args)
    ui.command("proofs repair", flags.command_line("repair", args, root.name))
    code = code_setup.setup_code(args, parser, args.workspace_root,
                                 conjecture=str(root), ui=ui)
    common = dict(
        code=code,
        parallel=args.parallel_lemmas,
        verifiers=args.parallel_verifiers,
        settings_flags=settings_mod.flag_values(args),
        settings_file=args.settings,
        **_reproof_options(args),
        root=str(root),
        user_id=args.user_id,
        model_flags=flags.model_flags(args),
        verbose=args.verbose,
        parser=parser,
        ui=ui,
        comments=args.comments,
    )
    if args.all:
        # 0 nothing failed, 1 a lemma could not be re-proved or was
        # refused, 3 a verifier gave no verdict (the run stopped there),
        # 130 Ctrl-C.
        sys.exit(repair.repair_all_entry(dangling=args.dangling, **common))
    # 0 repaired (the lemma re-verified or re-proved, and every dependent
    # re-verified or re-proved), 1 a re-proof failed (its lemma and its
    # dependents stay suspended), 3 a verifier gave no verdict (the server
    # failed; nothing written for that lemma).
    sys.exit(repair.repair_entry(lemma_id=args.lemma.strip(), **common))


def _cmd_prune(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    # Forwarded resolved: prune_entry resolves its dir again, and an
    # absolute path needs no workspace root to do it.
    root = _require_conjecture_dir(
        args.dir, args.workspace_root, parser
    )
    rc = prune.prune_entry(
        dir=str(root),
        user_id=args.user_id,
        parser=parser,
        with_dependents=args.with_dependents,
    )
    sys.exit(rc)


def _cmd_migrate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    sys.exit(migrate.migrate_entry(dir=args.dir, parser=parser))


def _cmd_limits(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        lim = limits_mod.resolve(args.settings)
    except limits_mod.LimitsError as e:
        parser.error(str(e))
    print(lim.describe())
    for w in limits_mod.check(lim):
        print(f"warning: {w}")


def _cmd_settings(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    print(json.dumps(settings_mod.template(), indent=2))


def _cmd_axioms(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    root = _require_conjecture_dir(
        args.dir, args.workspace_root, parser
    )
    if args.yes and args.action != "update":
        parser.error("--yes is for update")
    sys.exit(axioms_cmd.run(args.action, root, yes=args.yes))


def _cmd_library(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    _require_workspace_for_name(args.dir, args.workspace_root, parser)
    sys.exit(library_cmd.run(args.action, args.dir, args.rest,
                             args.workspace_root, args.user_id))


def _cmd_tools(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    root = _require_conjecture_dir(
        args.dir, args.workspace_root, parser
    )
    if args.action == "lock":
        try:
            written = codetools.write_lock(root)
        except codetools.ToolError as e:
            parser.error(str(e))
        print(f"wrote {written}; commit it with the flake")
        sys.exit(0)
    ok = True
    try:
        lock = codetools.load_lock(root)
        names = codetools.requested("all", lock, root)
    except codetools.ToolError as e:
        parser.error(str(e))
    for name in names:
        try:
            f = codetools.find(name, lock, root)
            print(f"ok    {name} {f.version}  ({f.path})")
        except codetools.ToolError as e:
            ok = False
            print(f"FAIL  {name}: {e}")
    try:
        b = sandbox.check()
        print(f"ok    sandbox: {b.name} ({b.exe})"
              + ("" if b.outer else "; scripts only — proofs itself is not confined here"))
    except sandbox.SandboxError as e:
        ok = False
        print(f"FAIL  sandbox: {e}")
    scope = sandbox.systemd_scope()
    print(f"{'ok  ' if scope else 'note'}  memory backstop: "
          f"{'systemd-run user scope' if scope else 'none (watchdog only)'}")
    sys.exit(0 if ok else 1)


def _cmd_status(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    root = _require_conjecture_dir(args.dir, args.workspace_root, parser)
    rc = status.status_entry(
        lemma_id=args.lemma.strip(),
        root=str(root),
        user_id=args.user_id,
        parser=parser,
    )
    sys.exit(rc)


def _cmd_export(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    out = Path(args.out)
    if out.exists() and not out.is_dir():
        parser.error(
            f"{args.out} exists and is not a directory; -o/--out names the "
            f"directory the document is written to"
        )
    if args.theme is not None and args.fmt == "latex":
        parser.error("--theme is for --format html or png")
    if args.theme is not None and args.theme not in export_command.THEMES[args.fmt]:
        parser.error(
            f"--theme {args.theme} is for --format png; the page's Theme "
            f"(--theme proofs) follows the viewer's OS setting to light or "
            f"dark on its own")
    root = _require_conjecture_dir(args.dir, args.workspace_root, parser)
    rc = export_command.export_entry(
        lemma_id=args.lemma.strip() if args.lemma is not None else None,
        owner=args.user,
        out_dir=str(out),
        root=str(root),
        user_id=args.user_id,
        parser=parser,
        fmt=args.fmt,
        theme=args.theme,
        name=args.name,
        include_suspended=args.suspended,
    )
    sys.exit(rc)


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    # The run's user, resolved before any subcommand (see config.py):
    # the config's user.id, and a run without one fails
    # and names the command that sets it. The config subcommand acts on
    # the config itself, init and new only lay out files, and limits and
    # settings only print, so they run without a resolved user.
    if args.command not in ("config", "init", "new", "migrate", "limits",
                            "settings"):
        try:
            args.user_id = config.ensure_user_id()
        except config.UserConfigError as e:
            print(f"proofs: {e}", file=sys.stderr)
            sys.exit(1)

    # The workspace root, found once here and handed to the commands, so
    # the transition warning is printed once. config is per-user, init
    # makes the workspace, and limits and settings read only the --settings
    # file, so none looks for one.
    if args.command not in ("config", "init", "migrate", "limits", "settings"):
        args.workspace_root = _workspace_root()

    try:
        args.func(args, args.parser)
    except streams.StreamError as e:
        # A stream that cannot be read — a git conflict left in it, a line
        # that is not a record — stops every command, named by file and line.
        args.parser.error(str(e))
    except AxiomsError as e:
        # axioms.toml unreadable, or edited without proofs axioms lock or
        # update: no command reads a DAG over axioms nobody pinned.
        args.parser.error(str(e))
    except llm.TerminalError as e:
        # A refusal retrying cannot fix — a quota used up, a key rejected,
        # a model unknown, a request refused as it stands — with nothing to
        # fall back to (--with-fallback): no command can go on, and none
        # should retry.
        print(f"{args.parser.prog}: error: {terminal_message(e)}",
              file=sys.stderr)
        sys.exit(1)
    except llm.ContextLengthError as e:
        if e.model is not None:
            print(f"{args.parser.prog}: error:"
                  f"{_context_length_message(e, e.model)}", file=sys.stderr)
        else:
            print(f"{args.parser.prog}: error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
