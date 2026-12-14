"""proofs — distributed proof construction, coordinated through git.

One command, fourteen subcommands (see cli/main.py):

    proofs config KEY [VALUE] | init [DIR] | new NAME
    proofs run DIR | verify DIR --lemma ID [--full]
    proofs repair DIR --lemma ID | prune DIR | migrate [DIR]
    proofs status DIR --lemma ID | export DIR [--lemma ID] -o OUT_DIR
    proofs limits DIR | tools lock DIR | tools check DIR
    proofs axioms lock DIR | axioms update DIR [--yes]
    proofs library update|build DIR [--no-context] | remove DIR NAME...
    proofs library search DIR QUERY | status DIR
"""

__version__ = "0.3.0"
