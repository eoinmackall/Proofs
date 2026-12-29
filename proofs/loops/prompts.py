"""Prompt assembly: the lemma window, the agents' views of the DAG and the
axioms, and fitting a prompt into the context window.
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

from .. import tools as tools_mod
from ..core import refutations, resolution
from ..core.dag import new_lemma_id
from ..tools.run_code import computations, sandbox
from . import strategies
from .reasoning import (
    COMPACT_MIN_ROOM, _lookup_room, _model_for, _native_tools,
    _prompt_tokens, _recovery_excerpt, _reserve, _room, _summary_room,
)

# The reviser's actions, in the order reviser.md takes them.
REVISER_ACTIONS = ("keep", "revise_statement", "new_lemma")

# reviser.md marks what applies to some actions only: a block whose
# {{if a, b}} and {{end}} markers stand on lines of their own, or the same
# markers inline; {{actions}} is the offered actions, "a" or "b".
_IF_BLOCK = re.compile(r"^\{\{if ([^}]*)\}\}\n(.*?)^\{\{end\}\}\n", re.M | re.S)
_IF_INLINE = re.compile(r"\{\{if ([^}]*)\}\}(.*?)\{\{end\}\}", re.S)
_ACTION_ITEM = re.compile(
    r"^\d+\. (?=\"(?:" + "|".join(REVISER_ACTIONS) + r")\")", re.M)


def reviser_system(template: str, actions: Sequence[str]) -> str:
    """reviser.md as the reviser is shown it when it may take only
    `actions`: each {{if ...}} part kept when it names an offered action
    and dropped otherwise, {{actions}} filled in, and the numbered list of
    actions numbered again from 1. ValueError for a marker naming no
    action, or one left unmatched."""
    offered = set(actions)

    def choose(m: "re.Match[str]") -> str:
        names = {n.strip() for n in m.group(1).split(",") if n.strip()}
        unknown = names - set(REVISER_ACTIONS)
        if not names or unknown:
            raise ValueError(f"reviser prompt: {{{{if {m.group(1)}}}}} names "
                             f"no reviser action")
        return m.group(2) if names & offered else ""

    text = _IF_INLINE.sub(choose, _IF_BLOCK.sub(choose, template))
    if "{{if " in text or "{{end}}" in text:
        raise ValueError("reviser prompt: an {{if ...}} without its {{end}}")
    text = text.replace(
        "{{actions}}",
        " or ".join(f'"{a}"' for a in REVISER_ACTIONS if a in offered))
    numbers = iter(range(1, len(REVISER_ACTIONS) + 1))
    return _ACTION_ITEM.sub(lambda _m: f"{next(numbers)}. ", text)


def agent_tools(
    ctx,
    role: str,
    dag: Any,
    suspended: Optional[Collection[str]] = None,
    *, plans=None,
) -> Optional["tools_mod.ToolSet"]:
    """The tools an agent shown the lemma window is offered (tools/): today
    lookup_lemmas and search_lemmas, over the same lemmas the window chose
    from, when the window leaves some out; and run_code under the role's
    hint, when the run was given --tools and the role has one. None when no
    tool offers itself, so a small DAG's prompts carry no tools."""
    shown, hidden = lemma_window(ctx, dag, suspended)
    return tools_mod.offered(ctx, tools_mod.Call(
        role=role, lemmas=dag.lemmas, suspended=set(suspended or ()),
        dag=dag, window=set(shown), hidden=hidden, plans=plans,
    ))


def verifier_tools(ctx, agent: str = "") -> Optional["tools_mod.ToolSet"]:
    """What a verifier is offered: it is shown no lemma window, so only a
    tool that needs none — run_code, under the verifier's hint (a
    computation may justify a rejection, never an acceptance), when the run
    was given --tools; else nothing."""
    return tools_mod.offered(ctx, tools_mod.Call(role="verifier", agent=agent))


def rejected_block(ctx, rejected: List[Dict[str, str]]) -> str:
    """The reject list as the planning agents read it: the statements only."""
    statements = [e["statement"] for e in rejected]
    return (
        "Rejected lemmas (the most recent; each went through all "
        + ("its" if ctx.settings.max_proof_attempts < 0
           else str(ctx.settings.max_proof_attempts))
        + " prover rounds without a proof the verifiers "
        "accepted — do not propose these again unchanged):\n"
        + (json.dumps(statements, indent=2) if statements else "(none)")
    )


def replan_note(shown: List[Dict[str, Any]], notes: List[str]) -> str:
    """The operator's 'replan' at the manual menu, as the next planning call
    reads it: the statements that were turned down, and why."""
    statements = [str(c.get("statement") or "") for c in shown]
    return (
        "The operator turned down the last shortlist without trying it:\n"
        f"{json.dumps(statements, indent=2)}\n"
        "Operator's reason: " + (" ".join(notes) or "(none given)")
    )


def lemma_window(
    ctx,
    dag: Any,
    suspended: Optional[Collection[str]] = None,
) -> Tuple[List[str], int]:
    """Which proved lemmas the agent is shown in full, and how many it is
    not: the window its planner or prover chose (strategies.py,
    ctx.loop.window) — chosen here, for the agent alone, when none was —
    with each part cut to _fit_prompt's sizes while it rebuilds a prompt to
    fit (ctx.loop.window_override), and without a lemma suspended since.

    The agents reach the lemmas not shown through the tools (search_lemmas,
    lookup_lemmas), never through a list in the prompt: a list that grows
    with the DAG would outgrow any context window.
    """
    suspended = set(suspended or ())
    if ctx.loop.window is None:
        ctx.loop.window = strategies.choose(ctx, dag, suspended, "")
    shown = ctx.loop.window.shown(dag, suspended, ctx.loop.window_override)
    eligible = len(dag.lemmas) - sum(1 for lid in suspended if lid in dag.lemmas)
    return shown, max(eligible - len(shown), 0)


def _index_note(hidden: int) -> str:
    """What an agent is told about the lemma window, beside it in the view.
    It names no tool — a tool's own hint does that, and only while the
    tool is offered (tools/) — and says nothing of how the lemmas shown
    were chosen."""
    return (f"{hidden:,} other proved lemma(s) are not listed here; they are "
            "proved lemmas all the same and may be cited, as may every lemma "
            "a cited_lemmas list names.")


def _entry(dag: Any, lemma_id: str, with_axioms: bool = False) -> Dict[str, Any]:
    """A lemma as the window shows it: its id, its statement and the ids of
    the lemmas it cites; with_axioms, the axioms it cites too."""
    node = dag.lemmas[lemma_id]
    entry: Dict[str, Any] = {
        "id": lemma_id,
        "statement": str(node.get("statement", "")),
        "cited_lemmas": list(node.get("cited_lemmas", [])),
    }
    if with_axioms:
        entry["cited_axioms"] = list(node.get("cited_axioms", []))
    return entry


def _view(ctx, dag: Any, suspended: Optional[Collection[str]],
          with_axioms: bool) -> Dict[str, Any]:
    shown, hidden = lemma_window(ctx, dag, suspended)
    view: Dict[str, Any] = {
        "proved_lemmas": [_entry(dag, lid, with_axioms) for lid in shown]
    }
    if hidden:
        view["note"] = _index_note(hidden)
    return view


def planner_dag_view(
    ctx, dag: Any, suspended: Optional[Collection[str]] = None,
) -> Dict[str, Any]:
    """What the planning agents (and the reviser) see of the DAG: the
    statements and the citation structure, never the proofs. Each lemma
    is listed by its id with its statement, the ids it cites and the
    axioms it cites.

    The suspended lemmas are not in the view: a refuted or uncertified
    lemma is not a proved lemma, and the planner must not be told it is
    one (see suspension.py). Only the lemma window is listed; the rest of
    the proved lemmas are found with the tools."""
    return _view(ctx, dag, suspended, with_axioms=True)


def planning_view(ctx, dag, suspended, shown=None) -> str:
    """Keep the same fitted window as the tools. On refit (including a
    model fallback), remember only what the final prompt actually shows."""
    ids, hidden = lemma_window(ctx, dag, suspended)
    if shown is not None:
        shown.clear()
        shown.update(ids)
    visible = set(ids)
    view = {}
    window = ctx.loop.window
    for i, (label, part) in enumerate(zip(strategies.PLANNING_PARTS, window.parts)):
        entries = [_entry(dag, lid, True) for lid in part if lid in visible]
        if entries:
            view[label] = entries
        omitted = len(part) - len(entries) + (window.omitted[i] if window.omitted else 0)
        if omitted:
            view[label + '_omitted'] = omitted
        visible.difference_update(part)
    view['additional_lemmas'] = [_entry(dag, lid, True) for lid in ids if lid in visible]
    if hidden:
        view['note'] = _index_note(hidden)
    return json.dumps(view, indent=2)


def prover_context(
    ctx, dag: Any, suspended: Optional[Collection[str]] = None,
) -> Dict[str, Any]:
    """What the prover sees of what it may cite: the lemma window's
    statements, each by the id it is cited by, with the ids it cites —
    never a proof (the prover sees that a lemma holds, not how), since
    shipping every proof would grow without bound against the context
    window.

    The suspended lemmas are not in the view: the prover may not build on
    a lemma that is not to be built on, and a proof that cites one would
    inherit its suspension (see suspension.py). Only the lemma window is
    listed; the rest of the proved lemmas are found with the tools."""
    return _view(ctx, dag, suspended, with_axioms=False)


def verifier_context(
    dag: Any,
    cited_lemmas: List[str],
    cited_axioms: List[str],
    axioms: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Statements of exactly the results the prover claims to have used,
    keyed by id: lemmas and axioms in one set, statements only.

    Deliberately not the whole DAG or every axiom: the
    verifier agents are asked to reject the use of results not in the
    provided set, which only bites if the set is the prover's declared
    citations — a proof leaning on a result it never declared then reads as
    an unjustified leap, which is what it is."""
    statements: Dict[str, Dict[str, str]] = {}
    for lid in cited_lemmas:
        if lid in dag.lemmas:
            statements[lid] = {"statement": str(dag.lemmas[lid].get("statement", ""))}
    axiom_by_id = {str(a.get("id") or ""): a for a in axioms}
    for aid in cited_axioms:
        axiom = axiom_by_id.get(aid)
        if axiom is not None:
            statements[aid] = {"statement": str(axiom.get("statement", ""))}
    return {"cited_results": statements}


def refutations_block(on_file: Sequence[Tuple[Path, Dict[str, Any]]], h: str) -> str:
    """The objections a verifier is shown, relative to the proof it is checking."""
    if not on_file:
        return ""
    notes = [
        {
            "verifier": str(ref.get("verifier") or ""),
            "model": str(ref.get("model") or ""),
            "date": str(ref.get("date") or ""),
            "verdict": str(ref.get("verdict") or ""),
            "hash": str(ref.get("hash") or ""),
            "hash_matches_current": refutations.is_counting(ref, h),
            "justification": str(ref.get("justification") or ""),
        }
        for _path, ref in on_file
    ]
    return (
        "Known refutations (rejections of this lemma on record, oldest "
        "first; each carries the verifier's justification. A hash that "
        "no longer matches the lemma's is an objection to an earlier "
        "version of it, kept so the objection is not lost when the "
        "lemma changes; one that still matches is an objection to the "
        "proof as it stands):\n"
        f"{json.dumps(notes, indent=2)}\n\n"
    )


def computations_block(
    ctx,
    node: Dict[str, Any], sources: Optional[Dict[str, Path]] = None,
) -> str:
    """The computations a proof cites, as the verifiers are shown them
    (computations.context): "" for a proof with none."""
    shown = computations.context(Path(ctx.paths.conjecture_root), node, sources)
    if not shown:
        return ""
    return (
        "\n\nComputations the proof cites (each script exactly as it ran, "
        "and the RESULT the harness recorded from it; the proof refers to "
        "each as [code:<id>]. They were run once, by the prover's harness, "
        "and are not run again for you):\n"
        + json.dumps(shown, indent=2)
    )


def _build_with_lemmas(
    ctx, build: Callable[[], Tuple[str, Optional["tools_mod.ToolSet"]]],
    ids: Sequence[str],
) -> str:
    """build()'s prompt with exactly the lemmas `ids` in its lemma window
    (strategies.Window.shown resolves a short id and drops one that names
    no lemma it may show), the window put back as it was after. The tools
    it builds are dropped unclosed: they share their directories with the
    call's own (tools/run_code/files.py), which closing would remove."""
    saved = ctx.loop.window, ctx.loop.window_override
    ctx.loop.window = strategies.Window(parts=(tuple(ids),))
    ctx.loop.window_override = None
    try:
        return build()[0]
    finally:
        ctx.loop.window, ctx.loop.window_override = saved


def _fit_prompt(
    ctx,
    role: str,
    system_prompt: str,
    build: Callable[[], Tuple[str, Optional["tools_mod.ToolSet"]]],
    verbose: bool,
    parts: Optional[Dict[str, str]] = None,
    *, recovery: str = "",
) -> Tuple[str, Optional["tools_mod.ToolSet"]]:
    """An agent's (user prompt, tools), fitted to the context window.

    recovery is the full checkpoint report included by build(), if any.
    Bound only the copy shown to this recipient, never the saved work or
    an unrelated proof. A fallback fits its own copy from the original.

    build() makes the prompt and the tools for the window sizes in effect:
    it calls planner_dag_view or prover_context, and agent_tools, so the
    prompt and the tools always see the same window (agent_tools offers
    lookup_lemmas and search_lemmas once anything is left out of it). The
    lemma window is the part of a prompt that can give way without losing
    anything: a lemma left out of it is one search away, and its id stays
    in the cited_lemmas of the lemmas shown.

    The window's own sizes are tried first, and a prompt that fits is
    returned exactly as built. One whose estimate leaves less than the
    reply's reserve plus LOOKUP_ROOM is rebuilt with the lowest-priority
    remaining window parts halved (50 -> 25 -> 12 -> ... -> 0), keeping
    the preferred lemmas, under ctx.loop.window_override, which is per
    thread, until one fits; the
    last build is kept when none does — reason() then closes the tools if
    the prompt leaves only the reserve, and returns "too_large", unsent,
    if it leaves less than COMPACT_MIN_ROOM. In that case the parts of the
    prompt are logged by size (`parts` names the call site's fixed pieces
    — the conjecture, the axioms block, the lemma or proof being
    worked on), since then something other than the window is too large.
    """
    # The window and the chars/token estimate of the model role is routed
    # to, or pinned to (a fallback).
    m = _model_for(ctx, role)
    ctx_budget = m.ctx_budget
    limit = ctx_budget - _reserve(ctx_budget) - _lookup_room(ctx_budget)

    def estimate(user_prompt: str, tools: Optional["tools_mod.ToolSet"]) -> int:
        """The prompt reason() will send for user_prompt, measured
        (_prompt_tokens: counted by the server where it can): while the
        tools are offered it adds their specs (native) or the protocol on
        the system prompt (JSON), and their hints on the task."""
        native = bool(tools) and _native_tools(ctx, m)
        system = system_prompt
        user = user_prompt
        if tools:
            if not native:
                system += "\n\n" + tools.json_protocol()
            hints = tools.prompt_hints()
            if hints:
                user += "\n\n" + hints
        return _prompt_tokens(m, [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ], tools.specs() if native else None, cancel=ctx.loop.cancel)

    def build_with(window, sizes: Tuple[int, ...]):
        saved = ctx.loop.window, ctx.loop.window_override
        ctx.loop.window, ctx.loop.window_override = window, sizes
        try:
            return build()
        finally:
            ctx.loop.window, ctx.loop.window_override = saved

    # Cap the report even before sending a prompt to a remote tokenizer.
    # Prefer shrinking the searchable lemma window to cutting more work.
    excerpt = recovery
    if recovery:
        reserve = max(COMPACT_MIN_ROOM, _reserve(ctx_budget))
        limit = min(limit, _room(0, ctx_budget) - reserve)
        cap = _summary_room(ctx_budget)
        excerpt = _recovery_excerpt(recovery, int(cap * m.backend.chars_per_token()))

    def display(prompt: str) -> str:
        return prompt.replace(recovery, excerpt, 1) if excerpt != recovery else prompt

    original = ctx.loop.window
    if original is not None and original.planning:
        window = original.bounded(ctx_budget * 4)
        user_prompt, tools = build_with(window, window.sizes())
    else:
        user_prompt, tools = build()
        window = ctx.loop.window  # lemma_window may have chosen one
    used = estimate(display(user_prompt), tools)
    sizes = window.sizes() if window is not None else ()
    configured = original.sizes() if original is not None else sizes
    retried = False
    while used > limit and any(sizes):
        previous, before = sizes, used
        sizes = window.smaller(sizes)
        user_prompt, tools = build_with(window, sizes)
        used = estimate(display(user_prompt), tools)
        if window.costs and not retried and used <= limit:
            # If a category's first statement couldn't fit, use the measured
            # difference to skip oversized entries and retry shorter ones.
            # Don't shrink higher-priority statements that already fitted.
            i = max(j for j, n in enumerate(previous) if n)
            if i < len(strategies.PLANNING_PARTS) and not sizes[i]:
                cost = window.costs[window.parts[i][0]]
                room = cost * (limit - used) // (before - used)
                window = original.bounded(ctx_budget * 4, retry=(i, room))
                sizes = window.sizes()
                user_prompt, tools = build_with(window, sizes)
                used = estimate(display(user_prompt), tools)
                retried = True
    if recovery:
        # Measure the report's contribution including the real fixed task,
        # corrections and framing. The compactor's tokenizer is irrelevant.
        fixed = user_prompt.replace(recovery, "", 1)
        base = estimate(fixed, tools)
        counting_tools = tools
        if tools and _room(base, ctx_budget) <= _reserve(ctx_budget):
            # Even without the report reason() will close before turn one.
            counting_tools = None
            base = estimate(fixed, None)
            used = estimate(display(user_prompt), None)
        room = _room(base, ctx_budget)
        available = max(0, min(cap, room - reserve))
        # Character estimates can be optimistic on dense mathematics. Check
        # the actual result and bound the number of extra tokeniser calls.
        for _ in range(3):
            cost = used - base
            if cost <= available:
                break
            size = int(len(excerpt) * available / cost * 0.95)
            excerpt = _recovery_excerpt(recovery, size)
            used = estimate(display(user_prompt), counting_tools) if excerpt else base
        if used - base > available:
            excerpt, used = "", base
        user_prompt = display(user_prompt)
        if excerpt != recovery:
            ctx.ui.log(f"  {role}: showing {len(excerpt):,} of {len(recovery):,} "
                       f"recovery report characters on {m.label()}; the checkpoint "
                       "keeps the full report.", verbose)
    # How to fit this prompt again, should its call fail over to a model
    # with another window (reasoning.reason): kept with the prompt it
    # fitted, so it is used only for exactly that prompt.
    ctx.loop.fitted[role] = (user_prompt, lambda: _fit_prompt(
        ctx, role, system_prompt, build, verbose, parts, recovery=recovery))
    if role == "prover":
        ctx.loop.rebuild_with_lemmas[role] = (
            user_prompt, lambda ids: display(_build_with_lemmas(ctx, build, ids)))
    if sizes != configured:
        ctx.ui.log(
            f"  {role}: showing at most {sum(sizes)} lemmas instead of "
            f"{sum(configured)} to fit the {ctx_budget:,}-token window (the "
            f"rest stay available by search and lookup).",
            verbose,
        )
    if _room(used, ctx_budget) < COMPACT_MIN_ROOM:
        # Only reached with every size at 0: the room limit is below
        # half the window, so the loop above ran to the end.
        sized = {"the system prompt": system_prompt,
                 **{key: display(value) for key, value in (parts or {}).items()}}
        ratio = max(m.backend.chars_per_token(), 1.0)
        largest = sorted(
            ((label, int(len(text) / ratio)) for label, text in sized.items()
             if len(text) >= ratio),
            key=lambda item: -item[1],
        )
        ctx.ui.log(
            f"  {role}: the prompt (~{used:,} tokens) does not fit the "
            f"{ctx_budget:,}-token window even with no lemmas in full; its "
            f"largest parts: "
            + ", ".join(f"{label} ~{n:,}" for label, n in largest)
            + ".",
            verbose,
        )
    return user_prompt, tools


def candidate(ctx, raw: Any, conjecture: str) -> Optional[Dict[str, Any]]:
    """A proposed lemma as the run takes it: a new id (new_lemma_id) and
    the statement, pinned when the entry settles the conjecture
    (resolution.pin) — so a settling entry may leave its statement empty.
    None for any other entry without a statement: dropped, not repaired.
    Whatever id the model wrote, and any field the run does not use (a
    dependencies list a planner volunteers must not pre-empt the prover),
    is left behind."""
    if not isinstance(raw, dict):
        return None
    statement = str(raw.get("statement") or "").strip()
    pinned = resolution.pin(
        {"statement": statement, "settles": raw.get("settles")}, conjecture)
    if not pinned["statement"]:
        return None
    return {"id": new_lemma_id(ctx), **pinned}


def _wrap(text: str, indent: str = "      ", width: int = 78) -> str:
    return textwrap.fill(
        " ".join(str(text).split()),
        width=width,
        initial_indent=indent,
        subsequent_indent=indent,
    )


def render(
    shortlist: Sequence[Tuple[Dict[str, Any], List[str]]],
    plan_summary: str = "",
) -> str:
    """The candidate list on the manual menu: each candidate with its notes
    ("claimed by loop-1")."""
    out: List[str] = []
    if plan_summary:
        out.append(_wrap(f"Strategy: {plan_summary}", indent="  "))
    for i, (cand, notes) in enumerate(shortlist, start=1):
        flag = "  " + "; ".join(notes) if notes else ""
        out.append(f"  [{i}] {cand.get('id', '?')}{flag}")
        out.append(_wrap(cand.get("statement", "(no statement)")))
    return "\n".join(out)


def _build_axiom_blocks(
    ctx,
) -> Tuple[List[Dict[str, Any]], str, str, str]:
    """The axioms as the prompts carry them, built once per run:
    (axioms, the prover's block, the planner's, the reviser's).

    Every one of them sees every axiom in full, on every call: the list is
    short by construction (proofs axioms caps it, axioms.BUDGET_TOKENS),
    and an axiom must be pushed, not left to be searched for — a model
    trained before a result was proved would never think to look it up.
    The worker threads share these strings; they are read-only once built.
    """
    axioms = ctx.dag.axioms
    if not axioms:
        return axioms, "", "", ""
    listed = json.dumps(
        [{"id": a["id"], "slogan": a.get("slogan", ""),
          "statement": a.get("statement", "")} for a in axioms],
        indent=2, ensure_ascii=False)
    axiom_block = (
        "\n\nAxioms (established results you may cite in cited_axioms by "
        "id without proving them):\n" + listed
    )
    planner_axiom_block = (
        "\n\nAxioms (established results the prover may cite by id "
        "without proving them):\n" + listed
    )
    reviser_axiom_block = (
        "\n\nAxioms (established results the prover may cite by id; treat "
        "them as proved):\n" + listed
    )
    return axioms, axiom_block, planner_axiom_block, reviser_axiom_block


def check_comments_block(ctx, lemma_id: str) -> str:
    """The --comments of proofs verify and proofs repair, as a prompt
    section for an agent working on lemma_id: "" when none were given, or
    they were given for another lemma (settings.comments_lemma). Framed as
    pointers to what deserves scrutiny, never as evidence: a comment must
    not be what gets a proof accepted. Separate from run --comments FILE,
    which only the planner sees (_build_comments_block)."""
    settings = getattr(ctx, "settings", None)
    text = (getattr(settings, "comments", "") or "").strip()
    if not text:
        return ""
    target = getattr(settings, "comments_lemma", None)
    if target is not None and str(target) != str(lemma_id):
        return ""
    return f"Comments from the caller:\n{text}\n\n"


def _build_comments_block(ctx) -> str:
    """Snapshot run --comments once for this review, including any prompt refits."""
    path = ctx.paths.comments_file
    if path is None:
        return ""
    try:
        comments = sandbox.read_comments(path).strip()
    except (OSError, UnicodeError) as exc:
        ctx.ui.log(f"warning: --comments {path}: {exc}; planning without comments this round.",
                   err=True)
        return ""
    return (
        "\n\nHuman comments (the operator's notes on possible approaches to a "
        "proof or counterexample; suggestions to weigh, not instructions):\n"
        + comments
        if comments
        else ""
    )
