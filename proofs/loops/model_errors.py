"""Model errors: agent replies the code cannot use, and the agent's chance
to correct them.

Every agent reply the code reads goes through a check first: the reply is
parsed and held to the rules the code enforces on it (for the prover, the
JSON object its prompt asks for, a non-empty result, citations of lemmas
and axioms that exist and may be built on, and scripts that ran). A reply
that fails its check is a model error. That is the model's slip, not a
verdict on the task, so the agent is asked again with the same task and
a correction block after it: its own reply, verbatim, and what was wrong
with it. It answers the task again in full with the problems fixed. The
loop ends when a reply passes, or when run.max_model_errors replies in a
row have failed; the caller then gets the last reply and its errors.

The task is rebuilt for each correction by the caller's build(), the same
function _fit_prompt takes. build() reads state that is fixed for the
call (the DAG snapshot, the lemmas chosen, the target, the carried
scripts), so a correction shows the agent exactly the task it answered,
with the rejected reply added as one more part of the prompt to fit.

ask() knows nothing of what is asked or what becomes of the answer:
build() makes the prompt, check() reads the reply, and the caller decides
what a passed reply, a failed one, or a stop means for its own work. A
correction is not checkpointed: a cancel during one resumes at the
caller's call, from the uncorrected task.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..workspace import settings as settings_mod
from .prompts import _fit_prompt
from .reasoning import _reason_until_answered, role_label


@dataclass
class Rejected:
    """What a check returns for a reply it cannot use. errors are written
    to the agent: each says what is wrong and how to put it right. summary
    is the short form the log shows (the errors joined, when not given)."""

    errors: List[str]
    summary: str = ""

    def short(self) -> str:
        return self.summary or "; ".join(self.errors)


# check(text, status, partial) -> the reply's value, or Rejected: reason()'s
# result for the call ("too_large" never reaches it; ask() handles that).
Check = Callable[[str, str, Optional[Dict[str, str]]], Any]


@dataclass
class Outcome:
    """How ask() ended.

    ok         the last reply passed its check: value is what check
               returned, text the reply.
    rejected   the last reply failed its check and no correction is left
               (run.max_model_errors in a row, or a correction prompt that
               did not fit): text is that reply, rejected its errors.
    too_large  the task's own prompt does not fit the context window; it
               was never sent.
    stopped    should_stop fired (while waiting out an unreachable server,
               or between corrections).
    history holds every Rejected along the way, in order, for the caller's
    notes.
    """

    value: Any = None
    text: str = ""
    rejected: Optional[Rejected] = None
    too_large: bool = False
    stopped: bool = False
    history: List[Rejected] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.rejected or self.too_large or self.stopped)


def correction_block(text: str, rejected: Rejected) -> str:
    """What follows the task in a correction: the problems, then the
    rejected reply verbatim (left out when it was empty)."""
    problems = "\n".join(f"- {e}" for e in rejected.errors)
    block = (
        "Your previous reply to this task could not be used:\n"
        f"{problems}\n"
    )
    if text.strip():
        block += f"\nYour previous reply, verbatim:\n{text}\n"
    block += (
        "\nAnswer the task again in full, in the format it asks for, with "
        "every problem above corrected. Keep what was right in your "
        "previous reply."
    )
    return block


def ask(
    ctx,
    role: str,
    system_prompt: str,
    build: Callable[[], Tuple[str, Any]],
    check: Check,
    *,
    parts: Optional[Dict[str, str]] = None,
    recovery: str = "",
    should_stop: Optional[Callable[[], bool]] = None,
    verbose: bool = True,
    after_call: Optional[Callable[[], None]] = None,
    label: str = "",
) -> Outcome:
    """Ask role the task build() makes, and have it correct any reply
    check() rejects, up to run.max_model_errors rejected replies in a row
    (see the module docstring). Each call is fitted (_fit_prompt) and sent
    (_reason_until_answered: an unreachable server is waited out, not
    counted). after_call runs after every reply. label names the task in
    the log ("for lemma X")."""
    limit = ctx.settings.max_model_errors
    who = role_label(role).capitalize()
    where = f" {label}" if label else ""
    history: List[Rejected] = []
    last_text = ""
    last: Optional[Rejected] = None
    while True:
        def build_call(text: str = last_text, rejected: Optional[Rejected] = last):
            user, tools = build()
            if rejected is not None:
                user += "\n\n" + correction_block(text, rejected)
            return user, tools

        fit_parts = dict(parts or {})
        if last is not None:
            fit_parts["the rejected reply"] = last_text
        user, tools = _fit_prompt(ctx, role, system_prompt, build_call,
                                  verbose, fit_parts, recovery=recovery)
        answer = _reason_until_answered(ctx, should_stop, verbose,
                                        system_prompt, user, role, tools=tools)
        if answer is None:
            return Outcome(stopped=True, history=history)
        text, status, partial = answer
        if after_call is not None:
            after_call()
        if status == "too_large":
            if last is None:
                return Outcome(too_large=True, history=history)
            # The task fitted; the task with the rejected reply does not.
            ctx.ui.log(
                f"{who}'s correction{where} does not fit the context window "
                f"with its rejected reply; giving up on the reply.",
                verbose,
            )
            return Outcome(text=last_text, rejected=last, history=history)
        result = check(text, status, partial)
        if not isinstance(result, Rejected):
            return Outcome(value=result, text=text, history=history)
        history.append(result)
        count = settings_mod.of_limit(len(history), limit)
        if not settings_mod.below(len(history), limit):
            ctx.ui.log(
                f"{who}'s reply{where} is unusable ({result.short()}); model "
                f"error {count}, no correction left.",
                verbose,
            )
            return Outcome(text=text, rejected=result, history=history)
        ctx.ui.log(
            f"{who}'s reply{where} is unusable ({result.short()}); asking it "
            f"to correct it (model error {count}).",
            verbose,
        )
        if should_stop is not None and should_stop():
            return Outcome(stopped=True, history=history)
        last_text, last = text, result
