# Multi-Agent Theorem Prover

A Python program that drives a small team of LLM agents to iteratively prove
(or refute) a mathematical conjecture. The agents work in a loop —
**planner → lemma generator → prover → verifier → reviser** — and accumulate
a proof as a DAG of lemmas. Which candidate lemma is proved next is not an
agent's call: in `--mode auto` the oldest candidate in a shared buffer is
taken; in `--mode manual` the operator picks at the menu.

The system is distributed and coordinated through git. Several people can
work on one conjecture: every run appends its lemmas to an append-only stream
of its own, `conjectures/NAME/dags/<user_id>/<run_id>/000001.jsonl`, and
every command reads all the runs' streams as one complete DAG. Every acceptance is recorded as a
*certificate* and every rejection on re-verification as a *refutation*,
both tied to a hash of what the verifiers were shown: the lemma and the
statements it cites. A lemma that has no valid certificate, or has a
refutation against it, or cites a lemma in either state, is *suspended* and
is not built on until it is verified again. See
[Sharing a conjecture](#sharing-a-conjecture).

A run is N workers around one shared DAG (`--parallel N`, 1 by default),
each planning, generating candidate lemmas or proving as the run needs, so
that no more than N model calls are ever in flight (N × V when a proof's
verifiers run V at a time, `--parallel-verifiers V`) — see
[Workers and the buffer](#workers-and-the-buffer).

## How it works

Between lemmas, each worker takes the most urgent task there is: plan,
generate or prove (see [Workers and the buffer](#workers-and-the-buffer)).
With the default single worker, that comes to:

1. **Planner** (`planner.md`) reads the conjecture, the
   lemmas proved so far, and the most recently rejected lemmas, and writes a
   strategy — a summary and an ordered list of priorities — working either
   toward a proof of the conjecture or — where it looks false — toward a
   concrete counterexample to it. It reviews the active plan every
   `run.replan_every` (5) results from that plan, when a direct obstruction
   becomes active, when an important lemma
   becomes unavailable, or when the operator asks.
2. **Lemma generator** (`lemma_generator.md`) turns the
   plan into candidate lemmas in a shared buffer. The code gives each
   candidate its permanent id as it is proposed (see
   [Sharing a conjecture](#sharing-a-conjecture)), so no two candidates can
   collide and none is screened out.
3. **Selection** picks exactly one candidate:
   - `--mode auto`: the oldest candidate in the buffer.
   - `--mode manual`: a menu appears, listing the buffer. Type a number and Enter to prove that
     lemma yourself: paste or type your proof and its citations, and it
     goes through the same three verifiers as the prover's (see
     [Proving a lemma yourself](#proving-a-lemma-yourself)). Type `Np` to
     send a lemma through the ordinary proving pipeline instead. You can
     also write your own lemma (`w` to prove it yourself, `wp` to have it
     proved), send the planner a message (`m`), or request reconsideration
     (`r`). Nothing enters the DAG without
     passing the verifiers.
4. **Prover** (`prover.md`) investigates the chosen lemma, which may be
   true or false, citing only lemmas already in the DAG and the axioms. It
   sets `status` to `Proved` and gives a complete, rigorous proof as its
   `result`, or sets it to `Other` and gives the result of its
   investigation instead. The citation and rigor rules apply either way. A
   reply with no `status` counts as `Proved` (the verifiers still check
   it).
5. **Verifiers** (`verifier_1.md`, `verifier_2.md`, `verifier_3.md`) check it
   adversarially — logic *and* arithmetic. Verification is three atomic
   steps, one per agent; a lemma enters your run's stream only after all
   three have accepted it, and the acceptance is recorded as a certificate in
   your run's certificate stream. The three prompts are specialized: `verifier_1.md` checks
   logic and computations, `verifier_2.md` specializes in logic (definitions,
   cited results, the conclusion), and `verifier_3.md` in computations and
   completeness.
6. **Reviser** (`reviser.md`) handles a reject, reading the rejected proof
   and the verifier's reasons alongside the lemmas already proved and the
   axioms. A result reported not proved by the prover (`status: Other`)
   skips the verifiers and comes straight here, with the prover's
   investigation in place of a proof and no verdict; an overflow of the
   context window comes here too, with the prover's partial work (see
   [When a call hits the context wall](#when-a-call-hits-the-context-wall)).
   The reviser chooses one of three actions and writes *feedback* for the
   next prover round:
   - **keep** the statement: the prover is shown its previous attempt, the
     verifier's rejection (if a verifier ran) and the feedback;
   - **revise** the statement: the same, with the attempt marked as one at
     the earlier statement;
   - **new lemma**: a different statement replaces the target under the
     same id, with a fresh budget, and the prover is shown only the
     feedback.

   A loop keeps one lemma id from start to finish (in `proofs repair`,
   where the id is a stored lemma's, a proof of a changed statement is
   committed under a new id instead: see
   [Verify, repair, prune and status](#verify-repair-prune-and-status)). After
   `run.max_proof_attempts` (default 3) prover rounds the lemma is given up
   and its final statement goes on the reject list the planner and the
   generator read. A new lemma starts the count again, at most
   `run.max_new_lemmas` (default 3) times per loop, and the reviser is not
   called after the last round, where nothing it decided would be tried.

### When the conjecture is settled

No agent can declare the conjecture proved. It is settled by a lemma, and a
candidate attempts it by naming which way in its `settles` field:

- `conjecture`: the conjecture itself.
- `conjecture_negation`: that the conjecture is false, by an explicit
  counterexample.

The lemma generator attempts the conjecture by proposing a candidate with `settles` set; at the manual menu,
write a lemma whose statement is just `conjecture` or
`conjecture_negation`. Its statement
is always written by the code, not by the model: the verbatim text of
`conjecture.md`, or that text after the fixed prefix "The following
conjecture is false. Exhibit an explicit counterexample…". From there it is
an ordinary candidate. It is picked like any other, with no priority, the prover assembles its proof from the DAG, and the three
verifiers check it. The reviser may revise or replace it like any other
statement; what is then proved is an ordinary lemma, since only a proof of
the pinned text settles the conjecture.

Whether the conjecture is settled is computed, never stored
(`proofs/core/resolution.py`). It is settled while some lemma, anyone's, meets
both conditions:

- Its statement is exactly the pinned text, up to whitespace.
- It is not suspended, so it holds a valid certificate and everything it
  cites, all the way down, is certified and unrefuted.

The test is on the statement, so a proof committed under a renamed id
(`conjecture_2`) counts too. A run checks at the start, on every commit and when it picks up
external changes. A proof pulled or written by another run can therefore
stop a run already in progress. Editing `conjecture.md`, or a refutation or repair anywhere
below the settling lemma, reopens the conjecture on its own. A DAG that
proves both the conjecture and its negation
settles nothing: the run warns and carries on.

### Thinking vs. structured output

The prompts instruct each model to emit strict JSON directly, so every
response is first parsed as-is; a schema-constrained *extraction* call only
runs as a fallback. On OpenAI-compatible servers that reject `json_schema`,
Proofs tries `json_object` with the schema in the prompt before falling back
to prompt-only JSON. Refused or empty structured formats don't use up the
attempt to get a plain JSON reply. Extraction and compaction don't inherit
the prover's reasoning effort. Proofs asks the server to disable thinking
for these stages, using template controls where available, `thinking` on
DeepSeek Chat Completions, or `reasoning_effort: "none"` on other hosted
APIs. If the server accepts a retry without an optional switch, Proofs
remembers that for this model entry. Its defaults may still enable thinking.

The prover is never extracted: a reply that does not parse as its JSON
object is a *model error*, never taken as the proof. A model error — a
reply that does not parse, an empty result, or one citing lemmas, axioms or
scripts it may not — is sent back to the prover, which is shown its reply
and what was wrong with it and corrects it within the round
(`proofs/loops/model_errors.py`); it does not count as a prover round. After
`run.max_model_errors` (default 3) unusable replies in a row the lemma is
given up for the pass, and kept off the reject list. Every other agent's (the planner's, the generator's,
the verifiers', the reviser's, the librarian's) goes
to extraction when its reply does not parse. The parse
(`proofs/loops/json_repair.py`) is forgiving where models commonly slip:
raw newlines inside a JSON string (a long proof), prose or a sentence of
preamble before the object, LaTeX braces in that prose, reasoning left in
the reply — `<think>...</think>`, or only the closing `</think>` when the
chat template opened the tag in the prompt and the server ran without a
reasoning parser — and an object restarted after a context-wall
continuation. It takes the first object that has a key the agent's answer
has (`proof`, `decision`, `candidate_lemmas`, ...), so a citation written
as `{"user_id": ..., "lemma_id": ...}` in the prose is never mistaken for
the answer.

### When a call hits the context wall

The server is stateless, so a response cut off by the context window cannot
just be re-sent. Before reporting a ceiling, `reason()` runs a pi-style
compaction rescue: the thinking trace (scratch) is summarised into a
structured summary — in chunked passes if it is big — the answer written so
far is kept verbatim, and the model is asked to resume from the cut with the
whole headroom of the now-smaller prompt. A continuation that hits the wall
itself is not a failure but the next pass: its trace is folded into the
summary, its text extends the verbatim answer, and the model resumes from
the new cut.

Each compaction chunk gets the usual transport retries (`llm.max_retries`).
If a chunk still fails, Proofs keeps the summary through the last successful
chunk and the remaining work separately. It won't continue from an incomplete
summary as though the missing work had been covered.

The rescue is bounded to two compaction-and-resume passes
(`llm.max_compaction_passes`): the first usually finishes an answer that merely
ran long, the second covers the genuinely long proofs. Still unfinished then
— or when a pass leaves nothing to build on, or no headroom is left —
`reason()` reports the ceiling and hands back the partial work. The proof
loop compacts it a final time. The checkpoint keeps the full recovery
report, including the partial answer and any work still unsummarised.
The reviser and the next prover each get a copy fitted to their own
prompt and reply reserve. A shortened copy is marked; it favours established
results, the lemmas relied on and the tail of unfinished work. A fallback
fits its copy from the original report, not another model's excerpt.
Keeping or revising the statement sends the prover back with its partial
work: a fresh call starts
again from its prompt, so this is one more rescue, not a repeat of the
overflow. A new lemma starts the prover on the new statement. An overflow
that captured no work at all is a model error, for the prover to correct.

The lemma generator hands its partial work on too: every candidate its
partial answer wrote out in full goes to the buffer, as from any batch,
and one cut off mid-way is dropped, never completed. For every other agent
(the planner, the verifiers, the reviser, the librarian) the partial work
is discarded, and the log says so: the call counts as one with no usable
reply.

All of that assumes the server *answers* the call and merely cuts it off.
Each reasoning call asks for `max_tokens` = 99% of the effective context
budget (`--ctx-budget`, default 65536) less its prompt. The other 1% is a
safety margin. On a self-hosted server the prompt is
*counted*, not estimated: vLLM's `/tokenize`, or llama.cpp's
`/apply-template` and `/tokenize`, apply the server's own chat template
and tokenizer (no model runs; tens of milliseconds for a short prompt,
about half a second for a 140k-token one). The counting and generation
endpoints can differ: for example, vLLM's `/tokenize` counts declared tools
while its chat endpoint can omit them on closure. Where a count is unavailable
(for example on a hosted API), the prompt is estimated from its characters,
the ratio revised from each reply's reported usage. When the budget is
larger than the window the server actually has — a hosted API whose window
was not read at startup — the server does not truncate:
OpenAI- and vLLM-style servers answer a call whose prompt plus requested
generation outruns their window with a 400 that names the real ceiling
("maximum context length is X tokens"). `chat()` reads that ceiling out of
the 400 and raises `ContextLengthError` rather than a transport error.
When the server's own numbers show the prompt fits its window with room
for an answer — an estimated prompt a little larger than thought — the
call is sent once more with that room as its generation budget. Otherwise
no retry loop burns its attempts on a 400 that is guaranteed to repeat, and
the run stops with the fix spelled out: `--ctx-budget X`, matched to the
server's window — or, when the prompt alone already exceeds the
window, the fact that no `--ctx-budget` fixes that and the DAG has grown past
the model. The checkpoint is untouched, so the corrected re-run resumes
from the last safe boundary.

### Backend

Two transports, each probed at startup, behind the small `Backend` interface
in `proofs/llm/base.py` that the loops call: the OpenAI-compatible
`chat/completions` endpoint (`proofs/llm/openai_compat.py`), and the
Anthropic Messages API (`proofs/llm/anthropic.py`, below). Both are plain
HTTP over one shared layer (`proofs/llm/transport.py`, on `httpx2`); no
provider SDK is needed. That layer:

- keeps one pool of connections for the process, so calls reuse
  kept-alive connections instead of a new handshake each;
- splits its timeouts: `llm.connect_timeout` (default 15 s) for a server to
  accept a connection, `llm.read_timeout` (default 5400 s) for the longest
  silence in a reply — not the whole call;
- streams every chat call (Server-Sent Events), rebuilding the same reply a
  single response would carry: text, reasoning, tool calls from their
  fragments, the finish reason and the token usage;
- cancels: a call abandoned — a stopped run, a superseded plan, a verifier
  whose verdict is no longer needed — is cut off at once, its stream closed
  (a server may still finish, and bill, a generation it has started);
- classifies every failure by the server's structured error fields first,
  then by status: no answer, 408, 409, 429, 5xx and 529 are retried with
  backoff; 400, 413 and 422 are refusals of the request, which the loops
  rescue where they can (a tool conversation, an extraction's schema) and
  otherwise treat as final; 401, 403, 404 and a spent quota are final at
  once. A final refusal fails the call over (`--with-fallback`) or stops
  the command cleanly with what fixes it — it is never retried.

The OpenAI-compatible code serves two kinds of server:

- **llama.cpp** — a local `llama-server`. Thinking can interfere with
  grammar enforcement, so extraction requests disable it.
- **a hosted API** — any OpenAI-compatible provider (OpenAI, OpenRouter,
  DeepSeek, Google Gemini, ...), pointed at by `--host` with its base URL and authenticated
  with `--api-key`.

At startup every model is checked against its server's `models` route,
which every OpenAI-compatible server answers, and the command stops unless
it answers: no answer (is the server up?), a 404 (the base URL is wrong —
usually it is missing its version path, `/v1`), a 401/403 (the key is
rejected, or one is needed). So a mistake fails loudly before any work,
instead of every call in a run failing. The same answer verifies a
supplied key, and warns when the list does not name the requested model
(a provider's list is not always complete, so this does not stop the
command).

The probe can't tell the servers apart by name, so it tries: a `/props`
answer means llama.cpp (full option set, real context ceiling); no
`/props` means a generic endpoint (standard OpenAI option set —
`top_k`/`min_p` are dropped, because a strict provider 400s on them). The
server's own window is read where it gives one — llama.cpp's per-slot
`n_ctx` from `/props`, otherwise the model's entry in the `models` list
(vLLM's `max_model_len`, OpenRouter's `context_length`) — and is used only
as a ceiling on the context budget, never as its default: on a server
shared among many users, each call taking the whole window is not fair use,
and a loop fills whatever it is offered. The probe also finds which token
counting route the server offers, if any (above).

`--backend {auto,llamacpp,openai}` (default `auto`) overrides that decision
when the probe can't see the real server — a proxy in front of llama-server
that eats `/props`, or a provider that happens to serve one. An explicit
backend is taken on faith, and a startup warning says when it contradicts
the probe (a forced llama.cpp against a server with no `/props` route, or a
forced standard OpenAI against one that has it). The probe's *measurements* — the
context ceiling and the loaded model — are kept either way, because they
describe the server that is actually there.

**What `--model` does, and which model gets recorded.** `--model` is sent
as the `model` field of every request, and that is all it does. A hosted
API serves the model it names. A llama-server ignores it: it answers with
whatever model it loaded at launch, and names its `--alias` in the reply.

Certificates and refutations therefore record the model that actually did
the work, not the `--model` request:

- **On a llama-server**, the file name of the loaded model, read off
  `/props` at startup (e.g. `Qwen3.8-27B-UD-Q3_K_XL.gguf`).
- **Anywhere else**, the model named in the reply's own `model` field — for
  a hosted API, the model `--model` selected, usually with its version
  suffix (`gpt-4o` → `gpt-4o-2024-08-06`).
- **When the server names nothing**, the `--model` name.

The `models` list is not used for naming: on a hosted API it is the
provider's whole catalogue.

Model capabilities (context size) are *profiles*, probed
rather than hard-coded, so adding a model needs no code change.

**The Anthropic Messages API** (`--backend anthropic`, or `"backend":
"anthropic"` on a [routed](#model-routing) model; the host defaults to
`https://api.anthropic.com`) speaks Claude's own API rather than an
OpenAI-compatible shim:

- the probe reads `GET /v1/models/{model}`: the real context window, the
  output cap, and whether the model takes adaptive thinking and structured
  outputs. A rejected key or an unknown model id stops the command there.
- reasoning calls ask for adaptive thinking with a summarized display, so
  the [compaction rescue](#when-a-call-hits-the-context-wall) has a trace to
  work from; thinking blocks go back unchanged with their tool calls, as the
  API requires.
- extraction calls send the schema as structured output
  (`output_config.format`), made strict, instead of a grammar.
- the system prompt carries a cache breakpoint, so a role's repeated calls
  read it from the prompt cache; a call that offers tools also caches its
  growing conversation, round by round.
- an `effort` (`--effort`, or a model entry's `effort`) is sent on reasoning
  calls as `output_config.effort`, checked at startup against the levels the model
  takes; unset, the model's default applies (`medium` on Claude Opus 5.5).
- no sampling field is ever sent: on the API version used (`2026-10-21`)
  Claude refuses `temperature`, `top_p` and `top_k` outright, so a
  `temperature` on an Anthropic model is refused at startup.
- every call is streamed; thinking blocks come back with their signatures
  and go back unchanged with their tool calls.
- prompt sizes are counted by `/v1/messages/count_tokens`, over the same
  system prompt, messages and tools a call sends, so a call's generation
  budget is sized from the API's own count.

```bash
export ANTHROPIC_API_KEY=...
proofs run algebra_example --backend anthropic --model claude-opus-5-5 \
    --api-key "$ANTHROPIC_API_KEY"
```

### Model routing

A run need not use one model for everything: each agent role can be served
by a model of its own — a strong hosted model for the prover and the
verifiers, say, and a local one for planning and for copying prose into
JSON. Routes live in the `--settings` file, beside the
[settings](#settings), as two keys (`proofs/llm/routing.py`):

```json
{
  "llm.models": {
    "local":  {"host": "http://localhost:8081/v1", "model": "qwen3.8-27b"},
    "strong": {"host": "https://api.openai.com/v1", "model": "gpt-4o",
               "api_key_env": "OPENAI_API_KEY", "ctx_budget": 128000},
    "claude": {"backend": "anthropic", "model": "claude-opus-5-5",
               "api_key_env": "ANTHROPIC_API_KEY"}
  },
  "llm.routes": {
    "default":    "local",
    "prover":     "strong",
    "verifier_*": "strong",
    "extract":    "local"
  }
}
```

`proofs init` writes both keys ready to fill in: two model entries,
`local` (backend `auto`, for a llama-server or any server the probe
recognises) and `openai_compatible` (backend `openai`, for a hosted
OpenAI-compatible API), with every field blank, and every route blank.
A blank value (`""` or `null`) is unset, so the file works as it stands
(with `--host`/`--model`). To use a model, fill in its `model` (and `host`,
and `api_key_env` if it takes a key), rename the entry if you like, and
put its name in the routes you want; leave the rest blank. An entry left
blank defines no model, and routing a role to one is refused at startup.

A model entry takes the fields the server flags do: `host` and `model`
(required; `host` defaults to `https://api.anthropic.com` for an `anthropic`
backend), `backend` (`auto`, `llamacpp`, `openai` or `anthropic`), `ctx_budget`,
`temperature`, `effort`, and the limits below. One exception to leaving sampling to the
server: an extraction, which only copies a reply into JSON, is sent
greedy, with every penalty off (temperature 0, no presence, frequency or
repeat penalty), so a server's launch-time sampling cannot make it
paraphrase. Never to an Anthropic model, and a server that refuses those
fields gets the call again without them, and never again that run.
`effort` sets how hard a reasoning model thinks,
where its API takes it: `low`, `medium`, `high`, `xhigh` or `max` on an
`anthropic` model (sent as `output_config.effort`; a level the model does
not take, as its probe reports, stops the command at startup), and `none`,
`minimal`, `low`, `medium`, `high`, `xhigh` or `max` elsewhere. Supported
levels vary: a local template may reject a level at startup, and hosted
APIs may reject it on the first reasoning call. Leave it unset to use the
server's default. No sampling field is sent unless `temperature` is set (or
`--temperature`, for the `--model` model): the server's own defaults, the
ones the model's card recommends, apply. Its
API key is never in the file: `api_key_env` names the environment variable
that holds it, and a file holding an `api_key` is refused — a gitignored
file is still one `git add -f`, backup or tarball away from being shared.

**Limits.** A model entry may cap its calls: `rpm` (requests in any 60
seconds), `tpm` (tokens in any 60 seconds) and `max_concurrency` (calls in
flight at once). Each entry's limits are its own, held across every
worker of the command, even when two entries name the same server and
model. A call is charged its estimated prompt when it is sent, not its
generation budget (for a reasoning call nearly the whole window), and the
charge is corrected to what the server reports it used.

```json
"llm.models": {
  "prover":  {"host": "https://api.openai.com/v1", "model": "gpt-5",
              "api_key_env": "OPENAI_API_KEY", "rpm": 40, "tpm": 400000,
              "max_concurrency": 4},
  "planner": {"host": "https://api.openai.com/v1", "model": "gpt-5",
              "api_key_env": "OPENAI_API_KEY", "rpm": 10, "ctx_budget": 32768}
}
```

Each configured model entry learns its own request settings. Roles routed
to that entry share them, but a refusal on one provider doesn't change the
settings on another, even when both serve the same model name.

Deployment health is shared by entries naming the same host, model and
API key. A 429 or 529 on
any call holds every call to it until the server's `Retry-After` has
passed (or a backoff that doubles with each new wave of throttling). And
a deployment that keeps failing is held off for a while — after a refusal
every call would meet (a spent quota, a rejected key, an unknown model)
or five calls in a row that met an outage (no answer, a 5xx or a 529) —
so its calls fail at once, without being sent, and go to the fallback
when there is one. After a cooldown one call is let through to see
whether it is back.

A route maps a role to a model's name: `planner`, `lemma_generator`,
`prover`, `verifier_1`, `verifier_2`, `verifier_3`, `coding_verifier`,
`reviser` or `librarian`, or a glob over them
(`verifier_*`). `default` serves every role nothing else routes. Two stages
of a call can be routed apart from its role: `extract`, the extraction that
copies a reply into JSON, and `compact`, which summarises tool turns and
[calls that hit the context wall](#when-a-call-hits-the-context-wall); unrouted, each
goes to the role's own model. Every verifier must route to one model for
now — a certificate records one model for the whole check — so the
verifiers follow each other: a verifier no route names takes the model the
routed ones share, not the `default`. One route such as `verifier_*`
(which by itself would miss `coding_verifier`) therefore sets all four; a
split, with verifiers routed to different models, is refused at startup.

Routes are resolved key by key, the last of these that sets one winning:

1. the `--settings` file;
2. `--host`/`--model` (with `--api-key`, `--backend`, `--ctx-budget`), which
   describe one more model and make it the `default`;
3. `--route ROLE=NAME`, repeatable, for this command only.

Within one layer an exact role beats a glob; across layers the later one
wins, whichever form either takes. So a command line from before routing
works unchanged, a file that routes a `default` needs no server flags at
all, and `--model` with a file that routes the prover elsewhere replaces
every role but the prover's.

**Fallback** (`--with-fallback`). When a call's model cannot serve it,
the call is sent again to the fallback model: the `fallback` route
(`"llm.routes": {"fallback": "local"}`, layered like `default`, or
`--route fallback=NAME`), else the default route's model. A model cannot
serve a call when

- its quota, credit or spend limit is used up — a 402, OpenAI's
  `insufficient_quota` 429, Anthropic's `billing_error`, spend-limit 429 or
  "credit balance is too low": the call fails over at once, since waiting
  does not bring a quota back;
- it refused the call for good: its key rejected (401, 403), the model
  unknown (404), or a request refused as it stands that no rescue fixed;
- or it gave no answer through `llm.max_retries` attempts: a rate limit
  (any other 429), an overload, a server that is down. These are retried
  with backoff first, as always.

It is per call, never sticky: the next call goes to its own model first
(unless its deployment is held off, above, when it fails over without
being sent until a probe gets through), so a rate limit that has passed,
or a topped-up quota, is picked up. A call already on the fallback model has nothing to fall back to and
keeps the retry behaviour it has without the flag (a server that never
answers is waited out). The failed-over call starts from the beginning on
the fallback, its prompt fitted again for the fallback's window.

A verifier's call does not fail over on its own: a certificate names one
model for its whole check, so the check restarts from the first verifier
with every verifier on the fallback, and its certificate (or refutation)
names the fallback. The next check starts on the verifiers' own model
again. What gets recorded follows the work: a proof written by the
fallback records the fallback's model.

Without `--with-fallback`, a spent quota — or any refusal retrying cannot
fix — stops the command with a message saying so and what fixes it — the
checkpoint is safe, and the run resumes where it stopped — rather than
retrying a call that cannot succeed.

Each model the command uses — the routes of the roles it calls (`proofs
library update` the librarian's, `proofs verify` the verifiers', `proofs repair`
and `proofs verify --full --repair` those and the prover's and reviser's,
`proofs run` every role's), the
stages' routes and the fallback — is probed once at startup, before any
work, and any one that fails its check (above), or whose key variable is
unset, stops the command there. A model only other roles use is neither
probed nor needs its key. With more
than one model the log says which serves which role. Each model keeps its
own context window, its own running chars-per-token estimate, and what the
run learns about it (whether it takes native tool calls, whether schema
mode works). What gets recorded follows the work: a lemma records its
prover's model, a certificate or refutation its verifiers'.

## Setup

A Nix dev shell is provided:

```sh
nix develop
```

It gives you a Python 3 environment with `httpx2` installed and puts the
`proofs` command on your PATH. The command is also exposed as a flake app,
so `nix run . -- --help` works without cloning. Outside Nix, `pip install .`
installs the `proofs` command; otherwise any Python 3 install with
`httpx2`, `rich` and `orjson` works, with this repository on `PYTHONPATH`:
`PYTHONPATH=/path/to/Proofs python -m proofs ...`, run from inside your
workspace. With numpy installed (it is in the Nix environment; `pip install
'.[fast]'` otherwise), `--strategy breadth` compares every candidate lemma
with finer sketches; without it, a sample of them with coarser ones. If
[`orjson`](https://github.com/ijl/orjson) is installed, the
DAG is read with it — it reads the streams about twice as fast, and reading
them is most of a large DAG's load — and with the standard library otherwise;
both read the same records the same way.

The program and your conjectures live apart: this repository holds only
the code and the default prompts, and a workspace — anywhere on disk,
usually its own git repository — holds the conjectures. Every command
finds its workspace from the directory it is run in, so the same install
serves every workspace you have.

Then make a workspace — the directory your conjectures live in — set your
identity once, and start a conjecture:

```sh
proofs init ~/my-proofs        # or `proofs init` in the current directory
cd ~/my-proofs
git init                       # if it is not already in a repository
proofs config --global user.id eoin
proofs new standard_d          # then write the statement into conjectures/standard_d/conjecture.md
proofs run standard_d
```

See [Workspaces](#workspaces).

## Usage

### The `proofs` command

One command, twelve subcommands:

| Subcommand | Takes | Does |
| --- | --- | --- |
| `proofs config KEY [VALUE]` | a config key, an optional value | Gets or sets the user's config, git-style: `user.id`, `user.name`, `user.email`. |
| `proofs init [DIR]` | a directory (default `.`) | Makes `DIR` a proofs workspace: creates `DIR/conjectures/`, writes the `.proofs` marker (`format = 3`), and writes or updates the proofs block of `DIR/.gitignore` (between `# >>> proofs >>>` and `# <<< proofs <<<`; lines outside it are never touched). Safe to re-run; refuses a `DIR` inside another workspace. |
| `proofs new NAME` | a directory name | Lays out a blank conjecture, `conjectures/NAME/` under the workspace root: an empty `references/` directory, an empty `conjecture.md`, and an `axioms.toml` holding only a comment on its format. Refuses a `NAME` that already exists. |
| `proofs run DIR` | `DIR`, then the loop's options | Runs the proof loop on the conjecture. |
| `proofs axioms lock\|update DIR` | `DIR` (`update`: `--yes`) | The maintainer's tool: pins `axioms.toml` in `axioms.lock`. `lock` takes new axioms only; `update` also edited and removed ones, after listing the lemmas they affect. See [Axioms](#axioms). |
| `proofs library update\|build DIR` | `DIR`, then `--no-context` or the backend flags | Index `DIR`'s `references/` for `search_library`: what is new or changed (`update`), or everything from an empty index (`build`). See [The library](#the-library). |
| `proofs library search DIR QUERY` | `DIR`, the query, `-n N`, `--source NAME` | Prints the passages `search_library` would return for `QUERY`. |
| `proofs library remove DIR NAME...` | `DIR`, source names | Takes sources whose file has been deleted out of the library (a deleted file's source otherwise stays). |
| `proofs library status DIR` | `DIR` | The index's size, and what has changed in `references/` since it was built. |
| `proofs verify DIR --lemma ID [--full]` | a conjecture, a lemma id | Verifies the lemma; with `--full`, what it cites too, cited lemmas first. With `--tools ... --run-code`, re-executes the lemma's [computations](#code-tools-sage-python) first, after asking. |
| `proofs verify DIR --lemma ID --full --repair` | a conjecture, a lemma id | Checks the entire proof, reconsidering rejections and writing new proofs if needed. Checks new dependencies too. |
| `proofs verify DIR --uncertified` | a conjecture | Verifies every [suspended](#suspension) lemma that lacks only a certificate, cited lemmas first. |
| `proofs repair DIR --lemma ID` | a conjecture, a lemma id | Repairs the lemma: re-verifies it, and re-proves it if rejected; re-proves it straight away if its proof cites a lemma or axiom that is not there. |
| `proofs repair DIR --all [--dangling]` | a conjecture | Repairs every refuted lemma, cited lemmas first, each at most once; with `--dangling`, also re-proves every lemma citing what is not there. |
| `proofs prune DIR [--with-dependents]` | a conjecture directory | Removes every lemma whose refutation still counts, with its certificates and refutation files (and, with `--with-dependents`, everything citing it); compacts repaired lemmas to their current version and drops certificates that match no current hash; and clears scratch no run needs. See [Pruning](#pruning). |
| `proofs migrate [DIR]` | a workspace root (default: the one you are in) | Converts a format-2 workspace (`references.md`) to format 3 (axioms). A format-1 workspace needs proofs as of commit `3a912fd` first. See [Migrating an older workspace](#migrating-an-older-workspace). |
| `proofs status DIR --lemma ID` | a conjecture, a lemma id | Lists the lemma's citation closure: each lemma's hash, stream file, valid certificates with how many times each was issued, and suspension; then whether the conjecture is settled. |
| `proofs limits [--settings FILE]` | an optional settings file | Prints the [code limits](#limits) a run given the same `--settings` would use, and where each comes from. |
| `proofs settings --template` | — | Prints a [settings file](#settings) holding every key: the code limits and run settings at their defaults, and the [model routes](#model-routing) as blank fields to fill in. Save it and pass it with `--settings`: `proofs settings --template > exp.json`. |
| `proofs tools lock\|check DIR` | a conjecture directory | `lock`: the maintainer's tool — writes `tools.lock` from the conjecture's `flake.nix`. `check`: whether each declared tool is on PATH at its version, and whether the sandbox starts. See [Code tools](#code-tools-sage-python). |
| `proofs export DIR [--lemma ID \| --user USER_ID] -o OUT_DIR [-n NAME] --format latex\|html\|png [--theme THEME] [--suspended]` | a conjecture, an optional lemma id or user, the output directory, an optional file name, the format | Writes the DAG into OUT_DIR as a LaTeX document in dependency order, an interactive citation graph, or a static image of it. Suspended lemmas are left out unless `--suspended` is given. |

Every command works inside a **workspace**, the directory `proofs init`
marks with a `.proofs` file. A bare `NAME` always means `conjectures/NAME`
under the workspace root, wherever in the workspace the command is run; a
path is taken relative to the current directory, as usual. See
[Workspaces](#workspaces).

`DIR` is a conjecture directory: a bare `NAME`, looked up in the
workspace's `conjectures/`, or a path to one. A lemma `ID` (`--lemma ID`) is a lemma's id,
`<user_id>/<run_id>/<6 hex digits>` — the user and the run that proposed it,
and a random part — as the run's log and `proofs status` show it. `export` writes the
complete DAG, the lemmas one user's runs proved (`--user`), or a lemma and
everything it cites, into the directory `-o`/`--out` names (created if it is
not there yet — the export is the user's artifact, and never lands in the
project on its own): `proof.<ext>`, `<user_id>_proof.<ext>`, or the lemma's
id with its slashes as `--`, plus `_proof.<ext>`. `-n`/`--name NAME` names
the file instead: the format's extension is added unless `NAME` already
ends in it (`-n semisimplicity --format html` writes `semisimplicity.html`);
a path, or another format's extension, is refused. `--format` (required)
picks what it writes:

- `latex` (`.tex`): the LaTeX document, in dependency order
  (dependencies first).
- `html` (`.html`): the interactive citation graph, in one self-contained
  file that opens offline. Lemmas sit in rows by the longest citation chain
  beneath them — so everything a lemma cites is below it and everything
  citing it above — coloured by user, sized by how often they are cited,
  red and ringed in red when suspended (with `--suspended`). A lemma that settles the conjecture (the same test
  `proofs status` makes) is ringed in a single band, always labelled with its id, and badged
  in its tooltip and side panel.
  Hovering a lemma highlights its edges and shows its
  statement; clicking pins it in a side panel with its proof, what it cites
  and what cites it, and can highlight its full chain. Wheel or pinch to
  zoom, drag to pan, search by id. A Light / Dark / Theme switch picks the
  colours: neutral light, neutral dark, or Theme — the documentation site's
  palette (slate, cerulean and rose), dark or light by the viewer's OS
  setting the way the site is. The page opens in `--theme light`, `dark` or
  `proofs` (Theme, the default) and remembers the viewer's pick. KaTeX renders the math: it is vendored,
  unmodified, in `proofs/export/vendor/katex` (script and stylesheet MIT,
  fonts SIL OFL 1.1) and inlined into the file, with both licences in a
  comment at the top of the page.
- `png` (`.png`): the same picture as a static image, sized to the graph
  up to 3840×2160 and scaled down to fit past that, light unless `--theme`
  names `dark`, `proofs` (the docs' palette, dark variant) or
  `proofs-light`. It needs matplotlib — in the Nix environment, `pip
  install '.[png]'` otherwise.

[Suspended](#suspension) lemmas are left out of every format by default.
Suspension spreads up the citations, so no exported lemma cites a lemma
that was left out. `--suspended` includes them: the graph fills each one
with a vibrant red and rings it in red, whoever proved it, and its side
panel lists why it is suspended. The LaTeX document tags its heading
"(suspended)" in red and gives the reasons under it. A suspended
`--lemma` without `--suspended` is an error.

Every run acts as a **user**, named by a `user.id` that names its streams,
begins the ids of the lemmas it commits, and is recorded in its certificates
and refutations. The user's identity —
`user.id`, `user.name` (a full name) and `user.email` — is stored in
`~/.config/proofs/config` (or `$XDG_CONFIG_HOME/proofs/config`), outside the
repository, so it is never committed. It is set and read git-style, through
the `config` subcommand: `proofs config --global user.id ID` sets (likewise
`user.name` and `user.email`), `proofs config user.id` prints, an empty
value unsets, and `proofs config --list` lists the set keys. A run without
a `user.id` fails and names the command to set it; proofs does not ask for
one, as git does not.

The identity is also stamped in the header line every stream file starts
with — `user.id`, `user.name`, `user.email` and the run id — so a file read
out of context still says whose it is, and who wrote what. The model is not
in the header, since a resumed run may use another: each lemma, certificate
and refutation names the model that produced it. Every run writes only streams of its own, so two
people who happen to pick the same `user.id` never write the same file; the
stamp tells their runs apart.

```sh
# once per workspace: conjectures/, the .proofs marker, the .gitignore block
proofs init

# a bare name is looked up in the workspace's conjectures/, from anywhere
# inside the workspace; a path (conjectures/algebra_example, /abs/path)
# works too, and outside a workspace only a path does
# --host and --model name the model every run, parse, verify and repair
# talks to, unless a --settings file routes one (see Model routing)
proofs run algebra_example --host http://localhost:8081/v1 --model qwen3.8-27b
proofs run algebra_example --host http://localhost:8081/v1 --model qwen3.8-27b --mode manual
proofs run algebra_example --host http://localhost:8081/v1 --model qwen3.8-27b --parallel 2
proofs run conjectures/algebra_example --host http://localhost:8081/v1 --model qwen3.8-27b

# or against a hosted API instead of a local llama-server
proofs run algebra_example \
    --host https://api.openai.com/v1 --model gpt-4o --api-key sk-...

# or Google Gemini, through its OpenAI-compatible endpoint
proofs run algebra_example \
    --host https://generativelanguage.googleapis.com/v1beta/openai \
    --model YOUR_GEMINI_MODEL --api-key "$GEMINI_API_KEY"

# with routes in a settings file, no server flags; --route changes one
# role's model for one command
proofs run algebra_example --settings settings/strong.json
proofs run algebra_example --settings settings/strong.json --route prover=strong

# the maintainer, after editing axioms.toml: pin it, then commit both files
proofs axioms lock algebra_example

# the DAG as a LaTeX document, in dependency order: the complete DAG, or
# one user's lemmas, or a single lemma with everything it cites, written
# into the directory -o names (created if it is not there yet)
proofs export algebra_example --format latex -o ~/tex
proofs export algebra_example --user alice --format latex -o ~/tex
proofs export algebra_example --lemma alice/3f9a2c1b4d5e6f70/a41c07 --format latex -o ~/tex

# the citation graph: interactive in a browser, or as an image
proofs export algebra_example --format html -o ~/graphs
proofs export algebra_example --format html --suspended -o ~/graphs
proofs export algebra_example --format png --theme dark -o ~/graphs

# start a new conjecture (conjectures/standard_d/ under the workspace
# root), then write its statement into conjecture.md
proofs new standard_d

# on a fresh machine, set the identity once, git-style
proofs config --global user.id eoin
proofs config --global user.name "Eoin Mackall"
proofs config --global user.email eoin@example.com
```

`run` and `parse` both take one argument, the conjecture directory: a name
under the workspace root's `conjectures/` or a path to it — anything after it is passed through
to the tool unchanged. `parse` shares `run`'s server options (`--host`,
`--api-key`, `--backend`, `--model`, `--ctx-budget`, `--route`) and its DIR / `--verbose`
pair; it has no proving options, because it has no loop. `verify` and
`repair` take the same server options too, with `--verbose` and `--ui`,
and `repair` also takes the
lemma-window and tool options (`--strategy`, `--window-size`,
`--lemmas-all`, `--my-lemmas`, `--tool-mode`), since its re-proof runs the prover and
reviser. `prune`, `status` and `export` talk to no model and take no
server options.

### CLI options

| Option | Default | Meaning |
| --- | --- | --- |
| `DIR` | — | The conjecture directory: a name under the workspace root's `conjectures/` holding a `conjecture.md`, or a path to it. Taken by `run` and `parse`. |
| `--model NAME` | required unless routed | Sent as the `model` field of every request. On a hosted API, the model to use (e.g. `gpt-4o`); a llama-server ignores it and serves the model it loaded. Not what certificates record — see [Backend](#backend). With `--host`, it serves every role the `--settings` file does not route elsewhere; with a routed `default`, neither is needed. See [Model routing](#model-routing). |
| `--host URL` | required unless routed | The API's base URL as its docs give it, version path included — nothing is appended but the route (`chat/completions`, `models`): `http://localhost:8080/v1` for a llama-server or vLLM, `https://api.openai.com/v1`, `https://openrouter.ai/api/v1`, `https://generativelanguage.googleapis.com/v1beta/openai` for Gemini. A llama-server's `/props` is probed at the base without its final `/v1`. With `--backend anthropic` it defaults to `https://api.anthropic.com` (a host with or without its `/v1`). Given with `--model`. |
| `--temperature T` | none | Sampling temperature for every call to the `--model` model. By default none is sent and the server's own applies, which is almost always right. A model in `llm.models` takes a `temperature` field instead. |
| `--effort LEVEL` | none | Effort for reasoning calls, not extraction or compaction — see [Model routing](#model-routing) for the levels. If unset, reasoning calls use the server's default. |
| `--with-fallback` | off | Send a call its model cannot serve — quota or credit used up, or no answer through the retries — to the fallback model (`llm.routes.fallback`, else the default route's), per call. A verification check restarts on the fallback, so its certificate names one model. Without it, a spent quota stops the command. See [Model routing](#model-routing). |
| `--route ROLE=NAME` | none | Route a role (or a glob over roles, or the `extract`/`compact` stage) to the model `NAME` in `llm.models`, for this command. Repeatable. See [Model routing](#model-routing). |
| `--api-key KEY` | none | Sent as `Authorization: Bearer <key>`. Needed for a hosted API; leave unset for a plain local llama-server. |
| `--backend {auto,llamacpp,openai,anthropic}` | `auto` | Which dialect of the OpenAI-compatible endpoint to speak: the full llama.cpp option set or the standard OpenAI set. `auto` takes the probe's answer; `llamacpp` and `openai` force it, for when the probe can't see the real server. `anthropic` speaks the Anthropic Messages API instead, with `--host` defaulting to `https://api.anthropic.com` — see [Backend](#backend). |
| `--max-iterations N` | `run.max_iterations`, -1 | Loop iterations before the run stops (per loop). `-1` runs until the conjecture is settled or you interrupt it. See [Settings](#settings). |
| `--max-proof-attempts N` | `run.max_proof_attempts`, 3 | Prover rounds per lemma before it is given up. `-1` never gives a lemma up. |
| `--max-model-errors N` | `run.max_model_errors`, 3 | Unusable prover replies in a row (unreadable, empty, bad citations or script references) one round may have before the lemma is given up for the pass. Each is sent back to the prover, with what was wrong, to correct; none counts as a round. Also taken by `proofs repair`. |
| `--max-new-lemmas N` | `run.max_new_lemmas`, 3 | How many times the reviser may replace a loop's lemma with a new one, each replacement restarting the prover rounds; `0` never. Also taken by `proofs repair`. |
| `--max-rejected-lemmas N` | `run.max_rejected_lemmas`, 4 | How many of the most recently rejected lemmas — ones that went through every prover round without being proved — the planning agents are shown, by statement only. `0` shows none. |
| `--max-loop-restarts`, `--max-tool-rounds`, `--max-code-rounds`, `--max-lookup`, `--max-search`, `--max-search-proofs`, `--max-library`, `--max-retries`, `--max-compaction-passes` | see [Settings](#settings) | Override one setting for this run; `-1` for no limit. All but `--max-loop-restarts` are also taken by `proofs repair` and `proofs verify` (which takes `--max-proof-attempts` only with `--full --repair`). |
| `--strategy NAME[,DIAL]` | `none` for run; `recent` for repair | Supplement the planning window with `none`, `recent`, `random,BETA`, `depth,JITTER`, `breadth`, `relevance` or `popular`. See [The lemma window and tools](#the-lemma-window-and-tools). Also taken by `proofs repair`. |
| `--window-size N` | 30 | Supplementary lemma window size; `recent` shows at most ⌊N/2⌋ from each of `--lemmas-all` and `--my-lemmas`. `-1` shows all. Also taken by `proofs repair`. |
| `--lemmas-all N` | ⌊`--window-size`/2⌋ | `--strategy recent`: how many of the most recently proved lemmas (anyone's) the agents see. `-1` shows all. Also taken by `proofs repair`. |
| `--my-lemmas N` | ⌊`--window-size`/2⌋ | `--strategy recent`: how many of your own most recently proved lemmas the agents also see, overlap with `--lemmas-all` shown once. `-1` shows all. Also taken by `proofs repair`. |
| `--tool-mode {auto,json}` | `auto` | How agents call tools such as `search_lemmas`. `auto` uses the server's native tool calling and falls back to a JSON protocol the first time the server refuses it (llama-server needs `--jinja` for native calls); `json` uses the protocol from the start. Also taken by `proofs repair`. |
| `--tools LIST` | off | Let the prover and the reviser run code: a comma-separated list of tools the conjecture's `tools.lock` declares (`sage`, `python`), or `all`. The whole run is then sandboxed. See [Code tools](#code-tools-sage-python); with `--parallel`, see [Coding loops](#coding-loops). |
| `--settings FILE` | none | A JSON [settings file](#settings), relative to the current directory or absolute: code limits, run settings and model routes, over the built-in defaults; every flag overrides it. Also taken by `verify`, `repair`, `library update`/`build` and `limits`. |
| `--code-timeout`, `--code-memory`, `--code-loops`, `--code-threads`, `--code-max-tasks`, `--code-output-cap`, `--code-reserve-memory` | see `proofs limits` | Override one [code limit](#limits) for this run. |
| `--unsandboxed-code` | off | Run code without the sandbox (where bubblewrap is unavailable). Scripts then run with your permissions, network and files. |
| `--checkpoint-interval N` | `run.checkpoint_interval`, 60 | Seconds to batch ordinary checkpoint changes across all workers. `0` writes every change immediately. |
| `--fresh` | off | Start a new run, with an empty checkpoint, instead of continuing your most recent one. The DAG is kept. See [Cancelling a run](#cancelling-a-run-ctrl-c-and-resuming). |
| `--resume RUN_ID` | off | Continue the given run from its checkpoint. |
| `--plan HASH` | off | Start a new run using a shared plan's full SHA-256 hash. Not with `--fresh`, `--resume` or `--independent`. |
| `--independent` | off | Start a new run with access only to its own plans, or use with `--resume RUN_ID` to continue an independent run. The proof DAG is still shared. |
| `--make-dependent` | off | With `--resume RUN_ID`, permanently allow an independent run to read shared plans. |
| `--parallel N` | 1 | Run N workers around one shared DAG; each plans, generates candidate lemmas or proves, as the run needs, so the run never makes more than N model calls at once (N × V with `--parallel-verifiers V`). `--mode manual`, when set, takes the place of one of the workers (loop-0). See [Workers and the buffer](#workers-and-the-buffer). |
| `--parallel-verifiers V` | 1 | Run up to V of a proof's verifier checks at once (3, or 4 for a proof resting on a computation): the first rejection ends the check without waiting for the rest, and an acceptance still needs them all. Verifiers that run code share the run's script slots, waiting for a turn. `proofs verify` and `proofs repair` take it too, with `--parallel N` for how many lemmas they work on at once: see [Verify, repair, prune and status](#verify-repair-prune-and-status). |
| `--ctx-budget N` | 65536 | The most one call may take, prompt plus generation, in tokens: each loop's share of the server (a run with `--parallel N` holds up to N × this), and how long a model may think before its trace is compacted. Never sent to the server; each call's `max_tokens` is sized from it. The server's own window (llama.cpp's `-c` per slot, vLLM's `--max-model-len`, SGLang's `--context-length`), where the probe reads it, caps it. Where nothing is read, budgeting above the server's window is caught at once from the server's 400, which names its real limit and the `--ctx-budget` to re-run with. A model in `llm.models` takes a `ctx_budget` field instead (it was `num_ctx`). |
| `--mode {auto,manual}` | `auto` | Automated selection vs. manual menu at the planning step. |
| `--hotkey KEY` | `h` | Toggle auto/manual mid-run (pass `''` to disable both shortcuts). |
| `--menu-hotkey KEY` | `m` | Open the menu once without changing mode (`''` disables just this shortcut). |
| `--comments FILE` | none | [Suggestions for the planner](#comments-private-hints-to-the-planner), reread from a UTF-8 file at every planning step. |
| `--verbose / --no-verbose` | on | Console logging. |
| `--ui {auto,live,plain}` | `auto` | `live` keeps a compact [status board](#the-status-board) on the terminal's alternate screen: the last few log lines and a row per agent; `plain` prints every log line instead, with no board; `--no-verbose` prints neither. `auto` is live on a terminal (with `--verbose` and `rich` installed), plain otherwise. |

### The lemma window and tools

The planner and generator see usable **unreviewed results from the current plan**
first, then full statements of important lemmas, then late results from previous
plans. The planner works through each queue oldest first. The generator sees
newest first and, if space permits, keeps the last five results from the
active plan in view even after a keep decision. `--strategy` selects extras
at the lowest priority. Important IDs and roles remain in the plan even if
statements don't fit. An oversized statement can be skipped without excluding
shorter ones behind it. Unseen results stay pending for a later review.

A lemma's *depth* is the longest citation chain beneath it (0 for a lemma
citing nothing); a *sink* is a lemma no unsuspended lemma cites — nobody has
built on it yet.

| Strategy | Shows |
|---|---|
| `none` (run default) | no supplementary lemmas; a fresh planner can search and look up proved lemmas even with an empty window |
| `recent` | the `--lemmas-all` most recently proved lemmas (anyone's) and the `--my-lemmas` most recently proved of your own, half of `--window-size` (rounded down) each unless given, overlap shown once; recency is the `proved_at` stamp a lemma gets when it is committed or re-proved |
| `random,BETA` | a sample weighted by depth, weight (depth + 1)^(β/(1−β)): β = 0 (the default) is uniform, β = 1 the deepest lemmas |
| `depth,JITTER` | sinks by depth, the same weights with the dial reversed: jitter 0 (the default) is the deepest sinks, jitter 1 any sink, uniformly |
| `breadth` | sinks whose ancestries (every lemma they rest on) overlap least, estimated with MinHash sketches: from the deepest sink, each next the one least like all those chosen; at most half of them sinks citing nothing |
| `relevance` | what the search index finds for the agent's task: the lemma being proved (prover, reviser), the latest plan (planner), the conjecture before the first plan |
| `popular` | the lemmas the most unsuspended lemmas cite |

The other strategies select up to `--window-size` extras; ties go to the
more recent. The planner and generator each choose afresh. Every lemma shown
carries the IDs of the lemmas it cites. The window reports how many other
usable lemmas are available without listing them all.

Agents reach those through two tools, offered whenever the window leaves
lemmas out:

* `search_lemmas` searches every proved lemma by words or phrases from its
  statement, best match first, and finds the lemmas that cite a given
  lemma (`cites`) or that it cites (`cited_by`), newest first unless a
  query ranks them. It returns whole statements with their citations, at
  most `tools.max_search` (5) per call, and pages on with `offset`. Its
  index is SQLite's full-text index (FTS5), held in memory, built in the
  background the first time the tool is offered and kept up to date by
  the run's commits; it is never written to disk. A query's words are
  matched with any of them sufficing and the rarer ones counting for more
  (BM25), and a word found in more than a fifth of all statements is
  dropped from the query, keeping its three rarest words, since it does
  little for the ranking and a great deal for the cost.
* `lookup_lemmas` reads lemmas by id — ids from a `cited_lemmas` list or
  from search results.

Neither returns a suspended lemma, and `search_lemmas` leaves out the
statements already shown in full.

The planner, lemma generator, prover and reviser can also read proofs,
even when every statement fits in the window. Verifiers cannot.

* `lookup_proof(lemma_id)` reads one proof directly from its stream.
* `search_proofs(query, offset=0)` searches **proof text**, across all
  available lemmas regardless of plan. As with statement search, use words,
  `"quoted phrases"` or prefixes like `vacu*`. Results are ranked by BM25,
  up to `tools.max_search_proofs` (3) per page. Pass `next_offset` as
  `offset` to continue. A separate in-memory FTS5 index is built on the
  first proof search, then updated on demand to match the caller's DAG
  snapshot, including repairs that left the statement unchanged.

Both return just the lemma ID and proof. Check the statement in the window
or with `lookup_lemmas` before citing it: a proof may use an argument not
mentioned in the statement, or show that its hypotheses are inconsistent.
Results include as many whole proofs as fit before the reply reserve. Only
if the first won't fit can it be shortened to a prefix, marked
`"truncated": true` with the original `total_characters`.

`search_library` searches the conjecture's [library](#the-library)
rather than the DAG, and is offered whenever the library has an index.

Tools are plug-ins under `proofs/tools/`
(`lookup_lemmas/`, `search_lemmas/`, `lookup_proof/`, `search_proofs/`,
`search_library/`, `plans/`, `run_code/`), listed in a registry in
`proofs/tools/__init__.py`; for every agent call each one decides whether
to offer itself. A tool is a name, a JSON Schema for its arguments, a
handler, a hint (what the prompt tells the model about it) and its own
round limit (`proofs/tools/base.py`). `reason()` runs the loop — at most
`tools.max_rounds` (8) rounds per call unless a tool asks for more,
`tools.max_lookup` (10) lemmas per lookup, `tools.max_search` (5) per
statement search, `tools.max_search_proofs` (3) proofs per proof search
and `tools.max_library` (3) passages per library search (see
[Settings](#settings)) —
using native tool calls where the server supports them and a JSON protocol
otherwise (`--tool-mode`). In both modes, each tool turn carries back the
reasoning the server returned. A refusal specifically naming an unsupported
reasoning field, followed by a successful retry without it, teaches Proofs
to omit it for that model for the rest of the run. Required thinking blocks
are never stripped.

Proofs aims to leave **a quarter of the reasoning model's effective context
window** for thinking and answering after lookups (30,000 tokens in a
120,000-token window). This is a target, not an output cap or a guarantee:
the model can use all the remaining room, including before requesting a tool.
The initial prompt fitter also sets aside up to 16,384 tokens for lookups,
separately from the reply reserve.

If the closed prompt cuts into the reserve, Proofs checks whether shortening
the latest, unsent results can recover space. It counts the whole prompt
where possible, keeps whole lemma statements and passages, and never runs
a tool again to resize its output. If a recount fails, Proofs keeps the
original prompt or a useful result it already measured. It does not replace
all the results with “no room” just to meet the reserve. A fresh prompt
for a fold or continuation can restore more of the original results once
it knows how much space the summary and any partial answer need.

If at least a quarter of the reserve is still missing but there is room
to answer, Proofs tries once to summarise the tool-turn reasoning. It
keeps the original conversation unless the
summary is complete and frees at least 5% of the reserve (1,500 tokens in
the example above). Within the call, a later fold reuses completed work
from that attempt and keeps any unsummarised remainder separate. The log
distinguishes counted from estimated prompts and reports the available
reply tokens, target and any shortfall.

When lookups close, Proofs ends the last tool result with a request to
answer now. Resizing a batch of unsent results also removes their outdated
room estimates. Proofs keeps previously sent messages and tool definitions
unchanged and sets `tool_choice` to `none`. If an OpenAI-compatible server rejects this
or returns an empty reply or another call, Proofs can retry without the
declarations. A successful retry after an explicit refusal, or two such
recoveries after empty replies or late calls, teaches Proofs to withdraw
declarations on closure for that entry. It never changes the prefix of
signed Anthropic thinking.

Where `/apply-template` or `/tokenize` is available, Proofs checks each
kind of tool history on first use with synthetic messages, without running
inference. If a template drops reasoning, Proofs tests `drop_thinking`,
`preserve_thinking` and `enable_thinking` and uses a setting only if it
restores the trace. If replay is known to fail, Proofs prepares a summary
on the `compact` route and reserves space for it on the reasoning model
before sizing the tool results. Multiple calls in one turn share one
summary, attached to the final result. If summarisation
fails, Proofs carries the outstanding work verbatim when it fits, otherwise
returning partial work. This also applies to JSON tools on `api.deepseek.com`,
which ignores reasoning without native declarations. The prompt estimate
counts the checkpoint, not also the ignored fields. Prefer `--tool-mode auto`.
An inconclusive probe leaves replay unchanged: acceptance alone doesn't
prove the server rendered the trace.

If the history won't fit or the server cannot continue it, Proofs sends
the task with the tool results written in and uses the `compact` stage to
summarise the reasoning and prose from the tool turns. Those turns
also count towards the [context-wall rescue](#when-a-call-hits-the-context-wall).

### Code tools (Sage, Python)

With `--tools`, the prover and the reviser may call `run_code`: they write
a script, it runs in a fresh sandboxed process, and they read back its
status, its `RESULT` line and the end of its output. The harness names
each new script (`s1`, `s2`, …), and an agent changes one by passing its
name as `base` with a list of `{old, new}` edits — in place, or as a new
file with `new_file`. There is no REPL: nothing carries over from one run
to the next, so the script on disk is exactly what ran. Every script ends by printing exactly one line
`RESULT: <json>`, and puts what it checks in `assert`s, so exit status 0
means the claim held on what it examined (`agents/coding.md` is the full
contract the agents are given — a shared part and one section per role).
The verifiers get the tool
too, under one rule: a computation may justify a rejection (a
counterexample to a step), never an acceptance.

**Proofs that rest on a computation.** Only an exact, decidable claim may
rest on code. The proof stays prose: it says what the script checks and
why that settles the step, and refers to the script as `[code:<id>]`, the
id `run_code` reported. The prover lists the scripts it relies on in one
more field of its answer, `code_runs`, by that id; the loop reads each
script's last run back from the prover's scratch directory, so the recorded
output is the harness's, never the model's, and sends the proof back before
any verifier sees it when a script is unknown, has changed since it ran,
failed, or a `[code:<id>]` names no cited script. When the verifiers reject
a proof that cited scripts, the next prover attempt is shown them again, to
cite unchanged or edit.
The lemma then stores the computations it cites:

```json
"code": [{"hash": "<sha256 of the script>", "lang": "sage", "produced_output": {"checked": 1000}}]
```

and, when it is committed, the scripts are copied into
`conjectures/NAME/code/<user_id>/<run_id>/<sha256>.sage` and the executions
that produced them recorded in the run's stream
`conjectures/NAME/computations/<user_id>/<run_id>/` (both committed) before
the lemma is written — so who ran a script, in which run and under which
model, is always on record. An execution record is one execution — script,
tool name, version and path, result — and how many times a script was run
is counted when asked. The Merkle hash covers the `code` field: editing a
script, or the result recorded for it, makes the lemma a different proof,
uncertified.

Every verifier sees each cited script and its recorded output, and a
fourth step, `coding_verifier.md`, runs for a proof with computations: it
checks the reduction to the finite check, the script's bounds against it,
that the claim is asserted rather than printed, exact arithmetic, no
`proof=False` or Monte Carlo methods. Nothing is run again for the
verifiers; a script whose bytes on disk no longer match its hash is shown
to them as missing. `proofs verify` works the same way on a stored lemma,
with or without `--tools`.

**Running the scripts again.** `proofs verify DIR --lemma ID --tools sage
--run-code` re-executes the scripts a lemma rests on before its verifiers
read it. It prints every script in full and asks before running anything
— the scripts are other people's code, and the sandbox is a second line of
defence, not the first: read them. Each script must exit 0 and print the
recorded `RESULT`:

* every script reproduces: each execution is recorded in the verifying
  run's computations stream, and the verifiers read the proof as usual;
* one does not (a failed assert, a different `RESULT`): a refutation is
  written, model `exec:<tool> <version>`, its justification saying what the
  script did and what the lemma records — the lemma is suspended until the
  computation is repaired;
* a run hits this machine's limits, a script needs a tool the run was not
  given, or you decline: inconclusive, nothing is recorded either way, and
  the verifiers read the proof as usual.

A refutation from a re-execution can only be answered by a re-execution:
while one counts, `proofs verify` without `--run-code` gives no verdict
rather than let a reading dismiss it, and `proofs repair` on one needs
`--tools` and re-runs the scripts first (re-proving the lemma if they still
do not reproduce). `proofs repair --tools` also lets the re-proving prover
and reviser run code, sandboxed like a run.

`proofs status` lists each lemma's computations: its recorded `RESULT`, and
how many recorded executions reproduced it, with which tools. `proofs
export` adds a Computations
appendix: each script the exported lemmas rest on, verbatim, with its
recorded `RESULT`, its SHA-256 and the tools recorded running it.

**Which tools, at which versions.** The conjecture's maintainer owns a
`flake.nix` beside `conjecture.md` that provides the tools and exports
their versions as `proofsTools`:

```nix
{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python3.withPackages (ps: [ ps.sympy ]);
    in {
      devShells.${system}.default = pkgs.mkShell { packages = [ pkgs.sage python ]; };
      proofsTools = {
        tools = {
          sage.version = pkgs.sage.version;
          python.version = pkgs.python3.version;
          python.packages.sympy = pkgs.python3Packages.sympy.version;
        };
        policy.result_bytes = 65536;   # the most a RESULT line may hold
      };
    };
}
```

`proofs tools lock NAME` writes that object to `tools.lock` with `nix eval`
(which evaluates the flake and runs none of it), and the maintainer commits
both. Everyone else reads only `tools.lock`. Review a flake you pulled
before you `nix develop` it: its `shellHook` runs on your machine, outside
any sandbox. `--tools sage` then needs `sage` on your PATH at the declared
version — from `nix develop conjectures/NAME`, or installed any other way —
and fails naming the problem otherwise. `proofs tools check NAME` reports
on every declared tool and on the sandbox.

**The sandbox.** A run given `--tools` re-launches itself inside
bubblewrap (Linux), in two layers:

* *proofs itself* keeps the network (it must reach the LLM server) but
  sees the filesystem read-only, `$HOME` hidden except its config and its
  own code, and may write only inside the workspace;
* *each script* has no network, an environment built from nothing (no API
  key reaches it), the system's software directories read-only, nothing
  of `$HOME` or the workspace, and one writable work directory. It runs in
  its own session and PID namespace, so killing it kills everything it
  started.

Ctrl-C works as without tools: running scripts are killed, the checkpoint
is written, and re-running the command resumes.

On **macOS** each script runs under `sandbox-exec` instead, with a profile
generated per execution: no network, writes only in its work directory,
`$HOME` unreadable apart from that directory and the tool's own install
prefix. There is no outer layer there — macOS cannot apply a second
sandbox inside a sandboxed process — so proofs itself runs unconfined, and
the scripts, the untrusted part, are confined one by one. Without a PID
namespace a script that leaves its process group (`setsid`) escapes the
kill, and memory is policed as resident size. The macOS backend has not
yet been tested on a Mac. Where neither backend can run,
`--unsandboxed-code` runs scripts with your own permissions — only for code
you would run yourself.

Scripts live, gitignored, in
`conjectures/NAME/scratch/<user_id>/<run_id>/<loop dir>/<agent>/`: each
script beside its last run's stdout, stderr and `<name>.run.json` (tool
version and path, platform, limits, wall time, peak memory, exit status,
`RESULT`, output hashes). A file lives only while its text is in a context
that can edit it: a reviser's and a verifier's go when their call ends, the
prover keeps only the scripts its last result cited from one attempt to the
next, and the loop directory goes when the lemma settles (proved, out of
attempts, or given up). A stopped loop keeps its directory; the checkpoint
names it, so the resumed loop continues in it.

#### Limits

Limits are set in the [settings file](#settings) a command is given with
`--settings`, under their `code.*` keys, over the built-in defaults below;
a `--code-*` flag beats both for one run. `proofs limits --settings FILE`
prints what is in effect and where each value came from.

| Key | Default | Meaning |
| --- | --- | --- |
| `code.timeout` | 600 | Seconds one execution may run. |
| `code.memory` | 8G | Memory one execution's processes may hold, all together. Its private `/tmp` (where its `$HOME` is) is held in memory too, and capped separately at the same size. |
| `code.loops` | 1 | How many loops of one command may run code: `proofs run` gets min(`code.loops`, `--parallel`) [coding loops](#coding-loops); `verify` and `repair` let up to `code.loops` of the N × V verifiers (and re-provers) of their `--parallel N` and `--parallel-verifiers V` run a script at once, the rest waiting their turn. Per command: two commands running at once each get their own. |
| `code.threads` | 1 | Threads one execution is told to use (OpenMP, BLAS, Sage); as many as you pass. |
| `code.max_tasks` | 32 | Processes and threads one execution may have at once: a guard against a runaway fork. It counts threads, so keep it above `code.threads`. |
| `code.output_cap` | 1M | Bytes of output one execution may write. |
| `code.reserve_memory` | 4G | Memory for proofs itself, inside the command's memory cap (below). |

An execution past a limit is killed and the agent is told which limit, so
it can make the computation smaller; a write past the `/tmp` cap fails
with "No space left on device". Where `systemd-run` is available, the
whole sandboxed command also sits in one systemd scope capped at its
coding loops × `code.memory` + `code.reserve_memory`, so a runaway the
watchdog misses is killed by the kernel inside that scope, and nothing
outside it is touched. Proofs does not check that the commands you run at
once fit in the machine's memory together; size `code.loops` and
`code.memory` for what you run. More threads than the machine has only
slows things down, so that is a warning.

### Modes and the hotkey

`--mode auto` runs unattended. `--mode manual` puts you in the driver's seat
at the planning step. You can cross between them mid-run, in either
direction, without restarting:

- Press the hotkey (`h`) during any agent call and the mode flips at the
  next planning step.
- Press `m` to open the menu **once**, even during an agent call. The
  workers keep running. This works before the first plan is ready, too.
  Pressing `m` doesn't change your mode.
- At the menu, `b` (back), Enter or Ctrl-D dismisses a one-time visit
  without changing the run. In persistent manual mode you are still asked
  to pick; use `a` to resume automation.
- Type `m` and Enter to [send a one-time message](#comments-private-hints-to-the-planner),
  `c` to withdraw pending feedback, or `r` to reject the shortlist and
  ask for a review. Global shortcuts are paused while you type.
- Ctrl-C stops the run from anywhere — the menu included — writing the
  checkpoint first; see [Cancelling a run](#cancelling-a-run-ctrl-c-and-resuming).
  At the menu, `q` does the same thing.

`proofs/ui/input.py` explains why the toggle is a keystroke in one place
and a line of input in the other.

### Proving a lemma yourself

At the menu, a number and Enter (or `w` for a lemma you write) means you
supply the proof:

1. **The proof.** Paste it, or type it, then press Enter to submit. A paste
   arrives whole, line breaks and all, because the prompt turns on the
   terminal's bracketed-paste mode. To type a line break, press Alt+Enter or
   Ctrl+J. Shift+Enter also works in terminals that send it differently from
   Enter (kitty, WezTerm, others with the keyboard protocol turned on); most
   send it as Enter, which submits. Backspace and Ctrl+U edit; Ctrl+D on an
   empty proof cancels. Without a terminal (a pipe, or Windows), the proof is
   read line by line and ended by a line holding a single `.`.
2. **The citations**, cited as the prover cites them: lemmas and axioms
   by their ids. Type them on one line separated by commas, e.g.
   `alice/3f9a2c1b4d5e6f70/5e02bd, eoinm/0c1d2e3f4a5b6c7d/c3917f, ref_3`, or paste the
   prover's JSON (`{"cited_lemmas": [...], "cited_axioms": [...]}`).
   An empty line means none. If you paste the prover's whole output object
   (with a `"result"` field) as the proof, its citations are taken from it. A
   citation that does not parse, or that names a lemma that does not exist or
   is suspended, or an axiom not in `axioms.toml`, is reported as an
   error and asked for again; your proof is kept.
3. **Verification.** The three verifiers check your proof exactly as they
   check the prover's, seeing the same things: the statements of what you
   cite and nothing else. If all three accept, the lemma is committed to your
   run's stream under a new id and certified. If one rejects,
   its objection is shown. Nothing is written.

## Sharing a conjecture

A conjecture is shared by putting its [workspace](#workspaces) in a git
repository that everyone pulls from and pushes to: `proofs init`, `git
init`, and commit `.proofs`, `.gitignore` and `conjectures/`. Anyone who
clones the repository has the workspace — the marker is committed — and
needs only their own `proofs config --global user.id`. `proofs` never runs
git itself: you pull before a session and commit and push afterwards. Every
run writes append-only streams of its own, so two users' work never lands
in the same file and a merge is only ever additions.

### Who writes what

| File | Written by | Committed |
| --- | --- | --- |
| `.proofs`, the proofs block of `.gitignore` | `proofs init` | yes |
| `conjecture.md`, `axioms.toml`, `axioms.lock` | the conjecture's maintainer (`proofs axioms lock`/`update` writes the lock) | yes |
| `dags/<user_id>/<run_id>/*.jsonl` | that run: its lemmas, and a repair's reproofs | yes |
| `plans/<user_id>/<run_id>/*.jsonl` | that run: strategies and batches of result associations | yes |
| `certificates/<user_id>/<run_id>/*.jsonl` | that run (`run`, `verify`, `repair`): its acceptances | yes |
| `computations/<user_id>/<run_id>/*.jsonl`, `code/<user_id>/<run_id>/` | that run: its code executions, and the scripts its lemmas rest on | yes |
| `refutations/<user_id>--<run_id>--<hex>--<verifier>--<time>.json` | a stored-proof check (`verify`, `repair`, or a citation recheck); deleted when answered or pruned | yes |
| `checkpoints/<user_id>/<run_id>/`, `checkpoints/workspace.lock` | local checkpoints, run locks and the conjecture's publication lock | no (gitignored) |
| `references/`, `library/`, `comments.md` | each user, locally (`proofs library update` writes `library/`) | no (gitignored) |

Each command reads every run's streams as one DAG. **`proofs run` also
refreshes that DAG while it runs**, lazily: between tasks and proof rounds,
before publishing results, and before the final resolution check, never on
a timer. A change made while every worker is in a model call is picked up
when the first call returns. A second run in the same checkout, a pull, or
`proofs prune` can add, change or remove lemmas and evidence. The workers
see a complete new snapshot together; a call already in progress keeps the
snapshot it was shown. [Plan history](#the-planner-and-the-generator) is
shared separately at planning boundaries. Active plan choices, candidate
buffers, budgets and checkpoints are local. Proofs never fetches
changes from a remote itself.

A refresh checks file metadata, not every lemma. For a growing stream it
checks the old bytes before parsing only the tail. Replaced or deleted
files, forks and external repairs can require recomputing the graph, using
cached records from unchanged files without keeping the proofs in memory.
`verify` and `repair` keep their scheduled work set: they refresh before
re-proving and before writing evidence. A lemma that an outside change
removes, re-proves, re-hashes or forks while the walk runs is skipped with
nothing written for it (in `verify --uncertified` and `repair`, so is what
stands on it), and the walk goes on; the command then exits 3, so run it
again for those. So does a lemma that changes only after the walk settled
it. A change to `conjecture.md` or the axiom inputs stops the
command, since those prompts are fixed.

On systems with `flock`, a local lock under `checkpoints/` coordinates
publication with other writers and prune, never held over a model call.
Git doesn't take this lock. Avoid changing active streams or pulling during
prune; a checkout isn't an atomic edit of the whole conjecture. A malformed
stream stops the command rather than silently dropping evidence.

A lemma's id, `<user_id>/<run_id>/<6 hex digits>`, is drawn by the code
when the candidate is proposed — by the planner, the lemma generator, the
reviser or you at the menu — and drawn again if the run has used it before.
It is unique everywhere without any coordination, since no other run shares
its run id, and the lemma keeps it from proposal to commit.

A stream is never rewritten except by `proofs prune`, so the only merge
conflict a stream can have is a prune on one machine against a run still
appending on another. It is rare, and resolved by hand: keep every record
line both sides have. Until it is, every command stops with the file and
line of the conflict marker rather than guess. The typical cycle:

```sh
git pull
proofs run NAME                                        # prove; writes this run's streams only
proofs verify NAME --lemma alice/3f9a2c1b4d5e6f70/7d1e90 --full     # check someone else's work
git add conjectures/NAME && git commit -m "..." && git push
```

### Streams

A stream file is JSON lines: a header first — the writer's `user.id`,
`user.name`, `user.email` and the run id — then one record per line, each
with a `"type"`. Files are numbered in hex, `000001.jsonl`,
`000002.jsonl`, …, at most 40 MB each; a record is never split between files.
A lemma record holds the lemma's id, statement, proof, the ids it cites
(`cited_lemmas`, `cited_axioms`), its computations, when it was
proved and the model that proved it. A lemma's statement never changes under
its id. `proofs repair` never edits a lemma: for a new proof of the same
statement it appends a **reproof** — the
whole new version under the same id, with `supersedes` naming the version it
replaces by that version's own content hash — to its own run's stream, until
`proofs prune` compacts it (see [Pruning](#pruning)). A proof of a revised
statement is an ordinary new lemma under a new id, and the lemma the repair
started from stays as it was. A
lemma's current version is the version no other version supersedes,
whatever order the lines are in.

More than one such version is a **fork**: two repairs of one version that
raced, or a repair of a version that a prune elsewhere has since deleted,
against the current one. Everyone decides a fork the same way:

- If every version states the same thing (up to whitespace), the lemma is
  valid if any of them is certified, and the current version is a certified
  one (the smaller lemma hash, if several are). Nothing citing the lemma is
  affected, since a citation pins only the statement. `proofs prune` keeps
  the certified version and deletes the rest.
- If the statements differ, the lemma is suspended until a person deletes
  all but one of the versions, and `proofs prune` leaves it alone. Every
  command that loads the DAG says how many such lemmas there are, naming
  one with where its versions are; settle that one and the next load
  names the next.

### Certificates and the Merkle hash

Every lemma has a **Merkle hash** (`proofs/core/merkle.py`). The statement
and the proof are each hashed on their own, whitespace-normalised and raw
(a stream stores them already normalised, so they are hashed as stored),
and the lemma hash is the SHA-256 of `{statement hash, proof hash, the sorted
statement hashes of everything it cites, its computations}`. A cited lemma
contributes the hash of its statement and a cited axiom the hash of its
statement — not their ids, and not a cited lemma's proof. The hash therefore covers exactly
what the verifiers are shown. A new statement for a lemma changes the hash
of every lemma that cites it; a new proof under the same statement changes
only the lemma's own hash. Whether everything beneath a lemma is sound is
[suspension](#suspension)'s question, which walks the whole citation
closure. A citation cycle leaves the lemmas in it, and those citing their way
up to it, with no hash at all.
The computations are each script's hash and the output recorded for it
(see [Code tools](#code-tools-sage-python)). The current Merkle hash is
computed, not read from a lemma record: everyone who has the same files
computes the same hashes.

A **certificate** (`proofs/core/certificates.py`) records an acceptance: one
record in the accepting run's certificate stream holding the lemma's id,
its Merkle hash at the time, the verifier's `user_id`, the model and the date.
`proofs status` shows the current proof's writer and location. A run
writes a certificate whenever all three verifiers accept a proof (all four, for a
proof with computations), the prover's or the operator's. `proofs verify`
writes one for each lemma it accepts. Every acceptance is a record of its
own; `proofs prune` merges duplicates (same lemma, hash, verifier and
model) into the earliest, with a `count`, and `proofs status` sums them. A
certificate is **valid** only while its hash
matches the lemma's current hash, so editing a lemma, or the statement of
anything it cites, quietly invalidates its certificates.

### Citation rechecks in `proofs run`

After a prover's proof passes its own verifiers, and before committing it,
`proofs run` independently samples each distinct **direct lemma citation**.
For base `p` and `d` successful verification rounds for the cited lemma's
**current hash**, the probability is `p^(-d)`. The initial acceptance counts
as one round, not three or four agents. With the default `p=2`, the first
chance is 1/2; after a second acceptance it is 1/4. Set
`"run.citation_recheck_base": 1` in the `--settings` file to always check,
or `-1` to disable new selections. Axioms are not checked and
rechecks do not trigger further sampling. Operator-written proofs,
`proofs verify` and `proofs repair` do not initiate these checks.

Selected lemmas are checked in citation order, including the coding verifier
for a proof with computations (no automatic script re-execution). A rejection
refutes the **cited** lemma. The new proof is still certified and committed,
but suspension propagates to it and all other dependents. If any direct citation
has already become suspended, remaining checks are skipped. Completed outcomes
are published with the commit; recovery reconciles any completed checks
left in the checkpoint before deciding whether the run is settled.

If a verifier gives no verdict (for example, it runs out of tokens), the run
logs the reason and continues with the next citation. The inconclusive check
writes no certificate or refutation and leaves existing certificates intact.
The attempt leaves the checkpoint unchanged, so resuming before the new
proof is committed may repeat the check. An unreachable server is still
retried. The checkpoint keeps the original selection and progress on
interrupted checks; matching IDs on certificates and refutations prevent
counting a check twice after an interruption. Counts are derived in memory
from certificate records, including compacted counts. A full check of
a settling proof's dependencies remains an explicit `proofs verify DIR --lemma ID --full`.

### Refutations

A **refutation** (`proofs/core/refutations.py`) records a rejection by `proofs
verify`, `proofs repair`, or a citation recheck: one file per rejection, holding the lemma's
id and hash, the verifier, the model, the date, the verifier's
justification, and the stream file holding the version it rejects at the time. That path
is historical: use `proofs status` to find the current record after a move.
A rejection of a *proposed* proof inside `proofs run` is feedback to the reviser, not a refutation. A refutation *counts* while its hash
matches the lemma's current hash. When the lemma changes, the refutation
goes stale but is kept, and its justification is shown to the verifiers
the next time the lemma is verified, so a known objection is not
forgotten. A verification that accepts the lemma deletes its refutations;
`proofs prune` deletes those of a lemma it removes, and a stale one once
the lemma's current version has a valid certificate.

### Suspension

A lemma is **suspended** (`proofs/core/suspension.py`) when any of these holds:

- it has no valid certificate;
- it has a refutation that counts;
- its versions state different things (a [fork](#streams) a person has to
  settle);
- it cites a suspended lemma.

Suspension is computed from the in-memory DAG and never stored. A suspended lemma is hidden from the planner and the prover, and the prover may not cite it. The run
does not list them — there may be thousands — but logs one line counting
them by what brings each back, again whenever the counts change:

- **refuted** — a refutation counts: `proofs repair` on its file;
- **uncertified** — no valid certificate and nothing else wrong of its
  own (a run stopped between commit and certificate, or a statement it
  cites changed): `proofs verify DIR --uncertified`;
- **only citing a suspended lemma** — its own certificate stands, so it
  comes back with what it cites;
- **citing a lemma or axiom that is not there** — pruned, not pulled,
  or retired from `axioms.toml`;
- **forked with different statements**, or **on a citation cycle** — a
  person settles these.

`verify`, `repair` and `status` still load suspended lemmas, since
verification is how they come back. Alternating `proofs verify DIR
--uncertified` with `proofs repair --all DIR` brings back everything the
first three kinds hold, as far as the proofs allow.

### Verify, repair, prune and status

- **`proofs verify DIR --lemma ID [--full]`** runs the three verifier checks
  on a lemma's stored proof. With `--full`, everything the lemma cites is
  verified first, in dependency order, and the first rejection stops the
  run. An acceptance writes a certificate and deletes the lemma's
  refutations; a rejection writes a refutation. Exit code 0 means every
  lemma was accepted, 1 means one was rejected, and 3 means a verifier gave
  no verdict (the server failed). Nothing is written in that last case, so
  an outage never suspends anything.
- **`proofs verify DIR --lemma ID --full --repair`** checks the same proof but
  **can write new proofs**. For a final audit, name the lemma that settles
  the conjecture. For example, with your usual model settings:

  ```bash
  proofs verify parity --lemma alice/3f9a2c1b4d5e6f70/7d1e90 --full --repair \
      --parallel 4 --parallel-verifiers 3 --max-proof-attempts 5
  ```

  On a rejection, the verifiers reconsider the stored proof with the
  objection in front of them. An acceptance dismisses the objection without
  rewriting the proof. A second rejection starts the same re-proof loop as
  `proofs repair`, with the same prover limits and lemma-window flags. If
  only a revised statement can be proved, the audit re-works the affected
  proofs **within the target's dependencies**, not unrelated lemmas that
  also cite the old one. It checks any newly introduced dependencies before
  continuing up that branch. If a repair cites another branch still under
  review, the audit holds the verified proof until that branch settles.
  A new proof of the same cited statement needs no repeat check of the
  repair; a revised statement sends it back for re-work. Unchanged checks
  are reused across scheduling passes, not across command invocations.

  Exit 0 requires the **original target** and every proof it finally relies
  on to have passed in this run and still stand. A revised statement of
  the target is not success. An unsuccessful repair or a missing citation
  blocks that branch; independent branches continue (exit 1). A missing
  verdict on a stored proof stops the audit without treating it as a
  rejection (exit 3); an outside change that invalidates the audit also
  gives exit 3. Completed checks and repairs stay on disk.
- **`proofs verify DIR --uncertified`** brings back, from the roots up, the
  suspended lemmas only a verification stands between and the DAG. It
  walks the uncertified lemmas in dependency order and verifies each one;
  a lemma suspended only for what it cites is not verified, since its own
  certificate stands. A lemma citing one that stays suspended — refuted,
  forked, on a cycle, citing what is not there, or rejected in this run —
  is skipped, and so is everything above it. A rejection writes a
  refutation, for `proofs repair`, and the walk goes on; a missing verdict
  stops it. The log has a line per lemma verified and counts otherwise,
  and the exit code is 0 when nothing was rejected, 1 when something was,
  and 3 on a missing verdict.
- **`proofs repair DIR --lemma ID`** first re-verifies the lemma, with its
  refutations in front of the verifiers. If the proof is accepted, the
  refutations are dismissed and the repair stops.
  Otherwise the lemma is re-proved through the same prover, verifier and
  reviser loop as `proofs run`, the prover first shown the stored proof and
  the rejection. In both `repair` and `verify --full --repair`, verifiers
  checking a proposed proof see only objections matching its hash. Repeating
  a rejected argument brings its objections back; changing the argument
  leaves them behind.

  The reviser may keep the statement, revise it, or replace it with a
  new lemma, but a statement never changes under an id: a proof
  of the lemma's own statement is committed as a reproof under its id, in
  the repair's own run stream, and leaves every dependent's certificate
  valid; a proof of any other statement is committed as an ordinary new
  lemma under a new id, and the repaired lemma stays as it was, refuted.
  Nothing records the new lemma as replacing it: a later repair of the
  same lemma may prove yet another statement.

  The lemmas citing a lemma the repair could prove only under a revised
  statement are left standing on one that no longer stands, so the repair
  then walks the lemmas above it, each once everything it cites there is
  settled, and **re-works** each one citing such a lemma (and only those).
  The reviser goes first: shown the stored proof, why the lemma it cites no
  longer stands and the lemma proved in its place, it decides whether the
  proof needs the old lemma at all, whether the new one can stand in for
  it, or whether the proof or the statement has to change (to take on a
  hypothesis the new lemma added, say). The loop then goes on as any
  re-proof does, committing the same way. A re-worked lemma that keeps its
  statement ends the climb on its branch; one proved only under a revised
  statement is itself left behind, and the climb goes on through the lemmas
  citing it — up to the lemma that settles the conjecture, whose revised
  statement no longer settles it (the log says so). One that cannot be
  re-proved stays suspended, and so does everything above it. A lemma above
  that also cites another lemma that stays suspended (another refuted one,
  say: `--all` repairs those together; or one already uncertified, for
  `proofs verify --uncertified`) is skipped.
  Repair refuses a
  [forked](#streams) lemma, the one named or one the walk reaches, since a
  reproof would supersede only one of its versions: if one of them is
  certified, `proofs prune` resolves the fork; otherwise delete all but one
  version by hand (the message names where they are), then repair.
  A *dangling* lemma — its proof cites a lemma or axiom that is not there,
  as after `proofs prune` removes something it cites — is not
  re-verified (no verifier can check a step against a statement it is not
  shown): it goes straight to the re-proof, the prover told which results
  are missing. If what it cites is only not pulled yet, pull instead: the
  re-proof replaces its proof.
- **`proofs repair DIR --all`** repairs every lemma a refutation counts
  against, each as above, cited lemmas first, and re-works the lemmas
  above them in the same walk: a lemma citing two refuted lemmas is
  looked at once, after both, with what was proved in their place. A
  refuted lemma citing one the walk could prove only under a revised
  statement is re-worked against the new lemma, with its own refutation
  shown too, rather than re-verified. A lemma left behind by a revision
  stays refuted, so the next `--all` repairs it again. The refuted
  lemmas are read once, at the start, and every lemma is tried at most
  once: one rejected again keeps its new refutation for the next run. A
  refuted lemma citing one that stays
  suspended — forked, on a cycle, citing what is not there, uncertified, or
  one this run could not repair — is skipped, and so is everything above
  it; so is one refuted by a re-execution, without `--tools`. A missing
  verdict stops the run. The log ends with counts (repaired, failed,
  skipped, not reached) and the suspension line; the exit code is 0 when
  nothing failed, 1 when a lemma could not be re-proved, 3 on a missing
  verdict. With **`--dangling`** it also re-proves every dangling lemma, as
  `--lemma` would, in the same walk. Opt-in, since a result that is only
  not pulled yet reads as missing too.
- **Parallelism.** `proofs verify` and `proofs repair` take the same two
  flags as `proofs run`. `--parallel N` works on up to N lemmas of a walk
  at once (`verify --full`, `verify --uncertified`, and the refuted lemmas
  and the lemmas above them in a repair); `--parallel-verifiers V` runs up
  to V of one lemma's verifier checks at once, so up to N × V verifier
  calls may be in flight. A lemma starts only once every lemma it cites in
  the walk is settled. Two workers never work on the same lemma at once.
  A stop — a rejection under `--full` without `--repair`, a missing
  verdict — starts nothing new and lets the lemmas in flight finish;
  Ctrl-C abandons them (a commit in progress finishes first). With N > 1
  each worker has a row on the
  [status board](#the-status-board) (`--ui plain`: its log lines are
  prefixed with its name, `[worker-2]`), and `--run-code` still asks about
  one lemma's scripts at a time, with the board off while they are shown.
- **Comments.** `proofs verify` and `proofs repair` take
  **`--comments TEXT`**, a note for the agents, e.g.
  `proofs verify DIR --lemma 102000 --comments "Check line 4 of the proof closely"`.
  It goes to the verifiers of the lemma named on the command line, and in a
  repair to the prover, reviser and verifiers of its re-proof too; not to
  the lemmas `--full` adds or a repair re-checks above it. With
  `--uncertified` or `--all` it goes to every lemma. The agents are told it
  points them at what to check and is not evidence; certificates and
  refutations do not record it. Unlike `proofs run --comments FILE`,
  these commands take text, not a file path.
- **`proofs status DIR --lemma ID`** lists, for the lemma and everything it
  cites, each lemma's current hash, the stream file of its current version,
  its valid certificates with how many times each was issued, and whether
  it is suspended; then whether the conjecture is settled. It writes
  nothing.

### Pruning

The streams only grow; **`proofs prune DIR [--with-dependents]`** is their
garbage collector. A lemma whose refutation still counts — the proof in the
files is the one a verification rejected, and no repair has replaced it — is
removed: every record of it (original and reproofs), every certificate of
it, and its refutation files. The lemmas citing it stay, suspended: those
citing it directly are dangling, and `proofs repair DIR --all --dangling`
(or `--lemma ID`, one at a time) re-proves them without it, the lemmas
above coming back with them; `--with-dependents` removes them too,
transitively (including the citers of a lemma an earlier prune removed).
Prune also shrinks the streams. A repaired lemma's current version is
rewritten in place, in the same file, as a plain lemma record — the file's
header still says who repaired it — and every other version of it (the
original, earlier reproofs, the losers of a fork) is deleted — a fork only
once the version it keeps is certified, and never one whose versions state
different things. Every certificate whose hash is not its lemma's current
hash is deleted, and duplicate certificates are merged into the earliest
with a `count`. A refutation that no longer counts is deleted once the
lemma's current version has a valid certificate. The computations and scripts are left alone. A stream a run on this machine is
still writing to is never rewritten: a lemma with a record in one is neither
removed nor compacted until the next prune. Prune also clears scratch — everything except a live run's, and
the code directories an interrupted run's checkpoint will resume in — and
the run directories with nothing to resume.

Prune reports counts, not lemma ids, since one prune can touch tens of
thousands of lemmas: how many it removed and why, compacted, kept for a
live run or for the next prune, and left alone as forks (naming one).

## Workers and the buffer

`proofs run` runs N workers concurrently (`--parallel N`, 1 by default),
and N is every model call the run makes at once: there is no separate planner or generator thread.
Between lemmas, each worker takes the most urgent task there is:

1. **plan** — write the shared strategy, when one is due and no other
   worker is writing it;
2. **generate** — write a batch of candidate lemmas into the buffer, when
   it runs low;
3. **prove** — claim the oldest lemma in the buffer and run the proof engine
   on it — prover, the three verifiers, reviser — then go back for the next
   task.

Every worker reads and writes the same DAG.

```sh
proofs run conjectures/algebra_example --parallel 2
proofs run conjectures/algebra_example --parallel 3 --mode manual
```

With the default N=1, one worker plans, generates and proves in turn. It
keeps one candidate in reserve in the buffer, so a generator call that
comes back empty, and waits for its retry, does not hold up proving. The
loops never work on the same lemma — the buffer below makes that
impossible — a worker that has spent its budget stops on its own (the others
take the planning and generating from there), and the run ends when the
last worker out stops.

### Coding loops

With `--tools`, the first `code.loops` loops of a run (see
[Limits](#limits)) may run code: `--parallel 3` with `code.loops` 2 gets
two **coding loops** (loop-0 and loop-1) and one loop without code, whose
prover, reviser and verifiers are never offered `run_code`. `--code-loops`
sets it for one command. Each command counts its own coding loops: two
runs started at once with `code.loops` 2 run up to four scripts between
them.

The lemma generator is told how many coding loops there are, and may mark
a candidate `"computation": true` when proving it needs a computer search
or an exact finite check. Only a coding loop claims a marked lemma — and a
coding loop takes marked lemmas before any other — while a loop without
code never does. At most one marked lemma per coding loop sits in the
buffer at a time; one marked beyond that is discarded, as any candidate
without a slot is, so marked lemmas never crowd out the loops that cannot
prove them. When a loop without code asks for a batch while marked lemmas
are waiting, the generator is asked to prefer lemmas any loop can prove.

### The shared possible-lemma list

The loops do not take lemmas from the planner directly. Between them sits a
fixed buffer — the possible-lemma list — of **N+2k slots**: room for the N
claimed lemmas and two batches, one being used up while the next is written.
k is the most candidates one generator call is asked for, set by the
context window: 4 at 64K, two more for each doubling and two fewer for each
halving (2 at 32K, 6 at 128K), at least 1 and at most N — so a single
worker writes one candidate per call, into a buffer of three slots. A few candidates
per call leave the generator room to think about and search for each one.

A generate task reserves its slots before it calls the model, so generators
running at once never ask for more than the buffer can take; a call that
fails gives its reservation back. A worker starts one when its **stock** —
the unclaimed lemmas it could claim plus the reserved slots — falls to k (a
loop without code does not count the lemmas marked for computation, so it
restocks even while marked lemmas wait for the coding loops), so that a batch is
still there to prove while the next is written; and also while the stock is
short of the workers waiting with nothing to claim. The second rule is what
runs several generators at once: at the start of a run, and after a failed
call, when the buffer would otherwise run dry. A generator running beside
others is pointed at a plan priority of its own, so their batches overlap
less. Each candidate is given its own new id by the code.

The buffer is a queue. An unattended loop claims the oldest unclaimed lemma —
first in, first out, by arrival order — and the claim is made under lock, so
two loops never work on one id. A claim released by a crashed loop keeps its
place in the queue. A
claimed lemma keeps its slot until it is settled — proved or given up after
`run.max_proof_attempts` rounds — or the operator proves it from the menu.

A loop keeps the id it claimed until the lemma is settled, even when the
reviser revises the statement or replaces it with a new lemma; the slot
keeps the statement that was claimed, and the generator is also shown what
each loop is proving now, so it does not propose it again. Every id is
drawn once, so two loops never commit under one.

### The planner and the generator

- **Planner** (`proofs/agents/planner.md`) sets direction, not
  lemmas: a strategy summary and an ordered list of priorities — which gaps
  in the DAG to close next, and why. It reads the current strategy and new
  results, then either keeps it (`keep_current_plan`), adopts a previous
  one (`select_plan`), or writes a new one (`write_plan`). A new root has
  no parents; updates, branches and combinations name the hashes of the
  immediate strategies they build on. Plans are suggestions, not proof evidence.
- **Generator** (`proofs/agents/lemma_generator.md`) turns the
  plan into concrete candidate lemmas, k at most per call. It sees the
  conjecture, the plan, the lemma window of the DAG — chosen afresh on every
  call, so it takes in the lemmas proved since the plan (searching and
  looking up the rest) — the buffer's current contents, and the reject
  list, so it never restates a lemma the loops already have, hold, or
  failed.

**What triggers a review?** Start without a plan, request one at the manual
menu, lose an important lemma (suspension or removal), encounter a newly
active obstruction on the current plan, or commit
`run.replan_every` (default 5) results from the active plan in this run.
`-1` disables the last trigger only. Candidates keep their originating plan,
even across revisions, replans and restarts. Buffered work, generators already
running and in-flight proofs continue. Late commits from another plan don't
advance the active plan's counter. A successful review acknowledges only the
results included in its prompt. Results completed during reasoning count
toward the next review. Omitted statements don't repeatedly trigger reviews:
they stay pending unless pruned, and suspended ones can be shown again if
reinstated. Selecting a historical plan with unavailable important lemmas
requests reassessment rather than forbidding the strategy.

**What if the planner gives an unusable answer?** A rejected decision publishes
nothing. The next prompt explains the error and lists any unanswered obstruction
IDs. After three rejected decisions, workers keep using the current plan but
automatic retries pause until the proof DAG changes or you request a review.
Buffer changes and rejected lemmas don't release the pause. The review remains
pending; the retry count and error message are local to this invocation.
If there's no initial plan and no work left that could change the DAG, the
run stops with an error rather than waiting indefinitely. Resume to try again.

**Obstructions and challenges.** A conditional result can be true precisely
because its hypotheses are impossible. The planner can record this against
an existing plan, even while switching to another one. An obstruction gives
the plan ID, an explanation of what rules the strategy out, and at least one
available supporting lemma ID and its role. The planner can
infer the problem from the proof itself. A challenge explains why a particular
obstruction may be mistaken; a purely logical criticism needs no lemma.
Neither is mathematical evidence or a ban on exploring a strategy.

Any successful planner action can include `obstructions` and `challenges` in
its final answer. They are separate, immutable records in the run's `plans/`
stream, not changes to the plan or its ID. The system records each support's
statement hash, and its proof hash if the planner specified `uses_proof: true`.
Invalid or stale notes are skipped individually, never silently rebound to a
new version. Cancelled and superseded reviews publish no notes.

- A note is **inactive** if any support disappears, is suspended or changes
  the text it depends on. Otherwise an obstruction is **disputed** while any
  applicable challenge exists, **active** otherwise.
- A plan is **obstructed** by an active direct obstruction. **Ancestor
  obstructed** warns that a parent strategy further up the graph has one;
  a branch may no longer require that hypothesis. Otherwise the plan is **open**.
- To keep a strategy, the planner must answer each active direct obstruction
  shown in the review. Re-selecting or rewriting the identical plan is still
  a continuation. Adopting another plan requires answering all its active
  direct obstructions. Each answer must be either a valid challenge or an
  `obstruction_responses` entry with the `obstruction_id` and a nonempty
  `explanation` of why continuing makes sense. The latter is just for this
  decision: it neither disputes the obstruction nor publishes a note.
- A missing answer rejects the decision before publication. When keeping
  a plan, the planner also acknowledges any new obstructions it publishes
  against that plan. They stay active without immediately triggering another
  review. Concurrent or omitted warnings still need review. Acknowledgements
  survive restarts. If a warning stops applying and later becomes active
  again, it warrants another review. Ancestor warnings are advisory only.

The lemma generator gets the strategy and progress, not the planner's
obstruction and challenge notes. Workers use the last planning snapshot
when choosing tasks. Changes to supporting lemmas can trigger reviews
without reading `plans/`. Changes only to another run's plan streams are
seen at the next review, installation or restart, not on every task.

**What is shared?** Commit `plans/` alongside `dags/`. The planner can use
`list_plans` (recent or by ancestry), `search_plans` (including annotations)
and `lookup_plan` (including paged notes, challenges and their current status).
Plan IDs hash the strategy and its parents, not timestamps, authors or results.
If Bob adopts Alice's plan, his results are appended to **Bob's** plan stream,
grouped by plan ID at review or clean shutdown, including a controlled Ctrl-C
once commits have finished. Lookup combines accessible streams. Corrupt or
unsupported external plan records are skipped with a warning; damage to the
run's own stream or a missing active plan requires repair. These exceptions
apply only to planning notes, never evidence. No result association changes
a lemma, proof hash or certificate.
A published strategy can reflect private suggestions from `--comments` or
menu messages; review plan streams before sharing them.

```bash
proofs run example --plan FULL_HASH  # new run; use the full hash logged on adoption
proofs run example --independent     # new run; only its own plan history is visible
proofs run example --resume RUN_ID --independent
proofs run example --resume RUN_ID --make-dependent  # irreversible for this run
```

Independent runs still share all proved mathematics and publish their own
plans. Ordinary runs can consult those plans but don't automatically adopt
them. If auto-resume finds an independent checkpoint, explicitly resume it
with one of the flags above or use `--fresh` for a separate ordinary run.

Planning is kept rare on purpose: a plan steers many lemmas, and the
generator, which sees the current DAG on every call, keeps a slightly old
plan useful. A plan or generator call that comes back with nothing usable is
tried again 10 seconds later; one whose prompt does not fit the context
window is tried again once what it is built from has changed.

### Budgets

Each loop gets the full `--max-iterations` budget, spent one iteration per
lemma claimed. Resuming an in-flight lemma after a restart does not spend a
new one — the iteration was already spent when the lemma was claimed — and a
loop that dies holding a lemma still finishes it, budget or no. Failed
attempts go to one shared reject list that the planner and the generator
both read, so a route one loop found dead is dead for the whole
run.

### Manual mode and the hotkey

`--mode manual` takes the place of **loop-0**: the operator sits at loop-0's
menu while loops 1..N-1 run unattended (with the default single worker,
loop-0 is the whole run). The menu shows the shared buffer — each lemma
marked with the loop that has claimed it — and from it you can prove a
lemma yourself (the verifiers
check it before it goes into the shared DAG), send one through the proving
pipeline, write your own, or request a review. Loop-0 still takes plan and
generate tasks like any other worker between its lemmas. Use `h` to toggle
this mode, or `a` at the menu to resume automation.

The `m` shortcut opens the same menu for one action without waiting for
loop-0. After that action you stay in the mode you were in, unless you
explicitly change it. Proofs and verification go to an available worker,
not an extra model slot. A candidate another worker has already claimed or
finished is no longer selectable. In either menu, `q` stops the whole run;
in-flight lemmas go into the checkpoint and resume next time.

An explicit shortcut overrides a conflicting default with a warning. For
example, `--hotkey m` makes `m` toggle modes and disables the default menu
shortcut. Use `--hotkey m --menu-hotkey k` to keep both actions available.
Assigning the same key to both flags explicitly is an error.

### Checkpointing and resuming

A run writes a **version-3**, Git-ignored checkpoint in its run's directory:
one slot per loop, each holding that loop's iteration budget and its lemma
in flight (or none) at the step it reached, plus the shared reject list,
the active plan ID, visibility, review counter, pending review request,
unreviewed and unpublished results, and
the buffer — the waiting candidates, their originating plans and which loop
has claimed each. Workers update one shared snapshot in memory. The first
pending change starts a `run.checkpoint_interval` timer (default 60 seconds);
later changes do not reset it. When it expires, the main thread writes the
whole run atomically, even if all workers are waiting for model replies.
An idle run does not rewrite the file. Version-2 checkpoints are read on
upgrade: the old strategy provides local context for the first review and
is not automatically committed. No workspace migration is needed.

Resume with the same `--parallel N` to keep loop budgets, claims and
in-flight steps. Changing the worker count resets loop slots but preserves
run-level planning state. The
rest of [Cancelling a run (Ctrl-C) and resuming](#cancelling-a-run-ctrl-c-and-resuming)
holds unchanged.

## Project layout

This repository holds the program only; conjectures live in a
[workspace](#workspaces), a separate directory that `proofs init` lays
out wherever you choose. The repository:

```
proofs/
  agents/              # the agent prompts, installed with the package
    planner.md  lemma_generator.md               # the plan, and candidate lemmas from it
    prover.md  verifier_1/2/3.md  reviser.md     # one reviser for rejects, overflows and results reported not proved
    library.md                                   # the librarian: context and keywords for library passages
    coding.md                                    # the run_code contract, shown with --tools
    coding_verifier.md                           # the fourth check, for proofs with computations
  cli/
    main.py            # the `proofs` command: subcommands and argument validation
    flags.py           # flags shared by run and repair (lemma window, tool mode)
  core/                # the engine: the DAG, its hashes and validity records, the run
    context.py         # the Context every part of a command is handed (no module globals)
    startup.py         # proofs run: flags, the backend, the run, then the workers
    streams.py         # the append-only JSONL streams: writing, reading, rewriting (prune)
    dag.py             # building the DAG from every run's streams, committing lemmas to yours
    refresh.py         # file index, incremental refresh and publication of shared snapshots
    checkpoint.py      # runs (ids, locks) and their checkpoints
    interrupts.py      # Ctrl-C: commit sections, the checkpoint on the way out
    cancel.py          # cancellation scopes: how a stop reaches the calls, waits and scripts in flight
    merkle.py          # the Merkle hash of every lemma
    citations.py       # who cites each lemma, each lemma's depth, ancestry sketches
    certificates.py    # certificate records: recording, validity, counting
    refutations.py     # refutation files: recording, loading, dismissal
    suspension.py      # which lemmas are not to be built on, computed from the files
    resolution.py      # whether the conjecture is settled, computed from the files
    prune.py, status.py  # proofs prune, proofs status
    migrate.py         # proofs migrate: the command (format 2 to 3)
    migrate_axioms.py  # proofs migrate: format 2's references.md to axioms (format 3)
    locking.py         # run and conjecture publication locks
  workspace/
    config.py          # the user's global config (~/.config/proofs/config): user.id, user.name, user.email
    settings.py        # the run's settings: defaults, the --settings file, flags (run.*, tools.*, llm.*)
    layout.py          # the workspace (init, root discovery, the .gitignore block), per-conjecture directories, prompt resolution
  planning/            # immutable strategy DAG and local planning state
    records.py         # versioned plan content and hashes
    graph.py           # plan search, traversal and result associations
    storage.py         # run-owned append-only streams
    state.py           # review snapshots and pending results
    decisions.py       # validation of write, keep and select
  loops/               # everything that calls a model
    reasoning.py       # reason() and extract(): one model call, the context-wall rescue
    models.py          # the models a command talks to: routing built, probed, attached
    json_repair.py     # reclaiming JSON from a reply that is not clean JSON
    prompts.py         # prompt assembly: the lemma window, the agents' views, fitting the window
    strategies.py      # --strategy: which proved lemmas the agents are shown, and when
    schemas.py         # response schemas
    proof.py           # the proof loop: prover -> verifiers -> reviser
    verifiers.py       # one verification step
    parallel.py        # the run: buffer, scheduler, N workers
    schedule.py        # verify / repair --parallel: the walk's lemma scheduler
    manual.py          # manual mode: the menu, the operator's own proof
    mode.py            # the auto/manual toggle
    verify.py, repair.py  # proofs verify, proofs repair
    audit.py              # proofs verify --full --repair
  validity/            # the rules of verification: plain data in, decisions out
    steps.py           # what verification consists of
    verdicts.py        # reading a verdict, what it records, the re-execution policy
    citations.py       # checking a proof's citations
  llm/
    __init__.py        # connect(): make and probe a backend, settle its context window
    anthropic.py       # the Anthropic Messages API transport
    routing.py         # model routing: llm.models / llm.routes, which model serves each role
    base.py            # the Backend interface the loops call, the types and errors that cross it
    openai_compat.py   # the OpenAI-compatible transport (llama.cpp or a hosted API)
    transport.py       # the shared HTTP layer: pooled, streamed, cancellable; error classes
    limits.py          # each entry's rpm/tpm/concurrency; a deployment's shared cooldown and breaker
  tools/
    __init__.py        # the registry: which tools an agent call is offered
    base.py            # Tool, ToolSet and the two tool-calling protocols
    plans/             # list_plans, search_plans and lookup_plan (planner only)
    lookup_lemmas/     # reading a proved lemma by id
    search_lemmas/     # finding proved lemmas by words or citations; index.py, shared FTS5 machinery
    lookup_proof/      # reading one proof by lemma id
    search_proofs/     # finding arguments in proof text across the DAG
    search_library/    # searching the library's passages (never offered to verifiers)
    run_code/
      tool.py          # the run_code tool
      setup.py         # --tools: checking tools and limits, the sandbox relaunch
      codetools.py     # the code tools (sage, python), tools.lock, finding them on PATH
      limits.py        # code limits: defaults, the per-machine files, the memory check
      sandbox.py       # bubblewrap: the outer sandbox around proofs, the inner one per script
      execution.py     # running one script: its files, watchdog, RESULT
      files.py         # each agent's scripts: names, edits, citing by script id, the carry-over
      computations.py  # computations in the DAG: code/, computations/, what verifiers see
  axioms/
    __init__.py        # axioms.toml and axioms.lock: reading, checking, the budget
    command.py         # proofs axioms lock | update
  library/
    __init__.py        # the library's index (SQLite FTS5 on disk) and its search
    chunking.py        # cutting a source into passages
    contents.py        # library/CONTENTS.md, the generated table of contents
    command.py         # proofs library update | build | remove | search | status
  export/
    latex.py           # the LaTeX export
    graph.py           # the citation graph's layout: rows, order, sizes, colours
    html.py            # the interactive graph: one self-contained page
    png.py             # the static image of the graph (matplotlib)
    page/              # the interactive page's script and stylesheet
    vendor/katex/      # KaTeX (MIT; fonts OFL), inlined into the page
    command.py         # proofs export
  ui/
    plain.py           # line-by-line output
    live.py            # the live terminal block (rich): the status board, on the alternate screen
    status.py          # the status board: what each agent is doing
    input.py           # terminal input: the hotkey, the manual menu's readers
pyproject.toml             # the package and the `proofs` console script
flake.nix                  # Nix dev shell, package and app (`nix run .`)
```

A workspace, as `proofs init` and `proofs new` lay it out:

```
.proofs                # the workspace marker (format = 3)
.gitignore             # your own rules, plus the proofs block proofs init writes
conjectures/
  algebra_example/
    conjecture.md          # required: the statement
    dags/<user_id>/<run_id>/000001.jsonl          # committed: each run's lemmas and reproofs
    plans/<user_id>/<run_id>/000001.jsonl         # committed: strategies and result IDs
    certificates/<user_id>/<run_id>/000001.jsonl  # committed: each run's acceptances
    checkpoints/<user_id>/<run_id>/  # gitignored: each run's checkpoint and lock
    refutations/           # committed: one file per rejection by verify or repair (created on first write)
    references/            # gitignored: this machine's source material (the library, not citable)
    library/               # gitignored: the library's index (index.sqlite) and its CONTENTS.md
    axioms.toml            # committed: the results proofs may cite without proving
    axioms.lock            # committed with it: what proofs axioms lock/update pinned
    comments.md            # gitignored; only used if you pass its path with --comments
    flake.nix, flake.lock  # optional, committed: the maintainer's code tools
    tools.lock             # committed with them: the tools and versions runs may use
    scratch/<user_id>/<run_id>/  # gitignored: the scripts of a run's live proof loops, one directory per agent
    code/<user_id>/<run_id>/       # committed: the scripts that proofs rest on, named by hash
    computations/<user_id>/<run_id>/000001.jsonl  # committed: each run's executions of them
```

### Workspaces

A workspace is a directory holding a `.proofs` marker and a `conjectures/`
directory. `proofs init [DIR]` makes one (`DIR` defaults to the current
directory, and is created if it is not there):

- it creates `DIR/conjectures/`;
- it writes `DIR/.proofs`, which records the layout version, `format = 3`;
- it writes the proofs block of `DIR/.gitignore`: the rules that keep each
  user's local files — `references/`, `library/`, `comments.md`, checkpoints, lock and
  temp files, `.env` — out of git. The block sits between
  `# >>> proofs >>>` and `# <<< proofs <<<`; an existing block is replaced
  in place, a `.gitignore` without one has it appended, and lines outside
  it are never touched, so keep your own rules outside the markers. The
  rules live in one place, `GITIGNORE_RULES` in `workspace/layout.py`, so
  re-running `proofs init` brings a workspace's block up to date.

Re-running `proofs init` is safe: an existing marker, limits file and
conjectures are left alone, and only the block is rewritten. Run inside an
existing workspace — in a subfolder, or in its `conjectures/` — it refuses,
since a nested workspace is almost certainly a mistake. Outside a git
repository it says so, with a hint to run `git init` to share the
workspace.

Every other command finds the workspace by walking up from the current
directory to the first folder with a `.proofs`, as git finds `.git`, so a
bare conjecture name works from anywhere inside it. Outside a workspace:

- `proofs new` stops with `not in a proofs workspace; run proofs init`;
- `run`, `parse`, `prune`, `verify`, `repair`, `status` and `export` keep
  working given an explicit path to a conjecture or refutation,
  and give the same error for a bare name;
- `proofs config` is unaffected: the config is per user, not per workspace.

A directory laid out before workspaces — a `./conjectures/` with no
`.proofs` above it — is still used as the root when commands are run from
it, with a warning to run `proofs init` there.

### Migrating an older workspace

Every command refuses a workspace in an older format and says to run
**`proofs migrate [DIR]`**, where `DIR` is the workspace root. Stop any run
on it first (a run live on this machine stops the migration before anything
is written), commit your work, migrate, then review the result (`git
status`) and commit it. A stopped run resumes from its checkpoint as
before. The conversion below runs on each conjecture that needs it.

#### Format 2 to 3: references to axioms

Format 2 kept the citable results in `references.md`, written by the old
`proofs parse`, and a lemma cited them in `cited_references`.

- The references some lemma version cites become the axioms in
  `axioms.toml`, under the same ids (`ref_N`), their statements copied
  verbatim. A citation is hashed by its statement's text, so every lemma
  hash, certificate and refutation is unchanged.
- The rest are written to `references/migrated_references.md`, readable,
  and recorded in `axioms.lock` as retired with their statements' hashes:
  copy one back into `axioms.toml` unchanged and `proofs axioms lock`
  restores it under its old id.
- Every lemma record's `cited_references` becomes `cited_axioms`, in place,
  in every run's stream, and so does every such key in this machine's
  checkpoints.
- A version hash covers the citation lists under their field names, so
  every version hash changes; every reproof's `supersedes`, which names the
  version it replaces by that hash, is rewritten to the new hash of the
  same version.
- Nothing is written until the DAG the new files would make has been built
  in memory and found identical to the old one (each lemma's current
  version, hashes, forks, suspensions); after the rewrite it is read back and checked again before
  `references.md` is deleted.

#### Format 1

Format 1 (one file per user and kind: `dags/<user_id>_dag.json`,
`certificates/<user_id>.jsonl`, `runs/`) is no longer converted by this
version: every command refuses it, and so does `proofs migrate`. Convert
the workspace with proofs as of commit `3a912fd` first (`git checkout 3a912fd`; its `proofs migrate` takes format 1
to 3), then use this version.

### Conjectures and the shared DAG

`DIR` names a conjecture directory: a name under the workspace root's `conjectures/`, or a path
to one, holding a `conjecture.md`. Every run's lemmas live in its own
stream, `dags/<user_id>/<run_id>/`, and every command builds the complete
DAG from all of them (see [Streams](#streams)). Point a second user, or a
second model, at a conjecture already under way and it continues from the
lemmas already proved: a lemma proved by a 27B model and certified is no
less proved when a 122B model arrives. The cost is that this is
collaboration, not a controlled comparison — results are entangled from the
first shared lemma.

A lemma record stores exactly:

| Field | Meaning |
| --- | --- |
| `type` | `"lemma"`, or `"reproof"` for a version written by `proofs repair`. |
| `id` | The lemma's id, `<user_id>/<run_id>/<6 hex digits>`: the run that proposed it, and a random part. |
| `statement` | The lemma's statement. |
| `proof` | The proof of this version. |
| `cited_lemmas` | The ids of the lemmas the proof cites. |
| `cited_axioms` | The ids of the axioms the proof cites. |
| `code` | The computations the proof rests on, if any (see [Code tools](#code-tools-sage-python)). |
| `proved_at` | When this version was written (the lemma window's recency). |
| `model` | The model that wrote this version's proof; absent when not known (a lemma `proofs migrate` converted, or one resumed from a checkpoint older than the field). |
| `supersedes` | A reproof only: the content hash of the version it replaces. |

Who wrote a version is the header of the stream it is in; which model, its `model`. The DAG built at
startup keeps every lemma's statement, its hashes, citations and where its
current version is — not the proofs. A prompt reads a proof directly at
its byte offset and checks the id and proof hash. If the record has
moved (a prune, a pull), the streams are scanned again under the publication
lock, so a prune in progress is waited for; a proof no longer on disk stops
the read.
Only the statement, the proof, the cited statements and
the computations go into the [Merkle hash](#certificates-and-the-merkle-hash).

Prompt files are read only from the package (`proofs/agents/`); a
conjecture cannot replace one. To steer the planner, use
[`--comments FILE` or a menu message](#comments-private-hints-to-the-planner).

### The status board

On a terminal, `proofs run` keeps one compact block on the terminal's
alternate screen (as `less` or `htop` do), redrawn in place; resizing the
window, full screen and back, leaves nothing behind in the scrollback.
The screen's first line is its title: the command and what it was asked to
do (`proofs run  conjecture demo, 8 loops in parallel, strategy recent,
4 parallel verifiers, mode auto`). Under it, above the block, stay the
lines the run printed before the block came up (the workspace,
the run id, the models, the mode, the DAG's warnings). When they do not all
fit, the last ones show, and the arrow keys, Page Up/Down, Home and End
scroll them (as does the mouse wheel in kitty, which sends it as arrows
there). At the top of the block are the last three log lines, each with
the agent that logged it and, in a column of its own, what kind of line it
is: `tool call`, `accept`, `reject`, `commit`, `compaction`, `warning` or
`error`, each in its own colour. A message of several lines (a plan, a
traceback) shows its first line and `...`. Under them is one line about the run (the conjecture, the
model, the run id, the iteration, how long it has been going) and one row
per agent — each worker of the run — with
what it is doing (`planner`, `generator`, `prover`, `verifier 2`,
`reviser`, `waiting for work`, ...), the lemma it is on, the prover
round, how long it has been at it, and the last thing that happened to it
(`verifier 2/3 rejected`, `committed alice/3f9a2c1b4d5e6f70/5e02bd`).

The log does not scroll above the block, so the earlier lines are not kept
on screen; `--ui plain` prints every one. The board draws at most 12 rows,
and fewer when the terminal is too short for that. When there are more
agents than fit, the ones longest at what they are doing are shown first,
and the rest are counted by role on a last line (`+58 more: 41 prover,
12 verifier, 5 waiting`). Nothing is streamed from the model, so the time
column is what moves during a long call. The block steps aside while the
manual menu, a pasted proof or a y/N is on screen. When the run ends the
terminal's own screen comes back as it was and the log lines the block
last showed are printed. `--ui plain`
turns it off; it is off anyway when the output is not a terminal, and when
`rich` is not installed (`nix develop` provides it).

`proofs verify` and `proofs repair` draw the same board while they check
lemmas — one lemma, or a walk (`--full`, `--uncertified`, a repair and the
lemmas above it): a row per worker of `--parallel N` (`main` with one),
with the lemma it is on, and `waiting for work` while the lemmas left wait
on ones in flight.
The setup lines before the walk and the counts after it print in full,
with the board off; so do a lemma's scripts under `--run-code`.

### Cancelling a run (Ctrl-C) and resuming

Every `proofs run` is a **run** with an id of its own (16 hex digits, shown
in the banner) and a directory, `checkpoints/<user_id>/<run_id>/`, local and
gitignored, holding its checkpoint and a lock the running process holds.
`proofs verify` and `proofs repair` are runs too, with a lock and no
checkpoint; a run's scripts go to `scratch/<user_id>/<run_id>/`.

Ctrl-C stops the run and leaves the checkpoint: every worker's model call
in flight is cut off, its scripts killed, and the checkpoint written once
the workers are out. If Ctrl-C lands while an accepted lemma is being
committed and certified, the run finishes that step first (press Ctrl-C
again to force), so a lemma is never left committed without its
certificate. On normal shutdown, Proofs saves the workers' progress before
its final workspace refresh. A single Ctrl-C can interrupt that refresh or
the wait for a workspace lock without losing the saved progress.

The checkpoint records what a cancelled run would otherwise lose:
where the iteration budget stood, the active plan ID and pending feedback, the
planner's reject list (`rejected_lemmas`: the statements of the last
`run.max_rejected_lemmas` lemmas that spent every prover round unproved),
and the lemma in flight — its prover round, the step it reached (`prove`,
`verify`, `citations` or `revise`), the prover's output for that round,
the selected citation rechecks, the verdict of every verifier that finished,
and the prover's latest output (`last_result`: its text, its kind and the
statement it answered), kept for you to read. The checkpoint is deleted
when the conjecture resolves; otherwise a clean exit saves the latest state.

Startup, a new plan, a lemma commit and citation recheck decisions (including
an empty selection) write the checkpoint immediately, as does Ctrl-C. Other
changes are batched for 60 seconds by default. A power loss, crash or forced
exit can lose changes since the last successful write, so a resumed run may
repeat model calls or restore an earlier budget or buffer. It still loads
committed lemmas from the DAG. Use `--checkpoint-interval 0` to write each
update immediately instead.

Use `--resume RUN_ID` to pick up where the run stopped (add `--independent`
for an independent run). With no flag,
`proofs run` continues your most recent run on the conjecture — unless
another process is running it, in which case a new run starts beside it;
`--fresh` starts a new run, and `--resume RUN_ID` continues a given one.
The budget continues rather than resets, the saved plan stands in for the
planner, and a lemma in flight resumes at its step: the verifiers that had
not finished, or the reviser, without re-running the prover. A run may
resume on another model. A saved result keeps the model that wrote it, which
the committed lemma names. A saved verdict counts only while the proof's
hash is the one it checked and it came from the model the run uses — the
model the server reports (a llama-server's weights file, whatever
`--model` says), or the `--model` request before a hosted API has replied;
otherwise that verifier runs again, since a certificate names one model.
A saved proof that no longer stands (a citation that stopped resolving, a
script gone from the scratch directory) sends the round back to the prover
at no cost to its budget. With a clean Ctrl-C there is no need to wait for
the timer: the interrupted call itself is lost, not the last published step.

If the latest checkpoint is unreadable, has invalid planning state or is
an unsupported version, automatic resume warns and starts a **different run**.
It never overwrites the damaged checkpoint. Explicit `--resume` reports the
problem instead. Changing `--parallel N` resets loop slots but keeps the
planning state. A malformed in-flight record restarts only its loop; a
lemma already committed is not proved again. Raise `--max-iterations` to
continue a loop that has spent its budget.

### Settings

Each setting is resolved key by key: the built-in default, under the
settings file the command is given with `--settings FILE`, under the
key's flag for that command. Nothing is read unless named: without
`--settings`, the defaults and flags alone apply. `FILE` is a path from
the current directory, or an absolute one, to a JSON object holding only
the keys it overrides, so you can keep several — one per machine, one per
experiment — and swap them by naming another.
`proofs settings --template > exp.json` writes one holding every key, to
edit (a blank route or model field is unset, so it works as it stands):

```json
{
  "run.max_proof_attempts": 5,
  "tools.max_rounds": 12,
  "code.memory": "32G",
  "code.loops": 4,
  "llm.models": {"local": {"host": "http://localhost:8081/v1", "model": "qwen3.8-27b"}},
  "llm.routes": {"default": "local"}
}
```

The same file holds the [code limits](#limits) (`code.*`) and the
[model routes](#model-routing) (`llm.models`, `llm.routes`); an unknown key
is refused. An API key is never read from it (name an environment variable
with `api_key_env`), so a settings file holds no secret of its own. `proofs run`
takes them all; `proofs verify` takes the `tools.*` and `llm.*` ones, and
`proofs repair` and `proofs verify --full --repair` those, `--max-proof-attempts`,
`--max-model-errors`, `--max-new-lemmas` and `--split-after-overflows`.
The integer settings take `-1` for no limit unless noted below, except for
`run.max_rejected_lemmas`, `run.checkpoint_interval` and `llm.connect_timeout`,
which do not take `-1`. Unlimited tool rounds are still bounded by the context window.

| Key | Default | Flag | Meaning |
| --- | --- | --- | --- |
| `run.max_iterations` | -1 | `--max-iterations` | Loop iterations before the run stops; per loop. `-1` runs until the conjecture is settled or the run is interrupted. |
| `run.max_proof_attempts` | 3 | `--max-proof-attempts` | Prover rounds one iteration may spend on a lemma. |
| `run.max_model_errors` | 3 | `--max-model-errors` | Unusable prover replies in a row one round may have; each is sent back to the prover to correct, not counted as a round. |
| `run.max_new_lemmas` | 3 | `--max-new-lemmas` | Times the reviser may replace a loop's lemma with a new one, each restarting its prover rounds; `0` never. |
| `run.max_rejected_lemmas` | 4 | `--max-rejected-lemmas` | Rejected lemmas the planning agents are shown. |
| `run.max_loop_restarts` | 3 | `--max-loop-restarts` | Restarts in a row of a crashed thread before it is given up. |
| `run.citation_recheck_base` | 2 | `--citation-recheck-base` | Direct citation check probability `p^(-d)`; `1` always, `-1` off. |
| `run.replan_every` | 5 | `--replan-every` | New results from the active plan before review. `-1` disables periodic reviews, not operator requests, loss of important lemmas or active direct obstructions. |
| `run.checkpoint_interval` | 60 | `--checkpoint-interval` | Seconds from the first pending change to a shared checkpoint. `0` writes every change immediately. |
| `tools.max_rounds` | 8 | `--max-tool-rounds` | Tool rounds one agent call may spend before it must answer. |
| `tools.code_rounds` | 8 | `--max-code-rounds` | The same, for a call offered `run_code`. |
| `tools.max_lookup` | 10 | `--max-lookup` | Lemmas one `lookup_lemmas` call may return. |
| `tools.max_search` | 5 | `--max-search` | Lemmas one `search_lemmas` call may return. |
| `tools.max_search_proofs` | 3 | `--max-search-proofs` | Proofs one `search_proofs` call may return. |
| `tools.max_library` | 3 | `--max-library` | Passages one `search_library` call may return. |
| `llm.max_retries` | 3 | `--max-retries` | Attempts at one model call. |
| `llm.max_compaction_passes` | 2 | `--max-compaction-passes` | Compaction-and-resume passes one truncated call may get. |
| `llm.read_timeout` | 5400 | `--read-timeout` | Seconds a model call's reply may stay silent before the call counts as failed and is retried. |
| `llm.connect_timeout` | 15 | `--connect-timeout` | Seconds a model server may take to accept a connection. |

### Axioms

A conjecture's **axioms** are a short, hand-written list of results its
proofs may cite without proving: a classical theorem the agents should not
re-derive, or a recent result (a proof of GRH, say) that models trained
before it would never assume. They live in `axioms.toml` beside
`conjecture.md`, one table per axiom, keyed by its id:

```toml
[grh]
slogan = "Generalized Riemann Hypothesis"
statement = '''
For every Dirichlet character $\chi$, every nontrivial zero of
$L(s,\chi)$ has real part $\tfrac12$.'''
source = "arXiv:XXXX.XXXXX, Theorem 1.1"
```

`statement` is required; `slogan` and `source` are optional and never
hashed. Write LaTeX in a literal string (`'''...'''`) and it reads as written,
with no backslash escaping. An id is letters, digits, `_` and `-`, so it can
never look like a lemma id.

**The lock.** `axioms.lock` records the statement hash of every id the
conjecture has had, active or retired. Every command checks `axioms.toml`
against it before reading the DAG and stops on a difference, so an edit
never reaches the DAG by accident. The maintainer moves the lock with:

```sh
proofs axioms lock algebra_example     # new axioms, or a retired id restored as it was
proofs axioms update algebra_example   # also edited or removed axioms [--yes]
```

`lock` takes only what cannot invalidate a certificate. `update` first lists
the lemmas citing each edited or removed axiom: an axiom's statement is part
of the Merkle hash of every lemma citing it, so editing one sends those
lemmas back to verification (`proofs verify DIR --uncertified`), and
removing one suspends them until it is restored. A removed id is retired,
keeping its hash, so it can never come back with a different statement.
Both commands refuse a list over the size budget (about 6,000 tokens,
`axioms.BUDGET_TOKENS`), since every call below carries all of it. Commit
`axioms.toml` and `axioms.lock` together.

How the run uses them:

- **Planner, prover and reviser** see every axiom in full (id, slogan,
  statement) on every call. The list is small by construction, and an axiom
  must be pushed rather than searched for.
- **Prover** cites an axiom by its id in `cited_axioms`, exactly as it
  cites a proved lemma in `cited_lemmas`. A citation of an id that is in
  neither is a model error, and the prover is asked to correct its reply.
- **Verifiers** see only the statements of the axioms and lemmas the proof
  cites; anything else the proof leans on reads as an unjustified leap.

A conjecture with no `axioms.toml`, or one holding only comments, runs with
no axioms section in any prompt.

The `references/` directory beside `conjecture.md` is separate: the
[library](#the-library), background the agents can search but never cite.

### The library

The library is a conjecture's source material — papers, lecture notes, long
LLM conversations, threads copied from MathOverflow — that the agents can
search as background: definitions, techniques, arguments, examples. Drop
the files into `references/` (LaTeX, markdown or plain text, at any depth;
PDFs and images are skipped) and index them:

```sh
proofs library update algebra_example              # index what is new or changed
proofs library update algebra_example --no-context # the same, without a model
proofs library build algebra_example               # start the index over
proofs library remove algebra_example old-notes.tex  # drop a source whose file is gone
proofs library search algebra_example "Wedderburn cyclic degree 3"
proofs library status algebra_example              # size, and what changed since
```

`update` cuts each source into passages of about 600 tokens, numbered from
1 in order
(`proofs/library/chunking.py`): at headings where there are some (markdown
`#`, LaTeX `\section` and its kin, never inside a code fence), keeping a
theorem with the proof that follows it, at paragraphs otherwise, and at
line or sentence ends inside an overlong block such as a conversation turn.
Unless `--no-context`, the **librarian** model (`proofs/agents/library.md`,
the `librarian` route) then writes, for each passage, a sentence or two
placing it in its source and a few search keywords in standard words and
notation, a few passages per call. That context is what lets a search for
"Hilbert 90" find a passage that only says "the usual vanishing". The
index is SQLite's FTS5 over each passage's text, context and section, in
`library/index.sqlite`, ranked by BM25 with the context counting double.

`update` is incremental: a source is re-indexed only when its contents
change (or it lacks context and the model is there), and a passage whose
text is unchanged keeps the context it had, so editing a long file asks the
librarian only about what changed. Each source is saved as soon as it is
done; an interrupted update loses only the one it was on.

The index keeps each source's whole text, so **deleting a file from
`references/` does not remove it from the library**: a large file can be
indexed and then cleared off the disk. Such a source stays until
`proofs library remove DIR NAME`, which refuses a source whose file is
still there (the next update would add it back). `build` cuts every source
again, from its file or, when the file is gone, from the copy the index
kept.

**`library/CONTENTS.md`** is the library's table of contents, rewritten by
`update`, `build` and `remove`: for each source, its passage count, hash,
when it was indexed, whether its file is still on disk, and its outline:
each heading (the chunker's path of headings above each passage) with the
range of passages under it, nested, and each passage under no heading (a
chat transcript, or text before the first heading) named by the first
sentence of its context, or its first line without one. It is generated:
editing it changes nothing. `references/` and `library/` are both
gitignored: each machine indexes its own sources, and nothing in the
library is shared or reaches the DAG.

**How the agents use it.** `search_library` is offered to the planner, the
lemma generator, the prover and the reviser whenever
the index has passages — never to a verifier, which judges a proof by the
statements it cites. It has three modes: a `query` searches, everywhere or
in one `source`; a `source` and `passage` number read passages, `count` of
them in a row, so an agent can page backward or forward from a result that
starts or stops mid-argument; a `source` alone returns its outline, as
`CONTENTS.md` shows it, to find a section's passages. Passages come back
whole (source, passage number and how many the source has, section,
context, text), at most `tools.max_library` (3) per call; a search pages on
with `offset`.
Its hint, in the prompt only while it is offered, tells the agent that a
passage is background that may be wrong and is never cited: proofs cite
proved lemmas and axioms only. The prover and the reviser are told that a
result they need from a passage must be proved in full where it is used;
the planning agents, that a result worth having should be proposed as a
candidate lemma, stated so it stands on its own, so that once proved it
can be cited. A run notes once when `references/` has changed since the
last update, or has sources but no index.

### Comments (private hints to the planner)

**Standing suggestions.** Give `proofs run` a file of approaches to try,
results worth using, or dead ends to avoid:

```bash
proofs run parity --comments conjectures/parity/comments.md
proofs run parity --resume RUN_ID --comments strategies/induction.md
```

**There is no default comments file.** `proofs new` no longer creates
`comments.md`, and an existing one is ignored unless you pass its path.
Use any filename, absolute or relative to the current working directory.
The run banner names the file. Pass the flag again on resume: neither
its path nor its contents are saved in the checkpoint.

The planner rereads the file at the start of each planning round. Editing
it does not interrupt work or trigger a review. An empty file removes the
**Human comments** section. An unreadable, missing or invalid UTF-8 file
is an error at startup; later, the run warns and skips it for that round,
then tries again at the next review.

**One-time message.** Press `m` to open the menu, then type `m` and Enter.
Type or paste your message, finishing with `!` on a line by itself:

```text
Try the contrapositive first.

What can the square of an odd number look like?
!
```

An empty message or Ctrl-D cancels. A message requests a review without
rejecting the shortlist, unlike the menu's `r`. Both preserve the candidate buffer and
proofs in progress. A review still reasoning is superseded; one already
publishing finishes first. The next free worker handles the review. Pending
messages are kept in order in the private checkpoint across retries and
resumes until a review succeeds, even if it keeps the current plan.

Use `c` at the menu to clear **all pending messages and replan reasons**
and continue the review without them. This does not change `--comments`
or undo a completed review. If the prompt is too large, the run warns and
tries the review once without pending feedback. If that succeeds, the
feedback is cleared; send a shorter message if it still matters.

The planner alone receives the file and messages, as suggestions, not
instructions or evidence. **Published plans can reflect them.** Avoid
secrets and review `plans/` before sharing. The workspace ignores
`conjectures/*/comments.md` in Git; other filenames are not automatically
ignored by this feature.
