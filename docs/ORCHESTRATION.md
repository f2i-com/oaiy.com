# Apps that use OAIY's AI models

One way for an app to put questions to AI models: a SoftN app, a FormLogic page, any web page, or a program on this
computer. OAIY holds the models, the keys and the money. The app holds its rules and its state. Each of an app's agents
can have a different model, on this computer or from a company, and the app does not need to know which.

```
app: rules, state, screen            OAIY: models, keys, spending
  what may be seen, what is allowed ->  a run, one agent's own history
  <- one allowed action                 the model the owner chose for that agent
  checks it, applies it, commits  ->    the record, the replay
```

- [Try it](#try-it)
- [Being let in](#being-let-in)
- [A run](#a-run)
- [Decisions](#decisions)
- [What it costs](#what-it-costs)
- [When something goes wrong](#when-something-goes-wrong)
- [Replay and resuming](#replay-and-resuming)
- [Plain chat](#plain-chat)
- [What is kept, and what is private](#what-is-kept-and-what-is-private)
- [Codes](#codes)
- [What is not built yet](#what-is-not-built-yet)

## Try it

In the Agent, choose **New SoftN app → Rock Paper Scissors** (`app/starters/two-agents`) and press **Play five rounds**.
Approve it in OAIY and give Red and Blue a model each. Then switch both models off and press **Play it again from the
record**.

The client is one plain file, [`oaiy-agents.js`](../platform/protocol/clients/javascript/oaiy-agents.js), with nothing to
install:

| Where the app runs | Its connection |
|---|---|
| A classic SoftN app in the Agent's preview | `OaiyAgents.softn(softn)` |
| A Container v2 web app in the preview | `OaiyAgents.http({ origin: '', fetch: (url, init) => api.fetch(url, init) })` with `api` from `softn:api` |
| A web page (FormLogic included), or a program | `OaiyAgents.http()`, which asks `http://127.0.0.1:17972` |

All three have the same operations: `connect`, `openRun`, and a run's `decide`, `commit`, `reject`, `cancel` and
`replay`. The rest of this page is the HTTP API under them. Every body is JSON, in camelCase, and a field the API does
not know is refused rather than ignored.

## Being let in

`POST /api/orchestration/requests`, with no credential:

```json
{
  "schemaVersion": 1,
  "app": { "id": "duel", "name": "Duel" },
  "purpose": "Two models play each other.",
  "agents": [
    { "id": "red", "label": "Red", "wants": { "where": "local" } },
    { "id": "blue", "label": "Blue", "wants": { "where": "cloud", "model": "big-model" } }
  ],
  "budgetUsd": 0.5,
  "hours": 2
}
```

The answer (`201`) has a `requestId` and a six-character `code`. The app shows the code. OAIY's own window shows the same
code, where the app is asking from, its agents, and the models that each may have. The owner chooses a model for each
agent, a spending limit and a time, or refuses. `wants` is a wish, except for `"where": "local"`: such an agent cannot be
given a company's model.

The app asks `GET /api/orchestration/requests/:id` until `status` is `approved` or `denied`. A question waits five
minutes, then it is gone (`404`). With `approved` comes the `token`, sent from then on as `Authorization: Bearer …`.

- A page is known by its `Origin`, and its token works from there alone. A page with no address of its own (a sandboxed
  frame) cannot ask. An app in the Agent's preview is one, so the Agent asks for it, keeps the token, and never tells the
  app.
- The token reaches the routes on this page and nothing else of OAIY's: no files, tools, flows, phone or settings.
- It ends at the time the owner chose (24 hours at most), when the owner presses **Stop** under **Connections → Apps using
  your AI models**, or when the app gives it up (`POST /api/orchestration/session/end`). What is under way is stopped too.
- `GET /api/orchestration/session` says what the app was given: each agent's model, provider and place (`local`,
  `network` or `cloud`), whether it is another model than the app asked for (`substituted`), and what is left to spend.

## A run

`POST /api/orchestration/runs`:

```json
{
  "requestId": "game-1", "appId": "duel", "schemaVersion": 1,
  "agents": [
    { "id": "red", "instructions": "You play red.", "temperature": 0.7 },
    { "id": "blue", "instructions": "You play blue.", "outputLimit": 2000, "reasoning": "low" }
  ],
  "deadlineSeconds": 1800, "budgetUsd": 0.1
}
```

An agent may also have `topP` and `historyLimit` (bytes of its own history that the model is shown; the oldest goes
first). The run's budget and deadline cannot pass the session's.

Every agent is bound to one provider, one exact model and these settings for the whole run. Each model is looked for
before the app is let in and again before the run opens: if its provider cannot be reached, or lists its models without
it, there is no run (`model_unavailable`). If the owner moves a model or changes
where a provider is, the run's calls to it are refused. OAIY never puts another model in its place.

The answer has the `runId`. Opening again with the same `requestId` gives the same run.

## Decisions

`POST /api/orchestration/runs/:id/decisions?waitSeconds=15`:

```json
{
  "requestId": "round-1-red", "stepId": "round-1", "agentId": "red", "stateVersion": 0,
  "visibleEvents": [
    { "id": "tip-red", "to": ["red"], "data": { "tip": "Open with paper." } },
    { "id": "round-0", "data": { "note": "Everyone may know this." } }
  ],
  "observation": { "round": 1, "of": 5 },
  "allowedActions": [
    { "name": "show", "description": "Show your hand.",
      "arguments": { "hand": { "type": "string", "enum": ["rock", "paper", "scissors"] } } }
  ],
  "outputLimit": 1024, "timeoutSeconds": 60
}
```

`status` is `queued` or `running` while it is under way, and `decided`, `failed` or `cancelled` once it is over.
`GET …/decisions/:requestId?waitSeconds=15` waits for the rest (25 seconds at most a time). A decided one:

```json
{
  "requestId": "round-1-red", "stepId": "round-1", "agentId": "red", "attempt": 1, "status": "decided", "stateVersion": 0,
  "action": "show", "arguments": { "hand": "paper" },
  "model": { "asked": "small-model", "answered": "small-model" },
  "usage": { "inputTokens": 214, "outputTokens": 9 }, "latencyMs": 480,
  "settlement": "free", "costUsd": 0, "heldUsd": 0
}
```

**The app keeps the rules.** A decision is a proposal. The app checks it against its state and says what it did, once:

```json
POST /api/orchestration/runs/:id/commits
{ "requestId": "round-1-red", "outcome": "committed", "stateVersion": 1, "stateHash": "…" }
```

`"outcome": "rejected"` (with no version) means that the rules did not allow it: nothing changed, and the agent
may be asked again at that step under a new `requestId`. Saying the same thing twice is one commit. Saying another is
refused (`already_committed`).

- **An agent is told only what is its own to know:** its instructions, the events it was given, its own observations and
  its own earlier answers. An event with `to` can be given to those agents alone, and an app that slips is refused before
  anything is sent (`event_not_for_agent`). An event keeps its words: told again otherwise, it is refused (`event_changed`).
- **What an app sends is data.** It is JSON inside the message, and the model is told so. Models get no tools.
- **Those who decide in one step decide on one state.** The first question of a `stepId` fixes its `stateVersion`. Agents
  of that step can be asked at once and committed after each other. A question or a commit from before another step's
  change is refused (`stale_state`).
- **Only an allowed action comes back**, with arguments of the right type, among the values and within the limits given.
  Anything else is `failed` with `invalid_reply`. An argument's `type` is `string`, `number`, `integer` or `boolean`, with
  `enum`, `minimum`, `maximum`, `maxLength` and `optional`. `"private": true` on an action keeps its arguments out of the
  public replay.
- **A `requestId` is answered once.** Asked again, it is answered from what is kept, without a call. Used for another
  question, it is refused (`request_reused`). To try a failed one anew, send it with `"attempt": 2`.

This computer's own models are asked one question at a time, with the runs taking turns, so that two apps do not push each
other's models out of memory. A company's are asked at the same time. A session has at most 64 questions under way.

`POST …/runs/:id/cancel` stops what waits and asks the active calls to stop. A company may charge for what it had begun.

## What it costs

A model on this computer costs nothing. For any other, the owner enters its price (dollars for a million tokens in and
out) when approving, or says that it is free. Without a price it cannot be asked (`price_missing`).

1. Before a call, the most it could cost is worked out from its size and `outputLimit`, and held.
2. What is held and spent counts against both the run's budget and the session's limit, in one step. A call that does not
   fit is refused (`over_budget`, `402`, with `couldCostUsd` and `leftUsd`). Two calls at once cannot both take the last cent.
3. When the provider says what was used, that is charged and the rest let go: `settlement` is `settled`.
4. If nobody can say whether the provider charged (the connection was lost, it timed out, OAIY was closed), the whole
   amount stays held: `uncertain`. That question is not asked again until the owner has looked at their provider's bill and
   said in OAIY whether it was charged, under **Connections → Apps using your AI models**.

These are OAIY's own sums, from the prices the owner entered. The provider's bill is what counts. One call can still pass
the limit if a provider does not keep to `outputLimit`; what it used is charged, and the next call is refused.

## When something goes wrong

A question that is refused throws in the client and is an HTTP error with `{"error": {"code", "message", …}}`: nothing was
sent and nothing charged. A question that was put and came to nothing has `status` `failed` or `cancelled` with an `error`.
OAIY does not decide what the app does then: it may pause, skip the agent, or try again.

The message says what went wrong in OAIY's words. A provider's own are left out, as they can repeat its address, part of a
key, or the question with its private events.

## Replay and resuming

`GET …/runs/:id/replay` is what was committed, in order, with the version and hash of the state after each. It is made of
named parts only: the shared events, the actions, which model answered, usage and cost. It has no instructions, no
observations, no model's words besides its action, and no credentials. Private events and arguments are left out and
counted in `withheld`. The app itself can have them with `?audience=app`.

`OaiyAgents.play(replay, start, apply)` runs the app's own rules over it, asks no model, and compares every state's hash.
`OaiyAgents.hash(state)` is SHA-256 of the state's JSON with its keys in order.

A run is a file of records on this computer, each written before anything relies on it. After a crash or a restart, the
app opens or looks at its run again and goes on: what was decided is answered from the record. With a new session, ask
with `"resumeRun": "<runId>"` and then `POST …/runs/:id/resume`. The app must be the same one, from the same place. The run
then has what the new session may spend, beside what it has cost already.

If a run's file cannot be read, OAIY sets it aside (`.unreadable`) and ends every session, since what they had left is not
known. The apps ask again.

## Plain chat

For an app that only needs an answer in words, `POST /api/orchestration/v1/chat/completions` takes the OpenAI shape, with
the agent's id as `model` and an `Idempotency-Key` header. It is counted, limited and stopped like the rest. Text only: no
tools, and no streaming. `GET /api/orchestration/v1/models` lists the agents.

## What is kept, and what is private

Everything is in `orchestration/` in OAIY's data folder: `sessions.json` (tokens as hashes only), `prices.json`, and one
file for each run with the app's instructions, events and answers. The newest 200 finished runs are kept. It is not part of
a backup. What an agent with a company's model is told goes to that company, and OAIY's window says so before the owner
approves.

The owner's side is under `/api/ai/orchestration`. Approving, prices and settling answer to OAIY's own window alone, not to
a paired app or the Agent.

## Codes

| Refused | HTTP | Meaning |
|---|---|---|
| `invalid_request` | 400 | Something in the body is missing, unknown or out of range |
| `session_ended` | 401 | No session, or it is over: ask to be let in |
| `over_budget` | 402 | It could cost more than is left |
| `origin_mismatch`, `wrong_app`, `owner_only` | 403 | The token is used from another place, for another app, or on the owner's side |
| `not_found` | 404 | No such request, run or decision of this app's |
| `model_unavailable`, `not_local`, `price_missing`, `agent_not_approved` | 409 | The agent cannot be asked as it was approved |
| `stale_state`, `step_version`, `being_decided`, `already_committed`, `not_decided` | 409 | It does not fit where the run stands |
| `request_reused`, `event_changed`, `event_not_for_agent` | 409 | It contradicts what was said before |
| `not_retried`, `reconcile_first` | 409 | This `attempt` is not the next one, or the last one's cost is not known yet |
| `run_over`, `run_full`, `too_many_runs` | 409 | The run has ended or holds its 5,000 questions, or the session its 100 runs |
| `run_open` | 409 | For the owner: a run cannot be deleted while its app is let in |
| `rate_limited`, `too_many_at_once` | 429 | Too many apps are asking to be let in, or 64 questions are under way |
| `not_kept` | 500 | OAIY could not write its record, so nothing was sent |

| Failed | Meaning |
|---|---|
| `timeout`, `answer_lost`, `interrupted` | No whole answer came. A paid call stays held |
| `provider_unreachable`, `provider_refused`, `provider_failed` | The provider could not be reached, said no, or broke off |
| `model_unavailable`, `model_mismatch`, `model_unreported` | The model is gone, another one answered, or the provider does not say which did |
| `output_too_large`, `invalid_reply`, `refused_by_model` | The answer was cut off, was no allowed action, or the model would not answer |
| `cancelled` | The run or the session was stopped |

## What is not built yet

This is the local part. A page can use the OAIY on the computer it is open on. Not built, and needing work on FormLogic's
side as well:

- workers that ask on a FormLogic server's behalf, with a job identity, and fair queues between customers;
- credits, funding sources and settlement between a workspace and FormLogic;
- workspaces and tenants, with their own histories, logs and exports;
- asking a paired device from another computer, pausing while it is away, and mixing local and paid steps in one workflow.

They can use the same operations: an app written against `openRun`, `decide`, `commit` and `cancel` would not change.

## Tests

| What | How |
|---|---|
| The core | `cargo test --lib orchestrate::` in `platform/desktop/src-tauri` |
| The client | `node --test platform/protocol/clients/javascript/tests/unit.test.mjs` |
| The client against the desktop's code, a business enquiry from reception to sales | `node --test platform/protocol/clients/javascript/tests/live.test.mjs` |
| An app in the Agent's preview, playing with two models | `node tests/e2e/agents.mjs` in `app` |

The last two start a stand-in desktop: OAIY's own code with made-up models. No real model is asked.
