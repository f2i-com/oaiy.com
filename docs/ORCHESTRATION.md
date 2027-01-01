# Apps that use OAIY's AI models

One way for an app to put questions to AI models, show them pictures, and have pictures made or changed: a SoftN app, a
FormLogic page, any web page, or a program on this computer. OAIY holds the models, the keys and the money, chooses the
model for every job, and queues what comes at once. The app holds its rules and its state. It says what its agents' work
is, never which model should do it.

```
app: rules, state, screen            OAIY: models, keys, spending
  what may be seen, what is allowed ->  a run, one agent's own history
  <- one allowed action                 the first model in OAIY's order that takes it
  checks it, applies it, commits  ->    the record, the replay
```

- [Try it](#try-it)
- [Connect an app](#connect-an-app)
- [Which model answers](#which-model-answers)
- [Being let in](#being-let-in)
- [A run](#a-run)
- [Decisions](#decisions)
- [Pictures](#pictures)
- [The queue](#the-queue)
- [What it costs](#what-it-costs)
- [When something goes wrong](#when-something-goes-wrong)
- [Replay and resuming](#replay-and-resuming)
- [Plain calls, as OpenAI's](#plain-calls-as-openais)
- [What is kept, and what is private](#what-is-kept-and-what-is-private)
- [Codes](#codes)
- [What is not built yet](#what-is-not-built-yet)

## Try it

In the Agent, choose **New SoftN app → Rock Paper Scissors** (`app/starters/two-agents`) and press **Play five rounds**.
Approve it in OAIY. The screen shows which model played each round. Then switch the models off and press **Play it again
from the record**.

**Connections → Orchestration** has the rest: the jobs under way and waiting, which model does which work, and the apps that
are let in and who did each of their jobs. **Try it** there does any kind of work the way an app has it done: a question, one
about a picture, a picture to make or to change. It goes to the model OAIY chooses or to up to four at once, and more than
once to see them queue. **Test** beside a kind of work opens it there.

## Connect an app

Copy one plain file into the app, [`oaiy-agents.js`](../platform/protocol/clients/javascript/oaiy-agents.js). There is
nothing to install. Then:

```js
const oaiy = OaiyAgents.softn(softn);
await oaiy.connect({ app: { id: 'my-app', name: 'My app' }, agents: [{ id: 'guide' }], onCode: (code) => show(`Approve this in OAIY: ${code}`) });

const run = await oaiy.openRun({ requestId: 'run-1', appId: 'my-app', schemaVersion: 1, agents: [{ id: 'guide', instructions: 'You guide the player.' }] });
const d = await run.decide({ requestId: 'q-1', stepId: 's-1', agentId: 'guide', stateVersion: 0, observation: { room: 'cellar' }, allowedActions: [{ name: 'hint' }, { name: 'wait' }] });
show(d.action);
```

Only the first line depends on what the app is:

| The app | Its connection |
|---|---|
| A classic SoftN app | `OaiyAgents.softn(softn)` |
| A Container v2 SoftN app | `OaiyAgents.web(api)`, with `import { api } from 'softn:api'` |
| A web page (FormLogic included), or a program | `OaiyAgents.http()`, which asks `http://127.0.0.1:17972` |

All three have the same operations: `connect`, `openRun`, and a run's `decide`, `picture`, `wait`, `withdraw`, `commit`,
`reject`, `cancel` and `replay`. The rest of this page is the HTTP API under them. Every body is JSON, in camelCase, and a field the API does
not know is refused rather than ignored.

### A SoftN app on softn.com

The same app works in the Agent's preview and opened on softn.com, with OAIY running on the same computer. For softn.com it
needs this `permission.json`:

```json
{ "permissions": { "net": { "enabled": true, "allowed_hosts": ["127.0.0.1"], "allow_http": true } } }
```

The person says yes to three things: to SoftN, for the app's network access; to the browser, which asks whether softn.com
may reach this computer; and to OAIY, for the app itself.

- Every app on softn.com asks from the same address, so OAIY shows `https://softn.com` beside the name the app gives itself.
  Compare the code before approving.
- The app holds its own token there. In the Agent's preview the Agent holds it.
- Tested on softn.com with Chrome. Not tested: Safari, Firefox and SoftN's desktop app. An app embedded in FormLogic's own
  page cannot reach OAIY this way, because that page's rules block it.

## Which model answers

The app says two things of each agent, in `wants`:

| | |
|---|---|
| `work` | For questions: `everyday` (unless it says otherwise), `quick` for many small decisions, `careful` for few that are hard, `look` for questions about pictures. For pictures: `picture` to make them, `edit` to change them |
| `where` | `any`, or `local` for what must stay on this computer |

The owner keeps an order of models for each kind of work, under **Connections → Orchestration**. **Add a model** takes one
from:

- **OAIY's engine** on this computer, or on **another computer with OAIY** that is [paired with this one](NETWORK.md). Either
  works with whichever model it has for that kind of work at the time (for pictures, the one
  chosen in its Engines, and never another), and costs nothing. Where a Mac's eGPU does not answer, the model its owner named
  for that (Engines, **When the card is not there, answer with**) does, and the answer says so;
- **an external API**: OpenAI, Anthropic, OpenRouter, Google AI Studio, or any OpenAI-compatible server. Its key is entered
  right there, and is kept with the other AI providers. No app sees it. Anthropic makes no pictures.

Each question goes to the first model in the order, and to the next when that one:

- is switched off, has no key, or cannot be reached,
- is an OAIY's engine while something that comes first has it, such as a phone call, or a picture or a video its owner has
  made,
- turns the question down, or breaks off before its whole answer is there, where that cost nothing, or
- could cost more than the app has left, or has no price.

**Several of the owner's computers share the work.** While the first model is still busy with a job, the next goes to
the next model in the order that is free, if it is OAIY's engine or a server of the owner's that costs nothing. So two
agents asked at the same time are answered side by side by this computer and a paired one. One question on its own always
goes to the first. A computer that has not answered a shared question in half of its time gives it back to the others. A company's model never takes a question just because the others are busy. The owner can turn this off
for each kind of work (**Share it out**): then a question waits for the first model.

Until the owner sets an order, everyday work and making pictures go to the models OAIY's engine has for them. The other
questions go where everyday work does until they have an order of their own, and changing pictures where making them does. A
question that comes with a picture is `look`, whatever its agent's work: without an order for that it goes by its agent's. A
model that is known not to see pictures is passed over for it. A change counts from the next job on: the app does not ask
again.

What bounds it:

- **A company's model is asked only for an app that was allowed one**, when it was let in or later on the same page. For the
  others it is passed over.
- Taking a company's model away counts at once, whether or not another can take its place, and also for questions that
  still wait for their turn. They fail.
- **An agent with `"where": "local"` never leaves this computer**, whatever the order says or the owner chooses for it. A
  paired computer is not this one.
- **A question that may have been charged for goes to no other model.** It fails, and the app decides whether to ask anew.
- A model that answered badly (`invalid_reply`) is not passed over either. The question fails.
- The owner can fix one agent of one app to one model. Then nothing takes that model's place.

The app is told which model answered, with each answer, and not before.

## Being let in

`POST /api/orchestration/requests`, with no credential:

```json
{
  "schemaVersion": 1,
  "app": { "id": "duel", "name": "Duel" },
  "purpose": "Two models play each other.",
  "agents": [
    { "id": "red", "label": "Red", "wants": { "work": "quick", "where": "local" } },
    { "id": "blue", "label": "Blue" }
  ],
  "budgetUsd": 0.5,
  "hours": 2
}
```

The answer (`201`) has a `requestId` and a six-character `code`. The app shows the code. OAIY's own window shows the same
code, where the app is asking from, its agents, and the models OAIY would send each to. The owner says whether that may be a
company's, sets a spending limit and a time, or refuses. A request that names a model or a provider is refused (`400`).

The app asks `GET /api/orchestration/requests/:id` until `status` is `approved` or `denied`. A question waits five
minutes, then it is gone (`404`). With `approved` comes the `token`, sent from then on as `Authorization: Bearer …`.

- A page is known by its `Origin`, and its token works from there alone. A page with no address of its own (a sandboxed
  frame) cannot ask. An app in the Agent's preview is one, so the Agent asks for it, keeps the token, and never tells the
  app.
- The token reaches the routes on this page and nothing else of OAIY's: no files, tools, flows, phone or settings.
- It ends at the time the owner chose (24 hours at most), when the owner presses **Stop** under **Connections →
  Orchestration**, or when the app gives it up (`POST /api/orchestration/session/end`). What is under way is stopped too.
- `GET /api/orchestration/session` says what the app was given: its agents with their `work` and `where`, until when, and
  what is left to spend.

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

Before the app is let in, and again before the run opens, OAIY looks for a model that can take each agent's questions. An
agent that has none stops it (`model_unavailable`): a provider that cannot be reached, or lists its models without that one,
does not count. A provider that was pointed at another address since it was put in the order is passed over until the owner
chooses it again.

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
  "outputLimit": 1024, "timeoutSeconds": 60, "queueSeconds": 300
}
```

`timeoutSeconds` (120 unless given, 600 at most) is how long models may take for it. The time it waits for its turn does not
count: that is `queueSeconds`. Nor does the time that something which comes first, such as a phone call, has the engine. Loading
the model does count. `status` is `queued` or `running` while it is under way, and `decided`, `failed` or `cancelled` once it is over.
`GET …/decisions/:requestId?waitSeconds=15` waits for the rest (25 seconds at most a time). A decided one:

```json
{
  "requestId": "round-1-red", "stepId": "round-1", "agentId": "red", "attempt": 1, "status": "decided", "stateVersion": 0,
  "action": "show", "arguments": { "hand": "paper" },
  "model": { "asked": "small-model", "answered": "small-model", "where": "local" },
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

`POST …/runs/:id/cancel` stops what waits, asks the active calls to stop, and ends the run. `POST …/decisions/:requestId/cancel`
does so for one job alone. A company may charge for what it had begun.

## Pictures

**Show an agent pictures** with a question's `images`: `data:` URLs (PNG, JPEG or WebP), or the ids of pictures made in the same
run. At most 8, and 11 MB together. The answer is a decision like any other.

**Have pictures made or changed** by an agent whose work is `picture` or `edit`. `POST /api/orchestration/runs/:id/pictures?waitSeconds=15`:

```json
{ "requestId": "poster-1", "agentId": "painter", "prompt": "a lighthouse in ink", "size": "1024x1024", "count": 1 }
```

With `images`, given as above, it changes those. `size` is `"WxH"` or `"auto"`; without it, it is the model's to choose. `count` is 4 at
most. `timeoutSeconds` is 900 unless given, 3,600 at most, and here the pictures and videos of the owner's own that the engine
makes first do count. An agent's `instructions` go before every prompt. The job is waited for,
asked again, tried again, cancelled and paid for like a decision, under the same `requestId` rules, and there is nothing to commit.
A decided one has, in place of an action:

```json
"pictures": [{ "id": "pic_…", "type": "image/png", "width": 1024, "height": 1024, "bytes": 1843200 }]
```

`GET …/runs/:id/pictures/:id` gives the picture itself, and `?as=url` gives `{"url": "data:…"}`. OAIY keeps it for a day, so an app
stores what it wants to keep. With the client:

```js
const made = await run.picture({ requestId: 'poster-1', agentId: 'painter', prompt: 'a lighthouse in ink' });
image.src = await run.pictureUrl(made.pictures[0].id);
await run.picture({ requestId: 'poster-2', agentId: 'retoucher', prompt: 'make it night', images: [made.pictures[0].id] });
```

## The queue

What is asked waits for its turn and is done, one job after another in the order they came, until all of it is. An OAIY's engine, and any other model on
one computer, does one job at a time, with the runs taking turns, so that two apps do not push each other's models out of memory. A
company's models do four at a time.

A job that waits has `"status": "queued"` and `"queue": {"ahead": 2, "paused": false}`: how many are before it, and whether its model is
busy with something else that comes first, such as a phone call. It waits as long as its run is open, or for `queueSeconds` (a day
at most). Meanwhile those behind it that have another model in their order go there, and the others keep their places. With the
client:

```js
for (const [i, prompt] of prompts.entries()) await run.picture({ requestId: `p${i}`, agentId: 'painter', prompt }, { wait: false });
const first = await run.wait('p0', { onWait: (queue) => show(queue ? `${queue.ahead} before it` : 'under way') });
await run.withdraw('p3');
```

- **Closed while jobs wait, OAIY goes on with them when it is open again.** A question that was being answered at that moment,
  with none waiting behind it, is `interrupted` and can be tried again. So is one that had left for a model that is paid for:
  it is not sent twice. What the owner asked for under **Try it** ends with OAIY's window.
- The owner sees every job under **Connections → Orchestration**, and can stop any of them.
- A session has at most 64 jobs under way. The pictures that wait may take 128 MB of memory for one app and 256 MB for all.

## What it costs

An OAIY's engine costs nothing, here or on a paired computer. For any other model, the owner enters its price (dollars for a
million tokens in and out, or for a picture it makes) when adding it or approving an app, or says that it is free. A model that
charges by a picture's size or quality is entered at the most it charges. Without a price it cannot be asked
(`price_missing`). A price belongs to the provider's address: a provider that is moved to another one needs its prices again.

1. Before a call, the most it could cost is worked out from its size, its pictures and `outputLimit`, or from the number of
   pictures it is to make, and held.
2. What is held and spent counts against both the run's budget and the session's limit, in one step. A call that does not
   fit is refused (`over_budget`, `402`, with `couldCostUsd` and `leftUsd`). Two calls at once cannot both take the last cent.
3. When the provider says what was used, that is charged and the rest let go: `settlement` is `settled`.
4. If nobody can say whether the provider charged (the connection was lost, it timed out, OAIY was closed), the whole
   amount stays held: `uncertain`. That question is not asked again until the owner has looked at their provider's bill and
   said in OAIY whether it was charged, under **Connections → Orchestration**.

These are OAIY's own sums, from the prices the owner entered. The provider's bill is what counts. One call can still pass
the limit if a provider does not keep to `outputLimit`; what it used is charged, and the next call is refused.

## When something goes wrong

A question that is refused throws in the client and is an HTTP error with `{"error": {"code", "message", …}}`: nothing was
sent and nothing charged. A question that was put and came to nothing has `status` `failed` or `cancelled` with an `error`.
OAIY does not decide what the app does then: it may pause, skip the agent, or try again.

The message says what it means for the app. Which models were tried, whose they are and why each did not take the question
is on the owner's page only. A provider's own words are kept nowhere, as they can repeat its address, part of a key, or the
question with its private events.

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

## Plain calls, as OpenAI's

For a program that speaks OpenAI's API already. The agent's id is the `model`, and `GET /api/orchestration/v1/models` lists the
agents:

| | |
|---|---|
| `POST /api/orchestration/v1/chat/completions` | An answer in words, with pictures as `image_url` parts (`data:` URLs). No tools, and no streaming |
| `POST /api/orchestration/v1/images/generations` | `prompt`, `n`, `size`; answered with `b64_json` |
| `POST /api/orchestration/v1/images/edits` | The same with `images: [{"image_url": "data:…"}]`. As JSON, not as a form |

Each is held open until it is done, and waits ten minutes at most for its turn. It is counted, limited and stopped like the
rest. Send an `Idempotency-Key`: a call whose answer was lost is then answered again, not done again. One without it is taken back
when its caller hangs up, unless it had left for a model that is paid for. OAIY keeps these calls under runs of its own making, 5,000 to
each, which count towards the session's 100 and share its limit.

## What is kept, and what is private

Everything is in `orchestration/` in OAIY's data folder: `sessions.json` (tokens as hashes only), `prices.json`,
`routes.json` (the orders of models), and one file for each run with the app's instructions, events and answers. The newest
200 finished runs are kept. Pictures that were made are in `pictures/` for a day, 2 GB at most, and jobs that wait in `jobs/`
until they are done. It is not part of a backup. What a company's model is asked goes to that company, and OAIY's
window says so before the owner approves. A paired computer keeps what it is asked by its own settings. The owner's page shows which model answered each question, and not what was said.

The owner's side is under `/api/ai/orchestration`. Approving, routing, prices and settling answer to OAIY's own window alone, not to
a paired app or the Agent.

## Codes

| Refused | HTTP | Meaning |
|---|---|---|
| `invalid_request` | 400 | Something in the body is missing, unknown or out of range (`415`: it was not sent as JSON) |
| `session_ended` | 401 | No session, or it is over: ask to be let in |
| `over_budget` | 402 | It could cost more than is left |
| `origin_mismatch`, `wrong_app`, `owner_only` | 403 | The token is used from another place, for another app, or on the owner's side |
| `not_found` | 404 | No such request, run, decision or picture of this app's |
| `picture_gone` | 410 | The picture was made more than a day ago, or made room for newer ones, and is no longer kept |
| `too_large` | 413 | The request holds more than 256 KB, or than 16 MB where it can have pictures |
| `model_unavailable`, `not_local`, `price_missing`, `agent_not_approved` | 409 | The agent cannot be asked as it was approved |
| `stale_state`, `step_version`, `being_decided`, `already_committed`, `not_decided` | 409 | It does not fit where the run stands |
| `request_reused`, `event_changed`, `event_not_for_agent` | 409 | It contradicts what was said before |
| `not_retried`, `reconcile_first` | 409 | This `attempt` is not the next one, or the last one's cost is not known yet |
| `run_over`, `run_full`, `too_many_runs` | 409 | The run has ended or holds its 5,000 questions, or the session its 100 runs (plain calls go on in another run) |
| `run_open`, `routed_meanwhile` | 409 | For the owner: a run cannot be deleted while its app is let in; the app's models were changed in the meantime |
| `rate_limited`, `too_many_at_once` | 429 | Too many apps are asking to be let in, or too many jobs are under way |
| `not_kept` | 500 | OAIY could not write its record. Nothing was sent, unless `settlement` is `uncertain` |

| Failed | Meaning |
|---|---|
| `timeout`, `answer_lost`, `interrupted` | No whole answer came, or its turn did not come in time. A paid call stays held |
| `busy` | Every model that could take it was busy for as long as it could wait |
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
- a person's own computer answering for a FormLogic server, pausing while it is away, and mixing local and paid steps in one
  workflow.

They can use the same operations: an app written against `openRun`, `decide`, `commit` and `cancel` would not change.

## Tests

| What | How |
|---|---|
| The core | `cargo test --lib orchestrate::` in `platform/desktop/src-tauri` |
| The client | `node --test platform/protocol/clients/javascript/tests/unit.test.mjs` |
| The client against the desktop's code: a business enquiry from reception to sales, and pictures made in a queue | `node --test platform/protocol/clients/javascript/tests/live.test.mjs` |
| An app in the Agent's preview, playing with two models | `node tests/e2e/agents.mjs` in `app` |

The last two start a stand-in desktop: OAIY's own code with made-up models. No real model is asked.
