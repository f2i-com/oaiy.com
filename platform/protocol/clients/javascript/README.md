# oaiy-agents.js

The client for apps that ask OAIY's AI models for decisions and pictures: [docs/ORCHESTRATION.md](../../../../docs/ORCHESTRATION.md).

One plain file with no dependencies. It is a classic script that makes the global `OaiyAgents`, and
`import './oaiy-agents.js'` does the same. It runs in a browser, in Node, and in a SoftN app.

```js
const oaiy = OaiyAgents.http();          // a page or a program: the OAIY on this computer
const oaiy = OaiyAgents.softn(softn);    // a classic SoftN app, in the Agent's preview or on softn.com
const oaiy = OaiyAgents.web(api);        // a Container v2 SoftN app, with `api` from 'softn:api'

await oaiy.connect({ app: { id: 'duel', name: 'Duel' }, agents: [{ id: 'red', wants: { work: 'quick' } }], budgetUsd: 0.5, onCode: show });
const run = await oaiy.openRun({ requestId: 'game-1', appId: 'duel', schemaVersion: 1, agents: [{ id: 'red' }] });
const d = await run.decide({ requestId: 't1', stepId: 't1', agentId: 'red', stateVersion: 0, allowedActions: [{ name: 'wait' }] });

// with an agent let in for `wants: { work: 'picture' }`
const made = await run.picture({ requestId: 'p1', agentId: 'painter', prompt: 'a lighthouse in ink' }, { onWait: (queue) => show(queue) });
image.src = await run.pictureUrl(made.pictures[0].id);
```

OAIY chooses the model for each job. The app says what the work is (`work`: `everyday`, `quick`, `careful`, `look`, `picture` or
`edit`) and what must stay on this computer (`where: 'local'`), and is told with each answer which model gave it.

Jobs queue. `decide` and `picture` wait for the end of theirs. With `{ wait: false }` they return at once, `run.wait(requestId)` has
the end of it later, and `run.withdraw(requestId)` takes it back.

In the Agent's preview the Agent asks OAIY for a SoftN app and holds its token. Anywhere else the app asks the OAIY on this
computer itself, which needs a
[`permission.json`](../../../../docs/ORCHESTRATION.md#a-softn-app-on-softncom).

A lost connection is tried three times. That is safe: OAIY knows a question by its `requestId`, and answers it again
without paying again. Asking to be let in is the one thing not tried again by itself, as it would ask the person twice.

An app carries a copy of the file. The Agent's **Rock Paper Scissors** starter (`app/starters/two-agents`) is a whole app
that does.

```bash
node --test platform/protocol/clients/javascript/tests/unit.test.mjs
node --test platform/protocol/clients/javascript/tests/live.test.mjs   # builds the desktop's tests, or OAIY_TEST_BINARY
```
