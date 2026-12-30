import { useState } from 'react';
import { Plug } from 'lucide-react';
import CLIENT from '../../protocol/clients/javascript/oaiy-agents.js?raw';
import { API_BASE } from './api';
import { CopyButton } from './RunParts';

/** How an app is connected: what to copy into it. Each of these runs as it stands: after a change to the API, run them again
 * against the stand-in desktop (docs/ORCHESTRATION.md, Tests). */

const ask = (connection: string, say: (words: string) => string) => `const oaiy = ${connection}
await oaiy.connect({
  app: { id: 'my-app', name: 'My app' }, purpose: 'Sorts what customers write.',
  // What the work is, and what must stay on this computer. OAIY chooses the model.
  agents: [{ id: 'sorter', label: 'Sorter', wants: { work: 'quick', where: 'local' } }],
  budgetUsd: 0, onCode: (code) => { ${say("'Approve this app in OAIY. The code is ' + code")} },
})
const run = await oaiy.openRun({
  requestId: 'job-1', appId: 'my-app', schemaVersion: 1,
  agents: [{ id: 'sorter', instructions: 'Sort each message to the right team.' }],
})
const d = await run.decide({
  requestId: 'message-1', stepId: 'message-1', agentId: 'sorter', stateVersion: 0,
  observation: { message: 'My boiler leaks.' },
  allowedActions: [{ name: 'send_to', arguments: { team: { type: 'string', enum: ['repairs', 'sales'] } } }],
})
${say("d.status === 'decided' ? d.arguments.team + ', says ' + d.model.answered : d.error.message")}`;

/** A classic SoftN app's main.js: `said` is shown by the page, and `sort` is called by a button of it. */
const softnFor = () => `let said = ''

async function sort() {
${ask('OaiyAgents.softn(softn)', (words) => `said = ${words}`).replace(/^(?=.)/gm, '  ')}
}`;
const webFor = (base: string) => ask(`OaiyAgents.http({ origin: '${base}' })`, (words) => `console.log(${words})`);

const pythonFor = (base: string) => `import json, time, urllib.request

def oaiy(method, path, body=None, token=None):
    headers = {"content-type": "application/json"}
    if token: headers["authorization"] = "Bearer " + token
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request("${base}/api/orchestration" + path, data, headers, method=method)
    with urllib.request.urlopen(request) as reply:
        return json.load(reply)

ask = oaiy("POST", "/requests", {
    "app": {"id": "my-script", "name": "My script"}, "purpose": "Answers a question.",
    "agents": [{"id": "writer", "wants": {"work": "everyday"}}],
})
print("Approve it in OAIY. The code is", ask["code"])
while (said := oaiy("GET", "/requests/" + ask["requestId"]))["status"] == "pending":
    time.sleep(1.5)

# OpenAI's own chat format. "model" is the agent's name: OAIY chooses the model behind it.
reply = oaiy("POST", "/v1/chat/completions", {
    "model": "writer", "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
}, said["token"])
print(reply["choices"][0]["message"]["content"], "-", reply["model"])`;

const KINDS = [
  { id: 'softn', name: 'SoftN app', client: true, hint: 'Put the client file in the app and load it in index.html with <script src="oaiy-agents.js"></script>. In the Agent, New SoftN app → Rock Paper Scissors is a whole one to start from.', code: softnFor },
  { id: 'web', name: 'FormLogic or web page', client: true, hint: 'Put the client file beside the page and load it before this. The page talks to the OAIY on the computer it is open on, and you let each address in yourself.', code: () => webFor(API_BASE) },
  { id: 'program', name: 'Program', client: false, hint: 'Any language can do this. In Python, with nothing to install:', code: () => pythonFor(API_BASE) },
] as const;

export default function OrchestrationConnect() {
  const [kind, setKind] = useState<(typeof KINDS)[number]['id']>('softn');
  const shown = KINDS.find((k) => k.id === kind)!;
  const code = shown.code();
  return (
    <section className="service-section">
      <h3 className="section-title">
        <Plug size={17} aria-hidden />
        Connect an app
      </h3>
      <p className="form-hint">
        The address is <code>{API_BASE}/api/orchestration</code>. The app needs no key and holds none: it asks, you approve it here, and it gets a pass that ends by
        itself.
      </p>
      <div className="connect-kinds" role="group" aria-label="What kind of app">
        {KINDS.map((k) => (
          <button key={k.id} className="btn-tiny" aria-pressed={k.id === kind} onClick={() => setKind(k.id)}>
            {k.name}
          </button>
        ))}
      </div>
      <p className="form-hint">{shown.hint}</p>
      <pre className="connect-code" tabIndex={0}>{code}</pre>
      <div className="banner-actions">
        <CopyButton value={code} label="Copy the example" text="Copy the example" />
        {shown.client && <CopyButton value={CLIENT} label="Copy the client file, oaiy-agents.js" text="Copy oaiy-agents.js" />}
      </div>
    </section>
  );
}
