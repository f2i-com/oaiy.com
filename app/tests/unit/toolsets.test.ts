import { afterEach, describe, expect, it, vi } from 'vitest';
import { Agent, breaksOff, GO_ON_NUDGE, type AgentEvent, type AgentOptions } from '../../src/agent/agent';
import { readPlan, TOOLS, type Plan } from '../../src/agent/tools';
import { chosenToolSet, ownCall, parseToolSet, runsOf, toolSetFor, type ToolSet } from '../../src/agent/toolsets';
import type { WebAccess } from '../../src/agent/web';
import { NetGate } from '../../src/gate/netgate';
import { Vfs } from '../../src/vfs/vfs';
import { fakeProvider, LOCAL } from './fakeProvider';

afterEach(() => void vi.unstubAllGlobals());
const ajax = toolSetFor('ajax')!;
const call = (name: string, input: Record<string, unknown>) => ({ id: 'c', name, input });

describe('which tools a model is offered', () => {
  it('goes by its name, unless Engines says otherwise', () => {
    for (const model of ['ajax', 'Ajax-9B-GGUF', 'someone/Ajax-9B', 'E:\\models\\ajax-base-Q4_K_M.gguf', 'ajax:9b']) expect(toolSetFor(model)?.name, model).toBe('ajax');
    for (const model of ['qwen3.5-9b', 'ajaxian-7b', 'ajax/other-model', '', undefined]) expect(toolSetFor(model), String(model)).toBeNull();
    expect(chosenToolSet(undefined, 'ajax')).toBe(ajax);
    expect(chosenToolSet('oaiy', 'ajax')).toBeNull();
    expect(chosenToolSet('ajax', 'my-own-name')).toBe(ajax);
    expect(chosenToolSet('nothing', 'x')).toEqual({ error: 'OAIY has no tool set called "nothing"' });
    expect(chosenToolSet({ error: 'cannot be read' }, 'x')).toEqual({ error: 'cannot be read' });
    expect(chosenToolSet({ tools: [{ name: 'sh', runs: 'sandbox_shell' }] }, 'x')).toMatchObject({ name: 'its own', others: true, tools: [{ name: 'sh' }] });
  });

  it('a list that cannot be used says what is wrong with it', () => {
    const wrong = (v: unknown) => (parseToolSet(v) as { error: string }).error;
    expect(wrong([])).toContain('not a list of tools');
    expect(wrong({ tools: [] })).toContain('no "tools"');
    expect(wrong({ tools: [{ name: 'a b', runs: 'grep' }] })).toContain('tool 1 has no name');
    expect(wrong({ tools: [{ name: 'a' }] })).toContain('a: say which of OAIY\'s tools runs it');
    expect(wrong({ tools: [{ name: 'a', runs: 'grep' }, { name: 'a', runs: 'glob' }] })).toContain('two tools named a');
    expect(wrong({ tools: [{ name: 'a', runs: 'grep', rename: { x: 1 } }] })).toContain('"rename"');
    expect(wrong({ tools: [{ name: 'a', runs: 'grep', cases: {} }] })).toContain('needs "by"');
    expect(wrong({ tools: [{ name: 'a', runs: 'grep', parameters: { type: 'array' } }] })).toContain('"parameters"');
  });
});

describe('Ajax\'s tools', () => {
  it('each run a tool OAIY has, with arguments it takes', () => {
    for (const tool of ajax.tools) {
      for (const runs of runsOf(tool)) {
        const spec = TOOLS.find((t) => t.name === runs);
        expect(spec, `${tool.name} -> ${runs}`).toBeDefined();
        const has = Object.keys((spec!.parameters as { properties?: object }).properties ?? {});
        // (web_fetch takes more where a desktop opens the web; the plan is read from text: readPlan)
        const more = runs === 'web_fetch' ? ['urls', 'query'] : runs === 'update_plan' ? ['plan'] : [];
        for (const arg of Object.keys((tool.parameters as { properties: object }).properties)) expect([...has, ...more], `${tool.name}.${arg}`).toContain(tool.rename?.[arg] ?? arg);
      }
    }
  });

  it('become OAIY\'s calls', () => {
    const own = (name: string, input: Record<string, unknown>) => {
      const c = ownCall(ajax, call(name, input), TOOLS);
      return c && [c.name, c.input];
    };
    expect(own('bash', { command: 'ls', timeout: 5 })).toEqual(['sandbox_shell', { command: 'ls' }]);
    expect(own('python', { code: 'print(1)' })).toEqual(['code_run', { code: 'print(1)', language: 'python' }]);
    expect(own('web_search', { query: 'tides', time_filter: 'week' })).toEqual(['web_search', { query: 'tides', period: 'week' }]);
    expect(own('private_browser', { action: 'snapshot' })).toEqual(['browser', { action: 'look' }]);
    expect(own('private_browser', { action: 'fill', selector: '@e3', value: 'a' })).toEqual(['browser', { action: 'fill', target: '@e3', text: 'a' }]);
    expect(own('private_browser', { action: 'click', target: '@e3', selector: '#x' })).toEqual(['browser', { action: 'click', target: '@e3' }]);
    expect(own('ls', {})).toEqual(['list_files', {}]);
    expect(own('edit_file', { path: 'a', old_string: 'x', new_string: '' })).toEqual(['edit_file', { path: 'a', old_string: 'x', new_string: '' }]);
    expect(own('softn_check', {})).toBeNull();
    // (its plan is text, which update_plan's own parameters do not speak of)
    expect(readPlan(ownCall(ajax, call('update_plan', { plan: '- [x] Read it\n- [ ] Write it', note: 'x' }), TOOLS)!.input).items.map((i) => i.text)).toEqual(['Read it', 'Write it']);
  });
});

describe('a plan written another way', () => {
  it('is read from text, and under the names other agents use', () => {
    expect(readPlan({ plan: '# Build the page\n- [x] Read the files\n- [>] Write it\n- [ ] Check it' })).toEqual({
      goal: 'Build the page',
      items: [{ text: 'Read the files', status: 'done' }, { text: 'Write it', status: 'active' }, { text: 'Check it', status: 'pending' }],
    });
    expect(readPlan({ plan: '1. Read\n2) Write' }).items.map((i) => i.text)).toEqual(['Read', 'Write']);
    // what stands under a heading that says so is done, and a heading or a sentence is no step
    const steps = (plan: string, current: Plan | null = null) => readPlan({ plan }, current).items.map((i) => `${i.status}: ${i.text}`);
    expect(steps('# Bill\n\n## Steps Completed\n- Made the folder\n\n## Next\n- Try it\n\nIt splits a bill.')).toEqual(['done: Made the folder', 'pending: Try it']);
    expect(steps('# Bill - Complete\n\nAll steps done and tested:\n1. ✓ Fields\n2. Clear button')).toEqual(['done: Fields', 'done: Clear button']);
    expect(steps('# To-Do List App Complete\n1. index.html: a form\n2. [ ] Try it')).toEqual(['done: index.html: a form', 'pending: Try it']);
    expect(steps('# Split Bill App - Complete\n\nThe bill splitter app is complete with:\n- A form\n- Rounding\n\nAll tests passed.')).toEqual(['done: A form', 'done: Rounding']);
    expect(steps('# List - Complete and Tested\n\n## Features\n- Adds\n\n## Still to do\n- Deletes\n\n# Ship it\n- Send')).toEqual(['done: Adds', 'pending: Deletes', 'pending: Send']);
    expect(steps('# Chores App Complete\n\nAll three components are implemented:\n- index.html: a form\n- app.js: a list\n\nFiles to change:\n- styles.css')).toEqual(['done: index.html: a form', 'done: app.js: a list', 'pending: styles.css']);
    expect(steps('# Setup - Done\nThen the tests:\n- Write them')).toEqual(['pending: Write them']);
    expect(steps('# Complete the page\n- [ ] Write it\n- ✅ Read it')).toEqual(['pending: Write it', 'done: Read it']);
    const now: Plan = { goal: 'Bill', items: [{ text: 'Write it', status: 'done' }, { text: 'Try it', status: 'active' }] };
    expect(steps('1. Write the page\n2. Write app.js:\n   - load the tasks\n   - show them\n3. Add "Milk" ✓\n   - [ ] and "Eggs"')).toEqual(['pending: Write the page', 'pending: Write app.js:', 'done: Add "Milk"', 'pending: and "Eggs"']);
    expect(steps('# Bill', now)).toEqual(['done: Write it', 'active: Try it']);
    expect(steps('# Bill - Done\n\nEvery feature works.', now)).toEqual(['done: Write it', 'done: Try it']);
    // a word on how it goes, in place of a list: what is to come is the step, and where nothing is, it is done
    expect(steps('Step 1 complete. Now try the app: add a few books.')).toEqual(['pending: Now try the app: add a few books.']);
    expect(steps('Step 1: Done. App built and checked.\nStep 2-3: Done.\nStep 4: Done. Now try it.\nStep 5: Complete the page')).toEqual(['done: Step 1: Done. App built and checked.', 'done: Step 2-3: Done.', 'pending: Now try it.', 'pending: Step 5: Complete the page']);
    expect(steps('Step 1: App built and checked.\nStep 2: Files written.\nAll done.')).toEqual(['done: Step 1: App built and checked.', 'done: Step 2: Files written.']);
    expect(steps('# Runs\n**Goal:** keep my runs.\n**Files to write:**\n- app.js\n- **index.html**')).toEqual(['pending: app.js', 'pending: index.html']);
    expect(steps('Step 1 complete. The app works: three books added. Final check passed.')).toEqual(['done: Step 1 complete. The app works: three books added. Final check passed.']);
    expect(steps('Step 1 done. Step 2: Change manifest.json.')).toEqual(['pending: Step 2: Change manifest.json.']);
    expect(steps('Complete the page')).toEqual(['pending: Complete the page']);
    expect(() => readPlan({ plan: '# Bill' })).toThrow('there are no steps in it');
    expect(readPlan({ plan: 'Read it\nWrite it' }, { goal: 'The page', items: [] })).toMatchObject({ goal: 'The page', items: [{ text: 'Read it' }, { text: 'Write it' }] });
    expect(readPlan({ todos: [{ content: 'Read', status: 'in_progress', priority: 'high' }, { content: 'Write', status: 'completed' }] }).items).toEqual([{ text: 'Read', status: 'active' }, { text: 'Write', status: 'done' }]);
    expect(() => readPlan({ plan: ' ' })).toThrow('items is empty');
  });
});

describe('an agent whose model has tools of its own', () => {
  const web: WebAccess = {
    fetch: async (url) => ({ url, status: 200, contentType: 'text/plain', cut: false, bytes: new TextEncoder().encode('High water 09:14') }),
    search: async () => ({ url: 'https://s.example', status: 200, contentType: 'application/json', cut: false, bytes: new TextEncoder().encode('{"results":[{"url":"https://tides.example/","title":"Tides","content":"daily"}]}'), engine: 'searxng' }),
    browser: async () => ({ url: 'https://tides.example/', title: 'Tides', lines: ['- text: High water 09:14'] }),
  };
  const agentWith = (set: ToolSet | null, more: Partial<AgentOptions> = {}) => {
    const vfs = new Vfs();
    vfs.writeFile('/notes/a.md', 'hello\n', { parents: true });
    return { vfs, agent: new Agent({ vfs, gate: new NetGate(), provider: () => LOCAL, projectSummary: () => 'A project.', discoverTools: () => true, toolSet: () => set, web: () => web, ...more }) };
  };
  const names = (body: Record<string, unknown>) => (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
  const run = async (agent: Agent, text: string) => {
    const events: AgentEvent[] = [];
    await agent.run(text, (e) => events.push(e));
    return events;
  };

  it('samples the model another way while it builds an app, where the set says so', async () => {
    const provider = fakeProvider('openai', [{ calls: [{ name: 'guide', input: { topic: 'app' } }] }, { text: 'Read.' }]);
    await run(agentWith(ajax).agent, 'Hello there.');
    expect(provider.bodies.map((b) => b.temperature)).toEqual([1, 0.6]);
    expect(provider.bodies.map((b) => b.top_p)).toEqual([0.95, 0.95]);
    expect(provider.bodies[1]).not.toHaveProperty('coding');
    // (a request for an app brings the guide with it)
    const asked = fakeProvider('openai', [{ text: 'Which?' }]);
    await run(agentWith(ajax).agent, 'Make a SoftN app that keeps a list.');
    expect(asked.bodies[0].temperature).toBe(0.6);
    const own = (sampling: unknown) => parseToolSet({ name: 'x', sampling, tools: [{ name: 'sh', runs: 'sandbox_shell' }] });
    expect(own({ coding: { temperature: 0.5, top_p: 9 } })).toMatchObject({ sampling: { coding: { temperature: 0.5 } } });
    expect(own({ coding: { temperature: 9 } })).not.toHaveProperty('sampling');
  });

  it('lists them, runs OAIY\'s in their place, and keeps the model\'s own words in its history', async () => {
    const provider = fakeProvider('openai', [
      { calls: [{ name: 'web_search', input: { query: 'tides', time_filter: 'day' } }] },
      { calls: [{ name: 'private_browser', input: { action: 'snapshot' } }, { name: 'ls', input: { path: 'notes' } }] },
      { calls: [{ name: 'use_tool', input: { name: 'file_info', arguments: { path: 'notes/a.md' } } }] },
      { calls: [{ name: 'find_tools', input: {} }] },
      { text: 'High water is at 09:14.' },
    ]);
    const { agent } = agentWith(ajax);
    const events = await run(agent, 'When is high water?');
    expect(names(provider.bodies[0]!)).toEqual([...ajax.tools.map((t) => t.name), 'guide', 'find_tools', 'use_tool']);
    expect(provider.bodies[0]).toMatchObject({ temperature: 1, top_p: 0.95 });
    const system = (provider.bodies[0]!.messages as Array<{ content: string }>)[0]!.content;
    expect(system).toContain('private_browser');
    expect(system).not.toContain('update_plan');
    const ran = events.flatMap((e) => (e.type === 'tool_call' ? [[e.call.name, e.call.input]] : []));
    expect(ran).toEqual([['web_search', { query: 'tides', period: 'day' }], ['browser', { action: 'look' }], ['list_files', { path: 'notes' }], ['file_info', { path: 'notes/a.md' }], ['find_tools', {}]]);
    const results = events.flatMap((e) => (e.type === 'tool_result' ? [e.result] : []));
    expect(results.map((r) => r.isError)).toEqual([false, false, false, false, false]);
    expect(results[1]!.content).toContain('High water 09:14');
    expect(results[2]!.content).toContain('a.md');
    // (find_tools tells of OAIY's others, and not of those the model has by its own names)
    expect(results[4]!.content).toContain('softn_check');
    expect(results[4]!.content).not.toMatch(/sandbox_shell|code_run|list_files|\bbrowser \(/);
    const history = JSON.stringify(provider.bodies[2]!.messages);
    expect(history).toContain('private_browser');
  });

  it('has only those it can run: none of the web\'s with no desktop, or with the internet off', async () => {
    for (const more of [{ web: () => null }, { gate: new NetGate({ mode: 'blocked', allow: [], deny: [] }) }] as Array<Partial<AgentOptions>>) {
      const provider = fakeProvider('openai', [{ text: 'Hello.' }]);
      await run(agentWith(ajax, more).agent, 'Hi');
      expect(names(provider.bodies[0]!)).toContain('bash');
      expect(names(provider.bodies[0]!)).not.toContain('private_browser');
      expect(names(provider.bodies[0]!)).not.toContain('web_search');
    }
  });

  it('that breaks off at a step it announced is asked, once for each, to take it', async () => {
    for (const s of ["It's in /tmp. I need to move it back. Let me do that:", 'The file was moved.\n\nNow I’ll run it again…', "Let's put it back..."]) expect(breaksOff(s), s).toBe(true);
    for (const s of ['Here is what I found:', 'The file is back. Let me know if you want more.', "I'll leave it there.", 'If you like, I’ll add a test:', 'Let me put it back:\n\nDone.', '']) expect(breaksOff(s), s).toBe(false);
    const provider = fakeProvider('openai', [
      { calls: [{ name: 'ls', input: { path: 'notes' } }] },
      { text: "It is there. Let me read it:" },
      { calls: [{ name: 'read_file', input: { path: 'notes/a.md' } }] },
      { text: 'It says hello.' },
    ]);
    const { agent } = agentWith(ajax);
    const events = await run(agent, 'What does the note say?');
    expect(JSON.stringify(provider.bodies[2]!.messages)).toContain(GO_ON_NUDGE.slice(0, 60));
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(1);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'It says hello.' });
    // (again with nothing done in between: left there)
    const twice = fakeProvider('openai', [{ calls: [{ name: 'ls', input: {} }] }, { text: 'Let me read it:' }, { text: 'Let me read the note now:' }]);
    await run(agentWith(ajax).agent, 'What does the note say?');
    expect(twice.bodies).toHaveLength(3);
  });

  it('may be kept to its own alone, and a conversation with a person keeps its own tools', async () => {
    const only = parseToolSet({ name: 'mine', others: false, tools: [{ name: 'sh', runs: 'sandbox_shell', parameters: { type: 'object', properties: { cmd: { type: 'string' } } }, rename: { cmd: 'command' } }] }) as ToolSet;
    let provider = fakeProvider('openai', [{ text: 'Hello.' }]);
    await run(agentWith(only).agent, 'Hi');
    expect(names(provider.bodies[0]!)).toEqual(['sh']);
    expect(provider.bodies[0]!.temperature).toBeUndefined();
    // (and a call of one it was not offered does not run, by its own name or through use_tool)
    fakeProvider('openai', [{ calls: [{ name: 'write_file', input: { path: 'x.md', content: 'x' } }, { name: 'use_tool', input: { name: 'write_file', arguments: { path: 'y.md', content: 'y' } } }] }, { text: 'Done.' }]);
    const kept = agentWith(only);
    const tried = await run(kept.agent, 'Write it');
    expect(tried.flatMap((e) => (e.type === 'tool_result' ? [e.result.isError] : []))).toEqual([true, true]);
    expect(kept.vfs.exists('/x.md') || kept.vfs.exists('/y.md')).toBe(false);
    provider = fakeProvider('openai', [{ text: 'Hello.' }]);
    await run(agentWith(ajax, { conversation: true, tools: TOOLS.filter((t) => t.name === 'read_file') }).agent, 'Hi');
    expect(names(provider.bodies[0]!)).toEqual(['read_file']);
  });

  it('has the pages it opened keep to /internet as it is changed', async () => {
    fakeProvider('openai', [{ calls: [{ name: 'private_browser', input: { action: 'open', url: 'https://tides.example/' } }] }, { text: 'Open.' }]);
    const gate = new NetGate();
    const asked: unknown[] = [];
    const { agent } = agentWith(ajax, { gate, web: () => ({ ...web, browser: async (a, g) => { asked.push([a.action, g.mode, g.deny]); return { url: 'https://tides.example/', title: 'Tides', lines: [] }; } }) });
    await run(agent, 'Open the tides');
    gate.denyHost('ads.example');
    gate.setMode('open');
    gate.setMode('blocked');
    gate.setMode('open');
    expect(asked).toEqual([['open', 'open', []], ['rules', 'open', ['ads.example']], ['close', 'blocked', ['ads.example']]]);
  });

  it('a model with none gets OAIY\'s own, the web\'s everyday ones among them', async () => {
    const provider = fakeProvider('openai', [{ calls: [{ name: 'browser', input: { action: 'open', url: 'https://tides.example/' } }] }, { text: 'Hello.' }]);
    const events = await run(agentWith(null).agent, 'Hi');
    expect(names(provider.bodies[0]!)).toEqual(expect.arrayContaining(['read_file', 'web_search', 'web_fetch', 'browser', 'find_tools', 'use_tool']));
    // (in short: it is read before the first word of each conversation)
    const tool = (provider.bodies[0] as { tools: Array<{ function: { name: string; description: string } }> }).tools.find((t) => t.function.name === 'browser')!.function;
    expect(tool.description).toContain('ref (e12)');
    expect(JSON.stringify(tool).length).toBeLessThan(1300);
    const done = events.find((e) => e.type === 'tool_result');
    expect(done?.type === 'tool_result' && !done.result.isError).toBe(true);
  });
});
