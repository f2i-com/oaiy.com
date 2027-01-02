import { afterEach, describe, expect, it, vi } from 'vitest';
import { Agent, HARDER_THINKING, announcesWork, contractNote, readingStatus, repetitionNote, unlistedCalls, quotedCalls, type AgentEvent } from '../../src/agent/agent';
import { TOOLS, browserHint, planAfter, planChanges, readPlan, runTool, runawayNesting, settlePlan, type PreviewHost } from '../../src/agent/tools';
import { NetGate } from '../../src/gate/netgate';
import { Vfs } from '../../src/vfs/vfs';
import { OpenAIStream } from '../../src/agent/providers/stream';
import type { PreviewTarget } from '../../src/preview/preview';
import { flagPicture } from '../../src/agent/review';
import { EMPTY_MEDIA } from '../../src/agent/media';
import { ANTHROPIC, LOCAL, OPENAI, fakeProvider } from './fakeProvider';
import type { ProviderConfig } from '../../src/agent/providers/types';

afterEach(() => vi.unstubAllGlobals());

function setup(provider: ProviderConfig) {
  const vfs = new Vfs();
  vfs.writeFile('/src/app.js', 'const greeting = "hello";\nconsole.log(greeting);\n', { parents: true });
  const agent = new Agent({ vfs, gate: new NetGate(), provider: () => provider, projectSummary: () => 'Project: demo' });
  const events: AgentEvent[] = [];
  return { vfs, agent, events, emit: (e: AgentEvent) => events.push(e) };
}

describe.each([
  ['anthropic', ANTHROPIC],
  ['openai', OPENAI],
] as const)('the agent loop over %s', (wire, provider) => {
  it('reads, edits, and answers', async () => {
    const fake = fakeProvider(wire, [
      { text: 'Let me look.', calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] },
      { calls: [{ name: 'edit_file', input: { path: '/src/app.js', old_string: '"hello"', new_string: '"hi there"' } }] },
      { text: 'Changed the greeting.' },
    ]);
    const { vfs, agent, events, emit } = setup(provider);
    await agent.run('change the greeting', emit);
    expect(vfs.readText('/src/app.js')).toContain('"hi there"');
    const done = events.find((e) => e.type === 'done');
    expect(done).toMatchObject({ type: 'done', text: 'Changed the greeting.', steps: 3 });
    expect(events.filter((e) => e.type === 'text').map((e) => (e as { delta: string }).delta).join('')).toContain('Let me look.');
    // The first request carries the project summary; tool results go back.
    expect(JSON.stringify(fake.bodies[0])).toContain('Project: demo');
    expect(JSON.stringify(fake.bodies[1])).toContain('1\\tconst greeting');
    expect(fake.bodies[0].stream).toBe(true);
    if (wire === 'anthropic') {
      expect(fake.headers[0]['anthropic-dangerous-direct-browser-access']).toBe('true');
      expect(fake.urls[0]).toContain('/v1/messages');
    } else {
      expect(fake.urls[0]).toContain('/chat/completions');
      expect(fake.bodies[0].max_completion_tokens).toBeDefined();
    }
  });

  it('refuses an edit to a file it has not read, and the model recovers', async () => {
    fakeProvider(wire, [
      { calls: [{ name: 'edit_file', input: { path: 'src/app.js', old_string: 'hello', new_string: 'bye' } }] },
      (body) => {
        expect(JSON.stringify(body)).toContain('read /src/app.js before you edit it');
        return { calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] };
      },
      { calls: [{ name: 'edit_file', input: { path: 'src/app.js', old_string: 'hello', new_string: 'bye' } }] },
      { text: 'done' },
    ]);
    const { vfs, agent, emit } = setup(provider);
    await agent.run('say bye', emit);
    expect(vfs.readText('/src/app.js')).toContain('"bye"');
  });
});

describe('tool rules', () => {
  it('an ambiguous edit is refused with a count, a missing one shows the nearest lines', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] },
      { calls: [{ name: 'edit_file', input: { path: 'src/app.js', old_string: 'greeting', new_string: 'x' } }] },
      (body) => {
        expect(JSON.stringify(body)).toContain('matches 2 places');
        return { calls: [{ name: 'edit_file', input: { path: 'src/app.js', old_string: 'const greting = ', new_string: 'x' } }] };
      },
      (body) => {
        expect(JSON.stringify(body)).toContain('closest lines');
        return { text: 'ok' };
      },
    ]);
    const { agent, emit } = setup(OPENAI);
    await agent.run('go', emit);
  });

  it('a local OpenAI-compatible server gets max_tokens, not max_completion_tokens', async () => {
    const fake = fakeProvider('openai', [{ text: 'hi' }]);
    const { agent, emit } = setup(LOCAL);
    await agent.run('hello', emit);
    expect(fake.urls[0]).toBe('http://localhost:11434/v1/chat/completions');
    expect(fake.bodies[0].max_tokens).toBeDefined();
    expect(fake.bodies[0].max_completion_tokens).toBeUndefined();
    // No media service: no media instructions to pay for in a small window.
    expect(JSON.stringify(fake.bodies[0])).not.toContain('create_voice');
  });

  it('loads media and video editing tools on demand, and omits them on small context windows', async () => {
    const names = (body: Record<string, unknown>) => (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
    // Small context window (< 16k): stays lean even when the request is about video.
    const small = fakeProvider('openai', [{ text: 'hi' }]);
    await setup({ ...LOCAL, contextTokens: 12_000 }).agent.run('trim this video clip', () => {});
    expect(names(small.bodies[0])).toContain('read_file');
    expect(names(small.bodies[0])).not.toContain('media_compose');
    expect(names(small.bodies[0])).not.toContain('video_project');
    expect(names(small.bodies[0])).not.toContain('edit_image');

    // Larger window on a plain coding task: stays lean without unused media/video editing schemas.
    const plain = fakeProvider('openai', [{ text: 'hi' }]);
    await setup({ ...LOCAL, contextTokens: 32_000 }).agent.run('hello', () => {});
    expect(names(plain.bodies[0])).not.toContain('media_compose');
    expect(names(plain.bodies[0])).not.toContain('video_project');
    expect(names(plain.bodies[0])).not.toContain('edit_image');

    // Image-only workspace loads image editing tools without pulling in heavy video timeline schemas.
    const imgFake = fakeProvider('openai', [{ text: 'hi' }]);
    const imgSetup = setup({ ...LOCAL, contextTokens: 16_000 });
    imgSetup.vfs.writeFile('/logo.png', new Uint8Array([137, 80, 78, 71]));
    await imgSetup.agent.run('hello', () => {});
    expect(names(imgFake.bodies[0])).toEqual(expect.arrayContaining(['edit_image', 'media_info']));
    expect(names(imgFake.bodies[0])).not.toContain('video_project');
    expect(names(imgFake.bodies[0])).not.toContain('apply_lipsync');

    // A video request (or a workspace with a video clip) unlocks the full video editing toolkit — even on a 16k window.
    const videoReq = fakeProvider('openai', [{ text: 'hi' }]);
    await setup({ ...LOCAL, contextTokens: 16_000 }).agent.run('trim this video clip and add subtitles', () => {});
    expect(names(videoReq.bodies[0])).toEqual(
      expect.arrayContaining(['media_info', 'video_frames', 'video_split', 'media_compose', 'edit_image', 'inspect_video', 'check_lipsync', 'apply_lipsync', 'video_project']),
    );

    // Calling guide(topic: "video") mid-conversation unlocks the editing tools from the next step on.
    const guided = fakeProvider('openai', [
      { calls: [{ name: 'guide', input: { topic: 'video' } }] },
      { text: 'ok' },
    ]);
    await setup({ ...LOCAL, contextTokens: 32_000 }).agent.run('hello', () => {});
    expect(names(guided.bodies[0])).not.toContain('video_project');
    expect(names(guided.bodies[1])).toEqual(expect.arrayContaining(['media_info', 'video_frames', 'video_split', 'media_compose', 'video_project', 'edit_image']));
  });

  it('keeps the system prompt short: the guides and the app tools come when the work needs them', async () => {
    const names = (body: Record<string, unknown>) => (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
    const system = (body: Record<string, unknown>) => String((body.messages as Array<{ content: unknown }>)[0].content);
    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video', speechModel: 'speech' };
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'guide', input: { topic: 'app' } }] },
      { text: 'ok' },
    ]);
    const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => media });
    await agent.run('hello', () => {});
    // A request with no guide to it: a few lines, nothing about apps or videos, no app tools.
    expect(system(fake.bodies[0]).length).toBeLessThan(1500);
    expect(system(fake.bodies[0])).not.toMatch(/SoftN|softn_|script\.md/);
    expect(names(fake.bodies[0])).not.toContain('softn_docs');
    expect(names(fake.bodies[0])).toContain('guide');
    // The app guide read: it and the app tools from the next step on.
    expect(system(fake.bodies[1])).toContain('A SoftN app is a folder');
    expect(names(fake.bodies[1])).toContain('softn_docs');
  });

  it('gives the web guide and the page tools with a web page to work on', async () => {
    const names = (body: Record<string, unknown>) => (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
    const system = (body: Record<string, unknown>) => String((body.messages as Array<{ content: unknown }>)[0].content);
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'write_file', input: { path: 'site/index.html', content: '<h1>Hi</h1>\n' } }] },
      { text: 'ok' },
    ]);
    const vfs = new Vfs();
    await new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '' }).run('hello', () => {});
    // Nothing about pages before there is one.
    expect(names(fake.bodies[0])).not.toContain('page_check');
    expect(names(fake.bodies[0])).not.toContain('preview_screenshot');
    expect(system(fake.bodies[0])).not.toContain('The web guide:');
    // A page written: the guide and the page tools, screenshots and screen sizes from the next step on.
    expect(system(fake.bodies[1])).toContain('The web guide:');
    expect(names(fake.bodies[1])).toEqual(expect.arrayContaining(['page_check', 'page_inspect', 'page_interact', 'preview_screenshot', 'preview_viewport']));
    expect(names(fake.bodies[1])).not.toContain('softn_check');
    // A request for a website reads the guide with it.
    const site = fakeProvider('openai', [{ text: 'ok' }]);
    await new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '' }).run('Build me a landing page for my bakery', () => {});
    expect(system(site.bodies[0])).toContain('The web guide:');
    expect(system(site.bodies[0])).not.toContain('A SoftN app is a folder');
  });

  it('reads the guide a request plainly asks for, and a picture made without one waits for it', async () => {
    const system = (body: Record<string, unknown>) => String((body.messages as Array<{ content: unknown }>)[0].content);
    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video', speechModel: 'speech' };
    const film = fakeProvider('openai', [{ text: 'ok' }]);
    await new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => media }).run('Make a sitcom like Seinfeld, about a minute long', () => {});
    expect(system(film.bodies[0])).toContain('The video guide:');
    expect(system(film.bodies[0])).not.toContain('SoftN');
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'generate_image', input: { prompt: 'a cat', path: 'cat.png' } }] },
      (body) => ({ text: JSON.stringify(body.messages).includes('Not made yet. [OAIY] The media guide is now in your instructions') && system(body).includes('The media guide:') ? 'guided' : 'not guided' }),
    ]);
    const vfs = new Vfs();
    const events: AgentEvent[] = [];
    await new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => media }).run('hi, surprise me', (e) => events.push(e));
    expect(vfs.exists('/cat.png')).toBe(false);
    expect(fake.bodies).toHaveLength(2);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'guided' });
  });

  describe('where the tools are found (a local model)', () => {
    const names = (body: Record<string, unknown>) => (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
    const system = (body: Record<string, unknown>) => String((body.messages as Array<{ content: unknown }>)[0].content);
    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video', speechModel: 'speech' };
    const make = (vfs = new Vfs()) =>
      new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 65_536 }), projectSummary: () => '', media: () => media, discoverTools: () => true });

    it('lists the everyday tools and the two that find and run the rest, the same at every step', async () => {
      const vfs = new Vfs();
      vfs.writeFile('/src/app.js', 'let a = 1;\n', { parents: true });
      const fake = fakeProvider('openai', [
        { calls: [{ name: 'find_tools', input: { query: 'make a picture' } }] },
        { calls: [{ name: 'use_tool', input: { name: 'file_info', arguments: { path: 'src/app.js' } } }] },
        { text: 'done' },
      ]);
      const events: AgentEvent[] = [];
      await make(vfs).run('hello', (e) => events.push(e));
      expect(names(fake.bodies[0]).sort()).toEqual(['append_file', 'delete_file', 'edit_file', 'find_tools', 'grep', 'guide', 'list_files', 'read_file', 'rename_file', 'update_plan', 'use_tool', 'write_file']);
      for (const body of fake.bodies.slice(1)) {
        expect(names(body)).toEqual(names(fake.bodies[0]));
        expect(system(body)).toBe(system(fake.bodies[0]));
      }
      // Its instructions and tools some 1,200 tokens, where all of them were some 20,000.
      expect(JSON.stringify(fake.bodies[0].tools).length + system(fake.bodies[0]).length).toBeLessThan(5000);
      // A tool found: what it does and its parameters, as a result.
      const found = JSON.stringify(fake.bodies[1].messages);
      expect(found).toContain('generate_image:');
      expect(found).toContain('Parameters:');
      // One run by name: the tool's own call, as the chat shows it.
      expect(events).toContainEqual(expect.objectContaining({ type: 'tool_call', call: expect.objectContaining({ name: 'file_info' }) }));
      expect(JSON.stringify(fake.bodies[2].messages)).toContain('app.js');
    });

    it('gives a guide as its result, the instructions unchanged; arguments as JSON text are read too', async () => {
      const vfs = new Vfs();
      vfs.writeFile('/notes.txt', 'remember the milk\n');
      const fake = fakeProvider('openai', [
        { calls: [{ name: 'guide', input: { topic: 'app' } }] },
        { calls: [{ name: 'use_tool', input: { name: 'search_file', arguments: '{"path":"notes.txt","pattern":"milk"}' } }] },
        { text: 'ok' },
      ]);
      await make(vfs).run('hello', () => {});
      expect(system(fake.bodies[1])).toBe(system(fake.bodies[0]));
      expect(system(fake.bodies[1])).not.toContain('A SoftN app is a folder');
      expect(JSON.stringify(fake.bodies[1].messages)).toContain('A SoftN app is a folder');
      expect(names(fake.bodies[1])).not.toContain('softn_docs');
      expect(JSON.stringify(fake.bodies[2].messages)).toContain('remember the milk');
    });

    it('gives the app, web and video guides in brief, where a cloud model has them whole', async () => {
      const given = async (topic: string, discover: boolean) => {
        const fake = fakeProvider('openai', [{ calls: [{ name: 'guide', input: { topic } }] }, { text: 'ok' }]);
        const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 65_536 }), projectSummary: () => '', media: () => media, discoverTools: () => discover });
        await agent.run('hello', () => {});
        return system(fake.bodies[1]) + JSON.stringify(fake.bodies[1].messages);
      };
      const [app, web, video] = [await given('app', true), await given('web', true), await given('video', true)];
      const [appWhole, webWhole, videoWhole] = [await given('app', false), await given('web', false), await given('video', false)];
      // The rules kept: where an app's files go, how a page's scripts run, the script's headings the reviewer reads.
      for (const rule of ['A SoftN app is a folder', 'softn_docs', 'softn_interact', "softn_components gives Scene3D's props"]) expect(app).toContain(rule);
      for (const rule of ['Zipp VM', 'page_check', 'page_interact', '390×844']) expect(web).toContain(rule);
      for (const rule of ['## Premise', '## Scene N', '### Shot N', 'Start frame', 'End frame']) expect(video).toContain(rule);
      // Their words fewer: a 3D model's example, the CDN's libraries, the script's every heading's say.
      expect(app).not.toContain('unit cube');
      expect(appWhole).toContain('unit cube');
      expect(web).not.toContain('three.js');
      expect(webWhole).toContain('three.js');
      expect(video).not.toContain('establishing wide shot');
      expect(videoWhole).toContain('establishing wide shot');
      expect(video.length).toBeLessThan(videoWhole.length - 5000);
    });

    it("gives a request's guide with the request, and a picture made before it with the guide", async () => {
      const film = fakeProvider('openai', [{ text: 'ok' }]);
      await make().run('Make a sitcom like Seinfeld, about a minute long', () => {});
      expect(system(film.bodies[0])).not.toContain('The video guide');
      expect(JSON.stringify(film.bodies[0].messages)).toContain('[OAIY] The video guide follows');
      const vfs = new Vfs();
      const picture = fakeProvider('openai', [
        { calls: [{ name: 'use_tool', input: { name: 'generate_image', arguments: { prompt: 'a cat', path: 'cat.png' } } }] },
        (body) => ({ text: JSON.stringify(body.messages).includes('[OAIY] The media guide follows') ? 'guided' : 'not guided' }),
      ]);
      const events: AgentEvent[] = [];
      await make(vfs).run('hi, surprise me', (e) => events.push(e));
      expect(vfs.exists('/cat.png')).toBe(false);
      expect(picture.bodies).toHaveLength(2);
      expect(events.at(-1)).toMatchObject({ type: 'done', text: 'guided' });
    });

    it('a found tool called by its name, which the server refuses, is asked for again through use_tool', async () => {
      const refused = { error: { status: 422, body: JSON.stringify({ error: { message: 'tool_contract_error: unknown tool file_info; no tool from this batch was executed', code: 'tool_contract_error' } }) } };
      const fake = fakeProvider('openai', [
        refused,
        (body) => ({ text: JSON.stringify(body.messages).includes('file_info is not one of your listed tools') ? 'told' : 'not told' }),
      ]);
      const events: AgentEvent[] = [];
      await make().run('hello', (e) => events.push(e));
      expect(fake.bodies).toHaveLength(2);
      expect(events.at(-1)).toMatchObject({ type: 'done', text: 'told' });
    });

    it('runs what the server refused only because the found tool was called by its own name, where the calls are quoted whole', async () => {
      const wrote = JSON.stringify('<tool_call>\n<function=find_tools>\n<parameter=query>\npage\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=file_info>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>');
      const refused = { error: { status: 422, body: JSON.stringify({ error: { message: `tool_contract_error: unknown tool file_info: Qwen called an undeclared function; no tool from this batch was executed. The model wrote: ${wrote}`, code: 'tool_contract_error' } }) } };
      const fake = fakeProvider('openai', [refused, refused, { text: 'done' }]);
      const events: AgentEvent[] = [];
      await make().run('hello', (e) => events.push(e));
      expect(events.at(-1)).toMatchObject({ type: 'done', text: 'done' });
      // (it is as if it had been called through use_tool, and each time a step went on)
      const sent = JSON.stringify(fake.bodies[1].messages);
      expect(sent).toContain('"name":"use_tool"');
      expect(sent).not.toContain('not one of your listed tools');
      expect(events.filter((e) => e.type === 'tool_result')).toHaveLength(4);
    });

    it('says what a found tool takes with the answer to a call that guessed at it, once in full', async () => {
      const use = (name: string, args: Record<string, unknown>) => ({ calls: [{ name: 'use_tool', input: { name, arguments: args } }] });
      const fake = fakeProvider('openai', [use('file_info', { file: 'a.txt' }), use('file_info', { file: 'b.txt' }), { calls: [{ name: 'read_file', input: { file: 'x' } }] }, { text: 'ok' }]);
      await make().run('hello', () => {});
      const answers = (fake.bodies.at(-1)!.messages as Array<{ role: string; content: string }>).filter((m) => m.role === 'tool').map((m) => m.content);
      expect(answers[0]).toMatch(/\[file_info has no parameter file\. What it takes:\]\nfile_info: [\s\S]*\nParameters: \{/);
      expect(answers[1]).toMatch(/\[file_info has no parameter file: it takes path[^\]]*\.\]$/);
      // (a listed one it has before it already)
      expect(answers[2]).not.toContain('What it takes');
    });

    it('reads quoted calls as they were meant, and not those it would have to guess at', () => {
      const listed = new Set(['use_tool', 'bash']);
      const tools = [{ name: 'softn_check', description: '', parameters: { type: 'object', properties: { app: { type: 'string' }, n: { type: 'integer' } } } }, { name: 'send_text', description: '', parameters: { type: 'object', properties: { to: { type: 'string' } } } }];
      const read = (wrote: string, tail = '') => quotedCalls(`tool_contract_error: unknown tool x: Qwen called an undeclared function; no tool from this batch was executed. The model wrote: ${JSON.stringify(wrote)}${tail}`, listed, tools)?.map(({ name, input }) => ({ name, input }));
      const call = (name: string, ...args: string[][]) => `<tool_call>\n<function=${name}>\n${args.map(([k, v]) => `<parameter=${k}>\n${v}\n</parameter>\n`).join('')}</function>\n</tool_call>`;
      expect(read(call('softn_check', ['app', '12'], ['n', '3']))).toEqual([{ name: 'use_tool', input: { name: 'softn_check', arguments: { app: '12', n: 3 } } }]);
      expect(read(`${call('bash', ['command', 'ls "a b"\n\ncat x'])}\n${call('softn_check')}`)).toEqual([{ name: 'bash', input: { command: 'ls "a b"\n\ncat x' } }, { name: 'use_tool', input: { name: 'softn_check', arguments: {} } }]);
      expect(read('<tool_call>\n{"name": "softn_check", "arguments": {"app": "todo"}}\n</tool_call>')).toEqual([{ name: 'use_tool', input: { name: 'softn_check', arguments: { app: 'todo' } } }]);
      // (cut off, with more around them, of no tool there is, or one value given twice)
      expect(read(call('softn_check', ['app', 'a']), '…')).toBeUndefined();
      expect(read(`${call('softn_check')}<tool_call>\n<function=softn_check>`)).toBeUndefined();
      expect(read(call('made_up'))).toBeUndefined();
      expect(read(call('send_text', ['to', 'a'], ['to', 'b']))).toBeUndefined();
      expect(quotedCalls(`tool_contract_error: tool bash: $: missing command; required arguments: ["command"]. The model wrote: ${JSON.stringify(call('softn_check'))}`, listed, tools)).toBeNull();
      // (Rust's own way of quoting)
      expect(quotedCalls('unknown tool softn_check. The model wrote: "<tool_call><function=softn_check><parameter=app>caf\\u{e9} \\"x\\"</parameter></function></tool_call>"', listed, tools)?.[0]!.input).toEqual({ name: 'softn_check', arguments: { app: 'café "x"' } });
    });

    it('a found tool called by its name beside a listed one is asked for again through use_tool, read from the quoted call', async () => {
      // the Qwen engine's words before it named the tool: the calls quoted (not whole here), find_tools listed and file_info found
      const wrote = '<tool_call><function=find_tools><parameter=query>page</parameter></function></tool_call><tool_call><function=file_info><parameter=path>a.txt</parameter>';
      const refused = { error: { status: 422, body: JSON.stringify({ error: { message: `tool_contract_error: Qwen called an undeclared function; no tool from this batch was executed. The model wrote: "${wrote}"`, code: 'tool_contract_error' } }) } };
      fakeProvider('openai', [refused, (body) => ({ text: JSON.stringify(body.messages).match(/\[OAIY\] ([^,]*) is not one of your listed tools/)?.[1] ?? 'not told' })]);
      const events: AgentEvent[] = [];
      await make().run('hello', (e) => events.push(e));
      expect(events.at(-1)).toMatchObject({ type: 'done', text: 'file_info' });
    });

    it('names the found tools a refused reply called, by the server\'s words or by the calls it quotes', () => {
      const listed = new Set(['find_tools', 'use_tool', 'read_file']);
      const usable = new Set([...listed, 'softn_docs', 'file_info']);
      expect(unlistedCalls('tool_contract_error: unknown tool softn_docs', listed, usable)).toEqual(['softn_docs']);
      expect(unlistedCalls('The model wrote: "<function=find_tools>…<function=softn_docs>…<function=softn_docs>…<function=made_up>"', listed, usable)).toEqual(['softn_docs']);
      expect(unlistedCalls('{"name": "file_info", "arguments": {}} {"name": "read_file"}', listed, usable)).toEqual(['file_info']);
      expect(unlistedCalls('no calls here', listed, usable)).toEqual([]);
    });

    it('lists its tools in brief, and find_tools gives one whole by its name', async () => {
      const fake = fakeProvider('openai', [{ calls: [{ name: 'find_tools', input: { query: 'read_file' } }] }, { text: 'ok' }]);
      await make().run('hello', () => {});
      const read = (fake.bodies[0].tools as Array<{ function: { name: string; description: string; parameters: unknown } }>).find((t) => t.function.name === 'read_file')!;
      expect(read.function.description).not.toContain('char_start');
      expect(JSON.stringify(read.function.parameters)).toContain('char_start');
      expect(JSON.stringify(read.function.parameters)).not.toContain('description');
      expect(JSON.stringify(fake.bodies[1].messages)).toContain('char_start/char_count read raw characters');
    });

    it('is off by default', async () => {
      const fake = fakeProvider('openai', [{ text: 'hi' }]);
      await setup({ ...LOCAL, contextTokens: 32_000 }).agent.run('hello', () => {});
      expect(names(fake.bodies[0])).not.toContain('find_tools');
      expect(names(fake.bodies[0])).toContain('view_image');
    });
  });

  it('a request for a 3D model reads the media guide, which says how one is made when the service makes them', async () => {
    const system = (body: Record<string, unknown>) => String((body.messages as Array<{ content: unknown }>)[0].content);
    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', model3dModel: 'pixal3d' };
    const fake = fakeProvider('openai', [{ text: 'ok' }]);
    await new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => media }).run('Make a 3D model of a desk lamp for my game', () => {});
    expect(system(fake.bodies[0])).toContain('The media guide:');
    expect(system(fake.bodies[0])).toContain('- generate_3d_model makes a 3D model (a GLB mesh) of one object from a picture of it');
    expect((fake.bodies[0].tools as Array<{ function: { name: string } }>).map((t) => t.function.name)).toContain('generate_3d_model');
    // Without a 3D model service, the guide says nothing of it.
    const plain = fakeProvider('openai', [{ text: 'ok' }]);
    await new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => ({ ...media, model3dModel: undefined }) }).run('Make a picture of a desk lamp', () => {});
    expect(system(plain.bodies[0])).toContain('The media guide:');
    expect(system(plain.bodies[0])).not.toContain('generate_3d_model');
  });

  it('a small window with a video service gets the scripted way to a story in brief, and room to work', async () => {
    const fake = fakeProvider('openai', [{ text: 'hi' }]);
    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video', speechModel: 'speech' };
    const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 12_000 }), projectSummary: () => '', media: () => media });
    const events: AgentEvent[] = [];
    await agent.run('make a short film', (e) => events.push(e));
    expect(events.find((e) => e.type === 'error')).toBeUndefined();
    const system = JSON.stringify(fake.bodies[0].messages);
    expect(system).toContain('Plan and script videos first');
    expect(system).toContain('video/NAME/script.md');
    expect(system).toContain('End frame (optional');
    expect(system).toContain('review_video');
    expect(system).not.toContain('Review each frame');
  });

  it('with a video service, a story is scripted shot by shot before anything is made', async () => {
    const fake = fakeProvider('openai', [{ text: 'hi' }]);
    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video', speechModel: 'speech' };
    const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => media });
    await agent.run('make a short film', () => {});
    const system = JSON.stringify(fake.bodies[0].messages);
    expect(system).toContain('video/NAME/) with script.md');
    // Every video is planned and scripted; a vague request becomes a short scene of several shots.
    expect(system).toContain('Every video the user asks for is made from a plan and a script, however short or vague the request');
    expect(system).toContain('told in 3 to 6 shots of varied framing');
    expect(system).toContain('Only when the user asks for exactly one clip is it a single shot');
    // Each shot is a cut or continuous (the motion flowing on from the clip before), the agent's choice.
    expect(system).toContain('Joins: cut (a new framing, place or moment), or continuous from shot 2');
    // One art style for the whole video, carried by every picture's prompt and checked by the reviewer.
    expect(system).toContain('## Style: the look of the whole video');
    // Anything alive, and any part of it, is a character; props are non-living objects.
    expect(system).toContain('any part of one seen on its own (a hand reaching in, a paw) belongs to its character');
    expect(system).toContain('## Props: every non-living object');
    // Characters, props and places from the user's pictures are made from them.
    expect(system).toContain('A character from a picture the user gave says so (From: uploads/NAME.jpg)');
    expect(system).toContain("the same person, recognisably, in the video's Style.");
    expect(system).toContain("Every picture's prompt ends with that Style line, word for word");
    expect(system).toContain("Every generate_image prompt below ends with the script's Style line.");
    expect(system).toContain('Cut or continuous is your choice, shot by shot.');
    expect(system).toContain('A continuous shot instead starts on the last frame the clip it continues really ended on');
    expect(system).toContain('trim the first frame of each continuous clip (start: 0.04)');
    for (const line of ['## Premise:', '## Characters:', '## Props:', '## Scene 2:', 'Start frame:', 'End frame:', 'Video:', 'Dialogue:', 'Sound:']) expect(system).toContain(line);
    expect(system).toMatch(/read it all back and revise it with edit_file until: the story holds together/);
    // Reference images with neutral faces on blank white; the frames give the expressions, and props are made first.
    expect(system).toContain('facing the camera with a neutral expression, on a blank white background');
    expect(system).toContain('never left neutral');
    expect(system).toContain("a. Each character's reference image (frame: character; neutral expression, blank white background) and saved voice, and each key prop's reference image");
    // Each scene's empty background; every picture reviewed as it is made, and made again when sent back.
    expect(system).toContain('a Background line: the empty place');
    expect(system).toContain("b. Each scene's background (frame: background, scene: its number)");
    expect(system).toMatch(/Every picture saved in the video's folder is reviewed as soon as it is made, before anything else.*A picture sent back is made again at the same path/);
    // The start frame made new from the background and references; the optional end frame an edit of the start frame.
    expect(system).toMatch(/c\. Then shot by shot, in order\. Its start frame \(frame: start, shot: its number\).*made new with generate_image from the scene's background.*Never use a character's or prop's reference image itself as a frame\./);
    expect(system).toContain('make its optional end frame (frame: end, shot: its number) by editing the start frame: give the start frame as the first reference image');
    expect(system).toContain('save_last_frame');
    expect(system).toContain('review_video');
    // End frames are optional, and Video describes chronological motion forward (or to the end frame when used).
    expect(system).toContain('End frame: optional');
    expect(system).toContain('Video: the motion from the start frame forward (or to the end frame when one is used), in order');
    expect(system).toContain('Comedy & storytelling craft:');
  });

  it('write_file needs a full read before it replaces an existing file', async () => {
    fakeProvider('anthropic', [
      { calls: [{ name: 'write_file', input: { path: 'src/app.js', content: 'gone' } }] },
      (body) => {
        expect(JSON.stringify(body)).toContain('before you replace it');
        return { calls: [{ name: 'write_file', input: { path: 'notes/new.md', content: '# new' } }] };
      },
      { text: 'ok' },
    ]);
    const { vfs, agent, emit } = setup(ANTHROPIC);
    await agent.run('go', emit);
    expect(vfs.readText('/src/app.js')).toContain('hello');
    expect(vfs.readText('/notes/new.md')).toBe('# new');
  });

  it('append_file writes a long document in parts, and the parts can then be edited', async () => {
    fakeProvider('anthropic', [
      { calls: [{ name: 'append_file', input: { path: 'script/draft.md', content: '# Act one\nGary cooks.' } }] },
      { calls: [{ name: 'append_file', input: { path: 'script/draft.md', content: '# Act two\nGary rests.\n' } }] },
      // Appending to a file it wrote keeps it known, so it can edit without reading again.
      { calls: [{ name: 'edit_file', input: { path: 'script/draft.md', old_string: 'Gary rests.', new_string: 'Gary sleeps.' } }] },
      // An existing file it never read can be added to, not edited.
      { calls: [{ name: 'append_file', input: { path: 'src/app.js', content: '// more' } }] },
      (body) => {
        expect(JSON.stringify(body)).toContain('now 3 lines');
        return { calls: [{ name: 'edit_file', input: { path: 'src/app.js', old_string: '// more', new_string: '' } }] };
      },
      (body) => {
        expect(JSON.stringify(body)).toContain('before you edit it');
        return { text: 'ok' };
      },
    ]);
    const { vfs, agent, emit } = setup(ANTHROPIC);
    await agent.run('go', emit);
    expect(vfs.readText('/script/draft.md')).toBe('# Act one\nGary cooks.\n# Act two\nGary sleeps.\n');
    expect(vfs.readText('/src/app.js')).toMatch(/\n\/\/ more$/);
  });

  it('reads a message the user sent while it worked at its next step, and is not done until it has read it', async () => {
    const { agent, events, emit } = setup(OPENAI);
    expect(agent.interject('not now')).toBe(false);
    const said = (body: Record<string, unknown>) => JSON.stringify(body.messages);
    fakeProvider('openai', [
      () => {
        expect(agent.interject('Also make the greeting shout.')).toBe(true);
        return { calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] };
      },
      (body) => {
        expect(said(body)).toContain('[The user sent this while you were working. Read it now and act on it as soon as you can');
        expect(said(body)).toContain('Also make the greeting shout.');
        // One more, as it gives its final answer.
        agent.interject('And say hi.');
        return { text: 'All done.' };
      },
      (body) => {
        expect(said(body)).toContain('And say hi.');
        return { text: 'Hi! Done, with a shout.' };
      },
    ]);
    await agent.run('change the greeting', emit);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Hi! Done, with a shout.' });
    expect(agent.takeUnread()).toEqual([]);
  });

  it('thinks longer while it works on a video script, at the effort it was asked for, and only asks OAIY for that', async () => {
    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video' };
    const script = { goal: 'a short film', items: [{ text: 'Write the script in video/film/script.md', status: 'active' }, { text: 'Make the clips', status: 'pending' }] };
    for (const [serverKind, want] of [['oaiy', [512, 512 * HARDER_THINKING, 512 * HARDER_THINKING]], ['ollama', [undefined, undefined, undefined]]] as const) {
      const fake = fakeProvider('openai', [
        { calls: [{ name: 'update_plan', input: script }] },
        { calls: [{ name: 'append_file', input: { path: 'video/film/script.md', content: '## Premise\nA cat.' } }] },
        { text: 'done' },
      ]);
      const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, serverKind, contextTokens: 32_000 }), projectSummary: () => '', media: () => media, thinkTokens: () => 512 });
      await agent.run('make a short film', () => {});
      // Not before there is a plan; while its step is the script, and after writing the script.
      expect(fake.bodies.slice(0, 3).map((b) => (b.thinking as { budget_tokens?: number } | undefined)?.budget_tokens)).toEqual(want);
      // (and at the effort the conversation asks, none here, at every step: a harder one changed the engine's prompt)
      expect(fake.bodies.slice(0, 3).map((b) => b.reasoning_effort)).toEqual([undefined, undefined, undefined]);
    }
  });

  it('thinks as the person chose at each step, and not at all where they turned it off, a video script too', async () => {
    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video' };
    const script = { goal: 'a short film', items: [{ text: 'Write the script in video/film/script.md', status: 'active' }] };
    let chosen: 'medium' | 'none' | undefined = undefined;
    const fake = fakeProvider('openai', [
      () => {
        chosen = 'medium';
        return { calls: [{ name: 'read_file', input: { path: 'a.txt' } }] };
      },
      () => {
        chosen = 'none';
        return { calls: [{ name: 'update_plan', input: script }] };
      },
      { text: 'done' },
    ]);
    const vfs = new Vfs();
    vfs.writeFile('/a.txt', 'a');
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, serverKind: 'oaiy', contextTokens: 32_000 }), projectSummary: () => '', media: () => media, reasoning: () => chosen });
    await agent.run('make a short film', () => {});
    // the engine's own first (auto), then on, then off while the step is the script
    expect(fake.bodies.slice(0, 3).map((b) => b.reasoning_effort)).toEqual([undefined, 'medium', 'none']);
  });

  it("shows OAIY's tool call as it is written", () => {
    const drafts: Array<[string, boolean]> = [];
    const stream = new OpenAIStream({ text: () => {}, toolStart: () => {}, toolArgs: () => {}, draft: (t, s) => drafts.push([t, s]) });
    for (const chunk of [{ oaiy_tool_preview: { text: '<tool_call>\n<function=append_file>', start: true } }, { oaiy_tool_preview: { text: '\n<parameter=content>\n## Scene 1', start: false } }]) {
      stream.accept({ event: 'message', data: JSON.stringify(chunk) });
    }
    expect(drafts).toEqual([['<tool_call>\n<function=append_file>', true], ['\n<parameter=content>\n## Scene 1', false]]);
  });

  it("says how far OAIY has read the prompt, and what it read on from, not that the model is thinking", () => {
    const read: Array<[number, number, number | null]> = [];
    const stream = new OpenAIStream({ text: () => {}, toolStart: () => {}, toolArgs: () => {}, reading: (d, t, r) => read.push([d, t, r]) });
    for (const p of [{ prompt_done: 0, prompt_total: 640, cached_tokens: 2000 }, { prompt_done: 640, prompt_total: 640, cached_tokens: 2000 }, { prompt_done: 0, prompt_total: 2600, cached_tokens: null }]) {
      stream.accept({ event: 'message', data: JSON.stringify({ choices: [], oaiy_progress: p }) });
    }
    expect(read).toEqual([[0, 640, 2000], [640, 640, 2000], [0, 2600, null]]);
    expect(readingStatus(0, 640, 2000)).toMatch(/^reading the prompt: 0 of 640 new tokens, \S+ read on from before…$/);
    expect(readingStatus(640, 640, 2000)).toMatch(/the model is answering/);
    expect(readingStatus(1200, 2600, null)).not.toMatch(/read on/);
  });

  it('is asked, once, to start when it only says what it will do', async () => {
    const said = (body: Record<string, unknown>) => JSON.stringify(body.messages);
    fakeProvider('openai', [
      { text: "Right away! I'll plan the script, make the character, then animate the clip." },
      (body) => {
        expect(said(body)).toContain('You said what you will do, but no tool has run yet, so nothing has started.');
        return { calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] };
      },
      // Having started, a plain closing answer ends the run: the nudge is only for not starting.
      { text: "Let me know if you'd like changes." },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a video', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(1);
    expect(events.at(-1)).toMatchObject({ type: 'done' });
  });

  it('stops, rather than loops, when the model keeps giving the same reply and does nothing', async () => {
    const same = { text: "Oh, you bet! Let's make it." };
    const fake = fakeProvider('openai', [
      same,
      (body) => {
        expect(JSON.stringify(body.messages)).toContain('no tool has run yet, so nothing has started');
        return same;
      },
      (body) => {
        expect(JSON.stringify(body.messages)).toContain('You gave the same reply again, and still no tool has run.');
        return same;
      },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a video', emit);
    expect(fake.bodies).toHaveLength(3);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(2);
    expect(events.some((e) => e.type === 'notice' && /kept giving the same reply/.test(e.message))).toBe(true);
    expect(events.at(-1)).toMatchObject({ type: 'done' });
  });

  it('saves the conversation without the pictures tools showed long ago, but with the user\'s own', () => {
    const { agent } = setup(OPENAI);
    const pixel = { mediaType: 'image/png' as const, data: 'iVBORw0KGgo=' };
    agent.turns = [
      { role: 'user', text: 'look at this', images: [pixel] },
      ...Array.from({ length: 5 }, (_, i) => ({ role: 'tool' as const, results: [{ id: String(i), name: 'view_image', content: `look ${i}`, isError: false, images: [pixel] }] })),
    ];
    const saved = agent.savedTurns();
    const kept = saved.filter((t) => t.role === 'tool' && t.results[0].images?.length);
    expect(kept.map((t) => (t.role === 'tool' ? t.results[0].content : ''))).toEqual(['look 2', 'look 3', 'look 4']);
    expect(saved[1]).toMatchObject({ role: 'tool', results: [{ content: 'look 0\n[image no longer attached; call view_image again to see it]' }] });
    expect(saved[0]).toMatchObject({ role: 'user', images: [pixel] });
    // The conversation itself is untouched.
    expect(agent.turns.filter((t) => t.role === 'tool' && t.results[0].images?.length)).toHaveLength(5);
  });

  it('puts an app whose check fails before the plan: a step marked done is told to fix it first', async () => {
    const plan = { goal: 'an app', items: [{ text: 'Write the app', status: 'active' }, { text: 'Test it', status: 'pending' }] };
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: plan }] },
      // its manifest names a main page that is not there: the automatic check fails
      { calls: [{ name: 'write_file', input: { path: 'apps/cat/manifest.json', content: JSON.stringify({ name: 'Cat', main: 'index.html', files: { ui: ['index.html'] } }) } }] },
      { calls: [{ name: 'update_plan', input: { step: 1, status: 'done' } }] },
      { text: 'ok' },
    ]);
    const { agent, emit } = setup(OPENAI);
    await agent.run('make an app', emit);
    expect(JSON.stringify(fake.bodies[3].messages)).toContain('still fails its last check, so fix that before marking steps done');
  });

  it('asks once for a new app to be used that never was', async () => {
    const page = (body: string) => ({ calls: [
      { name: 'write_file', input: { path: 'apps/bill/manifest.json', content: JSON.stringify({ engine: 2, name: 'Bill', version: '1.0.0', main: 'index.html' }) } },
      { name: 'write_file', input: { path: 'apps/bill/index.html', content: `<!doctype html><html><body>${body}</body></html>` } },
    ] });
    const asked = async (steps: Parameters<typeof fakeProvider>[1], before = (_: Vfs) => {}) => {
      const fake = fakeProvider('openai', steps);
      const vfs = new Vfs();
      before(vfs);
      const events: AgentEvent[] = [];
      await agentWith({ vfs, preview: quietPreview() }).run('make an app that splits a bill', (e) => events.push(e));
      expect(events.at(-1)).toMatchObject({ type: 'done' });
      return fake.bodies.map((b) => JSON.stringify(b).includes('You have not used apps/bill/ yet'));
    };
    const button = page('<button>Split</button>');
    expect(await asked([button, { text: 'Done.' }, { text: 'It works.' }])).toEqual([false, false, true]);
    const use = { calls: [{ name: 'softn_interact', input: { app: 'apps/bill', actions: [{ click: 'Split' }] } }] };
    expect(await asked([button, { text: 'Done.' }, use, { text: 'I pressed Split.' }])).toEqual([false, false, true, true]);
    // not one that was used, nor one with nothing to use
    expect(await asked([button, use, { text: 'Done.' }])).toEqual([false, false, false]);
    expect(await asked([page('<h1>Hello</h1>'), { text: 'Done.' }])).toEqual([false, false]);
    // (one that was there before, where what it does was changed, and not where only its look was)
    const there = (body: string) => (vfs: Vfs) => {
      vfs.writeFile('/apps/bill/manifest.json', '{"engine":2,"name":"Bill","version":"1.0.0","main":"index.html"}', { parents: true });
      vfs.writeFile('/apps/bill/index.html', `<!doctype html><html><body>${body}</body></html>`);
    };
    const read = { calls: ['manifest.json', 'index.html'].map((file) => ({ name: 'read_file', input: { path: `apps/bill/${file}` } })) };
    expect(await asked([read, button, { text: 'Done.' }, { text: 'It works.' }], there('<p>Soon</p>'))).toEqual([false, false, false, true]);
    expect(await asked([read, button, { text: 'Done.' }], there('<button class="blue">Split</button>'))).toEqual([false, false, false]);
  });

  it('asks once of an example that was copied and left, and of its title over another app', async () => {
    const app = (root: string, name: string, h1: string) => [
      { name: 'write_file', input: { path: `${root}/manifest.json`, content: JSON.stringify({ engine: 2, name, version: '1.0.0', main: 'index.html' }) } },
      { name: 'write_file', input: { path: `${root}/index.html`, content: `<!doctype html><html><body><h1>${h1}</h1></body></html>` } },
    ];
    const asked = async (calls: ReturnType<typeof app>) => {
      const fake = fakeProvider('openai', [{ calls }, { text: 'Done.' }, { text: 'Done.' }]);
      await agentWith({ vfs: new Vfs(), preview: quietPreview() }).run('make a bill splitter', () => {});
      return JSON.stringify(fake.bodies.slice(2));
    };
    expect(await asked([...app('apps/bill', 'Trail log', 'Trail log'), ...app('apps/splitter', 'Bill', 'Bill')])).toContain('apps/bill/ still has the name and the title of the example \\"Trail log\\", beside the app you made');
    expect(await asked(app('apps/bill', 'Trail log', 'Bill'))).toContain('apps/bill/ is still named \\"Trail log\\" in its manifest.json');
    expect(await asked(app('apps/bill', 'Bill', 'Trail log'))).toContain('The page of apps/bill/ is still headed \\"Trail log\\"');
    // (the example itself may be what was asked for)
    expect(await asked(app('apps/trail', 'Trail log', 'Trail log'))).toBe('[]');
    expect(await asked(app('apps/bill', 'Bill', 'Bill'))).toBe('[]');
  });

  it('asks once of a button that never did anything, and of what an app did not remember', async () => {
    const page = (word: string) => ({ calls: [
      { name: 'write_file', input: { path: 'apps/list/manifest.json', content: JSON.stringify({ engine: 2, name: 'List', version: '1.0.0', main: 'index.html' }) } },
      { name: 'write_file', input: { path: 'apps/list/index.html', content: `<!doctype html><html><body><button>Delete</button><script>${word}.setItem('a', '1')</script></body></html>` } },
    ] });
    const use = { calls: [{ name: 'softn_interact', input: { app: 'apps/list', actions: [{ fill: 'Task', value: 'Milk' }, { click: 'Delete' }] } }] };
    const check = { calls: [{ name: 'softn_check', input: { app: 'apps/list' } }] };
    const run = async (did: string, after: string, word = 'localStorage') => {
      const fake = fakeProvider('openai', [page(word), use, check, { text: 'All of it works.' }, { text: 'I see.' }, { text: 'I see.' }]);
      const preview = { ...quietPreview(), act: async () => ({ ok: true, page: '# List\nMilk\n[button "Delete"]', done: ['filled "Task" with "Milk"', did], problems: [] }), inspect: async () => ({ ok: true, page: after, problems: [] }) };
      await agentWith({ vfs: new Vfs(), preview }).run('make a list', () => {});
      return fake.bodies.map((b) => JSON.stringify(b));
    };
    const dead = await run('clicked [button "Delete"], and nothing on the page changed', '# List\nMilk');
    expect(dead[2]).toContain('NOTHING CHANGED on the page when \\"Delete\\" was clicked');
    expect(dead.map((b) => b.includes('You clicked \\"Delete\\" in apps/list/ (once) and nothing on the page changed'))).toEqual([false, false, false, false, true]);
    const lost = await run('clicked [button "Delete"]', '# List');
    expect(lost[3]).toContain('NOT REMEMBERED: started again, the app no longer shows \\"Milk\\"');
    expect(lost).toHaveLength(5);
    expect(lost[4]).toContain('any more when it started again');
    // one that works, and one that saves nothing
    expect(await run('clicked [button "Delete"]', '# List\nMilk')).toHaveLength(4);
    expect(await run('clicked [button "Delete"]', '# List', 'sessionStorage')).toHaveLength(4);
  });

  it('uses a new app itself before the run ends: has what fails put right, and has a local model hold what was asked against the page', async () => {
    const write = (script: string) => ({ calls: [
      { name: 'write_file', input: { path: 'apps/list/manifest.json', content: JSON.stringify({ engine: 2, name: 'List', version: '1.0.0', main: 'index.html' }) } },
      { name: 'write_file', input: { path: 'apps/list/index.html', content: `<!doctype html><html><body><form><input name="task"><button>Add</button></form><script>${script}</script></body></html>` } },
    ] });
    // what the page does is what its script says: GOOD shows what is added
    const preview = (vfs: Vfs): PreviewHost => {
      let rows: string[] = [];
      const works = () => vfs.readText('/apps/list/index.html').includes('GOOD');
      const page = () => `# List\n[text input "Task" = ""]\n[button "Add"]\n${rows.flatMap((r) => [r, '[button "Delete"]']).join('\n')}`;
      return { ...quietPreview(), forget: () => { rows = []; }, inspect: async () => ({ ok: true, page: page(), problems: [] }),
        act: async (_: unknown, actions: Array<Record<string, string>>) => {
          const typed = actions.find((a) => a.fill)?.value;
          const row = Number(actions.at(-1)?.nth ?? 1) - 1;
          if (works()) rows = typed ? [...rows, typed] : rows.filter((_r, i) => i !== row);
          return { ok: true, page: page(), done: ['done'], problems: [] };
        } } as unknown as PreviewHost;
    };
    const run = async (steps: Parameters<typeof fakeProvider>[1], discover: boolean) => {
      const fake = fakeProvider('openai', steps);
      const vfs = new Vfs();
      const events: AgentEvent[] = [];
      await agentWith({ vfs, preview: preview(vfs), ...(discover ? { provider: () => LOCAL_MODEL, discoverTools: () => true } : {}) }).run('make a list that counts what is left', (e) => events.push(e));
      expect(events.at(-1)).toMatchObject({ type: 'done' });
      return { last: JSON.stringify(fake.bodies.at(-1)), requests: fake.bodies.length, events };
    };
    const tries = (events: AgentEvent[]) => events.filter((e) => e.type === 'check' && e.id.startsWith('try-') && e.state !== 'running').map((e) => (e as { state: string }).state);

    // one that works: nothing is asked of a model in the cloud
    const good = await run([write('GOOD'), { text: 'Done.' }], false);
    expect(good.requests).toBe(2);
    expect(tries(good.events)).toEqual(['ok']);
    // one that does not: told what was seen, and tried again once it is changed
    const mended = await run([write('BAD'), { text: 'Done.' }, write('GOOD'), { text: 'Mended.' }], false);
    expect(mended.requests).toBe(4);
    expect(mended.last).toContain('nothing on the page shows that anything was put in');
    expect(tries(mended.events)).toEqual(['failed', 'ok']);
    expect(mended.events.some((e) => e.type === 'notice')).toBe(false);
    // left as it was: told once that nothing was changed, then the person is told, and it is not tried again
    const left = await run([write('BAD'), { text: 'Done.' }, { text: 'It is meant to be so.' }, { text: 'It is.' }], false);
    expect(left.requests).toBe(4);
    expect(left.last).toContain('You changed nothing in apps/list/ since OAIY used it');
    expect(tries(left.events)).toEqual(['failed']);
    expect(left.events.filter((e) => e.type === 'notice').map((e) => (e as { message: string }).message).join()).toContain('OAIY tried apps/list/, and this does not work yet');
    // and before a model that says it works is held to a step it did not tick
    const plan = { name: 'update_plan', input: { goal: 'A list', items: [{ text: 'Write it', status: 'active' }] } };
    const unticked = await run([{ calls: [plan, ...write('BAD').calls] }, { text: 'The app is complete.' }, write('GOOD'), { text: 'Mended.' }, { calls: [{ name: 'update_plan', input: { step: 1, status: 'done' } }] }, { text: 'Done.' }], false);
    expect(tries(unticked.events)).toEqual(['failed', 'ok']);
    // a local model has what was asked for put beside the page, once
    const local = await run([write('GOOD'), { text: 'Done.' }, { text: 'Nothing counts what is left.' }], true);
    expect(local.requests).toBe(3);
    expect(local.last).toContain('Now read again what was asked for: \\"make a list that counts what is left\\"');
    expect(local.last).toContain('Maple');
  });

  it('takes the quotes off a path a model wrote with them', async () => {
    fakeProvider('openai', [{ calls: [
      { name: 'write_file', input: { path: '"notes/a.md"', content: '"Hello"' } },
      { name: 'use_tool', input: { name: 'softn_examples', arguments: { name: 'calculator', install_to: '"apps/trip"' } } },
    ] }, { text: 'Done.' }]);
    const vfs = new Vfs();
    await agentWith({ vfs, provider: () => LOCAL_MODEL, discoverTools: () => true }).run('Write a note', () => {});
    expect(vfs.readText('/notes/a.md')).toBe('"Hello"');
    expect(vfs.exists('/apps/trip/manifest.json')).toBe(true);
    expect(vfs.list('/').map((f) => f.name).filter((name) => name.includes('"'))).toEqual([]);
  });

  it('says so when a step is the same as the ones before it, and stops a run that goes on repeating it', async () => {
    // the same call, the same arguments and the same result, step after step, nothing changed in between
    const same = { calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] };
    const fake = fakeProvider('openai', Array.from({ length: 8 }, () => same));
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('look at the app', emit);
    const told = (n: number) => JSON.stringify(fake.bodies[n].messages).includes('This step is the same as the');
    // told from the third same step on, in that step's result (the request after it)
    expect([1, 2, 3].map(told)).toEqual([false, false, true]);
    expect(JSON.stringify(fake.bodies[3].messages)).toContain('same as the 2 before it');
    // and stopped after the sixth: no seventh request
    expect(fake.bodies).toHaveLength(6);
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('the same calls with the same results 6 times in a row') });
  });

  it('tells a script run in code_run that reached for a page where a page is tested, and says nothing of any other error', () => {
    // As Nanbeige 4.3 33B did with Thinking off: a web game's script run in code_run, again and again.
    for (const said of ['ReferenceError: document is not defined\n at <anonymous>', 'ERROR: setInterval is not defined (in anonymous)', 'ReferenceError: window is not defined']) {
      expect(browserHint(said), said).toMatch(/^(document|setInterval|window) belongs to a browser: code_run runs scripts with no page.*page_check.*softn_check/);
    }
    for (const said of ['ReferenceError: score is not defined', 'SyntaxError: unterminated template literal', 'ReferenceError: myDocument is not defined', '']) {
      expect(browserHint(said), said).toBeNull();
    }
  });

  it('stops the same step at its sixth even where the plan\'s reminder falls among them', async () => {
    // As Nanbeige 4.3 33B did with Thinking off: the same code_run with the same error, 11 times, the twelfth step
    // since the plan last changed having been given the plan's reminder, which made it read as another step.
    const plan = { goal: 'a game', items: [{ text: 'Write and test the game', status: 'active' }] };
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: plan }] },
      ...Array.from({ length: 8 }, (_, i) => ({ calls: [{ name: 'read_file', input: { path: `part${i}.txt` } }] })),
      ...Array.from({ length: 12 }, () => ({ calls: [{ name: 'read_file', input: { path: 'same.txt' } }] })),
    ]);
    const { vfs, agent, events, emit } = setup(OPENAI);
    for (let i = 0; i < 8; i++) vfs.writeFile(`/part${i}.txt`, `part ${'abcdefgh'[i]}\n`);
    vfs.writeFile('/same.txt', 'ReferenceError: global is not defined\n');
    await agent.run('make a game', emit);
    // the plan's reminder came with the twelfth step after the plan: the fourth of the same ones
    expect(JSON.stringify(fake.bodies[13].messages)).toContain('12 steps since the plan last changed');
    // and the sixth of them stopped the run: 1 + 8 + 6 requests
    expect(fake.bodies).toHaveLength(15);
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('6 times in a row') });
  });

  it("counts a look whose numbers alone change as the same step, where a step that writes is not", async () => {
    // a longer wait each step (24 s, 25 s, …) for what does not come, or a listing a level deeper of a tree no deeper: the
    // same look, numbers aside (not a place in a file: paging on is reading on, as its own test says)
    let n = 0;
    const look = () => ({ calls: [{ name: 'list_files', input: { path: '/', depth: 3 + n++ } }] });
    const fake = fakeProvider('openai', Array.from({ length: 8 }, () => look));
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('look at the app', emit);
    expect(JSON.stringify(fake.bodies[3].messages)).toContain('same as the 2 before it');
    expect(fake.bodies).toHaveLength(6);
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('6 times in a row') });
    // a file written with another number each step is work going on
    let m = 0;
    const write = () => ({ calls: [{ name: 'write_file', input: { path: 'src/speed.js', content: `const speed = ${m++};\n` } }] });
    const writing = fakeProvider('openai', [...Array.from({ length: 4 }, () => write), { text: 'done' }]);
    const other = setup(OPENAI);
    await other.agent.run('tune the speed', other.emit);
    expect(writing.bodies.some((b) => JSON.stringify(b.messages).includes('This step is the same as the'))).toBe(false);
    expect(other.events.at(-1)).toMatchObject({ type: 'done' });
    // and files named apart by a number (frame 1, frame 2, …) are other files, however alike they read
    let f = 1;
    const frames = setup(OPENAI);
    for (let i = 1; i <= 7; i++) frames.vfs.writeFile(`/frame${i}.txt`, `frame ${i}\n`);
    const framing = fakeProvider('openai', [...Array.from({ length: 7 }, () => () => ({ calls: [{ name: 'read_file', input: { path: `frame${f++}.txt` } }] })), { text: 'done' }]);
    await frames.agent.run('read the frames', frames.emit);
    expect(framing.bodies.some((b) => JSON.stringify(b.messages).includes('This step is the same as the'))).toBe(false);
    expect(frames.events.at(-1)).toMatchObject({ type: 'done' });
  });

  it('drops old pictures a few at a time, so the start of the prompt stays the same between steps', () => {
    const { agent } = setup(OPENAI);
    const pixel = { mediaType: 'image/png' as const, data: 'iVBORw0KGgo=' };
    const dropped = (n: number) => {
      agent.turns = Array.from({ length: n }, (_, i) => ({ role: 'tool' as const, results: [{ id: String(i), name: 'view_image', content: `look ${i}`, isError: false, images: [pixel] }] }));
      return n - (agent as unknown as { keepImages: number }).keepImages;
    };
    // Three stay at least; the rest go three at a time, not one per new picture.
    expect([1, 3, 4, 5, 6, 7, 8, 9, 10].map(dropped)).toEqual([-2, 0, 0, 0, 3, 3, 3, 6, 6]);
  });

  it('keeps more pictures, and drops them more at a time, where a local model finds its tools', () => {
    const agent = new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 65_536 }), projectSummary: () => '', discoverTools: () => true });
    const pixel = { mediaType: 'image/png' as const, data: 'iVBORw0KGgo=' };
    const dropped = (n: number) => {
      agent.turns = Array.from({ length: n }, (_, i) => ({ role: 'tool' as const, results: [{ id: String(i), name: 'view_image', content: `look ${i}`, isError: false, images: [pixel] }] }));
      return n - (agent as unknown as { keepImages: number }).keepImages;
    };
    // Eight stay at least; the prompt changes at an early picture a third as often as with three.
    expect([3, 8, 9, 15, 16, 23, 24].map(dropped)).toEqual([-5, 0, 0, 0, 8, 8, 16]);
  });

  it('fixes flagged pictures first, one at a time, then goes back to its work', async () => {
    const said = (body: Record<string, unknown>) => JSON.stringify(body.messages);
    // What each request lacked (a failed expect inside the fake would only show as a network error).
    const missing: string[] = [];
    const want = (body: Record<string, unknown>, step: number, text: string, present = true) => {
      if (said(body).includes(text) !== present) missing.push(`request ${step} ${present ? 'lacks' : 'has'}: ${text}`);
    };
    const plan = { goal: 'a film', items: [{ text: 'Make shot 2', status: 'active' }] };
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: plan }] },
      // The first flag alone, with the other waiting.
      (body) => {
        want(body, 2, 'The user flagged /pics/a.png as wrong: \\"three arms\\". Fix it before anything else, and only it (1 more flagged picture will follow');
        want(body, 2, '/pics/b.png as wrong', false);
        return { calls: [{ name: 'append_file', input: { path: 'pics/a.png', content: 'made again' } }] };
      },
      // Fixed: the next one.
      (body) => {
        want(body, 3, 'The user flagged /pics/b.png as wrong, without saying why');
        return { calls: [{ name: 'append_file', input: { path: 'pics/b.png', content: 'made again' } }] };
      },
      // All fixed: back to the plan.
      (body) => {
        want(body, 4, 'The flagged pictures are fixed. Now go back to the work you were doing');
        want(body, 4, '\\"Make shot 2\\"');
        return { calls: [{ name: 'update_plan', input: { ...plan, items: [{ text: 'Make shot 2', status: 'done' }] } }] };
      },
      { text: 'Done.' },
    ]);
    const { vfs, agent, events, emit } = setup(OPENAI);
    for (const p of ['pics/a.png', 'pics/b.png']) {
      vfs.writeFile(`/${p}`, 'first try', { parents: true });
      flagPicture(vfs, p, p.endsWith('a.png') ? 'three arms' : '');
    }
    // Flagged while idle: queued, and taken when the run starts.
    expect(agent.flag('pics/a.png', 'three arms')).toBe(false);
    agent.flag('pics/b.png', '');
    await agent.run('make the film', emit);
    expect(missing).toEqual([]);
    expect(events.filter((e) => e.type === 'error')).toEqual([]);
    expect(fake.bodies).toHaveLength(5);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Done.' });
    expect(events.filter((e) => e.type === 'status' && /Fixed the flagged/.test(e.message))).toHaveLength(2);
  });

  it('gives a new conversation (/new) the flag the one before had not fixed, whole, with what the person said', async () => {
    const { vfs, agent, emit } = setup(OPENAI);
    vfs.writeFile('/pics/a.png', 'first try', { parents: true });
    flagPicture(vfs, 'pics/a.png', 'three arms');
    agent.flag('pics/a.png', 'three arms');
    // The first conversation takes the flag, and does not get to it before the person moves on.
    fakeProvider('openai', [{ text: 'I will look at it.' }, { text: 'Hmm.' }, { text: 'Later.' }, { text: 'Later.' }, { text: 'Later.' }]);
    await agent.run('make the film', emit);
    agent.reset();
    const fake = fakeProvider('openai', [{ text: 'Roses are red.' }, { text: 'Still roses.' }, { text: 'Done.' }]);
    const events: AgentEvent[] = [];
    await agent.run('write a two-line poem', (e) => events.push(e));
    // It is told of the flag, with the person's words, before it is asked to fix it (it was pushed to fix a picture it had
    // never been told about, in a conversation about something else).
    expect(JSON.stringify(fake.bodies[0].messages)).toContain('The user flagged /pics/a.png as wrong: \\"three arms\\". Fix it before anything else');
    const nudges = events.filter((e) => e.type === 'nudge').map((e) => (e as Extract<AgentEvent, { type: 'nudge' }>).message);
    for (const nudge of nudges) expect(nudge).toContain('/pics/a.png');
  });

  it("keeps the user's request in view for a video, does not write the same script twice, and checks it against the request before making anything", async () => {
    const said = (body: Record<string, unknown>) => JSON.stringify(body.messages);
    const system = (body: Record<string, unknown>) => String((body.messages as Array<{ content: unknown }>)[0].content);
    const missing: string[] = [];
    const want = (body: Record<string, unknown>, step: number, text: string, present = true, where = said) => {
      if (where(body).includes(text) !== present) missing.push(`request ${step} ${present ? 'lacks' : 'has'}: ${text}`);
    };
    const request = 'A video of a red fox who finds a golden key, in two scenes, watercolour style.';
    const plan = { goal: 'the fox video', items: [{ text: 'Write the script', status: 'active' }, { text: 'Make scene 1', status: 'pending' }] };
    const script = { name: 'write_file', input: { path: 'video/fox/script.md', content: '## Premise\nA fox finds a golden key.' } };
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: plan }] },
      (body) => {
        // The request is in the instructions, for reference, not added to the conversation as a step.
        want(body, 2, "The user's request being worked on, word for word, for reference", true, system);
        want(body, 2, 'golden key, in two scenes, watercolour style', true, system);
        return { calls: [script] };
      },
      // The same script again: not written, and told to move on.
      { calls: [script] },
      (body) => {
        want(body, 4, 'Not written: /video/fox/script.md already holds exactly this. If it is complete, mark its plan step done with update_plan and go on to the next step');
        return { calls: [{ name: 'update_plan', input: { ...plan, items: [{ text: 'Write the script', status: 'done' }, { text: 'Make scene 1', status: 'active' }] } }] };
      },
      { calls: [{ name: 'generate_image', input: { prompt: 'a fox', path: 'video/fox/fox.png' } }] },
      (body) => {
        want(body, 6, 'Not made yet. Before the first picture, clip or voice, check the script against what the user asked for.');
        want(body, 6, '/video/fox/script.md');
        return { text: 'Checked.' };
      },
    ]);
    const vfs = new Vfs();
    const media = ['generate_image', 'generate_video'].map((name) => ({ name, description: name, parameters: { type: 'object', properties: {} } }));
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => OPENAI, projectSummary: () => 'Project: demo', tools: [...TOOLS, ...media], guides: ['video'] });
    await agent.run(request, () => {});
    expect(missing).toEqual([]);
    // (then the plan's open step asks it to carry on)
    expect(fake.bodies.length).toBeGreaterThanOrEqual(6);
    // It was not made: the check came instead.
    expect(vfs.exists('/video/fox/fox.png')).toBe(false);
  });

  it('checks a script against the request of a new conversation (/new), not only against the one before', async () => {
    const vfs = new Vfs();
    const media = ['generate_image', 'generate_video'].map((name) => ({ name, description: name, parameters: { type: 'object', properties: {} } }));
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => OPENAI, projectSummary: () => 'Project: demo', tools: [...TOOLS, ...media], guides: ['video'] });
    const picture = { calls: [{ name: 'generate_image', input: { prompt: 'an animal', path: 'video/film/animal.png' } }] };
    const checked = 'Not made yet. Before the first picture, clip or voice, check the script against what the user asked for.';
    fakeProvider('openai', [{ calls: [{ name: 'write_file', input: { path: 'video/film/script.md', content: '## Premise\nA fox finds a key.' } }] }, picture, { text: 'Checked.' }]);
    await agent.run('A video of a fox who finds a key.', () => {});
    agent.reset();
    // The same script, rewritten for a new request: checked against that request before a picture is made.
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'read_file', input: { path: 'video/film/script.md' } }] },
      { calls: [{ name: 'write_file', input: { path: 'video/film/script.md', content: '## Premise\nA cat finds a ball.' } }] },
      picture,
      { text: 'Checked.' },
    ]);
    await agent.run('A video of a cat who finds a ball.', () => {});
    const told = JSON.stringify(fake.bodies[3]?.messages ?? '');
    expect(told).toContain(checked);
    expect(told).toContain('A video of a cat who finds a ball.');
  });

  it('tells the model it is going round in circles when it writes a file in full a third time', async () => {
    const write = (n: number) => ({ calls: [{ name: 'write_file', input: { path: 'notes.md', content: `version ${n}` } }] });
    const fake = fakeProvider('openai', [write(1), write(2), write(3), { text: 'ok' }]);
    const { agent, emit } = setup(OPENAI);
    await agent.run('write notes', emit);
    expect(JSON.stringify(fake.bodies[2].messages)).not.toContain('time you wrote /notes.md in full');
    expect(JSON.stringify(fake.bodies[3].messages)).toContain('This is the 3rd time you wrote /notes.md in full for this request. Do not write it again');
  });

  it('stops a run that writes a file again with what it already holds, the third time', async () => {
    // a model writing the same file over and over: each write of a large one is minutes of a local model's time
    const write = { calls: [{ name: 'write_file', input: { path: 'notes.md', content: '# Notes\n\nThe first draft.\n' } }] };
    const fake = fakeProvider('openai', Array.from({ length: 10 }, () => write));
    const { vfs, agent, events, emit } = setup(OPENAI);
    await agent.run('write notes', emit);
    // written once, told twice that it holds exactly that, and stopped at the third
    expect(vfs.readText('/notes.md')).toBe('# Notes\n\nThe first draft.\n');
    expect(JSON.stringify(fake.bodies[2].messages)).toContain('Not written: /notes.md already holds exactly this');
    expect(fake.bodies).toHaveLength(4);
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('kept writing /notes.md with what it already holds (3 times this run') });
  });

  it('counts a result whose ordinal alone changes (the 3rd try, the 4th) as the same step', async () => {
    const ordinal = (n: number) => `${n}${['th', 'st', 'nd', 'rd'][n] ?? 'th'}`;
    let n = 0;
    const { vfs, agent, events, emit } = setup(OPENAI);
    const fake = fakeProvider('openai', Array.from({ length: 9 }, () => () => {
      n++;
      vfs.writeFile('/status.txt', `Waiting for the server: the ${ordinal(n)} try failed.\n`);
      return { calls: [{ name: 'read_file', input: { path: 'status.txt' } }] };
    }));
    await agent.run('wait for the server', emit);
    expect(fake.bodies).toHaveLength(6);
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('6 times in a row') });
  });

  it('stops a run whose replies are cut off in the middle of a call three times in a row', async () => {
    const big = (path: string) => ({ calls: [{ name: 'write_file', input: { path, content: 'let x = 1;\n'.repeat(60) } }], cut: true });
    const fake = fakeProvider('openai', Array.from({ length: 6 }, () => big('big.js')));
    const { vfs, agent, events, emit } = setup(OPENAI);
    await agent.run('write a big file', emit);
    expect(JSON.stringify(fake.bodies[1].messages)).toContain('your reply was cut off at the output limit');
    expect(fake.bodies).toHaveLength(3);
    expect(vfs.exists('/big.js')).toBe(false);
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('cut off at its output limit in the middle of a tool call 3 times in a row') });
    // a reply whose calls ran in between starts the count again
    const again = fakeProvider('openai', [big('a.js'), big('a.js'), { calls: [{ name: 'write_file', input: { path: 'a.js', content: 'let a = 1;\n' } }] }, big('b.js'), big('b.js'), { text: 'Done.' }]);
    const other = setup(OPENAI);
    await other.agent.run('write two files', other.emit);
    expect(again.bodies).toHaveLength(6);
    expect(other.events.at(-1)).toMatchObject({ type: 'done', text: 'Done.' });
  });

  it('announces work only with a promise, not a question', () => {
    expect(announcesWork("Okay! Let's make it. I'll plan the script first.")).toBe(true);
    expect(announcesWork('Right away!')).toBe(true);
    expect(announcesWork('Shall I make it 10 seconds or 20? Let me know?')).toBe(false);
    expect(announcesWork('The greeting now says hi.')).toBe(false);
    expect(announcesWork("It says hi now. Let me know if you'd like changes.")).toBe(false);
  });

  it('takes no answer for an announcement, and still reads a promise with a plan after it', () => {
    for (const answer of [
      "Recursion is a function that calls itself. Let's say you have nested boxes: open each one until you find an empty one.",
      "Recursion is when a function calls itself. Let's say you have a box inside a box: you open each until one is empty.",
      'Click on it to open the menu.',
      'The function returns early, so the loop on it never runs.',
      'It depends on it being sorted.',
      'Python will raise an error, and I will be honest: it is a confusing one.',
      "Let's look at an example. A list is ordered, and a set is not.",
      'Let me explain. A closure keeps the variables it was made with.',
      "If you want a dark theme, I'll add one.",
      "Send me the logo and I'll put it in the header.",
      'I will not help with that.',
      'The page loads right away, and its pictures follow.',
    ]) expect(announcesWork(answer), answer).toBe(false);
    for (const promise of [
      "Right away! I'll plan the script, then make the pictures.",
      "Oh, you bet! Let's make it.",
      'On it!',
      "Sure, I'm on it.",
      'Starting right away.',
      'The page is written. Let me check the desktop layout.',
      'Let me look at the file first.',
      "I'll build it in three steps:\n1. The page\n2. Its styles\n3. The script",
      "Here's the plan:\n- write the page\n- check it",
      "I'll start with the layout. It has a header, a menu and a footer. The colours are from your logo.",
      // (a greeting before it, and what it will be after it: how a small model begins, and often ends)
      "Sure! I'll create a landing page for your cafe. It will have a menu and a contact form. The design will be warm and responsive.",
      'Great idea! Let me build that for you. The page will use a warm palette. It will work on phones too.',
      "I'd be happy to help you build a landing page! I'll create a modern design. It will be responsive. It will use no libraries.",
      "Okay. I'll create the page now. The header comes first. Then the menu and the footer.",
      "I'll need to look at the project files first.",
      // (what it is to be before it)
      "That sounds like a lovely cafe site. I'll create it with a hero, a menu and a contact form. The style will be warm. It will work on phones too.",
      'To do this we need a page and a script. Let me first write the page. It has the form. The script checks it.',
    ]) expect(announcesWork(promise), promise).toBe(true);
    for (const answer of [
      'There are three ways to do it. Let me list them. The first is a set. The second is a map.',
      "Python has two loops. Let's start with the for loop. It goes over a list. The while loop goes on until a test fails.",
      "The total is 42. Let me write it out. Six times seven is 42. That is all.",
      "That can be done. If you like, I'll build it as a page. A script would do too. Both are short.",
    ]) expect(announcesWork(answer), answer).toBe(false);
    for (const answer of ['Great question! A closure keeps its variables. They stay after the call. That is all.', "I'll need the logo for that.", "I'll need to know the colours you want."]) expect(announcesWork(answer), answer).toBe(false);
  });

  it('answers a question in one request, whatever words its answer uses', async () => {
    const fake = fakeProvider('openai', [{ text: "Recursion is a function that calls itself. Let's say you have nested boxes: open each one until you find an empty one." }, { text: 'never asked' }]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('What is recursion?', emit);
    expect(fake.bodies).toHaveLength(1);
    expect(events.some((e) => e.type === 'nudge')).toBe(false);
  });

  it('asks once more when the server could not read a tool call, then gives up', async () => {
    const unreadable = { error: { status: 422, body: JSON.stringify({ error: { message: 'tool_contract_error: missing function tag; no tool from this batch was executed', code: 'tool_contract_error' } }) } };
    fakeProvider('openai', [unreadable, { text: 'read it the second time' }, unreadable, unreadable]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('go', emit);
    expect(events.some((e) => e.type === 'status' && /could not read/.test(e.message))).toBe(true);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'read it the second time' });
    events.length = 0;
    await agent.run('again', emit);
    expect(events.at(-1)).toMatchObject({ type: 'error' });
  });

  it('a reply that stopped inside its call is asked again with word to write a large file in parts', async () => {
    // OAIY's engine at a reply's limit in the middle of a write_file: asked again as it was, the model wrote the
    // same file from its start and stopped in the same place.
    const stopped = { error: { status: 422, body: JSON.stringify({ error: { message: 'tool_contract_error: incomplete Qwen tool call; no tool from this batch was executed. The model wrote: "<tool_call>\\n<function=write_file>…"', code: 'tool_contract_error' } }) } };
    fakeProvider('openai', [stopped, (body) => ({ text: JSON.stringify(body.messages).includes('Your last reply stopped before its tool call was complete') ? 'told' : 'not told' })]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a big page', emit);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'told' });
    // A call that could not be read for another reason is asked again without it.
    const unreadable = { error: { status: 422, body: JSON.stringify({ error: { message: 'tool_contract_error: missing function tag; no tool from this batch was executed', code: 'tool_contract_error' } }) } };
    fakeProvider('openai', [unreadable, (body) => ({ text: JSON.stringify(body.messages).includes('stopped before its tool call') ? 'told' : 'not told' })]);
    const other = setup(OPENAI);
    await other.agent.run('go', other.emit);
    expect(other.events.at(-1)).toMatchObject({ type: 'done', text: 'not told' });
  });

  it('a reply the engine stopped for repeating itself is asked again, told what it repeated', async () => {
    // Nanbeige 4.3 33B with its thinking off wrote `dirs.indexOf(` over and over into a file; asked again as it was, it
    // wrote the file into the same run again.
    const said = 'generation_repetition: the reply went on repeating the same 4 tokens ("dirs.indexOf(", 32 times: 128 tokens) in a tool call and was stopped';
    const stopped = { error: { status: 422, body: JSON.stringify({ error: { message: said, type: 'server_error', code: 'generation_repetition' } }) } };
    fakeProvider('openai', [stopped, (body) => ({ text: JSON.stringify(body.messages).includes('Your last reply was stopped because it kept writing') ? 'told' : 'not told' })]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a game', emit);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'told' });
    // asked again twice, as a call that could not be read is: one that then writes it otherwise goes on
    fakeProvider('openai', [stopped, stopped, { text: 'done with a loop' }]);
    const twice = setup(OPENAI);
    await twice.agent.run('make a game', twice.emit);
    expect(twice.events.at(-1)).toMatchObject({ type: 'done', text: 'done with a loop' });
    // stopped a third time, the run stops
    const fake = fakeProvider('openai', [stopped, stopped, stopped, { text: 'never asked' }]);
    const thrice = setup(OPENAI);
    await thrice.agent.run('make a game', thrice.emit);
    expect(thrice.events.at(-1)).toMatchObject({ type: 'error', retry: true });
    expect(fake.bodies).toHaveLength(3);
  });

  it('tells a model whose repetition was asked for to write it with a loop', () => {
    const grid = repetitionNote('generation_repetition: the reply went on repeating the same 8 tokens ("0,0,0,0,\\n", 512 times: 4096 tokens) in a tool call and was stopped');
    expect(grid).toContain('If the repetition is wanted (a grid, equal rows, filler data), make it with a loop instead: code_run to write the file, or Array.fill or repeat() in the code.');
    expect(grid).toContain('Keep each call small');
  });

  it('names use_tool for that loop where code_run is not a listed tool: the engine refuses it by its own name there', async () => {
    const stopped = { error: { status: 422, body: JSON.stringify({ error: { message: 'generation_repetition: the reply went on repeating the same 8 tokens ("0,0,0,0,", 512 times: 4096 tokens) in a tool call and was stopped', code: 'generation_repetition' } }) } };
    for (const discover of [false, true]) {
      const fake = fakeProvider('openai', [stopped, { text: 'done' }]);
      await agentWith({ provider: () => LOCAL_MODEL, discoverTools: () => discover }).run('write an empty tile map', () => {});
      expect(messagesOf(fake.bodies[1])).toContain(discover ? 'code_run (with use_tool) to write the file' : 'code_run to write the file');
    }
  });

  it('tells the model what it repeated, as the engine quotes it', () => {
    const said = 'generation_repetition: the reply went on repeating the same 4 tokens ("dirs.indexOf(", 32 times: 128 tokens) in a tool call and was stopped';
    expect(repetitionNote(said)).toBe('[OAIY] Your last reply was stopped because it kept writing "dirs.indexOf(" over and over (32 times in a row) inside its tool call, so nothing in it ran or was written. Do not write that again: write that part another way (it is a call or an index written inside itself again and again: work it out in steps, with a variable or a loop). Keep each call small: write a large file in parts (write_file with the first part, then append_file for each next part).');
    // in its words, with the engine's escapes: nothing of calls or nesting
    const prose = repetitionNote('generation_repetition: the reply went on repeating the same token ("ha\\n", 4096 times: 4096 tokens) and was stopped');
    expect(prose).toContain('kept writing "ha\\n" over and over (4096 times in a row), so nothing in it ran');
    expect(prose).not.toMatch(/tool call|in parts|inside itself/);
    // an engine that quotes nothing (OAIY before it did)
    expect(repetitionNote('generation_repetition: the reply went on repeating the same 13 tokens (265 tokens of them) and was stopped')).toMatch(/^\[OAIY\] Your last reply was stopped because it kept writing the same thing over and over, so nothing in it ran or was written\. Do not write that again: write that part another way\.$/);
  });

  it('pages through a file of numbers as other steps, not the same one', async () => {
    // A sensor log, every row the same shape with its numbers aside: page 3 was told "nothing has changed", page 6 stopped.
    const { vfs, agent, events, emit } = setup(OPENAI);
    const rows = Array.from({ length: 4000 }, (_, i) => `${1_700_000_000 + i * 60},${(20 + 5 * Math.sin(i)).toFixed(2)},${40 + (i % 30)}`);
    vfs.writeFile('/data.csv', `${rows.join('\n')}\n`);
    const fake = fakeProvider('openai', [
      ...Array.from({ length: 10 }, (_, k) => ({ calls: [{ name: 'read_file', input: { path: 'data.csv', offset: 1 + 400 * k } }] })),
      { text: 'Read all of it: the mean temperature is 20.0.' },
    ]);
    await agent.run('read data.csv and tell me the mean temperature', emit);
    expect(events.at(-1)).toMatchObject({ type: 'done' });
    expect(JSON.stringify(fake.bodies.map((b) => b.messages))).not.toContain('This step is the same as');
  });

  it('appends the next rows of data that begin as the file does, and refuses only a part it appended before', async () => {
    // A 20 x 40 level map in two parts, as the Agent asks a model to write a large file: the second part's first rows are
    // the same as the first part's, and the part was refused as "already in" the file, which was left at 20 rows.
    const { vfs, agent, events, emit } = setup(OPENAI);
    const wall = '  [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],';
    const open = '  [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],';
    const part1 = ['const LEVEL = [', wall, ...Array<string>(19).fill(open)].join('\n') + '\n';
    const part2 = [...Array<string>(19).fill(open), wall, '];'].join('\n') + '\n';
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'write_file', input: { path: 'level.js', content: part1 } }] },
      { calls: [{ name: 'append_file', input: { path: 'level.js', content: part2 } }] },
      // the same part again, and again with its first row left out: what a model going round in circles appends
      { calls: [{ name: 'append_file', input: { path: 'level.js', content: part2 } }] },
      { calls: [{ name: 'append_file', input: { path: 'level.js', content: part2.slice(part2.indexOf('\n') + 1) } }] },
      { text: 'Done: the level is 40 rows, walled.' },
    ]);
    await agent.run('write level.js: a 20 by 40 level map, walled all round', emit);
    expect(vfs.readText('/level.js')).toBe(part1 + part2);
    const told = fake.bodies.map((b) => JSON.stringify(b.messages));
    expect(told[2]).not.toContain('Not added');
    expect(told[3]).toContain('Not added: you appended this part to /level.js before, and it is in the file.');
    expect(told[4]).toContain('Not added: you appended this part to /level.js before');
    // two refusals are told, not stopped
    expect(events.at(-1)).toMatchObject({ type: 'done' });
  });

  it('counts the same unchanged write in one reply once', async () => {
    // Three of the same write in one reply stopped the run, "told each time", when it had been told nothing.
    const { vfs, agent, events, emit } = setup(OPENAI);
    vfs.writeFile('/notes.md', '# Notes\n\nThe first draft.\n');
    const same = { name: 'write_file', input: { path: 'notes.md', content: '# Notes\n\nThe first draft.\n' } };
    const fake = fakeProvider('openai', [{ calls: [same, same, same] }, { text: 'Done.' }]);
    await agent.run('save the notes', emit);
    expect(fake.bodies).toHaveLength(2);
    expect(events.at(-1)).toMatchObject({ type: 'done' });
  });

  it('tells the model of the same error three times in one reply, and stops only at the third step that fails so', async () => {
    // Three edits of a file it has not read, in one reply: each refused in the same words. The run stopped "the same step
    // failed three times" before the model had seen any of them.
    const edit = (old_string: string, new_string: string) => ({ name: 'edit_file', input: { path: 'src/app.js', old_string, new_string } });
    const three = { calls: [edit('"hello"', '"hi"'), edit('greeting', 'salutation'), edit('console.log', 'console.info')] };
    const { events, agent, emit } = setup(OPENAI);
    const fake = fakeProvider('openai', [three, { calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] }, { text: 'Read it first; done.' }]);
    await agent.run('rename things', emit);
    expect(fake.bodies).toHaveLength(3);
    expect(JSON.stringify(fake.bodies[1].messages)).toContain('read /src/app.js before you edit it');
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Read it first; done.' });
    // Three steps in a row that fail the same way still stop the run.
    const again = setup(OPENAI);
    const stuck = fakeProvider('openai', [three, { calls: [edit('"hello"', '"hi"')] }, three, { text: 'never asked' }]);
    await again.agent.run('rename things', again.emit);
    expect(stuck.bodies).toHaveLength(3);
    expect(again.events.at(-1)).toMatchObject({ type: 'error', message: 'The same step failed three times in a row, so the run stopped. Say how to proceed.' });
  });

  it("tells a reply stopped for writing a whole file again what it wrote, not that it nested a call", () => {
    // What the engine says of a 1,471-token file (its brackets balanced) written again into its write_file: its quote is
    // the file's start and end, whose brackets say nothing.
    const said = String.raw`generation_repetition: the reply went on repeating the same 1471 tokens ("function collides(shape, x, y) {\n  return shape.some((row, d…ds.               \n", 2 times: 3070 tokens) in a tool call and was stopped`;
    const note = repetitionNote(said);
    expect(note).toContain('2 times in a row) inside its tool call');
    expect(note).not.toContain('written inside itself');
  });

  it('finds a call written inside itself without end in what a tool would write, and nothing in code or data that repeats', () => {
    // what Nanbeige 4.3 33B wrote into tetris.html, its line 238 6,831 characters long
    const runaway = `function rotate(shape) {\n  const dirs = [[0,1],[1,0]];\n  const start = dirs.indexOf(dirsInv[${'dirs.indexOf('.repeat(513)}`;
    expect(runawayNesting(runaway)).toEqual({ unit: 'dirs.indexOf(', times: 513, line: 3 });
    expect(runawayNesting(`x = ${'f('.repeat(32)}`)).toEqual({ unit: 'f(', times: 32, line: 1 });
    // 31 in a row is let be; data and code that repeat close what they open
    expect(runawayNesting(`x = ${'f('.repeat(31)}`)).toBeNull();
    expect(runawayNesting(`const keys = [${'{"key":"ArrowRight"},'.repeat(600)}];`)).toBeNull();
    expect(runawayNesting(`const map = [${'0,'.repeat(2000)}];`)).toBeNull();
    // nesting closed again (a parser's test), and a file with much left open but nothing repeating, are none
    expect(runawayNesting(`${'['.repeat(40)}1${']'.repeat(40)}`)).toBeNull();
    expect(runawayNesting(Array.from({ length: 40 }, (_, i) => `function f${i}(a) {`).join('\n'))).toBeNull();
  });

  it('writes nothing that nests a call in itself without end, and reads past a file\'s end as said, not as a TypeError', async () => {
    const vfs = new Vfs();
    const ctx = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} } };
    const run = (name: string, input: Record<string, unknown>) => runTool({ id: 'c', name, input }, ctx);
    const runaway = `<script>\nconst start = ${'dirs.indexOf('.repeat(100)}`;
    for (const [name, input] of [['write_file', { path: 'game.html', content: runaway }], ['append_file', { path: 'game.html', content: runaway }]] as const) {
      const result = await run(name, input);
      expect(result.isError, name).toBe(true);
      expect(result.content).toContain('nothing was written: what you wrote repeats "dirs.indexOf(" 100 times in a row on its line 2');
      expect(vfs.exists('/game.html')).toBe(false);
    }
    expect((await run('write_file', { path: 'game.html', content: '<p>one</p>\n<p>two</p>\n' })).isError).toBeFalsy();
    await run('read_file', { path: 'game.html' });
    const edit = await run('edit_file', { path: 'game.html', old_string: '<p>two</p>', new_string: `<p>${'f('.repeat(40)}</p>` });
    expect(edit.isError).toBe(true);
    expect(vfs.readText('/game.html')).toBe('<p>one</p>\n<p>two</p>\n');
    // past the end: what the file has, where three TypeErrors in a row stopped a run
    const past = await run('read_file', { path: 'game.html', offset: 9, limit: 5 });
    expect(past.isError).toBeFalsy();
    expect(past.content).toBe('[/game.html has 3 lines, so there is nothing from line 9 on. Its last line is 3.]');
    vfs.writeFile('/long.js', `a\n${'x'.repeat(7000)}`);
    expect((await run('read_file', { path: 'long.js', offset: 4 })).content).toBe('[/long.js has 2 lines, so there is nothing from line 4 on. Its last line is 2, 7000 characters long: read it with char_start.]');
    // ending with a line break, as files do: the long line before the empty last one is named
    vfs.writeFile('/long2.js', `a\n${'x'.repeat(7000)}\n`);
    expect((await run('read_file', { path: 'long2.js', offset: 5 })).content).toBe('[/long2.js has 3 lines, so there is nothing from line 5 on. Its last line is 3; line 2 is 7000 characters long: read it with char_start.]');
  });

  it('lets the agent replace a file it knows whole after reading part of it, and still not one it has seen only part of', async () => {
    const vfs = new Vfs();
    const ctx = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} } };
    const run = (name: string, input: Record<string, unknown>) => runTool({ id: 'c', name, input }, ctx);
    const page = Array.from({ length: 40 }, (_, i) => `<p>line ${i + 1}</p>`).join('\n');
    // written whole, ten lines of it read (as Nanbeige 4.3 33B did), then written again: its own file, known in full
    expect((await run('write_file', { path: 'page.html', content: page })).isError).toBeFalsy();
    await run('read_file', { path: 'page.html', offset: 20, limit: 10 });
    await run('read_file', { path: 'page.html', char_start: 40, char_count: 30 });
    expect((await run('write_file', { path: 'page.html', content: `${page}\n<p>more</p>` })).isError).toBeFalsy();
    // a file it did not write, seen in part: refused until all of it is read, by lines or by characters
    vfs.writeFile('/notes.md', page);
    await run('read_file', { path: 'notes.md', offset: 1, limit: 5 });
    expect((await run('write_file', { path: 'notes.md', content: 'new' })).content).toContain('read all of /notes.md before replacing it');
    await run('read_file', { path: 'notes.md', char_start: 0, char_count: 100_000 });
    expect((await run('write_file', { path: 'notes.md', content: 'new' })).isError).toBeFalsy();
    // and changed by someone else since it was known whole: read again first, as before
    vfs.writeFile('/notes.md', 'theirs');
    expect((await run('write_file', { path: 'notes.md', content: 'mine' })).content).toContain('changed since you read it');
    // seen in part, deleted, written anew: the new file is its own, known in full
    vfs.writeFile('/old.md', page);
    await run('read_file', { path: 'old.md', offset: 3, limit: 2 });
    await run('delete_file', { path: 'old.md' });
    expect((await run('write_file', { path: 'old.md', content: 'fresh' })).isError).toBeFalsy();
    expect((await run('write_file', { path: 'old.md', content: 'fresh again' })).isError).toBeFalsy();
  });

  it("tells a model whose call the engine refused what was wrong with it when it asks again", async () => {
    // Nanbeige 4.3 33B with its thinking on wrote edit_file without its path, was asked again with no word, wrote the
    // same, and the run ended on the error.
    const said = 'tool_contract_error: tool edit_file: $: missing path; required arguments: ["path","old_string","new_string"]; no tool from this batch was executed';
    const refused = { error: { status: 422, body: JSON.stringify({ error: { message: said, type: 'server_error', code: 'tool_contract_error' } }) } };
    fakeProvider('openai', [refused, refused, (body) => ({ text: JSON.stringify(body.messages).includes('called edit_file without path') ? 'told' : 'not told' })]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('fix the page', emit);
    // asked again twice, told each time: the third try is taken
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'told' });
    // a third refusal in a row ends the run, saying why
    const thrice = fakeProvider('openai', [refused, refused, refused, { text: 'never asked' }]);
    const again = setup(OPENAI);
    await again.agent.run('fix the page', again.emit);
    expect(again.events.at(-1)).toMatchObject({ type: 'error' });
    expect(thrice.bodies).toHaveLength(3);
    expect(contractNote(said)).toBe('[OAIY] Your last reply called edit_file without path, so nothing in it ran. Call it again with every parameter it needs (path, old_string, new_string), each as its tool describes it.');
    expect(contractNote('tool_contract_error: tool read_file: $.offset: expected "integer"; required arguments: ["path"]; no tool from this batch was executed')).toContain('called read_file with offset: expected "integer", so nothing in it ran');
    expect(contractNote('tool_contract_error: tool video_project: $.action: value outside enum (allowed: "init", "status"); required arguments: ["action"]; no tool from this batch was executed')).toContain('value outside enum (allowed: "init", "status")');
    expect(contractNote('tool_contract_error: unexpected suffix after tool call; no tool from this batch was executed')).toBe("[OAIY] Your last reply's tool call could not be run, so nothing in it ran (unexpected suffix after tool call). Write the call again as its tool describes it.");
  });

  it('an unreadable view_image call is not the model refusing images', async () => {
    const quoted = { error: { status: 422, body: JSON.stringify({ error: { message: 'tool_contract_error: missing function tag; no tool from this batch was executed. The model wrote: "<tool_call>\\n{\\"name\\": \\"view_image\\"}"', code: 'tool_contract_error' } }) } };
    const fake = fakeProvider('openai', [quoted, quoted, { text: 'fine' }]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('look', emit, undefined, [{ mediaType: 'image/png', data: 'iVBORw0KGgo=' }]);
    expect(events.some((e) => e.type === 'status' && /does not take images/.test(e.message))).toBe(false);
    expect(JSON.stringify(fake.bodies.at(-1))).toContain('image_url');
  });

  it('with no provider the run says what to do', async () => {
    const vfs = new Vfs();
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => null, projectSummary: () => '' });
    const events: AgentEvent[] = [];
    await agent.run('hi', (e) => events.push(e));
    expect(events[0]).toMatchObject({ type: 'error' });
  });
});

describe('the plan and the goal', () => {
  const plan = (statuses: string[]) => ({ goal: 'A greeting that says hi', items: statuses.map((status, i) => ({ text: `step ${i + 1}`, status })) });

  it('shows the plan, and a run that stops with open steps is asked to carry on', async () => {
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: plan(['active', 'pending']) }] },
      { text: 'I think that is it.' },
      (body) => {
        expect(JSON.stringify(body.messages)).toContain('Your plan still has 2 open steps');
        return { calls: [{ name: 'update_plan', input: plan(['done', 'done']) }] };
      },
      { text: 'All done.' },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('greet', emit);
    expect(fake.bodies).toHaveLength(4);
    const plans = events.filter((e) => e.type === 'plan');
    expect(plans).toHaveLength(2);
    expect(agent.plan?.items.every((i) => i.status === 'done')).toBe(true);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(1);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'All done.' });
    expect(agent.turns.some((t) => t.role === 'user' && t.automatic)).toBe(true);
  });

  it('asks at most twice, then lets the run end', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: plan(['active', 'pending']) }] },
      { text: 'stopping' },
      { text: 'still stopping' },
      { text: 'really stopping' },
      { text: 'out of script' },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('greet', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(2);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'really stopping' });
  });

  it('a plan from an earlier request does not hold up a new one', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: plan(['active']) }] },
      { text: 'a' },
      { text: 'b' },
      { text: 'c' },
      { text: 'answer to the question' },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('greet', emit);
    events.length = 0;
    await agent.run('what is 2 + 2?', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(0);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'answer to the question' });
  });

  it('refuses an empty plan', async () => {
    fakeProvider('openai', [{ calls: [{ name: 'update_plan', input: { items: [] } }] }, { text: 'ok' }]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('go', emit);
    const result = events.find((e) => e.type === 'tool_result') as Extract<AgentEvent, { type: 'tool_result' }>;
    expect(result.result.isError).toBe(true);
    expect(agent.plan).toBeNull();
  });
});

describe('the record of failing apps', () => {
  function appSetup() {
    const s = setup(OPENAI);
    for (const root of ['a', 'b']) {
      s.vfs.writeFile(`/${root}/manifest.json`, JSON.stringify({ name: root, version: '1.0.0', main: 'ui/main.ui', files: { ui: ['ui/main.ui'] } }), { parents: true });
      s.vfs.writeFile(`/${root}/ui/main.ui`, '<App><Text>hi</Text></App>\n', { parents: true });
    }
    return s;
  }
  const breakA = { name: 'edit_file', input: { path: 'a/manifest.json', old_string: '["ui/main.ui"]', new_string: '["ui/main.ui","ui/x.ui"]' } };

  it('a fix checked with softn_check clears the failure: no nudge about errors already gone', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'read_file', input: { path: 'a/manifest.json' } }] },
      { calls: [breakA] },
      (body) => {
        expect(JSON.stringify((body.messages as unknown[]).at(-1))).toContain('lists ui/x.ui, which does not exist');
        return { calls: [{ name: 'write_file', input: { path: 'a/ui/x.ui', content: '<App />\n' } }, { name: 'softn_check', input: { app: 'a' } }] };
      },
      { text: 'Fixed and checked.' },
    ]);
    const { agent, events, emit } = appSetup();
    await agent.run('add a page', emit);
    expect(events.filter((e) => e.type === 'check').map((e) => (e as { state: string }).state)).toEqual(['running', 'failed']);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(0);
    expect(agent.failingApps.size).toBe(0);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Fixed and checked.' });
  });

  it('a failure left in one app does not nudge a later run that works on another', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'read_file', input: { path: 'a/manifest.json' } }] },
      { calls: [breakA] },
      { text: 'left it' },
      { text: 'still left' },
      { text: 'giving up' },
      { calls: [{ name: 'read_file', input: { path: 'b/ui/main.ui' } }] },
      { calls: [{ name: 'edit_file', input: { path: 'b/ui/main.ui', old_string: 'hi', new_string: 'hello' } }] },
      { text: 'Changed b.' },
    ]);
    const { agent, events, emit } = appSetup();
    await agent.run('break a', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(2);
    expect(agent.failingApps.has('a')).toBe(true);
    events.length = 0;
    await agent.run('change b', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(0);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Changed b.' });
  });
});

describe('plan first, and carry on while there is progress', () => {
  it('a task that changes several files without a plan is asked for one, once', async () => {
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'write_file', input: { path: 'a.txt', content: 'a' } }, { name: 'write_file', input: { path: 'b.txt', content: 'b' } }] },
      (body) => {
        expect(JSON.stringify(body.messages)).toContain('there is no plan yet. Call update_plan now');
        return { calls: [{ name: 'write_file', input: { path: 'c.txt', content: 'c' } }] };
      },
      { text: 'Wrote three files.' },
    ]);
    const { agent, emit } = setup(OPENAI);
    await agent.run('write three files', emit);
    expect(JSON.stringify(fake.bodies.at(-1)).match(/there is no plan yet/g)).toHaveLength(1);
  });

  it('a one-file fix is not asked for a plan', async () => {
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] },
      { calls: [{ name: 'edit_file', input: { path: 'src/app.js', old_string: 'hello', new_string: 'hi' } }] },
      { text: 'Fixed.' },
    ]);
    const { agent, emit } = setup(OPENAI);
    await agent.run('fix the greeting', emit);
    expect(JSON.stringify(fake.bodies)).not.toContain('there is no plan yet');
  });

  it('keeps asking to carry on while steps get done, beyond two times', async () => {
    const step = (done: number) => ({ goal: 'three things', items: [0, 1, 2].map((i) => ({ text: `thing ${i + 1}`, status: i < done ? 'done' : 'pending' })) });
    fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: step(0) }] },
      { text: 'pausing' },
      { calls: [{ name: 'update_plan', input: step(1) }] },
      { text: 'pausing again' },
      { calls: [{ name: 'update_plan', input: step(2) }] },
      { text: 'and again' },
      { calls: [{ name: 'update_plan', input: step(3) }] },
      { text: 'All three done.' },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('do three things', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(3);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'All three done.' });
  });
});

describe('the plan, step by step until it is done', () => {
  const site = { goal: 'A small site', items: [{ text: 'Write the page', status: 'active' }, { text: 'Style it', status: 'pending' }, { text: 'Check it', status: 'pending' }] };
  const last = (body: Record<string, unknown>) => JSON.stringify((body.messages as unknown[]).at(-1));
  const statuses = (events: AgentEvent[]) => events.filter((e) => e.type === 'plan').map((e) => (e as Extract<AgentEvent, { type: 'plan' }>).plan.items.map((i) => i.status).join(' '));

  it('changes one step, or the whole list, and keeps a step in progress', () => {
    const plan = settlePlan(readPlan({ goal: 'g', items: ['a', 'b'] }));
    expect(plan.items.map((i) => i.status)).toEqual(['active', 'pending']);
    const next = settlePlan(readPlan({ step: 1, status: 'done' }, plan));
    expect(next).toEqual({ goal: 'g', items: [{ text: 'a', status: 'done' }, { text: 'b', status: 'active' }] });
    expect(readPlan({ step: 2, text: 'b, better' }, next).items[1]).toEqual({ text: 'b, better', status: 'active' });
    // The whole list again keeps the goal when it leaves it out.
    expect(readPlan({ items: [{ text: 'a', status: 'done' }, { text: 'c', status: 'pending' }] }, next).goal).toBe('g');
    expect(() => readPlan({ step: 1, status: 'done' }, null)).toThrow(/no plan yet/);
    expect(() => readPlan({ step: 3, status: 'done' }, next)).toThrow(/steps 1 to 2/);
    expect(() => readPlan({ step: 1 }, next)).toThrow(/say what changes/);
    expect(planChanges(plan, next)).toEqual({ done: [0], started: [1] });
    // A step found by its wording, wherever it moved.
    expect(planChanges(next, readPlan({ items: [{ text: 'b', status: 'done' }, { text: 'a', status: 'done' }] }, next)).done).toEqual([0]);
    // A new plan, or one for another goal: its steps done from the start were not finished by it.
    expect(planChanges(null, readPlan({ items: [{ text: 'x', status: 'done' }] })).done).toEqual([]);
    // update_plan omits strict enum constraints so local models writing "in_progress"/"completed" normalize cleanly.
    const planSpec = TOOLS.find((t) => t.name === 'update_plan')!;
    const planProps = planSpec.parameters.properties as Record<string, any>;
    expect(planProps.status.enum).toBeUndefined();
    expect(planProps.items.items.properties.status.enum).toBeUndefined();
    expect(planProps.items.items.required).toEqual(['text']);
    expect(
      readPlan({
        goal: 'g',
        items: [
          { text: 'a', status: 'completed' },
          { text: 'b', status: 'in_progress' },
          { text: 'c', status: 'in-progress' },
          { text: 'd', status: 'skipped' },
          { text: 'e' },
        ],
      }).items.map((i) => i.status),
    ).toEqual(['done', 'active', 'active', 'done', 'pending']);
    expect(planChanges(plan, readPlan({ goal: 'other', items: [{ text: 'a', status: 'done' }] })).done).toEqual([]);
  });

  it('a saved conversation gives the plan back, one-step changes and all', () => {
    const call = (input: Record<string, unknown>, n: number) => ({ role: 'assistant' as const, text: '', calls: [{ id: `c${n}`, name: 'update_plan', input }] });
    const turns = [
      { role: 'user' as const, text: 'make a small site' },
      call(site, 1),
      call({ step: 1, status: 'done' }, 2),
      // Refused (no such step): the plan stays as it was.
      call({ step: 9, status: 'done' }, 3),
      call({ step: 2, text: 'Style it in blue' }, 4),
    ];
    expect(planAfter(turns)).toEqual({ goal: 'A small site', items: [{ text: 'Write the page', status: 'done' }, { text: 'Style it in blue', status: 'active' }, { text: 'Check it', status: 'pending' }] });
    expect(planAfter(turns.slice(0, 1))).toBeNull();
  });

  it('a step marked done is reviewed, with the files it changed, and the next one starts', async () => {
    const fake = fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: site }] },
      // Written and marked done in one reply: the file is the step's.
      { calls: [{ name: 'write_file', input: { path: 'site/index.html', content: '<h1>Hi</h1>\n' } }, { name: 'update_plan', input: { step: 1, status: 'done' } }] },
      (body) => {
        const said = last(body);
        expect(said).toContain('Plan updated: 1 of 3 done.');
        expect(said).toContain('Review step 1 \\"Write the page\\" before going on. While it was in progress you changed /site/index.html. Read back what you changed (read_file)');
        expect(said).toContain('set the step back to \\"active\\"');
        expect(said).toContain('Then carry on with step 2 \\"Style it\\"');
        return { calls: [{ name: 'read_file', input: { path: 'site/index.html' } }] };
      },
      { calls: [{ name: 'update_plan', input: { step: 2, status: 'done' } }] },
      (body) => {
        // Nothing changed while step 2 was in progress: nothing to review, on to step 3.
        expect(last(body)).not.toContain('Review');
        expect(last(body)).toContain('Now: step 3 \\"Check it\\"');
        return { calls: [{ name: 'update_plan', input: { step: 3, status: 'done' } }] };
      },
      { text: 'The site is written.' },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a small site', emit);
    expect(statuses(events)).toEqual(['active pending pending', 'done active pending', 'done done active', 'done done done']);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(0);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'The site is written.' });
    expect(fake.bodies).toHaveLength(6);
  });

  it('a step that only made pictures is looked at, not read back', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: site }] },
      { calls: [{ name: 'write_file', input: { path: 'shots/phone.png', content: 'not really a picture' } }, { name: 'update_plan', input: { step: 1, status: 'done' } }] },
      (body) => {
        expect(last(body)).toContain('you changed /shots/phone.png. Look at the pictures with view_image, and make sure');
        expect(last(body)).not.toContain('read_file');
        return { calls: [{ name: 'update_plan', input: { items: site.items.map((i) => ({ ...i, status: 'done' })) } }] };
      },
      { text: 'Done.' },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a small site', emit);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Done.' });
  });

  it('the plan can change while it works: steps added, reworded, and one reopened', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: site }] },
      { calls: [{ name: 'write_file', input: { path: 'site/index.html', content: '<h1>Hi</h1>\n' } }, { name: 'update_plan', input: { step: 1, status: 'done' } }] },
      // The review finds a mistake: step 1 again, and a step added.
      { calls: [{ name: 'update_plan', input: { items: [{ text: 'Write the page', status: 'active' }, { text: 'Add a contact form', status: 'pending' }, { text: 'Style it', status: 'pending' }, { text: 'Check it', status: 'pending' }] } }] },
      (body) => {
        expect(last(body)).toContain('Plan updated: 0 of 4 done.');
        return { calls: [{ name: 'update_plan', input: { step: 3, text: 'Style it in blue' } }] };
      },
      { calls: [{ name: 'update_plan', input: { items: [{ text: 'Write the page', status: 'done' }, { text: 'Add a contact form', status: 'done' }, { text: 'Style it in blue', status: 'done' }, { text: 'Check it', status: 'done' }] } }] },
      { text: 'Done, in blue, with a form.' },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a small site', emit);
    expect(agent.plan?.goal).toBe('A small site');
    expect(agent.plan?.items.map((i) => i.text)).toEqual(['Write the page', 'Add a contact form', 'Style it in blue', 'Check it']);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Done, in blue, with a form.' });
  });

  it('works on until every step is done, however many times it stops, while steps get done', async () => {
    const eight = { goal: 'eight things', items: Array.from({ length: 8 }, (_, i) => ({ text: `thing ${i + 1}`, status: 'pending' })) };
    const script: Array<Parameters<typeof fakeProvider>[1][number]> = [{ calls: [{ name: 'update_plan', input: eight }] }];
    for (let i = 1; i <= 8; i++) {
      script.push({ text: 'pausing here' });
      const step = i;
      script.push((body) => {
        expect(last(body)).toContain(`Carry on with step ${step} \\"thing ${step}\\"`);
        return { calls: [{ name: 'update_plan', input: { step, status: 'done' } }] };
      });
    }
    script.push({ text: 'All eight done.' });
    fakeProvider('openai', script);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('do eight things', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(8);
    expect(agent.plan?.items.every((i) => i.status === 'done')).toBe(true);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'All eight done.' });
  });

  it('stopping right after saying what comes next is met with a short "do it now"', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: site }] },
      { text: 'The page is written. Let me check the desktop layout.' },
      (body) => {
        expect(last(body)).toContain('You said what you would do next, then stopped before doing it: do it now, with the tool it needs. Step 1 \\"Write the page\\" is in progress (3 open steps)');
        return { calls: [{ name: 'update_plan', input: { items: site.items.map((i) => ({ ...i, status: 'done' })) } }] };
      },
      { text: 'Done.' },
    ]);
    const { events, emit, agent } = setup(OPENAI);
    await agent.run('make a small site', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(1);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Done.' });
  });

  it('checking between stops is working too: it is asked to go on, not let go after two', async () => {
    const script: Array<Parameters<typeof fakeProvider>[1][number]> = [{ calls: [{ name: 'update_plan', input: site }] }];
    for (let i = 0; i < 4; i++) script.push({ calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] }, { text: `looked again (${i})` });
    script.push({ calls: [{ name: 'update_plan', input: { items: site.items.map((i) => ({ ...i, status: 'done' })) } }] }, { text: 'Done at last.' });
    fakeProvider('openai', script);
    const { events, emit, agent } = setup(OPENAI);
    await agent.run('make a small site', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(4);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Done at last.' });
  });

  it('after many steps without the plan moving, says where the work is', async () => {
    const script: Array<Parameters<typeof fakeProvider>[1][number]> = [{ calls: [{ name: 'update_plan', input: site }] }];
    for (let i = 0; i < 12; i++) script.push({ calls: [{ name: 'write_file', input: { path: 'site/index.html', content: `<h1>Hi ${i}</h1>\n` } }] });
    script.push((body) => {
      expect(last(body)).toContain('12 steps since the plan last changed, and step 1 \\"Write the page\\" is still in progress');
      return { calls: [{ name: 'update_plan', input: { items: site.items.map((i) => ({ ...i, status: 'done' })) } }] };
    });
    script.push({ text: 'Done.' });
    const fake = fakeProvider('openai', script);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a small site', emit);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Done.' });
    expect(JSON.stringify(fake.bodies.at(-1)).match(/steps since the plan last changed/g)).toHaveLength(1);
  });

  it('a new request hears of the plan left open, and is not held to it', async () => {
    fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: site }] },
      { text: 'a' },
      { text: 'b' },
      { text: 'c' },
      (body) => {
        expect(JSON.stringify(body.messages)).toContain('Your plan from before (\\"A small site\\") still has 3 open steps: 1. Write the page; 2. Style it; 3. Check it. If this message is about that work, carry on with it');
        return { text: '4' };
      },
    ]);
    const { agent, events, emit } = setup(OPENAI);
    await agent.run('make a small site', emit);
    events.length = 0;
    await agent.run('what is 2 + 2?', emit);
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(0);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: '4' });
  });

  it('a message while it works may change the plan', async () => {
    const ref: { agent?: Agent } = {};
    fakeProvider('openai', [
      { calls: [{ name: 'update_plan', input: site }] },
      () => {
        ref.agent!.interject('make it blue');
        return { calls: [{ name: 'read_file', input: { path: 'src/app.js' } }] };
      },
      (body) => {
        expect(last(body)).toContain('If it changes what is wanted, change the plan to match (update_plan) before you carry on.]');
        expect(last(body)).toContain('make it blue');
        return { calls: [{ name: 'update_plan', input: { items: site.items.map((i) => ({ ...i, status: 'done' })) } }] };
      },
      { text: 'Done.' },
    ]);
    const s = setup(OPENAI);
    ref.agent = s.agent;
    await s.agent.run('make a small site', s.emit);
    expect(s.events.at(-1)).toMatchObject({ type: 'done', text: 'Done.' });
  });
});

/** An agent of the tests below, on a cloud model unless `options` says otherwise. */
const agentWith = (options: Partial<ConstructorParameters<typeof Agent>[0]> = {}) =>
  new Agent({ vfs: new Vfs(), gate: new NetGate(), provider: () => ({ ...OPENAI, contextTokens: 128_000 }), projectSummary: () => '', ...options });
const LOCAL_MODEL: ProviderConfig = { ...LOCAL, contextTokens: 65_536 };
const SERVICES = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video', speechModel: 'speech' };
/** A live preview that shows nothing wrong, and counts the pages it was asked to check. */
function quietPreview(checked: string[] = []): PreviewHost {
  const report = async () => ({ page: 'x', problems: [], done: [] });
  return {
    target: null,
    check: async (target?: PreviewTarget) => {
      checked.push(JSON.stringify(target));
      return { ok: true, errors: [], problems: [], page: 'x' };
    },
    inspect: report,
    act: report,
    screenshot: async () => { throw new Error('no picture in this test'); },
    setViewport: () => ({ width: 1, height: 1 }),
    viewport: () => ({ width: 1, height: 1 }),
  } as unknown as PreviewHost;
}
const messagesOf = (body: Record<string, unknown>) => JSON.stringify(body.messages);
const toolNames = (body: Record<string, unknown>) => (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);

describe('an app written file by file', () => {
  const write = (path: string, content: string) => ({ calls: [{ name: 'write_file', input: { path, content } }] });
  const manifest = write('app/manifest.json', '{"name":"Gym","engine":2,"main":"index.html"}');

  it('is not stopped for its missing main page while its other files are still being written, on either path', async () => {
    for (const discover of [false, true]) {
      const vfs = new Vfs();
      const fake = fakeProvider('openai', [
        manifest,
        write('app/styles.css', 'body { margin: 0; }\n'),
        write('app/app.js', 'const sets = 1;\n'),
        write('app/data.js', 'const names = ["squat"];\n'),
        write('app/index.html', '<h1>Gym</h1>\n<script src="app.js"></script>\n'),
        { text: 'The gym tracker is ready.' },
      ]);
      const events: AgentEvent[] = [];
      await agentWith({ vfs, discoverTools: () => discover }).run('Make a gym tracker app', (e) => events.push(e));
      expect(events.at(-1), `discover ${discover}`).toMatchObject({ type: 'done', text: 'The gym tracker is ready.' });
      expect(vfs.exists('/app/index.html')).toBe(true);
      expect(fake.bodies).toHaveLength(6);
    }
  });

  it('is not stopped for it while a large file is written in parts either, as it is told to write one', async () => {
    const vfs = new Vfs();
    const append = (path: string, content: string) => ({ calls: [{ name: 'append_file', input: { path, content } }] });
    fakeProvider('openai', [
      manifest,
      write('app/app.js', 'const sets = 1;\n'),
      ...Array.from({ length: 4 }, (_, i) => append('app/app.js', `const part${i} = ${i};\n`)),
      write('app/index.html', '<h1>Gym</h1>\n<script src="app.js"></script>\n'),
      { text: 'The gym tracker is ready.' },
    ]);
    const events: AgentEvent[] = [];
    await agentWith({ vfs }).run('Make a gym tracker app', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'The gym tracker is ready.' });
    expect(vfs.readText('/app/app.js')).toContain('part3');
    // (a part added at every step has the same limit in the end as a file added at every step)
    const fake = fakeProvider('openai', [manifest, write('app/app.js', 'const sets = 1;\n'), ...Array.from({ length: 60 }, (_, i) => append('app/app.js', `const n${i} = ${i};\n`))]);
    await agentWith().run('Make a gym tracker app', (e) => events.push(e));
    expect(fake.bodies).toHaveLength(30);
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('The same errors in app/ are still there after 30 steps') });
  });

  it('still stops when three changes to the files it has leave the same errors, told before the last that they did not help', async () => {
    const vfs = new Vfs();
    const fake = fakeProvider('openai', [
      manifest,
      write('app/app.js', 'const sets = 1;\n'),
      write('app/app.js', 'const sets = 2;\n'),
      // (deleting a file and writing it again adds nothing new)
      { calls: [{ name: 'delete_file', input: { path: 'app/app.js' } }, { name: 'write_file', input: { path: 'app/app.js', content: 'const sets = 3;\n' } }] },
      { text: 'never asked' },
    ]);
    const events: AgentEvent[] = [];
    await agentWith({ vfs }).run('Make a gym tracker app', (e) => events.push(e));
    expect(fake.bodies).toHaveLength(4);
    expect(messagesOf(fake.bodies[2])).not.toContain('did not fix them');
    expect(messagesOf(fake.bodies[3])).toContain('These are the same errors as before, so this step did not fix them');
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('The same errors in app/ came back 3 times') });
  });

  it('brings back the list a person had in an app, where the change or its tries emptied it', async () => {
    const vfs = new Vfs();
    vfs.writeFile('/apps/h/manifest.json', '{"name":"H","engine":2,"version":"1.0.0","main":"index.html"}', { parents: true });
    vfs.writeFile('/apps/h/index.html', '<h1>H</h1><script src="app.js"></script>');
    vfs.writeFile('/apps/h/app.js', 'let a = 1;');
    const list = '[{"name":"Walk"}]';
    const runWith = async (script: string) => {
      let store: Record<string, string>[] = [{ habits: list }];
      const preview = { ...quietPreview(), saved: () => store.map((s) => ({ ...s })), save: (_: unknown, to: Record<string, string>[]) => { store = to; }, check: async () => { store = [{}]; return { ok: true, errors: [], at: 0 }; } } as unknown as PreviewHost;
      const events: AgentEvent[] = [];
      fakeProvider('openai', [{ calls: [{ name: 'read_file', input: { path: 'apps/h/app.js' } }] }, write('apps/h/app.js', script), { text: 'Done.' }, { text: 'Done.' }]);
      await agentWith({ vfs, preview }).run('Change it', (e) => events.push(e));
      return { store, said: events.filter((e) => e.type === 'notice').map((e) => (e as { message: string }).message).join() };
    };
    const changed = await runWith('let a = 2;');
    expect(changed.store).toEqual([{ habits: list }]);
    expect(changed.said).toContain('What you had saved in apps/h/ was gone after this change, so OAIY put it back.');
  });
  it('puts an app that was there back as it last started, once, and has the change begun again', async () => {
    const seeded = () => {
      const vfs = new Vfs();
      vfs.writeFile('/apps/pay/manifest.json', '{"name":"Pay","engine":2,"version":"1.0.0","main":"index.html"}', { parents: true });
      vfs.writeFile('/apps/pay/index.html', '<h1>Pay</h1><script src="app.js"></script>');
      vfs.writeFile('/apps/pay/app.js', 'const rate = 1;\n');
      vfs.writeFile('/apps/pay/notes.txt', 'mine');
      return vfs;
    };
    const preview = (vfs: Vfs, starts = (js: string) => !js.includes('BAD')) => ({ ...quietPreview(), check: async () => {
      const ok = starts(vfs.readText('/apps/pay/app.js'));
      return { ok, errors: ok ? [] : ['app.js:1 — rows is not iterable'], at: 0 };
    } }) as unknown as PreviewHost;
    const change = (content: string) => write('apps/pay/app.js', content);
    const bad = (n: number) => change(`const BAD = ${n};\n`);

    // what started in this run is what it goes back to, and the rest of the run goes on from there
    let vfs = seeded();
    let events: AgentEvent[] = [];
    const fake = fakeProvider('openai', [{ calls: [{ name: 'read_file', input: { path: 'apps/pay/app.js' } }] }, change('const rate = 2;\n'), bad(1), bad(2), bad(3), change('const rate = 3;\n'), { text: 'Done.' }]);
    await agentWith({ vfs, preview: preview(vfs) }).run('Change the rate', (e) => events.push(e));
    expect(messagesOf(fake.bodies[5])).toContain('OAIY put apps/pay/ back as it was when it last started');
    expect(messagesOf(fake.bodies[5])).toContain('apps/pay/app.js:\\nconst rate = 2;');
    expect(events.filter((e) => e.type === 'notice').map((e) => (e as { message: string }).message).join()).toContain('so OAIY put apps/pay/ back as it was when it last started');
    expect(events.at(-1)).toMatchObject({ type: 'done' });
    expect(vfs.readText('/apps/pay/app.js')).toBe('const rate = 3;\n');

    // broken again in the same way: the run stops, and what the person has works
    vfs = seeded();
    events = [];
    fakeProvider('openai', [{ calls: [{ name: 'read_file', input: { path: 'apps/pay/app.js' } }] }, ...[1, 2, 3, 4, 5, 6].map(bad), { text: 'never asked' }]);
    await agentWith({ vfs, preview: preview(vfs) }).run('Change the rate', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('The app is back as it was when it last started.') });
    expect(vfs.readText('/apps/pay/app.js')).toBe('const rate = 1;\n');
    expect(vfs.readText('/apps/pay/notes.txt')).toBe('mine');

    // one that did not start before either is left as the agent has it
    vfs = seeded();
    events = [];
    fakeProvider('openai', [{ calls: [{ name: 'read_file', input: { path: 'apps/pay/app.js' } }] }, ...[1, 2, 3].map(bad), { text: 'never asked' }]);
    await agentWith({ vfs, preview: preview(vfs, () => false) }).run('Change the rate', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.not.stringContaining('The app is back') });
    expect(vfs.readText('/apps/pay/app.js')).toBe('const BAD = 3;\n');
  });

  it('stops in the end where a file more at every step leaves the same errors, told on the way what to write', async () => {
    const fake = fakeProvider('openai', [manifest, ...Array.from({ length: 60 }, (_, i) => write(`app/fix${i}.js`, `const n = ${i};\n`))]);
    const events: AgentEvent[] = [];
    await agentWith().run('Make a gym tracker app', (e) => events.push(e));
    expect(fake.bodies).toHaveLength(30);
    expect(messagesOf(fake.bodies[9])).not.toContain('is the next one to write');
    expect(messagesOf(fake.bodies[10])).toContain('is the next one to write');
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('The same errors in app/ are still there after 30 steps') });
  });
});

describe('a guide is given where its text is not before the model', () => {
  const local = (options: Partial<ConstructorParameters<typeof Agent>[0]> = {}) => agentWith({ provider: () => LOCAL_MODEL, discoverTools: () => true, preview: quietPreview(), ...options });
  const WEB = '[OAIY] The web guide follows';

  it("to a local model's helper, with its task, or once it writes a page", async () => {
    const delegate = (instructions: string) => ({ calls: [{ name: 'use_tool', input: { name: 'delegate', arguments: { tasks: [{ title: 'Home', instructions }] } } }] });
    const page = { calls: [{ name: 'write_file', input: { path: 'index.html', content: '<h1>Bakery</h1>\n' } }] };
    // the parent has read the guide with its request; the task asks for a page itself
    const asked = fakeProvider('openai', [delegate('Write index.html, the home page.'), page, { text: 'Wrote it.' }, { text: 'Done.' }]);
    await local().run('Make me a website for my bakery', () => {});
    expect(messagesOf(asked.bodies[0])).toContain(WEB);
    expect(messagesOf(asked.bodies[1])).toContain(WEB);
    // (once: not again with the page it writes)
    expect(messagesOf(asked.bodies[2]).split(WEB)).toHaveLength(2);
    // a task that does not say it is a page: with the page
    const silent = fakeProvider('openai', [delegate('Write the opening hours and the address.'), page, { text: 'Wrote it.' }, { text: 'Done.' }]);
    await local().run('Make me a website for my bakery', () => {});
    expect(messagesOf(silent.bodies[1])).not.toContain(WEB);
    expect(messagesOf(silent.bodies[2])).toContain(WEB);
  });

  it('again once the turn that held it was summarized away, and not while it is in view', async () => {
    const page = (path: string) => ({ calls: [{ name: 'write_file', input: { path, content: '<h1>Hi</h1>\n' } }] });
    const fake = fakeProvider('openai', [page('index.html'), { text: 'Built it.' }, { text: 'Changed it.' }, { text: 'Goal: a page about recipes. It is done.' }, { text: 'On it now.', ...page('gardens.html') }, { text: 'Built that too.' }]);
    const agent = local();
    await agent.run('Make a web page about recipes', () => {});
    await agent.run('Now make the web page shorter', () => {});
    expect(messagesOf(fake.bodies[2]).split(WEB)).toHaveLength(2);
    agent.turns.push({ role: 'user', text: `thanks ${'x'.repeat(30_000)}` }, { role: 'assistant', text: 'y'.repeat(30_000), calls: [] });
    expect((await agent.compactNow(() => {})).how).toBe('summary');
    await agent.run('Now make another web page, about gardens', () => {});
    expect(messagesOf(fake.bodies[4]).split(WEB)).toHaveLength(2);
    expect(messagesOf(fake.bodies[5]).split(WEB)).toHaveLength(2);
  });

  it('once for a reply that writes two pages', async () => {
    const fake = fakeProvider('openai', [
      { calls: ['a.html', 'b.html'].map((path) => ({ name: 'write_file', input: { path, content: '<h1>Hi</h1>\n' } })) },
      { text: 'Done.' },
    ]);
    await local().run('hello', () => {});
    expect(messagesOf(fake.bodies[1]).split(WEB)).toHaveLength(2);
  });

  it('once for a reply that makes four pictures, none of them made yet', async () => {
    const pictures = { calls: ['a', 'b', 'c', 'd'].map((name) => ({ name: 'use_tool', input: { name: 'generate_image', arguments: { prompt: 'a cat', path: `img/${name}.png` } } })) };
    const fake = fakeProvider('openai', [pictures, { text: 'Done.' }]);
    await local({ media: () => SERVICES }).run('hello', () => {});
    const said = (fake.bodies[1].messages as Array<{ role: string; content: string }>).filter((m) => m.role === 'tool').map((m) => m.content);
    expect(said).toHaveLength(4);
    for (const s of said) expect(s).toContain('Not made yet');
    expect(said.filter((s) => s.includes('[OAIY] The media guide follows'))).toHaveLength(1);
  });
});

describe("a helper's tools", () => {
  it('include the page tools once its work is a page, though the main agent had read no guide when it started', async () => {
    const task = { tasks: [{ title: 'Home', instructions: 'Write the front of the shop, then check it.' }] };
    for (const discover of [false, true]) {
      const call = (name: string, input: Record<string, unknown>) => ({ calls: [discover ? { name: 'use_tool', input: { name, arguments: input } } : { name, input }] });
      const checked: string[] = [];
      const fake = fakeProvider('openai', [
        call('delegate', task),
        { calls: [{ name: 'write_file', input: { path: 'index.html', content: '<h1>Bakery</h1>\n' } }] },
        call('page_check', { path: 'index.html' }),
        { text: 'Wrote and checked it.' },
        { text: 'Done.' },
      ]);
      const events: AgentEvent[] = [];
      await agentWith({ provider: () => (discover ? LOCAL_MODEL : { ...OPENAI, contextTokens: 128_000 }), discoverTools: () => discover, preview: quietPreview(checked) }).run('Make me a site for my bakery', (e) => events.push(e));
      const answer = String((fake.bodies[3].messages as Array<{ content: unknown }>).at(-1)!.content);
      expect(answer, `discover ${discover}`).not.toContain('is not one of your tools');
      expect(checked).toHaveLength(1);
      expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Done.' });
      if (!discover) {
        // a cloud model's helper starts with a short list, as the main agent does, and never has the main agent's own tools
        expect(toolNames(fake.bodies[1])).not.toContain('page_check');
        expect(toolNames(fake.bodies[2])).toEqual(expect.arrayContaining(['page_check', 'preview_screenshot']));
        expect(new Set(toolNames(fake.bodies[2])).size).toBe(toolNames(fake.bodies[2]).length);
        for (const name of ['delegate', 'update_plan', 'ask_user_question', 'softn_check']) expect(toolNames(fake.bodies[2])).not.toContain(name);
      }
    }
  });

  it('leave the editing tools out of a small window, whatever the work is', async () => {
    for (const [contextTokens, has] of [[12_000, false], [64_000, true]] as const) {
      const fake = fakeProvider('openai', [{ calls: [{ name: 'delegate', input: { tasks: [{ title: 'Trim', instructions: 'Trim the video clip.' }] } }] }, { text: 'Trimmed.' }, { text: 'Done.' }]);
      await agentWith({ subAgents: () => ({ contextTokens, parallel: 1 }) }).run('hello', () => {});
      expect(toolNames(fake.bodies[0])).not.toContain('video_project');
      expect(toolNames(fake.bodies[1]).includes('video_project')).toBe(has);
    }
  });
});

describe('the guides a request reads', () => {
  const guidesOf = async (prompt: string, vfs = new Vfs(), discover = false) => {
    const fake = fakeProvider('openai', [{ text: 'ok' }]);
    await agentWith({ vfs, media: () => SERVICES, discoverTools: () => discover, ...(discover ? { provider: () => LOCAL_MODEL } : {}) }).run(prompt, () => {});
    return [...messagesOf(fake.bodies[0]).matchAll(/The (app|web|video|media|document) guide(?: follows|:)/g)].map((m) => m[1]).sort();
  };

  it('leave out the video guide for a page or an app that only moves, has a timeline or a caption', async () => {
    for (const discover of [false, true]) {
      expect(await guidesOf('Build a landing page for my cafe with a subtle fade-in animation', new Vfs(), discover)).toEqual(['web']);
      expect(await guidesOf('Make a web page showing our project timeline', new Vfs(), discover)).toEqual(['web']);
      expect(await guidesOf('Make a calculator app with animated buttons', new Vfs(), discover)).toEqual(['app']);
      expect(await guidesOf('Add a caption under the logo on my homepage', new Vfs(), discover)).not.toContain('video');
    }
    // nor for one that is being worked on, whose request does not name it
    const page = new Vfs();
    page.writeFile('/index.html', '<h1>Cafe</h1>\n');
    expect(await guidesOf('Animate the buttons', page)).toEqual([]);
    // (a project with a video in it is worked on as one, a page beside it or not)
    page.writeFile('/video/film/project.json', JSON.stringify({ version: 1, scenes: [{ id: 'shot1', file: 'clips/shot1.mp4' }] }), { parents: true });
    expect(await guidesOf('Add captions, please', page)).toEqual(['video']);
  });

  it('keep the video guide for a video, by its strong words anywhere and by the others where there is no page or app', async () => {
    for (const prompt of ['Make an animation of a cat', 'Make a short movie about my dog', 'Write a sketch about two dentists', 'Make a commercial for my cafe']) expect(await guidesOf(prompt), prompt).toContain('video');
    expect(await guidesOf('Make a video for my landing page')).toEqual(['video', 'web']);
    expect(await guidesOf('Add subtitles to the clip on my web page')).toEqual(['video', 'web']);
  });

  it('a first picture for a page that is animated waits for the picture guide, not the video one', async () => {
    const fake = fakeProvider('openai', [{ calls: [{ name: 'generate_image', input: { prompt: 'a cafe', path: 'img/hero.png' } }] }, { text: 'ok' }]);
    await agentWith({ media: () => SERVICES }).run('Build a landing page for my cafe with a subtle fade-in animation', () => {});
    expect(messagesOf(fake.bodies[1])).toContain('Not made yet. [OAIY] The media guide is now in your instructions');
  });

  it('are the web one for a plain HTML file, and the app one for a web app, which says a plain page is fine', async () => {
    expect(await guidesOf('Make a calculator in one HTML file')).toEqual(['web']);
    expect(await guidesOf('Make a snake game in plain HTML and JavaScript, no frameworks')).toEqual(['web']);
    expect(await guidesOf('Make a web app to track my gym sessions')).toEqual(['app']);
    expect(await guidesOf('Add a pricing table to my website')).toEqual(['web']);
    // a page asked for in a project that is an app is the app's
    const app = new Vfs();
    app.writeFile('/app/manifest.json', '{"name":"Gym","engine":2,"main":"index.html"}', { parents: true });
    app.writeFile('/app/index.html', '<h1>Gym</h1>\n');
    expect(await guidesOf('Add a single HTML page to the app for its settings', app)).toEqual(['app', 'web']);
    // a stack that is named is that stack's
    expect(await guidesOf('Make a single HTML dashboard with React')).toContain('app');
    for (const discover of [false, true]) {
      const fake = fakeProvider('openai', [{ text: 'ok' }]);
      await agentWith({ discoverTools: () => discover }).run('Make a web app to track my gym sessions', () => {});
      expect(messagesOf(fake.bodies[0])).toContain('If the user wants a plain web page or a single HTML file, write that instead: no manifest is needed');
    }
  });
});

describe('a reply with nothing in it', () => {
  const list = { calls: [{ name: 'list_files', input: { path: '/' } }] };

  it('is asked for its answer once, and the person is told when it stays empty', async () => {
    const fake = fakeProvider('openai', [list, { text: '' }, { text: 'There are no files yet.' }]);
    const events: AgentEvent[] = [];
    await agentWith().run('What is in this project?', (e) => events.push(e));
    expect(messagesOf(fake.bodies[2])).toContain('Your last reply was empty');
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'There are no files yet.' });
    expect(events.some((e) => e.type === 'notice')).toBe(false);

    const silent = fakeProvider('openai', [list, { text: '' }, { text: '' }, { text: 'never asked' }]);
    const told: AgentEvent[] = [];
    await agentWith().run('What is in this project?', (e) => told.push(e));
    expect(silent.bodies).toHaveLength(3);
    expect(told.filter((e) => e.type === 'nudge')).toHaveLength(1);
    expect(told.at(-2)).toMatchObject({ type: 'notice', message: expect.stringContaining('The model returned an empty reply') });
    expect(told.at(-1)).toMatchObject({ type: 'done', text: '' });
  });

  it('is not asked again without end by a model that runs a tool between its empty replies', async () => {
    const read = (n: number) => ({ calls: [{ name: 'read_file', input: { path: `notes${n}.txt` } }] });
    const vfs = new Vfs();
    for (let n = 0; n < 8; n++) vfs.writeFile(`/notes${n}.txt`, `note ${'abcdefgh'[n]}\n`);
    const fake = fakeProvider('openai', Array.from({ length: 16 }, (_, i) => (i % 2 ? { text: '' } : read(i / 2))));
    const events: AgentEvent[] = [];
    await agentWith({ vfs }).run('What is in this project?', (e) => events.push(e));
    expect(events.filter((e) => e.type === 'nudge')).toHaveLength(2);
    expect(fake.bodies).toHaveLength(6);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: '' });
  });

  const streamed = (events: unknown[]) => new Response(`${events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('')}data: [DONE]\n\n`, { status: 200, headers: { 'content-type': 'text/event-stream' } });

  it('is not sent back to Anthropic, which refuses a text block with no words in it', async () => {
    const reply = (text: string) => [
      { type: 'message_start', message: { usage: { input_tokens: 10 } } },
      { type: 'content_block_start', index: 0, content_block: { type: 'text', text } },
      { type: 'content_block_stop', index: 0 },
      { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 1 } },
      { type: 'message_stop' },
    ].map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join('');
    const sent: Array<Record<string, unknown>> = [];
    vi.stubGlobal('fetch', async (_url: string, init: RequestInit) => {
      sent.push(JSON.parse(String(init.body)) as Record<string, unknown>);
      return new Response(reply(sent.length === 1 ? '' : 'Here it is.'), { status: 200, headers: { 'content-type': 'text/event-stream' } });
    });
    const events: AgentEvent[] = [];
    await agentWith({ provider: () => ANTHROPIC }).run('What is in this project?', (e) => events.push(e));
    expect(sent).toHaveLength(2);
    const blocks = (sent[1].messages as Array<{ role: string; content: Array<{ text?: string }> }>).flatMap((m) => m.content);
    expect(blocks.map((b) => b.text)).not.toContain('');
    expect(messagesOf(sent[1])).toContain('Your last reply was empty');
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Here it is.' });
  });

  it('stopped by a filter on a call, still has the check it spoke of made and its answer said', async () => {
    const ran: unknown[] = [];
    let answer: string | undefined;
    const callService = () => ({
      tools: [{
        spec: { name: 'check_appointment', description: 'Check a time', parameters: { type: 'object', properties: {} } },
        run: async (input: Record<string, unknown>) => {
          ran.push(input);
          answer = 'Half past two is available.';
          return '{"status":"available"}';
        },
      }],
      takeReply: () => {
        const said = answer;
        answer = undefined;
        return said;
      },
      missedCheck: (text: string) => (/check the schedule/.test(text) ? { id: 'call_check_1', name: 'check_appointment', input: { time: '14:30' } } : undefined),
    });
    vi.stubGlobal('fetch', async () => streamed([{ choices: [{ index: 0, delta: { content: 'I will check the schedule.' } }] }, { choices: [{ index: 0, delta: {}, finish_reason: 'content_filter' }] }]));
    const events: AgentEvent[] = [];
    await agentWith({ conversation: true, callService }).run('Half past two tomorrow, please', (e) => events.push(e));
    expect(ran).toEqual([{ time: '14:30' }]);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Half past two is available.' });
  });

  it("shows a refusal's words as the reply, streamed or sent whole", async () => {
    const refusal = 'I cannot help with that.';
    const whole = { choices: [{ index: 0, message: { role: 'assistant', content: null, refusal }, finish_reason: 'stop' }] };
    for (const answer of [
      () => streamed([{ choices: [{ index: 0, delta: { refusal: 'I cannot help ' } }] }, { choices: [{ index: 0, delta: { refusal: 'with that.' } }] }, { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }]),
      () => new Response(JSON.stringify(whole), { status: 200, headers: { 'content-type': 'application/json' } }),
    ]) {
      const ask = vi.fn(async () => answer());
      vi.stubGlobal('fetch', ask);
      const events: AgentEvent[] = [];
      await agentWith().run('do something I should not', (e) => events.push(e));
      expect(ask).toHaveBeenCalledTimes(1);
      expect(events.filter((e) => e.type === 'text').map((e) => (e as { delta: string }).delta).join('')).toBe(refusal);
      expect(events.at(-1)).toMatchObject({ type: 'done', text: refusal });
    }
  });

  it('says so when the model or its provider declined, and does not ask it again', async () => {
    const declined = 'data: {"type":"message_start","message":{"usage":{"input_tokens":10}}}\n\ndata: {"type":"message_delta","delta":{"stop_reason":"refusal"},"usage":{"output_tokens":1}}\n\ndata: {"type":"message_stop"}\n\n';
    for (const [provider, answer] of [
      [ANTHROPIC, () => new Response(declined, { status: 200, headers: { 'content-type': 'text/event-stream' } })],
      [OPENAI, () => streamed([{ choices: [{ index: 0, delta: {}, finish_reason: 'content_filter' }] }])],
    ] as const) {
      const ask = vi.fn(async () => answer());
      vi.stubGlobal('fetch', ask);
      const events: AgentEvent[] = [];
      await agentWith({ provider: () => provider }).run('do something I should not', (e) => events.push(e));
      expect(ask, provider.name).toHaveBeenCalledTimes(1);
      expect(events.at(-2), provider.name).toMatchObject({ type: 'notice', message: expect.stringContaining('declined') });
      expect(events.at(-1), provider.name).toMatchObject({ type: 'done' });
    }
  });
});

describe('a written reply cut off at the output limit', () => {
  const plan = { calls: [{ name: 'update_plan', input: { goal: 'a report', items: [{ text: 'Write it', status: 'active' }, { text: 'Check it', status: 'pending' }] } }] };
  const all = { calls: [{ name: 'update_plan', input: { items: [{ text: 'Write it', status: 'done' }, { text: 'Check it', status: 'done' }] } }] };

  it('is asked to carry on in smaller parts while its plan is open, once in a row', async () => {
    const fake = fakeProvider('openai', [plan, { text: 'Here is the first long part', cut: true }, all, { text: 'Done.' }]);
    const events: AgentEvent[] = [];
    await agentWith().run('Write the report', (e) => events.push(e));
    expect(messagesOf(fake.bodies[2])).toContain('Your last reply was cut off at the output limit');
    expect(messagesOf(fake.bodies[2])).toContain('smaller parts');
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Done.' });
    expect(events.some((e) => e.type === 'notice')).toBe(false);

    const again = fakeProvider('openai', [plan, { text: 'Here is the first long part', cut: true }, { text: 'And the next long part', cut: true }, { text: 'never asked' }]);
    const told: AgentEvent[] = [];
    await agentWith().run('Write the report', (e) => told.push(e));
    expect(again.bodies).toHaveLength(3);
    expect(told.at(-2)).toMatchObject({ type: 'notice', message: 'The reply was cut off at the output limit.' });
  });

  it('ends the run, with the note, where nothing is left to do', async () => {
    const fake = fakeProvider('openai', [{ text: 'A long answer that was cut', cut: true }, { text: 'never asked' }]);
    const events: AgentEvent[] = [];
    await agentWith().run('Explain recursion at length', (e) => events.push(e));
    expect(fake.bodies).toHaveLength(1);
    expect(events.at(-2)).toMatchObject({ type: 'notice', message: 'The reply was cut off at the output limit.' });
  });
});

describe('a connection lost in the middle of a run', () => {
  afterEach(() => vi.useRealTimers());
  const step = { calls: [{ name: 'list_files', input: { path: '/' } }] };
  /** Answers with the script's steps, the connection lost at the requests numbered in `lost` (from 1). */
  const flaky = (lost: number[], script: Parameters<typeof fakeProvider>[1]) => {
    fakeProvider('openai', script);
    const answer = globalThis.fetch;
    const asked = { count: 0 };
    vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
      if (lost.includes(++asked.count)) throw new TypeError('fetch failed');
      return answer(url, init);
    });
    return asked;
  };
  const status = (events: AgentEvent[]) => events.filter((e) => e.type === 'status').map((e) => (e as { message: string }).message);

  it('is waited for, longer each time, each wait said, and the run goes on', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const asked = flaky([2, 3, 4], [step, { text: 'Two files.' }]);
    const events: AgentEvent[] = [];
    let ended = false;
    const run = agentWith().run('What is here?', (e) => events.push(e)).then(() => { ended = true; });
    // (a wait of 1, 5 and 15 s, a fifth more at most)
    for (let i = 0; i < 60 && !ended; i++) await vi.advanceTimersByTimeAsync(500);
    await run;
    expect(asked.count).toBe(5);
    expect(status(events).filter((m) => m.startsWith('The connection was lost; trying again in '))).toHaveLength(3);
    expect(status(events).at(-1)).toMatch(/\(3 of 3\)$/);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'Two files.' });

    // one that does not come back ends the run, after those
    const gone = flaky([2, 3, 4, 5, 6], [step, { text: 'never asked' }]);
    const told: AgentEvent[] = [];
    ended = false;
    const stopped = agentWith().run('What is here?', (e) => told.push(e)).then(() => { ended = true; });
    for (let i = 0; i < 60 && !ended; i++) await vi.advanceTimersByTimeAsync(500);
    await stopped;
    expect(gone.count).toBe(5);
    expect(told.at(-1)).toMatchObject({ type: 'error', retry: true });
  });

  it('is not waited for once the person presses Stop', async () => {
    const asked = flaky([2, 3], [step, { text: 'never asked' }]);
    const stop = new AbortController();
    const events: AgentEvent[] = [];
    const began = Date.now();
    const run = agentWith().run('What is here?', (e) => {
      events.push(e);
      if (e.type === 'status' && e.message.startsWith('The connection was lost')) stop.abort();
    }, stop.signal);
    await run.catch(() => {});
    expect(Date.now() - began).toBeLessThan(700);
    expect(asked.count).toBe(2);
  });

  it('is said for a helper too, from its first request on, and Stop ends its wait', async () => {
    const asked = flaky([2, 3, 4, 5], [{ calls: [{ name: 'delegate', input: { tasks: [{ title: 'One', instructions: 'Do it.' }] } }] }, { text: 'never asked' }]);
    const stop = new AbortController();
    const began = Date.now();
    const said: string[] = [];
    await agentWith().run('hello', (e) => {
      if (e.type !== 'agent_task' || !e.activity?.startsWith('The connection was lost')) return;
      said.push(e.activity);
      stop.abort();
    }, stop.signal);
    expect(said).toHaveLength(1);
    expect(asked.count).toBe(2);
    expect(Date.now() - began).toBeLessThan(700);
  });

  it("is said at once at a run's first request (a server that is not running), and in a conversation", async () => {
    for (const options of [{}, { conversation: true }]) {
      const asked = flaky(options.conversation ? [2, 3] : [1, 2], [step, { text: 'never asked' }]);
      const events: AgentEvent[] = [];
      await agentWith(options).run('What is here?', (e) => events.push(e));
      expect(asked.count).toBe(options.conversation ? 3 : 2);
      expect(status(events)).toContain('The request failed; retrying once');
      expect(events.at(-1)).toMatchObject({ type: 'error', retry: true });
    }
  });
});

describe('find_tools before a guide is read', () => {
  const find = async (query: string, prompt = 'hello') => {
    const fake = fakeProvider('openai', [{ calls: [{ name: 'find_tools', input: { query } }] }, { text: 'ok' }]);
    await agentWith({ provider: () => LOCAL_MODEL, discoverTools: () => true, preview: quietPreview() }).run(prompt, () => {});
    return { said: String((fake.bodies[1].messages as Array<{ content: unknown }>).at(-1)!.content), listed: toolNames(fake.bodies[0]) };
  };

  it('finds the app, page and screenshot tools, and names the guide to read first', async () => {
    expect((await find('screenshot')).said).toMatch(/^preview_screenshot: /m);
    const page = await find('page_check');
    expect(page.said).toMatch(/^page_check: /m);
    expect(page.said).toContain('read the web guide first (guide, topic "web")');
    const app = await find('check app for errors');
    expect(app.said).toMatch(/^softn_check: /m);
    expect(app.said).toContain('read the app guide first (guide, topic "app")');
    // the list each request carries is as short as it was
    expect(page.listed.sort()).toEqual(['append_file', 'delete_file', 'edit_file', 'find_tools', 'grep', 'guide', 'list_files', 'read_file', 'rename_file', 'update_plan', 'use_tool', 'write_file']);
    // a guide it has is not asked for again
    expect((await find('page_check', 'Make a web page about cats')).said).not.toContain('read the web guide first');
  });

  it('and use_tool runs one', async () => {
    const fake = fakeProvider('openai', [{ calls: [{ name: 'use_tool', input: { name: 'softn_docs', arguments: {} } }] }, { text: 'ok' }]);
    await agentWith({ provider: () => LOCAL_MODEL, discoverTools: () => true }).run('hello', () => {});
    expect(messagesOf(fake.bodies[1])).not.toContain('is not one of your tools');
  });
});

describe('three steps that fail', () => {
  const read = (path: string) => ({ calls: [{ name: 'read_file', input: { path } }] });

  it('are one failure for one file, and not for three files whose names differ by a number', async () => {
    const fake = fakeProvider('openai', [read('chapters/chapter-1.md'), read('/chapters/chapter-2.md'), read('chapters/chapter-3.md'), { text: 'The chapters are not in the project.' }]);
    const events: AgentEvent[] = [];
    await agentWith().run('Read the chapters', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'The chapters are not in the project.' });
    expect(fake.bodies).toHaveLength(4);

    const same = fakeProvider('openai', [read('chapters/chapter-1.md'), read('/chapters/chapter-1.md'), read('chapters/chapter-1.md'), { text: 'never asked' }]);
    const stopped: AgentEvent[] = [];
    await agentWith().run('Read the chapters', (e) => stopped.push(e));
    expect(same.bodies).toHaveLength(3);
    expect(stopped.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('The same step failed three times in a row') });
  });

  it('are three files however the model writes their paths, and ten in a row stop the run', async () => {
    for (const folder of ['./chapters/', 'chapters//', 'chapters\\', '/chapters/../chapters/']) {
      fakeProvider('openai', [read(`${folder}chapter-1.md`), read(`${folder}chapter-2.md`), read(`${folder}chapter-3.md`), { text: 'They are not there.' }]);
      const events: AgentEvent[] = [];
      await agentWith().run('Read the chapters', (e) => events.push(e));
      expect(events.at(-1), folder).toMatchObject({ type: 'done', text: 'They are not there.' });
    }
    // a model that only counts on is stopped long before its step limit
    const fake = fakeProvider('openai', Array.from({ length: 40 }, (_, i) => read(`chapters/chapter-${i + 1}.md`)));
    const events: AgentEvent[] = [];
    await agentWith().run('Read the chapters', (e) => events.push(e));
    expect(fake.bodies).toHaveLength(10);
    expect(events.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('Ten steps in a row failed the same way') });
  });

  it('for a name as long as a file, go back to the model: it does not end the run', async () => {
    fakeProvider('openai', [read(`a1${'Zz09'.repeat(10_000)}`), { text: 'That was no path.' }]);
    const events: AgentEvent[] = [];
    await agentWith().run('hello', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'That was no path.' });
  });
});
