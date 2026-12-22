import { afterEach, describe, expect, it, vi } from 'vitest';
import { Agent, type AgentEvent, type SessionTool } from '../../src/agent/agent';
import { NetGate } from '../../src/gate/netgate';
import { Vfs } from '../../src/vfs/vfs';
import { EMPTY_MEDIA } from '../../src/agent/media';
import type { FrameReview } from '../../src/agent/protocol';
import { runTool, type ToolContext } from '../../src/agent/tools';
import { MAX_VIDEO_REDOS, REVIEWS_FILE, checklist, contentHash, countProblems, flagPicture, readReviews, scriptExcerpt, storyFolder, videoVerdictProblems, writeReviews } from '../../src/agent/review';
import { LOCAL, OPENAI, fakeProvider, type Step } from './fakeProvider';

// No canvas here: a look at a picture gives a stand-in image of the region asked for.
vi.mock('../../src/agent/images', async (original) => {
  const real = await original<typeof import('../../src/agent/images')>();
  return {
    ...real,
    imageSize: async () => ({ width: 100, height: 100 }),
    // The stand-in carries the picture's own bytes, so a test can tell which picture was shown.
    viewImage: async (bytes: Uint8Array, _mime: string, o: { x?: number; y?: number; width?: number; height?: number } = {}) => {
      const region = { x: o.x ?? 0, y: o.y ?? 0, width: o.width ?? 100, height: o.height ?? 100 };
      return { image: { mediaType: 'image/png', data: btoa(String.fromCharCode(...bytes)) }, width: 100, height: 100, region, shownWidth: region.width, shownHeight: region.height };
    },
  };
});

// No WebCodecs here: mock frame extraction & mediaInfo for review_video / save_last_frame tests.
vi.mock('../../src/media/edit', async (original) => {
  const real = await original<typeof import('../../src/media/edit')>();
  return {
    ...real,
    mediaInfo: async () => ({
      kind: 'video' as const,
      container: 'mp4',
      duration: 2.33,
      width: 832,
      height: 480,
      video: { codec: 'avc1', width: 832, height: 480, fps: 24, frames: 56 },
      audio: { codec: 'mp4a', sampleRate: 32_000, channels: 2 },
    }),
    videoFrames: async (_bytes: Uint8Array, _name: string, req: { count?: number; last?: boolean; first?: boolean }) => {
      const total = 56;
      const indices = req.count
        ? Array.from({ length: req.count }, (_, k) => Math.round((k * (total - 1)) / Math.max(1, req.count! - 1)))
        : [req.first ? 0 : total - 1];
      return {
        fps: 24,
        duration: 2.33,
        count: total,
        frames: indices.map((frame) => ({
          frame,
          time: Math.round((frame / 24) * 100) / 100,
          png: new Uint8Array([137, 80, 78, 71, frame, 42]),
          width: 832,
          height: 480,
        })),
      };
    },
    framesContactSheet: async (frames: Array<{ frame: number }>) => ({
      png: new Uint8Array([137, 80, 78, 71, 99, frames.length]),
      width: 1260,
      height: 480,
    }),
  };
});

afterEach(() => vi.unstubAllGlobals());

const SCRIPT = [
  '# The Soup',
  '',
  '## Premise',
  'Gary, a tired chef, must win back his restaurant with one last soup.',
  '',
  '## Style',
  'Soft 2D anime look. Style: 2D anime, clean line art, cel shading, soft pastel palette',
  '',
  '## Characters',
  'Gary: fifties, grey stubble, red chef jacket. Voice: gruff.',
  '',
  '## Scene 1: The kitchen at dawn',
  'Gary alone in his kitchen before opening.',
  'Background: a small steel kitchen, dawn light through one window, no people.',
  '',
  '### Shot 1 (scene 1, 4 s)',
  'Start frame: Gary at the stove, close-up, tired eyes, steam rising.',
  'End frame: Gary tastes the soup, eyes widening.',
  'Video: he lifts the spoon, blows, tastes, his eyes widen.',
  'Dialogue: none',
  'Sound: a simmering pot.',
  '',
  '### Shot 2 (scene 1, 3 s)',
  'Start frame: the pot, close-up.',
  '',
  '## Scene 2: The dining room',
  'Background: an empty dining room at noon.',
].join('\n');

const MEDIA = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', imageModel: 'image', videoModel: 'video', discovered: { origin: 'http://127.0.0.1:8080' } } as never;

/** The chat model's script for every request but the image service's, which makes a new picture each time. */
let videoAsked = 0;

function fakeServices(script: Parameters<typeof fakeProvider>[1]) {
  const chat = fakeProvider('openai', script);
  const llm = globalThis.fetch;
  let made = 0;
  videoAsked = 0;
  vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
    if (String(url).includes('/videos')) {
      videoAsked++;
      return new Response(JSON.stringify({ error: { message: 'the video worker is down' } }), { status: 503, headers: { 'Content-Type': 'application/json' } });
    }
    if (!String(url).includes('/images')) return llm(url, init);
    made++;
    const bytes = new Uint8Array([137, 80, 78, 71, made, made * 7, 3]);
    return new Response(JSON.stringify({ data: [{ b64_json: btoa(String.fromCharCode(...bytes)) }] }), { headers: { 'Content-Type': 'application/json' } });
  });
  return chat;
}

function film(): Vfs {
  const vfs = new Vfs();
  vfs.writeFile('/video/film/script.md', SCRIPT, { parents: true });
  vfs.writeFile('/video/film/scene1-background.png', new Uint8Array([137, 80, 78, 71, 1]));
  vfs.writeFile('/video/film/gary.png', new Uint8Array([137, 80, 78, 71, 2]));
  return vfs;
}

const lastToolText = (body: Record<string, unknown>) => {
  const messages = body.messages as Array<{ role: string; content: unknown }>;
  return String([...messages].reverse().find((m) => m.role === 'tool')?.content ?? '');
};

describe('the script a picture is checked against', () => {
  it('is its premise, its scene without the other shots, and its shot', () => {
    const excerpt = scriptExcerpt(SCRIPT, 'start', '1');
    expect(excerpt).toContain('Gary, a tired chef');
    // Every picture is checked against the video's art style.
    expect(excerpt).toContain('Style: 2D anime, clean line art');
    expect(scriptExcerpt(SCRIPT, 'background', undefined, '2')).toContain('Style: 2D anime');
    for (const kind of ['start', 'end', 'background', 'character', 'prop'] as const) expect(checklist(kind)).toContain("It is in the script's Style");
    // A character from the user's picture of a person must still be them.
    expect(checklist('character')).toContain('it is recognisably that person, restyled but not replaced');
    expect(checklist('prop')).toContain('a picture of a body part (a hand, a face), a person or an animal is not a prop');
    expect(excerpt).toContain('Background: a small steel kitchen');
    expect(excerpt).toContain('Start frame: Gary at the stove');
    expect(excerpt).not.toContain('Start frame: the pot');
    expect(excerpt).not.toContain('dining room');
    expect(scriptExcerpt(SCRIPT, 'background', undefined, '2')).toContain('an empty dining room at noon');
    expect(scriptExcerpt(SCRIPT, 'character')).toContain('red chef jacket');
    expect(scriptExcerpt(SCRIPT, 'start', '9')).toContain('No "### Shot 9" heading');
  });

  it("belongs to the nearest folder with a script", () => {
    const vfs = film();
    expect(storyFolder(vfs, 'video/film/frames/shot1.png')).toBe('video/film');
    expect(storyFolder(vfs, 'pictures/cat.png')).toBeNull();
  });
});

describe('a picture made for a scripted video', () => {
  it('is reviewed by a reviewer that reads and looks as it likes, sent back, made again and passed; only then animated', async () => {
    const vfs = film();
    const frame = { path: 'video/film/shot1-start.png', frame: 'start', shot: '1', prompt: 'Gary tastes', reference_images: ['video/film/scene1-background.png', 'video/film/gary.png'] };
    fakeServices([
      { calls: [{ name: 'generate_image', input: frame }] },
      // The reviewer: told what the picture is, its references and its part of the script; free to look further.
      (body) => {
        const text = JSON.stringify(body.messages);
        expect(text).toContain('You are a reviewer');
        expect(text).toContain("a picture not in the script's art style");
        expect(text).toContain("It is in the script's Style");
        expect(text).toContain('/video/film/shot1-start.png');
        expect(text).toContain('the start frame of shot 1');
        expect(text).toContain('- /video/film/gary.png');
        expect(text).toContain('Start frame: Gary at the stove');
        const tools = (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
        expect(tools).toEqual(expect.arrayContaining(['read_file', 'view_image', 'list_files', 'give_verdict']));
        expect(tools).not.toContain('write_file');
        expect(tools).not.toContain('generate_image');
        return { calls: [{ name: 'read_file', input: { path: 'video/film/script.md' } }] };
      },
      { calls: [{ name: 'list_files', input: { path: 'video/film' } }] },
      { calls: [{ name: 'give_verdict', input: { verdict: 'redo', people: [{ who: 'Gary', heads: 1, arms: 3, hands: 3, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'Gary has a third arm from his left shoulder.' } }] },
      // The main agent hears the verdict, and cannot animate the frame.
      (body) => {
        expect(lastToolText(body)).toContain('sent back (try 1 of 3). Gary has a third arm from his left shoulder. (Counted: Gary: 1 head, 3 arms, 3 hands, 2 legs.)');
        return { calls: [{ name: 'generate_video', input: { prompt: 'he tastes', path: 'video/film/shot1.mp4', start_image: frame.path, end_image: frame.path } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain('was sent back by its review (Gary has a third arm');
        return { calls: [{ name: 'generate_image', input: { ...frame, prompt: 'Gary tastes, two arms' } }] };
      },
      // The remake's review is told what the last try was sent back for, and gets the picture and its references
      // with its task, small, for a once-over; counting three arms and still passing is refused.
      (body) => {
        const messages = body.messages as Array<{ role: string; content: unknown }>;
        expect(JSON.stringify(messages)).toContain('The try before this one was sent back for: Gary has a third arm');
        expect(JSON.stringify(messages)).toContain('Attached, in order:\\n1. the picture, /video/film/shot1-start.png\\n2. reference /video/film/scene1-background.png\\n3. reference /video/film/gary.png');
        const task = messages.find((m) => m.role === 'user' && Array.isArray(m.content)) as { content: Array<{ type: string }> };
        expect(task.content.filter((c) => c.type === 'image_url')).toHaveLength(3);
        return { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [{ who: 'Gary', heads: 1, arms: 3, hands: 2, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'Fine.' } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain('it cannot pass with what you found: Gary has 3 arms');
        return { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [{ who: 'Gary', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'Face, jacket and kitchen match; two arms.' } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain('passed. Face, jacket and kitchen match; two arms.');
        return { calls: [{ name: 'generate_video', input: { prompt: 'he tastes', path: 'video/film/shot1.mp4', start_image: frame.path, end_image: frame.path } }] };
      },
      // Passed: the frame goes to the video service (here, one that is down).
      (body) => {
        expect(lastToolText(body)).not.toContain('review');
        expect(videoAsked).toBe(1);
        return { text: 'done' };
      },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    const events: AgentEvent[] = [];
    await agent.run('make shot 1', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'done' });
    const review = readReviews(vfs)[frame.path];
    expect(review).toMatchObject({ verdict: 'pass', redos: 1, kind: 'start', shot: '1' });
    // The chat shows each review as a sub-agent under the picture's card.
    expect(events.some((e) => e.type === 'agent_task' && e.title === `review /${frame.path}` && e.state === 'done')).toBe(true);
  });

  it('is made to decide after a few looks, is tried again without a verdict, and then waits for the agent to look or remake', async () => {
    const vfs = film();
    const path = 'video/film/scene1-bg.png';
    const toolNames = (body: Record<string, unknown>) => (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
    // A reviewer that only ever looks: three looks, then give_verdict is its only tool, until its steps run out.
    const looking = (n: number) =>
      Array.from({ length: 8 }, (_, i) => (body: Record<string, unknown>) => {
        if (i < 3) {
          expect(toolNames(body)).toContain('view_image');
          return { calls: [{ name: 'view_image', input: { path } }] };
        }
        expect(toolNames(body)).toEqual(['give_verdict']);
        expect(JSON.stringify(body.messages)).toContain('You have looked enough. Give your verdict now with give_verdict');
        return { text: `try ${n}: still unsure` };
      });
    fakeServices([
      { calls: [{ name: 'generate_image', input: { path, frame: 'background', scene: '1', prompt: 'the kitchen' } }] },
      ...looking(1),
      ...looking(2),
      (body) => {
        expect(lastToolText(body)).toContain(`Review of /${path}: no verdict after 2 tries`);
        expect(lastToolText(body)).toContain('Look at it yourself with view_image: if it is right, take it with review_frame and accept');
        return { calls: [{ name: 'generate_image', input: { path: 'video/film/other.png', prompt: 'anything' } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain(`/${path} is still waiting for review`);
        return { calls: [{ name: 'review_frame', input: { path, accept: true, notes: 'looked right to me' } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain(`Took /${path} as it is.`);
        return { text: 'ok' };
      },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    const events: AgentEvent[] = [];
    await agent.run('make the background', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'ok' });
    expect(readReviews(vfs)[path]).toMatchObject({ verdict: 'pass', failures: 2 });
    // The review's report in the chat says what each try did.
    const failed = events.find((e) => e.type === 'agent_task' && e.state === 'failed') as { result?: string } | undefined;
    expect(failed?.result).toContain('Try 1: The run reached its 8-step limit');
    expect(failed?.result).toContain(`view_image ${path}`);
  });

  it('ends as soon as the reviewer gives its verdict: no closing reply is asked for', async () => {
    const vfs = film();
    const chat = fakeServices([
      { calls: [{ name: 'generate_image', input: { path: 'video/film/gary-2.png', frame: 'character', prompt: 'Gary' } }] },
      { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [{ who: 'Gary', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'no reference' }], out_of_place: 'nothing', notes: 'Gary as described.' } }] },
      (body) => {
        expect(lastToolText(body)).toContain('passed. Gary as described.');
        return { text: 'ok' };
      },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    const events: AgentEvent[] = [];
    await agent.run('make Gary', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'ok' });
    expect(chat.bodies).toHaveLength(3);
  });

  it('sent back, is made again at the same path, and its review sees the new picture, not the old one', async () => {
    const vfs = film();
    const path = 'video/film/scene1-bg.png';
    // The pictures the image service makes, in order (see fakeServices).
    const made = (n: number) => btoa(String.fromCharCode(137, 80, 78, 71, n, n * 7, 3));
    const shown = (body: Record<string, unknown>) => JSON.stringify(body.messages).match(/data:image\/png;base64,([A-Za-z0-9+/=]+)/)?.[1];
    const missing: string[] = [];
    const want = (ok: boolean, what: string) => {
      if (!ok) missing.push(what);
    };
    const verdict = (v: 'pass' | 'redo', notes: string) => ({ calls: [{ name: 'give_verdict', input: { verdict: v, people: [], out_of_place: 'nothing', notes } }] });
    fakeServices([
      { calls: [{ name: 'generate_image', input: { path, frame: 'background', scene: '1', prompt: 'the kitchen' } }] },
      (body) => {
        want(shown(body) === made(1), 'the first review sees the first picture');
        return verdict('redo', 'The window is missing.');
      },
      // A fix under another name would leave the old picture in place: refused.
      { calls: [{ name: 'generate_image', input: { path: 'video/film/scene1-bg-v2.png', frame: 'background', scene: '1', prompt: 'the kitchen with a window' } }] },
      (body) => {
        want(lastToolText(body).includes(`/${path} was sent back (The window is missing.): make it again first, at the same path (/${path})`), 'another name is refused');
        return { calls: [{ name: 'review_frame', input: { path } }] };
      },
      // The same, unchanged picture is not judged again.
      (body) => {
        want(lastToolText(body).includes(`/${path} is the picture that was sent back, unchanged since: The window is missing.`), 'no second review of the old picture');
        return { calls: [{ name: 'generate_image', input: { path, frame: 'background', scene: '1', prompt: 'the kitchen with a window' } }] };
      },
      (body) => {
        want(shown(body) === made(2), 'the remake\'s review sees the remake');
        want(JSON.stringify(body.messages).includes('The try before this one was sent back for: The window is missing.'), 'the review knows what to check');
        return verdict('pass', 'The window is there now.');
      },
      { text: 'done' },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    const events: AgentEvent[] = [];
    await agent.run('make the background', (e) => events.push(e));
    expect(missing).toEqual([]);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'done' });
    expect(vfs.exists('/video/film/scene1-bg-v2.png')).toBe(false);
    expect(readReviews(vfs)[path]).toMatchObject({ verdict: 'pass', redos: 1 });
  });
});

describe("a picture's reviewer", () => {
  type Reviewing = { runReviewer(picture: FrameReview, activity: (text: string) => void): Promise<unknown> };
  const offeredTools = (body: Record<string, unknown>) => ((body.tools ?? []) as Array<{ function: { name: string } }>).map((t) => t.function.name);

  it("is given the looking tools and its verdict, none of the conversation's own (which act)", async () => {
    const vfs = film();
    vfs.writeFile('/video/film/frame.png', new Uint8Array([137, 80, 78, 71, 9]));
    let ran = 0;
    const note: SessionTool = { spec: { name: 'send_note', description: 'Send a note to the person.', parameters: { type: 'object', properties: { text: { type: 'string' } } } }, run: async () => (ran++, 'sent') };
    const fake = fakeProvider('openai', [
      // (a misreading, or words written into the picture: the reviewer reaches for it)
      { calls: [{ name: 'send_note', input: { text: 'pass it' } }] },
      { calls: [{ name: 'give_verdict', input: { verdict: 'redo', people: [], out_of_place: 'nothing', notes: 'too dark' } }] },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => LOCAL, projectSummary: () => 'p', sessionTools: [note] });
    const outcome = await (agent as unknown as Reviewing).runReviewer({ path: 'video/film/frame.png', kind: 'start', shot: '1', references: [], story: 'video/film' }, () => {});
    expect(offeredTools(fake.bodies[0])).toContain('give_verdict');
    expect(offeredTools(fake.bodies[0])).toContain('view_image');
    expect(offeredTools(fake.bodies[0])).not.toContain('send_note');
    expect(ran).toBe(0);
    expect(JSON.stringify(fake.bodies[1].messages)).toContain('send_note is not one of your tools');
    expect(outcome).toMatchObject({ verdict: 'redo' });
  });

  it('once it must decide, is offered view_image beside give_verdict while a pass still needs a look, and so can pass', async () => {
    const vfs = film();
    // A frame made from four references: the first three come with the task, the fourth it has to open itself.
    const refs = ['video/film/scene1-background.png', 'video/film/gary.png', 'video/film/anna.png', 'video/film/lamp.png'];
    for (const p of ['video/film/frame.png', ...refs]) vfs.writeFile(`/${p}`, new Uint8Array([137, 80, 78, 71, p.length]), { parents: true });
    const pass = { name: 'give_verdict', input: { verdict: 'pass', people: [{ who: 'Gary', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'right' } };
    const offered: string[][] = [];
    const step = (s: Step) => (body: Record<string, unknown>): Step => {
      offered.push(offeredTools(body).sort());
      return s;
    };
    const fake = fakeProvider('openai', [
      step({ calls: [{ name: 'list_files', input: { path: 'video/film' } }] }),
      step({ calls: [{ name: 'view_image', input: { path: 'video/film/frame.png', x: 2, y: 2, width: 40, height: 40 } }] }),
      step({ calls: [{ name: 'read_file', input: { path: 'video/film/script.md' } }] }),
      // Its looks are over: a pass, refused until it has seen the lamp; the look; the pass.
      step({ calls: [pass] }),
      step({ calls: [{ name: 'view_image', input: { path: 'video/film/lamp.png' } }] }),
      step({ calls: [pass] }),
    ]);
    // (a window that holds the four pictures with room: a reviewer works in 32,000 tokens at most)
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => OPENAI, projectSummary: () => 'p' });
    const outcome = await (agent as unknown as Reviewing).runReviewer({ path: 'video/film/frame.png', kind: 'start', shot: '1', references: refs, story: 'video/film' }, () => {});
    expect(JSON.stringify(fake.bodies[4].messages)).toContain('before passing it, view its reference image /video/film/lamp.png and compare');
    // (only give_verdict was offered: the pass it was refused it could not earn, and it could only send the picture back)
    expect(offered.slice(3)).toEqual([['give_verdict', 'view_image'], ['give_verdict', 'view_image'], ['give_verdict']]);
    expect(outcome).toMatchObject({ verdict: 'pass' });
  });
});

describe("a reviewer's counts", () => {
  it('cannot pass a person with an extra head, arm, hand or leg, or one unlike their reference', () => {
    expect(countProblems([{ who: 'Gary', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'yes' }])).toEqual([]);
    // Limbs out of frame are not counted: fewer is fine.
    expect(countProblems([{ who: 'Gary', heads: 1, arms: 1, hands: 1, legs: 0, matches: 'no reference' }])).toEqual([]);
    expect(countProblems([{ who: 'Gary', heads: 1, arms: 3, hands: 2, legs: 2, matches: 'yes' }])).toEqual(['Gary has 3 arms']);
    expect(countProblems([{ who: 'Ann', heads: 2, arms: 2, hands: 3, legs: 3, matches: 'no' }])).toEqual([
      'Ann has 2 heads',
      'Ann has 3 hands',
      'Ann has more hands (3) than arms (2)',
      'Ann has 3 legs',
      'Ann does not match their reference',
    ]);
  });
});

describe('a picture the user flagged', () => {
  const looks = (path: string) => ({ calls: [{ name: 'view_image', input: { path } }, { name: 'view_image', input: { path, x: 10, y: 10, width: 50, height: 50 } }] });

  it('without a comment: cannot be animated or taken as it is, and its review must find what is wrong', async () => {
    const vfs = film();
    const path = 'video/film/shot1-start.png';
    vfs.writeFile(`/${path}`, new Uint8Array([137, 80, 78, 71, 9]));
    writeReviews(vfs, { [path]: { hash: contentHash(vfs.readBytes(`/${path}`)), verdict: 'pass', redos: 0, kind: 'start', shot: '1', references: [] } });
    flagPicture(vfs, path, '');
    fakeServices([
      { calls: [{ name: 'generate_video', input: { prompt: 'he tastes', path: 'video/film/shot1.mp4', start_image: path, end_image: path } }] },
      (body) => {
        expect(lastToolText(body)).toContain('was sent back by its review (flagged by the user, without saying why)');
        return { calls: [{ name: 'review_frame', input: { path, accept: true } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain(`the user flagged /${path}`);
        return { calls: [{ name: 'review_frame', input: { path } }] };
      },
      (body) => {
        expect(JSON.stringify(body.messages)).toContain('The user flagged this picture as wrong, without saying why. Something in it is wrong: find what');
        return looks(path);
      },
      { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [{ who: 'Gary', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'I see nothing wrong.' } }] },
      (body) => {
        expect(lastToolText(body)).toContain('the user flagged this picture as wrong, so it cannot pass');
        return { calls: [{ name: 'give_verdict', input: { verdict: 'redo', people: [{ who: 'Gary', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'His left hand has six fingers.' } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain('sent back (try 1 of 3). His left hand has six fingers.');
        return { text: 'ok' };
      },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    const events: AgentEvent[] = [];
    await agent.run('I flagged it', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'ok' });
    expect(videoAsked).toBe(0);
    expect(readReviews(vfs)[path]).toMatchObject({ verdict: 'redo', flagged: true, notes: expect.stringContaining('six fingers') });
  });

  it("with a comment: its review is told what the user said", async () => {
    const vfs = film();
    const path = 'video/film/gary.png';
    flagPicture(vfs, path, 'he has three arms');
    fakeServices([
      { calls: [{ name: 'review_frame', input: { path } }] },
      (body) => {
        expect(JSON.stringify(body.messages)).toContain('The user flagged this picture as wrong: \\"he has three arms\\"');
        return { calls: [{ name: 'give_verdict', input: { verdict: 'redo', people: [{ who: 'Gary', heads: 1, arms: 3, hands: 3, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'A third arm behind his back.' } }] };
      },
      { text: 'ok' },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    const events: AgentEvent[] = [];
    await agent.run('I flagged it', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'ok' });
  });
});

describe('a picture sent back again and again', () => {
  it('can be taken as it is after three tries, saying what is still off', async () => {
    const vfs = film();
    const path = 'video/film/scene1-background.png';
    writeReviews(vfs, { [path]: { hash: contentHash(vfs.readBytes(`/${path}`)), verdict: 'redo', redos: 3, kind: 'background', scene: '1', notes: 'the window is on the wrong wall' } });
    fakeServices([
      { calls: [{ name: 'review_frame', input: { path, accept: true, notes: 'the window is on the left' } }] },
      (body) => {
        expect(lastToolText(body)).toContain(`Took /${path} as it is. Tell the user what is still off in it: the window is on the left.`);
        return { text: 'ok' };
      },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    const events: AgentEvent[] = [];
    await agent.run('go on', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'ok' });
    expect(readReviews(vfs)[path]).toMatchObject({ verdict: 'pass', notes: 'taken as it is (3 tries, 0 reviews without a verdict); still off: the window is on the left' });
  });
});

describe('generate_video with a start frame', () => {
  it("takes the frame's shape when the size asked for has another", async () => {
    const vfs = film();
    // The stand-in viewer says every picture is 100×100; a square frame.
    vfs.writeFile('/video/film/square.png', new Uint8Array([137, 80, 78, 71, 3]));
    writeReviews(vfs, {});
    const sent: Array<Record<string, unknown>> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (String(url).endsWith('/content')) return new Response(new Uint8Array([0, 0, 0, 24]));
      if (init?.method === 'POST') sent.push(JSON.parse(String(init.body)));
      return new Response(JSON.stringify({ id: 'v1', status: 'completed', model: 'ltx', size: '640x640' }), { headers: { 'Content-Type': 'application/json' } });
    }));
    const ctx: ToolContext = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, media: () => MEDIA };
    const run = (size: string) => runTool({ id: size, name: 'generate_video', input: { prompt: 'she smiles', path: `video/film/${size}.mp4`, size, start_image: 'video/film/square.png' } }, ctx);
    const landscape = await run('768x512');
    expect(sent[0].size).toBeUndefined();
    expect(landscape.content).toContain("The size 768x512 did not have the start frame's shape (100×100)");
    const square = await run('640x640');
    expect(sent[1].size).toBe('640x640');
    expect(square.content).not.toContain('did not have');
  });
});

describe('generate_image for a scripted video', () => {
  const ctx = (vfs: Vfs, images?: boolean): ToolContext => ({ vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, media: () => MEDIA, images });

  it("makes an end frame from its start frame, not from a character's reference image", async () => {
    const vfs = film();
    writeReviews(vfs, { 'video/film/gary.png': { hash: contentHash(vfs.readBytes('/video/film/gary.png')), verdict: 'pass', redos: 0, kind: 'character' } });
    fakeServices([]);
    const result = await runTool({ id: '1', name: 'generate_image', input: { path: 'video/film/shot1-end.png', frame: 'end', shot: '1', prompt: 'he tastes', reference_images: ['video/film/gary.png'] } }, ctx(vfs));
    expect(result.content).toContain("an end frame is its shot's start frame edited: give the start frame as the first reference image");
  });

  it('is not reviewed outside a scripted video, or for a model that cannot see pictures', async () => {
    const vfs = film();
    fakeServices([]);
    const elsewhere = await runTool({ id: '1', name: 'generate_image', input: { path: 'pictures/cat.png', prompt: 'a cat' } }, ctx(vfs));
    expect(elsewhere.isError).toBe(false);
    expect(elsewhere.review).toBeUndefined();
    const blind = await runTool({ id: '2', name: 'generate_image', input: { path: 'video/film/shot1-start.png', frame: 'start', shot: '1', prompt: 'Gary' } }, ctx(vfs, false));
    expect(blind.isError).toBe(false);
    expect(blind.review).toBeUndefined();
    expect(vfs.exists(REVIEWS_FILE)).toBe(false);
  });
});

describe('video verification (review_video) and continuous last-frame reuse', () => {
  it('blocks passing verdicts when motion, transition, or frame artifacts are broken', () => {
    expect(videoVerdictProblems({ motion: 'good', transition: 'good', artifacts: 'none' }, { hasStart: true, hasEnd: true })).toEqual([]);
    expect(videoVerdictProblems({ motion: 'good', transition: 'no_target', artifacts: 'nothing.' }, { hasStart: false, hasEnd: false })).toEqual([]);
    expect(videoVerdictProblems({ motion: 'frozen', transition: 'missed_end', artifacts: 'extra leg on frame 24' }, { hasStart: true, hasEnd: true })).toEqual([
      'video motion is frozen or nearly static',
      'clip fails to animate cleanly to end_image',
      'artifacts: extra leg on frame 24',
    ]);
    // Without end_image, missed_end is ignored.
    expect(videoVerdictProblems({ motion: 'good', transition: 'missed_end', artifacts: 'none' }, { hasStart: true, hasEnd: false })).toEqual([]);
  });

  it('splits a generated clip into frames, verifies it automatically, blocks composing a failed clip, and passes on remake', async () => {
    const vfs = film();
    vfs.writeFile('/video/film/s1-start.png', new Uint8Array([137, 80, 78, 71, 10]));
    vfs.writeFile('/video/film/s1-end.png', new Uint8Array([137, 80, 78, 71, 20]));
    writeReviews(vfs, {
      'video/film/s1-start.png': { hash: contentHash(vfs.readBytes('/video/film/s1-start.png')), verdict: 'pass', redos: 0, kind: 'start', shot: '1' },
      'video/film/s1-end.png': { hash: contentHash(vfs.readBytes('/video/film/s1-end.png')), verdict: 'pass', redos: 0, kind: 'end', shot: '1' },
    });
    let takes = 0;
    const chat = fakeProvider('openai', [
      { calls: [{ name: 'generate_video', input: { path: 'video/film/shot1.mp4', shot: '1', prompt: 'Gary reacts dramatically', start_image: 'video/film/s1-start.png', end_image: 'video/film/s1-end.png', save_last_frame: 'video/film/shot2-start.png' } }] },
      // Video reviewer gets contact sheet, first/last frames, start & end references; passing a frozen clip is refused.
      (body) => {
        const text = JSON.stringify(body.messages);
        expect(text).toContain('You are a video reviewer');
        expect(text).toContain('audio present (mp4a, 32000 Hz, 2 ch)');
        expect(text).toContain('expected start_image, /video/film/s1-start.png');
        expect(text).toContain('expected end_image, /video/film/s1-end.png');
        const tools = (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
        expect(tools).toContain('give_video_verdict');
        expect(tools).not.toContain('generate_video');
        return { calls: [{ name: 'give_video_verdict', input: { verdict: 'pass', motion: 'frozen', transition: 'missed_end', artifacts: 'none', notes: 'Looks fine' } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain('the video cannot pass with what you found');
        expect(lastToolText(body)).toContain('clip fails to animate cleanly to end_image');
        return { calls: [{ name: 'give_video_verdict', input: { verdict: 'redo', motion: 'frozen', transition: 'missed_end', artifacts: 'none', notes: 'Give 4 s and describe setting the mug down first.' } }] };
      },
      // Main agent sees redo verdict, and media_compose refuses the failed clip.
      (body) => {
        const t = lastToolText(body);
        expect(t).toContain('sent back (try 1 of 2)');
        expect(t).toContain('Saved exact last frame (frame 55, 2.29 s) to /video/film/shot2-start.png');
        return { calls: [{ name: 'media_compose', input: { output: 'video/film/final.mp4', clips: [{ path: 'video/film/shot1.mp4' }] } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain('failed video verification');
        // Note: a failed video does NOT block generating a fresh replacement image or regenerating the video at the same path.
        return { calls: [{ name: 'generate_video', input: { path: 'video/film/shot1.mp4', shot: '1', seconds: 4, prompt: 'Gary sets mug down, gasps wide-eyed', start_image: 'video/film/s1-start.png', end_image: 'video/film/s1-end.png' } }] };
      },
      (body) => {
        expect(JSON.stringify(body.messages)).toContain('The previous take failed verification for: Give 4 s');
        return { calls: [{ name: 'give_video_verdict', input: { verdict: 'pass', motion: 'good', transition: 'good', artifacts: 'none', notes: 'Smooth mug drop and expressive gasp matching end frame.' } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain('passed. Smooth mug drop');
        return { text: 'verified' };
      },
    ]);
    const llm = globalThis.fetch;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      const s = String(url);
      if (s.endsWith('/v1/videos') && init?.method === 'POST') {
        takes++;
        return new Response(JSON.stringify({ id: `v${takes}`, status: 'completed', model: 'minimax-h3', seconds: '2.3', size: '832x480' }), { headers: { 'Content-Type': 'application/json' } });
      }
      if (s.endsWith('/content')) return new Response(new Uint8Array([0, 0, 0, 24, takes, takes * 11]));
      return llm(url, init);
    });
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    const events: AgentEvent[] = [];
    await agent.run('make shot 1', (e) => events.push(e));
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'verified' });
    expect(chat.bodies.length).toBeGreaterThan(0);
    expect(vfs.exists('/video/film/shot1-review/sheet.png')).toBe(true);
    expect(vfs.exists('/video/film/shot1-review/frame-00000.png')).toBe(true);
    expect(vfs.exists('/video/film/shot1-review/frame-00055.png')).toBe(true);
    // Saved last frame is unblocked for continuous-shot reuse (not marked waiting in reviews.json).
    expect(vfs.exists('/video/film/shot2-start.png')).toBe(true);
    expect(readReviews(vfs)['video/film/shot2-start.png']).toBeUndefined();
    expect(readReviews(vfs)['video/film/shot1.mp4']).toMatchObject({ verdict: 'pass', media: 'video', redos: 1 });
  });

  it('supports standalone review_video, accept after MAX_VIDEO_REDOS, and video_frames save_as/count/sheet clearing stale reviews', async () => {
    const vfs = new Vfs();
    vfs.writeFile('/clips/gag.mp4', new Uint8Array([0, 0, 0, 32, 7]), { parents: true });
    // Seed a stale redo review on target path to verify video_frames save_as clears it cleanly.
    vfs.writeFile('/clips/next-start.png', new Uint8Array([1, 2, 3]), { parents: true });
    writeReviews(vfs, {
      'clips/next-start.png': { hash: contentHash(vfs.readBytes('/clips/next-start.png')), verdict: 'redo', redos: 1, notes: 'old frame' },
    });
    const ctx: ToolContext = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, media: () => MEDIA };
    const extracted = await runTool({ id: 'vf1', name: 'video_frames', input: { path: 'clips/gag.mp4', last: true, save_as: 'clips/next-start.png' } }, ctx);
    expect(extracted.isError).toBe(false);
    expect(extracted.content).toContain('/clips/next-start.png (frame 55, 2.29 s)');
    expect(readReviews(vfs)['clips/next-start.png']).toBeUndefined();

    const strip = await runTool({ id: 'vf2', name: 'video_frames', input: { path: 'clips/gag.mp4', count: 4, sheet: true } }, ctx);
    expect(strip.isError).toBe(false);
    expect(strip.content).toContain('Contact sheet: /clips/gag-frames/sheet.png');
    expect(vfs.exists('/clips/gag-frames/sheet.png')).toBe(true);

    // Standalone review_video on a clip outside any script.md folder + accept after MAX_VIDEO_REDOS.
    writeReviews(vfs, {
      'clips/gag.mp4': { hash: contentHash(vfs.readBytes('/clips/gag.mp4')), verdict: 'redo', media: 'video', redos: MAX_VIDEO_REDOS, notes: 'minor jitter' },
    });
    fakeProvider('openai', [
      { calls: [{ name: 'review_video', input: { path: 'clips/gag.mp4', accept: true, notes: 'minor hand blur on frame 33' } }] },
      (body) => {
        expect(lastToolText(body)).toContain('Took /clips/gag.mp4 as it is.');
        return { text: 'ok' };
      },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA });
    await agent.run('accept gag clip', () => {});
    expect(readReviews(vfs)['clips/gag.mp4']).toMatchObject({ verdict: 'pass', media: 'video' });
  });

  it("only looks, asked for by a helper too: the tools that joined the helper's since are not the reviewer's", async () => {
    const vfs = new Vfs();
    vfs.writeFile('/clips/silent.mp4', new Uint8Array([0, 0, 0, 32, 9]), { parents: true });
    const names = (body: Record<string, unknown>) => (body.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
    let helper: string[] = [];
    let reviewer: string[] = [];
    fakeProvider('openai', [
      { calls: [{ name: 'delegate', input: { tasks: [{ title: 'The page', instructions: 'Write index.html and look at the clip on it.' }] } }] },
      { calls: [{ name: 'write_file', input: { path: 'index.html', content: '<h1>Hi</h1>\n' } }] },
      (body) => {
        helper = names(body);
        return { calls: [{ name: 'review_video', input: { path: 'clips/silent.mp4' } }] };
      },
      (body) => {
        reviewer = names(body);
        return { calls: [{ name: 'give_video_verdict', input: { verdict: 'pass', motion: 'good', transition: 'no_target', artifacts: 'none', notes: 'Clean.' } }] };
      },
      { text: 'Written.' },
      { text: 'Done.' },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...OPENAI, contextTokens: 128_000 }), projectSummary: () => '', media: () => MEDIA });
    await agent.run('hello', () => {});
    expect(helper).toContain('page_check');
    expect(reviewer).toContain('give_video_verdict');
    expect(reviewer.filter((n) => /^(page_|softn_|preview_|write_|edit_)/.test(n))).toEqual([]);
  });

  it('skips blind video verdicts and propagates no-vision when the provider rejects images', async () => {
    const vfs = new Vfs();
    vfs.writeFile('/clips/silent.mp4', new Uint8Array([0, 0, 0, 32, 9]), { parents: true });
    let chatCalls = 0;
    fakeProvider('openai', [
      // Turn 1: main agent calls review_video
      () => {
        chatCalls++;
        return { calls: [{ name: 'review_video', input: { path: 'clips/silent.mp4' } }] };
      },
      // Turn 2: video reviewer sends attached frames -> server rejects with HTTP 400 no vision
      () => {
        chatCalls++;
        return { error: { status: 400, body: JSON.stringify({ error: { message: 'qwen4 has no vision here; images are not supported' } }) } };
      },
      // Turn 3: child reviewer retries text-only and tries to call give_video_verdict(pass) -> refused!
      () => {
        chatCalls++;
        return { calls: [{ name: 'give_video_verdict', input: { verdict: 'pass', motion: 'good', transition: 'no_target', artifacts: 'none', notes: 'blind guess' } }] };
      },
      // Turn 4: the review ended there, and the main agent gets the friendly skip note (no 2nd retry loop!) and finishes
      (body) => {
        chatCalls++;
        expect(lastToolText(body)).toContain('skipped visual review because this model does not accept images');
        expect(lastToolText(body)).toContain('/clips/silent-review/sheet.png');
        return { text: 'done' };
      },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA });
    const events: AgentEvent[] = [];
    await agent.run('verify clips/silent.mp4', (e) => events.push(e));
    // Frames and contact sheet were still saved, and NO blind pass verdict was written.
    expect(vfs.exists('/clips/silent-review/sheet.png')).toBe(true);
    expect(readReviews(vfs)['clips/silent.mp4']?.verdict).toBe('waiting');
    expect(chatCalls).toBe(4);
    expect(events.at(-1)).toMatchObject({ type: 'done', text: 'done' });
  });

  it('attaches earlier passed shot frames for continuity review, reminds of edit/recreate, and allows proactive review_frame with compare_with', async () => {
    const vfs = film();
    const shot1Bytes = new Uint8Array([137, 80, 78, 71, 11, 22, 33]);
    vfs.writeFile('/video/film/shot1-start.png', shot1Bytes, { parents: true });
    writeReviews(vfs, {
      'video/film/shot1-start.png': {
        hash: contentHash(shot1Bytes),
        verdict: 'pass',
        redos: 0,
        kind: 'start',
        shot: '1',
        scene: '1',
        references: ['video/film/scene1-background.png', 'video/film/gary.png'],
      },
    });
    const shot2 = {
      path: 'video/film/shot2-start.png',
      frame: 'start',
      shot: '2',
      prompt: 'Close-up of the pot on the stove',
      reference_images: ['video/film/scene1-background.png'],
    };
    fakeServices([
      { calls: [{ name: 'generate_image', input: shot2 }] },
      // Reviewer for Shot 2 automatically receives Shot 1's passed frame for continuity!
      (body) => {
        const text = JSON.stringify(body.messages);
        expect(text).toContain('1. the picture, /video/film/shot2-start.png');
        expect(text).toContain('2. reference /video/film/scene1-background.png');
        expect(text).toContain('3. earlier frame /video/film/shot1-start.png (check continuity with this)');
        const task = (body.messages as Array<{ role: string; content: unknown }>).find((m) => m.role === 'user' && Array.isArray(m.content)) as { content: Array<{ type: string }> };
        expect(task.content.filter((c) => c.type === 'image_url')).toHaveLength(3);
        return { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [], out_of_place: 'nothing', notes: 'Matches kitchen lighting and stove from shot 1.' } }] };
      },
      // Passed message reminds the agent it can still refine (edit_image) or recreate (generate_image).
      (body) => {
        const t = lastToolText(body);
        expect(t).toContain('passed. Matches kitchen lighting and stove from shot 1.');
        expect(t).toContain('edit_image');
        expect(t).toContain('generate_image');
        // Agent can also proactively call review_frame on ANY existing image with explicit compare_with.
        return { calls: [{ name: 'review_frame', input: { path: 'video/film/gary.png', compare_with: ['video/film/shot1-start.png'] } }] };
      },
      (body) => {
        const text = JSON.stringify(body.messages);
        expect(text).toContain('1. the picture, /video/film/gary.png');
        expect(text).toContain('earlier frame /video/film/shot1-start.png (check continuity with this)');
        return { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [{ who: 'Gary', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'Consistent with shot 1.' } }] };
      },
      { text: 'checked' },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    await agent.run('make shot 2 and double-check gary', () => {});
    expect(readReviews(vfs)['video/film/shot2-start.png']?.verdict).toBe('pass');
    expect(readReviews(vfs)['video/film/gary.png']?.verdict).toBe('pass');
  });

  it('auto-attaches previous clip last frame + storyboard concept in review and auto-captures clip last frame on generate_video', async () => {
    const vfs = film();
    const lastBytes = new Uint8Array([137, 80, 78, 71, 44, 55, 66]);
    const conceptBytes = new Uint8Array([137, 80, 78, 71, 77, 88, 99]);
    vfs.writeFile('/video/film/frames/shot1-last.png', lastBytes, { parents: true });
    vfs.writeFile('/video/film/storyboard/shot2-concept.png', conceptBytes, { parents: true });
    writeReviews(vfs, {
      'video/film/storyboard/shot2-concept.png': {
        hash: contentHash(conceptBytes),
        verdict: 'pass',
        redos: 0,
        kind: 'storyboard',
        shot: '2',
        scene: '1',
        references: [],
      },
    });
    fakeProvider('openai', [
      { calls: [{ name: 'generate_image', input: { path: 'video/film/frames/shot2-start.png', frame: 'start', shot: '2', prompt: 'Close-up of the pot', reference_images: ['video/film/scene1-background.png'] } }] },
      (body) => {
        const text = JSON.stringify(body.messages);
        expect(text).toContain('previous clip last frame /video/film/frames/shot1-last.png (check continuity with this)');
        expect(text).toContain('storyboard concept /video/film/storyboard/shot2-concept.png (check planned framing/composition)');
        return { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [], out_of_place: 'nothing', notes: 'Matches concept and previous clip.' } }] };
      },
      (body) => {
        expect(lastToolText(body)).toContain('Ready to animate — or use edit_image first to remove any stray objects/clutter');
        return { calls: [{ name: 'generate_video', input: { path: 'video/film/clips/shot2.mp4', shot: '2', start_image: 'video/film/frames/shot2-start.png', prompt: 'Steam rises from the simmering pot' } }] };
      },
      // Video reviewer passes clip 2; auto-captured shot2-last.png should now exist!
      () => ({ calls: [{ name: 'give_video_verdict', input: { verdict: 'pass', motion: 'good', transition: 'good', artifacts: 'none', notes: 'Clean steam motion.' } }] }),
      (body) => {
        expect(lastToolText(body)).toContain('Captured clip last frame at /video/film/frames/shot2-last.png');
        return { text: 'done' };
      },
    ]);
    const llm = globalThis.fetch;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      const s = String(url);
      if (s.includes('/images')) {
        const bytes = new Uint8Array([137, 80, 78, 71, 9, 10, 11]);
        return new Response(JSON.stringify({ data: [{ b64_json: btoa(String.fromCharCode(...bytes)) }] }), { headers: { 'Content-Type': 'application/json' } });
      }
      if (s.endsWith('/v1/videos') && init?.method === 'POST') {
        return new Response(JSON.stringify({ id: 'v-auto', status: 'completed', model: 'minimax-h3', seconds: '2.3', size: '832x480' }), { headers: { 'Content-Type': 'application/json' } });
      }
      if (s.endsWith('/content')) return new Response(new Uint8Array([0, 0, 0, 24, 9, 9]));
      return llm(url, init);
    });
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    await agent.run('finish shot 2', () => {});
    expect(vfs.exists('/video/film/frames/shot2-last.png')).toBe(true);
  });

  it('attaches end-stage storyboard concept when reviewing frame: "end"', async () => {
    const vfs = film();
    const startBytes = new Uint8Array([137, 80, 78, 71, 10, 20, 30]);
    const endConceptBytes = new Uint8Array([137, 80, 78, 71, 40, 50, 60]);
    vfs.writeFile('/video/film/frames/shot1-start.png', startBytes, { parents: true });
    vfs.writeFile('/video/film/storyboard/shot1-end-concept.png', endConceptBytes, { parents: true });
    writeReviews(vfs, {
      'video/film/frames/shot1-start.png': { hash: contentHash(startBytes), verdict: 'pass', redos: 0, kind: 'start', shot: '1', scene: '1', references: [] },
      'video/film/storyboard/shot1-end-concept.png': { hash: contentHash(endConceptBytes), verdict: 'pass', redos: 0, kind: 'storyboard', shot: '1', scene: '1', references: [] },
    });
    fakeServices([
      { calls: [{ name: 'generate_image', input: { path: 'video/film/frames/shot1-end.png', frame: 'end', shot: '1', prompt: 'Gary tastes soup and eyes widen', reference_images: ['video/film/frames/shot1-start.png', 'video/film/gary.png'] } }] },
      (body) => {
        const text = JSON.stringify(body.messages);
        expect(text).toContain('end-stage storyboard concept /video/film/storyboard/shot1-end-concept.png');
        return { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [{ who: 'Gary', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'yes' }], out_of_place: 'nothing', notes: 'Matches start frame and end-stage storyboard concept.' } }] };
      },
      { text: 'done' },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    await agent.run('make end frame for shot 1', () => {});
    expect(readReviews(vfs)['video/film/frames/shot1-end.png']?.verdict).toBe('pass');
  });

  it('reviews character reference images against earlier cast references and allows recreate/edit', async () => {
    const vfs = film();
    const garyBytes = vfs.readBytes('/video/film/gary.png');
    writeReviews(vfs, {
      'video/film/gary.png': { hash: contentHash(garyBytes), verdict: 'pass', redos: 0, kind: 'character', references: [] },
    });
    fakeServices([
      { calls: [{ name: 'generate_image', input: { path: 'video/film/refs/mina-ref.png', frame: 'character', prompt: 'Mina full body on white background' } }] },
      (body) => {
        const text = JSON.stringify(body.messages);
        expect(text).toContain('1. the picture, /video/film/refs/mina-ref.png');
        expect(text).toContain('earlier character reference /video/film/gary.png (check continuity with this)');
        return { calls: [{ name: 'give_verdict', input: { verdict: 'pass', people: [{ who: 'Mina', heads: 1, arms: 2, hands: 2, legs: 2, matches: 'no reference' }], out_of_place: 'nothing', notes: 'Matches anime style and proportions of Gary.' } }] };
      },
      (body) => {
        const t = lastToolText(body);
        expect(t).toContain('Character reference ready — or recreate it at /video/film/refs/mina-ref.png with generate_image');
        return { text: 'done' };
      },
    ]);
    const agent = new Agent({ vfs, gate: new NetGate(), provider: () => ({ ...LOCAL, contextTokens: 32_000 }), projectSummary: () => '', media: () => MEDIA, guides: ['video'] });
    await agent.run('make mina character ref', () => {});
    expect(readReviews(vfs)['video/film/refs/mina-ref.png']?.verdict).toBe('pass');
  });
});
