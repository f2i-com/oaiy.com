import { describe, expect, it, vi, afterEach } from 'vitest';
import {
  analyzeAudioSamples,
  analyzeLumaSequence,
  compensatedRoiMotion,
  findAudioTransientPeak,
  scoreLipSync,
} from '../../src/media/analyze';
import {
  computeAudioPlacement,
  computeClipTimelineLength,
  computeSourceSampleTime,
  resolveClipAnchor,
  resolveOverlayTiming,
  reverseAudioBufferData,
} from '../../src/media/edit';
import {
  buildCssFilter,
  computePaddedDimensions,
  computeResizeLayout,
  parseAspectRatio,
  resolveRect,
  wrapTextLines,
} from '../../src/media/imageEdit';
import {
  checkShotCharacterReferences,
  createVideoProject,
  exportProjectSubtitles,
  findSceneIndex,
  formatSubtitleTimestamp,
  parseScriptCharacters,
  parseScriptMarkdown,
  readVideoProject,
  recordGeneratedClip,
} from '../../src/media/project';
import { Vfs } from '../../src/vfs/vfs';
import { NetGate } from '../../src/gate/netgate';
import { EMPTY_MEDIA } from '../../src/agent/media';
import { runTool, type ToolContext } from '../../src/agent/tools';
import { isToolBlockedInPlanMode } from '../../src/agent/planMode';
import { isParallelSafeCall, markParallelImageBatches, type BatchCallSpec } from '../../src/agent/toolBatch';
import { Agent } from '../../src/agent/agent';
import { LOCAL, fakeProvider } from './fakeProvider';

afterEach(() => vi.unstubAllGlobals());

function makeFrame(w: number, h: number, fill = 120): Uint8Array {
  const f = new Uint8Array(w * h);
  f.fill(fill);
  return f;
}

function paintRect(f: Uint8Array, w: number, h: number, x0: number, y0: number, rw: number, rh: number, val: number): void {
  for (let y = Math.max(0, y0); y < Math.min(h, y0 + rh); y++) {
    for (let x = Math.max(0, x0); x < Math.min(w, x0 + rw); x++) {
      f[y * w + x] = val;
    }
  }
}

describe('analyze.ts pure video/audio inspection', () => {
  it('detects scene boundaries, frozen spans, action peaks with quadrant, and warp spikes', () => {
    const w = 64, h = 36, fps = 10;
    const frames: Uint8Array[] = [];
    // 0.0–1.4 s: static frozen hold (15 frames identical)
    for (let i = 0; i < 15; i++) frames.push(makeFrame(w, h, 40));
    // 1.5–2.9 s: calm shot with a single sharp stamp hit in bottom-left around 2.2 s
    for (let i = 15; i < 30; i++) {
      const f = makeFrame(w, h, 42 + (i % 2));
      if (i === 22) paintRect(f, w, h, 2, 20, 26, 14, 240);
      frames.push(f);
    }
    // 3.0–4.0 s: hard scene cut to bright outdoor frame
    for (let i = 30; i < 41; i++) frames.push(makeFrame(w, h, 210));

    const res = analyzeLumaSequence(frames, w, h, fps, 24);
    expect(res.frozenSpans.some((s) => s.start === 0 && s.duration >= 1.2)).toBe(true);
    expect(res.sceneBoundaries.some((c) => Math.abs(c.time - 3.0) <= 0.15)).toBe(true);
    expect(res.motionPeaks.length).toBeGreaterThan(0);
    expect(res.motionPeaks[0]!.region).toBe('bottom-left');
    expect(Math.abs(res.motionPeaks[0]!.time - 2.2) <= 0.25).toBe(true);
  });

  it('detects speech spans, end-of-clip truncation, and SFX transient peak after leading silence', () => {
    const sr = 16_000;
    // Clean speech 0.2–1.2 s in a 2.0 s clip (not truncated)
    const clean = new Float32Array(sr * 2);
    for (let i = sr * 0.2; i < sr * 1.2; i++) {
      clean[i] = 0.25 * Math.sin((2 * Math.PI * 520 * i) / sr);
    }
    const aClean = analyzeAudioSamples(clean, sr, 0.05);
    expect(aClean.truncatedEnd).toBe(false);
    expect(aClean.speechSpan).not.toBeNull();
    expect(aClean.speechSpan![0]).toBeGreaterThanOrEqual(0.15);
    expect(aClean.speechSpan![1]).toBeLessThanOrEqual(1.3);

    // Cut-off speech running straight into the final sample
    const cut = new Float32Array(sr * 2);
    for (let i = sr * 0.1; i < cut.length; i++) {
      cut[i] = 0.25 * Math.sin((2 * Math.PI * 600 * i) / sr);
    }
    expect(analyzeAudioSamples(cut, sr, 0.05).truncatedEnd).toBe(true);

    // SFX with 0.35 s leading silence before a sharp THUNK transient
    const sfx = new Float32Array(sr);
    for (let i = Math.round(sr * 0.35); i < Math.round(sr * 0.42); i++) {
      const env = Math.exp(-(i - sr * 0.35) / (sr * 0.02));
      sfx[i] = 0.9 * env * Math.sin((2 * Math.PI * 240 * i) / sr);
    }
    const peak = findAudioTransientPeak(sfx, sr)!;
    expect(peak).not.toBeNull();
    expect(Math.abs(peak.onsetTime - 0.35)).toBeLessThan(0.02);
  });

  it('compensates rigid camera/head shift while preserving local mouth motion', () => {
    const w = 120, h = 80;
    const prev = makeFrame(w, h, 80);
    // Textured forehead/cheeks & static mouth
    paintRect(prev, w, h, 28, 14, 64, 16, 200);
    paintRect(prev, w, h, 28, 30, 12, 30, 180);
    paintRect(prev, w, h, 80, 30, 12, 30, 180);
    paintRect(prev, w, h, 48, 42, 24, 6, 40);

    // Pure rigid shift (+2 px right, +1 px down) — mouth stays CLOSED
    const shifted = makeFrame(w, h, 80);
    paintRect(shifted, w, h, 30, 15, 64, 16, 200);
    paintRect(shifted, w, h, 30, 31, 12, 30, 180);
    paintRect(shifted, w, h, 82, 31, 12, 30, 180);
    paintRect(shifted, w, h, 50, 43, 24, 6, 40);

    const rigid = compensatedRoiMotion(prev, shifted, w, h, { x: 0.35, y: 0.45, width: 0.3, height: 0.25 }, 4);
    expect(rigid.shiftX).toBe(2);
    expect(rigid.shiftY).toBe(1);
    expect(rigid.localMad).toBeLessThan(0.2);

    // Same rigid shift PLUS mouth opening wide
    paintRect(shifted, w, h, 50, 41, 24, 14, 240);
    const talking = compensatedRoiMotion(prev, shifted, w, h, { x: 0.35, y: 0.45, width: 0.3, height: 0.25 }, 4);
    expect(talking.localMad).toBeGreaterThan(20);
  });

  it('classifies voice_over, delayed, truncated, and good lip-sync accurately', () => {
    const hop = 0.1;
    const n = 50; // 5.0 s
    const speech = Array.from({ length: n }, (_, i) => (i >= 2 && i < 24 ? 0.12 : 0.002));
    const lowGlobal = new Array(n).fill(0.3);

    // Voice-over: mouth dead shut during 0.2–2.4 s speech
    const closedMouth = new Array(n).fill(0.2);
    const vo = scoreLipSync(closedMouth, lowGlobal, speech, hop);
    expect(vo.verdict).toBe('voice_over');
    expect(vo.pass).toBe(false);

    // Delayed: mouth opens ~2.0 s AFTER speech (exact shot4/shot7 failure pattern!)
    const lateMouth: number[] = Array.from({ length: n }, (_, i) => (i >= 24 && i < 46 ? 4.2 : 0.8));
    // Give slight motion during speech (> 1.15 threshold) so delayed path triggers distinctly
    for (let i = 2; i < 24; i++) lateMouth[i] = 1.4;
    const del = scoreLipSync(lateMouth, lowGlobal, speech, hop);
    expect(del.verdict).toBe('delayed');
    expect(del.lagSeconds).toBeGreaterThan(1.0);
    expect(del.pass).toBe(false);

    // Good sync: mouth opens briskly right in lockstep with speech
    const syncedMouth = Array.from({ length: n }, (_, i) => (i >= 2 && i < 24 ? 4.5 + (i % 3) * 0.6 : 0.2));
    const good = scoreLipSync(syncedMouth, lowGlobal, speech, hop, { videoDuration: 5.0, expectedAudioDuration: 2.4, truncatedEnd: false });
    expect(good.verdict).toBe('good');
    expect(good.pass).toBe(true);
    expect(good.score).toBeGreaterThanOrEqual(75);

    // Truncated dialogue (good lips, but audio longer than video)
    const trunc = scoreLipSync(syncedMouth, lowGlobal, speech, hop, { videoDuration: 5.17, expectedAudioDuration: 6.7, truncatedEnd: true });
    expect(trunc.verdict).toBe('truncated');
    expect(trunc.pass).toBe(false);
  });
});

describe('edit.ts clip-anchored SFX timing helpers', () => {
  it('resolves clip anchors by id, stem, path, and index, and shifts by transient onset', () => {
    const clips = [
      { id: 'title', name: 'frames/title-card.png' },
      { id: 'shot7', name: 'clips/shot7.mp4' },
      { name: 'clips/shot8.mp4' },
    ];
    expect(resolveClipAnchor(clips, 'shot7')).toBe(1);
    expect(resolveClipAnchor(clips, 'shot8')).toBe(2);
    expect(resolveClipAnchor(clips, 'title-card.png')).toBe(0);
    expect(resolveClipAnchor(clips, 2)).toBe(2);
    expect(resolveClipAnchor(clips, 'missing')).toBe(-1);

    // Target visual stamp at 38.2 s, SFX has 0.32 s silence before THUNK -> starts at 37.88 s!
    const p = computeAudioPlacement({ baseTime: 34.0, offset: 4.2, transientOnset: 0.32 });
    expect(p).toEqual({ at: 37.88, start: 0, peakShift: 0.32 });

    // Target near t=0 -> clamps at=0 and trims SFX sourceStart forward
    const early = computeAudioPlacement({ baseTime: 0.1, transientOnset: 0.4 });
    expect(early).toEqual({ at: 0, start: 0.3, peakShift: 0.4 });
  });
});

describe('video_project JSON timeline persistence, edits & revision budget', () => {
  const SAMPLE_SCRIPT = [
    '# The Job Interview',
    '## Premise',
    'Dave interviews to water one plant.',
    '## Style',
    'Style: photorealistic, 35mm film, warm office lighting',
    '## Characters',
    '### DAVE',
    '- **Look**: lanky, red tie',
    '- **Voice name**: Dave',
    '### SUE',
    '- **Look**: neat blazer, glasses',
    '- **Voice name**: Sue',
    '## Scene 1: The Office',
    '### Shot 1 (Scene 1, 5s)',
    '**Joins**: cut',
    '**Video**: Dave waves resume eagerly.',
    '**Dialogue**: none',
    '**Sound**: office ambience',
    '### Shot 2 (Scene 1, 5s)',
    '**Joins**: cut',
    '**Video**: Sue stares deadpan and speaks right away.',
    '**Dialogue**: Sue says: "So Dave, fourteen thousand people?"',
    '**Sound**: quiet room tone',
  ].join('\n');

  it('imports script.md, records clips, edits timeline/audio, and enforces revision_budget', async () => {
    const vfs = new Vfs();
    vfs.writeFile('/video/sketch/script.md', SAMPLE_SCRIPT, { parents: true });
    vfs.writeFile('/video/sketch/frames/title.png', new Uint8Array([137, 80, 78, 71]), { parents: true });
    vfs.writeFile('/video/sketch/clips/shot1.mp4', new Uint8Array([0, 0, 0, 1]), { parents: true });
    vfs.writeFile('/video/sketch/clips/shot2.mp4', new Uint8Array([0, 0, 0, 2]), { parents: true });
    vfs.writeFile('/video/sketch/audio/stamp.wav', new Uint8Array([82, 73, 70, 70]), { parents: true });

    const media = { ...EMPTY_MEDIA, baseUrl: 'http://127.0.0.1:8080', videoModel: 'sulphur-3-turbo-8step', discovered: { origin: 'http://127.0.0.1:8080' } } as never;
    const ctx: ToolContext = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, media: () => media, images: false };

    const init = await runTool({ id: 't1', name: 'video_project', input: { action: 'init', project: 'video/sketch', revision_budget: 2 } }, ctx);
    expect(init.isError).toBe(false);
    expect(init.content).toContain('The Job Interview');
    expect(init.content).toContain('shot2');

    // Insert title card, crossfade shot2, split shot1, reorder, and anchor SFX to motion_peak
    const ins = await runTool({ id: 't2', name: 'video_project', input: { action: 'edit_timeline', project: 'video/sketch', op: 'insert', index: 0, scene_id: 'title', clip_path: 'video/sketch/frames/title.png', seconds: 2.5 } }, ctx);
    expect(ins.isError).toBe(false);
    const xf = await runTool({ id: 't3', name: 'video_project', input: { action: 'edit_timeline', project: 'video/sketch', scene_id: 'shot2', transition: 'crossfade', transition_duration: 0.4, hold_end: 0.5 } }, ctx);
    expect(xf.isError).toBe(false);
    const sp = await runTool({ id: 't4', name: 'video_project', input: { action: 'edit_timeline', project: 'video/sketch', op: 'split', scene_id: 'shot1', split_at: 2.0 } }, ctx);
    expect(sp.isError).toBe(false);
    const sfx = await runTool({ id: 't5', name: 'video_project', input: { action: 'edit_audio', project: 'video/sketch', track_id: 'stamp', kind: 'sfx', track_path: 'video/sketch/audio/stamp.wav', at_clip: 'shot2', anchor: 'motion_peak', align_peak: true, volume: 0.9 } }, ctx);
    expect(sfx.isError).toBe(false);
    expect(sfx.content).toContain('@shot2:motion_peak [peak-sync]');

    const proj = readVideoProject(vfs, 'video/sketch')!;
    expect(proj.scenes.map((s) => s.id)).toEqual(['title', 'shot1a', 'shot1b', 'shot2']);
    expect(findSceneIndex(proj, 'shot2')).toBe(3);

    // Record 2 revisions -> hits revision_budget=2 -> regenerate_scene blocked without force: true
    recordGeneratedClip(vfs, { clipPath: 'video/sketch/clips/shot2.mp4', prompt: 'v1', seed: 10 });
    recordGeneratedClip(vfs, { clipPath: 'video/sketch/clips/shot2.mp4', prompt: 'v2', seed: 11 });
    const blocked = await runTool({ id: 't6', name: 'video_project', input: { action: 'regenerate_scene', project: 'video/sketch', scene_id: 'shot2', prompt: 'v3' } }, ctx);
    expect(blocked.isError).toBe(true);
    expect(blocked.content).toContain('revision budget (2/2)');

    // With force: true, regenerates ONLY shot2 with incremented seed (12) and updates history
    vi.stubGlobal('fetch', async (url: string, initReq?: RequestInit) => {
      if (String(url).endsWith('/v1/videos') && initReq?.method === 'POST') {
        const body = JSON.parse(String(initReq.body));
        expect(body.seed).toBe(12);
        expect(body.seconds).toBeUndefined(); // omitted for dialogue so speech never truncates!
        return new Response(JSON.stringify({ id: 'job-99', status: 'completed', model: 'sulphur-3-turbo-8step', seconds: '5.88', size: '960x544', seed: 12 }), { headers: { 'Content-Type': 'application/json' } });
      }
      return new Response(new Uint8Array([0, 0, 0, 99]));
    });
    const forced = await runTool({ id: 't7', name: 'video_project', input: { action: 'regenerate_scene', project: 'video/sketch', scene_id: 'shot2', force: true } }, ctx);
    expect(forced.isError).toBe(false);
    expect(forced.content).toContain('revision 3/2');
    expect(readVideoProject(vfs, 'video/sketch')!.scenes[3]!.seed).toBe(12);
    expect(parseScriptMarkdown(SAMPLE_SCRIPT, 'video/sketch').characters.length).toBe(2);
    expect(createVideoProject({ dir: 'video/x' }).revisionBudget).toBe(3);
  });

  it('respects plan mode and parallel-safety classifications', () => {
    expect(isToolBlockedInPlanMode('video_project', { action: 'status' })).toBe(false);
    expect(isToolBlockedInPlanMode('video_project', { action: 'edit_timeline' })).toBe(true);
    expect(isToolBlockedInPlanMode('apply_lipsync', { path: 'a.mp4' })).toBe(true);
    expect(isToolBlockedInPlanMode('inspect_video', { path: 'a.mp4' })).toBe(false);
    expect(isToolBlockedInPlanMode('inspect_video', { path: 'a.mp4', sheet: true })).toBe(true);
    expect(isParallelSafeCall({ name: 'check_lipsync', input: { path: 'a.mp4' } })).toBe(true);
    expect(isParallelSafeCall({ name: 'inspect_video', input: { path: 'a.mp4' } })).toBe(true);
    expect(isParallelSafeCall({ name: 'inspect_video', input: { path: 'a.mp4', sheet: true } })).toBe(false);
  });
});

describe('scripted video character-reference-first & reference_images enforcement', () => {
  const MULTI_SCRIPT = [
    '# Office Comedy',
    '## Premise',
    'Dave interviews with Sue.',
    '## Style',
    'Style: photorealistic, 35mm film, warm office lighting',
    '## Characters',
    '### DAVE (candidate)',
    '- **Look**: lanky man, messy hair, red tie',
    '- **Voice name**: Dave',
    '### SUE (interviewer)',
    '- **Look**: sharp blazer, glasses on chain',
    '- **Voice name**: Sue',
    '## Scene 1: The Office',
    'Background: empty modern office with desk and plant.',
    '### Shot 1 (scene 1, 5s)',
    'Start frame: Wide shot of Dave and Sue across the desk.',
    'Video: Dave waves resume eagerly.',
    'Dialogue: none',
    '### Shot 2 (scene 1, 5s)',
    'Start frame: Close-up of Sue looking unimpressed.',
    'Video: Sue speaks dryly.',
    'Dialogue: Sue says: "Fourteen thousand people?"',
  ].join('\n');

  const EDIT_MEDIA = {
    ...EMPTY_MEDIA,
    baseUrl: 'http://127.0.0.1:8080',
    imageModel: 'Qwen Image 2.1 Uncensored',
    videoModel: 'sulphur-3-turbo-8step',
    imageModels: [{ id: 'Qwen Image 2.1 Uncensored', default: true, architecture: 'qwen-image', edits: true, maxReferences: 3 }],
    videoModels: [{ id: 'sulphur-3-turbo-8step', default: true, family: 'minimax-h3', startImage: true, endImage: true, lipSync: true }],
    discovered: { service: 'oaiy', version: '0.1', origin: 'http://127.0.0.1:8080', at: 0 },
  };

  it('parses H3, bold bullet, and plain Name: character markdown formats while skipping metadata', () => {
    expect(parseScriptCharacters('### DAVE (candidate)\n- **Look**: red tie\n### SUE\n- **Look**: blazer').map((c) => c.name)).toEqual(['DAVE', 'SUE']);
    expect(parseScriptCharacters('- **Alice** (hero): tall coat\n- **Bob**: blue hat\n- **Narrator** (off-screen): deep calm voice').map((c) => c.name)).toEqual(['Alice', 'Bob']);
    expect(parseScriptCharacters('Gary: fifties, red chef jacket. Voice: gruff.\nMina: thirties, apron.\nNotes: keep warm light.').map((c) => c.name)).toEqual(['Gary', 'Mina']);
  });

  it('blocks shot start frames before character refs exist, blocks omitted reference_images, and auto-links project.json (even on text-only models)', async () => {
    const vfs = new Vfs();
    vfs.writeFile('/video/sketch/script.md', MULTI_SCRIPT, { parents: true });
    const ctx: ToolContext = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, media: () => EDIT_MEDIA, images: false };
    await runTool({ id: 'init', name: 'video_project', input: { action: 'init', project: 'video/sketch' } }, ctx);

    const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 1]);
    vi.stubGlobal('fetch', async () =>
      new Response(JSON.stringify({ model: 'Qwen Image 2.1 Uncensored', data: [{ b64_json: btoa(String.fromCharCode(...png)) }] }), {
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    // 1. Trying to make shot2-start.png BEFORE Sue's character reference exists -> BLOCKED!
    const beforeRef = await runTool({
      id: 'g1',
      name: 'generate_image',
      input: { path: 'video/sketch/frames/shot2-start.png', prompt: 'Close-up of a woman behind a desk' },
    }, ctx);
    expect(beforeRef.isError).toBe(true);
    expect(beforeRef.content).toContain('Generate character reference image(s) FIRST');
    expect(beforeRef.content).toContain('SUE');

    // 2. Empty background (no characters mentioned) IS allowed before/after refs.
    const bg = await runTool({
      id: 'g2',
      name: 'generate_image',
      input: { path: 'video/sketch/frames/scene1-bg.png', frame: 'background', scene: '1', prompt: 'Empty modern office, no people' },
    }, ctx);
    expect(bg.isError).toBe(false);

    // 3. Create Sue's reference image -> auto-linked into project.json!
    const sueRef = await runTool({
      id: 'g3',
      name: 'generate_image',
      input: { path: 'video/sketch/refs/sue-ref.png', frame: 'character', prompt: 'Full length Sue on white background' },
    }, ctx);
    expect(sueRef.isError).toBe(false);
    expect(readVideoProject(vfs, 'video/sketch')!.characters.find((c) => c.id === 'sue')?.referenceImage).toBe('video/sketch/refs/sue-ref.png');

    // 4. Making shot2-start.png WITHOUT sue-ref.png in reference_images -> BLOCKED with exact suggestion!
    const missingRef = await runTool({
      id: 'g4',
      name: 'generate_image',
      input: { path: 'video/sketch/frames/shot2-start.png', frame: 'start', shot: '2', prompt: 'Close-up of Sue frowning', reference_images: ['video/sketch/frames/scene1-bg.png'] },
    }, ctx);
    expect(missingRef.isError).toBe(true);
    expect(missingRef.content).toContain('/video/sketch/refs/sue-ref.png');
    expect(missingRef.content).toContain('["video/sketch/frames/scene1-bg.png","video/sketch/refs/sue-ref.png"]');

    // 5. Passing both scene1-bg.png and sue-ref.png -> SUCCEEDS!
    const okShot = await runTool({
      id: 'g5',
      name: 'generate_image',
      input: {
        path: 'video/sketch/frames/shot2-start.png',
        frame: 'start',
        shot: '2',
        prompt: 'Close-up of Sue frowning',
        reference_images: ['video/sketch/frames/scene1-bg.png', 'video/sketch/refs/sue-ref.png'],
      },
    }, ctx);
    expect(okShot.isError).toBe(false);

    // 6. Never allow animating the blank-white character ref sheet directly as generate_video start_image!
    const badVid = await runTool({
      id: 'v1',
      name: 'generate_video',
      input: { path: 'video/sketch/clips/shot2.mp4', prompt: 'Sue speaks', start_image: 'video/sketch/refs/sue-ref.png' },
    }, ctx);
    expect(badVid.isError).toBe(true);
    expect(badVid.content).toContain('character reference sheet');
  });

  it('respects maxReferences and skips single-shot scripts without forcing character sheets', () => {
    const vfs = new Vfs();
    vfs.writeFile('/video/one/script.md', '# Gag\n## Characters\nAlice: red hat.\n## Scene 1\n### Shot 1 (scene 1, 4s)\nStart frame: Alice slips.\n', { parents: true });
    expect(checkShotCharacterReferences(vfs, {
      storyDir: 'video/one',
      path: 'video/one/shot1-start.png',
      kind: 'start',
      shot: '1',
      prompt: 'Alice slips on a banana peel',
      referencePaths: [],
      maxReferences: 3,
    })).toEqual({});

    // Crowded 4 characters with maxReferences=3: passes when 3 character refs fill all 3 slots!
    vfs.writeFile('/video/crowd/script.md', '# Crowd\n## Characters\nAnn: a.\nBen: b.\nCam: c.\nDan: d.\n## Scene 1\n### Shot 1 (scene 1, 4s)\nStart frame: Ann, Ben, Cam, Dan.\n### Shot 2 (scene 1, 4s)\nStart frame: Ann.\n', { parents: true });
    for (const n of ['ann', 'ben', 'cam', 'dan']) vfs.writeFile(`/video/crowd/refs/${n}-ref.png`, new Uint8Array([1]), { parents: true });
    expect(checkShotCharacterReferences(vfs, {
      storyDir: 'video/crowd',
      path: 'video/crowd/shot1-start.png',
      kind: 'start',
      shot: '1',
      prompt: 'Ann, Ben, Cam and Dan toast',
      referencePaths: ['video/crowd/refs/ann-ref.png', 'video/crowd/refs/ben-ref.png', 'video/crowd/refs/cam-ref.png'],
      maxReferences: 3,
    }).error).toBeUndefined();
  });

  it('does not batch character ref sheets in parallel with shot start frames, and still requires video guide after media guide', async () => {
    const specs: BatchCallSpec[] = [
      { index: 0, call: { id: '1', name: 'generate_image', input: { path: 'refs/dave.png', frame: 'character', prompt: 'Dave' } }, parallel: false },
      { index: 1, call: { id: '2', name: 'generate_image', input: { path: 'refs/sue.png', frame: 'character', prompt: 'Sue' } }, parallel: false },
      { index: 2, call: { id: '3', name: 'generate_image', input: { path: 'frames/shot1-start.png', frame: 'start', prompt: 'Shot 1' } }, parallel: false },
    ];
    markParallelImageBatches(specs, () => true);
    expect(specs[0]!.parallel).toBe(true);
    expect(specs[1]!.parallel).toBe(true);
    expect(specs[2]!.parallel).toBe(false);

    // 1) "sketch" auto-attaches the video guide with strict character-ref-first build order.
    let sawAutoVideoGuide = false;
    fakeProvider('openai', [
      (body) => {
        const all = JSON.stringify(body.messages);
        expect(all).toContain('[OAIY] The video guide follows');
        expect(all).toContain('make EVERY character');
        sawAutoVideoGuide = true;
        return { text: 'ok' };
      },
    ]);
    await new Agent({
      vfs: new Vfs(),
      gate: new NetGate(),
      provider: () => ({ ...LOCAL, contextTokens: 65_536 }),
      projectSummary: () => '',
      media: () => EDIT_MEDIA,
      discoverTools: () => true,
    }).run('please make a funny office sketch', () => {});
    expect(sawAutoVideoGuide).toBe(true);

    // 2) On a neutral request where the agent only reads `guide("media")`, calling `generate_video` MUST still deliver `video` guide!
    let sawForcedVideoGuide = false;
    fakeProvider('openai', [
      { calls: [{ name: 'guide', input: { topic: 'media' } }] },
      { calls: [{ name: 'use_tool', input: { name: 'generate_video', arguments: { path: 'video/s/shot1.mp4', prompt: 'scene' } } }] },
      (body) => {
        const all = JSON.stringify(body.messages);
        expect(all).toContain('[OAIY] The video guide follows');
        expect(all).toContain('STRICT build order');
        sawForcedVideoGuide = true;
        return { text: 'done' };
      },
    ]);
    await new Agent({
      vfs: new Vfs(),
      gate: new NetGate(),
      provider: () => ({ ...LOCAL, contextTokens: 65_536 }),
      projectSummary: () => '',
      media: () => EDIT_MEDIA,
      discoverTools: () => true,
    }).run('hi, surprise me', () => {});
    expect(sawForcedVideoGuide).toBe(true);
  });
});

describe('imageEdit pure helpers and edit.ts timeline math', () => {
  it('resolves normalized and pixel rects, CSS filters, resize/pad layouts, aspect ratios, and text wrap', () => {
    expect(resolveRect({ x: 0.25, y: 0.1, width: 0.5, height: 0.5 }, 1000, 800)).toEqual({ x: 250, y: 80, width: 500, height: 400 });
    expect(resolveRect({ x: 100, y: 50, width: 2000, height: 300 }, 1000, 800)).toEqual({ x: 100, y: 50, width: 900, height: 300 });
    expect(buildCssFilter(undefined)).toBe('none');
    expect(buildCssFilter({ brightness: 1.2, contrast: 1.1, saturation: 0.8, grayscale: true, blur: 4 })).toBe(
      'brightness(1.200) contrast(1.100) saturate(0.800) grayscale(1.000) blur(4.00px)',
    );
    expect(parseAspectRatio('16:9')).toBeCloseTo(16 / 9, 4);
    expect(parseAspectRatio('9/16')).toBeCloseTo(9 / 16, 4);
    expect(parseAspectRatio(2.39)).toBeCloseTo(2.39, 4);

    // Resize preserving aspect when only width is specified, and cover crop when both specified.
    const prop = computeResizeLayout(1600, 800, { width: 800 });
    expect([prop.outW, prop.outH]).toEqual([800, 400]);
    const cov = computeResizeLayout(1600, 800, { width: 500, height: 500, fit: 'cover' });
    expect([cov.sx, cov.sw, cov.sh]).toEqual([400, 800, 800]);

    // Pad square 1000x1000 to 16:9 -> 1778x1000 centered horizontally.
    const pad169 = computePaddedDimensions(1000, 1000, { aspect: '16:9' });
    expect(pad169.outH).toBe(1000);
    expect(pad169.outW).toBe(1778);
    expect(pad169.ox).toBe(389);

    const lines = wrapTextLines('Hello hilarious office world\nSecond line', 12, (s) => s.length);
    expect(lines).toEqual(['Hello', 'hilarious', 'office world', 'Second line']);
  });

  it('computes speed-adjusted clip length, forward/reversed source sampling, overlay timing, and reversed audio', () => {
    const slow = computeClipTimelineLength(4, { speed: 0.5, holdStart: 0.5, holdEnd: 1 });
    expect(slow.playedLength).toBe(8);
    expect(slow.totalLength).toBe(9.5);
    const fast = computeClipTimelineLength(4, { speed: 2 });
    expect(fast.totalLength).toBe(2);

    const tFwd = computeSourceSampleTime(1.5, { sourceStart: 1, sourceLength: 4, playedLength: 2, holdStart: 0.5, speed: 2, reverse: false, srcEps: 0.01 });
    expect(tFwd).toBeCloseTo(3.01, 2);
    const tRevStart = computeSourceSampleTime(0.5, { sourceStart: 1, sourceLength: 4, playedLength: 4, holdStart: 0.5, speed: 1, reverse: true, srcEps: 0.01 });
    const tRevEnd = computeSourceSampleTime(4.5, { sourceStart: 1, sourceLength: 4, playedLength: 4, holdStart: 0.5, speed: 1, reverse: true, srcEps: 0.01 });
    expect(tRevStart).toBeGreaterThan(4.9);
    expect(tRevEnd).toBeLessThan(1.05);

    const clips = [
      { id: 'shot1', name: 'clips/shot1.mp4', offset: 0, length: 4 },
      { id: 'shot2', name: 'clips/shot2.mp4', offset: 3.6, length: 5 },
    ];
    expect(resolveOverlayTiming({ atClip: 'shot2', anchor: 'start', offset: 0.5, duration: 2 }, clips, 8.6)).toEqual({ start: 4.1, end: 6.1 });
    expect(resolveOverlayTiming({ atClip: 'shot1' }, clips, 8.6)).toEqual({ start: 0, end: 4 });

    const arr = new Float32Array([1, 2, 3, 4]);
    expect([...reverseAudioBufferData(arr)]).toEqual([4, 3, 2, 1]);
    expect(formatSubtitleTimestamp(65.432, false)).toBe('00:01:05,432');
    expect(formatSubtitleTimestamp(65.432, true)).toBe('00:01:05.432');
  });
});

describe('file rename/copy sync, edit_image, and extended video_project controls', () => {
  const SPLIT_MEDIA = {
    ...EMPTY_MEDIA,
    baseUrl: 'http://127.0.0.1:8080/v1',
    enabled: true,
    discovered: { service: 'oaiy-studio', version: '0.1.0', origin: 'http://127.0.0.1:8080', at: 0 },
    imageModel: 'dirty-moss-v2-8step',
    imageEditModel: 'qwen-image-2.1',
    videoModel: 'minimax-h3',
    imageModels: [
      { id: 'dirty-moss-v2-8step', default: true, editDefault: false, architecture: 'moss-image', edits: false, maxReferences: 0 },
      { id: 'qwen-image-2.1', default: false, editDefault: true, architecture: 'qwen-image', edits: true, maxReferences: 3 },
    ],
    videoModels: [{ id: 'minimax-h3', default: true, family: 'minimax-h3', lipSync: true, startImage: true, endImage: true }],
  };

  it('copies binary files, remaps project.json + spoken transcripts on rename_file, and warns on delete_file', async () => {
    const vfs = new Vfs();
    const spoken = new Map<string, string>([['video/draft/audio/sue.wav', 'You are hired!']]);
    const ctx: ToolContext = { vfs, reads: new Map(), spoken, media: () => SPLIT_MEDIA, net: new NetGate() } as unknown as ToolContext;

    vfs.writeFile('/video/draft/clips/shot1.mp4', new Uint8Array([1, 2, 3, 4]), { parents: true });
    vfs.writeFile('/video/draft/frames/shot1-start.png', new Uint8Array([0x89, 0x50, 0x4e, 0x47]), { parents: true });
    vfs.writeFile('/video/draft/refs/sue-ref.png', new Uint8Array([9, 8, 7]), { parents: true });
    vfs.writeFile('/video/draft/audio/sue.wav', new Uint8Array([5, 6]), { parents: true });
    vfs.writeFile('/video/draft/assets/logo.png', new Uint8Array([4, 4]), { parents: true });

    await runTool({
      id: 'init1',
      name: 'video_project',
      input: {
        action: 'init',
        project: 'video/draft',
        title: 'Office Gag',
        characters: [{ id: 'sue', name: 'Sue', referenceImage: 'video/draft/refs/sue-ref.png' }],
        scenes: [{ id: 'shot1', shot: '1', kind: 'video', clipPath: 'video/draft/clips/shot1.mp4', startImage: 'video/draft/frames/shot1-start.png', dialogue: { speaker: 'Sue', text: 'You are hired!', audioPath: 'video/draft/audio/sue.wav' }, status: 'generated', revisions: 1 }],
        audio_tracks: [{ id: 'voice1', kind: 'dialogue', path: 'video/draft/audio/sue.wav', atClip: 'shot1' }],
        overlays: [{ id: 'wm', kind: 'image', imagePath: 'video/draft/assets/logo.png', atClip: 'shot1' }],
      },
    }, ctx);

    // copy_file backs up binary clip cleanly and respects overwrite: false.
    const cp = await runTool({ id: 'cp1', name: 'copy_file', input: { from: 'video/draft/clips/shot1.mp4', to: 'video/draft/backups/shot1-take1.mp4' } }, ctx);
    expect(cp.isError).toBe(false);
    expect([...vfs.readBytes('/video/draft/backups/shot1-take1.mp4')]).toEqual([1, 2, 3, 4]);
    const cpDup = await runTool({ id: 'cp2', name: 'copy_file', input: { from: 'video/draft/clips/shot1.mp4', to: 'video/draft/backups/shot1-take1.mp4' } }, ctx);
    expect(cpDup.isError).toBe(true);

    // rename_file on a single clip updates project.json automatically.
    const rnClip = await runTool({ id: 'rn1', name: 'rename_file', input: { from: 'video/draft/clips/shot1.mp4', to: 'video/draft/clips/opening.mp4' } }, ctx);
    expect(rnClip.isError).toBe(false);
    expect(rnClip.content).toContain('updated 1 path reference');
    expect(readVideoProject(vfs, 'video/draft')!.scenes[0]!.clipPath).toBe('video/draft/clips/opening.mp4');

    // rename_file on the entire project folder updates every reference and ctx.spoken!
    const rnDir = await runTool({ id: 'rn2', name: 'rename_file', input: { from: 'video/draft', to: 'video/final-cut' } }, ctx);
    expect(rnDir.isError).toBe(false);
    const moved = readVideoProject(vfs, 'video/final-cut')!;
    expect(moved.outputPath).toBe('video/final-cut/final.mp4');
    expect(moved.characters[0]!.referenceImage).toBe('video/final-cut/refs/sue-ref.png');
    expect(moved.scenes[0]!.clipPath).toBe('video/final-cut/clips/opening.mp4');
    expect(moved.scenes[0]!.dialogue?.audioPath).toBe('video/final-cut/audio/sue.wav');
    expect(moved.audioTracks[0]!.path).toBe('video/final-cut/audio/sue.wav');
    expect(moved.overlays[0]!.imagePath).toBe('video/final-cut/assets/logo.png');
    expect(spoken.get('video/final-cut/audio/sue.wav')).toBe('You are hired!');

    // delete_file warns about dangling references in project.json.
    const del = await runTool({ id: 'del1', name: 'delete_file', input: { path: 'video/final-cut/assets/logo.png' } }, ctx);
    expect(del.isError).toBe(false);
    expect(del.content).toContain('Warning: still referenced');
    expect(del.content).toContain('overlay:wm');

    // Both edit_image and copy_file are blocked in Plan Mode.
    expect(isToolBlockedInPlanMode('edit_image', {})).toBe(true);
    expect(isToolBlockedInPlanMode('copy_file', {})).toBe(true);
  });

  it('supports edit_image AI routing, extended timeline ops, overlays, auto_captions, SRT/VTT export, edit_scene_frame, and undo', async () => {
    const vfs = new Vfs();
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    vfs.writeFile('/video/gag/frames/shot1-start.png', png, { parents: true });
    vfs.writeFile('/video/gag/props/cactus.png', png, { parents: true });
    vfs.writeFile('/video/gag/clips/shot1.mp4', new Uint8Array([1, 2]), { parents: true });
    vfs.writeFile('/video/gag/clips/shot2.mp4', new Uint8Array([3, 4]), { parents: true });
    vfs.writeFile('/video/gag/audio/sting.wav', new Uint8Array([5, 6]), { parents: true });

    const calls: Array<{ url: string; model?: string; refs?: number }> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string | URL, init?: RequestInit) => {
      const u = String(url);
      if (u.includes('/images/')) {
        const body = JSON.parse(String(init?.body ?? '{}'));
        calls.push({ url: u, model: body.model, refs: Array.isArray(body.images) ? body.images.length : 0 });
        return new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: body.model }), { status: 200 });
      }
      if (u.includes('/videos')) {
        if (init?.method === 'POST') {
          const body = JSON.parse(String(init?.body ?? '{}'));
          calls.push({ url: u, model: body.model });
          return new Response(JSON.stringify({ id: 'job1', status: 'completed', model: body.model, seconds: 5, size: '960x544' }), { status: 200 });
        }
        return new Response(new Uint8Array([9, 9, 9]), { status: 200 });
      }
      return new Response('{}', { status: 200 });
    }));
    const ctx: ToolContext = { vfs, reads: new Map(), media: () => SPLIT_MEDIA, net: new NetGate() } as unknown as ToolContext;

    // 1. edit_image with prompt automatically picks defaultImageEditModel (qwen-image-2.1) and prepends source + extra ref.
    const ed = await runTool({
      id: 'e1',
      name: 'edit_image',
      input: { path: 'video/gag/frames/shot1-start.png', output: 'video/gag/frames/shot1-cactus.png', prompt: 'Place the potted cactus on the desk', reference_images: ['video/gag/props/cactus.png'] },
    }, ctx);
    expect(ed.isError).toBe(false);
    expect(calls[0]).toMatchObject({ model: 'qwen-image-2.1', refs: 2 });
    expect(vfs.exists('/video/gag/frames/shot1-cactus.png')).toBe(true);

    // Explicit non-editing model refused with helpful hint.
    const edBad = await runTool({
      id: 'e2',
      name: 'edit_image',
      input: { path: 'video/gag/frames/shot1-start.png', model: 'dirty-moss-v2-8step', prompt: 'make blue' },
    }, ctx);
    expect(edBad.isError).toBe(true);
    expect(edBad.content).toContain('qwen-image-2.1');

    // 2. Initialize project and exercise batch timeline edits, rename cascading, duplicate, swap, disable, overlays, audio pan/speed/mute, undo.
    await runTool({
      id: 'p0',
      name: 'video_project',
      input: {
        action: 'init',
        project: 'video/gag',
        title: 'Draft',
        scenes: [
          { id: 'shot1', shot: '1', kind: 'video', clipPath: 'video/gag/clips/shot1.mp4', startImage: 'video/gag/frames/shot1-start.png', prompt: 'Sue smiles.', seconds: 4, dialogue: { speaker: 'Sue', text: 'Welcome aboard!' }, status: 'generated', revisions: 1 },
          { id: 'shot2', shot: '2', kind: 'video', clipPath: 'video/gag/clips/shot2.mp4', prompt: 'Dave blinks.', seconds: 5, audioOffset: 0.5, dialogue: { speaker: 'Dave', text: 'I brought snacks.' }, status: 'generated', revisions: 1 },
        ],
      },
    }, ctx);

    await runTool({
      id: 'p1',
      name: 'video_project',
      input: { action: 'edit_audio', project: 'video/gag', track_id: 'sting', track_path: 'video/gag/audio/sting.wav', at_clip: 'shot1', anchor: 'end', pan: -0.4, speed: 1.25, reverse: true },
    }, ctx);

    // Auto-captions anchored to scenes.
    const caps = await runTool({ id: 'p2', name: 'video_project', input: { action: 'edit_overlay', project: 'video/gag', op: 'auto_captions', animation: 'pop' } }, ctx);
    expect(caps.isError).toBe(false);
    expect(readVideoProject(vfs, 'video/gag')!.overlays.length).toBe(2);

    // Atomic batch: rename shot1 -> intro (cascades audio + overlay anchors!), duplicate shot2 as slow-mo replay, adjust transition & grade.
    const batch = await runTool({
      id: 'p3',
      name: 'video_project',
      input: {
        action: 'edit_timeline',
        project: 'video/gag',
        op: 'batch',
        edits: [
          { op: 'rename', scene_id: 'shot1', new_id: 'intro' },
          { op: 'duplicate', scene_id: 'shot2', new_id: 'replay', speed: 0.5, reverse: true, adjust: { grayscale: true, vignette: 0.5 }, transition: 'fade_white' },
          { op: 'update', scene_id: 'intro', zoom: { start: 1, end: 1.25 }, crop: { x: 0.1, y: 0.05, width: 0.8, height: 0.9 } },
          { op: 'swap', scene_id: 'intro', target_scene_id: 'shot2' },
          { op: 'move', scene_id: 'intro', index: 0 },
          { op: 'disable', scene_id: 'replay' },
        ],
      },
    }, ctx);
    expect(batch.isError).toBe(false);
    const afterBatch = readVideoProject(vfs, 'video/gag')!;
    expect(afterBatch.scenes.map((s) => s.id)).toEqual(['intro', 'shot2', 'replay']);
    expect(afterBatch.scenes[2]!.disabled).toBe(true);
    expect(afterBatch.scenes[2]!.speed).toBe(0.5);
    expect(afterBatch.scenes[2]!.transition).toBe('fade_white');
    expect(afterBatch.audioTracks[0]!.atClip).toBe('intro');
    expect(afterBatch.audioTracks[0]!.pan).toBe(-0.4);
    expect(afterBatch.overlays.find((o) => o.id === 'caption-shot1')!.atClip).toBe('intro');

    // Undo reverts the entire atomic batch in one step!
    const undone = await runTool({ id: 'p4', name: 'video_project', input: { action: 'undo', project: 'video/gag' } }, ctx);
    expect(undone.isError).toBe(false);
    expect(readVideoProject(vfs, 'video/gag')!.scenes.map((s) => s.id)).toEqual(['shot1', 'shot2']);

    // update_meta + export_subtitles (SRT & VTT).
    const meta = await runTool({ id: 'p5', name: 'video_project', input: { action: 'update_meta', project: 'video/gag', title: 'Interview Redux', background: '#111111', output: 'video/gag/cut-v2.mp4' } }, ctx);
    expect(meta.isError).toBe(false);
    expect(readVideoProject(vfs, 'video/gag')!.title).toBe('Interview Redux');
    expect(readVideoProject(vfs, 'video/gag')!.outputPath).toBe('video/gag/cut-v2.mp4');

    const srt = await runTool({ id: 'p6', name: 'video_project', input: { action: 'export_subtitles', project: 'video/gag', format: 'srt' } }, ctx);
    expect(srt.isError).toBe(false);
    const srtText = vfs.readText('/video/gag/subtitles.srt');
    expect(srtText).toContain('00:00:00,000 --> 00:00:04,000');
    expect(srtText).toContain('Welcome aboard!');
    expect(srtText).toContain('00:00:04,500 --> 00:00:09,000');
    expect(exportProjectSubtitles(readVideoProject(vfs, 'video/gag')!, 'vtt').content.startsWith('WEBVTT')).toBe(true);

    // edit_scene_frame edits shot1's startImage with qwen-image-2.1 and regenerates clip when regenerate: true!
    const esf = await runTool({
      id: 'p7',
      name: 'video_project',
      input: {
        action: 'edit_scene_frame',
        project: 'video/gag',
        scene_id: 'shot1',
        prompt: 'Give Sue retro sunglasses',
        output: 'video/gag/frames/shot1-sunglasses.png',
        regenerate: true,
      },
    }, ctx);
    expect(esf.isError).toBe(false);
    expect(readVideoProject(vfs, 'video/gag')!.scenes[0]!.startImage).toBe('video/gag/frames/shot1-sunglasses.png');
    expect(readVideoProject(vfs, 'video/gag')!.scenes[0]!.revisions).toBe(2);
    expect(calls.some((c) => c.url.includes('/videos') && c.model === 'minimax-h3')).toBe(true);
  });

  it('auto-surfaces editing tools, auto-fix guidance, project.json follow-ups, find_tools synonyms, and edit_image re-review', async () => {
    // 1. One-shot local-model video prompt includes the tool inventory and auto-fix cheat-sheet upfront.
    let oneShotPayload = '';
    fakeProvider('openai', [
      (body) => {
        oneShotPayload = JSON.stringify(body.messages);
        return { text: 'ok' };
      },
    ]);
    await new Agent({
      vfs: new Vfs(),
      gate: new NetGate(),
      provider: () => ({ ...LOCAL, contextTokens: 65_536 }),
      projectSummary: () => '',
      media: () => SPLIT_MEDIA,
      discoverTools: () => true,
    }).run('Make a funny 20 second video about a toaster', () => {});
    expect(oneShotPayload).toContain('Available media/editing tools');
    expect(oneShotPayload).toContain('edit_image');
    expect(oneShotPayload).toContain('video_project');
    expect(oneShotPayload).toContain('copy_file');
    expect(oneShotPayload).toContain('Auto-fix cheat-sheet');

    // 2. Follow-up revision prompt WITHOUT the word "video" auto-loads the video guide when project.json exists!
    const projVfs = new Vfs();
    projVfs.writeFile('/video/interview/project.json', JSON.stringify(createVideoProject({ dir: 'video/interview', title: 'Interview' })), { parents: true });
    let followUpPayload = '';
    fakeProvider('openai', [
      (body) => {
        followUpPayload = JSON.stringify(body.messages);
        return { text: 'ok' };
      },
    ]);
    await new Agent({
      vfs: projVfs,
      gate: new NetGate(),
      provider: () => ({ ...LOCAL, contextTokens: 65_536 }),
      projectSummary: () => '',
      media: () => SPLIT_MEDIA,
      discoverTools: () => true,
    }).run('Make her sound more sarcastic and punch in closer on the ending', () => {});
    expect(followUpPayload).toContain('[OAIY] The video guide follows');
    expect(followUpPayload).toContain('/video/interview/project.json');

    // 3. Subtitle / crop standalone prompts auto-load the right guides.
    let subPayload = '';
    fakeProvider('openai', [(body) => { subPayload = JSON.stringify(body.messages); return { text: 'ok' }; }]);
    await new Agent({
      vfs: new Vfs(),
      gate: new NetGate(),
      provider: () => ({ ...LOCAL, contextTokens: 65_536 }),
      projectSummary: () => '',
      media: () => SPLIT_MEDIA,
      discoverTools: () => true,
    }).run('Please burn in captions and export an srt file', () => {});
    expect(subPayload).toContain('[OAIY] The video guide follows');

    // 4. find_tools matches synonyms ("backup", "subtitles") and shows mediaDefaultsNote for edit_image.
    let foundBackup = '';
    let foundEditImg = '';
    fakeProvider('openai', [
      { calls: [{ name: 'find_tools', input: { query: 'backup' } }, { name: 'find_tools', input: { query: 'edit_image' } }] },
      (body) => {
        const msgs = JSON.stringify(body.messages);
        foundBackup = msgs;
        foundEditImg = msgs;
        return { text: 'done' };
      },
    ]);
    await new Agent({
      vfs: new Vfs(),
      gate: new NetGate(),
      provider: () => ({ ...LOCAL, contextTokens: 65_536 }),
      projectSummary: () => '',
      media: () => SPLIT_MEDIA,
      discoverTools: () => true,
    }).run('hello', () => {});
    expect(foundBackup).toContain('copy_file');
    expect(foundEditImg).toContain('image editing: qwen-image-2.1');

    // 5. edit_image in place on a tracked scripted-video redo frame resets status to waiting AND queues auto-review.
    const rvVfs = new Vfs();
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    rvVfs.writeFile('/video/s/script.md', '# S\n## Scene 1\n### Shot 1 (scene 1, 4s)\nStart frame: Sue.\n', { parents: true });
    rvVfs.writeFile('/video/s/frames/shot1-start.png', png, { parents: true });
    rvVfs.writeFile('/.oaiy/reviews.json', JSON.stringify({
      'video/s/frames/shot1-start.png': { hash: 'old', verdict: 'redo', redos: 1, kind: 'start', shot: '1', notes: 'wrong tie color', references: [] },
    }), { parents: true });
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: 'qwen-image-2.1' }), { status: 200 })));
    const r = await runTool(
      { id: 'fix1', name: 'edit_image', input: { path: 'video/s/frames/shot1-start.png', prompt: 'Change the tie color to red' } },
      { vfs: rvVfs, reads: new Map(), images: true, media: () => SPLIT_MEDIA, net: new NetGate() } as unknown as ToolContext,
    );
    expect(r.isError).toBe(false);
    expect(r.review).toHaveLength(1);
    expect(r.review![0]!.path).toBe('video/s/frames/shot1-start.png');
    expect(r.review![0]!.fix).toBe('wrong tie color');
    expect(JSON.parse(rvVfs.readText('/.oaiy/reviews.json'))['video/s/frames/shot1-start.png'].verdict).toBe('waiting');
  });
});
