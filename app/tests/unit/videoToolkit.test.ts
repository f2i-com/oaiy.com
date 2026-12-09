import { describe, expect, it, vi, afterEach } from 'vitest';
import {
  analyzeAudioSamples,
  analyzeCharacterSheetPixels,
  analyzeLumaSequence,
  compensatedRoiMotion,
  detectBestMouthRoi,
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
  checkShotDialogue,
  createVideoProject,
  exportProjectSubtitles,
  findSceneIndex,
  formatSubtitleTimestamp,
  parseDialogueLine,
  parseScriptCharacters,
  parseScriptMarkdown,
  readVideoProject,
  recordGeneratedClip,
} from '../../src/media/project';
import { Vfs } from '../../src/vfs/vfs';
import { NetGate } from '../../src/gate/netgate';
import { EMPTY_MEDIA, applyNoSubtitleDefaults } from '../../src/agent/media';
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

  it('auto-detects off-center cartoon mouths, handles flat-shaded 2s cadence & expressive silent beats, and ignores low-freq ambience tail', () => {
    const w = 120, h = 80;
    const steps = 30;
    const hop = 0.1;
    // Speech active 0.3–2.0 s, silence 2.0–3.0 s
    const speechEnv = Array.from({ length: steps }, (_, i) => (i >= 3 && i < 20 ? 0.14 : 0.002));
    // Cartoon character positioned in UPPER-LEFT (well outside DEFAULT_MOUTH_ROI!) with flat solid fill
    // and a small crisp mouth that opens/closes on 2s cadence during speech, completely still in center.
    const frames: Uint8Array[] = [];
    for (let f = 0; f <= steps; f++) {
      const buf = makeFrame(w, h, 220); // flat white cartoon fridge / wall
      const speaking = f >= 3 && f < 20;
      const mouthOpen = speaking && Math.floor(f / 2) % 2 === 1;
      paintRect(buf, w, h, 18, 18, 12, mouthOpen ? 7 : 2, mouthOpen ? 20 : 120);
      frames.push(buf);
    }

    // 1. Auto-ROI finds the upper-left cartoon mouth instead of staring at the empty center!
    const roi = detectBestMouthRoi(frames, w, h, speechEnv);
    expect(roi.x).toBeLessThan(0.25);
    expect(roi.y).toBeLessThan(0.32);

    // 2. Sub-cell effectiveMad prevents flat-fill area dilution, and 2s cadence passes as good!
    const mouthMotion: number[] = [];
    const globalMotion: number[] = [];
    for (let i = 0; i < steps; i++) {
      const r = compensatedRoiMotion(frames[i]!, frames[i + 1]!, w, h, roi, 3);
      mouthMotion.push(r.effectiveMad);
      globalMotion.push(r.globalMad);
    }
    const cartoonRep = scoreLipSync(mouthMotion, globalMotion, speechEnv, hop, {
      roi,
      videoDuration: 3.0,
      expectedAudioDuration: 2.0,
      truncatedEnd: false,
    });
    expect(cartoonRep.verdict).toBe('good');
    expect(cartoonRep.pass).toBe(true);
    expect(cartoonRep.score).toBeGreaterThanOrEqual(65);

    // 3. Expressive animated cartoon character gesturing during speech + doing a physical beat in silence still passes!
    const expressiveMouth = Array.from({ length: steps }, (_, i) => (i >= 3 && i < 20 ? (i % 2 === 0 ? 3.2 : 0.6) : 3.0));
    const expressiveGlobal = Array.from({ length: steps }, () => 4.2);
    const exprRep = scoreLipSync(expressiveMouth, expressiveGlobal, speechEnv, hop, { videoDuration: 3.0, truncatedEnd: false });
    expect(exprRep.pass).toBe(true);
    expect(exprRep.verdict).not.toBe('voice_over');
    expect(exprRep.verdict).not.toBe('delayed');

    // 4. Low-frequency room hum / rumble at the end of a clip after speech ends does NOT false-trigger truncatedEnd.
    const sr = 16_000;
    const withHum = new Float32Array(sr * 2);
    for (let i = sr * 0.2; i < sr * 1.1; i++) {
      withHum[i] = 0.25 * Math.sin((2 * Math.PI * 620 * i) / sr);
    }
    // 55 Hz low-frequency rumble continuing to the very end
    for (let i = Math.round(sr * 1.4); i < withHum.length; i++) {
      withHum[i] += 0.04 * Math.sin((2 * Math.PI * 55 * i) / sr);
    }
    expect(analyzeAudioSamples(withHum, sr, 0.05).truncatedEnd).toBe(false);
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

    // 4b. On a fresh multi-shot script, trying to make shot2-start.png BEFORE creating any concept storyboard -> BLOCKED!
    const noSb = await runTool({
      id: 'g4b',
      name: 'generate_image',
      input: {
        path: 'video/sketch/frames/shot2-start.png',
        frame: 'start',
        shot: '2',
        prompt: 'Close-up of Sue frowning',
        reference_images: ['video/sketch/frames/scene1-bg.png', 'video/sketch/refs/sue-ref.png'],
      },
    }, ctx);
    expect(noSb.isError).toBe(true);
    expect(noSb.content).toContain('Create concept storyboard image(s) FIRST');

    // Storyboard concept omitting existing scene background & character ref -> BLOCKED with exact suggestion!
    const sbMissing = await runTool({
      id: 'g4c0',
      name: 'generate_image',
      input: { path: 'video/sketch/storyboard/shot2-concept.png', frame: 'storyboard', shot: '2', prompt: 'Concept framing: close-up of Sue frowning' },
    }, ctx);
    expect(sbMissing.isError).toBe(true);
    expect(sbMissing.content).toContain('/video/sketch/frames/scene1-bg.png');
    expect(sbMissing.content).toContain('/video/sketch/refs/sue-ref.png');

    // Create concept storyboard for shot 2 based on scene background + Sue's ref -> auto-links storyboardImage into project.json!
    const sb2 = await runTool({
      id: 'g4c',
      name: 'generate_image',
      input: {
        path: 'video/sketch/storyboard/shot2-concept.png',
        frame: 'storyboard',
        shot: '2',
        prompt: 'Concept framing: close-up of Sue frowning',
        reference_images: ['video/sketch/frames/scene1-bg.png', 'video/sketch/refs/sue-ref.png'],
      },
    }, ctx);
    expect(sb2.isError).toBe(false);
    expect(readVideoProject(vfs, 'video/sketch')!.scenes.find((s) => s.id === 'shot2')?.storyboardImage).toBe('video/sketch/storyboard/shot2-concept.png');

    // 5. Passing scene1-bg.png, storyboard concept, and sue-ref.png -> SUCCEEDS!
    const okShot = await runTool({
      id: 'g5',
      name: 'generate_image',
      input: {
        path: 'video/sketch/frames/shot2-start.png',
        frame: 'start',
        shot: '2',
        prompt: 'Close-up of Sue frowning',
        reference_images: ['video/sketch/frames/scene1-bg.png', 'video/sketch/storyboard/shot2-concept.png', 'video/sketch/refs/sue-ref.png'],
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

    // Crowded 4 characters with maxReferences=3: passes when storyboard exists and 3 character refs fill all 3 slots!
    vfs.writeFile('/video/crowd/script.md', '# Crowd\n## Characters\nAnn: a.\nBen: b.\nCam: c.\nDan: d.\n## Scene 1\n### Shot 1 (scene 1, 4s)\nStart frame: Ann, Ben, Cam, Dan.\n### Shot 2 (scene 1, 4s)\nStart frame: Ann.\n', { parents: true });
    for (const n of ['ann', 'ben', 'cam', 'dan']) vfs.writeFile(`/video/crowd/refs/${n}-ref.png`, new Uint8Array([1]), { parents: true });
    vfs.writeFile('/video/crowd/storyboard/shot1-concept.png', new Uint8Array([1]), { parents: true });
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

  it('guards fixture-characters in backgrounds (e.g. talking fridge), supports recreate in edit_scene_frame, and provides rich on-demand find_tools recipes', async () => {
    // 1. Talking fridge character in a kitchen: background must either include chilly-ref or leave spot empty.
    const fVfs = new Vfs();
    fVfs.writeFile(
      '/video/fridge/script.md',
      [
        '# Midnight Snack',
        '## Style',
        'Pixar 3D animated film, warm kitchen lighting',
        '## Characters',
        '- **Chilly** (talking fridge): retro mint-green 1950s refrigerator with expressive cartoon eyes',
        '- **Maya**: 20s woman in blue pajamas',
        '## Scene 1: Kitchen at midnight',
        'Background: Cozy kitchen with counters, cabinets, and a refrigerator in the corner.',
        '### Shot 1 (scene 1, 4 s)',
        'Start frame: Maya stands facing Chilly in the kitchen.',
        '### Shot 2 (scene 1, 4 s)',
        'Start frame: Close-up of Chilly grumbling.',
      ].join('\n'),
      { parents: true },
    );

    // Before chilly-ref.png exists: background mentioning "refrigerator" is blocked and told to make character ref first!
    const beforeRef = checkShotCharacterReferences(fVfs, {
      storyDir: 'video/fridge',
      path: 'video/fridge/frames/scene1-bg.png',
      kind: 'background',
      scene: '1',
      prompt: 'Empty cozy kitchen with wooden cabinets, sink, and a stainless refrigerator in the corner.',
      referencePaths: [],
      maxReferences: 4,
    });
    expect(beforeRef.error).toContain('Chilly');
    expect(beforeRef.error).toContain('refs/chilly-ref.png');

    // Once chilly-ref.png exists: omitting it from reference_images when prompt depicts a refrigerator is blocked with exact suggestion!
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    fVfs.writeFile('/video/fridge/refs/chilly-ref.png', fakePng, { parents: true });
    const missingBgRef = checkShotCharacterReferences(fVfs, {
      storyDir: 'video/fridge',
      path: 'video/fridge/frames/scene1-bg.png',
      kind: 'background',
      scene: '1',
      prompt: 'Cozy kitchen with wooden cabinets, sink, and a refrigerator against the back wall.',
      referencePaths: [],
      maxReferences: 4,
      reviewKinds: { 'video/fridge/refs/chilly-ref.png': 'character' },
    });
    expect(missingBgRef.error).toContain('Chilly');
    expect(missingBgRef.error).toContain('video/fridge/refs/chilly-ref.png');

    // Passing chilly-ref.png in reference_images succeeds!
    const withBgRef = checkShotCharacterReferences(fVfs, {
      storyDir: 'video/fridge',
      path: 'video/fridge/frames/scene1-bg.png',
      kind: 'background',
      scene: '1',
      prompt: 'Cozy kitchen with wooden cabinets, sink, and the refrigerator from the reference against the back wall.',
      referencePaths: ['video/fridge/refs/chilly-ref.png'],
      maxReferences: 4,
      reviewKinds: { 'video/fridge/refs/chilly-ref.png': 'character' },
    });
    expect(withBgRef.error).toBeUndefined();

    // Explicitly leaving an empty spot ("no refrigerator") ALSO succeeds!
    const emptySpot = checkShotCharacterReferences(fVfs, {
      storyDir: 'video/fridge',
      path: 'video/fridge/frames/scene1-bg.png',
      kind: 'background',
      scene: '1',
      prompt: 'Cozy kitchen with wooden cabinets, sink, and an empty corner with no refrigerator.',
      referencePaths: [],
      maxReferences: 4,
      reviewKinds: { 'video/fridge/refs/chilly-ref.png': 'character' },
    });
    expect(emptySpot.error).toBeUndefined();

    // 2. video_project edit_scene_frame with recreate: true + regenerate: true recreates image fresh from refs (not old broken frame) and queues videoReview!
    const pVfs = new Vfs();
    pVfs.writeFile('/video/f/refs/chilly-ref.png', fakePng, { parents: true });
    pVfs.writeFile('/video/f/frames/scene1-bg.png', fakePng, { parents: true });
    pVfs.writeFile('/video/f/frames/shot1-start.png', fakePng, { parents: true });
    pVfs.writeFile('/video/f/clips/shot1.mp4', new Uint8Array([0, 0, 0, 24]), { parents: true });
    pVfs.writeFile(
      '/video/f/project.json',
      JSON.stringify(
        createVideoProject({
          dir: 'video/f',
          title: 'Fridge',
          scenes: [
            {
              id: 'shot1',
              shot: '1',
              clipPath: 'video/f/clips/shot1.mp4',
              startImage: 'video/f/frames/shot1-start.png',
              prompt: 'Chilly shakes his door open',
              dialogue: { text: 'Close the door!', voice: 'Chilly' },
              status: 'generated',
              revisions: 1,
            },
          ],
        }),
      ),
      { parents: true },
    );
    const seenBodies: Array<{ url: string; body: Record<string, unknown> }> = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string, init?: RequestInit) => {
        const parsed = typeof init?.body === 'string' ? (JSON.parse(init.body) as Record<string, unknown>) : {};
        seenBodies.push({ url: String(url), body: parsed });
        if (String(url).includes('/videos/job-rc/content')) return new Response(new Uint8Array([0, 0, 0, 32]), { status: 200 });
        if (String(url).includes('/videos/job-rc')) return new Response(JSON.stringify({ id: 'job-rc', status: 'completed', seconds: '4.0', model: 'minimax-h3' }), { status: 200 });
        if (String(url).includes('/videos')) return new Response(JSON.stringify({ id: 'job-rc', status: 'queued' }), { status: 200 });
        return new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: 'qwen-image-2.1' }), { status: 200 });
      }),
    );
    const ctx = { vfs: pVfs, reads: new Map(), images: true, media: () => SPLIT_MEDIA, net: new NetGate() } as unknown as ToolContext;
    const recreated = await runTool(
      {
        id: 'rc1',
        name: 'video_project',
        input: {
          action: 'edit_scene_frame',
          project: 'video/f',
          scene_id: 'shot1',
          recreate: true,
          prompt: 'Wide angle of Chilly the mint fridge in the kitchen, Pixar 3D',
          reference_images: ['video/f/frames/scene1-bg.png', 'video/f/refs/chilly-ref.png'],
          regenerate: true,
        },
      },
      ctx,
    );
    expect(recreated.isError).toBe(false);
    expect(recreated.content).toContain('recreated');
    expect(recreated.videoReview).toHaveLength(1);
    expect(recreated.videoReview![0]!.path).toBe('video/f/clips/shot1.mp4');
    // Image request used the 2 supplied refs only (NOT the old broken shot1-start.png as a 3rd ref).
    const imgReq = seenBodies.find((c) => c.url.includes('/images/'))!;
    expect(Array.isArray(imgReq.body.images)).toBe(true);
    expect((imgReq.body.images as unknown[]).length).toBe(2);

    // 3. find_tools returns categorized catalog on empty query and rich per-action recipes on lookup, while keeping video guide lean.
    let catalogOut = '';
    let projRecipeOut = '';
    let reviewLookupOut = '';
    fakeProvider('openai', [
      {
        calls: [
          { name: 'find_tools', input: { query: '' } },
          { name: 'find_tools', input: { query: 'video_project' } },
          { name: 'find_tools', input: { query: 'check image consistency' } },
        ],
      },
      (body) => {
        const toolMsgs = (body.messages as Array<{ role: string; content: string }>).filter((m) => m.role === 'tool');
        catalogOut = toolMsgs[0]?.content ?? '';
        projRecipeOut = toolMsgs[1]?.content ?? '';
        reviewLookupOut = toolMsgs[2]?.content ?? '';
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
    expect(catalogOut).toContain('Images:');
    expect(catalogOut).toContain('Video & Timeline:');
    expect(catalogOut).toContain('Review & Inspect:');
    expect(projRecipeOut).toContain('Action recipes');
    expect(projRecipeOut).toContain('recreate:true');
    expect(projRecipeOut).toContain('regenerate_scene');
    expect(reviewLookupOut).toContain('review_frame:');
    expect(reviewLookupOut).toContain('compare_with');

    // 4. Storyboard concept workflow: storyboard concepts require character ref + background, cannot be animated directly,
    //    and final shot start frames get soft tips pointing to previous clip's last frame + shot storyboard concept.
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: 'qwen-image-2.1' }), { status: 200 })));
    const sbVfs = new Vfs();
    sbVfs.writeFile(
      '/video/sb/script.md',
      [
        '# Kitchen Gag',
        '## Style',
        '2D cartoon, crisp ink outlines',
        '## Characters',
        '- **Sam**: cheerful chef in white hat',
        '## Scene 1: Kitchen',
        'Background: Cozy cartoon kitchen, no people.',
        '### Shot 1 (scene 1, 4 s)',
        'Start frame: Sam enters the kitchen.',
        '### Shot 2 (scene 1, 4 s)',
        'Start frame: Close-up of Sam smiling.',
      ].join('\n'),
      { parents: true },
    );
    const sbCtx = { vfs: sbVfs, reads: new Map(), images: true, media: () => SPLIT_MEDIA, net: new NetGate() } as unknown as ToolContext;
    // Making a storyboard concept BEFORE Sam's character ref exists -> BLOCKED!
    const sbBeforeChar = await runTool(
      { id: 'sb0', name: 'generate_image', input: { path: 'video/sb/storyboard/shot2-concept.png', frame: 'storyboard', shot: '2', prompt: 'Rough storyboard blocking: close-up angle of Sam smiling, 2D cartoon' } },
      sbCtx,
    );
    expect(sbBeforeChar.isError).toBe(true);
    expect(sbBeforeChar.content).toContain('Generate character reference image(s) FIRST');

    // Once Sam's ref exists, storyboard concept passes Sam's ref and skips heavy blocking review.
    sbVfs.writeFile('/video/sb/refs/sam-ref.png', fakePng, { parents: true });
    const sbConcept = await runTool(
      { id: 'sb1', name: 'generate_image', input: { path: 'video/sb/storyboard/shot2-concept.png', frame: 'storyboard', shot: '2', prompt: 'Rough storyboard blocking: close-up angle of Sam smiling, 2D cartoon', reference_images: ['video/sb/refs/sam-ref.png'] } },
      sbCtx,
    );
    expect(sbConcept.isError).toBe(false);
    expect(sbConcept.review).toBeUndefined();
    expect(sbConcept.content).toContain('Storyboard concept saved');

    // Animating a storyboard concept directly is blocked!
    const badVid = await runTool(
      { id: 'sb2', name: 'generate_video', input: { path: 'video/sb/clips/shot2.mp4', start_image: 'video/sb/storyboard/shot2-concept.png', prompt: 'Sam smiles' } },
      sbCtx,
    );
    expect(badVid.isError).toBe(true);
    expect(badVid.content).toContain('storyboard concept');

    // Once shot1-last.png exists, checkShotCharacterReferences tips both shot1-last.png and shot2-concept.png!
    sbVfs.writeFile('/video/sb/frames/shot1-last.png', fakePng, { parents: true });
    const tipCheck = checkShotCharacterReferences(sbVfs, {
      storyDir: 'video/sb',
      path: 'video/sb/frames/shot2-start.png',
      kind: 'start',
      shot: '2',
      prompt: 'Close-up of Sam smiling in the kitchen',
      referencePaths: ['video/sb/refs/sam-ref.png'],
      maxReferences: 4,
      reviewKinds: {
        'video/sb/refs/sam-ref.png': 'character',
        'video/sb/storyboard/shot2-concept.png': 'storyboard',
      },
    });
    expect(tipCheck.error).toBeUndefined();
    expect(tipCheck.note).toContain('shot1-last.png');
    expect(tipCheck.note).toContain('shot2-concept.png');
  });

  it('enforces scripted dialogue on generate_video, parses bulleted/varied Dialogue & End frame formats, supports end-stage storyboards, and batches storyboards cleanly', async () => {
    // 1. Bulleted & varied markdown script formats parse Dialogue, voice, speaker, and End frame cleanly.
    const variedScript = [
      '# Kitchen Confrontation',
      '## Style',
      'Style: 2D cartoon, crisp ink outlines',
      '## Characters',
      '- **Chilly** (talking fridge): mint green retro fridge. Voice: Chilly',
      '- **Maya**: sleepy woman in pajamas. Voice: Maya',
      '## Scene 1: Kitchen',
      '### Shot 1 (scene 1, 4 s)',
      '- **Joins**: cut',
      '- **Start frame**: Wide shot of Maya reaching for Chilly.',
      '- **End frame**: Chilly swings his door shut dramatically.',
      '- **Video**: Maya reaches out and Chilly slams his door shut.',
      '- **Dialogue**: none',
      '### Shot 2 (scene 1, 4 s)',
      '- **Joins**: cut',
      '- **Start frame**: Close-up of Chilly scowling.',
      '- **End frame**: none',
      '- **Video**: Chilly speaks immediately with wide animated mouth.',
      '- **Dialogue**: **Chilly** (voice: Chilly): "Step away from the lasagna!"',
      '- **Sound**: audio: false',
    ].join('\n');
    const parsed = parseScriptMarkdown(variedScript, 'video/kitchen');
    expect(parsed.scenes).toHaveLength(2);
    expect(parsed.scenes[0]!.endImage).toBe('video/kitchen/frames/shot1-end.png');
    expect(parsed.scenes[0]!.dialogue).toBeUndefined();
    expect(parsed.scenes[1]!.endImage).toBeUndefined();
    expect(parsed.scenes[1]!.dialogue).toEqual({ speaker: 'Chilly', voice: 'Chilly', text: 'Step away from the lasagna!' });
    // Dialogue shot never defaults audio to false even when Sound line said audio: false.
    expect(parsed.scenes[1]!.audio).toBe(true);
    expect(parseDialogueLine('Maya (whispering): Hold on!')).toEqual({ speaker: 'Maya', voice: 'Maya', text: 'Hold on!' });
    expect(parseDialogueLine('"Who turned off the light?" — Maya (voice: Maya)')).toEqual({ speaker: 'Maya', voice: 'Maya', text: 'Who turned off the light?' });
    expect(parseDialogueLine('none (silent beat)')).toBeUndefined();

    // 2. Programmatic dialogue guard on generate_video: blocks omitting say/soundtrack on a scripted dialogue shot,
    //    auto-fills a saved project voice when `say` omits `voice`, and blocks raw storyboard concepts as end_image!
    const vfs = new Vfs();
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    vfs.writeFile('/video/kitchen/script.md', variedScript, { parents: true });
    vfs.writeFile('/video/kitchen/refs/chilly-ref.png', fakePng, { parents: true });
    vfs.writeFile('/video/kitchen/storyboard/shot1-concept.png', fakePng, { parents: true });
    vfs.writeFile('/video/kitchen/storyboard/shot1-end-concept.png', fakePng, { parents: true });
    vfs.writeFile('/video/kitchen/storyboard/shot2-concept.png', fakePng, { parents: true });
    vfs.writeFile('/video/kitchen/frames/shot1-start.png', fakePng, { parents: true });
    vfs.writeFile('/video/kitchen/frames/shot2-start.png', fakePng, { parents: true });
    vfs.writeFile('/.oaiy/voices.json', JSON.stringify({ key: 'abc123', voices: { Chilly: 'Chilly-abc123' }, local: {} }), { parents: true });

    // End-frame helper tips end-stage storyboard concept when omitted.
    const endTip = checkShotCharacterReferences(vfs, {
      storyDir: 'video/kitchen',
      path: 'video/kitchen/frames/shot1-end.png',
      kind: 'end',
      shot: '1',
      prompt: 'Chilly slams his door shut',
      referencePaths: ['video/kitchen/frames/shot1-start.png'],
      maxReferences: 4,
      reviewKinds: { 'video/kitchen/storyboard/shot1-end-concept.png': 'storyboard' },
    });
    expect(endTip.error).toBeUndefined();
    expect(endTip.note).toContain('shot1-end-concept.png');

    // Pure checkShotDialogue check without saved voice vs with saved voice.
    const noVoiceDlg = checkShotDialogue(vfs, {
      storyDir: 'video/kitchen',
      path: 'video/kitchen/clips/shot2.mp4',
      shot: '2',
      savedVoices: [],
    });
    expect(noVoiceDlg.error).toContain('create_voice');
    expect(noVoiceDlg.error).toContain('Step away from the lasagna!');

    const vidBodies: Array<Record<string, unknown>> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string | URL, init?: RequestInit) => {
      const u = String(url);
      if (u.endsWith('/v1/videos') && init?.method === 'POST') {
        const body = JSON.parse(String(init.body ?? '{}')) as Record<string, unknown>;
        vidBodies.push(body);
        return new Response(JSON.stringify({ id: 'vj1', status: 'completed', model: 'minimax-h3', seconds: '4.1', size: '960x544' }), { status: 200 });
      }
      return new Response(new Uint8Array([0, 0, 0, 24]), { status: 200 });
    }));
    const ctx: ToolContext = { vfs, reads: new Map(), images: false, media: () => SPLIT_MEDIA, net: new NetGate() } as unknown as ToolContext;

    // 2a. Raw storyboard end concept passed as end_image -> BLOCKED!
    const badEnd = await runTool({
      id: 'd0',
      name: 'generate_video',
      input: { path: 'video/kitchen/clips/shot1.mp4', shot: '1', start_image: 'video/kitchen/frames/shot1-start.png', end_image: 'video/kitchen/storyboard/shot1-end-concept.png', prompt: 'Door slams' },
    }, ctx);
    expect(badEnd.isError).toBe(true);
    expect(badEnd.content).toContain('storyboard concept');

    // 2b. Scripted dialogue shot called WITHOUT say/soundtrack -> BLOCKED before wasting a video render!
    const noDlg = await runTool({
      id: 'd1',
      name: 'generate_video',
      input: { path: 'video/kitchen/clips/shot2.mp4', shot: '2', start_image: 'video/kitchen/frames/shot2-start.png', prompt: 'Chilly yells at Maya' },
    }, ctx);
    expect(noDlg.isError).toBe(true);
    expect(noDlg.content).toContain('NO spoken dialogue');
    expect(noDlg.content).toContain('Step away from the lasagna!');
    expect(noDlg.content).toContain('voice: "Chilly"');
    expect(vidBodies).toHaveLength(0);

    // 2c. Calling generate_video WITH say (even if voice omitted) auto-resolves saved project voice "Chilly-abc123"!
    const withDlg = await runTool({
      id: 'd2',
      name: 'generate_video',
      input: { path: 'video/kitchen/clips/shot2.mp4', shot: '2', start_image: 'video/kitchen/frames/shot2-start.png', prompt: 'Chilly speaks immediately', say: 'Step away from the lasagna!' },
    }, ctx);
    expect(withDlg.isError).toBe(false);
    expect(withDlg.content).toContain('dialogue (Chilly)');
    expect(vidBodies).toHaveLength(1);
    expect((vidBodies[0]!.speech as Record<string, unknown>)).toMatchObject({ input: 'Step away from the lasagna!', voice: 'Chilly-abc123' });

    // 2d. Silent shot (Shot 1 has Dialogue: none) still succeeds without say/soundtrack!
    const silentOk = await runTool({
      id: 'd3',
      name: 'generate_video',
      input: { path: 'video/kitchen/clips/shot1.mp4', shot: '1', start_image: 'video/kitchen/frames/shot1-start.png', prompt: 'Maya reaches out' },
    }, ctx);
    expect(silentOk.isError).toBe(false);
    expect(vidBodies).toHaveLength(2);

    // 3. Parallel batching keeps storyboard concepts grouped together and separate from refs and shot frames.
    const sbBatch: BatchCallSpec[] = [
      { index: 0, call: { id: '1', name: 'generate_image', input: { path: 'storyboard/shot1-concept.png', frame: 'storyboard', prompt: 's1' } }, parallel: false },
      { index: 1, call: { id: '2', name: 'generate_image', input: { path: 'storyboard/shot2-concept.png', frame: 'storyboard', prompt: 's2' } }, parallel: false },
      { index: 2, call: { id: '3', name: 'generate_image', input: { path: 'frames/shot1-start.png', frame: 'start', prompt: 'f1' } }, parallel: false },
    ];
    markParallelImageBatches(sbBatch, () => true);
    expect(sbBatch[0]!.parallel).toBe(true);
    expect(sbBatch[1]!.parallel).toBe(true);
    expect(sbBatch[2]!.parallel).toBe(false);
  });

  it('auto-suppresses unwanted subtitles on both MiniMax-H3 and CFG video models and enforces solo close-up framing on talking shots', async () => {
    // 1. Subtitle suppression defaults on MiniMax-H3 (positive clause, no negative_prompt) vs LTX-2.5 (merged negative_prompt).
    const h3Info = { id: 'sulphur-3-turbo-8step', family: 'minimax-h3', lipSync: true };
    const ltxInfo = { id: 'ltx-2.5', family: 'ltx-2.5', lipSync: true };

    const h3Clean = applyNoSubtitleDefaults({ prompt: 'Close-up of Sue speaking eagerly', negativePrompt: 'blurry', modelInfo: h3Info, hasSpeech: true });
    expect(h3Clean.prompt).toContain('no subtitles, no captions, no on-screen text');
    expect(h3Clean.negativePrompt).toBeUndefined();

    // Already negated prompt does not double-append.
    const h3NoDup = applyNoSubtitleDefaults({ prompt: 'Close-up of Sue speaking, no subtitles.', modelInfo: h3Info, hasSpeech: true });
    expect(h3NoDup.prompt).toBe('Close-up of Sue speaking, no subtitles.');

    // Explicit user request for visible subtitles is preserved.
    const wantsSub = applyNoSubtitleDefaults({ prompt: 'Close-up of Sue speaking with English subtitles at the bottom', modelInfo: h3Info, hasSpeech: true });
    expect(wantsSub.prompt).not.toContain('no subtitles');

    // CFG/NAG model merges default anti-subtitle terms with caller negative_prompt without duplicating.
    const ltxClean = applyNoSubtitleDefaults({ prompt: 'Close-up of Sue speaking', negativePrompt: 'extra limbs, watermark', modelInfo: ltxInfo, hasSpeech: true });
    expect(ltxClean.negativePrompt).toContain('extra limbs');
    expect(ltxClean.negativePrompt).toContain('subtitles');
    expect(ltxClean.negativePrompt).toContain('captions');
    expect(ltxClean.negativePrompt).toContain('on-screen text');
    expect(ltxClean.negativePrompt!.match(/watermark/gi)).toHaveLength(1);
    expect(ltxClean.prompt).toContain('no subtitles');

    // 2. Solo close-up framing enforcement on talking shots (storyboard, start frame, and generate_video).
    const vfs = new Vfs();
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    vfs.writeFile(
      '/video/chat/script.md',
      [
        '# Office Talk',
        '## Style',
        'Style: 3D Pixar animation, warm lighting',
        '## Characters',
        '- **Sue**: sharp blazer, glasses. Voice: Sue',
        '- **Dave**: messy hair, red tie. Voice: Dave',
        '## Scene 1: Office',
        'Background: Modern office with desk, no people.',
        '### Shot 1 (scene 1, 4 s)',
        'Start frame: Wide shot of Sue and Dave sitting across the desk.',
        'Video: Dave waves his resume eagerly.',
        'Dialogue: none',
        '### Shot 2 (scene 1, 4 s)',
        'Start frame: Close-up of Sue staring at Dave across the desk.',
        'Video: Sue speaks dryly right away.',
        'Dialogue: Sue (voice: Sue): "Fourteen thousand people?"',
      ].join('\n'),
      { parents: true },
    );
    vfs.writeFile('/video/chat/refs/sue-ref.png', fakePng, { parents: true });
    vfs.writeFile('/video/chat/refs/dave-ref.png', fakePng, { parents: true });
    vfs.writeFile('/video/chat/frames/scene1-bg.png', fakePng, { parents: true });
    vfs.writeFile('/.oaiy/voices.json', JSON.stringify({ key: 'def456', voices: { Sue: 'Sue-def456' }, local: {} }), { parents: true });

    const twoModelMedia = {
      ...SPLIT_MEDIA,
      videoModel: 'sulphur-3-turbo-8step',
      videoModels: [
        { id: 'sulphur-3-turbo-8step', default: true, family: 'minimax-h3', lipSync: true, startImage: true, endImage: true },
        { id: 'ltx-2.5', default: false, family: 'ltx-2.5', lipSync: true, startImage: true, endImage: true },
      ],
    };
    const postedVideos: Array<Record<string, unknown>> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string | URL, init?: RequestInit) => {
      const u = String(url);
      if (u.includes('/images/')) {
        return new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: 'qwen-image-2.1' }), { status: 200 });
      }
      if (u.endsWith('/v1/videos') && init?.method === 'POST') {
        const body = JSON.parse(String(init.body ?? '{}')) as Record<string, unknown>;
        postedVideos.push(body);
        return new Response(JSON.stringify({ id: 'vsub', status: 'completed', model: body.model, seconds: '3.8', size: '960x544' }), { status: 200 });
      }
      return new Response(new Uint8Array([0, 0, 0, 24]), { status: 200 });
    }));
    const ctx: ToolContext = { vfs, reads: new Map(), images: false, media: () => twoModelMedia, net: new NetGate() } as unknown as ToolContext;

    // 2a. Talking shot storyboard with wide two-shot framing -> BLOCKED!
    const badSb = await runTool({
      id: 'cu1',
      name: 'generate_image',
      input: { path: 'video/chat/storyboard/shot2-concept.png', frame: 'storyboard', shot: '2', prompt: 'Wide shot of Sue and Dave across the desk' },
    }, ctx);
    expect(badSb.isError).toBe(true);
    expect(badSb.content).toContain('solo close-up of ONLY Sue');

    // Valid close-up storyboard for talking shot passing background + ONLY Sue's ref -> SUCCEEDS!
    const okSb = await runTool({
      id: 'cu2',
      name: 'generate_image',
      input: {
        path: 'video/chat/storyboard/shot2-concept.png',
        frame: 'storyboard',
        shot: '2',
        prompt: 'Close-up of Sue facing camera with raised eyebrow',
        reference_images: ['video/chat/frames/scene1-bg.png', 'video/chat/refs/sue-ref.png'],
      },
    }, ctx);
    expect(okSb.isError).toBe(false);

    // 2b. Talking shot start frame without close-up framing -> BLOCKED!
    const noCu = await runTool({
      id: 'cu3',
      name: 'generate_image',
      input: { path: 'video/chat/frames/shot2-start.png', frame: 'start', shot: '2', prompt: 'Sue sitting behind her office desk', reference_images: ['video/chat/frames/scene1-bg.png', 'video/chat/refs/sue-ref.png'] },
    }, ctx);
    expect(noCu.isError).toBe(true);
    expect(noCu.content).toContain('solo close-up of Sue');

    // 2c. Talking shot start frame passing non-speaking character's ref (dave-ref.png) -> BLOCKED!
    const twoRef = await runTool({
      id: 'cu4',
      name: 'generate_image',
      input: { path: 'video/chat/frames/shot2-start.png', frame: 'start', shot: '2', prompt: 'Close-up of Sue looking annoyed', reference_images: ['video/chat/refs/sue-ref.png', 'video/chat/refs/dave-ref.png'] },
    }, ctx);
    expect(twoRef.isError).toBe(true);
    expect(twoRef.content).toContain('dave-ref.png');

    // 2d. Talking shot start frame with ONLY Sue's ref & close-up framing (even though script.md Start frame mentioned Dave!) -> SUCCEEDS!
    const okCu = await runTool({
      id: 'cu5',
      name: 'generate_image',
      input: {
        path: 'video/chat/frames/shot2-start.png',
        frame: 'start',
        shot: '2',
        prompt: 'Close-up of Sue\'s face facing camera with a dry stare toward off-screen Dave',
        reference_images: ['video/chat/storyboard/shot2-concept.png', 'video/chat/refs/sue-ref.png'],
      },
    }, ctx);
    expect(okCu.isError).toBe(false);

    // 2e. Talking video clip with wide framing -> BLOCKED!
    const wideVid = await runTool({
      id: 'cu6',
      name: 'generate_video',
      input: { path: 'video/chat/clips/shot2.mp4', shot: '2', start_image: 'video/chat/frames/shot2-start.png', prompt: 'Wide shot of Sue speaking', say: 'Fourteen thousand people?', voice: 'Sue' },
    }, ctx);
    expect(wideVid.isError).toBe(true);
    expect(wideVid.content).toContain('solo close-up');

    // 2f. Valid talking video on MiniMax-H3 automatically injects no-subtitle clause and omits negative_prompt;
    //     on LTX-2.5 automatically adds anti-subtitle negative_prompt!
    const h3Vid = await runTool({
      id: 'cu7',
      name: 'generate_video',
      input: { path: 'video/chat/clips/shot2.mp4', shot: '2', start_image: 'video/chat/frames/shot2-start.png', prompt: 'Close-up of Sue speaking immediately with subtle head tilt', say: 'Fourteen thousand people?', voice: 'Sue' },
    }, ctx);
    expect(h3Vid.isError).toBe(false);
    expect(String(postedVideos[0]!.prompt)).toContain('no subtitles, no captions, no on-screen text');
    expect(postedVideos[0]!.negative_prompt).toBeUndefined();

    const ltxVid = await runTool({
      id: 'cu8',
      name: 'generate_video',
      input: { path: 'video/chat/clips/shot2-ltx.mp4', model: 'ltx-2.5', shot: '2', start_image: 'video/chat/frames/shot2-start.png', prompt: 'Close-up of Sue speaking immediately', say: 'Fourteen thousand people?', voice: 'Sue' },
    }, ctx);
    expect(ltxVid.isError).toBe(false);
    expect(String(postedVideos[1]!.negative_prompt)).toContain('subtitles');
    expect(String(postedVideos[1]!.negative_prompt)).toContain('captions');
  });

  it('programmatically inspects character reference sheets (white backdrop, subject, margins) and enforces recreate before proceeding', async () => {
    const makeRgba = (w: number, h: number, bg: [number, number, number]) => {
      const buf = new Uint8ClampedArray(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        buf[i * 4] = bg[0];
        buf[i * 4 + 1] = bg[1];
        buf[i * 4 + 2] = bg[2];
        buf[i * 4 + 3] = 255;
      }
      return buf;
    };
    const fillBox = (buf: Uint8ClampedArray, w: number, x0: number, y0: number, x1: number, y1: number, col: [number, number, number]) => {
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const o = (y * w + x) * 4;
          buf[o] = col[0];
          buf[o + 1] = col[1];
          buf[o + 2] = col[2];
          buf[o + 3] = 255;
        }
      }
    };

    // 1. Clean centered character on pure white background -> PASS!
    const clean = makeRgba(64, 64, [255, 255, 255]);
    fillBox(clean, 64, 20, 10, 44, 54, [40, 80, 160]);
    const cleanRep = analyzeCharacterSheetPixels(clean, 64, 64);
    expect(cleanRep.pass).toBe(true);
    expect(cleanRep.borderCleanRatio).toBe(1);
    expect(cleanRep.subjectCoverage).toBeGreaterThan(0.2);

    // 2. Cluttered dark/colored room background -> FAIL!
    const cluttered = makeRgba(64, 64, [70, 55, 45]);
    fillBox(cluttered, 64, 20, 10, 44, 54, [200, 50, 40]);
    const clutRep = analyzeCharacterSheetPixels(cluttered, 64, 64);
    expect(clutRep.pass).toBe(false);
    expect(clutRep.issues.some((s) => s.includes('not plain white'))).toBe(true);

    // 3. Blank white image with no character -> FAIL!
    const blank = makeRgba(64, 64, [255, 255, 255]);
    const blankRep = analyzeCharacterSheetPixels(blank, 64, 64);
    expect(blankRep.pass).toBe(false);
    expect(blankRep.issues.some((s) => s.includes('blank'))).toBe(true);

    // 4. Character head severely clipped at top frame edge -> FAIL!
    const clipped = makeRgba(64, 64, [255, 255, 255]);
    fillBox(clipped, 64, 18, 0, 46, 52, [40, 80, 160]);
    const clipRep = analyzeCharacterSheetPixels(clipped, 64, 64);
    expect(clipRep.pass).toBe(false);
    expect(clipRep.issues.some((s) => s.includes('clipped against the top'))).toBe(true);

    // 5. On text-only models, a character ref marked `redo` blocks creating other images until recreated at the same path!
    const vfs = new Vfs();
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2]);
    vfs.writeFile('/video/c/script.md', '# Cast\n## Characters\n- **Bob**: blue hat\n## Scene 1\n### Shot 1 (scene 1, 4s)\nStart frame: Bob waves.\n### Shot 2 (scene 1, 4s)\nStart frame: Bob nods.\n', { parents: true });
    vfs.writeFile('/video/c/refs/bob-ref.png', fakePng, { parents: true });
    // Compute exact hash by writing via generate_image first or matching existing hash via review helper:
    const { contentHash } = await import('../../src/agent/review');
    vfs.writeFile('/.oaiy/reviews.json', JSON.stringify({
      'video/c/refs/bob-ref.png': { hash: contentHash(fakePng), verdict: 'redo', redos: 1, kind: 'character', notes: 'background is not plain white' },
    }), { parents: true });
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: 'dirty-moss-v2-8step' }), { status: 200 })));
    const ctx: ToolContext = { vfs, reads: new Map(), images: false, media: () => SPLIT_MEDIA, net: new NetGate() } as unknown as ToolContext;

    const blockedOther = await runTool({
      id: 'cr1',
      name: 'generate_image',
      input: { path: 'video/c/frames/scene1-bg.png', frame: 'background', scene: '1', prompt: 'Empty room, no people' },
    }, ctx);
    expect(blockedOther.isError).toBe(true);
    expect(blockedOther.content).toContain('/video/c/refs/bob-ref.png failed its character reference review');

    // Recreating Bob at the SAME path is allowed and clears the redo gate!
    const recreatedBob = await runTool({
      id: 'cr2',
      name: 'generate_image',
      input: { path: 'video/c/refs/bob-ref.png', frame: 'character', prompt: 'Bob full body on pure solid white #FFFFFF background' },
    }, ctx);
    expect(recreatedBob.isError).toBe(false);
    expect(recreatedBob.content).toContain('recreate /video/c/refs/bob-ref.png');
  });
});
