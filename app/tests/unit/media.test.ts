import { afterEach, describe, expect, it, vi } from 'vitest';
import { NetGate } from '../../src/gate/netgate';
import { EMPTY_MEDIA, createVoice, defaultImageEditModel, discoverOaiy, generate3dModel, generateImage, generateMusic, generateSoundEffect, generateSpeech, generateVideo, mediaAbilities, mediaBase, mediaReady, mergeDiscovered, readDiscovery, speechModelFor } from '../../src/agent/media';
import { mediaDefaultsNote, mediaTools, runTool, type ToolContext } from '../../src/agent/tools';
import { Vfs } from '../../src/vfs/vfs';

// oaiy-studio's discovery document, as it answers /v1/discovery (trimmed).
const DOC = {
  service: 'oaiy-studio',
  version: '0.1.0',
  base_url: 'http://127.0.0.1:8080',
  openai_base_url: 'http://127.0.0.1:8080/v1',
  auth: { type: 'none', required: false, header: 'Authorization: Bearer <key>' },
  endpoints: [
    { name: 'chat', method: 'POST', path: '/v1/chat/completions', url: 'http://127.0.0.1:8080/v1/chat/completions', spec: 'openai' },
    { name: 'images', method: 'POST', path: '/v1/images/generations', url: 'http://127.0.0.1:8080/v1/images/generations', spec: 'openai' },
    { name: 'edits', method: 'POST', path: '/v1/images/edits', url: 'http://127.0.0.1:8080/v1/images/edits', spec: 'openai' },
    { name: 'videos', method: 'POST', path: '/v1/videos', url: 'http://127.0.0.1:8080/v1/videos', spec: 'openai' },
    { name: 'speech', method: 'POST', path: '/v1/audio/speech', url: 'http://127.0.0.1:8080/v1/audio/speech', spec: 'openai' },
    { name: 'voices', method: 'GET', path: '/v1/audio/voices', url: 'http://127.0.0.1:8080/v1/audio/voices', spec: 'openai' },
    { name: 'music', method: 'POST', path: '/v1/audio/music', url: 'http://127.0.0.1:8080/v1/audio/music', spec: 'openai' },
    { name: 'sound', method: 'POST', path: '/v1/audio/sound_effects', url: 'http://127.0.0.1:8080/v1/audio/sound_effects', spec: 'openai' },
    { name: 'model3d', method: 'POST', path: '/v1/3d/models', url: 'http://127.0.0.1:8080/v1/3d/models', spec: 'openai', models: ['pixal3d'] },
    { name: 'background', method: 'POST', path: '/v1/images/background_removal', url: 'http://127.0.0.1:8080/v1/images/background_removal', spec: 'openai', models: ['birefnet'] },
    { name: 'upscale', method: 'POST', path: '/v1/images/upscale', url: 'http://127.0.0.1:8080/v1/images/upscale', spec: 'openai', models: ['real-esrgan-x4plus'] },
  ],
  models: {
    llm: [{ id: 'qwen3.8-27b', default: true, loaded: false, vision: false }, { id: 'qwen3.5-9b', default: false }],
    image: [
      { id: 'qwen-image-turbo-q4', default: true, architecture: 'qwen-image', edits: true, max_references: 3, size_step: 32, default_size: '1024x1024', negative_prompt: false },
      { id: 'sdxl-base', default: false, architecture: 'sdxl', edits: false, max_references: 0, size_step: 64, default_size: '1024x1024', negative_prompt: true },
    ],
    video: [{ id: 'ltx-2.3', default: true, family: 'ltx-2.3', fps: 24, max_frames: 121, max_seconds: 5, max_side: 1024, start_image: true }],
    speech: [{ id: 'qwen3-tts', default: true, engine: 'qwen3-tts', license: 'apache-2.0', described_voices: true, saved_voices: true, sample_rate: 24000 }],
    music: [{ id: 'minimax-music3', default: true, max_seconds: 360, sample_rate: 44100, channels: 2 }],
    sound: [{ id: 'moss-soundeffect', default: true, max_seconds: 30, sample_rate: 48000, channels: 1 }],
    model3d: [{ id: 'pixal3d', default: true, format: 'glb', resolutions: [1024, 1536], faces: 200000, input: 'a picture of one object on a plain or transparent background', ready: true, license: "MIT (Pixal3D); DINOv3 under Meta's DINOv3 License" }],
    background: [{ id: 'birefnet', default: true, format: 'png', ready: true, license: 'MIT' }],
    upscale: [{ id: 'real-esrgan-x4plus', default: true, format: 'png', scales: [2, 4], max_pixels: 4194304, ready: true, license: 'BSD-3-Clause' }],
  },
  defaults: { llm: 'qwen3.8-27b', image: 'qwen-image-turbo-q4', video: 'ltx-2.3', speech: 'qwen3-tts', music: 'minimax-music3', sound: 'moss-soundeffect', model3d: 'pixal3d' },
  voices: { saved: [{ id: 'Narrator', name: 'Narrator', description: 'A deep, calm male narrator', language: 'english' }], openai_names: ['alloy', 'onyx'] },
  llm: { state: 'stopped', context_tokens: 32768, starts_on_demand: true },
};

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

afterEach(() => vi.unstubAllGlobals());

describe('OAIY discovery', () => {
  it('reads models, capabilities, defaults, endpoints and the chat side', () => {
    const found = readDiscovery(DOC, 'http://127.0.0.1:8080');
    expect(found.media.baseUrl).toBe('http://127.0.0.1:8080/v1');
    expect(found.media.endpoints?.videos).toBe('http://127.0.0.1:8080/v1/videos');
    expect(found.media.imageModel).toBe('qwen-image-turbo-q4');
    expect(found.media.videoModel).toBe('ltx-2.3');
    expect(found.media.imageModels[1]).toMatchObject({ id: 'sdxl-base', edits: false, sizeStep: 64, negativePrompt: true });
    expect(found.media.videoModels[0]).toMatchObject({ maxSeconds: 5, maxSide: 1024, startImage: true, fps: 24 });
    expect(found.llm).toEqual({
      base: 'http://127.0.0.1:8080/v1',
      models: ['qwen3.8-27b', 'qwen3.5-9b'],
      default: 'qwen3.8-27b',
      contextTokens: 32768,
      details: [{ id: 'qwen3.8-27b', default: true, loaded: false, egpu: false, vision: false }, { id: 'qwen3.5-9b', default: false, loaded: false, egpu: false }],
      // an OAIY from before the eGPU was said: none
      egpu: { available: false, enabled: false, engine: undefined, state: undefined, model: undefined },
    });
    expect(mediaReady(found.media)).toEqual({ image: true, video: true, speech: true, music: true, sound: true, model3d: true, background: true, upscale: true });
    expect(mediaAbilities(found.media)).toBe('images, video, speech, music, sound effects, 3D models, background removal and upscaling');
    expect(found.media.upscaleModels?.[0]).toMatchObject({ id: 'real-esrgan-x4plus', scales: [2, 4], maxPixels: 4194304 });
    expect(found.media.endpoints?.background).toBe('http://127.0.0.1:8080/v1/images/background_removal');
    expect(found.media.model3dModel).toBe('pixal3d');
    expect(found.media.model3dModels?.[0]).toMatchObject({ id: 'pixal3d', resolutions: [1024, 1536], faces: 200000, ready: true });
    expect(found.media.endpoints?.model3d).toBe('http://127.0.0.1:8080/v1/3d/models');
    expect(found.media.soundModel).toBe('moss-soundeffect');
    expect(found.media.soundModels?.[0]).toMatchObject({ id: 'moss-soundeffect', maxSeconds: 30, sampleRate: 48000 });
    expect(found.media.endpoints?.sound).toBe('http://127.0.0.1:8080/v1/audio/sound_effects');
    expect(found.media.speechModel).toBe('qwen3-tts');
    expect(found.media.musicModels?.[0]).toMatchObject({ id: 'minimax-music3', maxSeconds: 360 });
    expect(found.media.voices).toEqual([{ name: 'Narrator', description: 'A deep, calm male narrator', language: 'english' }]);
    expect(found.media.openaiVoices).toEqual(['alloy', 'onyx']);
    expect(found.media.endpoints?.music).toBe('http://127.0.0.1:8080/v1/audio/music');
  });

  it("reads which model is on a Mac's eGPU, and how its loading goes", () => {
    const doc = {
      ...DOC,
      models: { ...DOC.models, llm: [{ id: 'qwen3.8-27b', default: true, loaded: false, egpu: true }, { id: 'qwen3.5-9b', default: false, loaded: true }] },
      egpu: { available: true, enabled: true, engine: 'webgpu', state: 'starting', model: 'qwen3.8-27b', models: ['qwen3.8-27b'] },
    };
    const found = readDiscovery(doc, 'http://127.0.0.1:8080');
    expect(found.llm.details).toEqual([{ id: 'qwen3.8-27b', default: true, loaded: false, egpu: true }, { id: 'qwen3.5-9b', default: false, loaded: true, egpu: false }]);
    expect(found.llm.egpu).toEqual({ available: true, enabled: true, engine: 'webgpu', state: 'starting', model: 'qwen3.8-27b' });
    // A computer with no eGPU to offer says only that.
    expect(readDiscovery({ ...DOC, egpu: { available: false } }, 'http://127.0.0.1:8080').llm.egpu).toMatchObject({ available: false, enabled: false });
  });

  it('follows engine defaults unless pinned, and drops a pin once the model disappears', () => {
    const found = readDiscovery(DOC, 'http://127.0.0.1:8080').media;
    // Unpinned (including legacy settings without pinnedModels): adopts the engine's new default even when the old model still exists.
    const followed = mergeDiscovered({ ...found, apiKey: 'k', imageModel: 'sdxl-base', videoModel: 'gone', model3dModel: 'gone too' }, found);
    expect(followed.apiKey).toBe('k');
    expect(followed.imageModel).toBe('qwen-image-turbo-q4');
    expect(followed.videoModel).toBe('ltx-2.3');
    expect(followed.model3dModel).toBe('pixal3d');
    expect(followed.pinnedModels).toBeUndefined();

    // Explicitly pinned in Agent Settings: kept while still listed, cleared if removed.
    const pinned = mergeDiscovered(
      { ...found, apiKey: 'k', imageModel: 'sdxl-base', videoModel: 'gone', pinnedModels: { image: true, video: true } },
      found,
    );
    expect(pinned.imageModel).toBe('sdxl-base');
    expect(pinned.videoModel).toBe('ltx-2.3');
    expect(pinned.pinnedModels).toEqual({ image: true });

    // Changing the engine's default updates unpinned kinds immediately while preserving pinned ones.
    const switchedDoc = {
      ...DOC,
      defaults: { ...DOC.defaults, image: 'sdxl-base' },
      models: {
        ...DOC.models,
        image: DOC.models.image.map((m) => ({ ...m, default: m.id === 'sdxl-base' })),
      },
    };
    const switched = readDiscovery(switchedDoc, 'http://127.0.0.1:8080').media;
    expect(mergeDiscovered(followed, switched).imageModel).toBe('sdxl-base');
  });

  it('says why when OAIY will not answer this page, needs a key, or is not there', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json({ error: { message: 'requests from http://x are not allowed; add it to gateway.cors_origins, or set an API key' } }, 403)));
    const forbidden = await discoverOaiy('127.0.0.1:8080');
    expect(forbidden.state).toBe('forbidden');
    expect(forbidden.state !== 'found' && forbidden.message).toContain('gateway.cors_origins');

    vi.stubGlobal('fetch', vi.fn(async () => json({ service: 'oaiy-studio', auth: { required: true }, note: 'send the API key' })));
    expect((await discoverOaiy('http://127.0.0.1:8080')).state).toBe('needs-key');

    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    expect((await discoverOaiy()).state).toBe('absent');
  });

  it('falls back to /.well-known/oaiy.json when the discovery route moved', async () => {
    const seen: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      seen.push(url);
      return url.endsWith('/v1/discovery') ? json({ error: { message: 'no route' } }, 404) : json(DOC);
    }));
    const found = await discoverOaiy('http://localhost:8080/v1');
    expect(found.state).toBe('found');
    expect(seen).toEqual(['http://localhost:8080/v1/discovery', 'http://localhost:8080/.well-known/oaiy.json']);
  });
});

describe('media requests', () => {
  const media = readDiscovery(DOC, 'http://127.0.0.1:8080').media;

  it('normalizes addresses to the API base', () => {
    expect(mediaBase('127.0.0.1:8080')).toBe('http://127.0.0.1:8080/v1');
    expect(mediaBase('https://api.openai.com/v1/images/generations')).toBe('https://api.openai.com/v1');
  });

  it('generates an image as base64 PNG, with references as data URLs for OAIY', async () => {
    let sent: Record<string, unknown> = {};
    vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit) => {
      expect(url).toBe('http://127.0.0.1:8080/v1/images/generations');
      sent = JSON.parse(String(init.body));
      return json({ data: [{ b64_json: btoa('PNGDATA') }], size: '1024x1024', model: 'qwen-image-turbo-q4' });
    }));
    const result = await generateImage(media, { prompt: 'a fox', references: [{ bytes: new Uint8Array([1, 2, 3]), mime: 'image/png', name: 'a.png' }] });
    expect(sent).toMatchObject({ prompt: 'a fox', model: 'qwen-image-turbo-q4', response_format: 'b64_json', images: [{ image_url: 'data:image/png;base64,AQID' }] });
    expect(new TextDecoder().decode(result.images[0])).toBe('PNGDATA');
  });

  it('follows a video job to completion, reporting progress, and downloads it', async () => {
    const polls = [{ id: 'video_1', status: 'queued' }, { id: 'video_1', status: 'in_progress', progress: 40 }, { id: 'video_1', status: 'completed', progress: 100, seconds: '5', size: '768x512', model: 'ltx-2.3' }];
    let created: Record<string, unknown> = {};
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (init?.method === 'POST') {
        created = JSON.parse(String(init.body));
        return json(polls.shift());
      }
      if (url.endsWith('/content')) return new Response(new Uint8Array([0, 0, 0, 24]));
      return json(polls.shift());
    }));
    vi.useFakeTimers();
    const progress: string[] = [];
    const pending = generateVideo(media, { prompt: 'waves', seconds: 4, startImage: { bytes: new Uint8Array([9]), mime: 'image/png', name: 's.png' } }, (m) => progress.push(m));
    await vi.runAllTimersAsync();
    const result = await pending;
    vi.useRealTimers();
    expect(created).toMatchObject({ prompt: 'waves', model: 'ltx-2.3', seconds: '4', input_reference: { image_url: 'data:image/png;base64,CQ==' } });
    expect(progress).toEqual(['video queued, waiting for the GPU…', 'making the video: 40%', 'downloading the video…']);
    expect(result).toMatchObject({ id: 'video_1', seconds: '5', size: '768x512' });
    expect(result.bytes.byteLength).toBe(4);
  });

  it('sends an end frame, and speech for the lips to follow, or a soundtrack, never both', async () => {
    let created: Record<string, unknown> = {};
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.method === 'POST') {
        created = JSON.parse(String(init.body));
        return json({ id: 'v2', status: 'completed', seconds: '3', size: '768x512' });
      }
      return new Response(new Uint8Array([1]));
    }));
    const png = { bytes: new Uint8Array([7]), mime: 'image/png', name: 'a.png' };
    await generateVideo(media, { prompt: 'she smiles', startImage: png, endImage: png, speech: { input: 'Welcome back.', voice: 'Narrator' } }, () => {});
    expect(created).toMatchObject({ end_image: { image_url: 'data:image/png;base64,Bw==' }, speech: { input: 'Welcome back.', voice: 'Narrator' } });
    expect('seconds' in created).toBe(false);
    await generateVideo(media, { prompt: 'x', audio: { bytes: new Uint8Array([1, 2]), mime: 'audio/wav', name: 'line.wav' } }, () => {});
    expect(created.input_audio).toEqual({ data: 'AQI=', format: 'wav' });
    expect(created.transcript).toBeUndefined();
    await generateVideo(media, { prompt: 'x', audio: { bytes: new Uint8Array([1, 2]), mime: 'audio/wav', name: 'line.wav' }, transcript: 'That is the point.' }, () => {});
    expect(created.transcript).toBe('That is the point.');
    await expect(generateVideo(media, { prompt: 'x', audio: { bytes: new Uint8Array([1]), mime: 'audio/x', name: 'a.txt' } }, () => {})).rejects.toThrow('soundtrack');
    await expect(generateVideo(media, { prompt: 'x', speech: { input: 'hi' }, audio: { bytes: new Uint8Array([1]), mime: 'audio/wav', name: 'a.wav' } }, () => {})).rejects.toThrow('not both');
  });

  it('speaks through audio/speech and makes songs as jobs', async () => {
    const calls: Array<{ url: string; body?: Record<string, unknown> }> = [];
    let polls = 0;
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (url.endsWith('/audio/speech')) return new Response(new Uint8Array([73, 68, 51]), { headers: { 'content-type': 'audio/mpeg' } });
      if (url.endsWith('/audio/music')) return json({ id: 'song_1', status: 'queued' });
      if (url.endsWith('/song_1')) return json(++polls < 2 ? { id: 'song_1', status: 'in_progress', progress: 50 } : { id: 'song_1', status: 'completed', seconds: 30, model: 'minimax-music3' });
      if (url.includes('/song_1/content')) return new Response(new Uint8Array([1, 2, 3, 4]));
      return json({}, 404);
    }));
    const speech = await generateSpeech(media, { input: 'Hello.', voice: 'Narrator', format: 'wav' });
    expect(calls[0].body).toEqual({ input: 'Hello.', model: 'qwen3-tts', response_format: 'wav', voice: 'Narrator' });
    expect(speech.mime).toBe('audio/mpeg');
    vi.useFakeTimers();
    const progress: string[] = [];
    const pending = generateMusic(media, { prompt: 'lo-fi piano', instrumental: true, seconds: 30, format: 'mp3' }, (m) => progress.push(m));
    await vi.runAllTimersAsync();
    const song = await pending;
    vi.useRealTimers();
    expect(calls[1].body).toEqual({ prompt: 'lo-fi piano', model: 'minimax-music3', instrumental: true, duration: 30 });
    expect(calls[calls.length - 1].url).toBe('http://127.0.0.1:8080/v1/audio/music/song_1/content?format=mp3');
    expect(progress).toEqual(['song queued, waiting for the GPU…', 'making the song: 50%', 'downloading the song…']);
    expect(song).toMatchObject({ seconds: 30, model: 'minimax-music3' });
  });

  it('designs voices with the chosen speech model, and speaks a Breeze TTS 2 voice with Breeze', async () => {
    const doc = { ...DOC, models: { ...DOC.models, speech: [...DOC.models.speech, { id: 'breeze-tts-2', engine: 'breeze-tts-2', license: 'research and non-commercial', described_voices: true, saved_voices: true }] } };
    const both = readDiscovery(doc, 'http://127.0.0.1:8080').media;
    expect(both.speechModels?.[1]).toMatchObject({ id: 'breeze-tts-2', engine: 'breeze-tts-2', license: 'research and non-commercial' });
    const calls: Array<{ url: string; body?: Record<string, unknown> }> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (url.endsWith('/audio/voices')) return json({ name: 'Fox', description: 'sly' });
      return new Response(new Uint8Array([1]), { headers: { 'content-type': 'audio/wav' } });
    }));
    await createVoice({ ...both, speechModel: 'breeze-tts-2' }, { name: 'Fox', description: 'sly' });
    expect(calls[0].body).toMatchObject({ name: 'Fox', model: 'breeze-tts-2' });
    // A voice Breeze made (no speaker embedding) goes to Breeze though Qwen3-TTS is chosen; others stay.
    const fox = { oaiy_voice: 1, name: 'Fox', ref_text: 'hi', ref_codes: [[1]], speaker: [] };
    expect(speechModelFor(both, fox)).toBe('breeze-tts-2');
    expect(speechModelFor(both, { ...fox, speaker: [0.5] })).toBe('qwen3-tts');
    expect(speechModelFor(both, 'Narrator')).toBe('qwen3-tts');
    await generateSpeech(both, { input: 'Hello.', voice: fox });
    expect(calls[1].body).toMatchObject({ model: 'breeze-tts-2' });
    const [, , speech] = mediaTools(both);
    expect(speech.description).toContain('breeze-tts-2: Breeze TTS 2, research and non-commercial use only');
  });

  it('makes sound effects as jobs', async () => {
    const calls: Array<{ url: string; body?: Record<string, unknown> }> = [];
    let polls = 0;
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (url.endsWith('/audio/sound_effects')) return json({ id: 'sfx_1', status: 'queued' });
      if (url.endsWith('/sfx_1')) return json(++polls < 2 ? { id: 'sfx_1', status: 'in_progress', progress: 40 } : { id: 'sfx_1', status: 'completed', seconds: 4, model: 'moss-soundeffect' });
      if (url.includes('/sfx_1/content')) return new Response(new Uint8Array([1, 2, 3]));
      return json({}, 404);
    }));
    vi.useFakeTimers();
    const progress: string[] = [];
    const pending = generateSoundEffect(media, { prompt: 'rain on a tin roof', seconds: 4, seed: 2 }, (m) => progress.push(m));
    await vi.runAllTimersAsync();
    const effect = await pending;
    vi.useRealTimers();
    expect(calls[0]).toEqual({ url: 'http://127.0.0.1:8080/v1/audio/sound_effects', body: { prompt: 'rain on a tin roof', model: 'moss-soundeffect', seconds: 4, seed: 2 } });
    expect(calls[calls.length - 1].url).toBe('http://127.0.0.1:8080/v1/audio/sound_effects/sfx_1/content');
    expect(progress).toEqual(['sound effect queued, waiting for the GPU…', 'making the sound effect: 40%', 'downloading the sound…']);
    expect(effect).toMatchObject({ seconds: 4, model: 'moss-soundeffect', bytes: new Uint8Array([1, 2, 3]) });
  });

  it('makes 3D models as jobs from a picture, and downloads the model and the cut-out picture', async () => {
    const calls: Array<{ url: string; method?: string; body?: Record<string, unknown> }> = [];
    let polls = 0;
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, method: init?.method, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (url.endsWith('/3d/models')) return json({ id: 'm3d_1', object: 'model3d', status: 'queued', progress: 0 });
      if (url.endsWith('/m3d_1')) return json(++polls < 2 ? { id: 'm3d_1', status: 'in_progress', progress: 40, stage: 'shape' } : { id: 'm3d_1', status: 'completed', progress: 100, model: 'pixal3d', format: 'glb', faces: 200000, vertices: 100123, seconds_taken: 71.4, error: null });
      if (url.endsWith('/m3d_1/content')) return new Response(new Uint8Array([103, 108, 84, 70]), { headers: { 'content-type': 'model/gltf-binary' } });
      if (url.endsWith('/m3d_1/input')) return new Response(new Uint8Array([137, 80, 78, 71]), { headers: { 'content-type': 'image/png' } });
      return json({}, 404);
    }));
    vi.useFakeTimers();
    const progress: string[] = [];
    const pending = generate3dModel(media, { image: { bytes: new Uint8Array([1, 2, 3]), mime: 'image/png', name: 'lamp.png' }, faces: 50000, resolution: 1536, seed: 7 }, (m) => progress.push(m));
    await vi.runAllTimersAsync();
    const made = await pending;
    vi.useRealTimers();
    expect(calls[0]).toEqual({ url: 'http://127.0.0.1:8080/v1/3d/models', method: 'POST', body: { image: 'data:image/png;base64,AQID', model: 'pixal3d', resolution: 1536, faces: 50000, seed: 7 } });
    expect(calls.slice(-2).map((c) => c.url)).toEqual(['http://127.0.0.1:8080/v1/3d/models/m3d_1/content', 'http://127.0.0.1:8080/v1/3d/models/m3d_1/input']);
    expect(progress).toEqual(['3D model queued, waiting for the GPU…', 'making the 3D model: 40%', 'downloading the 3D model…']);
    expect(made).toMatchObject({ glb: new Uint8Array([103, 108, 84, 70]), cutout: new Uint8Array([137, 80, 78, 71]), faces: 200000, vertices: 100123, seconds: 71.4, model: 'pixal3d' });
  });

  it('saves a 3D model as .glb in the project with its cut-out picture beside it', async () => {
    const sent: Array<Record<string, unknown>> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (init?.method === 'POST') {
        sent.push(JSON.parse(String(init.body)));
        return json({ id: 'm3d_2', status: 'completed', model: 'pixal3d', faces: 20000, vertices: 10002, seconds_taken: 64, matte: 'birefnet', upscaled: [310, 1024] });
      }
      return new Response(new Uint8Array(url.endsWith('/content') ? 2_500_000 : 8));
    }));
    const vfs = new Vfs();
    vfs.writeFile('/art/lamp.png', new Uint8Array([9, 9]), { parents: true });
    vfs.writeFile('/art/lamp.gif', new Uint8Array([9]), { parents: true });
    const ctx: ToolContext = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, media: () => media };
    const made = await runTool({ id: '1', name: 'generate_3d_model', input: { image: 'art/lamp.png', path: 'assets/models/lamp.obj', faces: 20000, resolution: 2048 } }, ctx);
    expect(sent[0]).toMatchObject({ image: 'data:image/png;base64,CQk=', faces: 20000, resolution: 1536 });
    expect(made.files).toEqual(['assets/models/lamp.glb', 'assets/models/lamp.cutout.png']);
    expect(vfs.readBytes('/assets/models/lamp.glb').byteLength).toBe(2_500_000);
    expect(vfs.readBytes('/assets/models/lamp.cutout.png').byteLength).toBe(8);
    expect(made.content).toBe('Saved /assets/models/lamp.glb (20,000 faces, 10,002 vertices, 2.5 MB, made in 64 s), made with pixal3d, and beside it the object as the service cut it out (a PNG with a transparent background: its background removed, enlarged from 310 to 1024 px), /assets/models/lamp.cutout.png. Its front faces +Z, Y is up, and it fits a unit cube. Look at it with preview_screenshot (path: assets/models/lamp.glb) before using it.');
    const gif = await runTool({ id: '2', name: 'generate_3d_model', input: { image: 'art/lamp.gif', path: 'assets/models/lamp.glb' } }, ctx);
    expect(gif.isError && gif.content).toContain('png, jpg or webp');
  });

  it('removes a background and upscales a picture, saving PNGs', async () => {
    const sent: Array<{ url: string; body: Record<string, unknown> }> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      sent.push({ url, body: JSON.parse(String(init?.body)) });
      const upscale = url.endsWith('/upscale');
      return json({ created: 1, data: [{ b64_json: upscale ? 'AQIDBA==' : 'AQI=' }], width: upscale ? 800 : 200, height: upscale ? 600 : 150, model: upscale ? 'real-esrgan-x4plus' : 'birefnet', seconds_taken: 1.2 });
    }));
    const vfs = new Vfs();
    vfs.writeFile('/art/knight.jpg', new Uint8Array([9, 9]), { parents: true });
    const found = readDiscovery(DOC, 'http://127.0.0.1:8080').media;
    const ctx: ToolContext = { vfs, gate: new NetGate(), reads: new Map(), shell: { cwd: '/', env: {} }, media: () => found };
    const cut = await runTool({ id: '1', name: 'remove_background', input: { image: 'art/knight.jpg', path: 'sprites/knight' } }, ctx);
    expect(sent[0]).toEqual({ url: 'http://127.0.0.1:8080/v1/images/background_removal', body: { image: 'data:image/jpeg;base64,CQk=', response_format: 'b64_json' } });
    expect(cut.content).toBe('Saved /sprites/knight.png (200×150, 1 KB): /art/knight.jpg with its background removed (transparent) by birefnet. Look at it with view_image.');
    expect(Array.from(vfs.readBytes('/sprites/knight.png'))).toEqual([1, 2]);
    const up = await runTool({ id: '2', name: 'upscale_image', input: { image: 'art/knight.jpg', path: 'art/knight-big.png', scale: 2 } }, ctx);
    expect(sent[1]).toEqual({ url: 'http://127.0.0.1:8080/v1/images/upscale', body: { image: 'data:image/jpeg;base64,CQk=', scale: 2, response_format: 'b64_json' } });
    expect(up.content).toBe('Saved /art/knight-big.png (800×600, 1 KB): /art/knight.jpg made 2× larger with real-esrgan-x4plus. Look at it with view_image.');
    // Without the service's tools, the agent is told where they come from.
    const none = await runTool({ id: '3', name: 'upscale_image', input: { image: 'art/knight.jpg', path: 'x.png' } }, { ...ctx, media: () => ({ ...found, upscaleModels: [] }) });
    expect(none.isError && none.content).toContain('Real-ESRGAN');

    // upscale_video posts to /v1/videos/upscale, polls /v1/videos/{id}, downloads /content.
    vfs.writeFile('/clips/clip.mp4', new Uint8Array([0, 0, 0, 24]), { parents: true });
    const vsent: Array<{ url: string; method: string; body?: Record<string, unknown> }> = [];
    vi.stubGlobal('fetch', vi.fn(async (url: unknown, init?: RequestInit) => {
      const u = String(url);
      const method = init?.method ?? 'GET';
      vsent.push({ url: u, method, body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined });
      if (u.endsWith('/v1/videos/upscale') && method === 'POST') return json({ id: 'up1', status: 'queued', progress: 0 });
      if (u.endsWith('/v1/videos/up1') && method === 'GET') return json({ id: 'up1', status: 'completed', progress: 100, model: 'real-esrgan-x4plus', size: '1664x960', seconds: '2.3' });
      if (u.endsWith('/v1/videos/up1/content')) return new Response(new Uint8Array([9, 8, 7, 6]), { status: 200 });
      throw new Error(`unexpected fetch ${method} ${u}`);
    }));
    const vup = await runTool({ id: '4', name: 'upscale_video', input: { video: 'clips/clip.mp4', path: 'clips/clip@2x' } }, ctx);
    expect(vup.isError).toBe(false);
    expect(vsent[0]).toEqual({ url: 'http://127.0.0.1:8080/v1/videos/upscale', method: 'POST', body: { video: { data: 'AAAAGA==', format: 'mp4' }, scale: 2 } });
    expect(vup.content).toContain('Saved /clips/clip@2x.mp4 (1664x960,');
    expect(Array.from(vfs.readBytes('/clips/clip@2x.mp4'))).toEqual([9, 8, 7, 6]);
  });

  it('reports a failed job with the service\'s reason', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json({ id: 'v', status: 'failed', error: { code: 'generation_failed', message: 'out of memory' } })));
    await expect(generateVideo(media, { prompt: 'x' }, () => {})).rejects.toThrow('out of memory');
  });
});

describe('media tools', () => {
  it('are offered only when a service is set up, with the models described', () => {
    expect(mediaTools(EMPTY_MEDIA)).toEqual([]);
    const tools = mediaTools(readDiscovery(DOC, 'http://127.0.0.1:8080').media);
    expect(tools.map((t) => t.name)).toEqual(['generate_image', 'generate_video', 'generate_speech', 'create_voice', 'generate_music', 'generate_sound_effect', 'generate_3d_model', 'remove_background', 'upscale_image', 'upscale_video', 'review_frame', 'review_video']);
    expect(tools[8].description).toContain('Pictures up to 4 megapixels.');
    expect(tools[5].description).toContain('moss-soundeffect (default): up to 30 s');
    // A 3D model is made from a picture of the object alone, made first.
    expect(tools[6].description).toContain('first make a picture for it with generate_image of the object alone: the whole object in view and centred, on a plain white or grey background (or a transparent one), in soft even light, from a three-quarter view');
    expect(tools[6].description).not.toContain('enlarges');
    // A service that removes backgrounds and enlarges pictures takes any picture of the object.
    const helped = readDiscovery({ ...DOC, models: { ...DOC.models, model3d: [{ ...DOC.models.model3d[0], removes_background: true, upscales: true }] } }, 'http://127.0.0.1:8080').media;
    const described = mediaTools(helped).find((t) => t.name === 'generate_3d_model')!.description;
    expect(described).toContain('on any background (the service removes it; a plain one gives the cleanest edges)');
    expect(described).toContain('A small picture is fine: the service enlarges it first.');
    expect(tools[6].description).toContain('facing +Z');
    expect(tools[6].description).toContain('about a minute and a half');
    expect(tools[6].description).toContain('pixal3d (default): resolution 1024 or 1536, 200000 faces by default');
    expect(Object.keys((tools[6].parameters as { properties: Record<string, unknown> }).properties)).toEqual(['image', 'path', 'faces', 'resolution', 'seed']);
    expect(tools[2].description).toContain('Voices: Narrator, alloy, onyx. Saved: Narrator (A deep, calm male narrator).');
    expect(tools[4].description).toContain('minimax-music3 (default): up to 360 s');
    expect(Object.keys((tools[1].parameters as { properties: Record<string, unknown> }).properties)).toEqual(expect.arrayContaining(['end_image', 'audio', 'shot', 'save_last_frame', 'say', 'voice', 'soundtrack']));
    expect(tools[1].description).toContain('`start_image` only (no `end_image` needed!)');
    expect(tools[1].description).toContain('`start_image` + optional `end_image`');
    expect(tools[1].description).toContain('Only one person may be in the frame while someone speaks');
    expect(tools[1].description).toContain('Keep every clip to 5 seconds or less');
    expect(tools[1].description).toContain('chronological physical motion beats in order');
    expect(tools[1].description).toContain('make each clip from its shot in the script');
    expect(tools[1].description).toContain('Give negative_prompt with what must not appear');
    expect(Object.keys((tools[1].parameters as { properties: Record<string, unknown> }).properties)).toContain('negative_prompt');
    expect(tools[0].description).toContain('each recurring character (only them, full length, facing the camera, neutral expression, on a blank white background)');
    expect(tools[0].description).toContain('A reference image is never used as a picture of the story itself.');
    expect(tools[0].description).toContain('from a picture the user attached (in uploads/), a cartoon of them say, give that picture as reference_images');
    expect(tools[1].description).toContain("from the scene's background (the place with no people in it) and the reference images of the characters and props in it");
    expect(tools[1].description).toContain("never give a character's blank-white reference image itself as a frame.");
    // Continuous shots reuse the exact last frame via save_last_frame or video_frames (last: true).
    expect(tools[1].description).toContain('`video_frames` with `last: true` and `save_as`');
    expect(tools[1].description).toContain('save_last_frame');
    expect(tools[1].description).toContain('review_video');
    expect(tools[1].description).toContain('Whether a clip is a cut or continues the one before is your choice, clip by clip');
    expect(tools[1].description).toMatch(/saved voice \(create_voice.*generate_speech in that character's saved voice.*`soundtrack`/);
    expect(tools[2].description).toContain('give the file to generate_video as `soundtrack`');
    // A model with lip-synced speech: `say` in the saved voice, not a soundtrack.
    const synced = readDiscovery(DOC, 'http://127.0.0.1:8080').media;
    synced.videoModels = synced.videoModels.map((m) => ({ ...m, lipSync: true }));
    const [, video, speech] = mediaTools(synced);
    expect(video.description).toContain('give `say` (the line) and `voice` (their saved voice)');
    expect(video.description).toContain('lip-synced speech');
    expect(speech.description).toContain('as `say` with the saved `voice` instead');
    expect(tools[0].description).toContain('qwen-image-turbo-q4 (default): default size 1024x1024, sides in steps of 32, edits: up to 3 reference images');
    expect(tools[0].description).toContain('sdxl-base: default size 1024x1024, sides in steps of 64, no edits, takes negative_prompt');
    expect(tools[1].description).toContain('ltx-2.3 (default): up to 5 s, 24 fps, longest side up to 1024 px, can animate a start_image');
    expect(tools[0].description).not.toContain('For Ming-Image design models:');
  });

  it('adds Ming-Image prompting, RGBA, and 2K size guidance only when a ming-image model is available', () => {
    const mingDoc = {
      ...DOC,
      defaults: { ...DOC.defaults, image: 'ming-image-0.2-design' },
      models: {
        ...DOC.models,
        image: [
          {
            id: 'ming-image-0.2-design',
            default: true,
            architecture: 'ming-image',
            edits: true,
            max_references: 4,
            size_step: 16,
            default_size: '1024x1024',
            negative_prompt: false,
          },
        ],
      },
    };
    const tools = mediaTools(readDiscovery(mingDoc, 'http://127.0.0.1:8080').media);
    const imgDesc = tools.find((t) => t.name === 'generate_image')!.description;
    expect(imgDesc).toContain('For Ming-Image design models:');
    expect(imgDesc).toContain('Render all text exactly as written. Do not invent additional copy.');
    expect(imgDesc).toContain('canvas_settings');
    expect(imgDesc).toContain('native 4-channel RGBA PNGs');
    expect(imgDesc).toContain('2048x2048, 2560x1440');
    expect(imgDesc).toContain('Omit negative_prompt for Ming-Image.');
    expect(imgDesc).toContain('ming-image-0.2-design (default): design & typography, native RGBA, 2K buckets up to 2048x2048 / 2560x1440, default size 1024x1024, sides in steps of 16, edits: up to 4 reference images');
  });

  it('orders the active default model first in enum and description and tells the agent to omit model by default', () => {
    const customDoc = {
      ...DOC,
      defaults: { ...DOC.defaults, image: 'moss-image-8step', video: 'minimax-h3-turbo-4step' },
      models: {
        ...DOC.models,
        image: [
          { id: 'qwen-image', default: false, architecture: 'qwen-image', edits: true, max_references: 3, size_step: 32, default_size: '1024x1024', negative_prompt: false },
          { id: 'ming-image-0.2-design', default: false, architecture: 'ming-image', edits: true, max_references: 4, size_step: 16, default_size: '1024x1024', negative_prompt: false },
          { id: 'moss-image-8step', default: true, architecture: 'moss-image', edits: false, max_references: 0, size_step: 16, default_size: '1024x1024', negative_prompt: false },
        ],
        video: [
          { id: 'ltx-2.5', default: false, family: 'ltx-2.5', fps: 24, max_seconds: 5, max_side: 1024, start_image: true, lip_sync: false },
          { id: 'minimax-h3-turbo-4step', default: true, family: 'minimax-h3', fps: 24, max_seconds: 15.79, max_side: 1920, start_image: true, lip_sync: false },
        ],
      },
    };
    const tools = mediaTools(readDiscovery(customDoc, 'http://127.0.0.1:8080').media);
    const img = tools.find((t) => t.name === 'generate_image')!;
    const imgModelProp = (img.parameters as { properties: { model: { enum: string[]; description: string } } }).properties.model;
    expect(imgModelProp.enum).toEqual(['moss-image-8step', 'qwen-image', 'ming-image-0.2-design']);
    expect(imgModelProp.description).toContain('moss-image-8step');
    expect(imgModelProp.description).toContain('Omit to use the user\'s default');
    expect(imgModelProp.description).toContain('reference_images');
    expect(img.description).toContain('Default model: moss-image-8step');
    expect(img.description).toContain('Models: moss-image-8step (default)');

    const vid = tools.find((t) => t.name === 'generate_video')!;
    const vidModelProp = (vid.parameters as { properties: { model: { enum: string[]; description: string } } }).properties.model;
    expect(vidModelProp.enum).toEqual(['minimax-h3-turbo-4step', 'ltx-2.5']);
    expect(vidModelProp.description).toContain('minimax-h3-turbo-4step');
    expect(vid.description).toContain('Default model: minimax-h3-turbo-4step');
    expect(vid.description).toContain('Models: minimax-h3-turbo-4step (default)');
  });

  it('advertises end_image on MiniMax-H3 and forwards first_frame/last_frame aliases with explicit frame notes', async () => {
    const h3Doc = {
      ...DOC,
      defaults: { ...DOC.defaults, video: 'minimax-h3-turbo-4step' },
      models: {
        ...DOC.models,
        video: [
          { id: 'minimax-h3-turbo-4step', default: true, family: 'minimax-h3', fps: 24, max_seconds: 15.79, max_side: 1920, start_image: true, end_image: true, lip_sync: false },
        ],
      },
    };
    const media = readDiscovery(h3Doc, 'http://127.0.0.1:8080').media;
    expect(media.videoModels[0]?.endImage).toBe(true);
    const vid = mediaTools(media).find((t) => t.name === 'generate_video')!;
    expect(vid.description).toContain('supports start_image and end_image');
    expect(vid.description).toContain('FL2VA keyframing');

    const vfs = new Vfs();
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    vfs.writeFile('/frames/a.png', png, { parents: true });
    vfs.writeFile('/frames/b.png', png, { parents: true });
    let postedBody: Record<string, unknown> | undefined;
    vi.stubGlobal('fetch', vi.fn(async (url: string | URL, init?: RequestInit) => {
      const s = String(url);
      if (s.endsWith('/v1/videos') && init?.method === 'POST') {
        postedBody = JSON.parse(String(init.body));
        return new Response(JSON.stringify({ id: 'video_1', status: 'completed', model: 'minimax-h3-turbo-4step', seconds: '2.3', size: '832x480' }), { status: 200 });
      }
      if (s.endsWith('/v1/videos/video_1/content')) {
        return new Response(new Uint8Array([0, 0, 0, 0x18]), { status: 200 });
      }
      return new Response('not found', { status: 404 });
    }));
    const ctx: ToolContext = { vfs, media: () => media, net: new NetGate() } as unknown as ToolContext;
    const res = await runTool({
      id: 'vid_alias_1',
      name: 'generate_video',
      input: {
        prompt: 'Fox walks across the snow onto the log.',
        path: 'clips/shot1.mp4',
        first_frame: 'frames/a.png',
        last_frame: 'frames/b.png',
      },
    }, ctx);
    expect(res.isError).toBe(false);
    expect(postedBody?.input_reference).toMatchObject({ image_url: expect.stringMatching(/^data:image\/png;base64,/) });
    expect(postedBody?.end_image).toMatchObject({ image_url: expect.stringMatching(/^data:image\/png;base64,/) });
    expect(res.content).toContain('(start: /frames/a.png, end: /frames/b.png)');

    // Optional audio: false forwards silent flag, omits end_image cleanly, and refuses audio: false alongside say.
    const silent = await runTool({
      id: 'vid_silent_1',
      name: 'generate_video',
      input: {
        prompt: 'Deadpan stare with a slow blink.',
        path: 'clips/shot2.mp4',
        start_image: 'frames/a.png',
        audio: false,
      },
    }, ctx);
    expect(silent.isError).toBe(false);
    expect(postedBody?.audio).toBe(false);
    expect(postedBody?.end_image).toBeUndefined();
    expect(silent.content).toContain('silent');
    expect(silent.content).toContain('(start: /frames/a.png, no end frame)');

    const badSilent = await runTool({
      id: 'vid_silent_bad',
      name: 'generate_video',
      input: { prompt: 'Talks.', path: 'clips/shot3.mp4', say: 'Hello', audio: false },
    }, ctx);
    expect(badSilent.isError).toBe(true);
    expect(badSilent.content).toContain('audio: false');
  });

  it('strongly recommends default models, suppresses non-default prompt essays, normalizes placeholder model names, and gently notes unnecessary overrides', async () => {
    const customDoc = {
      ...DOC,
      defaults: { ...DOC.defaults, image: 'moss-image-8step', video: 'ltx-2.5' },
      models: {
        ...DOC.models,
        image: [
          { id: 'ming-image-0.2-design', default: false, architecture: 'ming-image', edits: true, max_references: 4, size_step: 16, default_size: '1024x1024', negative_prompt: false },
          { id: 'minimax-h3-image', default: false, architecture: 'minimax-h3-image', edits: true, max_references: 16, size_step: 32, default_size: '1024x1024', negative_prompt: false },
          { id: 'moss-image-8step', default: true, architecture: 'moss-image', edits: false, max_references: 0, size_step: 16, default_size: '1024x1024', negative_prompt: false },
        ],
        video: [
          { id: 'minimax-h3', default: false, family: 'minimax-h3', fps: 24, max_seconds: 15.79, max_side: 1920, start_image: true, end_image: true, lip_sync: true },
          { id: 'ltx-2.5', default: true, family: 'ltx-2.5', fps: 24, max_seconds: 5, max_side: 1024, start_image: true, end_image: true, lip_sync: true },
        ],
      },
    };
    const media = readDiscovery(customDoc, 'http://127.0.0.1:8080').media;
    const tools = mediaTools(media);
    const img = tools.find((t) => t.name === 'generate_image')!;
    const imgModelProp = (img.parameters as { properties: { model: { default?: string; enum: string[] } } }).properties.model;
    expect(imgModelProp.default).toBe('moss-image-8step');
    expect(img.description).toContain('Strongly recommended default model: moss-image-8step');
    expect(img.description).not.toContain('For Ming-Image design models:');
    expect(img.description).not.toContain('For MiniMax-H3-Image models');
    expect(img.description).not.toContain('design & typography, native RGBA');
    expect(img.description).toContain('Other installed models (non-default');

    const vid = tools.find((t) => t.name === 'generate_video')!;
    const vidModelProp = (vid.parameters as { properties: { model: { default?: string; enum: string[] } } }).properties.model;
    expect(vidModelProp.default).toBe('ltx-2.5');
    expect(vid.description).toContain('Strongly recommended default model: ltx-2.5');
    expect(vid.description).not.toContain('For MiniMax-H3 video models:');
    expect(vid.description).not.toContain('native synchronized 32 kHz stereo audio');

    const summary = mediaDefaultsNote(media);
    expect(summary).toContain('image: moss-image-8step');
    expect(summary).toContain('video: ltx-2.5');

    const vfs = new Vfs();
    const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    vfs.writeFile('/ref.png', png, { parents: true });
    const postedModels: Array<unknown> = [];
    vi.stubGlobal('fetch', vi.fn(async (_url: string | URL, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? '{}'));
      postedModels.push(body.model);
      return new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: body.model }), { status: 200 });
    }));
    const ctx: ToolContext = { vfs, media: () => media, net: new NetGate() } as unknown as ToolContext;

    // Placeholder "default" / "auto" resolves to configured default with no warning note.
    const rDef = await runTool({ id: 'i1', name: 'generate_image', input: { prompt: 'fox', path: 'a.png', model: 'default' } }, ctx);
    expect(rDef.isError).toBe(false);
    expect(postedModels[0]).toBe('moss-image-8step');
    expect(rDef.content).not.toContain('configured default');

    // Explicit non-default without reference_images includes gentle reminder.
    const rOther = await runTool({ id: 'i2', name: 'generate_image', input: { prompt: 'fox', path: 'b.png', model: 'ming-image-0.2-design' } }, ctx);
    expect(rOther.isError).toBe(false);
    expect(postedModels[1]).toBe('ming-image-0.2-design');
    expect(rOther.content).toContain("user's configured default image model is moss-image-8step");

    // Non-default chosen for reference_images editing (when default lacks edits) does not nag.
    const rEdit = await runTool({ id: 'i3', name: 'generate_image', input: { prompt: 'recolor', path: 'c.png', model: 'ming-image-0.2-design', reference_images: ['ref.png'] } }, ctx);
    expect(rEdit.isError).toBe(false);
    expect(rEdit.content).not.toContain('configured default');
  });

  it('supports separate text-to-image and image editing defaults with automatic routing and scripted ref checks', async () => {
    const splitDoc = {
      ...DOC,
      defaults: { ...DOC.defaults, image: 'moss-image-8step', image_edit: 'qwen-image-2.1' },
      models: {
        ...DOC.models,
        image: [
          { id: 'moss-image-8step', default: true, edit_default: false, architecture: 'moss-image', edits: false, max_references: 0, size_step: 16, default_size: '1024x1024', negative_prompt: false },
          { id: 'qwen-image-2.1', default: false, edit_default: true, architecture: 'qwen-image', edits: true, max_references: 3, size_step: 32, default_size: '1024x1024', negative_prompt: false },
          { id: 'flux-3-klein', default: false, edit_default: false, architecture: 'flux3-klein', edits: true, max_references: 10, size_step: 16, default_size: '1024x1024', negative_prompt: false },
        ],
      },
    };
    const found = readDiscovery(splitDoc, 'http://127.0.0.1:8080').media;
    expect(found.imageModel).toBe('moss-image-8step');
    expect(found.imageEditModel).toBe('qwen-image-2.1');
    expect(defaultImageEditModel(found)).toBe('qwen-image-2.1');

    // mergeDiscovered keeps pinned editable imageEditModel, follows engine otherwise, and rejects T2I-only pins.
    const pinnedEdit = mergeDiscovered({ ...found, imageEditModel: 'flux-3-klein', pinnedModels: { imageEdit: true } }, found);
    expect(pinnedEdit.imageEditModel).toBe('flux-3-klein');
    expect(pinnedEdit.pinnedModels?.imageEdit).toBe(true);
    const badPin = mergeDiscovered({ ...found, imageEditModel: 'moss-image-8step', pinnedModels: { imageEdit: true } }, found);
    expect(badPin.imageEditModel).toBe('qwen-image-2.1');
    expect(badPin.pinnedModels?.imageEdit).toBeUndefined();

    // Tool description & defaults note advertise both defaults and include Qwen-Image editing guidance.
    expect(mediaDefaultsNote(found)).toContain('image: moss-image-8step, image editing: qwen-image-2.1');
    const imgTool = mediaTools(found).find((t) => t.name === 'generate_image')!;
    expect(imgTool.description).toContain('moss-image-8step for text-to-image, and qwen-image-2.1 for image editing');
    expect(imgTool.description).toContain('For Qwen-Image editing (up to 3 reference_images)');
    expect(imgTool.description).toContain('moss-image-8step (default)');
    expect(imgTool.description).toContain('qwen-image-2.1 (edit default)');

    const vfs = new Vfs();
    vfs.writeFile('/video/s/script.md', [
      '# Sketch',
      '## Characters',
      'Sue: sharp blazer, messy bun.',
      '## Scene 1',
      '### Shot 1 (scene 1, 4s)',
      'Start frame: Sue waves.',
      '### Shot 2 (scene 1, 4s)',
      'Start frame: Sue frowns.',
    ].join('\n'), { parents: true });
    const posted: Array<{ model: string; hasRefs: boolean }> = [];
    vi.stubGlobal('fetch', vi.fn(async (_url: string | URL, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? '{}'));
      posted.push({ model: body.model, hasRefs: Array.isArray(body.images) && body.images.length > 0 });
      return new Response(JSON.stringify({ data: [{ b64_json: 'iVBORw0KGgo=' }], model: body.model }), { status: 200 });
    }));
    const ctx: ToolContext = { vfs, images: false, media: () => found, net: new NetGate() } as unknown as ToolContext;

    // 1. Character reference (no reference_images, omitted model) -> uses T2I default (moss-image-8step).
    const rChar = await runTool({ id: 's1', name: 'generate_image', input: { path: 'video/s/refs/sue-ref.png', frame: 'character', prompt: 'Sue full body on white background' } }, ctx);
    expect(rChar.isError).toBe(false);
    expect(posted[0]).toEqual({ model: 'moss-image-8step', hasRefs: false });
    // Concept storyboard created up front based on Sue's reference image -> auto-routes to image editing default (qwen-image-2.1).
    const rSb = await runTool({ id: 's1b', name: 'generate_image', input: { path: 'video/s/storyboard/shot1-concept.png', frame: 'storyboard', shot: '1', prompt: 'Concept: Sue waves', reference_images: ['video/s/refs/sue-ref.png'] } }, ctx);
    expect(rSb.isError).toBe(false);
    expect(posted[1]).toEqual({ model: 'qwen-image-2.1', hasRefs: true });

    // 2. Shot start frame omitting reference_images is STILL blocked because an editing default is configured!
    const rMissing = await runTool({ id: 's2', name: 'generate_image', input: { path: 'video/s/frames/shot1-start.png', frame: 'start', shot: '1', prompt: 'Sue waves in office' } }, ctx);
    expect(rMissing.isError).toBe(true);
    expect(rMissing.content).toContain('/video/s/refs/sue-ref.png');

    // 3. Passing reference_images with omitted model auto-routes to image editing default (qwen-image-2.1).
    const rShot = await runTool({ id: 's3', name: 'generate_image', input: { path: 'video/s/frames/shot1-start.png', frame: 'start', shot: '1', prompt: 'Sue waves in office', reference_images: ['video/s/refs/sue-ref.png'] } }, ctx);
    expect(rShot.isError).toBe(false);
    expect(posted[2]).toEqual({ model: 'qwen-image-2.1', hasRefs: true });
    expect(rShot.content).not.toContain('configured default');

    // 4. Explicitly passing the T2I-only model with reference_images fails with a hint to omit `model`.
    const rBad = await runTool({ id: 's4', name: 'generate_image', input: { path: 'video/s/frames/bad.png', model: 'moss-image-8step', prompt: 'edit', reference_images: ['video/s/refs/sue-ref.png'] } }, ctx);
    expect(rBad.isError).toBe(true);
    expect(rBad.content).toContain('qwen-image-2.1');

    // 5. Explicit non-default editing model mentions the image editing default in its gentle note.
    const rAlt = await runTool({ id: 's5', name: 'generate_image', input: { path: 'video/s/frames/alt.png', model: 'flux-3-klein', prompt: 'edit', reference_images: ['video/s/refs/sue-ref.png'] } }, ctx);
    expect(rAlt.isError).toBe(false);
    expect(posted[3]).toEqual({ model: 'flux-3-klein', hasRefs: true });
    expect(rAlt.content).toContain("user's configured default image editing model is qwen-image-2.1");
  });
});
