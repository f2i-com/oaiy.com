import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import { ClientAvatarPackPlayer, parseOaiyAvp4 } from "../pack-player.js";
import { speechToVisemeTimeline, ClientNeuralTtsEngine } from "../tts-engine.js";

const asset = name => readFileSync(new URL("../tts/" + name, import.meta.url));

test("the bundled TTS.computer files match the v1.6.0 release", () => {
  const checksums = {
    "tts.js": "f6f150e30d39b0f01ab3cb3093fdea68cf58a5dcd5af873370ba19cf1480c44e",
    "tts.wasm": "a20b20594adc3d2aadf459ef77a9718bbbb0112df1961167f8af07a922a7de12",
    "overlays/neural.ttsn": "278a18a8394901372e97989d2fac3a3af121426ad5ce745c979294749e1ac0a4",
    "overlays/female.ttso": "96ad40bc1400a4b7c7e92510c4ceb2976a16294450bd07874f37b485ebc44ccc",
    "overlays/male.ttso": "2965e4e34fb77384d21742e842130e016ffb6f2367ec855b0f6d35ffd1ab9802",
  };
  for (const [name, sha] of Object.entries(checksums)) {
    assert.equal(createHash("sha256").update(asset(name)).digest("hex"), sha, name);
  }
});

test("real neural speech covers all eleven mouth shapes, rests and inline sounds", async t => {
  const requests = [];
  t.mock.method(globalThis, "fetch", async path => {
    assert.ok(path.startsWith("./tts/"));
    requests.push(path);
    const type = path.endsWith(".wasm") ? "application/wasm" : "application/octet-stream";
    return new Response(asset(path.slice(6)), { headers: { "Content-Type": type } });
  });
  const engine = new ClientNeuralTtsEngine();
  for (const [gender, fps] of [["female", 25], ["male", 24]]) {
    const { speech, timeline } = await engine.synthesize(
      "Mama, father, think, day, seashell, see, bed, ah, law, moon. [laugh] Bob.",
      { gender, fps },
    );
    assert.equal(engine.voice.gender, gender);
    assert.equal(engine.voice.hasOverlay(), true);
    assert.equal(speech.sampleRate, 24000);
    assert.equal(speech.visemeRate, 200);
    assert.ok(speech.samples.some(x => Math.abs(x) > 0.01));
    assert.ok(speech.segments.some(segment => segment.sound === "laugh"));
    assert.equal(timeline.length, Math.ceil(speech.samples.length * fps / speech.sampleRate));
    assert.deepEqual(new Set(timeline.map(([v]) => v)), new Set(Array.from({ length: 12 }, (_, i) => i)));
    assert.ok(timeline.every(([, variant]) => variant >= 0 && variant < 5));
  }
  assert.deepEqual(requests, ["./tts/tts.wasm", "./tts/overlays/neural.ttsn"]);
});

test("queued speech stays on the audio clock and interrupt stops every source", () => {
  const engine = new ClientNeuralTtsEngine();
  const starts = [], stopped = [], states = [];
  const ctx = {
    currentTime: 5, outputLatency: 0.02,
    createBuffer: (_, n, rate) => ({ duration: n / rate, getChannelData: () => new Float32Array(n) }),
    createBufferSource: () => ({
      connect() {}, start: ts => starts.push(ts), stop: () => stopped.push(true),
    }),
  };
  engine.ensureAudioContext = () => ctx;
  engine.audioCtx = ctx;
  engine._ensureClockLoop = () => {};
  const speech = { samples: new Float32Array(16000), sampleRate: 1000 };
  for (let i = 0; i < 3; ++i) {
    engine.enqueueSpeechPlayback(speech, [[1, 2]], { onStateChange: speaking => states.push(speaking) });
  }
  assert.deepEqual(starts, [5.03, 21.03, 37.03]);
  for (const [i, item] of engine.playbackItems.entries()) {
    assert.equal(item.startTime, starts[i] + 0.02);
    assert.equal(item.speech, null);
  }
  engine.interrupt();
  assert.equal(engine.playbackItems.length, 0);
  assert.equal(stopped.length, 3);
  assert.deepEqual(states, [true, false]);
});

test("short consonants keep their calibrated peaks between vowels", () => {
  const phones = ["AA1", "M", "UW", "F", "SH", "IY", "SIL"]
    .map((phone, i) => ({ phone, start: i / 25, end: (i + 1) / 25 }));
  const speech = { phones, duration: 7 / 25 };
  assert.deepEqual(speechToVisemeTimeline(speech), [[9, 2], [1, 2], [11, 2], [2, 2], [6, 2], [7, 2], [0, 0]]);
  assert.deepEqual(speechToVisemeTimeline(speech, 25, 3)[1], [1, 1]);
  const glide = { phones: [{ phone: "AW", start: 0, end: 0.4 }], duration: 0.4 };
  const timeline = speechToVisemeTimeline(glide);
  assert.deepEqual(timeline[0], [9, 0]);
  assert.deepEqual(timeline.at(-1), [11, 4]);
});

test("brief consonants keep a frame even when the vowel wins both overlaps", () => {
  // TTS.computer's "see the blue" and "over the" include 20 ms DH/V sounds.
  const tracks = [
    [["IY", "DH", "AX", "B", "L", "UW"], [0, 115, 135, 230, 295, 340, 490], [7, 3, 8, 1, 3, 11]],
    [["IY", "OW", "V", "ER", "DH", "AX"], [0, 95, 195, 215, 290, 310, 405], [7, 10, 11, 2, 8, 3, 8]],
  ];
  for (const fps of [24, 25]) {
    for (const [labels, edges, expected] of tracks) {
      const phones = labels.map((phone, i) => ({ phone, start: edges[i] / 1000, end: edges[i + 1] / 1000 }));
      const duration = phones.at(-1).end;
      const timeline = speechToVisemeTimeline({ phones, duration }, fps);
      const shapes = timeline.map(([v]) => v);
      assert.equal(timeline.length, Math.ceil(duration * fps));
      assert.deepEqual(shapes.filter((v, i) => v !== shapes[i - 1]), expected);
      for (const [i, phone] of labels.entries()) {
        if (phone !== "V" && phone !== "DH") continue;
        assert.ok(timeline.some(([v, vr], k) => v === (phone === "V" ? 2 : 3) && vr === 2
          && k / fps < phones[i].end && (k + 1) / fps > phones[i].start));
      }
    }
  }
});

test("oversubscribed frames favor closures, silence stays quiet and the sample count controls the tail", () => {
  const speech = {
    phones: [
      { phone: "T", start: 0, end: 0.025 },
      { phone: "P", start: 0.025, end: 0.035 },
      { phone: "K", start: 0.035, end: 0.04 },
      { phone: "SIL", start: 0.04, end: 0.10 },
      { phone: "F", start: 0.16, end: 0.165 },
    ],
    duration: 0.2,
    samples: new Float32Array(3960), sampleRate: 24000,
  };
  assert.deepEqual(speechToVisemeTimeline(speech, 25, 1), [[1, 0], [0, 0], [0, 0], [0, 0], [2, 0]]);
  assert.deepEqual(speechToVisemeTimeline({ phones: [], duration: 0 }), []);
});

test("the blend starts ahead of the audio clock without ending early or shifting the queue", t => {
  let tick;
  const engine = new ClientNeuralTtsEngine();
  const frames = [], states = [];
  const ctx = {
    currentTime: 0, outputLatency: 0.04,
    createBuffer: (_, n, rate) => ({ duration: n / rate, getChannelData: () => new Float32Array(n) }),
    createBufferSource: () => ({ connect() {}, start() {} }),
  };
  engine.ensureAudioContext = () => ctx;
  engine.audioCtx = ctx;
  const previous = globalThis.requestAnimationFrame;
  t.after(() => {
    if (previous === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = previous;
  });
  globalThis.requestAnimationFrame = cb => { tick = cb; return 1; };
  const speech = { samples: new Float32Array(1920), sampleRate: 24000 };
  const opts = { fps: 25, onStateChange: b => states.push(b), onFrame: v => frames.push(v) };
  engine.enqueueSpeechPlayback(speech, [[1, 2], [2, 2]], opts);
  engine.enqueueSpeechPlayback(speech, [[3, 2], [4, 2]], opts);
  const [a, b] = engine.playbackItems;
  assert.equal(a.startTime, 0.07);
  assert.ok(Math.abs(b.startTime - a.startTime - 0.08) < 1e-9);
  const advance = sec => { ctx.currentTime = sec; tick(); };
  advance(a.startTime - 0.03);
  assert.deepEqual(frames, []);
  advance(a.startTime - 0.015);
  advance(a.startTime + 0.025);
  assert.deepEqual(frames, [1, 2]);
  advance(b.startTime - 0.005);
  assert.deepEqual(frames, [1, 2]);
  advance(b.startTime + 0.005);
  advance(b.startTime + 0.025);
  advance(b.startTime + 0.075);
  assert.deepEqual(frames, [1, 2, 3, 4]);
  assert.deepEqual(states, [true]);
  advance(b.startTime + 0.081);
  assert.deepEqual(states, [true, false]);
});

function packBytes() {
  const fields = [
    64, 64, 24, 1, 1, 2, 1, 12, 5, 56,
    0, 1, // pose anchor
    0, 0, // two idle frames
    ...Array.from({ length: 55 }, (_, i) => i + 1),
  ];
  const bytes = Buffer.alloc(8 + fields.length * 4 + 56 * 5);
  bytes.write("OAIYAVP4");
  let pos = 8;
  for (const field of fields) pos = bytes.writeUInt32LE(field, pos);
  for (let i = 0; i < 56; i++) {
    pos = bytes.writeUInt32LE(1, pos);
    bytes[pos++] = i;
  }
  return bytes;
}

test("phoneme frames take precedence over idle transitions and return to the anchor", () => {
  const player = new ClientAvatarPackPlayer();
  player.pack = parseOaiyAvp4(packBytes());
  player.bitmaps = player.pack.rawPool;
  const drawn = [];
  player.drawPoolFrame = (i, { blendMs }) => {
    assert.ok(blendMs <= 16, "avoid overlapping jaw contours on a 60 Hz display");
    drawn.push(i);
  };
  player.enterSpeaking();
  player.bridgeQueue = [0, 0];
  for (const v of [1, 2, 7, 9, 11, 0]) player.renderSpeakingFrame(v, 2);
  assert.deepEqual(drawn, [3, 8, 33, 43, 53, 0]);
  player.exitSpeaking();
  assert.equal(player.speaking, false);
});

test("overlapping fades share opacity across both native and keyed silhouettes", () => {
  for (const transparent of [true, false]) {
    const player = new ClientAvatarPackPlayer();
    player.pack = { width: 1, height: 1, transparent };
    player.canvas = { width: 1, height: 1 };
    player.background = { kind: "transparent" };
    const frames = ["base", "middle", "newest"];
    player.bitmaps = transparent ? frames : ["opaque"];
    if (!transparent) player.keyedBitmaps = frames;
    player.layers = frames.map((_, idx) => ({ idx, bornMs: 0, durMs: idx ? 100 : 0 }));
    const draws = [];
    player.fgCanvas = {};
    player.fgCtx = {
      clearRect() { draws.length = 0; },
      drawImage(frame) {
        assert.equal(this.globalCompositeOperation, "lighter");
        draws.push([frame, this.globalAlpha]);
      },
    };
    player.ctx = { clearRect() {}, drawImage(canvas) { assert.equal(canvas, player.fgCanvas); } };
    assert.equal(player._renderComposite(50), true);
    assert.deepEqual(draws, [["newest", 0.5], ["middle", 0.25], ["base", 0.25]]);
    assert.equal(player.fgCtx.globalCompositeOperation, "source-over");
    assert.equal(player.fgCtx.globalAlpha, 1);
    assert.equal(player._renderComposite(100), false);
    assert.deepEqual(draws, [["newest", 1]]);
  }
});

test("legacy cutouts unmix the old backdrop at translucent edges", async t => {
  const player = new ClientAvatarPackPlayer();
  const width = 32, height = 24;
  player.pack = { width, height, transparent: false };
  player.bitmaps = [{}];
  player.isNativeCanvas = true;
  // A 50%-covered pixel of gray hair (40) on a light background (200).
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const x = i % width;
    const gray = i < width * 6 || x < 8 || x > 23 ? 200 : x === 8 || x === 23 ? 120 : 40;
    data.set([gray, gray, gray, 255], i * 4);
  }
  const ctx = { drawImage() {}, clearRect() {}, getImageData: () => ({ data }), putImageData() {} };
  globalThis.document = { createElement: () => ({ getContext: () => ctx }) };
  globalThis.createImageBitmap = async () => data;
  t.after(() => { delete globalThis.document; delete globalThis.createImageBitmap; });
  await player._ensureLegacyKeyedBitmaps();
  const pixel = x => Array.from(player.keyedBitmaps[0].slice((15 * width + x) * 4, (15 * width + x + 1) * 4));
  assert.equal(pixel(7)[3], 0);
  assert.deepEqual(pixel(8), [40, 40, 40, 128]);
  assert.deepEqual(pixel(15), [40, 40, 40, 255]);
  assert.deepEqual(pixel(23), [40, 40, 40, 128]);
});

test("invalid local packs fail before decoding or allocating large tables", () => {
  const bytes = packBytes();
  assert.throws(() => parseOaiyAvp4(bytes.subarray(0, -1)), /Truncated/);
  bytes.writeUInt32LE(56, 56);
  assert.throws(() => parseOaiyAvp4(bytes), /reference/);
  bytes.writeUInt32LE(0xffffffff, 28);
  assert.throws(() => parseOaiyAvp4(bytes), /dimensions/);
});
