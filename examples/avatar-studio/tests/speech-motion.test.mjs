import assert from "node:assert/strict";
import test from "node:test";
import { ClientNeuralTtsEngine, speechToVisemeTimeline } from "../tts-engine.js";
import { planSpeech, samplePlan } from "../speech-motion.js";
import { ClientAvatarPackPlayer } from "../pack-player.js";

test("sustained sounds stay steady and weak syllables use a softer frame", () => {
  const phones = [
    { phone: "M", start: 0, end: 0.12 },
    { phone: "AX", start: 0.12, end: 0.2 },
    { phone: "F", start: 0.2, end: 0.44 },
    { phone: "AA", start: 0.44, end: 0.88 },
    { phone: "B", start: 0.88, end: 1 },
  ];
  for (const fps of [24, 25]) {
    const t = speechToVisemeTimeline({ duration: 1, phones }, fps, 5);
    assert.equal(t.length, fps);
    assert.deepEqual(t.filter((pair, i) => String(pair) !== String(t[i - 1])),
      [[1, 2], [8, 0], [2, 2], [9, 0], [9, 2], [9, 4], [1, 2]]);
  }
});

test("jaw movement is monotone and makes contact across a one-frame closure", () => {
  for (const fps of [24, 25]) {
    const spans = planSpeech([[9, 2], [9, 2], [9, 2], [1, 2], [8, 0], [8, 0], [8, 0]], fps);
    const contact = t => {
      const s = samplePlan(spans, fps, t / fps);
      return (s.from.shape === 1 ? 1 - s.mix : 0) + (s.to.shape === 1 ? s.mix : 0);
    };
    assert.equal(contact(1), 0);
    assert.equal(contact(3.4), 1);
    assert.equal(contact(3.6), 1);
    assert.equal(contact(6), 0);
    let last = 0;
    for (let n = 0; n < 700; n++) {
      const current = contact(n / 100);
      assert.ok(current >= 0 && current <= 1);
      assert.ok(n <= 350 ? current >= last : current <= last);
      assert.ok(Math.abs(current - last) < 0.025);
      last = current;
    }
  }
  assert.equal(samplePlan([], 25, 0), null);
});

test("the audio clock drives in-between draws and keeps queued tracks separate", t => {
  let tick;
  t.mock.method(globalThis, "setTimeout", fn => { tick = fn; return 1; });
  const clock = { currentTime: 0, outputLatency: 0.01,
    createBuffer: (_, length, rate) => ({ duration: length / rate, getChannelData: () => new Float32Array(length) }),
    createBufferSource: () => ({ connect() {}, start() {}, stop() {} }) };
  const engine = new ClientNeuralTtsEngine();
  engine.ensureAudioContext = () => clock;
  engine._clockSec = () => clock.currentTime;
  const motion = [], events = [];
  for (const id of [1, 2]) {
    const track = [[id, 2], [id, 2], [id, 2]];
    engine.enqueueSpeechPlayback({ samples: new Float32Array(2880), sampleRate: 24000 }, track, {
      fps: 25, frameLeadSec: 0,
      onMotion: (pairs, seconds) => {
        assert.equal(pairs, track);
        motion.push([id, Math.round(seconds * 1000)]);
      },
      onFrame: () => events.push(id),
    });
  }
  for (const ms of [0, 2, 19, 116, 121]) {
    clock.currentTime = 0.04 + ms / 1000;
    tick();
  }
  assert.deepEqual(motion, [[1, 0], [1, 2], [1, 19], [1, 116], [2, 1]]);
  assert.deepEqual(events, [1, 1, 2]);
  engine.interrupt();
  tick();
  assert.equal(motion.length, 5);
});

test("a delayed refresh samples the current mouth and pose changes wait for silence", () => {
  const player = new ClientAvatarPackPlayer();
  player.bitmaps = Array(10).fill({});
  player.pack = { fps: 25, poseCount: 2, variantsPerViseme: 1,
    poseAnchors: [{ loop: 0, frame: 0 }, { loop: 1, frame: 0 }],
    idleLoops: [[0], [1]], poseSpeaking: [[2, 3], [4, 5]] };
  const draws = [];
  player._renderComposite = () => draws.push(player.lastDrawnIdx);
  player.enterSpeaking();
  player.framesInPose = 100;
  const track = [[1, 0], [2, 0], [1, 0], ...Array(10).fill([0, 0])];
  for (const t of [0, 0.05, 0.09]) player.renderSpeechAt(track, t);
  assert.deepEqual(draws, [2, 3, 2]);
  assert.equal(player.activePose, 0);
  player.renderSpeechAt(track, 0.2);
  assert.equal(player.activePose, 1);
  assert.equal(player.layers.length, 2);
  player.renderSpeechAt(track, 0.5);
  assert.equal(player.layers.length, 1);
  assert.equal(player.lastDrawnIdx, 1);
  player.stop();
  assert.equal(player.speechPlan, null);
});
