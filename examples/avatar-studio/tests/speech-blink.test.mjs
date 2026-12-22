import assert from "node:assert/strict";
import test from "node:test";
import { createSpeechBlink } from "../speech-blink.js";

// Only the two 1:1 canvas crops used by this 256px fixture are needed.
class TestCanvas {
  ownerDocument = { createElement: () => new TestCanvas() };
  getContext() {
    const width = this.width;
    const data = new Uint8ClampedArray(width * this.height * 4);
    return {
      clearRect() { data.fill(0); },
      drawImage(src, sx, sy, w, h, x, y) {
        for (let j = 0; j < h; j++) {
          const i = ((sy + j) * src.width + sx) * 4;
          data.set(src.data.subarray(i, i + w * 4), ((y + j) * width + x) * 4);
        }
      },
      getImageData() { return { data: data.slice() }; },
      putImageData: img => { this.data = img.data; },
    };
  }
}

function fixture(t, { idle = [0, 0, 1, 2, 1, 0, 0], talking = 0, eyes = 2, drift = 0 } = {}) {
  const original = globalThis.HTMLCanvasElement;
  if (original !== TestCanvas) {
    globalThis.HTMLCanvasElement = TestCanvas;
    t.after(() => {
      if (original) globalThis.HTMLCanvasElement = original;
      else delete globalThis.HTMLCanvasElement;
    });
  }
  const pack = {
    width: 256, height: 256, poseAnchors: [{ loop: 0, frame: 0 }],
    idleLoops: [idle], poseSpeaking: [[0, talking, 0]], variantsPerViseme: 3,
  };
  const frames = [0, 0.45, 1].map(amount => {
    const data = new Uint8ClampedArray(pack.width * pack.height * 4);
    for (let i = 0; i < data.length; i += 4) {
      const x = i / 4 % pack.width;
      const y = Math.floor(i / 4 / pack.width);
      let value = 155 + drift * amount;
      for (const cx of [98, 158].slice(0, eyes)) {
        if (Math.abs(x - cx) >= 8) continue;
        if (y >= 93 && y < 100) value = 40 + 110 * amount;
        if (y >= 100 && y < 106) value = 120 - 85 * amount;
      }
      data.set([value, value, value, 255], i);
    }
    return { width: pack.width, data };
  });
  return createSpeechBlink(pack, frames, new TestCanvas());
}

test("skip unsupported canvases, static eyes, winks, one-frame glitches and moving poses", t => {
  assert.equal(createSpeechBlink({}, [{}], {}), null);
  assert.equal(fixture(t, { idle: [0, 0, 0, 0, 0, 0] }), null);
  assert.equal(fixture(t, { idle: [0, 0, 0, 2, 0, 0] }), null);
  assert.equal(fixture(t, { eyes: 1 }), null);
  assert.equal(fixture(t, { drift: 60 }), null);
  assert.equal(fixture(t, { talking: 2 }), null);
});

test("a speech pause plays actual eyelid frames with feathered edges confined to the eyes", t => {
  const blink = fixture(t);
  const draws = [];
  const ctx = { drawImage: (...args) => draws.push(args) };
  assert.equal(blink.draw(ctx, 0, 1.55, 9), false);
  assert.equal(blink.draw(ctx, 0, 1.68, 0), true);
  assert.equal(blink.draw(ctx, 0, 1.76, 0), true);
  assert.equal(blink.draw(ctx, 0, 1.82, 1), true);
  assert.equal(blink.draw(ctx, 0, 1.96, 1), false);
  assert.equal(draws.length, 6);
  for (const [atlas, sx, sy, w, h, x, y] of draws) {
    assert.ok(y > 75 && y + h < 125 && x > 70 && x + w < 186);
    const pixel = (u, v, c) => atlas.data[((v - y + sy) * atlas.width + u - x + sx) * 4 + c];
    assert.equal(pixel(x, y, 3), 0);
    const cx = x < 128 ? 98 : 158;
    assert.equal(pixel(cx, 97, 3), 255);
    assert.equal(pixel(cx, 97, 0), sy === h ? 150 : 90);
  }
});

test("a held vowel still blinks, a pose change cancels the patch, and replay resets timing", t => {
  const blink = fixture(t);
  const ctx = { drawImage() {} };
  assert.equal(blink.draw(ctx, 0, 1.89, 9), true);
  assert.equal(blink.draw(ctx, 1, 1.93, 9), false);
  assert.equal(blink.draw(ctx, 0, 1.97, 9), false);
  assert.equal(blink.draw(ctx, 0, 3, 0), false);
  assert.equal(blink.draw(ctx, 0, 5.3, 0), true);
  blink.reset();
  assert.equal(blink.draw(ctx, 0, 1.2, 0), false);
  assert.equal(blink.draw(ctx, 0, 1.5, 0), true);
});
