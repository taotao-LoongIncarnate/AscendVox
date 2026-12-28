// Run with node tests/test_cv2_gateway.mjs. No downloads or network needed.
import { playG711, rtpWriter } from "../examples/cosyvoice2-gateway.mjs";

function assert(ok, why = "unexpected result") {
  if (!ok) throw new Error(why);
}
async function reject(f, why) {
  try { await f(); }
  catch (error) {
    assert(error.message.includes(why), "unexpected failure " + error.message);
    return;
  }
  throw new Error("expected failure " + why);
}
function mock(chunks, codec = "mulaw", status = 200) {
  const headers = new Map([
    ["x-audio-format", codec], ["x-sample-rate", "8000"],
    ["content-type", codec === "mulaw" ? "audio/basic" : "audio/pcma"],
  ]);
  let i = 0;
  const state = { cancelled: 0, released: 0 };
  const reader = {
    async read() {
      if (i === chunks.length) return { done: true };
      const value = chunks[i++];
      if (value instanceof Error) throw value;
      if (typeof value === "function") return value();
      return { value, done: false };
    },
    async cancel() { state.cancelled++; state.close?.(); },
    releaseLock() { state.released++; },
  };
  return { body: { getReader() { return reader; } }, headers, status, state };
}
function ticks() {
  let time = 0;
  return { now: () => time, wait: async dt => { time += dt; } };
}
const raw = new Uint8Array(160 * 19 + 37).map((_, i) => i * 3 + 7);
let cases = 0;
for (const codec of ["alaw", "mulaw"]) {
  for (const bytes of [1, 9, 159, 160, 161, 499, raw.length]) {
    for (const bufferMs of [0, 20, 120, 1000]) {
      const pieces = [new Uint8Array()];
      for (let pos = 0; pos < raw.length; pos += bytes)
        pieces.push(raw.subarray(pos, pos + bytes));
      const res = mock(pieces, codec), timer = ticks();
      const frames = [];
      const report = await playG711(res, (frame, meta) => {
        assert(frame.length === 160);
        assert(meta.index === frames.length && meta.first === !frames.length);
        assert(timer.now() === frames.length * 20);
        frames.push(frame);
      }, { codec, bufferMs, timer });
      assert(res.state.cancelled === 0 && res.state.released === 1);
      assert(frames.length === 20 && report.frames === 20);
      assert(report.samples === raw.length && report.paddedSamples === 123);
      assert(report.peakQueueFrames <= Math.max(1, bufferMs / 20) + 2);
      assert(report.lateFrames === 0 && report.maxLateMs === 0);
      assert(report.firstEnergyMs === 0 && report.onsetMs === 0);
      assert(report.maxGapMs === 0 && report.totalGapMs === 0);
      for (let i = 0; i < 3200; i++)
        assert(frames[Math.floor(i / 160)][i % 160] ===
               (i < raw.length ? raw[i] : codec === "alaw" ? 0xd5 : 0xff));
      cases++;
    }
  }
}

for (const codec of ["alaw", "mulaw"]) {
  const wrap = rtpWriter({ codec, sequence: 65535, timestamp: 0xffffff60, ssrc: 0xfedcba98 });
  const first = wrap(raw.subarray(0, 160), { marker: true });
  const next = wrap(raw.subarray(160, 320), { skipSamples: 40 });
  const a = new DataView(first.buffer), b = new DataView(next.buffer);
  assert(first.length === 172 && a.getUint8(0) === 0x80);
  assert(a.getUint8(1) === (codec === "alaw" ? 0x88 : 0x80));
  assert(b.getUint8(1) === (codec === "alaw" ? 8 : 0));
  assert(a.getUint16(2) === 65535 && b.getUint16(2) === 0);
  assert(a.getUint32(4) === 0xffffff60 && b.getUint32(4) === 40);
  assert(a.getUint32(8) === 0xfedcba98 && b.getUint32(8) === 0xfedcba98);
  assert(first.slice(12).every((value, i) => value === raw[i]));
}

const noop = () => {};
const corrupt = mock([raw.slice(0, 17), new Error("read interrupted")]);
let writes = 0;
await reject(() => playG711(corrupt, () => writes++), "read interrupted");
assert(!writes && corrupt.state.released);
await reject(() => playG711(mock([]), noop), "Empty");
await reject(() => playG711(mock([raw], "alaw"), noop), "8 kHz");
await reject(() => playG711(mock([], "mulaw", 503), noop), "8 kHz");
await reject(() => playG711(mock([raw]), noop, { bufferMs: 19 }), "20 ms");
const blocked = mock([raw]);
await reject(() => playG711(blocked, () => { throw new Error("write interrupted"); },
                            { timer: ticks() }), "write interrupted");
assert(blocked.state.cancelled === 1 && blocked.state.released === 1);
const timer = ticks(), times = [];
const delayed = await playG711(mock([raw.slice(0, 640)]), async () => {
  times.push(timer.now());
  if (times.length === 1) await timer.wait(110);
}, { timer });
assert(delayed.paddedSamples === 0 && delayed.maxLateMs === 90 && delayed.lateFrames === 1);
assert(delayed.maxGapMs === 90 && delayed.totalGapMs === 90);
assert(times[1] === 110 && times[2] - times[1] >= 18 && times[3] - times[2] >= 18);

const arrival = ticks();
const timed = mock([0, 1, 2].map(() => async () => {
  await arrival.wait(7);
  return { value: raw.slice(0, 160) };
}));
const timesReceived = await playG711(timed, noop, { timer: arrival, bufferMs: 60, startMs: -10 });
assert(timesReceived.firstByteMs === 17 && timesReceived.firstFrameMs === 31);
// G.711 A-law magnitudes 8, 184, 200 and mu-law magnitudes 0, 180, 196.
// The -45 dBFS threshold is just above 184. Test both signs, and a tail
// with one valid sample whose timestamp must not be lost to padding.
for (const [codec, silence, below, above] of [
  ["alaw", 0xd5, 0xde, 0xd9], ["mulaw", 0xff, 0xec, 0xeb],
]) {
  for (const sign of [0, 128]) {
    const quiet = new Uint8Array(320).fill(silence ^ sign).fill(below ^ sign, 160);
    const low = await playG711(mock([quiet], codec), noop, { codec, timer: ticks() });
    assert(low.firstEnergyMs === null && low.onsetMs === null);
    const voice = await playG711(mock([quiet, Uint8Array.of(above ^ sign)], codec), noop,
                                  { codec, startMs: -7, timer: ticks() });
    assert(voice.firstFrameMs === 7 && voice.firstEnergyMs === 47 && voice.onsetMs === 40);
    assert(voice.paddedSamples === 159);
  }
}
const stop = new AbortController();
const input = mock([raw]);
const accepted = [];
await reject(() => playG711(input, (_, meta) => {
  accepted.push(meta.index);
  if (meta.index === 2) stop.abort(new Error("interrupted by caller"));
}, { bufferMs: 20, signal: stop.signal, timer: ticks() }), "interrupted by caller");
assert(accepted.length === 3 && input.state.cancelled && input.state.released);
const whileWaiting = new AbortController();
const pending = mock([() => new Promise(resolve => {
  pending.state.close = () => resolve({ done: true });
  whileWaiting.abort(new Error("cancel pending read"));
})]);
await reject(() => playG711(pending, noop, { signal: whileWaiting.signal }), "cancel pending read");
assert(pending.state.cancelled && pending.state.released);
console.log("Verified", cases, "frame layouts, RTP counters, backpressure, cancellation and truncation.");
