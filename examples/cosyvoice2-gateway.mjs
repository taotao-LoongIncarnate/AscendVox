/**
 * Feed an AscendVox G.711 HTTP response into a gateway's send callback.
 * Node 20+ or a runtime with fetch, ReadableStream and performance.now.
 * The caller owns authentication, call signalling and the media transport.
 */
const FORMAT = new Map([
  ["mulaw", { type: "audio/basic", silence: 0xff, payload: 0 }],
  ["alaw", { type: "audio/pcma", silence: 0xd5, payload: 8 }],
]);
const BYTES = 160; // 20 ms, one byte per sample, 8 kHz mono
const PERIOD = 20;

// Decode the absolute magnitude once per G.711 code. A frame crosses the
// energy threshold if its 20 ms RMS reaches -45 dBFS relative to 32768.
const POWER = new Map();
for (const codec of FORMAT.keys()) {
  const table = new Uint32Array(256);
  for (let i = 0; i < table.length; i++) {
    const aLaw = codec === "alaw";
    const word = i ^ (aLaw ? 0x55 : 0xff);
    const segment = (word >> 4) & 7;
    const value = word & 15;
    const magnitude = aLaw
      ? (segment ? (value * 16 + 264) << (segment - 1) : value * 16 + 8)
      : ((value * 8 + 132) << segment) - 132;
    table[i] = magnitude * magnitude;
  }
  POWER.set(codec, table);
}

const ENERGY = 32768 ** 2 * 10 ** (-45 / 10);
function reachesThreshold(frame, count, table) {
  let energy = 0;
  for (let i = 0; i < count; i++) energy += table[frame[i]];
  return energy >= ENERGY * count;
}

function format(codec) {
  const info = FORMAT.get(codec);
  if (!info) throw new RangeError("Use mulaw or alaw.");
  return info;
}

/**
 * Build a packet writer for one negotiated RTP/AVP stream. Supply the gateway's
 * initial sequence number, timestamp and SSRC. Keep it across utterances.
 * skipSamples accounts for any silence already inserted by the gateway clock.
 */
export function rtpWriter({ codec, sequence, timestamp, ssrc }) {
  const { payload } = format(codec);
  function uint(x, max) {
    if (!Number.isInteger(x) || x < 0 || x > max)
      throw new RangeError("Invalid RTP counter.");
  }
  uint(sequence, 65535);
  uint(timestamp, 0xffffffff);
  uint(ssrc, 0xffffffff);
  return (frame, { marker = false, skipSamples = 0 } = {}) => {
    if (!(frame instanceof Uint8Array) || frame.length !== BYTES)
      throw new RangeError("Expected 20 ms of G.711 audio.");
    uint(skipSamples, 0xffffffff);
    const packet = new Uint8Array(12 + BYTES);
    const header = new DataView(packet.buffer);
    timestamp = (timestamp + skipSamples) >>> 0;
    header.setUint8(0, 0x80);
    header.setUint8(1, payload | (marker ? 128 : 0));
    header.setUint16(2, sequence);
    header.setUint32(4, timestamp);
    header.setUint32(8, ssrc);
    packet.set(frame, 12);
    sequence = (sequence + 1) & 0xffff;
    timestamp = (timestamp + BYTES) >>> 0;
    return packet;
  };
}

const clock = {
  now: () => performance.now(),
  wait: ms => new Promise(resolve => setTimeout(resolve, ms)),
};

/**
 * Prebuffer 120 ms by default, then send one frame every 20 ms. Body reads
 * continue independently during playback. A single network chunk can contain
 * many frames, so the queue keeps a bounded number of additional copies.
 * Use the same AbortSignal for fetch and playback when a caller interrupts.
 */
export async function playG711(response, send, {
  codec = "mulaw", bufferMs = 120, signal, timer = clock, startMs = timer.now(),
} = {}) {
  const info = format(codec);
  if (typeof send !== "function") throw new TypeError("Supply a frame callback.");
  if (!Number.isInteger(bufferMs) || bufferMs < 0 || bufferMs > 1000 || bufferMs % PERIOD)
    throw new RangeError("Use whole 20 ms frames up to 1000 ms.");
  if (!Number.isFinite(startMs)) throw new TypeError("Supply a monotonic start time.");
  const reader = response.body?.getReader();
  const queue = [];
  const prefill = Math.max(1, bufferMs / PERIOD);
  const limit = prefill + 2;
  let wakeReader, wakePlayer, failure, stopping = false, done = false;
  let samples = 0, sent = 0, peak = 0, lateFrames = 0, maxLateMs = 0;
  const table = POWER.get(codec);
  let firstByteMs, firstFrameMs, firstEnergyMs = null, onsetMs = null;
  let coveredUntil, maxGapMs = 0, totalGapMs = 0;
  const interrupt = () => {
    if (stopping) return;
    stopping = true;
    wakeReader?.();
    wakePlayer?.();
    if (reader) reader.cancel().catch(() => {});
  };
  function check() {
    signal?.throwIfAborted();
    if (failure) throw failure;
  }
  async function put(frame, count = BYTES) {
    while (!stopping && queue.length === limit)
      await new Promise(resolve => { wakeReader = resolve; });
    if (stopping) return;
    queue.push({ frame, count });
    peak = Math.max(peak, queue.length);
    wakePlayer?.();
  }
  async function pump() {
    let frame = new Uint8Array(BYTES), offset = 0;
    try {
      while (!stopping) {
        const item = await reader.read();
        if (stopping) return;
        if (item.done) break;
        const bytes = item.value;
        if (!(bytes instanceof Uint8Array)) throw new TypeError("Expected audio bytes.");
        if (bytes.length && samples === 0) firstByteMs = timer.now() - startMs;
        samples += bytes.length;
        for (let i = 0; i < bytes.length && !stopping;) {
          const n = Math.min(bytes.length - i, BYTES - offset);
          frame.set(bytes.subarray(i, i + n), offset);
          i += n;
          offset += n;
          if (offset === BYTES) {
            await put(frame);
            frame = new Uint8Array(BYTES);
            offset = 0;
          }
        }
      }
      if (!samples) throw new Error("Empty phone audio.");
      if (offset && !stopping) await put(frame.fill(info.silence, offset), offset);
    } catch (error) {
      failure = error || new Error("Audio transfer failed.");
    } finally {
      done = true;
      wakePlayer?.();
    }
  }
  let production;
  try {
    signal?.addEventListener("abort", interrupt, { once: true });
    check();
    const mime = response.headers.get("content-type")?.split(";")[0].trim().toLowerCase();
    if (response.status !== 200 || !reader || mime !== info.type ||
        response.headers.get("x-sample-rate") !== "8000" ||
        response.headers.get("x-audio-format") !== codec)
      throw new Error("Expected a successful AscendVox 8 kHz G.711 response.");
    production = pump();
    let target;
    for (;;) {
      while (!done && !stopping && queue.length < (sent ? 1 : prefill))
        await new Promise(resolve => { wakePlayer = resolve; });
      check();
      if (!queue.length) break;
      target ??= timer.now();
      const remaining = target - timer.now();
      if (remaining > 0) await timer.wait(remaining);
      check();
      const now = timer.now();
      if (!sent) firstFrameMs = now - startMs;
      const late = Math.max(0, now - target);
      if (late >= PERIOD) lateFrames++;
      maxLateMs = Math.max(maxLateMs, late);
      const { frame, count } = queue.shift();
      if (firstEnergyMs === null && reachesThreshold(frame, count, table)) {
        firstEnergyMs = now - startMs;
        onsetMs = sent * PERIOD;
      }
      // A virtual sink starts on the first send and drains one sample every
      // 1/8000 second. Unused headroom carries over to the next packet.
      const gap = Math.max(0, now - (coveredUntil ?? now));
      maxGapMs = Math.max(maxGapMs, gap);
      totalGapMs += gap;
      coveredUntil = Math.max(now, coveredUntil ?? now) + PERIOD;
      wakeReader?.();
      await send(frame, { index: sent, first: sent === 0, lateMs: late });
      sent++;
      // Never burst an entire queue to catch up after a slow network write.
      target = Math.max(target + PERIOD, now + PERIOD - 2);
    }
    return { samples, frames: sent, paddedSamples: sent * BYTES - samples,
             peakQueueFrames: peak, firstByteMs, firstFrameMs, firstEnergyMs, onsetMs,
             lateFrames, maxLateMs, maxGapMs, totalGapMs };
  } finally {
    signal?.removeEventListener("abort", interrupt);
    if (!done || failure) interrupt();
    await production;
    reader?.releaseLock();
  }
}
