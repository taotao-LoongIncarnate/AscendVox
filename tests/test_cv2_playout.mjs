// node tests/test_cv2_playout.mjs. Simulated clocks, no audio device or speech service.
// Only this process's test player uses the virtual timers. No deadlines are awaited.
import { playMobile } from "../examples/cosyvoice2-mobile.mjs";

const check = ok => { if (!ok) throw Error("Unexpected playout or sample order."); };
const frames = 350, samplesPerBlock = 480;
const packets = Array.from({ length:frames }, (_, i) => {
  const bytes = new Uint8Array(samplesPerBlock * 2);
  new DataView(bytes.buffer).setInt16(0, 4096 + i, true);
  return bytes;
});
function trace(name, seed) {
  const uniform = () => ((seed = Math.imul(1664525, seed) + 1013904223 >>> 0) >>> 8) / 16777216;
  const point = Math.floor(uniform() * 50) + 72;
  let at = 0;
  return packets.map((_, i) => {
    const t = i * 20, u = uniform();
    const lag = {
      steady: 0,
      varied: u * 104,
      burst: (i % 79 === point % 79 ? 111 : 30) * u,
      dropout: i === point ? 205 : 20 * u,
      severe: i === point || i === point + 116 ? 180 + 185 * u : 23 * u,
      grouped: -(t % 160) + u * 108,
      slow: t * .125 + u * 8,
    }[name];
    at = Math.max(at, 280 + t + lag);
    return at;
  });
}

async function run(times, margin, timerLag = 0, interrupt = -1) {
  let now = 0, alarm, index = 0, received = 0, when, nodes = 0, released = false, cancelled = false;
  const abort = new AbortController(), done = new Set();
  const reader = {
    async read() {
      if (index === interrupt) {
        check(alarm);
        abort.abort(new Error("Stopped during pending buffer."));
        return { done:true };
      }
      if (index === times.length) {
        for (const event of done) event.node.onended();
        done.clear();
        return { done:true };
      }
      if (alarm && alarm.due < times[index]) {
        const { due, callback } = alarm;
        alarm = undefined;
        now = due;
        callback();
      }
      now = times[index];
      for (const event of done) {
        if (event.end <= now) { event.node.onended(); done.delete(event); }
      }
      return { done:false, value:packets[index++] };
    },
    releaseLock() { released = true; },
    async cancel() { cancelled = true; },
  };
  const context = {
    state:"running", get currentTime() { return now / 1000; },
    addEventListener() {}, removeEventListener() {},
    createBuffer(channels, size, rate) {
      check(channels === 1 && rate === 24000 && size % samplesPerBlock === 0);
      const data = new Float32Array(size);
      return { getChannelData:() => data };
    },
    createBufferSource() {
      return {
        connect() {}, disconnect() {}, stop() {},
        start(time) {
          when ??= time;
          nodes++;
          const data = this.buffer.getChannelData(0);
          for (let j = 0; j < data.length; j += samplesPerBlock)
            check(data[j] * 32768 === 4096 + received++);
          if (index === times.length) Promise.resolve().then(() => this.onended());
          else done.add({ node:this, end:time * 1000 + data.length / 24 });
        },
      };
    },
  };
  const request = async () => ({
    status:200, headers:new Map([["content-type","audio/pcm"], ["x-sample-rate","24000"]]),
    body:{ getReader:() => reader },
  });
  const later = globalThis.setTimeout, clear = globalThis.clearTimeout;
  try {
    globalThis.setTimeout = (callback, delay) => {
      check(!alarm && delay > 0);
      alarm = { callback, due:now + delay + timerLag };
      return alarm;
    };
    globalThis.clearTimeout = id => { if (alarm === id) alarm = undefined; };
    const result = await playMobile({ context, request, format:"pcm", bufferMs:120,
                                      flushAheadMs:margin, signal:abort.signal });
    check(interrupt < 0 && !alarm && released && !cancelled && received === times.length &&
          result.samples === received * samplesPerBlock && result.scheduledBuffers === nodes);
    return { ...result, when };
  } catch (error) {
    if (interrupt < 0) throw error;
    check(abort.signal.aborted && error === abort.signal.reason && released && cancelled && !alarm);
  } finally {
    globalThis.setTimeout = later;
    globalThis.clearTimeout = clear;
  }
}

const repeats = 128;
await run(trace("steady", 1), 25, 0, 7);
for (const name of ["steady", "varied", "burst", "grouped", "dropout", "severe", "slow"]) {
  const results = [];
  for (const [margin, lag] of [[0,0], [25,0], [25,12], [25,50]]) {
    const trials = [];
    for (let i = 0; i < repeats; i++) {
      const times = trace(name, 77711 + Math.imul(i, 0x9e3779b1));
      const stats = await run(times, margin, lag);
      check(Math.abs(stats.when * 1000 - times[5] - 20) < 1e-6);
      trials.push(stats);
    }
    const mean = k => +(trials.reduce((a,b) => a + b[k], 0) / repeats).toFixed(2);
    results.push({ margin, lag, interrupted:trials.filter(r => r.gaps > 0).length,
                   gapMs:mean("totalGapMs"), maxGapMs:mean("maxGapMs"),
                   gaps:mean("gaps"), buffers:mean("scheduledBuffers"), early:mean("earlyBuffers"),
                   fallback:trials.filter(r => r.earlyDisabled).length });
  }
  const [fixed, onTime, delayed] = results;
  check(fixed.early === 0 && !fixed.fallback);
  if (name === "steady") check(!onTime.early && !onTime.interrupted);
  if (name === "grouped") check(onTime.interrupted < fixed.interrupted &&
      onTime.gapMs < fixed.gapMs && delayed.gapMs < fixed.gapMs && results[3].fallback);
  console.log(JSON.stringify({ name, repeats, frames, results }));
}
