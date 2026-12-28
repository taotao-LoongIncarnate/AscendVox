// node tests/test_cv2_mobile.mjs. Exercises clocks and byte boundaries without a browser or network.
import { speakDuplex } from "../examples/cosyvoice2-live.mjs";
import { playMobile } from "../examples/cosyvoice2-mobile.mjs";

function assert(ok, message = "unexpected audio") {
  if (!ok) throw new Error(message);
}
function join(parts) {
  const all = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const block of parts) { all.set(block, offset); offset += block.length; }
  return all;
}

// Independent bit-at-a-time CRC for synthetic pages.
function page(seq, flags, granule, packets) {
  const lacing = [];
  for (const packet of packets) {
    let n = packet.length;
    while (n >= 255) { lacing.push(255); n -= 255; }
    lacing.push(n);
  }
  const data = join([new Uint8Array(27), lacing, ...packets]);
  data.set([79, 103, 103, 83, 0, flags]);
  const view = new DataView(data.buffer);
  view.setUint32(6, granule, true);
  view.setUint32(14, 137, true);
  view.setUint32(18, seq, true);
  data[26] = lacing.length;
  let crc = 0;
  for (const value of data) {
    crc ^= value << 24;
    for (let b = 0; b < 8; b++)
      crc = (crc << 1) ^ ((crc & 0x80000000) ? 0x04c11db7 : 0);
  }
  view.setUint32(22, crc, true);
  return data;
}
const head = page(0, 2, 0, [[79,112,117,115,72,101,97,100,1,1,56,1,192,93,0,0,0,0,0]]);
const tags = page(1, 0, 0, [[79,112,117,115,84,97,103,115,0,0,0,0,0,0,0,0]]);
const one = [248, 255, 254]; // 20 ms
const multi = new Uint8Array(300).fill(0);
multi[0] = 248;
const first = page(2, 0, 3840, [one, one, multi, one]);
const last = page(3, 4, 6552, [one, one, one]);
const long = join([head, tags, first, last]);
const short = join([head, tags, page(2, 4, 792, [one])]);

let supported = true, closed = 0;
globalThis.EncodedAudioChunk = class {
  constructor({ data, type, timestamp }) {
    assert(type === "key" && data[0] === 248);
    this.timestamp = timestamp;
  }
};
globalThis.AudioDecoder = class {
  static async isConfigSupported() { return { supported }; }
  constructor({ output }) {
    this.output = output;
    this.seq = 0;
    this.pending = Promise.resolve();
    this.decodeQueueSize = 0;
  }
  configure(config) {
    assert(!config.description && config.codec === "opus" && config.sampleRate === 48000);
  }
  decode(chunk) {
    const offset = 960 * this.seq++;
    assert(chunk.timestamp === offset / 48 * 1000);
    this.decodeQueueSize++;
    this.pending = this.pending.then(() => {
      this.decodeQueueSize--;
      this.ondequeue();
      this.output({
        sampleRate: 48000, numberOfChannels: 1, numberOfFrames: 960,
        copyTo(out, { planeIndex, frameOffset, frameCount, format }) {
          assert(planeIndex === 0 && frameCount === out.length && format === "f32-planar");
          for (let i = 0; i < out.length; i++) out[i] = (offset + frameOffset + i) / 8192;
        },
        close() { closed++; },
      });
    });
  }
  flush() { return this.pending; }
  close() { this.state = "closed"; }
};

function speaker() {
  const ctx = {
    state: "running", currentTime: 0, output: [], scheduled: [], stopped: 0,
    addEventListener(_, cb) { this.listener = cb; },
    removeEventListener(_, cb) { assert(this.listener === cb); this.listener = null; },
    createBuffer(channels, n, rate) {
      assert(channels === 1);
      const data = new Float32Array(n);
      return { data, rate, getChannelData: () => data };
    },
    createBufferSource() {
      return {
        connect() {}, disconnect() {}, stop() { ctx.stopped++; },
        start(time) {
          ctx.scheduled.push(time);
          ctx.output.push(this.buffer);
          setTimeout(() => {
            ctx.currentTime = time + this.buffer.data.length / this.buffer.rate;
            this.onended();
          }, 0);
        },
      };
    },
  };
  return ctx;
}
function transport(media, cut, bytes) {
  const network = { requests: 0, cancelled: 0, released: 0 };
  let pos = 0;
  network.request = async (format, signal) => {
    network.requests++;
    assert(format === media && !signal.aborted);
    const headers = new Map([["x-sample-rate", "24000"],
                             ["content-type", media === "opus" ? "audio/ogg" : "audio/pcm"]]);
    if (media === "opus") headers.set("x-audio-format", "opus");
    return {
      status: 200, headers,
      body: { getReader: () => ({
        async read() {
          if (pos >= bytes.length) return { done: true };
          const value = bytes.subarray(pos, pos + cut);
          pos += value.length;
          return { value };
        },
        async cancel() { network.cancelled++; },
        releaseLock() { network.released++; },
      }) },
    };
  };
  return network;
}

let cases = 0;
for (const [bytes, frames] of [[long, 6240], [short, 480]]) {
  for (const cut of [1, 2, 26, 27, 28, 47, 160, 255, 384, 4096]) {
    const context = speaker(), net = transport("opus", cut, bytes);
    const report = await playMobile({ context, request: net.request });
    assert(net.requests === 1 && net.released === 1 && net.cancelled === 0 && !context.listener);
    assert(report.samples === frames && report.bytes === bytes.length && report.gaps === 0);
    let read = 0;
    for (const [i, block] of context.output.entries()) {
      assert(block.rate === 48000 && Math.abs(context.scheduled[i] - (0.02 + read / 48000)) < 1e-8);
      for (const value of block.data) assert(value === (312 + read++) / 8192, "trimmed wrong sample");
    }
    assert(read === frames);
    cases++;
  }
}
assert(closed === 80);
// 312 samples of Opus pre-skip leave 13.5 ms in the first packet. With
// 20 ms lead, a 40 ms margin immediately schedules the next intact packet.
{
  const context = speaker(), net = transport("opus", 47, long);
  const stats = await playMobile({ context, request: net.request, bufferMs: 0, flushAheadMs: 40 });
  assert(stats.earlyBuffers === 1 && !stats.earlyDisabled && stats.gaps === 0);
  assert(stats.scheduledBuffers === context.output.length && stats.samples === 6240);
  let read = 0;
  for (const [i, block] of context.output.entries()) {
    assert(Math.abs(context.scheduled[i] - (0.02 + read / 48000)) < 1e-8);
    for (const value of block.data) assert(value === (312 + read++) / 8192);
  }
  assert(read === 6240 && closed === 87);
}
const damaged = long.slice();
damaged[damaged.length - 5] ^= 1;
for (const data of [long.slice(0, -1), damaged, join([long, one]),
                    join([head, tags, last]), join([head, tags, page(2, 4, 1000, [one])])]) {
  const context = speaker(), net = transport("opus", 41, data);
  const failed = await playMobile({ context, request: net.request, bufferMs: 20 })
    .then(() => false, () => true);
  assert(failed && net.requests === 1 && net.cancelled && net.released && !context.listener);
  if (context.output.length) assert(context.stopped);
}

supported = false;
const pcm = Uint8Array.of(0, 128, 255, 255, 0, 0, 210, 4, 255, 127);
for (let cut = 1; cut <= pcm.length; cut++) {
  const context = speaker(), net = transport("pcm", cut, pcm);
  const stats = await playMobile({ context, request: net.request });
  assert(stats.format === "pcm" && stats.rate === 24000 && stats.samples === 5);
  const raw = Array.from(context.output[0].data, n => n * 32768);
  assert(raw.join() === "-32768,-1,0,1234,32767");
  cases++;
}
const never = transport("pcm", 1, pcm);
await playMobile({ context: speaker(), request: never.request, format: "opus" }).catch(() => {});
assert(!never.requests);
const half = transport("pcm", 3, pcm.slice(0, -1));
const incomplete = await playMobile({ context: speaker(), request: half.request }).then(() => false, () => true);
assert(incomplete && half.cancelled && half.released);
const end = new AbortController(), playing = speaker();
const cancel = transport("pcm", 3840, new Uint8Array(96000));
const request = playMobile({ context: playing, request: cancel.request, signal: end.signal });
setTimeout(() => end.abort(new Error("interrupted by listener")), 0);
const interrupted = await request.then(() => null, e => e);
assert(interrupted?.message === "interrupted by listener" && playing.stopped && cancel.cancelled);
console.log("Verified", cases, "mobile layouts plus truncation, corruption, fallback and interruption.");

// The first window above threshold starts after one network stall.
// A second stall adds to the total without moving that first signal.
{
  const context = speaker();
  const data = new Uint8Array(3 * 3840);
  for (let i = 3841; i < data.length; i += 2) data[i] = 16;
  const net = transport("pcm", 3840, data);
  const stats = await playMobile({
    context, format: "pcm", bufferMs: 0,
    async request(...args) {
      const response = await net.request(...args);
      const reader = response.body.getReader();
      const times = [0, 0.154, 0.300, 0.300];
      const read = reader.read.bind(reader);
      reader.read = () => { context.currentTime = times.shift(); return read(); };
      response.body.getReader = () => reader;
      return response;
    },
  });
  assert(stats.onsetMs === 80 && stats.gaps === 2);
  assert(Math.abs(stats.firstEnergyMs - stats.scheduledMs - 154) < 1e-6);
  assert(Math.abs(stats.maxGapMs - 74) < 1e-6 && Math.abs(stats.totalGapMs - 140) < 1e-6);
}
for (const cut of [19, 961, 3840]) {
  const data = new Uint8Array(960 * 7 + 2);
  for (const signal of [false, true]) {
    if (signal) data[data.length - 1] = 64;
    const net = transport("pcm", cut, data);
    const report = await playMobile({ context: speaker(), request: net.request, bufferMs: 0 });
    assert(report.onsetMs === (signal ? 140 : null) && report.gaps === 0);
    assert(report.firstEnergyMs === (signal ? report.scheduledMs + 140 : null));
  }
}

function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
}

// The text source deliberately stops until the first Web Audio buffer is
// scheduled. Serialising audio after the final POST would deadlock here.
async function duplex(mode, country, format) {
  const route = "/v1/tts/stream";
  const id = "f".repeat(64);
  const context = speaker();
  const start = deferred(), next = deferred();
  const stop = new AbortController();
  const bits = country === "GH" ? ["Ama, the refund is GH", "₵", "35.", "50."] :
                                  ["Adé, the refund is ₦", "2", "0.", "05."];
  const isOpus = format === "opus";
  supported = isOpus;
  const audio = isOpus ? long : new Uint8Array(9600);
  const net = transport(format, 257, audio);
  const create = context.createBufferSource.bind(context);
  context.createBufferSource = () => {
    const node = create(), begin = node.start.bind(node);
    node.start = at => { begin(at); start.resolve(); };
    return node;
  };
  let creations = 0, getters = 0, cancelled = 0, final = false;
  const input = [];
  const request = async (path, { method, headers, signal, body, redirect }) => {
    assert(redirect === "error");
    if (!creations) {
      assert(method === "POST" && path === route && !headers["X-Stream-ID"]);
      const data = JSON.parse(body);
      assert(!headers["X-Audio-Format"] && data.text === bits[0] &&
             data.text_language === "en-" + country);
      creations++;
      return { status: 201, json: async () => ({ stream_id: id }) };
    }
    assert(headers["X-Stream-ID"] === id && !path.includes(id));
    if (method === "GET") {
      assert(path === route && !getters++ && !signal.aborted);
      assert(isOpus ? headers["X-Audio-Format"] === "opus" : !("X-Audio-Format" in headers));
      if (mode === "unavailable") return { status: 501, headers: new Map() };
      await next.promise;
      return net.request(format, signal);
    }
    assert(!headers["X-Audio-Format"]);
    if (method === "DELETE") {
      assert(path === route && !signal.aborted);
      cancelled++;
      return { status: 200 };
    }
    assert(path === route + "/text" && method === "POST");
    const piece = JSON.parse(body);
    assert(piece.seq === input.length + 1 && !final);
    input.push(piece.text);
    final = piece.final;
    next.resolve();
    if (mode === "lost") throw new Error("missing ack");
    if (final) assert(context.output.length && !piece.text);
    return { status: 200, json: async () => ({ accepted: !(final && mode === "negative") }) };
  };
  const result = await speakDuplex({
    request, signal: stop.signal, coalesce: true,
    initial: { voice: "demo", text: bits[0], text_language: "en-" + country, mode: "cross_lingual" },
    async *more(signal) {
      assert(getters === 1);
      yield bits[1];
      await Promise.race([start.promise, new Promise(resolve =>
        signal.addEventListener("abort", resolve, { once: true }))]);
      signal.throwIfAborted();
      if (mode === "interrupt") stop.abort(new Error("listener stopped"));
      yield bits[2];
      yield bits[3];
    },
    play: media => playMobile({ ...media, context, bufferMs: 20 }),
  }).then(value => ({ value }), error => ({ error }));
  const { value, error } = result;
  assert(creations === 1 && getters === 1 && !context.listener);
  if (mode === "ok") {
    assert(!error && !cancelled && final && input.join("") === bits.slice(1).join(""));
    assert(value.format === format && value.pieces === 3 && value.fragments === input.length);
    assert(value.samples === (isOpus ? 6240 : 4800) && net.released === 1);
    assert(isOpus ? value.onsetMs === 0 : value.onsetMs === null);
  } else {
    const expected = { interrupt: "listener stopped", lost: "missing ack",
                       negative: "Unconfirmed", unavailable: "Unexpected speech" };
    assert(error?.message.includes(expected[mode]), "wrong error for " + mode + " " + format);
    assert(cancelled === 1);
    if (mode === "lost") assert(input.length === 1);
  }
}

let sessions = 0;
for (const country of ["GH", "NG"])
  for (const format of ["opus", "pcm"])
    for (const mode of ["ok", "interrupt", "negative", "lost", "unavailable"]) {
      await duplex(mode, country, format);
      sessions++;
    }

supported = false;
let created = false;
const decline = await speakDuplex({
  initial: { text: "Your refund is " }, async *more() {},
  request() { created = true; throw new Error("unexpected request"); },
  play: media => playMobile({ ...media, context: speaker(), format: "opus" }),
}).then(() => null, e => e);
assert(!created && decline?.message.includes("unavailable"));

// A late creation reply can still carry a live handle. Drop that session
// without sending a second create, a text fragment or a GET.
{
  const created = deferred(), release = deferred(), deleted = deferred();
  const signal = new AbortController();
  let calls = 0;
  const pending = speakDuplex({
    request: async (path, options) => {
      calls++;
      if (options.method === "POST") {
        created.resolve();
        await release.promise;
        return { status: 201, json: async () => ({ stream_id: "4".repeat(64) }) };
      }
      assert(options.method === "DELETE" && !options.signal.aborted);
      deleted.resolve();
      return { status: 200 };
    },
    initial: { text: "Hello" }, async *more() {},
    signal: signal.signal,
    play: media => playMobile({ ...media, context: speaker(), format: "pcm" }),
  }).then(() => null, e => e);
  await created.promise;
  signal.abort(new Error("stopped during creation"));
  const issue = await pending;
  release.resolve();
  await deleted.promise;
  assert(calls === 2 && issue.message === "stopped during creation");
}
console.log("Verified", sessions, "incremental mobile sessions, late creation and signal timing.");
