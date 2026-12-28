// Run with node tests/test_cv2_live_gateway.mjs. The transport is local and synthetic.
import { speakLive } from "../examples/cosyvoice2-live.mjs";

function assert(ok, why = "unexpected exchange") {
  if (!ok) throw new Error(why);
}
function defer() {
  let resolve;
  const promise = new Promise(f => { resolve = f; });
  return { promise, resolve };
}

async function scenario(mode, codec, country) {
  const route = "/v1/tts/stream";
  const id = "a".repeat(64);
  const controller = new AbortController();
  const audio = defer(), confirm = defer(), firstSent = defer();
  const methods = [], received = [], sent = [];
  let finished = false, released = false, deletions = 0, pushes = 0;
  const bits = country === "GH" ? ["Your refund is GH", "₵3", "5.", "50."] :
                              ["Your refund is ₦", "2", "0.", "05."];
  const initial = { voice: "demo", mode: "cross_lingual",
                    text: bits[0], text_language: "en-" + country };
  const controls = value => ({ status: 200, json: async () => value });
  async function request(path, options) {
    const { method, headers, signal, body } = options;
    assert(options.redirect === "error");
    methods.push(method);
    if (methods.length === 1) {
      assert(method === "POST" && path === route && !headers["X-Stream-ID"]);
      assert(!headers["X-Audio-Format"] && JSON.parse(body).text === bits[0]);
      return { status: 201, json: async () => ({ stream_id: mode === "bad-create" ? "bad" : id }) };
    }
    assert(headers["X-Stream-ID"] === id && !path.includes(id));
    if (method === "DELETE") {
      deletions++;
      assert(path === route && !signal.aborted && !headers["X-Audio-Format"]);
      return controls({ cancelled: true });
    }
    if (method === "GET") {
      assert(path === route && headers["X-Audio-Format"] === codec);
      let reads = 0;
      const reader = {
        async read() {
          if (!reads++) {
            await audio.promise;
            return { done: false, value: new Uint8Array(160) };
          }
          if (mode === "broken") throw new Error("audio interrupted");
          return { done: true };
        },
        async cancel() { audio.resolve(); },
        releaseLock() { released = true; },
      };
      return { status: 200, headers: new Map([
        ["content-type", codec === "mulaw" ? "audio/basic" : "audio/pcma"],
        ["x-audio-format", codec], ["x-sample-rate", "8000"],
      ]), body: { getReader: () => reader } };
    }
    assert(method === "POST" && path === route + "/text" && !headers["X-Audio-Format"]);
    const packet = JSON.parse(body);
    assert(packet.seq === ++pushes);
    if (packet.final) {
      assert(packet.text === "" && pushes === bits.length && sent.length === 1);
      await confirm.promise;
      return controls({ accepted: mode !== "late-reject" });
    }
    received.push(packet.text);
    assert(received.at(-1) === bits[pushes]);
    if (mode === "lost-ack") throw new Error("lost acknowledgement");
    if (mode === "busy") return { status: 429 };
    audio.resolve();
    return controls({ accepted: true });
  }
  async function* more(signal) {
    assert(methods.includes("GET"));
    yield bits[1];
    if (mode === "hang-up") {
      controller.abort(new Error("caller hung up"));
      return;
    }
    await firstSent.promise;
    signal.throwIfAborted();
    yield bits[2];
    yield bits[3];
  }
  const job = speakLive({
    request, codec, initial, more, bufferMs: 0, signal: controller.signal,
    send(frame) {
      if (mode === "send-failure") throw new Error("gateway write failed");
      sent.push(frame);
      firstSent.resolve();
    },
  }).finally(() => { finished = true; });
  const observe = job.then(value => ({ value }), error => ({ error }));
  if (mode === "ok" || mode === "late-reject") {
    await firstSent.promise;
    for (let i = 0; i < 50 && pushes < bits.length; i++) await Promise.resolve();
    assert(released && pushes === bits.length && !finished, "must await final confirmation");
    confirm.resolve();
  }
  const { value, error } = await observe;
  if (mode === "ok") {
    assert(!error && value.samples === 160 && value.fragments === 4 && value.frames === 1);
    assert(!deletions && received.join("") === bits.slice(1).join(""));
  } else {
    const expected = {
      "bad-create": "Invalid speech session", "hang-up": "caller hung up",
      broken: "audio interrupted", "lost-ack": "lost acknowledgement", busy: "429",
      "send-failure": "gateway write failed", "late-reject": "Unconfirmed",
    };
    assert(error?.message.includes(expected[mode]), "wrong error in " + mode);
    assert(deletions === +(mode !== "bad-create"));
    if (mode === "lost-ack" || mode === "busy") assert(pushes === 1, "must not retry");
  }
}
let completed = 0;
for (const codec of ["mulaw", "alaw"])
  for (const country of ["GH", "NG"])
    for (const mode of ["ok", "bad-create", "lost-ack", "broken", "hang-up",
                        "busy", "send-failure", "late-reject"]) {
      await scenario(mode, codec, country);
      completed++;
    }
console.log("Verified", completed, "offline two-way phone sessions.");

async function burst(pieces, fault) {
  const route = "/v1/tts/stream";
  const received = [];
  const controller = new AbortController();
  let pending = 0, maxPending = 0, deletions = 0, yielded = 0, ahead = 0;
  let confirmed = 0, audioClosed = false;
  async function request(path, options) {
    const { method, body } = options;
    if (method === "DELETE") {
      deletions++;
      return { status: 200 };
    }
    if (method === "GET") {
      let sent = false;
      return {
        status: 200,
        headers: new Map([["x-sample-rate", "8000"], ["content-type", "audio/basic"],
                          ["x-audio-format", "mulaw"]]),
        body: { getReader: () => ({
          async read() {
            if (sent) return { done: true };
            sent = true;
            return { value: new Uint8Array(160) };
          },
          cancel: async () => {},
          releaseLock() { audioClosed = true; },
        }) },
      };
    }
    if (path === route)
      return { status: 201, json: async () => ({ stream_id: "b".repeat(64) }) };
    const message = JSON.parse(body);
    assert(path === route + "/text" && message.seq === received.length + 1);
    received.push(message);
    maxPending = Math.max(maxPending, ++pending);
    // Synchronous producers can fill the pending buffer before this timer.
    await new Promise(resolve => setTimeout(resolve, 0));
    pending--;
    if (fault === "lost" && message.seq === 1) throw new Error("lost acknowledgement");
    if (fault === "abort" && message.seq === 1) controller.abort(new Error("hang up"));
    confirmed += message.text.length;
    return { status: 200, json: async () => ({ accepted: true }) };
  }
  const operation = speakLive({
    request, signal: controller.signal, coalesce: true,
    initial: { voice: "demo", text_language: "en-GH", text: "Your refund is " },
    async *more(stop) {
      for (const value of pieces) {
        stop.throwIfAborted();
        yielded += value.length;
        ahead = Math.max(ahead, yielded - confirmed);
        yield value;
      }
    },
    send() {},
  });
  if (fault) {
    const error = await operation.then(() => null, e => e);
    assert(error?.message.includes(fault === "lost" ? "lost acknowledgement" : "hang up"));
    assert(deletions === 1 && received.length === 1, "do not post unconfirmed text twice");
    return;
  }
  const report = await operation;
  assert(received.map(m => m.text).join("") === pieces.join(""), "changed the supplied text");
  assert(received.at(-1).final && !received.at(-1).text && received.slice(0, -1).every(m => !m.final));
  assert(report.pieces === pieces.length && report.fragments === received.length);
  assert(maxPending === 1 && pending === 0 && !deletions && audioClosed);
  if (pieces.length > 500) {
    assert(received.length === 2 + Math.ceil((pieces.length - 1) / 128));
    assert(ahead <= 256 && received[0].text === pieces[0]);
  }
}
const chars = Array.from("GH₵35.50 on 02/03/2027. ".repeat(32));
await burst(chars);
await burst([]);
await burst(["₦", "2", "0.", "05", " for ", "Adé", "."]);
await burst(["A", " ".repeat(96), "b".repeat(257), " 🤝", "中文", "."]);
await burst(chars, "lost");
await burst(chars, "abort");
console.log("Verified burst coalescing, bounded input, cancellation and lost acknowledgements.");
