// node tests/test_cv2_speech.mjs. No model, external service or package required.
// Append --loopback for a second check over two ephemeral local HTTP ports.
import { EventEmitter, once } from "node:events";
import { createServer } from "node:http";
import { speechHandler } from "../examples/cosyvoice2-speech.mjs";

const encode = s => new TextEncoder().encode(s);
const auth = "Bearer " + "test".repeat(8);
const pcm = Uint8Array.of(0, 0, 2, 0, 255, 255, 3, 128);
const op = Uint8Array.of(79, 103, 103, 83, 0, 2, 0);
const order = { model:"cosyvoice2", input:"Ama, your refund is GH₵35.50.", voice:"demo",
                text_language:"en-GH", response_format:"pcm" };
let cases = 0;
function check(ok) { if (!ok) throw Error("Unexpected local speech response for case " + cases); }
const equal = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

async function trial(change, code, options = {}) {
  cases++;
  const params = { ...order, ...change }, opus = params.response_format === "opus";
  const raw = options.raw ?? encode(JSON.stringify(params));
  const req = {
    headers:{ authorization:auth, "content-type":options.type ?? "application/json; charset=utf-8" },
    headersDistinct:{ authorization:Array(options.auth ?? 1).fill(auth) },
    method:"POST", url:options.path ?? "/v1/audio/speech", resume() {},
    async *iterator() {
      for (let i = 0; i < raw.length; i += 3) yield raw.subarray(i, i + 3);
    },
  };
  let signal, job, requests = 0, drains = 0;
  const output = [];
  const res = Object.assign(new EventEmitter(), {
    writeHead(status, headers) { this.headersSent = true; this.code = status; this.headers = headers; },
    write(b) {
      output.push(...b);
      if (options.cancel) { this.destroy(); return true; }
      Promise.resolve().then(() => { drains++; this.emit("drain"); });
      return false;
    },
    end(message) { this.message = message; this.writableEnded = true; this.emit("close"); },
    destroy() { this.destroyed = true; this.emit("close"); },
  });
  const request = async (url, init) => {
    requests++;
    check(init.method === "POST" && init.headers.Authorization === auth);
    check(url === "http://127.0.0.1:8787/v1/tts" && init.redirect === "error");
    check(init.headers["X-Audio-Format"] === (opus ? "opus" : undefined));
    signal = init.signal;
    job = JSON.parse(init.body);
    const headers = new Map([["content-type", opus ? "audio/ogg" : "audio/pcm"],
                             ["x-sample-rate", options.rate ?? "24000"]]);
    if (opus) headers.set("x-audio-format", "opus");
    const data = options.audio ?? (opus ? op : pcm);
    const body = (async function* () {
      yield data.slice(0, 3);
      if (options.cut) throw Error("private backend context");
      if (!options.cancel && data.length && params.response_format !== "wav")
        check(output.length === 3 && drains === 1);
      yield data.slice(3);
    })();
    return { headers, body, status:options.status ?? 200 };
  };
  await speechHandler({ request })(req, res);
  check(res.code === code && requests <= 1);
  if (options.cancel || (code === 200 && options.cut)) {
    check(signal.aborted && res.destroyed && !res.writableEnded && !res.message && output.length === 3);
  } else if (code !== 200) {
    check(res.writableEnded && !output.length && JSON.parse(res.message).error.code === "local_speech_error");
    check(!res.message.includes(auth) && !res.message.includes(order.input) && !res.message.includes("private"));
    check(!requests || signal.aborted);
    if (code < 500 && !options.status) check(requests === 0);
  } else {
    check(res.writableEnded && !signal.aborted && drains >= 2 && job.text === params.input);
    check(job.mode === (params.mode ?? (params.instructions ? "instruct2" : "cross_lingual")));
    check(job.instruct_text === params.instructions && job.seed === params.seed);
    check(job.text_language === params.text_language && job.voice === params.voice);
    const wav = params.response_format === "wav";
    check(job.speed === (params.speed ?? 1) && job.stream === (!wav && job.speed === 1));
    if (wav) {
      const v = new DataView(Uint8Array.from(output).buffer);
      check(v.getUint32(0) === 0x52494646 && v.getUint32(8) === 0x57415645);
      check(v.getUint32(4,true) === pcm.length + 36 && v.getUint32(40,true) === pcm.length);
      check(v.getUint16(22,true) === 1 && v.getUint32(24,true) === 24000 && v.getUint16(34,true) === 16);
      check(res.headers["Content-Type"] === "audio/wav" && +res.headers["Content-Length"] === output.length);
    }
    check(equal(output.slice(wav ? 44 : 0), opus ? op : pcm));
  }
}

for (const response_format of ["pcm", "opus", "wav"]) {
  await trial({ response_format }, 200);
  await trial({ response_format, input:"Adé, the change is ₦0.50.", text_language:"en-NG",
                instructions:"Read it slowly.", seed:38 }, 200);
  await trial({ response_format, mode:"zero_shot", speed:1.2 }, 200);
  await trial({ response_format, mode:"sft", speed:0.5, seed:0 }, 200);
  await trial({ response_format }, response_format === "wav" ? 502 : 200, { cut:true });
}
for (const change of [
  { input:"" }, { input:"x".repeat(4097) }, { voice:{} }, { input:"\ud800" }, { seed:2**53 },
  { model:"missing" }, { speed:0.25 }, { speed:"1" }, { mode:"sft", instructions:"Read." },
  { mode:"instruct2" }, { text_language:"unknown" }, { response_format:undefined },
  { response_format:"mp3" }, { stream_format:"sse" }, { prompt_wav:"never" },
]) await trial(change, 400);
for (const status of [400, 401, 413, 429, 503, 504]) await trial({}, status, { status });
await trial({}, 415, { type:"text/plain" });
await trial({}, 401, { auth:0 });
await trial({}, 401, { auth:2 });
await trial({}, 404, { path:"/v1/models" });
await trial({}, 400, { raw:Uint8Array.of(0xff) });
await trial({}, 502, { rate:"8000" });
await trial({}, 502, { audio:new Uint8Array() });
await trial({ response_format:"wav" }, 502, { audio:pcm.slice(1) });
await trial({}, 200, { cancel:true });
console.log("Verified", cases, "local speech adapter scenarios.");

async function loopback() {
  const servers = [];
  async function start(handler) {
    const server = createServer(handler);
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    servers.push(server);
    return server.address().port;
  }
  try {
    const upstream = await start(async (req, res) => {
      const blocks = [];
      for await (const block of req) blocks.push(block);
      const job = JSON.parse(Buffer.concat(blocks).toString("utf8"));
      check(req.headers.authorization === auth && req.url === "/v1/tts" && job.text === order.input);
      res.writeHead(200, { "Content-Type":"audio/pcm", "X-Sample-Rate":"24000" });
      res.write(pcm.slice(0, 3));
      res.end(pcm.slice(3));
    });
    const port = await start(speechHandler({ upstream }));
    for (const format of ["pcm", "wav"]) {
      const r = await fetch("http://127.0.0.1:" + port + "/v1/audio/speech", {
        method:"POST", headers:{ Authorization:auth, "Content-Type":"application/json" },
        body:JSON.stringify({ ...order, response_format:format }), signal:AbortSignal.timeout(5000),
      });
      check(r.status === 200);
      const result = new Uint8Array(await r.arrayBuffer());
      check(equal(result.slice(format === "wav" ? 44 : 0), pcm));
    }
  } finally {
    for (const server of servers) { server.close(); server.closeAllConnections(); }
  }
  console.log("Verified local HTTP PCM and WAV.");
}
if (process.argv.includes("--loopback")) await loopback();
