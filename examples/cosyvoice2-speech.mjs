// Node.js 20+. Optional loopback adapter for audio.speech.create.
// No service discovery. Only the configured local AscendVox process receives requests.
import { createServer, request as post } from "node:http";
import { once } from "node:events";
import { fileURLToPath } from "node:url";

const fields = new Set(["model", "input", "voice", "instructions", "speed", "response_format",
                        "stream_format", "text_language", "mode", "seed"]);
const maxRequest = 96 * 1024;
const maxWav = 64 * 1024 * 1024;
const encoder = new TextEncoder();
class Failure extends Error {
  constructor(status, message, param = null) {
    super(message);
    this.status = status;
    this.param = param;
  }
}

function requireField(ok, param, message) {
  if (!ok) throw new Failure(400, message, param);
}

function validText(s, bound) {
  return typeof s === "string" && s.trim() && !/[\u0000\ud800-\udfff]/u.test(s) &&
         Array.from(s).length <= bound;
}

function prepare(input) {
  requireField(input && typeof input === "object" && !Array.isArray(input) &&
               Object.keys(input).every(key => fields.has(key)), null, "Unsupported speech request fields.");
  const { model, voice, instructions, response_format: format, speed = 1,
          stream_format: delivery = "audio", text_language = "auto", seed,
          mode = instructions === undefined ? "cross_lingual" : "instruct2" } = input;
  requireField(model === "cosyvoice2", "model", "Select the local cosyvoice2 deployment.");
  requireField(validText(input.input, 4096), "input", "Supply 1 to 4096 characters.");
  requireField(validText(voice, 256), "voice", "Supply an authorised local voice ID.");
  requireField(["pcm", "opus", "wav"].includes(format), "response_format",
               "Explicitly choose pcm, opus or wav. The default MP3 format is unavailable.");
  requireField(delivery === "audio", "stream_format", "Only audio delivery is supported.");
  requireField(typeof speed === "number" && speed >= 0.5 && speed <= 2, "speed", "Use 0.5 to 2.");
  requireField(["auto", "en", "zh", "en-GH", "en-NG"].includes(text_language),
               "text_language", "Unsupported reading convention.");
  requireField(["cross_lingual", "zero_shot", "sft", "instruct2"].includes(mode),
               "mode", "Unsupported local synthesis mode.");
  requireField(mode === "instruct2" ? validText(instructions, 1024) : instructions === undefined,
               "instructions", "Use 1 to 1024 characters only with instruct2.");
  requireField(seed === undefined || (Number.isSafeInteger(seed) && seed >= 0),
               "seed", "Use a non-negative safe integer.");
  const job = { text:input.input, mode, voice, text_language, speed, stream:format !== "wav" && speed === 1 };
  if (instructions !== undefined) job.instruct_text = instructions;
  if (seed !== undefined) job.seed = seed;
  return { job, format };
}

async function payload(req) {
  const media = req.headers["content-type"]?.split(";")[0].trim().toLowerCase();
  if (media !== "application/json" || req.headers["content-encoding"])
    throw new Failure(415, "Send an uncompressed JSON request.");
  if (Number(req.headers["content-length"]) > maxRequest)
    throw new Failure(413, "Request too large.");
  const decoder = new TextDecoder("utf-8", { fatal:true });
  let size = 0, data = "";
  try {
    for await (const block of req.iterator({ destroyOnReturn:false })) {
      size += block.length;
      if (size > maxRequest) throw new Failure(413, "Request too large.");
      data += decoder.decode(block, { stream:true });
    }
    return JSON.parse(data + decoder.decode());
  } catch (error) {
    if (error instanceof Failure) throw error;
    throw new Failure(400, "Invalid UTF-8 JSON.");
  }
}

function waveHeader(bytes) {
  const b = new Uint8Array(44), v = new DataView(b.buffer);
  b.set(encoder.encode("RIFF"), 0);
  b.set(encoder.encode("WAVEfmt "), 8);
  b.set(encoder.encode("data"), 36);
  for (const [pos, value] of [[4, bytes + 36], [16, 16], [24, 24000], [28, 48000], [40, bytes]])
    v.setUint32(pos, value, true);
  for (const [pos, value] of [[20, 1], [22, 1], [32, 2], [34, 16]])
    v.setUint16(pos, value, true);
  return b;
}

async function relay(source, res, format, signal) {
  const opus = format === "opus", wav = format === "wav";
  const type = opus ? "audio/ogg" : "audio/pcm";
  const code = source.status;
  if (code !== 200) {
    const message = {
      400:"Check the local voice ID and synthesis options.", 401:"Local authentication failed.",
      403:"Voice service access denied.", 413:"Input too long for this service.",
      429:"Voice service busy.", 501:"Requested encoder unavailable.",
      503:"Voice service unavailable.", 504:"Voice service timeout.",
    }[code];
    throw new Failure(message ? code : 502, message || "Synthesis failed.");
  }
  const h = source.headers;
  if (!source.body || h.get("content-type")?.split(";")[0].trim() !== type ||
      h.get("x-sample-rate") !== "24000" ||
      (opus ? h.get("x-audio-format") !== "opus" : h.has("x-audio-format")))
    throw new Failure(502, "Unexpected voice service response.");
  const headers = { "Content-Type":wav ? "audio/wav" : type, "Cache-Control":"no-store" };
  if (!opus) headers["X-Sample-Rate"] = "24000";
  let size = 0;
  const chunks = [];
  async function send(bytes) {
    signal.throwIfAborted();
    if (!res.write(bytes)) await once(res, "drain", { signal });
  }
  for await (const block of source.body) {
    signal.throwIfAborted();
    if (!block.length) continue;
    size += block.length;
    if (wav) {
      if (size > maxWav) throw new Failure(413, "Use pcm for long output.");
      chunks.push(block);
    } else {
      if (!res.headersSent) res.writeHead(200, headers);
      await send(block);
    }
  }
  if (!size || (!opus && size % 2)) throw new Failure(502, "Incomplete speech.");
  if (wav) {
    res.writeHead(200, { ...headers, "Content-Length":String(size + 44) });
    await send(waveHeader(size));
    for (const block of chunks) await send(block);
  }
  res.end();
}

function port(n) {
  if (!Number.isInteger(n) || n < 1 || n > 65535) throw Error("Invalid local port.");
  return n;
}

function localPost(url, { headers, body, signal }) {
  const bytes = encoder.encode(body);
  return new Promise((resolve, reject) => {
    // One direct connection. Never follow redirects or forward unrelated caller headers.
    const req = post(url, {
      method:"POST", agent:false, signal, headers:{ ...headers, "Content-Length":bytes.length },
    }, response => {
      resolve({ status:response.statusCode, headers:new Map(Object.entries(response.headers)),
                body:response });
    });
    req.once("error", reject);
    req.end(bytes);
  });
}

export function speechHandler({ upstream = 8787, request = localPost } = {}) {
  const url = "http://127.0.0.1:" + port(upstream) + "/v1/tts";
  return async (req, res) => {
    const active = new AbortController();
    const stop = () => { if (!res.writableEnded) active.abort(); };
    res.once("close", stop);
    try {
      if (req.method !== "POST" || req.url !== "/v1/audio/speech")
        throw new Failure(404, "Use POST /v1/audio/speech.");
      const authorization = req.headers.authorization;
      if (req.headersDistinct.authorization?.length !== 1 || !/^Bearer [!-~]+$/i.test(authorization))
        throw new Failure(401, "Supply the local service credential.");
      const { job, format } = prepare(await payload(req));
      active.signal.throwIfAborted();
      const headers = { "Content-Type":"application/json", Authorization:authorization };
      if (format === "opus") headers["X-Audio-Format"] = "opus";
      const source = await request(url, {
        method:"POST", redirect:"error", headers, body:JSON.stringify(job), signal:active.signal,
      });
      await relay(source, res, format, active.signal);
    } catch (error) {
      active.abort();
      if (res.headersSent) {
        // Never append JSON to audio or silently terminate an interrupted clip as success.
        res.destroy();
      } else if (!res.destroyed) {
        req.resume();
        const failure = error instanceof Failure ? error : new Failure(502, "Local synthesis unavailable.");
        const { status, message, param } = failure;
        const type = status === 401 ? "authentication_error" : status === 429 ? "rate_limit_error" :
                     status >= 500 ? "server_error" : "invalid_request_error";
        res.writeHead(status, { "Content-Type":"application/json", "Cache-Control":"no-store",
                                "x-should-retry":"false", Connection:"close" });
        res.end(JSON.stringify({ error:{ message, type, param, code:"local_speech_error" } }));
      }
    } finally {
      res.removeListener("close", stop);
    }
  };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [listen = "8788", backend = "8787", ...extra] = process.argv.slice(2);
  if (extra.length || Number(listen) === Number(backend))
    throw Error("Use separate local ports: node cosyvoice2-speech.mjs [LISTEN] [UPSTREAM]");
  const server = createServer(speechHandler({ upstream:port(Number(backend)) }));
  server.maxConnections = 64;
  server.listen(port(Number(listen)), "127.0.0.1", () => {
    console.log("Listening on http://127.0.0.1:" + server.address().port + "/v1");
  });
}
