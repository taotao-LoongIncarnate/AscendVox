/**
 * Load only the approved G.711 tracks from one extracted prompts ZIP.
 * Node 20+. The application supplies read(relativePath) for a trusted, private
 * directory. Never use caller input as a path or send the source WAV to a call.
 */
import { playG711 } from "./cosyvoice2-gateway.mjs";

const CODECS = new Map([
  ["alaw",  { ext: ".alaw", mime: "audio/pcma",  silence: 0xd5 }],
  ["mulaw", { ext: ".ulaw", mime: "audio/basic", silence: 0xff }],
]);

function requireMenu(ok) {
  if (!ok) throw new Error("Invalid or incomplete approved prompt menu.");
}

async function digest(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(hash, x => x.toString(16).padStart(2, "0")).join("");
}

export async function loadApprovedMenu({ read, codec }) {
  const info = CODECS.get(codec);
  if (!info || typeof read !== "function") throw new TypeError("Supply a reader and alaw or mulaw.");
  const text = new TextDecoder("utf-8", { fatal: true });
  const manifest = JSON.parse(text.decode(await read("manifest.json")));
  requireMenu(manifest?.source_hz === 24000 && manifest.phone_hz === 8000 && manifest.channels === 1 &&
    Array.isArray(manifest.entries) && manifest.entries.length > 0 && manifest.entries.length <= 256);
  const pins = new Map();
  for (const line of text.decode(await read("SHA256SUMS")).trimEnd().split(/\r?\n/)) {
    const [pin, name] = line.split("  ");
    requireMenu(name && /^[0-9a-f]{64}$/.test(pin) && !pins.has(name));
    pins.set(name, pin);
  }

  const clips = new Map(), ids = new Set();
  let samples = 0, bytes = 0;
  for (const entry of manifest.entries) {
    const { id, source_samples: n, phone_padding_samples: pad, phone_frames_20ms: frames } = entry;
    requireMenu(typeof id === "string" && /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(id) &&
      !ids.has(id.toLowerCase()) && Number.isInteger(n) && n > 0 && n <= 60 * 24000);
    ids.add(id.toLowerCase());
    const count = Math.ceil(n / 3);
    samples += n;
    requireMenu(samples <= 600 * 24000 && frames === Math.ceil(count / 160) && pad === frames * 160 - count);
    const path = "phone/" + id + info.ext;
    const pin = pins.get(path);
    requireMenu(pin);
    // A Node Buffer.slice() would share its storage with the reader.
    const data = Uint8Array.from(await read(path));
    requireMenu(data.length === frames * 160 && await digest(data) === pin &&
      data.subarray(count).every(x => x === info.silence));
    // The sender restores the approved final padding and excludes those
    // silent samples from the energy calculation.
    clips.set(id, data.subarray(0, count));
    bytes += data.length;
  }

  async function play(id, send, { signal, timer } = {}) {
    const clip = clips.get(id);
    if (!clip) throw new RangeError("Unknown approved prompt.");
    signal?.throwIfAborted();
    const startMs = timer ? timer.now() : performance.now();
    // The default stream queues a view, with no full recording copy per call.
    // Each call has an independent reader. playG711 copies each outgoing frame.
    const body = new ReadableStream({
      start(controller) { controller.enqueue(clip); controller.close(); },
    });
    const response = new Response(body, { headers: {
      "Content-Type": info.mime, "X-Audio-Format": codec, "X-Sample-Rate": "8000",
    } });
    const report = await playG711(response, send, { codec, startMs, signal, timer, bufferMs: 0 });
    return { ...report, source: "approved", codec };
  }

  return Object.freeze({ ids: Object.freeze([...clips.keys()]), bytes, codec, play });
}
