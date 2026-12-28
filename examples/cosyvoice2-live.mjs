/**
 * One incremental text session. The application provides a trusted, authorised
 * HTTP/1.1 request function that accepts a relative path and fetch options.
 * It must allow concurrent connections and disable redirects, caching and retries.
 */
import { playG711 } from "./cosyvoice2-gateway.mjs";

const SESSION = "/v1/tts/stream";

async function control(request, path, signal, headers, input, expected) {
  const response = await request(path, {
    method: "POST", signal, redirect: "error",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (response.status !== expected) {
    await response.body?.cancel().catch(() => {});
    throw new Error("Speech service returned HTTP " + response.status);
  }
  return response.json();
}

async function cancel(request, headers) {
  // A caller interrupt has already stopped the main requests. The cleanup
  // request has a short independent budget and cannot replay a fragment.
  try {
    const response = await request(SESSION, {
      method: "DELETE", redirect: "error", signal: AbortSignal.timeout(2000), headers,
    });
    await response.body?.cancel();
  } catch {
    // Already closed or unreachable. Preserve the original error.
  }
}

// When the network is slower than the text source, use acknowledgement
// latency to collect adjacent pieces. No timer delays the first available
// text, and no second POST is issued until the previous one is confirmed.
async function sendReady(source, post, active) {
  let flight, queued = "", pieces = 0;
  const signal = active.signal;
  function flush() {
    if (signal.aborted || flight || !queued) return;
    const text = queued;
    queued = "";
    flight = post(text, false).then(() => {
      flight = undefined;
      flush();
    }, error => active.abort(error));
  }
  for await (const piece of source) {
    signal.throwIfAborted();
    if (typeof piece !== "string" || !piece)
      throw new TypeError("Expected a nonempty text fragment.");
    pieces++;
    // Hold up to 128 UTF-16 units plus one incoming fragment. Large
    // fragments stay intact. Resume reading when the current POST finishes.
    if (queued && queued.length + piece.length > 128) {
      await flight;
      signal.throwIfAborted();
    }
    queued += piece;
    flush();
    if (queued.length >= 128) {
      await flight;
      signal.throwIfAborted();
    }
  }
  while (flight) {
    await flight;
    signal.throwIfAborted();
  }
  return pieces;
}

/**
 * Supply the first text in 'initial'. more(signal) yields subsequent pieces,
 * including any spaces, once each. An empty final message seals the stream.
 * Set coalesce to join pieces received while a POST awaits acknowledgement.
 * Send the resulting G.711 frames to one call, in order.
 */
export async function speakLive({
  request, initial, more, send, signal, codec = "mulaw", bufferMs = 120, coalesce = false,
}) {
  if (!["alaw", "mulaw"].includes(codec) || !Number.isInteger(bufferMs) ||
      bufferMs < 0 || bufferMs > 1000 || bufferMs % 20)
    throw new RangeError("Choose a G.711 codec and a valid 20 ms buffer.");
  if (typeof send !== "function") throw new TypeError("Supply a G.711 media sink.");
  return speakDuplex({
    request, initial, more, signal, coalesce,
    async play({ request: open, signal }) {
      const startMs = performance.now();
      const response = await open(codec, signal);
      return playG711(response, send, { signal, codec, bufferMs, startMs });
    },
  });
}

/**
 * Run one bidirectional HTTP session with an application player. Call the
 * supplied media request exactly once after checking local audio capabilities.
 * The player must honour signal and consume the response before resolving.
 * Its request starts the session, so a user gesture can resume Web Audio first.
 */
export async function speakDuplex({
  request, initial, more, play, signal, coalesce = false,
}) {
  if (typeof coalesce !== "boolean") throw new TypeError("Expected a coalesce flag.");
  if (typeof request !== "function" || typeof more !== "function" || typeof play !== "function" ||
      typeof initial?.text !== "string" || !initial.text.length)
    throw new TypeError("Supply the first text, a fragment source and a player.");

  const active = new AbortController();
  const stop = () => active.abort(signal.reason);
  signal?.throwIfAborted();
  signal?.addEventListener("abort", stop, { once: true });
  let headers, sent, interrupted, local, interruptPlayer;
  let claimed = false;
  const cancellation = new Promise((_, reject) => {
    interrupted = () => reject(active.signal.reason);
    active.signal.addEventListener("abort", interrupted, { once: true });
  });

  async function supply() {
    let sequence = 1;
    async function post(text, final) {
      active.signal.throwIfAborted();
      if (typeof text !== "string" || (!text && !final))
        throw new TypeError("Expected a nonempty text fragment.");
      const ack = await control(request, SESSION + "/text", active.signal, headers,
                                { seq: sequence, text, final }, 200);
      if (ack?.accepted !== true) throw new Error("Unconfirmed text fragment.");
      sequence++;
    }
    let pieces = 0;
    const source = more(active.signal);
    if (coalesce) {
      pieces = await sendReady(source, post, active);
    } else {
      for await (const fragment of source) {
        pieces++;
        await post(fragment, false);
      }
    }
    await post("", true);
    return { fragments: sequence - 1, pieces };
  }

  async function open(codec, playerSignal = active.signal) {
    if (claimed) throw new Error("Only one audio reader is allowed.");
    if (!["opus", "pcm", "alaw", "mulaw"].includes(codec))
      throw new Error("Unsupported streaming format.");
    claimed = true;
    active.signal.throwIfAborted();
    playerSignal.throwIfAborted();
    if (playerSignal !== active.signal) {
      local = playerSignal;
      interruptPlayer = () => active.abort(local.reason);
      local.addEventListener("abort", interruptPlayer, { once: true });
    }
    const session = await control(request, SESSION, active.signal, {}, initial, 201);
    const id = session?.stream_id;
    if (typeof id !== "string" || !/^[a-f0-9]{64}$/.test(id))
      throw new Error("Invalid speech session response.");
    const stream = { "X-Stream-ID": id };
    // Creation can race an interruption. A late reply still owns a session.
    if (active.signal.aborted) {
      await cancel(request, stream);
      active.signal.throwIfAborted();
    }
    headers = stream;
    const audio = request(SESSION, {
      method: "GET", signal: active.signal, redirect: "error",
      headers: codec === "pcm" ? { ...headers } : { ...headers, "X-Audio-Format": codec },
    });
    sent = supply().catch(error => { active.abort(error); });
    return audio;
  }

  async function run() {
    const playback = await play({ request: open, signal: active.signal });
    if (!sent) throw new Error("Player did not open audio.");
    // Do not report a completed utterance until the last POST is confirmed.
    const text = await sent;
    active.signal.throwIfAborted();
    return { ...playback, ...text };
  }

  try {
    return await Promise.race([run(), cancellation]);
  } catch (error) {
    active.abort(error);
    if (headers) await cancel(request, headers);
    throw error;
  } finally {
    active.signal.removeEventListener("abort", interrupted);
    local?.removeEventListener("abort", interruptPlayer);
    signal?.removeEventListener("abort", stop);
  }
}
