/**
 * Receive one response from a trusted AscendVox application gateway.
 * No third-party player or audio upload. Keep the service token on the server.
 * Call playMobile from a user gesture with a reusable AudioContext.
 */
const OPUS = { codec: "opus", numberOfChannels: 1, sampleRate: 48000 };

function need(test, reason) {
  if (!test) throw new Error(reason);
}

function starts(bytes, text) {
  for (let i = 0; i < text.length; i++)
    if (bytes[i] !== text.charCodeAt(i)) return false;
  return true;
}

// RFC 3533 Ogg page checksum, with the checksum field itself treated as zero.
const CRC = Uint32Array.from({ length: 256 }, (_, i) => {
  let n = i << 24;
  for (let bit = 0; bit < 8; bit++)
    n = (n << 1) ^ (n < 0 ? 0x04c11db7 : 0);
  return n >>> 0;
});
function checksum(page) {
  let crc = 0;
  for (let i = 0; i < page.length; i++) {
    const byte = i >= 22 && i < 26 ? 0 : page[i];
    crc = (crc << 8) ^ CRC[(crc >>> 24) ^ byte];
  }
  return crc >>> 0;
}

// Opus packet duration on the 48 kHz clock (RFC 6716, section 3).
function duration(packet) {
  const config = packet[0] >>> 3;
  const unit = config >= 16 ? 120 << (config & 3)
    : config >= 12 ? 480 << (config & 1) : [480, 960, 1920, 2880][config & 3];
  const count = [1, 2, 2, packet[1] & 63][packet[0] & 3];
  need(packet.length && count > 0 && count * unit <= 5760, "Invalid Opus duration.");
  return count * unit;
}

// The kit emits complete packets on each page of one logical mono stream.
// Keep at most one partial page. All packet views expire when feed resumes.
class OggReader {
  page = new Uint8Array(27 + 255 + 255 * 255);
  used = 0;
  want = 27;
  seq = 0;
  skip = 0;
  valid = 0;
  ticks = 0;
  ended = false;

  parse(submit) {
    const page = this.page.subarray(0, this.used);
    const view = new DataView(page.buffer, page.byteOffset, page.byteLength);
    const flags = page[5];
    const serial = view.getUint32(14, true);
    if (!this.seq) this.serial = serial;
    need(serial === this.serial && view.getUint32(18, true) === this.seq &&
      (this.seq ? flags === 0 || flags === 4 : flags === 2), "Broken Ogg sequence.");
    need(view.getUint32(22, true) === checksum(page), "Damaged Ogg page.");
    const packets = [];
    let start = 27 + page[26], end = start;
    for (const length of page.subarray(27, start)) {
      end += length;
      if (length < 255) {
        packets.push(page.subarray(start, end));
        start = end;
      }
    }
    need(start === page.length && packets.length, "Expected complete Opus packets.");
    const first = packets[0];
    if (!this.seq) {
      const head = new DataView(first.buffer, first.byteOffset, first.length);
      need(packets.length === 1 && first.length === 19 && starts(first, "OpusHead") &&
           first[8] === 1 && first[9] === 1 && head.getUint32(12, true) === 24000 &&
           !head.getInt16(16, true) && !first[18], "Expected mono AscendVox Opus.");
      this.skip = head.getUint16(10, true);
    } else if (this.seq === 1) {
      need(packets.length === 1 && !flags && starts(first, "OpusTags"), "Missing Opus tags.");
    } else {
      const previous = this.ticks;
      const lengths = packets.map(duration);
      const total = lengths.reduce((a, b) => a + b, previous);
      const granule = view.getUint32(6, true);
      this.ended = flags === 4;
      need(!view.getUint32(10, true) && granule >= previous &&
           (this.ended ? granule <= total : granule === total), "Invalid Opus sample positions.");
      // Set the upper bound before decoding. EOS can discard trailing samples
      // from the final packet, including on a one-page recording.
      this.valid = granule;
      packets.forEach((packet, i) => {
        submit(packet, this.ticks);
        this.ticks += lengths[i];
      });
    }
    this.seq++;
  }

  async feed(bytes, submit, capacity) {
    for (let i = 0; i < bytes.length;) {
      need(!this.ended, "Data after Opus stream end.");
      const count = Math.min(bytes.length - i, this.want - this.used);
      this.page.set(bytes.subarray(i, i + count), this.used);
      this.used += count;
      i += count;
      if (this.used !== this.want) continue;
      if (this.used === 27) {
        need(starts(this.page, "OggS") && !this.page[4] && this.page[26], "Invalid Ogg header.");
        this.want += this.page[26];
      } else if (this.used === 27 + this.page[26]) {
        for (const n of this.page.subarray(27, this.used)) this.want += n;
        need(this.want > this.used, "Empty Ogg page.");
      } else {
        this.parse(submit);
        this.used = 0;
        this.want = 27;
        await capacity();
      }
    }
  }

  finish() {
    need(!this.used && this.ended && this.valid > this.skip &&
         (this.valid - this.skip) % 2 === 0, "Incomplete 24 kHz recording.");
  }
}

/**
 * request(format, signal) must return a fetch Response. For "opus" ask
 * the gateway for X-Audio-Format: opus. For "pcm" use its ordinary output.
 * No request is retried and no audio is retained after playback.
 */
export async function playMobile({
  context, request, signal, format = "auto", bufferMs = 120, flushAheadMs = 0,
}) {
  need(typeof request === "function" && ["auto", "opus", "pcm"].includes(format),
       "Supply a request and a supported format.");
  need(Number.isInteger(bufferMs) && bufferMs >= 0 && bufferMs <= 1000, "Invalid buffer size.");
  need(Number.isInteger(flushAheadMs) && flushAheadMs >= 0 && flushAheadMs <= 80,
       "Set the playback margin to 0–80 ms.");
  signal?.throwIfAborted();
  if (context.state === "suspended") await context.resume();
  need(context.state === "running", "Allow playback before starting speech.");
  let opus = false;
  if (format !== "pcm" && typeof AudioDecoder === "function" &&
      typeof EncodedAudioChunk === "function") {
    try { opus = (await AudioDecoder.isConfigSupported(OPUS)).supported; }
    catch { /* A decision is made before issuing the only request. */ }
  }
  need(format !== "opus" || opus, "Opus decoding is unavailable on this device.");
  signal?.throwIfAborted();
  const chosen = opus ? "opus" : "pcm";
  const rate = opus ? 48000 : 24000;
  const active = new AbortController();
  const stop = () => active.abort(signal.reason);
  const sources = new Set();
  const ogg = new OggReader();
  const start = performance.now();
  let decoder, reader, wake, tail, firstByteMs, firstDecodedMs, scheduledMs;
  let carry, raw = 0, samples = 0, bytes = 0, gaps = 0, maxGapMs = 0;
  let queued = [], waiting = 0, alarm, scheduledBuffers = 0, earlyBuffers = 0;
  let earlyDisabled = false;
  let totalGapMs = 0, firstEnergyMs = null, onsetMs = null;
  const windowSamples = rate / 50; // 20 ms on the retained, decoded signal
  let energy = 0, used = 0, windowStart = 0, gapBefore = 0;
  function checkWindow() {
    if (used && energy >= used * 10 ** (-45 / 10)) {
      onsetMs = windowStart * 1000 / rate;
      firstEnergyMs = scheduledMs + onsetMs + gapBefore;
    }
    used = energy = 0;
  }
  function measure(line, offset) {
    // A window can span Opus packets and Web Audio buffers. Record the gap
    // at its first sample. Decoder priming and trailing padding are absent.
    for (let i = 0; i < line.length && onsetMs === null; i++) {
      if (!used) {
        windowStart = offset + i;
        gapBefore = totalGapMs;
      }
      energy += line[i] * line[i];
      if (++used === windowSamples) checkWindow();
    }
  }
  function check() {
    active.signal.throwIfAborted();
    need(context.state === "running", "Playback was interrupted.");
  }
  function state() {
    if (context.state !== "running") active.abort(new Error("Playback was interrupted."));
  }
  function disarm() {
    if (alarm === undefined) return;
    clearTimeout(alarm);
    alarm = undefined;
  }
  function interrupt() {
    disarm();
    for (const node of sources) node.stop();
    sources.clear();
    reader?.cancel().catch(() => {});
    wake?.();
  }
  async function capacity(finish = false) {
    check();
    while (finish ? sources.size : tail - context.currentTime > 1.5 || decoder?.decodeQueueSize > 32) {
      await new Promise(resolve => { wake = resolve; });
      check();
    }
  }
  function schedule(final, early = false) {
    // Collect small decoded blocks, then let the audio device clock set
    // adjacent buffer boundaries. Do not set timers per packet.
    const threshold = tail === undefined ? bufferMs : 80;
    if (!waiting) return;
    if (!final && !early && waiting * 1000 < threshold * rate) {
      // Keep the requested start buffer. Once playing, do not strand a
      // partial block when the next transport read is late. At most one
      // timer is armed. Never schedule individual PCM samples on this path.
      if (!flushAheadMs || earlyDisabled || tail === undefined || waiting < windowSamples ||
          alarm !== undefined) return;
      const left = (tail - context.currentTime) * 1000;
      // After a missed timer or a full audio frame of starvation, resume
      // normal block assembly for this stream instead of chasing a stale deadline.
      if (left < -20) { earlyDisabled = true; return; }
      const delay = left - flushAheadMs;
      if (delay > 0) {
        alarm = setTimeout(() => {
          alarm = undefined;
          if (active.signal.aborted) return;
          if (context.currentTime > tail) { earlyDisabled = true; return; }
          try { schedule(false, true); }
          catch (error) { active.abort(error); }
        }, delay);
        return;
      }
      early = true;
    }
    disarm();
    check();
    const buffer = context.createBuffer(1, waiting, rate);
    const line = buffer.getChannelData(0);
    let offset = 0;
    for (const part of queued) { line.set(part, offset); offset += part.length; }
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.onended = () => { sources.delete(source); source.disconnect(); wake?.(); };
    const now = context.currentTime;
    if (tail === undefined) {
      tail = now + 0.02;
      scheduledMs = performance.now() - start + 20;
    } else if (now > tail) {
      gaps++;
      const gap = (now - tail + 0.02) * 1000;
      totalGapMs += gap;
      maxGapMs = Math.max(maxGapMs, gap);
      tail = now + 0.02;
    }
    // Starting the source may transfer the AudioBuffer's backing storage.
    if (onsetMs === null) measure(line, samples - waiting);
    source.start(tail);
    sources.add(source);
    scheduledBuffers++;
    if (early) earlyBuffers++;
    tail += waiting / rate;
    queued = [];
    waiting = 0;
  }
  function add(part) {
    if (!part.length) return;
    firstDecodedMs ??= performance.now() - start;
    samples += part.length;
    queued.push(part);
    waiting += part.length;
    schedule(false);
  }
  function decoded(frame) {
    try {
      if (active.signal.aborted) return;
      need(frame.sampleRate === 48000 && frame.numberOfChannels === 1, "Unexpected Opus output.");
      const before = Math.max(0, ogg.skip - raw);
      const end = Math.min(frame.numberOfFrames, ogg.valid - raw);
      raw += frame.numberOfFrames;
      if (end > before) {
        const part = new Float32Array(end - before);
        frame.copyTo(part, { planeIndex: 0, format: "f32-planar",
                            frameOffset: before, frameCount: part.length });
        add(part);
      }
    } catch (error) {
      active.abort(error);
    } finally {
      frame.close();
      wake?.();
    }
  }
  function submit(packet, tick) {
    // Raw Opus, no description. WebCodecs does not then discard priming
    // samples itself. The decoded callback applies both Ogg trims once.
    decoder.decode(new EncodedAudioChunk({
      type: "key", data: packet, timestamp: Math.round(tick * 1e6 / 48000),
    }));
  }
  function pcm(data) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const out = new Float32Array(Math.floor((data.length + (carry === undefined ? 0 : 1)) / 2));
    let pos = 0, i = 0;
    if (carry !== undefined) {
      out[i++] = (carry + view.getInt8(0) * 256) / 32768;
      carry = undefined;
      pos++;
    }
    for (; pos + 1 < data.length; pos += 2) out[i++] = view.getInt16(pos, true) / 32768;
    if (pos < data.length) carry = data[pos];
    add(out);
  }

  signal?.addEventListener("abort", stop, { once: true });
  active.signal.addEventListener("abort", interrupt, { once: true });
  context.addEventListener("statechange", state);
  try {
    if (opus) {
      decoder = new AudioDecoder({ output: decoded, error: e => active.abort(e) });
      decoder.ondequeue = () => wake?.();
      decoder.configure(OPUS);
    }
    check();
    const response = await request(chosen, active.signal);
    reader = response.body?.getReader();
    if (active.signal.aborted) reader?.cancel().catch(() => {});
    check();
    const mime = response.headers.get("content-type")?.split(";")[0].trim().toLowerCase();
    need(response.status === 200 && reader && mime === (opus ? "audio/ogg" : "audio/pcm") &&
         response.headers.get("x-sample-rate") === "24000" &&
         (opus ? response.headers.get("x-audio-format") === "opus" :
                 !response.headers.has("x-audio-format")), "Unexpected speech response.");
    for (;;) {
      const item = await reader.read();
      check();
      if (item.done) break;
      const block = item.value;
      if (!block.length) continue;
      firstByteMs ??= performance.now() - start;
      bytes += block.length;
      if (opus) await ogg.feed(block, submit, () => capacity());
      else for (let i = 0; i < block.length; i += 3840) {
        pcm(block.subarray(i, i + 3840));
        await capacity();
      }
    }
    if (opus) {
      ogg.finish();
      await decoder.flush();
      check();
      need(raw === ogg.ticks && samples === ogg.valid - ogg.skip, "Truncated Opus output.");
    }
    need(samples && carry === undefined, "Empty or incomplete speech.");
    schedule(true);
    if (onsetMs === null) checkWindow();
    await capacity(true);
    return { format: chosen, bytes, samples, rate, seconds: samples / rate,
             firstByteMs, firstDecodedMs, scheduledMs, onsetMs, firstEnergyMs,
             gaps, maxGapMs, totalGapMs, scheduledBuffers, earlyBuffers, earlyDisabled };
  } catch (error) {
    if (!active.signal.aborted) active.abort(error);
    throw active.signal.reason;
  } finally {
    disarm();
    signal?.removeEventListener("abort", stop);
    active.signal.removeEventListener("abort", interrupt);
    context.removeEventListener("statechange", state);
    if (decoder && decoder.state !== "closed") decoder.close();
    reader?.releaseLock();
  }
}
