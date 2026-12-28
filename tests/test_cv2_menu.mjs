// node tests/test_cv2_menu.mjs. Synthetic G.711 tracks, no inference or network.
import { loadApprovedMenu } from "../examples/cosyvoice2-menu.mjs";
import { rtpWriter } from "../examples/cosyvoice2-gateway.mjs";

function assert(ok) { if (!ok) throw new Error("Unexpected menu playback."); }
const encode = value => new TextEncoder().encode(value);
async function sha(data) {
  const result = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(result, n => n.toString(16).padStart(2, "0")).join("");
}
function clock() {
  let ms = 0;
  return { now: () => ms, wait: async n => { ms += n; } };
}
async function rejects(task) {
  const error = await task.then(() => null, e => e);
  assert(error instanceof Error);
}

for (const codec of ["mulaw", "alaw"]) {
  const silence = codec === "mulaw" ? 0xff : 0xd5;
  const extension = codec === "mulaw" ? ".ulaw" : ".alaw";
  const entries = [], sums = [], files = new Map();
  const expected = new Map();
  for (const [id, count] of [["payments", 1600], ["support", 1201], ["repeat", 481]]) {
    const samples = Math.ceil(count / 3), frames = Math.ceil(samples / 160);
    const path = "phone/" + id + extension;
    const track = new Uint8Array(frames * 160).fill(silence);
    track.fill(0x01, 160, samples);
    entries.push({ id, source_samples: count, phone_frames_20ms: frames,
                   phone_padding_samples: track.length - samples });
    sums.push(await sha(track) + "  " + path);
    files.set(path, track);
    expected.set(id, track.slice());
  }
  files.set("SHA256SUMS", encode(sums.join("\n") + "\n"));
  files.set("manifest.json", encode(JSON.stringify({ source_hz: 24000, phone_hz: 8000, channels: 1, entries })));
  let reads = 0;
  const read = async path => { reads++; assert(files.has(path)); return files.get(path); };
  const menu = await loadApprovedMenu({ read, codec });
  assert(reads === 5 && menu.codec === codec && menu.ids.join() === "payments,support,repeat");
  assert(menu.bytes === 9 * 160);
  files.get("phone/payments" + extension).fill(0);
  const calls = Array.from({ length: 24 }, async (_, i) => {
    const id = menu.ids[i % 3], recording = expected.get(id);
    const signal = new AbortController(), timer = clock();
    const packet = rtpWriter({ codec, sequence: 65535, timestamp: 0xfffffff0, ssrc: i });
    let sent = 0;
    const playback = menu.play(id, (frame, meta) => {
      assert(frame.length === 160 && meta.index === sent && timer.now() === sent * 20);
      assert(frame.every((x, n) => x === recording[sent * 160 + n]));
      const wire = new DataView(packet(frame, { marker: meta.first }).buffer);
      assert(wire.getUint16(2) === ((65535 + sent) & 65535));
      assert(wire.getUint32(4) === ((0xfffffff0 + sent * 160) >>> 0));
      assert(wire.getUint32(8) === i);
      frame.fill(123); // One transport must not change another reader.
      sent++;
      if (i === 0) signal.abort(new Error("barge-in"));
    }, { signal: signal.signal, timer });
    if (i === 0) {
      await rejects(playback);
      assert(sent === 1);
      return;
    }
    const report = await playback;
    const entry = entries[i % 3];
    assert(sent === entry.phone_frames_20ms && report.frames === sent);
    assert(report.source === "approved" && report.paddedSamples === entry.phone_padding_samples);
    assert(report.totalGapMs === 0 && report.firstFrameMs === 0 && report.firstEnergyMs === 20);
  });
  await Promise.all(calls);
  await rejects(menu.play("unapproved", () => {}));
  assert(reads === 5);
  await rejects(loadApprovedMenu({ read, codec })); // Modified after approval.
}
console.log("Verified 48 simulated calls, two negotiated codecs, frame integrity and interruption.");
