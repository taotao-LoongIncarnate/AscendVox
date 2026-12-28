"""Match the loudness of a local voice menu and export 8 kHz telephony prompts."""
import argparse
from array import array
from hashlib import sha256
from html import escape
import io
import json
import math
from pathlib import Path
from statistics import fmean
import struct
import sys
from urllib.parse import quote
import wave

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio.telephony import CODECS, TelephonyEncoder, _alaw, _mulaw

EXTENSIONS = {"mulaw": ".ulaw", "alaw": ".alaw", "pcm_s16le": ".sln"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decode_wave(raw, prompt):
    """Allow PCM16, plus mono float32 source prompts. Discard every ancillary chunk."""
    require(len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
            and int.from_bytes(raw[4:8], "little") == len(raw) - 8, "invalid RIFF")
    chunks = {}
    i = 12
    while i < len(raw):
        require(i + 8 <= len(raw), "incomplete WAV header")
        name, n = struct.unpack_from("<4sI", raw, i)
        i += 8
        require(i + n + n % 2 <= len(raw), "truncated WAV")
        if name in (b"fmt ", b"data"):
            require(name not in chunks, "ambiguous WAV")
            chunks[name] = memoryview(raw)[i:i+n]
        i += n + n % 2
    fmt, pcm = chunks.get(b"fmt ", b""), chunks.get(b"data", b"")
    require(len(fmt) >= 16 and pcm, "missing WAV format or data")
    kind, channels, rate, size, width, bits = struct.unpack_from("<HHIIHH", fmt)
    require(channels == 1 and size == width * rate and bits == width * 8
            and ((kind, bits) == (1, 16) or (prompt and (kind, bits) == (3, 32)))
            and (16000 <= rate <= 96000 if prompt else rate == 24000), "unsupported WAV format")
    require(len(pcm) % width == 0 and .1 <= len(pcm) / width / rate <= 300, "invalid duration")
    samples = array("f" if kind == 3 else "h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if kind == 3:
        require(all(-1 <= x <= 1 for x in samples), "invalid floating samples")
        samples = array("h", (min(32767, round(x * 32768)) for x in samples))
    require(max(samples) > min(samples), "constant signal")
    return rate, samples


def level(samples, rate):
    """K-weight, then apply 400 ms absolute and relative energy gates (mono)."""
    # De Man's bilinear K-weighting parameters, also used in pyloudnorm.
    k = math.tan(math.pi * 1681.974450955533 / rate)
    v = 10 ** (3.999843853973347 / 20)
    q = k / .7071752369554196
    d = 1 + q + k*k
    b0, b1, b2 = (v + v**.4996667741545416 * q + k*k) / d, 2*(k*k-v)/d, (v - v**.4996667741545416*q + k*k)/d
    a1, a2 = 2*(k*k-1)/d, (1-q+k*k)/d
    k = math.tan(math.pi * 38.13547087602444 / rate)
    q = k / .5003270373238773
    d = 1 + q + k*k
    c1, c2 = 2*(k*k-1)/d, (1-q+k*k)/d
    x1 = x2 = y1 = y2 = z1 = z2 = 0.
    energy = [0.]
    hop = round(rate * .1)
    for i in range(0, len(samples), hop):
        block = 0.
        for x in samples[i:i+hop]:
            y = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2
            z = y - 2*y1 + y2 - c1*z1 - c2*z2
            x2, x1, y2, y1, z2, z1 = x1, x, y1, y, z1, z
            block += z*z
        energy.append(energy[-1] + block)
    size = min(4*hop, len(samples))
    windows = [(energy[j+4]-energy[j]) / size for j in range(len(samples)//hop - 3)]
    if not windows:
        windows = [energy[-1]/size]
    gated = [p / 32768**2 for p in windows if p / 32768**2 >= 10**((-70 + .691)/10)]
    require(bool(gated), "no audible blocks")
    cutoff = fmean(gated) / 10
    return -.691 + 10 * math.log10(fmean(p for p in gated if p >= cutoff))


def measure(raw, prompt=False):
    rate, samples = decode_wave(raw, prompt)
    loud = level(samples, rate)
    # Bound sample peaks to -1 dBFS and never boost background noise by > 12 dB.
    ceiling = loud + min(12., -1. - 20 * math.log10(max(max(samples), -min(samples)) / 32768))
    return samples, ceiling, dict(rate=rate, frames=len(samples), level=loud, file_sha256=sha256(raw).hexdigest())


def matched_wav(samples, meta, target):
    gain = 10 ** ((target - meta["level"]) / 20)
    normalized = array("h", (round(x * gain) for x in samples))
    if sys.byteorder != "little":
        normalized.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as stream:
        stream.setparams((1, 2, meta["rate"], len(samples), "NONE", "not compressed"))
        stream.writeframes(normalized.tobytes())
    return out.getvalue()


def phone_files(pcm, codecs=CODECS, *, complete_frames=False):
    """Resample once for all requested 8 kHz encodings. Phone review uses full 20 ms frames."""
    if not codecs:
        return {}, 0
    encoder = TelephonyEncoder("pcm_s16le")
    data = encoder.feed(pcm) + encoder.finish()
    pad = (-len(data) // 2) % 160 if complete_frames else 0
    data += bytes(pad * 2)
    output = {}
    if "pcm_s16le" in codecs:
        output["pcm_s16le"] = data
    if "mulaw" in codecs or "alaw" in codecs:
        samples = array("h")
        samples.frombytes(data)
        if sys.byteorder != "little":
            samples.byteswap()
        for codec, encode in (("mulaw", _mulaw), ("alaw", _alaw)):
            if codec in codecs:
                output[codec] = bytes(map(encode, samples))
    return output, pad


def _read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 32 * 1024**2,
            "provide regular local WAVs up to 32 MiB each")
    return path.read_bytes()


def _write(path, data):
    with path.open("xb") as out:
        out.write(data)
    return dict(bytes=len(data), sha256=sha256(data).hexdigest())


def _page(report):
    heading = "AscendVox · Voice menu"
    html = [f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>{heading}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font:16px/1.5 system-ui,sans-serif;color:#153e36;background:#f3f1e9;margin:0 auto;max-width:920px;padding:24px}}
header{{border-bottom:2px solid #153e36;padding-bottom:14px}}
h1{{font-size:1.65rem;margin:0 0 6px}} h2{{font-size:1.05rem;margin:0;overflow-wrap:anywhere}}
section{{background:#fffefa;border:1px solid #d6ddd5;border-radius:12px;padding:14px 18px;margin:12px 0}}
article,nav{{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}}
audio{{max-width:100%}}nav{{justify-content:start;margin-top:10px}}a{{color:#8b3519}}small{{color:#425751}}
</style>
<header><h1>{heading}</h1>{len(report['rows'])} prompts · {report['target_db']:.1f} LUFS · 24 kHz mono WAV<br>
<small>Phone files are 8 kHz mono without a header. Check your PBX format before use.</small></header>"""]
    names = {"wav": "WAV", "mulaw": "G.711 μ-law", "alaw": "G.711 A-law", "pcm_s16le": "PCM16 LE"}
    for row in report["rows"]:
        name = escape(row["name"])
        urls = {k: quote(v["file"], safe="/") for k, v in row["outputs"].items()}
        html.append(f'<section><article><div><h2>{name}</h2><small>{row["seconds"]:.2f} s · '
                    f'{row["input_db"]:.1f} LUFS · gain {row["gain_db"]:+.1f} dB</small></div>'
                    f'<audio controls preload="none" src="{urls["wav"]}"></audio></article><nav>')
        for k, url in urls.items():
            html.append(f'<a download href="{url}">{names[k]}</a>')
        html.append("</nav></section>")
    return ("\n".join(html) + "\n</html>\n").encode()


def export(source, output, target=-23., codecs=CODECS):
    """Use one safe level across the menu and a constant gain within each file."""
    require(source.is_dir() and math.isfinite(target) and -45 <= target <= -12, "check source and target level")
    require(set(codecs) <= set(CODECS) and len(set(codecs)) == len(codecs), "invalid output formats")
    paths = sorted(p for p in source.iterdir() if p.suffix.lower() == ".wav")
    require(paths and len({p.stem.casefold() for p in paths}) == len(paths),
            "use a directory of WAV files with distinct names")
    records = []
    common = target
    for p in paths:
        samples, ceiling, meta = measure(_read(p))
        del samples
        common = min(common, ceiling)
        records.append(meta)
    require(common >= -45, "a prompt is too quiet to match this menu safely")
    output.mkdir(mode=0o700)
    for fmt in ("wav", *codecs):
        (output / fmt).mkdir(mode=0o700)
    rows = []
    for path, meta in zip(paths, records, strict=True):
        raw = _read(path)
        require(sha256(raw).hexdigest() == meta["file_sha256"], "source audio changed")
        _, samples = decode_wave(raw, False)
        wav = matched_wav(samples, meta, common)
        with wave.open(io.BytesIO(wav), "rb") as f:
            pcm = f.readframes(meta["frames"])
        name = path.stem + ".wav"
        files = {"wav": dict(file="wav/" + name, **_write(output / "wav" / name, wav))}
        converted, _ = phone_files(pcm, codecs)
        for codec, data in converted.items():
            name = path.stem + EXTENSIONS[codec]
            files[codec] = dict(file=codec + "/" + name, **_write(output / codec / name, data))
        rows.append(dict(name=path.name, seconds=meta["frames"] / meta["rate"], input_sha256=meta["file_sha256"],
                         input_db=meta["level"], gain_db=common - meta["level"], outputs=files))
    result = dict(schema="cv2-menu-levels-v1", requested_db=target, target_db=common, rows=rows)
    _write(output / "index.html", _page(result))
    _write(output / "levels.json", (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="one folder of mono 24 kHz PCM16 WAVs, 0.1 to 300 s each")
    parser.add_argument("--output", type=Path, required=True, help="new folder for copies, index.html and levels.json")
    parser.add_argument("--target", type=float, default=-23., help="gated loudness, -45 to -12 LUFS, default -23")
    parser.add_argument("--format", choices=("all", "wav", *CODECS), default="all",
                        help="keep the 24 kHz WAV and optionally export raw 8 kHz phone files")
    opts = parser.parse_args(argv)
    channels = {"wav": (), "all": CODECS}.get(opts.format, (opts.format,))
    try:
        report = export(opts.audio, opts.output, opts.target, channels)
    except FileExistsError:
        parser.error("choose a new output directory")
    except (OSError, ValueError, wave.Error) as exc:
        parser.error(str(exc))
    print(f"{len(report['rows'])} prompts at {report['target_db']:.2f} LUFS. Open {opts.output / 'index.html'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
