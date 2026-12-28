"""Replay the published Ascend-SACT 910B3 HTTP workload on a local AscendVox or SACT service."""
import argparse
import ast
from contextlib import nullcontext
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from statistics import fmean
import sys
from time import perf_counter_ns
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import tts
from evaluation.tts import SECOND, summary
from models.cosyvoice2.requests import validate_request
from offline.tts import output_directory
from sdk._files import _new_file
from tools.cv2_duplex_client import _token

SCRIPT = "5eb6b6ef8ff621fc8bc3566e0054367b4a69a27f6ec2814fa35b7e5258dc95b2"
MODES = {"short": "sft", "mixed": "sft", "clone": "zero_shot"}


def pools(path):
    """Read the three string arrays without executing shell or Python from the checkout."""
    if path.stat().st_size > 128 << 10:
        raise ValueError("unexpected deployment script size")
    text = path.read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != SCRIPT:
        raise ValueError("unexpected Ascend-SACT serving/deploy.sh revision")
    script = text.split("cat << '___DEPLOY_BENCH_EOF___' > bench_client.py\n", 1)[1]
    root = ast.parse(script.split("\n___DEPLOY_BENCH_EOF___", 1)[0])
    return {n.targets[0].id[10:].lower(): ast.literal_eval(n.value) for n in root.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id.startswith("TEXT_POOL_")}


def workload(texts, scenario, voice, count=16):
    if scenario != "clone" and voice != "中文女":
        raise ValueError("SFT comparison requires the published speaker")
    pool = texts["short"]
    if scenario != "short":
        pool = pool + texts["medium"] + texts["long"]
    voices = (voice,) if isinstance(voice, str) else tuple(voice)
    bodies = []
    for i in range(count):
        row = dict(voice=voices[i % len(voices)], mode=MODES[scenario], text=pool[i % len(pool)], seed=9, stream=True)
        validate_request(row, voices)
        bodies.append(json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode())
    return bodies


def metrics(trials, start, finish):
    """Include final writes and thread teardown in batch QPS. Time each reply to the last byte."""
    result = summary(trials, start)
    seconds = (finish - start) / SECOND
    ok = [trial.metrics for trial in trials if trial.metrics]
    return dict(successes=len(ok), requests=len(trials), duration_s=seconds,
                qps=len(ok) / seconds, audio_s_per_s=result["audio_s"] / seconds,
                mean_rtf=fmean(r["rtf"] for r in ok) if ok else None,
                mean_first_pcm_ms=fmean(r["first_pcm_ms"] for r in ok) if ok else None,
                playback=result)


class PeerConnection(HTTPConnection):
    """Adapt a verified SACT PCM stream to the shared latency/playback reader."""

    def getresponse(self):
        reply = super().getresponse()
        if reply.status == 200:
            if (reply.headers.get_content_type() != "audio/raw"
                    or reply.getheader("X-Format") != "pcm-int16"):
                reply.close()
                raise tts.BadResponse("invalid_peer_pcm")
            reply.headers.replace_header("Content-Type", "audio/pcm")
        return reply


def prompt_set(path, count):
    """Use the voice pack builder's ordering, text normalization and file rules."""
    from models.cosyvoice2.voice_pack import _read_regular
    from tools.cv2_voices import _manifest

    rows = _manifest(path)
    if len(rows) > count:
        raise ValueError("choose at least one request per reference")
    result = {}
    for name, words, audio in rows:
        wav = _read_regular(audio, 4 << 20)
        if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE" or not words:
            raise ValueError("expected a WAV and matching transcript")
        result[name] = words, wav
    return result


def workload_id(bodies, prompts):
    h = sha256(b"\n".join(bodies))
    # A manifest run is never a public single-reference baseline. Include
    # content and order but keep all names, recordings and text out of reports.
    for words, wav in prompts.values():
        h.update(sha256(words.encode()).digest())
        h.update(sha256(wav).digest())
    return h.hexdigest()


def peer_payload(bodies, prompt_wav=None, transcript=None, *, prompts=None):
    """Encode the public FastAPI form fields once per distinct request, outside all timers."""
    clone = json.loads(bodies[0])["mode"] == "zero_shot"
    if clone and not prompts:
        if not prompt_wav or not transcript:
            raise ValueError("the SACT clone endpoint needs an approved WAV and matching transcript file")
        if prompt_wav.stat().st_size > 4 << 20 or transcript.stat().st_size > 16384:
            raise ValueError("use a short reference and matching transcript")
        wav = prompt_wav.read_bytes()
        words = transcript.read_text(encoding="utf-8").strip()
        if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE" or not words:
            raise ValueError("expected a WAV and matching transcript")
        prompts = {json.loads(bodies[0])["voice"]: (words, wav)}
    if clone:
        boundary = "AscendVox" + os.urandom(16).hex()
        marker = ("--" + boundary).encode("ascii")
        media_type = "multipart/form-data; boundary=" + boundary
    else:
        media_type = "application/x-www-form-urlencoded"

    def encode(row):
        fields = dict(tts_text=row["text"], spk_id="中文女", stream="true", speed="1.0",
                      seed=str(row["seed"]), temperature="1.0")
        if not clone:
            return urlencode(fields).encode("ascii")
        words, wav = prompts[row["voice"]]
        fields["prompt_text"] = words
        parts = [marker + f'\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
                 for k, v in fields.items()]
        return b"".join((*parts, marker, b'\r\nContent-Disposition: form-data; name="prompt_wav"; '
                         b'filename="prompt.wav"\r\nContent-Type: audio/wav\r\n\r\n',
                         wav, b"\r\n", marker, b"--\r\n"))

    encoded = {body: encode(json.loads(body)) for body in dict.fromkeys(bodies)}
    return [encoded[body] for body in bodies], media_type


def comparison(current, base):
    """Arithmetic only. Model, device and quality remain independent checks."""
    fields = ("schema", "workload_sha256", "script_sha256_lf", "scenario", "concurrency",
              "capture", "buffer_ms", "sample_rate", "inputs")
    if any(current[k] != base.get(k) for k in fields):
        raise ValueError("mismatched protocol or workload")
    for report in (current, base):
        r = report["results"]
        if not (r["successes"] == r["requests"] == current["inputs"]
                and r["playback"]["low_energy_streams"] == 0):
            return {"unavailable": "incomplete_or_quiet"}
    a, b = current["results"], base["results"]
    return dict(baseline=base.get("server", "ascendvox"), qps_ratio=a["qps"] / b["qps"],
                audio_s_per_s_ratio=a["audio_s_per_s"] / b["audio_s_per_s"],
                audio_duration_ratio=a["playback"]["audio_s"] / b["playback"]["audio_s"],
                mean_rtf_ratio=a["mean_rtf"] / b["mean_rtf"],
                mean_first_pcm_delta_ms=a["mean_first_pcm_ms"] - b["mean_first_pcm_ms"],
                first_signal_play_p95_delta_ms=(a["playback"]["first_signal_play_ms"]["p95"]
                                               - b["playback"]["first_signal_play_ms"]["p95"]),
                stalls_delta=a["playback"]["stalls"] - b["playback"]["stalls"])


def run(args):
    voice = args.voice or ("demo" if args.scenario == "clone" else "中文女")
    prompts = prompt_set(args.prompt_set, args.requests) if args.prompt_set else {}
    bodies = workload(pools(args.deploy_script), args.scenario, prompts or voice, args.requests)
    common = dict(script_sha256_lf=SCRIPT, scenario=args.scenario, mode=MODES[args.scenario],
                  inputs=len(bodies), unique_inputs=len(set(bodies)), seed=9,
                  workload_sha256=workload_id(bodies, prompts))
    if prompts:
        common["prompt_count"] = len({sha256(wav).digest() for _, wav in prompts.values()})
        common["unique_inputs"] = len({json.loads(b)["text"] for b in bodies})
    if args.port is None:
        with _new_file(args.output) as dest:
            dest.write(b"\n".join(bodies) + b"\n")
        print(json.dumps(common))
        return 0
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if args.token_file:
        headers["Authorization"] = _token(args.token_file)
    capture = args.scenario != "clone" if args.capture is None else args.capture
    target = tts.endpoint(f"http://127.0.0.1:{args.port}/v1/tts")
    if args.server in ("sact", "ascendvox-form"):
        bodies, headers["Content-Type"] = peer_payload(bodies, args.prompt_wav, args.prompt_text_file, prompts=prompts)
        target = PeerConnection, "127.0.0.1", args.port, "/inference_" + MODES[args.scenario]
    with output_directory(args.output):
        audio = output_directory(args.output / "audio") if capture else nullcontext()
        with audio as fd:
            trials, start, _ = tts.measure(bodies, args.requests, args.concurrency, None, fd,
                                           target=target, headers=headers, timeout=120, buffer_ms=120)
            finish = perf_counter_ns()
        data = metrics(trials, start, finish)
        report = dict(schema="cv2-sact-1", **common, server=args.server, concurrency=args.concurrency,
                      capture=capture,
                      buffer_ms=120, sample_rate=tts.RATE, results=data,
                      trials=[r.metrics or {"error": r.error} for r in trials])
        if args.compare:
            report["comparison"] = comparison(report, json.loads(args.compare.read_bytes()))
            print(json.dumps(report["comparison"], allow_nan=False))
        with _new_file(args.output / "results.json") as dest:
            dest.write((json.dumps(report, allow_nan=False, indent=2) + "\n").encode())
    print(json.dumps({k: v for k, v in data.items() if k != "playback"}, allow_nan=False))
    return int(data["successes"] != args.requests or data["playback"].get("low_energy_streams", 0) > 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deploy-script", type=Path, required=True, help="pinned serving/deploy.sh, read as data")
    ap.add_argument("--scenario", choices=MODES, required=True)
    ap.add_argument("--port", type=int, help="local service port. Omit for JSONL export only")
    ap.add_argument("--token-file", type=Path)
    ap.add_argument("--server", choices=("ascendvox", "sact", "ascendvox-form"), default="ascendvox")
    ap.add_argument("--prompt-wav", type=Path, help="approved local WAV for per-request cloning")
    ap.add_argument("--prompt-text-file", type=Path, help="matching transcript for per-request cloning")
    ap.add_argument("--prompt-set", type=Path, help="rotate approved WAVs and transcripts from a voice manifest")
    ap.add_argument("--compare", type=Path, help="prior matching results.json for timing deltas")
    ap.add_argument("--voice", help="registered zero-shot voice, default demo")
    ap.add_argument("--output", type=Path, required=True, help="new report directory or new .jsonl for export")
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--capture", action=argparse.BooleanOptionalAction, help="default on for SFT, off for clone")
    args = ap.parse_args(argv)
    if not 1 <= args.concurrency <= 256 or not 1 <= args.requests <= 32768:
        ap.error("use 1..256 workers and 1..32768 requests")
    if args.port is None and (args.token_file or args.compare or args.server != "ascendvox"):
        ap.error("select a port when measuring a service")
    if args.server == "sact" and args.token_file:
        ap.error("do not send the AscendVox token to the public implementation")
    if (args.prompt_wav or args.prompt_text_file) and (args.server == "ascendvox" or args.scenario != "clone"):
        ap.error("reference files apply only to per-request clone uploads")
    if args.prompt_set and (args.scenario != "clone" or args.voice or args.prompt_text_file or args.prompt_wav):
        ap.error("--prompt-set replaces single-voice arguments for the clone workload")
    if args.port is not None and not 1 <= args.port <= 65535:
        ap.error("invalid port")
    os.umask(0o077)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
