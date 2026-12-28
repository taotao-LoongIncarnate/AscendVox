"""Build a self-contained comparison of CosyVoice 2 HTTP benchmark rounds."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdk._files import _new_file
from tools.cv2_sact import SCRIPT, MODES

# Published means, serving/README.md. These are not independent reruns.
PUBLIC = {
    "short": ("ef152a4325d240a6d5a435cb1519c082c1948979e32bcdbe60b2c1b3082b04ae", 505, .567, 3.78),
    "mixed": ("73e17f8401159e94935050e4537149c4eeff2cfdddd69c968429c4ca855957b6", 525, .692, 1.45),
    "clone": ("eab90eb48fc4c7942a7b883efdae28e4ed31fbe38f706ad4ace3fe533bea7ca3", 1715, .809, 1.62),
}
PROTOCOL = ("script_sha256_lf", "scenario", "mode", "inputs", "unique_inputs", "seed", "workload_sha256",
            "concurrency", "capture", "buffer_ms", "sample_rate")
SERVERS = ("ascendvox", "ascendvox-form", "sact")


def reference(protocol):
    name = protocol["scenario"]
    key, first, rtf, qps = PUBLIC[name]
    if ("prompt_count" not in protocol and protocol["workload_sha256"] == key
            and protocol["concurrency"] == 8 and protocol["inputs"] == 16
            and protocol["capture"] == (name != "clone") and protocol["buffer_ms"] == 120
            and protocol["sample_rate"] == 24000 and protocol["seed"] == 9):
        return dict(first=first, rtf=rtf, qps=qps)
    return None


def number(x):
    if type(x) not in (int, float) or not isfinite(x) or x < 0:
        raise ValueError("expected a nonnegative measurement")
    return x


def round_data(report):
    protocol = {k: report[k] for k in PROTOCOL}
    if "prompt_count" in report:
        count = report["prompt_count"]
        if type(count) is not int or not 1 <= count <= report["inputs"] or report["scenario"] != "clone":
            raise ValueError("invalid reference count")
        protocol["prompt_count"] = count
    trials = report["trials"]
    totals = report["results"]
    if (report["schema"] != "cv2-sact-1" or report["script_sha256_lf"] != SCRIPT
            or report["scenario"] not in MODES or report["mode"] != MODES[report["scenario"]]
            or report["server"] not in SERVERS or not len(trials)
            or len(trials) != report["inputs"] or totals["requests"] != len(trials)):
        raise ValueError("unexpected CosyVoice 2 workload or number of requests")
    rows = [row for row in trials if "error" not in row]
    seconds = number(totals["duration_s"])
    if not seconds or totals["successes"] != len(rows):
        raise ValueError("inconsistent round totals")
    return protocol, dict(seconds=seconds, requests=len(trials), rows=rows)


def aggregate(label, server, rounds):
    trials = [r for item in rounds for r in item["rows"]]
    first = [number(r["first_pcm_ms"]) for r in trials]
    onset = [number(r["first_signal_play_ms"]) for r in trials if r["first_signal_play_ms"] is not None]
    wall = sum(r["seconds"] for r in rounds)
    audio = sum(number(r["audio_s"]) for r in trials)
    per_round = [len(r["rows"]) / r["seconds"] for r in rounds]

    def p95(values):
        return sorted(values)[ceil(.95 * len(values)) - 1] if values else None

    return dict(label=label, server=server, rounds=len(rounds), ok=len(trials),
                requests=sum(r["requests"] for r in rounds), wall=wall, audio=audio,
                first=fmean(first) if first else None, tail=p95(first), signal=p95(onset),
                rtf=fmean(number(r["rtf"]) for r in trials) if trials else None,
                qps=len(trials) / wall, speed=audio / wall,
                quiet=sum(number(r["trimmed_audio_s"]) == 0 for r in trials),
                missing_onset=len(trials) - len(onset),
                stalls=sum(number(r["stalls"]) for r in trials),
                min_qps=min(per_round), max_qps=max(per_round))


def collect(groups, platform, *, published=False, note_zh="", note_en=""):
    tables = {}
    seen = set()
    labels = set()
    for label, *files in groups:
        if not files or not label.strip() or label in labels:
            raise ValueError("use one unique label and at least one file per group")
        labels.add(label)
        for file in files:
            path = Path(file)
            raw = path.read_bytes()
            identity = sha256(raw).hexdigest()
            if identity in seen:
                raise ValueError("duplicate benchmark round")
            seen.add(identity)
            report = json.loads(raw)
            protocol, data = round_data(report)
            key = tuple(protocol.values())
            if key not in tables:
                tables[key] = protocol, defaultdict(list)
            tables[key][1][label, report["server"]].append(data)
    tables_out = []
    for protocol, variants in tables.values():
        rows = [aggregate(*key, rounds) for key, rounds in variants.items()]
        tables_out.append(dict(protocol=protocol, rows=rows, public=reference(protocol) if published else None))
    return dict(platform=platform, tables=tables_out, note=[note_zh or note_en, note_en or note_zh])


def render(data):
    page = Path(__file__).with_suffix(".html").read_text("utf-8")
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return page.replace("__MEASUREMENTS__", blob).encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs="+", action="append", required=True, metavar="LABEL_OR_FILE",
                        help="one label followed by the results.json files for this configuration")
    parser.add_argument("--platform", required=True, help="public hardware and software description")
    parser.add_argument("--note-zh", default="", help="public setup notes in Chinese")
    parser.add_argument("--note-en", default="", help="public setup notes in English")
    parser.add_argument("--published", action="store_true", help="include 910B3 reference for matching workloads")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = collect(args.group, args.platform, published=args.published, note_zh=args.note_zh, note_en=args.note_en)
        payload = render(data)
        with _new_file(args.output) as out:
            out.write(payload)
        print(sha256(payload).hexdigest())
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
