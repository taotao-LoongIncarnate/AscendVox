"""Replay completed local Direct measurements through the current selection policy."""
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys
import wave


REVIEW = runpy.run_path(str(Path(__file__).with_name("recommend_short.py")))


def read(path):
    return json.loads(path.read_bytes())


def corpus(manifest):
    # Match the replay driver's identity, independent of the new staging path.
    signed = []
    for i, line in enumerate(manifest.read_bytes().splitlines()):
        row = json.loads(line)
        with wave.open(str(manifest.parent / row["path"]), "rb") as src:
            signed.append((i, row["request_id"], row["language"], src.getnframes(), row["pcm_sha256"]))
    return REVIEW["identity"](signed)


def slot(path):
    match = re.search(r"物理卡 (\d+)，", path.read_text(encoding="utf-8", errors="replace"))
    if not match:
        raise ValueError("missing Direct card receipt")
    return int(match[1])


class Resume:
    """Keep the original directory untouched. Always repeat baseline, fit and quality gates."""

    def __init__(self, a, invoke):
        self.invoke = invoke
        self.source = a.resume_from / "short"
        self.report = dict(source=str(a.resume_from), reused=[], measured=[])
        if not a.plan and read(a.resume_from / "inspect.json")["model_id"] != a.expect_id:
            raise ValueError("the previous tuning directory belongs to another model")
        self.input_hash = corpus(a.manifest)
        self.labels_hash = None
        self.consumed = set()

    def __call__(self, a, label, cmd):
        if cmd[0] == "benchmark-short":
            if self.labels_hash is None:
                self.labels_hash = sha256(a.references.read_bytes()).hexdigest()
            hit = self.previous(a, cmd)
            name = f"{a.out.name}/{label}"
            if hit:
                path, rec, trace = hit
                self.consumed.add(trace)
                self.report["reused"].append(dict(trial=name, previous=path.stem, trace_sha256=trace))
                print("  resumed verified replay / 复用已核验的回放", path.stem, file=sys.stderr, flush=True)
                # The service and traces remain in their original Direct run directory.
                (a.out / (label + ".json")).write_bytes(path.read_bytes())
                (a.out / (label + ".log")).write_bytes(path.with_suffix(".log").read_bytes())
                return (0 if rec["ok"] else 1), rec
            self.report["measured"].append(name)
        code, rec = self.invoke(a, label, cmd)
        # A graded fallback after a fitted Turbo trial runs in the original
        # Direct kit. Bind that arm to its fresh screen, retaining the same card.
        mode = getattr(a,"direct_mode",None)
        if not code and (label == "baseline" or (label == "check" and mode != self.baseline_mode)):
            self.baseline_mode = mode
            self.baseline = rec
            card = slot(a.out / (label+".log"))
            if label == "baseline":
                self.card = card
            self.runs = Path(rec["run"]).parent.parent if card == self.card else None
            self.runtime = read(Path(rec["run"]) / "metadata.json")["runtime"]
        return code, rec

    def previous(self, a, cmd):
        required = {k:int(cmd[cmd.index("--" + k.replace("_","-")) + 1])
                    for k in ("lanes","seconds","seed","workers","batch_size","batch_wait_ms")}
        required.update(model_id=a.expect_id, release_id=self.baseline["release_id"],
                        short_profile_sha256=a.short_profile_sha256, short_repeat_guard=a.short_repeat_guard)
        for path in sorted((self.source / a.out.name).glob("run-*.json")):
            try:
                rec = read(path)
                if not all(rec.get(k) == v for k,v in required.items()):
                    continue
                run = Path(rec["run"])
                if run.parent != self.runs or slot(path.with_suffix(".log")) != self.card:
                    continue
                if read(run/"batch/metadata.json")["runtime"] != self.runtime:
                    continue
                _, _, row, trace = REVIEW["collect"](run, 1)
                if trace in self.consumed:
                    continue
                expected = dict(read(run/"benchmark.json"), ok=row["p95_pass"], release_id=required["release_id"])
                if rec != expected:
                    continue
                cfg = row["config"]
                mode = getattr(a,"direct_mode",None)
                if REVIEW["graph_mode"](cfg) != (None if mode in ("direct","direct-wide") else mode):
                    continue
                if (cfg["queue_capacity"], cfg["connections_per_port"], cfg["early_eos"], cfg.get("preview_boost_ms")) != (
                        a.queue_capacity, a.connections, a.early_eos, a.preview_boost_ms):
                    continue
                plan = read(run/"replay/plan.json")
                if (plan["input_sha256"], plan["labels_sha256"]) == (self.input_hash, self.labels_hash):
                    return path, rec, trace
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                # A started but interrupted replay may have an empty or partial receipt.
                continue
