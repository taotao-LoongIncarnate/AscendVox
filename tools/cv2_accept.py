"""Freeze a paired TTS study, bind local measurements and audit coverage offline."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.graph import fingerprint
from evaluation.tts_quality import tokens
from models.cosyvoice2.requests import decode_request
from tools import cv2_asr_check as asr, cv2_capacity as capacity
from tools import cv2_listen as listen, cv2_speaker_check as speaker

SCHEMA = "cv2-accept-v1"
BINDING = "cv2-accept-evidence-v1"
SIDES = listen.SIDES
KINDS = ("asr", "speaker", "prosody")
# The immediately preceding raw-only binder. All other sources, model pins,
# plan, measurements and independently supplied file digests must still match.
RAW_BINDER_SHA256 = "ba09c09321ef743751ce2a4d9f33d580a94998612c19c221decb1ab83cfa46d7"
OPENCC = "opencc-python-reimplemented"
OPENCC_VERSION = "0.1.7"
T2S_FILES = ("__init__.py", "opencc.py", "config/t2s.json", "dictionary/TSCharacters.txt", "dictionary/TSPhrases.txt")
T2S_SHA256 = "115d989df64645335a9d199384a2a2bca5a6225e64fd5ebc283a2d28c6528ccf"
REQUIRED = {
    "pairs": (1, listen.MAX_ITEMS), "min_texts": (1, listen.MAX_ITEMS), "min_raters": (1, listen.MAX_RATERS),
    "max_error_rate": (0, 1e6), "max_asr_regression_pp": (-1e8, 1e8),
    "min_cosine": (-1, 1), "max_speaker_regression": (0, 2),
    "max_clip_fraction": (0, 1), "max_duration_change_pct": (0, 1e6), "max_pause_growth_ms": (0, 300000),
    "min_rating": (1, 5), "max_rating_regression": (0, 4), "min_preference": (0, 1), "max_issue_rate": (0, 1),
}
OPTIONAL = {
    "min_margin": (-2, 2), "min_window_cosine": (-1, 1),
    "max_pitch_shift_st": (0, 100), "max_contour_mae_st": (0, 200),
    "max_seam_step": (0, 2), "max_seam_excess_db": (0, 300),
    "min_preference_lcb": (0, 1), "max_disagreement": (0, 1),
}
MIB = listen.MIB


def require(test):
    if not test:
        raise ValueError("invalid acceptance input")


def number(x, low=0, high=1e12):
    require(type(x) in (int, float) and low <= x <= high)
    return x


def count(x, high=10**9):
    require(type(x) is int and 0 <= x <= high)
    return x


def checked(file, limit=8*MIB):
    path, expected = file
    data = listen.read(path, limit)
    require(listen.digest(data) == expected)
    return decode_request(data)


def policy(path):
    p = decode_request(listen.read(path, MIB))
    require(p.keys() == {"languages", "orders", "capacity"} and type(p["orders"]) is bool)
    require(p["languages"] and p["languages"].keys() <= asr.UNITS.keys())
    for lang, gates in p["languages"].items():
        require(REQUIRED.keys() <= gates.keys())
        bounds = {**REQUIRED, **OPTIONAL}
        for name, value in gates.items():
            if name == "asr_normalization":
                require(lang == "zh" and value in ("raw", "raw_with_t2s", "t2s"))
            else:
                require(name in bounds)
                number(value, *bounds[name])
        for name in ("pairs", "min_texts", "min_raters"):
            count(gates[name])
        require(gates["min_texts"] <= gates["pairs"])
    c = p["capacity"]
    if c is not None:
        require(c.keys() == {"mode", "fixture_sha256", "workload_sha256", "min_level", "limits"})
        require(c["mode"] in ("open_rps", "closed_concurrency"))
        for key in ("fixture_sha256", "workload_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", c[key]))
        if c["mode"] == "open_rps":
            number(c["min_level"], .01, 1000)
        else:
            require(count(c["min_level"], 32))
        require(c["limits"].keys() <= capacity.POLICY.keys())
        # Pin defaults at freeze time too, so a future policy change cannot
        # silently relax an already declared service threshold.
        c["limits"] = dict(capacity.DEFAULTS, **c["limits"])
        capacity.validate_policy(c["limits"], None)
    return p


def _opencc():
    from importlib.metadata import distribution
    from importlib.util import find_spec
    dist = distribution(OPENCC)
    require(dist.version == OPENCC_VERSION)
    root = Path(dist.locate_file("opencc")).resolve(strict=True)
    require(fingerprint({f: listen.digest((root / f).read_bytes()) for f in T2S_FILES}) == T2S_SHA256)
    spec = find_spec("opencc")
    require(spec and Path(spec.origin).resolve() == root / "__init__.py")
    from opencc import OpenCC
    require(Path(sys.modules[OpenCC.__module__].__file__).resolve() == root / "opencc.py")
    converter = OpenCC("t2s")

    def convert(text):
        result = converter.convert(text)
        # The pinned t2s mappings preserve length. Fail closed if a future
        # converter invalidates the bounds using the raw hypothesis count.
        require(isinstance(result, str) and len(result) == len(text))
        return result

    require(convert("繁體測試") == "繁体测试" and convert("") == "")
    return convert


def _wav(root, name):
    require(isinstance(name, str) and name and not name.startswith("//"))
    path = listen.external(root / name)
    require(path.is_relative_to(root) and path.suffix.lower() == ".wav")
    return path


def _asset(path, prompt, seams=()):
    data = listen.read(path, 32*MIB)
    rate, x = listen.decode_wave(data, prompt)
    require(.5 <= len(x)/rate <= (30 if prompt else 300))
    require(not seams or seams[-1] < len(x))
    return dict(file=listen.digest(data), frames=len(x), pcm=(rate, listen.digest(memoryview(x).cast("B"))),
                clip_fraction=(x.count(-32768) + x.count(32767))/len(x),
                seam_step=max((abs(x[i]-x[i-1])/32768 for i in seams), default=None))


class Study:
    """Freeze intended identities before synthesis. Only true seam offsets may be added later."""
    def __init__(self, manifest, rules, expected=None):
        self.path = listen.external(manifest)
        self.rules_path = rules
        self.rules = policy(rules)
        self.languages = self.rules["languages"]
        mode = self.languages.get("zh", {}).get("asr_normalization", "raw")
        self.zh_t2s = _opencc() if mode != "raw" else None
        raw = listen.read(self.path, 8*MIB)
        self.manifest_sha256 = listen.digest(raw)
        lines = raw.splitlines()
        require(1 <= len(lines) <= listen.MAX_ITEMS)
        self.rows = []
        self.groups = defaultdict(list)
        self.prompts = {}
        ids, outputs, clusters, frozen = set(), set(), {}, []
        for index, line in enumerate(lines):
            require(len(line) <= MIB)
            row = decode_request(line)
            required = {"id", "language", "reference", "prompt_wav", *SIDES}
            require(required <= row.keys() <= required | {"listen", "control_prompt_wav", "unit"})
            name = listen.string(row["id"], 128)
            lang = row["language"]
            require(name not in ids and lang in self.languages)
            ids.add(name)
            unit = asr.UNITS[lang]
            require(row.get("unit", unit) == unit)
            text = listen.string(row["reference"], 4096)
            normalized = tokens(text, "char")
            require(normalized)
            opts = row.get("listen", {})
            require(opts.keys() <= {"voice", "dialect", "length", "mode", "instruction"})
            for key, value in opts.items():
                if key == "instruction":
                    listen.string(value, 1024)
                else:
                    require(re.fullmatch(r"[\w.-]{1,48}", value))
            refs = {}
            for key in ("prompt_wav", "control_prompt_wav"):
                if key in row:
                    path = _wav(self.path.parent, row[key])
                    if path not in self.prompts:
                        self.prompts[path] = _asset(path, True)
                    refs[key] = self.prompts[path]
            require(len({v["pcm"] for v in refs.values()}) == len(refs))
            require("min_margin" not in self.languages[lang] or len(refs) == 2)
            item = dict(id=name, language=lang, cluster=clusters.setdefault(normalized, len(clusters)),
                        units=len(tokens(text, unit)), prompt=refs["prompt_wav"])
            if lang == "zh" and self.zh_t2s is not None:
                item["t2s_units"] = len(self.zh_t2s(normalized))
                require(item["t2s_units"])
            spec = row.copy()
            for side in SIDES:
                obj = row[side]
                require({"wav"} <= obj.keys() <= {"wav", "seams"})
                path = _wav(self.path.parent, obj["wav"])
                require(path not in outputs)
                if self.rules["orders"]:
                    require(path.name == f"{index:06d}.wav")
                outputs.add(path)
                seams = obj.get("seams", [])
                require(isinstance(seams, list) and len(seams) <= 4096
                        and all(type(s) is int and s > 0 for s in seams) and seams == sorted(set(seams)))
                item[side] = dict(path=path, seams=seams)
                spec[side] = {"wav": obj["wav"]}
            frozen.append([spec, {k: v["file"] for k, v in refs.items()}])
            self.rows.append(item)
            self.groups[lang].append(item)
        require(self.groups.keys() == self.languages.keys() and not outputs.intersection(self.prompts))
        require(len({"control_prompt_wav" in spec for spec, _ in frozen}) == 1)
        for lang, items in self.groups.items():
            require(len(items) == self.languages[lang]["pairs"])
        plan = [SCHEMA, self.rules, frozen]
        if self.zh_t2s is not None:
            plan.append([OPENCC, OPENCC_VERSION, "t2s", T2S_SHA256])
        self.plan = fingerprint(plan)
        require(expected is None or expected == self.plan)
        self.snapshot = None
        self.missing = Counter()

    def inspect(self):
        # Unique file names do not exclude a copied waveform with a new RIFF header.
        self.snapshot = None
        self.missing.clear()
        seen = {v["pcm"]: -1 for v in self.prompts.values()}
        files = []
        for i, item in enumerate(self.rows):
            for side in SIDES:
                obj = item[side] = dict(path=item[side]["path"], seams=item[side]["seams"])
                try:
                    audio = _asset(obj["path"], False, obj["seams"])
                except FileNotFoundError:
                    self.missing[item["language"], side] += 1
                    continue
                require(seen.setdefault(audio["pcm"], i) == i)
                obj.update(audio)
                files.append(audio["file"])
        if not self.missing:
            self.snapshot = fingerprint([self.plan, self.manifest_sha256, files])
        return self


def _identity(kind, *, legacy=False):
    names = {"asr": "cv2_asr_check", "speaker": "cv2_speaker_check", "prosody": "cv2_prosody"}
    files = [f"tools/{names[kind]}.py", "tools/cv2_listen.py", "evaluation/tts_quality.py", "evaluation/wer.py",
             "models/cosyvoice2/requests.py", "tools/cv2_accept.py"]
    if kind == "prosody":
        files.append("tools/cv2_speaker_check.py")
    hashes = [RAW_BINDER_SHA256 if legacy and f == "tools/cv2_accept.py"
              else listen.digest((ROOT / f).read_bytes()) for f in files]
    return dict(code_sha256=fingerprint(hashes),
                model_sha256={"asr": asr.SNAPSHOT, "speaker": speaker.ONNX_SHA256, "prosody": None}[kind])


def _run(kind, manifest, model, *, zh_t2s=None):
    # Only this step needs the evaluator's own offline dependencies.
    if kind == "asr":
        scorer = asr.LocalWhisper(listen.external(model))
        versions = dict(scorer.versions)
        if zh_t2s is not None:
            versions[OPENCC] = OPENCC_VERSION
        return asr.evaluate(manifest, scorer, zh_t2s=zh_t2s), versions
    if kind == "speaker":
        scorer = speaker.WeSpeaker(listen.external(model))
        return speaker.evaluate(manifest, scorer, window_s=3), scorer.versions
    from tools import cv2_prosody
    return cv2_prosody.evaluate(manifest), {"numpy": cv2_prosody.np.__version__}


def measure(study, kind, model=None):
    require(kind in KINDS and bool(study.snapshot) and (model is None) == (kind == "prosody"))
    identity = _identity(kind)
    options = {"zh_t2s": study.zh_t2s} if kind == "asr" and study.zh_t2s is not None else {}
    report, versions = _run(kind, study.path, model, **options)
    require(Study(study.path, study.rules_path, study.plan).inspect().snapshot == study.snapshot)
    require(identity == _identity(kind))
    groups = _groups(kind, report, study, versions)
    if kind == "asr":
        for lang, rows in study.groups.items():
            _asr(groups[lang], rows, Gates(study.languages[lang]))
    return dict(schema=BINDING, kind=kind, plan_sha256=study.plan, inputs_sha256=study.snapshot,
                identity=identity, versions=versions, report=report)


def _groups(kind, report, study, versions):
    require(report["quality_approved"] is False and count(report["clips"]) == len(study.rows))
    groups = report["groups"]
    if kind == "asr":
        require(isinstance(versions, dict))
        if study.zh_t2s is not None:
            require(versions.get(OPENCC) == OPENCC_VERSION)
        else:
            require(OPENCC not in versions)
    if kind == "prosody":
        require(report["schema"] == "cv2-prosody-v1" and report["thresholds"] == {}
                and report["settings"]["sample_rate"] == 24000)
        require(isinstance(groups, list) and len(groups) == len(study.groups))
        groups = {g["language"]: g for g in groups}
        require(sum(count(g["failed_pairs"]) for g in groups.values()) == count(report["failed_pairs"]))
    else:
        require(report["metric_scope"] == {"asr": "asr_only", "speaker": "speaker_similarity_only"}[kind])
    require(groups.keys() == study.groups.keys())
    for language, rows in study.groups.items():
        g = groups[language]
        n = len(rows)
        if kind == "prosody":
            require(count(g["clips"]) == n and g["failed_pairs"] <= n)
        for side in SIDES:
            data = g[side]
            if kind != "prosody":
                require(count(data["clips"]) == n)
            seconds = sum(r[side]["frames"] for r in rows) / 24000
            tolerance = n / speaker.RATE if kind == "speaker" else 1e-7
            require(abs(number(data["audio_s"]) - seconds) <= tolerance)
    return groups


def _load(study, kind, file):
    if file is None:
        return "missing", None
    obj = checked(file)
    if obj.get("schema") != BINDING:
        return "unbound", None
    require(obj.keys() == {"schema", "kind", "plan_sha256", "inputs_sha256", "identity", "versions", "report"})
    identity_ok = obj["identity"] == _identity(kind)
    if not identity_ok and "asr_normalization" not in study.languages.get("zh", {}):
        identity_ok = obj["identity"] == _identity(kind, legacy=True)
    if (not study.snapshot or obj["kind"] != kind or obj["plan_sha256"] != study.plan
            or obj["inputs_sha256"] != study.snapshot or not identity_ok):
        return "mismatched", None
    return "bound", _groups(kind, obj["report"], study, obj["versions"])


class Gates:
    def __init__(self, rules):
        self.rules = rules
        self.failed = set()
        self.missing = set()

    def check(self, key, value, suffix=""):
        if key not in self.rules:
            return
        if value is None:
            self.missing.add(key + suffix)
        else:
            limit = self.rules[key]
            if (key.startswith("min_") and value < limit) or (key.startswith("max_") and value > limit):
                self.failed.add(key + suffix)


def _asr(group, rows, gates):
    unit = asr.UNITS[rows[0]["language"]]
    metric = "cer" if unit == "char" else "wer"
    units = sum(row["units"] for row in rows)
    require(group["unit"] == unit and group["failed_checks"] == [] and "regression_pp" in group)
    mode = gates.rules.get("asr_normalization", "raw")
    raw = dict(metric=metric, units=units)
    fields = {"t2s_units", "t2s_errors", "t2s_cer"} if mode != "raw" else set()
    if fields:
        simple_units = sum(row["t2s_units"] for row in rows)
        t2s = dict(metric="cer", units=simple_units)
    for side in SIDES:
        stats = group[side]
        require({"errors", "units", "hypothesis_units", "empty_hypotheses", metric} <= stats.keys())
        require({k for k in stats if k.startswith("t2s_")} == fields)
        errors, hyp = count(stats["errors"]), count(stats["hypothesis_units"])
        empty = count(stats["empty_hypotheses"], len(rows))
        require(count(stats["units"]) == units and abs(hyp-units) <= errors <= hyp+units
                and hyp >= len(rows)-empty and (hyp == 0) == (empty == len(rows))
                and number(stats[metric]) == errors/units)
        raw[side] = dict(errors=errors, rate=errors/units, empty=empty)
        if fields:
            edits = count(stats["t2s_errors"])
            require(count(stats["t2s_units"]) == simple_units and abs(hyp-simple_units) <= edits <= hyp+simple_units
                    and number(stats["t2s_cer"]) == edits/simple_units and (errors or not edits))
            t2s[side] = dict(errors=edits, rate=edits/simple_units, empty=empty)
        if empty:
            gates.failed.add("empty_asr_" + side)
    raw["regression_pp"] = 100*(raw["candidate"]["rate"] - raw["baseline"]["rate"])
    require(number(group["regression_pp"], -1e12) == raw["regression_pp"])
    if fields:
        t2s["regression_pp"] = 100*(t2s["candidate"]["rate"] - t2s["baseline"]["rate"])
    selected = t2s if mode == "t2s" else raw
    gates.check("max_error_rate", selected["candidate"]["rate"])
    gates.check("max_asr_regression_pp", selected["regression_pp"])
    if fields:
        return dict(scored_as="t2s" if mode == "t2s" else "raw", raw=raw, t2s=t2s)
    return raw


def _speaker(group, rows, gates):
    require(group["failed_checks"] == [])
    stats = {}
    for side in SIDES:
        obj = group[side]
        unique = count(obj["unique_audio"], len(rows))
        if unique < len(rows):
            gates.failed.add("reused_audio_" + side)
        low = number(obj["min_cosine"], -1, 1)
        mean = number(obj["mean_cosine"], low-1e-12, (low+len(rows)-1)/len(rows)+1e-12)
        stats[side] = dict(min_cosine=low, mean_cosine=mean, unique_audio=unique)
    delta = stats["candidate"]["mean_cosine"] - stats["baseline"]["mean_cosine"]
    require(abs(delta-number(group["mean_paired_delta"], -2, 2)) <= 1e-12)
    loss = number(group["worst_regression"], -2, 2)
    require(loss >= -delta-1e-12)
    if len(rows) == 1:
        require(abs(loss+delta) <= 1e-12)
    candidate = group["candidate"]
    gates.check("min_cosine", stats["candidate"]["min_cosine"])
    gates.check("max_speaker_regression", loss)
    if "min_margin" in gates.rules:
        margin = candidate.get("min_margin")
        gates.check("min_margin", None if margin is None else number(margin, -2, 2))
        stats["min_margin"] = margin
    if "min_window_cosine" in gates.rules:
        n = count(candidate["windowed_clips"], len(rows))
        quiet = count(candidate["quiet_windows"])
        if (n != len(rows) or quiet or count(candidate["scored_windows"]) < 2*n
                or any(row["candidate"]["frames"] < 6*24000 for row in rows)):
            gates.missing.add("speaker_windows")
        low = candidate["min_window_cosine"]
        gates.check("min_window_cosine", None if low is None else number(low, -1, 1))
        stats.update(windowed_clips=n, quiet_windows=quiet, min_window_cosine=low)
    return dict(stats, mean_paired_delta=delta, worst_regression=loss)


def _prosody(group, rows, gates):
    result = {}
    if group["failed_pairs"] or group["failed_checks"]:
        gates.failed.add("prosody_input")
    for side in SIDES:
        info = group[side]
        if count(info["quiet_clips"], len(rows)) or count(info["constant_clips"], len(rows)):
            gates.failed.add("invalid_audio_" + side)
        require(count(info["seams"]) == sum(len(row[side]["seams"]) for row in rows)
                and count(info["seam_clips"]) == sum(bool(row[side]["seams"]) for row in rows))
        require(number(info["max_clip_fraction"], 0, 1) == max(r[side]["clip_fraction"] for r in rows))
        actual = [r[side]["seam_step"] for r in rows if r[side]["seams"]]
        require(number(info["max_seam_step"], 0, 2) == max(actual) if actual else info["max_seam_step"] is None)
    duration = [100*((r["candidate"]["frames"]/24000)/(r["baseline"]["frames"]/24000)-1) for r in rows]
    expected = dict(min=min(duration), max=max(duration), mean=math.fsum(duration)/len(rows))
    observed = group["paired"]["duration_delta_pct"]
    require(observed["n"] == len(rows) and all(observed[k] == v for k, v in expected.items()))
    c = group["candidate"]
    for field, gate, absolute in (("duration_delta_pct", "max_duration_change_pct", True),
                                  ("pause_delta_ms", "max_pause_growth_ms", False),
                                  ("pitch_shift_st", "max_pitch_shift_st", True),
                                  ("contour_mae_st", "max_contour_mae_st", False)):
        s = group["paired"][field]
        n = count(s["n"], len(rows))
        if n:
            lo, hi = number(s["min"], -1e9), number(s["max"], -1e9)
            require(lo <= hi)
            number(s["mean"], lo-1e-9, hi+1e-9)
            value = max(abs(lo), abs(hi)) if absolute else max(0., hi)
        else:
            require(s["min"] is None and s["max"] is None and s["mean"] is None)
            value = None
        gates.check(gate, value if n == len(rows) else None)
        result[field] = dict(pairs=n, worst=value)
    result.update(seam_clips=c["seam_clips"], seams=c["seams"], max_clip_fraction=c["max_clip_fraction"])
    gates.check("max_clip_fraction", result["max_clip_fraction"])
    for key, high in (("max_seam_step", 2), ("max_seam_excess_db", 300)):
        if key in gates.rules:
            value = c[key]
            covered = c["seam_clips"] == len(rows)
            if key == "max_seam_excess_db":
                covered = covered and count(c["contextual_seams"]) == c["seams"]
            result[key] = None if value is None else number(value, 0, high)
            gates.check(key, result[key] if covered else None)
    return result


def _ballots(study, key, ballots):
    if key is None:
        require(not ballots)
        return {}
    obj = listen.validate_key(listen.read(key[0], 8*MIB), key[1])
    require(obj["manifest_sha256"] == study.manifest_sha256 and len(obj["items"]) == len(study.rows))
    for expected, item in zip(study.rows, obj["items"], strict=True):
        require(item["id"] == expected["id"] and item["strata"]["language"] == expected["language"]
                and item["cluster"] == expected["cluster"] and item["assets"].keys() == {*SIDES, "prompt"})
        for side in (*SIDES, "prompt"):
            asset = item["assets"][side]
            require(asset["file_sha256"] == expected[side]["file"]
                    and count(asset["frames"]) == expected[side]["frames"])
    cells = defaultdict(list)
    if ballots:
        for cell in listen.unblind(obj, ballots):
            cells[cell["strata"]["language"]].append(cell)
    return {lang: listen.summarize(rows) for lang, rows in cells.items()}


def _listening(result, n, gates):
    if not result:
        gates.missing.add("listening")
        return None
    if result["rated"] != result["assigned"]:
        gates.missing.add("incomplete_ballots")
    if result["assigned"] < n * gates.rules["min_raters"]:
        gates.missing.add("min_raters")
    preference = result["preference"]
    gates.check("min_preference", preference.get("candidate_share"))
    gates.check("min_preference_lcb", preference["ci95"][0] if preference["ci95"] else None)
    gates.check("max_disagreement", result["disagreement"]["fraction"])
    for key, values in result["metrics"].items():
        if values["items"] < n or values["pairs"] != result["assigned"]:
            gates.missing.add("rating_" + key)
        if values["pairs"]:
            gates.check("min_rating", values["candidate"], "_" + key)
            gates.check("max_rating_regression", -values["delta"], "_" + key)
    if result["rated"]:
        for key, total in result["issues"]["candidate"].items():
            gates.check("max_issue_rate", total / result["rated"], "_" + key)
    return result


def _orders(study, files, gates):
    require(files.keys() <= set(SIDES))
    if not study.rules["orders"]:
        require(not files)
        return None
    if len(files) == 2:
        require(files["candidate"][1] != files["baseline"][1])
    summary = {}
    for side in SIDES:
        if side not in files:
            for gate in gates.values():
                gate.missing.add(side + "_order")
            continue
        order = checked(files[side])
        rows = order["rows"]
        require(order["schema"] == "tts-offline-v1" and count(order["scheduled"]) == len(rows) == len(study.rows)
                and order["quality_approved"] is False and order["sample_rate"] == 24000)
        retries = count(order["eos_retries"], 3)
        totals = Counter(completed=0, failed=0, attempts=0, eos_failures=0, recovered=0)
        errors = Counter()
        folders = set()
        for i, (row, item) in enumerate(zip(rows, study.rows, strict=True)):
            actual = item[side]
            folders.add(actual["path"].parent)
            require(count(row["index"]) == i and type(row["ok"]) is bool)
            attempts = count(row["attempts"], retries+1)
            losses = count(row["eos_failures"], attempts)
            totals.update(attempts=attempts, eos_failures=losses)
            if row["ok"]:
                require(row["file"] == actual["path"].name and row["error"] is None and attempts == losses+1
                        and count(row["frames"]) and row["frames"] == actual.get("frames", row["frames"]))
                totals.update(completed=1, recovered=int(bool(losses)))
            else:
                require(row["file"] is None and count(row["frames"]) == 0 and isinstance(row["error"], str))
                gates[item["language"]].failed.add(side + "_order")
                totals.update(failed=1)
                errors[row["error"]] += 1
        require(len(folders) == 1 and all(count(order[k]) == v for k, v in totals.items())
                and dict(errors) == order["errors"] and all(count(v) for v in order["errors"].values())
                and number(order["audio_s"]) == sum(row["frames"] for row in rows)/24000)
        summary[side] = dict(totals, eos_retries=retries, match_scope="index_filename_frames")
    return summary


def _capacity(rule, file):
    if rule is None:
        require(file is None)
        return None, None
    if file is None:
        return None, "incomplete"
    expected = checked(file, 16*MIB)
    payload = capacity.read_report(file[0])
    require(fingerprint(payload) == expected["digest"])
    plan = payload["conditions"]
    require(all(plan[k] == rule[k] for k in ("fixture_sha256", "workload_sha256")))
    limits = rule["limits"]
    result = capacity.assess(plan, payload["measurements"], limits, payload["hourly_cost"])
    require(result["mode"] == rule["mode"])
    best = result["highest_contiguous_candidate"]
    state = None
    if best is None or best < rule["min_level"] or result["stopped_early"]:
        state = "rejected" if any(v["status"] == "rejected" for v in result["levels"]) else "incomplete"
    return dict(result, limits=limits, min_level=rule["min_level"], paired_with_audio=False), state


def review(study, *, evidence=None, key=None, ballots=(), orders=None, capacity_report=None):
    """Recompute decisions from bound observations. No outcome authorizes release."""
    evidence = evidence or {}
    require(evidence.keys() <= set(KINDS) and (not ballots or key is not None))
    require(study.snapshot or study.missing)
    gates = {lang: Gates(rules) for lang, rules in study.languages.items()}
    status, scores = {}, {}
    for kind in KINDS:
        status[kind], scores[kind] = _load(study, kind, evidence.get(kind))
    human = _ballots(study, key, ballots) if study.snapshot else {}
    runs = _orders(study, orders or {}, gates)
    service, service_state = _capacity(study.rules["capacity"], capacity_report)
    groups = {}
    for lang, items in study.groups.items():
        gate = gates[lang]
        texts = len({row["cluster"] for row in items})
        if texts < gate.rules["min_texts"]:
            gate.missing.add("min_texts")
        missing = {side: study.missing[lang, side] for side in SIDES}
        if any(missing.values()):
            gate.missing.add("missing_audio")
        group = dict(expected=len(items), distinct_texts=texts, missing_audio=missing,
                     identical_pairs=sum(bool(r["candidate"].get("pcm")) and
                                         r["candidate"]["pcm"] == r["baseline"].get("pcm") for r in items))
        for kind, analyze in zip(KINDS, (_asr, _speaker, _prosody), strict=True):
            if scores[kind] is None:
                gate.missing.add(kind + "_" + status[kind])
            else:
                group[kind] = analyze(scores[kind][lang], items, gate)
        group["listening"] = _listening(human.get(lang), len(items), gate)
        groups[lang] = dict(group, failed=sorted(gate.failed), insufficient=sorted(gate.missing))
    failed = any(g.failed for g in gates.values()) or service_state == "rejected"
    missing = any(g.missing for g in gates.values()) or service_state == "incomplete"
    state = "rejected" if failed else "incomplete" if missing else "ready_for_review"
    return dict(schema=SCHEMA, status=state, plan_sha256=study.plan, inputs_sha256=study.snapshot,
                evidence_sha256={k: v[1] for k, v in evidence.items() if v is not None},
                key_sha256=key[1] if key is not None and study.snapshot else None,
                policy=study.rules, pairs=len(study.rows), groups=groups, evidence=status, orders=runs,
                capacity=service, capacity_blocker=service_state, quality_approved=False,
                production_approved=False, stable_capacity_claimed=False)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. See --help.\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    jobs = parser.add_subparsers(dest="job", required=True)
    for name in ("freeze", "measure", "review"):
        cmd = jobs.add_parser(name, allow_abbrev=False)
        if name == "measure":
            cmd.add_argument("kind", choices=KINDS)
            cmd.add_argument("--model", type=Path, help="local Whisper directory or WeSpeaker ONNX")
        cmd.add_argument("manifest", type=Path)
        cmd.add_argument("--policy", type=Path, required=True)
        if name != "freeze":
            cmd.add_argument("--expect", required=True, help="independently recorded plan SHA-256")
            cmd.add_argument("--output", required=True, type=Path)
        if name == "review":
            for item in (*KINDS, "key", "baseline-order", "candidate-order", "capacity"):
                cmd.add_argument("--" + item, nargs=2, metavar=("FILE", "SHA256"))
            cmd.add_argument("--ballots", nargs="+", type=Path, default=())
    args = parser.parse_args(argv)
    try:
        study = Study(args.manifest, args.policy, getattr(args, "expect", None))
        if args.job == "freeze":
            print(listen.pack(dict(plan_sha256=study.plan, pairs=len(study.rows),
                                   languages={k: len(v) for k, v in study.groups.items()})).decode())
            return 0
        require(args.output.suffix.lower() != ".wav")
        with listen.publish(args.output) as directory:
            study.inspect()
            if args.job == "measure":
                report = measure(study, args.kind, args.model)
            else:
                evidence = {k: getattr(args, k) for k in KINDS}
                orders = {s: getattr(args, s+"_order") for s in SIDES if getattr(args, s+"_order")}
                report = review(study, evidence=evidence, key=args.key, ballots=args.ballots,
                                orders=orders, capacity_report=args.capacity)
                require(Study(args.manifest, args.policy, args.expect).inspect().snapshot == study.snapshot)
            data = listen.pack(report)
            listen.write(directory, "result", data)
        state = report.get("status", "measured")
        print(listen.pack(dict(status=state, sha256=listen.digest(data), quality_approved=False)).decode())
        return int(state in ("rejected", "incomplete"))
    except Exception:
        # Inputs can contain private paths, audio labels, references and ballot details.
        print(f"{args.job} failed. Check local inputs, plan, file digests and evaluator dependencies.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
