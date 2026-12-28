"""Automatic language detection evidence for single-window Whisper SDK trials."""
from collections import Counter, defaultdict
import csv
import math

from .plan import LANG, identity, require


def freeze(args, plan):
    mode = getattr(args, "language_mode", "fixed")
    limit = getattr(args, "max_language_error_percent", None)
    if mode == "fixed":
        require(limit is None, "a language error limit requires --language-mode auto")
        return
    require(mode == "auto", "unknown language mode")
    plan["language_detection"] = dict(segments=1, threshold=0.5, max_error_percent=limit)
    validate(plan)


def validate(plan):
    if "language_detection" not in plan:
        return
    d = plan["language_detection"]
    require(plan["workload"]["kind"] == "offline" and len(plan["origin"]["prompts"]) > 1,
            "language identification needs an offline multilingual plan")
    require(isinstance(d, dict) and d.keys() == {"segments", "threshold", "max_error_percent"}
            and type(d["segments"]) is int and d["segments"] == 1 and d["threshold"] == .5,
            "use one window for automatic language detection")
    value = d["max_error_percent"]
    require(value is None or (type(value) in (int, float) and 0 <= value <= 100),
            "language error limit must be between 0 and 100 percent")


def capabilities(plan, evidence):
    """The SDK's advertised languages can exceed the loaded model's candidates."""
    if "language_detection" not in plan:
        require("language_support" not in evidence, "automatic evidence on a fixed-language plan")
        return
    support = evidence["language_support"]
    codes = support["advertised"]
    require(support["multilingual"] is True and isinstance(codes, list)
            and all(isinstance(k, str) and LANG.fullmatch(k) for k in codes)
            and codes == sorted(set(codes)) and set(plan["origin"]["prompts"]) <= set(codes)
            and support["mode"] == "auto", "inconsistent multilingual SDK capabilities")


def verify(prediction, candidates):
    """Validate the whole language distribution, not just the top label."""
    code, p, rank = (prediction[k] for k in ("code", "probability", "rank"))
    require(isinstance(rank, list) and len(rank) == len(candidates)
            and all(isinstance(pair, (list, tuple)) and len(pair) == 2
                    and isinstance(pair[0], str) and type(pair[1]) in (float, int)
                    and 0 <= pair[1] <= 1 for pair in rank)
            and {key for key, _ in rank} == set(candidates),
            "prediction must cover every registered language once")
    require(all(x[1] >= y[1] for x, y in zip(rank, rank[1:]))
            and math.isclose(math.fsum(q for _, q in rank), 1., abs_tol=0.002)
            and type(p) in (int, float) and (code, p) == tuple(rank[0]),
            "invalid language ranking or probability")


class Results:
    """Always use planned exposure as denominator, even after decoding failures."""

    def __init__(self, plan):
        self.plan = plan
        self.rows = []
        self.groups = defaultdict(Counter)
        self.confusion = defaultdict(Counter)

    def add(self, k, row):
        clip = self.plan["clips"][k]
        target = clip["language"]
        delivered = row["error"] is None
        code = confidence = None
        if "prediction" in row:
            require(row["input_sha256"] == identity(clip), "language result belongs to another input")
            result = row["prediction"]
            verify(result, self.plan["origin"]["prompts"])
            code, confidence = result["code"], result["probability"]
            self.confusion[target][code] += 1
        else:
            require(not delivered, "successful automatic transcript without language prediction")
        self.rows.append((code, confidence, delivered))
        for name in (target, "overall"):
            cell = self.groups[name]
            cell["planned"] += 1
            cell["unavailable"] += int(code is None)
            cell["incorrect"] += int(code is not None and code != target)
            cell["correct"] += int(code == target)
            cell["transcription_failures"] += int(not delivered)
            cell["correct_and_delivered"] += int(code == target and delivered)
        return code == target

    def summary(self):
        require(len(self.rows) == self.plan["workload"]["planned"], "incomplete language plan")
        groups, violations = {}, []
        limit = self.plan["language_detection"]["max_error_percent"]
        for name, cell in self.groups.items():
            n = cell["planned"]
            error = 100 * (n - cell["correct"]) / n
            groups[name] = dict(cell, error_percent=error,
                                joint_error_percent=100 * (n - cell["correct_and_delivered"]) / n)
            if limit is not None and error > limit + 1e-10:
                violations.append(name)
        return dict(groups=groups, confusion=dict(self.confusion), violations=violations, max_error_percent=limit)


def paired(path, a, b):
    """Use manifest positions only. Do not expose IDs, labels or tokens in the CSV."""
    clips = a.plan["clips"]
    paired = agreement = 0
    peak = None
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("order", "index", "expected", "baseline", "baseline_probability", "baseline_delivered",
                         "candidate", "candidate_probability", "candidate_delivered"))
        for i, ((x, p, ok), (y, q, success)) in enumerate(zip(a.rows, b.rows, strict=True)):
            order, k = divmod(i, len(clips))
            writer.writerow((order, k, clips[k]["language"], x, p, int(ok), y, q, int(success)))
            if x is not None and y is not None:
                paired += 1
                if x == y:
                    agreement += 1
                    peak = max(peak or 0., abs(p-q))
    return dict(planned=len(a.rows), both_predicted=paired, agree=agreement,
                disagree=paired-agreement, missing_either=len(a.rows)-paired,
                max_probability_gap_when_agreeing=peak)
