"""Observed text and retrospective prefix stability, without logging transcripts."""
from collections import Counter, defaultdict

from evaluation.wer import words
from .plan import require


def p95(values):
    return sorted(values)[len(values) - 1 - len(values) // 20] if values else None


def elapsed_ms(end, start):
    return (round(end * 1e9) - round(start * 1e9)) / 1e6


def visibility(planned, observed, limit):
    """An unobserved response is a miss, including a right-censored last preview."""
    missing = planned - len(observed)
    require(missing >= 0, "more visible first responses than starts")
    allowed = planned // 20
    late = sum(v > limit for v in observed)
    return dict(planned=planned, observed=len(observed), missing=missing, late=late, allowed=allowed,
                p95_ms=None if missing > allowed or not planned else sorted(observed)[planned - 1 - allowed],
                passed=bool(planned and missing + late <= allowed))


class Prefix:
    """One turn, using only sequence lengths and longest common prefixes."""
    def __init__(self):
        self.last = self.lead = self.lead_shared = self.removed = self.shown = 0
        self.stable_ms = None
        self.preview = False

    def observe(self, triple, elapsed, final):
        n, shared, lead_shared = triple
        require(shared <= min(self.last, n), "impossible previous prefix")
        if not self.lead:
            self.lead = n
            self.preview = n > 0 and not final
            require(lead_shared == n, "incorrect first preview prefix")
        else:
            # Of three pairwise LCPs, the two smallest must be equal.
            short, middle, _ = sorted((self.lead_shared, shared, lead_shared))
            require(short == middle and lead_shared <= min(self.lead, n), "impossible first preview prefix")
        self.shown += self.last
        self.removed += self.last - shared
        if not shared:
            self.stable_ms = elapsed if n else None
        self.last, self.lead_shared = n, lead_shared


def percent(a, b):
    return 100 * a / b if b else None


class Revisions:
    def __init__(self):
        self.latencies = []
        self.count = Counter()

    def finish(self, prefix):
        c = self.count
        c["turns"] += 1
        if prefix.stable_ms is not None:
            self.latencies.append(prefix.stable_ms)
        if prefix.preview:
            c["previews"] += 1
            c["revised"] += prefix.removed > 0
            c["shown"] += prefix.shown
            c["removed"] += prefix.removed
            c["initial"] += prefix.lead
            c["changed"] += prefix.lead_shared < prefix.lead
            c["retracted"] += prefix.lead - prefix.lead_shared

    def summary(self):
        c = self.count
        return dict(complete_turns=c["turns"], stable_turns=len(self.latencies),
                    first_stable_p95_ms=p95(self.latencies), preview_turns=c["previews"],
                    any_revision_turns=c["revised"], any_revision_percent=percent(c["revised"], c["previews"]),
                    first_preview_changed_turns=c["changed"],
                    first_preview_changed_percent=percent(c["changed"], c["previews"]),
                    first_preview_units=c["initial"], first_preview_retracted=c["retracted"],
                    first_preview_retracted_percent=percent(c["retracted"], c["initial"]),
                    displayed_units=c["shown"], erased_units=c["removed"],
                    erased_percent=percent(c["removed"], c["shown"]))


UNITS = ("words", "chars")


class Display:
    """Count by first scheduled cut. Stability requires a successful, complete turn."""
    def __init__(self, plan):
        self.languages = [c["language"] for c in plan["clips"]]
        self.limit = plan["workload"]["first_ms"]
        self.starts, self.visible = Counter(), defaultdict(list)
        self.active, self.prefixes, self.groups = {}, {}, {}
        self.recorded = None
        self.left = self.failed = 0

    def add(self, event, row):
        due, side, lane, turn, k, _, first, final = event
        key = side, lane, turn
        if first:
            cell = 30 * int(due // 30), side
            self.starts[cell] += 1
            self.active[key] = dict(start=due, cell=cell, seen=False, failed=False)
        current = self.active.get(key)
        error = row["error"]
        when = elapsed_ms(row["end_s"], current["start"]) if current else None
        if current:
            current["failed"] |= bool(error)
            if row["nonempty"] and not current["seen"]:
                self.visible[current["cell"]].append(when)
                current["seen"] = True
        present = [unit + "_prefix" in row for unit in UNITS]
        require(present[0] == present[1] and not (error and present[0]), "partial or failed prefix evidence")
        if not error:
            if self.recorded is None:
                self.recorded = present[0]
            require(present[0] == self.recorded, "mixed prefix evidence")
            if self.recorded:
                terms, chars = row["words_prefix"], row["chars_prefix"]
                require(all(isinstance(t, list) and len(t) == 3 and all(type(n) is int and n >= 0 for n in t)
                            for t in (terms, chars)) and all(a <= b for a, b in zip(terms, chars))
                        and bool(terms[0]) == bool(chars[0]) and (row["nonempty"] or not terms[0]),
                        "invalid word or character prefix length")
                if key not in self.prefixes:
                    self.prefixes[key] = (Prefix(), Prefix())
                for prefix, triple in zip(self.prefixes[key], (terms, chars)):
                    prefix.observe(triple, when, final)
        if not final:
            return
        self.active.pop(key, None)
        sequences = self.prefixes.pop(key, ())
        if current is None:
            self.left += 1
        elif current["failed"]:
            self.failed += 1
        elif sequences:
            for group in ("overall", self.languages[k]):
                if group not in self.groups:
                    self.groups[group] = {unit: Revisions() for unit in UNITS}
                for unit, prefix in zip(UNITS, sequences):
                    self.groups[group][unit].finish(prefix)

    def check_final(self, row, text):
        if self.recorded:
            terms = words(text)
            require(row["words_prefix"][0] == len(terms) and row["chars_prefix"][0] == sum(map(len, terms)),
                    "final text differs from the replay prefix evidence")

    def summary(self, windows):
        misses = []
        for cell in windows:
            result = visibility(self.starts[cell], self.visible[cell], self.limit)
            if not result["passed"]:
                misses.append(dict(start_s=cell[0], side=cell[1], **result))
        total = visibility(sum(self.starts.values()), [x for times in self.visible.values() for x in times], self.limit)
        stability = None
        if self.recorded:
            groups = {k: {unit: item.summary() for unit, item in v.items()} for k, v in self.groups.items()}
            stability = dict(left_boundary_finals=self.left, unfinished_starts=len(self.active),
                             failed_turns=self.failed, groups=groups)
        return dict(visible_first=total, visible_pass=not misses, visible_missed_windows=misses,
                    stability=stability)
