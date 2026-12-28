"""Recompute service and per-recording metrics from planned events, never successful rows alone."""
from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from functools import lru_cache
import math

from evaluation.wer import words, distance
from . import long_form, sdk_greedy
from .display import Display, elapsed_ms, p95
from .language import Results
from .plan import RATE, digest, identity, load, records, require, resolve_events


SERVER_COUNTS = ("admitted", "http_200", "http_422", "http_503", "http_504", "http_timeouts",
                 "queue_full", "expired_before_admission", "duplicate_active_id")


def accounting(replay, planned):
    status = replay.get("accounting_check")
    counts = replay.get("server_counts")
    if status is None and counts is None:
        return None
    if status == "unavailable":
        require(counts is None, "unavailable accounting cannot have service deltas")
        return status
    require(isinstance(counts, dict) and counts.keys() == set(SERVER_COUNTS)
            and all(type(n) is int for n in counts.values()), "invalid service accounting")
    exact = all(n == (planned if name in ("admitted", "http_200") else 0) for name, n in counts.items())
    require(status == ("ok" if exact else "mismatch"), "service accounting conflicts with planned load")
    return status


def measured(values, limit):
    return dict(n=len(values), p95_ms=p95(values), over=sum(x > limit for x in values))


@lru_cache(maxsize=4096)
def errors(ref, text):
    hyp = words(text)
    def edits(a, b):
        return (long_form.distance if max(len(a), len(b)) > 256 else distance)(a, b)
    return edits(ref, hyp), edits("".join(ref), "".join(hyp))


class Finals:
    """Independent input scoring and the actual service/quality intersection."""

    def __init__(self, plan, refs, *, words_only=False, character_counts=False):
        self.clips = plan["clips"]
        self.ref = [tuple(row) for row in refs] if refs is not None else None
        self.words_only = words_only
        self.character_counts = character_counts
        self.counts_only = words_only or character_counts
        require(not character_counts or (not words_only and self.ref), "need labels for character evidence")
        self.policy = plan["policy"]
        require(not words_only or self.policy["metric"] == "wer", "no character evidence in live service trace")
        self.stats = [Counter() for _ in self.clips]
        self.eligible = self.qualified = 0  # Original samples, never prefixes.
        # The same recording may be accepted on different replays in each arm.
        self.final_indices = array("I")
        self.valid_finals = bytearray()
        self.qualified_finals = bytearray()
        self.hashes = []
        self.windows = [] if "long_form" in plan else None
        self.arrivals = [] if "segment_times" in plan else None
        self.languages = Results(plan) if "language_detection" in plan else None
        self.denied = frozenset(plan["origin"]["suppress"]) | {plan["origin"]["eos"]}
        self.vocab = plan["origin"]["vocab"]
        self.cap = plan["decoding"]["max_new_tokens"]
        self.ngram = plan["decoding"].get("no_repeat_ngram_size", 0)

    def unit(self, k, metric):
        if metric == "mixed":
            return "cer" if self.clips[k]["language"] in self.policy["cer_languages"] else "wer"
        return metric

    def size(self, k, metric):
        return len(self.ref[k]) if self.unit(k, metric) == "wer" else len("".join(self.ref[k]))

    def add(self, k, row, eligible, *, correct_language=True, provider=None):
        value = self.stats[k]
        value["planned"] += 1
        self.final_indices.append(k)
        self.valid_finals.append(row is not None and bool(eligible))
        self.qualified_finals.append(0)
        if row is None:
            if self.windows is not None:
                self.windows.append(None)
            self.hashes.append(None)
            return
        if self.counts_only:
            self.hashes.append(None)
        else:
            text, tokens = row["text"], row["tokens"]
            require(isinstance(text, str) and text.strip() and isinstance(tokens, list)
                    and tokens and (self.windows is not None or len(tokens) < self.cap)
                    and all(type(t) is int and 0 <= t < self.vocab and t not in self.denied for t in tokens),
                    "empty, masked or possibly truncated output")
            if self.ngram:
                n = self.ngram
                positions = range(len(tokens) - n + 1)
                require(len({tuple(tokens[i:i+n]) for i in positions}) == len(positions),
                        "output violates the frozen token repetition policy")
            if self.windows is not None:
                parts = long_form.parts(row, self.clips[k]["samples"], provider, self.cap)
                self.windows.append([(identity(s), identity(ids)) for s, ids in parts])
            else:
                require("windows" not in row, "unexpected continuous evidence for a single window")
            self.hashes.append((identity(text), identity(tokens), identity(words(text))))
        value["success"] += 1
        if eligible:
            self.eligible += self.clips[k]["samples"]
        if not self.ref:
            return
        ref = self.ref[k]
        if self.counts_only:
            we = row["errors"]
            require(type(we) is int and we >= 0 and type(row["ref_words"]) is int
                    and row["ref_words"] == len(ref), "invalid replay quality denominator")
            if self.character_counts:
                ce, nchars = row["char_errors"], row["ref_chars"]
                require(type(ce) is int and type(nchars) is int and nchars == self.size(k, "cer")
                        and "words_prefix" in row and "chars_prefix" in row,
                        "invalid character denominator or missing output lengths")
                nw, nc = row["words_prefix"][0], row["chars_prefix"][0]
                require(abs(len(ref) - nw) <= we <= max(len(ref), nw)
                        and abs(nchars - nc) <= ce <= max(nchars, nc) and (we > 0 or ce == 0),
                        "word or character edits conflict with transcript lengths")
                value["cer"] += ce
        else:
            we, ce = errors(ref, text)
            value["cer"] += ce
        value["wer"] += we
        ceiling = self.policy["max_clip_percent"]
        if eligible and correct_language and ceiling is not None:
            metric = self.unit(k, self.policy["metric"])
            loss = we if metric == "wer" else ce
            if 100 * loss <= self.size(k, metric) * ceiling:
                self.qualified += self.clips[k]["samples"]
                self.qualified_finals[-1] = 1

    def summary(self, span):
        out = dict(valid_eligible_x=self.eligible / RATE / span,
                   quality_eligible_x=(self.qualified / RATE / span
                                       if self.ref and self.policy["max_clip_percent"] is not None else None))
        groups = defaultdict(list)
        for k, row in enumerate(self.clips):
            groups["overall"].append(k)
            groups[row["language"]].append(k)
        if self.languages:
            out["language_detection"] = self.languages.summary()
        out["quality"] = {name: self.group(name, group) for name, group in groups.items()}
        return out

    def group(self, name, group):
        planned = sum(self.stats[k]["planned"] for k in group)
        success = sum(self.stats[k]["success"] for k in group)
        missing = sum(not self.stats[k]["success"] for k in group)
        q = dict(unique_inputs=len(group), planned_finals=planned, valid_finals=success,
                 clips_without_success=missing)
        if not self.ref or success != planned or missing:
            return q
        metrics = ["wer"] if self.words_only else ["wer", "cer"]
        if self.policy["metric"] == "mixed":
            metrics.append("mixed")
        for metric in metrics:
            ref = sum(self.size(k, metric) for k in group)
            loss = math.fsum(self.stats[k][self.unit(k, metric)] / self.stats[k]["success"] for k in group)
            total_loss = sum(self.stats[k][self.unit(k, metric)] for k in group)
            total_ref = sum(self.size(k, metric) * self.stats[k]["success"] for k in group)
            q[metric] = dict(reference_units=ref, equal_clip_errors=loss, percent=100 * loss / ref,
                             exposure_percent=100 * total_loss / total_ref)
            if metric == "mixed":
                q[metric]["unit"] = "mixed" if name == "overall" else self.unit(group[0], metric)
        return q


def offline(plan, folder, data, finals):
    origin = data["evidence"]
    imported = origin["route"] in ("DHI", "registered_eager")
    accelerated = sdk_greedy.key(origin)
    beam_work = Counter()
    require(not (accelerated and imported), "accelerated SDK requires an isolated owner")
    steps = 0
    require(len(data["orders"]) == plan["workload"]["orders"], "wrong number of repeats")
    start, prev = data["start_ns"], data["ready_ns"]
    orders, latency, api, faults = [], [], [], Counter()
    for j, order in enumerate(data["orders"]):
        begin, finish = order["begin_ns"], order["finish_ns"]
        require(type(begin) is type(finish) is int and prev <= begin < finish <= data["stop_ns"],
                "overlapping or inconsistent order times")
        prev = finish
        path = folder / f"order-{j:03}.jsonl"
        require(digest(path) == order["sha256"], "order file changed")
        failed = valid = 0
        calls = []
        for k, (clip, row) in enumerate(zip(plan["clips"], records(path), strict=True)):
            require(type(row["index"]) is int and row["index"] == k, "order index mismatch")
            if accelerated == "beam":
                beam_work.update(sdk_greedy.beam_row(plan, row))
            else:
                require("beam_work" not in row, "unrequested beam work")
            if not imported:
                require(type(row["elapsed_ns"]) is int and 0 < row["elapsed_ns"] <= finish - begin,
                        "invalid task clock")
            if finals.arrivals is not None:
                finals.arrivals.append(long_form.arrivals(row, clip["samples"]))
            else:
                require("segment_ns" not in row and "api_offset_ns" not in row, "unexpected segment clock")
            if finals.languages:
                correct = finals.languages.add(k, row)
            else:
                require("prediction" not in row, "language prediction on a fixed-language transcript")
                correct = True
            if row["error"] is not None:
                require(isinstance(row["error"], str) and row["error"], "invalid failure record")
                faults[row["error"]] += 1
                failed += 1
                finals.add(k, None, False)
            else:
                require(row["input_sha256"] == identity(clip), "result belongs to a different input")
                finals.add(k, row, True, correct_language=correct, provider=origin.get("provider"))
                valid += clip["samples"]
                if accelerated == "greedy":
                    steps += sdk_greedy.steps(len(row["tokens"]), plan["decoding"]["max_new_tokens"],
                                              data["invocation"]["greedy"]["check_every"])
                if not imported:
                    latency.append(row["elapsed_ns"] / 1e6)
                    if "api_ns" in row:
                        require(type(row["api_ns"]) is int and 0 < row["api_ns"] <= row["elapsed_ns"],
                                "inconsistent API clock")
                        api.append(row["api_ns"] / 1e6)
                        calls.append(row["api_ns"])
        require(failed == order["failed"], "wrong failure count")
        elapsed = (finish - begin) / 1e9
        cpu = order.get("process_cpu_ns")
        require(cpu is None or type(cpu) is int and cpu >= 0, "invalid order CPU clock")
        require(not calls or len(calls) + failed == len(plan["clips"]), "missing API timing")
        orders.append(dict(index=j, failed=failed, valid_audio_s=valid / RATE, processing_s=elapsed,
                           process_cpu_s=cpu / 1e9 if cpu is not None else None,
                           sum_successful_api_s=sum(calls) / 1e9 if calls else None,
                           complete_x=None if failed else valid / RATE / elapsed,
                           cold_x=valid / RATE * 1e9 / (finish - start) if j == 0 and not failed else None))
    span = (data["exit_ns"] - start) / 1e9
    if accelerated == "beam":
        sdk_greedy.check_beam(data, beam_work, faults, plan)
    if accelerated == "greedy":
        sdk_greedy.check_work(data, steps, faults, plan)
    warm = orders[1:]
    audio = sum(order["valid_audio_s"] for order in orders)
    return dict(orders=orders, failures=dict(faults), successful_task_p95_ms=p95(latency),
                successful_api_p95_ms=p95(api),
                warm_x=(sum(o["valid_audio_s"] for o in warm) / sum(o["processing_s"] for o in warm)
                        if warm and not faults else None),
                ready_s=(data["ready_ns"] - start) / 1e9, span_seconds=span,
                time_scope="runtime_start_to_end" if imported else "process_start_to_exit",
                complete_x=None if faults else audio / span, **finals.summary(span))


def check_character_totals(quality, groups):
    require(groups.keys() == quality.keys() - {"overall"}, "different character language groups")
    for name, reported in groups.items():
        observed = quality[name].get("cer")
        if observed is None:
            continue
        require(type(reported["reference_chars"]) is int
                and observed["reference_units"] == reported["reference_chars"]
                and all(type(reported[k]) in (int, float) for k in ("char_errors_equal_clip", "cer_percent"))
                and math.isclose(observed["equal_clip_errors"], reported["char_errors_equal_clip"], abs_tol=1e-10)
                and math.isclose(observed["percent"], reported["cer_percent"], abs_tol=1e-10),
                "character totals differ from registered replay")


def online(plan, folder, data, finals):
    replay = load(folder / "replay.json")
    trace = folder / "events.jsonl"
    require(identity(replay) == data["replay_sha256"] and digest(trace) == replay["trace_sha256"],
            "replay summary or trace changed")
    work = plan["workload"]
    require(all(replay[key] == work[key] for key in ("seed", "lanes", "seconds", "planned", "schedule_sha256"))
            and replay.get("driver", "threads") == work["driver"]
            and replay["inputs_sha256"] == identity([(r["language"], r["samples"], r["pcm_sha256"]) for r in plan["clips"]])
            and replay["model_id"] == plan["origin"]["model_id"] and replay["requests"] == work["planned"],
            "different replay plan or model")
    if finals.counts_only and "character_counts" in replay:
        require(replay["character_counts"] is finals.character_counts is bool(plan["labels_sha256"]),
                "inconsistent character evidence marker")
    if not finals.counts_only:
        path = folder / "finals.jsonl"
        require(digest(path) == replay["finals_sha256"] and replay["simulation"] is False
                and replay["plan_id"] == plan["plan_id"] and replay["run_id"] == data["run_id"],
                "different final outputs or owner")
        if data.get("source") == "isolated_sdk":
            require(data["timing_pass"] is replay["timing_pass"] and
                    (replay["owner_check"] != "ok" or data["completed"] == work["planned"]),
                    "listener result disagrees with its exit receipt")
        replies = iter(records(path))

    display = Display(plan)
    events = resolve_events(plan)
    windows = {(start, side): ([], []) for start in range(0, work["seconds"], 30) for side in (0, 1)}
    failed_windows, faults = Counter(), Counter()
    last, first_start, timely = {}, {}, {}
    first_ms, final_ms, nonempty, send_lag = [], [], [], []
    reused = packed = first_total = final_total = ontime = good = boundary = 0
    for i, (event, row) in enumerate(zip(events, records(trace), strict=True)):
        due, side, lane, turn, k, size, first, final = event
        sent, end, error = row["sent_s"], row["end_s"], row["error"]
        if finals.counts_only:
            fields = {"errors", "ref_words", "char_errors", "ref_chars"} & row.keys()
            expected = set()
            if final and not error and plan["labels_sha256"]:
                expected.update(("errors", "ref_words"))
                if finals.character_counts:
                    expected.update(("char_errors", "ref_chars"))
            require(fields == expected, "partial or misplaced score fields in registered trace")
        key, cell = (side, lane, turn), (30 * int(due // 30), side)
        require(type(row["i"]) is int and row["i"] == i and
                all(type(v) in (float, int) and math.isfinite(v) for v in (sent, end))
                and due <= sent <= end and sent >= last.get((side, lane), 0), "invalid event clock or index")
        last[side, lane] = end
        require(all(type(row[name]) is bool for name in ("nonempty", "reused", "packed"))
                and (error is None or isinstance(error, str) and error and not row["nonempty"])
                and (not row["packed"] or (not final and not error and size <= 2 * RATE)),
                "invalid success, failure or packing flag")
        display.add(event, row)
        send_lag.append(elapsed_ms(sent, due))
        reused += int(row["reused"])
        packed += int(row["packed"])
        ms = elapsed_ms(end, due)
        if first:
            first_total += 1
            first_start[key] = due
            timely[key] = not error and row["nonempty"] and ms <= work["first_ms"]
        if error:
            faults[error] += 1
            failed_windows[cell] += 1
            if key in timely:
                timely[key] = False
        else:
            if first:
                first_ms.append(ms)
                windows[cell][0].append(ms)
            if row["nonempty"] and key in first_start:
                nonempty.append(elapsed_ms(end, first_start.pop(key)))
        if not final:
            continue
        final_total += 1
        boundary += int(key not in timely)
        joint = timely.pop(key, False)
        if error:
            finals.add(k, None, False)
            continue
        require(row["nonempty"], "empty final counted as a success")
        final_ms.append(ms)
        windows[cell][1].append(ms)
        if ms <= work["final_ms"]:
            ontime += 1
            good += size
        result = row if finals.counts_only else next(replies, None)
        require(result is not None and result["i"] == i, "missing or reordered final")
        if not finals.counts_only:
            display.check_final(row, result["text"])
        finals.add(k, result, joint and ms <= work["final_ms"])
    if not finals.counts_only:
        require(next(replies, None) is None, "unexpected extra final")

    passed = []
    missed = []
    for (key, (f, e)), row in zip(windows.items(), replay["windows"], strict=True):
        a, b = measured(f, 120), measured(e, 200)
        ok = bool(f and e and a["over"] <= len(f) // 20 and b["over"] <= len(e) // 20 and not failed_windows[key])
        require((row["start_s"], row["side"]) == key and row["failed"] == failed_windows[key]
                and row["passed"] is ok and all(row[name][k] == v
                    for name, summary in (("first", a), ("final", b)) for k, v in summary.items()),
                "listener window conflicts with trace")
        if not ok:
            missed.append(dict(start_s=key[0], side=key[1], failed=failed_windows[key], first=a, final=b))
        passed.append(ok)
    paired = sum(a and b for a, b in zip(passed[::2], passed[1::2]))
    span = max(float(work["seconds"]), max(last.values()))
    valid = not faults and paired == len(passed) // 2 and reused == len(events) and replay["owner_check"] == "ok"
    checks = accounting(replay, len(events))
    valid = valid and checks in (None, "ok")
    stats = dict(first=measured(first_ms, 120), final=measured(final_ms, 200),
                 first_nonempty=measured(nonempty, 120), first_without_observed_text=len(first_start),
                 failures=dict(faults), reused=reused, packed_previews=packed, on_time_finals=ontime,
                 send_lag_p95_ms=p95(send_lag), paired_pass=paired, paired_total=len(passed) // 2,
                 side_pass=sum(passed), span_seconds=span, eligible_audio_seconds_per_s=good / RATE / span,
                 timing_pass=valid)
    require(all(replay[k] == v for k, v in stats.items()), "replay summary conflicts with trace")
    results = finals.summary(span)
    if finals.character_counts:
        check_character_totals(results["quality"], replay["by_language"])
    complete = replay["owner_check"] == "ok" and (not finals.counts_only or
               (checks == "ok" and replay.get("backend_drain_checked") is True))
    return dict(**stats, accounting_check=checks, owner_check=replay["owner_check"],
                completion_evidence=complete, **display.summary(windows),
                planned_first=first_total, planned_final=final_total, boundary_finals=boundary,
                unfinished_starts=len(timely), missed_windows=missed, time_scope="scheduled_window_plus_drain",
                **results)
