"""Compare two local JSONL runs against one predeclared PCM index. Python 3.11+, standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "accept145/v1"
ID = re.compile(r"[A-Za-z0-9._-]{1,96}")
LANG = re.compile(r"[a-z]{2,3}")
SHA = re.compile(r"[a-fA-F0-9]{64}")
NATIVE = ("reference", "native")
CANDIDATE = ("B0", "F0", "short")
TIMES = ("queue", "backend", "server")
SOURCE = "43f40ca31ecef2551101071ba778b653a8e5e25f9b0522ab4ca08f7498de27e8"
# The next three definitions are copied verbatim from the pinned evaluate.py.

def norm_words(text):
    # Keep tones and marks in Hausa/Igbo/Yoruba; leave lexical apostrophes intact.
    text = unicodedata.normalize("NFC", text.casefold()).replace("’", "'")
    chars = []
    for i, char in enumerate(text):
        inner = (char == "'" and 0 < i < len(text)-1 and
                 (text[i-1].isalnum() or unicodedata.category(text[i-1]).startswith("M"))
                 and text[i+1].isalnum())
        chars.append(" " if not inner and unicodedata.category(char).startswith("P") else char)
    return "".join(chars).split()


def edits(a, b):
    # Levenshtein word edits. Avoid quadratic memory on long transcriptions.
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]


def percent(n, d):
    return None if not d else 100.0*n/d



class Invalid(ValueError):
    """Messages intentionally use field names and line numbers only."""


def require(ok, why):
    if not ok:
        raise Invalid(why)


def matches(rule, s):
    return isinstance(s, str) and bool(rule.fullmatch(s))


def duration(x):
    return type(x) in (int, float) and x >= 0 and x <= sys.float_info.max


def text(x):
    return isinstance(x, str) and not re.search(r"[\ud800-\udfff]", x)


def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate_key")
    return d


def bad_constant(_):
    raise Invalid("nonfinite")


def parse(line):
    raw = line.decode("utf-8")
    row = json.loads(raw, object_pairs_hook=unique, parse_constant=bad_constant)
    require(isinstance(row, dict), "expected_object")
    require(matches(ID, row.get("request_id")), "bad_request_id")
    return row


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False,
                       sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, role, hashes, issues, *, optional_missing=False):
    # Preserve physical line numbers. A malformed prediction cannot erase a scheduled item.
    groups = defaultdict(list)
    h = hashlib.sha256()
    if optional_missing and not path.exists():
        issues.append(dict(source=role, line=None, issue="file_missing"))
        hashes[role] = None
        return groups
    with path.open("rb") as stream:
        for n, line in enumerate(stream, 1):
            h.update(line)
            try:
                row = parse(line)
            except (ValueError, RecursionError) as exc:
                why = str(exc) if isinstance(exc, Invalid) else "invalid_json"
                if role == "manifest":
                    raise Invalid(f"manifest line {n} {why}") from None
                issues.append(dict(source=role, line=n, issue=why))
                continue
            groups[row["request_id"]].append((n, row))
    hashes[role] = h.hexdigest()
    return groups


def index_rows(path, hashes, issues):
    records = read(path, "manifest", hashes, issues)
    require(records, "empty manifest")
    ordered = []
    for rid, entries in records.items():
        n, row = entries[0]
        require(len(entries) == 1, f"duplicate manifest ID at line {n}")
        require(matches(LANG, row.get("language")) and matches(SHA, row.get("pcm_sha256")),
                f"bad manifest identity at line {n}, use the client PCM index with pcm_sha256")
        require(not ({"reference", "label", "answer"} & row.keys()), f"label in manifest line {n}")
        ordered.append((rid, row["language"], row["pcm_sha256"].lower()))
    return ordered


def bind(row, lang, pcm):
    return (row.get("language") == lang and matches(SHA, row.get("pcm_sha256"))
            and row["pcm_sha256"].lower() == pcm)


def join(path, role, ordered, hashes, issues, *, reference=False, sidecar=False):
    values = read(path, role, hashes, issues, optional_missing=True)
    known = {rid for rid, _, _ in ordered}
    for rid, lines in values.items():
        if rid not in known:
            issues.extend(dict(source=role, line=n, issue="unexpected_id") for n, _ in lines)
    result = []
    for rid, lang, pcm in ordered:
        cells = values.get(rid, [])
        line_numbers = [n for n, _ in cells]
        value = None
        if not cells:
            why = "missing"
        elif len(cells) != 1:
            why = "duplicate"
        else:
            n, val = cells[0]
            if reference:
                ident = {"language": lang, "pcm_sha256": pcm, **val}
                if not bind(ident, lang, pcm):
                    why = "identity_mismatch"
                elif not text(val.get("reference")):
                    why = "bad_reference"
                else:
                    why, value = None, val["reference"]
            elif {"reference", "label", "answer"} & val.keys():
                why = "unexpected_label"
            elif not bind(val, lang, pcm):
                why = "identity_mismatch"
            else:
                why, value = None, val
        if why:
            issues.append(dict(source=role, lines=line_numbers, row=len(result)+1, issue=why))
        result.append((value, why, line_numbers))
    if sidecar and list(values) != [r[0] for r in ordered]:
        issues.append(dict(source=role, line=None, issue="index_order_or_coverage"))
    return result


def declared_mode(entries, role, supplied, issues):
    observed = {v["mode"] for v, _, _ in entries if v and matches(ID, v.get("mode"))}
    if supplied is not None:
        require(matches(ID, supplied), "bad declared mode")
        if role == "native":
            require(supplied not in CANDIDATE, "candidate cannot be declared native")
        else:
            require(supplied not in NATIVE, "native cannot be declared candidate")
        expected = supplied
    elif len(observed) == 1 and observed <= set(NATIVE if role == "native" else CANDIDATE):
        expected = next(iter(observed))
    else:
        expected = None
    if not expected or observed - {expected}:
        issues.append(dict(source=role, line=None, issue="undeclared_or_mixed_mode"))
    return expected


def failure(http, err):
    if http in (408, 504) or err in ("client_timeout", "timeout", "queue_timeout",
                                     "request_timeout", "deadline_exceeded", "read_timeout"):
        return "timeout"
    if err in ("client_not_sent", "client_health_failed"):
        return "not_sent"
    if err.startswith("client_"):
        return "client_error"
    if http == 413:
        return "audio_too_long"
    if http == 429:
        return "queue_full"
    if http == 422 and err == "no_eos":
        return "no_eos"
    return "service_error"


def classify(v, mode):
    status, err = v.get("http_status"), v.get("error")
    ts, ids = v.get("timing_ms"), v.get("tokens")
    require({"http_status", "error", "mode"} <= v.keys(), "missing_field")
    require(status is None or (type(status) is int and (status == 200 or 400 <= status <= 599)),
            "http_status")
    require(type(v.get("ok")) is bool and type(v.get("eos")) is bool, "bad_flags")
    require(text(v.get("text")) and (v.get("first_text") is None or text(v["first_text"])), "bad_text")
    require(isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids), "bad_tokens")
    require(len(ids) <= 256, "token_overflow")
    require(duration(v.get("client_ms")), "client_clock")
    require(isinstance(ts, dict) and all(k in ts and
            (duration(ts[k]) or (ts[k] is None and not v["ok"] and err != "no_eos")) for k in TIMES), "timing_ms")
    require(not v.get("fallback") and not (v["ok"] and v.get("truncated")), "fallback_or_truncation")
    if v["ok"]:
        require(status == 200 and err is None and v["eos"], "invalid_success")
        require(bool(ids) or not v["text"].strip(), "text_without_tokens")
        result = "ok"
    else:
        require(not v["eos"] and text(err) and bool(err), "invalid_failure")
        # Transport/protocol failures can retain the HTTP status received before the error.
        client = err.startswith("client_")
        require(client or status not in (None, 200), "invalid_failure_status")
        require(client or ((status == 422) == (err == "no_eos")), "invalid_no_eos")
        result = failure(status, err)
    if not (not v["ok"] and v["mode"] is None):
        require(mode is not None and v["mode"] == mode, "mode_mismatch")
    return result


def verify_rounds(root, plan, ordered, role, hashes):
    """Rebuild the launcher's checks including an unselected repeated round."""
    count = len(ordered)
    pins, records = plan["config_sha256"], plan["rounds"]
    require(plan["valid"] is True and isinstance(records, list) and records
            and isinstance(pins, list) and len(pins) == len(records), "round_not_valid")
    prior, checks = {}, []
    for i, (pin, rec) in enumerate(zip(pins, records, strict=True), 1):
        folder = root/f"run{i:02d}"
        require(matches(SHA, pin) and rec["valid"] is True and rec["config_sha256"] == pin
                and rec["requests"] == rec["delivered"] == count and rec["client_rc"] == rec["server_rc"] == 0
                and rec["counts"] == {"accepted": count, "200": count}, "round_not_valid")
        raw = (folder/"summary.json").read_bytes()
        require(json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=bad_constant) == rec,
                "round_mismatch")
        rows_hash, index_hash, proj = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
        with (folder/"responses.jsonl").open("rb") as responses, (folder/"responses.jsonl.manifest.jsonl").open("rb") as index:
            for identity, line, bound in zip(ordered, responses, index, strict=True):
                rows_hash.update(line)
                index_hash.update(bound)
                obj, item = parse(line), parse(bound)
                for val in (item, obj):
                    require((val["request_id"], val["language"], val["pcm_sha256"]) == identity
                            and not ({"reference", "label", "answer"} & val.keys()), "round_identity")
                require(classify(obj, rec["mode"]) == "ok", "round_incomplete")
                # Identity is already fixed by the ordered PCM index.
                proj.update(encoded({k:obj[k] for k in ("tokens","text","eos","http_status")}))
        require(rec["responses_sha256"] == rows_hash.hexdigest(), "round_digest")
        hashes[f"{role}_run{i:02d}_index"] = index_hash.hexdigest()
        if pin in prior:
            first, previous = prior[pin]
            require(previous == proj.digest(), "repeat_changed")
            checks.append(dict(first=first, repeat=i, different=0))
        else:
            prior[pin] = i, proj.digest()
    require(checks == plan["repeat_checks"], "repeat_check_missing_or_changed")


def round_context(path, role, mode, ordered, indexed, hashes, issues):
    """A standalone JSONL cannot attest to its launcher. A run142 directory must reconcile."""
    run = re.fullmatch(r"run([0-9]{2,})", path.parent.name)
    if path.name != "responses.jsonl" or not run:
        return "standalone"
    try:
        def load(name, file):
            raw = file.read_bytes()
            hashes[role+"_"+name] = digest(raw)
            return json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=bad_constant)
        idx = int(run[1])-1
        rec = load("summary", path.parent/"summary.json")
        plan = load("rounds", path.parent.parent/"rounds.json")
        require(indexed and 0 <= idx < len(plan["rounds"]) and path.parent.name == f"run{idx+1:02d}",
                "round_not_valid")
        verify_rounds(path.parent.parent, plan, ordered, role, hashes)
        require(rec == plan["rounds"][idx] and rec["mode"] == mode and rec["responses_sha256"] == hashes[role],
                "round_mismatch")
        require(hashes[role+"_index"] == hashes[f"{role}_run{idx+1:02d}_index"], "round_index_changed")
        return "valid"
    except (ValueError, RecursionError, KeyError, IndexError, TypeError, OSError) as exc:
        issues.append(dict(source=role, line=None, issue=str(exc) if isinstance(exc, Invalid) else "bad_round_record"))
        return "unverified"


def arm(path, role, expected, ordered, hashes, issues):
    records = join(path, role, ordered, hashes, issues)
    mode = declared_mode(records, role, expected, issues)
    index = Path(str(path)+".manifest.jsonl")
    bound = join(index, role+"_index", ordered, hashes, issues, sidecar=True) if index.exists() else None
    out = []
    for i, (v, fault, lines) in enumerate(records):
        if bound and bound[i][1]:
            fault = "index_"+bound[i][1]
        if fault is None:
            try:
                status = classify(v, mode)
            except Invalid as exc:
                fault = str(exc)
                issues.append(dict(source=role, row=i+1, lines=lines, issue=fault))
        if fault is not None:
            status = fault if fault in ("missing", "duplicate") else "invalid"
            v = None
        out.append((v, dict(status=status, lines=lines, issue=fault)))
    context = round_context(path, role, mode, ordered, bound is not None, hashes, issues)
    return out, mode, bound is not None, context



def observation(pair, reference, budget):
    v, row = pair
    ok = row["status"] == "ok"
    emitted = v is not None and bool((v.get("first_text") or "").strip())
    first = v["first_text"] if emitted else None
    pred = v["text"] if ok else ""
    words = norm_words(pred)
    row.update(http_status=v["http_status"] if v else None, client_ms=v["client_ms"] if v else None,
               timeout_origin=("client" if v["error"] == "client_timeout" else
                               "server" if v["http_status"] in (408, 504) else "unspecified")
                              if row["status"] == "timeout" else None,
               token_count=len(v["tokens"]) if v else None, eos=v["eos"] if v else None,
               first_observed=emitted, first_prefix_mismatch=(not pred.startswith(first)) if emitted and ok else None,
               empty_final=(not pred.strip()) if ok else None, predicted_words=len(words) if ok else None,
               exceeded_client_budget=(v["client_ms"] > budget) if ok and budget is not None else None)
    # Follow evaluate.py: insert an empty hypothesis for every unsuccessful scheduled row.
    row["edits"] = edits(reference, words) if reference is not None else None
    return row


def observation_pair(index, lang, ref, native, candidate, budget):
    label, fault, ref_lines = ref
    words = norm_words(label) if label is not None else None
    x, y = (observation(p, words, budget) for p in (native, candidate))
    a, b = native[0], candidate[0]
    paired = x["status"] == y["status"] == "ok"
    first_both = paired and x["first_observed"] and y["first_observed"]
    return dict(row=index, language=lang, reference_lines=ref_lines, reference_status=fault or "present",
                reference_words=len(words) if words is not None else None, native=x, candidate=y, paired=paired,
                text_changed=(a["text"] != b["text"]) if paired else None,
                first_changed=(a["first_text"] != b["first_text"]) if first_both else None,
                tokens_changed=(a["tokens"] != b["tokens"]) if paired else None,
                edit_delta=(y["edits"]-x["edits"]) if words is not None else None)


def ratios(rows, key):
    labeled = [r for r in rows if r["reference_words"] is not None]
    n = sum(r["reference_words"] for r in labeled)
    e = sum(r[key]["edits"] for r in labeled)
    return dict(rows=len(labeled), reference_words=n, edits=e if labeled else None,
                wer_pct=percent(e, n))


def summarize_arm(rows, key, budget):
    v = [r[key] for r in rows]
    counts = Counter(x["status"] for x in v)
    ok = counts["ok"]
    first = [x for x in v if x["first_prefix_mismatch"] is not None]
    all_words = ratios(rows, key)
    fully_labeled = all_words["rows"] == len(rows)
    return dict(completed=ok, incomplete=len(v)-ok, statuses=dict(counts),
                timeouts=counts["timeout"], timeout_sources=dict(Counter(x["timeout_origin"] for x in v if x["timeout_origin"])),
                no_eos=counts["no_eos"], audio_too_long=counts["audio_too_long"],
                at_256_tokens=sum(x["token_count"] == 256 for x in v),
                invalid_token_overflow=sum(x["issue"] == "token_overflow" for x in v),
                missing=counts["missing"], not_sent=counts["not_sent"], queue_full=counts["queue_full"],
                http_status_counts=dict(Counter(str(x["http_status"]) if x["http_status"] is not None else "none" for x in v)),
                empty_finals=sum(x["empty_final"] is True for x in v),
                nonempty_reference_no_words=sum(bool(r["reference_words"]) and r[key]["predicted_words"] == 0
                                                for r in rows),
                empty_reference_false_alarms=sum(r["reference_words"] == 0 and r[key]["status"] == "ok" and
                                                 r[key]["edits"] > 0 for r in rows),
                first_observed=sum(x["first_observed"] for x in v), first_checkable=len(first),
                first_prefix_mismatch=sum(x["first_prefix_mismatch"] for x in first) if first else None,
                client_budget_exceeded_on_completed=sum(x["exceeded_client_budget"] is True for x in v)
                    if budget is not None else None,
                labeled_with_failures_empty=all_words,
                all_wer_pct=all_words["wer_pct"] if fully_labeled else None,
                completed_wer_pct=all_words["wer_pct"] if fully_labeled and ok == len(rows) else None)


def summarize(rows, budget):
    paired = [r for r in rows if r["paired"]]
    a, b = (summarize_arm(rows, k, budget) for k in ("native", "candidate"))
    common = [r for r in paired if r["reference_words"] is not None]
    comparable_first = [r for r in paired if r["first_changed"] is not None]
    ref_words = sum(r["reference_words"] or 0 for r in rows)
    delta = [r["edit_delta"] for r in common]
    both = sum(r["reference_words"] for r in common)
    diff = sum(r["edit_delta"] or 0 for r in rows)
    labeled = sum(r["reference_words"] is not None for r in rows)
    return dict(scheduled=len(rows), labeled=labeled, reference_words=ref_words,
        native=a, candidate=b, complete_pairs=len(paired), both_incomplete=sum(
            r["native"]["status"] != "ok" and r["candidate"]["status"] != "ok" for r in rows),
        candidate_only_completed=b["completed"]-len(paired), native_only_completed=a["completed"]-len(paired),
        first_comparable_pairs=len(comparable_first),
        first_changed=sum(r["first_changed"] for r in comparable_first) if comparable_first else None,
        text_changed=sum(r["text_changed"] for r in paired) if paired else None,
        tokens_changed=sum(r["tokens_changed"] for r in paired) if paired else None,
        all_wer_delta_pp=percent(diff, ref_words) if labeled == len(rows) else None,
        completed_wer_delta_pp=percent(diff, ref_words) if labeled == len(rows) == len(paired) else None,
        paired_labeled_diagnostic=dict(rows=len(common), words=both, native=ratios(common, "native"),
            candidate=ratios(common, "candidate"), wer_delta_pp=percent(sum(delta), both),
            more_edits=sum(x > 0 for x in delta), fewer_edits=sum(x < 0 for x in delta),
            same_edits=delta.count(0)))


def report(args):
    hashes, issues = {}, []
    ordered = index_rows(args.manifest, hashes, issues)
    if args.references is None:
        refs = [(None, "not_provided", [])] * len(ordered)
    else:
        refs = join(args.references, "references", ordered, hashes, issues, reference=True)
    arms, modes, indices, context = {}, {}, {}, {}
    for name in ("native", "candidate"):
        arms[name], modes[name], indices[name], context[name] = arm(getattr(args, name), name, getattr(args, name+"_mode"),
                                                   ordered, hashes, issues)
    if modes["native"] and modes["native"] == modes["candidate"]:
        issues.append(dict(source="pair", issue="same_mode"))
    actual, groups = [], defaultdict(list)
    for i, (_, lang, _) in enumerate(ordered):
        r = observation_pair(i+1, lang, refs[i], arms["native"][i], arms["candidate"][i], args.max_client_ms)
        actual.append(r)
        groups[lang].append(r)
    total = summarize(actual, args.max_client_ms)
    languages = {k: summarize(v, args.max_client_ms) for k, v in sorted(groups.items())}
    reasons = []
    if issues:
        reasons.append("input_or_binding_issue")
    if total["complete_pairs"] != len(actual):
        reasons.append("incomplete_pairs")
    if any(total[k]["first_prefix_mismatch"] for k in arms):
        reasons.append("first_final_conflict")
    if args.require_first and total["first_comparable_pairs"] != len(actual):
        reasons.append("first_evidence_incomplete")
    if args.max_client_ms is not None and any(total[k]["client_budget_exceeded_on_completed"] for k in arms):
        reasons.append("client_budget_exceeded")
    if args.require_exact_text and total["text_changed"]:
        reasons.append("text_changed")
    usable = not issues and all(g["completed_wer_delta_pp"] is not None for g in languages.values())
    regressions = []
    if args.max_wer_increase_pp is not None:
        if not usable:
            reasons.append("wer_gate_unavailable")
        else:
            regressions = [k for k, g in languages.items() if g["completed_wer_delta_pp"] > args.max_wer_increase_pp]
            if regressions:
                reasons.append("wer_limit_exceeded")
    summary = dict(schema=VERSION, scoring_source_sha256=SOURCE, script_sha256=digest(Path(__file__).read_bytes()),
        unicode_version=unicodedata.unidata_version, inputs_sha256=hashes,
        modes=modes, sidecars_checked=indices, run142_context=context, distinct_pcm=len({r[2] for r in ordered}),
        policy=dict(max_client_ms=args.max_client_ms, max_wer_increase_pp=args.max_wer_increase_pp,
                    require_exact_text=args.require_exact_text, require_first=args.require_first),
        decision="review_required" if reasons else "within_requested_limits" if args.max_wer_increase_pp is not None
            else "comparison_only",
        reasons=reasons, issue_count=len(issues), languages_over_limit=regressions, by_language=languages,
        overall=total, references_supplied=args.references is not None,
        first_coverage_complete=total["first_comparable_pairs"] == len(actual),
        full_wer_available=usable, production_approval=False)
    return summary, actual, issues



def nonnegative(raw):
    n = float(raw)
    if not duration(n):
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return n


def write_or_verify(output, result, check_only):
    summary, rows, issues = result
    data = {"rows.jsonl": b"".join(map(encoded, rows)),
            "issues.jsonl": b"".join(map(encoded, issues))}
    summary["output_sha256"] = {k: digest(v) for k, v in data.items()}
    data["summary.json"] = (json.dumps(summary, sort_keys=True, indent=2, allow_nan=False,
                                       ensure_ascii=False) + "\n").encode("utf-8")
    if check_only:
        for k, v in data.items():
            require((output/k).read_bytes() == v, "recompute mismatch "+k)
    else:
        output.mkdir(parents=True, exist_ok=False)
        # summary is written last. Never overwrite an existing result.
        for k, v in data.items():
            with (output/k).open("xb") as f:
                f.write(v)
    return digest(data["summary.json"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "native", "candidate", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--references", type=Path)
    p.add_argument("--native-mode")
    p.add_argument("--candidate-mode")
    p.add_argument("--require-first", action="store_true")
    p.add_argument("--require-exact-text", action="store_true")
    p.add_argument("--max-client-ms", type=nonnegative)
    p.add_argument("--max-wer-increase-pp", type=nonnegative)
    p.add_argument("--check", action="store_true", help="Recompute and verify an existing output directory")
    args = p.parse_args(argv)
    try:
        result = report(args)
        sha = write_or_verify(args.out, result, args.check)
    except Invalid as exc:
        print(f"accept145 input error {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, OverflowError) as exc:
        print(f"accept145 input/output error {type(exc).__name__}", file=sys.stderr)
        return 2
    summary = result[0]
    print(json.dumps(dict(decision=summary["decision"], reasons=summary["reasons"],
                          scheduled=summary["overall"]["scheduled"],
                          complete_pairs=summary["overall"]["complete_pairs"],
                          verified=args.check, summary_sha256=sha)))
    return 1 if summary["reasons"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

