#!/usr/bin/env python3
"""Trial a registered Whisper model on local labelled calls. Run from the Direct delivery folder."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import runpy
import shlex
import sys
import tempfile
import wave


HERE = Path(__file__).resolve().parent
table = runpy.run_path(str(HERE / "voice_table.py"))
sweep = runpy.run_path(str(HERE / "sweep_short.py"))
Problem = table["Problem"]
need = table["need"]


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = p.add_subparsers(dest="action", required=True)
    for action, summary in (("quality","Full-window batch and grouped score for calls up to 30 s"),
                            ("capacity","Search short-window settings on labelled 2–4 s clips")):
        sub = commands.add_parser(action, description=summary, help=summary, allow_abbrev=False)
        sub.add_argument("--csv", type=Path, required=True, help="labelled local UTF-8 CSV")
        sub.add_argument("--out", type=Path, required=True, help="new private trial folder")
        sub.add_argument("--launcher", type=Path, default=Path("start.sh"), help="trusted host launcher")
        source = sub.add_mutually_exclusive_group()
        source.add_argument("--model", type=Path, help="register this model with Direct")
        source.add_argument("--registration", type=Path, help="registration.json of a previous trial")
        sub.add_argument("--languages", nargs="+", help="restrict the model prompts during registration")
        sub.add_argument("--plan", action="store_true", help="check inputs locally without installing or starting a model")
        if action == "quality":
            sub.add_argument("--max-wer", type=float, help="optional WER limit in percent for each group")
        else:
            sweep["grid_arguments"](sub, from_csv=True)
    a = p.parse_args(argv)
    if not a.plan and not (a.registration or a.model):
        p.error("provide --model or --registration")
    if a.languages and not a.model:
        p.error("--languages requires --model")
    if a.max_wer is not None and not (math.isfinite(a.max_wer) and a.max_wer >= 0):
        p.error("use a finite nonnegative WER limit")
    if a.action == "capacity":
        if a.calibration_selection or a.short_frames:
            a.calibration_manifest = a.out / "inputs/calibration.jsonl"
        if a.short_profile and a.calibration_manifest:
            p.error("choose an existing profile or a new fit")
        sweep["validate_grid"](p,a)
    return a


def inputs(a, folder):
    data = folder / "inputs"
    quality = a.action == "quality"
    result = table["prepare"](a.csv, data, "files" if quality else "short")
    a.manifest = data / "order.jsonl"
    a.references = data / "labels.jsonl"
    info = dict(action=a.action, recordings=result)
    if not quality:
        if result["fit"]:
            need(not a.short_profile, "remove fit rows when using an existing profile")
            a.calibration_manifest = data / "calibration.jsonl"
            if not a.calibration_selection:
                a.calibration_selection = "representative" if result["fit"] > 4 else "first"
        else:
            need(not a.calibration_manifest, "include at least four fit rows for a new profile")
        info["schedule"] = sweep["schedule"](a)
    return info


def register(a, invoke):
    if a.registration:
        rec = json.loads(a.registration.read_bytes())
    else:
        cmd = ["register", "--model", a.model.resolve()]
        if a.languages:
            cmd.extend(["--languages",*a.languages])
        code, rec = invoke(a, "registration", cmd)
        need(code == 0, "registration failed")
    need(rec.get("ok") is True and isinstance(rec.get("model_id"),str) and rec["model_id"]
         and isinstance(rec.get("registered"),str), "provide a successful Direct registration")
    a.registered, a.expect_id = Path(rec["registered"]), rec["model_id"]
    need(a.registered.is_absolute() and a.registered.name == a.expect_id, "registration directory and ID differ")
    if a.registration:
        sweep["save"](a.out / "registration.json", rec)


def quality(a, count, invoke):
    code, rec = invoke(a, "batch", ["batch", "--registered", a.registered, "--expect-id", a.expect_id,
                                   "--manifest", a.manifest.resolve()])
    need(code == 0 and rec["ok"] is True and rec["model_id"] == a.expect_id and rec["count"] == count,
         "batch incomplete or a different model was used")
    try:
        scores = table["SCORE"]["score"](a.references, Path(rec["output"]))
    except ValueError:
        raise Problem("invalid batch results or mismatched recordings") from None
    need(scores["records"] == count, "label count changed")
    groups = scores["groups"]
    names = ("clips","words","word_errors","chars","character_errors","verified_audio","missing",
             "failed","empty","critical_phrases","critical_missed")
    total = {k:sum(group[k] for group in groups.values()) for k in names}
    total["wer_percent"] = 100*total["word_errors"]/total["words"]
    total["cer_percent"] = 100*total["character_errors"]/total["chars"]
    above = [k for k,s in groups.items() if a.max_wer is not None and s["wer_percent"] > a.max_wer]
    ok = (not above and total["verified_audio"] == count and not total["failed"]
          and not total["empty"] and not total["critical_missed"])
    return dict(overall=total, groups=groups, group_limit_wer=a.max_wer, groups_over_limit=above), ok


def save_launch(a, review):
    """Write a private, inspectable launch command. Never start a service here."""
    group = review["comparison"]["groups"][0]
    winner = review["suggestion"]
    setting = next(row["config"] for row in group["runs"] if row["input"] == winner["inputs"][0])
    reviewer = runpy.run_path(str(HERE / "recommend_short.py"))
    expected = reviewer["up"](setting)
    need(winner["up_template"] == expected, "launch template differs from the selected settings")
    values = {"$REG":str(a.registered), "$ID":a.expect_id}
    if setting["fitted"]:
        need(a.short_profile and a.short_profile_sha256, "missing profile for selected settings")
        values.update({"$PROFILE":str(a.short_profile.resolve()),"$PROFILE_SHA256":a.short_profile_sha256})
    mode = getattr(a, "direct_mode", "direct-wide" if setting.get("connections_per_port",64)>256 else "direct")
    need(reviewer["graph_mode"](setting) == (None if mode in ("direct","direct-wide") else mode),
         "selected graph differs from the plan")
    args = ["bash", str(a.launcher.resolve()), mode] + [values.get(x,x) for x in shlex.split(expected)[3:]]
    with (a.out/"start-selected.sh").open("x", encoding="utf-8") as out:
        out.write("#!/usr/bin/env bash\nset -eu\numask 077\nexec " + shlex.join(args) + "\n")


def execute(a, invoke=sweep["invoke"]):
    if a.plan:
        with tempfile.TemporaryDirectory(prefix="voice-plan-") as temp:
            return inputs(a, Path(temp)), 0
    need(a.launcher.is_file(), "supply --launcher pointing to a verified host launcher")
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = inputs(a, a.out)
    register(a, invoke)
    result.update(model_id=a.expect_id)
    if a.action == "quality":
        result["quality"], ok = quality(a, result["recordings"]["test"], invoke)
    else:
        review = sweep["search"](a, invoke)
        sweep["save"](a.out / "search.json", review)
        result["suggestion"] = review["suggestion"]
        result["trials"] = len(review["tested"])
        ok = bool(review["suggestion"])
        if ok:
            save_launch(a, review)
            result["launch_file"] = "start-selected.sh"
    result["status"] = "completed" if ok else "review"
    sweep["save"](a.out / "report.json", result)
    return result, int(not ok)


def main(argv=None):
    os.umask(0o077)
    a = options(argv)
    try:
        result, code = execute(a)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return code
    except (Problem,sweep["Incomplete"]) as exc:
        print(exc, file=sys.stderr)
    except FileExistsError:
        print("Choose a new output directory.", file=sys.stderr)
    except (OSError, KeyError, IndexError, AttributeError, ValueError, TypeError, EOFError, csv.Error, wave.Error) as exc:
        print(f"Trial incomplete ({type(exc).__name__}). Check the inputs and local logs.",file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
