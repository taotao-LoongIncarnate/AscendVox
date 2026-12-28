"""Use a paired checkpoint or an adapter for one ordinary Direct operation."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys


MODEL = runpy.run_path(str(Path(__file__).with_name("auto_model.py")))


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("transcribe", "serve"))
    MODEL["add_options"](parser)
    if argv and argv[0] == "transcribe":
        parser.add_argument("audio", type=Path)
    parser.add_argument("--plan", action="store_true", help="inspect source files without registering or running")
    args, rest = parser.parse_known_args(argv)
    if any(x.split("=",1)[0] in ("--registered","--model","--expect-id") for x in rest):
        parser.error("provide the model as the first argument")
    if args.action == "transcribe":
        args.audio = args.audio.expanduser().resolve()
        if not args.audio.is_file():
            parser.error("supply an audio file")
    MODEL["finish"](parser, args)
    args.register = not args.plan
    return args, rest


def run(argv, onboard=MODEL["onboard"]):
    args, rest = options(argv)
    report = onboard(args)
    if args.plan:
        print(json.dumps(dict(report, action=args.action), ensure_ascii=False))
        return int(report["status"]=="needs_input")
    action = "up" if args.action == "serve" else "transcribe"
    argv = ["bash", str(args.launcher), "direct", action, "--registered", report["registered"],
            "--expect-id", report["model_id"]]
    if action == "transcribe":
        argv.append(str(args.audio))
    print("Registered model / 权重登记回执", args.out / "report.json", file=sys.stderr)
    os.execvp("bash", [*argv,*rest])


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(run(sys.argv[1:]))
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,MODEL["SWEEP"]["Incomplete"]) as exc:
        sys.exit("Cannot prepare model / 模型准备失败 " + str(exc))
