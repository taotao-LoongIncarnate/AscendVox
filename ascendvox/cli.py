"""Task entry points and transparent delegation to the installed native tools."""
import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import sys

from . import __version__, inspect_model, preview_text, registry
from .registry import TASKS, Unavailable, verify_installation


def _family(argv, parser, supported, default):
    """Select a parser before interpreting family-specific flags. Keep -- and help intact."""
    selector = argparse.ArgumentParser(prog=parser.prog, allow_abbrev=False, add_help=False)
    selector.add_argument("--family", choices=supported, action="append")
    options, _ = selector.parse_known_args(argv)
    if options.family and len(options.family) != 1:
        selector.error("give --family exactly once")
    if options.family:
        return options.family[0]
    if default in supported:
        return default
    if len(supported) == 1:
        return supported[0]
    if "-h" in argv or "--help" in argv:
        parser.print_help()
        parser.exit()
    selector.error("choose --family for this task")


def _parser(available, catalog, argv):
    parser = argparse.ArgumentParser(prog="ascendvox", description="Local speech inference on Huawei Ascend or CPU.",
                                     allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("models", help="list installed adapters and missing packages")
    doctor = commands.add_parser("doctor", help="check dependencies without loading a model", allow_abbrev=False)
    doctor.add_argument("family", nargs="?")
    doctor.add_argument("--files", action="store_true", help="also verify installed wheel contents")
    doctor.add_argument("--probe", action="store_true",
                        help="also load dependencies and test CPU libraries in an isolated child")
    doctor.add_argument("--npu", action="store_true",
                        help="explicitly test FP16 matmul on one visible Ascend device")
    check = commands.add_parser("inspect", help="inspect a local checkpoint without loading an engine")
    check.add_argument("family")
    check.add_argument("source", type=Path)
    check.add_argument("--analyze", action="store_true", help="also check component tensors where supported")
    check.add_argument("--metadata-root", type=Path, help="Whisper metadata for a standalone weight file")
    check.add_argument("--expected-id", help="require a matching ID for a verified model")
    providers = [available.get(name) for name in catalog]
    for action, description in (("serve", "start a model's native HTTP worker"),
                                ("batch", "run the model's offline order processor")):
        supported = [p.name for p in providers if action in p.workflows]
        if supported:
            worker = commands.add_parser(action, help=description, description=description, allow_abbrev=False,
                                         epilog=f"Use ascendvox {action} FAMILY --help for native options.")
            worker.add_argument("family", choices=supported)
    if any(p.prepare is not None for p in providers):
        prepare = commands.add_parser("prepare", help="identify local weights or prepare them with --output",
                                      allow_abbrev=False)
        loaders = prepare.add_subparsers(dest="family", required=True)
        for provider in providers:
            if provider.prepare is None:
                continue
            loader = loaders.add_parser(provider.name, allow_abbrev=False,
                                        description="Read-only unless --output is supplied.")
            loader.add_argument("source", type=Path, help="one local checkpoint, export or model directory")
            if provider.prepare_arguments is not None:
                provider.prepare_arguments(loader)
            else:
                loader.add_argument("--output", type=Path)

    for task in TASKS:
        supported = [p.name for p in providers if task in p.commands]
        if not supported:
            continue
        default = "cosyvoice2" if task == "synthesize" else "whisper"
        cmd = commands.add_parser(task, help=f"{task} one input", allow_abbrev=False)
        cmd.add_argument("--family", choices=supported, help="select a model and its options")
        if argv and argv[0] == task:
            family = _family(argv[1:], cmd, supported, default)
            cmd.set_defaults(family=family)
            available.get(family).commands[task].arguments(cmd, task)

    previews = [p.name for p in providers if p.preview_text is not None]
    if previews:
        cmd = commands.add_parser("preview", help="preview text reading without loading weights", allow_abbrev=False)
        cmd.add_argument("--family", choices=previews, default="cosyvoice2" if "cosyvoice2" in previews else None,
                         required="cosyvoice2" not in previews)
        cmd.add_argument("--text", required=True)
        cmd.add_argument("--text-language", default="auto")

    for family in catalog:
        commands.add_parser(family, add_help=False, help=f"pass through to the full {family} CLI")
    return parser


def main(argv=None):
    """In-process API. Never change the caller's file descriptors."""
    return _dispatch(sys.argv[1:] if argv is None else argv, console=False)


def console():
    """Entry point for both the executable and python -m ascendvox."""
    return _dispatch(sys.argv[1:], console=True)


def _dispatch(argv, *, console):
    argv = list(argv)
    output = None

    def emit(value):
        print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), file=output, flush=True)

    try:
        installation = verify_installation() if argv[:1] == ["doctor"] and "--files" in argv else None
        available = registry()
        catalog = {m["family"]: m for m in available.describe()}
        if argv and argv[0] in catalog:
            command = available.get(argv[0]).command
            if command is None:
                raise Unavailable("no CLI for " + argv[0])
            return command(argv[1:])
        if len(argv) >= 2 and argv[0] in ("serve", "batch") and not argv[1].startswith("-"):
            return available.dispatch(argv[1], argv[0], argv[2:])
        parser = _parser(available, catalog, argv)
        args = parser.parse_args(argv)
        if console:
            # Reserve a non-inheritable channel for the single JSON document.
            # Engines, their subprocesses and C stdio (even buffered writes at
            # exit) retain fd 1 on stderr until the console process terminates.
            # Native pass-through, workers and argparse help return above.
            output = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
            os.dup2(2, 1)
        if args.action == "models":
            emit(list(catalog.values()))
        elif args.action == "doctor":
            items = [available.get(args.family).describe()] if args.family else list(catalog.values())
            ready = bool(items) and not any(m["missing_packages"] for m in items)
            if args.probe:
                from ._diagnostics import probe
                for item in items:
                    item["cpu_probe"] = probe(available.get(item["family"]))
            report = dict(version=__version__, python=platform.python_version(), machine=platform.machine(),
                          models=items, dependencies_present=ready, torch_npu_present=find_spec("torch_npu") is not None,
                          device_verified=False)
            if args.files:
                report["installation"] = installation
            if args.npu:
                from ._diagnostics import probe_npu
                evidence = report["npu_probe"] = probe_npu()
                count = evidence.get("device_count")
                report["device_verified"] = (evidence.get("status") == "pass" and type(count) is int and count == 1
                                             and evidence.get("fp16_matmul") is True)
            emit(report)
            return int(not ready or (args.probe and any(m["cpu_probe"]["status"] != "ok" for m in items))
                       or (args.npu and not report["device_verified"]))
        elif args.action == "inspect":
            options = {}
            if args.expected_id is not None:
                options["expected_id"] = args.expected_id
            if args.analyze:
                if args.family not in ("cosyvoice2", "parakeet", "nemotron", "canary"):
                    parser.error("--analyze is unavailable for this family")
                options["analyze"] = True
            if args.metadata_root:
                if args.family != "whisper":
                    parser.error("--metadata-root expects Whisper weights")
                options["metadata_root"] = args.metadata_root
            emit(inspect_model(args.family, args.source, **options))
        elif args.action == "prepare":
            options = {key: value for key, value in vars(args).items() if key not in {"action", "family", "source"}}
            emit(available.prepare(args.family, args.source, **options))
        elif args.action in TASKS:
            emit(available.get(args.family).commands[args.action].run(args, available))
        elif args.action == "preview":
            reading = preview_text(args.text, family=args.family, text_language=args.text_language, catalog=available)
            emit(dict(family=args.family, text_language=args.text_language, reading=reading))
        return 0
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"ascendvox: {exc}", file=sys.stderr)
        return 2
    finally:
        if output is not None:
            output.close()
