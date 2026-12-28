#!/usr/bin/env python3
"""Serve one registered Large-v3 on one 910B3 using the verified Direct short144 path.

Run via bash ascendvox.sh direct python -- ./serve_short144.py ...
Keep the foreground command attached. Interrupt it to drain its own service.
Use --try-wav FILE --language CODE for a bounded test that exits after both ports reply.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
import wave

HELPER = "3a22d168c81b01792e34c411cf9b3b395baa12c441355832211315c95f72aa91"


def helper():
    """Load the same staging, compilation and drain checks used by the measured client."""
    path = Path(__file__).resolve().with_name("native_short144_b3.py")
    source = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(source).hexdigest() != HELPER:
        raise ValueError("Use the matching native_short144_b3.py")
    spec = importlib.util.spec_from_file_location("_ascendvox_b3", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--registered", required=True, type=Path, help="directory from Direct register")
    p.add_argument("--expect-id", required=True, help="full registered model ID")
    cal = p.add_mutually_exclusive_group(required=True)
    cal.add_argument("--calibration-manifest", type=Path, help="label-free startup order, at least 44 distinct WAVs")
    cal.add_argument("--calibration", type=Path, help="existing prepared audio directory for this registration")
    p.add_argument("--variant", choices=("pipe20-vec40", "pipe20-vec40-wide16"), default="pipe20-vec40")
    p.add_argument("--ports", nargs=2, type=int, metavar=("A", "B"),
                   help="two distinct loopback ports, otherwise two free ports are allocated")
    p.add_argument("--run", required=True, type=Path, help="new private output directory")
    p.add_argument("--reuse-build", type=Path, help="reuse verified CANN binaries from this local completed tuning trial")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only prepare and validate the model, audio and route")
    mode.add_argument("--try-wav", type=Path, help="use a 2–4 s mono 16 kHz PCM16 file on both ports and exit")
    p.add_argument("--language", help="registered prompt for --try-wav")
    a = p.parse_args(argv)
    if not re.fullmatch(r"lv3-[a-f0-9]{64}", a.expect_id):
        p.error("provide a complete registered Large-v3 ID")
    if a.ports and (len(set(a.ports)) != 2 or not all(1 <= k <= 65535 for k in a.ports)):
        p.error("provide two distinct TCP ports")
    if (a.try_wav is None) != (a.language is None) or (
            a.language is not None and not re.fullmatch("[a-z]{2,3}", a.language)):
        p.error("use --try-wav and --language together")
    return a


def inputs(a, root, lib):
    for key in ("registered", "calibration", "calibration_manifest", "try_wav"):
        path = getattr(a, key)
        if path is not None:
            path = path.expanduser().absolute()
            lib.check(path.resolve(strict=True) == path, "linked_or_noncanonical_" + key)
            setattr(a, key, path)
    lib.check(a.registered.is_dir() and a.registered.name == a.expect_id, "registration_id_mismatch")
    if a.calibration is not None:
        lib.check(a.calibration.is_dir(), "calibration_directory_required")
    else:
        lib.check(a.calibration_manifest.is_file(), "missing_calibration_order")
    out = a.run.expanduser().absolute()
    lib.check(out == out.resolve() and not out.is_symlink() and ":" not in str(out)
              and not any(out.is_relative_to(p) for p in (root, a.registered, a.calibration) if p),
              "unsafe_output")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    return out


@contextmanager
def reserve(ports):
    with ExitStack() as stack:
        seats = []
        for number in ports or [0, 0]:
            s = stack.enter_context(socket.socket())
            s.bind(("127.0.0.1", number))
            seats.append(s.getsockname()[1])
        yield seats


def audio(path, lib):
    with wave.open(str(path), "rb") as source:
        n = source.getnframes()
        lib.check((source.getnchannels(), source.getsampwidth(), source.getframerate(),
                   source.getcomptype()) == (1, 2, 16000, "NONE") and 32000 <= n <= 64000,
                  "need_2_to_4_second_pcm16le_16khz_mono")
        data = source.readframes(n + 1)
    lib.check(len(data) == 2 * n, "incomplete_wav")
    return data


def trial(lib, pcm, ports, language, model_id, session):
    # feed() takes only the new samples. The SDK verifies the model, turn and waveform.
    counts = []
    for port in ports:
        with session(port, language, expected_id=model_id) as api:
            preview = api.feed(pcm[:32000])
            final = api.feed(pcm[32000:], final=True)
            lib.check(not preview.final and preview.samples == 16000 and final.final
                      and final.samples == len(pcm) // 2 and api.model_id == model_id, "bad_trial_reply")
            counts.append({"preview_tokens": len(preview.tokens), "final_tokens": len(final.tokens)})
    return counts


def verify_plan(lib, files, model_id, calibration, target):
    lib.check(files["check"] == "files_only" and files["device_verified"] is files["calibrated"] is False
              and files["model_id"] == model_id and files["profile"] == "short144"
              and files["sources"] == target["sources"] and files["route"] == lib.ROUTE
              and files["calibration"] == calibration and (files["parity"], files["warm"], files["fc1"]) == (8, 16, 20),
              "wrong_short144_profile")
    return dict(files, calibration_inputs=calibration)


def reuse_build(lib, previous, app, variant, base, model):
    """Bring forward only the fully measured build. Never share graph, KV or model state."""
    previous = previous.resolve(strict=True)
    evidence = lib.read(previous/"result.json")
    compiled = lib.build_record(previous/"app", variant, base)
    files = previous/"app/live812"
    lib.check(evidence["stage"] == "completed" and evidence["kernel_verified"] and evidence["drained"]
              and evidence["model_id"] == model and evidence["variant"] == variant
              and evidence["direct_sha256"] == base.direct and evidence["build_sha256"] == lib.sha(files/"built812.json")
              and compiled["outputs"] == lib.read(previous/"service/metadata.json")["runtime"]["libraries"],
              "different_tuning_build")
    for name in [*compiled["outputs"],"built812.json"]:
        dst = app/"live812"/name
        dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with lib.material(files,name).open("rb") as source, dst.open("xb") as target:
            shutil.copyfileobj(source,target)
    lib.check(lib.build_record(app,variant,base) == compiled, "wrong_build_copy")


def run(a, root, py, base, out, state, lib, *, session=None):
    start = time.monotonic()
    app = out / "app"
    live = out / "service"
    cal = a.calibration or out / "calibration"
    cli = [py, "-Bu", app / "asr.py"]
    ident = ["--registered", a.registered, "--expect-id", a.expect_id]
    env = lib.environment(py, app)
    target = lib.recipe(base, a.variant)
    state.update(release=base.name, model_id=a.expect_id, variant=a.variant, route=lib.ROUTE,
                 app_sha256=target["app"], script_sha256=lib.sha(Path(__file__)), helper_sha256=HELPER,
                 production=False, quality_approved=False, ready=False, drained=False)

    def mark(stage):
        state.update(stage=stage, elapsed_s=round(time.monotonic() - start, 3))
        lib.save(out / "status.json", state)
        print(stage, file=sys.stderr, flush=True)

    def invoke(stage, argv, limit=1200):
        mark(stage)
        lib.command(argv, env, out / (stage + ".log"), limit=limit)

    pcm = audio(a.try_wav, lib) if a.try_wav else None
    mark("staging")
    lib.stage_app(root / "app", app, base)
    changes = lib.configure_variant(app, a.variant, base)
    lib.save(out / "variant.json", changes)
    if not a.calibration:
        invoke("calibration", [*cli, "prepare-calibration", *ident, "--manifest", a.calibration_manifest,
                               "--run", cal])
    data = lib.read(cal / "calibration_data.json")
    lib.check(data["prepared_for"] == a.expect_id and data["roles"] == {"warm": 16, "parity": 8, "fc1": 20},
              "wrong_calibration")
    with reserve(a.ports) as pair:
        server = [*cli, "online", "--profile", "short144", *ident, "--calibration", cal,
                  "--ports", *map(str, pair)]
        invoke("files_only", [*server, "--check", "--run", out / "files"])
        files = lib.output(out / "files_only.log")
        plan = verify_plan(lib, files, a.expect_id, data["sha256"], target)
        lib.check(not a.language or a.language in files["languages"], "language_not_registered")
        state.update(ports=pair, languages=files["languages"], calibration_sha256=data["sha256"],
                     graph_key=files["graph_key"], weights_sha256=files["weights_sha256"])
        if a.check:
            mark("preflight_only")
            return
        lib.check(all(shutil.which(tool, path=env["PATH"]) for tool in ("bash", "bisheng", "nm")),
                  "CANN_compiler_or_nm_missing")
        before = time.monotonic()
        state["build_reused"] = bool(getattr(a,"reuse_build",None))
        if state["build_reused"]:
            reuse_build(lib,a.reuse_build,app,a.variant,base,a.expect_id)
        invoke("prepare", [py, "-Bu", app / "launcher.py", "prepare", "short144"], 1800)
        compiled = lib.build_record(app, a.variant, base)
        state.update(prepare_seconds=round(time.monotonic() - before, 3))
        mark("waiting_for_idle")
        lib.idle()

    lib.running()
    mark("startup")
    before = time.monotonic()
    owner = None
    with (out / "service.log").open("xb") as log:
        def spawn_owner():
            return sp.Popen([*server, "--run", live], env=env, cwd=out, stdin=sp.DEVNULL,
                            stdout=log, stderr=sp.STDOUT, start_new_session=True)

        child = spawn_owner()
        try:
            while not (live / "ready.json").is_file():
                lib.running()
                code = child.poll()
                # exclusive() checks the card again before it creates the run directory.
                # A refusal here has admitted no traffic. Keep the prepared model and build.
                if (code == 1 and not state.get("idle_retry") and not live.exists()
                        and (out/"service.log").read_bytes().rstrip().endswith(
                            b"RuntimeError: an idle, healthy 910B3 is required")):
                    state["idle_retry"] = True
                    mark("waiting_for_idle")
                    lib.idle()
                    lib.running()
                    mark("startup")
                    child = spawn_owner()
                    continue
                lib.check(code is None and time.monotonic() - before < 1800, "no_service_ready")
                time.sleep(.25)
            owner = lib.ready(live, child, plan, pair, target["app"], a.variant, compiled)
            state.update(ready=True, run_id=owner[0], owner_ready_seconds=round(time.monotonic() - before, 3))
            mark("ready")
            print(json.dumps(state, sort_keys=True), flush=True)
            if session is not None:
                session(owner,pair)
            elif pcm is not None:
                from sdk.ascend import ShortSession
                state["trial"] = trial(lib, pcm, pair, a.language, a.expect_id, ShortSession)
            else:
                while not lib.stop_requested:
                    lib.check(child.poll() is None, "owner_exited")
                    time.sleep(.25)
        finally:
            state["ready"] = False
            state["service_exit"] = lib.finish(child)
            if owner is not None and state["service_exit"] == 0:
                end = lib.drained(live, owner)
                state["drained"] = True
                small, wide = lib.verify_kernel(end, a.variant, compiled)
                state.update(graph_replays=small + wide, requests=end["stats"].get("admitted", 0),
                             http_200=end["stats"].get("http_200", 0))
    lib.check(state["drained"], "unclean_shutdown")
    if pcm is not None:
        lib.check(state["requests"] == state["http_200"] == 4, "unexpected_trial_count")
    mark("completed")


def main(argv=None):
    a = parse(argv)
    os.umask(0o077)
    lib = helper()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lib.interrupted)
    state = {}
    out = None
    try:
        root, py, base = lib.direct()
        out = inputs(a, root, lib)
        run(a, root, py, base, out, state, lib)
    except Exception as problem:
        state.update(ready=False, stage="failed",
                     failure=str(problem) if isinstance(problem, lib.Invalid) else type(problem).__name__)
        if out is not None:
            lib.save(out / "status.json", state)
        print(json.dumps(state, sort_keys=True), flush=True)
        return 1
    print(json.dumps(state, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
