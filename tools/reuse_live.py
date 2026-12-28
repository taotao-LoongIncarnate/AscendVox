"""Restart a selected Direct service without replaying tuning traffic.

With --try-wav, send one recording to every local listener and drain the
new service. This is a functional check, never a capacity or quality claim.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import wave

HERE = Path(__file__).resolve().parent
LAUNCHER = HERE.parent.parent / "start.sh"


def read(path):
    return json.loads(path.read_bytes())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def try_audio(path, codec, destination):
    """Accept the same phone payloads as calibration. A trial always sends 16 kHz WAV."""
    table = runpy.run_path(str(HERE / "voice_table.py"))
    pcm, _, _ = table["audio"](path, codec or "wav", table["decoder"]())
    require(64000 <= len(pcm) <= 128000, "use 2–4 seconds of mono speech")
    with wave.open(str(destination), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(pcm)
    return destination


def selected(root, audio=None, language=None, *, preview=False):
    report = read(root / "report.json")
    require(report["schema"] == "ascendvox-optimize-v1" and report["status"] == "selected"
            and report["backend"] == "direct" and report["route"] in ("general", "native")
            and report["folder"] == str(root), "use a selected Direct live tuning directory")
    native = report["route"] == "native"
    work = root / ("native" if native else "short")
    details = read(work / "report.json")
    choice = details["selection"]
    model = report["model_id"]
    registered = Path(report["registered"])
    require(details["status"] == "selected" and details["model_id"] == model == registered.name
            and all(choice[k] == report["selection"][k] for k in ("lanes", "seeds", "variant")),
            "different service or model")
    prompts = read(registered / "model.json")["spec"]["prompts"]
    if audio:
        require(language in prompts,
                "choose a registered language for the test recording")
        with wave.open(str(audio), "rb") as source:
            require(source.getparams()[:3] == (1, 2, 16000) and 32000 <= source.getnframes() <= 64000,
                    "use a 2–4 second, mono 16 kHz PCM16 WAV")
    cmd = ["bash", str(LAUNCHER), "direct"]
    if native:
        winner = next(t for t in reversed(details["trials"]) if t["passed"]
                      and t["lanes"] == choice["lanes"] and t["variant"] == choice["variant"])
        fit = work / winner["directory"] / "calibration"
        require(fit.is_dir(), "keep the native calibration directory")
        run = (work/"serve.preview" if preview else Path(tempfile.mkdtemp(dir=work, prefix="serve."))) / "run"
        cmd += ["python", "--", str(HERE.parent / "native/serve_short144.py"),
                "--registered", str(registered), "--expect-id", model, "--variant", choice["variant"],
                "--calibration", str(fit), "--run", str(run)]
        if (fit.parent / "app/live812/built812.json").is_file():
            cmd += ["--reuse-build", str(fit.parent)]
        if audio:
            cmd += ["--try-wav", str(audio), "--language", language]
    else:
        setting = choice["config"]
        require(setting == report["selection"]["config"] and choice["variant"] in ("graded", "fitted"),
                "different short-window settings")
        reviewer = runpy.run_path(str(HERE / "recommend_short.py"))
        cmd[2] = reviewer["graph_mode"](setting) or ("direct-wide" if setting.get("connections_per_port",64)>256 else "direct")
        modes = (cmd[2], report.get("direct_mode"), details.get("direct_mode"))
        if {"direct-turbo-pcm","direct-pcm16","direct-pinned","direct-queue","direct-distil-pcm",
            *(item[2] for item in reviewer["FAMILY_GRAPHS"].values())}.intersection(modes):
            require(cmd[2] == report.get("direct_mode") == details.get("direct_mode")
                    and (cmd[2] != "direct-turbo-pcm" or choice["variant"] == "fitted")
                    and (setting.get("tiny_graph") not in reviewer["FAMILY_GRAPHS"]
                         or setting["fitted"] == (choice["variant"] == "fitted")),
                    "different PCM service selection")
        up = reviewer["up"]
        values = {"$REG": str(registered), "$ID": model}
        if setting["fitted"]:
            fit = read(work / "fitted/fit.json")
            require(fit["model_id"] == model, "different fitted model")
            values.update({"$PROFILE": fit["short_profile"], "$PROFILE_SHA256": fit["short_profile_sha256"]})
        cmd.extend(values.get(arg, arg) for arg in shlex.split(up(setting))[3:])
    return report, cmd


def call(command, *, attached=False):
    if command[3] == "up":
        # A just-drained replay can leave busy counters briefly visible.
        # Reuse the same one-shot preflight retry as the sweep. Never replay a request.
        launch = runpy.run_path(str(HERE/"sweep_short.py"))["run_direct"]
        with tempfile.TemporaryDirectory() as tmp:
            out, log = Path(tmp)/"up.json", Path(tmp)/"up.log"
            reply = launch(command, out, log, start_new_session=attached)
            sys.stderr.write(log.read_text(errors="replace"))
            reply.check_returncode()
            return read(out)
    reply = subprocess.run(command, check=True, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                           start_new_session=attached)
    return json.loads(reply.stdout)


def preview(root):
    """Summarize the exact saved selection without creating a run or owning the card."""
    report, command = selected(root, preview=True)
    native = report["route"] == "native"
    choice = report["selection"]
    result = dict(status="planned", route=report["route"], model_id=report["model_id"],
                  variant=choice["variant"], lanes=choice["lanes"], seeds=choice["seeds"],
                  lifecycle=report.get("lifecycle"), listeners=2 if native else 2*choice["config"]["workers"],
                  device_test_requested=False)
    if native:
        result["reuse_build"] = "--reuse-build" in command
    else:
        result["config"] = choice["config"]
        result["direct_mode"] = command[2]
    return result


@contextmanager
def running(report, cmd, invoke):
    """Keep ownership from startup to verified drain, including listener tests."""
    base = cmd[:3]
    model = report["model_id"]
    info = invoke(cmd)
    require(info["state"] == "ready" and info["model_id"] == model, "service not ready")
    try:
        status = invoke(base + ["status"])
        ports = status["ports"]
        require(status["run"] == info["run"] and status["model_id"] == model
                and len(ports) == 2 * report["selection"]["config"]["workers"], "wrong service topology")
        yield status
    finally:
        # Avoid stopping another service if the operator switched owners during the trial.
        current = invoke(base + ["status"])
        require(current.get("run") == info["run"] and current.get("model_id") == model,
                "service changed during trial")
        drained = invoke(base + ["stop"])
        require(drained["state"] == "stopped" and drained["run"] == info["run"], "drain incomplete")


def trial(report, cmd, audio, language, invoke=call):
    """The Direct request command checks response ID, PCM digest, language, model and EOS."""
    model = report["model_id"]
    with running(report, cmd, invoke) as status:
        ports = status["ports"]
        for side in range(len(ports)):
            reply = invoke(cmd[:3] + ["request", str(audio), "--language", language, "--expect-id", model,
                                      "--listener", str(side)])
            require(reply["listener"] == side and reply["text"].strip(), "empty or misplaced response")
    return dict(model_id=model, route=report["route"], listeners=len(ports), requests=len(ports),
                drained=True, state="completed", run=status["run"], quality_assessed=False)


def attached_call(command):
    # Ctrl+C is handled by the parent. Let the in-flight startup or drain finish.
    return call(command, attached=True)


def foreground(report, cmd, invoke=attached_call):
    stopping = threading.Event()
    saved = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            saved[sig] = signal.signal(sig, lambda *_: stopping.set())
        with running(report, cmd, invoke) as status:
            print(json.dumps(dict(status, ready=True, stage="ready", drained=False,
                                  direct_mode=cmd[2])), flush=True)
            while not stopping.wait(30):
                owner = invoke(cmd[:3] + ["status"])
                require(owner.get("run") == status["run"] and owner.get("state") == "ready",
                        "foreground service is no longer ready")
        print(json.dumps(dict(state="stopped", stage="completed", ready=False, drained=True,
                              run=status["run"], model_id=report["model_id"])), flush=True)
    finally:
        for sig, old in saved.items():
            signal.signal(sig, old)


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("tuning_dir", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="show stored live settings without starting a service")
    mode.add_argument("--try-wav", type=Path)
    mode.add_argument("--foreground", action="store_true", help="keep the owner attached and drain on Ctrl+C")
    p.add_argument("--try-codec", choices=("pcma","pcmu","s16le","pcm16k"),
                   help="for headerless --try-wav audio, use the same codec as the input CSV")
    p.add_argument("--language", help="registered prompt for --try-wav")
    a = p.parse_args(argv)
    if bool(a.try_wav) != bool(a.language) or (a.try_codec and not a.try_wav):
        p.error("use --try-wav and --language together")
    try:
        root = a.tuning_dir.resolve(strict=True)
        if a.plan:
            print(json.dumps(preview(root), ensure_ascii=False))
            return 0
        if not a.try_wav:
            report, command = selected(root)
            if report["route"] == "native":
                os.execvp("bash", command)
            elif a.foreground:
                foreground(report, command)
            else:
                print(json.dumps(call(command),ensure_ascii=False))
            return 0
        with tempfile.TemporaryDirectory() as temporary:
            audio = try_audio(a.try_wav.resolve(strict=True), a.try_codec, Path(temporary)/"trial.wav")
            report, command = selected(root, audio, a.language)
            if report["route"] == "native":
                return subprocess.run(command).returncode
            print(json.dumps(trial(report, command, audio, a.language)))
            return 0
    except (OSError, KeyError, ValueError, TypeError, StopIteration, EOFError, wave.Error, subprocess.CalledProcessError) as exc:
        print("Service reuse failed / 服务复用失败", str(exc) if type(exc) is ValueError else type(exc).__name__,
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
