"""Offline DockerKit backend for auto_whisper and pinned reuse of the selected batch recipe.

Everything the host needs lives in Optimize/tools and the original RC3 DockerKit.
The SDK command runs inside the verified ARM64 image with the deployment script's
usual physical-card mapping. No labels or arbitrary host trees enter inference.
"""
import argparse
from contextlib import contextmanager, redirect_stdout
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace as NS
import wave

HERE = Path(__file__).resolve().parent
BATCH = runpy.run_path(str(HERE / "auto_batch.py"))
AUDIO = runpy.run_path(str(HERE / "auto_inputs.py"))
need, sha = BATCH["require"], BATCH["sha"]
INVENTORY = "759f970056dcfc3357dd8f9ccbb3651172f8d148cccc2525b5e497faac242fe9"
ENTRY = "e7ae94bfb14c1027244a34a50c2ddc4c2b8349fcd23e4c5999f7f3b64667b141"
ROUTES = ("ordinary", "full-graph", "full-dft")
COLD = ("Docker deploy.sh invocation through exit, including image startup, eager model loading, "
        "all inference and container export. Excludes setup, health checks, input staging and host scoring.")
WARM = ("Orders 2–4 audio divided by total processing time in one container process, "
        "excluding startup, load, first order, inter-order idle and shutdown.")


def control(root):
    """Load the exact packaged docker.sh helpers, never a script from an unpinned kit."""
    entry = root / "docker.sh"
    need(root.is_absolute() and root.resolve(strict=True) == root and root != Path("/"),
         "Use the absolute path of the unpacked DockerKit")
    for path, expected in [(root / "SHA256SUMS", INVENTORY), (entry, ENTRY)]:
        need(not path.is_symlink() and path.is_file() and path.stat().st_size <= 1 << 20,
             "An original DockerKit control file is missing")
        raw = path.read_bytes()
        need(hashlib.sha256(raw).hexdigest() == expected, "Use the unmodified RC3 DockerKit")
    code = raw.decode().split("<<'ASCENDVOX_DOCKER'\n", 1)[1].rsplit("\nASCENDVOX_DOCKER", 1)[0]
    helpers = dict(__name__="rc3_docker", __file__=str(entry))
    exec(compile(code, str(entry), "exec"), helpers)
    return NS(**helpers)


@contextmanager
def kit(root, *, deep):
    api = control(root)
    pin = os.environ.get("ASCENDVOX_RELEASE_SHA256")
    need(pin in (None, INVENTORY), "A conflicting DockerKit inventory pin is set")
    try:
        os.environ["ASCENDVOX_RELEASE_SHA256"] = INVENTORY
        with redirect_stdout(sys.stderr):
            release = api.Release(root / "docker.sh", deep)
        need(release.pin == INVENTORY, "DockerKit inventory changed")
        yield api, release
    except (api.Failure, subprocess.TimeoutExpired, tarfile.TarError) as exc:
        raise RuntimeError(str(exc)) from exc
    finally:
        if pin is None:
            os.environ.pop("ASCENDVOX_RELEASE_SHA256", None)


def physical(value):
    card = str(value)
    need(re.fullmatch("[0-7]", card) and os.environ.get("ASR_CARD", card) == card,
         "Select one physical --card 0 through 7 and remove any conflicting ASR_CARD")
    return card


class Session:
    def __init__(self, api, release, folder, card, env, *, new):
        self.api, self.release, self.root, self.card = api, release, folder, card
        self.state = folder / "state"
        for path in (folder, folder / "models", folder / "data", self.state):
            if new:
                path.mkdir(mode=0o700)
            api.private(path)
        self.env = dict(env, ASR_CARD=card, ASR_BUILD_SLOT=folder.name,
                        ASR_MODELS=str(folder / "models"), ASR_DATA=str(folder / "data"),
                        ASR_STATE=str(self.state))

    def deploy(self, *cmd, env=None, log):
        self.release.scripts()
        return self.api.call(["bash", self.release.dist / "deploy.sh", *cmd],
                             env or self.env, timeout=None, log=log)

    def prepare(self, args, source):
        """Preserve docker.sh's release, idle-card, diagnostic and registration checks."""
        api, release, folder = self.api, self.release, self.root
        release.scripts()
        check = api.call(["bash", release.dist / "verify_container.sh"],
                         dict(self.env, ASR_RELEASE_SHA256=release.manifest_sha256),
                         timeout=None, log=folder / "verify.log")
        need({"RELEASE_DIGEST_CHECKED", "CONTAINER_CPU_PASS"} <= set(check.splitlines()),
             "DockerKit CPU diagnostics failed")
        api.choose(self.env, self.card)
        probe = self.deploy("doctor", "--npu", log=folder / "doctor.log")
        info = api.response(probe, "npu")
        need(info["ok"] is True and info["integrity"] == release.inventory
             and info["npu"]["card"] == "910B3" and info["npu"]["device"] == "npu",
             "DockerKit NPU diagnostics failed")
        models, metadata, params = source
        imported = dict(self.env, ASR_MODELS=str(models), ASR_DATA=str(metadata or self.env["ASR_DATA"]))
        scan = api.response(self.deploy("probe", *params, env=imported, log=folder / "probe.log"),
                            "source_format")
        need(scan["check"] == "structure_only" and scan["weights_verified"] is False and
             (args.languages is None or scan["languages"] == sorted(args.languages)),
             "Unexpected source format or languages")
        registered = self.deploy("register", *params, "--registry", "/state/models",
                                 *api.registration_flags(args), env=imported, log=folder / "register.log")
        record = api.response(registered, "model_id")
        key = record["model_id"]
        need(re.fullmatch(api.MODEL, key) and record["root"] == "/state/models/" + key
             and record["source_format"] == scan["source_format"] and re.fullmatch(api.HEX, record["weights_sha256"])
             and (args.languages is None or record["languages"] == sorted(args.languages))
             and (args.expect_id is None or key == args.expect_id)
             and (args.expect_sha256 is None or record["verified_source_sha256"] == args.expect_sha256),
             "Unexpected model registration")
        inspect = self.deploy("inspect", "--registered", record["root"], "--expect-id", key,
                              "--device", "910B3", "--engine", "eager", log=folder / "inspect.log")
        info = api.response(inspect, "operator_trials")
        need(info["model_id"] == key and info["plan"]["weights_sha256"] == record["weights_sha256"]
             and info["plan"]["device"] == "910B3", "Registration and inspection differ")
        return info

    def run(self, args, arm, orders, target):
        nonce = secrets.token_hex(12)
        logs = target.with_suffix(".log")
        with tempfile.TemporaryDirectory(dir=self.root / "data") as mount:
            data = Path(mount)
            flags = command(args, arm, orders, data, nonce)
            state = self.state / ("export-" + nonce)
            (state / "outputs").mkdir(mode=0o700, parents=True)
            files = ["summary.json", *(f"outputs/{i:03d}.jsonl" for i in range(len(orders)))]
            before = {}
            for name in files:
                path = state / name
                path.touch(mode=0o600, exist_ok=False)
                before[name] = path.stat()
            self.api.choose(self.env, self.card)
            env = dict(self.env, ASR_DATA=str(data))
            self.release.scripts()
            start = time.monotonic_ns()
            receipt = self.api.call(["bash", self.release.dist / "deploy.sh", *flags], env,
                                    timeout=None, log=logs)
            end = time.monotonic_ns()
            ack = self.api.response(receipt, "docker_batch")
            need(ack["docker_batch"] == nonce and ack["model_id"] == args.expect_id
                 and ack["counts"] == [len(clips) for clips in orders] and set(ack["files"]) == set(files),
                 "Unexpected container output receipt")
            self.api.private(state)
            self.api.private(state / "outputs")
            for name in files:
                path = state / name
                current = self.api.regular(path).stat()
                need(os.path.samestat(current, before[name]) and current.st_nlink == 1
                     and current.st_uid == os.geteuid() and stat.S_IMODE(current.st_mode) == 0o600
                     and current.st_size > 0 and sha(path) == ack["files"][name],
                     "Changed export file, owner or digest")
            target.mkdir(mode=0o700)
            (target / "outputs").mkdir(mode=0o700)
            for name in files:
                shutil.move(state / name, target / name)
            (state / "outputs").rmdir()
            state.rmdir()
            self.api.save(target / "container.json", ack)
        summary = BATCH["read"](target / "summary.json")
        plan = summary["execution_plan"]
        need(summary["model"] == plan["model_id"] == args.expect_id
             and plan["weights_sha256"] == args.weights_sha256 and plan["device"] == "910B3"
             and summary["stopped_cleanly"] is True and summary["engine"] == "eager",
             "Unexpected model, device or engine")
        return (start, end), dict(ok=True, model_id=ack["model_id"], count=ack["counts"][0],
                                  output=str(target / "outputs/000.jsonl"))

    def trial(self, args, arm, clips, repeat):
        folder = args.out / arm["route"]
        try:
            window, receipt = self.run(args, arm, [clips] * repeat, folder)
            arm["exit_code"] = 0
            return BATCH["measure"](folder, arm, clips, args.expect_id, repeat, window, receipt)
        except (self.api.Failure, RuntimeError, ValueError, KeyError, IndexError, OSError, TypeError) as exc:
            arm["reason"] = (str(exc) if isinstance(exc, (self.api.Failure, RuntimeError, ValueError))
                             else "Missing or malformed Docker evidence. Check the private trial log.")
            return None

    def launch(self, args, winner):
        recipe = args.out / "docker-recipe.json"
        payload = dict(schema="ascendvox-docker-batch-v1", slot=self.root.name, card=self.card,
                       kit=str(self.release.root), home=str(self.root.parents[1]),
                       release=self.release.pin, image=self.release.image, objective=args.objective,
                       model_id=args.expect_id, weights_sha256=args.weights_sha256,
                       route=winner["route"], batch_size=winner["batch_size"])
        self.api.save(recipe, payload)
        cmd = [sys.executable, "-IBS", str(Path(__file__).resolve()), "--recipe", str(recipe),
               "--sha256", sha(recipe), "--"]
        path = recipe.with_name("run-batch.sh")
        with path.open("x", encoding="utf-8") as stream:
            stream.write("#!/usr/bin/env bash\nset -euo pipefail\numask 077\n")
            stream.write("exec " + shlex.join(cmd) + ' "$@"\n')
        path.chmod(0o700)
        return str(path)


# deploy.sh intentionally filters the host environment. Use the packaged Python
# SDK inside its network-isolated image for the frontend flag and private export.
# Constants and validated arguments only. No caller-supplied Python or shell.
WORKER = r"""
import hashlib,json,os,re,stat,subprocess,sys,tempfile
from pathlib import Path
os.umask(0o077)
state = Path("/state")
app = Path("/opt/whisper/app/asr.py")
nonce, mode, *args = sys.argv[1:]
if not re.fullmatch("[a-f0-9]{24}",nonce) or mode not in ("full","npu-dft") or args[0]!="offline":
    raise ValueError("Invalid offline job")
export = state / ("export-"+nonce)
if export.resolve(strict=True)!=export or (export/"outputs").resolve(strict=True)!=export/"outputs":
    raise ValueError("Unexpected export directory")
os.environ["ASCENDVOX_EAGER_FRONTEND"]=mode
with tempfile.TemporaryDirectory(dir=state) as directory:
    out = Path(directory)/"run"
    result = subprocess.run([sys.executable,"-Bu",str(app),*args,"--run",str(out)],stdin=subprocess.DEVNULL)
    if result.returncode:
        sys.exit(result.returncode)
    summary = json.loads((out/"summary.json").read_bytes())
    counts = [order["count"] for order in summary["orders"]]
    pins = {}
    for name in ["summary.json", *(f"outputs/{i:03d}.jsonl" for i in range(len(counts)))]:
        source = out/name
        if source.resolve(strict=True)!=source or not source.is_file():
            raise ValueError("Invalid output")
        with source.open("rb") as data, os.fdopen(os.open(export/name,os.O_WRONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"wb") as slot:
            st = os.fstat(slot.fileno())
            if not (stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode)==0o600 and st.st_nlink==1
                    and st.st_size==0 and st.st_uid==export.stat().st_uid):
                raise ValueError("Invalid export slot")
            h = hashlib.sha256()
            for block in iter(lambda:data.read(1<<20),b""):
                slot.write(block)
                h.update(block)
            pins[name] = h.hexdigest()
print(json.dumps(dict(docker_batch=nonce,model_id=summary["model"],counts=counts,files=pins)))
"""


def stage(data, number, clips):
    """Only numbered, rechecked PCM and a minimal order are mounted read-only."""
    manifest = data / f"order-{number}.jsonl"
    def rows():
        for index, row in enumerate(clips.values()):
            name = f"{number}-{index}.wav"
            with wave.open(row["path"], "rb") as wav:
                need(wav.getparams()[:3] == (1, 2, 16000), "Input format changed")
                pcm = wav.readframes(row["samples"] + 1)
            need(len(pcm) == row["samples"] * 2 and hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"],
                 "The selected WAV changed")
            with wave.open(str(data / name), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                wav.writeframes(pcm)
            yield dict(request_id=row["request_id"], path=name, language=row["language"],
                       pcm_sha256=row["pcm_sha256"])
    BATCH["write_rows"](manifest, rows())
    return "/data/" + manifest.name


def command(args, arm, orders, data, nonce):
    need(arm["route"] in ROUTES, "Only full-window Docker batch routes are supported")
    cmd = BATCH["command"](args, arm["route"], arm.get("batch_size"), multiple=True)
    mode = cmd[cmd.index("--frontend") + 1]
    worker = ["python", "-c", WORKER, nonce, mode, *cmd[cmd.index("--") + 1:]]
    staged = {}
    for index, clips in enumerate(orders):
        if id(clips) not in staged:
            staged[id(clips)] = stage(data, index, clips)
        worker += ["--manifest", staged[id(clips)]]
    return worker


def optimize(args, data, prompts, session, *, speech=None):
    if speech is None:
        speech = AUDIO["prepare"](args.samples, data, workload="batch", prompts=prompts, prefer_native=False,
                                  from_long=getattr(args, "from_long", False), pyav=getattr(args, "pyav", False),
                                  language=args.language or (prompts[0] if prompts and len(prompts) == 1 else None))
    args.manifest = data / "order.jsonl"
    args.references = data / "labels.jsonl" if speech["labelled"] else None
    args.native, args.calibration_manifest = False, None
    base = args.out
    args.out = base / "batch"
    timing = COLD if args.objective == "cold" else WARM
    callbacks = {"trial": session.trial, "launch": session.launch} if session else {}
    reply = BATCH["execute"](args, timing=timing, **callbacks)
    report = dict(schema="ascendvox-optimize-v1", backend="docker", route="batch", card=args.card,
                  source=getattr(args,"preview",None),
                  model_id=args.expect_id, geometry=args.geometry, input=speech, preview_only=args.plan,
                  device_test_requested=not args.plan, inspected_registration=not args.plan,
                  native_skipped=["Docker batch supports full-window routes only"],
                  quality_basis="test_references" if speech["labelled"] else "output_comparison_only",
                  max_wer=args.max_wer, max_wer_rise_pp=args.max_wer_rise_pp,
                  absolute_quality_limit=args.max_wer is not None, timing=timing,
                  expected_inventory=INVENTORY, docker_kit=str(args.docker_kit),
                  kit_controls_verified=args.docker_kit.exists(), deep_verified=not args.plan,
                  hardware_diagnostics_passed=not args.plan)
    report.update({key: reply[key] for key in ("selection", "status", "reason", "routes", "launch_file",
                                              "fastest_route", "quality_tie_pct") if key in reply})
    report["skipped"] = dict(reply["skipped"], dhi=report["native_skipped"][0])
    if not args.plan:
        report.update(folder=str(base), image=session.release.image, registered=str(args.registered),
                      registration_scope="container", session=str(session.root), weights_sha256=args.weights_sha256,
                      details=str(args.out / "report.json") if (args.out / "report.json").is_file() else None)
        if reply["launch_file"]:
            path = Path(reply["launch_file"])
            report.update(launch_sha256=sha(path), command=shlex.join(["bash", str(path)]) + ' "$NEXT_ORDER"',
                          lifecycle="batch_process")
        session.api.save(base / "report.json", report)
    return report


def execute(args):
    """Called by auto_whisper after CLI parsing. Plans never start the Docker CLI or inspect devices."""
    previous = os.umask(0o077)
    try:
        return _execute(copy(args))
    finally:
        os.umask(previous)


def _execute(a):
    if a.mode == "live" or a.start or a.lanes or a.route == "native":
        return dict(status="ineligible", backend="docker", reason="Docker supports --mode batch --route general",
                    launch_file=None, selection=None)
    return setup(a, optimize)


def setup(a, optimize):
    """Use one pinned DockerKit session for input preparation, registration and measurement."""
    a.card = physical(a.card)
    need(a.model.is_file() or a.model.is_dir(), "Supply an existing local model export")
    need(not ((a.model / "model.json").is_file() and (a.model / "snapshot").is_dir()),
         "For Docker supply the local model export for in-container registration")
    need(not a.out.is_relative_to(a.model) and not a.out.is_relative_to(a.samples),
         "Keep output separate from the model and audio")
    need(a.metadata is None or a.metadata.is_dir(), "Supply an existing local metadata folder")
    a.command, a.expect_id, a.expect_sha256 = "batch", None, None
    a.launcher = a.docker_kit / "docker.sh"
    if a.plan:
        if a.docker_kit.exists():
            with kit(a.docker_kit, deep=False):
                pass
        if hasattr(a, "preview"):
            a.geometry = a.preview.get("geometry",{})
            prompts = a.preview.get("languages") or None
        else:
            config = (a.metadata or a.model) / "config.json"
            hint = BATCH["read"](config) if config.is_file() and config.stat().st_size <= 2 << 20 else {}
            a.geometry = {k: hint[k] for k in ("d_model", "encoder_layers", "decoder_layers", "num_mel_bins")
                          if type(hint.get(k)) is int and hint[k] > 0}
            prompts = a.languages or (["en"] if hint.get("vocab_size") == 51864 else None)
        with tempfile.TemporaryDirectory(prefix="ascendvox-plan-") as tmp:
            return optimize(a, Path(tmp) / "inputs", prompts, None)
    need(a.launcher.is_file(), "First unpack the RC3 DockerKit with bash start.sh docker verify")
    need(not a.out.exists(), "Choose a new output folder")
    with kit(a.docker_kit, deep=True) as (api, release):
        home = api.safe_path(os.environ.get("ASCENDVOX_HOME", Path.home() / ".local/state/ascendvox"), exists=False)
        source = api.source(a, release.root, home)
        api.safe_path(a.out, exists=False)
        api.separate(home, release.root, source[0], *([source[1]] if source[1] else []), a.samples, a.out)
        env = api.daemon()
        api.choose(env, a.card)
        a.out.mkdir(mode=0o700, parents=True)
        with api.workspace(home, release, True) as area:
            session = Session(api, release, area / ("av" + secrets.token_hex(12)), a.card, env, new=True)
            info = session.prepare(a, source)
            a.expect_id = info["model_id"]
            a.registered = Path("/state/models") / a.expect_id
            a.geometry, a.weights_sha256 = info["geometry"], info["plan"]["weights_sha256"]
            a.full_graph = any(x.get("mode") == "fused-graph" and x["eligible"] for x in info["operator_trials"])
            a.short_graph = any(x.get("mode") == "short-graph" and x["eligible"] for x in info["operator_trials"])
            return optimize(a, a.out / "inputs", list(info["prompts"]), session)


def check_order(folder, recipe, orders):
    """Fresh jobs may differ in length and may legitimately contain silence."""
    summary = BATCH["read"](folder / "summary.json")
    plan, route = summary["execution_plan"], recipe["route"]
    need(plan["context"]["encoder"] == 1500 and "short_window" not in plan
         and plan["dtype"] == "float16" and plan["eager_frontend"] == ("full" if route == "ordinary" else "npu-dft")
         and (route == "ordinary" or plan["eos_interval"] == 4)
         and summary["calls"] == sum(map(len, orders)), "Deployment differs from full-window recipe")
    if route == "full-graph":
        need(plan["batch_size"] == recipe["batch_size"] and plan["encoder_trial"]["mode"] == "fused-graph"
             and plan["decoder_trial"]["mode"] == "vector-graph"
             and summary["encoder_work"]["graph"]["replays"] == summary["physical_widths"]
             and summary["fixed_decoder"]["failed"] is False, "Full-window graph missing")
    else:
        need(plan["batch_request"] == "auto", "Expected automatic batch width")
    outputs = []
    for n, (order, clips) in enumerate(zip(summary["orders"], orders, strict=True)):
        path = folder / f"outputs/{n:03d}.jsonl"
        need(order["all_complete"] is True and order["number"] == n and order["count"] == len(clips)
             and order["failed"] == order["no_eos"] == 0
             and order["success_samples"] == sum(x["samples"] for x in clips.values()), "Incomplete batch")
        with path.open("rb") as lines:
            for i, (line, clip) in enumerate(zip(lines, clips.values(), strict=True)):
                row = json.loads(line)
                need(row["ok"] is True and row["eos"] is True and row["index"] == i and
                     all(row[k] == clip[k] for k in ("request_id", "language", "samples", "pcm_sha256")),
                     "Result and order differ")
        outputs.append(dict(path=str(path), rows=len(clips), empty=order["empty"], sha256=sha(path)))
    return outputs


def reuse(recipe, pin, manifests):
    need(recipe.is_absolute() and recipe.resolve(strict=True) == recipe and recipe.is_file()
         and recipe.stat().st_size <= 65536 and recipe.stat().st_uid == os.geteuid()
         and not recipe.stat().st_mode & 0o077, "Expected a private Docker recipe")
    raw = recipe.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == pin, "Docker recipe changed")
    cfg = json.loads(raw)
    need(cfg["schema"] == "ascendvox-docker-batch-v1" and cfg["release"] == INVENTORY
         and cfg["route"] in ROUTES and re.fullmatch("av[0-9a-f]{24}", cfg["slot"])
         and type(cfg["batch_size"]) is int and 1 <= cfg["batch_size"] <= 32, "Unexpected Docker recipe")
    need(cfg["objective"] in ("cold", "warm") and manifests and (cfg["objective"] == "warm" or len(manifests) == 1)
         and all(p.is_absolute() and p.is_file() and p.resolve(strict=True) == p for p in manifests),
         "Pass one absolute WAV order path. Warm recipes may take several orders")
    card = physical(cfg["card"])
    with kit(Path(cfg["kit"]), deep=False) as (api, release):
        home = api.safe_path(cfg["home"])
        api.separate(home, release.root, recipe.parent)
        api.private(recipe.parent)
        key = cfg["model_id"]
        need(cfg["image"] == release.image and re.fullmatch(api.MODEL, key) and
             re.fullmatch(api.HEX, cfg["weights_sha256"]), "Unexpected Docker image or model")
        args = NS(launcher=release.root / "docker.sh", registered=Path("/state/models") / key,
                  expect_id=key, weights_sha256=cfg["weights_sha256"])
        orders = [BATCH["inspect_order"](p)[0] for p in manifests]
        env = api.daemon()
        with api.workspace(home, release, False) as area:
            session = Session(api, release, area / cfg["slot"], card, env, new=False)
            folder = Path(tempfile.mkdtemp(dir=recipe.parent, prefix="order-")) / "run"
            window, _ = session.run(args, cfg, orders, folder)
            outputs = check_order(folder, cfg, orders)
            receipt = dict(ok=True, card=card, image=release.image, model_id=key, route=cfg["route"],
                           run=str(folder), outputs=outputs, command_wall_s=(window[1] - window[0]) / 1e9)
            api.save(folder / "receipt.json", receipt)
            return receipt


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description="Use the generated run-batch.sh for a new WAV order.",
                                allow_abbrev=False)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("orders", type=Path, nargs="+")
    a = p.parse_args()
    try:
        print(json.dumps(reuse(a.recipe, a.sha256, a.orders), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError, AttributeError, IndexError, TypeError, wave.Error, EOFError) as exc:
        print("Docker batch incomplete.", exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
