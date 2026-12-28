"""Run a complete short144 replay matrix against one explicitly selected local owner."""
from __future__ import annotations

from contextlib import contextmanager
import os
import subprocess
import sys
import time
from types import SimpleNamespace

from .plan import decode, digest, emit, identity, inputs, load, new_dir, read_clip, read_plan, require, resolve_events
from .registered import audit
from .run import client_digest
from .sweep import matrix, record, seal


class Short:
    def __init__(self, args, sweep, out):
        self.args, self.sweep, self.out = args, sweep, out
        self.first = read_plan(args.sweep / sweep["cells"][0]["key"])
        require(args.timeout_s > sweep["seconds"], "allow enough time for each replay and drain")
        require(self.first["decoding"]["beam_size"] == 1, "short144 uses greedy decoding")
        if self.first["policy"]["metric"] != "wer":
            import performance_check
            require(self.first["labels_sha256"] and getattr(performance_check, "TRACE_CHARACTER_COUNTS", None) is True,
                    "need labels and a short144 client with character evidence")
        require(self.first.get("ascend_padding", "waveform") == "waveform",
                "a Python-only feature override cannot be applied to short144")
        require(len(set(args.ports)) == 2 and all(0 < n < 65536 for n in args.ports), "need two different ports")
        self.client_sha256 = client_digest(args.app)
        self.owner = out / "service"
        self.env = dict(os.environ, PYTHONPATH=str(args.app), PYTHONNOUSERSITE="1",
                        PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_TELEMETRY="1")
        self.env.pop("PYTHONOPTIMIZE", None)

    def command(self, cell=None, *, check=False):
        args = self.args
        cmd = [sys.executable, "-Bu", args.app / "launcher.py", "online" if cell is None else "replay-registered",
               "--registered", args.registered, "--expect-id", self.first["origin"]["model_id"],
               "--calibration", args.calibration, "--ports", *args.ports]
        if args.fallback:
            cmd.append("--fallback")
        if cell is None:
            cmd += ["--profile", "short144", "--run", self.out / "preflight" if check else self.owner]
            if check:
                cmd.append("--check")
        else:
            # Never give the inference process the manifest, references or native results.
            cmd += ["--manifest", args.manifest, "--native-run", args.native_run,
                    "--run", self.out / ("plan-check" if check else "raw") / cell["key"],
                    "--driver", self.sweep["driver"], "--seconds", self.sweep["seconds"],
                    "--seed", cell["seed"], "--lanes", cell["lanes"]]
            if args.references:
                cmd += ["--references", args.references]
            if check:
                cmd.append("--plan-only")
        return list(map(str, cmd))

    def invoke(self, cell=None, *, check=False):
        try:
            result = subprocess.run(self.command(cell, check=check), env=self.env,
                                    stdout=subprocess.PIPE, timeout=self.args.timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("short144 check or replay timed out") from exc
        require(result.returncode == 0 or (not check and result.returncode == 2),
                "short144 command did not complete")
        if check:
            require(result.stdout.strip(), "missing short144 preflight record")
            return decode(result.stdout.splitlines()[-1])
        return result.returncode

    def verify(self):
        """Run both existing no-device checks and independently reconstruct each schedule."""
        live = self.invoke(check=True)
        first = self.invoke(self.sweep["cells"][0], check=True)
        origin, clips = self.first["origin"], self.first["clips"]
        for item, clip in zip(inputs(self.args.manifest), clips, strict=True):
            require(read_clip(item)[0] == clip, "registered request IDs, order or PCM changed")
        require(live["check"] == "files_only" and live["device_verified"] is False
                and first["check"] == "plan_only"
                and first["model_id"] == live["model_id"] == origin["model_id"]
                and first["weights_sha256"] == live["weights_sha256"] == origin["files"]["model.safetensors"]
                and first["graph_key"] == live["graph_key"] and first["route"] == live["route"]
                and first["calibration_inputs"] == live["calibration"]
                and first["inputs_sha256"] == identity([(c["language"], c["samples"], c["pcm_sha256"]) for c in clips])
                and first["labels_sha256"] == self.first["labels_sha256"]
                and first["native_sha256"] == digest(self.args.native_run / "outputs/000.jsonl")
                and all(first[k] == self.first["workload"][k] for k in
                        ("lanes", "seconds", "seed", "driver", "schedule_sha256", "planned")),
                "native preflight disagrees with the trial")
        for cell in self.sweep["cells"]:
            resolve_events(read_plan(self.args.sweep / cell["key"]))
        result = dict(sweep_id=self.sweep["sweep_id"], client_sha256=self.client_sha256,
                      checked_cells=len(self.sweep["cells"]), model_id=origin["model_id"],
                      graph_key=live["graph_key"], device_verified=False, timed=False)
        emit(self.out / "preflight.json", result)
        return result

    @contextmanager
    def running(self):
        """Own one foreground launcher. Never attach to or signal another service."""
        with (self.out / "service.log").open("xb") as log, subprocess.Popen(
                self.command(), env=self.env, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                end = time.monotonic() + self.args.timeout_s
                while not (self.owner / "ready.json").is_file():
                    require(process.poll() is None and time.monotonic() < end,
                            "short144 startup failed, inspect service.log")
                    time.sleep(.25)
                yield process
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=self.args.timeout_s)
                    except subprocess.TimeoutExpired as exc:
                        process.kill()
                        process.wait()
                        raise ValueError("short144 shutdown timed out, no clean-drain evidence") from exc
        require(process.returncode == 0 and load(self.owner / "exit.json")["drained"] is True, "unclean shutdown")


def execute(args):
    sweep = matrix(args.sweep)
    out = new_dir(args.output, args.sweep, args.app, args.registered, args.calibration, args.native_run)
    runner = Short(args, sweep, out)
    checks = runner.verify()
    if args.check:
        return checks
    ledger, staged = [], []
    try:
        with runner.running() as owner:
            for cell in sweep["cells"]:
                require(owner.poll() is None, "owner exited during sweep")
                status = runner.invoke(cell)
                replay = load(out / "raw" / cell["key"] / "replay.json")
                require(replay["timing_pass"] is (status == 0)
                        and all(cell[k] == replay[k] for k in ("lanes", "seed", "schedule_sha256", "planned")),
                        "unexpected replay result")
                staged.append(dict(key=cell["key"], status=status, replay_sha256=identity(replay)))
        require(client_digest(args.app) == runner.client_sha256, "changed replay client")
        for cell, raw in zip(sweep["cells"], staged, strict=True):
            key = cell["key"]
            trial = SimpleNamespace(**dict(vars(args), plan=args.sweep / key, output=out / key,
                                           service_run=runner.owner, run=out / "raw" / key))
            result = audit(trial)
            require(result["plan_id"] == cell["plan_id"] and result["failed"] is (raw["status"] == 2)
                    and identity(load(trial.output / "replay.json")) == raw["replay_sha256"],
                    "raw replay changed during audit")
            ledger.append(record(trial.output, key, result["failed"]))
    except BaseException as exc:
        emit(out / "interrupted.json", dict(reason=type(exc).__name__, staged=staged, completed=ledger))
        raise
    return seal(sweep, out, ledger, client=runner.client_sha256)
