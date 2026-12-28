"""Measure and deploy a two-process, four-listener RC3 Docker short-window service."""
import argparse
from contextlib import redirect_stdout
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
import tempfile
import time

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE / "docker_batch.py"))
W = runpy.run_path(str(HERE / "docker_short_worker.py"))
SHORT = runpy.run_path(str(HERE / "auto_short.py"))
BATCH, AUDIO, need, sha = (D[k] for k in ("BATCH", "AUDIO", "need", "sha"))
WORKER = "docker_short_worker.py"
SCHEMA = "ascendvox-docker-short-v1"


def profile(session, data, digest, frames, key):
    if digest:
        raw = session.api.profile_bytes(session.api.read(session.root / "short-profile.json"), digest, key)
        need(session.api.profile_frames(session.api.decode(raw)) == frames, "Profile width changed")
        with (data / "short-profile.json").open("xb") as f:
            f.write(raw)
    else:
        need(frames == 288, "Unfitted positions require the graded 288-row window")


def job(session, data, parameters, action, *, clips=None, refs=None):
    """Give the container a minimal read-only input and a fresh, host-owned output directory."""
    api = session.api
    nonce = secrets.token_hex(12)
    request = dict(parameters, action=action, nonce=nonce, inventory=session.release.inventory,
                   worker_sha256=sha(HERE / WORKER))
    profile(session, data, request["short_profile_sha256"], request["short_frames"], request["model_id"])
    need(sha(HERE / "avctl.py") == W["AVCTL_SHA"], "Keep the RC3 controller beside the Docker tools")
    for name in ("avctl.py", WORKER):
        shutil.copyfile(HERE / name, data / name)
    if clips:
        D["stage"](data, 0, clips)
    if action == "benchmark":
        request["replay_sha256"] = {name: sha(HERE / name) for name in W["REPLAY"]}
        for name in W["REPLAY"]:
            shutil.copyfile(HERE / name, data / name)
        labels = BATCH["references"](refs, clips)
        BATCH["write_rows"](data / "labels.jsonl", ({k:r[k] for k in ("request_id", "language",
                                                                        "pcm_sha256", "reference")} for r in labels))
    api.save(data / "job.json", request)
    export = session.state / ("export-" + nonce)
    export.mkdir(mode=0o700)
    slots = {}
    for name in W["EXPORTS"][action]:
        p = export / name
        p.parent.mkdir(mode=0o700, exist_ok=True)
        p.touch(mode=0o600, exist_ok=False)
        st = p.stat()
        slots[name] = [st.st_dev, st.st_ino]
    return dict(nonce=nonce, pin=sha(data / "job.json"), slots=slots)


def slot(session, item, name):
    path = session.state / ("export-" + item["nonce"]) / name
    st = session.api.regular(path).stat()
    need([st.st_dev, st.st_ino] == item["slots"][name] and st.st_nlink == 1
         and st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) == 0o600,
         "An export slot changed ownership or identity")
    return path


def worker(item):
    return ["python", "/data/" + WORKER, item["pin"]]


def parameters(args):
    return dict(model_id=args.expect_id, weights_sha256=args.weights_sha256,
                short_profile_sha256=args.short_profile_sha256, short_frames=args.short_frames or 288,
                short_repeat_guard=args.short_repeat_guard, early_eos=args.early_eos,
                queue_capacity=args.queue_capacity, connections_per_port=args.connections,
                batch_size=args.batch_sizes[0], batch_wait_ms=args.wait_ms[0], ports=[0, 0, 0, 0])


def experiment(session, a, action, label, clips, **extra):
    api = session.api
    target = a.out / (label + "-evidence")
    with tempfile.TemporaryDirectory(dir=session.root / "data") as tmp:
        data = Path(tmp)
        item = job(session, data, dict(parameters(a), **extra), action, clips=clips, refs=a.references)
        api.choose(session.env, session.card)
        raw = session.deploy(*worker(item), env=dict(session.env, ASR_DATA=str(data)), log=a.out / (label + ".log"))
        ack = api.response(raw, "short_export")
        need(ack["short_export"] == item["nonce"] and ack["model_id"] == a.expect_id
             and ack["files"].keys() == item["slots"].keys(), "Unexpected trial acknowledgment")
        for name, digest in ack["files"].items():
            p = slot(session, item, name)
            need(p.stat().st_size > 0 and sha(p) == digest, "A short-window receipt changed")
        target.mkdir(mode=0o700)
        for name in item["slots"]:
            dest = target / name
            dest.parent.mkdir(mode=0o700, exist_ok=True)
            shutil.move(slot(session, item, name), dest)
        export = session.state / ("export-" + item["nonce"])
        parents = {parent for name in item["slots"] for parent in Path(name).parents}
        for parent in sorted(parents, key=lambda p: len(p.parts), reverse=True):
            (export / parent).rmdir()
        api.save(target / "container.json", ack)
    return target


class Bridge:
    """Adapt the existing Direct search and quality checks without running a Direct installer."""
    def __init__(self, session, a):
        self.session = session
        self.clips = BATCH["inspect_order"](a.manifest)[0]

    def fit(self, a):
        s = self.session
        select = runpy.run_path(str(HERE / "tune_short.py"))["representative_order"]
        order = a.out / "representative.jsonl"
        _, _, selection = select(a.calibration_manifest, order, languages=a.prompts)
        rows = s.api.calibration_rows(order)
        with redirect_stdout(sys.stderr):
            s.api.prepare_short(rows, s.root, ["bash", s.release.dist / "deploy.sh"],
                                s.env, s.release, s.card, a.expect_id, a.short_frames)
        path = s.root / "short-profile.json"
        return dict(model_id=a.expect_id, teacher_rows=4, short_frames=a.short_frames,
                    short_profile=str(path), short_profile_sha256=sha(path), calibration_selection=selection)

    def invoke(self, a, label, cmd):
        s = self.session
        dest = a.out / (label + ".json")
        rc = 0
        if cmd[0] == "recommend-short":
            with dest.open("xb") as stream, (a.out / (label + ".log")).open("xb") as log:
                proc = subprocess.run([sys.executable, "-IBS", HERE / "recommend_short.py", *cmd[1:]],
                                      stdin=subprocess.DEVNULL, stdout=stream, stderr=log)
            need(proc.returncode in (0, 1), "Check the private recommendation log")
            return proc.returncode, BATCH["read"](dest)
        if cmd[0] == "prepare-short":
            result = self.fit(a)
        elif cmd[0] == "batch" and label == "baseline":
            arm = dict(route="ordinary")
            home = a.out / "full-window"
            window, result = s.run(a, arm, [self.clips], home)
            BATCH["measure"](home, arm, self.clips, a.expect_id, 1, window, result)
        elif cmd[0] == "batch" and label == "check":
            target = experiment(s, a, "screen", label, self.clips)
            output = target / "batch/outputs/000.jsonl"
            result = dict(ok=True, model_id=a.expect_id, output=str(output), count=len(self.clips), short_window=True)
        elif cmd[0] == "benchmark-short":
            get = lambda key: int(cmd[cmd.index(key) + 1])
            target = experiment(s, a, "benchmark", label, self.clips, lanes=get("--lanes"),
                                seconds=get("--seconds"), seed=get("--seed"), batch_size=get("--batch-size"),
                                batch_wait_ms=get("--batch-wait-ms"))
            report = BATCH["read"](target / "benchmark.json")
            result = dict(report, ok=report["latency_targets_met"], run=str(target),
                          summary=str(target / "replay/summary.json"), audit=str(target / "audit.json"))
            rc = int(not result["ok"])
        else:
            raise ValueError("Unsupported Docker optimization step")
        s.api.save(dest, result)
        return rc, result

    def launch(self, a, review):
        s = self.session
        winner = review["suggestion"]
        runs = review["comparison"]["groups"][0]["runs"]
        cfg = next(row["config"] for row in runs if row["input"] == winner["inputs"][0])
        runtime = parameters(a)
        need(cfg["workers"] == 2 and cfg["fitted"] == bool(a.short_profile_sha256)
             and cfg["repeat_guard"] == runtime["short_repeat_guard"]
             and all(cfg[key] == runtime[key] for key in ("short_frames", "batch_size", "batch_wait_ms",
                                                          "connections_per_port", "queue_capacity", "early_eos")),
             "The winning settings do not match this deployment")
        recipe = a.out / "docker-short.json"
        s.api.save(recipe, dict(schema=SCHEMA, kit=str(s.release.root), release=s.release.pin,
                                image=s.release.image, home=str(s.root.parents[1]), slot=s.root.name,
                                card=s.card, settings=runtime, selected_lanes=winner["lanes"],
                                worker_sha256=sha(HERE / WORKER)))
        for action in ("start", "status", "stop"):
            cmd = [sys.executable, "-IBS", str(Path(__file__).resolve()), action,
                   "--recipe", str(recipe), "--sha256", sha(recipe)]
            script = a.out / (action + "-selected.sh")
            with script.open("x") as f:
                f.write("#!/usr/bin/env bash\nset -euo pipefail\numask 077\n")
                f.write("exec " + shlex.join(cmd) + ' "$@"\n')
            script.chmod(0o700)


def live(a, data, prompts, session):
    speech = AUDIO["prepare"](a.samples, data, workload=a.mode, prefer_native=False, prompts=prompts,
                              from_long=getattr(a, "from_long", False), pyav=getattr(a, "pyav", False),
                              language=a.language or (prompts[0] if prompts and len(prompts) == 1 else None))
    if speech["workload"] == "batch":
        need(not a.lanes, "Use 2–4 s test clips for live concurrency or omit --lanes for batch")
        return D["optimize"](a, data, prompts, session, speech=speech)
    base = a.out
    a.out = base / "short"
    a.prompts = prompts
    a.manifest = data / "order.jsonl"
    a.references = data / "labels.jsonl" if speech["labelled"] else None
    a.calibration_manifest = data / "fit-short.jsonl" if speech["short_fit_ready"] else None
    need(a.references or a.max_wer is None, "An absolute WER limit requires labelled test speech")
    report = dict(schema="ascendvox-optimize-v1", backend="docker", route="general", card=a.card,
                  model_id=a.expect_id, geometry=a.geometry, input=speech, preview_only=a.plan, selection=None,
                  source=getattr(a,"preview",None),
                  launch_file=None, expected_inventory=D["INVENTORY"], docker_kit=str(a.docker_kit),
                  device_test_requested=not a.plan, inspected_registration=not a.plan,
                  kit_controls_verified=a.docker_kit.exists(), deep_verified=not a.plan,
                  hardware_diagnostics_passed=not a.plan, max_wer=a.max_wer, max_wer_rise_pp=a.max_wer_rise_pp, absolute_quality_limit=a.max_wer is not None,
                  quality_basis="test_references" if a.references else "output_comparison_only",
                  topology=dict(workers=2, listeners=4, serving="host loopback", benchmark="container loopback"),
                  native_skipped=["Docker short-window supports registered graph trials only"])
    if not speech["labelled"]:
        report.update(comparison_basis="ordinary_full_window_auto_batch",
                      max_output_word_difference_percent=a.max_wer_rise_pp,
                      loaded_vs_serial_growth_limit_pp=a.max_wer_rise_pp)
    if a.plan and not all(k in a.geometry for k in ("d_model", "decoder_layers")):
        return dict(report, status="planned", reason="inspect_geometry_after_registration")
    if not a.plan and not a.short_graph:
        reply = dict(status="ineligible", reason="short_graph_unavailable")
    elif a.plan:
        reply = SHORT["execute"](a)
    else:
        bridge = Bridge(session, a)
        reply = SHORT["execute"](a, bridge.invoke, save_launch=bridge.launch)
    report.update({k:reply[k] for k in ("status", "reason", "lanes", "first_trial", "variants",
                                        "defaults", "selection", "launch_file") if k in reply})
    if not a.plan:
        report.update(session=str(session.root), image=session.release.image, folder=str(base),
                      details=str(a.out / "report.json") if (a.out / "report.json").is_file() else None)
        if report["launch_file"]:
            script = Path(report["launch_file"])
            report.update(launch_sha256=sha(script), lifecycle="docker_status_and_stop",
                          command=shlex.join(["bash", str(script)]),
                          status_command=shlex.join(["bash", str(script.with_name("status-selected.sh"))]),
                          stop_command=shlex.join(["bash", str(script.with_name("stop-selected.sh"))]))
            if not speech["labelled"]:
                chosen = dict(report["selection"])
                chosen["full_window_word_difference_percent"] = chosen.pop("wer_percent")
                chosen["absolute_wer_checked"] = False
                report["selection"] = chosen
        session.api.save(base / "report.json", report)
    return report


def execute(args):
    if args.mode not in ("auto", "live") or args.route == "native":
        return dict(status="ineligible", reason="Use --mode live --route general with Docker short-window",
                    selection=None, launch_file=None)
    need(not args.lanes or all(n % 4 == 0 for n in args.lanes), "Four listeners require lanes divisible by four")
    old = os.umask(0o077)
    try:
        return D["setup"](copy(args), live)
    finally:
        os.umask(old)


def valid_ports(ports, *, automatic=False):
    need(type(ports) is list and len(ports) == 4 and all(type(p) is int for p in ports)
         and ((automatic and ports == [0]*4) or (len(set(ports)) == 4 and min(ports) > 0 and max(ports) < 65536)),
         "Use four distinct loopback ports in 1..65535")
    return ports


def bindings(session, item):
    driver = "/usr/local/Ascend/driver"
    paths = {"/models": str(session.root / "models"), "/data": str(session.root / "data" / item["input"]),
             "/state": str(session.state), "/usr/local/bin/npu-smi": item["npu_smi"], driver: driver}
    if item["install_info"]:
        paths["/etc/ascend_install.info"] = "/etc/ascend_install.info"
    return paths


def volume(session):
    return f"ascendvox-{session.release.image[7:23]}-card-{session.card}-{session.root.name}"


def nodes(session):
    return ["/dev/davinci" + session.card, "/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"]


def labels(item):
    return {"io.ascendvox.task":"docker-short", "io.ascendvox.run":item["nonce"],
            "io.ascendvox.recipe":item["recipe"], "io.ascendvox.job":item["pin"]}


def launch_command(session, item, cidfile):
    """The stock up task has only two listeners. Keep its physical mounts and loopback networking."""
    cmd = ["docker", "run", "--rm", "--pull=never", "--platform", "linux/arm64", "--runtime", "runc",
           "--shm-size=2g", "--stop-timeout", "180", "--network", "host", "--detach",
           "--name", "ascendvox-card-" + session.card, "--cidfile", str(cidfile),
           "--env", "PYTHONUNBUFFERED=1", "--env", "WHISPER_MODEL_CACHE=/state/sources"]
    for dest, path in bindings(session, item).items():
        cmd += ["--mount", f"type=bind,src={path},dst={dest}" + ("" if dest == "/state" else ",readonly")]
    cmd += ["--mount", f"type=volume,src={volume(session)},dst=/opt/whisper/app"]
    for node in nodes(session):
        cmd += ["--device", f"{node}:{node}:rw"]
    for key, value in labels(item).items():
        cmd += ["--label", f"{key}={value}"]
    return [*cmd, session.release.image, *worker(item)]


def owner(session, item, cid):
    """Never control a name. Match the immutable ID, job labels, mounts, devices and command."""
    api = session.api
    need(re.fullmatch(api.HEX, cid), "Missing immutable container identity")
    fields = ["Id", "Name", "Image", "State.Running", "Config.Cmd", "Config.Labels", "Mounts",
              "HostConfig.Devices", "HostConfig.NetworkMode", "HostConfig.Privileged", "HostConfig.Runtime",
              "HostConfig.DeviceRequests", "HostConfig.DeviceCgroupRules"]
    d = api.inspect(session.env, cid, fields)
    need(d["Id"] == cid and d["Name"] == "/ascendvox-card-" + session.card
         and d["Image"] == session.release.image and d["State.Running"] is True
         and d["Config.Cmd"] == worker(item) and d["HostConfig.NetworkMode"] == "host"
         and d["HostConfig.Privileged"] is False and d["HostConfig.Runtime"] == "runc"
         and all(d["Config.Labels"].get(k) == v for k, v in labels(item).items()),
         "The container does not match this short-window service")
    devices = d["HostConfig.Devices"]
    need(len(devices) == 4 and {(x["PathOnHost"], x["PathInContainer"], x["CgroupPermissions"])
         for x in devices} == {(n, n, "rw") for n in nodes(session)}, "Physical device mapping differs")
    mounts = {m["Destination"]:m for m in d["Mounts"]}
    expected = bindings(session, item)
    need(len(mounts) == len(d["Mounts"]) and {k for k,m in mounts.items() if m["Type"] == "bind"} == set(expected)
         and all(mounts[k]["Source"] == path and mounts[k]["RW"] is (k == "/state")
                 for k, path in expected.items()), "Short-window mounts differ")
    app = mounts["/opt/whisper/app"]
    need(app["Type"] == "volume" and app["Name"] == volume(session), "Wrong application volume")
    api.service_mapping(item, d, mounts)


class Service:
    def __init__(self, session, directory, recipe, pin):
        self.s, self.api, self.folder = session, session.api, directory
        self.recipe, self.pin = recipe, pin
        self.settings = recipe["settings"]
        self.pointer = directory / "active-docker-short.json"
        self.listeners = directory / "docker-listeners.json"

    def cidfile(self, item):
        return self.folder / ("service-" + item["nonce"] + ".cid")

    def existing(self, item):
        """Bind startup to the CID file, retaining the ID if --rm later removes that file."""
        need(item["recipe"] == self.pin and re.fullmatch("[a-f0-9]{24}", item["nonce"])
             and re.fullmatch("serve-[a-f0-9]{24}", item["input"]) and re.fullmatch(self.api.HEX, item["pin"]),
             "The active service record does not match the selected recipe")
        file = self.cidfile(item)
        record = file.with_suffix(".owner")
        if record.exists():
            cid = self.api.decode(self.api.read(record))["id"]
        elif file.exists() and file.stat().st_size:
            cid = self.api.read(file).decode().strip()
        else:
            # A launch interrupted before the CLI returned may leave only the random job labels.
            cid = self.api.call(["docker", "container", "ls", "-a", "--no-trunc",
                                 "--filter", "label=io.ascendvox.run=" + item["nonce"],
                                 "--filter", "label=io.ascendvox.job=" + item["pin"],
                                 "--format", "{{.ID}}"], self.s.env)
            if not cid:
                return None
        need(re.fullmatch(self.api.HEX, cid), "Invalid Docker container ID")
        if not self.present(cid):
            return None
        if not record.exists():
            owner(self.s, item, cid)
            self.api.save(record, dict(id=cid))
        return cid

    def present(self, cid):
        result = self.api.call(["docker", "container", "ls", "-a", "--no-trunc", "--filter", "id=" + cid,
                                "--format", "{{.ID}}"], self.s.env)
        need(result in ("", cid), "Cannot establish container status")
        return bool(result)

    def receipt(self, item, name):
        data = self.api.read(slot(self.s, item, name))
        if not data.endswith(b"\n"):
            return None
        result = self.api.decode(data)
        need(result["nonce"] == item["nonce"] and
             all(result[k] == self.settings[k] for k in ("model_id", "weights_sha256")),
             "Service receipt differs from the selected model or run")
        return result

    def archive(self, item):
        self.pointer.rename(self.folder / ("service-" + item["nonce"] + ".json"))

    def status(self, item, cid):
        owner(self.s, item, cid)
        if (slot(self.s, item, "exit.json").parent / "DRAIN").exists():
            return dict(state="draining", card=self.s.card)
        ready = self.receipt(item, "ready.json")
        if not ready:
            return dict(state="starting", card=self.s.card)
        ports = valid_ports(ready["ports"])
        need(item["ports"] in ([0]*4, ports) and ready["workers"] == 2, "Listeners changed")
        for i, path in enumerate(W["OWNERS"]):
            record = "/state/service-" + item["nonce"] + "/" + path + "/ready.json"
            proof = self.api.call(["docker", "exec", cid, "python", "-IBS",
                                   "/opt/whisper/app/service_health.py", record], self.s.env, timeout=15)
            need(proof == "Loopback ports " + str(ports[i*2:i*2+2]), "Listener health check failed")
        owner(self.s, item, cid)
        return dict(state="ready", model_id=self.settings["model_id"], card=self.s.card, workers=2,
                    logs=[str(slot(self.s, item, name + ".log")) for name in W["OWNERS"]],
                    selected_lanes=self.recipe["selected_lanes"], ports=ports,
                    listeners=[f"http://127.0.0.1:{p}" for p in ports])

    def stop(self, item, cid):
        # Only this job's supervisor consumes this private marker. No Docker stop or host signals.
        owner(self.s, item, cid)
        marker = slot(self.s, item, "exit.json").parent / "DRAIN"
        if not marker.exists():
            # Publish the nonce atomically so a polling worker cannot read an empty marker.
            with tempfile.NamedTemporaryFile(dir=marker.parent, mode="w") as f:
                f.write(item["nonce"])
                f.flush()
                os.link(f.name, marker)
        need(self.api.read(marker).decode() == item["nonce"], "Unexpected drain marker")
        deadline = time.monotonic() + 195
        while time.monotonic() < deadline:
            exit_record = self.receipt(item, "exit.json")
            if exit_record:
                need(exit_record["stopped_cleanly"] is True, "An owner exited without a clean drain")
                if not self.present(cid):
                    self.archive(item)
                    return dict(state="stopped", clean_exit_verified=True, card=self.s.card)
            time.sleep(0.4)
        raise RuntimeError("Drain not confirmed. Check status and this run's private logs")

    def start(self, ports):
        s = self.s
        if ports is None and self.listeners.exists():
            saved = self.api.decode(self.api.read(self.listeners))
            need(saved["recipe"] == self.pin, "Listener record belongs to another deployment")
            ports = valid_ports(saved["ports"])
        if ports:
            self.api.free_ports(ports[:2])
            self.api.free_ports(ports[2:])
        self.api.choose(s.env, s.card)
        name = "serve-" + secrets.token_hex(12)
        data = s.root / "data" / name
        data.mkdir(mode=0o700)
        item = job(s, data, dict(self.settings, ports=ports or [0]*4), "serve")
        smi = shutil.which("npu-smi", path=s.env["PATH"])
        need(smi, "The Ascend host driver is required")
        smi = self.api.safe_path(Path(smi).resolve(strict=True))
        item.update(recipe=self.pin, input=name, ports=ports or [0]*4, runtime="runc",
                    npu_smi=str(smi), install_info=Path("/etc/ascend_install.info").is_file())
        prefix = self.folder / ("service-" + item["nonce"])
        loaded = s.deploy("load", log=prefix.with_suffix(".load.log"))
        need(loaded.splitlines()[-1] == s.release.image, "Unexpected Docker image")
        self.api.choose(s.env, s.card)
        cidfile = self.cidfile(item)
        self.api.save(self.pointer, item)
        answer = self.api.call(launch_command(s, item, cidfile), s.env, timeout=120,
                               log=prefix.with_suffix(".start.log"))
        cid = self.existing(item)
        need(cid and cid == answer.splitlines()[-1], "The container did not return its immutable ID")
        owner(s, item, cid)
        deadline = time.monotonic() + 1230
        while time.monotonic() < deadline:
            if self.receipt(item, "ready.json"):
                report = self.status(item, cid)
                tmp = prefix.with_suffix(".ports.json")
                self.api.save(tmp, dict(recipe=self.pin, ports=report["ports"]))
                tmp.replace(self.listeners)
                return report
            need(not self.receipt(item, "exit.json") and self.present(cid),
                 f"Startup failed. Check private logs in {self.s.state / ('export-' + item['nonce'])}")
            time.sleep(1)
        raise RuntimeError("Startup timed out. Use the matching status or stop command")

    def manage(self, action, ports):
        if ports is not None:
            need(action == "start", "Ports may be selected only at startup")
            valid_ports(ports)
        if self.pointer.exists():
            item = self.api.decode(self.api.read(self.pointer))
            cid = self.existing(item)
            if cid:
                if action == "stop":
                    return self.stop(item, cid)
                result = self.status(item, cid)
                need(ports is None or ports == result.get("ports"), "The running service uses different ports")
                return result
            previous = self.receipt(item, "exit.json") or {}
            self.archive(item)
            if action != "start":
                return dict(state="inactive", card=self.s.card, clean_exit_verified=previous.get("stopped_cleanly", False))
        if action == "start":
            return self.start(ports)
        return dict(state="inactive", card=self.s.card)


def manage(action, recipe, pin, ports=None):
    need(recipe.is_absolute() and recipe.resolve(strict=True) == recipe and recipe.is_file()
         and recipe.stat().st_size <= 65536 and recipe.stat().st_uid == os.geteuid()
         and not recipe.stat().st_mode & 0o077, "Expected the private Docker service recipe")
    raw = recipe.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == pin, "The Docker service recipe changed")
    cfg = json.loads(raw)
    need(cfg["schema"] == SCHEMA and cfg["release"] == D["INVENTORY"]
         and re.fullmatch("av[a-f0-9]{24}", cfg["slot"]), "Unexpected session or kit")
    card = D["physical"](cfg["card"])
    with D["kit"](Path(cfg["kit"]), deep=False) as (api, release):
        home = api.safe_path(cfg["home"])
        api.private(recipe.parent)
        api.separate(home, release.root, recipe.parent)
        need(release.image == cfg["image"] and re.fullmatch(api.MODEL, cfg["settings"]["model_id"])
             and re.fullmatch(api.HEX, cfg["settings"]["weights_sha256"]), "Different model or image")
        if action == "start":
            need(sha(HERE / WORKER) == cfg["worker_sha256"], "Use the worker supplied with the selected recipe")
        env = api.daemon()
        with api.workspace(home, release, False) as area:
            session = D["Session"](api, release, area / cfg["slot"], card, env, new=False)
            return Service(session, recipe.parent, cfg, pin).manage(action, ports)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description="Use the generated Docker short-window commands", allow_abbrev=False)
    p.add_argument("action", choices=("start", "status", "stop"))
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--ports", nargs=4, type=int, help="four distinct local TCP ports for the service")
    a = p.parse_args()
    try:
        result = manage(a.action, a.recipe, a.sha256, a.ports)
        print(json.dumps(result, ensure_ascii=False))
        if (a.action != "stop" and result["state"] != "ready") or result.get("clean_exit_verified") is False:
            return 1
    except (RuntimeError, ValueError, OSError, KeyError, IndexError, AttributeError, TypeError) as exc:
        print("Docker short-window operation incomplete.", exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
