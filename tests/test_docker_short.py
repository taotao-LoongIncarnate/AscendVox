"""Synthetic four-listener tests. No daemon, driver, service, network or model files."""
import json
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

M = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/docker_short.py"))
W = M["W"]
MODEL = "wsp-" + "1"*64


class Recorder:
    """Parse actual run arguments, record identity, simulate only this container's acknowledgments."""
    HEX = "[a-f0-9]{64}"
    safe_path = regular = staticmethod(Path)
    read = staticmethod(Path.read_bytes)
    decode = staticmethod(json.loads)

    def __init__(self, root):
        self.root, self.card, self.api = root, "3", self
        self.state = root / "state"
        self.release = NS(image="sha256:" + "a"*64, inventory="f"*64)
        self.env = {"PATH":str(root)}
        self.launched = self.health = 0
        self.busy = False
        self.alive = False
        self.changed = False
        self.fail = False

    def choose(self, env, card):
        assert card == self.card
        if self.busy:
            raise RuntimeError("Another job is running")
        return card

    @staticmethod
    def save(path, item):
        with path.open("x") as f:
            json.dump(item, f)

    def deploy(self, task, log):
        assert task == "load"
        return self.release.image

    @staticmethod
    def free_ports(ports):
        assert len(set(ports)) == 2

    @staticmethod
    def service_mapping(item, details, mounts):
        assert item["runtime"] == "runc" and not details["HostConfig.DeviceRequests"]

    def inspect(self, env, cid, fields):
        assert self.alive and cid == self.cid
        answer = dict(self.identity)
        if self.changed:
            answer["Config.Labels"] = {}
        return {k:answer[k] for k in fields}

    def finish(self, _):
        request = self.export / "DRAIN"
        assert request.read_text() == self.job["nonce"]
        self.alive = False
        W["publish"](self.export / "exit.json", dict(self.binding, stopped_cleanly=True))

    def call(self, args, env, **kw):
        assert args[0] == "docker"
        if args[1:3] == ["container","ls"]:
            if not self.alive:
                return ""
            assert "id=" + self.cid in args or "label=io.ascendvox.run=" + self.job["nonce"] in args
            return self.cid
        if args[1] == "exec":
            assert self.alive and args[2] == self.cid and args[3:6] == ["python","-IBS","/opt/whisper/app/service_health.py"]
            self.health += 1
            i = 0 if args[-1].endswith("/live/ready.json") else 2
            return "Loopback ports " + str(self.ports[i:i+2])
        assert args[1] == "run" and not self.alive
        assert "--rm" in args and "--pull=never" in args and "--privileged" not in args
        assert not any("docker.sock" in token for token in args)
        value = lambda flag: args[args.index(flag)+1]
        values = lambda flag: [args[n+1] for n,x in enumerate(args) if x == flag]
        assert value("--network") == "host" and value("--platform") == "linux/arm64"
        assert value("--name") == "ascendvox-card-3" and value("--runtime") == "runc"
        assert value("--device") == "/dev/davinci3:/dev/davinci3:rw"
        assert len(values("--device")) == 4 and all(":rw" in d for d in values("--device"))
        if self.fail:
            raise RuntimeError("Name already taken")
        mounts = []
        for bind in values("--mount"):
            raw = dict(s.split("=",1) for s in bind.split(",") if "=" in s)
            mounts.append(dict(Type=raw["type"], Destination=raw["dst"], Source=raw["src"],
                               RW="readonly" not in bind, Name=raw["src"]))
            if raw["dst"] == "/data":
                data = Path(raw["src"])
                assert {f.name for f in data.iterdir()} == {"job.json","avctl.py",M["WORKER"]}
                self.job = json.loads((data / "job.json").read_bytes())
        self.launched += 1
        self.cid = f"{self.launched:064x}"
        self.alive = True
        Path(value("--cidfile")).write_text(self.cid)
        devices = [dict(zip(("PathOnHost","PathInContainer","CgroupPermissions"),d.split(":")))
                   for d in values("--device")]
        self.identity = {"Id":self.cid, "Name":"/"+value("--name"), "Image":self.release.image, "State.Running":True,
                         "HostConfig.Runtime":"runc", "HostConfig.NetworkMode":"host", "HostConfig.Privileged":False,
                         "Config.Cmd":args[args.index(self.release.image)+1:], "HostConfig.Devices":devices,
                         "HostConfig.DeviceRequests":None, "HostConfig.DeviceCgroupRules":None, "Mounts":mounts,
                         "Config.Labels":dict(s.split("=",1) for s in values("--label"))}
        self.binding = {k:self.job[k] for k in ("model_id","weights_sha256","nonce")}
        self.ports = self.job["ports"] if any(self.job["ports"]) else [19080,19081,19082,19083]
        self.export = self.state / ("export-" + self.job["nonce"])
        W["publish"](self.export/"ready.json", dict(self.binding, workers=2, ports=self.ports))
        return self.cid


class ContainerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="serve ' ")
        self.addCleanup(temp.cleanup)
        d = Path(temp.name).resolve()
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        for name in ("data", "models", "state", "work"):
            (d/name).mkdir()
        for name in ("avctl.py", M["WORKER"], "smi"):
            (d/name).write_text("synthetic file for the recorder")
        self.s = Recorder(d)
        self.recipe = dict(settings=dict(model_id=MODEL, weights_sha256="9"*64, short_profile_sha256=None,
                                         short_frames=288), selected_lanes=144)
        self.service = M["Service"](self.s, d/"work", self.recipe, "b"*64)
        for p in (patch.dict(M["job"].__globals__, HERE=d), patch.dict(W, AVCTL_SHA=M["sha"](d/"avctl.py")),
                  patch("shutil.which", return_value=str(d/"smi")), patch("time.sleep", side_effect=self.s.finish),
                  patch("subprocess.run", side_effect=AssertionError), patch("subprocess.Popen", side_effect=AssertionError)):
            p.start()
            self.addCleanup(p.stop)

    def test_start_status_stop_and_restart(self):
        op = self.service.manage
        r = op("start", None)
        self.assertEqual(len(r["listeners"]),4)
        self.assertTrue(all(x.startswith("http://127.0.0.1:") for x in r["listeners"]))
        self.assertEqual(op("start",None), r)
        self.assertEqual(self.s.launched,1)
        self.assertEqual(op("status",None),r)
        self.assertEqual(self.s.health,6)
        with self.assertRaisesRegex(ValueError,"different ports"):
            op("start",[18080,18081,18082,18083])
        self.assertTrue(op("stop",None)["clean_exit_verified"])
        self.assertEqual(op("stop",None)["state"],"inactive")
        renewed = op("start",None)
        self.assertEqual(renewed["listeners"], r["listeners"])
        self.assertNotEqual(renewed["logs"], r["logs"])
        self.assertEqual(self.s.job["ports"],r["ports"])
        self.assertEqual(self.s.launched,2)

    def test_refuse_foreign_owner_and_busy_card(self):
        op = self.service.manage
        self.s.busy = True
        with self.assertRaisesRegex(RuntimeError,"Another job"):
            op("start", None)
        self.assertFalse(self.service.pointer.exists())
        self.s.busy, self.s.fail = False, True
        with self.assertRaisesRegex(RuntimeError,"Name already"):
            op("start", None)
        self.assertEqual(op("status",None)["state"],"inactive")
        self.s.fail = False
        op("start",[21001,21002,21003,21004])
        self.s.changed = True
        with self.assertRaisesRegex(ValueError,"does not match"):
            op("stop",None)
        self.assertFalse((self.s.export/"DRAIN").exists())
        self.s.changed = False
        self.s.identity["HostConfig.Devices"][0]["PathOnHost"] = "/dev/davinci7"
        with self.assertRaisesRegex(ValueError,"device mapping"):
            op("stop",None)
        self.assertFalse((self.s.export/"DRAIN").exists())
        self.s.alive = False
        self.assertFalse(op("status",None)["clean_exit_verified"])

    def test_plan_has_no_external_actions(self):
        for mode,route in (("batch","auto"),("live","native")):
            result = M["execute"](NS(mode=mode,route=route))
            self.assertEqual(result["status"],"ineligible")
        with self.assertRaisesRegex(ValueError,"divisible"):
            M["execute"](NS(mode="live", route="general", lanes=[146]))
        with self.assertRaisesRegex(ValueError,"distinct"):
            self.service.manage("start",[1,2,3,3])


if __name__ == "__main__":
    unittest.main()
