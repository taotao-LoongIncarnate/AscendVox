"""Host-only Docker backend tests with synthetic speech and receipts. Never contact a daemon."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import runpy
import shlex
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import wave


D = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/docker_batch.py"))
MODEL = "wsp-" + "a" * 64
WEIGHTS = "1" * 64


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f)


class Recorder:
    """Stand in for docker.sh calls. Simulated graph/DFT orders take half the baseline time."""
    class Failure(Exception):
        pass

    save = staticmethod(save)
    response = staticmethod(lambda line, key: json.loads(line))
    regular = safe_path = staticmethod(Path)
    daemon = staticmethod(dict)
    separate = staticmethod(lambda *p: None)
    private = staticmethod(lambda p: None)
    MODEL = r"wsp-[a-f0-9]{64}"
    HEX = r"[a-f0-9]{64}"

    def __init__(self, area):
        self.area = area
        self.clock = 10**12
        self.bad = None

    def workspace(self, *_):
        return nullcontext(self.area)

    def choose(self, env, card):
        assert env["ASR_CARD"] == card == "7"
        return card

    def call(self, argv, env, *, timeout, log):
        assert argv[0] == "bash" and argv[1].name == "deploy.sh"
        assert argv[2:5] == ["python", "-c", D["WORKER"]]
        nonce, frontend = argv[5:7]
        graph = "--decoder-mode" in argv
        fast = frontend == "npu-dft"
        assert not graph or fast and "vector-graph" in argv and "fused-graph" in argv
        assert argv[7:10] == ["offline", "--device", "910B3"] and "eager" in argv
        assert "/state/models/" + MODEL in argv
        data = Path(env["ASR_DATA"])
        assert not list(Path(env["ASR_MODELS"]).iterdir())
        assert all(p.suffix == ".wav" or p.name.startswith("order-") for p in data.iterdir())
        out = Path(env["ASR_STATE"]) / ("export-" + nonce)
        requests = [argv[n + 1] for n, arg in enumerate(argv) if arg == "--manifest"]
        width = int(argv[argv.index("--batch-size") + 1]) if graph else 4
        plan = dict(model_id=MODEL, weights_sha256=WEIGHTS, device="910B3", dtype="float16",
                    batch_size=width, batch_request="auto", graphs=dict(decoder_layers=4),
                    context=dict(encoder=1500), eager_frontend=frontend, eos_interval=4,
                    encoder_trial=dict(mode="fused-graph"), decoder_trial=dict(mode="vector-graph"))
        widths, orders = {}, []
        summary = dict(model=MODEL, calls=0, orders=orders, execution_plan=plan, engine="eager",
                       start_ns=self.clock, ready_ns=self.clock, physical_widths=widths,
                       encoder_work=dict(graph=dict(replays=widths)), decoder_work=dict(interval=4),
                       fixed_decoder=dict(failed=False), stopped_cleanly=True)
        for n, request in enumerate(requests):
            assert request.startswith("/data/order-")
            rows = [json.loads(line) for line in (data / Path(request).name).read_bytes().splitlines()]
            count = len(rows)
            summary["calls"] += count
            for k in range(0, count, width):
                key = str(min(width, count-k))
                widths[key] = widths.get(key, 0) + 1
            output = out / f"outputs/{n:03d}.jsonl"
            samples = 0
            assert stat.S_IMODE(output.stat().st_mode) == 0o600
            with output.open("w") as stream:
                for i, row in enumerate(rows):
                    assert set(row) == {"request_id", "language", "pcm_sha256", "path"}
                    with wave.open(str(data / row["path"]), "rb") as source:
                        size = source.getnframes()
                    samples += size
                    print(json.dumps(dict(row, index=i, samples=size, ok=True, error=None, eos=True,
                                          text="pay five", tokens=[2, 3])), file=stream)
            begin = self.clock
            self.clock += 10**8 if fast else 2*10**8
            orders.append(dict(begin=begin, finish=self.clock, count=count, failed=0, empty=0,
                               valid_audio_s=samples/16000, elapsed_s=(self.clock-begin)/1e9,
                               all_complete=True, no_eos=0, sample_count=samples, success_samples=samples, number=n))
        summary["exit_ns"] = self.clock
        (out / "summary.json").write_text(json.dumps(summary))
        if fast and self.bad == "replace":
            tmp = out / "other"
            tmp.write_bytes(output.read_bytes())
            tmp.replace(output)
        pins = {str(p.relative_to(out)):D["sha"](p) for p in out.rglob("*") if p.is_file()}
        if fast and self.bad == "digest":
            pins["summary.json"] = "0"*64
        return json.dumps(dict(docker_batch=nonce, files=pins, counts=[r["count"] for r in orders], model_id=MODEL))


class DockerBatchTest(unittest.TestCase):
    def setUp(self):
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        temp = TemporaryDirectory(prefix="docker batch ' ")
        self.addCleanup(temp.cleanup)
        self.base = d = Path(temp.name).resolve()
        for name in ("model", "input", "results", "state/version"):
            (d/name).mkdir(parents=True)
        for n in range(3):
            with wave.open(str(d / f"input/{n}.wav"), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                w.writeframes(bytes([n+1, 0]) * 1600)
        self.api = Recorder(d / "state/version")
        self.release = NS(root=d / "kit", dist=d / "kit/docker", pin=D["INVENTORY"],
                          image="sha256:"+"2"*64, scripts=lambda: None)
        self.a = NS(card="7", model=d / "model", samples=d / "input", docker_kit=d / "kit", language="en",
                    max_wer=None, max_wer_rise_pp=0.5, metadata=None, languages=["en"], mode="batch",
                    route="auto", start=False, lanes=None, plan=True, objective="warm", out=d/"planned")
        card = patch.dict(os.environ, ASR_CARD="7")
        card.start()
        self.addCleanup(card.stop)

    def test_plan_unsupported_and_untrusted(self):
        with patch("subprocess.run", side_effect=AssertionError):
            plan = D["execute"](self.a)
            self.assertEqual(plan["routes"], ["ordinary", "full-graph"])
            self.assertEqual((plan["status"], plan["selection"]), ("planned", None))
            self.assertFalse(self.a.out.exists())
            self.a.route = "native"
            self.assertEqual(D["execute"](self.a)["status"], "ineligible")
            self.a.route, self.a.mode = "auto", "live"
            self.assertEqual(D["execute"](self.a)["status"], "ineligible")
            self.a.mode, self.a.card = "batch", "0"
            with self.assertRaisesRegex(ValueError, "ASR_CARD"):
                D["execute"](self.a)
            self.a.card = "7"
            self.a.docker_kit.mkdir()
            (self.a.docker_kit / "SHA256SUMS").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "unmodified"):
                D["execute"](self.a)

    def run_case(self, name, graph=True):
        a = self.a
        a.plan = False
        a.out = self.base / "results" / name
        a.out.mkdir()
        a.expect_id, a.registered = MODEL, Path("/state/models") / MODEL
        a.weights_sha256, a.geometry, a.full_graph = WEIGHTS, {}, graph
        a.launcher = self.release.root / "docker.sh"
        a.launcher.parent.mkdir(exist_ok=True)
        a.launcher.touch()
        session = D["Session"](self.api, self.release, self.api.area / ("av" + os.urandom(12).hex()),
                               a.card, {}, new=True)
        with patch("time.monotonic_ns", side_effect=lambda:self.api.clock):
            return D["optimize"](a, a.out / "inputs", ["en"], session)

    def test_warm_and_reuse(self):
        report = self.run_case("graph")
        self.assertEqual(report["selection"]["route"], "full-graph")
        self.assertEqual(report["selection"]["relative_to_ordinary"], 2)
        self.assertIsNone(report["selection"]["wer_percent"])
        launch = Path(report["launch_file"])
        command = shlex.split(launch.read_text().splitlines()[-1])
        recipe = Path(command[command.index("--recipe") + 1])
        pin = command[command.index("--sha256") + 1]
        order = launch.parents[1] / "inputs/order.jsonl"
        with patch.dict(D["reuse"].__globals__, kit=lambda *a,**k:nullcontext((self.api,self.release))):
            result = D["reuse"](recipe, pin, [order, order])
            self.assertEqual([r["rows"] for r in result["outputs"]], [3, 3])
        recipe.write_bytes(recipe.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            D["reuse"](recipe, pin, [order])

    def test_cold_fallback_and_changed_exports(self):
        self.a.objective = "cold"
        r = self.run_case("dft", graph=False)
        self.assertEqual(r["selection"]["route"], "full-dft")
        self.assertIn("Docker", json.loads(Path(r["details"]).read_bytes())["timing"])
        for case in ("replace", "digest"):
            self.api.bad = case
            r = self.run_case(case)
            self.assertEqual(r["selection"]["route"], "ordinary")
            self.assertIn("export", json.loads(Path(r["details"]).read_bytes())["trials"][1]["reason"])


if __name__ == "__main__":
    unittest.main()
