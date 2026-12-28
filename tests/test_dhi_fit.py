"""CPU-only DHI cold restart. Synthetic model, driver and inference, actual RC3 receipt paths.

python -IB tests/test_dhi_fit.py [--stage /path/to/Optimize] [--app /path/to/rc3/app]
"""
from contextlib import contextmanager, ExitStack, redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def option(name, default):
    if name not in sys.argv:
        return default
    i = sys.argv.index(name)
    value = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
    return value


STAGE = option("--stage", ROOT)
APP = option("--app", ROOT/"app")
sys.path[:0] = [str(STAGE/"tools"), str(APP), str(ROOT/"tools"), str(ROOT)]
import auto_batch
import calibration_data
import dhi_fit
import dhi_teacher
import fast807
import model_cli
import model_registry
import performance
import registered_rank as rank
import resident_batch
import test_registered as fixtures
from core.graph import runtime_key
from core.quantization import fingerprints
from model_shape import emit, identity
from models.whisper.fit import FIT_ABI

RENDER = runpy.run_path(str(ROOT/"deployment/field/rc21/render_native.py"))
AUDIT = runpy.run_path(str(ROOT/"deployment/field/rc21/check_dhi_fit.py"))
PARENT = dhi_fit.tuning_parent(RENDER["render"]("native_dhi.py"))
QUEUE = RENDER["render"]("native_dhi_queue.py")
if STAGE != ROOT:
    assert PARENT == (STAGE/"native/native_dhi.py").read_bytes()
    assert QUEUE == (STAGE/"native/native_dhi_queue.py").read_bytes()
assert Path(performance.__file__).parent == APP and Path(dhi_fit.__file__).parent == STAGE/"tools"
NATIVE = {"__name__": "fixture"}
exec(PARENT, NATIVE)
Q = {"__name__": "fixture"}
exec(QUEUE, Q)
Session = resident_batch.session_type(NS(**Q))
read = auto_batch.read


class Tensor:
    """Real fixed-size, contiguous bytes and dtype names for the native hash functions."""
    device = NS(type="cpu")

    def __init__(self, x):
        self.x, self.shape, self.dtype = x, x.shape, "torch."+x.dtype.name

    def contiguous(self):
        return self

    def numpy(self):
        return self.x

    def amax(self, axis):
        return self.x.max(axis)

    def __gt__(self, value):
        return self.x > value


class Restart(unittest.TestCase):
    def setUp(self):
        f = fixtures.ModelBoundary()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.root, self.card, self.snap = f.root, f.card, f.snap
        self.key = self.card["model_id"]
        self.model = self.root/self.key
        self.model.mkdir()
        emit(self.model/"model.json", self.card)
        (self.snap/"generation_config.json").write_text("{}")
        self.outer = self.root/"batch/dhi"
        self.outer.parent.mkdir()
        self.cal = self.outer/"calibration"
        self.raw = f.cal
        auto_batch.write_rows(self.outer.parent/"calibration.jsonl", [
            dict(path=str(self.raw/f"w{i}.wav"), language="fr", request_id=str(i)) for i in range(1,45)])
        self.tune = self.outer/"dhi"
        self.file = self.tune/dhi_fit.NAME
        self.manifest = self.root/"batch/order.jsonl"
        auto_batch.write_rows(self.manifest, [
            dict(path=str(fixtures.wav(self.root, 90+i, 3200)), language="fr", request_id=str(i))
            for i in range(10)])
        self.clips = auto_batch.inspect_order(self.manifest)[0]
        rng = np.random.default_rng(123)
        self.params = {k: Tensor(rng.uniform(.1, 2., shape).astype(dtype)) for k, shape, dtype in dhi_fit.SPEC}
        self.stats = dict(algorithm=FIT_ABI, utterances=20, tokens=417, parameters=fingerprints(self.params))
        self.fit = Mock(return_value=(self.params, self.stats))
        self.stack = stack = ExitStack()
        self.addCleanup(stack.close)
        self.library = "fixture"
        self.probe = "a"*64
        stack.enter_context(patch.object(model_cli, "verify", return_value=(self.card, self.snap)))
        stack.enter_context(patch.object(model_registry, "verify", return_value=(self.card, self.snap)))
        stack.enter_context(patch.object(performance, "fit", self.fit))
        stack.enter_context(patch.object(performance.Binding, "load_model", lambda ctx, *args: self.load(ctx)))
        stack.enter_context(patch.object(fast807, "run", self.run_batch))
        stack.enter_context(patch.object(rank, "_start", self.start))

    def run_batch(self, orders, model, weight, run, started, policy, *, registered):
        self.assertEqual((model, weight, policy), (self.key, self.snap/"model.safetensors", "fast"))
        boot = NS(ENV={}, settings=Mock(), device=Mock(), warm=Mock())
        self.last = registered
        with registered.scope():
            return rank.run_registered(NS(boot39=boot, clock=time.monotonic_ns, infer=self.infer),
                                       registered, orders, started)

    def load(self, ctx):
        ctx.loaded = dict(model_id=ctx.key, device="npu", dtype="float16",
                          cache_key=ctx.cache_key, probe_sha256=self.probe)
        emit(ctx.run/"loaded.json", ctx.loaded)
        # Exercise the existing teacher's exact B2 fallback in cache miss cases.
        network = NS(encoder=NS(layers=range(32), _forward_hooks={1: True}), decoder=NS(layers=range(32)))
        return NS(training=False, get_encoder=Mock(), model=network)

    @contextmanager
    def start(self, batch, bound):
        # Prepare, initialize, readback, ready and queue collection stay on the real paths.
        acc = NS(empty_cache=Mock(), synchronize=Mock(), memory_allocated=lambda: 1,
                 memory_reserved=lambda: 1, max_memory_allocated=lambda: 1,
                 max_memory_reserved=lambda: 1, mem_get_info=lambda: (1, 1))
        torch = NS(npu=acc, set_num_threads=Mock(), manual_seed=Mock(), float16="float16",
                   from_numpy=Tensor, isfinite=lambda p: np.isfinite(p.x))
        tokenizers = NS(Tokenizer=NS(from_file=lambda p: NS(get_vocab=lambda: {"<|endoftext|>": 50257})))
        transformers = NS(WhisperFeatureExtractor=NS(from_pretrained=Mock()), WhisperForConditionalGeneration=object)
        owner = NS(sync=Mock())
        args = NS(model_dir=self.snap, card="910B3", dtype="float16", attention="eager",
                  fp32_norm=False, threads=4)
        ctx = bound.ctx
        ctx.prepare_inputs = lambda: setattr(ctx, "runtime", dict(code_sha256=RENDER["APP"]))
        batch.boot39.device()
        bound.prepare(dict(live=self.library))
        with patch.dict(sys.modules, torch=torch, tokenizers=tokenizers, transformers=transformers):
            bound.initialize(owner, args, lambda card: {"device": "npu"})
            batch.boot39.warm()
            bound.ready(owner, dict(policy="DHI", rank=32, full_width=200, frame_bands=bound.plan["frames"]))
            self.assertEqual(fingerprints(bound.values(owner, "fast")), self.stats["parameters"])
            with self.assertRaisesRegex(ValueError, "wrong native owner"):
                bound.values(NS(), "fast")
            yield NS(eng=owner)

    def infer(self, worker, manifest, policy, output, index, start):
        begin = time.monotonic_ns()
        base = output/f"{index:03d}"
        auto_batch.write_rows(base.with_suffix(".jsonl"),
                              [dict(row, index=i, ok=True, error=None, eos=True, text="test", tokens=[10])
                               for i, row in enumerate(self.clips.values())])
        finish = time.monotonic_ns()
        elapsed, cold = (finish-begin)/1e9, (finish-start)/1e9
        trace = dict(policy=policy, begin=begin, finish=finish, elapsed_s=elapsed, count=10, failed=0, empty=0,
                     cold_s=cold, valid_audio_s=2., complete_x=2./elapsed, cold_x=2./cold)
        engine = dict(choice="DHI", order_calls=30, encoder_fc1=dict(
            calibration=worker.eng.registration.result["parameters"]["fc1"]["sha256"]))
        emit(base.with_suffix(".engine.json"), engine)
        emit(base.with_suffix(".trace.json"), trace)
        return dict(trace, engine807=engine)

    def child(self, argv, *, stdout, pass_fds, **kw):
        self.assertEqual(pass_fds, (42,))
        args = list(map(str, argv[3:]))
        message = io.StringIO()
        with redirect_stdout(message), patch.object(sys, "argv", [str(argv[2]), *args]):
            if args[0] == "prepare-calibration" or "--check" in args:
                self.assertEqual(argv[1:3], ["-Bu", APP/"asr.py"])
                rc = (calibration_data.main(args[1:]) if args[0] == "prepare-calibration"
                      else model_cli.cli(args, time.monotonic_ns()))
            else:
                self.assertEqual(argv[1:3], ["-BuP", STAGE/"tools/dhi_fit.py"])
                with patch.object(dhi_fit, "runpy", NS(run_path=lambda p: NATIVE)), \
                        patch.object(dhi_fit, "START", time.monotonic_ns()):
                    rc = dhi_fit.tuning_worker()
        stdout.write(message.getvalue().encode())
        return NS(returncode=rc)

    def direct(self, argv, **kw):
        self.assertEqual(argv[5], str(STAGE/"native/native_dhi.py"))
        self.assertIn("--save-dhi-fit", argv)
        options = NATIVE["parse"](argv[6:])
        state = dict(route="DHI", repeat_orders=options.repeat_orders)
        folder = NATIVE["paths"](options, APP, self.root/"reg")
        with redirect_stderr(io.StringIO()):
            NATIVE["run"](options, folder, state, APP, self.root/"reg", 42)
        emit(folder/"result.json", state)
        return NS(returncode=0)

    def select(self):
        args = NS(launcher=self.root/"start.sh", registered=self.model, expect_id=self.key,
                  out=self.outer.parent, native_dir=STAGE/"native")
        self.assertNotIn("--save-dhi-fit", auto_batch.command(args, "dhi"))
        winner = dict(route="dhi", eligible=True)
        direct = Mock()
        with patch.dict(NATIVE, direct=direct, __file__=str(args.native_dir/"native_dhi.py"),
                        subprocess=NS(run=self.child, STDOUT=-2, DEVNULL=-3)), patch("subprocess.run", self.direct):
            self.assertIsNotNone(auto_batch.trial(args, winner, self.clips, 4), winner.get("reason"))
        self.assertEqual(len(winner["order_elapsed_s"]), 4)
        direct.assert_called_once()
        self.fit.assert_called_once()
        self.fit.reset_mock()
        self.original = self.last
        self.raw.rename(self.root/"source-no-longer-mounted")
        details = self.root/"batch/report.json"
        emit(details, dict(schema="ascendvox-auto-batch-v1", status="selected", model_id=self.key,
                           selection=winner, trials=[winner]))
        emit(self.root/"report.json", dict(schema="ascendvox-optimize-v1", backend="direct", status="selected",
             route="batch", preview_only=False, inspected_registration=True, model_id=self.key,
             folder=str(self.root), details=str(details), registered=str(self.model), selection=winner))
        return winner.get("dhi_fit")

    def launch(self, name="session", teacher=None):
        args = resident_batch.selection(self.root, dhi_teacher=teacher)
        args.run, args.manifest = self.root/name, self.manifest
        args.run.mkdir()
        with (args.run/"stream").open("wb") as stream, (args.run/"events.jsonl").open("wb") as events:
            session = Session(args, events, stream.fileno())
            session.reason = "eof"
            session.next_path = lambda: None
            self.assertEqual(session.run(), 0)
        result = read(args.run/"result.json")
        self.assertEqual((result["submitted"], result["reported"], result["incomplete_orders"]), (1,1,0))
        self.assertEqual(session.receipts[0]["output_sha256"], auto_batch.sha(self.tune/"outputs/000.jsonl"))
        self.assertEqual(session.receipts[0]["fc1_calls"], 30)
        self.assertAlmostEqual(sum(result["startup_parts_s"].values()), result["startup_s"])
        self.assertIsNone(performance.active())
        self.assertIs(performance.fit, self.fit)
        return result

    def test_first_fit_reused_bit_for_bit(self):
        pin = self.select()
        self.assertEqual(self.file.stat().st_size, 4011592)
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(pin["sha256"], auto_batch.sha(self.file))
        result = self.launch()
        self.fit.assert_not_called()
        self.assertEqual(result["dhi_fit"]["mode"], "restored")
        self.assertNotIn("dhi_teacher", result)
        old, new = self.original, self.last
        for key in self.params:
            self.assertEqual(old.params[key].x.tobytes(), new.params[key].x.tobytes())
            self.assertIsNot(old.params[key], new.params[key])
        self.assertEqual(new.result["parameters"], old.result["parameters"])
        self.assertEqual(new.result["fit_source"]["calibration_key"], old.result["calibration_key"])
        self.assertEqual(new.ctx.cache_key, runtime_key("whisper", new.plan, new.ctx.runtime))
        self.assertEqual(new.plan["graph_key"], identity({k:v for k,v in new.plan.items() if k!="graph_key"}))
        for key in ("graph_key", "runtime_key", "calibration_key"):
            self.assertNotEqual(old.result[key], new.result[key])
        self.assertTrue(read(self.tune/"summary.json")["new_calibration"])
        self.assertFalse(read(new.run/"summary.json")["new_calibration"])
        self.assertEqual(pin["sha256"], auto_batch.sha(self.file))
        self.assertNotIn("dhi_fit", self.launch("forced", 2))
        self.fit.assert_called_once()
        control, restored = self.root/"forced", self.root/"session"
        evidence = AUDIT["compare"](self.root, control, restored)
        self.assertEqual((evidence["equal"], evidence["counts"], evidence["fc1_calls"]), (True,[10],[30]))
        p = restored/"dhi/outputs/000.jsonl"
        before = p.read_bytes()
        p.write_bytes(before.replace(b"[10]", b"[11]", 1))
        with self.assertRaisesRegex(AUDIT["Invalid"], "changed_output"):
            AUDIT["compare"](self.root, control, restored)

    def test_missing_pin_and_forced_refit(self):
        with patch("os.link", side_effect=OSError):
            self.assertIsNone(self.select())
        self.assertFalse(self.file.exists())
        self.assertEqual(self.launch()["dhi_teacher"]["mode"], "original")
        self.fit.assert_called_once()

    def test_changed_loaded_weight_probe_fails_before_ready(self):
        self.select()
        args = resident_batch.selection(self.root)
        args.run, args.manifest = self.root/"bad-probe", self.manifest
        args.run.mkdir()
        session = Session(args, io.BytesIO(), None)
        original = performance.Binding.begin, rank.emit
        self.probe = "b"*64
        with self.assertRaisesRegex(ValueError, "different loaded DHI weights"):
            session.invoke()
        self.fit.assert_not_called()
        self.assertEqual((performance.Binding.begin, rank.emit), original)
        self.assertIs(performance.fit, self.fit)
        self.assertEqual(session.sent, 0)
        self.assertFalse((session.live/"performance-ready.json").exists())
        self.assertFalse(read(session.live/"summary.json")["stopped_cleanly"])

    def test_miss_on_changed_runtime_or_corrupt_bytes(self):
        self.select()
        self.library = "updated"
        result = self.launch()
        self.assertEqual(result["dhi_fit"]["reason"], "different_prior")
        self.assertTrue(read(self.last.run/"summary.json")["new_calibration"])
        self.library = "fixture"
        with self.file.open("r+b") as f:
            f.seek(-1, 2)
            last = f.read(1)[0]
            f.seek(-1, 2)
            f.write(bytes([last^1]))
        result = self.launch("corrupt")
        self.assertEqual(result["dhi_fit"]["reason"], "changed_file")
        self.assertEqual(self.fit.call_count, 2)

    def test_reject_wrong_scope_untrusted_file_and_inconsistent_digest(self):
        pin = self.select()
        b = self.original

        def restore():
            return dhi_fit.restore(self.cal, b, pin, vars(dhi_teacher))

        for attrs in (dict(key="lv3-"+"0"*64), dict(sha="0"*64), dict(data=NS(digest="0"*64)),
                      dict(profile="short144"), dict(plan=dict(b.plan, graph_key="0"*64))):
            with patch.multiple(b, **attrs), self.assertRaises(dhi_fit.Miss):
                restore()
        self.file.chmod(0o640)
        with self.assertRaisesRegex(dhi_fit.Miss, "unsafe_file"):
            restore()
        self.file.chmod(0o600)
        saved = self.file.rename(self.root/"old")
        self.file.symlink_to(saved)
        with self.assertRaisesRegex(dhi_fit.Miss, "unsafe_file"):
            restore()
        self.file.unlink()
        saved.rename(self.file)
        data = self.file.read_bytes()
        for changed in (data[:-1], b"?" + data[1:], data[:-1] + bytes([data[-1]^1])):
            self.file.write_bytes(changed)
            pin["sha256"] = hashlib.sha256(changed).hexdigest()
            with self.assertRaises(dhi_fit.Miss):
                restore()


if __name__ == "__main__":
    unittest.main()
