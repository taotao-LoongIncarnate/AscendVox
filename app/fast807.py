"""Default offline dispatcher. Select an engine before allocating device memory."""
import json
import os
from pathlib import Path
import sys

# Updated by the reproducible builder after paired tests on the target device.
from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
DEFAULT = "DHI"


def eligible(orders, model):
    """Preflight only routing fields. Ingest still verifies headers and rejects broken rows."""
    if model != "naijavox":
        return False
    has_batch = False
    for filename in orders:
        with filename.open("rb") as inp:
            valid = 0
            for line in inp:
                try:
                    x = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(x, dict) or not isinstance(x.get("path"), str):
                    continue
                ext = Path(x["path"]).suffix.lower()
                if ext == ".pcm":
                    return False
                if ext == ".wav" and x.get("language") in ("en", "ha", "ig", "pcm", "yo"):
                    valid += 1
            has_batch |= valid >= 10
    return has_batch


def measure_fc1(model):
    q = model.eng._encoder_opt.quant10
    if (tuple(q.ops) != ("fc1",) or tuple(q.layers) != tuple(ABI.quantizable) or q.calibrating):
        raise RuntimeError("unexpected encoder FC1 precision")
    return dict(layers=list(q.layers), calibration=q.stats["banks"]["1500"]["calibration_sha256"],
                calls={str(k): int(v) for k, v in q.stats["calls"].items()})


def bind(batch, run, choose, plugin):
    """Keep the parent loader, stream owner, FP16 retry and source verification intact."""
    original = batch.infer
    import planner807
    original = planner807.compile_plan(batch, 1)
    def observed(model, manifest, policy, output, idx, begin0):
        arm = choose(idx)
        before = measure_fc1(model)
        with plugin(model, batch, arm) as stats:
            result = original(model, manifest, policy, output, idx, begin0)
        after = measure_fc1(model)
        n = sum(after["calls"].values()) - sum(before["calls"].values())
        if result["schedule"] and n <= 0:
            raise RuntimeError("full batches did not use the frozen FC1 path")
        event = dict(version=807, choice=arm, encoder_fc1=after, order_calls=n,
                     details=stats(), ahead=[x["sent_ahead"] for x in result["trace"] if "sent_ahead" in x])
        batch.write(output / f"{idx:03d}.engine.json", event)
        result["engine807"] = event
        return result
    batch.infer = observed


def run(manifests, model, weights, root, started, policy=None):
    import dispatch752
    from contextlib import contextmanager
    orders = [Path(p).resolve(strict=True) for p in manifests]
    if not orders or Path(root).exists():
        raise ValueError("need manifests and a new run directory")
    if policy == "auto" or not eligible(orders, model):
        print("Offline policy auto", flush=True)
        saved = os.environ.get("ORDER805")
        try:
            os.environ["ORDER805"] = "P" * len(orders)
            return dispatch752.run(orders, model, weights, root, started)
        finally:
            if saved is None:
                os.environ.pop("ORDER805", None)
            else:
                os.environ["ORDER805"] = saved
    from contextlib import ExitStack
    import dec808
    @contextmanager
    def plugin(model, batch, arm):
        if arm != DEFAULT:
            raise RuntimeError("offline execution plan changed")
        with ExitStack() as stack:
            stats = {"io": stack.enter_context(dec808.scope(model, batch))}
            import policy807
            stats['encoder'] = stack.enter_context(policy807.guarded(model, True)).summary
            yield lambda: {name: get() for name, get in stats.items()}
    route = DEFAULT
    selector = lambda idx: route
    print("Offline policy fast", route, flush=True)
    state = root.with_name(root.name + ".batch752")
    state.mkdir(mode=0o700)
    saved_path, cwd = sys.path.copy(), Path.cwd()
    try:
        batch = dispatch752.rank_module(state, fp=False)
        bind(batch, root, selector, plugin)
        return batch.run([(p, "trim") for p in orders], weights, root, started)
    finally:
        sys.path[:] = saved_path
        os.chdir(cwd)
