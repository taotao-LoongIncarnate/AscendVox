"""Opt-in, real checkpoint test of interleaved single-token graph replays.

Hold one lane's input and forced speech tokens fixed. Replace the other
speakers mid-batch, including the lane on each side of that request. Test a
capacity transition without recording logits or data from the checkpoint.
"""
import argparse
from contextlib import closing, nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch


def run(opts):
    root = Path(opts.stage).resolve(strict=True) / "app" if opts.stage else Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch
    from models.cosyvoice2.engine import _resolve, use_npu_base_format
    from models.cosyvoice2.decode_graph import ContinuousDecode, DecodeGraph
    from models.cosyvoice2.inventory import inspect_model
    from models.cosyvoice2.llm import Qwen
    from models.cosyvoice2.weights import load_state

    npu = opts.device != "cpu"
    if opts.adaptive and npu:
        use_npu_base_format(opts.device)
    dev, precision, _, _ = _resolve(opts.device, "auto", "graph" if npu else "eager")
    inv = inspect_model(opts.model_dir)
    stream = torch.npu.Stream(device=dev) if npu else None
    with torch.inference_mode():
        model = Qwen({k: v.float() for k, v in load_state(inv, "llm").items()}, fused=npu).eval()
        model.to(device=dev, dtype=torch.bfloat16 if npu else torch.float32)
        model.fast_decode = npu and opts.adaptive
        inv.verify()
        # The monitored lane first replays at column 509, then reaches 512.
        # Exercise the same transition at 32 on the slower CPU reference.
        boundary = 512 if npu else 32
        schedule = [
            ((0, 1, 2, 3), {0: 2, 1: boundary - 9, 2: 13, 3: 1}),
            ((0, 1, 2, 3), {}),
            ((1, 2, 3), {2: 3}),
            ((0, 1, 3), {0: 11, 3: 5}),
            ((0, 1), {}),
            ((0, 1, 2, 3), {2: 1, 3: 7}),
            ((1, 3), {3: 11}),
            ((1,), {}),
        ]
        slot = DecodeGraph(model, 4, (boundary, 4096 if npu else 128), token_input=True, adaptive=opts.adaptive)
        with closing(slot), torch.npu.stream(stream) if npu else nullcontext():
            if npu:
                torch.npu.synchronize(dev)
                slot.capture(model, stream)

            def trial(variant):
                logits, prefix = [], None

                def advance(scores, history, rng, text_length):
                    if rng.initial_seed() == 1:
                        logits.append(scores.clone())
                    if not torch.isfinite(scores).all():
                        raise RuntimeError("nonfinite logits")
                    token = (rng.initial_seed() + 139 * len(history)) % 6561
                    history.append(token)
                    return token

                count = 0
                with closing(ContinuousDecode(model, slot)) as active, patch.object(model, "advance", advance):
                    for j, (lanes, added) in enumerate(schedule):
                        rows = {}
                        for i, length in added.items():
                            seed = 1 if i == 1 else 20 + 4 * j + i + 320 * variant
                            rows[i] = ([16, 18, 20], [21], [seed] * length, torch.Generator().manual_seed(seed))
                            if i == 1:
                                prefix = model.prefix(*rows[i][:3]).unsqueeze(0)
                        result = active.step(lanes, rows)
                        if set(result) != set(lanes) or not all(type(v) is int for v in result.values()):
                            raise RuntimeError("incomplete replay")
                        count += len(lanes)
                    size = prefix.shape[1] + len(schedule) - 1
                    row = active.rows[1]
                    if active.active.width != (1 if opts.adaptive else 4):
                        raise RuntimeError("unexpected final physical width")
                    cache = active.kv.storage[:, :, row:row+1, :, :size, :].float().cpu().clone()
                if len(logits) != len(schedule) or not torch.isfinite(cache).all():
                    raise RuntimeError("incomplete monitored lane")
                return torch.stack(logits), cache, prefix, count

            one, kv1, prefix, count = trial(0)
            two, kv2, _, _ = trial(1)
            identical = torch.equal(one, two) and torch.equal(kv1, kv2)
            # A separate true-length reference uses no graph and no peers.
            cache = model.cache(prefix.shape[1] + len(schedule))
            dense = [model(prefix, cache)[0].float().cpu()]
            for i in range(len(schedule) - 1):
                token = (1 + 139 * i) % 6561
                dense.append(model(model.speech.weight[token:token+1].unsqueeze(0), cache)[0].float().cpu())
            dense = torch.stack(dense)
            error = one - dense
            kv_error = kv1 - cache.storage[..., :cache.size, :].float().cpu()
            cosine = float(torch.nn.functional.cosine_similarity(one, dense, dim=-1).min())
            bound = .08 if npu else 2e-5
            rms = float(error.square().mean().sqrt())
            kv_rms = float(kv_error.square().mean().sqrt())
            ok = identical and cosine >= .999 and rms <= bound and kv_rms <= bound
            print(json.dumps(dict(passed=ok, device=str(dev), precision=precision, steps_per_trial=count,
                                  boundary=boundary, adaptive=opts.adaptive, monitored=len(schedule),
                                  unchanged_with_other_voices=identical,
                                  min_cosine=cosine, max_abs=float(error.abs().max()), logit_rmse=rms, kv_rmse=kv_rms,
                                  max_allowed_rmse=bound), allow_nan=False))
            return int(not ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage")
    parser.add_argument("--adaptive", action="store_true", help="also shrink and regrow the physical graph width")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", required=True)
    raise SystemExit(run(parser.parse_args()))
