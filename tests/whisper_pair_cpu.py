"""Optional real CPU integration exercise for tools/whisper_bench.py.

Run in the AscendVox CPU environment. Pass independent interpreter paths for
the FP16 converter and unmodified upstream faster-whisper. Everything stays
local. No model download and no speech quality or accelerator claim.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
TONES = ((200, "en"), (960, "fr"), (960, "en"), (200, "fr"))


def network(directory):
    """Route a mel-band contrast through a complete encoder and cross attention."""
    import torch
    from transformers import WhisperForConditionalGeneration
    from whisper_fixture import checkpoint

    torch.set_num_threads(1)
    checkpoint(directory, mels=128)
    model = WhisperForConditionalGeneration.from_pretrained(directory, local_files_only=True, use_safetensors=True)
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.fill_(1.0 if name.endswith("layer_norm.weight") else 0.0)
        tone = torch.tensor([1., -1., 1., -1.] * 16)
        stop = torch.tensor([1., 1., -1., -1.] * 16)
        enc, dec = model.model.encoder, model.model.decoder
        # GELU(x) - GELU(-x) preserves the difference between bins 8 and 40.
        enc.conv1.weight[0, 8, 1] = 1
        enc.conv1.weight[0, 40, 1] = -1
        enc.conv1.weight[1] = -enc.conv1.weight[0]
        enc.conv2.weight[:, 0, 1] = tone
        enc.conv2.weight[:, 1, 1] = -tone
        enc.conv2.bias.copy_(stop)
        # Zero Q and K produce a uniform average over the actual audio frames.
        cross = dec.layers[0].encoder_attn
        cross.v_proj.weight.copy_(torch.eye(64))
        cross.out_proj.weight.copy_(20 * torch.outer(tone, tone) / 64)
        dec.embed_positions.weight.copy_(stop * 200)
        dec.embed_positions.weight[3].zero_()
        dec.embed_tokens.weight[400] = tone
        dec.embed_tokens.weight[401] = -tone
        dec.embed_tokens.weight[model.config.eos_token_id] = stop
    model.half().save_pretrained(directory)


def audio(out):
    import numpy as np

    manifest = out / "eval.jsonl"
    labels = out / "labels.jsonl"
    with manifest.open("x") as items, labels.open("x") as refs:
        for i, (frequency, language) in enumerate(TONES):
            n = 32000 + 1600 * i
            pcm = np.rint(12000 * np.sin(2 * np.pi * frequency * np.arange(n) / 16000 + i)).astype("<i2")
            name = f"{i}.wav"
            with wave.open(str(out / name), "wb") as wav:
                wav.setparams((1, 2, 16000, n, "NONE", "NONE"))
                wav.writeframes(pcm.tobytes())
            print(json.dumps(dict(request_id=f"c{i}", language=language, path=name)), file=items)
            ref = "test" if frequency == 200 else "w00401"
            print(json.dumps(dict(request_id=f"c{i}", reference=ref)), file=refs)
    return manifest, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct-python", type=Path, required=True)
    parser.add_argument("--fw-python", type=Path, required=True)
    parser.add_argument("--app", type=Path, default=ROOT / "app")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-fp32", action="store_true", help="also verify the two FP32 arithmetic paths")
    parser.add_argument("--online", action="store_true", help="also exercise both loopback services for 30 s each")
    parser.add_argument("--driver", choices=("threads", "asyncio"), default="threads")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    app = args.app.resolve()
    packages = app if (app / "core").is_dir() else app.parent
    sys.path[:0] = [str(ROOT / "tests"), str(app.parent / "tests"), str(ROOT / "tools"), str(packages)]
    from models.whisper.registry import register
    from whisper_eval.plan import emit, load, new_dir, records, require

    out = new_dir(args.output, app)
    network(out / "source")
    registration = register(out / "source", out / "models", ["en", "fr"])
    emit(out / "registration.json", registration)
    key = registration["model_id"]
    reg = out / "models" / key
    manifest, labels = audio(out)
    converted = out / "converted"
    av = sys.executable

    def cli(python, *tokens, allow_timing_miss=False):
        cmd = [python, "-IB", ROOT / "tools/whisper_bench.py", "--app", app, *tokens]
        rc = subprocess.run(cmd, check=False).returncode
        require(rc == 0 or (allow_timing_miss and rc == 2), f"benchmark {tokens[0]} failed ({rc})")

    flags = ("--registered", reg, "--expect-id", key)
    cli(args.ct_python, "convert", *flags, "--output", converted)
    modes = ["offline"]
    if args.cpu_fp32:
        modes.append("float32")
    if args.online:
        modes.append("online")
    for mode in modes:
        live = mode == "online"
        options = (("--lanes", "2", "--seconds", "30", "--driver", args.driver)
                   if live else ("--orders", "2"))
        if mode == "float32":
            options += ("--cpu-fp32", "--ascend-padding", "faster_whisper")
        dest = out / mode
        plan = dest / "plan"
        cli(av, "freeze", *flags, "--manifest", manifest, "--references", labels, "--corpus", "synthetic",
            "--converted", converted, "--max-delta-pp", "0", "--max-error-percent", "0",
            "--max-clip-percent", "0", *options, "--output", plan)
        for python, provider, model in ((args.fw_python, "faster-whisper", converted), (av, "ascendvox", reg)):
            arm = dest / provider
            cli(python, "run", "--provider", provider, "--device", "cpu", "--cpu-threads", "1",
                "--model", model, "--manifest", manifest, "--plan", plan, "--output", arm,
                allow_timing_miss=live)
            if not live:
                for j in range(2):
                    rows = records(arm / f"order-{j:03}.jsonl")
                    for row, (hz, _) in zip(rows, TONES, strict=True):
                        require(row["tokens"] == [400 if hz == 200 else 401], "wrong acoustic response")
        cli(av, "compare", "--plan", plan, "--baseline", dest / "faster-whisper", "--candidate",
            dest / "ascendvox", "--references", labels, "--output", dest / "result", allow_timing_miss=live)
        check = load(dest / "result/comparison.json")
        if mode == "float32":
            frozen = load(plan / "plan.json")["cpu_fp32"]
            binding = check["candidate"]["binding"]
            require(binding["expanded"] == frozen["expanded"]
                    and binding["arithmetic"] == "fp16_storage_float32_compute"
                    and check["baseline"]["binding"]["compute_type"] == binding["compute_type"] == "float32",
                    "CPU precision or expanded tensors changed")
        drift = check["drift"]
        require(check["scope"] == "cpu_reference" and not check["observed_ratios"]
                and check["quality"]["passes_frozen_limits"] and drift["paired_finals"] > 0
                and drift["different_text"] == drift["different_tokens"] == 0
                and all(not check[k]["failures"] and check[k]["quality"]["overall"]["wer"]["percent"] == 0
                        for k in ("baseline", "candidate")), "missing, mismatched or failed outputs")
        print(f'{mode}: {drift["paired_finals"]} matched acoustic outputs on CPU, issues={check["issues"]}')


if __name__ == "__main__":
    main()
