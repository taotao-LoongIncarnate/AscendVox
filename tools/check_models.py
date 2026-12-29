"""Test source, one assembled kit or a model installed from Python distributions."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
SPEECH = {"parakeet", "nemotron", "canary"}
SPEECH_COMMON = ["speech_orders", "speech_service", "nvidia_sdk", "fastconformer"]
# Only explicitly reviewed suites run. Real weights, a service, and accelerator
# benchmarks have their own opt-in commands. Each suite gets its own process.
STAGED = {
    "whisper": """
        service_clients cpu cpu_linear fc1_cpu language_pair online_features online_replay python_audio python_inference
        python_stream silero spectral stream_vad_cache whisper_boundaries whisper_endpoints whisper_tails
        acoustic bnb_weights ct2 encoder_attention lora mlx_weights mlx_npz display fixed_decoder greedy_steps
        online_callbacks online_sdk_deadlines python_subtitles torch_zip scored_decoder whisper_family
        whisper_sources legacy_tokenizer ggml
    """.split(),
    "cosyvoice2": """
        service_clients cv2 cv2_client cv2_dequant cv2_duplex cv2_encoder cv2_fetch cv2_frames cv2_gguf cv2_http
        cv2_import cv2_lifecycle cv2_mlx cv2_offline cv2_onset cv2_optimization cv2_optimize cv2_prepare
        cv2_quant cv2_streams cv2_telephony cv2_tuning cv2_voices json_console tts_metrics
    """.split(),
    "parakeet": [*SPEECH_COMMON, "parakeet_decoding", "parakeet_hf", "parakeet_longform"],
    "nemotron": [*SPEECH_COMMON, "parakeet_hf"],
    "canary": [*SPEECH_COMMON, "canary", "canary_longform"],
}
SOURCE = {
    "whisper": ["online_transport", "whisper_bench"],
    "cosyvoice2": """
        cv2_accept cv2_ascend cv2_asr cv2_bench_compare cv2_capacity cv2_cases cv2_client_package
        cv2_install cv2_inventory cv2_kit cv2_launch cv2_listen cv2_naturalness cv2_oci cv2_package
        cv2_parity cv2_prompts cv2_pronunciation cv2_prosody cv2_reference cv2_speaker cv2_text
        cv2_transactions cv2_triton cv2_upgrade cv2_weight_only
    """.split(),
    "parakeet": ["parakeet_bench", "parakeet_joint", "parakeet_service"],
    "nemotron": ["nemotron_stream"],
    "canary": [],
}


def installed_inputs(family):
    """Only test programs and fixtures. All inference code must come from the installation."""
    files = {"tools/check_models.py", *(f"tests/test_{name}.py" for name in STAGED[family])}
    if family == "whisper":
        files.update("""
            tests/check_mlx_q4.py tests/compare_mlx_weights.py tests/probe_whisper_endpoint_reuse.py
            tests/probe_whisper_tail_guard.py tests/probe_whisper_tail_reference.py tests/whisper_fixture.py
            tools/check_registered_loopback.py tools/test_registered.py tools/compare_whisper_streams.py
            tools/measure_whisper_stream.py
        """.split())
        files.update(f"tools/whisper_eval/{name}.py" for name in """
            __init__ competition display eager language long_form online operators placement plan precision
            probe resample review run score sdk_greedy sdk_stream splits tuning verify_text worker
        """.split())
    elif family == "cosyvoice2":
        files.add("tests/test_cv2_device.py")
    return sorted(files)


def installed_view(family, work, env):
    """Use an empty cwd, isolated interpreter and the installed runtime's real files."""
    command = [sys.executable, "-IB", "-m", "ascendvox", "doctor", family, "--files"]
    report = subprocess.run(command, cwd=work, env=env, text=True, stdout=subprocess.PIPE, timeout=60)
    if report.returncode:
        raise ValueError("check the selected installation and its model dependencies\n" + report.stdout)
    details = json.loads(report.stdout)["installation"]
    if family not in details["versions"]:
        raise ValueError("missing installed model: " + family)
    probe = ("from pathlib import Path\nimport ascendvox, sys\n"
             "p = Path(ascendvox.__file__).resolve().parent\n"
             "if not p.is_relative_to(Path(sys.prefix).resolve()): raise ValueError('use an isolated environment')\n"
             "print(p / '_runtime')")
    runtime = Path(subprocess.check_output([sys.executable, "-IBc", probe], cwd=work, env=env,
                                           text=True, timeout=60).strip()).resolve(strict=True)
    # Existing numerical tests understand --stage <directory>/app. A link
    # preserves the wheel bytes and lets the same tests run on all package types.
    (work / "app").symlink_to(runtime, target_is_directory=True)
    for name in installed_inputs(family):
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return details


def environment():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    return env


def preflight(family, stage, env):
    cwd = stage / "app" if stage is not None else ROOT
    command = [sys.executable, "-B", "-m", "ascendvox"]
    installed = subprocess.check_output([*command, "models"], env=env, cwd=cwd, text=True, timeout=60)
    names = [m["family"] for m in json.loads(installed)]
    allowed = SPEECH if family in SPEECH else {family}
    if family not in names or (stage is not None and not set(names) <= allowed):
        raise ValueError("unexpected providers in the selected package")
    report = subprocess.run([*command, "doctor", family], env=env, cwd=cwd, timeout=60,
                            text=True, stdout=subprocess.PIPE)
    if report.returncode:
        raise ValueError("install the selected model extra first\n" + report.stdout)
    if stage is not None:
        for model in STAGED:
            if (cwd / "models" / model).exists() != (model in names):
                raise ValueError("model files and providers disagree: " + model)


def run_suite(name, stage, env, root=ROOT, *, family):
    test = root / "tests" / ("test_" + name + ".py")
    args = [sys.executable, "-B", str(test)]
    if name in ("nvidia_sdk", "fastconformer"):
        args.extend(("--family", family))
    if stage is not None:
        args.extend(("--stage", str(stage / "app" if family in SPEECH else stage)))
    started = monotonic()
    try:
        result = subprocess.run(args, cwd=root, env=env, timeout=600,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        print("timeout: " + name, file=sys.stderr)
        return dict(suite=name, status="timeout")
    output = result.stdout.decode(errors="replace")
    cases = re.findall(r"^Ran (\d+) tests? in ", output, re.MULTILINE)
    skipped = re.findall(r"^OK \(skipped=(\d+)\)", output, re.MULTILINE)
    passed = result.returncode == 0 and len(cases) == 1 and int(cases[0]) > 0
    if not passed:
        print(output, file=sys.stderr)
    return dict(suite=name, status="ok" if passed else "failed", seconds=round(monotonic() - started, 3),
                tests=sum(map(int, cases)), skipped=sum(map(int, skipped)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("family", choices=sorted(STAGED))
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--stage", type=Path, help="assembled folder containing app/")
    target.add_argument("--installed", action="store_true", help="use the current environment's installed wheels")
    parser.add_argument("--inputs", action="store_true", help="list the independent test files for --installed")
    parser.add_argument("--list", action="store_true", help="list checks without dependencies")
    parser.add_argument("--only", nargs="+", metavar="SUITE", help="select named suites")
    args = parser.parse_args()
    if args.inputs:
        if not args.installed or args.list or args.only:
            parser.error("--inputs requires --installed without --list or --only")
        print("\n".join(installed_inputs(args.family)))
        return 0
    suites = STAGED[args.family] + ([] if args.stage or args.installed else SOURCE[args.family])
    if args.only:
        invalid = set(args.only) - set(suites)
        if invalid:
            parser.error("unknown suite(s) for this environment: " + ", ".join(sorted(invalid)))
        suites = [s for s in suites if s in args.only]
    if args.list:
        print("\n".join(suites))
        return 0
    stage = args.stage.resolve(strict=True) if args.stage is not None else None
    env = environment()
    results, installation = [], None
    with ExitStack() as stack:
        root = ROOT
        if args.installed:
            root = stage = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ascendvox-test-"))).resolve()
            installation = installed_view(args.family, root, env)
        else:
            preflight(args.family, stage, env)
        for name in suites:
            row = run_suite(name, stage, env, root, family=args.family)
            results.append(row)
            print(f"{name} {row['status']}", file=sys.stderr, flush=True)
    failed = [r["suite"] for r in results if r["status"] != "ok"]
    print(json.dumps(dict(family=args.family, staged=bool(args.stage), installation=installation,
                          failed=failed, suites=results,
                          tests=sum(r.get("tests", 0) for r in results),
                          skipped=sum(r.get("skipped", 0) for r in results)), indent=2))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
