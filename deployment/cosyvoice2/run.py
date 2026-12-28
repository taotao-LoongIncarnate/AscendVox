"""Run an AscendVox CosyVoice 2 service or produce a batch of WAVs."""
import argparse
from contextlib import closing, contextmanager
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import wave

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
ONLINE = (ROOT / "wheelhouse.py").is_file() and (ROOT / "runtime.sha256").is_file()
HOST = "127.0.0.1"
CPU_BACKENDS = ("cpu", "arm-cpu")
WHEEL_BACKENDS = ("native", "arm-cpu")
PROMPT = "Welcome. Your voice service is ready."
GRAPH_OPTIONS = """--profile graph --continuous --batch-wait-ms 1
--flow-graph-frames 224 320 448 832 1088 1792 --flow-encoder-graph
--flow-graph-precision fp16
--prefill-graph-lengths 14 15 16 17 18 19 20 21 22 23 24 25""".split()
GRAPH = ["--max-batch", "4", "--flow-batch-size", "2", *GRAPH_OPTIONS]
THROUGHPUT = ["--max-batch", "8", "--flow-batch-size", "4",
              "--precision", "bf16", "--fast-decode", *GRAPH_OPTIONS]
# Live session slots, initial speech hops and exact HiFT graph lengths.
# Whole sentence input keeps its independent first hop.
LIVE = {
    "duplex-2": (2, (12, 12, 18, 28), (24, 32, 44, 64)),
    "duplex-4": (4, (16, 12, 18, 28), (24, 32, 44, 64)),
    "duplex-6": (6, (22, 18, 28), (44, 64, 108, 208)),
    "duplex": (8, (32, 18, 28), (44, 64, 108, 208)),
    "duplex-10": (10, (40, 28, 36, 36), (64, 80, 108, 208)),
    "duplex-12": (12, (40, 28, 36, 36), (44, 64, 80, 108)),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def options():
    # The CLI remainder has its own options, including --mode and --model-dir.
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    backends = ("native", "installed", *CPU_BACKENDS)
    if not ONLINE:
        backends = ("docker", *backends)
    ap.add_argument("--backend", choices=backends, default=backends[0],
                    help=("" if ONLINE else "docker builds or loads the image, ") +
                         "native installs pinned ARM64 wheels, "
                         "installed uses a configured NPU Python, cpu uses a configured CPU Python, "
                         "arm-cpu runs on ARM64 with pinned wheels and no NPU")
    batch = ap.add_argument_group("offline synthesis")
    batch.add_argument("--batch", type=Path, metavar="JOBS.jsonl", action="append", dest="batch_files",
                       help="one WAV per row, repeat for more orders sharing the same model and voices")
    batch.add_argument("--output-dir", type=Path, help="new directory for report.json and audio/")
    batch.add_argument("--workers", type=int, help="batch workers (default follows the preset or measured plan)")
    batch.add_argument("--price-per-hour", type=float, help="machine cost in your own currency per hour")
    batch.add_argument("--reuse-speech-tokens", action="store_true",
                       help="share compatible seeded speech tokens within one order")
    batch.add_argument("--eos-retries", type=int, choices=range(4), default=0,
                       help="retry rows missing EOS with a fresh seed")
    ap.add_argument("--state", type=Path, default=Path.home() / ".local/share/ascendvox/cv2",
                    help="private working directory outside the kit")
    ap.add_argument("--model", type=Path, help="local model directory (default STATE/model)")
    ap.add_argument("--import-weights", type=Path, help="local derived export to restore over --model before launch")
    ap.add_argument("--base-id", help="expected training base for --import-weights (default official CosyVoice2-0.5B)")
    ap.add_argument("--input-id", help="require a previously verified import identity")
    ap.add_argument("--component", choices=("llm", "flow", "hift", "hifigan"), help="role of a single native checkpoint")
    ap.add_argument("--gguf-base-bias", action="store_true", help="use the official bias for a reviewed partial GGUF")
    ap.add_argument("--weights-sha256", help="trusted weights digest for a custom compatible MLX export")
    ap.add_argument("--download", action="store_true", help="fetch or verify the pinned official snapshot")
    ap.add_argument("--source", choices=("auto", "huggingface", "modelscope"), default="auto")
    if ONLINE:
        ap.add_argument("--wheel-source", choices=("auto", "pypi", "china"),
                        help="ARM64 dependency index (default china with modelscope, otherwise auto)")
        ap.add_argument("--wheel-dir", type=Path, help="pre-downloaded ARM64 wheels, no index requests")
    sources = ap.add_mutually_exclusive_group()
    sources.add_argument("--reference", type=Path, help="one authorised 16–192 kHz voice recording")
    sources.add_argument("--voices", type=Path, help="directory of voices.json or voices.safetensors")
    sources.add_argument("--model-speaker", help="trained SFT speaker stored in the local model")
    sources.add_argument("--optimization", type=Path, help="selected result from --cli optimize")
    ap.add_argument("--optimization-sha256", help="trusted digest of optimization.json")
    ap.add_argument("--tune-for", metavar="west-africa|order|REQUESTS.jsonl",
                    help="measure the matching workload on this device before running")
    ap.add_argument("--tune-workers", type=int, metavar="N", help="concurrent tuning requests (default up to 4 on Ascend)")
    ap.add_argument("--tune-int8", action="store_true", help="also fit and compare W8A8 on Ascend")
    ap.add_argument("--lexicon", type=Path, help="reviewed pronunciations for complete texts and explicit en/zh text streams")
    ap.add_argument("--lexicon-sha256", help="trusted digest of the pronunciation dictionary")
    ap.add_argument("--transcript-file", type=Path, help="UTF-8 transcript for --reference")
    ap.add_argument("--voice-pack-sha256")
    ap.add_argument("--voice", help="registered voice for the first reply (default first available)")
    ap.add_argument("--first-request", type=Path, help="private JSON request for the first WAV, matching POST /v1/tts")
    ap.add_argument("--token-file", type=Path, help="existing Bearer file (default create/reuse STATE/token)")
    ap.add_argument("--image", type=Path, help="optional prebuilt image release directory for Docker")
    ap.add_argument("--card", type=int, default=0, help="physical Docker card or local logical device index")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--preset", choices=("standard", "quality", "balanced", "fast", "throughput", "playback", *LIVE),
                    default="standard",
                    help="playback adds first-chunk audio for eight whole-text slots. "
                         "Use duplex or duplex-N for live text streams.")
    ap.add_argument("--startup-timeout", type=int, default=900, help="time to wait for service readiness in seconds")
    ap.add_argument("--no-studio", action="store_true")
    ap.add_argument("--cosyvoice-api", action="store_true",
                    help="accept upstream inference forms and WAVs. Omit voice inputs to choose the first WAV in Studio")
    ap.add_argument("--npu-prompts", action="store_true",
                    help="accelerate uploaded WAVs with the official speech tokenizer and supported speaker encoder on Ascend")
    ap.add_argument("--trim-leading-ms", type=int, default=0,
                    help="maximum initial quiet audio to remove per utterance (0..2000 ms, off by default)")
    ap.add_argument("--once", action="store_true", help="stop after the first verified WAV")
    ap.add_argument("--diagnose", action="store_true", help="check local launch prerequisites without starting or installing")
    ap.add_argument("--prepare-only", action="store_true", help="prepare model and local wheels without starting")
    ap.add_argument("--cli", nargs=argparse.REMAINDER, metavar="SUBCOMMAND",
                    help="run a local tool in the same Python environment, e.g. --cli batch --help")
    args = ap.parse_args()
    args.batch = args.batch_files[0] if args.batch_files else None
    args.batch_ranges = []
    if args.batch is not None:
        if not args.output_dir:
            ap.error("Choose a new --output-dir for --batch")
        if (args.cli is not None or args.once or args.prepare_only or args.diagnose or args.first_request
                or args.token_file or args.cosyvoice_api or args.npu_prompts
                or args.preset == "playback" or args.preset in LIVE):
            ap.error("Run --batch separately from live service, setup and CLI commands")
        if args.workers is not None and not 1 <= args.workers <= 32:
            ap.error("--workers must be between 1 and 32")
        if args.workers is not None and (args.tune_for or args.optimization):
            ap.error("The plan sets batch workers. Set --tune-workers when measuring instead.")
        if args.price_per_hour is not None and not 0 <= args.price_per_hour <= sys.float_info.max:
            ap.error("--price-per-hour must be finite and nonnegative")
    elif (args.output_dir or args.workers is not None or args.price_per_hour is not None
          or args.reuse_speech_tokens or args.eos_retries):
        ap.error("Batch options require --batch JOBS.jsonl")
    if args.import_weights:
        if args.cli is not None or args.model_speaker:
            ap.error("Use --import-weights with a reference, a voice directory or --prepare-only.")
        if not args.import_weights.expanduser().exists():
            ap.error("The local path for --import-weights is missing.")
    elif any((args.base_id, args.input_id, args.component, args.gguf_base_bias, args.weights_sha256)):
        ap.error("Use model import options with --import-weights.")
    if args.tune_workers is not None and not 1 <= args.tune_workers <= 32:
        ap.error("--tune-workers must be between 1 and 32")
    if (args.tune_workers or args.tune_int8) and not args.tune_for:
        ap.error("--tune-workers and --tune-int8 require --tune-for")
    if args.tune_for is not None:
        if args.tune_for == "order" and args.batch is None:
            ap.error("--tune-for order needs a batch JSONL")
        if not args.tune_for or not any((args.reference, args.voices, args.model_speaker)):
            ap.error("--tune-for requires --reference, --voices or --model-speaker")
        if (args.preset != "standard" or args.prepare_only or args.cli is not None or args.trim_leading_ms
                or args.npu_prompts or args.optimization_sha256):
            ap.error("Use --tune-for without preset, plan, engine overrides, --prepare-only or --cli")
        if args.tune_int8 and args.backend in CPU_BACKENDS:
            ap.error("--tune-int8 requires Ascend")
    if not 0 <= args.trim_leading_ms <= 2000:
        ap.error("--trim-leading-ms must be between 0 and 2000")
    if args.trim_leading_ms and args.optimization:
        ap.error("omit --trim-leading-ms with a saved optimization")
    if ONLINE:
        if args.model is None and args.cli is None:
            args.download = True
        if args.wheel_source is None:
            args.wheel_source = "china" if args.source == "modelscope" else "auto"
    return args


def check_runtime():
    require((RUNTIME / "deploy.sh").is_file(), "Run this file from an extracted kit with runtime/ beside it.")
    identity = (ROOT / "runtime.sha256").read_text("ascii").strip()
    subprocess.run([sys.executable, "-IBS", RUNTIME / "verify.py", "--expect", identity],
                   check=True, stdout=subprocess.DEVNULL)
    return identity


def prepare_model(args, state):
    model = args.model.resolve() if args.model else state / "model"
    if args.download:
        action = "Verifying" if model.exists() else "Downloading and verifying"
        print(f"{action} CosyVoice2-0.5B...", flush=True)
        subprocess.run([sys.executable, "-I", "-B", "-S", RUNTIME / "app/tools/cv2_fetch.py",
                        "fetch", "--source", args.source, "--model-dir", model], check=True)
    require(model.is_dir(), "Supply --model DIR, or use --download to get CosyVoice2-0.5B.")
    return model


def import_weights(args, state, base, site):
    """Pin a derived export to its base, and reuse only a verified conversion."""
    if str(RUNTIME / "app") not in sys.path:
        sys.path.insert(0, str(RUNTIME / "app"))
    from tools.cv2_fetch import MODEL_ID

    # The converter is CPU only, including on an Ascend or Docker host.
    env = local_environment(args, site)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    def inspect(*options):
        result = subprocess.run([sys.executable, "-PB", "-m", "tools.cv2_prepare", *options],
                                cwd=RUNTIME / "app", env=env, stdout=subprocess.PIPE)
        require(not result.returncode, "Model preparation failed. See the importer hint above.")
        return json.loads(result.stdout)

    options = ["--source", args.import_weights.expanduser().absolute(),
               "--model-dir", base, "--base-id", args.base_id or MODEL_ID]
    if args.gguf_base_bias:
        options.append("--gguf-base-bias")
    for flag, value in (("--component", args.component), ("--weights-sha256", args.weights_sha256)):
        if value:
            options.extend((flag, value))
    pin = ["--input-id", args.input_id] if args.input_id else []
    probe = inspect(*options, *pin)
    require(probe.get("input_id") and probe["status"] == "identified", "Could not identify this derived model.")
    print(f"Identified {probe['format']} ({', '.join(probe['components'])}). Input ID {probe['input_id']}.", flush=True)
    # Keep the training base, component role and any bias inheritance in
    # the cache key. A second launch verifies the full derived inventory.
    key = hashlib.sha256(json.dumps(probe, sort_keys=True).encode()).hexdigest()
    folder = state / ("import-" + key)
    if folder.exists():
        require(folder.is_dir() and not folder.is_symlink(), "Invalid import directory.")
        report = json.loads((folder / "receipt.json").read_bytes())
        require(report["input_id"] == probe["input_id"] and report["base"] == probe["base"]
                and report["validation"] == "components_reloaded", "Unexpected model import receipt.")
        inspect("--source", folder / "model", "--input-id", report["model_id"])
        action = "Reusing"
    else:
        print("Restoring weights and checking the model on CPU...", flush=True)
        with tempfile.TemporaryDirectory(dir=state) as tmp:
            target = Path(tmp) / "result"
            target.mkdir(mode=0o700)
            report = inspect(*options, "--input-id", probe["input_id"], "--output", target / "model")
            require(report["validation"] == "components_reloaded" and report["status"] == "published",
                    "Imported weights were not verified.")
            (target / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            target.rename(folder)
        action = "Prepared"
    print(f"{action} {report['model_id']}. Launch directly with --model {shlex.quote(str(folder / 'model'))}", flush=True)
    return folder / "model"


def prepare_site(state, args):
    lock = RUNTIME / "wheels.sha256"
    target = state / ("site-" + hashlib.sha256(lock.read_bytes()).hexdigest()[:16])
    if target.exists():
        require(target.is_dir() and not target.is_symlink() and
                (target / ".complete").read_bytes() == lock.read_bytes(), "Incomplete native dependencies.")
        return target
    sys.path.insert(0, str(ROOT))
    wheels = RUNTIME / "wheels"
    if ONLINE:
        from wheelhouse import prepare
        print("Checking ARM64 wheels in the local directory..." if args.wheel_dir else
              f"Preparing pinned ARM64 wheels ({args.wheel_source})...", flush=True)
        wheels = prepare(lock, state, args.wheel_source, args.wheel_dir)
    require(wheels.is_dir(), "Native installation needs the full kit with wheels.")
    print("Installing local ARM64 wheels into the private state directory...", flush=True)
    with tempfile.TemporaryDirectory(dir=state) as tmp:
        dest = Path(tmp) / "site"
        from arm_wheels import install
        install(wheels, dest)
        (dest / ".complete").write_bytes(lock.read_bytes())
        dest.rename(target)
    return target


def credentials(args, state):
    token = args.token_file.resolve(strict=True) if args.token_file else state / "token"
    if not args.token_file and not token.exists():
        with token.open("x", encoding="ascii") as out:
            out.write(secrets.token_hex(32) + "\n")
    require(token.is_file() and not token.is_symlink() and token.stat().st_size <= 4096,
            "Provide a local token file up to 4096 bytes.")
    value = token.read_bytes().strip()
    require(value and all(33 <= c <= 126 for c in value), "The token must be printable ASCII without spaces.")
    return token


def check_recording(path):
    require(path.is_file(), "The reference recording is missing.")
    # Catch telephone-rate PCM before a large download. libsndfile also
    # supports formats that the standard library WAV reader cannot inspect.
    try:
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            require(16000 <= rate <= 192000,
                    "Use an original recording of at least 16 kHz. 8 kHz is for telephone output.")
            require(rate // 10 <= wav.getnframes() <= rate * 30,
                    "The reference must be 0.1–30 seconds long. Try 3–10 seconds of clear speech.")
    except (wave.Error, EOFError):
        pass


def start_with_uploads(args):
    if args.reference or args.voices or args.optimization or args.model_speaker:
        return False
    require(args.cosyvoice_api,
            "Choose --reference AUDIO, --voices DIR, --model-speaker NAME, --optimization DIR or --cosyvoice-api.")
    require(not any((args.voice, args.voice_pack_sha256, args.first_request, args.transcript_file, args.once)),
            "To save a first reply, supply a voice at launch. For uploads alone omit all first reply and voice options.")
    return True


def prepare_voice(args, temp):
    if start_with_uploads(args) or args.model_speaker:
        # A private empty mount also supports a standalone Docker lexicon.
        return temp, None
    if args.optimization:
        require(not args.voice_pack_sha256 and not args.transcript_file and args.preset == "standard",
                "A measured plan supplies the settings and voices. Omit preset and voice overrides.")
        return args.optimization.resolve(strict=True), "optimization.json"
    if args.reference:
        require(not args.voice_pack_sha256, "Use --voice-pack-sha256 with a voice pack.")
        ref = args.reference.resolve(strict=True)
        require(ref.is_file(), "Provide a readable recording.")
        transcript = args.transcript_file.read_text("utf-8-sig").strip() if args.transcript_file else ""
        folder = temp / "voices"
        folder.mkdir()
        shutil.copyfile(ref, folder / "prompt.wav")
        entry = {"prompt_wav": "prompt.wav", "prompt_text": transcript}
        (folder / "voices.json").write_text(json.dumps({args.voice or "demo": entry}), "utf-8")
        return folder, "voices.json"
    require(args.voices and not args.transcript_file, "Choose --reference AUDIO or --voices DIR.")
    folder = args.voices.resolve(strict=True)
    files = [name for name in ("voices.json", "voices.safetensors") if (folder / name).is_file()]
    require(len(files) == 1, "Supply exactly one voices.json or voices.safetensors in the voices directory.")
    require(bool(args.voice_pack_sha256) == (files[0] == "voices.safetensors"),
            "Only voice packs require --voice-pack-sha256 with a trusted digest.")
    if args.voice_pack_sha256:
        if str(RUNTIME / "app") not in sys.path:
            sys.path.insert(0, str(RUNTIME / "app"))
        from models.cosyvoice2.voice_pack import check_frontend
        check_frontend(folder / files[0], args.voice_pack_sha256)
    return folder, files[0]


def measured_options(args, folder):
    # Restore only the launch settings. The engine independently recomputes the
    # winner, validates the target and restores the measured graphs and prompts.
    def pinned(name, pin):
        path = folder / name
        require(path.is_file() and path.stat().st_size <= 256 << 10, f"Invalid {name}.")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == pin, f"Unexpected {name} digest.")
        return json.loads(data)

    report = pinned("optimization.json", args.optimization_sha256)
    require(isinstance(report, dict) and report.get("status") == "selected",
            "The optimization did not select a configuration.")
    plan = pinned("tuning.json", report.get("tuning_sha256"))
    try:
        policy = plan["policy"]
        workers = policy["workers"]
        dtype = report["target"]["precision"]
        base = report["npu_base_format"]
        online = policy["stream"]
    except (KeyError, TypeError):
        raise ValueError("Incomplete optimization or tuning report.") from None
    require(online is (args.batch is None), "Match the plan to the job. Use offline plans with --batch only.")
    require(type(workers) is int and 1 <= workers <= 32 and dtype in ("bf16", "fp16", "fp32")
            and type(base) is bool, "Invalid measured concurrency, precision or device format.")
    options = ["--optimization-sha256", args.optimization_sha256, "--precision", dtype,
               "--workers" if args.batch else "--concurrency", str(workers)]
    if base:
        options.append("--npu-base-format")
    return options


def pronunciation_options(args, folder):
    if not args.lexicon:
        return []
    path = args.lexicon.resolve(strict=True)
    require(path.is_file() and path.stat().st_size <= 1 << 20 and
            hashlib.sha256(path.read_bytes()).hexdigest() == args.lexicon_sha256,
            "Check the pronunciation dictionary and its digest.")
    opts = ["--lexicon-sha256", args.lexicon_sha256]
    if args.backend != "docker":
        return ["--lexicon", path, *opts]
    # Docker mounts exactly one read-only directory for voice inputs.
    if not args.optimization and (args.reference or args.model_speaker or start_with_uploads(args)):
        shutil.copyfile(path, folder / "lexicon.json")
    else:
        require(path == folder / "lexicon.json", "For Docker put lexicon.json beside the voice registry or plan.")
    return opts


def local_environment(args, site):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
               PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1")
    if args.backend in CPU_BACKENDS:
        # Keep single-utterance reference inference responsive on small VMs.
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    if args.backend == "arm-cpu":
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    if site:
        libs = [str(site / item) for item in ("torch/lib", "torch.libs", "torch_npu/lib", "scipy.libs")]
        for key, paths in (("LD_LIBRARY_PATH", libs), ("PYTHONPATH", [str(site)])):
            env[key] = os.pathsep.join(paths + ([env[key]] if env.get(key) else []))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(RUNTIME / "app"), env.get("PYTHONPATH"))))
    return env


def with_cann(cmd, args):
    # A preconfigured Python may live in a provider container. Leave that
    # environment alone. Only auto-activate a standard native host installation.
    if args.backend == "native" and not os.environ.get("ASCEND_HOME_PATH"):
        setup = Path("/usr/local/Ascend/ascend-toolkit/set_env.sh")
        if setup.is_file():
            return ["bash", "-c", 'set -e; source "$1"; shift; exec "$@"', "ascendvox", setup, *cmd]
    return cmd


def local_tool(args, site):
    require(args.backend != "docker", "Choose --backend native, installed, arm-cpu or cpu for --cli.")
    require(args.cli, "Pass a subcommand after --cli.")
    require(not any((args.model, args.download, args.reference, args.voices, args.voice, args.model_speaker,
                     args.first_request,
                     args.voice_pack_sha256, args.transcript_file, args.image, args.token_file, args.optimization,
                     args.optimization_sha256, args.lexicon, args.lexicon_sha256,
                     args.prepare_only, args.once, args.preset != "standard", args.card, args.cosyvoice_api,
                     args.npu_prompts, args.trim_leading_ms)),
            "Put all model, voice and device options after --cli SUBCOMMAND.")
    action, *tail = args.cli
    if action in ("inspect", "speak", "batch"):
        module = "sdk.cosyvoice2"
        tail.insert(0, action)
    else:
        require(action in ("prepare", "voices", "optimize", "calibrate", "tune"),
                "Choose inspect, speak, batch, prepare, voices, optimize, calibrate or tune.")
        module = "tools.cv2_" + action
    env = local_environment(args, site)
    cmd = with_cann([sys.executable, "-PB", "-m", module, *tail], args)
    sys.exit(subprocess.call(cmd, env=env))


def docker_package(args, identity):
    companion = ROOT / "image"
    have_archive = (companion / "ascendvox-cosyvoice2-arm64.tar").is_file()
    package = args.image.resolve() if args.image else (companion if have_archive else RUNTIME)
    if package != RUNTIME:
        info = json.loads((package / "image.json").read_bytes())
        require(info.get("release") == identity, "Image and runtime releases differ.")
        if (companion / "SHA256SUMS").is_file():
            require((package / "SHA256SUMS").read_bytes() == (companion / "SHA256SUMS").read_bytes(),
                    "The image does not match the companion release.")
        # Reuse the runtime's trusted launcher. It verifies all image files,
        # including the large archive, before reaching Docker.
        for name in ("deploy.sh", "verify.py"):
            require((package / name).read_bytes() == (RUNTIME / name).read_bytes(),
                    "Unexpected launcher in the image directory.")
    return package


def tuning_workload(args, path):
    """Use the installed optimizer's request schema before allocating any device."""
    if str(RUNTIME / "app") not in sys.path:
        sys.path.insert(0, str(RUNTIME / "app"))
    from tools.cv2_tune import MAX_ROWS, _requests, read_regular

    if args.tune_for == "order":
        from tools.cv2_tune import sample_orders
        size = max(8, 2 * (args.tune_workers or 4))
        voice = (args.voice or "demo") if args.reference else args.model_speaker
        examples = sample_orders(args.batch, size, voice=voice)
        with path.open("x", encoding="utf-8") as f:
            for row in examples:
                print(json.dumps(row, ensure_ascii=False), file=f)
    elif args.tune_for == "west-africa":
        voice = args.model_speaker or args.voice or ("demo" if args.reference else None)
        require(voice, "Choose a registered --voice for the built-in workload.")
        prompts = (
            (1111, "The driver is in Accra."),
            (1241, "Your parcel arrived in Lagos."),
            (1288, "Amina, please check your order."),
            (1659, "Call again at eleven."),
            (2723, "Please meet Ama outside the hospital in Accra."),
            (729, "Your balance is twenty five cedis."),
            (1721, "The driver is on the way to Abuja."),
            (444, "Press one for English and two to repeat."),
        )
        mode = "sft" if args.model_speaker else "cross_lingual"
        with path.open("x", encoding="utf-8") as f:
            for seed, text in prompts:
                print(json.dumps(dict(voice=voice, text=text, seed=seed, mode=mode,
                                      text_language="en", stream=args.batch is None)), file=f)
    else:
        path.write_bytes(read_regular(args.tune_for, MAX_ROWS * 65538))
    rows = _requests(path)
    require(rows[0]["stream"] is (args.batch is None),
            "Use stream=true for online tuning and stream=false with --batch.")
    workers = args.tune_workers or min(len(rows), 1 if args.backend in CPU_BACKENDS else 4)
    require(workers <= len(rows), "Provide at least one tuning request per worker.")
    return len(rows), workers


def stage_registry(folder, name, inputs):
    """Mount only the selected prompts alongside Docker's measurement inputs."""
    from models.cosyvoice2.voice_pack import MAX_BYTES, _read_regular
    from tools.cv2_voices import _manifest

    if name == "voices.safetensors":
        (inputs / name).write_bytes(_read_regular(folder / name, MAX_BYTES, private=True))
    elif name == "voices.json":
        manifest = json.loads(_read_regular(folder / name, 1 << 20))
        for index, (voice, _, source) in enumerate(_manifest(folder / name)):
            target = inputs / f"prompt-{index}{source.suffix}"
            target.write_bytes(_read_regular(source, 64 << 20))
            manifest[voice]["prompt_wav"] = target.name
        (inputs / name).write_text(json.dumps(manifest, ensure_ascii=False), "utf-8")


def tune(args, identity, model, voices, site, state, inputs, workload):
    folder, name = voices
    count, workers = workload
    cpu = args.backend in CPU_BACKENDS
    options = ["--workers", str(workers), "--warmup", "1", "--repeat", "2", "--buffer-ms", "120",
               "--precision", "fp32" if cpu else "bf16"]
    if not cpu:
        options += ["--npu-base-format", "--quick", "--graph-reference", "--allow-approximate"]
        if args.tune_int8:
            options += ["--fit-w8a8", "bf16"]
    if args.voice_pack_sha256:
        options += ["--voice-pack-sha256", args.voice_pack_sha256]
    parent = Path(tempfile.mkdtemp(dir=state, prefix="search-"))
    result = parent / "optimized"
    if args.backend == "docker":
        stage_registry(folder, name, inputs)
        if args.lexicon:
            shutil.copyfile(args.lexicon, inputs / "lexicon.json")
            options += ["--lexicon-sha256", args.lexicon_sha256]
        package = docker_package(args, identity)
        cmd = ["bash", package / "deploy.sh", "optimize", model, inputs, parent, str(args.card), "--", *options]
        env = os.environ.copy()
    else:
        require(not args.image, "Use --image with --backend docker.")
        if name:
            options += ["--voices" if name == "voices.json" else "--voice-pack", folder / name]
        options += pronunciation_options(args, folder)
        device = "cpu" if cpu else f"npu:{args.card}"
        cmd = [sys.executable, "-PB", "-m", "tools.cv2_optimize", "--source", model, "--device", device,
               "--requests", inputs / "requests.jsonl", "--output", result, *options]
        env = local_environment(args, site)
    mode = "offline" if args.batch else "streaming"
    print(f"Measuring {count} {mode} requests at concurrency {workers}. Results in {parent}", flush=True)
    run = subprocess.run(with_cann(cmd, args), env=env, stdout=subprocess.PIPE)
    require(run.returncode in (0, 1), "Optimization failed. Check the reported stage and model inputs.")
    try:
        receipt = json.loads(next(line for line in reversed(run.stdout.splitlines()) if line.startswith(b'{"')))
        pin = receipt["sha256"]
    except (StopIteration, ValueError, TypeError, KeyError):
        raise RuntimeError("The optimizer did not return a receipt. Check the launch log.") from None
    require(run.returncode == 0 and receipt.get("status") == "selected",
            f"No configuration passed. Review {result / 'tuning.json'} before changing concurrency or workload.")
    args.optimization, args.optimization_sha256 = result, pin
    args.voice_pack_sha256 = None
    measured_options(args, result)
    if args.backend == "docker" and args.lexicon:
        args.lexicon = result / "lexicon.json"
        shutil.copyfile(inputs / "lexicon.json", args.lexicon)
    print(f"Measured plan selected. Reuse with --optimization {shlex.quote(str(result))} "
          f"--optimization-sha256 {pin}", flush=True)
    return result, "optimization.json"


def combine_batches(args, folder):
    """Keep global WAV numbers while recording the first row of each input."""
    if len(args.batch_files) < 2:
        return
    merged = folder / "all-orders.jsonl"
    start = 0
    with merged.open("xb") as target:
        for number, path in enumerate(args.batch_files, 1):
            lines, ends = 0, True
            with path.open("rb") as source:
                while block := source.read(1 << 20):
                    target.write(block)
                    lines += block.count(b"\n")
                    ends = block.endswith(b"\n")
            if not ends:
                target.write(b"\n")
                lines += 1
            require(lines, "Provide a nonempty batch JSONL.")
            args.batch_ranges.append(dict(batch=number, first_index=start, rows=lines))
            start += lines
    args.batch = merged


def batch_options(args, opts):
    """Use the measured worker count or size a cold batch from the chosen preset."""
    if not args.optimization:
        default = {"throughput": 12, "standard": 1}.get(args.preset, 4)
        opts += ["--workers", str(args.workers or default)]
    if args.price_per_hour is not None:
        opts += ["--price-per-hour", str(args.price_per_hour)]
    if args.eos_retries:
        opts += ["--eos-retries", str(args.eos_retries)]
    if args.reuse_speech_tokens:
        opts.append("--reuse-speech-tokens")


def batch_summary(out, report, elapsed, ranges=()):
    if str(RUNTIME / "app") not in sys.path:
        sys.path.insert(0, str(RUNTIME / "app"))
    from offline.tts_order import batch_summary as render
    render(out, report, elapsed, ranges, template=ROOT / "ORDER.html")


def generate(cmd, env, args, started):
    """Publish the original indexed SDK receipt even when only some rows succeed."""
    out = args.output_dir
    out.mkdir(mode=0o700)
    print(f"Writing batch to {out}", flush=True)
    run = subprocess.run(with_cann(cmd, args), env=env, stdout=subprocess.PIPE)
    elapsed = time.monotonic() - started
    for line in reversed(run.stdout.splitlines()):
        if not line.startswith(b"{"):
            continue
        try:
            report = json.loads(line)
        except ValueError:
            continue
        if report.get("schema") != "tts-offline-v1":
            continue
        with (out / "report.json").open("xb") as f:
            f.write(line + b"\n")
        batch_summary(out, report, elapsed, args.batch_ranges)
        print(f"{report['completed']}/{report['scheduled']} completed in {report['wall_s']:.2f} s, "
              f"{elapsed:.2f} s including setup. {report['audio_s']:.2f} s of audio. "
              f"Open {out / 'index.html'}.", flush=True)
        if report["failed"] or run.returncode:
            raise RuntimeError("Some batch requests failed. Keep completed WAVs and retry only the failed rows.")
        return
    raise RuntimeError(f"No batch report. Check model inputs and runtime errors (exit {run.returncode}).")


def command(args, identity, model, voices, token, site):
    folder, name = voices
    opts = [] if args.batch or args.no_studio else ["--studio"]
    if args.cosyvoice_api:
        opts.append("--cosyvoice-api")
    if args.npu_prompts:
        require(args.cosyvoice_api and args.backend not in CPU_BACKENDS and not args.optimization,
                "Use --npu-prompts with --cosyvoice-api on Ascend without a saved optimization.")
        opts.append("--npu-prompts")
    if args.trim_leading_ms:
        opts += ["--trim-leading-ms", str(args.trim_leading_ms)]
    if args.voice_pack_sha256:
        opts += ["--voice-pack-sha256", args.voice_pack_sha256]
    opts += pronunciation_options(args, folder)
    if args.optimization:
        opts += measured_options(args, folder)
    elif args.backend not in CPU_BACKENDS:
        opts.append("--npu-base-format")
    if args.preset != "standard":
        require(args.backend not in CPU_BACKENDS, "Graph presets require Ascend.")
        first_hop = 28 if args.preset == "playback" else 22
        live, hops, frames = LIVE.get(args.preset, (0, (), (2 * first_hop, 108, 208)))
        fast = live > 0 or args.preset in ("throughput", "playback")
        opts += THROUGHPUT if fast else GRAPH
        if args.batch and args.preset == "throughput":
            opts.append("--offline-pipeline")
        if not args.batch:
            # The voice graph sizes match the streaming hops plus eight overlap
            # frames. Offline sentences finish in one pass at their real lengths.
            width = live + 1 if live else (8 if fast else 4)
            opts += ["--concurrency", str(width), "--first-hop", str(first_hop), "--hift-graph-frames", *map(str, frames)]
            if live:
                opts += ["--duplex-first-hop", str(hops[0]), "--duplex-hops", *map(str, hops[1:])]
        if args.preset == "balanced":
            opts += ["--flow-steps", "6", "--flow-schedule", "fitted"]
        elif fast or args.preset == "fast":
            opts += ["--flow-steps", "4", "--flow-schedule", "multistep"]
    if args.batch:
        batch_options(args, opts)
    if args.backend == "docker":
        package = docker_package(args, identity)
        cmd = ["bash", package / "deploy.sh"]
        if args.batch:
            cmd += ["batch", model, folder, args.output_dir, args.batch, str(args.card)]
        else:
            cmd += ["up", model, folder, token, str(args.card), str(args.port)]
        return cmd + ["--", *opts], os.environ.copy()
    require(not args.image, "Use --image with --backend docker.")
    env = local_environment(args, site)
    device = "cpu" if args.backend in CPU_BACKENDS else f"npu:{args.card}"
    if name is None:
        voice_opt = []
    elif args.optimization:
        voice_opt = ["--optimization", folder]
    else:
        voice_opt = ["--voices" if name == "voices.json" else "--voice-pack", folder / name]
    action = "batch" if args.batch else "serve"
    if args.batch:
        opts += ["--requests", args.batch, "--output-dir", args.output_dir / "audio"]
    else:
        opts += ["--host", HOST, "--port", str(args.port), "--token-file", token]
    return [sys.executable, "-PB", "-m", "sdk.cosyvoice2", action, "--model-dir", model,
            *voice_opt, "--device", device, *opts], env


def wait_ready(child, port, token, timeout):
    deadline = time.monotonic() + timeout
    while child.poll() is None and time.monotonic() < deadline:
        try:
            with closing(http.client.HTTPConnection(HOST, port, timeout=3)) as conn:
                conn.request("GET", "/health", headers={"Authorization": "Bearer " + token.read_text("ascii").strip()})
                reply = conn.getresponse()
                if reply.status == 200 and json.loads(reply.read(1024)) == {"status": "ready", "sample_rate": 24000}:
                    return
                require(reply.status != 401, "Authentication failed. Check the service and token file.")
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(.4)
    if child.poll() is not None:
        raise RuntimeError(f"Service exited during startup ({child.returncode}). See the preceding error.")
    raise TimeoutError("Startup timed out. Check the device, model and --startup-timeout.")


def first_request(args):
    """Validate the same schema as an HTTP call, before any model download."""
    if args.first_request is None:
        return None
    if str(RUNTIME / "app") not in sys.path:
        sys.path.insert(0, str(RUNTIME / "app"))
    from models.cosyvoice2.requests import decode_request, validate_request

    path = args.first_request
    require(path.is_file() and path.stat().st_size <= 65536, "Use one local JSON request up to 64 KiB.")
    request = decode_request(path.read_bytes())
    require(type(request) is dict, "Expected one /v1/tts JSON request.")
    voice = request.get("voice")
    require(not args.voice or args.voice == voice, "Select the same voice for launch and the first request.")
    require(not args.model_speaker or (voice == args.model_speaker and request.get("mode") == "sft"),
            "Use sft mode and the selected model speaker.")
    result = validate_request(request, [voice])
    if not result["instruct_text"]:
        result.pop("instruct_text")
    return result


def first_reply(args, token, state, request=None):
    if str(RUNTIME / "app") not in sys.path:
        sys.path.insert(0, str(RUNTIME / "app"))
    from sdk import open_tts_client
    from sdk.tts_client import TTSClientError
    with closing(http.client.HTTPConnection(HOST, args.port, timeout=5)) as conn:
        conn.request("GET", "/v1/voices", headers={"Authorization": "Bearer " + token.read_text("ascii").strip()})
        reply = conn.getresponse()
        require(reply.status == 200, "Cannot list registered voices.")
        voices = json.loads(reply.read())["voices"]
    if request is None:
        voice = args.model_speaker or args.voice or ("demo" if args.reference else next(iter(voices), None))
        request = dict(text=PROMPT, voice=voice, mode="sft" if args.model_speaker else "cross_lingual",
                       seed=1111, text_language="en")
    require(request["voice"] in voices, "Select a registered voice for the first reply.")
    client = open_tts_client(f"http://{HOST}:{args.port}", token_file=token)
    path = state / ("first-" + secrets.token_hex(5) + ".wav")
    try:
        frames = client.save_wav(path=path, **request)
    except TTSClientError as error:
        raise RuntimeError(f"The first synthesis failed ({error}). Check the service output.") from None
    with wave.open(str(path), "rb") as wav:
        require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) ==
                (1, 2, 24000, frames) and frames and any(wav.readframes(frames)), "Invalid first audio.")
    print(f"First reply: {path} ({frames / 24000:.2f} s, mono, 24 kHz)", flush=True)


@contextmanager
def service(cmd, env):
    child = subprocess.Popen(cmd, cwd=RUNTIME / "app", env=env, start_new_session=True)
    try:
        yield child
    finally:
        if child.poll() is None:
            # A build can still be running under the launcher's Bash process.
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=360)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()


def check_port(port):
    # Match HTTPServer so --once can be followed by a start on the same port
    # while closed connections from the first run are still in TIME_WAIT.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
            probe.listen(1)
        except OSError as exc:
            raise ValueError(f"Cannot listen on loopback port {port}. Choose a free --port.") from exc


def main():
    started = time.monotonic()
    args = options()
    os.umask(0o077)
    require(1 <= args.port <= 65535 and args.card >= 0 and args.startup_timeout > 0, "Invalid card, port or timeout.")
    require(platform.system() == "Linux", "The kit runs on Linux.")
    identity = check_runtime()
    if args.diagnose:
        require(args.cli is None, "Use --diagnose with service options.")
        sys.path.insert(0, str(ROOT))
        from diagnose import diagnose
        sys.exit(diagnose(args, ROOT, check_port, check_recording))
    require(not args.first_request or not args.prepare_only, "The first request requires a running service.")
    need_site = args.backend in WHEEL_BACKENDS or (args.backend == "docker" and args.import_weights is not None)
    if need_site:
        require(platform.machine() == "aarch64" and sys.version_info[:2] == (3, 11),
                "Native wheels require Linux ARM64 and Python 3.11. Run with python3.11.")
    request = None
    if not args.prepare_only and args.cli is None:
        # Fail on a missing reference or wrong host before downloading a large model.
        uploads_only = start_with_uploads(args)
        if args.model_speaker:
            require(args.model and not args.download, "Use --model DIR with a trained speaker table.")
            require(not any((args.transcript_file, args.voice, args.voice_pack_sha256)),
                    "Select the trained speaker only with --model-speaker.")
        request = first_request(args)
        require(bool(args.optimization) == bool(args.optimization_sha256),
                "Use --optimization and --optimization-sha256 together.")
        require(bool(args.lexicon) == bool(args.lexicon_sha256), "Use --lexicon and --lexicon-sha256 together.")
        if args.reference:
            check_recording(args.reference)
        if args.transcript_file:
            require(args.reference and args.transcript_file.is_file(), "Provide a transcript file for --reference.")
        if args.voices:
            require(args.voices.is_dir(), "The voices directory is missing.")
        if args.backend == "docker":
            require(platform.machine() == "aarch64",
                    "Use Linux ARM64 with this backend. For an existing CPU environment select --backend cpu.")
            require(shutil.which("docker"), "Install Docker or use --backend native with CANN.")
        if args.batch:
            for path in args.batch_files:
                require(path.is_file() and path.stat().st_size, "Provide a nonempty batch JSONL.")
            args.output_dir = args.output_dir.expanduser().absolute()
            require(args.output_dir.parent.is_dir() and not args.output_dir.exists()
                    and not args.output_dir.resolve().is_relative_to(ROOT),
                    "Use a new batch output directory outside the kit under an existing parent.")
        else:
            check_port(args.port)
    state = args.state.expanduser().resolve()
    require(ROOT not in (state, *state.parents), "Place the state directory outside the kit.")
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(state.stat().st_uid == os.getuid() and state.stat().st_mode & 0o077 == 0,
            "Use a private state directory owned by this account (mode 0700).")
    with (state / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This service state is in use. Choose a separate --state directory.") from None
        if args.cli is not None:
            local_tool(args, prepare_site(state, args) if args.backend in WHEEL_BACKENDS else None)
        with tempfile.TemporaryDirectory(dir=state) as directory:
            inputs = Path(directory) / "inputs"
            if args.batch:
                combine_batches(args, Path(directory))
            if args.tune_for:
                inputs.mkdir()
                workload = tuning_workload(args, inputs / "requests.jsonl")
            model = prepare_model(args, state)
            site = prepare_site(state, args) if need_site else None
            if args.import_weights:
                model = import_weights(args, state, model, site)
            if args.prepare_only:
                print("Model directory available. Use --download to verify the official snapshot or --cli inspect for a local model.")
                return
            voices = prepare_voice(args, Path(directory))
            if args.tune_for:
                voices = tune(args, identity, model, voices, site, state, inputs, workload)
            token = None if args.batch else credentials(args, state)
            cmd, env = command(args, identity, model, voices, token, site)
            if args.batch:
                return generate(cmd, env, args, started)
            if args.download or args.tune_for or need_site or args.import_weights:
                check_port(args.port)
            preset = "optimized" if args.optimization else args.preset
            print(f"Starting {args.backend} / {preset} on loopback port {args.port}...", flush=True)
            with service(with_cann(cmd, args), env) as child:
                wait_ready(child, args.port, token, args.startup_timeout)
                if uploads_only:
                    print("Ready for a reference WAV with each request. No startup voice selected.", flush=True)
                else:
                    first_reply(args, token, state, request)
                    if args.once:
                        return
                print(f"Ready at http://{HOST}:{args.port}/" + ("health" if args.no_studio else "studio"), flush=True)
                print(f"Bearer token file: {token}\nPress Ctrl+C to stop.", flush=True)
                if child.wait():
                    raise RuntimeError("Service exited with a failure.")


if __name__ == "__main__":
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"AscendVox: {exc}")
