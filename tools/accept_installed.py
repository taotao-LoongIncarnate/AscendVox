"""Verify a release installation, then run a real local CLI and SDK request.

Run with the isolated venv's python -IB. The caller supplies authorized
checkpoints and samples. No network, provisioning, scheduling or uploads.
"""
import argparse
from hashlib import file_digest, sha256
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import wave
import zipfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare_python(device):
    """Keep -I. Restore just the two toolkit imports required by CANN's compiler."""
    for key in ("PYTHONPATH", "PYTHONUSERBASE", "PYTHONHOME"):
        os.environ.pop(key, None)
    os.environ.update(PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1")
    if device == "npu:0":
        home = Path(os.environ.get("ASCEND_HOME_PATH", ""))
        require(home.is_absolute(), "source the CANN environment before starting the worker")
        root = home.resolve(strict=True)
        paths = [(root / name).resolve(strict=True) for name in
                 ("python/site-packages", "opp/built-in/op_impl/ai_core/tbe")]
        require(all(p.is_relative_to(root) and p.is_dir() and os.pathsep not in str(p) for p in paths),
                "invalid CANN Python directories")
        os.environ["PYTHONPATH"] = os.pathsep.join(map(str, paths))


def worker_command(python, script, device):
    # -I ignores even a correctly sourced CANN PYTHONPATH. Load the verified
    # absolute vendor paths after the venv, with no user site or cwd entry.
    args = [python, "-IB"]
    if device == "npu:0":
        args += ["-c", "import os,runpy,sys; sys.path.extend(os.environ['PYTHONPATH'].split(os.pathsep)); "
                 "del sys.argv[0]; runpy.run_path(sys.argv[0],run_name='__main__')"]
    return [*args, script]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_catalog(directory, expected):
    sums = directory / "SHA256SUMS"
    require(re.fullmatch("[a-f0-9]{64}", expected) and not sums.is_symlink() and digest(sums) == expected,
            "untrusted SDK release ledger")
    pins = {}
    for row in sums.read_text("ascii").splitlines():
        pin, name = row.split("  ")
        require(re.fullmatch("[a-f0-9]{64}", pin) and name not in pins,
                "bad or ambiguous ledger entry")
        pins[name] = pin
    catalog = directory / "compatibility.json"
    require(not catalog.is_symlink() and digest(catalog) == pins["compatibility.json"], "wrong catalog")
    data = json.loads(catalog.read_bytes())
    require(data["schema"] == 1, "unsupported release catalog")
    return data, pins


def match_installation(directory, ledger, family, form):
    """Match wheel bytes, all packaged runtime files, version and installed RECORDs."""
    require(sys.flags.isolated and not sys.flags.optimize and sys.prefix != sys.base_prefix,
            "use a dedicated venv and python -IB")
    root = Path(sysconfig.get_path("purelib")).resolve(strict=True)
    require(root.is_relative_to(Path(sys.prefix).resolve()), "foreign site directory")
    data, pins = read_catalog(directory, ledger)
    rows = data["distributions"]
    require(family in data["models"], "unknown family")
    if form == "components":
        names = {"core", "provider-" + family, *("library-" + k for k in data["models"][family]["libraries"])}
        for key, item in rows.items():
            if item["path"] == "components":
                try:
                    owner = metadata.distribution(item["name"])
                except metadata.PackageNotFoundError:
                    continue
                if Path(owner.locate_file("")).resolve() == root:
                    names.add(key)
        expected = {k.removeprefix("provider-") for k in names if k.startswith("provider-")}
    else:
        location = "standalone/" + family if form == "standalone" else "bundle"
        names = {k for k, item in rows.items() if item["path"] == location}
        require(len(names) == 1, "distribution not in release")
        expected = set(rows[next(iter(names))]["models"])
    hashes = {}
    for key in sorted(names):
        row = rows[key]
        filename = row["path"] + "/" + row["wheel"]
        wheel = directory / filename
        require(wheel.resolve(strict=True) == wheel and wheel.is_relative_to(directory)
                and ".." not in wheel.parts and digest(wheel) == pins[filename] == row["sha256"], "wrong wheel")
        dist = metadata.distribution(row["name"])
        require(dist.version == row["version"] and Path(dist.locate_file("")).resolve() == root,
                "wrong installed distribution")
        with zipfile.ZipFile(wheel) as archive:
            for member in archive.namelist():
                if member.endswith(".dist-info/RECORD"):
                    continue  # pip rewrites RECORD to cover the generated scripts.
                path = root / member
                require(path.is_relative_to(root) and ".." not in path.parts and path.resolve(strict=True) == path
                        and path.is_file() and digest(path) == sha256(archive.read(member)).hexdigest(),
                        "installed file differs from wheel: " + member)
        hashes[key] = row["sha256"]
    import ascendvox as av
    from ascendvox.registry import verify_installation
    require(Path(av.__file__).resolve() == root / "ascendvox/__init__.py", "an unrelated SDK was imported")
    receipt = verify_installation()
    require(set(receipt["versions"]) == expected | {"core"} and family in expected, "unexpected providers")
    return dict(sdk=data["sdk"], version=av.__version__, installed=receipt, wheels=hashes, ledger=ledger)


def json_cli(out, *args):
    cli = Path(sys.executable).parent / "ascendvox"
    require(cli.is_file() and not cli.is_symlink(), "missing venv console command")
    child = subprocess.run([cli, *args], cwd=out, stdout=subprocess.PIPE, check=True, timeout=600)
    # Decode the complete stdout. Never trim diagnostics or search for an opening brace.
    return json.loads(child.stdout.decode("utf-8"))


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def validate(family, data, cli, audio, device, out):
    execution = data["execution"]
    def check_run(row):
        require(row["device"] in {device, device.removesuffix(":0")} and row["family"] == family
                and row["model_id"] == execution["model_id"] and row["precision"], "unexpected execution")
    check_run(execution)
    check_run(cli["execution"])
    require(all(cli["execution"].get(k) == v for k, v in execution.items()), "CLI and SDK backends differ")
    summary = dict(execution=execution)
    if family == "cosyvoice2":
        with wave.open(str(out / "speech.wav"), "rb") as wav:
            require(wav.getparams()[:3] == (1, 2, 24000) and wav.getnframes() == cli["frames"] > 0
                    and cli["sample_rate"] == 24000, "bad CLI WAV")
            pcm = wav.readframes(wav.getnframes())
        require(len(pcm) == 2 * cli["frames"] and any(pcm), "invalid synthesized audio")
        require(data["frames"] == cli["frames"] and data["sample_rate"] == 24000
                and sha256(pcm).hexdigest() == data["pcm_sha256"], "CLI and SDK PCM differ")
        with wave.open(str(out / "sdk/stream.wav"), "rb") as stream:
            require(stream.getparams()[:3] == (1, 2, 24000)
                    and stream.getnframes() == sum(data["stream_frames"]) > 0 and min(data["stream_frames"]) > 0,
                    "empty or truncated speech stream")
            require(sha256(stream.readframes(stream.getnframes())).hexdigest() == data["stream_pcm_sha256"],
                    "stream checksum differs")
        summary.update(frames=data["frames"], pcm=data["pcm_sha256"], stream_packets=len(data["stream_frames"]),
                       stream_frames=sum(data["stream_frames"]), stream_pcm=data["stream_pcm_sha256"])
    else:
        require(data["text"].strip() and data["text"] == cli["text"], "CLI and SDK transcripts differ")
        summary["text"] = fingerprint(data["text"])
        if family == "whisper":
            require(data["word_count"] == sum(len(s["words"] or []) for s in cli["segments"]) > 0,
                    "missing word timings")
            require(any(s["text"].strip() for s in data["windowed"]), "empty windowed output")
            summary.update(words=data["word_count"], windowed=fingerprint(data["windowed"]))
        if family == "nemotron":
            events = data["stream"]
            with wave.open(str(audio), "rb") as wav:
                count = wav.getnframes()
            require(events and events[-1]["final"] and events[-1]["samples"] == count
                    and events[-1]["text"].strip() and not any(r["final"] for r in events[:-1])
                    and all(0 <= a["samples"] <= b["samples"] for a, b in zip(events, events[1:])),
                    "invalid final update or offsets")
            summary.update(packets=len(events), stream=fingerprint(events), samples=count)
        if family in ("canary", "parakeet"):
            require(len(data["batch_execution"]) == len(data["batch"]) == 2
                    and all(s.strip() for s in data["batch"]), "invalid batch output")
            for item in data["batch_execution"]:
                check_run(item)
            summary["batch"] = fingerprint(data["batch"])
        if family == "canary":
            check_run(data["translation_execution"])
            require(data["translation"].strip(), "empty translation")
            summary["translation"] = fingerprint(data["translation"])
    return summary


def exercise(args):
    family, model, samples = args.family, args.model.resolve(strict=True), args.samples.resolve(strict=True)
    out = args.output.resolve()
    require(not out.is_relative_to(Path(__file__).resolve().parents[1]), "keep results outside the checkout")
    if args.device == "npu:0":
        require(re.fullmatch("[0-9]+", os.getenv("ASCEND_RT_VISIBLE_DEVICES", "")),
                "reserve an idle device and expose only that device")
    prepare_python(args.device)
    proof = match_installation(args.release.resolve(strict=True), args.ledger, family, args.form)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    npu = args.device == "npu:0"
    doctor = json_cli(out, "doctor", family, "--files", "--npu" if npu else "--probe")
    require(doctor["dependencies_present"] and doctor["installation"] == proof["installed"]
            and doctor["device_verified"] is npu, "failed device or package verification")
    if npu:
        n = doctor["npu_probe"]
        proof.update(card=n["card"], fp16_matmul=n["fp16_matmul"], device_count=n["device_count"])
    proof.update(family=family, form=args.form, device_verified=npu, device=args.device)
    audio = samples / "speech.wav"
    device = ["--device", args.device]
    if family == "cosyvoice2":
        prompt = (samples / "reference.txt").read_text(encoding="utf-8").strip()
        cli = json_cli(out, "synthesize", model, *device, "--seed", "42", "--prompt-wav", samples / "reference.wav",
                       "--prompt-text", prompt, "--text", "Please open the window and turn on the light.",
                       "--output", out / "speech.wav")
        proof["input"] = fingerprint([digest(samples / "reference.wav"), prompt])
    else:
        common = ["--family", family, model, audio, *device]
        if family in ("canary", "whisper"):
            common += ["--language", "en"]
        if family == "whisper":
            common += ["--registry", out / "registry", "--beam-size", "1", "--word-timestamps"]
        cli = json_cli(out, "transcribe", *common)
        if family == "canary":
            translated = json_cli(out, "translate", *common, "--target-language", "es")
        proof["input"] = digest(audio)
    script = Path(__file__).resolve().parents[1] / "examples/infer.py"
    subprocess.run([*worker_command(sys.executable, script, args.device), family, model, samples, out / "sdk", *device],
                   cwd=out, stdout=subprocess.DEVNULL, check=True, timeout=900)
    data = json.loads((out / "sdk/result.json").read_bytes())
    require(data["sdk"] == proof["version"], "another SDK handled the example")
    if family == "canary":
        require(data["translation"] == translated["text"] and
                all(translated["execution"].get(k) == v for k, v in data["translation_execution"].items()),
                "CLI and SDK translations differ")
    proof["result"] = validate(family, data, cli, audio, args.device, out)
    proof["strict_json"] = True
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("family", choices=("whisper", "cosyvoice2", "parakeet", "nemotron", "canary"))
    parser.add_argument("model", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--ledger", required=True, help="trusted SHA256 of the SDK SHA256SUMS file")
    parser.add_argument("--form", choices=("standalone", "components", "bundle"), default="standalone")
    parser.add_argument("--device", choices=("cpu", "npu:0"), default="cpu")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    result = exercise(args)
    text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    (args.output / "receipt.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
