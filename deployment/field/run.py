"""Offline AscendVox diagnostics. Requires Python 3.11 for inference. No downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

PIN = "@MANIFEST@"
RUNTIME = "@INVENTORY@"
NAMES = ("torch", "torch-npu", "transformers", "numpy", "safetensors", "tokenizers", "av")


def check(ok, error):
    if not ok:
        raise ValueError(error)


def safe(name):
    p = PurePosixPath(name)
    check(not p.is_absolute() and p.parts and ".." not in p.parts and p.as_posix() == name
          and "\\" not in name and ":" not in name, "unsafe member")
    return p


def unpack(archive, root):
    with zipfile.ZipFile(archive) as z:
        data = z.read("manifest.json")
        check(hashlib.sha256(data).hexdigest() == PIN, "manifest changed")
        files = json.loads(data)
        check(files.get("app/SHA256SUMS") == RUNTIME and
              sorted(z.namelist()) == sorted([*files,"__main__.py","manifest.json"]), "inventory changed")
        for name, pin in files.items():
            dest = root / safe(name)
            limit = (512<<20 if name=="dependencies.tar.gz" else
                     80<<20 if name=="demo/model/model.bin" else 32<<20)
            check(0<=z.getinfo(name).file_size<=limit, "oversized field input")
            dest.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with z.open(name) as src, dest.open("xb") as out:
                while True:
                    chunk = src.read(4<<20)
                    if not chunk:
                        break
                    digest.update(chunk)
                    out.write(chunk)
            check(digest.hexdigest() == pin, "changed field input")
            if name.endswith(".sh"):
                dest.chmod(0o700)
    return "dependencies.tar.gz" in files


def unpack_site(root):
    # Install into this run directory only. Skip image entrypoints and global .pth.
    n = 0
    with tarfile.open(root/"dependencies.tar.gz", "r|gz") as tf:
        for m in tf:
            check(m.isfile(), "unexpected dependency member")
            member = safe(m.name)
            if member.parts[:3] != ("opt","whisper","site"):
                continue
            dest = root/member
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out, 1<<20)
            if m.mode & 0o111:
                dest.chmod(0o700)
            n += 1
    check(n > 1000, "incomplete local site")
    return root/"opt/whisper/site"


def run(args, cwd, env, timeout, log):
    # Keep raw tracebacks, environment-specific paths and transcripts local.
    with log.open("xb") as stream:
        child = subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, ["local child"])


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def acceptance_python(root, device, env):
    """A private Python environment lets the isolated (-I) auditors import the pinned extension modules."""
    import venv
    check(platform.machine() == "aarch64" and sys.platform.startswith("linux")
          and sys.version_info[:2] == (3, 11), "ARM64 Linux CPython 3.11 required")
    site = unpack_site(root)
    paths = [site]
    if device == "910B3":
        paths.append(site / "_ascend")
        # Only the toolkit directories are needed in addition to the pinned wheels.
        home = env.get("ASCEND_HOME_PATH")
        check(home and Path(home).is_absolute(), "initialize CANN with its set_env.sh first")
        toolkit = Path(home).resolve(strict=True)
        for suffix in ("python/site-packages", "opp/built-in/op_impl/ai_core/tbe"):
            path = (toolkit / suffix).resolve(strict=True)
            check(path.is_dir(), "incomplete CANN Python environment")
            paths.append(path)
    # .pth is line oriented. Only permit absolute, single-line directory names.
    check(all(p.is_absolute() and p.is_dir() and str(p) == str(p).rstrip()
              and str(p).splitlines() == [str(p)] and ":" not in str(p) for p in paths),
          "unsupported runtime directory name")
    environment = root / "python"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    private = environment / "lib/python3.11/site-packages"
    with (private / "ascendvox.pth").open("x", encoding="utf-8") as target:
        for path in paths:
            target.write(str(path) + "\n")
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["LD_LIBRARY_PATH"] = libraries(site, env)
    return environment / "bin/python"


def libraries(site, env):
    dirs = [str(site/d) for d in ("torch/lib","torch.libs","_ascend/torch_npu/lib","av.libs","scipy.libs")]
    return os.pathsep.join(dirs + [s for s in env.get("LD_LIBRARY_PATH","").split(os.pathsep) if s])


def accept(argv):
    """Materialize the same validation kit, with no second copy of the app in the archive."""
    os.umask(0o077)
    probe = argparse.ArgumentParser(prog="AscendVox.pyz accept", add_help=False, allow_abbrev=False)
    probe.add_argument("--device", choices=("cpu", "910B3"))
    if any(arg.split("=", 1)[0] == "--app" for arg in argv):
        probe.error("accept uses the verified application from this archive")
    options, _ = probe.parse_known_args(argv)
    try:
        with tempfile.TemporaryDirectory(prefix="ascendvox-accept-") as workspace:
            root = Path(workspace).resolve(strict=True)
            bundled = unpack(Path(sys.argv[0]).resolve(strict=True), root)
            kit = root / "validation"
            program = kit / "tools/accept_whisper.py"
            if not program.is_file():
                probe.error("choose a field kit built with --with-validation")
            shutil.copytree(root / "app", kit / "app")
            env = os.environ.copy()
            for name in ("PYTHONHOME", "PYTHONOPTIMIZE", "PYTHONPATH"):
                env.pop(name, None)
            env.update(HF_HOME=str(root/"hf"), PYTHONNOUSERSITE="1", WHISPER_REGISTRY=str(root/"registry"))
            if options.device == "910B3":
                env.pop("ASCENDVOX_CPU_ONLY", None)
            python = sys.executable
            if bundled and options.device and not {"--help","-h"}.intersection(argv):
                python = acceptance_python(root, options.device, env)
            return subprocess.run([python, "-IBu", program, *argv], env=env, stdin=subprocess.DEVNULL).returncode
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        print("Cannot prepare local validation (" + type(error).__name__ + "). "
              "Check archive, temporary storage, Python and CANN setup.", file=sys.stderr)
        return 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["accept"]:
        return accept(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="For kits built with --with-validation: accept --help")
    parser.add_argument("--device", choices=("910B3","cpu"), default="910B3")
    parser.add_argument("--check", action="store_true", help="integrity, imports and device only")
    parser.add_argument("--output", type=Path, help="new local directory for input, app, logs and report")
    parser.add_argument("--model", type=Path, help="optional local checkpoint directory, paired with --manifest")
    parser.add_argument("--manifest", type=Path, help="ordered JSONL for the local model")
    parser.add_argument("--expect-sha256", help="trusted single-file digest for the supplied model")
    parser.add_argument("--timeout", type=int, default=900, help="wall clock limit in seconds per step")
    parser.add_argument("--tiny", action="store_true", help="full Tiny dimensions for the synthetic routing test")
    parser.add_argument("--batch-size", type=int, help="explicit registered eager width from 1 to 20")
    parser.add_argument("--system-site", action="store_true", help="use host's Python packages even if ARM layer present")
    a = parser.parse_args(argv)
    if a.batch_size is not None and (a.check or not 1<=a.batch_size<=20):
        parser.error("--batch-size requires an inference test and a width in 1..20")
    if (bool(a.model) != bool(a.manifest) or a.timeout < 1 or
            (a.model and (a.check or a.tiny)) or (a.expect_sha256 and not a.model)):
        parser.error("use --model with --manifest for real inference or omit both for synthetic validation")
    os.umask(0o077)
    if a.output:
        a.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        root = a.output.resolve()
    else:
        root = Path(tempfile.mkdtemp(prefix="ascendvox-",dir=str(Path.cwd()))).resolve()
    print("Local run directory", root, flush=True)
    checked = []
    start = time.monotonic()
    report = dict(schema=1, runtime=RUNTIME, requested=a.device, ok=False, device_verified=False,
                  architecture=platform.machine(), python=platform.python_version(),
                  mode="check" if a.check else "local" if a.model else "synthetic", steps=checked,
                  npu_smi=bool(shutil.which("npu-smi")), cann_environment=bool(os.environ.get("ASCEND_HOME_PATH")),
                  davinci_devices=sum(bool(re.fullmatch(r"davinci[0-9]+",p.name)) for p in Path("/dev").glob("davinci*")))
    result = root/"report.json"
    def step(name):
        report["step"] = name
        result.write_text(json.dumps(report, sort_keys=True)+"\n",encoding="utf8")
        print("Checking",name,flush=True)
    try:
        step("integrity")
        layer = unpack(Path(sys.argv[0]).resolve(strict=True),root)
        demo = (root/"demo/source.json").is_file() and not (a.check or a.tiny or a.model)
        if demo:
            report["mode"]="public-speech"
        checked.append("integrity")
        step("python")
        check(sys.version_info >= (3,11) and sys.platform.startswith("linux"), "requires Linux and Python 3.11+")
        env = os.environ.copy()
        env.pop("PYTHONOPTIMIZE",None)
        env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", HF_HOME=str(root/"hf"),
                   PYTHONNOUSERSITE="1", WHISPER_REGISTRY=str(root/"registry"))
        app = root/"app"
        search = [str(app),str(root/"tests")]
        if a.device == "cpu":
            env.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", ASCENDVOX_CPU_ONLY="1")
        else:
            env.pop("ASCENDVOX_CPU_ONLY", None)
        if layer and not a.system_site:
            step("arm64-dependencies")
            check(platform.machine()=="aarch64" and sys.version_info[:2]==(3,11), "ARM64 CPython 3.11 required")
            site = unpack_site(root)
            search.append(str(site))
            if a.device != "cpu":
                search.append(str(site/"_ascend"))
            env["LD_LIBRARY_PATH"] = libraries(site, env)
        env["PYTHONPATH"] = os.pathsep.join(search+[s for s in env.get("PYTHONPATH","").split(os.pathsep) if s])
        checked.append("python")
        base = [sys.executable,"-B",str(app/"asr.py")]
        def action(name, command):
            step(name)
            log = root/(name+".log")
            run(command,app,env,a.timeout,log)
            checked.append(name)
            return log
        proof = read(action("doctor",base+["doctor"]))
        check(proof["ok"] is True and proof["integrity"] == RUNTIME, "doctor mismatch")
        package_probe = ("from importlib.metadata import version,PackageNotFoundError\nimport json\n"
                         "v={}\nfor name in "+repr(NAMES)+":\n"
                         " try:v[name]=version(name)\n except PackageNotFoundError:v[name]=None\n"
                         "print(json.dumps(v))")
        versions = read(action("packages",[sys.executable,"-B","-c",package_probe]))
        report["packages"] = {name: str(versions[name]) if re.fullmatch(r"[0-9]+[.0-9A-Za-z+_-]{0,48}",
                               str(versions.get(name))) else None for name in NAMES}
        check(all(report["packages"][k] for k in NAMES if k!="torch-npu" or a.device!="cpu"),
              "missing dependency")
        card = "CPU" if a.device=="cpu" else a.device
        probe = ("import json,sys,torch,transformers,tokenizers,safetensors,numpy,av\n"
                 "sys.path[:0]=['kit','kit/app/fullserve157']\n"
                 "from _full157.whisper_backend import check_host\n"
                 "print(json.dumps(check_host("+repr(card)+")))")
        host = json.loads(action("device",[sys.executable,"-B","-c",probe]).read_text().splitlines()[-1])
        expected_device = "cpu" if a.device=="cpu" else "npu"
        check(host["device"]==expected_device and host["card"]==card, "device mismatch")
        report["device_verified"] = True
        report["device"] = expected_device
        if expected_device=="npu":
            report["memory_bytes"] = int(host["total_bytes"])
            report["fp16_matmul"] = True
        if not a.check:
            if a.model:
                source = a.model.resolve(strict=True)
                order = a.manifest.resolve(strict=True)
            elif demo:
                source, order = root/"demo/model", root/"demo/order.jsonl"
                meta=read(root/"demo/source.json")
                public=read(action("public-model",base+["fetch","tiny.en","--check","--output",str(source)]))
                check(public["verified"] is True and public["repo"]==meta["repo"] and
                      public["revision"]==meta["revision"] and public["license"]==meta["license"]=="mit"
                      and public["files"]["model.bin"]["sha256"]==meta["weight_sha256"],
                      "public diagnostic model mismatch")
                report["public_model"]=dict(repo=meta["repo"],revision=meta["revision"])
            else:
                source, order = root/"fixture", root/"audio/order.jsonl"
                dims = "width=384,encoder=4,decoder=4" if a.tiny else ""
                program = ("from pathlib import Path\nfrom whisper_fixture import audio_at,checkpoint\n"
                           "checkpoint(Path('../fixture'),"+dims+")\naudio_at(Path('../audio'))")
                action("fixture",[sys.executable,"-B","-c",program])
            reg = base+["register","--registry",str(root/"registry"),"--source",str(source)]
            if a.expect_sha256 or demo:
                reg += ["--expect-sha256",meta["weight_sha256"] if demo else a.expect_sha256]
            registered = read(action("register",reg))
            verify = root/"verification"
            command=base+["verify-model","--registered",registered["root"],"--device",a.device,
                    "--engine","eager","--manifest",str(order),"--run",str(verify),"--timeout",str(a.timeout)]
            if a.batch_size is not None:
                command+=["--batch-size",str(a.batch_size)]
            action("verify",command)
            receipt = read(verify/"acceptance.json")
            loaded = read(verify/"batch/loaded.json")
            step("evidence")
            check(receipt["device"] == a.device and loaded["device"] == expected_device and
                  receipt["model_id"] == registered["model_id"] == loaded["model_id"] and
                  receipt["engine"] == "eager" and receipt["stopped_cleanly"] is True and
                  receipt["equal"] is True and not receipt["differences"] and
                  receipt["online"] == 2*receipt["offline"] > 0, "invalid end-to-end evidence")
            check(receipt["batch_size"]==(a.batch_size or 1),"unverified batch size")
            report.update(batch_size=receipt["batch_size"],offline_widths=receipt["offline_widths"],
                          online_widths=receipt["online_widths"])
            if demo:
                check(receipt["offline"]==4 and registered["geometry_family"]=="tiny"
                      and registered["languages"]==["en"], "unexpected public model geometry or order")
                measured=read(action("speech",[sys.executable,"-B",str(root/"deployment/field/demo.py"),
                              str(root/"demo/source.json"),str(verify/"batch/outputs/000.jsonl")]))
                report["diagnostic"]=measured
                check(measured["passed"] is True,"public speech check exceeded the fixed diagnostic threshold")
            elif not a.model:
                rows = [json.loads(r) for r in (verify/"batch/outputs/000.jsonl").read_bytes().splitlines()]
                check(len(rows) == receipt["offline"] == 4 and all(
                    r["tokens"] == [400] and r["text"]=="test" and r["eos"] is True for r in rows),
                    "synthetic model output changed")
            checked.append("evidence")
            report.update(offline=receipt["offline"],online=receipt["online"],equal=True,stopped_cleanly=True,
                          parameters_checked=loaded["parameters_checked"],family=registered["geometry_family"])
        report.update(ok=True,step="complete")
    except Exception as error:
        report["failure"] = type(error).__name__
        missing = [k for k in NAMES if not report.get("packages",{}).get(k)
                   and (k!="torch-npu" or a.device!="cpu")]
        if report["step"]=="packages" and missing:
            report["missing_packages"] = missing
        if isinstance(error,subprocess.CalledProcessError):
            report["exit_code"] = error.returncode
        print("Stopped at",report["step"],"("+report["failure"]+"). Inspect logs locally.",file=sys.stderr)
    report["wall_s"] = round(time.monotonic()-start,3)
    result.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf8")
    print("Report",result,flush=True)
    print(json.dumps(report,sort_keys=True),flush=True)
    return 0 if report["ok"] else 1


if __name__=="__main__":
    raise SystemExit(main())
