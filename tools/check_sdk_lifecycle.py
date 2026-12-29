"""Exercise staged packages outside the source tree with pip's dependency resolver."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.sdk_manifest import require
from tools.check_models import installed_inputs
from tools.get_release import fetch, release
from tools.release_sdk import stage


class Install:
    def __init__(self, root):
        self.root = root.resolve()
        require(not self.root.is_relative_to(ROOT), "set TMPDIR outside the checkout")
        env = self.root / "venv"
        venv.EnvBuilder(with_pip=True, symlinks=True).create(env)
        self.python = env / "bin/python"
        self.cli = env / "bin/ascendvox"
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "PYTHON", "VIRTUAL_ENV"))}
        self.env.update(PIP_CONFIG_FILE=os.devnull, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(self, *args, status=0, env=None, timeout=300):
        proc = subprocess.run(args, cwd=self.root, capture_output=True, env=self.env | (env or {}),
                              text=True, timeout=timeout)
        require(proc.returncode == status, f"{Path(args[0]).name} exited {proc.returncode}: "
                + (proc.stdout + proc.stderr)[-1800:])
        return proc.stderr if status and not proc.stdout else proc.stdout

    def pip(self, *args, status=0):
        return self.run(self.python, "-IBm", "pip", "--isolated", "--no-cache-dir",
                        "--disable-pip-version-check", *args, status=status)

    def install(self, dirs, *args):
        links = [arg for folder in dirs for arg in ("--find-links", folder)]
        self.pip("install", "--no-index", "--no-compile", "--only-binary=:all:", *links, *args)
        self.pip("check")

    def check(self, expected, *, ready=False, probe=False):
        rows = json.loads(self.run(self.cli, "models"))
        require({row["family"] for row in rows} == set(expected), "wrong CLI model selection")
        require(rows == json.loads(self.run(self.python, "-IBm", "ascendvox", "models")), "module CLI drift")
        script = """import ascendvox, json, sys
from pathlib import Path
assert Path(ascendvox.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert not {'torch', 'numpy', 'torch_npu'} & sys.modules.keys()
print(json.dumps(ascendvox.list_models()))
"""
        require(rows == json.loads(self.run(self.python, "-IBc", script)), "wrong installed SDK")
        doctor = json.loads(self.run(self.cli, "doctor", "--files", *(["--probe"] if probe else []),
                                     status=0 if ready else 1))
        require(doctor["dependencies_present"] is ready and not doctor["device_verified"], "wrong readiness")
        require(set(doctor["installation"]["versions"]) == {"core", *expected}, "wrong ownership")
        return doctor["installation"]


def components(work, root, data):
    items = data["distributions"]
    env = Install(work)
    links = [root / "components"]
    env.install(links, "ascendvox===" + data["sdk"])
    env.check([])
    active, checks = [], []
    for family, details in data["models"].items():
        # Only ask for a model. pip must solve its core and shared libraries.
        env.install(links, details["component"] + "===" + details["version"])
        active.append(family)
        checks.append(env.check(active))
        expected = {key for name in active for key in data["models"][name]["libraries"]}
        require(set(checks[-1]["libraries"]) == expected, "unrequested or missing shared library")
    for family in sorted(active):
        env.pip("uninstall", "-y", data["models"][family]["component"])
        env.pip("check")
        active.remove(family)
        env.check(active)
    libraries = [dist["name"] for key, dist in items.items() if key.startswith("library-")]
    for library in libraries:
        env.pip("uninstall", "-y", library)
        env.pip("check")
        env.check([])
    env.pip("uninstall", "-y", "ascendvox")
    require(not env.cli.exists(), "stale CLI after uninstall")
    env.run(env.python, "-IBc", "import importlib.util; assert importlib.util.find_spec('ascendvox') is None")
    env.install(links, "--require-hashes", "-r", root / "locks/components.lock")
    restored = env.check(data["models"])
    if checks:
        require(checks[-1] == restored, "incremental and locked installs differ")
    return restored


def check_conflicts(work, root, data, houses):
    """Test actual CPU constraints. Neither incompatible request may mutate the venv."""
    env = Install(work)
    before = env.pip("freeze", "--all")
    links = [arg for folder in [root / "components", *houses] for arg in ("--find-links", folder)]
    direct, locks = [], ["--require-hashes"]
    for name in ("whisper", "cosyvoice2"):
        row = data["models"][name]
        direct.append(row["component"] + "[cpu]===" + row["version"])
        locks += ["-r", root / "locks/components" / (name + "-cpu.lock")]
    for spec in (direct, locks):
        proc = subprocess.run([env.python, "-IBm", "pip", "--isolated", "--disable-pip-version-check",
                               "install", "--dry-run", "--ignore-installed", "--no-index", "--only-binary=:all:",
                               *links, *spec], cwd=env.root, env=env.env, text=True, capture_output=True, timeout=180)
        output = proc.stdout + proc.stderr
        require(proc.returncode == 1 and "ResolutionImpossible" in output
                and "No matching distribution" not in output, "expected a dependency conflict")
        if spec is direct:
            require("torch==2.9.0" in output and "torch==2.7.1" in output, "unexpected profile conflict")
        require(env.pip("freeze", "--all") == before, "failed resolution changed the environment")
    return dict(cpu_extras="rejected", combined_locks="rejected", environment_changed=False)


def transitions(work, root, data, family, legacy):
    env = Install(work)
    path = fetch(release("v0.1.0.dev1"), family, legacy, offline=True)
    previous = path.name.split("-")[1]
    key, = [k for k, item in data["distributions"].items() if item["models"] == [family]]
    current = data["distributions"][key]
    candidate = root / current["path"] / current["wheel"]
    history = []
    for wheel, version in ((path, previous), (candidate, current["version"]), (path, previous)):
        env.install([], wheel)
        record = env.check([family])
        require(record["versions"]["core"] == version, "upgrade selected a different release")
        history.append(record)
    require(history[0] == history[2], "rollback changed ownership")
    return history


def installed_tests(env, family, *, only=None, capability=None):
    # Only test drivers and fixtures cross into the isolated test directory.
    for name in installed_inputs(family):
        dest = env.root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    opts = ["--only", only] if only else []
    extra = {"ATEN_CPU_CAPABILITY": capability} if capability else {}
    result = json.loads(env.run(env.python, "-IB", "tools/check_models.py", family, "--installed", *opts,
                                env=extra, timeout=1800))
    require(not result["failed"] and result["tests"] > 0, "installed suites failed")
    return result


def cpu(work, root, family, form, wheelhouse, suites):
    env = Install(work)
    group = root / form / family if form == "standalone" else root / form
    env.install([wheelhouse, group], "--require-hashes", "-r", root / "locks" / form / (family + "-cpu.lock"))
    env.run(env.python, "-IB", ROOT / "tools/inference_stack.py", "cpu", family, "--host")
    # The joint archive contains other providers without their optional dependencies.
    if form == "bundle":
        probe = json.loads(env.run(env.cli, "doctor", family, "--files", "--probe"))
        require(len(probe["installation"]["versions"]) > 2, "expected a combined archive")
        return probe["installation"]
    report = dict(installation=env.check([family], ready=True, probe=True))
    if family == "cosyvoice2":
        reading = json.loads(env.run(env.cli, "preview", "--text-language", "en-NG", "--text", "Send ₦2.50 today."))
        require("two naira and fifty kobo" in reading["reading"], "preview mismatch")
    if suites:
        report["tests"] = installed_tests(env, family)
        if family == "whisper":
            cpuinfo = Path("/proc/cpuinfo").read_text()
            for cap, flag in (("default", ""), ("avx2", "avx2"), ("avx512", "avx512f")):
                if flag in cpuinfo:
                    report[cap] = installed_tests(env, family, only="acoustic", capability=cap)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path, help="verified release directory")
    parser.add_argument("--models", help="selection used when staging a partial release")
    parser.add_argument("--previous", type=Path, help="directory of public dev1 wheels to upgrade and roll back")
    parser.add_argument("--family", help="check a single family with its CPU wheelhouse")
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--conflicts", nargs=2, type=Path, metavar=("WHISPER_WHEELS", "TTS_WHEELS"),
                        help="exercise incompatible CPU profiles with both sets of cached wheels")
    parser.add_argument("--suites", action="store_true", help="run installed CPU tests on the standalone wheel")
    args = parser.parse_args()
    if bool(args.family) != bool(args.wheelhouse) or args.suites and not args.family:
        parser.error("use --family and --wheelhouse together for CPU tests")
    root = args.directory.resolve(strict=True)
    stage({"models": args.models} if args.models else {}, root)
    data = json.loads((root / "compatibility.json").read_bytes())
    report = {}
    if args.conflicts:
        with tempfile.TemporaryDirectory() as tmp:
            report["conflicts"] = check_conflicts(Path(tmp), root, data, [d.resolve() for d in args.conflicts])
    if not args.family:
        with tempfile.TemporaryDirectory() as tmp:
            report["components"] = components(Path(tmp), root, data)
    names = [args.family] if args.family else sorted(data["models"])
    for name in names:
        require(name in data["models"], "unselected family")
        report[name] = {}
        if args.previous:
            with tempfile.TemporaryDirectory() as tmp:
                report[name]["transitions"] = transitions(Path(tmp), root, data, name, args.previous.resolve())
        if args.wheelhouse:
            for form in ("standalone", "components", "bundle"):
                if not (root / "locks" / form / (name + "-cpu.lock")).exists():
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    report[name][form] = cpu(Path(tmp), root, name, form, args.wheelhouse.resolve(),
                                             args.suites and form == "standalone")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
