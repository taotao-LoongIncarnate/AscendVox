"""Build and exercise the SDK distribution matrix offline. Needs build, Hatchling and venv."""
import argparse
import base64
import csv
from hashlib import sha256
import io
from itertools import combinations
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.sdk_manifest import canonical, plan, unique
from tools.check_dist import check, verify


def run(cwd, *argv, status=0):
    env = dict(os.environ, PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "VIRTUAL_ENV"):
        env.pop(key, None)
    if "--version" in argv:
        env["COLUMNS"] = "28"
    child = subprocess.run(argv, cwd=cwd, text=True, env=env, capture_output=True, timeout=240)
    if child.returncode != status:
        raise RuntimeError(f"{Path(argv[0]).name} returned {child.returncode}, expected {status}\n"
                           + (child.stdout + child.stderr)[-3000:])
    return child.stdout


def reject_damaged(work, wheel, sdist, source, options):
    """Try corrupted copies, including internally consistent wheels with a new RECORD."""
    work.mkdir()
    output = work / wheel.name
    archive = work / sdist.name
    shutil.copyfile(sdist, archive)

    def rejected(reason):
        try:
            verify(work, options, root=source)
        except ValueError as error:
            if reason in str(error):
                return
            raise
        raise RuntimeError("accepted damaged release: " + reason)

    with zipfile.ZipFile(wheel) as original:
        entries = original.infolist()
        members = {item.filename: original.read(item) for item in entries}
    record, = (key for key in members if key.endswith(".dist-info/RECORD"))
    metadata, = (key for key in members if key.endswith(".dist-info/METADATA"))
    code = next(key for key in members if key.startswith("ascendvox/") and key.endswith(".py"))
    marker = next(key for key in members if key == "ascendvox/_build.json"
                  or key.startswith(("ascendvox/_providers/", "ascendvox/_libraries/")))

    def rewrite(name, contents):
        changed = members | {name: contents}
        rows = io.StringIO()
        writer = csv.writer(rows)
        for path, data in changed.items():
            if path == record:
                continue
            encoded = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            writer.writerow((path, "sha256=" + encoded, len(data)))
        writer.writerow((record, "", ""))
        if name != record:
            changed[record] = rows.getvalue().encode()
        with zipfile.ZipFile(output, "w") as damaged:
            for item in entries:
                damaged.writestr(item, changed[item.filename])

    rewrite(code, members[code] + b"\n")
    rejected("modified SDK file")
    rewrite(marker, members[marker] + b"\n")
    rejected("wrong SDK build record")
    rewrite(metadata, members[metadata].replace(b"\n\n", b"\nRequires-Dist: injected==1\n\n", 1))
    rejected("unexpected base dependency")
    rewrite(record, members[record].replace(b"sha256=", b"bad=", 1))
    rejected("wrong RECORD entry")
    shutil.copyfile(wheel, output)
    with tarfile.open(sdist, "r:gz") as original, tarfile.open(archive, "w:gz") as damaged:
        for item in original:
            data = original.extractfile(item).read()
            if item.name.endswith("/pyproject.toml"):
                data += b"\n"
                item.size = len(data)
            damaged.addfile(item, io.BytesIO(data))
    rejected("modified source file")


def neighbors(root):
    """Only names from the integration list. Never load an unselected descriptor."""
    config = tomllib.loads((root / "pyproject.toml").read_text("utf8"))["tool"]
    matrix = config.get("ascendvox-matrix", config["ascendvox"])
    return sorted({v for key in ("models", "libraries") for v in matrix.get(key, [])
                   if isinstance(v, str) and re.fullmatch("[a-z][a-z0-9_]*", v)})


def build_pair(work, destination, options, *, source=ROOT, pip=None):
    """Make the sdist with unrelated sources physically absent. Rebuild directly for comparison."""
    build = plan(source, options)
    sparse = work / "checkout"
    for name in sorted(build.sources):
        target = sparse / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    # A candidate that has not been admitted must never be imported or parsed.
    if "deployment/sdk/unfinished.json" not in build.sources:
        (sparse / "deployment/sdk/unfinished.json").write_bytes(b"{")
        (sparse / "ascendvox/_unfinished.py").write_bytes(b"raise RuntimeError('unexpected import')\n")
    for name in neighbors(source):
        if f"deployment/sdk/{name}.json" not in build.sources:
            (sparse / f"deployment/sdk/{name}.json").write_bytes(b"{")
            check(not (sparse / "models" / name).exists(), "sibling in the build context")
    flags = ["-C" + k + "=" + v for k, v in options.items()]
    command = [sys.executable, "-IB", "-m", "build", "--no-isolation", *flags]
    run(work, *command, "-o", destination, sparse)
    result = verify(destination, options, root=source)
    # The preceding verification rejects path traversal, links, duplicate
    # names and unreviewed files. Check the sdist's own offline verifier.
    locked = work / "locked"
    sdist, = destination.glob("*.tar.gz")
    with tarfile.open(sdist, "r:gz") as archive:
        for name in sorted(build.sources):
            path = locked / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(sdist.name.removesuffix(".tar.gz") + "/" + name).read())
    checked = run(locked, sys.executable, "-IBS", "tools/check_dist.py", destination)
    check(json.loads(checked) == result, "source distribution verifier disagrees")
    direct = work / "direct"
    run(work, *command, "--wheel", "-o", direct, source)
    wheel, = destination.glob("*.whl")
    check(wheel.read_bytes() == (direct / wheel.name).read_bytes(), "direct and sdist wheels differ")
    if pip is not None:
        # Also use pip's PEP 517 frontend with the same settings a checkout
        # install receives. The wheel must match even if metadata is prepared first.
        folder = work / "from-pip"
        run(work, pip, "-IB", "-m", "pip", "--isolated", "--python", sys.executable,
            "--disable-pip-version-check", "--no-cache-dir", "wheel", "--no-deps", "--no-index",
            "--no-build-isolation", "--wheel-dir", folder, *flags, sparse)
        check(wheel.read_bytes() == (folder / wheel.name).read_bytes(), "pip and build wheels differ")
    reject_damaged(work / "damaged", wheel, sdist, source, options)
    print("verified", wheel.name, file=sys.stderr, flush=True)
    return wheel, result


PROBE = """
from importlib import import_module
from pathlib import Path
import sys
from unittest.mock import patch
import ascendvox as av
known = set(sys.argv[1].split(","))
names = set(sys.argv[2:])
assert Path(av.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert names == {row['family'] for row in av.list_models()}
with patch.object(import_module("ascendvox.registry"), "_record", side_effect=AssertionError("reread")):
    first, second = av.registry(), av.registry()
    assert first is not second and first.describe() == second.describe()
assert not any(name in sys.modules for name in ('torch', 'torch_npu', 'numpy', 'onnxruntime', 'transformers'))
for family in (known | {'unfinished'}) - names:
    try:
        av.registry().get(family)
    except av.Unavailable:
        pass
    else:
        raise RuntimeError("absent model was discoverable")
if 'whisper' in names:
    client = av.open_client('whisper', port=18080, expected_id='wsp-' + 'a'*64)
    assert callable(client.transcribe)
if 'cosyvoice2' in names:
    assert av.preview_text('Call 555 at 10:23.', text_language='en-GH')
    assert type(av.open_client('cosyvoice2')) is type(av.open_tts_client())
print(av.__version__)
"""


class Environment:
    def __init__(self, root, pip):
        self.root = root
        venv.EnvBuilder(symlinks=True).create(root)
        self.python = root / "bin/python"
        self.cli = root / "bin/ascendvox"
        self.command = [pip, "-IB", "-m", "pip", "--isolated", "--python", self.python,
                        "--disable-pip-version-check", "--no-cache-dir"]

    def pip(self, *args, status=0):
        run(self.root, *self.command, *args, status=status)

    def install(self, *wheels):
        self.pip("install", "--no-index", "--no-compile", *wheels)

    def probe(self, families, libraries=()):
        self.pip("check")
        version = run(self.root, self.python, "-IBc", PROBE, ",".join(neighbors(ROOT)), *sorted(families)).strip()
        top = run(self.root, self.cli, "--help")
        rows = json.loads(run(self.root, self.cli, "models"))
        module_rows = json.loads(run(self.root, self.python, "-IB", "-m", "ascendvox", "models"))
        check(module_rows == rows, "module and console script disagree")
        run(self.root, self.cli, "doctor", "no-such-model", status=2)
        check({row["family"] for row in rows} == set(families), "wrong models in CLI")
        for row in rows:
            check(row["family"] in top, "model missing from CLI")
            if row["family"] in ("whisper", "cosyvoice2"):
                check("torch" in row["missing_packages"], "unexpected installed inference stack")
            for action in row["commands"]:
                run(self.root, self.cli, action, "--family", row["family"], "--help")
        # A future provider can implement a service client using the standard library alone.
        ready = bool(rows) and not any(r["missing_packages"] for r in rows)
        doctor = json.loads(run(self.root, self.cli, "doctor", "--files", status=int(not ready)))
        check(doctor["dependencies_present"] == ready and not doctor["device_verified"], "false readiness")
        check(set(doctor["installation"]["versions"]) == {"core", *families}, "provider records differ")
        check(set(doctor["installation"]["libraries"]) == set(libraries), "library records differ")
        check(version == doctor["version"] == run(self.root, self.cli, "--version").strip(), "version mismatch")
        return doctor["installation"]

    def damaged(self):
        # This file is data for the dormant legacy runtime. Discovery must
        # stay lightweight while the explicit integrity check detects drift.
        target, = self.root.glob("lib/python*/site-packages/ascendvox/_runtime/core/runtime.py")
        original = target.read_bytes()
        try:
            target.write_bytes(original + b"\n")
            run(self.root, self.cli, "doctor", "--files", status=2)
        finally:
            target.write_bytes(original)
        root = target.parents[2]
        stray = root / "_unexpected.py"
        with stray.open("xb") as fp:
            fp.write(b"raise AssertionError('unexpected import')\n")
        try:
            run(self.root, self.cli, "doctor", "--files", status=2)
        finally:
            stray.unlink()
        markers = sorted((root / "_providers").glob("*.json")) + sorted((root / "_libraries").glob("*.json"))
        if markers:
            marker = markers[0]
            hidden = marker.with_suffix(".missing")
            marker.rename(hidden)
            try:
                run(self.root, self.cli, "doctor", "--files", status=2)
            finally:
                hidden.rename(marker)
        for marker in (root / "_libraries").glob("*.json"):
            original = marker.read_bytes()
            try:
                record = json.loads(original)
                record["inventory"] = "0" * 64
                marker.write_bytes(canonical(record))
                run(self.root, self.cli, "doctor", "--files", status=2)
            finally:
                marker.write_bytes(original)


def matrix(work, options, *, exercise=False, all_combinations=False):
    artifacts = work / "artifacts"
    results, wheels, releases = {}, {}, {}
    venv.EnvBuilder(with_pip=True, symlinks=True).create(work / "installer")
    pip = work / "installer/bin/python"

    def make(key, settings, *, root=ROOT, trial=False):
        folder = work / "trial" if trial else artifacts
        build_dir = work / ("test-builds" if trial else "build") / key
        wheel, details = build_pair(build_dir, folder / key, settings, source=root, pip=pip)
        if not trial:
            results[key], wheels[key] = details, wheel
            releases[key] = plan(root, settings)
        return wheel

    def install_bundle(key, settings):
        bundle = make(key, settings)
        instance = Environment(work / ("env-" + key), pip)
        instance.install(bundle)
        build = releases[key]
        instance.probe(build.choice["models"], build.libraries)
        return instance

    if exercise and not options:
        config = tomllib.loads((ROOT / "pyproject.toml").read_text("utf8"))["tool"]
        options = {"models": ",".join(config.get("ascendvox-matrix", config["ascendvox"])["models"])}
    requested = plan(ROOT, options)
    default = not options
    names = requested.choice.get("models", [])
    libraries = requested.libraries
    if names:
        if len(names) > 1 and (exercise or default):
            for family in names:
                install_bundle(family, {"models": family})
            if all_combinations:
                for size in range(2, len(names)):
                    for group in combinations(names, size):
                        install_bundle("set-" + "-".join(group), {"models": ",".join(group)})
        instance = install_bundle("bundle", options)
        instance.damaged()
        if not (exercise or default):
            return results
        # Changing the caller's order must not change the distribution.
        reverse = make("explicit", {"models": ",".join(reversed(names))}, trial=True)
        for filename in results["bundle"]:
            check((wheels["bundle"].parent / filename).read_bytes() == (reverse.parent / filename).read_bytes(),
                  "bundle contents depend on selection order")
    else:
        key = requested.choice["component"]
        names = [] if key == "core" or key in libraries else [key]

    core = make("core", {"component": "core"})
    for key in libraries:
        make("library-" + key, {"component": key})
    for name in names:
        make("provider-" + name, {"component": name})
    split = Environment(work / "components", pip)
    split.install(core)
    split.probe([], [])
    installed, shared = [], []
    for key in libraries:
        split.install(wheels["library-" + key])
        shared.append(key)
        split.probe([], shared)
    for name in names:
        split.install(wheels["provider-" + name])
        installed.append(name)
        split.probe(installed, shared)
    for name in names if exercise else names[:1]:
        # Upgrade only this provider. Keep the core, shared libraries and all siblings.
        changed = work / ("upgrade-" + name)
        build = releases["provider-" + name]
        for path in sorted(build.sources):
            (changed / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, changed / path)
        descriptor = changed / "deployment/sdk" / (name + ".json")
        spec = json.loads(descriptor.read_bytes())
        major = int(spec["version"].split(".")[0])
        spec["version"] = f"{major + 1}.0.0"
        descriptor.write_bytes(canonical(spec))
        wheel = make("upgrade-" + name, {"component": name}, root=changed, trial=True)
        before = split.probe(names, shared)
        split.install(wheel)
        after = split.probe(names, shared)
        check(after["versions"] == before["versions"] | {name: spec["version"]}
              and after["libraries"] == before["libraries"], "independent upgrade failed")
    split.damaged()
    for name in names:
        split.pip("uninstall", "-y", "ascendvox-" + name.replace("_", "-"))
        installed.remove(name)
        split.probe(installed, shared)
    for key in reversed(libraries):
        split.pip("uninstall", "-y", "ascendvox-" + key.replace("_", "-"))
        shared.remove(key)
        split.probe([], shared)
    if names and "bundle" in wheels:
        extras = [wheels["library-" + name] for name in libraries]
        split.install(*(wheels["provider-" + name] for name in reversed(names)), *extras)
        split.probe(names, libraries)
        mixed = Environment(work / "mixed", pip)
        mixed.pip("install", "--no-index", wheels["bundle"], wheels["provider-" + names[0]], *extras, status=1)
    return results


def release_index(report):
    """Validate SDK report structure and map immutable archive names to their digests."""
    result = {}
    check(isinstance(report, dict) and report, "expected a nonempty SDK build report")
    for group in report.values():
        check(isinstance(group, dict) and len(group) == 2, "expected one wheel and one sdist")
        stems = {name.removesuffix("-py3-none-any.whl").removesuffix(".tar.gz") for name in group}
        check(len(stems) == 1 and set(group) == {stem + suffix for stem in stems
                                                 for suffix in ("-py3-none-any.whl", ".tar.gz")},
              "mismatched wheel and sdist")
        for name, details in group.items():
            check(isinstance(details, dict) and isinstance(details.get("sha256"), str)
                  and re.fullmatch("[0-9a-f]{64}", details["sha256"]), "missing release digest")
            pin = details["sha256"]
            check(result.setdefault(name, pin) == pin, "conflicting release digests")
    return result


def compare_releases(previous, current):
    """A partial release can omit other families. Never reuse a filename for new bytes."""
    old, new = release_index(previous), release_index(current)
    shared = sorted(old.keys() & new.keys())
    changed = [name for name in shared if old[name] != new[name]]
    check(not changed, "published filenames with different contents: " + ", ".join(changed))
    return shared


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--models", help="only exercise this model or comma-separated bundle")
    choice.add_argument("--component", help="exercise core, or one independent component and its core")
    parser.add_argument("--matrix", action="store_true",
                        help="test each selected model, combined install and separate components (defaults to the integration list)")
    parser.add_argument("--all-combinations", action="store_true",
                        help="also build and install every nonempty subset of the matrix")
    parser.add_argument("--output", type=Path, help="keep verified archives in a new external directory")
    parser.add_argument("--previous", type=Path, help="reject changed bytes under a previously recorded filename")
    args = parser.parse_args()
    if args.component and (args.matrix or args.all_combinations):
        parser.error("use --models to select a matrix")
    if args.output:
        output = args.output.resolve()
        if output.is_relative_to(ROOT) or output.exists() or args.output.is_symlink():
            parser.error("choose a new output directory outside the checkout")
    options = {k: v for k, v in vars(args).items() if k in ("models", "component") and v is not None}
    with tempfile.TemporaryDirectory(prefix="ascendvox-matrix-") as tmp:
        work = Path(tmp).resolve()
        results = matrix(work, options, exercise=args.matrix or args.all_combinations,
                         all_combinations=args.all_combinations)
        if args.previous:
            baseline = json.loads(args.previous.read_bytes(), object_pairs_hook=unique)
            for name in compare_releases(baseline, results):
                print("unchanged", name, file=sys.stderr)
        if args.output:
            shutil.copytree(work / "artifacts", output)
        print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
