"""Assemble or re-check an offline release directory. Never uploads or tags."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.sdk_manifest import canonical, plan, require, unique
from tools.check_dist import verify
from tools.check_sdk_builds import compare_releases, release_index
from tools.inference_stack import TARGETS, lock, pins_for


def selections(settings):
    """Produce the exact check_sdk_builds groups without scanning other providers."""
    if not settings:
        settings = {"models": tomllib.loads((ROOT / "pyproject.toml").read_text("utf8"))
                    ["tool"]["ascendvox-matrix"]["models"]}
    request = plan(ROOT, settings)
    families = request.choice.get("models", [])
    key = request.choice.get("component")
    providers = families or ([key] if key != "core" and key not in request.libraries else [])
    groups = {"core": ({"component": "core"}, "components")}
    for item in request.libraries:
        groups["library-" + item] = ({"component": item}, "components")
    for family in providers:
        groups["provider-" + family] = ({"component": family}, "components")
    if families:
        for family in families:
            group = family if len(families) > 1 else "bundle"
            groups[group] = ({"models": family}, "standalone/" + family)
        if len(families) > 1:
            groups["bundle"] = (request.choice, "bundle")
    return providers, groups


def inventory(folder):
    require(folder.is_dir() and not folder.is_symlink(), "invalid SDK directory")
    names = set()
    for path in folder.rglob("*"):
        require(not path.is_symlink() and (path.is_dir() or path.is_file()), "links or special files in SDK")
        if path.is_file():
            names.add(path.relative_to(folder).as_posix())
    return names


def wheel_pin(item, group=None):
    key = item["name"] + ("[" + group + "]" if group else "")
    return f"{key}==={item['version']} --hash=sha256:{item['sha256']}\n"


def manifests(providers, entries):
    """Generate requirements for pip's normal resolver, including all transitive hashes."""
    files = {}
    parts = {key: row for key, row in entries.items() if row["path"] == "components"}
    sdk = entries["core"]["version"]
    files["constraints.txt"] = "".join(
        f"{row['name']}==={row['version']}\n" for row in parts.values()).encode()
    files["locks/components.lock"] = "".join(wheel_pin(row) for row in parts.values()).encode()
    families = {}
    for family in providers:
        key = "provider-" + family
        model = entries[key]
        needs = ["core", *("library-" + item for item in model["libraries"])]
        row = families[family] = dict(component=model["name"], version=model["version"],
                                      libraries=model["libraries"], targets={})
        for target, (arch, python) in TARGETS.items():
            if target not in model["extras"]:
                continue
            requirements = lock(pins_for([family], target))
            filename = f"{family}-{target}.lock"
            files["locks/dependencies/" + filename] = requirements.encode()
            files["locks/components/" + filename] = (
                "".join(wheel_pin(parts[k]) for k in needs) + wheel_pin(model, target) + requirements).encode()
            options = row["targets"][target] = dict(python=python, linux=arch, extra=target)
            qualified = family.replace("_", "-") + "-" + target
            for group, dist in entries.items():
                if family in dist["models"]:
                    kind = "standalone" if len(dist["models"]) == 1 else "bundle"
                    options[kind] = qualified
                    files[f"locks/{kind}/" + filename] = (wheel_pin(dist, qualified) + requirements).encode()
    files["compatibility.json"] = canonical(dict(schema=1, sdk=sdk, models=families, distributions=entries))
    return files


def assemble(root, groups, providers, *, builds=None, previous=None):
    """Re-derive even the optional metadata in verify mode. Never trust a supplied receipt."""
    details, report, names = {}, {}, set()
    for key, (settings, path) in groups.items():
        directory = (builds / key) if builds else (root / path)
        require(directory.is_dir() and directory.resolve(strict=True) == directory, "missing or linked " + key)
        build = plan(ROOT, settings)
        project = build.project
        prefix = project["name"].replace("-", "_") + "-" + project["version"]
        wheels = [prefix + ext for ext in ("-py3-none-any.whl", ".tar.gz")]
        if builds:
            require(inventory(directory) == set(wheels), "unexpected artifacts in " + key)
        for filename in wheels:
            original = directory / filename
            require(original.is_file() and not original.is_symlink(), "missing distribution: " + filename)
            name = path + "/" + filename
            require(name not in names, "duplicate SDK filename")
            names.add(name)
            if builds:
                (root / path).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, root / name)
        pair = report[key] = verify(root / path, settings)
        details[key] = dict(path=path, name=project["name"], version=project["version"],
                            models=build.choice.get("models", []),
                            libraries=[k for k in build.libraries if k != settings.get("component")],
                            requires=project.get("dependencies", []), extras=project["optional-dependencies"],
                            wheel=wheels[0], sha256=pair[wheels[0]]["sha256"], sdist=wheels[1],
                            sdist_sha256=pair[wheels[1]]["sha256"])
    release_index(report)
    if previous is not None:
        compare_releases(json.loads(previous.read_bytes(), object_pairs_hook=unique), report)
    derived = manifests(providers, details)
    derived["matrix.json"] = canonical(report)
    hashes = {f"{details[key]['path']}/{name}": info["sha256"]
              for key, pair in report.items() for name, info in pair.items()}
    hashes.update({name: sha256(data).hexdigest() for name, data in derived.items()})
    derived["SHA256SUMS"] = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())).encode()
    for name, data in derived.items():
        path = root / name
        if builds:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        else:
            require(path.is_file() and not path.is_symlink() and path.read_bytes() == data,
                    "missing or changed SDK release file: " + name)
    require(inventory(root) == names | derived.keys(), "unexpected SDK release files")
    return dict(distributions=len(report), models=providers, sha256sums=sha256(derived["SHA256SUMS"]).hexdigest())


def stage(settings, root, *, builds=None, previous=None):
    providers, groups = selections(settings)
    require(not root.is_symlink(), "linked output directory")
    root = root.resolve()
    if builds is None:
        inventory(root)
        return assemble(root, groups, providers, previous=previous)
    require(not root.is_relative_to(ROOT) and not root.exists(), "choose a new external directory")
    require(not builds.is_symlink(), "linked artifact directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".sdk-") as temp:
        path = Path(temp) / "sdk"
        result = assemble(path, groups, providers, builds=builds.resolve(strict=True), previous=previous)
        path.rename(root)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--models", help="selected comma-separated list used with --matrix")
    select.add_argument("--component", help="independently selected component")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--builds", type=Path, help="output of check_sdk_builds.py --matrix or --component")
    mode.add_argument("--verify", type=Path, help="verify a prepared release against this checkout")
    parser.add_argument("--output", type=Path, help="new directory outside the checkout for --builds")
    parser.add_argument("--previous", type=Path, help="prior trusted matrix.json to enforce filename immutability")
    args = parser.parse_args()
    if bool(args.builds) != bool(args.output):
        parser.error("use --output with --builds only")
    settings = {k: v for k, v in (("models", args.models), ("component", args.component)) if v}
    try:
        print(json.dumps(stage(settings, args.verify or args.output, builds=args.builds, previous=args.previous)))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
