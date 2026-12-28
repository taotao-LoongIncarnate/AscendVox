"""Plan independent SDK checks and retain successful verified releases when a sibling fails."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.sdk_manifest import plan, selection, unique
from tools.check_dist import verify
from tools.check_sdk_builds import compare_releases, release_index


def jobs(models, *, exhaustive=False):
    """Validate only the requested names. A missing provider must fail its own jobs."""
    names = selection({}, {"models": models})["models"]
    for item in ["core", *names]:
        yield {"option": "component", "value": item}
    widths = range(1, len(names) + 1) if exhaustive else sorted({1, len(names)})
    for size in widths:
        for group in combinations(names, size):
            yield {"option": "models", "value": ",".join(group)}


def groups(job):
    """Derive the expected distribution set from the requested inputs, never the receipt."""
    options = {job["option"]: job["value"]}
    build = plan(ROOT, options)
    if "models" in build.choice:
        return {"bundle": options}
    result = {"core": {"component": "core"}}
    for library in build.libraries:
        result["library-" + library] = {"component": library}
    name = build.choice["component"]
    if name != "core" and name not in build.libraries:
        result["provider-" + name] = options
    return result


def receipt(job, dist, data):
    """Bind the report, wheel and sdist back to the named source selection."""
    report = json.loads(data, object_pairs_hook=unique)
    if not isinstance(report, dict) or not report or dist.is_symlink() or not dist.is_dir():
        raise ValueError("missing verified SDK artifacts")
    release_index(report)
    expected = groups(job)
    if set(report) != set(expected) or set(report) != {path.name for path in dist.iterdir()}:
        raise ValueError("incorrect release groups")
    for subdir, pair in report.items():
        group = dist / subdir
        if (group.is_symlink() or not group.is_dir() or
                set(pair) != {path.name for path in group.iterdir()}):
            raise ValueError("incorrect release contents")
        for name, details in pair.items():
            path = group / name
            if (path.is_symlink() or not path.is_file() or path.stat().st_size != details.get("bytes")
                    or sha256(path.read_bytes()).hexdigest() != details["sha256"]):
                raise ValueError("release copy differs from verified artifact: " + name)
        try:
            verified = verify(group, expected[subdir])
        except FileNotFoundError as exc:
            raise ValueError("missing archive for the selected release: " + subdir) from exc
        if verified != pair:
            raise ValueError("archive contents differ from the release report: " + subdir)
    return report


def verify_job(job, folder):
    """Recheck one retained job offline, even if its siblings failed or were never built."""
    report = folder / "report.json"
    if (folder.is_symlink() or not folder.is_dir() or report.is_symlink() or not report.is_file()
            or {p.name for p in folder.iterdir()} != {"dist", "report.json"}):
        raise ValueError("expected a job directory containing only dist and report.json")
    return receipt(job, folder / "dist", report.read_bytes())


def execute(job, folder, previous=None):
    """Run in another process so one broken implementation cannot poison subsequent imports."""
    cmd = [sys.executable, "-IB", str(ROOT / "tools/check_sdk_builds.py"),
           "--" + job["option"], job["value"], "--output", str(folder / "dist")]
    if previous is not None:
        cmd += ["--previous", str(previous)]
    result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, check=True)
    (folder / "report.json").write_bytes(result.stdout)
    verify_job(job, folder)


def run(schedule, output, *, previous=None):
    """No partial results in a success directory. Leave failures visible to the enclosing CI."""
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for number, job in enumerate(schedule, start=1):
        label = f"{number:03d}-{job['option']}"
        print("Checking", label, job["value"], file=sys.stderr, flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=output, prefix=".work-") as temp:
                candidate = Path(temp) / "release"
                candidate.mkdir()
                execute(job, candidate, previous)
                candidate.rename(output / label)
        except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
            print(label, "failed:", exc, file=sys.stderr, flush=True)
            rows.append(dict(job, passed=False))
        else:
            rows.append(dict(job, passed=True, directory=label))
    (output / "summary.json").write_text(json.dumps(rows, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--models", help="comma-separated model names to test independently and together")
    choice.add_argument("--component", help="check a single core, library or model component and its dependencies")
    parser.add_argument("--all-combinations", action="store_true", help="also test every intermediate bundle")
    parser.add_argument("--previous", type=Path, help="a previous check_sdk_builds.py release report")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="emit a JSON job matrix without reading provider files")
    mode.add_argument("--output", type=Path, help="check each job and keep successful artifacts outside the checkout")
    mode.add_argument("--verify", type=Path, help="verify one retained job against this checkout without building")
    args = parser.parse_args()
    if args.plan and args.previous is not None:
        parser.error("--previous requires --output or --verify")
    if args.all_combinations and (args.component is not None or args.verify is not None):
        parser.error("--all-combinations requires a model matrix")
    try:
        if args.component is not None:
            component = selection({}, {"component": args.component})["component"]
            schedule = [dict(option="component", value=component)]
        elif args.verify is not None:
            names = selection({}, {"models": args.models})["models"]
            schedule = [dict(option="models", value=",".join(names))]
        else:
            schedule = list(jobs(args.models, exhaustive=args.all_combinations))
    except ValueError as exc:
        parser.error(str(exc))
    if args.plan:
        print(json.dumps({"include": schedule}, indent=2))
        return 0
    if args.previous is not None and not args.previous.is_file():
        parser.error("expected a previous release report")
    previous = args.previous.resolve(strict=True) if args.previous is not None else None
    if args.verify is not None:
        try:
            report = verify_job(schedule[0], args.verify)
            if previous is not None:
                compare_releases(json.loads(previous.read_bytes(), object_pairs_hook=unique), report)
        except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    target = args.output.resolve()
    if target.is_relative_to(ROOT) or target.exists() or args.output.is_symlink():
        parser.error("choose a new output directory outside the checkout")
    rows = run(schedule, target, previous=previous)
    print(json.dumps(rows, indent=2))
    return int(any(not row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
