"""Run real release jobs with a malformed sibling. Requires the offline SDK build environment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def run(root, *args, code=0, building=False):
    flags = "-IB" if building else "-IBS"
    command = [sys.executable, flags, *map(str, args)]
    proc = subprocess.run(command, cwd=root, text=True, capture_output=True)
    if proc.returncode != code:
        raise AssertionError(f"{args} returned {proc.returncode}, expected {code}\n{proc.stderr[-2000:]}")
    return proc.stdout


def exercise(work, family):
    """Copy the public input list plus the two test runners. Do not use the parent checkout."""
    inputs = run(ROOT, "tools/check_dist.py", "--models", family, "--inputs").splitlines()
    jobs = "tools/sdk_jobs.py"
    source = work / "source"
    for name in [*inputs, jobs, "tools/check_sdk_builds.py"]:
        dest = source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    bad = "a_unfinished" if family != "a_unfinished" else "b_unfinished"
    descriptor = source / f"deployment/sdk/{bad}.json"
    check(not descriptor.exists(), "fixture conflicts with a required component")
    descriptor.write_bytes(b"{")
    (source / f"ascendvox/_{bad}.py").write_text("raise AssertionError('unselected import')\n")
    selection = ["--models", family + "," + bad]
    planned = json.loads(run(source, jobs, *selection, "--plan"))["include"]
    output = work / "jobs"
    rows = json.loads(run(source, jobs, *selection, "--output", output, code=1, building=True))
    check(rows == json.loads((output / "summary.json").read_bytes()), "summary differs from stdout")
    check([{"option": r["option"], "value": r["value"]} for r in rows] == planned,
          "not all planned jobs ran")
    successful = {("component", "core"), ("component", family), ("models", family)}
    failed = {("component", bad), ("models", bad), ("models", ",".join(sorted([family, bad])))}
    check(len(rows) == 6 and {(r["option"], r["value"]) for r in rows} == successful | failed,
          "missing or duplicate release jobs")
    retained = {"summary.json"}
    for row in rows:
        expected = (row["option"], row["value"]) in successful
        check(row["passed"] is expected and ("directory" in row) == expected, f"wrong result: {row}")
        if not expected:
            continue
        retained.add(row["directory"])
        copied = work / row["directory"]
        shutil.copytree(output / copied.name, copied)
        verify = ["--" + row["option"], row["value"], "--verify", copied]
        receipt = copied / "report.json"
        report = json.loads(receipt.read_bytes())
        check(json.loads(run(source, jobs, *verify)) == report, "copied job differs")
        if row["option"] == "models":
            # A valid model bundle cannot stand in for its independently released provider.
            run(source, jobs, "--component", family, "--verify", copied, code=2)
            # A copy and its receipt could both change in transit. Check against the source.
            wheel, = (copied / "dist/bundle").glob("*.whl")
            changed = bytearray(wheel.read_bytes())
            changed[0] ^= 1
            wheel.write_bytes(changed)
            report["bundle"][wheel.name]["sha256"] = hashlib.sha256(changed).hexdigest()
            receipt.write_text(json.dumps(report))
            run(source, jobs, *verify, code=2)
    check({p.name for p in output.iterdir()} == retained, "failed job retained partial artifacts")
    print(f"Verified {family} core, provider and bundle. All three affected jobs failed independently.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", help="one model to keep in the sparse source tree")
    args = parser.parse_args()
    if "," in args.family:
        parser.error("select exactly one provider")
    with tempfile.TemporaryDirectory(prefix="ascendvox-isolation-") as tmp:
        exercise(Path(tmp), args.family)


if __name__ == "__main__":
    main()
