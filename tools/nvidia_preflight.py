"""Prepare an isolated upstream trial and re-evaluate original paired receipts. No inference."""
from __future__ import annotations

import argparse
import base64
import csv
import datetime
import email.parser
import hashlib
import io
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nvidia_stack as stack

ARMS = ("baseline", "candidate")
MODES = ("float16", "float32", "int8_float16")
STACK_ERRORS = ("unsupported_interpreter", "invalid_pin_file", "ambiguous_package", "wrong_package_version",
                "missing_package", "shadowed_package", "missing_upstream_module", "missing_or_ambiguous_extension",
                "missing_or_unpinned_file", "installed_file_differs", "cuda_libraries_unavailable",
                "unsupported_cuda_libraries", "single_cuda_device_unconfirmed", "unsupported_cuda_compute",
                "inventory_error")
HASH = re.compile("[0-9a-f]{64}")


def ensure(value):
    if not value:
        raise ValueError("invalid preparation evidence")


def wheel_records(z, directory):
    """Read each payload as data. A valid RECORD alone does not authenticate the distributor."""
    record = directory + "/RECORD"
    files = [item for item in z.infolist() if not item.is_dir()]
    ensure(sum(i.file_size for i in files) <= 1 << 30 and z.getinfo(record).file_size <= 8 << 20)
    index = {}
    for name, pin, size in csv.reader(io.StringIO(z.read(record).decode("utf8"))):
        ensure(name not in index)
        index[name] = (pin, size)
    ensure(set(index) == {f.filename for f in files} and index[record] == ("", "")
           and directory + "/WHEEL" in index and any(not k.startswith(directory + "/") for k in index))
    for item in files:
        name = item.filename
        path = PurePosixPath(name)
        ensure(str(path) == name and path.parts and ".." not in path.parts and not path.is_absolute()
               and "\\" not in name and not stat.S_ISLNK(item.external_attr >> 16))
        if name == record:
            continue
        with z.open(item) as stream:
            header = stream.read(20)
            digest = hashlib.sha256(header)
            while chunk := stream.read(1 << 20):
                digest.update(chunk)
        if header.startswith(b"\x7fELF"):
            ensure(header[4:6] == b"\x02\x01" and header[18:20] == b"\x3e\x00")
        expected = "sha256=" + base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")
        ensure(index[name] == (expected, str(item.file_size)))


def wheel_identity(path):
    """Check target, filename and distribution headers, without executing or extracting package code."""
    ensure(path.is_file() and not path.is_symlink() and re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", path.name))
    fields = path.name[:-4].split("-")
    ensure(len(fields) in (5, 6))
    name, version = fields[:2]
    py, abi, systems = fields[-3:]
    ensure(any(s == "any" or re.fullmatch(r"(?:manylinux[\d_]*|linux)_x86_64", s) for s in systems.split(".")))
    ensure(("py3" in py.split(".") and abi == "none")
           or (py == "cp312" and abi in ("cp312", "abi3", "none"))
           or (abi == "abi3" and re.fullmatch("cp3[0-9]+", py) and 2 <= int(py[3:]) <= 12))
    with zipfile.ZipFile(path) as z:
        files = z.namelist()
        metadata = [n for n in files if n.endswith(".dist-info/METADATA")]
        ensure(len(files) == len(set(files)) and len(metadata) == 1
               and metadata[0] == f"{name}-{version}.dist-info/METADATA"
               and z.getinfo(metadata[0]).file_size <= 2 << 20)
        headers = email.parser.BytesHeaderParser().parsebytes(z.read(metadata[0]))
        wheel_records(z, metadata[0].split("/")[0])
    ensure(len(headers.get_all("Name", [])) == len(headers.get_all("Version", [])) == 1
           and stack.package_name(headers["Name"]) == stack.package_name(name) and headers["Version"] == version)
    return stack.package_name(name), version


def lock_wheels(args, out):
    """Local inventory only. Package authenticity and installer compatibility are separate checks."""
    need = stack.pins()
    found = {}
    ensure(args.wheels.is_dir() and not args.wheels.is_symlink())
    for path in sorted(args.wheels.iterdir()):
        ensure(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 1 << 30)
        pin = stack.file_hash(path)
        name, version = wheel_identity(path)
        ensure(name not in found and need.get(name) == version and stack.file_hash(path) == pin)
        found[name] = (path.name, pin)
    ensure(set(found) == set(need))
    (out / "requirements.lock").write_text("".join(
        f"{k}=={need[k]} --hash=sha256:{found[k][1]}\n" for k in sorted(found)), encoding="ascii")
    (out / "SHA256SUMS").write_text("".join(
        f"{pin}  {filename}\n" for filename, pin in sorted(found.values())), encoding="ascii")
    return dict(status="inventoried", wheels=len(found), wheel_records_checked=True, trusted_source_verified=False,
                dependencies_verified=False,
                lock_sha256=stack.file_hash(out / "requirements.lock"), inventory_sha256=stack.file_hash(out / "SHA256SUMS"))


def inventory(args):
    """Inspect a fresh interpreter. Never accept a saved hardware report in lieu of actual receipts."""
    from whisper_eval.plan import decode
    from whisper_eval.placement import validate

    ensure(args.timeout_s > 0 and (args.cuda or args.compute_type is None))
    compute = args.compute_type or "float16"
    result = subprocess.run([sys.executable, "-IB", str(ROOT / "tools/nvidia_stack.py"),
                             str(args.app), compute if args.cuda else ""], timeout=args.timeout_s,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    ensure(len(result.stdout) < 32768)
    response = decode(result.stdout)
    if result.returncode == 2:
        names = response["components"]
        ensure(response.get("ok") is False and response.get("code") in STACK_ERRORS
               and sorted(set(names)) == names and set(names) <= set(stack.pins()))
        return dict(status="failed", reason=response["code"], components=names, cuda_requested=args.cuda,
                    cuda_inventory_checked=False)
    ensure(result.returncode == 0 and response["ok"] is True)
    info = response["data"]
    expected = {"packages", "files_sha256", "python", "machine", "pin_file_sha256"}
    if args.cuda:
        expected.update(("cuda", "compute_type", "libraries"))
    ensure(set(info) == expected and info["packages"] == stack.pins()
           and info["pin_file_sha256"] == stack.file_hash(stack.PINS)
           and re.fullmatch(r"3\.12\.\d+", info["python"]) and info["machine"] == "x86_64")
    files = info["files_sha256"]
    ensure(set(files) == set(stack.PRIMARY) | {"audio", "feature_extractor", "tokenizer", "transcribe",
           "ctranslate2_extension", "tokenizers_extension"} and all(HASH.fullmatch(x) for x in files.values()))
    if args.cuda:
        card = info["cuda"]
        validate(dict(device="cuda", compute_type=compute, arithmetic=compute, cuda=card))
        libs = info["libraries"]
        ensure(info["compute_type"] == compute and set(libs) == {"cublas_major", "cudnn_version"}
               and libs["cublas_major"] == 12 and type(libs["cudnn_version"]) is int
               and 90000 <= libs["cudnn_version"] < 100000 and card["driver_api"] >= 12000)
        ensure(set(card) == {"visible", "ordinal", "name", "total_bytes", "driver_api", "compute_capability",
                             "supported_compute_types"} and re.fullmatch(r"[A-Za-z0-9 .+_()/\-]{1,128}", card["name"])
               and all(re.fullmatch("[a-z0-9_]{1,32}", s) for s in card["supported_compute_types"]))
    return dict(status="cuda_inventory_checked" if args.cuda else "metadata_only", cuda_requested=args.cuda,
                cuda_inventory_checked=args.cuda, installed_records_checked=True, trusted_source_verified=False, **info)


def verify_plan(args, progress):
    from whisper_eval import competition, plan, run, sweep
    from itertools import zip_longest

    grid = None
    progress[0] = "plan_identity"
    if getattr(args, "sweep", None):
        grid = sweep.matrix(args.sweep)
        ensure(grid["sweep_id"] == args.expect_id and grid["seconds"] >= competition.MIN_SECONDS)
        for i, cell in enumerate(grid["cells"]):
            item = plan.read_plan(args.sweep / cell["key"])
            ensure(item["plan_id"] == cell["plan_id"])
            plan.resolve_events(item)
            if i == 0:
                selected = item
    else:
        selected = plan.read_plan(args.plan)
        ensure(selected["plan_id"] == args.expect_id and selected["workload"]["kind"] == "offline")
    progress[0] = "paired_policy"
    ensure(HASH.fullmatch(args.expect_id) and selected["corpus"] == "held-out" and "cpu_fp32" not in selected
           and selected["ascend_padding"] == "faster_whisper" and HASH.fullmatch(selected["labels_sha256"])
           and all(selected["policy"][k] is not None for k in ("max_error_percent", "max_delta_pp"))
           and ("language_detection" not in selected or selected["language_detection"]["max_error_percent"] is not None)
           and selected["conversion"])
    progress[0] = "ct2_artifacts"
    plan.check_ct(args.converted, selected["origin"], selected["conversion"])
    progress[0] = "ordered_pcm"
    manifest_hash = stack.file_hash(args.manifest)
    for item, expected in zip_longest(plan.inputs(args.manifest), selected["clips"]):
        ensure(item is not None and expected is not None)
        observed, _ = plan.read_clip(item, continuous="long_form" in selected)
        ensure(expected == observed)
    ensure(manifest_hash == stack.file_hash(args.manifest))
    return dict(status="plan_checked", study_id=args.expect_id, kind=selected["workload"]["kind"],
                generation_budget=selected.get("generation_budget"),
                inputs=len(selected["clips"]), cells=len(grid["cells"]) if grid else 1,
                tool_sha256=run.tool_fingerprint(), client_sha256=run.client_digest(args.app) if grid else None,
                ct2_sha256=plan.identity(selected["conversion"]), labels_checked=False, label_truth_verified=False,
                held_out_independence_verified=False, conversion_tensors_checked=False)


def prices(args):
    """Do not copy account records, pathnames or descriptions into the report."""
    from whisper_eval.plan import load

    if args.prices is None:
        ensure(not (args.price_evidence or args.prices_sha256 or args.host_economics))
        return None
    ensure(args.prices.is_file() and not args.prices.is_symlink()
           and args.prices_sha256 == stack.file_hash(args.prices))
    terms = load(args.prices, limit=4096)
    ensure(set(terms) == {"schema", "basis", "currency", "date_utc", "source", *ARMS}
           and terms["schema"] == "whisper-host-prices-v1" and terms["basis"] == "whole_host"
           and terms["source"] in ("scenario", "quote", "invoice") and re.fullmatch("[A-Z]{3}", terms["currency"])
           and datetime.date.fromisoformat(terms["date_utc"]).isoformat() == terms["date_utc"])
    provided = terms["source"] != "scenario"
    ensure(bool(args.price_evidence) == provided)
    for index, (name, device) in enumerate(zip(ARMS, ("cuda", "npu"))):
        row = terms[name]
        ensure(set(row) == {"device", "deployment", "hourly_rate", "minimum_billing_s", "billing_quantum_s",
                            "evidence_sha256"} and row["device"] == device
               and row["deployment"] in ("container", "native", "passthrough")
               and type(row["hourly_rate"]) in (int, float) and math.isfinite(row["hourly_rate"]) and row["hourly_rate"] > 0
               and type(row["minimum_billing_s"]) is int and row["minimum_billing_s"] >= 0
               and type(row["billing_quantum_s"]) is int and row["billing_quantum_s"] > 0)
        if provided:
            path = args.price_evidence[index]
            ensure(path.is_file() and not path.is_symlink() and path.stat().st_size > 0
                   and stack.file_hash(path) == row["evidence_sha256"])
        else:
            ensure(row["evidence_sha256"] is None)
    ensure(args.prices_sha256 == stack.file_hash(args.prices))
    return terms


def review_pair(args, out, progress):
    from whisper_eval import competition, review
    from whisper_eval.plan import load

    result = verify_plan(args, progress)
    progress[0] = "price_record"
    price = prices(args)
    def values(key):
        return [price[name][key] for name in ARMS] if price else None
    if price:
        for name in ARMS:
            request = load(getattr(args, name) / "request.json")
            ensure(all(request[key] == price[name][key] for key in ("deployment", "device")))
    progress[0] = "paired_receipts"
    compare = SimpleNamespace(plan=args.plan, app=args.app, baseline=args.baseline, candidate=args.candidate,
                              references=args.references, output=out / "paired", verify_text=args.registered,
                              verify_ct2=args.converted, recorded_tools=args.recorded_tools,
                              quality_draws=args.quality_draws, quality_seed=args.quality_seed,
                              nvidia_comparison=not args.host_economics, nvidia_host_economics=args.host_economics,
                              hourly_rates=values("hourly_rate"), minimum_billing_s=values("minimum_billing_s"),
                              billing_quantum_s=values("billing_quantum_s"), currency=price and price["currency"])
    outcome = review.compare(compare)
    path = compare.output / "comparison.json"
    report = load(path)
    mode = competition.selection(compare)
    ensure(report["plan_id"] == outcome["plan_id"] == args.expect_id and report[mode] == outcome[mode]
           and report["issues"] == outcome["issues"] and not report["production_approved"] and prices(args) == price)
    if price:
        ensure(all(report[name]["invocation"][key] == price[name][key]
                   for name in ARMS for key in ("deployment", "device")))
    ensure(report["text_verification"]["status"] == "verified" and report["text_verification"]["ct2_checked"] is True)
    passed = not outcome["failed"] and outcome[mode]["passed"]
    result.update(status="screen_passed" if passed else "screen_failed", mode=mode, labels_checked=True,
                  conversion_tensors_checked=True, comparison_sha256=stack.file_hash(path),
                  issues=outcome["issues"], exclusions=outcome[mode]["exclusions"], prices_sha256=args.prices_sha256,
                  price_source=price and price["source"], price_source_verified=False,
                  measured_tool_sha256=report["baseline"]["invocation"]["tool_sha256"],
                  quality_confidence=outcome["quality_confidence"])
    return result


def parse():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--app", type=Path, default=ROOT / "app", help="trusted matching AscendVox application")
    commands = parser.add_subparsers(dest="task", required=True)
    def task(name, help_text):
        p = commands.add_parser(name, help=help_text, allow_abbrev=False)
        p.add_argument("--output", type=Path, required=True, help="fresh private directory")
        return p
    p = task("wheels", "inventory a local Linux x86_64 CPython 3.12 wheelhouse, without installation")
    p.add_argument("--wheels", required=True, type=Path)
    p = task("stack", "verify installed upstream files, with opt-in local CUDA inventory")
    p.add_argument("--cuda", action="store_true", help="query the visible CUDA ordinal and library versions")
    p.add_argument("--compute-type", choices=MODES, help="requested CUDA arithmetic, default float16")
    p.add_argument("--timeout-s", type=int, default=60)
    frozen = task("plan", "check a pinned paired plan, CT2 export and all PCM without labels or hardware")
    scope = frozen.add_mutually_exclusive_group(required=True)
    scope.add_argument("--plan", type=Path)
    scope.add_argument("--sweep", type=Path)
    p = task("review", "repeat the offline paired audit from original receipts and optional prices")
    for target in (frozen, p):
        target.add_argument("--expect-id", required=True, help="trusted plan ID or sweep ID")
        target.add_argument("--converted", required=True, type=Path)
        target.add_argument("--manifest", required=True, type=Path)
    for arg in ("plan", "baseline", "candidate", "registered", "references"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--recorded-tools", type=Path, help="previous tools/whisper_eval, hashed only")
    p.add_argument("--quality-draws", type=int, default=0, help="0 rechecks paired edit counts")
    p.add_argument("--quality-seed", type=int, default=1217)
    p.add_argument("--host-economics", action="store_true", help="separate scenario, no speed ratio")
    p.add_argument("--prices", type=Path)
    p.add_argument("--prices-sha256")
    p.add_argument("--price-evidence", type=Path, nargs=2, metavar=("CUDA", "NPU"))
    return parser.parse_args()


def main():
    args = parse()
    if not sys.flags.isolated or not __debug__ or sys.version_info < (3, 11):
        sys.exit("use isolated Python 3.11+ with assertions enabled")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_TELEMETRY="1", PIP_NO_INDEX="1")
    phase = ["setup"]
    out = None
    try:
        args.app = args.app.resolve(strict=True)
        packages = args.app if (args.app / "core").is_dir() else args.app.parent
        ensure((packages / "models/whisper/registry.py").is_file() and (args.app / "av_paths.py").is_file())
        sys.path[1:1] = [str(packages), str(args.app)]
        from whisper_eval.plan import canonical, emit, new_dir
        exclude = [v for k, v in vars(args).items() if k != "output" and isinstance(v, Path)]
        out = new_dir(args.output, *exclude)
        phase[0] = "plan" if args.task == "review" else args.task
        if args.task == "wheels":
            result = lock_wheels(args, out)
        elif args.task == "stack":
            result = inventory(args)
        elif args.task == "plan":
            result = verify_plan(args, phase)
        else:
            result = review_pair(args, out, phase)
        code = 2 if result["status"] in ("failed", "screen_failed") else 0
    except Exception as exc:
        if out is None:
            sys.exit("check trusted application and new output directory")
        result = dict(status="invalid", phase=phase[0],
                      reason="timeout" if isinstance(exc, subprocess.TimeoutExpired) else "check_inputs")
        code = 1
    summary = dict(schema="whisper-nvidia-preflight-v1", task=args.task, exit_code=code,
                   model_executed=False, device_ownership_verified=False, stable_capacity_verified=False,
                   production_approved=False, **result)
    try:
        emit(out / "summary.json", summary)
        sys.stdout.buffer.write(canonical(summary) + b"\n")
    except Exception:
        sys.exit("could not write private preparation report")
    return code


if __name__ == "__main__":
    sys.exit(main())
