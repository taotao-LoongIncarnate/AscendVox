"""Offline admission of an Ascend C build. Reads bytes, emits JSON, never loads the library."""
import argparse
import json
import re
import stat
import sys
from pathlib import Path

from elfcheck import Invalid, Unproven, inspect, require, sha

AIV = "0100040003000000"  # verified A30 profile only
MIX12 = "01000400040000000300040001000200"  # paired entries, not proof of intent
BAD = {"e29d0bc1a200ea25daef3d07dd41c402832dd2db3c414b5450d241dc4020cea5",
       "5d326c5e871d4c8dc1a3f648b533e93c977fdf59cf04ac79b348f45fe2683444",
       "34fc8d792f63a11468c1c9cabeb075740100184f3dd77f82b71c5f64e5f66b91"}
ERROR = re.compile(r"unknown\s*kernel\s*info|plug\s*in\s*err|\[\s*error\s*\]|"
                   r"\b(?:fatal\s+)?error(?:\b|:)|undefined reference|segmentation fault|"
                   r"internal compiler|killed signal|cannot find -l|no such file or directory", re.I)
TYPES = {"AIC_ONLY", "AIV_ONLY", "MIX_AIC_1_2"}
ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
HEX = re.compile(r"[0-9a-f]{64}")
LOCAL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,159}")
PLAN = {"schema","job","arch","library","source","inputs","kernels","exports","host_meta",
        "args","retired_sha256","aic_reference","compiler_sha256","mix_pair_hex"}
RECEIPT = {"schema","job","plan_sha256","arch","inputs","library","library_sha256",
           "compiler_sha256","build_log_sha256","output_absent_before","capture","rc"}


def obj(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate JSON field "+k)
        out[k] = v
    return out


def parse(data):
    def nonfinite(s):
        raise Invalid("nonfinite JSON "+s)
    return json.loads(data.decode("utf-8"), object_pairs_hook=obj, parse_constant=nonfinite)


def fields(d, expected, label):
    require(type(d) is dict, "invalid "+label)
    if expected - d.keys():
        raise Unproven(label+" missing "+str(sorted(expected-d.keys())))
    if d.keys()-expected:
        raise Unproven(label+" unrecognized "+str(sorted(d.keys()-expected)))


def check_plan(p):
    fields(p, PLAN, "plan")
    require(p["schema"] == "asc-plan-v1" and p["arch"] == "dav-2201", "unsupported build profile")
    require(LOCAL.fullmatch(p["job"]) and len(p["job"]) >= 8, "invalid job")
    require(LOCAL.fullmatch(p["library"]) and p["library"].endswith(".so"), "invalid library")
    require(type(p["inputs"]) is dict and p["source"] in p["inputs"] and p["source"].endswith(".asc"),
            "missing translation unit")
    for name, h in p["inputs"].items():
        require(LOCAL.fullmatch(name) and HEX.fullmatch(h), "invalid input or digest")
    paths = [*p["inputs"], p["library"], "plan.json", "receipt.json", "build.log", "compiler.log"]
    require(len(paths) == len(set(k.casefold() for k in paths)), "aliased input")
    require(type(p["kernels"]) is dict and p["kernels"] and all(
        ID.fullmatch(n) and not n.endswith(("_mix_aic", "_mix_aiv")) and k in TYPES
        for n, k in p["kernels"].items()), "invalid entry contract")
    exports = p["exports"]
    require(type(exports) is list and exports and len(set(exports)) == len(exports)
            and all(ID.fullmatch(n) for n in exports), "invalid exports")
    for key in ("host_meta", "args"):
        if p[key] is None:
            continue
        require(re.fullmatch(r"(?:[0-9a-f]{8})+", p[key]), "invalid "+key)
    require(p["compiler_sha256"] is None or HEX.fullmatch(p["compiler_sha256"]), "invalid compiler digest")
    require(type(p["retired_sha256"]) is list and all(HEX.fullmatch(x) for x in p["retired_sha256"]),
            "invalid retired artifact list")
    if "MIX_AIC_1_2" not in p["kernels"].values():
        require(p["mix_pair_hex"] is None, "unexpected mixed metadata approval")
    if "AIC_ONLY" not in p["kernels"].values():
        require(p["aic_reference"] is None, "unexpected AIC reference")
    ref = p["aic_reference"]
    if ref is not None:
        fields(ref, {"file","sha256","entries"}, "approved AIC reference")
        require(LOCAL.fullmatch(ref["file"]) and ref["file"].endswith(".so")
                and ref["file"].casefold() not in {k.casefold() for k in paths}
                and HEX.fullmatch(ref["sha256"]) and type(ref["entries"]) is list
                and ref["entries"] and all(ID.fullmatch(n) for n in ref["entries"]),
                "invalid AIC reference")


def build_errors(data):
    text = data.decode("utf-8")
    require("\0" not in text, "binary log")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    require(not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text), "unsupported log controls")
    return sorted({text.count("\n", 0, m.start())+1 for m in ERROR.finditer(text)})


def declarations(source):
    # A limited sanity check; it is not a C++ preprocessor or a substitute for ELF evidence.
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", source.decode("utf-8"), flags=re.S)
    entries = re.findall(r'\b__global__\s+__aicore__\s+void\s+(\w+)\s*\([^{};]*\)\s*\{\s*'
                         r'KERNEL_TASK_TYPE_DEFAULT\s*\(\s*KERNEL_TYPE_(\w+)\s*\)', text)
    if not entries or len(dict(entries)) != len(entries) or text.count("__global__") != len(entries):
        raise Unproven("need unambiguous explicit kernel declarations; macro or unsupported source")
    return dict(entries)


def aic_tag(ref, read, so_hash):
    if ref is None:
        raise Unproven("no independent pure AIC calibration binary; plain symbol is insufficient")
    raw = read(ref["file"])
    require(sha(raw) == ref["sha256"] and sha(raw) not in BAD | {so_hash}, "untrusted/self AIC reference")
    extracted = inspect(raw)
    meta = extracted["metadata"]
    require(sorted(meta) == sorted(ref["entries"]) and
            not any(n.endswith(("_mix_aic", "_mix_aiv")) for n in meta), "wrong AIC calibration entries")
    tags = set(meta.values())
    require(len(tags) == 1 and not tags.intersection({AIV, MIX12}), "not a pure AIC reference")
    tag = tags.pop()
    if not re.fullmatch("01000400[0-9a-f]{8}", tag) or tag.endswith("00000000") or tag=="0100040004000000":
        raise Unproven("unsupported approved AIC reference format")
    return tag


def check_entries(plan, result, read, so_hash):
    wanted = {}
    for n, kind in plan["kernels"].items():
        if kind == "MIX_AIC_1_2":
            wanted[n+"_mix_aic"] = wanted[n+"_mix_aiv"] = MIX12
        else:
            wanted[n] = AIV if kind == "AIV_ONLY" else None
    actual = result["metadata"]
    require(set(actual) == set(wanted), "device entries differ: missing="+str(sorted(set(wanted)-set(actual)))+
            " extra="+str(sorted(set(actual)-set(wanted))))
    if MIX12 in wanted.values():
        if not plan.get("mix_pair_hex"):
            raise Unproven("missing independently approved mixed entry metadata")
        require(plan["mix_pair_hex"] == MIX12, "unsupported mixed metadata profile")
    for n, tag in wanted.items():
        if tag is not None:
            require(actual[n] == tag, "unexpected entry metadata "+n)
        else:
            require(actual[n] not in (AIV, MIX12), "non-AIC metadata "+n)
    if None in wanted.values():
        tag = aic_tag(plan["aic_reference"], read, so_hash)
        require(all(actual[n] == tag for n in wanted if wanted[n] is None), "AIC calibration mismatch")


def local_reader(root):
    def read(name):
        require(LOCAL.fullmatch(name), "unsafe filename")
        path = root/name
        before = path.lstat()
        require(stat.S_ISREG(before.st_mode) and not path.is_symlink() and before.st_nlink == 1,
                "expected independent regular file: "+name)
        require(before.st_size <= 256*1024*1024, "oversize "+name)
        data = path.read_bytes()
        after = path.lstat()
        require((before.st_dev,before.st_ino,before.st_mtime_ns,before.st_size) ==
                (after.st_dev,after.st_ino,after.st_mtime_ns,len(data)) and len(data) == after.st_size,
                "file changed during read: "+name)
        return data
    return read


def evaluate(read, job, plan_pin, receipt_pin):
    """read is a flat filename -> bytes function. Pins must come from outside the candidate."""
    checks, facts = [], {}
    def note(key, state, reason):
        checks.append(dict(check=key, status=state, reason=str(reason)))

    def test(key, fn):
        try:
            value = fn()
        except (Unproven, FileNotFoundError, KeyError, PermissionError) as e:
            note(key, "UNKNOWN", e)
        except (Invalid, UnicodeError, ValueError, TypeError, AttributeError, IndexError) as e:
            note(key, "FAIL", e)
        except Exception as e:
            note(key, "UNKNOWN", type(e).__name__+": "+str(e))
        else:
            note(key, "PASS", "")
            return value

    def pinned(name, pin):
        payload = read(name)
        facts[name] = sha(payload)
        if not pin:
            raise Unproven("missing independent digest for "+name)
        require(HEX.fullmatch(pin) and facts[name] == pin, name+" digest mismatch")
        return parse(payload)

    def scan(name):
        data = read(name)
        facts[name] = sha(data)
        errors = build_errors(data)
        require(not errors, name+" compiler/plugin errors at lines "+str(errors))
        if name == "compiler.log" and not data.strip():
            raise Unproven("missing compiler identity")
        return data

    def plan_check():
        p = pinned("plan.json", plan_pin)
        check_plan(p)
        require(p["job"] == job, "stale build plan")
        return p

    def receipt_check():
        r = pinned("receipt.json", receipt_pin)
        fields(r, RECEIPT, "receipt")
        require(r["schema"] == "asc-receipt-v1" and r["job"] == job and r["plan_sha256"] == plan_pin,
                "stale/unbound receipt")
        require(type(r["rc"]) is int and r["rc"] == 0, "compiler did not exit cleanly")
        require(r["output_absent_before"] is True, "output was not proven absent before build")
        if r["capture"] != "complete-stdout+stderr":
            raise Unproven("incomplete compiler log capture")
        for key in ("compiler_sha256", "library_sha256", "build_log_sha256"):
            require(HEX.fullmatch(r[key]), "invalid receipt digest: "+key)
        return r

    log = test("compiler_messages", lambda: scan("build.log"))
    compiler = test("toolchain_record", lambda: scan("compiler.log"))
    plan = test("approved_plan", plan_check)
    receipt = test("build_receipt", receipt_check)
    if plan is not None:
        for key in ("host_meta", "args", "compiler_sha256"):
            if plan[key] is None:
                note("approved:"+key, "UNKNOWN", "missing independent "+key)
        for name, expected in plan["inputs"].items():
            def input_check():
                data = read(name)
                facts[name] = sha(data)
                require(facts[name] == expected, "input hash mismatch "+name)
                return data
            data = test("input:"+name, input_check)
            if data is not None and name == plan["source"]:
                test("explicit_declarations", lambda: require(declarations(data) == plan["kernels"],
                                                             "source and requested task types differ"))
        if compiler is not None and plan["compiler_sha256"] is not None:
            test("compiler_identity", lambda: require(sha(compiler) == plan["compiler_sha256"],
                                                     "compiler version log digest mismatch"))
        if receipt is not None:
            for key in ("arch","inputs","library","compiler_sha256"):
                test("bind:"+key, lambda: require(receipt[key] == plan[key], "plan and receipt differ: "+key))
            if log is not None:
                test("captured_log", lambda: require(sha(log) == receipt["build_log_sha256"],
                                                     "build.log digest mismatch"))
        name = plan["library"]
        def library():
            data = read(name)
            facts[name] = sha(data)
            require(bool(data), "empty library")
            return data
        so = test("library", library)
        if so is not None:
            if receipt is not None:
                test("library_digest", lambda: require(facts[name] == receipt["library_sha256"],
                                                        "library digest mismatch"))
            retired = BAD | set(plan["retired_sha256"])
            test("old_library", lambda: require(facts[name] not in retired, "retired/broken library"))
            binary = test("elf_evidence", lambda: inspect(so))
            if binary is not None:
                facts["elf"] = binary
                test("old_device_image", lambda: require(not retired.intersection(
                    (binary["rel_sha256"],binary["exe_sha256"])), "retired/broken embedded device image"))
                visible = set(binary["exports"])
                test("exports", lambda: require(set(plan["exports"]) <= visible and
                      {n for n in visible if n.endswith("_launch")} <= set(plan["exports"]),
                      "missing/unexpected host launcher"))
                test("host_stubs", lambda: require(
                    {n[len("__device_stub__"):] for n in visible if n.startswith("__device_stub__")} ==
                    set(plan["kernels"]), "host stub mismatch"))
                for key in ("host_meta", "args"):
                    if plan[key] is not None:
                        test(key, lambda: require(binary[key] == plan[key], "unexpected "+key))
                test("entry_contract", lambda: check_entries(plan, binary, read, facts[name]))
    states = {v["status"] for v in checks}
    status = "FAIL" if "FAIL" in states else ("UNKNOWN" if "UNKNOWN" in states else "PASS")
    mandatory = {"approved_plan","build_receipt","compiler_messages","toolchain_record",
                 "explicit_declarations","compiler_identity","captured_log","library_digest",
                 "old_library","old_device_image","exports","host_stubs","entry_contract","host_meta","args"}
    if status == "PASS" and not mandatory <= {c["check"] for c in checks}:
        note("completeness","UNKNOWN","missing mandatory check")
        status = "UNKNOWN"
    return dict(status=status, build_admitted=status == "PASS", job=job, checks=checks,
                facts=facts, scope="static build evidence only", runtime_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--job", required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--receipt-sha256")
    a = parser.parse_args()
    result = evaluate(local_reader(a.root), a.job, a.plan_sha256, a.receipt_sha256)
    print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
    return {"PASS":0, "FAIL":1, "UNKNOWN":2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
