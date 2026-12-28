"""Customer host tests. No daemon, accelerator, real model, network or host modifications."""
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shlex
import socket
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_release_image import fixture, verify

SCRIPT = ROOT / "deployment/customer/docker.sh"
code = SCRIPT.read_text("utf-8").split("<<'ASCENDVOX_DOCKER'\n", 1)[1].rsplit("\nASCENDVOX_DOCKER", 1)[0]
CLI = {"__name__": "host_test"}
exec(compile(code, str(SCRIPT), "exec"), CLI)
Failure = CLI["Failure"]
MODEL = "wsp-" + "b" * 64
CID = "c" * 64


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True).encode()


def inventory(root):
    files = sorted(p for p in root.rglob("*") if p.is_file() and p != root / "SHA256SUMS")
    listing = "".join(f"{digest(p.read_bytes())}  {p.relative_to(root)}\n" for p in files)
    (root / "SHA256SUMS").write_text(listing)
    return digest(listing.encode())


def package(root):
    """Use the shared eight-layer OCI fixture, including all 38 dependency records."""
    dist = root / "docker"
    dist.mkdir(parents=True)
    (root / "docker.sh").write_bytes(SCRIPT.read_bytes())
    base, arm, _ = fixture(dist)
    # The CLI launches a separate Python process. Bind only the two fixture
    # pins in its private copy, as test_release_image.Image.check does in memory.
    verifier = (ROOT / "tools/verify_release.py").read_text()
    for key, value in (("BASE_LAYERS_PIN", base), ("ARM_DIFF_ID", arm)):
        line = f'{key} = "{getattr(verify, key)}"'
        assert verifier.count(line) == 1
        verifier = verifier.replace(line, f'{key} = "{value}"')
    (dist / "verify_release.py").write_text(verifier)
    (dist / "verify_container.sh").write_bytes((ROOT / "tools/verify_container.sh").read_bytes())
    image = json.loads((dist / "image.json").read_bytes())
    with tarfile.open(dist / "app.tgz", "r:gz") as app:
        app_inventory = digest(app.extractfile("SHA256SUMS").read())
    # Exercise the original generated deploy.sh. Replace only the two host
    # filesystem tests that cannot be satisfied in a CPU-only test fixture.
    template = (dist / "deploy.sh").read_text()
    for check in ('[[ -d /usr/local/Ascend/driver ]]', '[[ -c "$node" ]]'):
        assert template.count(check) == 1
        template = template.replace(check, "true")
    (dist / "deploy.sh").write_text(template)
    info = dict(schema="ascendvox-customer-v1", release_id="2026.12.26-rc1", commit="a" * 40,
                tree="b" * 40, app_inventory_sha256=app_inventory, app_archive_sha256=image["app_sha256"],
                docker_manifest_sha256=inventory(dist), arm_kit_sha256=digest(b"demo-kit"))
    (root / "RELEASE.json").write_bytes(encode(info))
    inventory(root)
    return image, info


def smi(*cards, device=False):
    """Layout of npu-smi 26.2, with synthetic board numbers and process rows."""
    rows = ["| npu-smi Version |",
            "| NPU   Name | Health | Power(W) Temp(C) Hugepages-Usage(page) |",
            "| Chip " + ("Device " if device else "") + "| Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |"]
    for n, busy in cards:
        rows += [f"| {n}    910B3  | OK | 82.0  31  0 / 0 |",
                 "| 0 " + (str(n) if device else "") + " | 0000:00:00.0 | 0  0 / 0  3423 / 65536 |"]
    rows += ["| NPU  Chip | Process id | Process name | Process memory(MB) | Process id in container |"]
    for n, busy in cards:
        rows.append(f"| {n}  0 | 123 | demo | 1000 | 1 |" if busy else f"| No running processes found in NPU {n} |")
    return "\n".join(rows) + "\n"


# Repeated read-only queries and help probes do not need a new interpreter.
QUERIES = r'''
base="$(dirname "$0")"
if [[ "$1" == context ]]; then
    if [[ "$2" == show ]]; then echo default
    elif [[ "$(cat "$base/fault")" == remote ]]; then echo ssh://example.invalid
    else echo unix:///var/run/docker.sock; fi
    exit 0
fi
[[ "$DOCKER_HOST" == unix:///var/run/docker.sock ]] || exit 7
if [[ "$1" == image && "$2" == inspect ]]; then
    if [[ "$3" == --format ]]; then echo "$(cat "$base/id") linux/arm64 8"
    else cat "$base/id"; fi
    exit 0
fi
if [[ "$1" == run && "${!#}" == --help ]]; then
    echo "--source --profile --validation-manifest --fast-run --native-run --registered --calibration --manifest --registry"
    exit 0
fi
'''


FAKE = r'''
import json, os, re, sys
from pathlib import Path
root=Path(__file__).parent
a=sys.argv[1:]
state=root/"owner"
fault=(root/"fault").read_text()
image,inventory=json.loads((root/"image").read_text())
cid="c"*64
model="wsp-"+"b"*64
with (root/"calls").open("a") as f:
    print(json.dumps(a),file=f)
def output(value):
    print(value if isinstance(value,str) else json.dumps(value))
    raise SystemExit()
assert os.environ.get("DOCKER_HOST")=="unix:///var/run/docker.sock"
if a[0]=="version": output("linux/arm64")
if a[:2]==["container","ls"]:
    if state.exists():
        item=json.loads(state.read_text())
        output(item["Id"]+" "+item["Name"][1:]+" running")
    if fault=="reserved": output("d"*64+" ascendvox-card-1 exited")
    if fault in ("assigned","privileged","virtual","device-bind"): output("d"*64+" other running")
    output("")
if a[:2]==["container","inspect"]:
    expression=a[-2]
    if fault in ("assigned","privileged","virtual","device-bind") and a[-1]=="d"*64:
        item={"HostConfig.Privileged":fault=="privileged","HostConfig.Runtime":"runc",
              "HostConfig.Devices":[{"PathOnHost":"/dev/davinci1"}],
              "Mounts":[], "HostConfig.DeviceRequests":None, "HostConfig.DeviceCgroupRules":None}
        if fault=="virtual": item["HostConfig.Devices"]=[{"PathOnHost":"/dev/vdavinci100"}]
        if fault=="device-bind":
            item["HostConfig.Devices"]=None
            item["Mounts"]=[{"Type":"bind","Source":"/dev/davinci1"}]
    else:
        item=json.loads(state.read_text())
    if expression.startswith("["):
        output([item[k] for k in re.findall(r"{{json \.([A-Za-z.]+)}}",expression)])
    if "State.Running" in expression: output("true")
    if "Labels" in expression: output(item["Config.Labels"]["io.ascendvox.task" if ".task" in expression else "io.ascendvox.run"])
    if "State.Status" in expression: output("running")
    output(item["Id"]+" "+image)
if a[0]=="logs": output("private log tail")
if a[0]=="exec":
    assert a[1]==cid
    owner=json.loads(state.read_text())
    params=owner["Config.Cmd"]
    p=params.index("--ports")
    ports=list(map(int,params[p+1:p+3]))
    if a[2]=="cat":
        plan=dict(model_id=model,device="910B3",weights_sha256=("0" if fault=="wrong-model" else "e")*64)
        if "--short-window" in params:
            window=dict(method="graded_5_2_v1",rows=288,npu_dft_frames=448,min_samples=16000,max_samples=64000)
            if "--short-profile" in params:
                assert "--short-positions" not in params
                pin=params[params.index("--short-profile-sha256")+1]
                data=Path(next(m["Source"] for m in owner["Mounts"] if m["Destination"]=="/data"))
                profile=json.loads((data/"short-profile.json").read_bytes())
                window["rows"]=212+len(profile["positions"])
                window.update(method="position_fit4_v1",profile_sha256="0"*64 if fault=="wrong-fit" else pin)
            else:
                assert params[params.index("--short-positions")+1]=="graded"
            plan.update(engine="eager",dtype="float16",online_warmup="silence_all_widths_v1",eager_frontend="npu-dft",
                        encoder_trial=dict(mode="short-graph",format_request="allow_internal_format=False"),
                        decoder_trial=dict(mode="vector-graph"),eos_interval=4,short_window=window)
            if "--short-repeat-guard" in params:
                plan["short_repeat_guard"]="periodic_suffix_20_v1"
            if "--preview-boost-ms" in params:
                plan["preview_boost_ms"]=int(params[params.index("--preview-boost-ms")+1])
            if "--early-eos" in params:
                plan["early_eos"]=params[params.index("--early-eos")+1]
            output(dict(ports=ports,model=model,execution_plan=plan,queue_capacity=48,batch_wait_ms=0,
                        batch_size=int(params[params.index("--batch-size")+1])))
        output(dict(ports=ports,model=model,execution_plan=plan))
    output("Loopback ports "+str([1,2] if fault=="listeners" else ports))
if a[0]=="stop":
    assert a==["stop","--time","180",cid]
    state.unlink()
    output(cid)
assert a[0]=="run", a
args=a[a.index(image)+1:]
assert "--help" not in args
if args[0]=="doctor":
    if "--npu" in args:
        if fault=="npu": raise SystemExit(4)
        output(dict(ok=True,integrity=inventory,npu=dict(device="npu",card="910B3")))
    assert args==["doctor","--target","--resources"]
    output(dict(ok=True,integrity=inventory,cpu="aarch64",system="linux",python="3.11.14",
                stack={"torch":"2.9.0","torch-npu":"2.9.0"},cann=True,tools={"bash":True},resources={"cpu":1}))
if args[0]=="fetch": output("tiny.en")
if args[0]=="python":
    assert args[1]=="-c" and args[3]=="--device=cpu"
    if "DOCTOR_RECEIPT_OK" in args[2]:
        assert args[4]=="target" and json.loads(args[5])["integrity"]==inventory
        output("DOCTOR_RECEIPT_OK")
    assert "TORCH_CPU_OK" in args[2]
    (root/"cpu-done").touch()
    print("SDK_READY {}")
    output("TORCH_CPU_OK 2.9.0")
languages=[] if "--languages" in args else ["en","ha"]
if "--languages" in args:
    for code in args[args.index("--languages")+1:]:
        if code.startswith("--"): break
        languages.append(code)
if args[0]=="probe":
    output(dict(check="structure_only",source_format="hf-safetensors",weights_verified=False,languages=sorted(languages)))
if args[0]=="register":
    (root/"registered").touch()
    if fault=="import": raise SystemExit(2)
    output(dict(source_format="hf-safetensors",model_id=model,root="/state/models/"+model,languages=sorted(languages),
                weights_sha256="e"*64,verified_source_sha256="f"*64))
if args[0]=="transcribe":
    # Run the real native parser, spooler and host export. Only the model is synthetic.
    from contextlib import redirect_stdout
    from dataclasses import dataclass
    from types import SimpleNamespace
    import io, wave
    sys.path.insert(0,(root/"app").read_text())
    from transcribe_file import main
    assert args[1:5]==["--registered","/state/models/"+model,"--expect-id",model]
    assert "--emit-files" in args and args[args.index("--device")+1]=="910B3"
    assert a[a.index("--network")+1]=="none" and "io.ascendvox.task=transcribe" in a
    assert "/dev/davinci1:/dev/davinci1:rw" in a and "--rm" in a
    def mount(tail):
        return Path(next(m for m in a if m.endswith(",dst="+tail)).split(",")[1][4:])
    data, local = mount("/data,readonly"), mount("/state")
    assert not list(mount("/models,readonly").iterdir())
    def native(arg):
        for prefix, folder in (("/data/",data),("/state/",local)):
            if arg.startswith(prefix): return str(folder/arg[len(prefix):])
        return arg
    mapped=list(map(native,args[1:]))
    reg=Path(mapped[mapped.index("--registered")+1])
    reg.mkdir(parents=True)
    (reg/"model.json").touch()
    @dataclass
    class Info:
        language:str
        duration:float=1.
    @dataclass
    class Cue:
        start:float=0.
        end:float=1.
        text:str="private-utterance"
        words:bool=False
    class Model:
        model_id=model
        def __init__(self, path, **opts):
            assert path==reg and opts["expected_id"]==model
            opts["run_dir"].mkdir()
        def __enter__(self): return self
        def __exit__(self,*exc): pass
        def transcribe(self,path,**opts):
            assert [file for file in data.rglob("*") if file.is_file()]==[path]
            with wave.open(str(path),"rb") as source:
                assert source.readframes(16000)==b"\1\0"*16000
            if fault=="silent": return iter([]),Info("und")
            return iter([Cue(words=opts["word_timestamps"])]),Info(opts["language"] or "en")
    sys.modules["faster_whisper"]=SimpleNamespace(WhisperModel=Model)
    with redirect_stdout(io.StringIO()) as stream:
        assert main(mapped)==0
    line=stream.getvalue()
    assert "private-utterance" not in line
    receipt=json.loads(line.replace(str(local),"/state"))
    file=local/".transcript-export"/"transcript.json"
    if fault=="tx-digest": file.write_bytes(b"changed")
    if fault=="tx-missing": file.unlink()
    if fault=="tx-failed":
        print("private-utterance",file=sys.stderr)
        raise SystemExit(3)
    output(receipt)
if args[0]=="prepare-short":
    from hashlib import sha256
    assert "--device" in a and a[a.index("--network")+1]=="none"
    assert args[1:5]==["--registered","/state/models/"+model,"--expect-id",model]
    assert args[-3:]==["--run","/state/fit","--emit-profile"]
    mount=next(m for m in a if m.endswith(",dst=/data,readonly"))
    data=Path(mount.split(",")[1][4:])
    order=data/Path(args[args.index("--manifest")+1]).relative_to("/data")
    rows=[json.loads(line) for line in order.read_bytes().splitlines()]
    assert len(rows)==4
    for i,row in enumerate(rows):
        assert set(row)=={"request_id","language","path","pcm_sha256"}
        assert row["request_id"]=="cal"+str(i) and row["language"]=="en"
        pcm=(order.parent/row["path"]).read_bytes()
        assert pcm==bytes([i])*32000 and row["pcm_sha256"]==sha256(pcm).hexdigest()
    calibration=sha256("".join(r["pcm_sha256"] for r in rows).encode()).hexdigest()
    record=dict(model_id=model,teacher_rows=4,calibration_sha256=calibration)
    profile=dict(**record,schema="whisper-c288-v1",method="position_fit4_v1",
                 positions=list(range(206,282)),mass=[17.0]*72+[16.0]*4)
    if "--short-frames" in args:
        assert args[args.index("--short-frames")+1]=="256"
        profile.update(schema="whisper-c256-v1",positions=list(range(206,250)),mass=[29.]*32+[30.]*12)
    raw=json.dumps(profile,sort_keys=True,separators=(",",":")).encode()+b"\n"
    output(dict(**record,short_profile="/state/fit/short-profile.json",profile=profile,
                short_profile_sha256=sha256(raw).hexdigest()))
assert args[0]=="up" and "--registered" in args and "--expect-id" in args and "--source" not in args
labels=dict(a[i+1].split("=",1) for i,s in enumerate(a) if s=="--label")
assert labels["io.ascendvox.task"]=="up"
mounts=[]
devices=[]
for i,k in enumerate(a):
    if k=="--device":
        host,dst,perms=a[i+1].split(":")
        devices.append(dict(PathOnHost=host,PathInContainer=dst,CgroupPermissions=perms))
    if k=="--mount":
        mount=a[i+1].split(",")
        options=dict(v.split("=",1) for v in mount if "=" in v)
        mounts.append(dict(Type=options["type"], Destination=options["dst"], Source=options["src"],
                           Name=options["src"], RW="readonly" not in mount))
details={"Id":cid,"Name":"/"+a[a.index("--name")+1],"Image":image,"State.Running":True,
         "Config.Cmd":args,"Config.Labels":labels,"HostConfig.NetworkMode":"host",
         "HostConfig.Devices":devices,"HostConfig.Privileged":False,"HostConfig.Runtime":"runc",
         "HostConfig.DeviceRequests":None,"HostConfig.DeviceCgroupRules":None,"Mounts":mounts}
if fault=="ascend": details["HostConfig.Runtime"]="ascend"
if fault=="extra-rule": details["HostConfig.DeviceCgroupRules"]=["c *:* rw"]
state.write_text(json.dumps(details))
output(cid)
'''


@unittest.skipUnless(sys.platform == "linux" and sys.version_info >= (3,10), "Linux Python 3.10+")
class Host(unittest.TestCase):
    def scope(self, manager):
        value = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return value

    def setUp(self):
        self.base = Path(self.scope(tempfile.TemporaryDirectory(prefix="host with spaces "))).resolve()
        self.root = self.base / "客户包"
        self.script = self.root / "docker.sh"
        self.image, self.info = package(self.root)
        self.models = self.base / "whisper 自有"
        self.models.mkdir()
        self.home = self.base / "new state"
        self.bin = self.base / "bin"
        self.bin.mkdir()
        self.log = self.bin / "calls"
        self.log.touch()
        self.details = self.bin / "owner"
        self.fault = self.bin / "fault"
        self.fault.touch()
        self.smi = self.bin / "smi"
        self.smi.write_text(smi((0, True), (1, False)))
        (self.bin / "image").write_bytes(encode([self.image["config"], self.info["app_inventory_sha256"]]))
        (self.bin / "id").write_text(self.image["config"]+"\n")
        (self.bin / "app").write_text(str(ROOT / "app"))
        (self.bin / "mock.py").write_text(FAKE)
        self.command("docker", QUERIES + "exec " + shlex.quote(sys.executable) + ' -IBS "$base/mock.py" "$@"')
        self.command("uname", 'if [[ "$1" == -m ]]; then echo aarch64; else echo Linux; fi')
        self.command("npu-smi", r'''
d="$(dirname "$0")"
if [[ "$(cat "$d/fault")" == cpu-race && -f "$d/cpu-done" ]] ||
   [[ "$(cat "$d/fault")" == import-race && -f "$d/registered" ]]; then
    sed 's/No running processes found in NPU 1/1 0 | 2 | busy/' "$d/smi"
else
    cat "$d/smi"
fi
''')
        env = dict(PATH=str(self.bin)+":"+os.environ["PATH"], HOME=str(self.base), LANG="C.UTF-8",
                   ASCENDVOX_HOME=str(self.home))
        self.scope(patch.dict(os.environ, env, clear=True))
        self.scope(patch.object(platform, "machine", return_value="aarch64"))
        self.scope(patch.object(Path, "is_socket", lambda p: str(p)=="/var/run/docker.sock"))
        self.endpoint = Path("/run/docker.sock")
        resolve = Path.resolve
        self.scope(patch.object(Path, "resolve", lambda p, *a, **kw:
                                self.endpoint if str(p)=="/var/run/docker.sock" else resolve(p, *a, **kw)))
        self.scope(patch.object(Path, "is_char_device", lambda p: str(p).startswith("/dev/")))
        original = Path.is_dir
        self.scope(patch.object(Path, "is_dir", lambda p: str(p)=="/usr/local/Ascend/driver" or original(p)))
        self.socket = self.scope(patch.object(socket, "socket"))

    def command(self, name, body):
        file = self.bin / name
        file.write_text("#!/bin/bash\nset -eu\n"+body+"\n")
        file.chmod(0o700)

    def cli(self, *args, fail=None):
        stream = io.StringIO()
        diagnostics = io.StringIO()
        with redirect_stdout(stream), redirect_stderr(diagnostics):
            if fail:
                with self.assertRaisesRegex((Failure, OSError, ValueError, KeyError), fail):
                    CLI["main"](str(self.script), list(map(str, args)))
            else:
                CLI["main"](str(self.script), list(map(str, args)))
        self.assertNotIn("private-utterance", diagnostics.getvalue())
        return stream.getvalue()

    def commands(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def tasks(self):
        return [s[s.index(self.image["config"])+1:] for s in self.commands() if s[0]=="run"]

    def active(self):
        return next(self.home.glob("*/card-1.json"))

    def test_synthetic_layers_require_fixture_pins_and_matching_lock(self):
        dist = self.root / "docker"
        with self.assertRaisesRegex(ValueError, "CANN source mismatch"), redirect_stdout(io.StringIO()):
            verify.image(dist, True)
        with (dist / "requirements.lock").open("ab") as f:
            f.write(b"corruption")
        (self.root / "RELEASE.json").write_bytes(encode(dict(self.info,docker_manifest_sha256=inventory(dist))))
        inventory(self.root)
        self.cli("verify", fail="退出码")
        self.assertFalse(self.commands())

    def test_actual_bash_and_offline_verifier(self):
        pin = digest((self.root / "SHA256SUMS").read_bytes())
        for cmd in ("help", "verify"):
            got = subprocess.run(["bash", self.script, cmd], text=True, capture_output=True,
                                 env=dict(os.environ, ASCENDVOX_RELEASE_SHA256=pin))
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertIn("AscendVox" if cmd=="help" else "离线深度校验通过", got.stdout)
        self.assertFalse(self.commands())
        self.assertFalse(self.home.exists())
        os.environ["ASCENDVOX_RELEASE_SHA256"] = "0"*64
        self.cli("verify", fail="可信摘要")

    def test_nested_pin_is_checked_again_by_each_original_verifier(self):
        listing = self.root / "docker/SHA256SUMS"
        original = listing.read_bytes()
        changed = b"".join(reversed(original.splitlines(keepends=True)))
        self.assertNotEqual(changed, original)
        invoke = CLI["call"]
        for name in ("verify_release.py", "verify_container.sh"):
            def replace_manifest(argv, *args, **kwargs):
                if self.root / "docker" / name in argv:
                    # All referenced files and checksums are still correct.
                    listing.write_bytes(changed)
                return invoke(argv, *args, **kwargs)
            with self.subTest(name=name), patch.dict(CLI, call=replace_manifest):
                listing.write_bytes(original)
                self.cli("verify", "--npu", fail="退出码")
                self.assertEqual(listing.read_bytes(), changed)
                self.assertFalse(self.tasks())

    def test_nested_inventory_source_archive_and_release_identity(self):
        self.cli("verify")
        dist = self.root / "docker"
        file = dist / "deploy.sh"
        initial = file.read_bytes()
        file.write_bytes(initial + b"x")
        self.cli("verify", fail="deploy.sh")
        inventory(self.root)
        self.cli("verify", fail="不一致")
        file.write_bytes(initial)
        inventory(self.root)
        archive = dist / CLI["ARCHIVE"]
        raw = archive.read_bytes()
        archive.write_bytes(raw[:-1])
        self.cli("verify", fail="大小")
        archive.write_bytes(raw[:-1]+b"x")
        self.cli("verify", fail="退出码")
        archive.write_bytes(raw)
        release = self.root / "RELEASE.json"
        for key in ("app_inventory_sha256", "app_archive_sha256", "docker_manifest_sha256"):
            with self.subTest(key=key):
                release.write_bytes(encode(dict(self.info, **{key:"0"*64})))
                inventory(self.root)
                self.cli("verify", fail="不符|匹配")
        self.assertFalse(self.commands())

    def test_optional_direct_install_kit_is_bound_when_present(self):
        kit = self.root/CLI["KIT"]
        kit.write_bytes(b"demo-kit")
        self.cli("verify", fail="摘要")
        inventory(self.root)
        self.cli("verify")
        kit.write_bytes(b"substitute")
        inventory(self.root)
        self.cli("verify", fail="摘要")

    def test_duplicate_paths_traversal_and_links(self):
        index = self.root / "SHA256SUMS"
        data = index.read_bytes()
        for path in ("docker.sh", "../outside", "docker//image.json", "/tmp/not-in-bundle", "SHA256SUMS"):
            index.write_bytes(data + ("1"*64 + "  " + path + "\n").encode())
            self.cli("verify", fail="重复|不安全")
        index.write_bytes(data)
        first = self.root / "docker/verify_container.sh"
        other = self.base / "moved.sh"
        first.rename(other)
        first.symlink_to(other)
        self.cli("verify", fail="链接")
        self.assertFalse(self.commands())

    def test_process_evidence_is_per_physical_card(self):
        parse = CLI["idle_cards"]
        two = smi((1,False), (3,True))
        self.assertEqual(parse(two), {"1"})
        self.assertEqual(parse(smi((7,False), device=True)), {"7"})
        for raw in (two.replace("910B3","910B4"), two.replace("OK","Alarm"),
                    two.replace("0  0 / 0","2  0 / 0"), two.replace("3423","61000"),
                    two.replace("No running processes found in NPU 1","1 0 | 3 | other"),
                    two + "| 1 0 | 41 | later process |\n", smi((7,False),device=True).replace("0 7","0 4")):
            self.assertFalse(parse(raw))
        for raw in ("", two.split("Process id")[0], two.replace(" in NPU 1",""), two + "| unknown |\n",
                    smi((1,False), (1,False)), two.replace("AICore","Other")):
            with self.assertRaises(Failure):
                parse(raw)

    def test_offline_preflight_rejects_remote_and_ambiguous_docker(self):
        self.assertIn("可选物理卡 1", self.cli("doctor"))
        self.cli("doctor","--card",0,fail="空闲")
        for name in ("reserved","assigned","privileged","remote","virtual","device-bind"):
            self.fault.write_text(name)
            self.cli("doctor",fail="空闲|特权|Unix|虚拟设备")
        self.log.write_text("")
        self.fault.write_text("")
        self.endpoint = self.base / "other.sock"
        self.cli("doctor", fail="套接字")
        self.assertNotIn("version",[row[0] for row in self.commands()])
        self.log.write_text("")
        os.environ["DOCKER_HOST"]="tcp://example.invalid:2375"
        self.cli("up",self.models,fail="Unix")
        self.assertFalse(self.commands())
        self.assertFalse(self.home.exists())

    def test_conflicting_settings_and_unsafe_paths(self):
        os.environ["ASR_CARD"]="0"
        self.cli("up",self.models,"--card",1,fail="冲突")
        self.cli("up",self.models,fail="空闲")
        del os.environ["ASR_CARD"]
        self.cli("up",self.models,"--card",0,"--card",1,fail="一次")
        self.cli("up",self.models,"--expect-id","",fail="登记 ID")
        self.cli("up",self.models,"--expect-sha256","abc",fail="摘要")
        self.cli("up",self.models,"--ports",11000,11000,fail="端口")
        with patch.dict(os.environ, ASR_READY_SECONDS="0"):
            self.cli("up",self.models,fail="ASR_READY_SECONDS")
        self.cli("up",self.root / "docker",fail="嵌套")
        link = self.base / "model link"
        link.symlink_to(self.models)
        for where in (link, "/", "relative", "/tmp/a,b", '/tmp/a"b'):
            self.cli("up",where,fail="绝对路径")
        os.environ["ASCENDVOX_HOME"]=str(self.models / "state")
        self.cli("up",self.models,fail="嵌套")
        self.assertFalse(self.tasks())

    def test_busy_port_fails_before_container_actions(self):
        self.socket.return_value.__enter__.return_value.bind.side_effect = OSError("occupied")
        self.cli("up",self.models,fail="端口")
        self.assertFalse(self.tasks())

    def test_empty_or_unsafe_owner_directory(self):
        self.cli("stop",fail="未找到")
        self.home.mkdir()
        self.home.chmod(0o755)
        self.cli("up",self.models,fail="700")
        self.assertFalse(self.tasks())

    def test_lock_blocks_duplicate_launch(self):
        release = CLI["Release"]
        with redirect_stdout(io.StringIO()):
            item = release(self.script, False)
        with CLI["workspace"](self.home, item, True):
            self.cli("up", self.models, fail="另一次部署")
        self.assertFalse(self.tasks())

    def test_check_npu_only_no_customer_model(self):
        self.assertIn("自检通过",self.cli("verify","--npu","--card",1))
        self.assertIn(["doctor","--npu"], self.tasks())
        self.assertFalse([args for args in self.tasks() if "--source" in args or "--registered" in args])
        self.assertFalse(self.details.exists())

    def test_short_service_defaults(self):
        out=self.cli("up", self.models, "--short-window", "--batch-size", 4)
        self.assertIn("graded_5_2_v1",out)
        self.assertIn("批宽 4",self.cli("status"))
        self.cli("stop")

    def test_preview_priority_is_opt_in_and_visible(self):
        self.cli("up",self.models,"--preview-boost-ms",24,fail="short-window")
        out=self.cli("up",self.models,"--short-window","--batch-size",4,"--preview-boost-ms",24)
        self.assertIn("首段预览优先级 24 ms",out)
        self.assertIn("首段预览优先级 24 ms",self.cli("status"))
        self.cli("stop")

    def test_early_delivery_is_opt_in_and_requires_a_batch(self):
        self.cli("up",self.models,"--early-eos","dispatch",fail="short-window")
        self.cli("up",self.models,"--short-window","--early-eos","shadow",fail="batch-size")
        out=self.cli("up",self.models,"--short-window","--batch-size",4,"--early-eos","dispatch")
        self.assertIn("提前返回模式 dispatch",out)
        self.assertIn("dispatch",self.cli("status"))
        self.cli("stop")

    def test_short_repeat_guard_is_explicit(self):
        self.cli("up",self.models,"--short-repeat-guard",fail="short-window")
        out=self.cli("up",self.models,"--short-window","--short-repeat-guard")
        self.assertIn("periodic_suffix_20_v1",out)
        self.assertIn("periodic_suffix_20_v1",self.cli("status"))
        self.cli("stop")

    def recording(self):
        import wave
        folder = self.base / "Customer calls"
        folder.mkdir()
        (folder / "unrelated").write_bytes(b"must stay private")
        audio = folder / "one 录音.wav"
        with wave.open(str(audio), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", ""))
            w.writeframes(b"\1\0"*16000)
        return audio

    def test_offline_transcribe_uses_only_one_audio_and_returns_host_files(self):
        audio = self.recording()
        metadata = self.base / "metadata"
        metadata.mkdir()
        args = ["--language", "ha", "--task", "translate", "--beam-size", "3", "--no-vad",
                "--word-timestamps", "--batch-size", "2", "--no-context",
                "--timestamp-mode", "tokens", "--feature-padding", "faster_whisper"]
        result = self.cli("transcribe", self.models, audio, "--metadata", metadata, "--expect-id", MODEL,
                          "--expect-sha256", "f"*64, "--languages", "ha", "en", *args)
        self.assertNotIn("private-utterance", result)
        item = json.loads(result)
        self.assertEqual(item["audio_sha256"], digest(audio.read_bytes()))
        self.assertEqual((item["model_id"], item["task"], item["language"]), (MODEL, "translate", "ha"))
        self.assertEqual(set(item["files"]), {"json", "srt", "vtt"})
        out = Path(item["files"]["json"]).parent
        self.assertTrue(out.is_relative_to(self.home))
        self.assertEqual(json.loads((out / "receipt.json").read_bytes()), item)
        self.assertEqual(list((out.parent / "data").iterdir()), [])
        self.assertTrue(json.loads((out / "transcript.json").read_bytes())["segments"][0]["words"])
        for kind, name in item["files"].items():
            self.assertEqual(digest(Path(name).read_bytes()), item["files_sha256"][kind])
            self.assertEqual(Path(name).stat().st_mode & 0o777, 0o600)
        runs = [c for c in self.commands() if c[0]=="run" and "transcribe" in c]
        self.assertEqual(len(runs), 1)
        self.assertFalse(any(str(p) in str(runs) for p in (audio.parent, metadata, self.models)))
        task = self.tasks()[-1]
        self.assertIn("--no-vad-filter", task)
        for key in ("--task", "--language", "--beam-size", "--batch-size", "--timestamp-mode", "--feature-padding"):
            self.assertEqual(task[task.index(key)+1], args[args.index(key)+1])
        self.assertFalse(self.details.exists() or self.socket.called)

    def test_offline_transcribe_silence_and_json_only(self):
        audio = self.recording()
        self.fault.write_text("silent")
        receipt = json.loads(self.cli("transcribe", self.models, audio))
        self.assertEqual((receipt["language"], receipt["segments"]), ("und", 0))
        self.assertEqual(Path(receipt["files"]["srt"]).read_bytes(), b"")
        self.assertIn("--vad-filter", self.tasks()[-1])
        self.fault.write_text("")
        item = json.loads(self.cli("transcribe", self.models, audio, "--subtitles", "none"))
        self.assertEqual(set(item["files"]), {"json"})
        self.assertNotIn("--subtitles", self.tasks()[-1])
        self.assertNotEqual(receipt["files"]["json"], item["files"]["json"])

    def test_offline_transcribe_rejects_input_conflicts(self):
        audio = self.recording()
        link = self.base / "link"
        link.symlink_to(audio)
        self.cli("transcribe", self.models, link, fail="绝对路径")
        self.cli("transcribe", self.models, audio, "--language", "en", "--language", "ha", fail="一次")
        self.cli("transcribe", self.models, audio, "--vad", "--no-vad", fail="一次")
        self.cli("transcribe", self.models, audio, "--batch-size", 3, fail="no-context")
        self.cli("transcribe", self.models, audio, "--language", "ha", "--languages", "en", fail="注册语种")
        self.cli("transcribe", self.models, audio, "--card", "0", fail="空闲")
        self.cli("transcribe", self.models, audio, "--metadata", audio.parent, fail="嵌套")
        self.assertFalse(self.tasks())

    def test_offline_transcribe_failed_export_never_publishes(self):
        audio = self.recording()
        for fault, error in (("tx-digest", "SHA256"), ("tx-missing", "缺失"), ("tx-failed", "退出码 3"),
                             ("import-race", "空闲")):
            with self.subTest(fault=fault):
                self.fault.write_text(fault)
                self.cli("transcribe", self.models, audio, fail=error)
        self.assertFalse(list(self.home.rglob("transcript")))
        self.assertFalse(list(self.home.rglob(".transcript-export")))
        self.assertFalse(list(self.home.glob("*/av*/data/*")))
        self.assertFalse(any(b"private-utterance" in p.read_bytes() for p in self.home.rglob("*.log")))

    def test_short_calibration_export_and_bound_reuse(self):
        import wave
        audio=self.base/"录音"
        audio.mkdir()
        order=audio/"cal.jsonl"
        with order.open("w") as stream:
            for i in range(4):
                path=audio/(f"{i}.pcm" if i else "zero.wav")
                if i:
                    path.write_bytes(bytes([i])*32000)
                else:
                    with wave.open(str(path),"wb") as w:
                        w.setparams((1,2,16000,0,"NONE",""))
                        w.writeframes(bytes(32000))
                print(json.dumps(dict(request_id=str(i),language="en",path=path.name,extra="private")),file=stream)
            print("unrelated rows must not be used",file=stream)
        languages=["--languages","pcm","ig","yo","en","ha"]
        self.cli("up",self.models,*languages,"en",fail="不重复")
        out=self.cli("prepare-short",self.models,"--manifest",order,*languages)
        profile=next(self.home.glob("*/av*/short-profile.json"))
        self.assertEqual(list((profile.parent/"data").iterdir()),[])
        pin=digest(profile.read_bytes())
        self.assertIn(str(profile),out)
        self.assertIn(pin,out)
        self.assertNotIn("positions",out)
        cmd=["up",self.models,*languages,"--short-window","--short-profile",profile]
        self.cli(*cmd,fail="同时指定")
        self.cli(*cmd,"--short-profile-sha256","0"*64,fail="SHA256")
        self.assertIn("position_fit4_v1",self.cli(*cmd,"--short-profile-sha256",pin))
        owner=json.loads(self.active().read_bytes())
        data=Path(owner["data"])
        scans=[task for task in self.tasks() if task[0] in ("probe","register")]
        self.assertEqual(len(scans),4)
        self.assertTrue(all(task[3:3+len(languages)]==languages for task in scans))
        self.assertEqual([p.name for p in data.iterdir()],["short-profile.json"])
        self.assertEqual((data/"short-profile.json").read_bytes(),profile.read_bytes())
        self.assertFalse(any(str(audio) in arg or str(profile.parent) in arg
                             for c in self.commands() if "up" in c for arg in c))
        self.fault.write_text("wrong-fit")
        self.cli("status",fail="短窗")
        self.cli("stop")
        self.fault.write_text("")
        self.cli("prepare-short",self.models,"--manifest",order,"--short-frames","256",*languages)
        second,=[v for v in self.home.glob("*/av*/short-profile.json") if v!=profile]
        self.assertEqual(json.loads(second.read_bytes())["schema"],"whisper-c256-v1")
        self.cli("up",self.models,*languages,"--short-window","--short-profile",second,
                 "--short-profile-sha256",digest(second.read_bytes()))
        self.assertEqual(json.loads(self.active().read_bytes())["short_frames"],256)
        self.cli("stop")

    def test_one_command_delegation_readiness_owner_and_stop(self):
        self.assertIn(MODEL,self.cli("up",self.models,"--ports",19080,19081,
                                     "--expect-id",MODEL,"--expect-sha256","f"*64))
        pointer = self.active()
        item = json.loads(pointer.read_text())
        self.assertEqual((item["card"],item["ports"],item["container_id"]), ("1",[19080,19081],CID))
        self.assertEqual(item["release_sha256"],digest((self.root/"SHA256SUMS").read_bytes()))
        self.assertIn("RELEASE_DIGEST_CHECKED", (pointer.parent/item["slot"]/"verify.log").read_text().splitlines())
        events=self.commands()
        runs=[s for s in events if s[0]=="run"]
        tasks=self.tasks()
        self.assertIn(["probe","--source","/models"],tasks)
        self.assertIn(["register","--source","/models","--registry","/state/models",
                       "--expect-id",MODEL,"--expect-sha256","f"*64],tasks)
        for params,run in zip(tasks,runs):
            customer = "type=bind,src="+str(self.models)+",dst=/models,readonly"
            self.assertEqual(customer in run,"--source" in params)
            self.assertNotIn("--download",run)
            if "--device" in run:
                self.assertIn("/dev/davinci1:/dev/davinci1:rw",run)
                self.assertIn(params[0],("doctor","up"))
        self.assertIn(CID,[s[1] for s in events if s[0]=="exec"])
        out=self.cli("status")
        self.assertIn("http://127.0.0.1:19081/healthz",out)
        self.assertNotIn("private log tail",out)
        self.cli("up",self.models,fail="空闲")
        self.cli("stop","--card",0,fail="未找到")
        self.cli("stop")
        self.assertFalse(pointer.exists())
        self.assertEqual([s for s in self.commands() if s[0]=="stop"],[["stop","--time","180",CID]])
        self.assertTrue((pointer.parent/item["slot"]/"stopped.json").is_file())
        self.cli("stop",fail="记录")

    def test_single_file_and_metadata_paths_are_exact(self):
        weight=self.models/"customer.safetensors"
        weight.touch()
        extra=self.models/"other"
        extra.touch()
        self.cli("up",weight,fail="父目录")
        extra.unlink()
        (self.models / "processor_config.json").write_text("{}")
        metadata=self.base/"front end"
        metadata.mkdir()
        self.cli("up",weight,"--metadata",metadata)
        self.assertIn(["probe","--source","/models/customer.safetensors","--metadata","/data"],self.tasks())
        self.assertTrue(any("type=bind,src="+str(metadata)+",dst=/data,readonly" in row for row in self.commands()))

    def test_never_stop_a_replacement_or_different_release(self):
        self.cli("up",self.models)
        before=json.loads(self.details.read_text())
        labels=before["Config.Labels"]
        self.assertEqual(labels["io.ascendvox.task"],"up")
        for task in (None,"","offline","online","doctor"):
            changed=dict(labels)
            if task is None:
                del changed["io.ascendvox.task"]
            else:
                changed["io.ascendvox.task"]=task
            with self.subTest(task=task):
                self.details.write_bytes(encode(dict(before,**{"Config.Labels":changed})))
                self.cli("status",fail="凭据")
                self.cli("stop",fail="凭据")
                self.assertTrue(self.active().is_file())
        for k,bad in (("Id","d"*64),("Name","/other"),("Image","sha256:"+"e"*64),
                      ("State.Running",False),("Config.Cmd",[]),("Config.Labels",{"io.ascendvox.run":"other"}),
                      ("Mounts",[]),("HostConfig.Devices",[]),("HostConfig.Privileged",True)):
            with self.subTest(k=k):
                self.details.write_bytes(encode(dict(before,**{k:bad})))
                self.cli("stop",fail="凭据|一致|/state")
        self.details.write_bytes(encode(before))
        for name in ("wrong-model","listeners"):
            self.fault.write_text(name)
            self.cli("status",fail="不一致|健康检查")
        pointer=self.active()
        original=pointer.read_bytes()
        pointer.write_bytes(encode(dict(json.loads(original),container_id="f"*64)))
        self.cli("stop",fail="凭据")
        pointer.write_bytes(original)
        (self.root / "RELEASE.json").write_bytes(encode(dict(self.info,release_id="other-version")))
        inventory(self.root)
        self.cli("stop",fail="未找到")
        self.assertNotIn("stop",[row[0] for row in self.commands()])

    def test_runtime_and_readonly_mount_policy_without_a_runc_requirement(self):
        self.fault.write_text("ascend")
        self.cli("up",self.models)
        original=json.loads(self.details.read_text())
        receipt=json.loads(self.active().read_text())
        self.assertEqual(receipt["runtime"],"ascend")
        self.assertEqual(receipt["npu_smi"],str(self.bin/"npu-smi"))
        self.assertIn("服务就绪",self.cli("status"))
        for key,value in (("HostConfig.Runtime","changed"),("HostConfig.DeviceRequests",[{"Count":1}]),
                          ("HostConfig.DeviceCgroupRules",["c *:* rw"])):
            with self.subTest(key=key):
                self.details.write_bytes(encode(dict(original,**{key:value})))
                self.cli("status",fail="设备策略")
        for target in ("/usr/local/Ascend/driver","/usr/local/bin/npu-smi"):
            for edit in (None,{"RW":True},{"Source":"/wrong"},{"Type":"volume"}):
                mounts=[m for m in original["Mounts"] if m["Destination"]!=target]
                if edit:
                    m=next(m for m in original["Mounts"] if m["Destination"]==target)
                    mounts.append(dict(m,**edit))
                with self.subTest(target=target,edit=edit):
                    self.details.write_bytes(encode(dict(original,Mounts=mounts)))
                    self.cli("status",fail="驱动挂载")
        for path,dest in (("/dev","/alias"),("/dev/davinci0","/other"),("/host","/dev/davinci0")):
            mounted=dict(Type="bind",Source=path,Destination=dest,RW=False)
            self.details.write_bytes(encode(dict(original,Mounts=original["Mounts"]+[mounted])))
            self.cli("status",fail="驱动挂载")
        self.assertNotIn("stop",[row[0] for row in self.commands()])
        self.details.write_bytes(encode(original))
        self.cli("stop")

    def test_failed_device_recheck_retains_exact_owner_for_explicit_stop(self):
        self.fault.write_text("extra-rule")
        self.cli("up",self.models,fail="设备策略")
        pointer=self.active()
        self.assertTrue(pointer.is_file())
        self.assertEqual(json.loads(pointer.read_text())["container_id"],CID)
        self.cli("status",fail="设备策略")
        self.assertNotIn("stop",[row[0] for row in self.commands()])
        self.fault.write_text("listeners")
        self.smi.write_text("unavailable")
        self.cli("stop")
        self.assertFalse(pointer.exists())
        self.assertEqual([r for r in self.commands() if r[0]=="stop"],[["stop","--time","180",CID]])

    def test_new_work_or_fault_aborts_at_next_boundary(self):
        for problem in ("cpu-race","npu","import","import-race"):
            with self.subTest(problem=problem):
                self.log.write_text("")
                self.fault.write_text(problem)
                for file in ("cpu-done","registered"):
                    (self.bin/file).unlink(missing_ok=True)
                self.cli("up",self.models,fail="空闲|退出码")
                tasks=self.tasks()
                self.assertNotIn("up",[r[0] for r in tasks if "--help" not in r])
                if problem=="cpu-race":
                    self.assertNotIn(["doctor","--npu"],tasks)
                self.assertFalse(self.details.exists())
                self.assertFalse(list(self.home.glob("*/card-*.json")))
                self.assertNotIn("stop",[r[0] for r in self.commands()])

    def test_wrong_pin_never_reaches_up(self):
        self.cli("up",self.models,"--expect-id","wsp-"+"0"*64,fail="注册回执")
        self.assertNotIn("up",[r[0] for r in self.tasks() if "--help" not in r])
        self.assertFalse(self.details.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
