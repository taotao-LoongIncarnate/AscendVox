"""Build and read back two offline 910B3 kits bound to one verified application."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tempfile
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_release import ROOT, INVENTORY, check, sha
from build_validation import local_manual
import build_field_kit
import build_validation
import verify_release

PYZ = "AscendVox-910B3-ARM64.pyz"
VALIDATION = "AscendVox-validation.tar.gz"
KITS = ("DirectKit", "DockerKit")
SCHEMA = "ascendvox-customer-v1"
OUTPUTS = ("DirectKit.tar", "DockerKit.tar", "RELEASE.json", VALIDATION, "KIT-PINS.json", "ascendvox.sh")


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()


def file_digest(path):
    check(path.is_file() and path.resolve(strict=True)==path, "missing or linked build input")
    return sha(path)


def safe(name):
    rel = PurePosixPath(name)
    check(name.isascii() and not rel.is_absolute() and str(rel)==name and rel.parts
          and ".." not in rel.parts and re.fullmatch("[A-Za-z0-9_./+-]+",name),
          "invalid customer archive path")


def listing(files):
    check(files and "SHA256SUMS" not in files, "empty or recursive manifest")
    pins = {}
    for name,value in sorted(files.items()):
        safe(name)
        pins[name] = hashlib.sha256(value).hexdigest() if isinstance(value,bytes) else file_digest(value)
    return pins, "".join(pin+"  "+name+"\n" for name,pin in pins.items()).encode("ascii")


def readback(path, kit, expected):
    check(kit in KITS, "unexpected customer kit name")
    remaining = dict(expected)
    with tarfile.open(path,"r|") as archive:
        for item in archive:
            short = item.name.removeprefix(kit+"/")
            safe(short)
            check(item.name==kit+"/"+short and short in remaining and item.isfile()
                  and item.mode==(0o755 if short.endswith(".sh") else 0o644)
                  and item.uid==item.gid==item.mtime==0, "invalid or duplicate distribution member")
            with archive.extractfile(item) as content:
                check(hashlib.file_digest(content,"sha256").hexdigest()==remaining.pop(short),
                      "distribution member changed during packaging")
    check(not remaining, "incomplete distribution")


def archive(path, kit, inputs):
    """Stream large image and PYZ inputs, never extract or execute customer-supplied files."""
    check(kit in KITS, "unexpected customer kit name")
    pins, manifest=listing(inputs)
    check(len(pins)==len(inputs), "duplicate distribution entries")
    listing_pin=hashlib.sha256(manifest).hexdigest()
    with path.open("xb") as out, tarfile.open(fileobj=out,mode="w",format=tarfile.PAX_FORMAT) as tar:
        for name,value in sorted(dict(inputs,SHA256SUMS=manifest).items()):
            item=tarfile.TarInfo(kit+"/"+name)
            item.mode=0o755 if name.endswith(".sh") else 0o644
            item.size=len(value) if isinstance(value,bytes) else value.stat().st_size
            with (io.BytesIO(value) if isinstance(value,bytes) else value.open("rb")) as data:
                tar.addfile(item,data)
    readback(path,kit,dict(pins,SHA256SUMS=listing_pin))
    return dict(sha256=sha(path),bytes=path.stat().st_size,inventory_sha256=listing_pin,files=len(pins))


def check_field(kit, validation):
    """Prove that every byte consumed by the stand-alone auditor is also in the field install."""
    with zipfile.ZipFile(kit) as z:
        names=z.namelist()
        pins=json.loads(z.read("manifest.json"))
        check(sorted(names)==sorted([*pins,"manifest.json","__main__.py"]), "unexpected field members")
        expected=build_validation.inventory(validation)
        check(z.read("validation/SHA256SUMS")==expected, "field auditor inventory differs")
        for name,data in validation.items():
            key=name if name.startswith("app/") else "validation/"+name
            check(z.read(key)==data, "field tools differ from the independent auditor")
        check({"app/SHA256SUMS","dependencies.tar.gz","demo/source.json","demo/model/model.bin",
               "validation/tools/accept_whisper.py","validation/tools/check_online_release.py",
               "app/service_health.py"}<=set(pins), "field kit incomplete")


def documents():
    permitted={name for name in build_validation.FILES if name.startswith(("docs/","licenses/","examples/"))}
    permitted.update(("docs/quickstart-en.md","docs/customer-direct.md","docs/customer-docker.md","NOTICE.md","licenses/Flite.txt",
                      "deployment/field/DEMO.md","deployment/image/requirements.lock",
                      "deployment/image/dependencies.json","deployment/image/cann-arm64.json",
                      "deployment/nvidia/price-template.json","deployment/nvidia/upstream-linux-py312.in"))
    files={name:build_validation.read_file(ROOT/name) for name in sorted(permitted)}
    return {name:local_manual(name,data,permitted) if name.endswith(".md") else data
            for name,data in files.items()}


def identify(release_id, commit, tree):
    check(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,63}",release_id)
          and all(re.fullmatch("[0-9a-f]{40}",k) for k in (commit,tree)), "invalid source identity")
    return dict(schema=SCHEMA,release_id=release_id,commit=commit,tree=tree)


def launcher(release_id, index):
    """Bind the standalone launcher to the two *completed* archives."""
    check(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,63}",release_id), "invalid release ID")
    template=build_validation.read_file(ROOT/"deployment/customer/launch-template.sh").decode()
    template=template.replace("@RELEASE_ID@",release_id)
    for kind in KITS:
        for part,field in (("ARCHIVE","sha256"),("INVENTORY","inventory_sha256")):
            digest=index[kind][field]
            tag="@"+kind.removesuffix("Kit").upper()+"_"+part+"@"
            check(re.fullmatch("[0-9a-f]{64}",digest) and template.count(tag)==1,"invalid launcher pin")
            template=template.replace(tag,digest)
    return template.encode()


def assemble(args, scratch, out):
    ident=identify(args.release_id,args.commit,args.tree)
    release=args.release.resolve(strict=True)
    docker=args.docker.resolve(strict=True)
    external=args.docker_manifest_sha256
    check(re.fullmatch("[0-9a-f]{64}",external), "invalid Docker inventory pin")
    check(file_digest(release/"app/SHA256SUMS")==INVENTORY, "build and application differ")
    application=file_digest(release/"app.tgz")
    check(application==file_digest(docker/"app.tgz"), "inconsistent application archives")
    for name in ("verify_release.py","verify_container.sh"):
        check(file_digest(ROOT/"tools"/name)==file_digest(docker/name), "image verifier differs from stage")
    verified=verify_release.image(docker,True,external)
    check(verified["ok"] and verified["external_digest_checked"] and verified["deep"]
          and verified["release_sha256"]==external
          and verified["arm64_packages_checked"]==38 and verified["application"]==application,
          "no matching deep Docker verification")
    validation=build_validation.collect(release)
    build_validation.write_bundle(validation,out/VALIDATION)
    field=scratch/PYZ
    build_field_kit.build(release,field,args.arm_layer.resolve(strict=True),
                          args.demo_model.resolve(strict=True),validation=True)
    check_field(field,validation)
    info=dict(ident,app_inventory_sha256=INVENTORY,app_archive_sha256=application,
              docker_manifest_sha256=external,arm_kit_sha256=sha(field),docker_config=verified["image"],
              validation_sha256=sha(out/VALIDATION),architecture="linux/arm64",device="910B3",
              quality_approved=False,production=False)
    record=encoded(info)
    (out/"RELEASE.json").write_bytes(record)
    common=dict(documents(),**{"RELEASE.json":record})
    common["tools/regional_score.py"]=build_validation.read_file(ROOT/"tools/regional_score.py")
    index={}
    for kit,manual in zip(KITS,("customer-direct","customer-docker"),strict=True):
        files=common.copy()
        files["README.md"]=re.sub(rb"\]\((?![a-z]+:|/|#)",b"](docs/",common["docs/"+manual+".md"])
        scripts=("avctl.py","start.sh") if kit=="DirectKit" else ("docker.sh",)
        for name in scripts:
            files[name]=build_validation.read_file(ROOT/"deployment/customer"/name)
        if kit=="DirectKit":
            files[PYZ]=field
            files["tools/tune_short.py"]=build_validation.read_file(ROOT/"tools/tune_short.py")
            files["tools/recommend_short.py"]=build_validation.read_file(ROOT/"tools/recommend_short.py")
        else:
            for name in sorted(verify_release.ARTIFACTS|{"SHA256SUMS"}):
                files["docker/"+name]=docker/name
            # Re-check after all builders have completed. The outer tar must contain
            # exactly the inventory that was deep-verified, including script bytes.
            _,items=verify_release.release_files(docker,external)
            for name,value in items.items():
                check(file_digest(files["docker/"+name])==value, "Docker input changed")
        index[kit]=archive(out/(kit+".tar"),kit,files)
        if kit == "DirectKit":
            # The verified tar now owns its copy. Avoid retaining a second
            # large zipapp while streaming the independent Docker archive.
            field.unlink()
    (out/"KIT-PINS.json").write_bytes(encoded(index))
    (out/"ascendvox.sh").write_bytes(launcher(ident["release_id"],index))
    (out/"ascendvox.sh").chmod(0o755)
    _,data=listing({name:out/name for name in OUTPUTS})
    (out/"SHA256SUMS").write_bytes(data)
    return index


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("release","docker","arm-layer","demo-model","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("commit","tree","release-id","docker-manifest-sha256"):
        p.add_argument("--"+name,required=True)
    args=p.parse_args()
    os.umask(0o077)
    check(__debug__ and sys.version_info>=(3,11), "use Python 3.11+ with assertions")
    target=args.output.absolute()
    check(target.resolve()==target and not target.exists() and not target.is_symlink()
          and not any(target.is_relative_to(path.resolve()) for path in
                      (ROOT,args.release,args.docker,args.arm_layer,args.demo_model)),
          "choose a new external output path")
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        scratch=Path(temp)
        out=scratch/"out"
        out.mkdir(mode=0o700)
        index=assemble(args,scratch,out)
        check(not target.exists() and not target.is_symlink(), "destination already exists")
        out.rename(target)
    print(encoded(index).decode(),end="")


if __name__=="__main__":
    main()
