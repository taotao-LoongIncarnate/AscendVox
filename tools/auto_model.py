#!/usr/bin/env python3
"""Preview local Whisper exports on the host. Use --register for verified Direct registration."""
import argparse
from copy import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import runpy
import sys

HERE = Path(__file__).resolve().parent
PREVIEW = runpy.run_path(str(HERE / "model_preview.py"))
SWEEP = runpy.run_path(str(HERE / "sweep_short.py"))
require = PREVIEW["require"]
REG = PREVIEW["registry"]


def add_options(p):
    p.add_argument("model", type=Path, help="local export or existing Direct registration")
    p.add_argument("--model-store", type=Path, help="private folder for Direct registrations and source indexes")
    p.add_argument("--languages", nargs="+", help="optional language subset for a new registration")
    p.add_argument("--metadata", type=Path, help="paired metadata for a file, HF checkpoint directory or classic MLX")
    p.add_argument("--expect-sha256", help="trusted SHA256 of one original base weight file, checked at registration")
    p.add_argument("--ct2-tokenizer", type=Path, help="matching tokenizer.json for CT2 exports without one")
    p.add_argument("--expect-tokenizer-sha256", help="trusted SHA256 of the original external tokenizer")
    p.add_argument("--adapter", type=Path, help="one local PEFT LoRA directory for this exact base")
    p.add_argument("--expect-adapter-id", help="optional trusted lora-... from a previous adapter check")
    p.add_argument("--expect-base-id", help="optional trusted registration ID of the supplied MODEL")
    p.add_argument("--out", type=Path, help="new private folder, defaults to a timestamped folder in HOME")
    p.add_argument("--launcher", type=Path, default=Path("start.sh"), help="outer delivery launcher")
    p.add_argument("--importer", help=argparse.SUPPRESS)


def finish(p, a):
    if a.importer and not re.fullmatch("[a-f0-9]{64}",a.importer):
        p.error("invalid importer digest")
    if (a.ct2_tokenizer is None) != (a.expect_tokenizer_sha256 is None):
        p.error("give --ct2-tokenizer and --expect-tokenizer-sha256 together")
    if a.expect_tokenizer_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", a.expect_tokenizer_sha256):
        p.error("use the complete lowercase SHA256 of the trusted tokenizer")
    if a.expect_sha256 is not None and not re.fullmatch("[a-f0-9]{64}", a.expect_sha256):
        p.error("use the complete lowercase SHA256 of the original weight file")
    if a.expect_adapter_id and (not a.adapter or not re.fullmatch("lora-[a-f0-9]{64}",a.expect_adapter_id)):
        p.error("use --adapter and a verified complete lora-... value for --expect-adapter-id")
    if a.expect_base_id and not PREVIEW["registry"].SAFE_ID.fullmatch(a.expect_base_id):
        p.error("use a complete registration ID for --expect-base-id")
    if a.languages and (len(set(a.languages)) != len(a.languages)
                        or not all(re.fullmatch("[a-z]{2,3}", x) for x in a.languages)):
        p.error("give each lowercase two- or three-letter language code once")
    if getattr(a, "docker_kit", None) is not None and (a.adapter or a.ct2_tokenizer or a.expect_base_id or a.expect_sha256 or a.model_store):
        p.error("Docker needs a self-contained export. Register via Direct and use the resulting snapshot directory")
    if a.out is None:
        a.out = Path.home() / ("ascendvox-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ"))
    for name in ("model", "out", "launcher", "metadata", "ct2_tokenizer", "adapter", "model_store"):
        value = getattr(a,name)
        if value is not None:
            if name in ("model","metadata","ct2_tokenizer","adapter","model_store") and (
                    Path(os.path.abspath(value.expanduser())) != value.expanduser().resolve()):
                p.error("supply original local files and directories, without symbolic links")
            setattr(a,name,value.expanduser().resolve())
    for folder in (a.model, a.adapter, a.metadata):
        if folder is not None and a.out.is_relative_to(folder):
            p.error("keep the output folder outside any input models or metadata")
        if a.model_store and folder and a.model_store.is_relative_to(folder):
            p.error("keep --model-store outside the source model, metadata and adapter")
    if a.model_store and a.model_store.is_relative_to(a.out):
        p.error("keep --model-store separate from the tuning folder")
    return a


def direct_home():
    """Use the same private per-user home as the Direct launcher."""
    try:
        home = Path(os.environ.get("ASCENDVOX_HOME",Path.home()/".local/share/ascendvox")).expanduser()
        if home.resolve() != home or (home.exists() and
                (home.stat().st_uid != os.getuid() or home.stat().st_mode & 0o077)):
            return None
        return home
    except OSError:
        return None


def already_adapted(model, store=None):
    # Only identify a managed registration (or its snapshot). Do not infer
    # adapter application from an arbitrary model name or architecture.
    for home in (store,direct_home()):
        if home and model.is_relative_to(home/"adapted-models"):
            parts = model.relative_to(home/"adapted-models").parts
            if parts and REG.SAFE_ID.fullmatch(parts[0]):
                return True
    # Earlier releases put the merged registration beside its Direct receipt.
    if model.parent.name=="adapted" and REG.SAFE_ID.fullmatch(model.name):
        try:
            rec = REG.load(model.parent.parent/"merge-adapter.json")
            return rec["merged"] is True and rec["model_id"]==model.name and Path(rec["root"])==model
        except (OSError,ValueError,KeyError,TypeError):
            pass
    return False


def hint(a):
    """Read data-only metadata. Never infer a successful import or measured performance."""
    a.registered = a.expect_id = a.adapter_result = None
    exists = PREVIEW["registered"](a.model)
    require(not exists or not (a.languages or a.metadata or a.ct2_tokenizer or a.expect_sha256),
            "use original registration settings with an existing model")
    if exists:
        a.registered, a.expect_id = a.model, a.model.name
        require(not a.expect_base_id or a.expect_id == a.expect_base_id, "different base model ID")
    if a.adapter:
        require(not already_adapted(a.model,a.model_store),
                "this registration already includes an adapter. Omit --adapter or supply its original base")
    summary = PREVIEW["preview"](a)
    if a.expect_sha256:
        require(summary.get("source_weight_files",1)==1,
                "--expect-sha256 applies to one weight file. For a sharded export pin --expect-base-id")
        summary["source_pin_requested"] = True
    if a.adapter:
        summary.update(adapter_requested=True, adapter_verified=False, training_base_provenance_verified=False,
                       adapter=PREVIEW["adapter_preview"](a,summary))
    a.preview = summary
    return summary.get("geometry",{}), summary.get("languages") or None


MERGE_FIELDS = ("model_id","weights_sha256","changed","numeric_changes","signed_zero_changes","weight_transform","warnings")


def merge_destination(a, adapter_id):
    """Keep derived registrations outside the customer's original, potentially read-only base."""
    home = a.model_store or direct_home()
    if home and home.is_dir():
        root = home/"adapted-models"
        index = home/"adapter-index-v1"
        if (not root.is_symlink() and not index.is_symlink() and not root.is_relative_to(a.registered)
                and not root.is_relative_to(a.adapter) and (not root.exists() or root.is_dir())):
            key = REG.identity([a.importer or REG.digest(a.launcher),a.expect_id,adapter_id])
            return root, index/(key+".json")
    return a.out/"adapted", None


def previous_merge(root, index, first):
    if index:
        try:
            rec = REG.load(index,limit=8192)
            if (rec["base_id"]==first["base_id"] and rec["adapter_id"]==first["adapter_id"]
                    and REG.SAFE_ID.fullmatch(rec["model_id"])
                    and (root/rec["model_id"]/"model.json").is_file()):
                return {key:rec[key] for key in MERGE_FIELDS}
        except (OSError,KeyError,TypeError,ValueError):
            pass
    return None


def merge(a, invoke, folder):
    """Resolve the adapter against this base, then bind the checked adapter ID to the merge."""
    cmd = ["app","--","merge-adapter","--registered",a.registered,"--expect-id",a.expect_id,"--adapter",folder]
    if a.expect_adapter_id:
        cmd += ["--expect-adapter-id",a.expect_adapter_id]
    rc, first = invoke(a,"check-adapter",[*cmd,"--check"])
    require(not rc and first["merged"] is False and first["base_id"] == a.expect_id
            and first["check"] == "structure_and_file_digests", "adapter check failed")
    adapter_id = first["adapter_id"]
    require(re.fullmatch("lora-[a-f0-9]{64}",adapter_id)
            and (not a.expect_adapter_id or adapter_id == a.expect_adapter_id), "different adapter")
    root, index = merge_destination(a,adapter_id)
    rec = previous_merge(root,index,first)
    reused = rec is not None
    if not reused:
        if index and not os.access(root if root.exists() else root.parent,os.W_OK):
            root, index = a.out/"adapted", None
        if not a.expect_adapter_id:
            cmd += ["--expect-adapter-id",adapter_id]
        rc, rec = invoke(a,"merge-adapter",[*cmd,"--registry",root])
        require(not rc and rec["merged"] is True and rec["base_id"] == a.expect_id
                and rec["adapter_id"] == adapter_id and rec["adapter_sha256"] == first["adapter_sha256"]
                and REG.SAFE_ID.fullmatch(rec["model_id"]) and Path(rec["root"]) == root/rec["model_id"],
                "adapter merge identity mismatch")
    a.adapter_result = {key:first[key] for key in ("base_id","adapter_id","adapter_format","targets",
                         "training_base_provenance_verified")}
    a.adapter_result.update({key:rec[key] for key in MERGE_FIELDS}, registration_reused=reused)
    a.registered, a.expect_id = root/rec["model_id"], rec["model_id"]
    return None if reused else index


def previous_base(a):
    """Match exact local inputs to a previously inspected model in the Direct registry."""
    # External CT2 tokenizers default to a per-run registry. Only explicit
    # model stores may share these registrations across independent runs.
    external = a.ct2_tokenizer
    if (external and not a.model_store) or a.preview["missing"] or a.preview.get("needs_registration"):
        return None
    home = a.model_store or direct_home()
    if not home or (home/"source-index-v1").is_symlink():
        return None
    if a.hf_layout:
        files = a.hf_layout["files"]  # Excludes the optimizer and other training state.
        def unchanged():
            current = PREVIEW["hf_layout"](a)
            return current and current["stamps"] == a.hf_layout["stamps"] and current["files"] == files
    else:
        roots = [a.model if a.model.is_dir() else a.model.parent]
        if a.metadata and a.metadata not in roots:
            roots.append(a.metadata)
        before = [REG.source_stamp(root) for root in roots]
        files = {f"{i}/{k}":root/k for i,root in enumerate(roots) for k in before[i]}
        def unchanged():
            return before == [REG.source_stamp(root) for root in roots]

    if external:
        # Bind only the supplied tokenizer, never unrelated files in its folder.
        # A Hub layout may reference blobs with no filename extension.
        stamp = REG._stamp(REG.regfile(external))
        model_unchanged = unchanged
        def unchanged():
            return REG._stamp(REG.regfile(external)) == stamp and model_unchanged()

    # On a miss Direct already verifies the requested single-file digest.
    # On a hit we must verify it here before using the old registration.
    pinned = None
    if a.expect_sha256:
        weights = [p for name,p in files.items() if Path(name).suffix.lower() in REG.WEIGHT_SUFFIXES | {".npz"}]
        if len(weights)!=1:
            return None
        pinned = weights[0]
    digests = {k:a.expect_sha256 if p == pinned else REG.digest(p) for k,p in files.items()}
    if external:
        digests["external/tokenizer.json"] = REG.digest(external)
        require(digests["external/tokenizer.json"] == a.expect_tokenizer_sha256,
                "original CT2 tokenizer SHA256 mismatch")
    key = REG.identity([a.importer or REG.digest(a.launcher),a.preview["source_format"],sorted(a.languages or []),digests])
    path = home/"source-index-v1"/(key+".json")
    try:
        entry = REG.load(path,limit=512)
        model_id = entry["model_id"]
        hit = (entry["source_sha256"] == key and REG.SAFE_ID.fullmatch(model_id)
               and (not a.expect_base_id or a.expect_base_id == model_id)
               and (home/"models"/model_id/"model.json").is_file())
    except (OSError,KeyError,TypeError,ValueError):
        hit = False
    if hit and pinned:
        require(REG.digest(pinned)==a.expect_sha256, "original weights SHA256 mismatch")
    require(unchanged(),"model inputs changed during source check")
    if hit:
        a.registered, a.expect_id = home/"models"/model_id, model_id
        if a.hf_layout:
            a.preview["hf_assembly"].update(hardlinked_weight_files=0,copied_bytes=0)
    return path, unchanged


def remember(path, record):
    try:
        path.parent.mkdir(mode=0o700,exist_ok=True)
        REG.emit(path,record)
    except OSError:
        pass  # Registration also works on systems with no writable source index.


def matching_base(a, models):
    """Pick at most one plausible old registration. Only Direct may confirm it."""
    p = a.preview
    if (a.expect_base_id or a.hf_layout or a.metadata or not a.model.is_dir()
            or p["source_format"] not in ("hf-safetensors","ctranslate2-v6")
            or models.is_symlink() or not models.is_dir()):
        return None
    match = None
    for root in models.iterdir():
        if not REG.SAFE_ID.fullmatch(root.name) or root.is_symlink():
            continue
        try:
            card = REG.load(root/"model.json",limit=1<<20)
            spec = card["spec"]
            if (card["model_id"] != root.name or spec["geometry"] != p["geometry"]
                    or spec["vocab"] != p["vocab_size"] or spec["tied"] != p["projection_tied"]
                    or spec.get("multilingual",True) != p["is_multilingual"]
                    or sorted(spec["prompts"]) != p["languages"]):
                continue
            REG._registration_files(root,root.name)
        except (OSError,KeyError,TypeError,ValueError):
            continue
        if match is not None:
            return None  # Do not replay the full source for each fine-tune.
        match = root
    return match


def recover_base(a, invoke, index, extra):
    try:
        if index.exists():
            return
        target = matching_base(a,index.parent.parent/"models")
    except OSError:
        return
    if not target:
        return
    if a.ct2_tokenizer:
        extra = [*extra,"--ct2-tokenizer",a.ct2_tokenizer,"--expect-tokenizer-sha256",a.expect_tokenizer_sha256]
    # RC3 rebuilds the ID without publishing or reading the snapshot. The
    # ordinary inspect below then independently checks the actual registration.
    try:
        rc, record = invoke(a,"check-source",["app","--","register","--verify-only",
                            "--source",a.model,"--expect-id",target.name,*extra])
    except Exception:
        # The model and optimize callers load independent Incomplete classes.
        # Only an actual source mismatch means we should register a new model.
        log = a.out/"check-source.log"
        mismatch = "Cannot register model: "+REG.MISMATCH
        if log.is_file() and mismatch in log.read_text(errors="replace").splitlines():
            return
        raise
    require(not rc and record["model_id"] == target.name and record["check"] == "source_only"
            and record["weights_verified"] and not record["published"]
            and record["verified_source_sha256"] == a.expect_sha256, "could not verify the source model")
    a.registered, a.expect_id = target, target.name
    a.preview["base_registration_recovered"] = True


def inspect(a, invoke):
    index = unchanged = None
    if a.model_store:
        a.model_store.mkdir(mode=0o700,parents=True,exist_ok=True)
        info = a.model_store.stat()
        require(info.st_uid==os.getuid() and not info.st_mode & 0o077,
                "use a private --model-store directory owned by this user (mode 0700)")
    if a.registered is None:
        try:
            index, unchanged = previous_base(a) or (None,None)
        except OSError:
            pass  # Index unavailable. Let Direct handle the original source.
        extra = []
        if a.expect_sha256:
            extra += ["--expect-sha256",a.expect_sha256]
        if a.languages:
            extra += ["--languages", *a.languages]
        if a.expect_base_id:
            extra += ["--expect-id",a.expect_base_id]
        if index and a.registered is None:
            recover_base(a,invoke,index,extra)
    a.preview["base_registration_reused"] = a.registered is not None
    if a.registered is None:
        with PREVIEW["registration_input"](a) as (source, metadata):
            if metadata:
                extra += ["--metadata",metadata]
            if a.ct2_tokenizer or a.model_store:
                registry = a.model_store/"models" if a.model_store else a.out/"registry"
                args = ["app","--","register","--source",source,"--registry",registry]
                if a.ct2_tokenizer:
                    args += ["--ct2-tokenizer",a.ct2_tokenizer,"--expect-tokenizer-sha256",a.expect_tokenizer_sha256]
                rc, rec = invoke(a,"register",args+extra)
                require(not rc and Path(rec["root"]) == registry/rec["model_id"],"model registration failed")
                directory = rec["root"]
            else:
                rc, rec = invoke(a,"register",["register","--model",source,*extra])
                require(not rc and rec["ok"],"model registration failed")
                directory = rec["registered"]
            # Check while staged hard links still exist, before unlink changes ctime.
            if unchanged:
                require(unchanged(), "model inputs changed during registration")
        require(not a.expect_sha256 or rec.get("verified_source_sha256") == a.expect_sha256,
                "original weight digest not confirmed by registration")
        a.registered, a.expect_id = Path(directory), rec["model_id"]
    require(a.registered.is_absolute() and a.registered.name==a.expect_id and
            (not a.expect_base_id or a.expect_id==a.expect_base_id), "invalid registration or wrong base model")
    base = a.registered
    if a.adapter:
        with PREVIEW["adapter_input"](a) as folder:
            merge_index = merge(a,invoke,folder)
    rc, info = invoke(a, "inspect", ["app", "--", "inspect", "--registered", a.registered,
                                     "--expect-id", a.expect_id, "--device", "910B3"])
    require(not rc and info["model_id"] == a.expect_id, "could not verify the selected model")
    if a.adapter:
        require(info["plan"]["weights_sha256"] == a.adapter_result["weights_sha256"],
                "different merged weights from the adapter receipt")
        require(a.adapter_layout == PREVIEW["adapter_layout"](a.adapter),"adapter changed during registration")
    if index:
        if a.preview["base_registration_reused"]:
            require(unchanged(), "model inputs changed during inspection")
        if ((not a.preview["base_registration_reused"] or a.preview.get("base_registration_recovered"))
                and base.parent == index.parent.parent/"models" and REG.SAFE_ID.fullmatch(base.name)):
            remember(index,dict(source_sha256=index.stem,model_id=base.name))
    if a.adapter:
        if merge_index:
            remember(merge_index,a.adapter_result)
        a.adapter_result["base_registered"] = str(base)
    return info


def onboard(args, invoke=SWEEP["invoke"]):
    a = copy(args)
    hint(a)
    result = dict(schema="ascendvox-model-v1", source=a.preview, preview_only=not a.register,
                  model_id=a.expect_id, device_verified=False, performance_measured=False,
                  weights_verified=False, selection=None, registered=str(a.registered) if a.registered else None)
    if not a.register:
        return dict(result,status="needs_input" if a.preview["missing"] else "preview")
    require(not a.preview["missing"], "supply the missing model inputs: " + ", ".join(a.preview["missing"]))
    require(a.launcher.is_file(),"point --launcher to the verified start.sh")
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    info = inspect(a,invoke)
    operators = [r["mode"] for r in info["operator_trials"] if r["eligible"] and r.get("mode")]
    result.update(status="registered", model_id=a.expect_id, registered=str(a.registered),
                  geometry=info["geometry"], languages=sorted(info["prompts"]), weights_verified=True,
                  weights_sha256=info["plan"]["weights_sha256"], eligible_operators=operators,
                  native_profiles=info["performance"]["profiles"], native_blockers=info["performance"]["blocked_by"],
                  adapter=a.adapter_result, folder=str(a.out))
    if a.expect_sha256:
        result["verified_source_sha256"] = a.expect_sha256
    SWEEP["save"](a.out/"report.json", result)
    return result


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    add_options(p)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan",action="store_true",help="read available local headers only (default)")
    mode.add_argument("--register",action="store_true",help="import, check weights and inspect Direct capabilities")
    a = finish(p,p.parse_args(argv))
    try:
        reply = onboard(a)
        print(json.dumps(reply,ensure_ascii=False,indent=2,allow_nan=False))
        return int(reply["status"]=="needs_input")
    except FileExistsError:
        print("Choose a new output folder / 请选择新的输出目录。",file=sys.stderr)
    except (ValueError,RuntimeError,SWEEP["Incomplete"]) as exc:
        print("Model check incomplete / 模型检查未完成。",exc,file=sys.stderr)
    except (OSError,KeyError,TypeError,IndexError,AttributeError,EOFError,OverflowError) as exc:
        print("Check model files and local logs / 请检查模型文件与本机日志。",type(exc).__name__,file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
