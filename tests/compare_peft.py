"""Differential LoRA import test on a local registered Tiny checkpoint, with PEFT as oracle."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import random
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


def cases(check_bias=False):
    yield "powers-of-two", {}
    yield "random-rs", dict(use_rslora=True)
    yield "mixed", dict(
        rank_pattern={"encoder.layers.0.self_attn.q_proj":1, "v_proj":2, "^model.decoder.layers.1.encoder_attn.q_proj":8},
        alpha_pattern={"self_attn.q_proj":3, r"^model\.decoder\.layers\.1\.encoder_attn\.v_proj$":7, "encoder_attn.q_proj":16},
        target_modules=["q_proj","v_proj","fc1","fc2"], layers_to_transform=[0,1], layers_pattern="layers",
        exclude_modules=["encoder.layers.1.fc1","decoder.layers.0.self_attn.v_proj"])
    yield "decoder-rs", dict(
        rank_pattern={"q_proj":9,"self_attn.v_proj":1},
        alpha_pattern={"decoder.layers.0.self_attn.v_proj":12,"decoder.layers.0.encoder_attn.v_proj":15},
        use_rslora=True, layers_to_transform=[0,1], layers_pattern=["decoder.layers"],
        exclude_modules=["self_attn.q_proj"])
    yield "all-linear", dict(target_modules="all-linear", exclude_modules=["encoder_attn.v_proj"],
                             rank_pattern={"fc1":8,"fc2":2}, alpha_pattern={"self_attn.k_proj":4})
    yield "zero-b", dict(rank_pattern={"v_proj":2}, alpha_pattern={"q_proj":5})
    if check_bias:
        # k_proj has no base bias. A full set includes every other bias, including
        # parameters outside the selected modules.
        yield "base-bias", dict(bias="all",target_modules=["q_proj","k_proj","v_proj"],layers_to_transform=[0])
        yield "scaled-bias", dict(lora_bias=True,use_rslora=True,rank_pattern={"q_proj":9,"v_proj":1},
                                  alpha_pattern={"decoder.layers.0.self_attn.v_proj":12})
        yield "combined-bias", dict(bias="all",lora_bias=True,layers_to_transform=[0,1],
                                    target_modules=["q_proj","out_proj","fc1","fc2"],
                                    alpha_pattern={"fc1":3,"fc2":6})


def check_lora_only(args, card, load_base, peft, merge_adapter):
    """Detect loss of trained base biases across a real save/reload, never accept an ambiguous adapter."""
    import torch
    from safetensors import safe_open
    options = dict(r=2,lora_alpha=4,target_modules=["q_proj","v_proj"],bias="lora_only",layers_to_transform=[0])
    model = peft.get_peft_model(load_base(),peft.LoraConfig(**options))
    trained = {}
    with torch.no_grad():
        for key,tensor in model.named_parameters():
            if key.endswith(".base_layer.bias"):
                tensor.add_(.25)
                trained[key]=tensor.detach().clone()
    assert trained
    with tempfile.TemporaryDirectory(prefix="compare-incomplete-") as tmp:
        root=Path(tmp)
        for safe in ((True,False) if args.check_torch_zip else (True,)):
            folder=root/str(safe)
            model.save_pretrained(folder,safe_serialization=safe,save_embedding_layers=False)
            try:
                merge_adapter(args.registered,folder,root/"pool",expected_id=card["model_id"])
            except ValueError as exc:
                assert "lora_only" in str(exc) and not (root/"pool").exists()
            else:
                raise AssertionError("accepted bias=lora_only")
        del model
        src=root/"True"
        with safe_open(src/"adapter_model.safetensors",framework="pt") as f:
            saved=sum(k.endswith(".bias") for k in f.keys())
        reloaded=peft.PeftModel.from_pretrained(load_base(),src,local_files_only=True)
        restored=dict(reloaded.named_parameters())
        missing=sum(not torch.equal(restored[k],v) for k,v in trained.items())
        if peft.__version__ in ("0.17.1","0.18.1"):
            assert saved==0 and missing==len(trained)
        return dict(trained=len(trained),saved=saved,different_on_reload=missing,rejected=True)


def oracle(model, peft):
    """Resolve every layer independently via PEFT's own allocation and scaling."""
    return {key.removeprefix("base_model.model."):(m.r["default"],float(m.lora_alpha["default"]),m.scaling["default"])
            for key,m in model.named_modules() if isinstance(m,peft.tuners.lora.LoraLayer)}


def compare_selectors():
    """Exercise multi-digit layer indices and every literal suffix in a Large-shaped model."""
    from peft.tuners.tuners_utils import check_target_module_exists
    from peft.utils.other import get_pattern_key
    from models.whisper import lora
    modules = []
    for stack in ("encoder","decoder"):
        for layer in range(32):
            prefix = f"model.{stack}.layers.{layer}."
            modules.extend(prefix+op for op in ("fc1","fc2"))
            for block in (("self_attn","encoder_attn") if stack=="decoder" else ("self_attn",)):
                modules.extend(prefix+block+"."+op for op in ("q_proj","k_proj","v_proj","out_proj"))
    parts = {m+".weight":None for m in modules}
    selected = set(modules)
    suffixes = {}
    for module in modules:
        for name in lora._suffixes(module):
            suffixes.setdefault(name,set()).add(module)
    checked = 0
    for key in sorted(suffixes):
        patterns = [key, key.replace(".", r"\.")+"$"]
        if key in selected:
            patterns.append("^"+key)
        for pattern in patterns:
            actual = lora._overrides({pattern:1},"rank_pattern",suffixes,selected)
            expected = {m:1 for m in modules if get_pattern_key([pattern],m)==pattern}
            assert actual == expected
            checked += 1
    rng = random.Random(48371)
    accepted = rejected = 0
    for _ in range(1000):
        names = rng.sample(["q_proj","v_proj","fc1","fc2","self_attn.k_proj","encoder_attn.v_proj",
                            "encoder_attn.out_proj","self_attn.out_proj","out_proj"],rng.randint(1,7))
        if rng.random()<.3:
            names += rng.sample(modules,rng.randint(1,4))
        layers = rng.choice([None,rng.randint(0,31),rng.sample(range(32),rng.randint(1,12))])
        pattern = rng.choice([None,"layers","decoder.layers","encoder.layers",
                              ["decoder.layers","encoder.layers"]]) if layers is not None else None
        options = dict(target_modules=names,layers_pattern=pattern,layers_to_transform=layers,
                       exclude_modules=rng.choice([None,[],["self_attn.q_proj"],["encoder_attn.v_proj"]]))
        try:
            result = lora.targets(options,parts)
        except ValueError:
            rejected += 1
            continue
        config = SimpleNamespace(**options)
        assert result == {m for m in modules if check_target_module_exists(config,m)}
        accepted += 1
    assert accepted > 500 and checked > 3000
    return dict(patterns=checked,modules=len(modules),comparisons=checked*len(modules),
                selection_matches=accepted,selection_rejections=rejected)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--registered", type=Path, required=True)
    p.add_argument("--stage", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--check-patterns", action="store_true", help="also compare synthetic layer selectors with PEFT")
    p.add_argument("--check-bias", action="store_true",
                   help="also verify complete base bias replacements, scaled B biases and lora_only loss")
    p.add_argument("--same-weights",type=Path,
                   help="replay --check-bias on a separately verified registration sharing the exact weights")
    p.add_argument("--check-torch-zip", action="store_true",
                   help="save each adapter in both PEFT formats and require identical merged checkpoints")
    args = p.parse_args(argv)
    if not __debug__:
        p.error("enable assertions")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import torch
    import peft
    from transformers import WhisperForConditionalGeneration
    from safetensors import safe_open
    sys.path.insert(0,str((args.stage/"app").resolve(strict=True)))
    from faster_whisper.ascend import merge_adapter
    from models.whisper import registry
    from models.whisper.registry import verify
    torch.manual_seed(817)
    torch.set_num_threads(1)
    card, base = verify(args.registered)
    if card["elements"] > 100_000_000:
        p.error("use a Tiny or Base checkpoint for this full in-memory control")
    if args.same_weights:
        alt,_ = verify(args.same_weights)
        if (not args.check_bias or alt["model_id"]==card["model_id"]
                or alt["files"][registry.WEIGHTS]!=card["files"][registry.WEIGHTS]):
            p.error("--same-weights requires --check-bias and a different ID with identical canonical weights")
    def load_base():
        return WhisperForConditionalGeneration.from_pretrained(
            base, local_files_only=True, dtype=torch.float32, attn_implementation="eager").eval()
    outcome = []
    for name, options in cases(args.check_bias):
        with tempfile.TemporaryDirectory(prefix="compare-peft-") as folder:
            root = Path(folder)
            params = dict(r=4, lora_alpha=8, target_modules=["q_proj","v_proj"], inference_mode=True, bias="none")
            params.update(options)
            model = peft.get_peft_model(load_base(), peft.LoraConfig(**params))
            settings = oracle(model, peft)
            changed = 0
            biases = {}
            with torch.no_grad():
                for key, tensor in model.named_parameters():
                    if ".lora_" in key or (params["bias"]=="all" and key.endswith(".bias")):
                        if name=="zero-b":
                            tensor.fill_(0 if ".lora_B." in key else .125)
                        elif name=="random-rs":
                            tensor.copy_(.005*torch.randn_like(tensor))
                        else:
                            tensor.copy_(torch.randint(-12,13,tensor.shape).float()/512)
                        changed += 1
                        if key.endswith(".bias"):
                            biases[key]=tensor.detach().clone()
            src, pool = root/"adapter", root/"output"
            model.save_pretrained(src, safe_serialization=True, save_embedding_layers=False)
            if args.check_torch_zip:
                binary = root/"binary"
                model.save_pretrained(binary, safe_serialization=False, save_embedding_layers=False)
            if "rank_pattern" in options or biases:
                # Saving a PEFT config can reorder mapping keys or expand all-linear.
                del model
                model = peft.PeftModel.from_pretrained(load_base(), src, local_files_only=True)
                assert oracle(model, peft) == settings
                reloaded = dict(model.named_parameters())
                assert all(torch.equal(reloaded[k],v) for k,v in biases.items())
                del reloaded
            reference = model.merge_and_unload(safe_merge=True).state_dict()
            plan = merge_adapter(args.registered, src, expected_id=card["model_id"], check=True)
            assert not plan["merged"] and plan["targets"]*2+len(biases) == changed and changed > 0 and not pool.exists()
            if biases:
                base_names,scaled_names=set(),set()
                for key in biases:
                    k=key.removeprefix("base_model.model.")
                    if ".lora_B." in k:
                        scaled_names.add(k.split(".lora_B.")[0]+".bias")
                    else:
                        base_names.add(k.replace(".base_layer.bias",".bias"))
                flags = {k:[k in base_names,k in scaled_names] for k in base_names|scaled_names}
                payload=json.dumps(flags,sort_keys=True,separators=(",",":")).encode()
                assert plan["bias_targets_sha256"]==hashlib.sha256(payload).hexdigest()
                assert plan["rank_one_policy"]=="outer_product"
                assert plan["base_bias_tensors"]==len(base_names) and plan["lora_bias_tensors"]==len(scaled_names)
                assert plan["bias"]==params["bias"] and plan["lora_bias"]==params.get("lora_bias",False)
                assert not params.get("lora_bias") or len(scaled_names)==plan["targets"]
            else:
                assert "bias_targets_sha256" not in plan and "rank_one_policy" not in plan
            encoded = json.dumps(settings,sort_keys=True,separators=(",",":")).encode()
            assert plan["target_settings_sha256"] == hashlib.sha256(encoded).hexdigest()
            assert Counter(settings.values()) == {(v["rank"],v["alpha"],v["scale"]):v["targets"]
                                                  for v in plan["effective_settings"]}
            if name=="mixed":
                cli = [sys.executable, "-B", str(args.stage/"app/asr.py"), "merge-adapter", "--registered",
                       str(args.registered), "--adapter", str(src), "--expect-id", card["model_id"]]
                assert json.loads(subprocess.check_output(cli+["--check"])) == plan
            def merge(pin):
                return merge_adapter(args.registered, src, pool, expected_id=card["model_id"], expected_adapter_id=pin)
            try:
                merge("lora-"+"0"*64)
            except ValueError:
                pass
            else:
                raise AssertionError("an incorrect adapter pin was accepted")
            assert not pool.exists()
            if name=="mixed":
                config = src/"adapter_config.json"
                original = config.read_bytes()
                altered = json.loads(original)
                altered["alpha_pattern"]["self_attn.q_proj"] += 1
                config.write_text(json.dumps(altered))
                try:
                    merge(plan["adapter_id"])
                except ValueError as error:
                    assert "different adapter" in str(error)
                else:
                    raise AssertionError("an altered alpha rule passed the pinned check")
                assert not pool.exists()
                config.write_bytes(original)
            # A source change after the last data block must invalidate output
            # before any registered directory becomes visible.
            if name=="powers-of-two":
                original = registry.writer
                def changed_during_read(*args, **kwargs):
                    result = original(*args, **kwargs)
                    config = src/"adapter_config.json"
                    with config.open("ab") as f:
                        f.write(b"\n")
                    return result
                with patch.object(registry,"writer",side_effect=changed_during_read):
                    try:
                        merge(plan["adapter_id"])
                    except ValueError as e:
                        assert "source changed" in str(e)
                    else:
                        raise AssertionError("changing source was published")
                assert not list(pool.iterdir())
                config = src/"adapter_config.json"
                config.write_bytes(config.read_bytes()[:-1])
            result = merge(plan["adapter_id"])
            assert result["base_id"] == card["model_id"] and result["merged"]
            assert result["changed"] == (result["model_id"] != card["model_id"])
            assert result["target_settings_sha256"] == plan["target_settings_sha256"]
            if args.check_torch_zip:
                # Never reload the ZIP through PEFT. Only the data-only importer reads its state.
                with patch.object(torch,"load",side_effect=AssertionError("unexpected torch.load")):
                    other = merge_adapter(args.registered, binary, expected_id=card["model_id"], check=True)
                    for directory, entry, kind, filename in ((src,plan,"safetensors","adapter_model.safetensors"),
                                                             (binary,other,"torch-zip","adapter_model.bin")):
                        assert entry["adapter_format"]==kind and entry["adapter_file"]==filename
                        pins={f:hashlib.sha256((directory/f).read_bytes()).hexdigest()
                              for f in ("adapter_config.json",filename)}
                        payload=json.dumps(pins,sort_keys=True,separators=(",",":")).encode()
                        assert entry["adapter_id"]=="lora-"+hashlib.sha256(payload).hexdigest()
                    assert plan["adapter_id"]!=other["adapter_id"]
                    assert all(plan[k]==other[k] for k in ("adapter_config_sha256","adapter_dtypes",
                               "target_settings_sha256","target_names_sha256","effective_settings"))
                    if biases:
                        assert other["bias_targets_sha256"]==plan["bias_targets_sha256"]
                    try:
                        merge_adapter(args.registered, binary, pool, expected_id=card["model_id"],
                                      expected_adapter_id=plan["adapter_id"])
                    except ValueError as e:
                        assert "different adapter" in str(e)
                    else:
                        raise AssertionError("a different container passed the adapter pin")
                    merged = merge_adapter(args.registered, binary, pool, expected_id=card["model_id"],
                                           expected_adapter_id=other["adapter_id"])
                    assert all(merged[k]==result[k] for k in ("model_id","weights_sha256","numeric_changes",
                                                               "signed_zero_changes","target_settings_sha256"))
                    assert list(pool.iterdir())==[Path(result["root"])]
                if name=="mixed":
                    other_cli = [str(binary) if x==str(src) else x for x in cli]
                    assert json.loads(subprocess.check_output(other_cli+["--check"]))==other
            restored, target = verify(result["root"], result["model_id"])
            if name=="mixed":
                try:
                    merge_adapter(result["root"], src, pool, expected_id=card["model_id"])
                except ValueError as error:
                    assert "different model" in str(error)
                else:
                    raise AssertionError("a same-architecture replacement base was accepted")
                assert list(pool.iterdir()) == [Path(result["root"])]
            assert verify(args.registered)[0] == card
            if card["spec"]["tied"]:
                assert torch.equal(reference.pop("proj_out.weight"), reference["model.decoder.embed_tokens.weight"])
            different = elements = numeric = bitwise = 0
            largest = 0.
            with (safe_open(target/"model.safetensors", framework="pt") as f,
                  safe_open(base/"model.safetensors", framework="pt") as before):
                assert set(f.keys()) == set(reference)
                for key in f.keys():
                    got, wanted = f.get_tensor(key), reference[key].half()
                    assert got.shape == wanted.shape and got.dtype == wanted.dtype
                    elements += wanted.numel()
                    old = before.get_tensor(key)
                    numeric += int((got != old).sum())
                    bitwise += int((got.view(torch.int16) != old.view(torch.int16)).sum())
                    different += int((got.view(torch.int16) != wanted.view(torch.int16)).sum())
                    largest = max(largest,float((got.float()-wanted.float()).abs().max()))
            assert elements == card["elements"] == restored["elements"]
            assert result["numeric_changes"] == numeric and result["signed_zero_changes"] == bitwise-numeric
            assert result["changed"] == bool(bitwise)
            if name=="zero-b":
                assert not numeric and result["warnings"]
            else:
                assert numeric > 0
            outcome.append(dict(variant=name, model_id=result["model_id"], targets=plan["targets"],
                                settings=len(plan["effective_settings"]), tensors=len(reference),
                                elements=elements, different_fp16_values=different,
                                numeric_changes=numeric, signed_zero_changes=bitwise-numeric, maximum_abs=largest))
            if args.check_torch_zip:
                outcome[-1].update(torch_zip_equal=True,adapter_formats=[plan["adapter_format"],other["adapter_format"]],
                                   distinct_adapter_ids=True)
            if biases:
                outcome[-1].update({k:plan[k] for k in ("bias","lora_bias","base_bias_tensors","rank_one_policy",
                                                        "lora_bias_tensors","bias_targets_sha256")})
                outcome[-1]["weights_sha256"]=result["weights_sha256"]
                if args.same_weights:
                    try:
                        merge_adapter(args.same_weights,src,pool,expected_id=card["model_id"],
                                      expected_adapter_id=plan["adapter_id"])
                    except ValueError as exc:
                        assert "different model" in str(exc) and list(pool.iterdir())==[Path(result["root"])]
                    else:
                        raise AssertionError("wrong base identity passed a pinned merge")
                    twice = merge_adapter(args.same_weights,src,pool,expected_id=alt["model_id"],
                                          expected_adapter_id=plan["adapter_id"])
                    assert twice["base_id"]==alt["model_id"] and twice["model_id"]!=result["model_id"]
                    assert all(twice[k]==result[k] for k in ("adapter_id","weights_sha256","numeric_changes",
                                                              "signed_zero_changes","bias_targets_sha256"))
                    second,_ = verify(twice["root"],twice["model_id"])
                    assert second["spec"]==alt["spec"] and restored["spec"]==card["spec"]
                    assert all(second["files"][k]==v for k,v in alt["files"].items() if k!=registry.WEIGHTS)
                    assert verify(args.same_weights)[0]==alt
                    outcome[-1].update(other_base=alt["model_id"],other_id=twice["model_id"],
                                       equal_weights=True,wrong_base_rejected=True)
            del reference, model
    summary = dict(base_id=card["model_id"], peft=peft.__version__,torch=torch.__version__,runs=outcome)
    if args.check_bias:
        summary["lora_only"] = check_lora_only(args,card,load_base,peft,merge_adapter)
    if args.check_patterns:
        summary["selectors"] = compare_selectors()
    print(json.dumps(summary))
    return int(any(r["different_fp16_values"] for r in outcome))


if __name__ == "__main__":
    raise SystemExit(main())
