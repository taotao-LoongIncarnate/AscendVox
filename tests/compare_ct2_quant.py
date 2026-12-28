"""Verify one CTranslate2 quantized round trip from a canonical FP16 snapshot.

The numerical oracle uses the source tensors and never reads the CT2 scale
fields. For existing registrations, only the relation between the two FP16
snapshots is tested. Supply --convert to include the official converter.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

MODES = ("int8", "int8_float16", "int8_float32", "int8_bfloat16", "int16")


def packed(key):
    """CT2 concatenates self Q/K/V and cross K/V before finding a common I16 scale."""
    if not key.endswith((".q_proj.weight",".v_proj.weight",".k_proj.weight")):
        return ()
    group, part, _ = key.rsplit(".",2)
    names = "qkv" if group.endswith(".self_attn") else "kv" if part != "q_proj" else ""
    return tuple(group+"."+name+"_proj.weight" for name in names)


def expected(source,key,mode):
    import numpy as np
    tensor = source.get_tensor(key)
    assert tensor.dtype==np.dtype("<f2")
    if tensor.ndim==1 or key.endswith(".embed_positions.weight"):
        if mode=="int8_bfloat16":
            # Round to nearest BF16 with ties to even before returning to FP16.
            a = tensor.astype("<f4").view("<u4")
            bits = (a+0x7fff+((a>>16)&1)) & np.uint32(0xffff0000)
            return bits.view("<f4").astype("<f2")
        return tensor
    values = tensor.astype("<f4")
    if mode=="int16":
        peak = np.max(np.abs(values))
        for other in packed(key):
            peak = max(peak,np.max(np.abs(source.get_tensor(other).astype("<f4"))))
        assert peak>0
        scale = np.float32(1024./peak)
        storage = "<i2"
    else:
        peak = np.max(np.abs(values).reshape(values.shape[0],-1),axis=1)
        peak[peak==0] = 127.
        scale = (127./peak).reshape(-1,*([1]*(values.ndim-1)))
        storage = "i1"
    values *= scale
    np.rint(values,out=values)
    # Actual integer storage discards the sign of zero.
    stored = values.astype(storage)
    return (stored.astype("<f4")/scale).astype("<f2")


def compare(base,other,mode):
    import numpy as np
    from safetensors import safe_open
    count = different = tensors = changed = 0
    maximum_abs = peak = absolute = error = energy = 0.
    with safe_open(base/"model.safetensors",framework="numpy") as src, \
            safe_open(other/"model.safetensors",framework="numpy") as dst:
        assert set(src.keys())==set(dst.keys())
        for key in src.keys():
            predicted = expected(src,key,mode)
            actual = dst.get_tensor(key)
            assert actual.shape==predicted.shape and actual.dtype==predicted.dtype
            count += actual.size
            tensors += 1
            different += int(np.count_nonzero(actual.view("<u2")!=predicted.view("<u2")))
            original = src.get_tensor(key).reshape(-1)
            for start in range(0,actual.size,1<<20):
                part = slice(start,start+(1<<20))
                converted = actual.reshape(-1)[part].astype("<f8")
                expected_part = predicted.reshape(-1)[part].astype("<f8")
                maximum_abs = max(maximum_abs,float(np.max(np.abs(converted-expected_part))))
                before = original[part].astype("<f8")
                diff = np.abs(converted-before)
                changed += int(np.count_nonzero(diff))
                peak = max(peak,float(np.max(diff)))
                absolute += float(diff.sum())
                error += float((diff*diff).sum())
                energy += float((before*before).sum())
    return dict(tensors=tensors,elements=count,different_fp16_values=different,maximum_abs=maximum_abs,
                quantization_loss=dict(changed=changed,maximum_abs=peak,mean_abs=absolute/count,
                                       relative_l2=(error/energy)**.5 if energy else None))


def convert(root,card,base,mode):
    import ctranslate2
    from ctranslate2.converters import TransformersConverter
    from models.whisper.registry import probe, register
    from models.whisper.shape import digest
    # Exercise the ordinary CLI defaults separately. Optional copy_files would
    # otherwise hide the absence of the BPE table in a standard conversion.
    settings = {} if mode=="int8" else dict(copy_files=["tokenizer.json","preprocessor_config.json"],
                                              load_as_float16=True)
    c = TransformersConverter(str(base),trust_remote_code=False,**settings)
    source = root/"model"
    c.convert(str(source),quantization=mode)
    options = {}
    if mode=="int8":
        assert not (source/"tokenizer.json").exists()
        options.update(ct2_tokenizer=base/"tokenizer.json",
                       expected_tokenizer_sha256=card["files"]["tokenizer.json"])
    preview = probe(source,**options)
    assert preview==probe(source/"model.bin",**options)
    assert preview["source_format"]=="ctranslate2-v6" and preview["weight_transform"]=="dequantize_to_fp16"
    assert not preview["weights_verified"] and not preview["device_verified"]
    pin = digest(source/"model.bin")
    receipt = register(source,root/"pool",expected=pin,**options)
    assert receipt["verified_source_sha256"]==pin and receipt["ct2"]==preview["ct2"]
    assert receipt["ct2"]["tokenizer_pin_verified"] is (mode=="int8")
    assert receipt["ct2"]["snapshot_dtype"]=="F16" and not receipt["ct2"]["runtime_precision_verified"]
    return receipt,ctranslate2.__version__


def check_metadata(card,candidate):
    assert card["spec"]==candidate["spec"],"geometry, prompt or vocabulary changed"
    for key,sha in card["files"].items():
        if key!="model.safetensors":
            assert candidate["files"][key]==sha, "metadata changed: "+key


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--registered",type=Path,required=True)
    p.add_argument("--expect-id",required=True)
    p.add_argument("--mode",choices=MODES,required=True)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--candidate",type=Path)
    target.add_argument("--convert",action="store_true")
    flags = p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    app = flags.stage/"app"
    sys.path.insert(0,str(app if (app/"models/whisper").exists() else flags.stage))
    from models.whisper.registry import verify
    card,base = verify(flags.registered,flags.expect_id)
    if card["elements"]>100_000_000:
        p.error("use Tiny or Base for the full in-memory reference")
    with tempfile.TemporaryDirectory(prefix="ct2-quant-") as work:
        root = Path(work)
        version = evidence = None
        path = flags.candidate
        if flags.convert:
            receipt,version = convert(root,card,base,flags.mode)
            path = receipt["root"]
            evidence = {k:receipt[k] for k in ("source_format","source_dtypes","weight_transform","ct2",
                        "verified_source_sha256","weights_sha256","bpe_merges_sha256")}
        candidate,other = verify(path)
        check_metadata(card,candidate)
        result = compare(base,other,flags.mode)
        assert result["elements"]==card["elements"]==candidate["elements"]
        assert verify(flags.registered,flags.expect_id)[0]==card
        assert verify(path)[0]==candidate
        print(json.dumps(dict(base=card["model_id"],candidate=candidate["model_id"],converter=version,
                              mode=flags.mode,conversion=evidence,**result),allow_nan=False))
    return int(result["different_fp16_values"]>0)


if __name__=="__main__":
    raise SystemExit(main())
