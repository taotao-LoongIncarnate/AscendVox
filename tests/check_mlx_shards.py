"""Re-shard trusted, pinned Whisper weights offline using the Apple MLX and Hugging Face writers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def export(file, folder):
    """Use the official generic splitter on genuine MLX arrays. Exercise three-file affine groups."""
    from huggingface_hub import split_state_dict_into_shards_factory
    import mlx.core as mx
    from safetensors import safe_open
    from models.whisper import registry
    from models.whisper.shape import load
    source=file.parent
    for path in source.iterdir():
        if path.name in registry.SIDECARS or path.suffix==".tiktoken":
            shutil.copyfile(registry.regfile(path),folder/path.name)
    mx.set_default_device(mx.cpu)
    arrays=mx.load(str(file),format="safetensors")
    selected=sorted((name for name in arrays if name.endswith(".scales")),key=lambda k:-arrays[k].nbytes)
    order=[]
    limit=1<<20
    if selected:
        prefix=selected[0].removesuffix("scales")
        order=[prefix+suffix for suffix in ("weight","scales","biases")]
        limit=arrays[selected[0]].nbytes
    keys=order+sorted(set(arrays)-set(order))
    split=split_state_dict_into_shards_factory(
        {k:arrays[k] for k in keys},get_storage_size=lambda x:x.nbytes,
        filename_pattern="model{suffix}.safetensors",max_shard_size=limit)
    assert split.is_sharded and 2<=len(split.filename_to_tensors)<=256
    mapping=split.tensor_to_filename
    crossing=three=0
    for key in selected:
        files={mapping[key.removesuffix("scales")+suffix] for suffix in ("weight","scales","biases")}
        crossing+=len(files)>1
        three+=len(files)==3
    assert not selected or three>0
    with safe_open(file,framework="numpy") as original:
        assert set(original.keys())==set(mapping)
        for name,tensors in split.filename_to_tensors.items():
            part=folder/name
            mx.save_safetensors(str(part),{k:arrays[k] for k in tensors},metadata={"format":"mlx"})
            with safe_open(part,framework="numpy") as saved:
                assert set(saved.keys())==set(tensors)
                for key in tensors:
                    before,after=original.get_tensor(key),saved.get_tensor(key)
                    assert before.dtype==after.dtype and before.shape==after.shape and before.tobytes()==after.tobytes()
    metadata=dict(split.metadata)
    if (source/registry.INDEX).exists():
        previous=load(source/registry.INDEX)["metadata"]
        if "total_parameters" in previous:
            metadata["total_parameters"]=previous["total_parameters"]
    (folder/registry.INDEX).write_text(json.dumps(dict(metadata=metadata,weight_map=mapping),sort_keys=True))
    return dict(shards=len(split.filename_to_tensors),tensors=len(mapping),packed_matrices=len(selected),
                split_affine=crossing,three_files=three,total_size=metadata["total_size"])


def affine_oracle(file, snapshot):
    """Digest in canonical output tensor order independently of source or shard byte order."""
    from safetensors import safe_open
    from compare_mlx_weights import original
    scales,biases=hashlib.sha256(),hashlib.sha256()
    with safe_open(file,framework="numpy") as source,safe_open(snapshot/"model.safetensors",framework="numpy") as target:
        keys=set(source.keys())
        for name in sorted(target.keys()):
            key=original(name)
            prefix=key.removesuffix("weight")
            if key.endswith(".weight") and prefix+"scales" in keys:
                scales.update(source.get_tensor(prefix+"scales").tobytes())
                biases.update(source.get_tensor(prefix+"biases").tobytes())
    return scales.hexdigest(),biases.hexdigest()


def check_cli(args,folder,pool,plan,key):
    common=["--source",str(folder)]+(["--metadata",str(args.metadata)] if args.metadata else [])
    verify=["--registry",str(pool),"--expect-id",key]
    app=args.stage/"app"
    command=[sys.executable,"-B",str(app/"asr.py")]
    assert json.loads(subprocess.check_output([*command,"probe",*common]))==plan
    proof=json.loads(subprocess.check_output([*command,"register",*common,*verify,"--verify-only"]))
    assert proof["registration_verified"] and not proof["published"]
    assert proof["model_id"]==key and proof["mlx"]==plan["mlx"]
    with TemporaryDirectory(prefix="mlx-check-") as temp:
        argv=[sys.executable,"-B",str(app/"launcher.py"),"up",*common,*verify,"--device","cpu",
              "--engine","eager","--run",str(Path(temp)/"run"),"--check"]
        lines=subprocess.check_output(argv,text=True).splitlines()
        record,=(json.loads(line.removeprefix("REGISTERED ")) for line in lines if line.startswith("REGISTERED "))
        assert record["model_id"]==key and record["mlx"]==plan["mlx"]
        assert json.loads(lines[-1])["check"]=="files_only"


def check_rejections(args,folder,pool):
    """Change only the newly written temporary shards, never the original files or paired metadata."""
    from models.whisper import registry
    from models.whisper.shape import digest
    inputs=registry.plan_import(folder,metadata_root=args.metadata)
    target=pool/args.expect_id
    before=registry._registration_stamp(target,args.expect_id)
    def reject(reason,*,expected=None):
        try:
            registry.verify_import(folder,pool,metadata_root=args.metadata,
                                   expected_id=args.expect_id,expected=expected)
        except ValueError as error:
            assert reason in str(error),str(error)
        else:
            raise AssertionError("accepted invalid input: "+reason)
    @contextmanager
    def corrupt(part,mask):
        assert part.file.parent==folder and part.file in inputs.sources and not part.file.is_symlink()
        original=digest(part.file)
        with part.file.open("r+b",buffering=0) as f:
            f.seek(part.start)
            old=f.read(2)
            assert len(old)==2
            try:
                f.seek(part.start)
                f.write((int.from_bytes(old,"little")^mask).to_bytes(2,"little"))
                yield
            finally:
                f.seek(part.start)
                f.write(old)
        assert digest(part.file)==original
    reject("single-file only",expected=digest(min(inputs.sources)))
    # A one-bit perturbation of a stored FP16 coefficient changes the canonical hash.
    # Index and header digests alone do not detect this payload change.
    weight=inputs.parts["model.decoder.embed_positions.weight"].value
    with corrupt(weight,1):
        reject(registry.MISMATCH)
    cases=["single_shard_pin","changed_payload"]
    if inputs.mlx["quantization"]:
        item=next(t for t in inputs.parts.values() if t.affine and
                  len({t.value.file,t.affine[2].file,t.affine[3].file})==3)
        scale=item.affine[2]
        with scale.file.open("rb") as stream:
            stream.seek(scale.start)
            mask=int.from_bytes(stream.read(2),"little")
        with corrupt(scale,mask):
            reject("zero MLX affine scale")
        cases.append("zero_scale_in_separate_shard")
    assert list(pool.iterdir())==[target] and registry._registration_stamp(target,args.expect_id)==before
    return cases


def compare_case(args,folder):
    from compare_mlx_weights import compare,transcribe
    from models.whisper import registry
    from models.whisper.shape import digest
    source=registry.plan_import(args.source,metadata_root=args.metadata)
    assert source.mlx and len(source.sources)==1 and sum(math.prod(t.shape) for t in source.parts.values())<=100_000_000
    file,=source.sources
    assert file.name==registry.WEIGHTS and digest(file)==args.expect_sha256
    raw=registry.verify_import(args.source,metadata_root=args.metadata,expected=args.expect_sha256,expected_id=args.expect_id)
    assert raw["weights_verified"] and not raw["published"]
    stats=export(file,folder)
    stamped=registry.source_stamp(folder,args.metadata)
    plan=registry.probe(folder,metadata_root=args.metadata)
    assert not plan["weights_verified"] and plan["files"]==stats["shards"]
    proof=plan["mlx"]["shards"]
    assert proof["index_sha256"]==digest(folder/registry.INDEX)
    assert proof["total_size"]==stats["total_size"] and proof["split_affine"]==stats["split_affine"]
    with TemporaryDirectory(prefix="mlx-pool-") as tmp:
        pool=Path(tmp)
        registration=registry.register(folder,pool,metadata_root=args.metadata,expected_id=args.expect_id)
        card,snapshot=registry.verify(registration["root"],args.expect_id)
        assert all(registration[k]==raw[k] for k in ("model_id","weights_sha256","source_dtypes","source_format",
                                                       "weight_transform","bpe_merges_sha256"))
        assert registration["mlx"]==plan["mlx"] and registration["verified_source_sha256"] is None
        assert [Path(registration["root"])]==list(pool.iterdir())
        quant=registration["mlx"]["quantization"]
        if quant:
            assert (quant["scales_sha256"],quant["biases_sha256"])==affine_oracle(file,snapshot)
            assert all(quant[k]==raw["mlx"]["quantization"][k] for k in
                       ("bits","group_size","mode","groups","negative_scales","matrices"))
        replay=registry.verify_import(folder,pool,metadata_root=args.metadata,expected_id=args.expect_id)
        assert replay["registration_verified"] and replay["weights_verified"] and not replay["published"]
        assert replay["mlx"]==plan["mlx"]
        result=compare(file,snapshot,None)
        assert card["elements"]==result["elements"] and result["packed_matrices"]==stats["packed_matrices"]
        assert result["stored_different_bits"]==result["stored_max_abs"]==0
        if args.check_cli:
            check_cli(args,folder,pool,plan,args.expect_id)
            assert stamped==registry.source_stamp(folder,args.metadata)
            result["rejected"]=check_rejections(args,folder,pool)
            stamped=registry.source_stamp(folder,args.metadata)
    if args.audio:
        initial=transcribe(args,args.expect_id)
        variant=SimpleNamespace(source=folder,metadata=args.metadata,expect_sha256=None,audio=args.audio)
        assert initial==transcribe(variant,args.expect_id)
        result["audio"]=initial
    assert digest(file)==args.expect_sha256 and stamped==registry.source_stamp(folder,args.metadata)
    return dict(**result,layout=stats,source_sha256=args.expect_sha256,weights_sha256=raw["weights_sha256"],
                model_id=args.expect_id,source_format=raw["source_format"],shards=proof,cli=args.check_cli,
                release_shards_verified=False,local_reexport=True,device_verified=False,quality_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--source",type=Path,required=True,help="single-file MLX ASR directory or original MLX model.safetensors")
    p.add_argument("--metadata",type=Path,help="external HF metadata for classic MLX")
    p.add_argument("--expect-sha256",required=True,help="trusted digest of the original model.safetensors")
    p.add_argument("--expect-id",required=True,help="verified registration from the same original file")
    p.add_argument("--audio",type=Path,help="short English speech to compare CPU SDK output")
    p.add_argument("--check-cli",action="store_true",help="also exercise the packaged CLI")
    args=p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false")
    sys.path[:0]=[str((args.stage/"app").resolve(strict=True)),str(Path(__file__).resolve().parent)]
    import av_paths
    import huggingface_hub
    with TemporaryDirectory(prefix="mlx-shards-") as tmp:
        result=compare_case(args,Path(tmp))
    print(json.dumps(dict(result,huggingface_hub=huggingface_hub.__version__),allow_nan=False,sort_keys=True))


if __name__=="__main__":
    main()
