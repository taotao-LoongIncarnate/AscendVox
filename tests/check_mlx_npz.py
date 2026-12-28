"""Offline test of the two single-file names used by mlx-whisper 0.4.3."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zipfile


def verify_assets(wheel,table):
    from models.whisper.shape import digest
    assert digest(wheel)=="6b82b6597a994643a3e5496c7bc229a672e5ca308458455bfe276e76ae024489"
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read("mlx_whisper/assets/"+table.name)==table.read_bytes()
        loader=archive.read("mlx_whisper/load_models.py")
        assert loader.index(b'"weights.safetensors"')<loader.index(b'"weights.npz"')


def affine_digests(source,file):
    """Digest the source tables in the physical order of packed weight members."""
    if file.suffix==".npz":
        with zipfile.ZipFile(file) as archive:
            starts={row.filename.removesuffix(".npy"):row.header_offset for row in archive.infolist()}
    else:
        with file.open("rb") as f:
            header=json.loads(f.read(int.from_bytes(f.read(8),"little")))
        starts={k:v["data_offsets"][0] for k,v in header.items() if k!="__metadata__"}
    scales,biases=hashlib.sha256(),hashlib.sha256()
    for name in sorted(starts,key=starts.get):
        prefix=name.removesuffix("weight")
        if name.endswith(".weight") and prefix+"scales" in starts:
            scales.update(source.get_tensor(prefix+"scales").tobytes())
            biases.update(source.get_tensor(prefix+"biases").tobytes())
    return scales.hexdigest(),biases.hexdigest()


def export(source,output):
    import mlx.core as mx
    import numpy as np
    from safetensors import safe_open
    mx.set_default_device(mx.cpu)
    arrays=mx.load(str(source),format="safetensors")
    with safe_open(source,framework="numpy") as original:
        assert set(arrays)==set(original.keys())
        if output.suffix==".npz":
            mx.savez(str(output),**arrays)
            # This is the independent NumPy reader on files freshly created by the test.
            check=np.load(output,allow_pickle=False)
        else:
            # Match mlx.nn.Module.save_weights, which supplies no metadata.
            mx.save_safetensors(str(output),arrays)
            check=safe_open(output,framework="numpy")
        with check:
            assert set(check.keys())==set(arrays)
            for key in sorted(arrays):
                before=original.get_tensor(key)
                after=check[key] if output.suffix==".npz" else check.get_tensor(key)
                assert before.shape==after.shape and before.dtype==after.dtype and before.tobytes()==after.tobytes()
        return len(arrays),affine_digests(original,output)


def corrupt_temporary_archive(file,metadata):
    from models.whisper import registry
    from models.whisper.shape import digest
    pin=digest(file)
    with zipfile.ZipFile(file) as archive:
        header=archive.getinfo("decoder.positional_embedding.npy").header_offset
    with file.open("r+b",buffering=0) as stream:
        stream.seek(header+512)
        old=stream.read(1)
        assert len(old)==1
        try:
            stream.seek(-1,1)
            stream.write(bytes([old[0]^1]))
            registry.probe(file,metadata_root=metadata)
        except ValueError as error:
            assert "CRC" in str(error)
        else:
            raise AssertionError("accepted corrupt NPZ payload")
        finally:
            stream.seek(header+512)
            stream.write(old)
    assert digest(file)==pin


def run_case(args,folder,source,table,raw,name):
    from check_mlx_shards import check_cli
    from compare_mlx_weights import compare,transcribe
    from models.whisper import registry
    from models.whisper.shape import digest
    for path in (source.parent/"config.json",table):
        shutil.copyfile(path,folder/path.name)
    file=folder/name
    count,digests=export(source,file)
    pin=digest(file)
    plan=registry.probe(file,metadata_root=args.metadata)
    assert plan==registry.probe(folder,metadata_root=args.metadata)
    assert plan["files"]==1 and not plan["weights_verified"] and plan["mlx"]["tiktoken_verified"]
    quant=plan["mlx"]["quantization"]
    if quant:
        assert all(quant[k]==raw["mlx"]["quantization"][k] for k in
                   ("bits","group_size","mode","matrices","groups","negative_scales"))
        assert (quant["scales_sha256"],quant["biases_sha256"])==digests
    else:
        assert raw["mlx"]["quantization"] is None
    if file.suffix==".npz":
        assert plan["source_format"]=="mlx-whisper-npz"
        assert plan["mlx"]["npz"]==dict(npy_version="1.0",members=count,compression="stored",crc32_verified=True)
        corrupt_temporary_archive(file,args.metadata)
    else:
        assert plan["source_format"]=="mlx-whisper-safetensors" and "npz" not in plan["mlx"]
    with TemporaryDirectory(prefix="mlx-pool-") as tmp:
        pool=Path(tmp)
        opts=dict(metadata_root=args.metadata,expected_id=args.expect_id,expected=pin)
        proof=registry.register(file,pool,**opts)
        replay=registry.verify_import(folder,pool,**opts)
        assert replay["registration_verified"] and replay["weights_verified"] and not replay["published"]
        assert proof["verified_source_sha256"]==replay["verified_source_sha256"]==pin
        assert proof["mlx"]==replay["mlx"]==plan["mlx"]
        assert all(proof[k]==raw[k] for k in ("model_id","weights_sha256","source_dtypes",
                                               "weight_transform","bpe_merges_sha256"))
        card,snapshot=registry.verify(proof["root"],args.expect_id)
        result=compare(source,snapshot,None)
        assert card["elements"]==result["elements"] and result["stored_different_bits"]==result["stored_max_abs"]==0
        if args.check_cli:
            check_cli(args,folder,pool,plan,args.expect_id)
    if args.audio:
        candidate=SimpleNamespace(source=file,metadata=args.metadata,expect_sha256=pin,audio=args.audio)
        result["audio"]=transcribe(candidate,args.expect_id)
    assert digest(file)==pin
    return dict(result,source_format=proof["source_format"],source_sha256=pin,members=count,cli=args.check_cli,
                quantization=quant,archive=proof["mlx"].get("npz"),
                crc_rejection=file.suffix==".npz",model_id=args.expect_id,weights_sha256=proof["weights_sha256"])


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--source",type=Path,required=True,help="approved classic Tiny model.safetensors")
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--expect-sha256",required=True)
    p.add_argument("--expect-id",required=True)
    p.add_argument("--wheel",type=Path,help="optional local mlx_whisper-0.4.3-py3-none-any.whl for static verification")
    p.add_argument("--audio",type=Path)
    p.add_argument("--check-cli",action="store_true")
    args=p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false")
    sys.path[:0]=[str((args.stage/"app").resolve(strict=True)),str(Path(__file__).resolve().parent)]
    import av_paths
    from compare_mlx_weights import transcribe
    from models.whisper import registry
    from models.whisper.shape import digest
    assert args.source.name==registry.WEIGHTS and digest(args.source)==args.expect_sha256
    origin=registry.source_stamp(args.source,args.metadata)
    raw=registry.verify_import(args.source,metadata_root=args.metadata,expected=args.expect_sha256,expected_id=args.expect_id)
    assert raw["source_format"]=="mlx-whisper-safetensors" and raw["geometry_family"]=="tiny"
    assert raw["weights_verified"] and not raw["published"]
    table,=args.source.parent.glob("*.tiktoken")
    if args.wheel:
        verify_assets(args.wheel,table)
    baseline=transcribe(args,args.expect_id) if args.audio else None
    rows={}
    for name in ("weights.safetensors","weights.npz"):
        with TemporaryDirectory(prefix="mlx-legacy-") as tmp:
            rows[name]=run_case(args,Path(tmp),args.source,table,raw,name)
            assert rows[name].get("audio")==baseline
    assert origin==registry.source_stamp(args.source,args.metadata) and digest(args.source)==args.expect_sha256
    print(json.dumps(dict(cases=rows,wheel_verified=bool(args.wheel),source_sha256=args.expect_sha256,
                          local_reexport=True,release_archive_verified=False,quality_verified=False,
                          device_verified=False),allow_nan=False,sort_keys=True))


if __name__=="__main__":
    main()
