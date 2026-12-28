"""Round-trip a trusted Tiny registration through real Transformers single and sharded exports on CPU."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory


@contextmanager
def reject(message):
    try:
        yield
    except ValueError as exc:
        assert message in str(exc),str(exc)
    else:
        raise AssertionError("unexpected acceptance of "+message)


def rename(index,doc,names):
    for old,new in names.items():
        (index.parent/old).rename(index.parent/new)
    doc["weight_map"]={k:names.get(v,v) for k,v in doc["weight_map"].items()}
    index.write_text(json.dumps(doc))


def exercise(net,snapshot,registered,expected,*,safe,split):
    from models.whisper import registry
    from models.whisper.shape import digest, load
    with TemporaryDirectory(prefix="whisper-shards-") as tmp:
        folder=Path(tmp)
        net.save_pretrained(folder,safe_serialization=safe,max_shard_size="18MB" if split else "1GB")
        for sidecar in ("tokenizer.json","preprocessor_config.json"):
            shutil.copyfile(snapshot/sidecar,folder/sidecar)
        original="model.safetensors" if safe else "pytorch_model.bin"
        sha=None if split else digest(folder/original)
        def replay():
            proof=registry.verify_import(folder,registered.parent,expected_id=expected["model_id"],expected=sha)
            assert proof["registration_verified"] and proof["weights_verified"] and not proof["published"]
            assert proof["weights_sha256"]==expected["files"][registry.WEIGHTS]
            return proof
        proof=replay()
        row={k:proof[k] for k in ("source_format","source_dtypes","files","weights_sha256","model_id")}
        assert (row["files"]>1)==split
        if split:
            index=folder/(original+".index.json")
            doc=load(index)
            names=sorted(set(doc["weight_map"].values()))
            row.update(indexed_tensors=len(doc["weight_map"]),declared_bytes=doc["metadata"]["total_size"])
            for bad in (row["declared_bytes"]-1,True,None):
                index.write_text(json.dumps(dict(doc,metadata=dict(total_size=bad))))
                with reject("total_size"):
                    registry.probe(folder)
            index.write_text(json.dumps(doc))
            row["invalid_sizes_rejected"]=True
            if safe:
                # All tensors and index pointers still agree, but these names falsely claim an extra shard.
                wrong={n:n.replace(f"-of-{len(names):05d}",f"-of-{len(names)+1:05d}") for n in names}
                rename(index,doc,wrong)
                with reject("numbered safetensors"):
                    registry.probe(folder)
                rename(index,doc,{v:f"voice.part{i}.safetensors" for i,v in enumerate(wrong.values())})
                assert proof==replay()
                row["custom_filenames_verified"]=True
        return row


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--registered",type=Path,required=True)
    p.add_argument("--expect-id",required=True)
    a=p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1",TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0,str((a.stage/"app").resolve(strict=True)))
    import av_paths
    from models.whisper import registry
    import torch
    import transformers
    torch.set_num_threads(1)
    card,snapshot=registry.verify(a.registered,a.expect_id)
    if card["elements"]>40_000_000:
        p.error("use the default registration of Tiny or Tiny.en for this bounded test")
    net=transformers.WhisperForConditionalGeneration.from_pretrained(
        snapshot,local_files_only=True,use_safetensors=True,dtype=torch.float16,attn_implementation="eager")
    rows=[exercise(net,snapshot,a.registered,card,safe=safe,split=split)
          for safe in (True,False) for split in (False,True)]
    assert registry.verify(a.registered,a.expect_id)[0]==card
    print(json.dumps(dict(exports=rows,transformers=transformers.__version__,torch=torch.__version__,
                          source="local_reexport",device_verified=False),sort_keys=True))


if __name__=="__main__":
    main()
