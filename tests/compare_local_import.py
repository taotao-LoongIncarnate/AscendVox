"""Compare standalone and directory import on pinned local CT2 Tiny and its FP16 registration."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--registered",type=Path,required=True)
    p.add_argument("--expect-id",required=True)
    p.add_argument("--ct2",type=Path,required=True)
    p.add_argument("--audio",type=Path,required=True,help="one short local English WAV for CPU token parity")
    args=p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    app=(args.stage/"app").resolve(strict=True)
    sys.path.insert(0,str(app))
    from faster_whisper import WhisperModel, decode_audio
    from sdk import open_whisper
    from models.whisper import registry, sources
    from models.whisper.shape import identity
    from tokenizers import Tokenizer
    import torch
    torch.set_num_threads(1)
    card,snapshot=registry.verify(args.registered,args.expect_id)
    if card["elements"]>40_000_000:
        p.error("use a registration of the pinned CT2 Tiny or Tiny.en")
    alias="tiny" if card["spec"].get("multilingual",True) else "tiny.en"
    full=sources.plan(alias)
    sources.verify_directory(args.ct2,full)
    source_ids=Tokenizer.from_file(str(args.ct2/"tokenizer.json")).encode(" the",add_special_tokens=False).ids
    audio=decode_audio(args.audio)
    assert 0<len(audio)<=480000
    rows=[]

    def cli(*params,launcher="asr.py",failure=None):
        result=subprocess.run([sys.executable,"-B",app/launcher,*params],text=True,capture_output=True)
        if failure:
            assert result.returncode==2 and failure in result.stderr and "Traceback" not in result.stderr, result.stderr[-200:]
            return
        assert result.returncode==0, result.stderr[-200:]
        return result.stdout

    for name,folder,sha,loader in (
            ("model.bin",args.ct2,full["files"]["model.bin"]["sha256"],WhisperModel),
            ("model.safetensors",snapshot,card["files"]["model.safetensors"],open_whisper)):
        direct=registry.probe(folder/name)
        assert direct==registry.probe(folder)
        assert not direct["weights_verified"] and not direct["device_verified"]
        with TemporaryDirectory(prefix="compare-import-") as tmp:
            root=Path(tmp)
            binary,meta,pool=root/"data"/name,root/"metadata",root/"registry"
            binary.parent.mkdir()
            meta.mkdir()
            for item in folder.iterdir():
                shutil.copyfile(item,binary if item.name==name else meta/item.name)
            files=["--source",binary,"--metadata",meta]
            assert json.loads(cli("probe",*files))==direct
            target=[*files,"--registry",pool,"--expect-id",args.expect_id]
            cli("register",*target,"--expect-sha256","0"*64,failure="SHA256 mismatch")
            assert not pool.exists()
            # A legal metadata-only change can keep the same shapes and source SHA256.
            cfg=meta/("config.json" if name=="model.bin" else "generation_config.json")
            original=cfg.read_bytes()
            altered=json.loads(original)
            assert altered["alignment_heads"]!=[[0,0]]
            altered["alignment_heads"]=[[0,0]]
            cfg.write_text(json.dumps(altered))
            assert registry.probe(binary,metadata_root=meta)["alignment_head_count"]==1
            target+=["--expect-sha256",sha]
            cli("register",*target,failure="different model requested")
            route=["up",*target,"--device","cpu","--engine","eager","--run",root/"route","--check"]
            cli(*route,launcher="launcher.py",failure="different model requested")
            options=dict(metadata_root=meta,registry=pool,expected_sha256=sha,expected_id=args.expect_id,
                         device="cpu",cpu_threads=1)
            try:
                loader(binary,**options)
            except ValueError as e:
                assert "different model requested" in str(e)
            else:
                raise AssertionError("different metadata passed the SDK identity check")
            assert not list(pool.iterdir())
            cfg.write_bytes(original)
            proof=json.loads(cli("register",*target))
            assert proof["model_id"]==args.expect_id and proof["verified_source_sha256"]==sha
            assert registry.verify(proof["root"],args.expect_id)[0]==card
            out=cli(*route,launcher="launcher.py")
            assert args.expect_id in out and "REGISTERED" in out
            with loader(binary,**options) as engine:
                assert engine.model_id==args.expect_id
                assert engine.hf_tokenizer.encode(" the",add_special_tokens=False).ids==source_ids
                segments,_=engine.transcribe(audio,language="en",beam_size=1,temperature=0.,max_new_tokens=64)
                tokens=[int(t) for item in segments for t in item.tokens]
                assert tokens
            rows.append(dict(format=proof["source_format"],tokens=len(tokens),token_sha256=identity(tokens),
                             bpe_merge_count=proof["bpe_merge_count"],alignment_head_count=proof["alignment_head_count"]))
            assert list(pool.iterdir())==[pool/args.expect_id]
    assert rows[0]["token_sha256"]==rows[1]["token_sha256"]
    assert registry.verify(args.registered,args.expect_id)[0]==card
    sources.verify_directory(args.ct2,full)
    print(json.dumps(dict(model_id=args.expect_id,backend="cpu",audio_samples=len(audio),results=rows,
                          source_ids=source_ids,standalone_matches_directory=True,device_verified=False)))


if __name__=="__main__":
    main()
