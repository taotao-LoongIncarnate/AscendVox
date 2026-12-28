"""Offline OpenAI release audit or a Tiny .pt / independent public CT2 comparison on CPU."""
import argparse
import ast
import base64
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory


RELEASE_SHA256="37a91a3921809d9f44748ffc73c0a55c9f366c85a3ef5c2ae0cc09540432eb96"


def audit(sdist,metadata):
    """Read only pinned source literals and tokenizer bytes. Never execute or extract the archive."""
    from models.whisper import registry, sources, mlx_weights
    from models.whisper.shape import identity
    assert not sdist.is_symlink() and sdist.is_file() and sdist.stat().st_size==803191
    raw=sdist.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==RELEASE_SHA256 and sources.OPENAI_RELEASE=="20250625"
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as archive:
        def read(name):
            member=archive.getmember("openai_whisper-20250625/whisper/"+name)
            assert member.isfile() and 0<member.size<=1<<20
            return archive.extractfile(member).read()
        code=ast.parse(read("__init__.py"))
        def constant(name):
            node,=[n for n in code.body if isinstance(n,ast.Assign) and len(n.targets)==1 and
                   isinstance(n.targets[0],ast.Name) and n.targets[0].id==name]
            return ast.literal_eval(node.value)
        urls=constant("_MODELS")
        heads=constant("_ALIGNMENT_HEADS")
        tables={lang:read("assets/"+lang+".tiktoken") for lang in ("gpt2","multilingual")}
    for alias,original in (("large","large-v3"),("turbo","large-v3-turbo")):
        assert urls.pop(alias)==urls[original]
    assert urls.keys()==sources.OPENAI_PT.keys()
    rows={}
    verified_tables={}
    for key,url in urls.items():
        assert url==f"https://openaipublic.azureedge.net/main/whisper/models/{sources.OPENAI_PT[key]}/{key}.pt"
        repo="openai/whisper-"+("large" if key=="large-v1" else key)
        plan=sources.plan(repo,metadata_only=True)
        root=sources.verify_directory(metadata/repo,plan)
        data,spec,geom=registry.read_metadata(root,None)
        mask=gzip.decompress(base64.b85decode(heads[key]))
        width=geom.decoder_attention_heads
        assert len(mask)==width*geom.decoder_layers and set(mask)<={0,1}
        pairs=[[i//width,i%width] for i,enabled in enumerate(mask) if enabled]
        assert pairs==data["generation_config.json"]["alignment_heads"]
        english=key.endswith(".en")
        assert english!=spec.get("multilingual",True)
        expected=tables["gpt2" if english else "multilingual"]
        tokenizer=data["tokenizer.json"]
        vocab=tokenizer["model"]["vocab"]
        merges=registry.merge_pairs(tokenizer["model"]["merges"])
        signature=identity([vocab,merges,spec["eos"]])
        if signature not in verified_tables:
            verified_tables[signature]=mlx_weights.derive_ranks(vocab,merges,spec["eos"])
        digest=hashlib.sha256(expected).hexdigest()
        assert verified_tables[signature]==(len(expected),digest)
        assert mlx_weights.vocabulary(tokenizer,spec,None)==digest
        rows[key]=dict(metadata_repo=repo,metadata_revision=plan["revision"],tiktoken_sha256=digest,
                       archive_pin=sources.OPENAI_PT[key],matched_alignment_heads=len(pairs))
    return dict(release_sha256=RELEASE_SHA256,metadata=rows,weights_verified=False)


def compare(a,tmp):
    from faster_whisper import WhisperModel, decode_audio
    from models.whisper import registry, sources
    from models.whisper.shape import digest, identity
    import torch
    torch.set_num_threads(1)
    pair=sources.identify_openai_pt(a.source)
    key=pair["checkpoint"]
    assert key in ("tiny","tiny.en"),"only Tiny or Tiny.en are exercised by this control"
    archive_sha=pair["archive_sha256"]
    repo=pair["metadata_repo"]
    official=sources.plan(repo,metadata_only=True)
    meta=sources.verify_directory(a.metadata_root/repo,official)
    control=sources.plan(key)
    sources.verify_directory(a.ct2,control)
    # Build a regular-file cache with only the four pinned sidecars. No source weight copies.
    hub=tmp/"hub"
    src=hub/("models--"+repo.replace("/","--"))/"snapshots"/official["revision"]
    shutil.copytree(meta,src)
    out=io.StringIO()
    with redirect_stdout(out):
        assert sources.main(["--for-openai-pt",str(a.source),"--from-hub-cache",str(hub)])==0
    fetched=json.loads(out.getvalue())
    assert fetched["openai_pt"]==pair and fetched["verified"] and fetched["metadata_only"]
    assert set(fetched["files"])==set(registry.AUX) and not (set(fetched["files"])&sources.WEIGHTS)
    pool=tmp/"pool"
    direct=registry.register(a.source,pool,metadata_root=meta,expected=archive_sha)
    auto=registry.register(a.source,pool,expected_id=direct["model_id"])
    assert auto==dict(direct,openai_pt=dict(pair,metadata_source="pinned_cache",metadata_verified=True))
    replay=registry.verify_import(a.source,pool,expected_id=direct["model_id"],expected=archive_sha)
    assert replay["registration_verified"] and not replay["published"]
    assert all(replay[k]==v for k,v in auto.items())
    independent=registry.register(a.ct2,pool,expected=control["files"]["model.bin"]["sha256"])
    assert auto["weights_sha256"]==independent["weights_sha256"]
    assert auto["model_id"]!=independent["model_id"]
    pcm=decode_audio(a.audio)
    assert 0<len(pcm)<=480000
    results={}
    for entry in (auto,independent):
        card,_=registry.verify(entry["root"],entry["model_id"])
        assert card["files"][registry.WEIGHTS]==entry["weights_sha256"]
        pt=entry is auto
        with WhisperModel(a.source if pt else entry["root"],registry=pool,device="cpu",cpu_threads=1,
                          expected_id=entry["model_id"],expected_sha256=archive_sha if pt else None) as model:
            assert model.model_id==entry["model_id"] and model.compute_type=="float16"
            ids=model.hf_tokenizer.encode(" the",add_special_tokens=False).ids
            segments,_=model.transcribe(pcm,language="en",beam_size=1,temperature=0.,max_new_tokens=96)
            tokens=[int(t) for segment in segments for t in segment.tokens]
            assert tokens
        results[entry["source_format"]]=dict(model_id=entry["model_id"],elements=card["elements"],
            source_sha256=entry["verified_source_sha256"],space_the=ids,token_count=len(tokens),
            token_sha256=identity(tokens),bpe_merges_sha256=entry["bpe_merges_sha256"])
    assert len({entry["token_sha256"] for entry in results.values()})==1
    assert sources.identify_openai_pt(a.source)==pair
    sources.verify_directory(a.ct2,control)
    sources.verify_directory(meta,official)
    return dict(openai_pt=auto["openai_pt"],cpu="float16",samples=len(pcm),audio_sha256=digest(a.audio),
                cached_equals_explicit=True,weights_sha256=auto["weights_sha256"],results=results,
                weights_verified=True,registration_verified=True,quality_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--metadata-root",required=True,type=Path,help="pinned metadata in ROOT/openai/whisper-*")
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--release",type=Path,help="official openai_whisper-20250625.tar.gz, no installation needed")
    mode.add_argument("--source",type=Path,help="official standalone Tiny or Tiny.en .pt")
    p.add_argument("--ct2",type=Path,help="corresponding full pinned CT2 export")
    p.add_argument("--audio",type=Path,help="short English WAV for CPU token parity")
    a=p.parse_args()
    if not __debug__ or (a.source and not (a.ct2 and a.audio)) or (a.release and (a.ct2 or a.audio)):
        p.error("enable assertions and use --release alone or --source with --ct2 and --audio")
    os.umask(0o077)
    sys.path.insert(0,str((a.stage/"app").resolve(strict=True)))
    with TemporaryDirectory(prefix="whisper-pt-") as folder:
        tmp=Path(folder).resolve()
        os.environ.update(HF_HOME=str(tmp/"hf"),WHISPER_MODEL_CACHE=str(tmp/"cache"),HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false",
                          OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        import av_paths
        report=audit(a.release,a.metadata_root) if a.release else compare(a,tmp)
        print(json.dumps(dict(report,device_verified=False),sort_keys=True))


if __name__=="__main__":
    main()
