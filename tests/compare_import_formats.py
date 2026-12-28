"""Generate the same tiny asymmetric network in four containers. No downloads or device."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from whisper_fixture import checkpoint


def bank(n):
    """Construct a 16 kHz Slaney bank. The real GGML reader checks its pinned bytes."""
    import numpy as np
    scale=np.log(6.4)/27
    mels=np.linspace(0,15+np.log(8)/scale,n+2)
    hz=mels*(200/3)
    hz[mels>=15]=1000*np.exp((mels[mels>=15]-15)*scale)
    width=np.diff(hz)
    ramps=np.subtract.outer(hz,np.fft.rfftfreq(400,1/16000))
    raw=np.maximum(0.,np.minimum(-ramps[:-2]/width[:-1,None],ramps[2:]/width[1:,None])).astype("<f4")
    raw*=(2./(hz[2:]-hz[:-2]))[:,None]
    return raw


def to_openai(key):
    key=key.removeprefix("model.")
    for old,new in (("encoder.layer_norm","encoder.ln_post"),("decoder.layer_norm","decoder.ln"),
                    ("embed_positions.weight","positional_embedding"),("embed_tokens","token_embedding"),
                    (".layers.",".blocks."),("self_attn_layer_norm","attn_ln"),("encoder_attn_layer_norm","cross_attn_ln"),
                    ("final_layer_norm","mlp_ln"),("self_attn","attn"),("encoder_attn","cross_attn"),
                    ("q_proj","query"),("k_proj","key"),("v_proj","value"),("out_proj","out"),
                    ("fc1","mlp.0"),("fc2","mlp.2")):
        key=key.replace(old,new)
    return key


def write_ggml(path,dims,table,tok):
    vocab=tok["model"]["vocab"]
    literal=list(range(33,127))+list(range(161,173))+list(range(174,256))
    alphabet={chr(b):b for b in literal}
    alphabet.update({chr(256+i):b for i,b in enumerate(b for b in range(256) if b not in literal)})
    with path.open("xb") as f:
        def ints(*values):
            f.write(struct.pack("<"+"i"*len(values),*values))
        f.write(b"lmgg")
        ints(*dims.values(),1,dims["n_mels"],201)
        f.write(bank(dims["n_mels"]).tobytes())
        ints(len(vocab))
        for word in sorted(vocab,key=vocab.get):
            raw=bytes(alphabet[c] for c in word)
            ints(len(raw))
            f.write(raw)
        for name,w in table.items():
            wide=w.ndim==1 or name.endswith(".positional_embedding")
            data=w.numpy().astype("<f4" if wide else "<f2")
            ints(w.ndim,len(name),0 if wide else 1,*w.shape[::-1])
            f.write(name.encode("ascii"))
            f.write(data.tobytes())


@contextmanager
def fails(hint):
    try:
        yield
    except ValueError as e:
        assert hint in str(e)
        return
    raise AssertionError("expected rejection: "+hint)


def run(english,bins):
    import torch
    from safetensors.torch import load_file
    from faster_whisper import WhisperModel
    from models.whisper.registry import probe,register,verify
    from models.whisper.shape import digest

    with TemporaryDirectory(prefix="whisper-formats-") as t:
        p=Path(t)
        src,meta,pool=p/"input",p/"meta",p/"published"
        config=dict(english=english,mels=bins,width=64,encoder=3,decoder=2)
        checkpoint(src,**config)
        ref=register(src,pool)
        key=ref["model_id"]
        expected=verify(ref["root"],key)[0]
        vals=load_file(src/"model.safetensors")
        oa={to_openai(k):v for k,v in vals.items()}
        meta.mkdir()
        for cfg in src.glob("*.json"):
            shutil.copyfile(cfg,meta/cfg.name)
        cfg,gen=meta/"config.json",meta/"generation_config.json"
        a,b=json.loads(cfg.read_bytes()),json.loads(gen.read_bytes())
        a["alignment_heads"]=b.pop("alignment_heads")
        gen.write_text(json.dumps(b))
        cfg.write_text(json.dumps(a))
        dims=dict(n_vocab=a["vocab_size"],n_audio_ctx=1500,n_audio_state=64,n_audio_head=1,n_audio_layer=3,
                  n_text_ctx=448,n_text_state=64,n_text_head=1,n_text_layer=2,n_mels=bins)
        formats={}
        for label in ("ft.safetensors","pytorch_model.bin","whisper.pt","voice.ggml"):
            weight=p/Path(label).stem/label
            weight.parent.mkdir()
            if label.endswith(".safetensors"):
                shutil.copyfile(src/"model.safetensors",weight)
            elif label.endswith(".ggml"):
                write_ggml(weight,dims,oa,json.loads((src/"tokenizer.json").read_bytes()))
            elif label.endswith(".pt"):
                torch.save(dict(dims=dims,model_state_dict=oa),weight)
            else:
                torch.save(vals,weight)
            summary=probe(weight,metadata_root=meta)
            assert summary["alignment_policy"]=="normalized_table" and summary["alignment_head_count"]==1
            assert not summary["device_verified"] and not summary["weights_verified"]
            with patch("tempfile.mkdtemp",side_effect=AssertionError("duplicate checkpoint")):
                got=register(weight,pool,metadata_root=meta,expected=digest(weight),expected_id=key)
            assert got["source_format"]==summary["source_format"] and got["verified_source_sha256"]==digest(weight)
            assert verify(got["root"],key)[0]==expected
            formats[summary["source_format"]]=summary["tensor_count"]
        assert set(formats)=={"hf-safetensors","hf-torch-zip","openai-pt","whisper.cpp-ggml"}
        gen.write_text(json.dumps(dict(b,alignment_heads=[[1,0]])))
        with fails("conflicting alignment"):
            probe(weight,metadata_root=meta)
        gen.write_text(json.dumps(b))
        a.pop("alignment_heads")
        cfg.write_text(json.dumps(a))
        assert probe(weight,metadata_root=meta)["alignment_policy"]=="last_half_decoder"
        with fails("different model"):
            register(weight,pool,metadata_root=meta,expected_id=key)
        with fails("local weight file"):
            WhisperModel(src,metadata_root=meta,device="cpu")
        with fails("files="):
            WhisperModel("unused",metadata_root=meta,device="cpu",files={})
        sh=p/"sharded"
        checkpoint(sh,shard=True,**config)
        files=list(sh.glob("*.safetensors"))
        assert len(files)>1
        for f in files:
            with fails("shard"):
                probe(f)
        with patch("tempfile.mkdtemp",side_effect=AssertionError("duplicate checkpoint")):
            sharded=register(sh,pool,expected_id=key)
            # The approved copy must never mask an invalid value in a new source shard.
            with files[-1].open("r+b") as damaged:
                damaged.seek(-2,os.SEEK_END)
                damaged.write(b"\x00\x7e")
            with fails("non-finite FP16"):
                register(sh,pool,expected_id=key)
        assert sharded["model_id"]==key and sharded["files"]==len(files)
        assert verify(ref["root"],key)[0]==expected
        assert list(pool.iterdir())==[pool/key]
        return dict(english=english,mel=bins,formats=formats,model_id=key,elements=expected["elements"],
                    shards=len(files),pinned_reuse=True,alignment_conflict_rejected=True,alignment_fallback_reported=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.path.insert(0,str((args.stage/"app").resolve(strict=True)))
    import torch
    torch.set_num_threads(1)
    print(json.dumps([run(True,80),run(False,128)]))
