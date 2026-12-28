"""Offline CPU migration rehearsal on Tiny, including an optional calibration and profile replay."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from compare_ct2_quant import check_metadata, convert


@contextmanager
def rejected(message):
    try:
        yield
    except ValueError as exc:
        assert message in str(exc), str(exc)[:150]
    else:
        raise AssertionError("expected rejection: "+message)


def controls(folder,donor,options,proof,card,pool):
    from models.whisper import registry, ct2
    from models.whisper.shape import digest
    from tokenizers import Tokenizer

    def check(**extra):
        return registry.probe(folder,**options,**extra)

    with rejected("missing CT2 tokenizer"):
        registry.probe(folder)
    with rejected("together"):
        registry.probe(folder,ct2_tokenizer=donor)
    with rejected("SHA256 mismatch"):
        registry.register(folder,pool,expected="0"*64,**options)
    # A genuine change of BPE order/content can preserve every vocabulary ID.
    raw = donor.read_bytes()
    before = Tokenizer.from_file(str(donor))
    altered = json.loads(raw)
    merges = altered["model"]["merges"]
    first = "Ġ t" if isinstance(merges[0],str) else ["Ġ","t"]
    if first in merges:
        merges.remove(first)
    else:
        merges.insert(0,first)
    donor.write_text(json.dumps(altered),encoding="utf8")
    after = Tokenizer.from_file(str(donor))
    assert before.get_vocab()==after.get_vocab()
    ids = [tok.encode(" the",add_special_tokens=False).ids for tok in (before,after)]
    assert ids[0]!=ids[1] and all(tok.decode(row)==" the" for tok,row in zip((before,after),ids))
    with rejected("tokenizer SHA256 mismatch"):
        check()
    # Even a newly supplied file pin must not override the expected canonical model ID.
    with rejected("different model requested"):
        registry.register(folder,pool,ct2_tokenizer=donor,expected_tokenizer_sha256=digest(donor),
                          expected_id=proof["model_id"])
    donor.write_bytes(raw)
    original_writer = registry.writer

    def mutate(*args):
        result = original_writer(*args)
        donor.write_bytes(raw+b"\n")
        return result

    with patch.object(registry,"writer",mutate),rejected("source changed during import"):
        registry.register(folder,pool,**options)
    donor.write_bytes(raw)
    vocab = folder/"vocabulary.json"
    original = vocab.read_bytes()
    words = json.loads(original)
    words[1],words[2] = words[2],words[1]
    vocab.write_text(json.dumps(words),encoding="utf8")
    with rejected("vocabulary and tokenizer IDs differ"):
        check()
    vocab.write_bytes(original)
    config = folder/"config.json"
    original = config.read_bytes()
    conf = json.loads(original)
    for bad in (False,[card["spec"]["eos"]],[True],[50259,50259]):
        config.write_text(json.dumps(dict(conf,lang_ids=bad)),encoding="utf8")
        with rejected("invalid CT2 language IDs"):
            check()
    if card["spec"].get("multilingual",True):
        config.write_text(json.dumps(dict(conf,lang_ids=conf["lang_ids"][1:])),encoding="utf8")
        with rejected("language missing from CT2 config"):
            check(languages=["en"])
    config.write_text(json.dumps(dict(conf,suppress_ids=[card["spec"]["eos"]])),encoding="utf8")
    with rejected("impossible output mask"):
        check()
    for key in ("suppress_ids","suppress_ids_begin"):
        config.write_text(json.dumps(dict(conf,**{key:False})),encoding="utf8")
        with rejected("invalid CT2 "+key+" list"):
            check()
    config.write_text(json.dumps(dict(conf,alignment_heads=[[0,card["spec"]["geometry"]["decoder_attention_heads"]]])),
                      encoding="utf8")
    with rejected("invalid timing attention heads"):
        check()
    config.write_bytes(original)
    binary = folder/"model.bin"
    item = next(t for t in ct2.table(binary).values() if t.dtype=="I8" and t.scale)
    with binary.open("r+b",buffering=0) as stream:
        off = item.scale[0]
        stream.seek(off)
        value = stream.read(4)
        stream.seek(off)
        stream.write(bytes(4))
        with rejected("invalid CT2 dequantization scale"):
            check()
        stream.seek(off)
        stream.write(value)
    assert digest(binary)==proof["verified_source_sha256"]
    assert list(pool.iterdir())==[pool/proof["model_id"]]
    colocated = folder/"tokenizer.json"
    shutil.copyfile(donor,colocated)
    with rejected("cannot override"):
        check()
    bundled = registry.register(folder,pool,expected_id=proof["model_id"])
    assert bundled["ct2"]["tokenizer_origin"]=="source"
    assert bundled["weights_sha256"]==proof["weights_sha256"]
    colocated.unlink()
    return dict(original_ids=ids[0],other_ids=ids[1],same_vocabulary=True,bpe_pin_rejected=True,
                model_id_rejected=True,source_mutation_rejected=True,bundled_same_id=True,
                vocabulary_language_mask_and_scale_rejected=True)


def entrypoints(app,root,donor,options,proof,pool):
    from models.whisper import registry
    from faster_whisper import WhisperModel
    binary = root/"model/model.bin"
    metadata = root/"metadata"
    metadata.mkdir()
    for name in ("config.json","vocabulary.json"):
        (binary.parent/name).rename(metadata/name)
    source = ["--source",binary,"--metadata",metadata,"--ct2-tokenizer",donor,
              "--expect-tokenizer-sha256",options["expected_tokenizer_sha256"]]
    target = [*source,"--expect-sha256",proof["verified_source_sha256"],"--expect-id",proof["model_id"],
              "--registry",pool]

    def cli(*args,exe="asr.py",failure=None):
        result = subprocess.run([sys.executable,"-B",app/exe,*args],text=True,capture_output=True)
        if failure:
            assert result.returncode==2 and failure in result.stderr and "Traceback" not in result.stderr
        else:
            assert result.returncode==0, result.stderr[-200:]
        return result.stdout

    cli("probe",*source[:-1],"0"*64,failure="tokenizer SHA256 mismatch")
    assert json.loads(cli("probe",*source))==registry.probe(binary,metadata_root=metadata,**options)
    assert json.loads(cli("register",*target))==proof
    output = cli("up",*target,"--device","cpu","--engine","eager","--check","--run",root/"route",
                 exe="launcher.py")
    assert proof["model_id"] in output and "REGISTERED" in output
    with rejected("cannot override a registration"):
        WhisperModel(proof["root"],device="cpu",**options)
    with rejected("do not mix"):
        WhisperModel(binary,files={},device="cpu",**options)
    with WhisperModel(binary,metadata_root=metadata,registry=pool,device="cpu",cpu_threads=1,
                      expected_id=proof["model_id"],expected_sha256=proof["verified_source_sha256"],
                      **options) as model:
        assert model.model_id==proof["model_id"] and model.compute_type=="float16"
        assert model.calibration is None and model._owner.torch.get_num_threads()==1


def calibrate(root,flags,proof):
    from faster_whisper import WhisperModel
    from models.whisper.shape import identity
    import calibration
    import calib813
    train = flags.calibration_manifest
    test = flags.validation_manifest
    run = root/"training"
    model = Path(proof["root"])
    args = dict(device="cpu",cpu_threads=1)
    with rejected("held-out audio overlaps calibration"):
        WhisperModel(model,run_dir=root/"overlap",calibration_manifest=train,validation_manifest=train,**args)
    with WhisperModel(model,run_dir=run,calibration_manifest=train,validation_manifest=test,**args) as engine:
        tuning = json.loads((run/"tuning.json").read_bytes())
        inventory = engine._ctx.runtime["code_sha256"]
        assert engine.calibration.get("sha256")==tuning["sha256"],engine.calibration.get("reason")
        assert engine.calibration["active"] is (tuning["status"]=="accepted")
        assert engine.calibration["selected_layers"]==tuning["selected_layers"]
        # Match the held-out partition by PCM identity, never by request name.
        languages = engine._ctx.plan["languages"]
        _,held = calib813._samples(list(calibration.audio(train,languages)),
                    list(calibration.audio(test,languages)) if test else None,engine._ctx.geom.max_source_positions*320)
        assert len(held)==tuning["validation"]["count"]
    assert model.name!=flags.expect_id
    pin = tuning["sha256"]
    replay = dict(calibration_profile=run/"calibration",calibration_sha256=pin)
    for name,source,sha,why in (("wrong-model",flags.registered,pin,"live weights differ"),
                               ("wrong-pin",model,"0"*64,"profile digest mismatch")):
        with WhisperModel(source,run_dir=root/name,**dict(replay,calibration_sha256=sha),**args) as engine:
            assert not engine.calibration["active"] and why in engine.calibration["reason"]
    bind = calibration.bind

    def different_inventory(ctx):
        original = bind(ctx)
        return dict(original,runtime=dict(original["runtime"],code_sha256="0"*64))

    with patch.object(calibration,"bind",different_inventory):
        with WhisperModel(model,run_dir=root/"wrong-runtime",**replay,**args) as engine:
            assert not engine.calibration["active"] and "runtime" in engine.calibration["reason"]
    rows = []
    for name,settings in (("native",{}),("replay",replay)):
        with WhisperModel(model,expected_id=model.name,run_dir=root/name,**settings,**args) as engine:
            assert engine.compute_type=="float16"
            if settings:
                assert engine._ctx.runtime["code_sha256"]==inventory,"runtime changed during calibration"
                assert engine.calibration.get("sha256")==pin,engine.calibration.get("reason")
                assert engine.calibration["selected_layers"]==tuning["selected_layers"]
            pcm,lang = held[0]
            row = calib813._infer(engine._owner,pcm,lang)
            assert row["eos"] and row["tokens"]
            rows.append(identity([row["tokens"],row["eos"],row.get("prompt"),row.get("text")]))
            state = calib813.status(engine._owner)
            assert state["active"]==bool(settings and tuning["selected_layers"])
            if state["active"]:
                assert state["hits"]==1 and state["bypassed"]==state["fallback_count"]==0
    assert rows[0]==rows[1]
    return dict(status=tuning["status"],profile_sha256=pin,runtime_inventory_sha256=inventory,
                calibration_count=tuning["calibration_count"],
                validation=tuning["validation"],proposed=tuning["proposed_layers"],
                selected=tuning["selected_layers"],replay_operator=state["status"],replay_hits=state.get("hits",0),
                native_and_replay_match=True,overlap_rejected=True,wrong_pin_model_and_runtime_inactive=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--registered",type=Path,required=True)
    p.add_argument("--expect-id",required=True)
    p.add_argument("--calibration-manifest",type=Path)
    p.add_argument("--validation-manifest",type=Path)
    flags = p.parse_args()
    if not __debug__ or flags.validation_manifest and not flags.calibration_manifest:
        p.error("enable assertions and supply training data for validation")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    app = (flags.stage/"app").resolve(strict=True)
    sys.path.insert(0,str(app))
    import av_paths
    from models.whisper import registry
    import torch
    torch.set_num_threads(1)
    card,base = registry.verify(flags.registered,flags.expect_id)
    if card["elements"]>40_000_000:
        p.error("use the registered CT2 Tiny or Tiny.en with its full default vocabulary and language list")
    with TemporaryDirectory(prefix="ct2-migration-") as folder, redirect_stdout(sys.stderr):
        root = Path(folder)
        proof,version = convert(root,card,base,"int8")
        check_metadata(card,registry.verify(proof["root"],proof["model_id"])[0])
        donor = root/"donor/tokenizer.json"
        donor.parent.mkdir()
        shutil.copyfile(base/"tokenizer.json",donor)
        options = dict(ct2_tokenizer=donor,expected_tokenizer_sha256=card["files"]["tokenizer.json"])
        checks = controls(root/"model",donor,options,proof,card,root/"pool")
        entrypoints(app,root,donor,options,proof,root/"pool")
        result = calibrate(root,flags,proof) if flags.calibration_manifest else None
        assert registry.verify(flags.registered,flags.expect_id)[0]==card
        assert registry.verify(proof["root"],proof["model_id"])[0]["files"]["model.safetensors"]==proof["weights_sha256"]
    print(json.dumps(dict(base=flags.expect_id,model_id=proof["model_id"],converter=version,
                          controls=checks,split_metadata_cli_up_and_sdk=True,calibration=result,backend="cpu",
                          npu_verified=False,asr_quality_verified=False),allow_nan=False))


if __name__=="__main__":
    main()
