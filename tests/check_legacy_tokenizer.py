"""Reproduce Whisper's local five-file exports against both upstream tokenizer classes. No downloads."""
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


SAMPLES = (
    " the", "the time to tell them the truth", "I can't, won't, shouldn't!", "  space  1234",
    "Français déjà vu", "Español, português", "中文 English 混排", "العربية", "かなカナ", "🚀🎙️",
    "<|notimestamps|>", "<|0.00|>", "<|12.34|>", "<|30.00|>",
)


def sha(obj):
    data = json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()+b"\n"
    return hashlib.sha256(data).hexdigest()


def sidecars(source, destination):
    for name in ("config.json","generation_config.json","preprocessor_config.json"):
        shutil.copyfile(source/name,destination/name)


def variants(folder, english):
    """Exercise explicit prefix controls and a pre-decoder export using only local synthetic changes."""
    from transformers import WhisperTokenizer, WhisperTokenizerFast
    from models.whisper import legacy_tokenizer as lt
    cfg = json.loads((folder/"tokenizer_config.json").read_bytes())
    roles = json.loads((folder/"special_tokens_map.json").read_bytes())
    results = {}
    with TemporaryDirectory(prefix="whisper-options-") as tmp:
        target = Path(tmp)
        for name in lt.FILES:
            shutil.copyfile(folder/name,target/name)
        def save(config,special):
            (target/"tokenizer_config.json").write_text(json.dumps(config))
            (target/"special_tokens_map.json").write_text(json.dumps(special))
            return (WhisperTokenizer.from_pretrained(target,local_files_only=True),
                    WhisperTokenizerFast.from_pretrained(target,local_files_only=True))
        slow,fast = save(dict(cfg,add_prefix_space=True),roles)
        a,b = (t.encode(" the",add_special_tokens=False) for t in (slow,fast))
        assert a!=b
        try:
            lt.rebuild(target)
        except ValueError as exc:
            assert "leading whitespace" in str(exc)
        else:
            raise AssertionError("ambiguous leading whitespace was silently reconstructed")
        results.update(ambiguous_prefix_rejected=True,fast_space_the=b,slow_space_the=a)
        if english:
            assert "added_tokens_decoder" in cfg
            older = dict(cfg)
            decoder = older.pop("added_tokens_decoder")
            markers = [v["content"] for v in decoder.values() if v["special"] and v["content"]!=lt.EOT]
            stop = dict(content=lt.EOT,lstrip=False,rstrip=False,normalized=True,single_word=False)
            older.update({k:dict(stop,__type="AddedToken") for k in ("bos_token","eos_token","unk_token")})
            older.update(return_attention_mask=False,pad_token=None)
            names = dict(additional_special_tokens=markers,bos_token=stop,eos_token=lt.EOT,
                         unk_token=lt.EOT,pad_token=lt.EOT)
            slow,fast = save(older,names)
        else:
            slow,fast = save(dict(cfg,language="Chinese",task="translate",predict_timestamps=True),roles)
        data,proof = lt.rebuild(target)
        assert data==json.loads(fast.backend_tokenizer.to_str())
        assert proof["prefix_ids"]==slow.prefix_tokens==fast.prefix_tokens
        assert proof["added_token_policy"]==("standard_role_map" if english else "explicit_decoder")
        for text in SAMPLES:
            assert fast.encode(text)==slow.encode(text)
        results.update(policy=proof["added_token_policy"],explicit_prefix=proof["prefix_ids"])
    return results


def audio_comparison(audio, pair, legacy, pool, rebuilt):
    """CPU smoke with one short English sample. Report hashes, never audio or transcript text."""
    from faster_whisper import WhisperModel, decode_audio
    from models.whisper.shape import digest, identity
    import torch
    torch.set_num_threads(1)
    file,registered,archive = pair
    pcm = decode_audio(audio)
    assert 0<len(pcm)<=480000, "supply at most 30 s of English speech"
    def run(source, key, **options):
        with WhisperModel(source,device="cpu",registry=pool,cpu_threads=1,expected_id=key,**options) as model:
            assert model.model_id==key and model.compute_type=="float16"
            segments,_ = model.transcribe(pcm,language="en",beam_size=1,temperature=0.,max_new_tokens=96)
            return [(s.text,float(s.start),float(s.end),[int(t) for t in s.tokens]) for s in segments]
    before = run(registered,registered.name)
    assert before==run(file,rebuilt,metadata_root=legacy,expected_sha256=archive["archive_sha256"])
    with file.open("rb") as stream:
        files = {p.name:p.read_bytes() for p in legacy.iterdir()}
        files[file.name] = stream
        assert before==run("local",rebuilt,files=files) and stream.tell()==0
    tokens = [t for _,_,_,ids in before for t in ids]
    assert tokens, "sample produced no tokens"
    return dict(audio_sha256=digest(audio),samples=len(pcm),segments=len(before),
                token_count=len(tokens),token_sha256=identity(tokens),segments_sha256=identity(before),
                files_equal=True,explicit_metadata_equal=True,quality_verified=False)


def full_comparison(temp, source, pair, legacy, slow, fast, original_sha, reconstructed_sha, audio):
    from models.whisper import registry
    file,registered,archive = pair
    signature = archive["archive_sha256"]
    def replay(folder, target):
        proof = registry.verify_import(file,target.parent,metadata_root=folder,expected=signature,
                                       expected_id=target.name)
        assert proof["weights_verified"] and proof["registration_verified"] and not proof["published"]
        return proof
    orig = replay(source,registered)
    assert "legacy_tokenizer" not in orig
    modern = temp/"modern"
    fast.save_pretrained(modern,legacy_format=False)
    sidecars(source,modern)
    assert sha(json.loads((modern/"tokenizer.json").read_bytes()))==reconstructed_sha
    first = registry.probe(file,metadata_root=legacy)
    pool = temp/"registry"
    merged = registry.register(file,pool,metadata_root=legacy,expected=signature)
    actual = Path(merged["root"])
    assert first["legacy_tokenizer"]==merged["legacy_tokenizer"] and not first["weights_verified"]
    assert orig["weights_sha256"]==merged["weights_sha256"]
    assert (orig["model_id"]==merged["model_id"])==(original_sha==reconstructed_sha)
    if orig["model_id"]!=merged["model_id"]:
        try:
            replay(legacy,registered)
        except ValueError as exc:
            assert "different model" in str(exc)
        else:
            raise AssertionError("precursor registration accepted changed metadata")
    assert replay(legacy,actual)["legacy_tokenizer"]==merged["legacy_tokenizer"]
    assert replay(slow,actual)["legacy_tokenizer"]["tokenizer_sha256"]==reconstructed_sha
    assert "legacy_tokenizer" not in replay(modern,actual)
    before,_ = registry.verify(registered,orig["model_id"])
    after,_ = registry.verify(actual,merged["model_id"])
    assert before["files"]["tokenizer.json"]==original_sha and after["files"]["tokenizer.json"]==reconstructed_sha
    assert before["spec"]==after["spec"] and list(pool.iterdir())==[actual]
    assert {k for k,v in before["files"].items() if after["files"][k]!=v}==(
        set() if original_sha==reconstructed_sha else {"tokenizer.json"})
    cpu = audio_comparison(audio,pair,legacy,pool,merged["model_id"]) if audio else None
    if cpu:
        assert registry.verify(registered,orig["model_id"])[0]==before
        assert registry.verify(actual,merged["model_id"])[0]==after and list(pool.iterdir())==[actual]
    return dict(original_id=orig["model_id"],rebuilt_id=merged["model_id"],cpu=cpu,
                archive_sha256=signature,weights_sha256=orig["weights_sha256"],registered_replay=True,
                fast_and_slow_reload_equal=True,original_retained=True)


def compare(root, repo, pair, audio):
    from tokenizers import Tokenizer
    from transformers import WhisperTokenizer, WhisperTokenizerFast
    from models.whisper import registry, sources
    source = sources.verify_directory(root/repo,sources.plan(repo,metadata_only=True))
    original = Tokenizer.from_file(str(source/"tokenizer.json"))
    raw,spec,shape = registry.read_metadata(source,None)
    fast = WhisperTokenizerFast(tokenizer_file=str(source/"tokenizer.json"))
    with TemporaryDirectory(prefix="whisper-legacy-") as tmp:
        temp = Path(tmp)
        legacy,slow_dir = temp/"legacy",temp/"slow"
        fast.save_pretrained(legacy,legacy_format=True)
        # Only read folders generated above from approved data. Never load an arbitrary user's model code.
        slow = WhisperTokenizer.from_pretrained(legacy,local_files_only=True)
        slow.save_pretrained(slow_dir)
        for d in (legacy,slow_dir):
            assert not (d/"tokenizer.json").exists()
            sidecars(source,d)
        control = WhisperTokenizerFast.from_pretrained(legacy,local_files_only=True)
        expected = json.loads(control.backend_tokenizer.to_str())
        original_sha = sha(raw["tokenizer.json"])
        rebuilt_sha = sha(expected)
        fresh,second = {},{}
        notes = []
        imported,policy,geom = registry.read_metadata(legacy,None,notices=notes,legacy=fresh)
        assert "rebuilt_legacy_whisper_tokenizer" in notes
        assert shape==geom and policy==spec and imported["tokenizer.json"]==expected
        assert registry.read_hf_tokenizer(slow_dir,legacy=second)==expected
        for folder,receipt in ((legacy,fresh),(slow_dir,second)):
            assert receipt["tokenizer_sha256"]==rebuilt_sha
            pins = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()
                    if p.name not in ("config.json","generation_config.json","preprocessor_config.json")}
            assert receipt["files_sha256"]==pins
            assert receipt["source_id"]=="wsp-tok-"+hashlib.sha256(
                json.dumps(pins,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        assert fresh["prefix_ids"]==slow.prefix_tokens==control.prefix_tokens
        tk = Tokenizer.from_str(json.dumps(imported["tokenizer.json"]))
        assert tk.get_vocab()==control.get_vocab()==slow.get_vocab()==original.get_vocab()
        assert registry.merge_pairs(raw["tokenizer.json"]["model"]["merges"])==[
            list(pair) for pair in slow.bpe_ranks]
        cases = []
        for text in SAMPLES:
            ids = original.encode(text,add_special_tokens=False).ids
            assert tk.encode(text,add_special_tokens=False).ids==ids
            assert slow.encode(text,add_special_tokens=False)==control.encode(text,add_special_tokens=False)==ids
            assert tk.encode(text).ids==slow.encode(text)==control.encode(text)
            assert tk.decode(ids,skip_special_tokens=False)==original.decode(ids,skip_special_tokens=False)
            cases.append(ids)
        immediate = json.loads(fast.backend_tokenizer.to_str())
        def different_keys(obj):
            return sorted(k for k in obj.keys()|expected.keys()
                          if k not in obj or k not in expected or obj[k]!=expected[k])
        result = dict(original_tokenizer_sha256=original_sha,rebuilt_tokenizer_sha256=rebuilt_sha,
                      fast_export_source=fresh["source_id"],slow_export_source=second["source_id"],
                      fast_resave_sha256=sha(immediate),fast_resave_delta=different_keys(immediate),
                      original_delta=different_keys(raw["tokenizer.json"]),
                      original_empty_ids=original.encode("").ids,rebuilt_empty_ids=tk.encode("").ids,
                      vocab=spec["vocab"],languages=len(spec["prompts"]),prefix_ids=fresh["prefix_ids"],
                      sample_count=len(cases),sample_ids_sha256=sha(cases),space_the=cases[0],
                      weights_verified=pair is not None,device_verified=False)
        if repo in ("openai/whisper-tiny","openai/whisper-tiny.en"):
            result["options"] = variants(legacy,repo.endswith(".en"))
        if pair:
            result["registration"] = full_comparison(temp,source,pair,legacy,slow_dir,control,
                                                      original_sha,rebuilt_sha,audio)
        return result


def extensions(registered):
    """Exercise a local resized model. Keep at most one export and one temporary registration."""
    import torch
    from tokenizers import AddedToken, Tokenizer
    from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast
    from models.whisper import registry
    from models.whisper.transcription import _text_tokens
    card,snapshot = registry.verify(registered,registered.name)
    assert card["elements"]<40_000_000
    torch.manual_seed(428)
    torch.set_num_threads(1)
    net = WhisperForConditionalGeneration.from_pretrained(
        snapshot,local_files_only=True,use_safetensors=True,dtype=torch.float16,attn_implementation="eager")
    tok = WhisperTokenizerFast(tokenizer_file=str(snapshot/"tokenizer.json"))
    ordinary,private = "AscendVox自定义词","<|legacy_extra|>"
    old = len(tok)
    assert tok.add_tokens([AddedToken(ordinary,lstrip=True,normalized=False)])==1
    assert tok.add_special_tokens({"additional_special_tokens":[private]})==1
    net.resize_token_embeddings(len(tok),mean_resizing=False)
    exports = []
    with TemporaryDirectory(prefix="legacy-extended-") as tmp:
        pool = Path(tmp)/"registry"
        for safe in (True,False):
            with TemporaryDirectory(dir=tmp) as work:
                folder = Path(work)
                net.save_pretrained(folder,safe_serialization=safe,max_shard_size="18MB" if safe else "1GB")
                tok.save_pretrained(folder,legacy_format=True)
                shutil.copyfile(snapshot/"preprocessor_config.json",folder/"preprocessor_config.json")
                file = folder if safe else folder/"pytorch_model.bin"
                plan = registry.probe(file)
                assert plan["vocab_size"]==len(tok)==old+2 and (plan["files"]>1)==safe
                if not exports:
                    proof = registry.register(file,pool)
                else:
                    proof = registry.verify_import(file,pool,expected_id=exports[0]["model_id"])
                    assert proof["registration_verified"] and not proof["published"]
                assert plan["legacy_tokenizer"]==proof["legacy_tokenizer"]
                key = proof["model_id"]
                after,root = registry.verify(pool/key,key)
                spec = after["spec"]
                assert spec["lexical_extensions"]==[old] and old+1 in spec["suppress"]
                backend = Tokenizer.from_file(str(root/"tokenizer.json"))
                owner = SimpleNamespace(tok=backend,eos=spec["eos"],lexical_tokens=spec["lexical_extensions"])
                words = _text_tokens(owner,spec,ordinary,"hotwords")
                assert old in words and tok.encode(" "+ordinary,add_special_tokens=False)==words
                try:
                    _text_tokens(owner,spec,private,"hotwords")
                except ValueError as exc:
                    assert "invalid hotwords" in str(exc)
                else:
                    raise AssertionError("special extension was accepted as lexical input")
                # Write a modern representation only to this test's temporary, locally generated export.
                fresh = WhisperTokenizerFast.from_pretrained(folder,local_files_only=True)
                fresh.save_pretrained(folder,legacy_format=False)
                control = registry.verify_import(file,pool,expected_id=key)
                assert "legacy_tokenizer" not in control and control["weights_sha256"]==proof["weights_sha256"]
                exports.append({k:proof[k] for k in ("model_id","source_format","files","weights_sha256")})
        assert len(list(pool.iterdir()))==1 and key!=card["model_id"]
    assert registry.verify(registered,registered.name)[0]==card
    return dict(base_id=card["model_id"],ordinary_id=old,special_id=old+1,
                lexical_prompt=True,special_rejected=True,exports=exports)


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--root",type=Path,required=True,help="pinned public metadata under ROOT/owner/repo")
    parser.add_argument("--only",action="append",help="select a pinned HF repository, repeatable")
    parser.add_argument("--full",nargs=2,action="append",metavar=("PT","ORIGINAL_REGISTRATION"),
                        help="also re-register a local official Tiny or Tiny.en .pt in a temporary folder")
    parser.add_argument("--extensions",action="store_true",
                        help="also synthesize lexical and special extensions on each --full model")
    parser.add_argument("--audio",type=Path,help="also run --full models on local English speech up to 30 s")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1",TOKENIZERS_PARALLELISM="false",
                      OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.path.insert(0,str((args.stage/"app").resolve(strict=True)))
    import av_paths
    from models.whisper import sources
    import tokenizers, transformers
    repos = {k for k,v in sources.catalog()[0].items() if "model.safetensors" in v["files"]}
    wanted = set(args.only) if args.only else repos
    if not wanted<=repos:
        parser.error("--only requires a pinned HF repository name")
    complete = {}
    for pt,reg in args.full or ():
        file = Path(pt)
        archive = sources.identify_openai_pt(file)
        name = archive["metadata_repo"]
        if archive["checkpoint"] not in ("tiny","tiny.en") or name not in wanted or name in complete:
            parser.error("--full expects exactly one local pair for each selected Tiny or Tiny.en")
        complete[name] = file,Path(reg),archive
    if (args.extensions or args.audio) and not complete:
        parser.error("--extensions and --audio require --full")
    rows = {repo:compare(args.root,repo,complete.get(repo),args.audio) for repo in sorted(wanted)}
    if args.extensions:
        for name,pair in complete.items():
            rows[name]["synthetic_extensions"] = extensions(pair[1])
    print(json.dumps(dict(metadata=len(rows),registrations=len(complete),results=rows,device_verified=False,
                          cpu_smoke=bool(args.audio),quality_verified=False,tokenizers=tokenizers.__version__,
                          transformers=transformers.__version__),sort_keys=True))


if __name__=="__main__":
    main()
