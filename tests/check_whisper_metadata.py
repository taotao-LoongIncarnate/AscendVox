"""Audit local Whisper metadata. Optional --matrix separates header evidence from full registration checks."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def prompt_example(original,normalized,spec,geom):
    """Check the SDK's actual hotword budget without instantiating a model or decoding audio."""
    from models.whisper.transcription import _text_tokens, _compose_prompt
    text = "the time to tell them the truth"
    owner = SimpleNamespace(tok=normalized,vocab=normalized.get_vocab(),eos=spec["eos"],
                            lexical_tokens=spec["lexical_extensions"],whisper_prompts=spec["prompts"])
    ids = original.encode(" "+text,add_special_tokens=False).ids
    for label in ("initial_prompt","prefix","hotwords"):
        assert _text_tokens(owner,spec,text,label)==ids
    assert original.decode(ids)==normalized.decode(ids)==" "+text
    prompt = spec["prompts"]["en"]
    maximum = geom.max_target_positions
    # Deliberately leave space for <|startofprev|> and seven lexical tokens.
    row = _compose_prompt(owner,"en","transcribe",maximum,maximum-len(prompt)-8,[],[],ids,None)
    assert row==[owner.vocab["<|startofprev|>"],*ids[:7],*prompt]
    return dict(hint_tokens=len(ids),seven_token_hint=normalized.decode(ids[:7]))


def audit(root, key, *, shape_hint=None, details=None):
    from models.whisper import ct2, registry, sources
    from models.whisper.shape import emit, identity
    from tokenizers import Tokenizer

    # All paths are pinned by the runtime manifest. No network fallback.
    folder = sources.materialize(key, output_dir=root/key, metadata_only=True, local_files_only=True)
    try:
        registry.probe(folder)
    except ValueError as e:
        assert "metadata only" in str(e)
    else:
        raise AssertionError("metadata without weights passed the structural probe")
    warnings = []
    if shape_hint is None:
        metadata, spec, geom = registry.read_metadata(folder, None, notices=warnings)
    else:
        # CT2 geometry lives in model.bin. Only test sidecar compatibility,
        # using an explicit fixture derived from the paired HF configuration.
        metadata, spec, geom = ct2.read_metadata(folder, None, shape_hint, notices=warnings)
    with TemporaryDirectory(prefix="whisper-metadata-") as tmp:
        for filename, obj in metadata.items():
            emit(Path(tmp)/filename, obj)
        assert registry.read_metadata(Path(tmp), sorted(spec["prompts"])) == (metadata,spec,geom)

    receipt = registry.metadata_summary(metadata, geom, warnings)
    original = Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokens = original.get_vocab()
    lexical = {k:v for k,v in tokens.items() if v<spec["eos"]}
    normalized = Tokenizer.from_str(json.dumps(metadata["tokenizer.json"]))
    assert lexical == {k:v for k,v in normalized.get_vocab().items() if v<spec["eos"]}
    sample = original.encode(" the", add_special_tokens=False).ids
    assert normalized.encode(" the", add_special_tokens=False).ids == sample
    # Check the exact ordered BPE table independently of its JSON representation.
    pairs = json.loads(original.to_str())["model"]["merges"]
    pairs = [s.split(" ") if isinstance(s,str) else s for s in pairs]
    encoded = json.dumps(pairs, ensure_ascii=False, separators=(",",":")).encode()
    assert receipt["bpe_merges_sha256"] == hashlib.sha256(encoded).hexdigest()
    if key in ("openai/whisper-tiny","openai/whisper-tiny.en","openai/whisper-large-v3",
               "openai/whisper-large-v3-turbo"):
        from models.whisper import mlx_weights
        vocab = metadata["tokenizer.json"]["model"]["vocab"]
        # Exercise the full rank reconstruction independently of the runtime shortcut.
        expected = mlx_weights.derive_ranks(vocab,pairs,spec["eos"])
        assert mlx_weights.RANKS[identity([vocab,pairs])]==expected
        assert mlx_weights.vocabulary(metadata["tokenizer.json"],spec,None)==expected[1]
    expected = dict(model_type="whisper",vocab_size=spec["vocab"],**asdict(geom))
    if details is not None:
        from models.whisper.alignment import _head_map
        owner=SimpleNamespace(model=SimpleNamespace(config=geom),gen=metadata["generation_config.json"])
        effective=_head_map(owner,None)
        heads=sorted([layer,head] for layer,items in effective.items() for head in items)
        assert len(heads)==receipt["alignment_head_count"]
        details[key]=dict(shape=asdict(geom),projection_tied=spec["tied"],eos=spec["eos"],
                          effective_heads_sha256=identity(heads),prompts_sha256=identity(spec["prompts"]),
                          schema_sha256=identity(geom.tensors(spec["vocab"],spec["tied"])))
    info = dict(repo=key,geometry="paired_hf_fixture" if shape_hint else "hf_config",
                family=geom.family(),languages=len(spec["prompts"]),vocab=spec["vocab"],
                lexical_ids_sha256=identity(lexical),space_the=sample,
                **prompt_example(original,normalized,spec,geom),**receipt)
    return expected, spec, info, pairs


def audit_catalog(root,details=None):
    from models.whisper import sources
    catalog, aliases = sources.catalog()
    results = {}
    different = []
    for alias, ct_key in aliases.items():
        if alias in ("large","turbo"):
            continue
        hf_key = ("distil-whisper/"+alias if alias.startswith("distil-")
                  else "openai/whisper-"+("large" if alias=="large-v1" else alias))
        hf, src, info, merges = audit(root, hf_key, details=details)
        ct, dst, paired, other = audit(root, ct_key, shape_hint=hf, details=details)
        assert hf==ct and src["prompts"]==dst["prompts"] and src["eos"]==dst["eos"]
        assert info["lexical_ids_sha256"]==paired["lexical_ids_sha256"]
        if merges!=other:
            assert merges == [["Ġ","t"],*other]
            assert info["space_the"]==[264] and paired["space_the"]==[220,3322]
            assert info["hint_tokens"]==7 and paired["hint_tokens"]==16
            different.append(alias)
        results[hf_key],results[ct_key]=info,paired
    # A standalone fine-tune has no CT2 partner. Never borrow a base model's vocabulary.
    assert catalog.keys()-results.keys()=={sources.NAIJAVOX}
    _,_,results[sources.NAIJAVOX],_=audit(root,sources.NAIJAVOX,details=details)
    assert results.keys()==catalog.keys()
    assert sorted(different)==["base","large-v1","large-v2","medium","small","tiny"]
    for row in results.values():
        flagged="source_bpe_without_leading_space_t_merge_preserved" in row["warnings"]
        assert flagged == (row["space_the"]==[220,3322])
        if flagged:
            assert row["hint_tokens"]==16 and row["seven_token_hint"]==" the time to "
    assert sum(row["hint_tokens"]==16 for row in results.values())==8
    return dict(check="metadata_only",weights_verified=False,device_verified=False,
                pair_merge_differences=different,results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root",type=Path,help="all pinned metadata exports under ROOT/owner/repo")
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--matrix",action="store_true",help="report each source separately, catalog only without --root")
    p.add_argument("--headers",type=Path,help="local output of tools/prepare_whisper_headers.py")
    p.add_argument("--transformers",action="store_true",
                   help="also compare the HF directories with upstream PyTorch meta models (no weights)")
    p.add_argument("--full",nargs=3,action="append",metavar=("NAME","EXPORT","REGISTERED"),
                   help="also replay a complete pinned export against this existing registration")
    p.add_argument("--markdown",action="store_true",help="print the matrix as a customer reference")
    p.add_argument("--check-doc",type=Path,help="require the Markdown view to match this file")
    args = p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    if not args.matrix and (not args.root or args.headers or args.full or args.markdown or args.check_doc):
        p.error("use --root alone for metadata or --matrix for a per-source report")
    if not args.root and (args.headers or args.full):
        p.error("--headers and --full require --root for matching metadata")
    if args.transformers:
        if not args.headers:
            p.error("--transformers requires --matrix --root and --headers")
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                          HF_HUB_DISABLE_IMPLICIT_TOKEN="1",TOKENIZERS_PARALLELISM="false",
                          OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0,str((args.stage/"app").resolve(strict=True)))
    import av_paths
    try:
        if not args.matrix:
            result=audit_catalog(args.root)
        else:
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
            from whisper_matrix import matrix,render
            result=matrix(args,audit_catalog)
            markdown=render(result)
            if args.check_doc and args.check_doc.read_bytes()!=markdown.encode():
                p.error("compatibility matrix differs from the supplied document")
            if args.markdown:
                print(markdown,end="")
                return
        print(json.dumps(result,sort_keys=True))
    except (OSError,ValueError,RuntimeError) as exc:
        p.error(str(exc))
    except ImportError as exc:
        p.error("missing local audit dependency: "+str(exc.name))


if __name__=="__main__":
    main()
