"""Read local Whisper headers before installation. No network, customer code or accelerator."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import errno
import math
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

# Use the same data-only parsers as the supported registration runtime.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from models.whisper import bnb_weights, ct2, ggml, legacy_tokenizer, mlx_weights, registry, torch_zip
    from models.whisper.shape import Shape, load, require
finally:
    sys.path.pop(0)


# A Trainer checkpoint can contain pickled training state next to the actual
# model. Never parse these files, even as data-only torch archives. No pattern
# for arbitrary .pt/.bin files is permitted here.
TRAINING_STATE = re.compile(r"(?:training_args\.bin|optimizer\.pt|scheduler\.pt|"
                            r"scaler\.pt|rng_state(?:_[0-9]+)?\.pth|trainer_state\.json)")
HF_METADATA = registry.SIDECARS - {"vocabulary.json", "vocabulary.txt"}


def unrelated(path):
    """README, license and unrelated text may coexist, never another model or code."""
    name = path.name.lower()
    return (path.suffix.lower() not in registry.WATCHED - {".json"}
            and not name.endswith(".index.json") and not name.startswith("adapter")
            and name not in registry.SIDECARS and name != "model.json")


def registered(folder):
    return (not (folder/"model.json").is_symlink() and (folder/"model.json").is_file()
            and not (folder/"snapshot").is_symlink() and (folder/"snapshot").is_dir())


def hub_export(entries):
    """Select one local export by name before following any Hub links."""
    names = entries.keys()
    converted = "model.bin" in names
    safe = names & {registry.WEIGHTS,registry.INDEX}
    torch = names & {"pytorch_model.bin",torch_zip.INDEX}
    legacy = set()
    if converted:
        # Incomplete CT2 can still use a separately pinned tokenizer.
        selected = {k:p for k,p in entries.items() if k=="model.bin" or k in registry.SIDECARS}
    else:
        if not ((safe or torch) and "config.json" in names
                and names & {"preprocessor_config.json","processor_config.json"}
                and ("tokenizer.json" in names or set(legacy_tokenizer.FILES) <= names)):
            return entries, {}
        # Keep all sidecars the registrar checks, including redundant vocab and merge tables.
        if "tokenizer.json" in names:
            legacy = {"normalizer.json","special_tokens_map.json"}
        if safe:
            weights = safe | {k for k in names if k.endswith(".safetensors")}
        else:
            weights = torch | {k for k in names if torch_zip.SHARD.fullmatch(k)}
        keep = weights | (HF_METADATA-legacy)
        selected = {k:p for k,p in entries.items() if not k.startswith(".") and k in keep}
    if not any(p.is_symlink() for p in selected.values()):
        return entries, {}
    require(len(safe)<2, "conflicting single and sharded safetensors")
    require(safe or len(torch)<2, "conflicting single and sharded PyTorch weights")
    ignored = names - selected.keys()
    visible = sorted(k for k in ignored if not k.startswith("."))
    if converted:
        require(all(unrelated(entries[k]) and ".safetensors" not in k for k in ignored),
                "mixed or unsupported files in CT2 checkpoint")
    else:
        for name in visible:
            require(unrelated(entries[name]) or name in legacy or (safe and (name in torch
                    or torch_zip.SHARD.fullmatch(name) or name.endswith(".onnx")
                    or re.fullmatch(r"(?:flax_model\.msgpack|tf_model\.h5)\.index\.json",name)
                    or re.fullmatch(r"flax_model(?:-[0-9]{5}-of-[0-9]{5})?\.msgpack",name))),
                    "mixed or unsupported files in HF checkpoint")
    return selected, dict(hub_selected_files=sorted(selected), hub_ignored_entries=visible,
                          hub_hidden_entries=len(ignored)-len(visible))


def hub_blobs(folder, entries):
    """Only resolve the flat relative links in one explicitly selected Hub snapshot."""
    links = {k:p for k,p in entries.items() if p.is_symlink()}
    if not links:
        return {}
    repo = folder.parent.parent
    blobs = repo/"blobs"
    require(re.fullmatch(r"models--[A-Za-z0-9_.-]+",repo.name)
            and re.fullmatch(r"[a-f0-9]{40}",folder.name) and folder.resolve()==folder
            and not blobs.is_symlink() and blobs.is_dir(),
            "linked HF files require a local models--…/snapshots/<40-hex-commit> with its own blobs directory")
    for name, path in links.items():
        match = re.fullmatch(r"\.\./\.\./blobs/([a-f0-9]{40}|[a-f0-9]{64})",os.readlink(path))
        require(match, "expected a relative link to the same Hub repository's blobs: "+name)
        blob = blobs/match[1]
        require(not blob.is_symlink() and blob.is_file(), "missing or linked Hub blob for "+name)
        links[name] = blob
    return links


class HubView:
    """Expose logical filenames and regular blob paths to the existing header checker."""
    class Entry:
        # CT2 reads .txt and .json vocabularies differently. PyTorch shard
        # indexes refer to filenames, never to the cache's bare hash names.
        def __init__(self, name, blob):
            self.name, self.suffix, self.blob = name, Path(name).suffix, blob

        def __fspath__(self):
            return os.fspath(self.blob)

        def __getattr__(self, key):
            return getattr(self.blob,key)

    class Missing:
        # Never stat a sibling export, even when the checker probes for conflicts.
        def exists(self):
            return False
        is_file = is_symlink = exists

    def __init__(self, files):
        self.files = {name:self.Entry(name,path) for name,path in files.items()}

    def __truediv__(self, name):
        return self.files.get(name, self.Missing())

    def glob(self, pattern):
        return (path for name,path in self.files.items() if Path(name).match(pattern))

    def iterdir(self):
        return iter(self.files.values())


def hf_layout(a):
    """Select an explicit Hub snapshot, HF Trainer checkpoint or split weight/metadata directory.

    Return an in-memory inventory only. Ordinary self-contained exports continue
    through their original registration path, with no temporary checkpoint.
    """
    folder = a.model
    if not folder.is_dir():
        return None
    entries = {p.name:p for p in folder.iterdir()}
    trainer = {k for k in entries if TRAINING_STATE.fullmatch(k)}
    indexes = {registry.INDEX, torch_zip.INDEX}
    hub,selection = {},{}
    if folder.parent.name=="snapshots":
        if not trainer and not a.metadata:
            entries,selection = hub_export(entries)
        hub = hub_blobs(folder,entries)
    if hub and "model.bin" in entries:
        require(selection and not getattr(a,"docker_kit",None),
                "supply a clean CT2 Hub snapshot to Direct without --metadata or training files")
        files = {name:registry.regfile(hub.get(name,path)) for name,path in entries.items()}
        return assembly(files,hub,selection,1)
    hf = entries.keys() & (indexes | {registry.WEIGHTS, "pytorch_model.bin"})
    require(not hub or hf, "supply a complete HF or CT2 snapshot")
    if "adapter_config.json" in entries or not hf:
        return None
    if not hub and not a.metadata and not (trainer - {"trainer_state.json"}):
        return None
    if "config.json" in entries and "n_audio_layer" in load(hub.get("config.json",entries["config.json"])):
        require(not hub, "supply a self-contained MLX export")
        return None  # Classic MLX has its own pairing and vocabulary rules.
    require(not a.ct2_tokenizer, "--ct2-tokenizer is only for CT2")
    require(not getattr(a,"docker_kit",None),
            "use Direct to register this HF checkpoint first, then supply its snapshot directory to Docker")
    require(not trainer or {"trainer_state.json","training_args.bin"}.intersection(trainer),
            "ambiguous training files. Supply the checkpoint with trainer_state.json or a clean HF export")
    require(not folder.is_symlink(), "HF checkpoint directory changed")
    weights, metadata, extra = {}, {}, {}
    for name, path in entries.items():
        source = hub.get(name,path)
        if name in trainer:
            registry.regfile(source)
        elif name in HF_METADATA:
            metadata[name] = registry.regfile(source)
        elif (name in indexes or name.endswith(".safetensors") or name == "pytorch_model.bin"
              or torch_zip.SHARD.fullmatch(name)):
            require(not name.lower().startswith("adapter"), "supply a merged HF checkpoint")
            weights[name] = registry.regfile(source)
        else:
            require(unrelated(path), "mixed or unsupported files in HF checkpoint")
    safe = {name for name in weights if name.endswith(".safetensors")}
    torch = {name for name in weights if name.endswith(".bin")}
    require(bool(safe) != bool(torch) and not (safe and torch_zip.INDEX in weights)
            and not (torch and registry.INDEX in weights),
            "supply exactly one full HF checkpoint with its matching shards")
    if a.metadata:
        require(a.metadata.is_dir() and not a.metadata.is_symlink() and a.metadata != folder,
                "use a separate HF metadata-only directory")
        for path in a.metadata.iterdir():
            name = path.name
            if name in HF_METADATA:
                extra[name] = registry.regfile(path)
            else:
                require(unrelated(path),
                        "keep --metadata free of weights, adapters, code and checkpoint indexes")
        require(extra, "--metadata must provide matching HF metadata files")
        for name in extra.keys() & metadata.keys():
            x, y = metadata[name], extra[name]
            require(x.stat().st_size == y.stat().st_size <= 32 << 20 and x.read_bytes() == y.read_bytes(),
                    "conflicting HF metadata: " + name + ". Supply only missing files from this exact model")
    files = {**extra, **metadata, **weights}
    return assembly(files,hub,selection,len(safe or torch),trainer,extra.keys()-metadata.keys())


def assembly(files, hub, selection, count, trainer=(), paired=()):
    return dict(files=files, stamps={p:registry._stamp(p) for p in files.values()},
                assembly=dict(ignored_training_files=sorted(trainer), weight_files=count,
                              hub_blob_links=len(hub.keys() & files.keys()),
                              paired_metadata=sorted(paired),
                              max_temporary_bytes=sum(p.stat().st_size for p in files.values()),
                              metadata_provenance_verified=False, **selection))


@contextmanager
def registration_input(a):
    """Materialize only the selected data in a private directory during Direct registration."""
    layout = getattr(a, "hf_layout", None)
    if layout is None:
        yield a.model, a.metadata
        return
    require(not a.preview["missing"], "missing HF input: " + ", ".join(a.preview["missing"]))
    require(layout == hf_layout(a), "HF checkpoint changed since preview")
    with TemporaryDirectory(prefix=".hf-", dir=a.out) as tmp:
        target = Path(tmp)
        linked, copied = 0, 0
        for name, path in layout["files"].items():
            stamp = layout["stamps"][path]
            if Path(name).suffix in (".safetensors",".bin"):
                # Direct is a read-only consumer. Avoid another full checkpoint on
                # the same volume. Creating a hard link updates the inode ctime.
                try:
                    os.link(path, target/name, follow_symlinks=False)
                except OSError as exc:
                    if exc.errno not in (errno.EXDEV,errno.EPERM,errno.EACCES,errno.ENOTSUP,
                                         errno.EROFS,errno.EMLINK,errno.ENOSYS):
                        raise
                else:
                    actual = registry._stamp(registry.regfile(target/name))
                    require(stamp[:4] == actual[:4], "HF weight changed before staging")
                    layout["stamps"][path] = actual
                    linked += 1
                    continue
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as src, \
                    (target/name).open("xb") as dst:
                st = os.fstat(src.fileno())
                require((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) == stamp,
                        "HF input changed before staging")
                remaining = st.st_size
                while remaining:
                    data = src.read(min(4 << 20, remaining))
                    require(data and dst.write(data) == len(data), "short HF input copy")
                    remaining -= len(data)
                    copied += len(data)
        require(layout == hf_layout(a), "HF checkpoint changed during staging")
        a.preview["hf_assembly"].update(hardlinked_weight_files=linked, copied_bytes=copied)
        yield target, None


def prompts(names, eos, chosen):
    """Return prompt hints only. Full BPE construction and validation belong to registration."""
    codes = sorted({m[1] for k in names if (m := registry.LANG.fullmatch(k))})
    if eos == 50256:
        codes = ["en"]
    if chosen:
        require(not codes or set(chosen).issubset(codes), "requested language unavailable in the local vocabulary")
        codes = sorted(chosen)
    return codes


def metadata_gaps(folder, files):
    def present(name):
        return files.get(name,folder/name).is_file()
    missing = []
    if not present("tokenizer.json"):
        gaps = [f for f in legacy_tokenizer.FILES if not present(f)]
        if gaps:
            detail = "complete legacy tokenizer" if len(gaps)==len(legacy_tokenizer.FILES) else ", ".join(gaps)
            missing.append("tokenizer.json or " + detail)
    if not any(map(present, ("preprocessor_config.json","processor_config.json"))):
        missing.append("preprocessor_config.json or processor_config.json")
    return missing


def accompanying(folder, config, chosen, files):
    path = files.get("tokenizer.json", folder/"tokenizer.json")
    if path.is_file():
        tok = load(path)
        require(tok.get("model", {}).get("type") == "BPE", "expected Whisper BPE in tokenizer.json")
        names = [t["content"] for t in tok["added_tokens"] if t.get("special")]
        source = "tokenizer.json"
    elif all(files.get(f, folder/f).is_file() for f in legacy_tokenizer.FILES):
        names = list(load(files.get("added_tokens.json", folder/"added_tokens.json")))
        source = "legacy_tokenizer_files"
    else:
        return chosen or [], None, None
    gen_file = files.get("generation_config.json", folder/"generation_config.json")
    gen = load(gen_file) if gen_file.is_file() else {}
    multilingual = gen.get("is_multilingual", config.get("is_multilingual",config.get("eos_token_id") != 50256))
    require(type(multilingual) is bool and config.get("is_multilingual",multilingual) is multilingual,
            "inconsistent is_multilingual flags")
    return prompts(names, None if multilingual else 50256, chosen), source, multilingual


def describe(geometry, vocabulary, tied):
    require(type(vocabulary) is int and 51864 <= vocabulary <= 262144 and type(tied) is bool,
            "invalid vocabulary size or projection declaration")
    shapes = geometry.tensors(vocabulary, tied)
    return dict(geometry=asdict(geometry), geometry_family=geometry.family(), vocab_size=vocabulary,
                projection_tied=tied, target_tensor_count=len(shapes),
                fp16_parameter_bytes=2*sum(map(math.prod, shapes.values())))


def catalogue(a):
    """Resolve an already registered model, without claiming to re-verify its payload."""
    card = load(a.model/"model.json")
    key, spec = card["model_id"], card["spec"]
    require(registry.SAFE_ID.fullmatch(key) and key == a.model.name, "registered directory and ID differ")
    result = describe(Shape(**spec["geometry"]), spec["vocab"], spec["tied"])
    result.update(source_format="registered", registered_id=key, languages=sorted(spec["prompts"]),
                  is_multilingual=spec.get("multilingual",True),
                  tokenizer="registration", checkpoint_inventory="registration_metadata")
    snap = a.model/"snapshot"
    require(not snap.is_symlink(), "unexpected linked snapshot")
    result["missing"] = ["snapshot/"+name for name in (*registry.AUX, registry.WEIGHTS)
                         if not (snap/name).is_file()]
    if not result["missing"]:
        registry._registration_files(a.model, key)
        for path in snap.iterdir():
            registry.regfile(path)
    return result


def ctranslate(a, model, root):
    path = root/"model.bin" if model.is_dir() else model
    require(path.name == "model.bin", "CT2 requires the original model.bin filename")
    require(not (root/"generation_config.json").exists() and not (root/torch_zip.INDEX).exists()
            and not any(root.glob("*.safetensors*")), "mixed CT2 and HF directory")
    cfg, table = ct2.unpack(ct2.table(path))
    geometry = Shape.parse(cfg)
    vocab, tied = cfg["vocab_size"], cfg["tie_word_embeddings"]
    registry.check_tensors(table, geometry, dict(vocab=vocab, tied=tied))
    result = describe(geometry, vocab, tied)
    files = [root/name for name in ("vocabulary.txt", "vocabulary.json") if (root/name).is_file()]
    require(len(files)<=1, "CT2 needs one vocabulary.txt or vocabulary.json")
    external = registry._ct2_pin(a.ct2_tokenizer, a.expect_tokenizer_sha256)
    missing, origin, words, settings = [], None, None, {}
    if not (root/"config.json").is_file():
        missing.append("CT2 config.json")
    else:
        settings = load(root/"config.json")
        registry.check_code(settings)
        require(set(settings) <= {"lang_ids","alignment_heads","suppress_ids","suppress_ids_begin"},
                "unsupported CT2 configuration keys")
    if not files:
        missing.append("CT2 vocabulary.txt or vocabulary.json")
        codes = a.languages or []
    else:
        words = ct2.read_vocabulary(registry.regfile(files[0]), vocab)
        require("<|endoftext|>" in words, "no Whisper end-of-text token")
        eos = words.index("<|endoftext|>")
        require(eos in (50256,50257) and words[eos+1] == "<|startoftranscript|>",
                "unknown CT2 Whisper tokenizer boundary")
        result["is_multilingual"] = eos == 50257
        ids = settings.get("lang_ids")
        ids = [] if ids is None else ids
        require(isinstance(ids,list) and all(type(i) is int and 0<=i<len(words)
                and registry.LANG.fullmatch(words[i]) for i in ids) and len(ids)==len(set(ids)),
                "invalid CT2 language IDs")
        names = [words[i] for i in ids] if ids and eos == 50257 else words
        codes = prompts(names, eos, a.languages)
    if external or (root/"tokenizer.json").is_file():
        tok, detail = ct2.tokenizer_data(root, external)
        require(isinstance(tok.get("model"),dict) and tok["model"].get("type") == "BPE"
                and isinstance(tok["model"].get("vocab"),dict), "expected CT2 Whisper BPE tokenizer with vocab")
        origin = detail["tokenizer_origin"]
        if words is not None:
            # The uninstalled host can check the advertised ID map. Direct
            # still loads the BPE runtime and validates its actual behaviour.
            tokens = tok["model"]["vocab"].copy()
            for value in tok.get("added_tokens", []):
                name, idx = value["content"], value["id"]
                require(tokens.setdefault(name,idx) == idx, "CT2 tokenizer reassigns a token")
            n = len(tokens)
            require(n <= len(words) and all(type(tokens.get(w)) is int and tokens[w] == i
                    for i,w in enumerate(words[:n])) and (n == len(words) or
                    words[n:] == [f"<|{i//50}.{(i%50)*2:02d}|>" for i in range(1501)]),
                    "CT2 vocabulary and tokenizer IDs differ. Supply tokenizer.json from the same export")
            result["tokenizer_ids_checked"] = True
    else:
        missing.append("tokenizer.json or --ct2-tokenizer FILE --expect-tokenizer-sha256 SHA256")
    dtypes = dict(Counter(t.dtype for t in table.values()))
    result.update(source_format="ctranslate2-v6", checkpoint_inventory="tensor_names_shapes_offsets",
                  tokenizer=origin, languages=codes, source_dtypes=dtypes, missing=missing,
                  quantized_input=bool(set(dtypes) & {"I8","I16"}), source_weight_bytes=path.stat().st_size)
    return result


def raw(a):
    model = a.model
    single = model if model.is_file() else None
    parent = model.parent if single else model
    layout = a.hf_layout
    paired = layout["files"] if layout else {}
    if not layout and a.metadata:
        require(registry.metadata_source(model) and a.metadata.is_dir(),
                "pass a single weight file, a complete HF checkpoint or a classic MLX directory with --metadata")
    hub = layout and layout["assembly"]["hub_blob_links"]
    root = parent if layout else a.metadata or parent
    if hub:
        root = HubView(paired)
    names = set(paired) if layout else {single.name} if single else {p.name for p in parent.iterdir() if p.is_file()}
    if not single and "adapter_config.json" in names:
        return dict(source_format="peft-adapter", missing=["supply the exact base model as MODEL and --adapter DIR"])
    require(not (single and (single.name.endswith(".index.json") or re.search(r"-[0-9]+-of-[0-9]+\.",single.name))),
            "a shard or index is not a standalone model. Supply the complete checkpoint directory")
    if single:
        mlx = single.name in registry.MLX_FILES and any(parent.glob("*.tiktoken"))
        for folder in {parent,root}:
            for path in folder.iterdir():
                name = path.name.lower()
                if path == single or (folder == parent and mlx and name == "config.json"):
                    continue
                if folder == root and name in registry.SIDECARS:
                    registry.regfile(path)
                    continue
                require(unrelated(path) or (mlx and folder == parent and path.suffix==".tiktoken"),
                        "isolate the selected file and use one metadata directory without other weights or code")
    require(not any(Path(s).suffix.lower() in registry.UNSUPPORTED for s in names),
            "isolate model weights and metadata from custom code or unsupported checkpoints")
    if any(n.lower().endswith(".gguf") for n in names):
        raise ValueError("GGUF cannot be imported. Supply a local Whisper HF or CT2 export")
    binary_root = root if hub else parent
    binaries = [binary_root/n for n in sorted(names) if Path(n).suffix.lower() in (".bin",".ggml")]
    require(not (binaries and any(n.endswith((".safetensors",".pt",".npz")) for n in names)),
            "isolate one model export per directory")
    gg = len(binaries)==1 and ggml.is_ggml(binaries[0])
    require(not (hub and gg), "supply a self-contained GGML export")
    if not gg and "model.bin" in names:
        require(len(binaries)==1 and not any(n.endswith((".safetensors",".pt")) for n in names),
                "isolate one model export per directory")
        return ctranslate(a, model, root)
    require(not a.ct2_tokenizer, "--ct2-tokenizer is only for CT2")
    own = load(parent/"config.json") if not hub and (not single or any(parent.glob("*.tiktoken"))) and (parent/"config.json").is_file() else {}
    classic = "n_audio_layer" in own
    config_path = paired.get("config.json",root/"config.json")
    if classic and not a.metadata:
        return dict(source_format="mlx-whisper", missing=["--metadata for the exact HF base and tokenizer"])
    cfg = load(config_path) if config_path.is_file() else {}
    quant = (own if classic else cfg).get("quantization")
    opts = cfg.get("quantization_config")
    if quant and not classic:
        require(not hub, "supply a self-contained MLX export")
        require(mlx_weights.quantizer(quant)==mlx_weights.quantizer(opts),
                "inconsistent MLX quantization declarations")
    elif opts:
        bnb_weights.options(opts)
    registry.check_code({k:v for k,v in cfg.items() if k not in ("quantization","quantization_config")})
    pt = next((parent/name for name in names if name.endswith(".pt")), None)
    if pt:
        require(not binaries and len([n for n in names if n.endswith((".pt",".safetensors",".npz"))])==1
                and torch_zip.OPENAI.fullmatch(pt.name), "isolate one original OpenAI .pt")
    if (not cfg and pt and single and not a.metadata
            and all(p == pt or (p.suffix.lower() not in registry.WATCHED and p.name.lower() not in registry.SIDECARS)
                    for p in parent.iterdir())):
        return dict(source_format="openai-pt", checkpoint_inventory="defer_original_file_digest_to_registration",
                    languages=a.languages or [], needs_registration=True)
    if not cfg:
        return dict(source_format="unresolved", missing=["config.json or --metadata DIR", *metadata_gaps(root,paired)])
    if not any(Path(f).suffix.lower() in registry.WEIGHT_SUFFIXES | {".npz"} for f in names):
        keys = ("d_model","encoder_layers","decoder_layers","num_mel_bins")
        return dict(source_format="metadata_only", geometry={k:cfg[k] for k in keys if type(cfg.get(k)) is int},
                    missing=["model weights"], languages=a.languages or [])
    geom = Shape.parse(cfg)
    vocab, tied = cfg["vocab_size"], cfg.get("tie_word_embeddings",True)
    result = describe(geom,vocab,tied)
    codes, tokenizer, multilingual = accompanying(root,cfg,a.languages,paired)
    missing = metadata_gaps(root,paired)
    result.update(languages=codes,tokenizer=tokenizer,is_multilingual=multilingual,
                  missing=missing,checkpoint_inventory="metadata")
    spec = dict(vocab=vocab, tied=tied)
    if gg:
        result.update(source_format="whisper.cpp-ggml",source_weight_bytes=binaries[0].stat().st_size)
        return result
    if pt:
        mapper = torch_zip.archive(registry.regfile(pt), torch_zip.dimensions(geom,spec))
        registry.check_tensors(mapper,geom,spec)
        result.update(source_format="openai-pt",source_dtypes=dict(Counter(t[3] for t in mapper.values())),
                      source_weight_bytes=pt.stat().st_size, checkpoint_inventory="tensor_names_shapes_offsets")
        return result
    if binaries:
        require(not opts, "bitsandbytes requires safetensors")
        index = None
        if (binary_root/torch_zip.INDEX).exists():
            require(not single, "supply the whole PyTorch shard directory")
            index,total = torch_zip.weight_map(binary_root/torch_zip.INDEX, {p.name for p in binaries}, with_size=True)
        else:
            require(len(binaries)==1 and binaries[0].name=="pytorch_model.bin", "unrecognized torch checkpoint")
        items={}
        for path in binaries:
            for key, part in torch_zip.archive(registry.regfile(path),None).items():
                require(key not in items and (index is None or index.get(key)==path.name),
                        "duplicate or misplaced PyTorch tensor")
                items[key]=part
        if index is not None:
            require(items.keys()==index.keys(),"missing PyTorch shard contents")
            registry.check_shard_size(total,items)
        registry.check_tensors(items,geom,spec)
        result.update(source_format="hf-torch-zip",source_weight_files=len(binaries),
                      source_weight_bytes=sum(f.stat().st_size for f in binaries),
                      checkpoint_inventory="tensor_names_shapes_offsets",
                      source_dtypes=dict(Counter(t[3] for t in items.values())))
        return result
    files = sorted(paired.get(n,parent/n) for n in names if n.endswith((".safetensors",".npz")))
    require(files, "no weight files")
    if classic or quant:
        kind = "mlx-whisper" if classic else "mlx-asr"
        container = "npz" if files[0].suffix==".npz" else "safetensors"
        q = mlx_weights.quantizer(quant) if quant else None
        if classic:
            require(all(own.get(k)==v for k,v in torch_zip.dimensions(geom,spec).items()),
                    "MLX dimensions disagree with paired metadata")
        if container == "safetensors":
            actual, doc = mlx_weights.layout(parent)
            require(set(files)==actual, "unexpected MLX files")
            items=mlx_weights.tensors(actual,doc,geom,spec)
            result.update(source_dtypes=dict(Counter(t.dtype for t in items.values())),
                          checkpoint_inventory="tensor_names_shapes_offsets")
            items.pop("alignment_heads",None)
            mlx_weights.unpack(items,geom,spec,q)
        result.update(source_format=kind+"-"+container, source_weight_files=len(files), quantized_input=bool(quant),
                      source_bits=(q or {}).get("bits"),source_weight_bytes=sum(p.stat().st_size for p in files))
        return result
    eight = bool(opts) and bnb_weights.options(opts).mode == "int8"
    four = bool(opts) and not eight
    table,dtypes=registry.safetensor_table(root,weights=single,bnb=four,bnb8=eight)
    if not (four or eight):
        registry.check_tensors(table,geom,spec)
    result.update(source_format="hf-bitsandbytes-safetensors" if eight or four else "hf-safetensors",
                  source_dtypes=dtypes, quantized_input=bool(eight or four),
                  checkpoint_inventory="tensor_headers_only" if eight or four else "tensor_names_shapes_offsets",
                  source_weight_bytes=sum(p.stat().st_size for p in files),
                  source_weight_files=len(files))
    return result


def adapter_layout(folder):
    """Only a recognized Trainer checkpoint may carry ignored training-state files."""
    from models.whisper import lora
    require(folder.is_dir() and not folder.is_symlink(),"supply a local PEFT adapter directory")
    files = [folder/name for name in (lora.WEIGHTS,lora.TORCH_WEIGHTS)
             if (folder/name).exists() or (folder/name).is_symlink()]
    require(len(files)==1 and (folder/lora.CONFIG).is_file(),
            "supply one adapter and its adapter_config.json in a separate folder")
    selected = (registry.regfile(folder/lora.CONFIG),registry.regfile(files[0]))
    # Match the runtime's dedicated adapter layout. In particular, never drop
    # another set of weights, a tokenizer, or a model configuration.
    docs = {"README.md","LICENSE","LICENSE.txt",".gitattributes","NOTICE","NOTICE.txt"}
    ignored = set()
    for path in folder.iterdir():
        if path in selected or (path.name==".cache" and path.is_dir() and not path.is_symlink()):
            continue
        registry.regfile(path)
        if TRAINING_STATE.fullmatch(path.name):
            ignored.add(path.name)
        else:
            require(path.name in docs,"keep the adapter separate from other weights, code and tokenizer files")
    require(not ignored or {"training_args.bin","trainer_state.json"} & ignored,
            "ambiguous training files in adapter directory")
    return dict(files=selected,stamps=[registry._stamp(path) for path in selected],ignored=sorted(ignored))


@contextmanager
def adapter_input(a):
    layout = a.adapter_layout
    require(layout==adapter_layout(a.adapter),"adapter changed since preview")
    if not layout["ignored"]:
        yield a.adapter
        return
    with TemporaryDirectory(prefix=".lora-",dir=a.out) as tmp:
        for path in layout["files"]:
            shutil.copyfile(path,Path(tmp)/path.name,follow_symlinks=False)
        require(layout==adapter_layout(a.adapter),"adapter changed during staging")
        yield Path(tmp)


def adapter_preview(a, model):
    """Run the shipped PEFT shape checks without reading matrix values or choosing a base by name."""
    from models.whisper import lora
    a.adapter_layout = layout = adapter_layout(a.adapter)
    config_path, weights = layout["files"]
    config = load(config_path,1<<20)
    require(isinstance(config,dict) and config.get("peft_type")=="LORA","expected PEFT LORA")
    result = dict(adapter_format="torch-zip" if weights.name==lora.TORCH_WEIGHTS else "safetensors",
                  source_bytes=weights.stat().st_size,check="defer_to_registration",
                  ignored_training_files=layout["ignored"],
                  temporary_bytes=sum(p.stat().st_size for p in layout["files"]) if layout["ignored"] else 0)
    if model.get("is_multilingual") is None:
        return result  # e.g. a standalone OpenAI archive with implicit metadata.
    shape = Shape(**model["geometry"])
    default = lora.recipe(config,shape.family(),model["is_multilingual"])
    # The same runtime resolver checks every A/B and bias shape. It needs
    # only the final dimensions field of each base tensor descriptor here.
    dims = shape.tensors(model["vocab_size"],model["projection_tied"])
    parts = {key:(value,) for key,value in dims.items()}
    selected = lora.targets(config,parts)
    settings = lora.settings(config,selected,default)
    _,types = lora.matrices(weights,settings,parts,bias=config.get("bias","none"),
                            lora_bias=config.get("lora_bias") is True)
    result.update(check="target_names_and_shapes",targets=len(selected),source_dtypes=types,
                  rank=lora.describe_settings(settings,default)["rank"])
    return result


def preview(a):
    require(a.model.is_dir() or a.model.is_file(), "supply an existing local model directory or file")
    existing = registered(a.model)
    a.hf_layout = None if existing else hf_layout(a)
    result = catalogue(a) if existing else raw(a)
    if a.hf_layout:
        result["hf_assembly"] = a.hf_layout["assembly"]
    result.setdefault("missing",[])
    result.update(check="host_preview", weights_verified=False, device_verified=False,
                  registration_required=not existing, execution_dtype="float16")
    if result.get("quantized_input"):
        result["weight_transform"]="dequantize_to_fp16"
    elif result.get("source_dtypes"):
        result["weight_transform"] = ("round_to_fp16" if {"F32","BF16"}.intersection(result["source_dtypes"])
                                      else "native_fp16")
    return result
