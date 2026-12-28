"""Data-only reconstruction of Whisper's five-file Transformers tokenizer export."""
import hashlib

from .shape import canonical, decode, identity, require


FILES = ("vocab.json", "merges.txt", "added_tokens.json", "tokenizer_config.json", "special_tokens_map.json")
EOT = "<|endoftext|>"
SOT = "<|startoftranscript|>"
NOTIME = "<|notimestamps|>"
FLAGS = {"lstrip", "rstrip", "single_word", "normalized", "special"}
ROLES = {"bos_token", "eos_token", "unk_token", "pad_token", "additional_special_tokens"}
OPTIONS = ROLES | {
    "tokenizer_class", "processor_class", "added_tokens_decoder", "add_prefix_space", "add_bos_token",
    "add_eos_token", "errors", "language", "task", "predict_timestamps", "split_special_tokens",
    "model_max_length", "name_or_path", "tokenizer_file", "clean_up_tokenization_spaces",
    "padding_side", "truncation_side", "extra_special_tokens", "return_attention_mask", "verbose",
}
# Lexical IDs, ordered BPE merges, and [token, special] sequences were independently
# checked against the pinned public HF exports. Do not guess an unknown split order.
NO_SPACE_T = "e750723251098bfea781ccb1bf3e4657175d280ba424d0a0f60c8468251c7b56"
LEXICAL = {
    50256: ("04b61d59c5b2bfa029f7833af79a38af9761fb57c358db79d080dc0a1b1a13a8",
            {"68e3bde743a315bf314331e9000e97a0c36a7972fe3609acf7fb56d731953f92"}),
    50257: ("2733bdda1fc82acb83e4bfa2059eb57a3b8d7529950648da76ed2c40636c0d91",
            {"eb65408c0826f4cf9347f481c1c48abaad87abfca6045037fd98a6049f76eace", NO_SPACE_T}),
}
CONTROLS = {
    (50256, 1608): "edecd16e7575b3124f92e0a5d52fd9275faddeca3d38e021adec290b98738ef1",
    (50257, 1608): "0727c1945fdf2c075a6035c5369381c9b3da21aaed1f847e56641867fa3b0d5a",
    (50257, 1609): "46d158f8ea1cec7c37fa84a21797c7a47e9e31ec982c4913a3ba3e60e87ab709",
}


def _inputs(root):
    names = {p.name for p in root.iterdir()}
    missing = [name for name in FILES if name not in names]
    require(not missing, "missing tokenizer.json, incomplete legacy tokenizer: "+", ".join(missing))
    reserved = {*FILES, "normalizer.json", "tokenizer.json"}
    require("tokenizer.json" not in names and not any(n.lower() in reserved and n not in reserved for n in names),
            "ambiguous tokenizer files")
    data, pins = {}, {}
    for name in (*FILES, "normalizer.json"):
        if name not in names:
            continue
        path = root/name
        require(not path.is_symlink() and path.is_file(), "missing or unsafe legacy tokenizer file: "+name)
        size = path.stat().st_size
        require(0<size<=32<<20, "invalid legacy tokenizer size: "+name)
        with path.open("rb") as f:
            raw = f.read(size+1)
        require(len(raw)==size, "legacy tokenizer file changed size: "+name)
        pins[name] = hashlib.sha256(raw).hexdigest()
        data[name] = raw.decode("utf-8") if name=="merges.txt" else decode(raw)
        require(name=="merges.txt" or isinstance(data[name],dict), "expected a JSON object: "+name)
    require(all(isinstance(v,str) for v in data.get("normalizer.json",{}).values()),
            "unexpected legacy spelling normalizer")
    return data, pins


def _additions(cfg, vocab, added):
    rows = cfg.get("added_tokens_decoder")
    require(isinstance(rows,dict) and 0<len(rows)<=262144, "legacy tokenizer requires added_tokens_decoder")
    require(len(vocab)+len(added)<=262144, "oversized legacy tokenizer vocabulary")
    by_id, by_name = {}, {}
    for key, record in rows.items():
        require(key.isascii() and key.isdecimal() and len(key)<=6 and str(int(key))==key and int(key)<262144
                and isinstance(record,dict) and record.keys()==FLAGS|{"content"}
                and all(type(record[k]) is bool for k in FLAGS), "invalid legacy token descriptor")
        text, i = record["content"], int(key)
        require(isinstance(text,str) and 0<len(text)<=4096 and text not in by_name and vocab.get(text,i)==i
                and (i>=len(vocab) or text in vocab), "duplicate or reassigned legacy token")
        by_id[i] = by_name[text] = dict(id=i, **record)
    require(sorted(i for i in by_id if i>=len(vocab))==list(range(len(vocab),len(vocab)+len(added)))
            and all(type(v) is int for v in added.values())
            and added=={name:r["id"] for name,r in by_name.items() if name not in vocab},
            "legacy added_tokens.json disagrees with token IDs")
    return by_id, by_name


def _older_config(cfg, special, vocab, added):
    """Old WhisperTokenizer exported only a token-to-ID map and a complete special-token list."""
    markers = special.get("additional_special_tokens")
    require(isinstance(markers,list) and 0<len(markers)<=108 and all(isinstance(t,str) for t in markers)
            and len(added)<=1608
            and EOT in vocab and EOT not in added and not (added.keys()&vocab.keys())
            and all(type(i) is int for i in added.values()) and len(set(added.values()))==len(added),
            "legacy tokenizer requires added_tokens_decoder or a complete standard role map")
    eot = special.get("bos_token")
    require(isinstance(eot,dict) and (FLAGS-{"special"})<=eot.keys() and eot.get("content")==EOT
            and type(vocab[EOT]) is int, "legacy tokenizer lacks explicit end-of-text flags")
    # In the older format the base-vocabulary EOT retains its declared flags.
    # Newly added control words are special and timestamps are ordinary tokens.
    controls = set(markers)
    decoder = {str(i):dict(content=t,lstrip=False,rstrip=False,single_word=False,
                           special=t in controls,normalized=t not in controls) for t,i in added.items()}
    decoder[str(vocab[EOT])] = dict(content=EOT,special=True,**{k:eot[k] for k in FLAGS-{"special"}})
    result = dict(cfg,added_tokens_decoder=decoder)
    for k in ("additional_special_tokens","pad_token"):
        if result.get(k) is None:
            result[k] = special.get(k)
    return result


def _roles(cfg, special, rows):
    def name(value):
        if isinstance(value,str):
            value = {"content":value}
        require(isinstance(value,dict) and value.keys()<=FLAGS|{"content","__type"}
                and value.get("__type","AddedToken")=="AddedToken" and isinstance(value.get("content"),str),
                "invalid legacy special token")
        row = rows.get(value["content"])
        require(row and row["special"] and all(value[k] is row[k] for k in value.keys()&FLAGS),
                "legacy special token flags or IDs disagree")
        return row["content"]

    def roles(data):
        for role in ("bos_token","eos_token","unk_token"):
            require(name(data.get(role))==EOT, "unexpected legacy "+role)
        pad = name(data["pad_token"]) if data.get("pad_token") is not None else None
        require(pad in (None,EOT), "unexpected legacy pad_token, export matching tokenizer.json")
        extra = data.get("additional_special_tokens",[])
        require(isinstance(extra,list), "invalid legacy additional_special_tokens")
        names = [name(v) for v in extra]
        require(len(set(names))==len(names), "duplicate legacy special token")
        return pad,names

    require(special.keys()<=ROLES and roles(cfg)==roles(special), "legacy special_tokens_map.json mismatch")


def _tables(vocab, text, rows, by_name, *, inferred=False):
    require(EOT in by_name and NOTIME in by_name, "missing legacy control tokens")
    eos = by_name[EOT]["id"]
    count = by_name[NOTIME]["id"]-eos+1502
    require((eos,count) in CONTROLS and all(i in rows for i in range(eos,eos+count)),
            "unsupported legacy control layout, export matching tokenizer.json")
    require(not inferred or len(rows)==count, "custom tokens require explicit added_tokens_decoder")
    controls = [[rows[i]["content"],rows[i]["special"]] for i in range(eos,eos+count)]
    require(identity(controls)==CONTROLS[eos,count], "legacy language, control or timestamp table mismatch")
    ids, allowed = LEXICAL[eos]
    require(len(vocab) in (eos,eos+1) and (len(vocab)==eos or vocab.get(EOT)==eos)
            and all(type(i) is int for i in vocab.values())
            and identity({k:i for k,i in vocab.items() if k!=EOT})==ids,
            "unsupported legacy lexical IDs, export matching tokenizer.json")
    # WhisperTokenizer consumes split("\n")[1:-1]. A missing header or final newline
    # silently discards a real merge. The known 49,999-merge table is valid as-is.
    require(text.count("\n")<=262144, "oversized legacy BPE table")
    lines = text.replace("\r\n","\n").split("\n")
    require(lines[0]=="#version: 0.2" and lines[-1]=="", "legacy merges.txt requires header and final newline")
    require(all(line.count(" ")==1 for line in lines[1:-1]), "invalid legacy BPE merge")
    merges = [line.split(" ") for line in lines[1:-1]]
    require(identity(merges) in allowed, "legacy BPE merge order or vocabulary mismatch, export matching tokenizer.json")
    return merges


def _prefix(cfg, rows):
    names = [SOT]
    language = cfg.get("language")
    if language is not None:
        require(isinstance(language,str) and 0<len(language)<=64, "invalid legacy language")
        # Only the language names and order from the installed Whisper implementation.
        # No user paths, imports or configuration are passed to Transformers.
        try:
            from transformers.models.whisper.tokenization_whisper import LANGUAGES, TO_LANGUAGE_CODE
        except ImportError as exc:
            raise ValueError("legacy language requires installed Transformers or matching tokenizer.json") from exc
        code = TO_LANGUAGE_CODE.get(language.lower(),language.lower())
        require(code in LANGUAGES, "unknown legacy language")
        token = "<|"+code+"|>"
        if code=="he" and token not in rows:
            token = "<|iw|>"
        require(token in rows and rows[token]["id"]==rows[SOT]["id"]+1+list(LANGUAGES).index(code),
                "legacy language prefix differs from tokenizer")
        names.append(token)
    task = cfg.get("task")
    require(task in (None,"transcribe","translate") and type(cfg.get("predict_timestamps",False)) is bool,
            "invalid legacy task or timestamp option")
    if task:
        names.append("<|"+task+"|>")
    if not cfg.get("predict_timestamps"):
        names.append(NOTIME)
    return names


def rebuild(root):
    """Return the same backend representation as loading this export in WhisperTokenizerFast."""
    data, pins = _inputs(root)
    cfg, vocab = data["tokenizer_config.json"], data["vocab.json"]
    require(cfg.keys()<=OPTIONS and cfg.get("tokenizer_class") in ("WhisperTokenizer","WhisperTokenizerFast")
            and cfg.get("processor_class") in (None,"WhisperProcessor") and cfg.get("tokenizer_file") is None
            and cfg.get("errors","replace")=="replace" and cfg.get("extra_special_tokens") in (None,{})
            and type(cfg.get("return_attention_mask",False)) is bool
            and all(cfg.get(k,False) is False for k in ("split_special_tokens","add_bos_token","add_eos_token")),
            "unsupported legacy tokenizer configuration, export matching tokenizer.json")
    require(cfg.get("add_prefix_space",False) is False,
            "fast and slow add_prefix_space differ on leading whitespace, export matching tokenizer.json")
    inferred = "added_tokens_decoder" not in cfg
    if inferred:
        cfg = _older_config(cfg,data["special_tokens_map.json"],vocab,data["added_tokens.json"])
    rows, by_name = _additions(cfg,vocab,data["added_tokens.json"])
    _roles(cfg,data["special_tokens_map.json"],by_name)
    merges = _tables(vocab,data["merges.txt"],rows,by_name,inferred=inferred)
    prefix = _prefix(cfg,by_name)
    template = " ".join(f"{t}:0" for t in prefix)
    try:
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors
    except ImportError as exc:
        raise ValueError("legacy tokenizer requires the tokenizers package") from exc
    try:
        tk = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(m) for m in merges], dropout=None,
                                  continuing_subword_prefix="",end_of_word_suffix="",fuse_unk=False))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
        tk.add_tokens([AddedToken(**{k:v for k,v in rows[i].items() if k!="id"}) for i in sorted(rows)])
        tk.post_processor = processors.TemplateProcessing(
            single=f"{template} $A:0 {EOT}:0", pair=f"{template} $A:0 $B:1 {EOT}:1",
            special_tokens=[(name,by_name[name]["id"]) for name in [EOT,*prefix]])
        result = decode(tk.to_str().encode())
    except Exception as exc:
        raise ValueError("unable to rebuild legacy Whisper tokenizer") from exc
    require(result["added_tokens"]==[rows[i] for i in sorted(rows)] and tk.get_vocab()=={**vocab,**data["added_tokens.json"]},
            "legacy tokenizer reconstruction changed token IDs or flags")
    proof = dict(format="hf-whisper-legacy",source_id="wsp-tok-"+identity(pins),files_sha256=pins,
                 added_token_policy="standard_role_map" if inferred else "explicit_decoder",
                 tokenizer_sha256=hashlib.sha256(canonical(result)+b"\n").hexdigest(),
                 prefix_ids=[by_name[t]["id"] for t in prefix])
    return result, proof
