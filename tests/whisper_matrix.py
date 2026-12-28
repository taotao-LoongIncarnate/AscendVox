"""Per-repository evidence levels for check_whisper_metadata.py --matrix. Local reads only."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

from models.whisper import ct2,registry,sources
from models.whisper.shape import Shape,digest,identity,load,require
from prepare_whisper_headers import plans,read_header


def inspect_header(data,pin,meta):
    require(len(data)==pin["bytes"] and hashlib.sha256(data).hexdigest()==pin["sha256"],
            "header digest does not match the pinned source")
    if pin["file"]=="model.bin":
        return dict(kind="ct2_preamble",**ct2.preamble(data))
    table,offset=registry.read_tensor_header(io.BytesIO(data),pin["full_bytes"])
    require(offset==len(data),"header must end before the tensor payload")
    spec=dict(vocab=meta["vocab"],tied=meta["projection_tied"])
    shapes={name:tuple(item["shape"]) for name,item in table.items()}
    registry.check_tensors({k:(shape,) for k,shape in shapes.items()},Shape(**meta["shape"]),spec)
    return dict(kind="safetensors_header",stored_tensors=len(table),stored_schema_sha256=identity(shapes),
                stored_dtypes=dict(Counter(v["dtype"] for v in table.values())),
                projection_present="proj_out.weight" in table)


def reference(config_path,expected_sha256,data,pin,meta):
    """Independent HF schema and storage layout check. No Auto classes, downloads or weight allocation."""
    import torch
    import transformers
    with registry.regfile(config_path).open("rb") as f:
        raw=f.read((32<<20)+1)
    require(hashlib.sha256(raw).hexdigest()==expected_sha256,"HF configuration changed")
    cfg=transformers.WhisperConfig.from_dict(json.loads(raw))
    require(cfg.vocab_size==meta["vocab"] and cfg.eos_token_id==meta["eos"] and
            all(getattr(cfg,k)==v for k,v in meta["shape"].items()),"upstream Whisper configuration mismatch")
    with torch.device("meta"):
        model=transformers.WhisperForConditionalGeneration(cfg)
    tied=model.proj_out.weight is model.model.decoder.embed_tokens.weight
    require(tied==meta["projection_tied"],"upstream projection sharing mismatch")
    state=model.state_dict()
    require(all(t.device.type=="meta" for t in state.values()),"expected only meta tensors")
    # Reparse the directory independently of the runtime parser, after pin and format verification.
    require(int.from_bytes(data[:8],"little")+8==len(data),"upstream tensor directory length mismatch")
    entries=json.loads(data[8:])
    entries.pop("__metadata__",None)
    if tied and "proj_out.weight" not in entries:
        state.pop("proj_out.weight")
    require(state.keys()==entries.keys(),"tensor names differ from upstream Whisper")
    size=0
    for name,item in sorted(entries.items(),key=lambda kv:kv[1]["data_offsets"]):
        tensor=state[name]
        require(list(tensor.shape)==item["shape"],"upstream shape mismatch for "+name)
        length=tensor.numel()*{"F16":2,"F32":4,"BF16":2}[item["dtype"]]
        require(item["data_offsets"]==[size,size+length],"upstream byte span mismatch for "+name)
        size+=length
    require(len(data)+size==pin["full_bytes"],"upstream total size mismatch")
    return dict(device="meta",torch=torch.__version__,transformers=transformers.__version__,
                tensors=len(state),tied=tied,config_sha256=expected_sha256,payload_bytes=size,
                schema_sha256=identity({k:tuple(v.shape) for k,v in state.items()}))


def replay(repo,locations,meta,pin):
    """Bind the supplied full export, registration, metadata and header to exactly one row."""
    original,registered=locations
    source=sources.plan(repo)
    before=registry.source_stamp(original)
    sources.verify_directory(original,source)
    sha=source["files"][pin["file"]]["sha256"]
    with (original/pin["file"]).open("rb") as f:
        header=inspect_header(f.read(pin["bytes"]),pin,meta)
    profile=registry.probe(original)
    require(profile["files"]==1 and profile["geometry"]==meta["shape"] and
            profile["projection_tied"]==meta["projection_tied"] and profile["vocab_size"]==meta["vocab"],
            "real weights and paired metadata disagree on geometry")
    # The caller selects an existing ID. Replay its language selection, never a model-name default.
    card=load(registered/"model.json")
    require(isinstance(card,dict) and card.get("model_id")==registered.name and isinstance(card.get("spec"),dict)
            and isinstance(card["spec"].get("prompts"),dict),"invalid registered language selection")
    languages=sorted(card["spec"]["prompts"])
    require(languages and set(languages)<=set(profile["languages"]) and len(profile["languages"])==meta["languages"],
            "registered languages do not match the source")
    receipt=registry.verify_import(original,registered.parent,languages=languages,expected_id=registered.name,expected=sha)
    require(before==registry.source_stamp(original),"pinned export changed during replay")
    require(receipt["registration_verified"] is True and receipt["weights_verified"] is True and
            receipt["published"] is False and receipt["model_id"]==registered.name and
            receipt["verified_source_sha256"]==sha,"full registration replay did not verify the requested source")
    require(all(receipt[k]==meta[k] for k in ("bpe_merges_sha256","alignment_head_count","alignment_policy"))
            and receipt["languages"]==languages,"registered language, BPE or alignment mismatch")
    fields=("source_format","source_dtypes","languages","model_id","weights_sha256","weight_transform","tensors")
    return header,{k:receipt[k] for k in fields}


def matrix(args,audit_catalog):
    require(not args.transformers or (args.root and args.headers),"upstream check requires metadata and headers")
    table=plans()
    models,aliases=sources.catalog()
    checks={}
    for name,folder,registered in args.full or ():
        repo=aliases.get(name,name)
        require(repo in table and repo not in checks,"unknown or duplicate complete model")
        target=Path(registered).expanduser()
        require(registry.SAFE_ID.fullmatch(target.name),"supply the exact existing registration path")
        checks[repo]=(Path(folder).expanduser(),target)
    for repo,(folder,target) in checks.items():
        require(folder.is_dir() and not folder.is_symlink(),repo+": missing or linked source directory")
        require(target.is_dir() and not target.is_symlink(),repo+": missing or linked registration")
    header_root=None
    if args.headers:
        require(args.headers.is_dir() and not args.headers.is_symlink(),"select an independent local header directory")
        header_root=args.headers.resolve(strict=True)
    details={}
    metadata={}
    if args.root:
        audit=audit_catalog(args.root,details)
        metadata=audit["results"]
        require(metadata.keys()==details.keys()==models.keys(),"incomplete metadata results")
    rows=[]
    for repo,model in models.items():
        pin=table[repo]
        meta=header=proof=None
        status="catalog_only"
        geometry="unknown"
        try:
            if metadata:
                meta=dict(metadata[repo],**details[repo])
                status="metadata_only"
                geometry=meta["geometry"]
            if header_root:
                data=read_header(header_root,repo,pin)
                header=inspect_header(data,pin,meta)
                status=header["kind"]
                if status=="safetensors_header":
                    geometry="hf_config_and_tensor_directory"
            if repo in checks:
                header,proof=replay(repo,checks[repo],meta,pin)
                status="full_registration"
                geometry="verified_source"
            if args.transformers and pin["file"]=="model.safetensors":
                ref=reference(args.root/repo/"config.json",model["files"]["config.json"]["sha256"],
                              data,pin,meta)
                require(ref["schema_sha256"]==header["stored_schema_sha256"],"upstream tensor set mismatch")
                header["transformers_reference"]=ref
        except (OSError,ValueError,RuntimeError) as exc:
            raise ValueError(f"{repo}: {exc}") from exc
        rows.append(dict(repo=repo,revision=model["revision"],license=model["license"],
            aliases=sorted(k for k,v in aliases.items() if v==repo),file=pin["file"],source_bytes=pin["full_bytes"],
            source_sha256=model["files"][pin["file"]]["sha256"],status=status,geometry_source=geometry,
            metadata=meta,header=header,header_sha256=pin["sha256"] if header else None,registration=proof,
            metadata_verified=meta is not None,weights_verified=proof is not None,
            registration_verified=proof is not None,inference_verified=False,device_verified=False))
    return dict(schema=1,source_lock_sha256=digest(sources.LOCK),counts=dict(Counter(r["status"] for r in rows)),
                repositories=len(rows),rows=rows,inference_verified=False,device_verified=False)


def _evidence(row):
    head=row["header"]
    if row["registration"]:
        proof=row["registration"]
        languages=proof.get("languages")
        subset="（"+" ".join(languages)+"）" if languages and len(languages)<row["metadata"]["languages"] else ""
        return "完整注册 "+"+".join(sorted(proof["source_dtypes"]))+subset
    if not head:
        return "仅元数据" if row["metadata"] else "仅清单"
    if head["kind"]=="ct2_preamble":
        return f"CT2 前导 {head['variables']}"
    return "张量目录 "+"+".join(f"{dtype} × {count}" for dtype,count in sorted(head["stored_dtypes"].items()))


def render(report):
    paired=[r for r in report["rows"] if r["repo"]!=sources.NAIJAVOX]
    extra=[r for r in report["rows"] if r["repo"]==sources.NAIJAVOX]
    counts=Counter(r["status"] for r in paired)
    labels={"full_registration":"完整注册","safetensors_header":"张量目录",
            "ct2_preamble":"CT2 前导","metadata_only":"仅元数据","catalog_only":"仅清单"}
    summary="，".join(f"{labels[k]} {n} 份" for k in labels if (n:=counts.get(k)))
    caption=f"共 {len(paired)} 个固定版本，{summary}。"
    if extra:
        caption=f"原有 {len(paired)} 个固定版本，{summary}。另列第 {report['repositories']} 项 {sources.NAIJAVOX}，{_evidence(extra[0])}。"
    lines=["# Whisper 公共模型兼容矩阵","",
           caption+"此表记录本地导入检查进度，未测推理质量或设备性能。","",
           "每行链接指向清单固定的提交。短名称选择 CT2，使用 HF 权重时请传完整仓库名。"
           "这份清单每个版本只有一个权重文件。客户多分片导出的复核见[模型导入说明](whisper-import.md)。","",
           "- **完整注册**核对原始文件、结构、权重转换结果和已登记快照。精度标记指源文件存储类型。",
           "- **张量目录**核对 safetensors 全部张量名称、精度、形状和偏移。数字为张量数。未读权重数据区。",
           "- **CT2 前导**只读取 26 字节，确认二进制 v6、WhisperSpec 修订 3 及声明的变量数。"
           "未遍历实际张量，带 \\* 的结构和 Mel 维度取自配对 HF 配置。",
           "- **仅元数据**核对配置、词表、提示和对齐头。**仅清单**表示尚未检查该版本的任何输入文件。","",
           "结构按编码层数、解码层数和隐藏宽度列出。词元数包含控制词元和时间戳。"
           "语种数表示可构造的提示数量，具体训练范围和任务能力请核对模型卡，尤其是蒸馏模型。","",
           "| 仓库 | 短名称 | 编码 / 解码 · 宽度 | Mel | 词元 / 语种 | BPE 合并 | 对齐头 | 核验范围 |",
           "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |"]
    registered=[]
    for row in paired+extra:
        repo=row["repo"]
        caption=f"[{repo}](https://huggingface.co/{repo}/tree/{row['revision']})"
        alias=", ".join(row["aliases"]) or "–"
        meta=row["metadata"]
        shape=mel=tokens=bpe=heads="–"
        if meta:
            cfg=meta["shape"]
            star="\\*" if row["geometry_source"]=="paired_hf_fixture" else ""
            shape=f"{cfg['encoder_layers']} / {cfg['decoder_layers']} · {cfg['d_model']}{star}"
            mel=f"{cfg['num_mel_bins']}{star}"
            tokens=f"{meta['vocab']} / {meta['languages']}"
            bpe=f"{meta['bpe_merge_count']:,}"
            method="回退" if meta["alignment_policy"]=="last_half_decoder" else "原表"
            if "small_en_teacher_heads_replaced_with_last_half_decoder_heads" in meta["warnings"]:
                method="替换"
            heads=f"{method} {meta['alignment_head_count']}"
        lines.append(f"| {caption} | {alias} | {shape} | {mel} | {tokens} | {bpe} | {heads} | {_evidence(row)} |")
        if row["registration"]:
            registered.append(f"| {repo} | `{row['registration']['model_id']}` |")
    if any(r["metadata"] for r in report["rows"]):
        lines+=["","BPE 合并数为 49,999 的版本缺少首条空格与字母 t 的合并规则，导入保留原始提示编码。"
                "对齐头标记为“回退”时源模型没有指定头表，标记为“替换”时已识别出不适用于学生模型的教师头表。"
                "两种情况都使用解码器后半层的全部头，均需另行评估时间戳精度。"]
    if registered:
        lines+=["","## 已核验的完整注册","","下列 ID 绑定规范权重及实际配套配置，不能跨版本套用。","",
                "| 仓库 | 注册 ID |","| --- | --- |",*registered]
    lines+=["","[离线复核及分片测试](whisper-import.md#复核公共模型兼容矩阵)",""]
    return "\n".join(lines)
