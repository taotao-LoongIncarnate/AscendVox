"""Reconstruct optional encoder and decoder work from delivered rows, including tails."""
from math import isfinite
from .plan import HASH, identity, require


MASK_MODES = ("mask-graph", "vector-graph")
STEP_MODES = ("step-graph", *MASK_MODES)
CROSS_MODES = ("cross-graph", *STEP_MODES)
PREFIX_MODES = ("prefill-graph", *CROSS_MODES)
GRAPH_MODES = ("graph", *PREFIX_MODES)


def encoder_rows(encoder, decoder, clips, *, short_frames=288):
    """Reconstruct the cross-cache length from the requested pair and frozen PCM durations."""
    require(type(short_frames) is int and (short_frames == 288 or
            (short_frames == 256 and encoder == "short-graph")), "invalid short encoder width")
    if encoder == "short-graph":
        require(decoder == "vector-graph", "short-graph requires vector-graph")
        require(clips and all(16000 <= c["samples"] <= 64000 for c in clips),
                "short-graph requires 1 to 4 seconds per recording")
        return short_frames
    require(decoder != "vector-graph" or encoder == "fused-graph",
            "vector-graph requires fused-graph or short-graph")
    return 1500


def expected(plan, encoder, decoder, *, hidden, layers, depth, short_frames=288):
    """Independent descriptors. Quantities are derived from the registration and frozen task."""
    require(type(hidden) is int and hidden>0 and hidden%64==0
            and type(layers) is int and layers>0 and type(depth) is int and depth>0,
            "invalid attention width or depth")
    require(encoder in (None,"packed","fused","packed-nd","fused-nd","packed-graph","fused-graph","flash","short-graph")
            and decoder in (None,"static",*GRAPH_MODES), "unknown operator trial")
    rows = encoder_rows(encoder, decoder, plan.get("clips"), short_frames=short_frames)
    size=max(map(len,plan["origin"]["prompts"].values()))+plan["decoding"]["max_new_tokens"]
    return {"hidden":hidden,"encoder_layers":layers,"decoder_layers":depth,
            "packed_bytes":6*hidden*(hidden+1)*layers if encoder in ("packed","packed-nd","packed-graph") else 0,
            "kv_bytes_per_row":4*hidden*depth*(rows+size) if decoder else 0}


def check(plan, data, batches, steps):
    """Do not trust a matching total: verify every width with independently counted steps."""
    owner=data["evidence"]
    args=data.get("invocation",{})
    encoder, decoder = args.get("encoder_attention"),args.get("decoder_mode")
    # Historical short receipts always have 288 positions. Only a pinned
    # fit may select 256. Never infer the requested width from the kernel.
    if "short_frames" in args or "short_profile_sha256" in owner or "short_profile_sha256" in args:
        pin = args.get("short_profile_sha256")
        require(encoder == "short-graph" and args.get("short_frames") == 256
                and isinstance(pin, str) and HASH.fullmatch(pin) and owner.get("short_profile_sha256") == pin,
                "missing or mismatched C256 profile")
    frames = args.get("short_frames", 288)
    require(("encoder_work" in owner)==(encoder is not None)
            and ("fixed_decoder" in owner)==(decoder is not None)
            and ("operator_shape" in owner)==bool(encoder or decoder),"missing or extra operator evidence")
    if not encoder and not decoder:
        return
    shape=owner["operator_shape"]
    loaded=owner["loaded"]
    expected_shape=expected(plan,encoder,decoder,hidden=shape["hidden"],
                            layers=loaded["encoder_layers"],depth=loaded["decoder_layers"],short_frames=frames)
    require(identity(expected_shape)==identity(shape)
            and identity(owner["physical_widths"])==identity(dict(batches)), "wrong operator geometry or physical batch")
    if encoder:
        cpu=owner["device"]=="cpu"
        kernel="torch.scaled_dot_product_attention" if cpu else "torch_npu.npu_fused_infer_attention_score"
        if encoder in ("flash", "short-graph"):
            require(owner["device"] == "npu", "fusion attention requires a measured NPU owner")
            kernel = "torch_npu.npu_fusion_attention"
        proof=dict(kernel=kernel,mode=encoder,layers=shape["encoder_layers"],packed_bytes=shape["packed_bytes"],
                   batches=dict(batches),calls=sum(batches.values())*shape["encoder_layers"],
                   physical_rows=sum(int(k)*v for k,v in batches.items()))
        if encoder.endswith(("-graph","-nd")):
            proof["format_request"] = "allow_internal_format=False"
        if encoder.endswith("-graph"):
            proof["graph"] = dict(captures={k:1 for k in batches}, checks={k:2 for k in batches},
                                  replays=dict(batches))
        require((encoder=="packed" or not cpu) and identity(proof)==identity(owner["encoder_work"]),
                "encoder execution differs from registered order")
    if decoder:
        actual=owner["fixed_decoder"]
        capture=decoder in GRAPH_MODES
        cross = f"av_cross{frames}" if encoder == "short-graph" else "torch_npu.npu_incre_flash_attention"
        require(("cross_kernel" in actual) == (decoder in CROSS_MODES)
                and (decoder not in CROSS_MODES or actual["cross_kernel"] == cross),
                "wrong decoder cross attention kernel")
        require((not capture or owner["device"]=="npu") and "decoder_work" in owner
                and actual["failed"] is False and actual["mode"]==decoder
                and set(actual["slots"])==set(batches),"decoder slots or mode changed")
        metadata = dict(self_kernel="torch_npu.npu_incre_flash_attention", self_mask="bnsd_bool_future_mask",
                        self_projection_bytes=6*shape["hidden"]*(shape["hidden"]+1)*loaded["decoder_layers"])
        if decoder == "vector-graph":
            metadata.update(self_kernel="av_self64", self_mask="one_position_prefix_only")
        for field, value in metadata.items():
            require((field in actual) == (decoder in STEP_MODES) and
                    (decoder not in STEP_MODES or (type(actual[field]) is type(value) and actual[field] == value)),
                    "wrong decoder self attention descriptor")
        require(("token_mask" in actual) == (decoder in MASK_MODES)
                and (decoder not in MASK_MODES or actual["token_mask"] == "bool_masked_fill_argmax"),
                "wrong token suppression kernel")
        empty=dict(captures=0,prefill_calls=0,replays=0,steps=0)
        for key, count in batches.items():
            slot=actual["slots"][key]
            elapsed=slot["capture_ms"]
            live=dict(captures=int(capture),prefill_calls=count,replays=steps[key] if capture else 0,
                      steps=steps[key])
            if decoder in PREFIX_MODES:
                empty.update(prefix_captures=0,prefix_replays=0,prefix_checks=0)
                live.update(prefix_captures=1,prefix_replays=count,prefix_checks=1)
            if decoder in CROSS_MODES:
                empty.update(cross_dispatches=0)
                live.update(cross_dispatches=4*loaded["decoder_layers"])
            if decoder in STEP_MODES:
                empty.update(self_dispatches=0)
                live.update(self_dispatches=4*loaded["decoder_layers"])
            if decoder in MASK_MODES:
                empty.update(mask_dispatches=0)
                live.update(mask_dispatches=4)
            require(type(elapsed) in (int,float) and isfinite(elapsed) and elapsed>=0 and (elapsed>0)==capture
                    and slot["kv_bytes"]==shape["kv_bytes_per_row"]*int(key)
                    and identity(slot["live"])==identity(live) and identity(slot["warmup"])==identity(empty),
                    "decoder prefill, KV, capture or step counts differ from delivered tokens")
