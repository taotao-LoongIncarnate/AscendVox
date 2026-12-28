"""Layout signatures supported by this build. A match is not a hardware measurement."""
from core.contract import Need
from kernels import Catalog, Kernel
from .shape import ABI

SHORT = (ABI.encoder_attention_heads, ABI.enc_head, 288)
FULL = (ABI.encoder_attention_heads, ABI.enc_head, ABI.max_source_positions)
LINEAR = (ABI.d_model, ABI.encoder_ffn_dim)
LIVE_PREFIX = "live812/c288/engine/b2_round2/v11/"
LIVE = (
    ("self_attention", "attention/sa.asc", LIVE_PREFIX + "sa.asc"),
    ("layer_norm", "normalization/smallln.asc", LIVE_PREFIX + "smallln.asc"),
    ("projection", "matmul/cube19.asc", LIVE_PREFIX + "cube19.asc"),
    ("quant_norm", "normalization/qnorm20.asc", LIVE_PREFIX + "qnorm20.asc"),
    ("projection_quant", "fusion/gq19.asc", LIVE_PREFIX + "gq19.asc"),
    ("preview_attention", "attention/attn778.asc", "live812/attn778.asc"),
    ("fold_attention", "attention/attn802.asc", "live812/attn802.asc"),
)


def catalog():
    # Width is the scheduler's physical row count, not the active connection count.
    entries = [Kernel(op, path, "910B3", "fp16", SHORT, tuple(range(1, 17))) for op, path, _ in LIVE]
    entries.extend((
        Kernel("full_fc1", "matmul/ff692.asc", "910B3", "fp16", LINEAR, (1,)),
        Kernel("full_self", "attention/self174.asc", "910B3", "fp16", FULL, (1,)),
        Kernel("batch_owner", "addon752.tgz#rank752", "910B3", "fp16", LINEAR, (200,)),
    ))
    return Catalog(entries)


def requirements(profile, width):
    if profile == "short144":
        return tuple(Need(op, SHORT, width) for op, _, _ in LIVE)
    if profile == "fast":
        return (Need("batch_owner", LINEAR, width),)
    if profile == "direct":
        return (Need("full_fc1", LINEAR, width), Need("full_self", FULL, width))
    return ()


def fc1_trial(geometry, device):
    """Eligibility to *measure* per-layer static INT8 on a single full window."""
    g = geometry
    reasons = []
    if device not in ("cpu", "910B3"):
        reasons.append("unsupported_device")
    if (g.num_mel_bins not in (80, 128) or g.max_source_positions != 1500
            or not 0 < g.encoder_layers <= 32 or not 0 < g.d_model <= 1280
            or not 0 < g.encoder_ffn_dim <= 5120):
        reasons.append("unsupported_fc1_dimensions")
    if device == "910B3" and (g.family() == "custom" or not 1 <= g.decoder_layers <= g.encoder_layers):
        reasons.append("requires_standard_whisper_encoder_and_compatible_decoder")
    return dict(engine="eager", operator="encoder_fc1", device=device, dtype="float16", batch_size=1,
                kernel="torch._int_mm" if device == "cpu" else "torch_npu.npu_quant_matmul",
                input=[1, g.max_source_positions, g.d_model], output=g.encoder_ffn_dim,
                eligible=not reasons, blocked_by=reasons, device_verified=False, needs_calibration=True)


def blockers(card, profile, device="910B3"):
    """Check the registered ABI and the full set of required compile-time shapes."""
    from .shape import execution_plan
    general = execution_plan(card)
    why = list(general["selection"]) if general["engine"] != "direct" else []
    if device != "910B3":
        return why + ["requires_910B3"]
    library = catalog()
    widths = range(1, 17) if profile == "short144" else (200,)
    for width in widths:
        for need in requirements(profile, width):
            if library.resolve(need, device, "fp16") is None:
                why.append(f"missing {need.op} at width {width}")
    return why
