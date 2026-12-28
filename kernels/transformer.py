"""Explicit torch-npu bindings for residual normalization and biased attention.

The model owns the projection, relative-position indexing, visibility and
cache layout. These operations have no mutable state and do not import a
device library on discovery or on a reference execution.
"""


def capabilities(backend, spec):
    head = spec.width // spec.heads
    return dict(fuse_norm=(callable(getattr(backend, "npu_add_layer_norm", None))
                           and spec.width % 16 == 0 and spec.layers > int(spec.scale)),
                fusion_attention=(callable(getattr(backend, "npu_fusion_attention", None))
                                  and head % 8 == 0 and head <= 256))


def residual_norm(backend, x, update, norm):
    normalized, _, _, residual = backend.npu_add_layer_norm(
        x, update, norm.weight, norm.bias, epsilon=norm.eps, additional_output=True)
    return residual, normalized


def biased_attention(backend, query, key, value, bias, visible):
    """BNSD, with unscaled additive scores and a separate exclusion mask."""
    # A finite sentinel in the positional scores alone can be cancelled
    # by a large content score. The NPU mask uses True for excluded keys.
    denied = (~visible).expand(-1, 1, query.size(-2), -1).contiguous()
    return backend.npu_fusion_attention(
        query.contiguous(), key.contiguous(), value.contiguous(), query.size(1), "BNSD",
        pse=bias.contiguous(), atten_mask=denied, scale=query.size(-1) ** -0.5,
        gen_mask_parallel=False, sync=True)[0]
