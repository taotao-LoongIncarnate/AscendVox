"""One masked decoder token. Packing is shared by widths of one immutable owner only."""
from contextlib import ExitStack, contextmanager
from types import MethodType

from kernels.projection import PackedQKV
from .shape import require

KERNEL = "torch_npu.npu_incre_flash_attention"
LAYOUT = "bnsd_bool_future_mask"


def projections(engine, width, expected):
    layers = engine.model.model.decoder.layers
    require(engine.device == "npu" and engine.dtype == engine.torch.float16
            and not engine.model.training and len(layers) > 0, "invalid step projection owner")
    items = tuple(PackedQKV(layer.self_attn, engine.torch, width, "npu") for layer in layers)
    require(sum(item.nbytes for item in items) == expected, "unexpected step projection storage")
    return items


def _one(slot, layer, projection, kernel, calls, masks):
    """Use the exact additive mask delivered to layer zero. True masks a future key."""
    def forward(module, hidden_states, key_value_states=None, past_key_values=None, attention_mask=None,
                layer_head_mask=None, output_attentions=False, cache_position=None, **kwargs):
        t = slot.t
        b, h, d = slot.b, module.num_heads, module.head_dim
        require(not kwargs and key_value_states is None and slot.cache is past_key_values
                and cache_position is slot.pos and module.layer_idx == layer
                and module.is_decoder and module.is_causal and not module.training
                and not t.is_grad_enabled() and not output_attentions and layer_head_mask is None
                and d == 64 and module.scaling == 0.125 and hidden_states.shape == (b, 1, h*d)
                and hidden_states.device == slot.device and hidden_states.dtype == t.float16,
                "invalid incremental decoder self attention input")
        require(attention_mask is not None and attention_mask.shape == (1, 1, 1, slot.length)
                and attention_mask.device == slot.device and attention_mask.dtype == t.float16,
                "expected fixed single-row additive mask")
        if layer == 0:
            masks[:] = [attention_mask, (attention_mask < 0).expand(b, 1, 1, slot.length).contiguous()]
        require(masks and masks[0] is attention_mask, "step mask changed across layers")
        query, key, value = (x.view(b, h, 1, d) for x in projection(module, hidden_states))
        store = slot.cache.self_attention_cache
        k, v = store.update(key, value, layer, {"cache_position": cache_position})
        require(k is store.layers[layer].keys and v is store.layers[layer].values
                and k.shape == v.shape == (b, h, slot.length, d)
                and all(x.dtype == t.float16 and x.device == slot.device and x.is_contiguous()
                        for x in (query, k, v)), "step attention requires the fixed BNSD keys and values")
        result = kernel(query, k, v, atten_mask=masks[1], num_heads=h, scale_value=1.,
                        input_layout="BNSD", inner_precise=0)
        require(result.shape == query.shape and result.device == slot.device and result.dtype == t.float16,
                "unexpected step attention result")
        calls[layer] += 1
        return module.out_proj(result.reshape(b, 1, h*d)), None
    return forward


@contextmanager
def capture(slot, packed):
    """Patch this slot only during the three rehearsals and one graph capture."""
    require(slot.device.type == "npu" and slot.t.is_inference_mode_enabled()
            and not slot.engine.model.training and slot.kv_ptrs == slot.addresses(),
            "masked decoder capture needs the prefilled owner")
    import torch_npu
    modules = [layer.self_attn for layer in slot.engine.model.model.decoder.layers]
    require(modules and len(set(map(id, modules))) == len(modules) == len(packed)
            == len(slot.cache.self_attention_cache.layers)
            and all("forward" not in vars(m) and m.layer_idx == i for i, m in enumerate(modules)),
            "shared or modified decoder self attention")
    masks, calls = [], [0]*len(modules)
    with ExitStack() as stack:
        for i, module in enumerate(modules):
            fn = _one(slot, i, packed[i], torch_npu.npu_incre_flash_attention, calls, masks)
            module.forward = MethodType(fn, module)
            stack.callback(delattr, module, "forward")
        yield
    require(all(n == 4 for n in calls) and slot.kv_ptrs == slot.addresses(),
            "expected three warmups and one self attention capture per layer")
    slot.stats["self_dispatches"] = sum(calls)
