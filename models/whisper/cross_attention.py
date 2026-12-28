"""One-token, cache-only Whisper cross attention during a local NPU graph capture."""
from contextlib import contextmanager, ExitStack
from types import MethodType

from .shape import require

KERNEL = "torch_npu.npu_incre_flash_attention"


def _step_forward(slot, op, layer, calls):
    def forward(module, hidden_states, key_value_states=None, past_key_values=None, attention_mask=None,
                layer_head_mask=None, output_attentions=False, cache_position=None, **kwargs):
        torch = slot.t
        cache = slot.cache
        batch, heads, dim = slot.b, module.num_heads, module.head_dim
        require(not kwargs and key_value_states is slot.cross_marker and cache is past_key_values
                and module.layer_idx == layer and cache.is_updated.get(layer) is True
                and not module.training and module.is_decoder and not module.is_causal
                and not torch.is_grad_enabled() and not output_attentions
                and layer_head_mask is None and attention_mask is None and cache_position is None,
                "cross step requires the prefilled, unmasked decoder cache")
        require(dim == 64 and module.scaling == 0.125 and hidden_states.shape == (batch, 1, heads*dim)
                and hidden_states.device == slot.device and hidden_states.dtype == torch.float16,
                "unexpected cross attention step shape, scale or precision")
        kv = cache.cross_attention_cache.layers[layer]
        # Match the pinned Whisper implementation: round the scaled query in FP16.
        q = (module.q_proj(hidden_states) * module.scaling).view(batch, heads, 1, dim)
        k, v = kv.keys, kv.values
        require(k.shape == v.shape == (batch, heads, 1500, dim)
                and all(x.dtype == torch.float16 and x.device == slot.device and x.is_contiguous()
                        for x in (q, k, v)), "cross attention requires contiguous FP16 BNSD")
        y = op(q, k, v, atten_mask=None, num_heads=heads, scale_value=1.,
               input_layout="BNSD", inner_precise=0)
        require(y.shape == q.shape and y.dtype == q.dtype and y.device == q.device,
                "unexpected incremental attention result")
        calls[layer] += 1
        return module.out_proj(y.reshape(batch, 1, heads*dim)), None
    return forward


@contextmanager
def capture(slot):
    """Scope overrides to this owner's warmups and capture. Restore even on operator failure."""
    require(slot.device.type == "npu" and slot.t.is_inference_mode_enabled()
            and slot.engine.model.training is False and slot.addresses() == slot.kv_ptrs,
            "expected an inference-only fixed NPU decoder")
    import torch_npu
    op = torch_npu.npu_incre_flash_attention
    modules = [layer.encoder_attn for layer in slot.engine.model.model.decoder.layers]
    require(modules and len(set(map(id, modules))) == len(modules) == len(slot.cache.cross_attention_cache.layers)
            and all("forward" not in vars(m) and m.layer_idx == i for i, m in enumerate(modules)),
            "shared or modified cross attention module")
    calls = [0]*len(modules)
    with ExitStack() as stack:
        for layer, module in enumerate(modules):
            module.forward = MethodType(_step_forward(slot, op, layer, calls), module)
            stack.callback(delattr, module, "forward")
        yield
    require(all(n == 4 for n in calls) and slot.addresses() == slot.kv_ptrs,
            "expected three warmups and one capture per decoder layer")
    slot.stats["cross_dispatches"] = sum(calls)
