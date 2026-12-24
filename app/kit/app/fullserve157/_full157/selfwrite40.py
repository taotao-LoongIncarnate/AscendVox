"""Opt-in F34/F36 self-KV writer. Install on a fresh, exclusive B1 slot.

Default: only while recording each position graph. Direct reference and direct
tail keep the parent update. No change to the choice, mask or slot lifecycle.
"""
from contextlib import contextmanager
from types import SimpleNamespace


def _need(ok, reason):
    if not ok:
        raise ValueError("selfwrite40: " + reason)


def _length(t):
    _need(type(t) is int and 5 <= t <= 259, "effective length outside [5,259]")


def _layout(slot):
    """Host metadata checks only. Never run inside graph capture."""
    layers = slot.cache.self_attention_cache.layers
    _need(len(layers) == len(slot.decoder.layers) > 0, "layer count")
    _need(slot.kv_ptrs is not None and slot.addresses() == slot.kv_ptrs, "KV address drift")
    _need(len(set(slot.kv_ptrs)) == len(slot.kv_ptrs), "aliased cache addresses")
    spec = None
    buffers = set()
    for layer in layers:
        for a in (layer.keys, layer.values):
            _need(a.ndim == 4 and a.shape[0] == 1 and a.shape[2] == 260 and a.is_contiguous()
                  and a.device == slot.pos.device and a.dtype == slot.t.float16 and a.storage_offset() == 0,
                  "expected fixed contiguous FP16 BNSD")
            h, d = a.shape[1], a.shape[3]
            _need(h > 0 and d > 0 and a.stride() == (h*260*d,260*d,d,1), "unsupported stride")
            _need(spec is None or spec == (h,d), "layer shape drift")
            spec = h,d
            buffers.add(a.untyped_storage().data_ptr())
    _need(len(buffers) == 2*len(layers), "aliased K/V storage")
    return spec


def _position(slot, length):
    _length(length)
    _need(slot.live == length and int(slot.pos.item()) == length-1, "host/device position mismatch")


def _rows(slot, mode, length, heads):
    if mode == "column":
        return None
    _need(mode == "flat", "unknown mode")
    # This vector is prepared before capture, never from a future token.
    return slot.t.arange(heads, dtype=slot.t.long, device=slot.pos.device)*260+(length-1)


def _bind(slot, layer, length, rows):
    """Bind BNSD views to this layer and this length, not to a loop variable."""
    _length(length)
    k, v = layer.keys, layer.values
    pair = (k, v)
    _, h, cap, d = k.shape
    prefix = tuple(a.narrow(2, 0, length) for a in pair)
    dest = (tuple(a.narrow(2, length-1, 1) for a in pair) if rows is None else
            tuple(a.view(h*cap, d) for a in pair))

    def update(key, value, cache_kwargs=None):
        _need(slot.live == length and layer.keys is k and layer.values is v, "stale binding")
        _need(cache_kwargs is not None and cache_kwargs.get("cache_position") is slot.pos,
              "unexpected position tensor")
        for x in (key, value):
            _need(x.shape == (1,h,1,d) and x.dtype == k.dtype and x.device == k.device,
                  "incompatible source")
        if rows is None:
            dest[0].copy_(key)
            dest[1].copy_(value)
        else:
            dest[0].index_copy_(0, rows, key.reshape(h,d))
            dest[1].index_copy_(0, rows, value.reshape(h,d))
        return prefix
    return update


@contextmanager
def bound_writes(slot, length, mode="column"):
    """Bind exactly one existing position for direct probes or graph preparation.

    Callers of this low-level helper check the device position before timing.
    It performs no device scalar read. The bound Python code is not replayed.
    """
    _length(length)
    _need(slot.live == length and not getattr(slot, "_writing40", False), "wrong or nested binding")
    h, _ = _layout(slot)
    rows = _rows(slot, mode, length, h)
    layers = slot.cache.self_attention_cache.layers
    saved = [(layer, layer.update) for layer in layers]
    slot._writing40 = True
    try:
        for layer, _ in saved:
            layer.update = _bind(slot, layer, length, rows)
        yield rows
    finally:
        for layer, update in saved:
            layer.update = update
        del slot._writing40


def verify(slot, *, length=None):
    """Outside a step only. The optional length check reads a device scalar."""
    cfg = getattr(slot, "_selfwrite40", None)
    _need(cfg is not None and not getattr(slot, "_writing40", False), "missing install or in capture")
    _need(slot._record is cfg.record if cfg.graph else True, "capture wrapper replaced")
    layers = slot.cache.self_attention_cache.layers
    _need(len(layers) == len(cfg.updates) and all(layer.update is previous
          for layer, previous in zip(layers, cfg.updates)), "update replaced")
    _need(slot.pos is cfg.pos and slot.pos.data_ptr() == cfg.ptr, "position tensor replaced")
    if slot.kv_ptrs is not None:
        _layout(slot)
    if length is not None:
        _need(slot.kv_ptrs is not None, "not prefilled")
        _position(slot, length)
    return True


def _live_update(slot, layer, original, mode):
    def update(key, value, cache_kwargs=None):
        if key.shape[2] != 1:
            return original(key, value, cache_kwargs)
        length = slot.live
        _length(length)
        rows = _rows(slot, mode, length, layer.keys.shape[1])
        return _bind(slot, layer, length, rows)(key, value, cache_kwargs)
    return update


def install(slot, mode="column", *, graph=True, live=False):
    """Return the same InspectSlot/Bank. Choose graph-only or a separate budget-zero live slot."""
    _need(mode in ("column", "flat") and type(graph) is bool and type(live) is bool and graph != live,
          "choose exactly one path")
    _need(not hasattr(slot, "_selfwrite40") and slot.b == 1 and slot.p == 4 and slot.length == 260
          and slot.a.kv_write == "index_copy" and slot.a.decoder_mode == "fixed"
          and slot.a.max_tokens == 256 and slot.a.check_every == 1, "wrong protocol or already installed")
    _need(not slot.stats["prefill_calls"] and not slot.stats["captures"] and not slot.bank
          and slot.kv_ptrs is None and not slot.sealed and slot.live == 4 and
          (slot.budget > 0 if graph else slot.budget == 0), "requires a fresh compatible slot")
    layers = slot.cache.self_attention_cache.layers
    cfg = SimpleNamespace(graph=graph, mode=mode, pos=slot.pos, ptr=slot.pos.data_ptr())
    if graph:
        parent_record = slot._record

        def record(body):
            length = slot.live
            verify(slot, length=length)  # outside the captured region, once at setup
            with bound_writes(slot, length, mode) as rows:
                replay = parent_record(body)
            # Retain externally allocated flat row indices for the entire graph lifetime.
            # Do not read slot.pos, bind new views or execute Python per layer on replay.
            def run(_rows_keepalive=rows):
                _need(slot.live == length, "wrong position graph")
                return replay()
            return run
        cfg.record = record
        slot._record = record
    else:
        for layer in layers:
            layer.update = _live_update(slot, layer, layer.update, mode)
    cfg.updates = tuple(layer.update for layer in layers)
    slot._selfwrite40 = cfg
    verify(slot)
    return slot
