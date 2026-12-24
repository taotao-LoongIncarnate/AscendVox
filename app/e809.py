"""E809. Scoped Rank19/P34 B10 encoder experiment, deliberately not exact.

Use only after boot39.start and before a complete batch752.infer call.
No torch or driver imports here. Off leaves the resident entirely untouched.
"""
import math
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass

# Original prefix, original count of mass-13 keys, retained final rows.
from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
LAYOUT = {672: (580, 69, 23), 1056: (980, 37, 39), 1500: (1460, 0, 40)}
FIRST, END, STEP = ABI.compression.start, ABI.compression.stop, 5
D = END - FIRST

def require(ok, message):
    if not ok:
        raise RuntimeError("E809 " + message)

@dataclass(frozen=True)
class Plan:
    base: int
    groups: int

    @property
    def width(self):
        return self.base - (STEP - 1) * self.groups

    @property
    def stop(self):
        return LAYOUT[self.base][0]

    @property
    def start(self):
        return self.stop - STEP * self.groups

    def compact(self, t, x):
        # As in SOK, preserve individual residuals and round the means once.
        raw = x[:, self.start:self.stop].reshape(x.size(0), self.groups, STEP, x.size(2))
        rep = raw.float().mean(2).to(x.dtype)
        z = t.cat((x[:, :self.start], rep, x[:, self.stop:]), dim=1)
        return z, (raw, rep)

    def restore(self, t, x, detail):
        raw, rep = detail
        cut = self.start + self.groups
        delta = x[:, self.start:cut].float() - rep.float()
        z = (raw.float() + delta.unsqueeze(2)).reshape(x.size(0), -1, x.size(2)).to(x.dtype)
        return t.cat((x[:, :self.start], z, x[:, cut:]), dim=1)

    def bias(self, x):
        # P34 Mass uses (QK + PSE) * 0.125. Existing mass-13 keys move left.
        z = x.new_zeros((x.size(0), 20, 1, self.width))
        cut = self.start + self.groups
        z[..., self.start:cut] = math.log(STEP) * 8
        n = LAYOUT[self.base][1]
        if n:
            z[..., cut:cut+n] = math.log(13) * 8
        return z

def plan(base, samples):
    if base not in LAYOUT or len(samples) != 10 or min(samples) <= 0:
        return None
    guard = (max(samples) + 319) // 320 + 6
    groups = 16 * ((LAYOUT[base][0] - guard) // (STEP * 16))
    if groups <= 0:
        return None
    # Keep BSH PSE S2 a multiple of 32 even when starting at 1500.
    if base == 1500:
        groups -= 1
    return Plan(base, groups)

class _Tile:
    """The original Encoder.body owns the layer loop and all outer operations."""
    def __init__(self, opt, p):
        self.opt, self.p = opt, p
        self.residual = opt._residual_norm
        self.outer = opt.attention
        self.q = opt.quant10
        self.feed_base = self.q.feed
        self.enter = opt.enc.layers[FIRST].self_attn_layer_norm
        self.leave = opt.enc.layers[END].self_attn_layer_norm
        self.detail = self.pse = None
        self.mm = self.fc = 0

    def norm(self, r, value, ln):
        x, h = self.residual(r, value, ln)
        if ln is self.enter:
            require(self.detail is None and x.shape[1] == self.p.base, "entry width")
            x, self.detail = self.p.compact(self.opt.t, x)
            self.pse = self.p.bias(x)
        elif ln is self.leave:
            require(self.detail is not None and x.shape[1] == self.p.width, "exit width")
            x = self.p.restore(self.opt.t, x, self.detail)
            self.detail = self.pse = None
        else:
            return x, h
        # The old normalized value belongs to the previous shape.
        return x, ln(x)

    def attn(self, x, sa, packed, i=None):
        if i is None or not FIRST <= i < END:
            return self.outer(x, sa, packed, i)
        # New widths are experimental, never added to the parent GMM18 audit.
        b, s, d = x.shape
        require(s == self.p.width and self.pse is not None, "attention width")
        g = self.opt.group18
        weights, biases = g.banks[i]
        h = x.view(-1, d)
        parts = g.tn.npu_grouped_matmul([h, h, h], weights, bias=biases,
                                        split_item=0, group_type=-1)
        q, k, v = (v.view(b, s, d) for v in parts)
        z = g.tn.npu_fusion_attention(q, k, v, 20, "BSH", pse=self.pse, atten_mask=None,
                scale=0.125, keep_prob=1., gen_mask_parallel=False, sync=True)[0]
        self.mm += 1
        return sa.out_proj(z)

    def feed(self, i, layer, x):
        if not FIRST <= i < END:
            return self.feed_base(i, layer, x)
        require(x.shape[1] == self.p.width, "FC1 width")
        # selected() only recognizes the original widths. Reuse the actual frozen
        # parent project() and bank[1500,i,'fc1'], not a recalibration or emulation.
        z = self.q.project(i, "fc1", x)
        self.fc += 1
        return layer.fc2(layer.activation_fn(z))

_MISSING = object()

@contextmanager
def _patch(*entries):
    saved = []
    try:
        for obj, name, fn in entries:
            saved.append((obj, name, vars(obj).get(name, _MISSING)))
            setattr(obj, name, fn)
        yield
    finally:
        for obj, name, old in reversed(saved):
            if old is _MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, old)

class Run:
    def __init__(self, model, enabled):
        self.enabled = enabled
        self.eng, self.ops = model.eng, model.ops
        self.owner = threading.get_ident()
        self.raw = self.ops.encode
        self.hist = Counter()
        self.untouched = Counter()

    def validate(self):
        o = self.eng._encoder_opt
        q = o.quant10
        require(o.variant == 'pair' and o.cfg['stage'] == 'flat' and not o.cfg['graph']
                and o.cfg['layout'] == 'BSH' and o.cfg['attn'] == 'fusion'
                and o.R8 == 'fa_batch_900' and len(o.enc.layers) == TILE.enc_depth, "requires P34 flat pair")
        require(tuple(q.ops) == ('fc1',) and not q.calibrating
                and tuple(q.layers) == tuple(range(1, 31))
                and all((1500, i, 'fc1') in q.bank for i in q.layers), "requires frozen INT8 FC1")
        g = o.group18
        require(g.enabled and g.phase == 'measure' and all(all(g.valid[s]) for s in LAYOUT),
                "parent GMM18 validation")
        require(not isinstance(getattr(self.raw, '__self__', None), Run), "nested switch")

    def encode(self, eng, items, stream, bid, dst):
        require(self.eng is eng and self.owner == threading.get_ident(), "owner mismatch")
        base = eng.frames14
        lengths = [len(row.pcm) // 2 for row in items]
        p = plan(base, lengths)
        if p is None:
            self.untouched[base] += 1
            return self.raw(eng, items, stream, bid, dst)
        o = eng._encoder_opt
        require(o.keep_to == (0 if base == 1500 else p.stop) and o.compress_from == 0
                and o.use_mass == (base != 1500), "resident select mismatch")
        tile = _Tile(o, p)
        with _patch((o, '_residual_norm', tile.norm), (o, 'attention', tile.attn),
                    (o.quant10, 'feed', tile.feed)):
            result = self.raw(eng, items, stream, bid, dst)
        require(tile.mm == tile.fc == D and tile.detail is None, "incomplete middle")
        self.hist[(base, p.width)] += 1
        return result

    def summary(self):
        return dict(enabled=self.enabled, changed_b10=sum(self.hist.values()),
                    original_b10={str(s): n for s,n in sorted(self.untouched.items())},
                    middle_b10={f'{s}->{z}': n for (s,z),n in sorted(self.hist.items())},
                    experimental_gmm_calls=D * sum(self.hist.values()),
                    removed_token_layers=10 * D * sum((s-z)*n for (s,z),n in self.hist.items()))

@contextmanager
def use(model, enabled=True):
    """Single Python owner with one lookahead stream. Wrap one whole infer()."""
    if type(enabled) is not bool:
        raise TypeError("E809 requires a bool")
    run = Run(model, enabled)
    if not enabled:
        yield run
        return
    run.validate()
    with _patch((model.ops, 'encode', run.encode)):
        yield run
