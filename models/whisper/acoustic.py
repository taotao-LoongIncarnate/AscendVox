"""Host-side position selection for short Whisper encoder inputs.

Preserve the acoustic prefix and both convolution boundaries. A representative
of mass m stands for m keys: use its original position and add log(m) to that
key's attention logit. These plans do not select or enable an inference path.
"""
from .shape import require

WINDOW, PREFIX, SUFFIX = 1500, 206, 6
INTERIOR = WINDOW - PREFIX - SUFFIX
HEAD_DIM = 64


def _width(n):
    require(type(n) is int and 1 <= n <= INTERIOR, "invalid representative count")
    return n


def check_plan(torch, positions, mass, representatives=76):
    """Validate the host plan before converting it to a device-specific layout."""
    t, n = torch, _width(representatives)
    size = PREFIX + n + SUFFIX
    for x, dtype in ((positions, t.long), (mass, t.float32)):
        require(isinstance(x, t.Tensor) and x.device.type == "cpu" and x.dtype == dtype
                and tuple(x.shape) == (size,), "wrong acoustic plan layout")
    full = t.arange(WINDOW, device="cpu")
    require(t.equal(positions[:PREFIX], full[:PREFIX]) and t.equal(positions[-SUFFIX:], full[-SUFFIX:])
            and (positions.diff() > 0).all() and (mass[:PREFIX] == 1).all() and (mass[-SUFFIX:] == 1).all()
            and t.isfinite(mass).all() and (mass > 0).all() and abs(mass.double().sum()-WINDOW) < .001,
            "invalid acoustic positions or mass")
    if n in (44, 76):
        require(.05 < mass.min() and mass.max() < 256, "invalid compressed attention plan")
    if n == INTERIOR:
        require((mass == 1).all(), "uncompressed attention requires unit mass")
    return True


def _plan(t, offsets, weights):
    indices = t.arange(WINDOW, device="cpu")
    ones = t.ones(WINDOW, device="cpu", dtype=t.float32)
    positions = t.cat((indices[:PREFIX], offsets + PREFIX, indices[-SUFFIX:]))
    mass = t.cat((ones[:PREFIX], weights.float(), ones[-SUFFIX:]))
    check_plan(t, positions, mass, len(offsets))
    return positions, mass


def uniform_positions(torch, representatives=76):
    """Use the left center of each integer stratum and its exact population."""
    n = _width(representatives)
    edges = torch.arange(n + 1, device="cpu") * INTERIOR // n
    return _plan(torch, (edges[:-1] + edges[1:] - 1) // 2, edges.diff())


class _Sketch:
    """Shared position statistics for full-layer packets and legacy microbatch hooks."""

    def __init__(self, t, heads):
        self.t, self.heads = t, heads
        self.gram = t.zeros(INTERIOR, INTERIOR, dtype=t.float32, device="cpu")
        self.ids = [*range(0, PREFIX-1, 16), *range(224, WINDOW-10, 160), WINDOW-1]
        self.count = 0

    def _heads(self, x):
        require(tuple(x.shape[1:]) == (WINDOW, self.heads * HEAD_DIM), "unexpected self-attention shape")
        return x.detach().cpu().float().reshape(-1, WINDOW, self.heads, HEAD_DIM).transpose(1, 2)

    def _accumulate(self, layer, q, k, v, out):
        t = self.t
        # Normalize against every key, including both boundaries, before slicing.
        weights = t.softmax((q[:, :, self.ids] @ k.transpose(-1, -2)) / 8, -1)[..., PREFIX:-SUFFIX]
        gen = t.Generator(device="cpu").manual_seed(1217 + layer)
        directions = t.randn(self.heads, HEAD_DIM, 3, generator=gen, device="cpu", dtype=t.float32) / 8
        values = v[:, :, PREFIX:-SUFFIX] @ directions
        context = out[:, :, self.ids]
        target = context @ directions
        norm = (context.square().mean(-1).sqrt() + .01).unsqueeze(-1)
        for j in range(3):
            r = weights * (values[..., j].unsqueeze(2) - target[..., j].unsqueeze(-1)) / norm
            a = r.flatten(0, 2).clamp_(-.02, .02)
            self.gram.addmm_(a.T, a)
        a = weights.flatten(0, 2).clamp_max(.02)
        self.gram.addmm_(a.T, a, alpha=.3)
        self.count += q.shape[0]

    def _solve(self, representatives):
        t = self.t
        g = self.gram.double()
        scale = g.diag().mean()
        require(t.isfinite(g).all() and scale > 0, "degenerate acoustic calibration")
        if representatives == INTERIOR:
            return uniform_positions(t, INTERIOR)
        g.div_(scale).add_(.5)
        g.diagonal().add_(.005)
        rhs, residual, pivots = g.sum(1), g.clone(), []
        # Greedy pivoting, with a strictly positive constrained mass per key.
        for _ in range(representatives):
            score = residual.sum(1) / residual.diag().clamp_min(1e-9).sqrt()
            score[pivots] = -t.inf
            for k in score.argsort(descending=True, stable=True).tolist():
                if k in pivots:
                    continue
                trial = pivots + [k]
                mass = t.linalg.solve(g[trial][:, trial], rhs[trial])
                if mass.min() > .12:
                    break
            else:
                raise ValueError("no positive acoustic quadrature; use the general profile")
            h = residual[:, k] / residual[k, k].sqrt()
            residual.addr_(h, h, alpha=-1)
            pivots.append(k)
        mass *= INTERIOR / mass.sum()
        offsets, order = t.tensor(pivots, device="cpu").sort()
        return _plan(t, offsets, mass[order])


class PositionFit(_Sketch):
    """Fit one model on the same complete, uncompressed samples at each layer."""

    def __init__(self, torch, heads, layers, samples=4, representatives=76):
        require(all(type(n) is int and n > 0 for n in (heads, layers, samples)),
                "invalid acoustic calibration dimensions")
        self.layers, self.samples = layers, samples
        self.representatives = _width(representatives)
        self._seen = set()
        self._device = None
        super().__init__(torch, heads)

    def record(self, layer, q, k, v, out):
        """One FP16 BSH packet. Use unscaled Q/K/V and context before out_proj."""
        require(type(layer) is int and 0 <= layer < self.layers and layer not in self._seen,
                "missing, invalid or repeated acoustic layer")
        t = self.t
        device = self._device
        with t.inference_mode(), t.autocast("cpu", enabled=False):
            packet = []
            for x in (q, k, v, out):
                require(isinstance(x, t.Tensor) and x.dtype == t.float16 and x.layout == t.strided
                        and x.device.type in ("cpu", "npu") and x.ndim == 3 and x.shape[0] == self.samples,
                        "expected FP16 CPU or NPU acoustic batch")
                device = device or x.device
                require(device == x.device, "mixed acoustic devices")
                z = self._heads(x)
                require(t.isfinite(z).all(), "nonfinite acoustic input")
                packet.append(z)
            self._accumulate(layer, *packet)
        self._device = device
        self._seen.add(layer)

    def solve(self):
        """Return increasing CPU int64 positions and positive CPU float32 masses."""
        require(len(self._seen) == self.layers, "incomplete acoustic calibration")
        return self._solve(self.representatives)
