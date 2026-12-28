"""Stable graph identities and owner-local graph state."""
from dataclasses import asdict
from hashlib import sha256
import json


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def graph_id(request, profile, kernels, *, specialization="", requirements=()):
    # Keep existing v1 identities byte-for-byte. Opt-in variants must also
    # distinguish ABIs implemented by the very same library entry point.
    if specialization or any(n.abi or n.precision for n in requirements):
        return fingerprint(["graph-v2", asdict(request), profile, kernels,
                            specialization, [asdict(n) for n in requirements]])
    return fingerprint(["graph-v1", asdict(request), profile, kernels])


def runtime_key(family, plan, runtime):
    # Include the complete build, compiled libraries and device/runtime metadata.
    return fingerprint([family, plan, runtime])


class Slots:
    """A slot belongs to one model and one physical KV allocation."""
    def __init__(self):
        self._bindings = {}

    def claim(self, scope, cache):
        key = (scope, id(cache))
        if not scope or id(cache) in self._bindings:
            raise ValueError("cache already bound or missing owner")
        self._bindings[id(cache)] = (scope, cache)
        return key

    def verify(self, scope, cache, key):
        owner, allocation = self._bindings.get(id(cache), (None, None))
        if owner != scope or allocation is not cache or key != (scope, id(cache)):
            raise ValueError("invalid graph binding")


def eviction_key(keys, full, preferred, last):
    """Prefer evicting old non-preferred tail graphs over full or prewarmed graphs."""
    return min(keys, key=lambda key: (key == full, key in preferred, last.get(key, 0)))


def warm_plan(cfg):
    # Keep the existing singleton (when possible) and full-width warmups.
    # Extra roots must fit in the explicitly allocated decoder slot budget.
    widths=getattr(cfg,'warm_shapes',()) or ()
    full=cfg.batch_size
    if any(n<1 or n>full for n in widths):raise ValueError('warm shapes must be in 1..batch-size')
    warm={full,*widths}
    if cfg.max_shapes>=2:warm.add(1)
    if len(warm)>cfg.max_shapes:
        raise ValueError(f'prewarming {sorted(warm)} requires --max-shapes {len(warm)} or greater')
    return sorted(warm)
