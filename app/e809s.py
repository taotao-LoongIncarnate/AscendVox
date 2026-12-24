"""E809S, a scoped 32-row refinement. Use alongside the frozen e809.py."""
from contextlib import contextmanager
import e809

_original = e809.plan

def plan(base, samples):
    old = _original(base, samples)
    if old is None:
        return None
    # One more set of eight 5:1 groups removes 32 positions. Preserve
    # 8 extra native positions after the same 6-row acoustic guard.
    earliest = (max(samples) + 319) // 320 + 6 + 8
    if old.start - 40 < earliest:
        return old
    return e809.Plan(base, old.groups + 8)

@contextmanager
def use(model, enabled=True):
    """Enabled = S, disabled = untouched Rank19. Plain E still uses e809.use."""
    if enabled:
        e809.require(e809.plan is _original, "nested E809S")
        with e809._patch((e809, 'plan', plan)), e809.use(model, enabled=True) as run:
            yield run
    else:
        with e809.use(model, enabled=False) as run:
            yield run
