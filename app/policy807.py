"""B10 dynamic suffix folding. Preserve the original long encoder when loop checks are off."""
from contextlib import contextmanager
import e809


@contextmanager
def guarded(model, refine=False):
    if type(refine) is not bool:
        raise ValueError("refine must be bool")
    choose = e809.plan
    if refine:
        import e809s
        choose = e809s.plan
    def plan(base, samples):
        # In P34, resident37.select() only enables loop protection on these two graphs.
        # Use the original complete 1500-position encoder for the remaining long inputs.
        if base not in (672, 1056):
            return None
        return choose(base, samples)
    with e809._patch((e809, "plan", plan)), e809.use(model) as run:
        yield run
