"""Opt-in startup hook for a dedicated, single-owner Python process."""
from contextlib import contextmanager
import gc
import threading
from time import perf_counter_ns


@contextmanager
def freeze_startup():
    """Exclude the initial heap from cyclic scans until the worker drains.

    Enter after loading weights and optional warmup, before accepting requests.
    Never use this in an embedded SDK or in a process hosting another owner.
    Cyclic collection stays enabled for newly created objects.
    """
    if (threading.current_thread() is not threading.main_thread()
            or not gc.isenabled() or gc.get_freeze_count()):
        raise RuntimeError("startup freeze needs a dedicated main thread with a fresh enabled GC")
    start = perf_counter_ns()
    collected = gc.collect(2)
    gc.freeze()
    try:
        yield dict(objects=gc.get_freeze_count(), collected=collected,
                   elapsed_ns=perf_counter_ns() - start)
    finally:
        gc.unfreeze()
