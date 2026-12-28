"""Deadline-aware microbatching. A worker is the sole consumer for its queue."""


def reserve_advanced(queue, capacity, advance):
    """Claim a bounded batch from a FIFO under its admission lock.

    All expired entries must have been removed. A positive advance is an
    ordering offset in the owner's clock, never an extension of a deadline.
    Retain FIFO inside each batch and in the remaining queue. A displaced
    head is protected at the very next claim, even during a sustained burst.
    """
    if capacity < 1 or advance <= 0:
        raise ValueError("invalid queue priority")
    if len(queue) <= capacity:
        return [queue.popleft() for _ in range(len(queue))], 0
    # Only the oldest eligible requests can displace members of the FIFO
    # prefix. A bounded queue means no additional heap or timer is needed.
    order = sorted(enumerate(queue), key=lambda pair: (
        not pair[1].deferred, pair[1].start - (advance if pair[1].priority else 0)))
    chosen = {i for i, _ in order[:capacity]}
    displaced = 0
    batch = []
    for i in range(len(queue)):
        item = queue.popleft()
        if i in chosen:
            batch.append(item)
        else:
            if i < capacity:
                item.deferred = True
                displaced += 1
            queue.append(item)
    return batch, displaced


def take_ready(queue, condition, stop, capacity, wait_seconds, clock, expire, *, draining=None, finish_wait=None):
    """Hold the admission lock while claiming work. Waits release it for producers."""
    if capacity < 1 or wait_seconds < 0:
        raise ValueError("invalid admission policy")
    with condition:
        if not queue and not stop.is_set() and not (draining and draining()):
            condition.wait(.2)
        if stop.is_set() or not queue:
            return []
        if wait_seconds:
            wait_for_fill(queue, condition, stop, capacity, wait_seconds, clock,
                          draining=draining, finish_wait=finish_wait)
        ready = []
        while queue and len(ready) < capacity and not stop.is_set():
            job = queue.popleft()
            if clock() >= job.deadline:
                expire(job)
            else:
                ready.append(job)
        return ready


def wait_for_fill(queue, condition, stop, capacity, budget, clock, *, ticks_per_second=1,
                  draining=None, finish_wait=None):
    """Under the admission lock. Keep deadlines in the owner's native clock.

    Account from the oldest queued request, never from the most recent
    arrival. Only convert to seconds at the Condition.wait boundary.
    A producer policy can release a partial batch early, e.g. when a row
    requiring exclusive execution arrives. It may never extend the budget.
    """
    if capacity < 1 or budget < 0 or ticks_per_second <= 0:
        raise ValueError("invalid coalescing policy")
    waits = 0
    while budget and queue and len(queue) < capacity and not stop.is_set():
        cutoff = queue[0].start + budget
        remaining = cutoff - clock()
        if remaining <= 0 or (draining and draining()):
            break
        if any(job.deadline <= cutoff for job in queue):
            break
        if finish_wait is not None and finish_wait(queue, cutoff):
            break
        condition.wait(min(remaining / ticks_per_second, .1))
        waits += 1
    return waits
