"""Stable order planning and physical batch limits."""


def order(tasks, policy, *, length, rank, limits):
    if policy in ("serial", "fifo"):
        return tasks
    if policy == "duration":
        return sorted(tasks, key=lambda item: -length(item))
    if policy != "ranked":
        raise ValueError("unsupported order policy")
    def priority(item):
        n = length(item)
        return -sum(n > b for b in limits), -rank(item), -n
    return sorted(tasks, key=priority)


def chunked(items, size):
    if type(size) is not int or size < 1:
        raise ValueError("invalid batch width")
    from itertools import islice
    it = iter(items)
    while block := list(islice(it, size)):
        yield block
