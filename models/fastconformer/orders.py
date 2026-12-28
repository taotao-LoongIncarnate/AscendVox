"""Cheap scheduling hints. The frontend validates the complete buffer on use."""
from pathlib import Path
import wave


def samples(item):
    if isinstance(item, (Path, str)):
        with wave.open(str(item), "rb") as audio:
            return audio.getnframes()
    return len(item)


def _compact(lengths, slots, quantum, *, quadratic=False):
    """Minimize padded frames for a fixed number of reusable graph shapes.

    A shape covers a consecutive interval of sorted sizes. Splitting an
    interval after its last bin costs (number of batches in the interval)
    times the largest size. Limit any additional padding to the shorter of
    one current bucket length and 128 encoder frames. If a diverse workload
    cannot fit, retain its original rounding and let the LRU handle overflow.
    """
    from collections import Counter

    freq = Counter(lengths)
    sizes = sorted(freq)
    n = len(sizes)
    if slots < 1 or n <= slots or quantum > 128 or n > slots * (1 + 128 // quantum):
        return lengths
    # Index 0 is the empty prefix. Distinct sizes are already multiples
    # of quantum, so each suffix scan visits at most 1 + 128//quantum bins.
    prefix = [0]
    for value in sizes:
        prefix.append(prefix[-1] + freq[value])
    dp = {0: (0, 0)}
    trace = []
    for k in range(1, slots+1):
        step, links = {}, {}
        for end in range(k, min(n, k*(1+128//quantum))+1):
            target = sizes[end-1]
            for start in range(end-1, k-2, -1):
                initial = sizes[start]
                if target - initial > min(initial, 128):
                    break
                if start not in dp:
                    continue
                frames = (prefix[end] - prefix[start]) * target
                cost = (dp[start][0] + frames, dp[start][1] + frames * target if quadratic else 0)
                if end not in step or cost < step[end]:
                    step[end], links[end] = cost, start
        trace.append(links)
        dp = step
    if n not in dp:
        return lengths
    mapping = {}
    end = n
    for links in reversed(trace):
        start = links[end]
        mapping.update(dict.fromkeys(sizes[start:end], sizes[end-1]))
        end = start
    return [mapping[x] for x in lengths]


def recording_extent(samples, hop, pad_to, factor, quantum):
    """Encoder-frame bucket required by one centered, padded recording."""
    n = samples // hop + 1
    if pad_to:
        n += -n % pad_to
    n += -n % (quantum * factor)
    return n // factor


def recording_shapes(limit, *, hop, pad_to, factor, quantum):
    """Yield (encoder frames, largest legal PCM length) per reachable graph.

    The frontend adds a centered frame, pads to pad_to, then rounds up to
    the graph multiple. Some multiples may be unreachable. Jump directly
    to the first sample beyond the last frontend pad that fits each graph.
    """
    samples = hop
    while samples <= limit:
        frames = recording_extent(samples, hop, pad_to, factor, quantum)
        last_pad = frames * factor
        last_pad -= last_pad % (pad_to or 1)
        samples = last_pad * hop
        yield frames, min(limit, samples - 1)


def plan_groups(samples_per_item, groups, *, hop, pad_to, factor, quantum, slots):
    """Allocate one shape to a short final batch, the rest to full batches.

    Bind a frame multiple to each physical batch, never a decoder state.
    The frontend rechecks the real PCM size at inference time.
    """
    if not groups:
        return []
    initial = [recording_extent(max(samples_per_item[i] for i in group), hop, pad_to, factor, quantum)
               for group in groups]
    if len(groups[-1]) != len(groups[0]):
        return _compact(initial[:-1], slots-1, quantum) + initial[-1:]
    return _compact(initial, slots, quantum)


def compact_order(samples_per_item, indices, width, *, hop, pad_to, factor, quantum, slots):
    """Place a partial batch anywhere in a stable, descending-duration order.

    A short batch needs its own graph shape. It can isolate long outliers,
    reducing the padded cost of every other row. Minimize physical encoder
    frames, then attention cells, then prefer later splits. Preserve the
    original tail and normal LRU behavior if no candidate fits the pool.
    """
    n = len(indices)
    if not n:
        return [], []
    full, tail = divmod(n, width)

    def size(i):
        return recording_extent(samples_per_item[indices[i]], hop, pad_to, factor, quantum)

    # At position p, the first p full batches start at j * width. The
    # remaining full batches start at j * width + tail. The partial batch
    # starts at p * width. Reuse the two arrays across all trial splits.
    head = [size(j * width) for j in range(full)]
    if not tail:
        groups = [indices[i:i + width] for i in range(0, n, width)]
        return groups, _compact(head, slots, quantum, quadratic=True)
    last = size(full * width)
    after = [size(j * width + tail) for j in range(full)]
    best = None
    split = full
    targets = None

    # Adjacent partial batches with equal rounded maxima are equivalent:
    # head[p] >= after[p] >= head[p+1]. Skip duplicate trials. Cap host
    # work on very long orders or fine-grained buckets. Always try the
    # existing tail first and favor boundaries with a large length drop.
    maxima = head + [last]
    candidates = [p for p in range(full) if maxima[p] != maxima[p + 1]]
    bins = len(set(head + after))
    span = min(bins, 1 + 128 // quantum)
    cost = full + min(bins, max(0, slots - 1)) * bins * span
    extra = min(64, 2_000_000 // max(1, cost))
    if len(candidates) > extra:
        from heapq import nlargest
        candidates = nlargest(extra, candidates, key=lambda p: (maxima[p] - maxima[p + 1], p))
    for p in [full, *sorted(candidates, reverse=True)]:
        if slots < 1:
            break
        values = head[:p] + after[p:]
        plan = _compact(values, slots - 1, quantum, quadratic=True)
        if len(set(plan)) > slots - 1:
            continue
        short = maxima[p]
        score = (width * sum(plan) + tail * short,
                 width * sum(x * x for x in plan) + tail * short * short)
        if best is None or score < best:
            best, split = score, p
            targets = plan[:p] + [short] + plan[p:]
    if targets is None:
        targets = head + [last]
    start = split * width
    groups = [indices[i:i + width] for i in range(0, start, width)]
    groups.append(indices[start:start + tail])
    groups.extend(indices[i:i + width] for i in range(start + tail, n, width))
    return groups, targets


def balanced_order(samples_per_item, indices, width, *, hop, pad_to, factor, quantum, slots):
    """Minimize padded frames at the minimum batch count, then attention cost.

    The input is stable longest-first. A partition into ceil(n / width)
    physical batches leaves less than one batch of unused positions in
    total. Use the cumulative number of unused positions as the state.
    Each step assigns some of the remaining positions to the current
    batch. A batch always contains at least one real recording.

    Require one available graph shape per batch as a conservative bound.
    Use compact scheduling on longer orders and cap host work for unusually
    wide orders. Neither policy inserts extra decoder rows.
    """
    n = len(indices)
    batches = (n + width - 1) // width
    slack = batches * width - n
    if (batches < 2 or not slack or batches > slots
            or batches * (slack+1) * (slack+2) > 1_000_000):
        return compact_order(samples_per_item, indices, width, hop=hop, pad_to=pad_to,
                             factor=factor, quantum=quantum, slots=slots)

    def extent(i):
        return recording_extent(samples_per_item[indices[i]], hop, pad_to, factor, quantum)

    costs = {0: (0, 0)}
    links = []
    for batch in range(batches):
        updated, prev = {}, {}
        for used, (frames, cells) in costs.items():
            size = extent(batch * width - used)
            choices = (slack,) if batch == batches - 1 else range(used, slack + 1)
            for end in choices:
                extra = (width + used - end) * size
                score = frames + extra, cells + extra * size
                if end not in updated or score < updated[end]:
                    updated[end], prev[end] = score, used
        links.append(prev)
        costs = updated
    groups, targets = [], []
    end = n
    for batch in reversed(range(batches)):
        slack = links[batch][slack]
        start = batch * width - slack
        groups.append(indices[start:end])
        targets.append(extent(start))
        end = start
    return groups[::-1], targets[::-1]
