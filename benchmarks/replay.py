"""Deterministic two-listener load schedule, with no I/O or device dependency."""
import heapq
import random

RATE = 16000


def cuts(n):
    yield from range(RATE, n-3200, RATE)
    yield n


def schedule(lengths, lanes=144, seconds=1800, seed=1217):
    """Alternating ports, phase-spaced starts, continuous speech and a 200 ms final guard."""
    rng, deck, queue = random.Random(seed), [], []
    def draw():
        if not deck:
            deck.extend(range(len(lengths)))
            rng.shuffle(deck)
            deck.reverse()
        return deck.pop()
    for j in range(lanes):
        k = draw()
        start = -((2*j+1)*lengths[k]//(2*lanes))
        heapq.heappush(queue, (start, j%2, j//2, 0, k))
    end = seconds*RATE
    events = []
    while queue:
        start, side, lane, turn, k = heapq.heappop(queue)
        for j, count in enumerate(cuts(lengths[k])):
            due = start+count
            if 0 <= due < end:
                events.append((due/RATE, side, lane, turn, k, count, j==0, count==lengths[k]))
        start += lengths[k]
        if start < end:
            heapq.heappush(queue, (start, side, lane, turn+1, draw()))
    return sorted(events)
