"""Check graph planning against exhaustive contiguous partitions on small orders."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
import sys
import unittest

root = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    root = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i + 2]
sys.path.insert(0, str(root))
from models.fastconformer.orders import _compact, balanced_order, compact_order, plan_groups, recording_shapes


def exhaustive(values, budget):
    counts = Counter(values)
    keys = sorted(counts)
    if budget >= len(keys) or budget < 1:
        return sum(values)
    best = None
    for cuts in combinations(range(1, len(keys)), budget-1):
        start, cost = 0, 0
        for end in (*cuts, len(keys)):
            width = keys[end-1]
            if width - keys[start] > min(128, keys[start]):
                break
            cost += width * sum(counts[x] for x in keys[start:end])
            start = end
        else:
            best = min(best, cost) if best is not None else cost
    return best if best is not None else sum(values)


def enumerate_plans(lengths, width, slots):
    """Try every partial batch position and all consecutive full-shape partitions."""
    best = None
    partial = len(lengths) % width

    def visit(i, used, short, last, frames, cells):
        nonlocal best
        if used > slots:
            return
        if i == len(lengths):
            if best is None or (frames, cells) < best:
                best = frames, cells
            return
        x = lengths[i]
        if short:
            visit(i+partial, used+1, False, last, frames+partial*x, cells+partial*x*x)
        if i + width <= len(lengths):
            visit(i+width, used+1, short, x, frames+width*x, cells+width*x*x)
            if x <= last <= x+min(x, 128):
                visit(i+width, used, short, last, frames+width*last, cells+width*last*last)

    visit(0, 0, bool(partial), 0, 0, 0)
    return best


class GraphOrderTest(unittest.TestCase):
    def test_balanced_is_optimal_at_minimum_batch_count(self):
        rng = Random(3417)
        for _ in range(500):
            width, n = rng.randint(1, 7), rng.randint(1, 14)
            batches = (n + width - 1) // width
            q = rng.choice((1, 2, 4, 16, 32))
            sizes = [rng.randint(1, 12)*q for _ in range(n)]
            ids = sorted(range(n), key=lambda i: -sizes[i])
            samples = [x*8 - 1 for x in sizes]
            groups, targets = balanced_order(samples, ids, width, hop=1, factor=8, quantum=q,
                                              pad_to=0, slots=batches)
            self.assertEqual([i for g in groups for i in g], ids)
            self.assertEqual(len(groups), batches)
            self.assertTrue(all(0 < len(g) <= width for g in groups))
            self.assertEqual(targets, [sizes[g[0]] for g in groups])
            best = None
            for cuts in combinations(range(1, n), batches-1):
                spans = list(zip((0, *cuts), (*cuts, n), strict=True))
                if max(b-a for a, b in spans) <= width:
                    cost = tuple(sum((b-a)*sizes[ids[a]]**k for a, b in spans) for k in (1, 2))
                    best = cost if best is None else min(best, cost)
            self.assertEqual(tuple(sum(len(g)*s**k for g, s in zip(groups, targets, strict=True))
                                   for k in (1, 2)), best)

    def test_balanced_respects_graph_pool_and_host_limits(self):
        for n, width, slots in ((0, 4, 0), (10, 4, 2), (17, 8, 1), (2049, 512, 5)):
            lengths = [((n-i)//4+1)*8-1 for i in range(n)]
            args = (lengths, list(range(n)), width)
            opts = dict(hop=1, pad_to=0, factor=8, quantum=1, slots=slots)
            self.assertEqual(balanced_order(*args, **opts), compact_order(*args, **opts))

    def test_split_search(self):
        rng = Random(3414)
        for q in (1, 8, 32, 48, 128, 256):
            for _ in range(200):
                width = rng.randint(1, 9)
                sizes = [rng.randint(1, 12)*q*8 - 1 for _ in range(rng.randrange(9*width + 1))]
                ids = sorted(range(len(sizes)), key=lambda i: -sizes[i])
                lengths = [(sizes[i]+1)//8 for i in ids]
                slots = rng.randrange(7)
                groups, targets = compact_order(sizes, ids, width, hop=1, pad_to=0,
                                                factor=8, quantum=q, slots=slots)
                self.assertEqual([i for group in groups for i in group], ids)
                self.assertEqual(sorted(map(len, groups)),
                                 sorted(len(ids[i:i+width]) for i in range(0, len(ids), width)))
                shapes = [(len(g), t) for g, t in zip(groups, targets, strict=True)]
                for group, target in zip(groups, targets, strict=True):
                    size = (sizes[group[0]]+1)//8
                    self.assertTrue(size <= target <= size + min(size, 128))
                best = enumerate_plans(lengths, width, slots)
                if best is None:
                    self.assertEqual(targets, lengths[::width])
                    self.assertEqual(groups, [ids[i:i+width] for i in range(0, len(ids), width)])
                else:
                    self.assertLessEqual(len(set(shapes)), slots)
                    self.assertEqual((sum(w*t for w, t in shapes), sum(w*t*t for w, t in shapes)), best)

    def test_partial_batch_moves_and_stable_ties(self):
        sizes = [x * 8 - 1 for x in [320, *([160]*22), *([128]*24), *([96]*6)]]
        opts = dict(hop=1, pad_to=16, factor=8, quantum=32, slots=4)
        ids = list(range(53))
        groups, targets = compact_order(sizes, ids, 24, **opts)
        self.assertEqual(groups, [ids[:5], ids[5:29], ids[29:]])
        self.assertEqual(targets, [320, 160, 128])
        self.assertEqual(sum(t * len(g) for t, g in zip(targets, groups, strict=True)), 8512)
        groups, targets = compact_order([128]*53, ids, 24, **opts)
        self.assertEqual(groups, [ids[:24], ids[24:48], ids[48:]])
        self.assertEqual(targets, [32, 32, 32])

    def test_large_order_caps_split_search(self):
        sizes = [i*1280-1 for i in range(20001, 0, -1)]
        ids = list(range(len(sizes)))
        out = compact_order(sizes, ids, 8, hop=160, pad_to=0, factor=8, quantum=1, slots=4)
        self.assertEqual(out[0], [ids[i:i+8] for i in range(0, len(ids), 8)])
        self.assertEqual(out[1], list(range(20001, 0, -8)))

    def test_optimal_padding_under_bounds(self):
        rng = Random(431)
        for q in [1, 16, 32, 80, 256]:
            for _ in range(200):
                values = [rng.randint(1, 10)*q for _ in range(rng.randint(1, 30))]
                n = rng.randrange(10)
                out = _compact(values, n, q)
                self.assertTrue(len(set(out)) <= n or out == values)
                self.assertEqual(sum(out), exhaustive(values, n))
                self.assertTrue(all(a <= b <= a+min(a, 128) for a, b in zip(values, out, strict=True)))

    def test_tail_has_its_own_graph(self):
        groups = [[0, 1], [2, 3], [4, 5], [6]]
        sizes = [160*n for n in (1800, 1200, 1056, 870, 700, 660, 57)]
        opts = dict(hop=160, pad_to=16, factor=8, quantum=32)
        self.assertEqual(plan_groups(sizes, groups, slots=4, **opts), [256, 160, 96, 32])
        self.assertEqual(plan_groups(sizes, groups, slots=3, **opts), [256, 160, 160, 32])
        self.assertEqual(plan_groups(sizes, groups, slots=1, **opts), [256, 160, 96, 32])

    def test_mel_and_graph_alignment(self):
        # 80, 81 and 82 physical Mel frames become 80, 96 and 96
        # before applying an 8-frame stride.
        self.assertEqual(plan_groups([79, 80, 81], [[0], [1], [2]], slots=3,
                                     hop=1, pad_to=16, factor=8, quantum=1), [10, 12, 12])
        self.assertEqual(plan_groups([0], [], slots=1, hop=160, pad_to=0, factor=8, quantum=32), [])

    def test_warmup_covers_all_and_only_reachable_shapes(self):
        self.assertEqual(list(recording_shapes(480000, hop=160, pad_to=0, factor=8, quantum=128)),
                         [(128, 163839), (256, 327679), (384, 480000)])
        for hop in (1, 5, 13):
            for pad in (0, 1, 3, 17, 64):
                for factor in (2, 4, 8):
                    for quantum in (1, 3, 8):
                        for limit in (hop-1, hop, 95, 96, 211):
                            by_size = {}
                            for n in range(hop, limit+1):
                                mel = n // hop + 1
                                if pad:
                                    mel = ((mel + pad - 1) // pad) * pad
                                m = factor * quantum
                                by_size[((mel + m - 1) // m) * quantum] = n
                            plan = recording_shapes(limit, hop=hop, pad_to=pad, factor=factor, quantum=quantum)
                            self.assertEqual(list(plan), list(by_size.items()))


if __name__ == "__main__":
    unittest.main()
