"""Word error rates with one unit of weight per recording."""
from collections import Counter, defaultdict
from functools import lru_cache
import unicodedata


def words(text):
    text = unicodedata.normalize("NFC",text).casefold()
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split()


def _rows(ref, hyp):
    prev = list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        cur = [i]
        for j,b in enumerate(hyp,1):
            cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+int(a!=b)))
        prev = cur
    return prev[-1]


def _matches(sequence):
    if len(sequence) <= 4096:
        symbols = {}
        for i, symbol in enumerate(sequence):
            symbols[symbol] = symbols.get(symbol, 0) | (1 << i)
        return symbols.get
    # One arbitrarily long mask per distinct word would make an order with
    # many unique names use quadratic memory. Store positions, cache hot masks.
    positions = defaultdict(list)
    for i, symbol in enumerate(sequence):
        positions[symbol].append(i)

    @lru_cache(maxsize=256)
    def lookup(symbol, default):
        mask = default
        for i in positions.get(symbol, ()):
            mask |= 1 << i
        return mask

    return lookup


def _bit_distance(a, b):
    """Exact unit-cost Levenshtein via Myers' bit-vector recurrence for long sequences."""
    n = len(a)
    if not n:
        return len(b)
    lookup = _matches(a)
    top = 1 << (n - 1)
    mask = (top << 1) - 1
    pos, neg, loss = mask, 0, n
    for symbol in b:
        match = lookup(symbol, 0)
        vertical = match | neg
        horizontal = (((pos & match) + pos) ^ pos) | match
        up = neg | ~(horizontal | pos)
        down = pos & horizontal
        loss += bool(up & top) - bool(down & top)
        up = (up << 1 | 1) & mask
        down = (down << 1) & mask
        pos = down | (mask & ~(vertical | up))
        neg = up & vertical
    return loss


def distance(ref, hyp):
    """Exact edits on words or code points. Keep generic sequences compatible."""
    if not isinstance(ref, (str, tuple, list)) or not isinstance(hyp, (str, tuple, list)):
        return _rows(ref, hyp)
    if len(ref) > len(hyp):
        ref, hyp = hyp, ref
    # Matching edges cannot affect the optimum, even for insertion/deletion.
    left, right, end = 0, len(ref), len(hyp)
    while left < right and ref[left] == hyp[left]:
        left += 1
    while right > left and ref[right - 1] == hyp[end - 1]:
        right -= 1
        end -= 1
    if right == left:
        return end - left
    a, b = ref[left:right], hyp[left:end]
    if len(a) * len(b) <= 36:
        return _rows(b, a)
    try:
        return _bit_distance(a, b)
    except TypeError:
        # Unhashable symbols (e.g. lists of grouped labels) still support equality.
        return _rows(b, a)


def quality(pool, counts, native, gold):
    metrics = defaultdict(Counter)
    for k, (rid,lang,_,_) in enumerate(pool):
        stats = metrics[lang]
        stats["clips"] += 1
        variants = counts[k]
        total = variants.total()
        if total==0:
            stats["missing_clips"] += 1
            continue
        stats["finals"] += total
        stats["unstable_clips"] += int(len(variants)>1)
        if native:
            stats["different_from_native"] += total-variants[native[k]]
        if gold:
            ref = gold[rid]
            stats["reference_words"] += len(ref)
            stats["errors_equal_clip"] += sum(number*distance(ref,words(text))
                for (text,_),number in variants.items())/total
            if native:
                stats["native_errors"] += distance(ref,words(native[k][0]))
    for s in metrics.values():
        if gold and not s["missing_clips"]:
            s["wer_percent"] = 100*s["errors_equal_clip"]/s["reference_words"]
            if native:
                s["native_wer_percent"] = 100*s["native_errors"]/s["reference_words"]
    return dict(metrics)
