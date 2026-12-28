"""Paired word/character error audit. Input is anonymized per-unit counts, never text."""
import argparse
import csv
import json
import math
import random
from collections import defaultdict

FIELDS = {"unit", "cluster", "group", "ref", "replays", "base_errors", "test_errors"}


def uint(s, minimum=0):
    if not s.isascii() or not s.isdecimal() or int(s) < minimum:
        raise ValueError("invalid integer or zero denominator")
    return int(s)


def cluster_totals(units):
    # Repetitions contribute their within-unit mean; reference mass counts once.
    bins = defaultdict(list)
    for cluster, ref, repeat, base, test in units:
        bins[cluster].append((ref, base / repeat, test / repeat))
    return {k: totals(v) for k, v in bins.items()}


def totals(group):
    ref, a, b = zip(*group)
    return sum(ref), math.fsum(a), math.fsum(b)


def intervals(strata, draws, rng):
    """A single draw supplies both errors and their difference, including a shared denominator."""
    samples = {"base95_pct": [], "test95_pct": [], "paired95_pp": []}
    if draws and all(len(rows) > 1 for rows in strata):
        for _ in range(draws):
            ref, a, b = totals(item for rows in strata for item in rng.choices(rows, k=len(rows)))
            samples["base95_pct"].append(100 * a / ref)
            samples["test95_pct"].append(100 * b / ref)
            samples["paired95_pp"].append(100 * (b - a) / ref)
    bounds = {}
    for key, values in samples.items():
        values.sort()
        bounds[key] = [values[math.ceil(q * draws) - 1] for q in (0.025, 0.975)] if values else None
    return bounds


def stratified(strata, all_units, overall, draws, seed):
    """Keep a shared prompt or speaker together, even when it spans several groups."""
    membership = defaultdict(set)
    for name, rows in strata.items():
        for cluster, *_ in rows:
            membership[cluster].add(name)
    blocks = defaultdict(list)
    totals_by_cluster = cluster_totals(all_units)
    for k in sorted(membership):
        blocks[tuple(sorted(membership[k]))].append(totals_by_cluster[k])
    sections = [blocks[k] for k in sorted(blocks)]
    sizes = sorted(map(len, sections))
    # For a single membership pattern the pooled and stratified samples coincide.
    bounds = ({k: overall[k] for k in ("base95_pct", "test95_pct", "paired95_pp")}
              if len(sizes) == 1 else intervals(sections, draws, random.Random(seed)))
    return dict(method="cluster_group_membership", strata_sizes=sizes,
                shared_clusters=sum(len(v) > 1 for v in membership.values()), **bounds)


def summarize(units, draws, rng):
    bins = cluster_totals(units)
    groups = [bins[k] for k in sorted(bins)]
    words, a, b = totals(groups)
    n = len(groups)
    exposure = sum(x[1] * x[2] for x in units)
    before = sum(x[3] for x in units)
    after = sum(x[4] for x in units)
    return {"units": len(units), "clusters": n, "ref": words,
            "by_exposure": {"ref": exposure, "base_pct": 100 * before / exposure,
                            "test_pct": 100 * after / exposure,
                            "delta_pp": 100 * (after - before) / exposure},
            "replays": sum(x[2] for x in units),
            "base_pct": 100 * a / words, "test_pct": 100 * b / words,
            "delta_pp": 100 * (b - a) / words, **intervals([groups], draws, rng),
            "worse_units": sum(y > x for _, _, _, x, y in units),
            "better_units": sum(y < x for _, _, _, x, y in units),
            "worse_clusters": sum(y > x for _, x, y in groups),
            "better_clusters": sum(y < x for _, x, y in groups),
            "max_abs_cluster_delta_pp_contribution": 100 * max(abs(y - x) for _, x, y in groups) / words}


def audit(path, expected, draws, seed):
    if expected < 1 or draws < 0:
        raise ValueError("expected must be positive and draws nonnegative")
    seen, entries = set(), []
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if set(r.fieldnames or []) != FIELDS or len(r.fieldnames) != len(FIELDS):
            raise ValueError("expected exactly " + ",".join(sorted(FIELDS)))
        for row in r:
            if set(row) != FIELDS or any(not v or v != v.strip() for v in row.values()):
                raise ValueError("missing or malformed field")
            if row["unit"] in seen:
                raise ValueError("duplicate unit; aggregate matched repeats first")
            seen.add(row["unit"])
            values = (row["cluster"], uint(row["ref"], 1), uint(row["replays"], 1),
                      uint(row["base_errors"]), uint(row["test_errors"]))
            entries.append((len(row["unit"]), row["unit"], row["group"], values))
    if len(seen) != expected:
        raise ValueError("unit count differs from frozen sample")
    # The unit IDs in paired.csv are decimal recording ordinals. Sort by length then
    # value to restore that order without interpreting arbitrary CSV fields as ints.
    # Recode clusters in order of their first recording, globally and in each slice.
    strata, local = defaultdict(list), defaultdict(list)
    codes, group_codes = {}, defaultdict(dict)
    for _, _, name, (cluster, *counts) in sorted(entries):
        own = group_codes[name]
        strata[name].append((codes.setdefault(cluster, str(len(codes))), *counts))
        local[name].append((own.setdefault(cluster, str(len(own))), *counts))
    all_units = [x for key in sorted(strata) for x in strata[key]]
    overall = summarize(all_units, draws, random.Random(seed))
    # Unchanged within-group pairings must give the same marginal intervals
    # regardless of the number of joint clusters or other groups in the file.
    groups = ({next(iter(strata)): dict(overall)} if len(strata) == 1 else
              {name: summarize(local[name], draws, random.Random(seed)) for name in sorted(strata)})
    return {"seed": seed, "draws": draws, "overall": overall, "groups": groups,
            "stratified": stratified(strata, all_units, overall, draws, seed)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("--units", type=int, required=True)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    try:
        print(json.dumps(audit(a.csv, a.units, a.draws, a.seed), indent=2, allow_nan=False))
    except (ValueError, OSError, csv.Error, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
