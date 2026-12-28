"""Check declared sample separation without exposing speaker or prompt identifiers."""
from collections import defaultdict
import re
import unicodedata

from .plan import HASH, RATE, annotation_rows, read_plan, require

UNITS = ("speaker", "session", "prompt", "source", "other")
NAMESPACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def check_cluster(declaration, n):
    require(isinstance(declaration, dict) and declaration.keys() == {"unit", "namespace", "count"}
            and declaration["unit"] in UNITS and isinstance(declaration["namespace"], str)
            and NAMESPACE.fullmatch(declaration["namespace"])
            and type(declaration["count"]) is int and 1 <= declaration["count"] <= n,
            "declare a supported cluster unit and a shared namespace for all labels")


def validate(plan):
    """The plan carries declarations and digests only. It cannot prove independence."""
    declared = plan.get("cluster")
    if "cluster" in plan:
        check_cluster(declared, len(plan["clips"]))
        require(plan["labels_sha256"], "cluster declaration without labels")
    if "exclusions" not in plan:
        return
    checks = plan["exclusions"]
    require(isinstance(checks, list) and checks, "empty exclusions")
    seen = set()
    for old in checks:
        fields = {"plan_id", "inputs", "cluster_checked"}
        require(isinstance(old, dict) and type(old.get("cluster_checked")) is bool, "bad exclusion")
        if old["cluster_checked"]:
            fields.update(("clusters", "labels_sha256"))
            require(declared and HASH.fullmatch(old["labels_sha256"])
                    and type(old["clusters"]) is int and 1 <= old["clusters"] <= old["inputs"],
                    "invalid prior cluster evidence")
        require(old.keys() == fields and HASH.fullmatch(old["plan_id"]) and old["plan_id"] not in seen
                and type(old["inputs"]) is int and old["inputs"] > 0,
                "invalid or duplicate exclusion")
        seen.add(old["plan_id"])


def freeze(args, plan, groups):
    unit, namespace = (getattr(args, k, None) for k in ("cluster_unit", "cluster_namespace"))
    if unit is not None or namespace is not None:
        require(groups, "need a cluster for every input to declare a sampling unit")
        require(all(name.strip() == name == unicodedata.normalize("NFC", name) for name in groups),
                "use NFC cluster identifiers without surrounding whitespace")
        plan["cluster"] = dict(unit=unit, namespace=namespace, count=len(set(groups)))
        check_cluster(plan["cluster"], len(groups))
    prior = [(p, None) for p in getattr(args, "exclude_plan", None) or ()]
    prior += list(getattr(args, "exclude_clusters", None) or ())
    if not prior:
        return []
    current = {key: {c[key] for c in plan["clips"]} for key in ("request_id", "pcm_sha256")}
    excluded = []
    for folder, path in prior:
        old = read_plan(folder)
        for key, values in current.items():
            require(values.isdisjoint(c[key] for c in old["clips"]), f"prior plan overlaps on {key}")
        checked = dict(plan_id=old["plan_id"], inputs=len(old["clips"]), cluster_checked=path is not None)
        if path is not None:
            require(unit and "cluster" in old and unit == old["cluster"]["unit"]
                    and namespace == old["cluster"]["namespace"], "need the same cluster unit and namespace")
            pin, _, names = annotation_rows(path, old["clips"])
            require(pin == old["labels_sha256"] and names and len(set(names)) == old["cluster"]["count"],
                    "prior cluster labels differ from the frozen plan")
            require(set(groups).isdisjoint(names), "prior plan overlaps on cluster")
            checked.update(labels_sha256=pin, clusters=old["cluster"]["count"])
        excluded.append(checked)
    plan["exclusions"] = excluded
    validate(plan)
    return [folder for folder, _ in prior]


def describe(plan, codes):
    declared = plan.get("cluster")
    if declared:
        require(codes and len(set(codes)) == declared["count"], "cluster count differs from frozen plan")
    return dict(cluster_unit=declared["unit"] if declared else "undeclared" if codes else "recording",
                cluster_namespace=declared["namespace"] if declared else None,
                exclusions=plan.get("exclusions", []), independence_verified=False)


def durations(plan, a, b, clusters):
    """Per-language diagnostics. A failed repeat must not vanish from the denominator."""
    buckets = defaultdict(list)
    bounds = (4, 10, 20, 30, 60, 120, 300, 900, 3600)
    for k, row in enumerate(plan["clips"]):
        upper = next((s for s in bounds if row["samples"] <= s * RATE), float("inf"))
        buckets[row["language"], upper].append(k)
    metric = plan["policy"]["metric"]
    groups = []
    for (lang, upper), indices in sorted(buckets.items()):
        base, candidate = (side.group(lang, indices) for side in (a, b))
        delta = None
        if metric in base and metric in candidate:
            delta = candidate[metric]["percent"] - base[metric]["percent"]
        groups.append(dict(language=lang, unit=a.unit(indices[0], metric),
                           min_exclusive_s=max(s for s in (0, *bounds) if s < upper),
                           max_inclusive_s=upper if upper in bounds else None,
                           unique_audio_s=sum(plan["clips"][i]["samples"] for i in indices) / RATE,
                           clusters=len({clusters[i] for i in indices}) if clusters else None,
                           reference_units=sum(a.size(i, metric) for i in indices) if a.ref else None,
                           baseline=base, candidate=candidate, delta_pp=delta))
    return groups
