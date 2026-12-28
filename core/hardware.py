"""Stable, device-neutral resource constraints. Do not collect host or account identifiers."""
from hashlib import sha256
import os
from pathlib import Path
import platform


def _read(path, cap):
    try:
        with path.open("rb") as stream:
            raw = stream.read(cap+1)
        if len(raw)<=cap:
            return raw.decode("ascii",errors="replace").strip()
    except OSError:
        pass
    return ""


def _limit(raw):
    return int(raw) if raw.isdecimal() and len(raw)<=20 and int(raw)>0 else None


def cpu_signature(cpuinfo):
    """Distinguish processor/ISA changes without exporting raw /proc/cpuinfo."""
    allowed = {"vendor_id","cpu family","model","model name","stepping","flags","features",
               "cpu implementer","cpu architecture","cpu variant","cpu part","cpu revision"}
    features = set()
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key in allowed:
            values = value.strip().split()
            if key in ("flags","features"):
                values.sort()
            features.add(key+"="+" ".join(values))
    if features:
        return sha256("\n".join(sorted(features)).encode("utf8")).hexdigest()
    return None


def host_resources(cpuinfo="/proc/cpuinfo", cgroup="/sys/fs/cgroup"):
    """Limits are stable inputs to measured plans. Free memory and current load are not."""
    try:
        affinity = len(os.sched_getaffinity(0))
    except (OSError, AttributeError):
        affinity = os.cpu_count()
    group = Path(cgroup)
    quota = _read(group/"cpu.max",128).split()
    cpu = None
    if len(quota)==2:
        budget,period = map(_limit, quota)
        if budget and period:
            cpu = max(1,budget*1000//period)
    memory = _limit(_read(group/"memory.max",128))
    return dict(system=platform.system(),machine=platform.machine(),
                cpu_signature=cpu_signature(_read(Path(cpuinfo),4<<20)),
                affinity_cpus=affinity,quota_millicpus=cpu,memory_limit_bytes=memory)


def default_threads(resources, maximum=4):
    """Bound the default intra-op pool by both affinity and cgroup CPU allowance."""
    if type(maximum) is not int or maximum<1:
        raise ValueError("thread limit must be positive")
    n = maximum
    if resources.get("affinity_cpus") is not None:
        n = min(n,resources["affinity_cpus"])
    if resources.get("quota_millicpus") is not None:
        n = min(n,resources["quota_millicpus"]//1000)
    return max(1,n)
