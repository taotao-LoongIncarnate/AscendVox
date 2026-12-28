"""Device-neutral accounting at allocation and graph-capture boundaries."""


def check_reserve(accelerator, width, reserve_bytes):
    if reserve_bytes < 0:
        raise ValueError("device reserve must be nonnegative")
    read = getattr(accelerator, "mem_get_info", None)
    if not callable(read):
        return None
    free, total = map(int, read())
    if not 0 <= free <= total or free < reserve_bytes:
        raise RuntimeError(f"width {width}: {free}/{total} bytes free below reserve {reserve_bytes}")
    return free - reserve_bytes


def verify_planes(addresses, planes_per_slot, slots):
    if len(addresses) != planes_per_slot * slots or len(set(addresses)) != len(addresses):
        raise ValueError("aliased KV buffers")


def available_host_bytes(meminfo="/proc/meminfo", cgroup="/sys/fs/cgroup"):
    """Return a conservative Linux estimate, including cgroup-v2 limits when visible."""
    from pathlib import Path

    budgets = []
    try:
        for line in Path(meminfo).read_text("ascii").splitlines():
            if line.startswith("MemAvailable:"):
                _, n, unit = line.split()
                if unit == "kB" and n.isdecimal():
                    budgets.append(int(n) << 10)
                break
    except (OSError, ValueError):
        pass
    group = Path(cgroup)
    try:
        limit = (group / "memory.max").read_text("ascii").strip()
        if limit != "max":
            used = int((group / "memory.current").read_text("ascii"))
            if not limit.isdecimal() or used < 0:
                return None
            # Do not assume that the kernel will reclaim file-backed pages in time.
            budgets.append(max(0, int(limit) - used))
    except FileNotFoundError:
        if (group / "memory.max").exists():
            return None
    except (OSError, ValueError):
        return None
    return min(budgets, default=None)
