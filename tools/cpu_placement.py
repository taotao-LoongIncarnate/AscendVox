"""Opt in to a single NUMA node before importing a model. No machine-wide changes."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

SYSTEM = Path("/sys/devices/system")


def cpus(text):
    result = set()
    for token in text.strip().split(","):
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", token):
            raise ValueError("invalid Linux CPU list")
        start, *end = map(int, token.split("-"))
        stop = end[0] if end else start
        if not 0 <= start <= stop < 1 << 20:
            raise ValueError("invalid CPU range")
        result.update(range(start, stop + 1))
    return result


def plan(count, *, node=None, allowed=None, system=SYSTEM):
    """Choose distinct physical cores within the calling process's allowed mask."""
    if not hasattr(os, "sched_getaffinity") or count < 1:
        raise ValueError("requires Linux and a positive core count")
    allowed = set(os.sched_getaffinity(0)) if allowed is None else set(allowed)
    choices = []
    for path in sorted((system / "node").glob("node[0-9]*/cpulist")):
        number = int(path.parent.name[4:])
        if node is not None and number != node:
            continue
        available = sorted(cpus(path.read_text("ascii")) & allowed)
        chosen, seen = [], set()
        for cpu in available:
            topology = system / f"cpu/cpu{cpu}/topology/thread_siblings_list"
            siblings = cpus(topology.read_text("ascii"))
            if cpu not in siblings:
                raise ValueError("inconsistent CPU topology")
            if seen.isdisjoint(siblings):
                chosen.append(cpu)
            seen.update(siblings)
        if len(chosen) >= count:
            choices.append((-len(chosen), number, chosen[:count]))
    if not choices:
        raise ValueError("no allowed NUMA node with that many physical cores")
    _, selected, mask = min(choices)
    return dict(node=selected, cpus=mask, allowed_count=len(allowed))


def thread_env(threads):
    if threads < 1:
        raise ValueError("use a positive thread count")
    return dict(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
                NUMEXPR_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")


def pin(mask):
    requested = set(mask)
    if not requested or not requested <= os.sched_getaffinity(0):
        raise ValueError("requested CPUs are unavailable")
    os.sched_setaffinity(0, requested)
    if os.sched_getaffinity(0) != requested:
        raise ValueError("CPU mask changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--node", type=int, help="explicit NUMA node, otherwise use the largest allowed one")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- followed by a command, or omit to plan")
    args = parser.parse_args()
    try:
        config = plan(args.cores, node=args.node)
        if args.threads > args.cores:
            parser.error("threads cannot exceed cores")
        env = thread_env(args.threads)
        if not args.command:
            print(json.dumps(config | dict(threads=args.threads)))
            return
        if args.command[:1] != ["--"] or len(args.command) < 2:
            parser.error("supply -- before the command")
        pin(config["cpus"])
        os.execvpe(args.command[1], args.command[1:], os.environ | env)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
