"""Shape and device dispatch for individual compiled operator implementations."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Kernel:
    op: str
    source: str
    device: str
    precision: str
    layout: tuple[int, ...]
    widths: tuple[int, ...]
    abi: str = ""


class Catalog:
    def __init__(self, implementations=()):
        self._entries = {}
        for item in implementations:
            if (not isinstance(item, Kernel) or not item.widths
                    or not all(isinstance(s, str) and s.strip()
                               for s in (item.op, item.source, item.device, item.precision))
                    or not isinstance(item.abi, str) or (item.abi and not item.abi.strip())
                    or not isinstance(item.layout, tuple)
                    or any(type(n) is not int or n < 1 for n in item.layout)
                    or any(type(w) is not int or w < 1 for w in item.widths)):
                raise ValueError("invalid kernel signature")
            for w in item.widths:
                key = (item.op, item.device, item.precision, item.layout, w, item.abi)
                if key in self._entries:
                    raise ValueError("ambiguous kernel signature")
                self._entries[key] = item.source

    def combine(self, *others):
        """Compose independently developed catalogs. No mutation or last-writer wins."""
        result = Catalog()
        for table in (self, *others):
            if not isinstance(table, Catalog):
                raise ValueError("expected a kernel catalog")
            for key, source in table._entries.items():
                if result._entries.setdefault(key, source) != source:
                    raise ValueError(f"ambiguous kernel signature: {key}")
        return result

    def resolve(self, need, device, precision):
        dtype = getattr(need, "precision", "") or precision
        return self._entries.get((need.op, device, dtype, need.layout, need.width, getattr(need, "abi", "")))
