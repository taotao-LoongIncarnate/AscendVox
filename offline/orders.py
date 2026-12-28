"""Check eligibility without opening speech files. The worker revalidates actual headers."""
import json
from pathlib import Path


def wav_orders(orders, languages, minimum):
    if minimum < 1:
        raise ValueError("invalid minimum order size")
    has_batch = False
    for filename in orders:
        with filename.open("rb") as inp:
            valid = 0
            for line in inp:
                try:
                    x = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(x, dict) or not isinstance(x.get("path"), str):
                    continue
                ext = Path(x["path"]).suffix.lower()
                if ext == ".pcm":
                    return False
                if ext == ".wav" and isinstance(x.get("language"),str) and x.get("language") in languages:
                    valid += 1
            has_batch |= valid >= minimum
    return has_batch
