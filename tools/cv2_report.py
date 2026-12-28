"""Turn a capacity JSON file into a self-contained bilingual service report."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.graph import fingerprint
from sdk._files import _new_file
from tools import cv2_capacity as capacity


def review(path, baseline=None):
    """Rebuild rankings from measured aggregates. Never embed the saved assessment or file names."""
    evidence = capacity.read_report(path)
    plan, rows, policy = (evidence[k] for k in ("conditions", "measurements", "policy"))
    price = evidence["hourly_cost"]
    assessment = capacity.assess(plan, rows, policy, price)
    comparison = None
    if baseline is not None:
        other = capacity.read_report(baseline)
        capacity.require(plan == other["conditions"], "different fixtures or schedules")
        capacity.require(rows != other["measurements"], "expected independent measurements")
        comparison = capacity.compare(plan, rows, assessment, other, policy)
    return dict(digest=fingerprint(evidence), plan=plan, samples=rows, hourly=price,
                assessment=assessment, comparison=comparison, limits=policy,
                windows=capacity.MIN_WINDOWS, per_window=capacity.MIN_PER_WINDOW)


def page(data, language, label=""):
    template = Path(__file__).with_suffix(".html").read_text("utf-8")
    raw = json.dumps(dict(data, label=label), ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    raw = raw.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    for tag in ("style", "script"):
        content = template.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        pin = base64.b64encode(sha256(content.encode()).digest()).decode("ascii")
        template = template.replace("@" + tag.upper() + "@", "sha256-" + pin)
    return template.replace("@LANG@", language).replace("@DATA@", raw).encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON produced by capacity run or replay")
    parser.add_argument("--compare", type=Path, help="independent baseline with identical inputs and schedule")
    parser.add_argument("--lang", choices=("en", "zh"), default="en", help="initial display language")
    parser.add_argument("--label", default="", help="optional public test setup, displayed separately from measurements")
    parser.add_argument("--output", type=Path, required=True, help="new private HTML file")
    args = parser.parse_args(argv)
    try:
        capacity.require(len(args.label) <= 160 and args.label.isprintable(), "use a short, single-line label")
        data = review(args.report, args.compare)
        with _new_file(args.output) as handle:
            handle.write(page(data, args.lang, args.label))
    except capacity.CapacityError as exc:
        print(f"report: {exc}", file=sys.stderr)
        return 2
    except FileExistsError:
        print("report: choose a new output file", file=sys.stderr)
        return 2
    except (ValueError, TypeError, OSError, KeyError, OverflowError, RecursionError, RuntimeError):
        print("report: check the capacity JSON, template and output directory", file=sys.stderr)
        return 2
    print("Offline report ready. Open the HTML file locally.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
