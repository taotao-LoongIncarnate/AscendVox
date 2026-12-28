"""Compare spoken amounts, dates and order IDs in the Ghana and Nigeria example order."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cv2_asr_check import _pcm
from tools.cv2_repeats import REVISION, load, phrase_costs, rank_costs, rank_phrases
from tools.cv2_transactions import _phone_path


# The carrier and expected reading are independent of the synthesizer. Each foil
# changes only the amount, date or literal digits. No model prediction is a label.
CASES = (
    ("gh-collection", "ama collect {}",
     "twenty cedis and five pesewas on the second of march two thousand and twenty seven",
     (("twenty cedis", "twenty nine cedis"), ("five pesewas", "fifty pesewas"),
      ("second of march", "third of february"))),
    ("ng-refund", "ade your refund is {} naira", "two thousand five hundred",
     (("two thousand five hundred", "two hundred and fifty"),
      ("two thousand five hundred", "twenty five thousand"), (" five hundred", ""))),
    ("gh-accra", "the fee for accra is {}", "one cedi and one pesewa",
     (("one pesewa", "ten pesewas"), (" and one pesewa", ""), ("one cedi", "ten cedis"))),
    ("ng-lagos", "collect your order in lagos on the {}", "ninth of april two thousand and twenty seven",
     (("ninth of april", "fourth of september"), ("ninth", "nineteenth"), ("seven", "eight"))),
    ("gh-kumasi", "your appointment in kumasi is on the {}", "twenty ninth of february two thousand and twenty eight",
     (("twenty ninth", "twenty eighth"), ("twenty ninth", "ninth"), ("eight", "seven"))),
    ("ng-fee", "your service fee is {}", "two hundred naira and fifty kobo",
     (("fifty", "five"), ("two hundred", "two thousand"), (" and fifty kobo", ""))),
    ("gh-reference", "your payment was received ref g h {}", "zero four zero seven",
     (("zero four", "four"), ("zero seven", "seven"), ("zero four", "zero zero four"))),
    ("ng-order", "please check the order number n g {}", "zero three one nine",
     (("zero three", "three"), ("zero three", "zero zero three"), ("one nine", "nine one"))),
)


# Explicit references for the two first-run recordings. Test omission of a
# word separately from confusable amounts so a numeric match cannot hide it.
REFUNDS = {
    "ng": ("ade", "naira", "kobo", (("twenty", "five"), ("twenty nine", "five"),
                                   ("twenty", "fifty"), ("two", "five"), ("twenty nine", "fifty"))),
    "gh": ("ama", "cedis", "pesewas", (("thirty five", "fifty"), ("thirty five", "five"),
                                       ("thirty", "fifty"), ("fifty three", "fifty"), ("thirty five", "fifteen"))),
}


def refund_phrases(market):
    person, currency, coin, amounts = REFUNDS[market]
    other_person, other_currency, other_coin, _ = REFUNDS["ng" if market == "gh" else "gh"]

    def phrase(name=person, unit=currency, subunit=coin, numbers=amounts[0]):
        return " ".join(w for w in (name, "your refund is", numbers[0], unit, "and", numbers[1], subunit) if w)

    return {
        "amount": [phrase(numbers=p) for p in amounts],
        "name": [phrase(), phrase(name=""), phrase(name=other_person)],
        "major_unit": [phrase(), phrase(unit=""), phrase(unit=other_currency)],
        "minor_unit": [phrase(), phrase(subunit=""), phrase(subunit=other_coin)],
    }


def refund(path, market, predict, channels):
    pcm = _pcm(path)
    groups = refund_phrases(market)
    phrases = list(dict.fromkeys(p for choices in groups.values() for p in choices))
    results = {}
    for channel, convert in channels.items():
        costs = predict(convert(pcm), phrases)
        table = dict(zip(phrases, costs, strict=True))
        fields = {}
        for name, choices in groups.items():
            best, gap = rank_costs([table[p] for p in choices])
            if best is None:
                decision = "ambiguous"
            elif name == "amount":
                decision = "target" if best == 0 else "other_amount"
            else:
                decision = ("target", "omitted", "other_market")[best]
            fields[name] = dict(status=decision, margin=gap,
                                selected=choices[best] if best is not None else None)
        results[channel] = fields
    return dict(schema="cv2-first-reply-v1", market=market, revision=REVISION,
                pcm_sha256=sha256(pcm).hexdigest(), expected=phrases[0], results=results,
                quality_approved=False)


def alternatives(idx):
    name, frame, correct, edits = CASES[idx]
    variants = [correct] + [correct.replace(source, target, 1) for source, target in edits]
    return name, variants, [frame.format(v) for v in variants]


def compare(audio, copies, rank, channels):
    """Expect all copies of one example consecutively, with the same order for every example."""
    rows = []
    for index in range(len(CASES)):
        name, variants, phrases = alternatives(index)
        for copy in range(copies):
            row = index * copies + copy
            pcm = _pcm(audio / f"{row:06d}.wav")
            result = {}
            for channel, convert in channels.items():
                best, gap = rank(convert(pcm), phrases)
                result[channel] = dict(selected=variants[best] if best is not None else None, margin=gap,
                                       status="ambiguous" if best is None else "target" if best == 0 else "foil")
            rows.append(dict(index=row, case=name, copy=copy, expected=variants[0],
                             pcm_sha256=sha256(pcm).hexdigest(), results=result))
    totals = {c: dict(Counter(r["results"][c]["status"] for r in rows)) for c in channels}
    return dict(schema="cv2-market-values-v1", revision=REVISION, trials=len(rows), counts=totals,
                quality_approved=False, rows=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path, help="numbered WAV directory or a single first-reply WAV")
    p.add_argument("--first-reply", choices=tuple(REFUNDS), help="use the ng.json or gh.json refund script")
    p.add_argument("--model-dir", type=Path, required=True, help="local facebook/wav2vec2-base-960h")
    p.add_argument("--copies", type=int, default=1, help="consecutive copies of each example, e.g. different voices")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args(argv)
    if a.first_reply and a.copies != 1:
        p.error("--first-reply expects one file")
    if min(a.copies, a.threads) <= 0:
        p.error("choose positive copies and threads")
    try:
        import torch
        torch.set_num_threads(a.threads)
        model, labels = load(a.model_dir)
        channels = {"native": lambda pcm: pcm, "alaw": _phone_path("alaw"), "mulaw": _phone_path("mulaw")}
        if a.first_reply:
            report = refund(a.audio, a.first_reply, lambda pcm, texts: phrase_costs(model, labels, pcm, texts), channels)
        else:
            report = compare(a.audio, a.copies, lambda pcm, texts: rank_phrases(model, labels, pcm, texts), channels)
        print(json.dumps(report, allow_nan=False))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        p.error(f"{type(exc).__name__}. Check the local CTC model, example WAVs and dependencies.")


if __name__ == "__main__":
    main()
