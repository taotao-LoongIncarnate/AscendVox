"""Offline English transaction probes for Nigeria and Ghana. No live transactions."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audio.preview import expand_g711 as _expand
from models.cosyvoice2.requests import decode_request, validate_request
from models.cosyvoice2.voice_pack import _name
from tools import cv2_listen as local
from tools.cv2_cases import _new_directory

SCHEMA = "cv2-transactions-v1"
STATES = ("numbers_match", "unit_uncertain", "content_mismatch", "needs_review")
CURRENCY = {"ng": "NGN", "gh": "GHS"}


@dataclass(frozen=True)
class Probe:
    id: str
    frame: str
    source: str
    reading: str
    # Independently specified minor units, or a literal identifier including leading zeros.
    expected: int | str

    @property
    def market(self):
        return self.id[:2]

    @property
    def kind(self):
        if self.id[3:].startswith("ussd-"):
            return "ussd"
        return "money" if isinstance(self.expected, int) else self.id[3:]


# Original fixtures. The all-zero telephone prefixes deliberately do not model real subscribers.
# No number normalizer or model-generated transcript supplies these reference readings.
PROBES = (
    Probe("ng-payment", "We received your payment of {} for the delivery.",
          "₦12,450.75", "twelve thousand four hundred and fifty naira and seventy-five kobo", 1245075),
    Probe("ng-refund", "Your refund of {} has been credited to your wallet.",
          "NGN 2,006.05", "two thousand and six naira and five kobo", 200605),
    Probe("ng-change", "The change due is {}.", "₦0.50", "fifty kobo", 50),
    Probe("ng-declined", "Your payment of {} was declined. You were not charged.",
          "₦1,200", "one thousand two hundred naira", 120000),
    Probe("ng-phone", "The test phone number is {}.", "0000 240 0608",
          "zero zero zero zero two four zero zero six zero eight", "00002400608"),
    Probe("ng-otp", "The test OTP is {}. Do not share it.", "046206", "zero four six two zero six", "046206"),
    Probe("ng-tracking", "The tracking code for your parcel is {}.", "NG-0083", "N G zero zero eight three", "NG0083"),
    Probe("ng-order", "Order number {} is out for delivery.", "006317", "zero zero six three one seven", "006317"),
    Probe("gh-payment", "Your mobile money payment of {} was successful.",
          "GH₵1,205.40", "one thousand two hundred and five cedis and forty pesewas", 120540),
    Probe("gh-refund", "We sent a refund of {} to your mobile money wallet.",
          "GHS 81.01", "eighty-one cedis and one pesewa", 8101),
    Probe("gh-change", "The balance left on the card is {}.", "GH₵0.05", "five pesewas", 5),
    Probe("gh-pending", "Your payment of {} is still pending. Please do not pay again.",
          "GH₵2,500.00", "two thousand five hundred cedis", 250000),
    Probe("gh-phone", "The test phone number is {}.", "000 506 0809",
          "zero zero zero five zero six zero eight zero nine", "0005060809"),
    Probe("gh-otp", "The test OTP is {}. Keep it private.", "700609", "seven zero zero six zero nine", "700609"),
    Probe("gh-tracking", "Your parcel has tracking code {}.", "GH-0372", "G H zero three seven two", "GH0372"),
    Probe("gh-order", "Order number {} is ready for collection.", "090418", "zero nine zero four one eight", "090418"),
)


# Offline speech tests only. These strings are never dialled. Both the
# punctuation and the number of repeated digits are part of the reference.
def _short_codes():
    templates = ("To check your balance, dial {}.", "For this test, dial {}.",
                 "To hear the instructions, dial {}.", "Please dial {}.")
    examples = {
        "ng": ("*000*02#", "*000*17#", "*01*73#", "*0000*51#",
               "*00*07#", "*00000*13#", "*001*99#", "*000*30*08#"),
        "gh": ("*00*12#", "*0000*03#", "*00000*42#", "*02*26#",
               "*000*06#", "*003*71#", "*000*11#", "*00*75*04#"),
    }
    names = dict(zip("0123456789*#", "zero one two three four five six seven eight nine star hash".split()))
    for market, codes in examples.items():
        for i, code in enumerate(codes):
            phrase = " ".join(names[c] for c in code)
            yield Probe(f"{market}-ussd-{i+1:02d}", templates[i % len(templates)], code, phrase, code)


SHORT_CODES = tuple(_short_codes())


def _json(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()


def _references(probes=PROBES):
    rows = []
    for i, p in enumerate(probes):
        key = (dict(currency=CURRENCY[p.market], minor_units=p.expected) if p.kind == "money"
               else dict(identifier=p.expected))
        rows.append(_json(dict(id=p.id, index=i, market=p.market, kind=p.kind, language="en", unit="word",
                               reference=p.frame.format(p.reading), expected=key,
                               candidate={"wav": f"audio/{i:06d}.wav"})))
    return b"".join(rows)


def identify(references):
    for probes in (PROBES, SHORT_CODES):
        if references == _references(probes):
            return probes
    raise ValueError("wrong transaction references")


def generate(output, voice="a", *, stream=False, short_codes=False):
    probes = SHORT_CODES if short_codes else PROBES
    _name(voice, set())
    orders = []
    for i, p in enumerate(probes):
        request = dict(voice=voice, text=p.frame.format(p.source), mode="cross_lingual",
                       seed=17+4*i, speed=1., stream=stream)
        if short_codes:
            request["text_language"] = "en"
        validate_request(request, (voice,))
        orders.append(_json(request))
    requests, refs = b"".join(orders), _references(probes)
    with _new_directory(output) as folder:
        local.write(folder, "orders.jsonl", requests)
        local.write(folder, "references.jsonl", refs)
    return dict(schema=SCHEMA, scheduled=len(orders), stream=stream, orders_sha256=local.digest(requests),
                references_sha256=local.digest(refs), quality_approved=False)


def traffic(output, voices):
    """Alternate markets and rotate voices, keeping each script's seed fixed."""
    from tools.cv2_cases import cases

    if not 1 <= len(voices) <= 8:
        raise ValueError("choose 1..8 distinct voices")
    names = set()
    for name in voices:
        _name(name, names)
    scripts = {k: [] for k in CURRENCY}
    for case in cases("west-africa"):
        if case.language == "en":
            scripts[case.key[:2]].append((case.key, case.batch, case.text))
    scripts["ng"] += [
        ("ng-accent", "readings", "Adé, your refund is ₦20.05."),
        ("ng-appointment", "readings", "Your appointment in Lagos is on 2027-01-19 at 09:30."),
    ]
    scripts["gh"] += [
        ("gh-fee", "readings", "Akosua, the service fee is GH₵0.80."),
        ("gh-pickup", "readings", "Pick up your order in Takoradi on 2027-02-03 at 14:15."),
    ]
    # Offer roughly one transaction per two arrivals. Space out the two long calls.
    tx = {k: [(p.id, p.kind, p.frame.format(p.source)) for p in PROBES if p.market == k] for k in CURRENCY}
    order = []
    for i in range(8):
        a, b = ("ng", "gh") if i % 2 == 0 else ("gh", "ng")
        order.extend([scripts[a][i], tx[b][i], tx[a][i], scripts[b][i]])
    requests, index = [], []
    for turn in range(len(voices)):
        for i, (key, kind, text) in enumerate(order):
            slot = (turn + i + i // 4) % len(voices)
            req = dict(text=text, voice=voices[slot], stream=True, seed=1111+4*i, speed=1.,
                       mode="cross_lingual", text_language="en")
            validate_request(req, voices)
            index.append(dict(id=key, kind=kind, market=key[:2], slot=slot, index=len(requests)))
            requests.append(req)
    files = {"stream.jsonl": requests, "offline.jsonl": [dict(r, stream=False) for r in requests],
             "schedule.jsonl": index}
    digests = {}
    with _new_directory(output) as folder:
        for name, rows in files.items():
            blob = b"".join(_json(row) for row in rows)
            local.write(folder, name, blob)
            digests[name] = local.digest(blob)
    return dict(scripts=len(order), voices=len(voices), scheduled=len(index), files=digests)


def _phone_path(codec):
    from audio.telephony import CODECS, TelephonyEncoder
    if codec not in CODECS:
        raise ValueError("unknown phone codec")
    import numpy as np
    from scipy.signal import resample_poly

    lookup = None if codec == "pcm_s16le" else np.array([_expand(i, codec) for i in range(256)], np.float32)

    def roundtrip(pcm):
        encoder = TelephonyEncoder(codec)
        payload = encoder.feed(pcm) + encoder.finish()
        linear = (np.frombuffer(payload, dtype="<i2").astype(np.float32) if lookup is None
                  else lookup[np.frombuffer(payload, dtype=np.uint8)])
        restored = resample_poly(linear, 3, 1)
        return np.clip(np.rint(restored), -32768, 32767).astype("<i2").tobytes()

    return roundtrip


def reread(directory, recognize, *, wav_dir=None, codec=None):
    """Pass only raw 24 kHz mono PCM16LE and the language to a local recognizer."""
    root = local.external(directory)
    probes = identify(local.read(root / "references.jsonl", local.MIB))
    folder = local.external(wav_dir) if wav_dir is not None else root / "audio"
    phone = _phone_path(codec) if codec is not None else None
    texts, failed = {}, {}
    for i, p in enumerate(probes):
        try:
            _, pcm = local.decode_wave(local.read(folder / f"{i:06d}.wav", 32*local.MIB), False)
        except FileNotFoundError:
            failed[p.id] = "missing_wav"
            continue
        except (OSError, ValueError):
            failed[p.id] = "invalid_wav"
            continue
        if sys.byteorder != "little":
            pcm.byteswap()
        samples = pcm.tobytes()
        if phone is not None:
            samples = phone(samples)
        try:
            texts[p.id] = recognize(samples, "en")
        except Exception:
            failed[p.id] = "asr_error"
    report = _report(texts, failed, probes)
    if phone is not None:
        report["phone_codec"] = codec
    return report


_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = {word: 10*i for i, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_DIGITS = {word: str(i) for i, word in enumerate(_SMALL[:10])}
_MAJOR = {"₦": "NGN", "ngn": "NGN", "naira": "NGN", "₵": "GHS", "ghs": "GHS", "cedi": "GHS", "cedis": "GHS"}
_MINOR = {"kobo": "NGN", "pesewa": "GHS", "pesewas": "GHS"}
_UNITS = {**_MAJOR, **_MINOR}


def _words(text):
    text = text.casefold().replace("’", "'").replace("don't", "do not").replace("wasn't", "was not")
    text = re.sub(r"\bo[. ]+t[. ]+p\b", "otp", text)
    text = re.sub(r"\bghana(?:ian)?\s+(?=cedis?\b)", "", text)
    text = re.sub(r"\bnigerian\s+(?=naira\b)", "", text)
    text = re.sub(r"gh[₵¢]", "₵", text).replace("₵", " ₵ ").replace("₦", " ₦ ")
    text = re.sub(r"(?<=[a-z])-(?=[a-z])|(?<=[a-z])(?=[0-9])|(?<=[0-9])(?=[a-z])", " ", text)
    # Retain decimal points and thousands separators inside the numeric span.
    return re.sub(r"[,.](?![0-9])|[!?;:]", " ", text).split()


def _digits(words):
    # Never infer digits from near-homophones such as "oh", "to", "for" or "ate".
    parts = [_DIGITS.get(w, w) for w in words]
    return "".join(parts) if parts and all(re.fullmatch("[0-9]+", w) for w in parts) else None


def _small(words):
    if len(words) == 1 and words[0] in _SMALL:
        return _SMALL.index(words[0])
    if words and words[0] in _TENS:
        if len(words) == 1:
            return _TENS[words[0]]
        if len(words) == 2 and words[1] in _SMALL[1:10]:
            return _TENS[words[0]] + _SMALL.index(words[1])
    return None


def _cardinal(words):
    """Bounded amount grammar, distinct from the digit-by-digit identifier grammar."""
    if len(words) == 1 and re.fullmatch(r"[0-9]{1,7}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2}", words[0]):
        return int(words[0].replace(",", ""))
    total = 0
    if "thousand" in words:
        i = words.index("thousand")
        high = _small(words[:i])
        if not high:
            return None
        total, words = high*1000, words[i+1:]
    if len(words) >= 2 and words[1] == "hundred" and words[0] in _SMALL[1:10]:
        total += _SMALL.index(words[0])*100
        words = words[2:]
    if total and not words:
        return total
    if total and words[0] == "and":
        words = words[1:]
    tail = _small(words)
    return total + tail if tail is not None and (not total or tail) else None


def _major_amount(words):
    if len(words) == 1 and "." in words[0]:
        whole, _, fraction = words[0].partition(".")
        amount = _cardinal([whole])
    elif "point" in words:
        i = words.index("point")
        amount, fraction = _cardinal(words[:i]), _digits(words[i+1:])
    else:
        amount, fraction = _cardinal(words), "00"
    if amount is not None and fraction and re.fullmatch("[0-9]{1,2}", fraction):
        return 100*amount + int(fraction.ljust(2, "0"))
    return None


def _money(p, words):
    units = [_UNITS[w] for w in words if w in _UNITS]
    if not units:
        return "unit_uncertain", "missing_or_unrecognised_currency"
    if set(units) != {CURRENCY[p.market]}:
        return "unit_uncertain", "different_currency"
    if len(units) == 1 and words[-1] in _MINOR:
        amount = _cardinal(words[:-1])
        if amount is not None and amount >= 100:
            return "unit_uncertain", "check_minor_unit"
    elif len(units) == 1 and words[-1] in _MAJOR:
        amount = _major_amount(words[:-1])
    elif len(units) == 1 and words[0] in ("ngn", "ghs", "₦", "₵"):
        amount = _major_amount(words[1:])
    elif len(units) == 2 and words[-1] in _MINOR and any(w in _MAJOR for w in words):
        i = next(j for j, word in enumerate(words) if word in _MAJOR)
        major = _cardinal(words[:i])
        rest = words[i+1:-1]
        minor = _cardinal(rest[1:] if rest[:1] == ["and"] else rest)
        if major is None or minor is None or minor >= 100:
            return "needs_review", "unclear_amount"
        amount = 100*major + minor
    else:
        return "unit_uncertain", "unclear_unit_order"
    if amount is None:
        return "needs_review", "unclear_amount"
    if amount == p.expected:
        return "numbers_match", "amount_and_currency"
    if amount == 100*p.expected or p.expected == 100*amount:
        return "unit_uncertain", "possible_major_minor_swap"
    return "content_mismatch", "different_amount"


def _identifier(p, words):
    if p.kind == "ussd":
        parts = [{"star": "*", "hash": "#"}.get(w, _DIGITS.get(w, w)) for w in words]
        value = "".join(parts)
        if not re.fullmatch(r"[0-9*#]+", value):
            return "needs_review", "unclear_code"
        if value != p.expected:
            return "content_mismatch", "different_code"
        return "numbers_match", "exact_sequence"
    prefix = ""
    # Separators between code groups are harmless. Never strip signs in amounts.
    words = re.sub(r"(?<=[a-z0-9])-(?=[0-9])", " ", " ".join(words)).split()
    if p.kind == "tracking":
        if re.fullmatch("[a-z]{2}", words[0]):
            prefix, words = words[0], words[1:]
        elif len(words) > 1 and all(re.fullmatch("[a-z]", word) for word in words[:2]):
            prefix, words = "".join(words[:2]), words[2:]
    digits = _digits(words)
    if digits is None:
        return "needs_review", "unclear_code"
    if prefix.upper()+digits != p.expected:
        return "content_mismatch", "different_code"
    return "numbers_match", "exact_sequence"


def _classify(p, hypothesis):
    if not isinstance(hypothesis, str) or not hypothesis.strip() or len(hypothesis) > 4096:
        return "needs_review", "unusable_asr"
    words = _words(hypothesis)
    if not words:
        return "needs_review", "unusable_asr"
    frame = _words(p.frame.format("slot"))
    first = frame.index("slot")
    last = len(words) - len(frame) + first + 1
    # Never pick the first convenient numeric substring from a longer transcript.
    if last < first or words[:first] != frame[:first] or words[last:] != frame[first+1:]:
        critical = {"not", "never", "payment", "refund", "pending", "declined", "successful", "credited"}
        if critical.intersection(words) != critical.intersection(frame):
            return "content_mismatch", "action_or_polarity_changed"
        return "needs_review", "wording_changed"
    if last == first:
        return "content_mismatch", "missing_value"
    field = words[first:last]
    return _money(p, field) if p.kind == "money" else _identifier(p, field)


def _report(texts, failed, probes=PROBES):
    if not isinstance(texts, dict) or texts.keys() - {p.id for p in probes}:
        raise ValueError("unknown transaction ID")
    rows = []
    for i, p in enumerate(probes):
        if p.id not in texts:
            status, reason = "needs_review", failed.get(p.id, "missing_asr")
        else:
            status, reason = _classify(p, texts[p.id])
        rows.append(dict(index=i, id=p.id, market=p.market, kind=p.kind, status=status, reason=reason))

    def counts(group):
        totals = Counter(r["status"] for r in group)
        return {state: totals[state] for state in STATES}

    return dict(schema=SCHEMA, scheduled=len(rows), missing=len(rows)-len(texts), counts=counts(rows),
                markets={k: counts(r for r in rows if r["market"] == k) for k in CURRENCY}, rows=rows,
                human_review_required=True, quality_approved=False)


def score(hypotheses, *, short_codes=False):
    """Diagnose a mapping from generated case IDs to unprompted ASR text."""
    return _report(hypotheses, {}, SHORT_CODES if short_codes else PROBES)


def _load(path):
    texts = {}
    for line in local.read(path, local.MIB).splitlines():
        obj = decode_request(line)
        if (not isinstance(obj, dict) or obj.keys() != {"id", "hypothesis"} or not isinstance(obj["id"], str)
                or obj["id"] in texts or not isinstance(obj["hypothesis"], str)):
            raise ValueError("invalid or duplicate transaction")
        texts[obj["id"]] = obj["hypothesis"]
    return texts


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. See --help.\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    jobs = parser.add_subparsers(dest="job", required=True)
    make = jobs.add_parser("generate", allow_abbrev=False)
    make.add_argument("--voice", default="a")
    make.add_argument("--stream", action="store_true")
    make.add_argument("--output", type=Path, required=True, help="new private directory")
    mix = jobs.add_parser("traffic", allow_abbrev=False, help="build a mixed English service workload")
    mix.add_argument("--voice", action="append", required=True, help="repeat for each registered voice")
    mix.add_argument("--output", type=Path, required=True)
    check = jobs.add_parser("score", allow_abbrev=False)
    check.add_argument("--asr", type=Path, required=True, help="local JSONL with id and hypothesis")
    check.add_argument("--output", type=Path, required=True, help="new private report file")
    for command in (make, check):
        command.add_argument("--short-codes", action="store_true", help="use the separate USSD listening set")
    args = parser.parse_args(argv)
    try:
        if args.job == "generate":
            result = generate(args.output, args.voice, stream=args.stream, short_codes=args.short_codes)
        elif args.job == "traffic":
            result = traffic(args.output, args.voice)
        else:
            result = score(_load(args.asr), short_codes=args.short_codes)
            with local.publish(args.output) as folder:
                local.write(folder, "result", _json(result))
            result.pop("rows")
        print(_json(result).decode().strip())
        return 0
    except (OSError, ValueError, TypeError, local.Failure):
        print("Check the transaction inputs and new local output path.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
