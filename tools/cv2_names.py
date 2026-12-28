"""Paired English name and place probes for local listeners in Nigeria and Ghana."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cosyvoice2.pronunciation import load_lexicon
from models.cosyvoice2.requests import validate_request
from models.cosyvoice2.voice_pack import _name
from tools import cv2_listen as files
from tools.cv2_cases import _new_directory
from tools.cv2_west_africa import _lines

# Experimental spellings to contrast, never production defaults or phonetic labels.
PLACES = {
    "ng": {"Abuja": "Ah-boo-jah", "Lagos": "Lay-gos", "Kano": "Kah-noh", "Ibadan": "Ee-bah-dahn",
           "Port Harcourt": "Port Har-kort", "Enugu": "Eh-noo-goo", "Lekki": "Leh-kee", "Kaduna": "Kah-doo-nah"},
    "gh": {"Accra": "Ah-krah", "Tema": "Teh-mah", "Kumasi": "Koo-mah-see", "Tamale": "Tah-mah-leh",
           "Takoradi": "Tah-koh-rah-dee", "Koforidua": "Koh-foh-ree-doo-ah", "Osu": "Oh-soo", "Achimota": "Ah-chee-moh-tah"},
}
PEOPLE = {
    "ng": {"Chinedu": "Chee-neh-doo", "Amina": "Ah-mee-nah", "Ifeoma": "Ee-feh-oh-mah", "Oluwaseun": "Oh-loo-wah-shay-oon"},
    "gh": {"Ama": "Ah-mah", "Kwabena": "Kwah-beh-nah", "Adwoa": "Ah-dwoh-ah", "Osei": "Oh-say"},
}
FRAMES = (("Your parcel is in {}.", "We are on our way to {} today."),
          ("This message is for {}.", "Please ask {} to call me."))


def probes(market, lexicon=None):
    for region in ("ng", "gh") if market == "all" else (market,):
        names = PLACES[region] | PEOPLE[region]
        for position, location in enumerate(("final", "medial")):
            for index, (name, reading) in enumerate(names.items()):
                text = FRAMES[name in PEOPLE[region]][position]
                reference = text.format(name)
                if lexicon is not None:
                    reading = lexicon.apply(name)
                    if reading == name:
                        continue
                    if lexicon.apply(reference) != text.format(reading):
                        raise ValueError("only change the name within each sentence")
                yield dict(id=f"{region}-{index:02d}-{location}", region=region, name=name, reading=reading,
                           position=location, reference=reference, candidate=text.format(reading),
                           seed=1711 + 241*position + 4*index)


def prepare(output, voice, *, market="all", lexicon=None):
    _name(voice, set())
    selections = load_lexicon(lexicon) if lexicon is not None else None
    rows = list(probes(market, selections))
    if not rows:
        raise ValueError("no matching name in the selected market")
    orders, pairs = [], []
    for i, row in enumerate(rows):
        pairs.append(dict(id=row["id"], reference=row["reference"], language="en", unit="word",
                          baseline={"wav": f"audio/{i:06d}.wav"},
                          candidate={"wav": f"audio/{i+len(rows):06d}.wav"},
                          listen=dict(voice="v01", dialect=row["region"], mode="cross_lingual")))
    for field in ("reference", "candidate"):
        for row in rows:
            order = dict(text=row[field], voice=voice, mode="cross_lingual", stream=False,
                         seed=row["seed"], text_language="en")
            validate_request(order, [voice])
            orders.append(order)
    bundle = {"offline.jsonl": orders, "stream.jsonl": [dict(r, stream=True) for r in orders],
              "pairs.jsonl": pairs, "mapping.jsonl": rows,
              "hints.json": [{row["name"]: row["reading"] for row in rows}]}
    report = dict(schema="cv2-names-v1", market=market, pairs=len(pairs), orders=len(orders),
                  lexicon_sha256=selections.sha256 if selections else None, quality_approved=False, files={})
    with _new_directory(output) as root:
        for name, data in bundle.items():
            encoded = _lines(data)
            files.write(root, name, encoded)
            report["files"][name] = files.digest(encoded)
        files.write(root, "index.json", _lines([report]))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voice", required=True)
    p.add_argument("--market", choices=("ng", "gh", "all"), default="all")
    p.add_argument("--lexicon", type=Path, help="use only the matching entries from a private spelling file")
    args = p.parse_args()
    try:
        report = prepare(args.output, args.voice, market=args.market, lexicon=args.lexicon)
    except (OSError, ValueError, files.Failure) as exc:
        p.error(str(exc) if isinstance(exc, ValueError) else "Check output path and private lexicon.")
    print(_lines([report]).decode(), end="")


if __name__ == "__main__":
    main()
