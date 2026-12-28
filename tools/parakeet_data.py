"""Build private Parakeet orders from FLEURS, LibriSpeech, AMI or Perle-ai.

Require existing local inputs unless --fetch is explicitly requested. The cache
and output must be outside the checkout. See docs/nvidia-speech.md.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
from importlib import metadata
import io
from itertools import chain
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from urllib.request import Request, urlopen
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import ami_meeting as ami, prepare_fleurs as fleurs, prepare_librispeech as libri

# A full TSV and the first 8 MiB of compressed audio (32 MiB for Greek test).
# Verify both before parsing any member. The order fixes prompt selection.
PREFIX = 8 << 20
FLEURS = {
    "en_us-dev": (213065, "7ba9053ebbca4bddeb8657269715fd8a4faa0db61f05cc273cd1a7ab99837576"),
    "es_419-dev": (261638, "ea904f12182c883cd84db418fae555126952496ecea105ea577a5400a9198b38"),
    "fr_fr-dev": (180518, "05af005e599fd7be1ca2c56cb6b9298d67f5bdc34b4d4f0c9a4d3e994428e404"),
    "de_de-dev": (221691, "2439be88dee45cb9ec7c795f15b8f8c3e36496e396560eb16c7bab4a01e3b669"),
    "it_it-dev": (242066, "58bf7aed11b9bcf991eac68cb019f2218ce7f5a3861825fd112ece69f574b5d5"),
    "uk_ua-dev": (280745, "61e32fe7980703205a04eaaaae0e5f92a4cdec500ce8a3e961aaeff5cd2e681e"),
    "el_gr-dev": (270544, "c96db2c0c027ac0ebe1175f52bec3bba65649d313db48381e099cd0ba5b5d903"),
    "pt_br-dev": (225324, "666e8c71fb6296854c50ef1188d6fded8f3cfaa5058e972dad279ba4f1e9b0cd"),
    "en_us-test": (367864, "808fdfc77dcccd9a64eac3b8d41ed9a1fa569848375e420bf939bded5e489b60"),
    "es_419-test": (599882, "c94286b01498f7871d604742ee9a103038ae81b44db150dced009f233fdbb1ba"),
    "fr_fr-test": (456972, "a0fc9909923724f54ed4d083807d9d9201e103777f7b884ebf5b2f0be5afe45f"),
    "de_de-test": (559542, "09999f4bac07d6845e6fc9df88fc343bb6946327cc50e58112021ea586c7acb3"),
    "it_it-test": (561609, "03c38ba2b9d15359f3d2fb0d543ab3bdf028570a8eb9ce6cbf83ba7236d1cdb6"),
    "uk_ua-test": (667425, "4186f5b726fcc66211548e67b34e8107b4de1bb53c8daa4353625d458fc91f49"),
    "el_gr-test": (667945, "366232c16f711ba61cdda0c6e0a1f1306e74d69a49a1899ce5b1e1debedbb9a0"),
    "pt_br-test": (563257, "c1560c534e4f6913ddf7d93170049c58f3248fa1566a86da9969c4f466ab77ec"),
    "bg_bg-test": (606008, "58c684c0ebc40a96983aac87c92a0fdfccd51be9c3fc3170f3d5128e8b5f5986"),
    "hr_hr-test": (508215, "911a95d7656624727be3c23b94bed773d527fa9add43e5730369d91aacb4be7d"),
    "cs_cz-test": (419940, "f1b3c1041886b0353b023866c008bdccd50aaa9441e520c5f640715322e4b4d6"),
    "da_dk-test": (542644, "aa905008ac10ea6182241a0dba5b730f897706a43a78ee0d3b480bdb6feadaa6"),
    "nl_nl-test": (227402, "5db735e17a2a36bcb0160688b6321fefbd08dd9d338b7dbac6737c5dea0bab39"),
    "et_ee-test": (498848, "0890906697010aeb005610668f3fcf9defe0f0fff740832074d10a0d91a55067"),
    "fi_fi-test": (559353, "0253d8766140cde7bef9f3797ce1e7f12ae9ec5dc19846366167d7d3c18353ab"),
    "hu_hu-test": (561505, "b410b8446479f0687bd3fed6bebe76541d83839445f555eeb55483a0def7c0fc"),
    "lv_lv-test": (503480, "ff424f36d26c47952a297bc47da67e331bddd8ec2f645c6fdcead4416096cb6e"),
    "lt_lt-test": (576213, "232a26ebc16992d766a3149d371a85dfe1c662e323a2699e0c29fad3f941f860"),
    "mt_mt-test": (590895, "03ab6273611c78dc877a0571ee226df7599847602731bd1c8684cb6123dc3672"),
    "pl_pl-test": (455535, "8b45d1a52d3f283f208fddf39124dd46b1ba04e117b858ccacec395ca4bb5797"),
    "ro_ro-test": (568389, "2bf204042554721c5ac3ef3e4eb51a04c4bc3b4ff2f33544e70244ee86432698"),
    "ru_ru-test": (735258, "242c9b9b5df0a743e9641f51f67e47ec0e0679f6016dbb6a5140d79376e312df"),
    "sk_sk-test": (465458, "34532ca70288d611f14e97d84017ded4ee027e1d2b1e539479a81d63d9247f45"),
    "sl_si-test": (464628, "c808dfbff61c2082dbf1fd052220b4491ebb058b81bf87f31a739460127f4fa5"),
    "sv_se-test": (437092, "42ba61f9463490865b9a8a75bf8d15f823ca0b3d370570d3c38773d75caa3f0b"),
}
# Holdout only. These longer prefixes include the pinned test data above.
HOLDOUT_PREFIX = {
    "en_us-test": "d83e37f2b1bfec0791080ed3d3e55b78b570890f96ae63f4268b228cc9ea3d8a",
    "es_419-test": "bb97b111d436a11b1a94fe8d9c2f78944b474aacefefb840a980cc2957d3fdb2",
    "fr_fr-test": "518c8ace53b02179c5262f65341fff2c2be5c77f8659ccb38a651ad8e80cc272",
    "de_de-test": "1bb6ac2cc8f06189c8592040761be9783d3f9c9646d575c1208bb11a3d2ce5a7",
    "it_it-test": "7102e08e578a4f23f9d7a27c21bbe11b9fe5aed9e11d75cd9044b1ef5eb942f0",
    "uk_ua-test": "d906f08e98e5ff66dde9363461c402123ebbb47bf4d8ca5fb7e3c8f0afd314ef",
    "el_gr-test": "f3c609f89e527777b572647075520a0dd1840bad59e37601b33268ca5823fb24",
    "pt_br-test": "64b253331a72a40b88ac06ef7e6c8e2a9a32d13902907fda8464d09d679d1749",
    "bg_bg-test": "f00014a1f51c58906c9dec0c63bbd835a294a91cfeb6d1238cf6ab2756497d44",
    "hr_hr-test": "6ade1c8529612301b130b7ed452e78ac7ba96158069547539ef7f53368d6bd8d",
    "cs_cz-test": "8e572331ffdeef6089edf441310bf7183def5198b59a199cce46c663e9cef7c7",
    "da_dk-test": "09f0650af93a923ab5cf26e7f0597b4d809f335ddbc27c7fe88735cbc1d5d5fd",
    "nl_nl-test": "ec49a8447d47cff06ca3bfc9de2485ad59fc276ec5a11de0742472ca27460e4e",
    "et_ee-test": "e170e2d9e50124cc32d9bf5ed8e3c52d06d7ace9dbabeed0297fc7c23c87fb75",
    "fi_fi-test": "dc75f320d50c69f017fd4797d4ad8121a5e91b582608fa206f3e39a88e6b0d69",
    "hu_hu-test": "7f352b0eef0937f6179deaa2e66f897989f3dcb0c7ca78a92bc5b1c1d49bc8dd",
    "lv_lv-test": "9e8151b737bd735da74ee5f6c250adcfe59ebdcca40a577282e22215a15be942",
    "lt_lt-test": "7ac58fd9dc5769f3059680625fd1d2c70cf6cc9f34ca8c8498d041988e1af860",
    "mt_mt-test": "9e45f1a05854cf984386b6a35b77ae34338c19594e813ff22d111821b8abcfc9",
    "pl_pl-test": "b8b40fe22fd55bce8a703dda9ba0266e3e25e9778425bc7eab81ae984466c2e7",
    "ro_ro-test": "e4871948914dc4edad3a6c7b49871cc89ecc34dfa9217ab6850fcb7519bb00b7",
    "ru_ru-test": "c5f7772e455b935f9214f5e741cb1d55d853a7a46f50d4f44b963eecf2210cdb",
    "sk_sk-test": "394606bde30e98160bd261cbe9a07ce494cb67109f55862aea5899cd1b684383",
    "sl_si-test": "005aae9bc02ea44f6b04a55b80edefb7cb16f11623cfa80ba6cdf38115e8b635",
    "sv_se-test": "e14da16fa64b33274baf3839fbd25505ada327079f4201ad50a66c63709f6bb6",
}
AMI_BYTES = {ami.WAV: 68566744, ami.ZIP: 22887865}


def read_asset(cache, name, url, size, fetch, *, prefix=False, materialize=True):
    """Return bytes only from the named local input or the fixed release URL."""
    path = cache / name
    if path.is_symlink():
        raise ValueError("symlinked asset")
    if path.exists():
        if not path.is_file() or path.stat().st_size < size or (not prefix and path.stat().st_size != size):
            raise ValueError("wrong size for " + name)
        if materialize:
            with path.open("rb") as f:
                return f.read(size)
        return
    if not fetch:
        raise ValueError(f"supply {name} or request --fetch")
    # A failed transfer must not occupy the name of a complete local input.
    # Publish atomically without replacing a concurrent writer's file.
    with NamedTemporaryFile(dir=path.parent, prefix=".part-") as f:
        start, retries = 0, 0
        while start < size:
            end = min(size, start + (4 << 20)) - 1
            req = Request(url, headers={"Range": f"bytes={start}-{end}"})
            try:
                with urlopen(req, timeout=90) as resp:
                    expected = f"bytes {start}-{end}/"
                    if not resp.headers.get("Content-Range", "").startswith(expected):
                        raise ValueError("expected an HTTP byte range for " + name)
                    data = resp.read(end - start + 2)
                if not 0 < len(data) <= end - start + 1:
                    raise OSError("incomplete byte range for " + name)
            except OSError:
                if retries == 3:
                    raise
                retries += 1
                time.sleep(retries)
                continue
            f.write(data)
            start += len(data)
            retries = 0
        f.flush()
        os.link(f.name, path)
    if materialize:
        return path.read_bytes()


def write_wave(path, pcm):
    with path.open("xb") as f, wave.open(f, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        audio.writeframes(pcm)


def fleurs_rows(cache, output, key, count, seen, fetch, *, suffix="", extended=False):
    locale, split = key.split("-")
    lang = locale.split("_")[0]
    size, pin = FLEURS[key]
    base = f"{fleurs.ORIGIN}/resolve/{fleurs.REVISION}/data/{locale}/"
    table = read_asset(cache, key + ".tsv", base + split + ".tsv", size, fetch)
    limit = 32 << 20 if key == "el_gr-test" else PREFIX
    name = key + ".tar.gz"
    if extended:
        pin = HOLDOUT_PREFIX[key]
        limit = 48 << 20 if key == "el_gr-test" else 24 << 20
        name = key + "-extended.tar.gz"
    data = read_asset(cache, name, base + "audio/" + split + ".tar.gz", limit, fetch, prefix=True)
    if sha256(table + data).hexdigest() != pin:
        raise ValueError("FLEURS table or audio prefix changed for " + key)
    rows = {}
    for line in table.decode("utf-8").splitlines():
        prompt, name, _, text, _, n, _ = line.split("\t")
        rows[name] = (prompt, text, int(n))
    selected = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            prompt, text, n = rows[Path(item.name).name]
            if prompt in seen or not 0 < n <= 480000:
                continue
            pcm, _ = fleurs.decode_pcm({"bytes": archive.extractfile(item).read()}, n)
            seen.add(prompt)
            rid = f"fleurs-{split}-{lang}{suffix}-{len(selected)+1:02d}"
            write_wave(output / (rid + ".wav"), pcm)
            selected.append(dict(request_id=rid, language=lang, path=rid+".wav", source="fleurs-"+split,
                                 cluster="fleurs-prompt-"+prompt, reference=text))
            if len(selected) == count:
                return selected
    raise ValueError("insufficient FLEURS prefix for " + key)


def language_switch(output, left, right):
    """A synthetic boundary between independent real clips, with 250 ms silence."""
    def read(row):
        with wave.open(str(output / row["path"])) as audio:
            return audio.readframes(audio.getnframes())

    lang = left["language"] + "+" + right["language"]
    rid = "switch-" + lang
    write_wave(output / (rid+".wav"), read(left) + bytes(8000) + read(right))
    return dict(request_id=rid, language=lang, path=rid+".wav", source="fleurs-splice", cluster=rid,
                reference=left["reference"]+" "+right["reference"])


def joined(output, subdir, order, refs, source):
    def rows(name):
        return [json.loads(line) for line in (output/subdir/name).read_text(encoding="utf-8").splitlines()]

    result = []
    for request, ref in zip(rows(order), rows(refs), strict=True):
        if request["request_id"] != ref["request_id"]:
            raise ValueError("unpaired reference")
        result.append(dict(request | ref, source=source, path=subdir+"/"+request["path"]))
    return result


def prepare(cache, output, fetch=False, *, keep_sources=False):
    output.mkdir(parents=True, mode=0o700)
    files = {}

    def save(name, rows):
        path = output / (name + ".jsonl")
        with path.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False)+"\n")
        files[path.name] = dict(count=len(rows), sha256=libri.digest(path))

    # Validate the smaller meeting source first. A transient outage there
    # should not discard a gigabyte of freshly downloaded speech data.
    for name, url in ami.URLS.items():
        read_asset(cache, name, url, AMI_BYTES[name], fetch, materialize=False)
    ami.prepare(cache, output / "ami")
    save("long", joined(output, "ami", "order.jsonl", "refs.jsonl", "ami-meeting"))

    used = set()
    dev, test = [], []
    # Release temporary sources between groups unless an explicit cache was requested.
    def workspace():
        return TemporaryDirectory(dir=cache) if fetch and not keep_sources else nullcontext(cache)

    with workspace() as src:
        for key in FLEURS:
            if key.endswith("-dev"):
                dev.append(fleurs_rows(Path(src), output, key, 5, used, fetch))
            else:
                test.append(fleurs_rows(Path(src), output, key, 4, used, fetch))
        extra = fleurs_rows(Path(src), output, "el_gr-test", 24, used, fetch, suffix="-extra")
        save("el-extra", extra)
    smoke, cal1, cal2, left, right = zip(*dev, strict=True)
    save("smoke", smoke)
    save("cal", cal1 + cal2)
    save("switch", [language_switch(output, r, right[(i+1) % len(right)]) for i, r in enumerate(left)])
    panel = list(chain.from_iterable(zip(*test, strict=True)))
    save("panel", panel[:len(test)])
    save("fleurs", panel)
    save("el", [r for r in panel if r["language"] == "el"])

    (output / "libri").mkdir()
    state = libri.Cohorts()
    evaluation = list(panel)
    probe = [r for r in panel if r["language"] == "en"][:2]
    for split in ("clean", "other"):
        prefix, size, _ = libri.PINS[split]
        url = f"{libri.ORIGIN}/resolve/{libri.REVISION}/{prefix}/0000.parquet"
        with workspace() as src:
            read_asset(Path(src), split + ".parquet", url, size, fetch, materialize=False)
            libri.prepare(Path(src), output / "libri", split, state, limit=1)
        rows = joined(output, "libri", split+".jsonl", split+"-refs.jsonl", "libri-"+split)
        save("libri-"+split, rows)
        evaluation += rows
        probe.extend(rows[:3])
    save("probe-en", probe)
    save("eval", evaluation)
    save("en", [row for row in evaluation if row["language"] == "en"])

    write_provenance(output, files)
    return files


def write_provenance(output, files):
    info = dict(
        license="https://creativecommons.org/licenses/by/4.0/",
        fleurs=dict(origin=fleurs.ORIGIN, revision=fleurs.REVISION, authors="FLEURS, Conneau et al. (2022)",
                    selection="Archive order, <=30 s, first reading per prompt across languages. "
                              "5 dev per selected locale, 4 test per locale, 24 additional Greek test prompts. "
                              "TSV transcription column.",
                    changes="Round-to-even and saturate to mono PCM16. switch joins two dev clips with 250 ms silence."),
        libri=dict(origin=libri.ORIGIN, revision=libri.REVISION, authors="LibriSpeech, Panayotov et al. (2015)",
                   selection="One eligible test reading per speaker in each subset with " + libri.SEED,
                   changes="Lossless FLAC conversion to mono PCM16."),
        ami="See ami/provenance.json for the AMI Consortium attributions and excerpt bounds.",
        packages={k: metadata.version(k) for k in ("numpy", "soundfile", "pyarrow")}, files=files)
    (output / "provenance.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


ARRAY = "EN2002a.Array1-01.wav"
ARRAY_PREFIX = 16 << 20
ARRAY_PIN = "a6af2e6a6b591fcbc610c25c5fd2f3fcfda79229ec59fd264915dd0d3c5b15e4"


def meeting_pairs(cache, output, fetch=False):
    """A separate same-conversation stress test. The first two near clips also occur in long."""
    output.mkdir(parents=True, mode=0o700)
    for name, url in ami.URLS.items():
        read_asset(cache, name, url, AMI_BYTES[name], fetch, materialize=False)
        if ami.digest(cache/name) != ami.PINS[name]:
            raise ValueError("changed AMI source " + name)
    url = ami.URLS[ami.WAV].replace(ami.WAV, ARRAY)
    prefix = read_asset(cache, ARRAY, url, ARRAY_PREFIX, fetch, prefix=True)
    if sha256(prefix).hexdigest() != ARRAY_PIN:
        raise ValueError("changed AMI array source prefix")
    events = list(ami.timeline(cache/ami.ZIP))
    spans = [(16*a, 16*b) for a, b in ami.EXCERPTS] + [(5129120, 7908400)]
    attribution = dict(
        authors="AMI Consortium, AMI Meeting Corpus EN2002a. Manual annotations built by Jonathan Kilgour.",
        license="https://creativecommons.org/licenses/by/4.0/", origin=ami.SOURCE+"corpus/",
        sha256=ami.PINS, urls=ami.URLS | {ARRAY: url},
        array_prefix=dict(bytes=ARRAY_PREFIX, sha256=ARRAY_PIN),
        changes="Synchronous mono excerpts. Onset-ordered annotated words with automatic timings.",
        excerpts=[])
    files = {}
    with wave.open(str(cache/ami.WAV)) as near, wave.open(io.BytesIO(prefix)) as far:
        for source, channel in (("headset", near), ("array", far)):
            if channel.getparams()[:3] != (1, 2, 16000) or channel.getcomptype() != "NONE":
                raise ValueError("unexpected AMI channel format")
            labels = output / (source+".jsonl")
            with labels.open("x", encoding="utf-8") as f:
                for index, (start, stop) in enumerate(spans):
                    text, meta = ami.reference(events, start, stop)
                    channel.setpos(start)
                    pcm = channel.readframes(stop-start)
                    if len(pcm) != 2 * (stop-start):
                        raise ValueError("short AMI channel")
                    rid = f"ami-{source}-{index}"
                    name = rid + ".wav"
                    write_wave(output/name, pcm)
                    attribution["excerpts"].append(dict(request_id=rid, start_sample=start, end_sample=stop,
                                                        pcm_sha256=sha256(pcm).hexdigest(), **meta))
                    row = dict(request_id=rid, language="en", path=name, source="ami-"+source,
                               reference=text, cluster="EN2002a")
                    f.write(json.dumps(row, sort_keys=True, ensure_ascii=False)+"\n")
            files[labels.name] = dict(count=len(spans), sha256=ami.digest(labels))
    if any(ami.digest(cache/name) != pin for name, pin in ami.PINS.items()):
        raise ValueError("changed AMI input during extraction")
    with (output/"provenance.json").open("x", encoding="utf-8") as f:
        json.dump(dict(attribution, files=files), f, sort_keys=True, indent=2)
        f.write("\n")
    return files


MIXED_BASE = "https://huggingface.co/datasets/Perle-ai/ASR_Code_Switch"
MIXED_REVISION = "1cc5950241e02500c43e39e8f37cce93c2dca5fb"
MIXED_META = (1279615, "6063ad6a34a5265be2d752a8efd2f0eaa6721fa9396c065712301a4f85ba048f")
# First 16 German-English human recordings in metadata order. LFS size and SHA-256.
MIXED_AUDIO = (
    (417672, "6eedb355f674e0747e37b061ea321e8f362bf99c216e1e7e470bc0531ccf6361"),
    (346632, "aa1290f1b95f30fb36e667a506ab5e3f810bed6adbb29eee6a900c8072c5430c"),
    (312072, "9548a0e1779cac17736ab5569e1bf713eba829253a41874b01e23eae5082922b"),
    (245832, "48649436d89711f1d9635ec6b7af7fe538fe77dbc882aa3572643f8b6a45ac28"),
    (312072, "4cdde252c70221c8a6f8903d4c8bd985914aba4c938a47ae58ff7c49ad8ff3d5"),
    (298632, "7ebc0f019a35b809139cc0b3f4e428fb2231fcf13500823f3f07ef9f57308cef"),
    (490632, "56ed229de05b51a51eca5c52874bec068b7d90e585203e5d087606fc3a47c4b8"),
    (279432, "9db0d7ab61011d3c595fa174dd389d6678b156183e69e7e8f7cc78a7c8e84c09"),
    (302472, "07d8d88a7b3ad203aa3258c05896278766e6cbe624adb8ac85c321437b182660"),
    (388872, "1b67b033567db8114eddcede6ca8c1e58e139f85429df6d266c7bb6cae8646df"),
    (365832, "4482483c15035975628a8e782750565a834b558d222270ae66ebe98e8acf4a00"),
    (326472, "1510a0fe0d91f1edf590be0016901e978667a4b670ae4d17d70767c45ddcb306"),
    (268872, "bfbb8959d7348edc071050243146161dd7f713b1ed30f75c4039dd8b692d450e"),
    (250632, "0b018cd0350b0269f3ad53d79e2029145433fe36de8268bfee34aaaaf449821c"),
    (341832, "c2b3e709481755b24d93e8c1386b6f7ffb72d2fa19927d4e319a7bde93d02155"),
    (322632, "8c99f58c466254f1b358076663955c6289cf9d358f373d6151155c5d08d478e3"),
)


def german_english(cache, output, fetch=False):
    """Challenging, read code switches within a sentence, independent of the FLEURS joins."""
    import numpy as np
    import scipy
    from scipy.signal import resample_poly
    import soundfile as sf

    output.mkdir(parents=True, mode=0o700)
    url = f"{MIXED_BASE}/resolve/{MIXED_REVISION}/data/german_english/"
    table = read_asset(cache, "metadata.jsonl", url+"metadata.jsonl", MIXED_META[0], fetch)
    if sha256(table).hexdigest() != MIXED_META[1]:
        raise ValueError("changed German-English table")
    directory = cache/"audio"
    if fetch:
        directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink():
        raise ValueError("symlinked audio directory")
    records = table.decode().splitlines()[:len(MIXED_AUDIO)]
    clips = []
    manifest = output/"de-en.jsonl"
    with manifest.open("x", encoding="utf-8") as f:
        for i, (row, (size, pin)) in enumerate(zip(records, MIXED_AUDIO, strict=True), 1):
            example = json.loads(row)
            name = example["audio_file"]
            if Path(name).name != name or not name.endswith(".mp3") or example["iso_codes"] != ["de-DE", "en-US"]:
                raise ValueError("unexpected German-English metadata")
            data = read_asset(directory, name, url+"audio/"+name, size, fetch)
            if sha256(data).hexdigest() != pin:
                raise ValueError("changed German-English audio")
            values, rate = sf.read(io.BytesIO(data), dtype="float32")
            if rate != 48000 or values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError("unexpected German-English waveform")
            out = np.rint(resample_poly(values, 1, 3)*32768)
            pcm = out.clip(-32768, 32767).astype("<i2").tobytes()
            rid = f"perle-de-en-{i:02d}"
            path = rid+".wav"
            write_wave(output/path, pcm)
            # Speaker IDs are absent. Treat the entire source as one cluster.
            result = dict(request_id=rid, path=path, language="de+en", source="perle-read",
                          reference=example["transcript"], cluster="perle-de-en")
            f.write(json.dumps(result, sort_keys=True, ensure_ascii=False)+"\n")
            clips.append(dict(request_id=rid, original=name, sha256=pin, samples=len(out),
                              saturated=int(np.count_nonzero((out < -32768) | (out > 32767))),
                              pcm_sha256=sha256(pcm).hexdigest()))
    files = {manifest.name: dict(count=len(clips), sha256=ami.digest(manifest))}
    notes = dict(origin=MIXED_BASE, revision=MIXED_REVISION, license="MIT", metadata_sha256=MIXED_META[1],
                 authors="Perle-ai, Abdoli et al. (2026), https://arxiv.org/abs/2605.19069",
                 changes="First 16 rows. Mono float32 MP3 decode, scipy resample_poly by 1/3, round and clip PCM16.",
                 numpy=np.__version__, scipy=scipy.__version__, soundfile=sf.__version__,
                 libsndfile=sf.__libsndfile_version__, clips=clips, files=files)
    with (output/"provenance.json").open("x", encoding="utf-8") as f:
        json.dump(notes, f, sort_keys=True, indent=2)
        f.write("\n")
    return files


def calibration(cache, output, fetch=False):
    """Additional FLEURS dev-only calibration, never extra evaluation data."""
    output.mkdir(parents=True, mode=0o700)
    files, columns = {}, []

    def save(name, rows):
        path = output / (name + ".jsonl")
        with path.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False)+"\n")
        files[path.name] = dict(count=len(rows), clusters=len({r["cluster"] for r in rows}),
                                sha256=libri.digest(path))

    for key in FLEURS:
        if key.endswith("-dev"):
            count = 16 if key in ("en_us-dev", "el_gr-dev") else 8
            # Deliberately allow the same prompt in different languages in
            # this tuning pool. Keep the shared cluster for holdout checks.
            rows = fleurs_rows(cache, output, key, count, set(), fetch, suffix="-tune")
            if count == 16:
                save(rows[0]["language"] + "-16", rows)
            columns.append(rows[:8])
    save("mixed-64", list(chain.from_iterable(zip(*columns, strict=True))))
    info = dict(manifests=files, origin=fleurs.ORIGIN, revision=fleurs.REVISION,
                split="dev", license="CC-BY-4.0", authors="FLEURS, Conneau et al. (2022)",
                changes="Mono PCM16, round to even and saturate. First eligible prompts within each locale.",
                limitation="Overlaps other development manifests. Exclude by prompt and PCM from evaluation.")
    with (output/"provenance.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return files


def holdout(cache, output, fetch=False, *, exclude):
    """Build a second, disjoint order without reusing calibration or test prompts."""
    from tools import parakeet_bench as bench

    if not exclude:
        raise ValueError("supply the orders to exclude from the holdout")
    prior = [bench.freeze(path)[0] for path in exclude]
    seen = {row["cluster"].removeprefix("fleurs-prompt-") for order in prior for row in order
            if row["cluster"].startswith("fleurs-prompt-")}
    output.mkdir(parents=True, mode=0o700)
    columns = [fleurs_rows(cache, output, key, 6, seen, fetch, suffix="-holdout", extended=True)
               for key in FLEURS if key.endswith("-test")]
    rows = list(chain.from_iterable(zip(*columns, strict=True)))
    (output / "libri").mkdir()
    prefix, size, _ = libri.PINS["dev"]
    url = f"{libri.ORIGIN}/resolve/{libri.REVISION}/{prefix}/0000.parquet"
    read_asset(cache, "dev.parquet", url, size, fetch, materialize=False)
    # The general LibriSpeech helper also emits cal/tune aliases for dev.
    # Publish only the holdout audio here so none of it looks like tuning data.
    with TemporaryDirectory(dir=output) as work:
        libri.prepare(cache, Path(work), "dev", libri.Cohorts(), limit=1)
        for row in joined(output, Path(work).name, "dev.jsonl", "dev-refs.jsonl", "libri-dev"):
            path = output / row["path"]
            target = output / "libri" / path.name
            path.rename(target)
            rows.append(dict(row, path="libri/"+path.name))
    manifest = output / "holdout.jsonl"
    # Only publish the manifest once every exclusion has been checked.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output) as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False)+"\n")
        f.flush()
        frozen, _ = bench.freeze(Path(f.name))
        for order in prior:
            bench.disjoint(frozen, order)
        os.link(f.name, manifest)
    files = {manifest.name: dict(count=len(rows), sha256=libri.digest(manifest),
                                 samples=sum(r["samples"] for r in frozen))}
    info = dict(license="https://creativecommons.org/licenses/by/4.0/",
                fleurs=dict(origin=fleurs.ORIGIN, revision=fleurs.REVISION, authors="FLEURS, Conneau et al. (2022)",
                            selection="Six additional test prompts per locale, unique across locales and exclusions.",
                            changes="Round-to-even and saturate to mono PCM16. TSV transcription column."),
                libri=dict(origin=libri.ORIGIN, revision=libri.REVISION, authors="LibriSpeech, Panayotov et al. (2015)",
                           selection="One clean validation reading per reader with " + libri.SEED,
                           changes="Lossless FLAC conversion to mono PCM16."),
                excluded_orders=[bench.digest(order) for order in prior], files=files,
                order_sha256=bench.digest(frozen))
    with (output/"provenance.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--output", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--german-english", action="store_true", help="only prepare Perle-ai's read code switches")
    mode.add_argument("--calibration", action="store_true", help="only prepare dev-only tuning orders")
    mode.add_argument("--holdout", type=Path, nargs="+", metavar="EXCLUDE",
                      help="prepare a fresh FLEURS and LibriSpeech order disjoint from these manifests")
    mode.add_argument("--meeting-pairs", action="store_true",
                      help="only prepare synchronized AMI headset and array excerpts")
    p.add_argument("--source", type=Path, help="directory of local inputs, also keeps downloads with --fetch")
    p.add_argument("--fetch", action="store_true", help="download missing pinned public data, temporary by default")
    args = p.parse_args()
    if args.source is None and not args.fetch:
        p.error("supply --source or explicitly request --fetch")
    if args.source is not None and not args.source.is_dir():
        p.error("--source must be an existing directory")
    for path in (args.output, args.source):
        if path is not None and (path.is_symlink() or path.resolve().is_relative_to(ROOT)):
            p.error("keep source data and private orders outside the checkout")
    if args.output.exists():
        p.error("use a new output directory")
    os.umask(0o077)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        builder = (holdout if args.holdout else calibration if args.calibration else german_english if args.german_english
                   else meeting_pairs if args.meeting_pairs else prepare)
        options = {"keep_sources": args.source is not None} if builder is prepare else {}
        if args.holdout:
            options["exclude"] = args.holdout
        files = builder(args.source or Path(tmp), args.output, args.fetch, **options)
    print(json.dumps(files, sort_keys=True))


if __name__ == "__main__":
    main()
