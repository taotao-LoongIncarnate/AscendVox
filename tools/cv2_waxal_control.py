"""Prepare optional West African WAXAL recordings locally, only for ASR controls."""
from hashlib import file_digest
import io
from urllib.request import urlopen
import wave

# Test partitions in google/WaxalNLP. Index ID and split membership come
# from the reviewed v3 manifests, not the storage order in these files.
SHARDS = {
    "hau": ("hau-test-00000.parquet", 80305353, "ac327ec2e41d470765c74d9f1824de554118b2ae47e47a8db6f8d71eaf1b07df"),
    "ibo": ("ibo-test-00000.parquet", 114178236, "6ebbaab9764a53588f033d6393dbc64286529c6e9bcb03b203ae8537711b8174"),
    "pcm": ("test-00000-of-00001.parquet", 79109017, "b9500ee60985dece31ed070a443a02ae6929ea1782b4a5950782284a82546ac2"),
    "yor": ("yor-test-00000.parquet", 90028122, "c69668ba0fe09ba3e886c2a1c24de9e1667f6e8c306a55840f9f808f77664fb1"),
    "twi": ("twi-test-00000.parquet", 57456874, "ed1d3e9a8d6233d1d4f4c753600d971f09c9ce489e30573bf9d91e6e60745123"),
    "fat": ("fat-test-00000.parquet", 58399777, "dbd810b7f88efce0f25e5120cd2a36859cc4bd58a930ae27d7e7bdc479160e9e"),
    "ewe0": ("ewe-test-00000.parquet", 162721232, "576e5220e905942edad5f4cc5fde807e1e03bdf01b0f080682e6f87dad28e5b0"),
    "ewe1": ("ewe-test-00001.parquet", 177607378, "b97e43c71b886859b112a116e016fa6bd08cb16fb1ef7aebd45a8855b79a1284"),
    "ewe2": ("ewe-test-00002.parquet", 175570151, "116a3839f32ce042dda813ad71f804aacb93b689d294b2fd37e01226a5ddf80a"),
    "ewe3": ("ewe-test-00003.parquet", 181960636, "0a164390f712992e690caf2e2678adfbd72f9da593f65fae2fc4092e23142870"),
    "ewe4": ("ewe-test-00004.parquet", 185555038, "8c9c8965972d42594608c0cfdde34415e3c1734170e3cc731dc107fdf81b2f13"),
    "ewe5": ("ewe-test-00005.parquet", 48510866, "62d4c7e3a4252e11b504a1b654fb0c6380becabab16dafdde1ef813b1a7ee494"),
}


def shards(lang):
    return ["ewe" + str(i) for i in range(6)] if lang == "ewe" else [lang]


def _shard(folder, base, lang, part, fetch):
    name, size, pin = SHARDS[part]
    return recording_shard(folder, part, f"{base}/{lang}/{name}", size, pin, fetch)


def recording_shard(folder, part, url, size, pin, fetch):
    from tempfile import TemporaryFile
    path = folder / (part + ".parquet")
    if fetch and not path.exists():
        from shutil import copyfileobj
        folder.mkdir(mode=0o700, exist_ok=True)
        with TemporaryFile(dir=folder) as partial:
            with urlopen(url, timeout=60) as src:
                copyfileobj(src, partial)
            partial.seek(0)
            if file_digest(partial, "sha256").hexdigest() != pin:
                raise ValueError("recording shard checksum mismatch")
            partial.seek(0)
            with path.open("xb") as dst:
                copyfileobj(partial, dst)
    if path.is_file() and not path.is_symlink() and path.stat().st_size == size:
        with path.open("rb") as src:
            if file_digest(src, "sha256").hexdigest() == pin:
                return path
    raise ValueError("missing or changed recording shard " + part)


def _wave(raw, rate, dc, start, end, duration):
    import soundfile
    import torch
    from torchaudio.functional import resample

    samples, source_rate = soundfile.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = torch.from_numpy(samples).mean(dim=1)
    # The v3 offsets use the manifest's sample rate, not the encoded MP3 rate.
    if source_rate != rate:
        x = resample(x, source_rate, rate)
    if dc:
        x = x - x.mean()
    if start is not None and end is not None:
        x = x[start:end]
    if not x.numel() or abs(x.numel()/rate - duration) > .05:
        raise ValueError("unexpected control duration")
    pcm = resample(x, rate, 24000).mul(32768).round().clamp(-32768, 32767)
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", ""))
        f.writeframes(pcm.numpy().astype("<i2").tobytes())
    return out.getvalue()


def controls(cache, tasks, *, base, fetch, groups):
    """Yield one WAV per matching order. The generator sees only its text."""
    import duckdb
    import torch
    torch.set_num_threads(1)
    for group in groups:
        lang = group[3:]
        chosen = {r["source_id"]: r for r in tasks if r["group"] == group}
        if not chosen:
            continue
        audio = [_shard(cache / "waxnatural", base, lang, part, fetch) for part in shards(lang)]
        index = cache / (lang + ".parquet")
        with duckdb.connect(config={"threads": 1}) as db:
            rows = db.execute(
                "SELECT id, a.audio.bytes, m.sample_rate, m.dc_offset_removed, "
                "m.trim_start_sample, m.trim_end_sample, m.duration_s "
                "FROM read_parquet(?) a JOIN read_parquet(?) m USING (id) "
                "WHERE m.v3_split='test' AND id IN (SELECT unnest(?))",
                [list(map(str, audio)), str(index), list(chosen)],
            ).fetchall()
        aligned = {k: data for k, *data in rows}
        if aligned.keys() != chosen.keys() or len(rows) != len(chosen):
            raise ValueError("missing or duplicate WAXAL control ID")
        for key, job in chosen.items():
            yield job, _wave(*aligned[key])
