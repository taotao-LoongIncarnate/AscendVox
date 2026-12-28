"""Generate a tiny, local Whisper network with deterministic test output.

Only artificial features and seeded parameters are used. The encoder and the
decoder (including their incremental caches) are actual Transformers modules.
The fixed output is a routing and termination oracle, never an ASR quality test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import wave


def write(directory, name, obj):
    (directory / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def tokenizer_at(directory, english, mels):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    # GPT-2's byte sequence followed by synthetic, unique BPE placeholders.
    chars = [chr(i) for i in range(33, 127)] + [chr(i) for i in range(161, 173)] + [
        chr(i) for i in range(174, 256)]
    chars.extend(chr(i) for i in range(256, 256 + 256 - len(chars)))
    eos = 50256 if english else 50257
    base = chars + [f"w{i:05}" for i in range(len(chars), eos)]
    base[400] = "Ġtest"
    tokenizer = Tokenizer(models.BPE(vocab={k: i for i, k in enumerate(base)}, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    langs = ["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ha"]
    # Maintain standard Whisper positions even for synthetic weights.
    langs += ["q" + chr(97 + i // 26) + chr(97 + i % 26)
              for i in range((100 if mels == 128 else 99) - len(langs))]
    controls = ["endoftext", "startoftranscript", *langs, "translate", "transcribe",
                "startoflm", "startofprev", "nocaptions" if english else "nospeech", "notimestamps"]
    tokenizer.add_special_tokens([f"<|{name}|>" for name in controls])
    tokenizer.add_tokens([f"<|{i // 50}.{2 * (i % 50):02d}|>" for i in range(1501)])
    tokenizer.save(str(directory / "tokenizer.json"))
    write(directory, "tokenizer_config.json", dict(
        tokenizer_class="WhisperTokenizer", bos_token="<|endoftext|>",
        eos_token="<|endoftext|>", pad_token="<|endoftext|>"))
    return tokenizer.get_vocab(), langs


def checkpoint(directory, *, english=False, mels=80, width=64, encoder=2, decoder=1,
               seed=7, dtype="float16", shard=False, tied=True):
    import torch
    from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    vocab, langs = tokenizer_at(directory, english, mels)
    eos = vocab["<|endoftext|>"]
    sot = vocab["<|startoftranscript|>"]
    no_time = vocab["<|notimestamps|>"]
    cfg = WhisperConfig(
        vocab_size=len(vocab), num_mel_bins=mels, d_model=width,
        encoder_layers=encoder, decoder_layers=decoder,
        encoder_attention_heads=width // 64, decoder_attention_heads=width // 64,
        encoder_ffn_dim=4 * width, decoder_ffn_dim=4 * width, tie_word_embeddings=tied,
        pad_token_id=eos, bos_token_id=eos, eos_token_id=eos, decoder_start_token_id=sot,
        begin_suppress_tokens=[220, eos], suppress_tokens=[],
    )
    model = WhisperForConditionalGeneration(cfg).eval()
    # Strong, orthogonal output directions at known positions. Leave the
    # entire attention and audio path active, including cross-attention.
    with torch.no_grad():
        states = torch.linalg.qr(torch.randn(width, 3), mode="reduced").Q.T
        for token, direction in zip((vocab["<|en|>"], 400, eos), states):
            model.proj_out.weight[token].copy_(direction * 3)
        position = model.model.decoder.embed_positions.weight
        position.copy_(states[2].expand_as(position) * 15)
        if not english:
            position[0].copy_(states[0] * 15)
        position[1 if english else 3].copy_(states[1] * 15)
    model.to(getattr(torch, dtype))
    model.save_pretrained(directory, safe_serialization=True,
                          max_shard_size="6MB" if shard else "5GB")
    WhisperFeatureExtractor(feature_size=mels).save_pretrained(directory)
    generation = dict(bos_token_id=eos, eos_token_id=eos, pad_token_id=eos,
                      decoder_start_token_id=sot, no_timestamps_token_id=no_time,
                      prev_sot_token_id=vocab["<|startofprev|>"], alignment_heads=[[0, 0]],
                      is_multilingual=not english, begin_suppress_tokens=[220, eos], suppress_tokens=[])
    if english:
        generation["forced_decoder_ids"] = [[1, no_time]]
    else:
        generation["task_to_id"] = {k: vocab[f"<|{k}|>"] for k in ("transcribe", "translate")}
        generation["lang_to_id"] = {f"<|{k}|>": vocab[f"<|{k}|>"] for k in langs}
    write(directory, "generation_config.json", generation)


def audio_at(root, count=4):
    import numpy as np
    root.mkdir(exist_ok=False, parents=True)
    order = root / "order.jsonl"
    with order.open("x", encoding="utf8") as file:
        for i in range(count):
            samples = 16000 + 111 * i
            noise = np.random.default_rng(71 + i).integers(-3000, 3000, samples, dtype="<i2")
            path = root / f"sample-{i}.wav"
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                out.writeframes(noise.tobytes())
            print(json.dumps(dict(request_id=f"sample{i}", language="en", path=path.name)), file=file)
    return order


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tiny", action="store_true", help="use the full 384 × 4 + 4 Tiny geometry")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    dims = dict(width=384, encoder=4, decoder=4) if args.tiny else {}
    for en in (False, True):
        checkpoint(args.output / ("english" if en else "multi"), english=en, **dims)
    audio_at(args.output / "audio")
