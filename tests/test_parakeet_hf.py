"""Independent local Transformers fixtures. No Hub, remote code, model files or device required."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i + 2]
sys.path.insert(0, str(ROOT))


def _example(torch, kind, *, causal=False, prompts=False, classes=6, layers=1):
    """A tiny, independent Transformers namespace, including both subsamplers."""
    enc = dict(model_type="nemotron_asr_streaming_encoder" if causal else "parakeet_encoder",
               hidden_size=8, num_hidden_layers=layers, intermediate_size=16, num_attention_heads=2,
               num_key_value_heads=2, num_mel_bins=8, attention_bias=not causal, subsampling_factor=4,
               subsampling_conv_channels=3, scale_input=not causal, conv_kernel_size=3)
    processor = dict(feature_extractor_type=("NemotronAsrStreaming" if causal else "Parakeet") + "FeatureExtractor",
                     feature_size=8, hop_length=16, win_length=40, n_fft=64, sampling_rate=16000, preemphasis=.97)
    h = dict(model_type="parakeet_" + kind, vocab_size=classes + 1, encoder_config=enc)
    vocab = {v: i for i, v in enumerate(("<unk>", "▁a", "b", "▁", ",", "<hi-IN>"))}
    vocab.update({f"custom{i}": i for i in range(len(vocab), classes)})
    added = [dict(content="<unk>", id=0), dict(content="<pad>" if causal or kind == "ctc" else "<blank>", id=classes)]
    tok = dict(model=dict(type="BPE", vocab=vocab, unk_token="<unk>", byte_fallback=True),
               decoder=dict(type="Metaspace", replacement="▁", prepend_scheme="always"), added_tokens=added)
    files = {"config.json": h, "tokenizer.json": tok}
    durations = [0, 1, 4] if kind == "tdt" else []
    if kind == "ctc":
        h.update(pad_token_id=classes)
        files.update({"preprocessor_config.json": processor, "vocab.json": vocab.copy()})
    else:
        h.update(blank_token_id=classes, decoder_hidden_size=4, num_decoder_layers=1, max_symbols_per_step=3,
                 durations=durations, hidden_act="relu")
        proc = files["processor_config.json"] = dict(feature_extractor=processor)
        files["generation_config.json"] = dict(decoder_start_token_id=classes)
        if causal:
            h.update(model_type="nemotron_asr_streaming")
            added.append(dict(content="<blank>", id=classes + 1))
            enc.update(sliding_window=5, supported_num_lookahead_tokens=[0, 1], default_num_lookahead_tokens=1,
                       convolution_bias=False)
        if prompts:
            h.update(model_type="nemotron3_5_asr", num_prompts=3, default_prompt_id=1, prompt_intermediate_size=16)
            proc.update(num_prompts=3, prompt_dictionary={"auto": 1, "hi-IN": 2})

    state = {}
    rng = torch.Generator().manual_seed(513)

    def weight(name, shape):
        state[name] = torch.randn(shape, generator=rng) * .1

    def layer(name, *shape, bias=True):
        weight(name + ".weight", shape)
        if bias:
            weight(name + ".bias", (shape[0],))

    sub = "encoder.subsampling."
    layer(sub + ("conv_in" if causal else "layers.0"), 3, 1, 3, 3)
    layer(sub + ("layers.0.depthwise_conv" if causal else "layers.2"), 3, 1, 3, 3)
    layer(sub + ("layers.0.pointwise_conv" if causal else "layers.3"), 3, 3, 1, 1)
    layer(sub + "linear", 8, 9 if causal else 6)
    for idx in range(layers):
        name = f"encoder.layers.{idx}."
        for norm in ("conv", "feed_forward1", "feed_forward2", "out", "self_att"):
            layer(name + "norm_" + norm, 8)
        for k in ("feed_forward1.", "feed_forward2."):
            layer(name + k + "linear1", 16, 8, bias=not causal)
            layer(name + k + "linear2", 8, 16, bias=not causal)
        layer(name + "conv.pointwise_conv1", 16, 8, 1, bias=not causal)
        layer(name + "conv.pointwise_conv2", 8, 8, 1, bias=not causal)
        layer(name + "conv.depthwise_conv", 8, 1, 3, bias=not causal)
        layer(name + "conv.norm", 8)
        if not causal:
            state[name + "conv.norm.num_batches_tracked"] = torch.tensor(7)
            state[name + "conv.norm.running_mean"] = torch.zeros(8)
            state[name + "conv.norm.running_var"] = torch.ones(8)
        for proj in ("q", "k", "v", "o", "relative_k"):
            layer(name + "self_attn." + proj + "_proj", 8, 8, bias=not causal and proj != "relative_k")
        for term in ("bias_u", "bias_v"):
            weight(name + "self_attn." + term, (2, 4))
    if kind == "ctc":
        layer("ctc_head", classes + 1, 8, 1)
    else:
        layer("decoder.embedding", classes + 1, 4, bias=False)
        for side in ("ih", "hh"):
            weight(f"decoder.lstm.weight_{side}_l0", (16, 4))
            weight(f"decoder.lstm.bias_{side}_l0", (16,))
        layer("encoder_projector", 4, 8)
        layer("decoder.decoder_projector", 4, 4)
        layer("joint.head", classes + 1 + len(durations), 4)
        if prompts:
            layer("prompt_projector.linear_1", 16, 11)
            layer("prompt_projector.linear_2", 8, 16)
    return files, state


def _encode(state, edit=None):
    import torch
    data = bytearray()
    index = {"__metadata__": {"format": "pt"}}
    for name, tensor in state.items():
        start = len(data)
        data.extend(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        dtype = {"torch.float32": "F32", "torch.float16": "F16", "torch.bfloat16": "BF16",
                 "torch.int64": "I64"}[str(tensor.dtype)]
        index[name] = dict(dtype=dtype, shape=list(tensor.shape), data_offsets=[start, len(data)])
    if edit:
        edit(index)
    raw = json.dumps(index).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


def _save(path, files, state, shards=1):
    names = [f"finetune-{i}.safetensors" for i in range(shards)]
    owners = {key: names[i % shards] for i, key in enumerate(state)}
    for name in names:
        (path / name).write_bytes(_encode({k: v for k, v in state.items() if owners[k] == name}))
    if shards > 1:
        total = sum(t.numel() * t.element_size() for t in state.values())
        files["finetune.safetensors.index.json"] = dict(metadata=dict(total_size=total), weight_map=owners)
    for name, obj in files.items():
        (path / name).write_text(json.dumps(obj), encoding="utf8")


class TransformersExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import numpy  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("requires CPU PyTorch and NumPy")
        from models.fastconformer import huggingface as hf
        from models.fastconformer.network import Architecture, construct
        torch.set_num_threads(1)
        cls.t = torch
        cls.hf = hf
        cls.arch = Architecture
        cls.construct = staticmethod(construct)

    def fresh(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def test_all_heads_and_larger_finetune_run_the_shared_path(self):
        configs = (("ctc", {}), ("tdt", {}), ("tdt", dict(classes=9, layers=2)), ("rnnt", {}),
                   ("rnnt", dict(causal=True)), ("rnnt", dict(causal=True, prompts=True)))
        with self.t.inference_mode():
            for kind, kw in configs:
                with self.subTest(kind=kind, **kw):
                    base = self.fresh()
                    files, state = _example(self.t, kind, **kw)
                    _save(base, files, state, 3 if kw else 1)
                    meta = self.hf.load_hf(base, tensors=False)
                    self.assertIsNone(meta.state)
                    self.assertEqual(meta.source_format, "huggingface")
                    loaded = self.hf.load_hf(base, expected_id=meta.model_id)
                    arch = self.arch.read(loaded)
                    self.assertEqual(len(loaded.state), len(state) + 2)
                    self.assertEqual(arch.heads, (kind,))
                    self.assertEqual(arch.vocabulary, kw.get("classes", 6))
                    self.assertEqual(arch.encoder.layers, kw.get("layers", 1))
                    self.assertEqual(arch.encoder.causal, bool(kw.get("causal")))
                    if kw.get("causal"):
                        self.assertEqual(arch.encoder.contexts, ((4, 1), (4, 0)))
                    else:
                        tracked = loaded.state["encoder.layers.0.conv.batch_norm.num_batches_tracked"]
                        self.assertEqual(tracked.item(), 7)
                    for left, right in (("linear_q", "q_proj"), ("linear_k", "k_proj"), ("linear_v", "v_proj"),
                                        ("linear_pos", "relative_k_proj"), ("linear_out", "o_proj")):
                        key = "encoder.layers.0.self_attn."
                        self.assertTrue(self.t.equal(loaded.state[key + left + ".weight"],
                                                     state[key + right + ".weight"]))
                    net = self.construct(loaded, arch)
                    self.assertEqual(net.head.blank, arch.vocabulary)
                    self.assertEqual(net.codec.decode([1, 2, 3, 4, 5]), "ab,<hi-IN>")
                    self.assertEqual(net.codec.decode([0, 1]), " ⁇  a")
                    self.assertEqual(net.codec.decode([3, 3, 1]), "  a")
                    if kind == "tdt":
                        self.assertEqual(net.head.durations, (0, 1, 4))
                    samples = [self.t.arange(n).float().sin() for n in (480, 232)]
                    features, input_lengths = net.frontend(samples)
                    x, lengths = net.encoder(features, input_lengths)
                    if kw.get("prompts"):
                        x = net.condition(x, [net.language(None), net.language("hi")])
                    ref, _, _ = net.head(x, lengths)
                    net.encoder.optimize()
                    packed_x, packed_lengths = net.encoder(features, input_lengths)
                    self.t.testing.assert_close(lengths, packed_lengths)
                    if kw.get("prompts"):
                        packed_x = net.condition(packed_x, [1, 2])
                    self.t.testing.assert_close(x, packed_x, atol=1e-5, rtol=1e-4)
                    self.assertEqual(net.head(packed_x, lengths)[0], ref)

    def test_checkpoint_and_tokenizer_mutations_invalidate_identity(self):
        base = self.fresh()
        files, state = _example(self.t, "tdt")
        _save(base, files, state)
        loaded = self.hf.load_hf(base)
        raw = (base / "finetune-0.safetensors").read_bytes()
        self.assertEqual(loaded.weights, hashlib.sha256(raw).hexdigest())
        self.assertEqual(loaded.tensor_bytes, len(raw))
        state["joint.head.weight"].add_(.125)
        _save(base, files, state)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.hf.load_hf(base, tensors=False, expected_id=loaded.model_id)
        changed = self.hf.load_hf(base)
        self.assertFalse(self.t.equal(loaded.state["joint.joint_net.2.weight"],
                                      changed.state["joint.joint_net.2.weight"]))
        self.assertEqual(loaded.metadata, changed.metadata)
        files["tokenizer.json"]["model"]["vocab"].update({"▁a": 2, "b": 1})
        _save(base, files, state)
        moved = self.hf.load_hf(base, tensors=False)
        self.assertEqual(changed.weights, moved.weights)
        self.assertNotEqual(changed.model_id, moved.model_id)
        self.assertEqual(moved.tokenizer.decode_ids([1, 2]), "b a")
        files["config.json"]["max_symbols_per_step"] += 1
        _save(base, files, state)
        self.assertNotEqual(moved.model_id, self.hf.load_hf(base, tensors=False).model_id)

    def test_sentencepiece_companion_is_checked_and_changes_identity(self):
        import io
        try:
            import sentencepiece as sp
        except ImportError:
            self.skipTest("optional SentencePiece companion requires sentencepiece")
        raw = io.BytesIO()
        sp.SentencePieceTrainer.train(sentence_iterator=iter(["a b", "a b c,", "b ba b c"]),
                                      model_writer=raw, model_type="char", vocab_size=6, num_threads=1,
                                      normalization_rule_name="identity", bos_id=-1, eos_id=-1, minloglevel=2)
        proto = raw.getvalue()
        model = sp.SentencePieceProcessor(model_proto=proto)
        base = self.fresh()
        files, state = _example(self.t, "tdt")
        files["tokenizer.json"]["model"]["vocab"] = {model.id_to_piece(i): i for i in range(len(model))}
        _save(base, files, state)
        plain = self.hf.load_hf(base, tensors=False)
        (base / "tokenizer.model").write_bytes(proto)
        pair = self.hf.load_hf(base, tensors=False)
        self.assertNotEqual(plain.model_id, pair.model_id)
        blank = model.piece_to_id("▁")
        seq = [blank, blank, model.piece_to_id("a")]
        self.assertEqual(pair.tokenizer.decode_ids(seq), model.decode_ids(seq))
        self.assertNotEqual(plain.tokenizer.decode_ids(seq), model.decode_ids(seq))
        (base / "spiece.model").write_bytes(proto)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.hf.load_hf(base, tensors=False)
        (base / "tokenizer.model").unlink()
        files["tokenizer.json"]["model"]["vocab"].update(a=model.piece_to_id("b"), b=model.piece_to_id("a"))
        _save(base, files, state)
        with self.assertRaisesRegex(ValueError, "companion"):
            self.hf.load_hf(base, tensors=False)

    def test_preserve_tensor_dtype_before_runtime_cast(self):
        base = self.fresh()
        files, state = _example(self.t, "rnnt")
        files["config.json"]["dtype"] = "bfloat16"
        files["processor_config.json"]["feature_extractor"]["mel_filters_dtype"] = "bfloat16"
        state["joint.head.weight"] = state["joint.head.weight"].half()
        state["joint.head.bias"] = state["joint.head.bias"].bfloat16()
        _save(base, files, state, 2)
        loaded = self.hf.load_hf(base)
        self.assertEqual(loaded.state["joint.enc.weight"].dtype, self.t.float32)
        window = self.t.hann_window(40, periodic=False).bfloat16().float()
        self.t.testing.assert_close(loaded.state["preprocessor.featurizer.window"], window, atol=0, rtol=0)
        self.assertTrue(self.t.signbit(loaded.state["preprocessor.featurizer.fb"][0, 0, 0]))
        for end in ("weight", "bias"):
            self.t.testing.assert_close(loaded.state["joint.joint_net.2." + end], state["joint.head." + end])
        self.construct(loaded, self.arch.read(loaded))

    def test_safetensors_damaged_header_shapes_offsets_and_trailing_bytes(self):
        base = self.fresh()
        files, state = _example(self.t, "ctc")
        _save(base, files, state)
        file = base / "finetune-0.safetensors"
        for key, value in (("dtype", "I64"), ("dtype", "C32"), ("shape", [1, 7, 8]),
                           ("data_offsets", [0, 224]), ("data_offsets", [17, 18])):
            file.write_bytes(_encode(state, lambda index: index["ctc_head.weight"].update({key: value})))
            with self.assertRaises(ValueError):
                self.hf.load_hf(base, tensors=False)
        raw = _encode(state)
        for corrupt in (raw[:-1], raw + b"X", struct.pack("<Q", 1 << 60), raw[:24]):
            file.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                self.hf.load_hf(base, tensors=False)
        for transform in (lambda d: d.pop("ctc_head.weight"), lambda d: d.update({"fake": self.t.zeros(1)})):
            altered = state.copy()
            transform(altered)
            file.write_bytes(_encode(altered))
            with self.assertRaises(ValueError):
                self.hf.load_hf(base)

    def test_shard_assignment_links_and_duplicate_json_keys(self):
        base = self.fresh()
        files, state = _example(self.t, "tdt")
        _save(base, files, state, 2)
        index = files["finetune.safetensors.index.json"]
        fp = base / "finetune.safetensors.index.json"
        key = next(iter(index["weight_map"]))
        for other in ("finetune-1.safetensors", "../other.safetensors", "/other.safetensors"):
            index["weight_map"][key] = other
            fp.write_text(json.dumps(index))
            with self.assertRaises(ValueError):
                self.hf.load_hf(base)
        index["weight_map"][key] = "finetune-0.safetensors"
        index["metadata"]["total_size"] += 1
        fp.write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "total_size"):
            self.hf.load_hf(base)
        fp.write_text('{"weight_map": {}, "weight_map": {}}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.hf.load_hf(base)
        fp.unlink()
        with self.assertRaises(ValueError):
            self.hf.load_hf(base)
        (base / "finetune-1.safetensors").unlink()
        path = base / "finetune-0.safetensors"
        path.unlink()
        path.symlink_to(base / "config.json")
        with self.assertRaises(ValueError):
            self.hf.load_hf(base)

    def test_conflicting_metadata_and_unsupported_inference_controls(self):
        for kind, edit in (
            ("ctc", lambda f: f["config.json"].update(pad_token_id=0)),
            ("ctc", lambda f: f["vocab.json"].update(b=5)),
            ("tdt", lambda f: f["config.json"].update(blank_token_id=0)),
            ("tdt", lambda f: f["generation_config.json"].update(suppress_tokens=[4])),
            ("tdt", lambda f: f["tokenizer.json"]["decoder"].update(type="ByteLevel")),
            ("tdt", lambda f: f["tokenizer.json"]["model"]["vocab"].update(b=0)),
            ("rnnt", lambda f: f["config.json"]["encoder_config"].update(num_key_value_heads=1)),
            ("rnnt", lambda f: f["config.json"]["encoder_config"].update(convolution_bias=False)),
            ("rnnt", lambda f: f["processor_config.json"]["feature_extractor"].update(feature_size=12)),
            ("rnnt", lambda f: f["config.json"].update(model_type="unknown")),
        ):
            base = self.fresh()
            files, state = _example(self.t, kind)
            edit(files)
            _save(base, files, state)
            with self.assertRaises(ValueError):
                self.hf.load_hf(base, tensors=False)


def _compare():
    """Local cross-format check. A partial public header alone is never loadable."""
    import argparse
    import random

    import torch
    from models.fastconformer import huggingface as hf
    from models.fastconformer.network import Architecture
    from models.fastconformer.source import TextCodec, load_nemo

    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", required=True, type=Path, help="local .nemo of the same revision")
    parser.add_argument("--metadata", required=True, type=Path, help="local Transformers JSON directory")
    parser.add_argument("--header", required=True, type=Path, help="leading bytes or complete model.safetensors")
    parser.add_argument("--file-size", required=True, type=int, help="published full byte length")
    parser.add_argument("--sha256", required=True, help="published full safetensors digest, for this audit only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = args.metadata.resolve(strict=True)
    with hf._members(path) as (member, container):
        bundle = hf._metadata(member, {p.name for p in path.iterdir()}, container)
    pre, schema = hf._inventory(bundle)
    with args.header.open("rb") as fp:
        header, order = hf._header(fp, args.file_size, schema)
    if {name for _, _, name, _ in order} != schema.keys():
        parser.error("header does not describe one complete model")
    original = load_nemo(args.compare)
    if (Architecture.read(original) != Architecture.read(bundle)
            or any(original.tokenizer.id_to_piece(i) != bundle.tokenizer.id_to_piece(i)
                   for i in range(len(bundle.tokenizer)))):
        parser.error("architecture or ordered tokenizer mismatch")
    generated = hf._features(pre, bundle.config["preprocessor"]["mel_filters_dtype"])
    if original.state.keys() != ({k for k, _ in schema.values()} | generated.keys()):
        parser.error("state inventories differ")
    digest = hashlib.sha256(header)
    for start, end, name, dtype in order:
        key, expected = schema[name]
        value = original.state[key]
        if (value.shape != expected.shape or value.dtype != getattr(torch, hf._TYPES[dtype][0])
                or value.numel() * value.element_size() != end - start):
            parser.error("inconsistent layout: " + name)
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).numpy())
    if digest.hexdigest() != args.sha256.lower():
        parser.error("reordered tensors and published digest differ")
    a = TextCodec(original.config, original.tokenizer)
    b = TextCodec(bundle.config, bundle.tokenizer)
    rng, size = random.Random(23), len(bundle.tokenizer)
    mismatches = sum(a.decode([i]) != b.decode([i]) for i in range(size))
    for _ in range(1024):
        ids = rng.choices(range(size), k=12)
        mismatches += a.decode(ids) != b.decode(ids)
    bit_diff = {}
    for key, value in generated.items():
        restored = original.state[key].float().contiguous()
        bit_diff[key] = int((value.view(torch.int32) != restored.view(torch.int32)).sum())
    print(json.dumps(dict(model_id=original.model_id, tensors=len(order), sha256=digest.hexdigest(),
                          pieces=size, strings=size + 1024, text_mismatches=mismatches, fp32_bit_mismatches=bit_diff,
                          max_abs={k: float((v - original.state[k]).abs().max()) for k, v in generated.items()}),
                     allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    if "--compare" in sys.argv:
        _compare()
    else:
        unittest.main()
