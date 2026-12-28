"""Offline, FP32 CPU parity against pinned CosyVoice 2 sources. No audio or text in reports."""
import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import hashlib
from importlib import metadata, util
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True  # retain a clean pinned reference tree across invocations
sys.path.insert(0, str(ROOT))
from core.graph import fingerprint
from models.cosyvoice2.inventory import inspect_model
from models.cosyvoice2.weights import load_state

REVISIONS = {"cosyvoice": "06becc8476ae40d1cb9afe8143e7311e650a301c",
             "matcha": "dd9105b34bf2be2230f4aa1e4769fb586a3c824e"}
PACKAGES = {"cosyvoice": "0cb3e9263b2ac6dbbf90e823fc9f5451df79a99d8efef51cbfa199202e4b2755",
            "matcha": "8a5b76dd1aa84d300da2f88d26b387ca97d05aadd33d6a7c91e36643c7bbe044"}
EXAMPLE = "5285fe12f5a71a5225dcd06072496a8e31772d8e7fb0af5fe428c72c637691ec"
AUDIO = "c7b31d6dbe7cc6a716dded00550db5b50940bf209e424e4ad207b12e657c8ff6"
FLOW_SEED, HIFT_SEED = 42, 1
# Each limit is (max absolute error, RMS). Use float64 for statistics only.
LIMITS = {"features": (1e-5, 1e-6), "logits": (2e-4, 2e-5), "mel": (1e-4, 1e-5),
          "vocoder": (1e-5, 1e-6), "pipeline": (0.02, 0.002)}


class Mismatch(Exception):
    pass


def _require(ok):
    if not ok:
        raise Mismatch


def _sha(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 32 << 20:
        raise ValueError("invalid reference asset")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _upstream(root):
    # Validate both entire packages before importing either. No checkout root on sys.path.
    folders = {"cosyvoice": root / "cosyvoice", "matcha": root / "third_party/Matcha-TTS/matcha"}
    for name, folder in folders.items():
        files = {p.relative_to(folder).as_posix(): _sha(p)
                 for p in folder.rglob("*") if p.is_symlink() or not p.is_dir()}
        if folder.resolve() != folder or name in sys.modules or fingerprint(files) != PACKAGES[name]:
            raise ValueError("unexpected upstream sources")
    for name, folder in folders.items():
        spec = util.spec_from_file_location(name, folder / "__init__.py")
        sys.modules[name] = util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])


def _inputs(args):
    def text(path):
        if not path.is_file() or path.stat().st_size > 4096:
            raise ValueError("invalid text fixture")
        result = path.read_text(encoding="utf-8").strip()
        if not result:
            raise ValueError("empty text fixture")
        return result

    audio = args.prompt_wav or args.upstream / "asset/zero_shot_prompt.wav"
    if not audio.is_file() or audio.stat().st_size > 128 << 20:
        raise ValueError("invalid audio fixture")
    if args.prompt_text_file:
        prompt = text(args.prompt_text_file)
    else:
        example = args.upstream / "example.py"
        if _sha(audio) != AUDIO or _sha(example) != EXAMPLE:
            raise ValueError("custom prompt requires a transcript")
        # Read a string literal only. Never execute example.py.
        fn = next(x for x in ast.parse(example.read_bytes()).body
                  if isinstance(x, ast.FunctionDef) and x.name == "cosyvoice2_example")
        prompt = next(n.args[1].value for n in ast.walk(fn) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute) and n.func.attr == "inference_zero_shot"
                      and isinstance(n.args[1], ast.Constant) and n.args[1].value)
    target = text(args.text_file) if args.text_file else "今天天气很好。"
    return str(audio), prompt, target


def _compare(report, name, ref, av, kind):
    import torch
    _require(ref.shape == av.shape and ref.numel() > 0)
    a, b = (x.detach().double().flatten() for x in (ref, av))
    d = a - b
    _require(torch.isfinite(d).all().item())
    peak, rms = d.abs().max().item(), d.square().mean().sqrt().item()
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    report["checks"][name] = dict(shape=list(ref.shape), max_abs=peak, rms=rms, cosine=cosine, kind=kind)
    _require(peak <= LIMITS[kind][0] and rms <= LIMITS[kind][1])


def _frontend(report, inv, audio, prompt, target):
    import whisper
    from transformers import AutoTokenizer
    from matcha.utils.audio import mel_spectrogram
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
    from cosyvoice.utils.file_utils import load_wav
    from models.cosyvoice2.frontend import AcousticFrontend, _matcha, _read, _resample, _whisper
    from models.cosyvoice2.text import SPECIAL, Text

    wav, rate = _read(audio)
    ours16, ours24 = (_resample(wav, rate, hz) for hz in (16000, 24000))
    ref16, ref24 = (load_wav(audio, hz) for hz in (16000, 24000))
    _compare(report, "resample_16000", ref16, ours16, "features")
    _compare(report, "resample_24000", ref24, ours24, "features")
    extractor = partial(mel_spectrogram, n_fft=1920, num_mels=80, sampling_rate=24000,
                        hop_size=480, win_size=1920, fmin=0, fmax=8000, center=False)
    _compare(report, "whisper", whisper.log_mel_spectrogram(ref16, n_mels=128), _whisper(ours16), "features")
    _compare(report, "matcha", extractor(ref24).transpose(1, 2), _matcha(ours24), "features")
    local = partial(AutoTokenizer.from_pretrained, local_files_only=True, trust_remote_code=False)
    with patch.object(AutoTokenizer, "from_pretrained", local), patch.dict(sys.modules, {"wetext": None, "ttsfrd": None}):
        tokenizer = get_qwen_tokenizer(str(inv.root / "CosyVoice-BlankEN"), skip_special_tokens=True)
        ref = CosyVoiceFrontEnd(lambda: tokenizer, extractor, inv.frontend_bytes("campplus.onnx"),
                                inv.frontend_bytes("speech_tokenizer_v2.onnx"))
    ours = Text(inv)
    tests = [prompt, target, " ".join(SPECIAL), "Hello, 世界！こんにちは。안녕하세요.", "A1 café e\u0301"]
    _require(all(tokenizer.encode(t) == ours.encode(t) for t in tests))
    ids = ours.encode(target)
    if not 1 <= len(ids) <= 80 or len(ours.encode(prompt)) > 1024:
        raise ValueError("fixture exceeds one utterance")
    upstream = ref.frontend_zero_shot(target, prompt, audio, inv.sample_rate, "")
    del ref
    av = AcousticFrontend(inv).extract(ours.encode(prompt), audio)
    _require(tuple(upstream["flow_prompt_speech_token"][0].tolist()) == av.speech)
    _compare(report, "prompt_mel", upstream["prompt_speech_feat"], av.mel, "features")
    _compare(report, "speaker", upstream["flow_embedding"], av.embedding, "features")
    report["frontend"] = dict(text_cases=len(tests), target_tokens=len(ids), prompt_tokens=len(av.speech))
    return upstream, av, ids


def _state(inv, part):
    return {k: v.float() for k, v in load_state(inv, part).items()}


def _bistream(report, ref, av, data, prompt, ids, seed, steps, logits, decisions):
    """Compare the actual sequence of mixed prefill, single-step and final inputs."""
    import torch
    from models.cosyvoice2 import llm

    if len(prompt.text) + len(ids) < 5 * ((len(prompt.speech) + 14) // 15):
        raise ValueError("insufficient text for interleaved prompt")
    inputs = []
    original = ref.llm.forward_one_step

    def record(x, *args, **kwargs):
        if len(inputs) >= 2048:
            raise Mismatch
        inputs.append(x.clone())
        return original(x, *args, **kwargs)

    with patch.object(ref.llm, "forward_one_step", record):
        tokens = list(ref.inference_bistream(iter(data["text"].split(1, 1)), data["prompt_text"],
                                            data["prompt_text_len"], data["llm_prompt_speech_token"],
                                            data["llm_prompt_speech_token_len"], data["llm_embedding"]))
    stats = report["decoder"] = dict(bistream=True, reference_tokens=len(tokens), reference_calls=len(inputs),
                                     reference_eos=bool(decisions and decisions[-1] == llm.EOS))
    _require(tokens and stats["reference_eos"])
    index = 0
    replay = []
    execute = av.forward

    def check_input(x, cache):
        nonlocal index
        if index >= len(inputs) or not torch.equal(x, inputs[index]):
            stats["first_input_difference"] = index
            raise Mismatch
        result = execute(x, cache)
        index += 1
        if index <= steps:
            replay.append(result)
        return result

    with patch.object(av, "forward", check_input):
        output = list(av.bistream(iter(ids), prompt.text, prompt.speech, torch.Generator().manual_seed(seed)))
    stats.update(candidate_tokens=len(output), candidate_calls=index, free_match=output == tokens)
    _require(index == len(inputs) and output == tokens)
    _compare(report, "bistream_logits", torch.cat(logits), torch.cat(replay), "logits")
    return tokens, output


def _decode(report, inv, data, prompt, ids, seed, steps, bistream=False):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    from cosyvoice.llm.llm import Qwen2Encoder, Qwen2LM
    from cosyvoice.utils.common import ras_sampling
    from models.cosyvoice2 import llm

    decisions, logits, free = [], [], []

    def reference(*args):
        decisions.append(ras_sampling(*args))
        return decisions[-1]

    def capture(module, inputs, output):
        if len(logits) < steps:
            logits.append(output.clone())

    cfg = Qwen2Config.from_pretrained(inv.root / "CosyVoice-BlankEN", local_files_only=True)
    # Bypass the training-time BlankEN checkpoint. Bind the complete, restricted state once.
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
        with patch.object(Qwen2ForCausalLM, "from_pretrained", return_value=model):
            ref = Qwen2LM(896, 896, 6561, Qwen2Encoder(""), reference)
    model.model.rotary_emb = Qwen2RotaryEmbedding(config=cfg)
    state = _state(inv, "llm")
    ref.load_state_dict(state, strict=True, assign=True)
    ref.eval()
    av = llm.Qwen(state).eval()
    ref.llm_decoder.register_forward_hook(capture)
    torch.manual_seed(seed)
    if bistream:
        return _bistream(report, ref, av, data, prompt, ids, seed, steps, logits, decisions)
    tokens = list(ref.inference(data["text"], data["text_len"].clone(), data["prompt_text"],
                                data["prompt_text_len"], data["llm_prompt_speech_token"],
                                data["llm_prompt_speech_token_len"], data["llm_embedding"]))
    stats = report["decoder"] = dict(reference_tokens=len(tokens), forced_steps=len(logits),
                                     reference_eos=bool(decisions and decisions[-1] == llm.EOS))
    _require(tokens and stats["reference_eos"] and tokens == decisions[:-1])

    # Replay the reference history independent of the candidate's chosen tokens.
    inputs = av.prefix(ids, prompt.text, prompt.speech)[None]
    cache = av.cache(inputs.shape[1] + len(logits))
    rng = torch.Generator().manual_seed(seed)
    replay, selected = [], []
    for i in range(len(logits)):
        z = av(inputs, cache)
        replay.append(z)
        selected.append(llm.sample(z[0], decisions[:i], rng, suppress_eos=i < 2 * len(ids)))
        token = decisions[i]
        inputs = av.speech.weight[token:token + 1][None]
    _compare(report, "forced_logits", torch.cat(logits), torch.cat(replay), "logits")
    stats["forced_ras"] = selected == decisions[:len(selected)]
    original = llm.sample

    def candidate(*args, **kwargs):
        free.append(original(*args, **kwargs))
        return free[-1]

    with patch.object(llm, "sample", candidate):
        output = [row[0] for row in av.generate([(ids, prompt.text, prompt.speech, torch.Generator().manual_seed(seed))])]
    stats.update(candidate_tokens=len(output), candidate_eos=bool(free and free[-1] == llm.EOS),
                 free_match=(free == decisions and output == tokens))
    _require(stats["forced_ras"] and stats["free_match"] and stats["candidate_eos"])
    return tokens, output


def _flow(report, inv, data, prompt, decoded):
    import torch
    from omegaconf import DictConfig
    from cosyvoice.flow.decoder import CausalConditionalDecoder
    from cosyvoice.flow.flow_matching import CausalConditionalCFM
    from cosyvoice.flow.flow import CausalMaskedDiffWithXvec
    from cosyvoice.transformer.upsample_encoder import UpsampleConformerEncoder
    from models.cosyvoice2.flow import Flow

    chunk = inv.chunk_size
    enc = UpsampleConformerEncoder(input_size=512, output_size=512, attention_heads=8, linear_units=2048,
                                   num_blocks=6, input_layer="linear", pos_enc_layer_type="rel_pos_espnet",
                                   use_cnn_module=False, macaron_style=False, static_chunk_size=chunk)
    est = CausalConditionalDecoder(in_channels=320, out_channels=80, channels=[256], dropout=0.,
                                   attention_head_dim=64, n_blocks=4, num_mid_blocks=12, num_heads=8,
                                   act_fn="gelu", static_chunk_size=2 * chunk, num_decoding_left_chunks=-1)
    params = DictConfig(dict(sigma_min=1e-6, solver="euler", t_scheduler="cosine", training_cfg_rate=0.2,
                             inference_cfg_rate=0.7, reg_loss_type="l1"))
    dec = CausalConditionalCFM(in_channels=240, cfm_params=params, n_spks=1, spk_emb_dim=80, estimator=est)
    ref = CausalMaskedDiffWithXvec(input_size=512, output_size=80, spk_embed_dim=192, vocab_size=6561,
                                  input_frame_rate=25, token_mel_ratio=2, pre_lookahead_len=3, encoder=enc, decoder=dec)
    state = _state(inv, "flow")
    ref.load_state_dict(state, strict=True, assign=True)
    ref.eval()
    av = Flow(state, chunk_size=chunk).eval()

    def original(x, p, m, speaker, final):
        return ref.inference(x, torch.tensor([x.shape[1]]), p, torch.tensor([p.shape[1]]),
                             m, torch.tensor([m.shape[1]]), speaker, not final, final)[0]

    torch.manual_seed(FLOW_SEED)
    for final, n, p in ((True, 18, 7), (False, 46, 7), (True, 53, 25)):
        inputs = (torch.randint(0, 6561, (1, n)), torch.randint(0, 6561, (1, p)),
                  torch.randn(1, 2 * p, 80), torch.randn(1, 192))
        _compare(report, f"flow_{n}", original(*inputs, final), av(*inputs, final=final), "mel")
    ref_mel = original(torch.tensor([decoded[0]]), data["flow_prompt_speech_token"],
                       data["prompt_speech_feat"], data["flow_embedding"], True)
    av_mel = av(torch.tensor([decoded[1]]), torch.tensor([prompt.speech]), prompt.mel, prompt.embedding, final=True)
    _compare(report, "generated_mel", ref_mel, av_mel, "mel")
    return ref_mel, av_mel


def _vocoder(report, inv, prompt, generated):
    import torch
    from cosyvoice.hifigan.generator import HiFTGenerator
    from cosyvoice.hifigan.f0_predictor import ConvRNNF0Predictor
    from models.cosyvoice2.hift import HiFT

    ref = HiFTGenerator(in_channels=80, base_channels=512, nb_harmonics=8, sampling_rate=24000,
                        nsf_alpha=0.1, nsf_sigma=0.003, nsf_voiced_threshold=10, upsample_rates=[8, 5, 3],
                        upsample_kernel_sizes=[16, 11, 7], istft_params=dict(n_fft=16, hop_len=4),
                        resblock_kernel_sizes=[3, 7, 11], resblock_dilation_sizes=[[1, 3, 5]] * 3,
                        source_resblock_kernel_sizes=[7, 7, 11], source_resblock_dilation_sizes=[[1, 3, 5]] * 3,
                        lrelu_slope=0.1, audio_limit=0.99, f0_predictor=ConvRNNF0Predictor()).eval()
    state = _state(inv, "hift")
    ref.load_state_dict(state, strict=True)
    av = HiFT(state).eval()

    def check(label, ref_mel, av_mel, kind):
        torch.manual_seed(HIFT_SEED)
        y, sy = ref.inference(ref_mel)
        x, sx = av(av_mel, torch.Generator().manual_seed(HIFT_SEED))
        _compare(report, label + "_source", sy, sx, kind)
        _compare(report, label + "_audio", y, x, kind)

    mel = prompt.mel.transpose(1, 2)
    for length in sorted({min(n, mel.shape[-1]) for n in (8, 80, mel.shape[-1])}):
        check(f"hift_{length}", mel[:, :, :length], mel[:, :, :length], "vocoder")
    check("pipeline", *generated, "pipeline")
    samples = report["checks"]["pipeline_audio"]["shape"][-1]
    _require(samples == report["decoder"]["reference_tokens"] * 960)
    report["audio_seconds"] = samples / inv.sample_rate


def run(args, report):
    report["stage"] = "sources"
    _upstream(args.upstream.resolve(strict=True))
    audio, prompt_text, target = _inputs(args)
    report["stage"] = "model"
    inv = inspect_model(args.model_dir)
    report["model"] = inv.summary()["reference_match"] or "compatible"
    report["versions"] = {name: metadata.version(name) for name in
                          ("torch", "torchaudio", "transformers", "onnxruntime", "openai-whisper", "numpy")}
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        report["stage"] = "frontend"
        data, prompt, ids = _frontend(report, inv, audio, prompt_text, target)
        report["stage"] = "decoder"
        decoded = _decode(report, inv, data, prompt, ids, args.seed, args.forced_steps, args.bistream)
        report["stage"] = "flow"
        generated = _flow(report, inv, data, prompt, decoded)
        report["stage"] = "hift"
        _vocoder(report, inv, prompt, generated)
        report["stage"] = "recheck"
        inv.verify()
    report["stage"] = "complete"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt-wav", type=Path)
    parser.add_argument("--prompt-text-file", type=Path)
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--forced-steps", type=int, default=15)
    parser.add_argument("--bistream", action="store_true", help="compare mixed text/speech calls with a long target")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.bistream and args.text_file is None:
        parser.error("--bistream requires --text-file with enough text to consume the speech prompt")
    if not 0 <= args.seed < 2**63 or not 1 <= args.forced_steps <= 256:
        parser.error("invalid seed or forced step count")
    if args.output and (args.output.exists() or args.output.is_symlink()
                        or args.output.resolve().is_relative_to(ROOT) or not args.output.parent.is_dir()):
        parser.error("use a new report file outside the source checkout")

    report = dict(revisions=REVISIONS, seed=args.seed, flow_seed=FLOW_SEED, hift_seed=HIFT_SEED,
                  forced_steps=args.forced_steps, limits=LIMITS, checks={}, passed=False)
    start = perf_counter()
    with tempfile.TemporaryDirectory() as cache, open(os.devnull, "w") as sink:
        os.environ.pop("onnx_path", None)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          HF_HOME=cache, MPLCONFIGDIR=cache, NUMBA_CACHE_DIR=cache, XDG_CACHE_HOME=cache,
                          CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
                          OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        logging.disable(logging.CRITICAL)
        try:
            with redirect_stdout(sink), redirect_stderr(sink):
                run(args, report)
            report["passed"] = True
            code = 0
        except Mismatch:
            code = 1
        except Exception as exc:
            report["error"] = type(exc).__name__
            code = 2
    report["wall_seconds"] = perf_counter() - start
    payload = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        try:
            with args.output.open("x", encoding="utf-8") as out:
                out.write(payload + "\n")
        except OSError:
            parser.error("unable to write report")
    else:
        print(payload)
    return code


if __name__ == "__main__":
    sys.exit(main())
