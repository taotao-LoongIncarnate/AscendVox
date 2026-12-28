"""Local acoustic prompt extraction. CPU preprocessing, even for device synthesis."""
from dataclasses import dataclass
from functools import lru_cache
from math import gcd

import numpy as np
import torch
from torch.nn import functional as F


def _session(data):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    # Deliberately no model directory for resolving external tensor paths.
    return ort.InferenceSession(data, sess_options=options,
                                providers=["CPUExecutionProvider"])


def _read(audio, max_seconds=30):
    """Accept local sound files/file objects, or an explicitly 16 kHz mono tensor."""
    if isinstance(audio, torch.Tensor):
        if not audio.is_floating_point() or audio.ndim not in (1, 2) or (audio.ndim == 2 and audio.shape[0] != 1):
            raise ValueError("expected a mono floating-point 16 kHz waveform")
        data, rate = audio.detach().cpu().float().reshape(1, -1), 16000
    else:
        import soundfile as sf

        if isinstance(audio, (int, bool)):
            raise ValueError("expected audio path or file")
        with sf.SoundFile(audio) as source:
            rate = source.samplerate
            if not 16000 <= rate <= 192000 or not 1 <= source.channels <= 8:
                raise ValueError("expected 16–192 kHz audio, up to eight channels")
            array = source.read(rate * max_seconds + 1, dtype="float32", always_2d=True)
        data = torch.from_numpy(array).mean(1).unsqueeze(0)
    if not rate // 10 <= data.shape[1] <= rate * max_seconds:
        raise ValueError(f"audio must be between 0.1 and {max_seconds} seconds")
    if not torch.isfinite(data).all() or data.abs().amax() > 1.001 or data.abs().amax() < 1e-5:
        raise ValueError("invalid, silent or out-of-range waveform")
    return data, rate


@lru_cache(maxsize=8)
def _resampler(rate, target):
    # Torchaudio constructs the interpolation kernel in FP64 in this API,
    # matching the upstream file loader. Bound the reduced polyphase ratio
    # before allocating the kernel for unusual user-supplied sample rates.
    common = gcd(rate, target)
    if rate <= 0 or target <= 0 or (rate // common) * (target // common) > 1_000_000:
        raise ValueError("unsupported resampling ratio, convert audio to 16 or 24 kHz")
    from torchaudio.transforms import Resample
    return Resample(rate, target)


def _resample(data, rate, target):
    if rate == target:
        return data
    return _resampler(rate, target)(data)


class SpeakerEncoder:
    """CAMPPlus features. An independent encoder should also be used for acceptance."""
    def __init__(self, onnx_path, *, trusted_sha256=None):
        from .inventory import frontend_bytes
        self.session = _session(frontend_bytes(onnx_path, "campplus.onnx", trusted_sha256))

    def encode(self, speech):
        from torchaudio.compliance.kaldi import fbank

        x = fbank(speech, num_mel_bins=80, dither=0, sample_frequency=16000)
        features = (x - x.mean(0, keepdim=True)).unsqueeze(0)
        key = self.session.get_inputs()[0].name
        vec = torch.from_numpy(self.session.run(None, {key: features.numpy()})[0]).float().reshape(1, -1)
        if vec.shape != (1, 192) or not torch.isfinite(vec).all() or not vec.norm() > 0:
            raise ValueError("invalid speaker embedding")
        return vec

    def __call__(self, wav_path):
        speech = _resample(*_read(wav_path, max_seconds=300), 16000)
        return self.encode(speech)[0].tolist()


@lru_cache(maxsize=2)
def _filters(rate, n_fft, bands):
    """Area-normalized Slaney triangles. Both official frontends stop at 8 kHz."""
    split, step = 15., np.log(6.4) / 27
    scale = np.linspace(0, split + np.log(8.) / step, bands + 2)
    hz = np.where(scale < split, scale * (200 / 3), 1000 * np.exp(step * (scale - split)))
    freq = np.fft.rfftfreq(n_fft, 1 / rate)
    slopes = np.subtract.outer(hz, freq)
    widths = np.diff(hz)[:, None]
    weights = np.maximum(0, np.minimum(-slopes[:-2] / widths[:-1], slopes[2:] / widths[1:])).astype(np.float32)
    weights *= (2 / (hz[2:] - hz[:-2]))[:, None]
    return torch.from_numpy(weights), torch.hann_window(n_fft)


def _whisper(x):
    bank, window = _filters(16000, 400, 128)
    spectrum = torch.stft(x, 400, 160, window=window, return_complex=True)
    values = (bank @ spectrum[..., :-1].abs().square()).clamp_min(1e-10).log10()
    return (values.maximum(values.max() - 8) + 4) / 4


def _matcha(x):
    bank, window = _filters(24000, 1920, 80)
    spectrum = torch.stft(F.pad(x, (720, 720), mode="reflect"), 1920, 480,
                          window=window, center=False, return_complex=True)
    magnitude = torch.sqrt(torch.view_as_real(spectrum).square().sum(-1) + 1e-9)
    return (bank @ magnitude).clamp_min(1e-5).log().transpose(1, 2)


@dataclass(frozen=True)
class Prompt:
    """CPU features only. A cached prompt never holds a request KV or generated samples."""
    text: tuple[int, ...]
    speech: tuple[int, ...]
    mel: torch.Tensor
    embedding: torch.Tensor

    def __post_init__(self):
        n = len(self.speech)
        if (len(self.text) > 1024 or any(type(i) is not int or not 0 <= i < 151936 for i in self.text)
                or n > 750 or any(type(i) is not int or not 0 <= i < 6561 for i in self.speech)
                or self.mel.shape != (1, n * 2, 80) or self.embedding.shape != (1, 192)
                or not torch.isfinite(self.mel).all() or not torch.isfinite(self.embedding).all()
                or not self.embedding.norm() > 0):
            raise ValueError("invalid prompt features")

    @classmethod
    def from_table(cls, info):
        if not isinstance(info, dict):
            raise ValueError("invalid speaker table entry")
        if "embedding" in info:
            return cls((), (), torch.empty(1, 0, 80), info["embedding"].float().reshape(1, -1))
        required = {"prompt_text", "flow_prompt_speech_token", "prompt_speech_feat", "flow_embedding"}
        if not required <= info.keys():
            raise ValueError("missing speaker table fields")
        tokens = info["flow_prompt_speech_token"]
        if "llm_prompt_speech_token" in info and not torch.equal(tokens, info["llm_prompt_speech_token"]):
            raise ValueError("inconsistent speaker table tokens")
        return cls(tuple(info["prompt_text"].flatten().tolist()), tuple(tokens.flatten().tolist()),
                   info["prompt_speech_feat"].float(), info["flow_embedding"].float())

    def to_table(self):
        if not self.speech:
            return {"embedding": self.embedding}
        row = {"prompt_text": torch.tensor([self.text], dtype=torch.int32),
               "flow_prompt_speech_token": torch.tensor([self.speech], dtype=torch.int32),
               "prompt_speech_feat": self.mel}
        row["llm_prompt_speech_token"] = row["flow_prompt_speech_token"]
        for name, tensor in list(row.items()):
            row[name + "_len"] = torch.tensor([tensor.shape[1]], dtype=torch.int32)
        row["llm_embedding"] = row["flow_embedding"] = self.embedding
        return row


class AcousticFrontend:
    def __init__(self, inventory):
        self.speaker = SpeakerEncoder(inventory.path("campplus.onnx"),
                                      trusted_sha256=dict(inventory.trusted_frontends).get("campplus.onnx"))
        self.tokenizer = _session(inventory.frontend_bytes("speech_tokenizer_v2.onnx"))

    def _speech(self, wav16):
        features = _whisper(wav16)
        x, n = self.tokenizer.get_inputs()
        result = self.tokenizer.run(None, {x.name: features.numpy(),
                                          n.name: np.array([features.shape[-1]], dtype=np.int32)})[0]
        ids = tuple(result.reshape(-1).tolist())
        if not 1 <= len(ids) <= 750 or any(type(i) is not int or not 0 <= i < 6561 for i in ids):
            raise ValueError("invalid speech tokenizer output")
        return ids

    def source(self, audio):
        return self._speech(_resample(*_read(audio), 16000))

    @torch.inference_mode()
    def extract(self, text, audio):
        wav, rate = _read(audio)
        wav16 = _resample(wav, rate, 16000)
        speech = self._speech(wav16)
        mel = _matcha(_resample(wav, rate, 24000))
        count = min(len(speech), mel.shape[1] // 2)
        if not count:
            raise ValueError("empty prompt")
        return Prompt(tuple(text), speech[:count], mel[:, :2 * count].contiguous(), self.speaker.encode(wav16))
