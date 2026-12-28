"""CPU reference recognizer using the existing AscendVox NaijaVox model lock."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = (HERE / "naijavox.lock.json" if HERE.name == "assessment"
        else HERE.parent / "app/kit/app/fullserve157/_full157/models.lock.json")
LANGUAGES = ("en", "ha", "ig", "pcm", "yo")


def snapshot(directory):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))["naijavox"]
    root = Path(directory).resolve(strict=True)
    pins = {}
    for name, spec in lock["files"].items():
        if name.endswith(".md"):
            continue
        asset = root / name
        if asset.is_symlink() or not asset.is_file() or asset.stat().st_size != spec["size"]:
            raise ValueError("missing or unexpected NaijaVox asset " + name)
        if "lfs" in spec:
            with asset.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            match = digest == spec["lfs"]["sha256"]
        else:
            data = asset.read_bytes()
            match = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() == spec["blobId"]
            digest = hashlib.sha256(data).hexdigest()
        if not match:
            raise ValueError("NaijaVox digest mismatch " + name)
        pins[name] = digest
    raw = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    return dict(model=lock["repo"], revision=lock["revision"], snapshot_sha256=hashlib.sha256(raw).hexdigest())


def windows(x):
    """Split long 16 kHz utterances near a quiet 40 ms interval, leaving no gaps."""
    while x.numel() > 480000:
        region = x[352000:464000].unfold(0, 640, 320)
        end = 352000 + 320 * (int(region.square().mean(1).argmin()) + 1)
        yield x[:end]
        x = x[end:]
    yield x


class NaijaVox:
    units = {lang: "word" for lang in LANGUAGES}

    def __init__(self, directory, threads=2):
        self.identity = snapshot(directory)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        import transformers
        from tokenizers import Tokenizer
        from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

        torch.set_num_threads(threads)
        self.frontend = WhisperFeatureExtractor.from_json_file(str(Path(directory)/"preprocessor_config.json"))
        self.tokenizer = Tokenizer.from_file(str(Path(directory)/"tokenizer.json"))
        self.model = WhisperForConditionalGeneration.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32).cpu().eval()
        self.versions = dict(torch=torch.__version__, transformers=transformers.__version__, threads=threads)
        self.prompts = {language: torch.tensor([[self.tokenizer.token_to_id("<|"+tag+"|>") for tag in
                        ("startoftranscript", language, "transcribe", "notimestamps")]]) for language in LANGUAGES}
        self.parts = 0

    def __call__(self, pcm, language):
        import numpy as np
        import torch
        from torchaudio.functional import resample

        with torch.inference_mode():
            x = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype("float32")) / 32768
            texts = []
            for part in windows(resample(x, 24000, 16000)):
                features = self.frontend(part.numpy(), sampling_rate=16000, return_tensors="pt",
                                         return_attention_mask=True)
                result = self.model.generate(input_features=features.input_features,
                                             attention_mask=features.attention_mask,
                                             pad_token_id=self.model.config.eos_token_id,
                                             decoder_input_ids=self.prompts[language],
                                             do_sample=False, num_beams=1, max_new_tokens=444)
                texts.append(self.tokenizer.decode(result[0].tolist(), skip_special_tokens=True).strip())
                self.parts += 1
            return " ".join(texts)
