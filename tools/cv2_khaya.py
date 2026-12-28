"""Local, CPU-only readback of Ghanaian evaluation material with KhayaAI."""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

MODEL = "KhayaAI/w2v-bert-ada_ewe_fat_fra_gaa_nzi_twi_en"
REVISION = "dc36c0349660bf63a29b4596859e15e3daa00d46"
# The model card defines one steering frame in feature space. Index 2
# specifically denotes Asante Twi. No dialect detection or translation.
PREFIXES = {"tw": 2, "ee": 5, "en": 6, "fat": 7}
FILES = {
    "added_tokens.json": (30, "d5c270ce642ab079c5be09fcbeea5626143a8af8f603b97c5f9b61f121b15197"),
    "config.json": (1864, "29d2b0b5d82de0338238fe873d641c21ae912fa0d6b3a9de58e079984b672f74"),
    "preprocessor_config.json": (275, "8e6281aad64f97e40534135a59dcc5d33571efae376f2a25adf5551951897ab4"),
    "special_tokens_map.json": (548, "12c86eceae1dfbb1cc4f06436f634fa05d25fdd0bdce735262437eb3d7925d91"),
    "tokenizer_config.json": (1130, "63be1e73ea403f2bae9fab385071148cfd470d4070fad4236d6d539fb74d8e8e"),
    "vocab.json": (992, "81f9365cf754b76540d85021697d995826410c4fbc42cc1a0fbc2fd88476f533"),
    "model.safetensors": (2423171260, "8c7b10b3349c150da5004ebb8ec3f45a6c362ca2fb99f4a334ed834d39e40102"),
}


def snapshot(directory):
    root = Path(directory)
    pins = {}
    for name, (size, digest) in FILES.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError("missing or unexpected KhayaAI asset " + name)
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("KhayaAI checksum mismatch " + name)
        pins[name] = digest
    raw = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    return dict(model=MODEL, revision=REVISION, snapshot_sha256=sha256(raw).hexdigest())


class Khaya:
    units = {lang: "word" for lang in PREFIXES}

    def __init__(self, directory, threads=2):
        self.identity = snapshot(directory)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        import transformers
        from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

        torch.set_num_threads(threads)
        self.processor = Wav2Vec2BertProcessor.from_pretrained(directory, local_files_only=True)
        self.model = Wav2Vec2BertForCTC.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32).cpu().eval()
        self.versions = dict(torch=torch.__version__, transformers=transformers.__version__, threads=threads)
        self.parts = 0

    def __call__(self, pcm, language):
        import numpy as np
        import torch
        from torchaudio.functional import resample
        from tools.cv2_naija import windows

        with torch.inference_mode():
            x = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype("float32")) / 32768
            texts = []
            for part in windows(resample(x, 24000, 16000)):
                features = self.processor(part.numpy(), sampling_rate=16000, return_tensors="pt").input_features
                prefix = features.new_zeros((1, 1, features.shape[-1]))
                prefix[0, 0, PREFIXES[language]] = 1
                logits = self.model(input_features=torch.cat([prefix, features], dim=1)).logits
                texts.append(self.processor.batch_decode(logits.argmax(-1))[0].strip())
                self.parts += 1
            return " ".join(texts)
