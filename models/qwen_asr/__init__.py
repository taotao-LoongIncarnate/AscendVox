"""Reserved input contract. Verify a specific export before selecting any operator."""
from dataclasses import dataclass

from models import RESERVED


@dataclass(frozen=True)
class QwenASRConfig:
    encoder_revision: str
    decoder_revision: str
    tokenizer_revision: str
    audio_token_ids: tuple[int, ...]
    max_audio_frames: int
    context_limit: int


FAMILY = "qwen_asr"
REQUIRES = RESERVED[FAMILY]
