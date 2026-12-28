"""Reserved input contract. No checkpoint loader or inference implementation."""
from dataclasses import dataclass

from models import RESERVED


@dataclass(frozen=True)
class SenseVoiceConfig:
    sample_rate: int
    feature_bins: int
    tokenizer_revision: str
    language_ids: tuple[int, ...]
    event_tokens: tuple[int, ...]


FAMILY = "sensevoice"
REQUIRES = RESERVED[FAMILY]
