"""Reserved input contract. Chunk caches need independent lifetime tests."""
from dataclasses import dataclass

from models import RESERVED


@dataclass(frozen=True)
class ParaformerConfig:
    feature_bins: int
    frame_stack: int
    frame_stride: int
    vocabulary_revision: str
    predictor_threshold: float
    chunk_frames: int | None


FAMILY = "paraformer"
REQUIRES = RESERVED[FAMILY]
