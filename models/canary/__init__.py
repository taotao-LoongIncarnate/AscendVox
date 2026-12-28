"""Canary 2 prompt and decoder contracts. Importing them does not load PyTorch."""

from .aggregate import load_aggregate
from .longform import LongResult, LongSegment, transcribe_long
from .prompt import PromptCodec, decoder_spec


def build_decoder(cfg, *, codec=None):
    """Construct the NeMo-keyed decoder. The caller loads and verifies all weights."""
    from .decoder import Decoder
    return Decoder(decoder_spec(cfg), codec=codec)


__all__ = ["PromptCodec", "build_decoder", "decoder_spec", "load_aggregate", "LongResult", "LongSegment",
           "transcribe_long"]

from ..fastconformer import routes

ROUTES = routes("canary")
