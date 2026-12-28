"""Stateful phone codecs. Keep one instance per utterance and direction."""
from ._phone_decoder import PhoneDecoder
from ._phone_encoder import CODECS, TelephonyEncoder, _alaw, _mulaw, _SHIFT, _TAPS

# The low-level G.711 helpers above are also used by the listening tools.
__all__ = ["CODECS", "PhoneDecoder", "TelephonyEncoder"]
