"""Shared playback simulator for Studio and offline listening trials."""
from .telephony import _alaw, _mulaw, _TAPS, _SHIFT


def expand_g711(code, codec):
    """Decode one G.711 octet to signed PCM16 for offline listening simulation."""
    if codec not in ("mulaw", "alaw"):
        raise ValueError("expected a G.711 codec")
    bits = code ^ (0xff if codec == "mulaw" else 0x55)
    exponent, fraction = (bits >> 4) & 7, bits & 15
    if codec == "mulaw":
        magnitude = ((132 + 8*fraction) << exponent) - 132
        return -magnitude if bits & 128 else magnitude
    magnitude = (8 + 16*fraction + (256 if exponent else 0)) << max(0, exponent-1)
    return magnitude if bits & 128 else -magnitude


def preview_tables():
    """Provide Studio with the FIR and exact integer transfer curves of this encoder."""
    def curve(encode, name):
        # Ordered runs of signed PCM inputs mapping to one G.711 octet.
        rows = []
        for sample in range(-32768, 32768):
            code = encode(sample)
            if not rows or rows[-1][1] != code:
                rows.append((sample, code, expand_g711(code, name)))
        return rows

    return dict(taps=_TAPS, scale=1 << _SHIFT, mulaw=curve(_mulaw, "mulaw"), alaw=curve(_alaw, "alaw"))
