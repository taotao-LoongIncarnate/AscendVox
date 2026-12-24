"""Identical STFT tile from E366. Left halo belongs to the cumulative PCM."""
def tile(front, x, cut, k):
    """Use only new waveform support, including the old left halo.

    cut is zero or a positive multiple of four. With cut>0 the left halo
    consists of real samples, never a reflection of the new chunk. Preserve
    the old final discarded transform as well as the right reflect pad.
    """
    t = front.t
    first = cut * 160 - 200
    stop = k * 160
    if not (0 <= cut < k <= 3000 and cut % 4 == k % 4 == 0 and stop >= x.size):
        raise ValueError('invalid FFT segment')
    if cut == 0:
        wave = t.zeros((1, stop), dtype=t.float32, device='cpu')
        wave[0, :x.size].copy_(t.from_numpy(x))
    else:
        wave = t.zeros((1, stop - first + 200), dtype=t.float32, device='cpu')
        wave[0, :x.size-first].copy_(t.from_numpy(x[first:]))
        if stop - x.size <= 200:
            wave[..., -200:].copy_(wave[..., -401:-201].flip(-1))
    z = t.stft(wave, 400, 160, window=front.win, center=(cut == 0),
               pad_mode='reflect', return_complex=True)[..., :-1]
    return z.abs().square_()


