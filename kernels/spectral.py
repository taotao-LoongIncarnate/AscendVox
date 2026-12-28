"""Backend-injected real DFT projection for aligned FP32 matrix engines."""


def tables(torch, np, window, fft_size, mel, device):
    """Compile a centered real window and this export's Mel bank.

    A shorter window is centered in the FFT span. The caller supplies a
    [positive-frequency bins, features] matrix. Pad the reduction dimension
    to 16 without changing the amplitude of any positive-frequency bin.
    """
    size = window.numel()
    if (window.ndim != 1 or window.device.type != "cpu" or window.dtype != torch.float32
            or type(fft_size) is not int or fft_size % 2 or not 0 < size <= fft_size <= 4096
            or mel.ndim != 2 or mel.shape[0] != fft_size//2+1 or mel.dtype != torch.float32
            or mel.device.type != "cpu" or not window.isfinite().all() or not mel.isfinite().all()):
        raise ValueError("expected finite CPU FP32 window and matching real DFT Mel bank")
    columns = (mel.size(0)+15)//16*16
    start = (fft_size-size)//2
    t = np.arange(start, start+size, dtype=np.float64)
    phase = (-2 * np.pi / fft_size) * t[:, None] * np.arange(columns)
    basis = np.concatenate((np.cos(phase), np.sin(phase)), axis=1)
    kernel = torch.from_numpy(basis).float().mul_(window[:, None])
    filters = torch.zeros(columns, mel.shape[-1], dtype=torch.float32, device="cpu")
    filters[:mel.size(0)].copy_(mel)
    return kernel.to(device), filters.to(device)


def project(windows, kernel, filters, exponent=2):
    """Return [batch, frames, features]. Framing and normalization belong to each model."""
    spectra = windows.contiguous().view(-1, kernel.size(0)) @ kernel
    real, imag = spectra.chunk(2, dim=1)
    power = real.square().add_(imag.square())
    if exponent != 2:
        power = power.pow(exponent*.5)
    return (power @ filters).view(windows.size(0), windows.size(1), -1)
