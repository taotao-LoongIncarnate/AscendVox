"""Tensor identity and power-of-two int8 scaling. No device imports."""
import hashlib


def tensor_hash(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def fingerprints(params):
    return {k: dict(sha256=tensor_hash(v), dtype=str(v.dtype), shape=list(v.shape))
            for k, v in sorted(params.items())}


def power_of_two_gain(t, radius, *, target=3.94, limits=(-9, 8)):
    row = radius.float().clamp_min(1e-4)
    scale = t.maximum(row * 1.5, t.quantile(row, .98, dim=-1, keepdim=True) / 2)
    return (target / scale).log2().floor().clamp(*limits).exp2()



def validate_calibration(owner, engine, expected_profile, profile, result, params):
    if engine is not owner or expected_profile != profile or not result:
        raise ValueError("wrong native owner or calibrated tensors")
    if result["parameters"] != fingerprints(params):
        raise ValueError("wrong native owner or calibrated tensors")
    return params
