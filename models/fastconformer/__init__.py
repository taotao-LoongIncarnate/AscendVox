"""Shared, inference-only NVIDIA FastConformer components. No framework import at discovery."""


def routes(family):
    result = {("transcribe", "single"): "transcribe", ("transcribe", "batch"): "offline"}
    if family == "canary":
        result.update({("translate", "single"): "transcribe", ("translate", "batch"): "offline"})
    if family == "nemotron":
        result[("transcribe", "stream")] = "online"
    return result
