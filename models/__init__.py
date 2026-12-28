"""Model families. Importing this package never loads checkpoints or a device."""

# A stable description stays available without importing unfinished model packages.
from types import MappingProxyType

RESERVED = MappingProxyType({
    "sensevoice": ("verify checkpoint and frontend", "define language and event tokens",
                  "implement encoder and CTC decoding", "test utterance boundaries and output tags"),
    "paraformer": ("verify frontend and vocabulary", "implement predictor and non-autoregressive decoder",
                  "test length estimates, endpoint behavior and optional chunk state"),
    "qwen_asr": ("verify audio frontend and encoder/decoder bridge", "implement prompts and token budgets",
                "define KV allocation and stop policy", "test multilingual accuracy and memory limits"),
})
