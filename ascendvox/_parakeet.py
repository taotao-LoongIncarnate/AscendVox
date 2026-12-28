"""Register only the installed parakeet provider."""
from ._nvidia_speech import provider

PROVIDER = provider("parakeet")
