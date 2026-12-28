"""Register only the installed canary provider."""
from ._nvidia_speech import provider

PROVIDER = provider("canary")
