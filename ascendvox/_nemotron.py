"""Register only the installed nemotron provider."""
from ._nvidia_speech import provider

PROVIDER = provider("nemotron")
