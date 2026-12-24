"""FG with an opt-in host front end. No changes to reference, encoder, KV or decoder."""
import backend157
from feature165 import Front165

MODE="FG-fft"

def options(config):
    if config.get("mode") != MODE or config.get("model") != "naijavox":
        raise ValueError("FG-fft requires NaijaVox")
    return dict(config,mode="FG")

def validate_options(config):
    return backend157.validate_options(options(config))

class Aligned:
    def __init__(self,owner):
        self.owner=owner
        e=owner._engine
        e.fe=Front165(e.fe)
    @property
    def metadata(self):
        return dict(self.owner.metadata,mode=MODE,frontend="fft4_full_mel",base_mode="FG")
    def transcribe(self,pcm16,language):
        return self.owner.transcribe(pcm16,language)
    def close(self):
        self.owner.close()

def build(config):
    owner=backend157.build(options(config))
    try:
        return Aligned(owner)
    except BaseException:
        owner.close()
        raise

