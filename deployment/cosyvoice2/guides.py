"""Render source links to their destinations in a generated native kit."""
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
LINKS = {
    "START-HERE.md": {"CLIENT.md": "client/README.md", "api.py": "client/openapi.json"},
    "ONLINE.md": {"CLIENT.md": "client/README.md"},
    "OPERATIONS.md": {"CLIENT.md": "client/README.md", "api.py": "client/openapi.json"},
    "CLIENT.md": {"api.py": "openapi.json"},
    "FIRST-RUN.md": {
        "CLIENT.md": "AscendVox-CosyVoice2/client/README.md",
        "snapshot.py": "CosyVoice2-0.5B/START-HERE.md",
        **{k: "AscendVox-CosyVoice2/" + k for k in ("START.html", "VOICE.html", "OPERATIONS.md", "START-HERE.md")},
    },
}


def render(name):
    links = LINKS[name]
    path = HERE / name
    if path.is_symlink():
        raise ValueError("linked guide")
    text = path.read_text(encoding="utf-8")
    for source, target in links.items():
        text, n = re.subn(r"\]\(" + re.escape(source) + r"(?=[)#])", "](" + target, text)
        if not n:
            raise ValueError("review guide destinations: " + source)
    return text.encode("utf-8")


if __name__ == "__main__":
    sys.stdout.buffer.write(render("FIRST-RUN.md"))
