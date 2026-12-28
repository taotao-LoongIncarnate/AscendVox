"""Make a separate offline archive of the pinned, unmodified CosyVoice2-0.5B inference files."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deployment.cosyvoice2.package import ROOT, read, rows
from deployment.cosyvoice2.verify import digest, require
from sdk._files import _new_file
from tools.cv2_fetch import FILES, README, REVISION

BASE = "CosyVoice2-0.5B"
SOURCE = f"https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B/tree/{REVISION}"
GUIDE = f"""# CosyVoice2-0.5B · offline inference files

FunAudioLLM released [CosyVoice2-0.5B]({SOURCE}) under the Apache License 2.0 according to the model card. This independent distribution includes the 13 unmodified inference files selected by AscendVox, the unmodified upstream model card as MODEL-CARD.txt and a copy of the license. The model card describes upstream software. Use the commands in the AscendVox kit to run this copy. The kit and any reference audio have separate permissions.

Verify the archive against the SHA-256 received from your provider. Extract both archives into a fresh private directory. From the AscendVox-CosyVoice2 directory, run

```bash
MODEL="$(cd ../CosyVoice2-0.5B/model && pwd -P)" &&
bash start.sh --verify-model --model-dir "$MODEL"
```

After verification, pass `--model "$MODEL"` in place of `--download`. Use an authorised speaker recording. Do not run scripts or install packages from the model card.

## 离线推理文件

来源为 [FunAudioLLM 发布的固定版本]({SOURCE})。上游模型卡声明许可为 Apache 2.0。归档保留原始 13 个推理文件、模型卡原文和许可证。模型卡介绍上游实现。部署时直接按 AscendVox 套件说明操作，无需额外安装模型卡中的程序。请独立确认软件许可和参考音频授权。

按发行方提供的 SHA-256 核验归档，将套件和本包解到同一个新的私有目录。在 AscendVox-CosyVoice2 目录内执行上方命令。校验通过后，用 `--model "$MODEL"` 替换启动命令中的 `--download`。
"""


class _Reader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.hash.update(data)
        return data


def _add(archive, name, stream, size, pin=None):
    info = tarfile.TarInfo(BASE + "/" + name)
    info.mode = 0o600
    info.size = size
    reader = _Reader(stream)
    archive.addfile(info, reader)
    actual = reader.hash.hexdigest()
    require(not stream.read(1) and (pin is None or actual == pin), "unexpected file content for " + name)
    return actual


def build(model, output, card=None):
    model = model.resolve(strict=True)
    card = (card or model / "README.md").absolute()
    output = output.absolute()
    require(output.resolve() == output and not output.is_relative_to(model), "choose a separate archive path")
    members = {f"model/{name}": (model / name, *spec) for name, spec in FILES.items()}
    members["MODEL-CARD.txt"] = (card, *README)
    pins = {}
    with _new_file(output) as f, tarfile.open(fileobj=f, mode="w:", format=tarfile.GNU_FORMAT,
                                             copybufsize=1024 * 1024) as archive:
        for name, (path, size, expected) in sorted(members.items()):
            require(path.is_file() and path.resolve() == path and path.stat().st_size == size,
                    "missing or unexpected file for " + name)
            with path.open("rb") as stream:
                pins[name] = _add(archive, name, stream, size, expected)
        for name, data in (("Apache-2.0.txt", read(ROOT / "licenses/Apache-2.0.txt")),
                           ("START-HERE.md", GUIDE.encode("utf-8"))):
            pins[name] = _add(archive, name, io.BytesIO(data), len(data))
        index = rows(pins)
        _add(archive, "SHA256SUMS", io.BytesIO(index), len(index))
    return digest(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-card", type=Path, help="original README.md from the same revision")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        print(build(args.model_dir, args.output, args.model_card))
    except (ValueError, OSError, tarfile.TarError) as exc:
        parser.error(str(exc))
