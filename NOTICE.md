# AscendVox and third-party notices

AscendVox contributors license their original code under the MIT License.
The full text appears below so that it travels with the SDK. Retain the
licenses, notices and attribution of upstream components. Model weights,
voice permissions and third-party software have separate terms.

## Project license

    MIT License

    Copyright (c) 2026 AscendVox contributors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Model assets

The separately supplied model metadata includes configuration files, tokenizer assets and upstream model cards. The [model lock file](app/kit/app/fullserve157/_full157/models.lock.json) identifies the expected files. Obtain weights separately from their publishers.

| Upstream revision | Use | License |
| --- | --- | --- |
| [OpenAI Whisper Large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) | General inference metadata and tokenizer | [Apache 2.0](licenses/Apache-2.0.txt) |
| [Axiveri NaijaVox-2.0](https://huggingface.co/Axiveri/NaijaVox-2.0/tree/22b94de94e59419cc9d6e25e6eaeceb1f1c42d00) | Short speech and fast batch profiles | [Apache 2.0](licenses/Apache-2.0.txt) |
| [OpenAI Whisper Large-v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | Reference backend metadata | [OpenAI MIT](licenses/OpenAI-MIT.txt) |

These licenses cover their respective upstream materials. See the [OpenAI Whisper license](https://github.com/openai/whisper/blob/main/LICENSE). The fixed high-performance profiles require specific model layouts. The [registered backend](docs/whisper-import.md) also supports other Whisper sizes. Review each checkpoint and adapter license separately before distribution.

## Runtime and build inputs

- The offline runtime archive contains batch processing code, ARM64 libraries and precomputed tables. The short-speech runtime also uses precomputed tables. The build verifies the pinned digests before packaging.
- The Docker build retrieves [CANN 8.5.1 image layers](deployment/image/cann-arm64.json) from AscendHub and [Python wheels](deployment/image/dependencies.json) from PyPI. Each dependency is subject to its publisher's terms.
- Optional script conversion uses [OpenCC-Python](https://pypi.org/project/opencc-python-reimplemented/0.1.7/) and its bundled dictionaries. The original wheel includes the [Apache 2.0](licenses/Apache-2.0.txt) text in `opencc_python_reimplemented-0.1.7.dist-info/LICENSE.txt`. The dependency layer preserves the package files, dictionaries and license.
- The local [Python compatibility package](app/faster_whisper/) implements a subset of the [faster-whisper](https://github.com/SYSTRAN/faster-whisper) API for Ascend. Use separate environments for the two implementations because both import as `faster_whisper`.
- Optional local voice activity detection follows the [faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1) endpoint rules and uses a separately supplied [Silero VAD](https://github.com/snakers4/silero-vad) v6 model and [ONNX Runtime](https://github.com/microsoft/onnxruntime) CPU package. Retain their respective licenses when obtaining or distributing those materials.
- Project names and trademarks belong to their respective owners.
- The optional [CPU images](deployment/cpu/README.md) use a pinned official
  Python image with Debian packages and separately sourced wheels from
  PyPI and PyTorch. See [Whisper](deployment/cpu/whisper.lock) and
  [CosyVoice 2](deployment/cpu/cosyvoice2.lock) for the exact artifacts.
  Review the license files in each wheel, base image and system package
  before sharing an image or wheelhouse.

## Speech synthesis

See the [CosyVoice 2 source and model notices](licenses/CosyVoice-NOTICE.md).

## NVIDIA speech models

For Parakeet, Nemotron Speech and Canary, see the
[checkpoint and license references](licenses/NVIDIA-Speech-NOTICE.md).
The model names identify compatible checkpoints. The SDK does not
include the weights or grant permission to redistribute them.
