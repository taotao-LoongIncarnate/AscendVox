# Models and third-party software

## Model assets

[Model metadata](model-assets/) includes configuration files, tokenizer assets and upstream model cards. The [model lock file](app/kit/app/fullserve157/_full157/models.lock.json) identifies the expected files. Obtain weights separately from their publishers.

| Upstream revision | Use | License |
| --- | --- | --- |
| [OpenAI Whisper Large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) | General inference metadata and tokenizer | [Apache 2.0](licenses/Apache-2.0.txt) |
| [Axiveri NaijaVox-2.0](https://huggingface.co/Axiveri/NaijaVox-2.0/tree/22b94de94e59419cc9d6e25e6eaeceb1f1c42d00) | Short speech and fast batch profiles | [Apache 2.0](licenses/Apache-2.0.txt) |
| [OpenAI Whisper Large-v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | Reference backend metadata | [OpenAI MIT](licenses/OpenAI-MIT.txt) |

These licenses cover their respective upstream materials. See the [OpenAI Whisper license](https://github.com/openai/whisper/blob/main/LICENSE). Registration requires the full Large-v3 architecture.

## Runtime and build inputs

- The offline runtime archive contains batch processing code, ARM64 libraries and precomputed tables. The short-speech runtime also uses precomputed tables. The build verifies the pinned digests before packaging.
- The Docker build retrieves [CANN 8.5.1 image layers](tools/image/cann-arm64.json) from AscendHub and [Python wheels](tools/image/dependencies.json) from PyPI. Each dependency is subject to its publisher's terms.
- The local [Python compatibility package](app/faster_whisper/) implements a subset of the [faster-whisper](https://github.com/SYSTRAN/faster-whisper) API for Ascend. Use separate environments for the two implementations because both import as `faster_whisper`.
- Project names and trademarks belong to their respective owners.
