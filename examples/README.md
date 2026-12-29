# Runnable examples

Start at [one CPU request](../docs/start.md) or [在本机首次推理](../docs/start.zh-CN.md). Use the scripts from this revision with an installed wheel in an external working directory. No example needs a private service.

| Script | Purpose |
| --- | --- |
| [checkpoint.py](checkpoint.py) | Print terms and [immutable inputs](checkpoints.json), download after review, or verify a dedicated local directory. |
| [samples.py](samples.py) | Produce two short, synthetic Flite SLT WAVs and matching UTF-8 text files. |
| [first_run.py](first_run.py) | Prepare a clean CPU environment, check the selected package and run the chosen model. |
| [infer.py](infer.py) | Run a local SDK request with several model-specific paths. Writes a new result directory. |
| [stream_nemotron.py](stream_nemotron.py) | Feed mono PCM16 WAV data in 80 ms increments and flush each update as one JSON line. |
| [transcribe_local.py](transcribe_local.py) | Use a local Whisper export. |

For a browser without a server see [the offline player](../docs/demo.md). For live synthesis with your own service see the [gateway example](../docs/cosyvoice2-gateway.md) and [duplex protocol](../docs/cosyvoice2-duplex.md).
