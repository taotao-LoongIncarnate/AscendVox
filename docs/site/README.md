# Build the documentation offline

[English home](../../README.md) · [中文首页](../../README.zh-CN.md) · [Player](../demo.md)

Use this source archive or checkout on Linux with CPython 3.11 or 3.12. The renderer needs two pure Python dependencies and no installed SDK, Git history, framework, weights, audio libraries or device. Begin at the repository root.

```bash
export ROOT="$PWD" WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/docs"
"$WORK/docs/bin/python" -Im pip download --only-binary=:all: --require-hashes \
  -r docs/site/requirements.lock -d "$WORK/tools"
"$WORK/docs/bin/python" -Im pip install --no-index --find-links "$WORK/tools" \
  --require-hashes -r docs/site/requirements.lock
"$WORK/docs/bin/python" -IB tools/build_docs.py --output "$WORK/site"
"$WORK/docs/bin/python" -IB tests/test_docs.py
```

After the first download, keep the wheel directory for disconnected builds. Open `index.html` or `zh/index.html` from the output folder. On managed browsers that prohibit local file navigation, run `python3 -IBS -m http.server 8000 --bind 127.0.0.1 --directory "$WORK/site"` and open `http://127.0.0.1:8000/`. Point the command only at the generated site and stop it after use. The search, language links, release navigation and transcript replay use relative paths. The previous version link opens its published release on GitHub when online. No network is needed for page rendering. The builder accepts only the [reviewed source list](pages.txt), escapes source examples and refuses unresolved links and anchors. Listed HTML examples are shown as source. Use the standalone examples or corresponding native kit to run them.

## Include the reviewed audio

Use the same [first run](../start.md) twice, once for `cosyvoice2` and once for `nemotron`. Set `VOICE` and `STREAM` to the two work directories. `TTS` and `ASR` below refer to the directories containing `result.json`. For candidate runs they end in `run/sdk`. For public dev1 they end in `run`. Keep the two model environments separate.

```bash
export TTS="$VOICE/run/sdk" ASR="$STREAM/run/sdk"
cd "$ROOT"
python3.12 -IBS tools/demo_media.py --samples "$STREAM/samples" \
  --voice "$TTS" --stream "$ASR" --output "$WORK/media"
"$WORK/docs/bin/python" -IB tools/build_docs.py --demo "$WORK/media" --output "$WORK/listen"
```

A different runtime, FFT library or speech generator may yield different samples. Only the exact reviewed four WAV files and trace are admitted. An unrecognized output remains local. For maintainers, `--review` instead of `--output` prints metadata for a new review. Check voice provenance, terms, transcripts, WAV bytes and the model version before updating [demo.json](demo.json). Never auto-approve a new sample. Keep recordings, media directories, site output and models out of the repository.

## 中文说明

首段命令在独立 Python 环境构建。首次下载后保留两个依赖 wheel 即可离线重建。浏览器直接打开 `zh/index.html`，搜索、字幕回放和站内跳转无需联网。旧版本导航指向公开发行页。若浏览器禁用本地文件，可用 `python3 -IBS -m http.server 8000 --bind 127.0.0.1 --directory "$WORK/site"` 临时提供本机访问，结束后停止服务。若需要试听，分别完成 [CosyVoice 2 和 Nemotron 首跑](../start.zh-CN.md)，再按上节生成受检音频目录并加 `--demo` 构建。只有与人工审核记录完全相符的四个 WAV 文件会进入站点。
