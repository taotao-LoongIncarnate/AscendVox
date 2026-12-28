# DirectKit short speech client · 直通包短句客户端

Use the verified **DirectKit** directory containing `start.sh`. Keep the same account and `ASCENDVOX_HOME`. Supply the directory and full ID from registration. If using `ascendvox.sh direct`, the launcher prints the extracted DirectKit path. Use host Python 3.11 with the standard library. The client only calls `status` and connects to IPv4 loopback.

在已核验的 **DirectKit** 解包目录操作，该目录包含 `start.sh`。统一入口 `ascendvox.sh direct` 会打印解包路径。沿用启动服务的用户和 `ASCENDVOX_HOME`，使用注册返回的目录和完整模型 ID。客户端用宿主 Python 3.11 标准库，只调用 `status` 并连接本机回环端口。已有服务时跳过 `up`。

You can also run every `bash start.sh` command below as `bash ascendvox.sh direct` from the directory that holds the launcher. Use absolute paths for your data files.

在统一入口所在目录，可将下文的 `bash start.sh` 换成 `bash ascendvox.sh direct`。数据文件用绝对路径。

## Start and send · 启动及请求

```bash
umask 077
REG=/absolute/path/to/registered-directory
ID='replace-with-full-model-id'
bash start.sh up --registered "$REG" --expect-id "$ID" --workers 2 \
  --short-window --batch-size 4 --batch-wait-ms 1
bash start.sh status
```

Start with one worker if memory is limited. Each worker loads a model and shares its queue across two listeners. Two workers require automatic ports. Omit `--short-window` for a full-window comparison on a separate run.

显存有限时先用 `--workers 1`。每个进程各加载一份模型，两个端口共享该进程的队列。双进程用自动端口。另起一轮去掉 `--short-window`，可比较相同输入在完整窗上的质量。

```bash
WORK=$(mktemp -d)
cat > "$WORK/jobs.jsonl" <<'EOF'
{"request_id":"a1","language":"en","path":"/srv/audio/one.wav"}
{"request_id":"a2","language":"en","path":"/srv/audio/two.pcm"}
EOF
bash start.sh short-pool --expect-id "$ID" \
  --manifest "$WORK/jobs.jsonl" --jobs 4 --preview
```

- Replace the paths with **1–4 s**, mono 16 kHz signed PCM16LE WAV or headerless `.pcm` files. Use registered language codes and opaque IDs. Optional `pcm_sha256` covers PCM bytes only. Paths are relative to the manifest. With `--manifest -`, send one JSON object per line on stdin, relative to the working directory.
- 默认每行独立定稿。提供 **1–4 秒**、16 kHz 单声道有符号小端 PCM16 WAV 或无头 `.pcm`，指定已注册的语种，编号避免包含个人信息。可用 `pcm_sha256` 校验不含文件头的音频。相对路径以清单所在目录为准。使用 `--manifest -` 时从标准输入逐行读取，相对路径基于当前目录。
- `--preview` also sends complete prefixes at whole seconds, merging previews within 200 ms of the end into the final. Set `"final":false` on a row to send just one independent preview. **Replace** previous previews. Commit only `ok=true` and `final=true`. `done=true` ends that row, including failures. Add `--show-text` only if transcripts may be logged locally.
- `--preview` 额外发送每个整秒的完整前缀，距结尾不超过 200 毫秒的预览并入定稿。单行指定 `"final":false` 只发一次独立预览。预览整体替换，仅在 `ok=true` 且 `final=true` 时提交。每行最后一个事件带 `done=true`，失败也会结束该行。允许在本机日志显示正文时才加 `--show-text`。

## Reuse a session · 会话复用

From your own script, set `kit` to the trusted DirectKit path and `pcm` to two seconds of raw speech. Pass a complete prefix each time. The client retains no audio between calls.

在自己的脚本中，`kit` 指向可信 DirectKit 目录，`model_id` 为完整模型 ID，`pcm` 是两秒原始语音的字节串。每次给完整前缀，客户端不累加音频。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path(kit) / "examples"))
from short_pool import ShortPool, ClientError

pool = ShortPool(Path(kit) / "start.sh", model_id)
with pool.session("en") as session:
    try:
        preview = session.send(pcm[:32000], final=False)
    except ClientError as exc:
        if exc.code != "no_eos":
            raise
    transcript = session.send(pcm, final=True)
```

New sessions prefer the worker with fewer active sessions in this client, then its less busy listener. One HTTP/1.1 connection stays with the session. `--jobs` bounds simultaneous rows. Results can interleave, so match `line` and `request_id`. Each row has its own session. The CLI sends as fast as possible and does not measure live latency.

新会话优先选本客户端活跃会话较少的进程，再选该进程较空闲的端口，整个会话复用同一条 HTTP 连接。每行独立建立会话。`--jobs` 限制并发处理行数，结果可能交错，按 `line` 和 `request_id` 关联。文件回放尽快发送，不能代表实时延迟。默认每端口最多 64 条连接，需给其他客户和健康检查预留余量。

For more than 64 sessions per port, set the same `--connections-per-port` value (128, 192 or 256) on `up --workers 2 --short-window` and `short-pool`. For example, use `ShortPool(Path(kit) / "start.sh", model_id, connections_per_port=192)` with a matching service. This client uses one process. Reduce `--jobs` or partition distinct inputs across clients if the local file limit is too low. Check the [thread budget](customer-direct.md) first.

每端口超过 64 路时，在 `up --workers 2 --short-window` 和 `short-pool` 两处指定相同的 `--connections-per-port`，可选 128、192、256。Python 客户端的 `connections_per_port` 也须匹配。该示例为单进程，文件描述符不足可减少 `--jobs`，或将清单拆成不重复的多份，交给同机多个客户进程。各进程自行分流，请给总连接数留余量并核对[线程预算](customer-direct.md)。

## Feed a live call · 逐帧接入

For a microphone or telephony gateway, call `session.utterance()` once per utterance. Feed **new bytes only**, in recording order. Convert to mono 16 kHz signed 16-bit little-endian PCM upstream. A 20 ms frame is 640 bytes. Use one consumer per utterance. The following example reuses the two-second `pcm` above.

麦克风或电话网关每句调用一次 `session.utterance()`。按录音顺序交给单个消费者，每次只传新字节。上游先转成 16 kHz 单声道、有符号 16 位小端裸 PCM。20 毫秒一帧为 640 字节。下面复用上文两秒的 `pcm`。

```python
with pool.session("en") as session:
    u = session.utterance()
    preview = None
    for offset in range(0, len(pcm), 640):
        final = offset + 640 >= len(pcm)
        try:
            text = u.feed(pcm[offset:offset + 640], final=final)
        except ClientError as exc:
            if not final and exc.code == "no_eos":
                continue
            raise
        if final:
            transcript = text
        elif text is not None:
            preview = text
```

At 1, 2 and 3 seconds the client submits a complete prefix and returns replacement text. Other frames return `None`. A final consumes all remaining audio and takes precedence over a preview. Set `final=True` on the last frame if possible. An explicit `u.feed(b"", final=True)` sends one final request even if a preview of the same length was just submitted. Use `u.cancel()` to discard unfinished audio locally. Regular frames can be up to one second. Total duration must be 1–4 seconds. The caller handles endpointing. For long recordings use the [streaming SDK](customer-stream.md). Network calls block, so keep capture on a separate thread with a bounded queue and signal overflow to the caller.

在第 1、2、3 秒提交完整前缀，返回可直接替换旧预览的文本。其余帧返回 `None`。定稿包含全部音频，优先于同一帧的预览。尽量在最后一帧设置 `final=True`。显式调用 `u.feed(b"", final=True)` 会再提交一次定稿，即使刚发过同长度的预览。中止时用 `u.cancel()` 丢弃本地缓冲。普通帧不超过一秒，全句 1 到 4 秒。由接入方判断句尾，长录音用[流式 SDK](customer-stream.md)。提交时会阻塞。采集宜用独立线程、有界队列并报告溢出。

With the optional service setting `--preview-boost-ms 24`, `feed()` and the CLI `--preview` mark just the first generated preview of each utterance. When sending complete prefixes yourself, use `session.send(pcm[:32000], final=False, first_preview=True)` once. Leave later calls unmarked. The default server and client retain FIFO and omit the header.

服务显式开启 `--preview-boost-ms 24` 后，`feed()` 和命令行 `--preview` 只为每句自动生成的第一段预览添加标记。自行提交完整前缀时，可仅在首段调用一次 `session.send(pcm[:32000], final=False, first_preview=True)`。后续预览和定稿不加标记。默认先进先出，不发送标记。

## Direct and Docker WAV check · WAV 输入

In the validation directory, check the file offline first. Use a 16 kHz mono PCM16 WAV within the host's input duration limit. Passing the container bytes directly to the raw endpoint can produce a successful but incorrect reply. To submit the decoded payload, supply a port, model and language from your own local service.

先在验证包内离线检查文件。使用 16 kHz 单声道 PCM16 WAV，长度需在服务允许的范围内。不要把带 WAV 头的文件直接发给裸音频端点。带上本机服务的端口、完整模型 ID 和语种后才会提交请求。

```bash
python3 -IBS examples/request_wav.py "$WAV"
python3 -IBS examples/request_wav.py "$WAV" --port "$PORT" --model-id "$ID" --language en
```

Use `examples/phone_client.py` with an already segmented 1–4 second mono 8 kHz raw utterance. Select `pcma`, `pcmu` or `s16le`. For local Direct submission, point `KIT` at the extracted DirectKit. See [packet handling](whisper-stream.md). Exit 1 reports a recognition or service issue even when an early 422 was followed by a successful final. Exit 2 indicates an input or setup error. Both clients omit text unless given `--show-text`.

对已切分的 1 到 4 秒单声道 8 kHz 裸电话录音，按实际编码选择上述格式。请求本机 Direct 服务时把 `KIT` 指向解包后的 DirectKit。详见[电话分包](whisper-stream.md)。服务或识别出错时返回 1，即使预览 422 后定稿成功。输入或配置问题返回 2。两个客户端都只在传入 `--show-text` 时显示文本。

```bash
python3 -IBS examples/phone_client.py "$CALL" --codec pcma
python3 -IBS examples/phone_client.py "$CALL" --codec pcma \
    --start "$KIT/start.sh" --expect-id "$ID" --language en
```

## Errors and limits · 错误和边界

No automatic retries. **429** means queue full. Reduce concurrency and back off before any deliberate resubmission. A 422 preview without EOS may be followed by the next prefix or final. Other failures end the row. After a timeout or lost connection, processing may still finish on the server. Exit 1 indicates a failed event, even if the final succeeded. Exit 2 indicates setup or input-stream failure. Check accuracy, missing finals and latency on held-out audio before deployment.

客户端不会自动重发。**429** 表示队列满，降低并发并退避。自动预览遇到 422 未完成解码会继续发下一前缀或定稿，其他失败终止该行。超时、断连后服务端可能仍在处理。任一失败事件返回码为 1，包括随后定稿成功的情况。启动或输入流失败返回 2。短窗可能改变转写，上线前用独立录音验收错词、缺失定稿与延迟。只在自己启动的服务无需继续使用时执行 `bash start.sh stop`。
