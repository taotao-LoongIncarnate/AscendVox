"""Transcribe complete files through one local AscendVox batch API.

    with ResidentWhisper("/data/tuned", language="en") as model:
        segments, info = model.transcribe("call.wav")
        for segment in segments:
            print(segment.start, segment.end, segment.text)

Use port= to attach explicitly. Only a service started here is drained on close.
Calls finish before returning. Times describe audio slices. The selected model,
decoder and prompts come from the tuning run. No detection or word alignment.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from functools import cache
from itertools import islice
import hashlib
import http.client
import json
import mimetypes
import os
from pathlib import Path
from queue import Full
import runpy
import subprocess
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
from typing import NamedTuple
from weakref import finalize

HERE = Path(__file__).resolve().parent


@cache
def _batch_files():
    return runpy.run_path(str(HERE/"long_batch.py"))


def _array_pcm(audio, limit):
    try:
        import numpy as np
    except ImportError:
        raise TypeError("expected a file path, WAV bytes or a binary WAV stream") from None
    if not isinstance(audio, np.ndarray) or np.ma.isMaskedArray(audio):
        raise TypeError("expected a file path, WAV bytes, binary WAV stream or NumPy array")
    if audio.ndim != 1 or not audio.size or 44 + 2*audio.size > limit:
        raise ValueError("expected a nonempty mono 16 kHz array within the upload limit")
    if audio.dtype.kind == "f" and audio.itemsize == 4:
        if not (audio.min() >= -1 and audio.max() <= 1):
            raise ValueError("float32 audio must be finite and normalized to [-1, 1]")
        # Match audio.decode.pcm16. Scale a copy so caller memory stays unchanged.
        audio = audio * 32768
        np.rint(audio, out=audio)
        audio.clip(-32768, 32767, out=audio)
    elif audio.dtype.kind != "i" or audio.itemsize != 2:
        raise TypeError("expected float32 or int16 audio")
    return memoryview(np.ascontiguousarray(audio, dtype=np.int16)).cast("B")


def _save_wav(dest, pcm):
    import wave
    with wave.open(dest, "wb") as wav:
        wav.setparams((1,2,16000,0,"NONE","NONE"))
        wav.writeframes(pcm)


def _memory_wav(audio, limit):
    """Bound a caller-owned stream or encode mono samples for the existing WAV API."""
    if hasattr(audio, "read"):
        data = bytearray()
        while len(data) <= limit:
            chunk = audio.read(min(131072, limit+1-len(data)))
            if not isinstance(chunk, (bytes, bytearray)):
                raise TypeError("expected a binary WAV stream")
            if not chunk:
                break
            data.extend(chunk)
        return data
    import io
    data = io.BytesIO()
    _save_wav(data, _array_pcm(audio, limit))
    return data.getvalue()


class APIError(RuntimeError):
    """The API rejected the call. No automatic retries."""
    def __init__(self, status, error, headers=None):
        self.status, self.code = status, error["code"]
        headers = headers or {}
        self.request_id = headers.get("X-Request-Id")
        self.order_index = int(headers["X-Order-Index"]) if "X-Order-Index" in headers else None
        self.order_count = int(headers["X-Order-Count"]) if "X-Order-Count" in headers else None
        super().__init__(f"HTTP {status} {self.code}")


class Segment(NamedTuple):
    id: int
    start: float
    end: float
    text: str
    start_sample: int
    end_sample: int


def _drain(proc, owner):
    if owner != os.getpid():  # A forked client does not own its parent's API.
        return
    proc.terminate()  # Only the API. Its resident receives EOF after the queue drains.
    stdout, _ = proc.communicate()
    return stdout, proc.returncode


class ResidentWhisper:
    """One thread-safe synchronous client. Use with or call close().

    A tuning directory discovers a matching service or starts start.sh api.
    Set require_resident=True to disable launch. An explicit port always
    attaches. warmup is a separate startup order for a new service only.
    Give max_wer_rise_pp to apply a new per-group budget to labelled trials
    in an existing directory. The original reports remain unchanged.
    """
    def __init__(self, tuning_dir=None, *, port=None, language=None, expected_id=None,
                 require_resident=False, warmup=None, max_audio_seconds=None, pyav=False,
                 max_batch=None, idle_seconds=None, timeout=600, launcher=None, max_wer_rise_pp=None):
        self._cv = threading.Condition()
        self._active = 0
        self._closed = False
        self._finish = self.warmup = self.exit = None
        self.timeout = timeout
        route = None
        self.reselection = None
        if tuning_dir is not None:
            tuning = Path(tuning_dir).expanduser().resolve(strict=True)
            plan = runpy.run_path(str(HERE/"resident_batch.py"))["selection"](tuning, max_wer_rise_pp)
            self.reselection = plan.reselection
            if expected_id is not None and expected_id != plan.expect_id:
                raise ValueError("different tuning model")
            expected_id, route = plan.expect_id, plan.winner["route"]
            local = runpy.run_path(str(HERE/"local_orders.py"))
            port = local["api_port"](tuning, plan, timeout, port)
            self._session, self._plan = local["SharedSession"], plan
        elif max_wer_rise_pp is not None:
            raise ValueError("a quality budget requires a tuning directory")
        elif port is None:
            raise ValueError("supply a tuning directory or port")
        self.tuning_dir = tuning if tuning_dir is not None else None
        self.owns_service = port is None
        try:
            if self.owns_service:
                if require_resident:
                    raise RuntimeError("start api with the same tuning directory first")
                cmd = ["bash", launcher or HERE.parent.parent/"start.sh", "api", tuning, "--port", "0"]
                for option, value in (("--language", language), ("--warmup", warmup),
                                      ("--max-audio-seconds", max_audio_seconds), ("--max-batch", max_batch),
                                      ("--idle-seconds", idle_seconds), ("--max-wer-rise-pp", max_wer_rise_pp)):
                    if value is not None:
                        cmd += [option, str(value)]
                if pyav:
                    cmd.append("--pyav")
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, start_new_session=True)
                self._finish = finalize(self, _drain, proc, os.getpid())
                event = json.loads(proc.stdout.readline() or b"{}")
                if event.get("event") != "ready":
                    raise RuntimeError(event.get("error", "start.sh api exited before ready"))
                port, self.warmup = event["port"], event["warmup"]
            elif warmup is not None or idle_seconds is not None:
                raise ValueError("warmup and idle_seconds require starting a new API")
            if type(port) is not int or not 1 <= port <= 65535:
                raise ValueError("expected a local API port from 1 to 65535")
            self.port, self.model_id, self.route = port, expected_id, route
            info = self.health()
            self.model_id, self.route = info["model"], info["route"]
            self.languages = tuple(info["languages"])
            self.language = info["language"] if language is None else language
            if self.language is not None and self.language not in self.languages:
                raise ValueError("use a registered language")
            self.max_seconds = info["max_seconds"]
            self.window_seconds = min(self.max_seconds, info.get("window_seconds", self.max_seconds))
            self.max_batch = info.get("max_batch",16)
            if max_batch is not None and self.max_batch < max_batch:
                raise ValueError("existing API has a smaller order limit")
            self.batch_size = info.get("batch_size")
            self._order_min = None
            self._memory_order = info.get("memory_order", False)
            if self.tuning_dir is not None and info.get("single_order"):
                self._order_min = info.get("min_dhi_batch") or min(self.batch_size or 32, self.max_batch, 32)
            self.max_upload_bytes = info.get("max_upload_bytes", 2 << 20)
            if max_audio_seconds is not None and self.max_seconds < max_audio_seconds:
                raise ValueError("existing API has a shorter audio limit")
            if pyav and not info.get("pyav_version"):
                raise ValueError("existing API does not have --pyav enabled")
        except BaseException:
            if self._finish:
                self._finish()
            raise

    @contextmanager
    def _call(self):
        with self._cv:
            if self._closed:
                raise RuntimeError("client is closed")
            self._active += 1
        try:
            yield
        finally:
            with self._cv:
                self._active -= 1
                self._cv.notify_all()

    def _request(self, path, body=None, headers=None):
        # Each response closes the connection. Parallel callers share no sockets.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout, blocksize=131072)
        with closing(conn):
            conn.request("GET" if body is None else "POST", path, body, headers or {})
            with conn.getresponse() as reply:
                data = json.load(reply)
                if reply.status != 200:
                    raise APIError(reply.status, data["error"], reply.headers)
                return data, reply.headers

    @classmethod
    def tune(cls, model, samples, *, out, language=None, from_long=False, pyav=False,
             metadata=None, adapter=None, ct2_tokenizer=None, expect_tokenizer_sha256=None, model_store=None,
             languages=None, expect_base_id=None, expect_sha256=None, expect_adapter_id=None,
             max_wer=None, max_wer_rise_pp=None,
             warmup=None, max_audio_seconds=None, max_batch=None, idle_seconds=None, timeout=600, launcher=None):
        """Measure warm batch candidates with local weights and start the chosen API.

        Give a new output directory. Later sessions can call ResidentWhisper(out)
        directly, even if the source files are no longer available. For raw
        weights, languages restricts the registered prompts. The singular
        language sets the default for requests. Supply a known expect_base_id
        to verify or reuse a registration made with the same prompt set.
        """
        root = Path(out).expanduser().resolve()
        entry = launcher or HERE.parent.parent/"start.sh"
        cmd = ["bash",entry,"optimize",model,samples,"--mode","batch","--objective","warm","--out",root]
        if from_long:
            cmd.append("--from-long")
            if pyav:
                cmd.append("--pyav")
        if languages is not None:
            if isinstance(languages, (str, bytes)) or not (languages := tuple(languages)):
                raise ValueError("languages must be a nonempty sequence of language codes")
            cmd += ["--languages", *languages]
        for flag, value in (("--language",language),("--metadata",metadata),("--adapter",adapter),("--model-store",model_store),
                            ("--expect-base-id",expect_base_id),("--expect-sha256",expect_sha256),
                            ("--expect-adapter-id",expect_adapter_id),
                            ("--ct2-tokenizer",ct2_tokenizer),("--expect-tokenizer-sha256",expect_tokenizer_sha256),
                            ("--max-wer",max_wer),
                            ("--max-wer-rise-pp",max_wer_rise_pp)):
            if value is not None:
                cmd += [flag,str(value)]
        result = subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE)
        if result.returncode == 2 and result.stdout:
            try:
                failure = json.loads(result.stdout)
            except ValueError:
                failure = None
            if isinstance(failure,dict) and failure.get("event") == "tuning" and failure.get("status") == "incomplete":
                raise RuntimeError(f"{failure['stage']} ({failure['reason']}). {failure['action']}")
        if result.returncode not in (0,1) or not result.stdout:
            raise RuntimeError("tuning did not finish. Check the input paths and use a new output directory")
        report = json.loads(result.stdout)
        if result.returncode or report.get("status") != "selected":
            raise RuntimeError(f"tuning: {report.get('reason','no selection')}. Review {root/'report.json'}")
        return cls(root,language=language,expected_id=report["model_id"],warmup=warmup,pyav=pyav,
                   max_audio_seconds=max_audio_seconds,max_batch=max_batch,idle_seconds=idle_seconds,
                   timeout=timeout,launcher=entry)

    def health(self):
        """Refresh the current service status and check its model and route."""
        with self._call():
            data, _ = self._request("/health")
            if (data["status"] != "ready" or data["host"] != "127.0.0.1" or data["port"] != self.port
                    or self.model_id not in (None, data["model"]) or self.route not in (None, data["route"])):
                raise RuntimeError("wrong API model, route or port")
            return data

    def transcribe(self, audio, *, language=None):
        """Upload a path, WAV bytes, binary WAV stream or 1-D 16 kHz NumPy array.

        Arrays contain normalized float32 or signed int16 mono samples. A binary
        stream is read from its current position and left open. Return (segments, info).
        """
        lang = self.language if language is None else language
        if lang not in self.languages:
            raise ValueError("specify a registered language")
        path = isinstance(audio, (str, os.PathLike))
        with self._call(), (Path(audio).expanduser().open("rb") if path else nullcontext(audio)) as body:
            if not path and not isinstance(body, (bytes, bytearray)):
                body = _memory_wav(body, self.max_upload_bytes)
            size = os.fstat(body.fileno()).st_size if path else len(body)
            if not 0 < size <= self.max_upload_bytes:
                raise ValueError(f"upload must be 1 to {self.max_upload_bytes} bytes")
            kind = None if not path or body.name.lower().endswith(".wav") else mimetypes.guess_type(body.name)[0]
            headers = {"Content-Type":kind or "audio/wav", "Content-Length":str(size),
                       "X-Language":lang, "X-Model-Id":self.model_id, "X-Response-Format":"verbose_json"}
            data, reply = self._request("/v1/audio/transcriptions", body, headers)
        return self._result(data, reply, lang)

    def _result(self, data, reply, lang):
        if (data["timestamp_basis"] != "audio_slices" or data["language"] != lang
                or not data["segments"] or not data["text"].strip() or not reply["X-Request-Id"]):
            raise RuntimeError("incomplete or mismatched transcription")
        segments = tuple(Segment(**s) for s in data.pop("segments"))
        info = SimpleNamespace(**data, model_id=self.model_id, route=self.route, request_id=reply["X-Request-Id"])
        if "X-Order-Index" in reply:
            info.order_index = int(reply["X-Order-Index"])
            info.order_count = int(reply["X-Order-Count"])
        return segments, info

    def _order_rows(self, inputs, stack):
        """Pin every row before admission. Only caller-owned paths pass through."""
        jobs, work = [], None
        for i,(audio,lang) in enumerate(inputs):
            if lang not in self.languages:
                raise ValueError("specify a registered language")
            source = None
            if isinstance(audio, (str, os.PathLike)):
                source = Path(audio).expanduser().resolve(strict=True)
                if (not source.is_file() or source.suffix.lower() != ".wav"
                        or not 0 < source.stat().st_size <= self.max_upload_bytes):
                    raise ValueError("expected a local WAV within the upload limit")
                audio = source.read_bytes()
            elif not self._memory_order:
                raise ValueError("this API does not support in-memory orders. Use transcribe_many")
            elif hasattr(audio,"read"):
                raise TypeError("use transcribe_many for streams")
            if isinstance(audio,(bytes,bytearray)):
                if not 0 < len(audio) <= self.max_upload_bytes:
                    raise ValueError("expected a WAV within the upload limit")
                pcm, codec = _batch_files()["LONG"]["TABLE"]["unpack_wav"](memoryview(audio))
                if int.from_bytes(audio[4:8],"little")+8 != len(audio) or codec != "pcm16k" or len(pcm)%2:
                    raise ValueError("expected a mono PCM16 16 kHz WAV")
            else:
                pcm = _array_pcm(audio, min(self.max_upload_bytes, 44+32000*self.window_seconds))
            if not 32000 <= len(pcm) <= 32000*self.window_seconds:
                raise ValueError(f"expected 1 to {self.window_seconds} seconds of audio")
            row = dict(request_id=f"clip-{i}", language=lang, samples=len(pcm)//2,
                       pcm_sha256=hashlib.sha256(pcm).hexdigest())
            if source is None:
                if work is None:
                    work = Path(stack.enter_context(TemporaryDirectory(prefix="av-submit-"))).resolve()
                target = work/f"{i}.wav"
                _save_wav(str(target), pcm)
                row["temporary_path"] = str(target)
            else:
                row["path"] = str(source)
            jobs.append(row)
        return jobs

    def _inputs(self, recordings, language, languages, *, order=False):
        if (isinstance(recordings,(str,bytes,bytearray,os.PathLike))
                or hasattr(recordings,"read") or hasattr(recordings,"__array_interface__")):
            raise TypeError("give an iterable of recordings or use transcribe for one file")
        if order:
            recordings = list(islice(recordings, self.max_batch+1))
            if not 1 <= len(recordings) <= self.max_batch:
                raise ValueError(f"give 1 to {self.max_batch} recordings")
        if languages is None:
            lang = self.language if language is None else language
            return ((audio,lang) for audio in recordings)
        if (language is not None or not isinstance(recordings,(list,tuple))
                or not isinstance(languages,(list,tuple)) or len(languages)!=len(recordings)
                or any(code not in self.languages for code in languages)):
            raise ValueError("supply recordings and matching registered languages as lists or tuples, without language")
        return zip(recordings,languages,strict=True)

    def transcribe_order(self, recordings, *, language=None, languages=None, return_exceptions=False):
        """Return one ordered list from one resident order, without a coalescing wait.

        Requires a tuning directory. Supply 1..max_batch single-window mono
        16 kHz PCM16 WAVs (paths or bytes) or arrays. Keep inputs unchanged
        until completion. For streams or other formats use transcribe_many.
        Supply languages for one registered prompt per file. return_exceptions
        isolates individual decode failures only.
        """
        if self.tuning_dir is None:
            raise ValueError("single orders require a tuning directory")
        with self._call(), ExitStack() as stack:
            inputs = self._inputs(recordings,language,languages,order=True)
            jobs = self._order_rows(inputs, stack)
            return self._send_order(jobs, return_exceptions)

    def _send_order(self, jobs, return_exceptions):
        try:
            with self._session(self.tuning_dir, self._plan, None, "auto", None) as session:
                receipt = session.single_order(jobs, self.port, self.timeout)
        except Full as exc:
            raise APIError(429, dict(code="queue_full")) from exc
        rows = receipt["rows"]
        if (receipt["model_id"] != self.model_id or receipt["route"] != self.route
                or len(rows) != len(jobs) or len({r["order_index"] for r in rows}) != 1
                or len({r["resident_request_id"] for r in rows}) != len(rows)):
            raise RuntimeError("wrong resident order")
        results = []
        for i, (row, job) in enumerate(zip(rows, jobs)):
            if (row["index"] != i or row["order_count"] != len(jobs)
                    or any(row[k] != job[k] for k in ("request_id","language","samples","pcm_sha256"))):
                raise RuntimeError("mismatched resident row")
            headers = {"X-Request-Id":row["resident_request_id"], "X-Order-Index":row["order_index"],
                       "X-Order-Count":row["order_count"]}
            if "transcription_error" in row:
                results.append(APIError(422, dict(code=row["transcription_error"]), headers))
            else:
                if not isinstance(row["tokens"], list) or not row["tokens"]:
                    raise RuntimeError("missing resident tokens")
                data = _batch_files()["timed_result"](row, None, "verbose_json")
                results.append(self._result(data, headers, job["language"]))
        if not return_exceptions:
            for result in results:
                if isinstance(result, APIError):
                    raise result
        return results

    def _auto_order(self, files, return_exceptions):
        """Return None only before admission. Never retry a submitted order over HTTP."""
        if len(files) < self._order_min or any(hasattr(f,"read") for f,_ in files):
            return None
        with ExitStack() as stack:
            try:
                jobs = self._order_rows(files, stack)
            except (OSError, TypeError, ValueError):
                return None
            try:
                with self._call():
                    return self._send_order(jobs, True)
            except Exception as exc:
                if not return_exceptions:
                    raise
                return [exc] * len(jobs)

    def transcribe_many(self, recordings, *, language=None, languages=None, workers=None, return_exceptions=False):
        """Yield (segments, info) in input order with a bounded number of uploads.

        A local list or tuple of single-window WAVs or arrays can go as whole orders.
        A stream or unsupported input switches only its group to individual uploads.
        Use languages for a list or tuple of registered prompts in input order.
        Set workers explicitly to request individual HTTP uploads instead.
        Mix paths, WAV bytes, independent binary streams and 1-D NumPy arrays.
        By default a failed call raises.
        With return_exceptions=True, yield the exception in place of its result.
        """
        source = self._inputs(recordings,language,languages)
        auto = workers is None and self._order_min and isinstance(recordings, (list, tuple))
        if workers is None:
            workers = min(self.max_batch,32)
        if type(workers) is not int or workers < 1:
            raise ValueError("give a positive worker count")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def submit(pair):
                audio,lang = pair
                return pool.submit(self.transcribe, audio, language=lang)

            def uploads(items):
                pending = deque(submit(a) for a in islice(items, workers))
                try:
                    while pending:
                        future = pending.popleft()
                        if return_exceptions and future.exception() is not None:
                            yield future.exception()
                        else:
                            yield future.result()
                        for audio in items:
                            pending.append(submit(audio))
                            break
                finally:
                    for future in pending:
                        future.cancel()

            if not auto:
                yield from uploads(source)
                return
            # A local order can span multiple physical batches without extra threads.
            width = min(self.max_batch,200)
            while files := list(islice(source, width)):
                rows = self._auto_order(files, return_exceptions)
                if rows is None:
                    yield from uploads(iter(files))
                    continue
                for row in rows:
                    if isinstance(row, Exception) and not return_exceptions:
                        raise row
                    yield row

    def close(self):
        """Wait for in-flight uploads. Drain only a service owned by this client."""
        with self._cv:
            self._closed = True
            self._cv.wait_for(lambda: self._active == 0)
            if self._finish and (result := self._finish()):
                raw, code = result
                self.exit = json.loads(raw or b"{}")
                if code or self.exit.get("event") != "exit" or self.exit.get("exit_code") != 0:
                    raise RuntimeError(self.exit.get("error", "API did not drain cleanly"))
            return self.exit

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        try:
            self.close()
        except Exception:
            if kind is None:
                raise
