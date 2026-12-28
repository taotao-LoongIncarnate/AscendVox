"""Read the standard transcript one segment at a time, in arbitrary field order."""
from __future__ import annotations

import json
import math
import re

from model_shape import canonical, duplicate_guard, require

CHUNK = 64 << 10
LIMIT = 32 << 20
SPACE = re.compile("[ \r\n\t]*")


def _number(raw):
    n = float(raw)
    require(math.isfinite(n), "invalid transcript number")
    return n


class _Cursor:
    """Only the outer object and segment array are split. JSONDecoder owns each value."""

    def __init__(self, stream):
        self.stream = stream
        self.decoder = json.JSONDecoder(object_pairs_hook=duplicate_guard, parse_float=_number,
                                        parse_constant=_number)
        self.buf = ""
        self.pos = 0
        self.eof = False

    def _fill(self):
        if self.eof:
            return
        left = self.buf[self.pos:]
        more = self.stream.read(max(CHUNK, len(left)))
        self.buf, self.pos = left + more, 0
        self.eof = not more

    def peek(self):
        while True:
            self.pos = SPACE.match(self.buf, self.pos).end()
            if self.pos < len(self.buf):
                return self.buf[self.pos]
            if self.eof:
                return ""
            self._fill()

    def take(self, symbol):
        require(self.peek() == symbol, "unexpected transcript structure")
        self.pos += 1

    def value(self):
        require(self.peek(), "unexpected end of transcript")
        while True:
            try:
                obj, end = self.decoder.raw_decode(self.buf, self.pos)
            except json.JSONDecodeError:
                if self.eof:
                    raise
            else:
                # A number may end inside an exponent at a chunk boundary.
                if (end < len(self.buf) and self.buf[end] in " \t\r\n,:}]") or self.eof:
                    require(len(self.buf[self.pos:end].encode("utf-8")) <= LIMIT,
                            "individual transcript field exceeds 32 MiB")
                    self.pos = end
                    return obj
                if self.buf[end:end+1] not in ("", ".", "E", "e"):
                    raise ValueError("missing transcript separator")
            require(len(self.buf) - self.pos <= LIMIT, "transcript field is too large or malformed")
            self._fill()


def read_captions(source, cues):
    """Drop tokens and word details before spooling. The source remains authoritative."""
    header = {}
    seen = set()
    with source.open("r", encoding="utf-8-sig", newline="") as f:
        cur = _Cursor(f)
        cur.take("{")
        while True:
            if seen:
                cur.take(",")
            key = cur.value()
            require(type(key) is str and len(key) <= 256 and key not in seen and len(seen) < 256,
                    "invalid or duplicate transcript key")
            seen.add(key)
            cur.take(":")
            if key == "segments":
                cur.take("[")
                if cur.peek() != "]":
                    while True:
                        row = cur.value()
                        require(type(row) is dict, "expected a transcript segment")
                        require(row.get("language") is None or type(row["language"]) is str,
                                "invalid caption language")
                        cues.write(canonical({k: row.get(k) for k in ("start","end","language","text")})+b"\n")
                        if cur.peek() == "]":
                            break
                        cur.take(",")
                cur.take("]")
            elif key in ("model_id","info"):
                header[key] = cur.value()
            else:
                cur.value()
            if cur.peek() == "}":
                break
        cur.take("}")
        require(cur.peek() == "", "trailing transcript data")
    require("segments" in seen and type(header.get("info")) is dict
            and type(header.get("model_id")) is str and header["model_id"], "expected an AscendVox transcript")
    cues.seek(0)
    return header["model_id"], header["info"]
