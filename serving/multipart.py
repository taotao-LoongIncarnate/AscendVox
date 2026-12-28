"""Bounded binary-safe form-data reader for the local speech services."""
from email.parser import BytesHeaderParser
import re


def parts(headers, body, binary_keys):
    # Parse only the part headers as MIME. The WAV can contain arbitrary bytes,
    # including bare CR and LF, and must never pass through a text decoder.
    boundary = headers.get_boundary()
    if not boundary or not re.fullmatch(r"[a-zA-Z0-9'()+_,./:=?-]{1,70}", boundary):
        raise ValueError("invalid multipart boundary")
    marker = b"--" + boundary.encode("ascii")
    if not body.startswith(marker + b"\r\n"):
        raise ValueError("missing multipart boundary")
    pieces = body[len(marker):].split(b"\r\n" + marker, 13)
    if len(pieces) > 13 or pieces[-1] not in (b"--", b"--\r\n"):
        raise ValueError("incomplete multipart form")
    for part in pieces[:-1]:
        end = part.find(b"\r\n\r\n", 2, 4098)
        if end < 0 or not part.startswith(b"\r\n"):
            raise ValueError("invalid multipart headers")
        info = BytesHeaderParser().parsebytes(part[2:end+4])
        if (info.defects or len(info.get_all("Content-Disposition", [])) != 1
                or info.get_content_disposition() != "form-data" or "Content-Transfer-Encoding" in info):
            raise ValueError("expected binary form-data")
        key = info.get_param("name", header="content-disposition")
        value = part[end+4:]
        if key in binary_keys:
            yield key, value
        else:
            if info.get_filename() is not None or len(value) > 65536:
                raise ValueError("invalid text part")
            yield key, value.decode("utf-8")
