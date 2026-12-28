"""Speculative decoder token checks for the short-form Whisper protocol."""
import re
from .shape import DECODER_BUDGET, DIRECT_EOS, require


def validate_draft(line, limit, bound, fail):
    if line and not re.fullmatch(r'[0-9]{1,5}(,[0-9]{1,5}){0,11}',line):raise fail(400,'invalid_draft')
    draft=tuple(map(int,line.split(','))) if line else ()
    if len(draft)>limit or any(t>=DIRECT_EOS for t in draft):raise fail(400,'invalid_draft')
    if bound and any(t in bound.denied for t in draft):raise fail(400,'suppressed_draft')
    return draft


def reply_tokens(msg, request, port, language, digest, final, draft, *,
                 denied=(), expected_arm=None, samples=None):
    """Validate the same preview, draft and final contract for the SDK and replay."""
    require(type(msg) is dict and msg.get("request_id")==request
            and type(msg.get("port773")) is int and msg["port773"]==port
            and msg.get("language")==language and msg.get("pcm_sha256")==digest
            and msg.get("preview804") is (not final), "response binding")
    require(msg.get("ok") is True and msg.get("eos") is True
            and msg.get("truncated") is False and not msg.get("possible_cap")
            and isinstance(msg.get("text"),str) and (not final or msg["text"].strip()),
            "incomplete response")
    ids, copy, accepted = msg.get("tokens"), msg.get("tokens9"), msg.get("accepted9")
    require(type(ids) is list and type(copy) is list and ids==copy
            and type(msg.get("token_count")) is int and len(ids)==msg["token_count"]
            and len(ids)<=DECODER_BUDGET and (ids or not final)
            and all(type(i) is int and 0<=i<DIRECT_EOS and i not in denied for i in ids)
            and all(type(i) is int for i in copy)
            and type(accepted) is int and 0<=accepted<=len(draft)
            and tuple(ids[:accepted])==tuple(draft[:accepted]), "invalid tokens or draft")
    tag = msg.get("fold802")
    if expected_arm is not None or tag is not None:
        require(isinstance(tag,list) and len(tag)==4 and tag[0] in ("A","D")
                and (expected_arm is None or tag[0]==expected_arm)
                and all(type(v) is int for v in tag[1:])
                and 1<=tag[1]<=16 and 0<=tag[2]<16 and -1<=tag[3]<16
                and (tag[3]==-1 or (not final and tag[0]=="D" and
                     (samples is None or samples<=32000))), "invalid preview packing")
    return ids
