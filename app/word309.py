"""First useful text closed by a decoded whitespace boundary, for a ByteLevel decoder.
Every input here is a committed greedy token. Never inspect future positions.
"""
import unicodedata

def printable(s):
    return '\ufffd' not in s and all(c.isspace() or unicodedata.category(c) not in ('Cc','Cf','Cs') for c in s)

def prefix(tok,ids):
    text=tok.decode(ids,skip_special_tokens=True).lstrip()
    # A complete separator after a valid prefix is permanent under UTF-8 continuation.
    # Ignore undecoded bytes or an incomplete word to the right of the separator.
    for i,c in enumerate(text):
        if c.isspace():
            piece=text[:i].rstrip()
            if not printable(piece):return None
            if any(ch.isalnum() for ch in piece):return piece
    return None

def earliest(tok,ids,limit=16):
    for n in range(1,min(limit,len(ids))+1):
        word=prefix(tok,ids[:n])
        if word is not None:return n,word
    return None

