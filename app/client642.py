"""Consume the opt-in /first endpoint. A pending word is a replaceable hint only."""
import json
import re

class ProtocolError(ValueError):
    pass

def require(value,reason):
    if not value:raise ProtocolError(reason)

def unique(pairs):
    d={}
    for k,v in pairs:
        require(k not in d,'duplicate response field')
        d[k]=v
    return d

def decode(line):
    require(0<len(line)<=65536,'empty or oversized response')
    row=json.loads(line.decode('utf8'),object_pairs_hook=unique)
    require(isinstance(row,dict),'expected object')
    return row

def consume(response,request_id,language,update):
    """Update receives (request_id, pending|retract|final, text). Raises on broken framing.
    Failure returns the server error record for diagnostics. No failure text reaches the editor.
    """
    pending=None
    accepted=False
    def check(row):
        require(row.get('request_id')==request_id,'wrong request')
        require(row.get('language')==language,'wrong language')
        return row
    def record():
        line=response.readline(65537)
        require(line.endswith(b'\n'),'missing or truncated event')
        return check(decode(line))
    try:
        if not response.chunked:
            v=decode(response.read(65537))
            require(400<=response.status<=599 and v.get('ok')is not True,'missing stream')
            if v.get('request_id'):require(v['request_id']==request_id,'incorrect failure')
            return dict(v,ok=False,http_status=response.status)
        require(response.headers.get_content_type()=='application/x-ndjson','stream type')
        event=record()
        if event.get('event')=='first':
            text=event.get('text')
            require(response.status==200 and type(text)is str and text and not re.search(r'\s|\ufffd',text),'first')
            require(type(event.get('tokens_read'))is int and 1<=event['tokens_read']<=16,'notification depth')
            pending=text
            update(request_id,'pending',text)
            event=record()
        require(event.get('event')=='final' and response.read(1)==b'','invalid or extra final')
        code=event.get('http_status')
        require(type(code)is int and (code==200 or 400<=code<=599),'logical status')
        require(pending is not None or code==response.status,'mismatched status')
        if code!=200:
            require(event.get('ok')is False,'failed final marked successful')
            return event
        text=event.get('text')
        require(event.get('eos')is True and event.get('ok')is True and type(text)is str and text.strip(),'successful final')
        require(event.get('error')is None,'conflicting error')
        if pending is not None:
            require(text.split(maxsplit=1)[0]==pending,'first word did not survive')
        update(request_id,'final',text)
        accepted=True
        return event
    finally:
        if pending is not None and not accepted:update(request_id,'retract','')

def transcribe(conn,pcm,language,request_id,update):
    """One complete PCM input over a caller-owned HTTP/1.1 connection. No retries."""
    try:
        conn.request('POST','/v1/transcribe/first',body=pcm,headers={'X-Request-Id':request_id,
            'X-Language':language,'Content-Type':'application/octet-stream','Connection':'keep-alive'})
        with conn.getresponse()as response:return consume(response,request_id,language,update)
    except BaseException:
        conn.close()
        raise
