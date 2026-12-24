"""Opt-in output streaming for a single, complete audio input. No socket work in the decoder."""
import queue
from concurrent.futures import Future
from word309 import prefix

class Feed(Future):
    def __init__(self):
        super().__init__()
        self.channel=queue.SimpleQueue()
        self.picks=[]
        self.active=True
        self.tok=None

    def offer(self,i):
        if self.active:
            self.picks.append(i)
            self.channel.put(i)
            if len(self.picks)==16:self.active=False

    def match(self,tokens):
        if self.picks!=tokens[:len(self.picks)]:
            raise RuntimeError('live and completed token mismatch')

    def set_result(self,item):
        super().set_result(item)
        self.channel.put(None)

    def write(self,handler,out,entered,web):
        ids=[]
        sent=None
        def chunk(obj):
            b=web.encode(obj)+b'\n'
            handler.wfile.write((b'%x\r\n'%len(b))+b+b'\r\n')
        def begin(code):
            handler.close_connection |= handler.server.closing
            handler.send_response(code)
            handler.send_header('Content-Type','application/x-ndjson; charset=utf-8')
            handler.send_header('Transfer-Encoding','chunked')
            handler.send_header('Cache-Control','no-store')
            if handler.close_connection:handler.send_header('Connection','close')
            handler.end_headers()
        try:
            while True:
                i=self.channel.get()
                if i is None or self.done():break
                ids.append(i)
                w=prefix(self.tok,ids)
                if w is not None:
                    self.active=False
                    if not self.done():
                        sent=w
                        begin(200)
                        chunk(dict(event='first',text=w,tokens_read=len(ids),
                                   request_id=out['request_id'],language=out['language']))
                    break
            code,reason,value,sub,start,end=self.result()
            if sent is not None and code==200:
                text=value['text']
                if not (text==sent or text.startswith(sent) and text[len(sent)].isspace()):
                    code,reason,value=500,'prefix_mismatch',{}
            out.update(value,event='final',http_status=code,ok=code==200,error=reason,
                       timing_ms=web.timing(entered,sub,start,end))
            if sent is None:begin(code)
            chunk(out)
            if code==200:
                from stream753 import current
                tx=current.get()
                if tx is not None:tx.replied(out)
            handler.wfile.write(b'0\r\n\r\n')
        except OSError:
            handler.close_connection=True
            with handler.server.owner.lock:
                handler.server.owner.events['write_failed']+=1
        finally:
            self.active=False

