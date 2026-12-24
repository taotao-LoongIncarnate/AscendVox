"""Transport-only R22 adapter. Same Controller, admission queue, flags and owner on both sockets."""
import hashlib,json,os,re,threading
from pathlib import Path
from contextlib import contextmanager

def install(serve):
    flag=os.environ.get('ASR_HTTP773','off')
    if flag=='off':return
    if flag!='on':raise ValueError('ASR_HTTP773=off|on')
    import local_http as old
    profile='c288'
    if serve.LocalServer is not old.LocalServer:raise RuntimeError('unexpected C288 listener')
    limit=int(os.environ.get('SPEC9_MAX','6'))
    if not 1<=limit<=12:raise ValueError('unsupported draft size')
    class Client(old.Handler):
        protocol_version='HTTP/1.1'
        disable_nagle_algorithm=True
        def route(self):
            self.raw773=self.command=='POST' and self.path=='/v1/transcribe'
            if not self.raw773:return super().route()
            fail=old.RequestError
            port=self.server.server_port
            if self.headers.get_all('Host',[]) not in ([f'127.0.0.1:{port}'],[f'localhost:{port}']) or 'Origin' in self.headers:
                raise fail(403,'loopback_client_only')
            def header(k,default=None):
                vals=self.headers.get_all(k,[])
                if not vals and default is not None:return default
                if len(vals)!=1:raise fail(400,'missing_or_duplicate_header')
                return vals[0]
            rid=header('X-Request-Id')
            if not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}',rid):raise fail(400,'invalid_request_id')
            self.rid=rid
            lang=header('X-Language')
            if lang not in old.LANGS:raise fail(422,'unsupported_language')
            if 'Transfer-Encoding'in self.headers:raise fail(400,'transfer_encoding_not_allowed')
            if header('Content-Type').lower()!='application/octet-stream':raise fail(415,'need_pcm16le')
            n=header('Content-Length')
            if not re.fullmatch(r'[0-9]{1,10}',n):raise fail(411,'need_content_length')
            n=int(n)
            if n>128000:raise fail(422,'compact_short_only')
            if n<2 or n%2:raise fail(400,'invalid_pcm16')
            line=header('X-Draft9','')
            if line and not re.fullmatch(r'[0-9]{1,5}(,[0-9]{1,5}){0,11}',line):raise fail(400,'invalid_draft')
            draft=tuple(map(int,line.split(','))) if line else ()
            if len(draft)>limit or any(t>=50257 for t in draft):raise fail(400,'invalid_draft')
            ctrl=self.server.ctrl
            pcm=self.rfile.read(n)
            if len(pcm)!=n:raise fail(400,'short_body')
            t=old.now()
            # Fixed w144 fast path, never controlled by the clip, request index or language.
            job=old.Job(rid,lang,pcm,t,t+ctrl.cfg.request_timeout,draft9=draft,over18='fast',
                        state19=3,fast9=True,wide22=True,cube19=True,w10=True,quant11=True)
            flag804=header('X-Interim','0')
            if flag804 not in ('0','1'):raise fail(400,'invalid_capture_state')
            job.preview804=flag804=='1'
            status,data=ctrl.submit(job)
            # The original owner may still retain job.response. Extend a copy, not that object.
            answer=dict(data,preview804=job.preview804,ok=status==200 and data.get('eos') is True and not data.get('truncated',True),
                        tokens=data.get('tokens9',[]),pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                        port773=port,mode=profile,route773='wide22-fast',timing_ms=dict(queue=data.get('queue_ms'),
                        backend=data.get('inference_ms'),server=data.get('latency_ms')))
            return status,answer
        def respond(self,status,body):
            # All faults retain the original one-response-and-close behavior.
            keep=(status==200 and (self.command=='GET' or getattr(self,'raw773',False))
                  and self.request_version=='HTTP/1.1' and not self.close_connection)
            self.close_connection=not keep
            payload=json.dumps(dict(request_id=self.rid,**body),ensure_ascii=False,
                               separators=(',',':'),allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('X-Request-ID',self.rid)
            self.send_header('Cache-Control','no-store')
            self.send_header('Connection','keep-alive' if keep else 'close')
            if status in (429,503):self.send_header('Retry-After','1')
            self.end_headers()
            self.wfile.write(payload)
    class Port(old.LocalServer):
        def __init__(self,ctrl,port):
            super().__init__(ctrl,port)
            self.RequestHandlerClass=Client
        def get_request(self):
            s,addr=super().get_request()
            s.settimeout(12)
            return s,addr
    @contextmanager
    def pair(ctrl,port):
        other=int(os.environ['ASR812_PORT_B'])
        if not 1<=other<=65535 or other==port:raise ValueError('two ports required')
        with Port(ctrl,port) as a, Port(ctrl,other) as b:
            def loop():
                b.serve_forever(poll_interval=.1)
            worker=threading.Thread(target=loop,daemon=True,name='http773-second')
            worker.start()
            try:
                print('HTTP773_LISTEN',a.server_port,b.server_port,flush=True)
                yield a
            finally:
                b.shutdown()
                worker.join()
    serve.LocalServer=pair
