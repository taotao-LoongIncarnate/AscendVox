"""Plan WAV jobs with a single header pass. Always verify file identity again on the actual PCM read."""
import json
import wave
import inspect
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
from .ingest import pcm_pin

PIN="f6c40233a4bfa9092692ffb9663b92db12d7da9a803692212ee543236b70d2a9"


def plan(b,manifest,by_language,threads):
    def inspect_row(z):
        i,line=z
        r=dict(index=i,request_id=None,language=None,samples=0,ok=False,
               error='not_submitted',text='',tokens=[],eos=False)
        try:
            item=json.loads(line)
            if not isinstance(item,dict):
                raise ValueError('invalid_row')
            rid,lang,name=(item[k] for k in ('request_id','language','path'))
            if not all(isinstance(v,str) and v for v in (rid,lang,name)):
                raise ValueError('invalid_fields')
            r.update(request_id=rid,language=lang)
            pin=pcm_pin(item)
            path=manifest.parent/name
            ext=path.suffix.lower()
            if ext!='.wav':
                raise ValueError('rank_requires_wav' if ext=='.pcm' else 'unsupported_extension')
            with path.open('rb') as fp:
                stamp=b.signature(fp)
                with wave.open(fp,'rb') as wav:
                    if wav.getparams()[:3]!=(1,2,16000) or wav.getcomptype()!='NONE':
                        raise ValueError('wav_format')
                    if not 1<=wav.getnframes()<=480000:
                        raise ValueError('outside_1_to_480000_samples')
                    r['samples']=b.check_wave(wav)
                    if pin is not None:
                        pcm=wav.readframes(r["samples"]+1)
                        if len(pcm)!=2*r["samples"] or sha256(pcm).hexdigest()!=pin:
                            raise ValueError("pcm_digest_changed")
                if stamp!=b.signature(fp):
                    raise RuntimeError('file changed while reading WAV header')
            if lang not in b.LANGS:
                raise ValueError('unsupported_language')
            return r,path,stamp
        except (OSError,EOFError,KeyError,TypeError,wave.Error,ValueError) as e:
            r['error']=str(e) if type(e) is ValueError else type(e).__name__
            return r,None,None
    with manifest.open('rb') as source:
        if threads>1:
            # Submit at most 256 headers at a time, always consume in the caller's order.
            with ThreadPoolExecutor(max_workers=threads,thread_name_prefix='wav807') as pool:
                data=[]
                from core.batching import chunked
                for group in chunked(enumerate(source), 256):
                    data.extend(pool.map(inspect_row,group))
        else:
            data=list(map(inspect_row,enumerate(source)))
    if not data:
        raise ValueError('empty_order')
    rows=[r for r,_,_ in data]
    order,widths=b.arrange([(r,p)for r,p,stamp in data if p is not None],by_language=by_language)
    items=[b.Row(j,p,r['language'],r['samples'],data[r['index']][2]) for j,(r,p) in enumerate(order)]
    return rows,order,widths,items


def compile_plan(b,threads):
    """Reuse the verified parent for the entire rest of the order, including time boundaries."""
    if threads not in (1,4) or sha256(Path(b.__file__).read_bytes()).hexdigest()!=PIN:
        raise RuntimeError('batch source mismatch')
    source=inspect.getsource(b.infer)
    begin=source.index('    rows,tasks=ingest(manifest,LANGS)')
    end=source.index('    opt=Options(',begin)
    code=source[:begin]+"    rows,order,widths,items=plan807(engine807,manifest,policy!='duration',threads807)\n"+source[end:]
    scope=dict(vars(b),plan807=plan,engine807=b,threads807=threads)
    exec(compile(code,'<single-pass WAV planner>','exec'),scope)
    return scope['infer']
