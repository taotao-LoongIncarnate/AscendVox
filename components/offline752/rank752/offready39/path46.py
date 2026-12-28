"""Check actual resolution in the isolated runtime before importing kernels."""
import os, sys
from importlib import machinery as M, util, invalidate_caches
from pathlib import Path
from lock39 import check, file_sha, sha, SRC, canonical

def locate(root,sources,asr,bundle,files,libs):
    cwd=Path.cwd()
    check(not (root/'bucket8.so').exists() and not (cwd/'bucket8.so').exists(),'DMA shadow')
    check(bundle.is_dir() and bundle.is_absolute() and bundle.resolve()==bundle,'bad transfer root')
    for entry in sys.path:
        if isinstance(entry,str):check(Path(entry or '.').resolve()!=bundle,'transfer directory on Python path')
    check(tuple(Path(x).resolve() for x in sys.path[:4])==(cwd,asr,root,root/'engine/b2_serve'),
          'lookup roots changed')
    table={p.stem:p for p in root.glob('*.py')}
    table.update({p.stem:p for p in asr.glob('*.py')})
    for name,target in sources.items():
        link=cwd/name
        check(target.resolve()==target and target.is_relative_to(root),'outside source root')
        check(link.is_file() and file_sha(link)==file_sha(target),'runtime link drift '+name)
        if sys.platform=='linux':
            check(link.is_symlink() and link.resolve()==target,'wrong target '+name)
        if name.endswith('.py'):table[Path(name).stem]=target
    if sys.platform=='linux':check((cwd/'asr_adaptation').resolve()==asr,'ASR alias')
    check({'bucket8','duplex','adaptive','kern','enc_opt','extra','prefill_opt','pipeline8','whisper_backend',
           'sawrapper','smallln','decoder_opt','rank19','prefetch34','b2_fast','pack','whisper_bench'}<=set(table),
          'missing Python source')
    invalidate_caches()
    resolved={}
    for name,path in sorted(table.items()):
        spec=M.PathFinder.find_spec(name,sys.path)
        check(spec is not None and isinstance(spec.loader,M.SourceFileLoader),'non-source resolution '+name)
        origin=Path(spec.origin)
        key=path.relative_to(root).as_posix()
        check(path.is_file() and file_sha(path)==file_sha(origin)==sha(files[key]),'source SHA '+name)
        check(name not in sys.modules,'cached module '+name)
        if sys.platform=='linux':check(origin.resolve()==path,'displaced module '+name)
        resolved[name]=key
    check(len(resolved)==22 and util.find_spec('bucket8').origin==str(root/'bucket8.py'),'DMA extension collision')
    v11=root/'engine/b2_round2/v11'
    locations={'sa.so':v11/'sa.so','libsmallln.so':v11/'libsmallln.so','bucket8.so':bundle/'bucket8.so'}
    for name,path in locations.items():
        check(path.is_file() and not path.is_symlink() and file_sha(path)==sha(libs[name]),'library path '+name)
        if name!='bucket8.so':check(sources[name]==path,'wrapper path '+name)
    check(all(sources[k].parent==v11 for k in ('sawrapper.py','smallln.py')),'wrapper directory')
    return dict(source_map=resolved,native={k:sha(v) for k,v in libs.items()})

def before(root,sources,asr,bundle,files,libs):
    check(sys.platform=='linux' and sys.version_info[:2]==(3,11) and '.so' in M.EXTENSION_SUFFIXES,'require Linux CPython 3.11')
    paths=locate(root,sources,asr,bundle,files,libs)
    print('PATH46 BEFORE',canonical(paths).decode(),flush=True)
    return paths

def after(root,bundle,paths):
    check(Path(sys.modules['bucket8'].__file__).resolve()==root/'bucket8.py','wrong live bucket')
    v11=root/'engine/b2_round2/v11'
    for name in ('sawrapper','smallln'):
        check(Path(sys.modules[name].__file__).resolve()==v11/(name+'.py'),'wrong wrapper '+name)
    # All three CDLL functions stay referenced in the live worker. Never record map contents.
    observed={name:set() for name in paths['native']}
    with open('/proc/self/maps',encoding='utf8') as buf:
        for line in buf:
            parts=line.split(maxsplit=5)
            if len(parts)==6:
                path=Path(parts[-1].strip())
                if path.name in observed:observed[path.name].add(path.resolve(strict=True))
    for name,digest in paths['native'].items():
        expected=(bundle if name=='bucket8.so' else v11)/name
        check(observed[name]=={expected} and file_sha(expected)==digest,'wrong live mapping '+name)
    print('PATH46 AFTER',canonical(paths['native']).decode(),flush=True)
