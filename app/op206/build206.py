"""Opt-in installed-header ABI check and build. No download, NPU context or run."""
import hashlib, importlib.metadata as md, importlib.util, json, os, platform, re, shutil, subprocess, sysconfig
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def require(ok,why):
    if not ok:raise RuntimeError('LN206: '+str(why))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_versions():
    for name in ('torch','torch-npu'):
        ver=md.version(name)
        require(ver.split('+')[0]=='2.9.0',(name,ver))
    require(os.environ.get('TASK_QUEUE_ENABLE','1') in ('0','1'),'unsupported task queue')
    require(os.environ.get('ASCEND_LAUNCH_BLOCKING','0')=='0','blocking environment')
    root=Path(os.environ['ASCEND_HOME_PATH']).resolve(strict=True)
    require(re.search(r'(?<!\d)8\.5\.1(?!\d)',str(root)),('verify exact CANN 8.5.1 root',root))
    return root

def build():
    require(platform.system()=='Linux','Linux CANN environment required')
    root=check_versions()
    import torch
    from torch.utils.cpp_extension import include_paths
    torchlib=Path(torch.__file__).resolve().parent/'lib'
    pkg=Path(importlib.util.find_spec('torch_npu').origin).resolve().parent
    inc=pkg/'include'
    for file in ['framework/OpCommand.h','core/npu/NPUStream.h','core/npu/NPUFunctions.h']:
        require((inc/'torch_npu/csrc'/file).is_file(),file)
    opts=[root,root/(platform.machine()+'-linux')]
    headers=next((d/'include' for d in opts if (d/'include/aclnnop/aclnn_layer_norm.h').is_file()),None)
    libs=next((d/'lib64' for d in opts if (d/'lib64/libopapi.so').is_file()),None)
    require(headers and libs,'missing installed aclnnop/aclnn_layer_norm.h or libopapi.so')
    files=[headers/'aclnnop/aclnn_layer_norm.h',headers/'aclnn/acl_meta.h',libs/'libopapi.so',
           libs/'libnnopbase.so',libs/'libascendcl.so',pkg/'lib/libtorch_npu.so']
    for f in files: require(f.is_file(),f)
    cxx=shutil.which(os.environ.get('CXX','c++'))
    require(cxx,'CXX not found')
    dest=ROOT/'build206'
    dest.mkdir(exist_ok=False)
    flags=[cxx,'-std=c++17','-fPIC','-O1','-g0',
           '-D_GLIBCXX_USE_CXX11_ABI='+str(int(torch._C._GLIBCXX_USE_CXX11_ABI))]
    def run(cmd):
        print(' '.join(map(str,cmd)),flush=True)
        subprocess.run(cmd,cwd=dest,check=True)
    run(flags+['-I'+str(headers),'-c',ROOT/'abi206.cpp','-o','abi206.o'])
    torchinc=[inc,inc/'third_party/acl/inc',inc/'third_party/hccl/inc',*include_paths(),sysconfig.get_paths()['include']]
    run(flags+['-I'+str(v) for v in torchinc]+['-c',ROOT/'queue206.cpp','-o','queue206.o'])
    target=dest/'libnormabi206.so'
    pathflags=[arg for f in (pkg/'lib',torchlib,libs) for arg in ('-L'+str(f),'-Wl,-rpath,'+str(f))]
    run([cxx,'-shared','abi206.o','queue206.o','-Wl,-z,defs,-z,now',*pathflags,'-ltorch_npu','-ltorch_cpu',
         '-lc10','-ltorch','-lopapi','-lnnopbase','-lascendcl','-o',target])
    # Require strong declarations resolved by the linker, then inspect the requested imports.
    symbols=subprocess.check_output(['nm','-D','-C',target],text=True)
    required=['aclnnLayerNormGetWorkspaceSize','aclnnLayerNorm','aclCreateTensor','aclDestroyTensor',
              'aclCreateIntArray','aclDestroyIntArray','aclDestroyAclOpExecutor','OpCommand::RunOpApiV2',
              'getCurrentNPUStream','NPUStream::stream(bool) const']
    for sym in required:
        require(any(' U ' in line and re.search(re.escape(sym)+r'($|[\(@])',line) for line in symbols.splitlines()),sym)
    (dest/'imports.txt').write_text(symbols,encoding='utf8')
    record=dict(cann=str(root),torch=md.version('torch'),torch_npu=md.version('torch-npu'),
                queue_at_build=os.environ.get('TASK_QUEUE_ENABLE'),binary=sha(target),
                headers={str(p):sha(p) for p in files[:2]},inputs={p:sha(ROOT/p) for p in ('abi206.h','abi206.cpp','queue206.cpp','normabi206.py')})
    (dest/'built.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print('LN206_LINKED',record['binary'])
if __name__=='__main__':build()
