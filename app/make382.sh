#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
test ! -e libmixed382.so
sha256sum --strict -c inputs382.sha256
mkdir compile382
    (
        cd compile382
        timeout -k 10s 90s bisheng "$PWD/../mixed382.asc" --npu-arch=dav-2201 -O2 -fPIC -shared \
          -o "$PWD/../libmixed382.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ \
          2>&1 | tee compile382.log
    )
    if grep -Eiq '\[ERROR\]|PlugIn Err|Unknown kernelInfo|fatal error|error:' compile382/compile382.log;then exit 71;fi
    nm -D libmixed382.so >compile382/symbols
    for f in self382 cross382 read382 end382 rn382 fc382; do grep -Eq " T ${f}_launch$" compile382/symbols; done
sha256sum libmixed382.so >built382.sha256
