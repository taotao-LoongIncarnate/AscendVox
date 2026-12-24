#!/usr/bin/env bash
# Source the regular CANN 8.5.1 environment before invoking. No device access.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?missing CANN environment}"
umask 077
test ! -e librepeat762.so && test ! -e built762.sha256 || exit 1
work="$(mktemp -d ./build762.XXXXXXXX)"
bisheng --version >"$work/compiler.log" 2>&1
bisheng "$PWD/repeat762.asc" --npu-arch=dav-2201 -O2 -fPIC -shared \
    -o "$work/librepeat762.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ \
    2>&1 | tee "$work/build.log"
if grep -Eiq '\[ERROR\]|PlugIn Err|Unknown kernelInfo|fatal error|error:' "$work/build.log"; then
    echo "compiler/plugin error, stop" >&2
    exit 1
fi
nm -D "$work/librepeat762.so" >"$work/symbols.log"
grep -E '[[:space:]]T[[:space:]]+p762_launch$' "$work/symbols.log"
mv "$work/librepeat762.so" ./librepeat762.so
sha256sum repeat762.asc librepeat762.so | tee built762.sha256
