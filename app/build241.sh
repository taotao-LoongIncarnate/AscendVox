#!/usr/bin/env bash
# Source the regular CANN 8.5.1 environment before invoking. No device access.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?missing CANN environment}"
umask 077
test ! -e libp4kv241.so && test ! -e built241.sha256 || exit 1
work="$(mktemp -d ./build241.XXXXXXXX)"
bisheng --version >"$work/compiler.log" 2>&1
bisheng "$PWD/p4kv241.asc" --npu-arch=dav-2201 -O2 -fPIC -shared \
    -o "$work/libp4kv241.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ \
    2>&1 | tee "$work/build.log"
if grep -Eiq '\[ERROR\]|PlugIn Err|Unknown kernelInfo|fatal error|error:' "$work/build.log"; then
    echo "compiler/plugin error, stop" >&2
    exit 1
fi
nm -D "$work/libp4kv241.so" >"$work/symbols.log"
grep -E '[[:space:]]T[[:space:]]+p241_launch$' "$work/symbols.log"
mv "$work/libp4kv241.so" ./libp4kv241.so
sha256sum p4kv241.asc libp4kv241.so | tee built241.sha256
