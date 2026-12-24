#!/usr/bin/env bash
# Source the regular CANN 8.5.1 environment before invoking. No device access.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?missing CANN environment}"
umask 077
test ! -e libcausal349.so && test ! -e built349.sha256 || exit 1
work="$(mktemp -d ./build349.XXXXXXXX)"
bisheng --version >"$work/compiler.log" 2>&1
bisheng "$PWD/causal349.asc" --npu-arch=dav-2201 -O2 -fPIC -shared \
    -o "$work/libcausal349.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ \
    2>&1 | tee "$work/build.log"
if grep -Eiq '\[ERROR\]|PlugIn Err|Unknown kernelInfo|fatal error|error:' "$work/build.log"; then
    echo "compiler/plugin error, stop" >&2
    exit 1
fi
nm -D "$work/libcausal349.so" >"$work/symbols.log"
grep -E '[[:space:]]T[[:space:]]+packed349_launch$' "$work/symbols.log"
mv "$work/libcausal349.so" ./libcausal349.so
sha256sum causal349.asc libcausal349.so | tee built349.sha256
