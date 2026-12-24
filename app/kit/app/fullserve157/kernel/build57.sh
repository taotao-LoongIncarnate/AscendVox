#!/usr/bin/env bash
# Source the regular CANN 8.5.1 environment before invoking. No device access.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?missing CANN environment}"
umask 077
test ! -e libkvemit57.so && test ! -e built57.sha256 || exit 1
work="$(mktemp -d ./build57.XXXXXXXX)"
bisheng --version >"$work/compiler.log" 2>&1
bisheng "$PWD/kvemit57.asc" --npu-arch=dav-2201 -O2 -fPIC -shared \
    -o "$work/libkvemit57.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ \
    2>&1 | tee "$work/build.log"
if grep -Eiq '\[ERROR\]|PlugIn Err|Unknown kernelInfo|fatal error|error:' "$work/build.log"; then
    echo "compiler/plugin error, stop" >&2
    exit 1
fi
nm -D "$work/libkvemit57.so" >"$work/symbols.log"
grep -E '[[:space:]]T[[:space:]]+kvemit57_launch$' "$work/symbols.log"
mv "$work/libkvemit57.so" ./libkvemit57.so
sha256sum kvemit57.asc libkvemit57.so | tee built57.sha256
