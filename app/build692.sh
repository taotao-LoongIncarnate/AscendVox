#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p result
bisheng "$PWD/ff692.asc" --npu-arch=dav-2201 -O2 -fPIC -shared -o "$PWD/result/libff692.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ 2>&1 | tee result/compile692.log
python -B check692.py
