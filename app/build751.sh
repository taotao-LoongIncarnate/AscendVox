#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
case "${ASR_BUILD751:-512}" in
    512) widths="512";;
    512,768) widths="512 768";;
    *) echo "ASR_BUILD751 must be 512 or 512,768" >&2; exit 2;;
esac
test -s result/proof692.json
for w in $widths; do
    so="$PWD/result/libatt$w.so"
    if [ -e "$so" ] || [ -e "result/proof751-$w.json" ]; then
        python -B -c "from check751 import library;print(library($w))"
        continue
    fi
    bisheng "$PWD/att$w.asc" --npu-arch=dav-2201 -O2 -fPIC -shared -o "$so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++ 2>&1 | tee "result/compile751-$w.log"
    python -B check751.py "$w"
done
