#!/usr/bin/env bash
# Package only a freshly installed native runtime. No service state or voice pack.
set -euo pipefail
umask 077
if (( $# != 2 )); then
    echo 'Usage: bash offline.sh /path/to/install-cv2.sh /path/to/new-bundle.tar' >&2
    exit 2
fi
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
out="$(realpath -m -- "$2")"
root="$(cd -- "$here/../.." && pwd -P)"
[[ "$out" != "$root/"* && ! -e "$out" && ! -L "$2" ]] || { echo 'Choose a new file outside the tree.' >&2; exit 2; }
stage="$(mktemp -d)"
part=
cleanup() {
    if [[ -n "$part" ]]; then rm -f -- "$part"; fi
    rm -rf -- "$stage"
}
trap cleanup EXIT
base=AscendVox-CosyVoice2-910B3
bash "$1" --into "$stage/$base" --install-only
python3 -IBS "$here/guides.py" >"$stage/$base/FIRST-RUN.md"
part="$(mktemp -- "$(dirname -- "$out")/.offline.XXXXXXXX")"
LC_ALL=C tar --sort=name --format=gnu --mtime=@0 --owner=0 --group=0 --numeric-owner \
    -cf "$part" -C "$stage" "$base"
ln -- "$part" "$out"
sha256sum -- "$out"
