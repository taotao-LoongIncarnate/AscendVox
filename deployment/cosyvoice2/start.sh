#!/usr/bin/env bash
# Private launcher. The installed and CPU backends keep the activated Python.
set -eu
umask 077
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
script="$here/run.py"
flags=-IB
case "${1:-}" in
    --client) shift; script="$here/client/say.py"; flags=-IBS ;;
    --evaluate) shift; script="$here/evaluate.py" ;;
    --prepare-assets|--verify-assets|--local-assets)
        script="$here/airgap.py"
        if [[ ! -f "$script" ]]; then
            echo 'These asset commands need the online kit with offline staging support.' >&2
            exit 2
        fi
        flags=-IBS
        action="${1#--}"
        shift
        set -- "${action%-assets}" "$@"
        ;;
    --verify-image) shift; script="$here/runtime/verify.py"; flags=-IBS; set -- "$here/image" "$@" ;;
    --verify-model) shift; script="$here/runtime/app/tools/cv2_fetch.py"; flags=-IBS; set -- verify "$@" ;;
esac

backend=
if [[ "$script" == "$here/run.py" ]]; then
    prev=
    for arg in "$@"; do
        case "$arg" in
            --cli) break ;;
            --backend=*) backend="${arg#*=}" ;;
            *) if [[ "$prev" == --backend ]]; then backend="$arg"; fi ;;
        esac
        prev="$arg"
    done
fi
py="$here/host/bin/python3.11"
if [[ "$(uname -m)" == aarch64 && -f "$py" && "$backend" != installed && "$backend" != cpu ]]; then
    if [[ ! -x "$py" ]]; then
        echo "Extract the original kit on a filesystem that allows execution." >&2
        exit 2
    fi
    unset PYTHONHOME PYTHONOPTIMIZE
    export PATH="$here/host/bin:$PATH"
    # Use the host trust store for model downloads on Debian and RPM-based systems.
    if [[ -z "${SSL_CERT_FILE:-}" && -z "${SSL_CERT_DIR:-}" ]]; then
        for ca in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/cert.pem; do
            if [[ -r "$ca" ]]; then export SSL_CERT_FILE="$ca"; break; fi
        done
    fi
    exec "$py" "$flags" "$script" "$@"
fi

for py in python3 python3.11; do
    if [[ ( "$backend" == native || "$backend" == arm-cpu ) && "$py" != python3.11 ]]; then continue; fi
    if command -v "$py" >/dev/null && "$py" -IBS -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
        exec "$py" "$flags" "$script" "$@"
    fi
done
echo "Activate Python 3.11 or use the kit with the Linux ARM64 interpreter." >&2
exit 2
