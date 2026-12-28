#!/usr/bin/env bash
# AscendVox offline installation, one local card. No root or package manager.
set -eo pipefail
umask 077
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
case "${1:-help}" in
    help|--help|-h|verify|status|stop|history|tune-short|score|short-pool)
        need_card=0 ;;
    *) need_card=1 ;;
esac
python_path=${ASCENDVOX_PYTHON:-}
if [[ -z "$python_path" ]]; then
    for candidate in python3.11 /usr/local/python3.11.14/bin/python3 python3;do
        p=$(command -v "$candidate" 2>/dev/null || :)
        if [[ "$p" == /* && -x "$p" ]] && "$p" -IBS -c 'import sys;sys.exit(sys.version_info[:2] != (3,11))'; then
            python_path=$p
            break
        fi
    done
fi
if (( ! need_card )) && [[ -z "$python_path" ]];then python_path=$(command -v python3 || :);fi
if [[ "$python_path" != /* || ! -x "$python_path" ]];then
    echo '找不到 CPython 3.11。请将 ASCENDVOX_PYTHON 设为解释器的绝对路径。' >&2
    exit 2
fi
if (( need_card )); then
    if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
        for script in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann/set_env.sh;do
            if [[ -f "$script" ]];then
                # shellcheck disable=SC1090
                source "$script" </dev/null >/dev/null
                break
            fi
        done
    fi
    prefix=/usr/local/Ascend/driver/lib64
    export LD_LIBRARY_PATH="$prefix/common:$prefix/driver:$prefix${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$python_path" -IBS "$root/avctl.py" "$@"
