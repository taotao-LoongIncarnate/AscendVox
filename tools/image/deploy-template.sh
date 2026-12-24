#!/usr/bin/env bash
# Host launcher for a single Ascend 910B3. All input paths are local.
set -euo pipefail
umask 077
base="$(cd -- "$(dirname -- "$0")" && pwd -P)"
tag='ascendvox:arm64'
want='sha256:__IMAGE_ID__'
archive="$base/ascendvox-arm64.tar"
digest='__TAR_SHA__'
usage() {
    cat <<'HELP'
bash deploy.sh up                                      # ./models/customer -> online
bash deploy.sh up --profile short144 --calibration /data/calibration
bash deploy.sh status
bash deploy.sh doctor [--target|--npu]
bash deploy.sh register --source /models/customer --registry /state/models
bash deploy.sh prepare-calibration --manifest /data/order.jsonl --run /state/startup
bash deploy.sh verify-model --registered /state/models/lv3-... --manifest /data/smoke.jsonl --run /state/verify01
bash deploy.sh online --profile short144 --weights /models/naijavox/model.safetensors --ports 18080 18081 --calibration /data/calibration --run /state/live01
bash deploy.sh offline --weights /models/naijavox/model.safetensors --manifest /data/order.jsonl --run /state/batch01
bash deploy.sh transcribe --registered /state/models/lv3-... --audio /data/example.wav --word-timestamps --run /state/transcript01
bash deploy.sh stop
ASR_MODELS, ASR_DATA and ASR_STATE are host paths. Defaults are ./models, ./data and ./state beside deploy.sh.
Set ASR_CARD=0..7 for the physical device. ASR_DETACH=1 runs an online server in the background.
Set a new ASR_BUILD_SLOT and retry after a failed build. The existing build and logs are kept.
HELP
}
if (( $#==0 )) || [[ "$1" == "help" || "$1" == "--help" ]]; then usage; exit 0; fi
command -v docker >/dev/null || { echo 'Docker CLI is required on the target host' >&2; exit 2; }
card=${ASR_CARD:-0}
[[ "$card" =~ ^[0-9]+$ ]] || { echo 'ASR_CARD must be a physical numeric index' >&2; exit 2; }
name="ascendvox-card-$card"
slot=${ASR_BUILD_SLOT:-default}
[[ "$slot" =~ ^[a-zA-Z0-9_-]{1,32}$ ]] || { echo 'Invalid ASR_BUILD_SLOT' >&2; exit 2; }
if [[ "$1" == stop || "$1" == status ]]; then
    ref="$(docker container inspect -f '{{.Image}}' "$name")"
    [[ "$ref" == "$want" ]] || { echo "Different release under $name, use the matching deploy.sh" >&2; exit 2; }
    if [[ "$1" == status ]]; then
        docker container inspect -f '{{.State.Status}} {{.Image}}' "$name"
        exec docker logs --tail 12 "$name"
    fi
    exec docker stop --time 180 "$name"
fi
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] || { echo 'Requires Linux aarch64 for 910B3' >&2; exit 2; }
ref="$(docker image inspect -f '{{.Id}}' "$tag" 2>/dev/null || true)"
if [[ "$ref" != "$want" ]]; then
    [[ -r "$archive" ]] || { echo "Missing image archive $archive" >&2; exit 2; }
    printf '%s  %s\n' "$digest" "$archive" | sha256sum -c --strict -
    docker load --input "$archive"
    [[ "$(docker image inspect -f '{{.Id}}' "$tag")" == "$want" ]] || { echo 'Loaded image ID mismatch' >&2; exit 2; }
fi
if [[ "$1" == load ]]; then echo "$want"; exit 0; fi
models=${ASR_MODELS:-"$base/models"}
data=${ASR_DATA:-"$base/data"}
state=${ASR_STATE:-"$base/state"}
for folder in "$models" "$data" "$state"; do
    if [[ "$folder" == *','* || "$folder" == *$'\n'* || -z "$folder" ]]; then echo 'Invalid mount path' >&2; exit 2; fi
    mkdir -p -- "$folder"
done
models="$(realpath -e -- "$models")"
data="$(realpath -e -- "$data")"
state="$(realpath -e -- "$state")"
[[ "$state" != / && "$models" != / && "$data" != / ]] || { echo 'Use dedicated directories' >&2; exit 2; }
for item in "$models" "$data"; do
    if [[ "$item/" == "$state/"* || "$state/" == "$item/"* ]]; then
        echo 'Use separate input and state directories without overlap' >&2; exit 2
    fi
done
task=$1
device=1
net=none
case "$task" in
    register|inspect|prepare|prepare-calibration|doctor|help-registered) device=0 ;;
    online|up) net=host ;;
    offline|python|transcribe|calibrate|select|verify-model) ;;
    *) usage; exit 2 ;;
esac
for arg in "$@"; do
    case "$arg" in
        --help|--check|cpu|--device=cpu) device=0 ;;
        --npu) device=1 ;;
    esac
done
flags=(--rm --pull=never --platform linux/arm64 --shm-size=2g --stop-timeout 180 --network "$net"
       --mount "type=bind,src=$models,dst=/models,readonly"
       --mount "type=bind,src=$data,dst=/data,readonly"
       --mount "type=bind,src=$state,dst=/state"
       --mount "type=volume,src=ascendvox-__SHORT_ID__-card-$card-$slot,dst=/opt/whisper/app"
       --env PYTHONUNBUFFERED=1)
if (( device )); then
    [[ -d /usr/local/Ascend/driver ]] || { echo 'Install the matching host Ascend driver' >&2; exit 2; }
    flags+=(--name "$name" --mount "type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly")
    for node in "/dev/davinci$card" /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
        [[ -c "$node" ]] || { echo "Missing Ascend device $node" >&2; exit 2; }
        flags+=(--device "$node:$node:rw")
    done
    smi="$(command -v npu-smi)" || { echo 'npu-smi required on host' >&2; exit 2; }
    flags+=(--mount "type=bind,src=$(realpath -e -- "$smi"),dst=/usr/local/bin/npu-smi,readonly")
    if [[ -f /etc/ascend_install.info ]]; then
        flags+=(--mount type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly)
    fi
else
    flags+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0)
    if [[ "$task" == online || "$task" == up ]]; then flags+=(--name "$name"); fi
fi
if [[ "$task" == up ]]; then
    for arg in "$@"; do
        case "$arg" in
            --help|-h) exec docker run "${flags[@]}" "$want" up --help ;;
            --run|--run=*) echo 'up generates a fresh run directory. Use online to specify --run.' >&2; exit 2 ;;
        esac
    done
    limit=${ASR_READY_SECONDS:-1200}
    [[ "$limit" =~ ^[1-9][0-9]{0,4}$ ]] || { echo 'Invalid ASR_READY_SECONDS' >&2; exit 2; }
    run="up-card-$card-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    [[ ! -e "$state/$run" ]] || exit 2
    id="$(docker run "${flags[@]}" -e "WHISPER_BOOTLOG=/state/$run.container.log" -d "$want" "$@" --run "/state/$run")"
    trap 'docker stop --time 180 "$id" >/dev/null || true; exit 130' INT TERM
    printf 'Starting %s. Evidence in %s/%s\n' "$name" "$state" "$run"
    echo "Use docker logs -f $name in another terminal to monitor compilation."
    # Inspect the exact new container. Do not stop or reuse a different deployment.
    for ((seconds=0;seconds<limit;seconds++)); do
        running="$(docker container inspect -f '{{.State.Running}}' "$id" 2>/dev/null || true)"
        if [[ "$running" != true ]]; then
            echo "Service exited before readiness. Review $state/$run.container.log" >&2
            docker logs --tail 20 "$id" >&2 || true
            exit 1
        fi
        if [[ -s "$state/$run/ready.json" ]] || { ((seconds % 5 == 0)) && docker exec "$id" /bin/sh -c 'test -s "$1"' _ "/state/$run/ready.json" 2>/dev/null; }; then
            trap - INT TERM
            printf 'READY %s/%s/ready.json\n' "$state" "$run"
            docker exec "$id" python -IB -c 'import json,sys; x=json.load(open(sys.argv[1])); print("Loopback ports",x.get("ports",x.get("ports812")))' "/state/$run/ready.json"
            exit 0
        fi
        sleep 1
    done
    echo 'Startup timed out. Stopping this launch.' >&2
    docker stop --time 180 "$id" >/dev/null || true
    exit 1
fi
if [[ "$task" == online && "${ASR_DETACH:-0}" == 1 ]]; then flags+=(-d); fi
exec docker run "${flags[@]}" "$want" "$@"
