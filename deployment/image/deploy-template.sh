#!/usr/bin/env bash
# Host launcher for a single Ascend 910B3. All input paths are local.
set -euo pipefail
umask 077
base="$(cd -- "$(dirname -- "$0")" && pwd -P)"
tag='ascendvox:registered-arm64'
want='sha256:__IMAGE_ID__'
archive="$base/ascendvox-arm64.tar"
digest='__TAR_SHA__'
usage() {
    cat <<'HELP'
bash deploy.sh up                                      # ./models/customer -> online
bash deploy.sh up --profile short144 --calibration /data/calibration
bash deploy.sh up --short-window --batch-size 4         # experimental 1-4 s speech, graded C288
bash deploy.sh prepare-short --registered /state/models/wsp-... --expect-id wsp-... --manifest /data/cal.jsonl --run /state/fit
bash deploy.sh up --short-window --registered /state/models/wsp-... --short-profile /state/fit/short-profile.json --short-profile-sha256 SHA256
bash deploy.sh status
bash deploy.sh doctor [--resources] [--target|--npu]
bash deploy.sh fetch --list
bash deploy.sh fetch tiny.en --download                # explicit HTTPS, isolated public cache
bash deploy.sh fetch tiny.en --check
bash deploy.sh render --transcript /state/transcript01/transcript.json --variant zh-Hans --run /state/display01
bash deploy.sh probe --source /models/customer
bash deploy.sh register --source /models/customer --registry /state/models
bash deploy.sh merge-adapter --registered /state/models/wsp-... --adapter /models/lora --check
bash deploy.sh tune-batch --registered /state/models/wsp-... --validation-manifest /data/validation.jsonl --run /state/tune01
bash deploy.sh prepare-calibration --registered /state/models/lv3-... --manifest /data/clips.jsonl --run /state/startup
bash deploy.sh up --registered /state/models/lv3-... --calibration /state/startup --profile short144
bash deploy.sh replay-registered --registered /state/models/lv3-... --expect-id lv3-... --calibration /state/startup --manifest /data/test.jsonl --run /state/check01
bash deploy.sh offline --registered /state/models/lv3-... --calibration /state/startup --offline-policy fast --manifest /data/order.jsonl --run /state/batch01
bash deploy.sh compare-registered --registered /state/models/lv3-... --expect-id lv3-... --calibration /state/startup --manifest /data/order.jsonl --native-run /state/native01 --fast-run /state/batch01 --run /state/compare01
bash deploy.sh prepare-calibration --manifest /data/order.jsonl --run /state/startup
bash deploy.sh verify-model --registered /state/models/lv3-... --manifest /data/smoke.jsonl --run /state/verify01
bash deploy.sh online --profile short144 --weights /models/naijavox/model.safetensors --ports 18080 18081 --calibration /data/calibration --run /state/live01
bash deploy.sh offline --weights /models/naijavox/model.safetensors --manifest /data/order.jsonl --run /state/batch01
bash deploy.sh transcribe --registered /state/models/lv3-... --audio /data/example.wav --word-timestamps --run /state/transcript01
bash deploy.sh stop
ASR_MODELS, ASR_DATA and ASR_STATE are host paths. Defaults are ./models, ./data and ./state beside deploy.sh.
Set ASR_CARD=0..7 for the physical device. ASR_DETACH=1 runs an online server in the background.
Set ASR_REQUIRE_IDLE=1 to require a root-owned host check for visible users of the selected device.
Set a new ASR_BUILD_SLOT and retry after a failed build. The existing build and logs are kept.
HELP
}
if (( $#==0 )) || [[ "$1" == "help" || "$1" == "--help" ]]; then usage; exit 0; fi
command -v docker >/dev/null || { echo 'Docker CLI is required on the target host' >&2; exit 2; }
card=${ASR_CARD:-0}
[[ "$card" =~ ^(0|[1-9][0-9]*)$ ]] || { echo 'ASR_CARD must be a physical index without leading zeros' >&2; exit 2; }
name="ascendvox-card-$card"
slot=${ASR_BUILD_SLOT:-default}
[[ "$slot" =~ ^[a-zA-Z0-9_-]{1,32}$ ]] || { echo 'Invalid ASR_BUILD_SLOT' >&2; exit 2; }
idle=${ASR_REQUIRE_IDLE:-0}
[[ "$idle" == 0 || "$idle" == 1 ]] || { echo 'ASR_REQUIRE_IDLE must be 0 or 1' >&2; exit 2; }

check_owner() {
    local text first second
    text="$(docker exec "$1" python -IBS /opt/whisper/app/service_health.py "/state/$2/ready.json")" || return 1
    [[ "$text" =~ ^Loopback\ ports\ \[([1-9][0-9]{0,4}),\ ([1-9][0-9]{0,4})\]$ ]] || return 1
    first=${BASH_REMATCH[1]}
    second=${BASH_REMATCH[2]}
    (( first != second && first <= 65535 && second <= 65535 )) || return 1
    printf '%s\n' "$text"
}

check_card() {
    local other activity result
    # Docker's unique --name is the actual reservation across our launchers.
    # The optional host snapshot is only evidence for this device at this instant.
    other="$(docker container ls -a --filter "name=^/$name$" --format '{{.Names}}')" || {
        echo "Cannot check the Docker reservation for $name. Check daemon access." >&2; exit 2
    }
    if [[ -n "$other" ]]; then
        echo "$name is already reserved. Inspect it on the host without interrupting its job." >&2
        exit 2
    fi
    if (( ! idle )); then return; fi
    if [[ "$(id -u)" != 0 ]] || ! command -v fuser >/dev/null || ! command -v timeout >/dev/null; then
        echo 'ASR_REQUIRE_IDLE=1 needs host root permissions, fuser and timeout.' >&2
        exit 2
    fi
    if activity="$(LC_ALL=C timeout 5 fuser "/dev/davinci$card" 2>&1)"; then
        echo "Selected card $card already has visible users. Wait for its owner to release it." >&2
        exit 2
    else
        result=$?
    fi
    if [[ $result != 1 || -n "$activity" ]]; then
        echo "Cannot establish whether card $card is busy. Check device access and host process visibility." >&2
        exit 2
    fi
    echo "No visible open handles on physical card $card at preflight. Confirm allocation separately." >&2
}

if [[ "$1" == stop || "$1" == status ]]; then
    (( $#==1 )) || { echo 'status and stop do not take extra arguments' >&2; exit 2; }
    read -r id ref < <(docker container inspect -f '{{.Id}} {{.Image}}' "$name") || {
        echo "Could not inspect $name. Check the card number and Docker daemon." >&2; exit 2
    }
    [[ "$id" =~ ^[a-f0-9]{64}$ ]] || { echo 'Invalid container ID' >&2; exit 2; }
    [[ "$ref" == "$want" ]] || { echo "Different release under $name, use the matching deploy.sh" >&2; exit 2; }
    task="$(docker container inspect -f '{{index .Config.Labels "io.ascendvox.task"}}' "$id")"
    run="$(docker container inspect -f '{{index .Config.Labels "io.ascendvox.run"}}' "$id")"
    # Older up launches already carry a generated, card-specific run label.
    if [[ -z "$task" && "$run" =~ ^up-card-$card-[0-9]{8}T[0-9]{6}Z-[0-9]+$ ]]; then task=up; fi
    if [[ "$task" != online && "$task" != up ]]; then
        echo "$name is not a managed service. Do not stop offline or unrecognized jobs with this command." >&2
        exit 2
    fi
    if [[ "$task" == up && ! "$run" =~ ^up-card-$card-[0-9]{8}T[0-9]{6}Z-[0-9]+$ ]]; then
        echo 'Service run label differs from the selected card' >&2; exit 2
    fi
    if [[ "$1" == status ]]; then
        status="$(docker container inspect -f '{{.State.Status}}' "$id")"
        printf '%s %s %s\n' "$name" "$status" "$want"
        [[ "$status" == running ]] || { echo 'Service is not running' >&2; exit 1; }
        [[ "$run" =~ ^[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*$ ]] || {
            echo 'No usable run label. Use online --run /state/NAME or up for listener checks.' >&2; exit 1
        }
        check_owner "$id" "$run" || { echo 'Both service listeners must pass the owner check' >&2; exit 1; }
        exit 0
    fi
    exec docker stop --time 180 "$id"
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
for folder in "$models" "$data" "$state"; do
    if [[ "$folder" == / || "$folder" == *','* || "$folder" == *$'\n'* || "$folder" == *'"'* || ! -d "$folder" ]]; then
        echo 'Use dedicated directories without comma, quote or newline' >&2; exit 2
    fi
done
for item in "$models" "$data"; do
    if [[ "$item/" == "$state/"* || "$state/" == "$item/"* ]]; then
        echo 'Use separate input and state directories without overlap' >&2; exit 2
    fi
done
task=$1
check_only=0
device=1
net=none
case "$task" in
    probe|fetch|render|merge-adapter|register|inspect|prepare|prepare-calibration|doctor|help-registered|compare-registered) device=0 ;;
    online|up) net=host ;;
    replay-registered) device=0; net=host ;;
    offline|python|transcribe|calibrate|prepare-short|select|verify-model|tune-batch) ;;
    *) usage; exit 2 ;;
esac
prev=
run_path=
download=0
for arg in "$@"; do
    if [[ "$prev" == --device && "$arg" == cpu ]]; then device=0; fi
    if [[ "$prev" == --run ]]; then run_path=$arg; fi
    case "$arg" in
        --help|-h) device=0; check_only=1 ;;
        --device=cpu) device=0 ;;
        --check) device=0; check_only=1 ;;
        --npu) if [[ "$task" == doctor ]]; then device=1; fi ;;
        --download) download=1 ;;
        --run=*) run_path=${arg#--run=} ;;
    esac
    prev=$arg
done
if (( check_only )); then device=0; net=none; fi
if [[ "$task" == fetch ]] && (( download )); then
    if (( check_only )); then echo 'Use --download separately from --help and --check.' >&2; exit 2; fi
    # This is the only networked acquisition command. Never attach any private
    # input, the rest of /state, the compiler volume or a host device to it.
    for key in HF_HUB_OFFLINE TRANSFORMERS_OFFLINE ASCENDVOX_OFFLINE; do
        value=${!key:-}
        case "${value^^}" in
            ""|0|NO|FALSE|OFF) ;;
            *) echo "Download disabled by $key" >&2; exit 2 ;;
        esac
    done
    cache="$state/sources"
    [[ ! -L "$cache" ]] || { echo 'Use a dedicated public cache directory' >&2; exit 2; }
    mkdir -p -- "$cache"
    [[ "$(realpath -e -- "$cache")" == "$cache" ]] || exit 2
    exec docker run --rm --pull=never --platform linux/arm64 --network bridge --read-only \
        --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges=true \
        --tmpfs /tmp:rw,nosuid,nodev,noexec --mount "type=bind,src=$cache,dst=/state/sources" \
        -e WHISPER_MODEL_CACHE=/state/sources -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 \
        -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCENDVOX_CPU_ONLY=1 "$want" "$@"
fi
flags=(--rm --pull=never --platform linux/arm64 --shm-size=2g --stop-timeout 180 --network "$net"
       --mount "type=bind,src=$models,dst=/models,readonly"
       --mount "type=bind,src=$data,dst=/data,readonly"
       --mount "type=bind,src=$state,dst=/state"
       --mount "type=volume,src=ascendvox-__SHORT_ID__-card-$card-$slot,dst=/opt/whisper/app"
       --env PYTHONUNBUFFERED=1 --env WHISPER_MODEL_CACHE=/state/sources)
if (( device )); then
    check_card
    [[ -d /usr/local/Ascend/driver ]] || { echo 'Install the matching host Ascend driver' >&2; exit 2; }
    flags+=(--name "$name" --mount "type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly")
    for node in "/dev/davinci$card" /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
        [[ -c "$node" ]] || { echo "Missing Ascend device $node" >&2; exit 2; }
        flags+=(--device "$node:$node:rw")
    done
    smi="$(command -v npu-smi)" || { echo 'npu-smi required on host' >&2; exit 2; }
    smi="$(realpath -e -- "$smi")"
    [[ -f "$smi" && -x "$smi" && "$smi" != *','* && "$smi" != *$'\n'* && "$smi" != *'"'* ]] || {
        echo 'npu-smi must be an executable at a valid bind path' >&2; exit 2
    }
    flags+=(--mount "type=bind,src=$smi,dst=/usr/local/bin/npu-smi,readonly")
    if [[ -f /etc/ascend_install.info ]]; then
        flags+=(--mount type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly)
    fi
else
    flags+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e ASCENDVOX_CPU_ONLY=1)
    if (( ! check_only )) && [[ "$task" == online || "$task" == up ]]; then flags+=(--name "$name"); fi
fi
if (( ! check_only )); then
    flags+=(--label "io.ascendvox.task=$task")
    if [[ "$task" == online && "$run_path" =~ ^/state/[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)*$ ]]; then
        flags+=(--label "io.ascendvox.run=${run_path#/state/}")
    fi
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
    for path in "$state/$run" "$state/$run.container.log"; do
        [[ ! -e "$path" && ! -L "$path" ]] || { echo 'Generated run directory or boot log already exists' >&2; exit 2; }
    done
    if (( check_only )); then exec docker run "${flags[@]}" "$want" "$@" --run "/state/$run"; fi
    id="$(docker run "${flags[@]}" --label "io.ascendvox.run=$run" -e "WHISPER_BOOTLOG=/state/$run.container.log" -d "$want" "$@" --run "/state/$run")"
    [[ "$id" =~ ^[a-f0-9]{64}$ ]] || { echo 'Invalid launch response. Inspect the selected card before retrying.' >&2; exit 2; }
    trap 'docker stop --time 180 "$id" >/dev/null || true; exit 130' INT TERM
    printf 'Starting %s. Evidence in %s/%s\n' "$name" "$state" "$run"
    echo "Use docker logs -f $name in another terminal to monitor compilation."
    # Inspect the exact new container. Do not stop or reuse a different deployment.
    began=$SECONDS
    for ((attempt=0;SECONDS-began<limit;attempt++)); do
        running="$(docker container inspect -f '{{.State.Running}}' "$id" 2>/dev/null || true)"
        if [[ "$running" != true ]]; then
            echo "Service exited before readiness. Review $state/$run.container.log" >&2
            exit 1
        fi
        if [[ -s "$state/$run/ready.json" ]] || ((attempt % 5 == 0)); then
            if check_owner "$id" "$run" 2>/dev/null; then
                trap - INT TERM
                printf 'READY %s/%s/ready.json\n' "$state" "$run"
                exit 0
            fi
        fi
        sleep 1
    done
    echo 'Startup timed out. Check both loopback listeners and the boot log. Stopping this launch.' >&2
    docker stop --time 180 "$id" >/dev/null || true
    exit 1
fi
if [[ "$task" == online && "${ASR_DETACH:-0}" == 1 ]] && (( ! check_only )); then flags+=(-d); fi
exec docker run "${flags[@]}" "$want" "$@"
