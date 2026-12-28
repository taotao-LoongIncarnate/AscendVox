#!/usr/bin/env bash
# This launcher runs only from an assembled package.
set -euo pipefail
umask 077
base="$(cd -- "$(dirname -- "$0")" && pwd -P)"
fail() { echo "$1" >&2; exit 2; }
verify=(python3 -I -B -S "$base/verify.py" "$base")
action=${1:-help}
if (( $# )); then shift; fi
case "$action" in
    verify) exec "${verify[@]}" "$@" ;;
    local)
        [[ ! -f "$base/image.json" ]] || fail "local needs the code package"
        "${verify[@]}" >/dev/null
        cd "$base/app"
        if [[ ${1:-} == optimize ]]; then
            shift
            exec python3 -B -m tools.cv2_optimize "$@"
        fi
        exec python3 -B -m sdk.cosyvoice2 "$@" ;;
    build) [[ $# == 0 ]] || fail "usage: deploy.sh build" ;;
    load) [[ $# == 0 ]] || fail "usage: deploy.sh load" ;;
    up) (( $# >= 3 )) || fail "usage: deploy.sh up MODEL_DIR VOICES_DIR TOKEN_FILE [CARD [PORT [-- OPTIONS...]]]" ;;
    optimize) (( $# >= 3 )) || fail "usage: deploy.sh optimize MODEL_DIR INPUT_DIR EMPTY_OUTPUT_DIR [CARD [-- OPTIONS...]]" ;;
    batch) (( $# >= 4 )) || fail "usage: deploy.sh batch MODEL_DIR VOICES_DIR EMPTY_OUTPUT_DIR JOBS.jsonl [CARD [-- OPTIONS...]]" ;;
    *) fail "usage: deploy.sh verify|local|build|load|optimize|batch|up ..." ;;
esac
if [[ -f "$base/image.json" ]]; then
    [[ "$action" != build ]] || fail "build needs the wheel package"
    image="$("${verify[@]}" --image-id)"
else
    [[ "$action" != load ]] || fail "load needs the prebuilt image"
    release="$("${verify[@]}" --wheels)"
fi
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] || fail "requires a Linux ARM64 host"
command -v docker >/dev/null || fail "Docker CLI required"
if [[ "$action" == up || "$action" == optimize || "$action" == batch ]]; then
    for path in "$1" "$2" "$3"; do
        [[ "$path" != *$'\n'* ]] || fail "invalid bind path"
    done
    IFS= read -r -d '' model < <(realpath -ez -- "$1" 2>/dev/null) || fail "missing model directory"
    IFS= read -r -d '' voices < <(realpath -ez -- "$2" 2>/dev/null) || fail "missing voices directory"
    IFS= read -r -d '' third < <(realpath -ez -- "$3" 2>/dev/null) || fail "missing token or output"
    card=${4:-0}
    if [[ "$action" == batch ]]; then
        IFS= read -r -d '' jobs < <(realpath -ez -- "$4" 2>/dev/null) || fail "missing batch orders"
        [[ -f "$jobs" && -s "$jobs" && "$jobs" != *','* && "$jobs" != *'"'* && "$jobs" != *$'\n'* ]] ||
            fail "invalid batch orders"
        card=${5:-0}
    fi
    [[ "$card" =~ ^[0-9]+$ ]] || fail "invalid physical card"
    [[ -d "$model" && -d "$voices" ]] || fail "invalid model or voices directory"
    for path in "$model" "$voices" "$third"; do
        [[ "$path" != / && "$path" != *','* && "$path" != *'"'* && "$path" != *$'\n'* &&
           "$path/" != "$base/"* && "$base/" != "$path/"* ]] || fail "use separate input paths"
    done
    if [[ "$action" == up ]]; then
        port=${5:-8000}
        [[ "$port" =~ ^[1-9][0-9]{0,4}$ && "$port" -le 65535 ]] || fail "invalid port"
        [[ -s "$third" && -f "$third" ]] || fail "invalid token file"
        prefix=5
    else
        port=$action
        for path in "$model" "$voices"; do
            [[ "$third/" != "$path/"* && "$path/" != "$third/"* ]] || fail "output overlaps input"
        done
        [[ ! -L "$3" && -d "$third" && -O "$third" && -r "$third" && -w "$third" && -x "$third" &&
           "$(stat -c %a -- "$third")" == 700 ]] || fail "use a private writable output directory"
        contents="$(find "$third" -mindepth 1 -maxdepth 1 -printf x -quit)"
        [[ -z "$contents" ]] || fail "use an empty output directory"
        if [[ "$action" == batch ]]; then prefix=5; else prefix=4; fi
    fi
    options=()
    declare -A seen=()
    manual=0
    if (( $# > prefix )); then
        shift "$prefix"
        [[ $1 == -- && $# -gt 1 ]] || fail "put -- before options"
        shift
        while (( $# )); do
            option=$1
            shift
            # No arbitrary Docker switches, new mount points or alternate devices.
            case "$option" in
                --precision|--npu-base-format|--timeout|--voice-pack-sha256|--lexicon-sha256|--calibration-sha256|\
                --campplus-sha256|--speech-tokenizer-sha256) ;;
                --workers) [[ "$action" != up ]] || fail "unexpected worker option" ;;
                --offline-pipeline)
                    [[ "$action" == batch ]] || fail "unexpected offline option"
                    manual=1 ;;
                --price-per-hour|--eos-retries|--reuse-speech-tokens)
                    [[ "$action" == batch ]] || fail "unexpected offline option" ;;
                --optimization-sha256) [[ "$action" != optimize ]] || fail "unexpected plan" ;;
                --studio|--cosyvoice-api|--concurrency|--queue-size|--queue-timeout|--warmup-requests)
                    [[ "$action" == up ]] || fail "unexpected server option" ;;
                --flow-prompt-frames|--cache-voice|--profile|--max-batch|--continuous|--fast-decode|--npu-prompts|--batch-wait-ms|--flow-steps|--flow-schedule|--first-hop|--duplex-first-hop|\
                --flow-graph-frames|--hift-graph-frames|--prefill-graph-lengths|--duplex-hops|--flow-encoder-graph|--flow-graph-precision|--flow-batch-size|--trim-leading-ms|\
                --tuning|--tuning-sha256|--w8a8|--calibration|--skip-layers)
                    [[ "$action" != optimize ]] || fail "unexpected engine option"
                    manual=1 ;;
                --warmup|--repeat|--buffer-ms|--quick|--graph-reference|--allow-approximate|--fit-w8a8|--fit-steps|--input-id|\
                --max-ttfa-ms|--max-signal-ms|--max-stall-ms|--min-voice-cosine|--min-mel-cosine|\
                --max-duration-delta|--max-pause-growth-ms|--max-rms-db)
                    [[ "$action" == optimize ]] || fail "unexpected measurement option" ;;
                *) fail "unsupported option" ;;
            esac
            [[ "$option" == --cache-voice || ! ${seen[$option]+yes} ]] || fail "duplicate option"
            seen[$option]=1
            options+=("$option")
            case "$option" in
                --offline-pipeline|--reuse-speech-tokens|--studio|--cosyvoice-api|--quick|--graph-reference|--allow-approximate|--npu-base-format|--continuous|--fast-decode|--npu-prompts|--flow-encoder-graph|--w8a8) continue ;;
                --flow-graph-frames|--hift-graph-frames|--prefill-graph-lengths|--duplex-hops|--skip-layers)
                    [[ ${1:-} =~ ^[0-9]+$ ]] || fail "expected a list of integers"
                    while (( $# )) && [[ $1 =~ ^[0-9]+$ ]]; do options+=("$1"); shift; done
                    continue ;;
                *-sha256) [[ ${1:-} =~ ^[a-f0-9]{64}$ ]] || fail "invalid SHA-256" ;;
            esac
            [[ -n ${1:-} && $1 != -* ]] || fail "missing option value"
            options+=("$1")
            shift
        done
    fi
    voice_args=()
    if [[ ${seen[--optimization-sha256]+yes} ]]; then
        [[ $manual == 0 && ! ${seen[--voice-pack-sha256]+yes} && ! ${seen[--calibration-sha256]+yes} ]] ||
            fail "optimization supplies its own voices and settings"
        for entry in optimization.json tuning.json; do
            [[ -f "$voices/$entry" && ! -L "$voices/$entry" ]] || fail "missing optimization or tuning receipt"
        done
        voice_args=(--optimization /voices)
    elif [[ -f "$voices/voices.safetensors" && ! -L "$voices/voices.safetensors" && ! -e "$voices/voices.json" && ! -L "$voices/voices.json" ]]; then
        [[ "$action" == up || ${seen[--voice-pack-sha256]+yes} ]] || fail "pin the source voice pack"
        voice_args=(--voice-pack /voices/voices.safetensors)
    elif [[ -f "$voices/voices.json" && ! -L "$voices/voices.json" && ! -e "$voices/voices.safetensors" && ! -L "$voices/voices.safetensors" ]]; then
        [[ ! ${seen[--voice-pack-sha256]+yes} ]] || fail "no voice pack"
        voice_args=(--voices /voices/voices.json)
    elif [[ ( "$action" != optimize && ! ${seen[--cosyvoice-api]+yes} &&
             ( ! -f "$model/spk2info.pt" || -L "$model/spk2info.pt" ) ) ||
            ${seen[--voice-pack-sha256]+yes} ||
            -e "$voices/voices.json" || -L "$voices/voices.json" ||
            -e "$voices/voices.safetensors" || -L "$voices/voices.safetensors" ]]; then
        fail "provide exactly one regular voices.json or voices.safetensors file"
    fi
    if [[ ${seen[--lexicon-sha256]+yes} ]]; then
        [[ -f "$voices/lexicon.json" && ! -L "$voices/lexicon.json" ]] || fail "missing lexicon.json"
        voice_args+=(--lexicon /voices/lexicon.json)
    fi
    [[ -d /usr/local/Ascend/driver ]] || fail "matching Ascend driver required"
    flags=(--rm --pull=never --platform linux/arm64 --name "ascendvox-cv2-$card-$port"
           --user "$(id -u):$(id -g)"
           --shm-size=2g --stop-timeout 360 --cap-drop ALL --security-opt no-new-privileges
           --read-only --tmpfs /tmp:rw,exec,nosuid,nodev,mode=1777
           --mount "type=bind,src=$model,dst=/model,readonly"
           --mount "type=bind,src=$voices,dst=/voices,readonly"
           --mount "type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly")
    if [[ "$action" == up ]]; then
        flags+=(--publish "127.0.0.1:$port:8000" --mount "type=bind,src=$third,dst=/secrets/token,readonly")
    elif [[ "$action" == batch ]]; then
        flags+=(--network=none --mount "type=bind,src=$third,dst=/out"
                --mount "type=bind,src=$jobs,dst=/jobs.jsonl,readonly")
    else
        [[ -f "$voices/requests.jsonl" && ! -L "$voices/requests.jsonl" ]] || fail "missing measurement requests"
        if [[ -e "$voices/options.json" || -L "$voices/options.json" ]]; then
            [[ -f "$voices/options.json" && ! -L "$voices/options.json" ]] || fail "invalid candidate file"
            options+=(--candidates /voices/options.json)
        fi
        if [[ ${seen[--calibration-sha256]+yes} ]]; then
            [[ ! ${seen[--fit-w8a8]+yes} && -f "$voices/calibration.safetensors" &&
               ! -L "$voices/calibration.safetensors" ]] || fail "invalid or conflicting calibration input"
            options+=(--calibration /voices/calibration.safetensors)
        fi
        flags+=(--network=none --mount "type=bind,src=$third,dst=/out")
    fi
    for group in $(id -G); do
        flags+=(--group-add "$group")
    done
    for node in "/dev/davinci$card" /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
        [[ -c "$node" ]] || fail "Ascend device unavailable"
        flags+=(--device "$node:$node:rw")
    done
    if [[ -f /etc/ascend_install.info ]]; then
        flags+=(--mount type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly)
    fi
fi
if [[ -f "$base/image.json" ]]; then
    if ! docker image inspect "$image" >/dev/null 2>&1; then
        docker load --input "$base/ascendvox-cosyvoice2-arm64.tar"
    fi
    [[ "$(docker image inspect -f '{{.Id}} {{.Os}}/{{.Architecture}}' "$image")" == "$image linux/arm64" ]] ||
        fail "wrong loaded image"
else
    work="$(mktemp -d)"
    trap 'rm -f -- "$work/image.id"; rmdir -- "$work"' EXIT
    docker build --network=none --platform linux/arm64 --tag "ascendvox-cv2:$release" \
        --iidfile "$work/image.id" "$base"
    image="$(cat "$work/image.id")"
    [[ "$image" =~ ^sha256:[0-9a-f]{64}$ ]] || fail "missing image digest"
    rm -f -- "$work/image.id"
    rmdir -- "$work"
    trap - EXIT
fi
if [[ "$action" == batch ]]; then
    exec docker run "${flags[@]}" "$image" batch --model-dir /model "${voice_args[@]}" \
        --device npu:0 --requests /jobs.jsonl --output-dir /out/audio "${options[@]}"
fi
if [[ "$action" == optimize ]]; then
    exec docker run "${flags[@]}" "$image" optimize --source /model "${voice_args[@]}" \
        --device npu:0 --requests /voices/requests.jsonl --output /out/optimized "${options[@]}"
fi
if [[ "$action" != up ]]; then echo "$image"; exit 0; fi
exec docker run "${flags[@]}" "$image" serve --model-dir /model "${voice_args[@]}" \
    --device npu:0 --host 0.0.0.0 --port 8000 --token-file /secrets/token "${options[@]}"
