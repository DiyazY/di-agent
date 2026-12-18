#!/usr/bin/env bash
# collect.sh — run and export real held-out sessions (ladder study, Task 0.10).
#
#   sudo ./collect.sh preflight <out-dir>                         on the node: checks + facts
#   sudo ./collect.sh run <session-id> <out-dir> [sessions.json]  on the node: one session
#        ./collect.sh validate <session-dir>                      the session-validity gate
#        ./collect.sh export <dataset-dir> <session-dir>...       anywhere: label and assemble
#        ./collect.sh export-args <session-dir> <out-dir>         dry run: export-live's arguments
#        ./collect.sh stage-list                                  anywhere: files to stage, with SHA-256
#
# `run` reuses poc/casestudy: capture.sh records the agent's API, the workloads are
# poc/casestudy/workloads/*.yaml rendered with the session's parameters as container
# environment variables (never forked files), and the agent is started as schedule.sh
# starts it. The node is provisioned beforehand (README).
#
# Timetable (minutes from agent start; sessions.json: 10, 3 waves x 35, gaps 2, 15):
#   0 .. baseline_min      k0s system pods only (fresh map)
#   each wave              its planted pods (and host-level units) start at the plan's
#                          random offsets (gaps of 25-55 s), are deleted hold_min after the
#                          wave starts; the next wave starts gap_min later
#   + tail_min             agent stopped; journal generations, state.json and the capture
#                          backend's directory copied into the session directory
# SCALE=0.05 runs the timetable at a twentieth of its length, to try the script out.
#
# No model runs: agent-realset.yaml has tier 1 = the abstaining capture backend (no model,
# it only records renderings and snapshots under capture_dir), tier 2 `none`, relief off.
# Nothing here evaluates a model, and nothing reads the labels but `export`.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CASESTUDY="${CASESTUDY:-$HERE/../../poc/casestudy}"
AGENT="${AGENT:-$CASESTUDY/agent}"
CONFIG="${CONFIG:-$HERE/agent-realset.yaml}"
LOCK="${LOCK:-$HERE/../STUDY.lock}"
API="${API:-http://localhost:9090}"
NETDATA="${NETDATA:-http://localhost:19999}"
STATE=/var/lib/di-agent/state.json
SCALE="${SCALE:-1}"
KUBECTL=(k0s kubectl)
PY="${PY:-$HERE/../.venv/bin/python}"
[ -x "$PY" ] || PY=python3
LABELGEN="${LABELGEN:-labelgen}"
# The capture backend's directory and the tier 0 rules, as the agent's spec names them:
# collect.sh copies that directory and export-live re-applies those rules.
cfg_value() { # cfg_value <key>: a scalar from CONFIG's flow-style mapping (capture_dir: /x,)
    sed -n "/^[[:space:]]*#/d; s/.*[{ ,]$1: *\([^,} ]*\).*/\1/p" "$CONFIG" | head -1
}
cfg_rules() { # the tier 0 rules list, comma-joined (rules: [a, b])
    sed -n 's/^ *rules: *\[\(.*\)\].*/\1/p' "$CONFIG" | head -1 | tr -d ' '
}
CAPTURE_DIR="$(cfg_value capture_dir)"
LIVENESS_EVERY=10     # s between agent health polls
JOURNAL_EVERY=5       # s between checks for a rotated journal generation

die() { echo "collect: $*" >&2; exit 1; }

mark() { # mark <phase> <event> [jq --arg ...]
    local phase="$1" event="$2"; shift 2
    jq -cn --argjson t "$(date +%s.%N)" --arg p "$phase" --arg e "$event" "$@" \
        '{t: $t, phase: $p, event: $e} + ($ARGS.named | del(.t, .p, .e))' >>"$OUT/phases.jsonl"
    echo "[$(date +%T)] $phase: $event"
}

# ── preflight ────────────────────────────────────────────────────────────────
netdata_ram() { # one row of system.ram (MiB) as a JSON object {dim: value}
    curl -sf "$NETDATA/api/v1/data?chart=system.ram&after=-1&points=1&format=json" |
        jq -c '. as $d | [range(1; $d.labels | length)] | map({key: $d.labels[.], value: $d.data[0][.]}) | from_entries'
}

netdata_sample_wait() {
    local update_every
    update_every=$(curl -sf "$NETDATA/api/v1/chart?chart=system.ram" | jq -r '.update_every // 1')
    awk -v u="$update_every" 'BEGIN {
        if (u !~ /^[0-9]+([.][0-9]+)?$/ || u <= 0) exit 1
        wait = 2 * u
        if (wait < 4) wait = 4
        printf "%g\n", wait
    }'
}

meminfo_cached_mib() {
    awk '/^Cached:/ { printf "%.3f", $2 / 1024; found=1; exit }
         END { if (!found) exit 1 }' "${1:-/proc/meminfo}"
}

ram_dims_rising() { # ram_dims_rising <before-json> <after-json>: dims (not free) that rose > 150 MiB
    jq -cn --argjson a "$1" --argjson b "$2" \
        '[$b | to_entries[] | select(.key != "free" and (.value - ($a[.key] // 0)) > 150) | .key]'
}

ram_dims_delta_mib() {
    jq -cn --argjson before "$1" --argjson after "$2" \
        'reduce ($after | to_entries[] | select(.key != "free")) as $d
         ({}; .[$d.key] = ($d.value - ($before[$d.key] // 0)))'
}

ram_shmem_after_write() {
    local wait="$1" file="${2:-/dev/shm/realset-probe}" after
    dd if=/dev/zero of="$file" bs=1M count=256 status=none
    sleep "$wait"
    after=$(netdata_ram)
    rm -f "$file"
    printf '%s\n' "$after"
}

psi_some_total() { awk '/^some/ { for (i = 1; i <= NF; i++) if ($i ~ /^total=/) { sub("total=", "", $i); print $i } }' /proc/pressure/cpu; }

system_pods_preflight() {
    local pod_json report status
    pod_json=$("${KUBECTL[@]}" --request-timeout=30s get pods -n kube-system -o json 2>/dev/null) ||
        return 20
    if report=$(printf '%s\n' "$pod_json" | "$PY" "$HERE/validate.py" --check-system-pods); then
        printf '%s\n' "$report"
        return 0
    else
        status=$?
    fi
    if [ "$status" = 1 ] && [ -n "$report" ]; then
        printf '%s\n' "$report"
        return 1
    fi
    if [ "$status" = 2 ] && [ -n "$report" ]; then
        printf '%s\n' "$report"
        return 2
    fi
    return 21
}

preflight_refuse() {
    local out="$1" system_pods="$2" pagecache_check="$3" fails_json
    shift 3
    local fails=("$@")
    if command -v jq >/dev/null 2>&1; then
        if fails_json=$(printf '%s\n' "${fails[@]}" | jq -R . | jq -s .); then
            if ! jq -n --argjson pods "$system_pods" --argjson errors "$fails_json" \
                --argjson pagecache_check "$pagecache_check" \
                '{system_pods: $pods, preflight_errors: $errors,
                  ram_pagecache_check: $pagecache_check}' >"$out/preflight.json"; then
                fails+=("jq failed to write preflight evidence")
            fi
        else
            fails+=("jq failed to serialize preflight refusal details")
        fi
    fi
    printf 'preflight: %s\n' "${fails[@]}" >&2
    echo "preflight refused; keep the evidence in $out and retry with a new directory" >&2
    return 1
}

pagecache_refuse_if_needed() {
    local out="$1" system_pods="$2" report="$3" error check
    error=$(jq -r '.error // empty' <<<"$report")
    [ -n "$error" ] || return 0
    check=$(jq -c '.check // null' <<<"$report")
    preflight_refuse "$out" "$system_pods" "$check" "$error" || return 1
}

# Whether throttled time is root CPU stall on this kernel: a 2-thread busy loop held at
# 20% by CPUQuota on an idle node, root "some" stall share over 8 s, against 8 s without.
psi_probe() {
    local t0 t1 base load
    t0=$(psi_some_total); sleep 8; t1=$(psi_some_total)
    base=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", (b - a) / 8e6 }')
    systemd-run --unit=realset-psi-probe --collect --quiet -p CPUQuota=20% -p RuntimeMaxSec=30 \
        sh -c 'for i in 1 2; do timeout 9 sh -c "while :; do :; done" & done; wait'
    sleep 1; t0=$(psi_some_total); sleep 8; t1=$(psi_some_total)
    systemctl stop realset-psi-probe 2>/dev/null || true
    load=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", (b - a) / 8e6 }')
    jq -cn --argjson base "$base" --argjson load "$load" \
        '{baseline_some: $base, throttled_some: $load, psi_throttle_at_root: (($load - $base) >= 0.3)}'
}

# Which system.ram dimension carries page cache: write and reread a fresh file on the
# kubelet filesystem, dropping its cache with GNU dd (an NVMe node without it is an error).
# Returns dimensions, checks and status.
pagecache_probe() {
    local kind="$1" dir="$2" wait="$3" meminfo_path="${4:-/proc/meminfo}" dd_version
    if [ "$kind" != nvme ]; then
        printf '{"dims":[],"probe":"skipped (%s)"}\n' "$kind"
        return
    fi
    if ! dd_version=$(dd --version 2>/dev/null) || [[ "$dd_version" != *"GNU coreutils"* ]]; then
        printf '%s\n' '{"dims":[],"probe":"not run (no GNU dd)","check":null,"error":"page-cache probe needs GNU dd on an NVMe node"}'
        return
    fi
    (
        set -e
        tmp=$(mktemp "$dir/.realset-pagecache.XXXXXX")
        trap 'rm -f -- "$tmp"' EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        trap 'exit 129' HUP
        dd if=/dev/zero of="$tmp" bs=1M count=256 conv=fsync status=none
        dd if="$tmp" iflag=nocache count=0 status=none
        dd of="$tmp" oflag=nocache conv=notrunc,fdatasync count=0 status=none
        sleep "$wait"
        before=$(netdata_ram)
        mem_before=$(meminfo_cached_mib "$meminfo_path")
        cat "$tmp" >/dev/null
        sleep "$wait"
        after=$(netdata_ram)
        mem_after=$(meminfo_cached_mib "$meminfo_path")
        mem_rise=$(awk -v before="$mem_before" -v after="$mem_after" \
            'BEGIN { printf "%.3f", after - before }')
        dims=$(ram_dims_rising "$before" "$after")
        netdata_rises=$(ram_dims_delta_mib "$before" "$after")
        mem_rise_ok=$(awk -v r="$mem_rise" 'BEGIN { print (r >= 150) ? 1 : 0 }')
        error=""
        if [ "$mem_rise_ok" = 1 ]; then
            [ "$dims" != '[]' ] || error="Netdata did not see the page cache"
        elif [ "$dims" = '[]' ]; then
            error="cache drop failed"
        else
            error="/proc/meminfo Cached did not rise by 150 MiB"
        fi
        check=$(jq -cn --argjson meminfo "$mem_rise" --argjson netdata "$netdata_rises" \
            '{meminfo_cached_rise_mib: $meminfo, netdata_rises_mib: $netdata}')
        jq -cn --argjson dims "$dims" --argjson check "$check" --arg error "$error" \
            '{dims: $dims, probe: "file", check: $check,
              error: (if $error == "" then null else $error end)}'
    )
}

pagecache_storage_snapshot() {
    local kind="$1" dir="$2" wait="$3" probe storage
    probe=$(pagecache_probe "$kind" "$dir" "$wait") || return
    storage=$(storage_facts)
    jq -cn --argjson pagecache "$probe" --argjson storage "$storage" \
        '{pagecache: $pagecache, storage: $storage}'
}

remove_stale_pagecache_files() {
    local dir="$1" stale
    for stale in "$dir"/.realset-pagecache.*; do
        [ -f "$stale" ] || continue
        printf 'preflight: removing stale page-cache probe file %s\n' "$stale" >&2
        rm -f -- "$stale"
    done
}

device_kind() {
    case "$1" in
        mmcblk*) echo sd ;;
        nvme*) echo nvme ;;
        *) echo other ;;
    esac
}

k0s_storage_kind() {
    local src disk
    src=$(findmnt -no SOURCE -T /var/lib/k0s 2>/dev/null | head -1) || src=""
    disk=$(lsblk -no PKNAME "$src" 2>/dev/null | head -1) || disk=""
    [ -n "$disk" ] || disk=$(basename "${src:-unknown}")
    device_kind "$disk"
}

storage_facts() { # the devices under the kubelet's emptyDirs and the agent's state, and their writes
    local p src disk kind out='{}'
    for p in /var/lib/k0s /var/lib/di-agent /; do
        mkdir -p "$p" 2>/dev/null || true
        src=$(findmnt -no SOURCE -T "$p" 2>/dev/null | head -1)
        disk=$(lsblk -no PKNAME "$src" 2>/dev/null | head -1); [ -n "$disk" ] || disk=$(basename "$src")
        kind=$(device_kind "$disk")
        out=$(jq -c --arg p "$p" --arg src "$src" --arg disk "$disk" \
            --arg kind "$kind" \
            --arg model "$(lsblk -dno MODEL "/dev/$disk" 2>/dev/null | xargs)" \
            --arg tran "$(lsblk -dno TRAN "/dev/$disk" 2>/dev/null | xargs)" \
            --arg size "$(lsblk -dno SIZE "/dev/$disk" 2>/dev/null | xargs)" \
            --argjson sw "$(awk -v d="$disk" '$3 == d { print $10 }' /proc/diskstats | head -1 | grep . || echo null)" \
            '. + {($p): {source: $src, disk: $disk, kind: $kind,
                  model: $model, transport: $tran, size: $size, sectors_written: $sw}}' <<<"$out")
    done
    echo "$out"
}

jetson_facts() { # nvpmodel mode and jetson_clocks state, pinned by REALSET_NVPMODEL / REALSET_JETSON_CLOCKS
    if ! command -v nvpmodel >/dev/null; then echo null; return; fi
    local mode clocks
    mode=$(nvpmodel -q 2>/dev/null | awk '/NV Power Mode/ { print $NF }' | head -1)
    clocks=$(jetson_clocks --show 2>/dev/null | head -40 | tr '\n' ' ' | cut -c1-2000)
    jq -cn --arg mode "$mode" --arg clocks "$clocks" --arg want "${REALSET_NVPMODEL:-}" \
        --arg wantc "${REALSET_JETSON_CLOCKS:-}" '{nvpmodel: $mode, nvpmodel_pinned: $want,
          jetson_clocks_show: $clocks, jetson_clocks_pinned: $wantc}'
}

preflight() {
    local out="$1" fails=() before after dims model jet psi pc pc_report pc_probe pc_check \
        pagecache_storage sample_wait k0s_kind storage system_report \
        system_pods='[]' system_rc
    mkdir -p "$out"
    remove_stale_pagecache_files /var/lib/k0s
    [ "$(id -u)" -eq 0 ] || fails+=("not root")
    for c in k0s jq curl systemd-run findmnt lsblk; do command -v "$c" >/dev/null || fails+=("missing $c"); done
    [ "$(stat -fc %T /sys/fs/cgroup 2>/dev/null)" = cgroup2fs ] || fails+=("cgroup v2 not mounted at /sys/fs/cgroup")
    for r in cpu memory io; do
        # Raspberry Pi kernels build PSI disabled by default: add psi=1 to cmdline.txt
        cat "/proc/pressure/$r" >/dev/null 2>&1 || fails+=("/proc/pressure/$r unreadable (PSI off? boot with psi=1)")
    done
    "${KUBECTL[@]}" get nodes 2>/dev/null | grep -qw Ready || fails+=("k0s node not Ready")
    if system_report=$(system_pods_preflight); then system_rc=0; else system_rc=$?; fi
    case "$system_rc" in
        0|1)
            if system_pods=$(jq -ce '.pods | select(type == "array")' <<<"$system_report"); then
                if [ "$system_rc" = 1 ]; then
                    local system_error
                    if system_error=$(jq -er 'if (.reasons // []) | length > 0 then (.reasons | join("; ")) else empty end' \
                        <<<"$system_report"); then
                        fails+=("$system_error")
                    else
                        fails+=("jq failed to parse kube-system pod refusal reasons")
                    fi
                fi
            else
                system_pods='[]'
                fails+=("jq failed to parse kube-system pod check output")
            fi
            ;;
        2)
            local parse_error
            if parse_error=$(jq -r '.error // "invalid kube-system pod JSON"' <<<"$system_report"); then
                fails+=("kube-system pod JSON parse failed: $parse_error")
            else
                fails+=("kube-system pod JSON parse failed; jq could not read the error details")
            fi
            ;;
        20) fails+=("k0s kubectl failed to list kube-system pods") ;;
        *) fails+=("kube-system pod validator failed unexpectedly") ;;
    esac
    curl -sf "$NETDATA/api/v1/info" >/dev/null || fails+=("Netdata not answering at $NETDATA")
    [ -x "$AGENT" ] || fails+=("no agent binary at $AGENT")
    pgrep -x agent >/dev/null && fails+=("an agent is already running (stop di-agent.service first)")
    systemctl is-active --quiet ollama.service 2>/dev/null && fails+=("ollama.service active: no model runs during collection")
    "${KUBECTL[@]}" get pods -A -l check=realset --no-headers 2>/dev/null | grep -q . &&
        fails+=("planted pods from an earlier session still exist (label check=realset)")
    systemctl list-units --no-legend 'realset-host-*' 2>/dev/null | grep -q . &&
        fails+=("host-level units from an earlier session still exist (realset-host-*)")
    if jet=$(jetson_facts); then :; else
        jet=null
        fails+=("jq failed to collect Jetson preflight facts")
    fi
    if [ "$jet" != null ]; then
        [ -n "${REALSET_NVPMODEL:-}" ] || fails+=("Jetson: set REALSET_NVPMODEL to the pinned nvpmodel mode")
        [ -z "${REALSET_NVPMODEL:-}" ] || [ "$(jq -r .nvpmodel <<<"$jet")" = "$REALSET_NVPMODEL" ] ||
            fails+=("Jetson: nvpmodel mode $(jq -r .nvpmodel <<<"$jet") is not the pinned $REALSET_NVPMODEL")
        case "${REALSET_JETSON_CLOCKS:-}" in
            on|off) ;;
            *) fails+=("Jetson: set REALSET_JETSON_CLOCKS=on|off (pinned; run jetson_clocks / jetson_clocks --restore first)") ;;
        esac
    fi
    if [ "${#fails[@]}" -gt 0 ]; then
        preflight_refuse "$out" "$system_pods" null "${fails[@]}" || return 1
    fi

    if ! sample_wait=$(netdata_sample_wait); then
        preflight_refuse "$out" "$system_pods" null \
            "could not read a valid system.ram update interval from Netdata" || return 1
    fi
    # Which system.ram dimension carries tmpfs (mem-wave's memory-backed volume).
    before=$(netdata_ram)
    after=$(ram_shmem_after_write "$sample_wait")
    dims=$(ram_dims_rising "$before" "$after")
    k0s_kind=$(k0s_storage_kind)
    if ! pagecache_storage=$(pagecache_storage_snapshot "$k0s_kind" /var/lib/k0s "$sample_wait") ||
        ! jq -e '(.pagecache.dims | type == "array") and
                 (.pagecache.probe | type == "string") and
                 (.pagecache.check == null or (.pagecache.check | type == "object")) and
                 (.pagecache.error == null or (.pagecache.error | type == "string"))' \
            <<<"$pagecache_storage" >/dev/null 2>&1; then
        preflight_refuse "$out" "$system_pods" null \
            "page-cache probe failed (writing, dropping or rereading a 256 MiB file under /var/lib/k0s, or reading system.ram from Netdata)" || return 1
    fi
    pc_report=$(jq -c '.pagecache' <<<"$pagecache_storage")
    storage=$(jq -c '.storage' <<<"$pagecache_storage")
    pc=$(jq -c '.dims' <<<"$pc_report")
    pc_probe=$(jq -r '.probe' <<<"$pc_report")
    pc_check=$(jq -c '.check // null' <<<"$pc_report")
    pagecache_refuse_if_needed "$out" "$system_pods" "$pc_report" || return 1
    psi=$(psi_probe)
    model=$(tr -d '\0' </proc/device-tree/model 2>/dev/null || cat /sys/class/dmi/id/product_name 2>/dev/null || echo unknown)
    jq -n --arg host "$(hostname)" --arg model "$model" --arg kernel "$(uname -r)" \
        --arg cmdline "$(cat /proc/cmdline)" \
        --argjson nproc "$(nproc)" --arg mem "$(awk '/MemTotal/ {print $2*1024}' /proc/meminfo)" \
        --arg k0s "$(k0s version 2>/dev/null)" --arg netdata "$(curl -sf "$NETDATA/api/v1/info" | jq -r .version)" \
        --arg gov "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)" \
        --argjson dims "$dims" --argjson pc "$pc" --arg pc_probe "$pc_probe" \
        --argjson pc_check "$pc_check" \
        --argjson psi "$psi" --argjson storage "$storage" \
        --argjson jetson "$jet" --argjson before "$before" --argjson after "$after" \
        --argjson system_pods "$system_pods" \
        '{host: $host, model: $model, kernel: $kernel, cmdline: $cmdline, nproc: $nproc,
          memory_bytes: ($mem | tonumber), k0s: $k0s, netdata: $netdata, cpufreq_governor: $gov,
          ram_shmem_dims: $dims, ram_pagecache_dims: $pc, ram_pagecache_probe: $pc_probe,
          ram_pagecache_check: $pc_check,
          ram_probe: {before: $before, after: $after},
          psi_probe: $psi, psi_throttle_at_root: $psi.psi_throttle_at_root,
          storage: $storage, jetson: $jetson, system_pods: $system_pods}' >"$out/preflight.json"
    echo "preflight ok: $(jq -c '{model, nproc, ram_shmem_dims, ram_pagecache_dims, psi_throttle_at_root, disk: .storage["/var/lib/k0s"].kind}' "$out/preflight.json")"
}

# ── workloads ────────────────────────────────────────────────────────────────
# reads_param <yaml> <NAME>: the workload reads $NAME as ${NAME}, ${NAME:-...} or ${NAME:+...}
# outside comments. A parameter it does not read is refused: the pod would run its
# defaults under another name.
reads_param() {
    [[ "$2" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || return 1
    grep -v '^[[:space:]]*#' "$1" | grep -qE "\\\$\\{$2(\\}|:-|:\\+)"
}

render() { # render <pod-json> <config-id>: the workload as JSON with name, labels, env, requests, limits
    local pod="$1" cfg="$2" wl yaml
    wl=$(jq -r .workload <<<"$pod")
    yaml="$CASESTUDY/workloads/$wl.yaml"
    [ -f "$yaml" ] || die "no workload $yaml"
    for k in $(jq -r '.params // {} | keys[]' <<<"$pod"); do
        reads_param "$yaml" "$k" || die "$wl.yaml does not read \${$k} (schedule.md §4)"
    done
    "${KUBECTL[@]}" create --dry-run=client -o json -f "$yaml" | jq --argjson p "$pod" \
        --arg s "$SESSION" --arg c "$cfg" '
        .metadata.name = $p.name
        | .metadata.labels += {check: "realset", "realset/session": $s, "realset/config": $c, "realset/role": $p.role}
        | .spec.containers[0].env = (($p.params // {}) | to_entries | map({name: .key, value: (.value | tostring)}))
        | if $p.cpu_limit then .spec.containers[0].resources.limits.cpu = $p.cpu_limit else . end
        | if $p.cpu_request then .spec.containers[0].resources.requests.cpu = $p.cpu_request else . end
        | if ($p.params.MB // null) then
            .spec.containers[0].resources.limits.memory = "\(($p.params.MB | tonumber) + 200)Mi"
            | .spec.volumes[0].emptyDir.sizeLimit = "\(($p.params.MB | tonumber) + 50)Mi"
          else . end
        | if $p.mem_limit_mi then .spec.containers[0].resources.limits.memory = "\($p.mem_limit_mi)Mi" else . end'
}

pod_cpu_stat() { # pod_cpu_stat <name>: the container's cgroup cpu.stat as JSON, or null
    # cgroup v2 with a private cgroup namespace: the container sees its own cgroup at the root
    "${KUBECTL[@]}" exec "$1" -- cat /sys/fs/cgroup/cpu.stat 2>/dev/null |
        awk 'BEGIN { printf "{" } { printf "%s\"%s\": %s", (NR > 1 ? ", " : ""), $1, $2 } END { print "}" }' |
        jq -c 'if length == 0 then null else . end' 2>/dev/null || echo null
}

pod_status() { # pod_status <name>: phase, startedAt, restarts, node as JSON
    "${KUBECTL[@]}" get pod "$1" -o json 2>/dev/null | jq -c '{phase: .status.phase,
        started_at: (.status.containerStatuses[0].state.running.startedAt // null),
        restarts: (.status.containerStatuses[0].restartCount // null),
        ready: (.status.containerStatuses[0].ready // false), node: .spec.nodeName}' || echo '{"phase": null}'
}

apply_pod() { # apply_pod <pod-json> <config-id>
    local pod="$1" cfg="$2" name uid st i
    name=$(jq -r .name <<<"$pod")
    local rendered req
    rendered=$(render "$pod" "$cfg")
    "${KUBECTL[@]}" apply -f - >/dev/null <<<"$rendered"
    uid=$("${KUBECTL[@]}" get pod "$name" -o jsonpath='{.metadata.uid}')
    # the CPU request as applied (the plan's, or the workload's own): its CFS weight,
    # which labels.py reads for the contention condition
    req=$(jq -r '.spec.containers[0].resources.requests.cpu // empty' <<<"$rendered")
    jq -cn --argjson t "$(date +%s.%N)" --arg n "$name" --arg u "$uid" --arg c "$cfg" --argjson p "$pod" \
        --arg req "$req" \
        '{t: $t, event: "applied", name: $n, uid: $u, config: $c, role: $p.role, params: ($p.params // {}),
          cpu_limit: $p.cpu_limit, cpu_request: (if $req == "" then null else $req end)}' >>"$OUT/pods.jsonl"
    mark apply "$name" --arg uid "$uid" --arg config "$cfg"
    # Running within 60 s, recorded (the validity gate reads it); waits in the background
    ( for i in $(seq 60); do
          st=$(pod_status "$name"); [ "$(jq -r .phase <<<"$st")" = Running ] && break; sleep 1
      done
      jq -cn --argjson t "$(date +%s.%N)" --arg n "$name" --argjson s "$st" \
          '{t: $t, event: "status_after_apply", name: $n} + $s' >>"$OUT/pods.jsonl" ) &
}

host_start() { # host_start <host-unit-json> <config-id> <max-seconds>: a CPU load outside Kubernetes on a wall clock
    local h="$1" cfg="$2" max="$3" name t q p on
    name=$(jq -r .name <<<"$h"); t=$(jq -r .threads <<<"$h"); q=$(jq -r .quota_pct <<<"$h")
    p=$(jq -r .period <<<"$h"); on=$(jq -r .on <<<"$h")
    # RuntimeMaxSec: systemd stops the unit at the wave's end (plus a minute) even if this
    # script dies without its teardown
    systemd-run --unit="$name" --collect --quiet -p CPUQuota="${q}%" -p RuntimeMaxSec="$max" sh -c \
        "while true; do if [ \$(( \$(date +%s) % $p )) -lt $on ]; then for i in \$(seq $t); do timeout 1 sh -c 'while :; do :; done' & done; wait; else sleep 1; fi; done"
    jq -cn --argjson t "$(date +%s.%N)" --arg n "$name" --arg c "$cfg" --argjson h "$h" \
        --arg a "$(systemctl is-active "$name" 2>/dev/null)" \
        '{t: $t, event: "host_started", name: $n, config: $c, unit: $h, active: $a}' >>"$OUT/pods.jsonl"
    mark host "$name" --arg config "$cfg"
}

host_stop_all() {
    local u
    for u in $(systemctl list-units --no-legend --plain 'realset-host-*' 2>/dev/null | awk '{print $1}'); do
        jq -cn --argjson t "$(date +%s.%N)" --arg n "${u%.service}" --arg a "$(systemctl is-active "$u" 2>/dev/null)" \
            '{t: $t, event: "host_stopped", name: $n, active_before_stop: $a}' >>"$OUT/pods.jsonl"
        systemctl stop "$u" 2>/dev/null || true
    done
}

at_s() { # at_s <seconds>: sleep until that many (scaled) seconds after agent start
    local target now
    target=$(awk -v t0="$T0" -v s="$1" -v k="$SCALE" 'BEGIN { printf "%d", t0 + s * k }')
    now=$(date +%s)
    [ "$target" -gt "$now" ] && sleep $((target - now))
    return 0
}

# ── the agent ────────────────────────────────────────────────────────────────
# The build the binary carries: Go stamps -ldflags and the VCS state into the binary's
# build info, which survives -s -w. BuildCommit must be >= 7 hex characters, a prefix of
# the pinned commit, and the tree clean (no -dirty suffix, vcs.modified not true).
binary_commit() { grep -aoE 'agentmain\.BuildCommit=[0-9A-Za-z._-]*' "$AGENT" | head -1 | cut -d= -f2; }

check_binary() {
    local want have dirty=0
    [ -f "$LOCK" ] && [ -r "$LOCK" ] || die "study lock is missing or unreadable: $LOCK"
    want=$(awk '/^di_agent_commit[:=]/ {
        sub(/^di_agent_commit[:=][[:space:]]*/, "")
        gsub(/[" ]/, "")
        print
        exit
    }' "$LOCK") || die "could not read study lock: $LOCK"
    have=$(binary_commit || true)
    grep -aq 'vcs.modified=true' "$AGENT" && dirty=1
    jq -cn --arg want "$want" --arg have "$have" --argjson dirty "$dirty" \
        '{pinned: $want, binary_commit: $have, vcs_modified: ($dirty == 1)}' >"$OUT/version.json"
    local why=""
    if [ -z "$want" ]; then why="no di_agent_commit in $LOCK (Task 0.4)"
    elif ! [[ "$have" =~ ^[0-9a-f]{7,40}$ ]]; then why="binary has no BuildCommit of >= 7 hex characters ('$have'; build with -ldflags -X ...BuildCommit=)"
    elif [ "$dirty" = 1 ] || [[ "$have" == *dirty* ]]; then why="binary built from a modified tree"
    elif [ "${want#"$have"}" = "$want" ]; then why="binary commit $have is not a prefix of the pinned $want"
    fi
    if [ -n "$why" ]; then
        [ "${REALSET_ALLOW_UNPINNED:-0}" = 1 ] || die "$why; REALSET_ALLOW_UNPINNED=1 for a dry run only"
        jq '. + {dry_run: true, refused_because: $why}' --arg why "$why" "$OUT/version.json" >"$OUT/version.json.tmp" &&
            mv "$OUT/version.json.tmp" "$OUT/version.json"
        echo "collect: DRY RUN (not part of the real set): $why" >&2
    fi
}

check_running() { # the running agent answers with the binary's commit
    local have want
    want=$(jq -r .binary_commit "$OUT/version.json")
    have=$(curl -sf "$API/version" | jq -r '.build_commit // empty')
    jq --arg h "$have" '. + {running_commit: $h}' "$OUT/version.json" >"$OUT/version.json.tmp" &&
        mv "$OUT/version.json.tmp" "$OUT/version.json"
    [ "$have" = "$want" ] || [ "$(jq -r '.dry_run // false' "$OUT/version.json")" = true ] ||
        die "running agent reports $have, the binary $want"
}

agent_start() { # as schedule.sh: a transient unit, so the agent models itself as unit:di-agent
    systemctl reset-failed di-agent.service 2>/dev/null || true
    systemd-run --unit=di-agent --collect --quiet -p WorkingDirectory="$OUT" \
        -p StandardOutput="append:$OUT/agent.log" -p StandardError="append:$OUT/agent.log" \
        "$AGENT" -config "${RUN_CONFIG:-$CONFIG}"
    for _ in $(seq 60); do curl -sf "$API/healthz" >/dev/null && return 0; sleep 1; done
    die "agent did not come up"
}

agent_stop() {
    pgrep -x agent >/dev/null || return 0
    systemctl kill --signal=TERM di-agent.service 2>/dev/null || pkill -TERM -x agent
    for _ in $(seq 60); do pgrep -x agent >/dev/null || return 0; sleep 1; done
    pkill -KILL -x agent || true
    mark agent "did not stop within 60 s; killed"
}

liveness_loop() { # one line per poll: the agent's health and its main PID
    while true; do
        jq -cn --argjson t "$(date +%s.%N)" --argjson ok "$(curl -sf --max-time 5 "$API/healthz" >/dev/null && echo true || echo false)" \
            --arg pid "$(systemctl show -p MainPID --value di-agent.service 2>/dev/null)" \
            '{t: $t, ok: $ok, pid: $pid}' >>"$OUT/liveness.jsonl"
        sleep "$LIVENESS_EVERY"
    done
}

journal_loop() { # copy each rotated generation (journal.ndjson.1) as it appears: only one is kept
    local dir last="" ino k=0
    dir=$(dirname "$STATE"); mkdir -p "$OUT/journal"
    while true; do
        ino=$(stat -c %i "$dir/journal.ndjson.1" 2>/dev/null || true)
        if [ -n "$ino" ] && [ "$ino" != "$last" ]; then
            k=$((k + 1)); cp -a "$dir/journal.ndjson.1" "$OUT/journal/journal.ndjson.1.g$k" && last=$ino
            echo "$ino g$k" >>"$OUT/journal/rotations"
            jq -cn --argjson t "$(date +%s.%N)" --arg g "g$k" '{t: $t, phase: "journal", event: "rotated", generation: $g}' >>"$OUT/phases.jsonl"
        fi
        sleep "$JOURNAL_EVERY"
    done
}

record_system_pods_end() {
    local pod_json
    if pod_json=$("${KUBECTL[@]}" --request-timeout=30s get pods -n kube-system -o json 2>/dev/null); then
        if ! printf '%s\n' "$pod_json" | "$PY" "$HERE/validate.py" --system-pods-snapshot >"$OUT/system_pods_end.json"; then
            echo "collect: could not parse kube-system teardown pod snapshot" >&2
        fi
    else
        jq -cn '{error: "could not query kube-system pods at teardown", pods: []}' >"$OUT/system_pods_end.json"
        echo "collect: could not query kube-system pods at teardown" >&2
    fi
}

teardown() {
    set +e
    mark teardown start
    "${KUBECTL[@]}" get pods -l "realset/session=$SESSION" --no-headers -o name 2>/dev/null | while read -r p; do
        jq -cn --argjson t "$(date +%s.%N)" --arg n "${p#pod/}" --argjson s "$(pod_status "${p#pod/}")" \
            '{t: $t, event: "status_at_teardown", name: $n} + $s' >>"$OUT/pods.jsonl"
    done
    "${KUBECTL[@]}" delete pod -l "realset/session=$SESSION" --wait=false >/dev/null 2>&1
    host_stop_all
    agent_stop
    record_system_pods_end
    local f; for f in capture.pid liveness.pid journal.pid; do [ -f "$OUT/$f" ] && kill "$(cat "$OUT/$f")" 2>/dev/null; done
    local dir ino; dir=$(dirname "$STATE"); mkdir -p "$OUT/journal"
    ino=$(stat -c %i "$dir/journal.ndjson.1" 2>/dev/null)
    if [ -n "$ino" ] && ! grep -q "^$ino " "$OUT/journal/rotations" 2>/dev/null; then
        cp -a "$dir/journal.ndjson.1" "$OUT/journal/journal.ndjson.1.g$(( $(wc -l <"$OUT/journal/rotations" 2>/dev/null || echo 0) + 1 ))"
    fi
    cp -a "$dir/journal.ndjson" "$OUT/journal/journal.ndjson" 2>/dev/null
    cp -a "$STATE" "$OUT/" 2>/dev/null
    # the capture backend's directory (index.jsonl, snapshots/): what export-live reads.
    # Moved, not copied (the agent is stopped): a copy would double it on the device (an
    # SD card); mv copies and removes only when the session directory is on another
    # filesystem.
    if [ -n "$CAPTURE_DIR" ] && [ -d "$CAPTURE_DIR" ]; then
        mv "$CAPTURE_DIR" "$OUT/capture" 2>/dev/null || cp -a "$CAPTURE_DIR" "$OUT/capture" 2>/dev/null
    else
        mark teardown "no capture directory at '$CAPTURE_DIR'"
    fi
    jq -c --argjson s "$(storage_facts)" '{t: now, storage_end: $s}' -n >>"$OUT/storage_end.json"
    mark teardown end
    "$PY" "$HERE/validate.py" "$OUT" || true
}

move_aside() { # move_aside <state-dir> <path>...: move each to <path>.before-<session>.<t>, keep one
    local dir="$1" f base old; shift
    for f in "$@"; do
        case "$f" in *.before-*) continue ;; esac   # an earlier session's moved-aside copy
        [ -e "$f" ] || continue
        mv "$f" "$f.before-$SESSION.$(date +%s)"
    done
    for f in "$@"; do
        case "$f" in *.before-*) continue ;; esac
        base=$(basename "$f")
        # newest first (the suffix ends in the epoch second); drop all but the first
        { ls -1d "$dir/$base".before-* "$(dirname "$f")/$base".before-* 2>/dev/null || true; } | sort -u |
            awk -F. '{ print $NF "\t" $0 }' | sort -rn | cut -f2- | tail -n +2 |
            while read -r old; do rm -rf -- "$old"; done
    done
}

SD_CAPTURE_MAX_BYTES=268435456   # 256 MiB on an SD card (schedule.md §2.2)
RUN_CONFIG=""
sd_capture_cap() { # sd_capture_cap <preflight.json>: the spec the agent runs with, in $OUT
    local kind
    kind=$(jq -r '.storage["/var/lib/di-agent"].kind // empty' "$1")
    RUN_CONFIG="$OUT/agent.yaml"
    if [ "$kind" = sd ]; then
        sed "s/capture_max_bytes: *[0-9]*/capture_max_bytes: $SD_CAPTURE_MAX_BYTES/" "$CONFIG" >"$RUN_CONFIG"
        grep -q "capture_max_bytes: $SD_CAPTURE_MAX_BYTES" "$RUN_CONFIG" || die "could not cap the capture in $RUN_CONFIG"
        mark capture "SD card: capture capped at $SD_CAPTURE_MAX_BYTES bytes"
    else
        cp "$CONFIG" "$RUN_CONFIG"
    fi
}

run() {
    SESSION="$1"; OUT="$(realpath -m "$2")"; local plans="${3:-$HERE/sessions.json}" plan
    if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then die "$OUT is not empty: a session never reuses a directory"; fi
    mkdir -p "$OUT"
    plan=$(jq -c --arg s "$SESSION" '(.sessions + (.rehearsal // []))[] | select(.session == $s)' "$plans")
    [ -n "$plan" ] || die "no session $SESSION in $plans"
    [ -n "$CAPTURE_DIR" ] || die "$CONFIG names no loops.review.decision.capture_dir (backend capture)"
    # A plain call, never `if ! preflight` or `preflight || ...`: either form turns errexit off for
    # preflight's whole body, so a failing step would carry on and record wrong facts. A refusal
    # exits here with preflight_refuse's message and hint.
    preflight "$OUT"
    jq . <<<"$plan" >"$OUT/plan.json"
    check_binary
    local base hold tail waves gap
    base=$(jq -r '.baseline_min // 10' <<<"$plan"); hold=$(jq -r '.hold_min // 35' <<<"$plan")
    tail=$(jq -r '.tail_min // 15' <<<"$plan"); waves=$(jq -r '.waves // 1' <<<"$plan")
    gap=$(jq -r '.gap_min // 2' <<<"$plan")

    # A fresh map: an earlier snapshot, journal and capture directory are moved aside
    # (as schedule.sh), once: names already moved aside are not suffixed again, and of the
    # moved-aside copies only the latest per name is kept (a session's own are copied into
    # its directory at teardown; the capture directory is moved there).
    local dir; dir=$(dirname "$STATE"); mkdir -p "$dir"
    move_aside "$dir" "$STATE" "$STATE.prev" "$dir"/journal.ndjson* "$CAPTURE_DIR"
    # A per-session copy of the spec: on an SD card the capture is capped at 256 MiB
    sd_capture_cap "$OUT/preflight.json"
    # HUP too: a closed ssh session without tmux/nohup still tears down
    trap teardown EXIT; trap 'exit 130' INT TERM; trap 'exit 129' HUP
    agent_start
    T0=$(date +%s); mark session start --arg session "$SESSION" --argjson scale "$SCALE"
    check_running
    liveness_loop </dev/null >/dev/null 2>&1 & echo $! >"$OUT/liveness.pid"
    journal_loop </dev/null >/dev/null 2>&1 & echo $! >"$OUT/journal.pid"
    # capture.sh from poc/casestudy, also polling every property whatever its status and the
    # collectors, so a snapshot can be rebuilt near each review (README, export spec).
    JOURNAL='/state/journal?limit=50' EXTRA='/state?status=active,stale,unobservable,retired /collectors' \
        setsid nohup "$CASESTUDY/capture.sh" "$OUT" 30 </dev/null >"$OUT/capture.err" 2>&1 &
    echo $! >"$OUT/capture.pid"

    # Waves: wave w starts at base + (w-1)(hold+gap) minutes; each pod (and host unit) at
    # its offset_s from the wave start; all deleted hold minutes after the start.
    local w start end
    for w in $(seq 1 "$waves"); do
        start=$(awk -v a="$base" -v h="$hold" -v g="$gap" -v w="$w" 'BEGIN { print (a + (w - 1) * (h + g)) * 60 }')
        end=$(awk -v s="$start" -v h="$hold" 'BEGIN { print s + h * 60 }')
        at_s "$start"; mark planted "wave $w start" --argjson wave "$w"
        while read -r item; do
            at_s "$(awk -v s="$start" -v o="$(jq -r .offset_s <<<"$item")" 'BEGIN { print s + o }')"
            if [ "$(jq -r .kind <<<"$item")" = host ]; then
                host_start "$(jq -c .unit <<<"$item")" "$(jq -r .config <<<"$item")" \
                    "$(awk -v t0="$T0" -v e="$end" -v k="$SCALE" -v now="$(date +%s)" 'BEGIN { m = t0 + e * k - now + 60; printf "%d", (m < 60 ? 60 : m) }')"
            else
                apply_pod "$(jq -c .pod <<<"$item")" "$(jq -r .config <<<"$item")"
            fi
        done < <(jq -c --argjson w "$w" '[.configs[] | select((.wave // 1) == $w) | . as $c
                    | ($c.pods[] | {kind: "pod", offset_s: (.offset_s // 0), config: $c.config, pod: .}),
                      (if $c.host_unit then {kind: "host", offset_s: ($c.host_unit.offset_s // 0),
                         config: $c.config, unit: $c.host_unit} else empty end)]
                    | sort_by(.offset_s, .kind)[]' <<<"$plan")
        at_s "$end"; mark planted "wave $w delete" --argjson wave "$w"
        jq -r --argjson w "$w" '.configs[] | select((.wave // 1) == $w) | .pods[].name' <<<"$plan" |
            while read -r n; do
                # cpu.stat before the delete: validate.py reads the follower's throttled time
                jq -cn --argjson t "$(date +%s.%N)" --arg n "$n" --argjson s "$(pod_status "$n")" \
                    --argjson cs "$(pod_cpu_stat "$n")" \
                    '{t: $t, event: "deleted", name: $n, status_before_delete: $s, cpu_stat: $cs}' >>"$OUT/pods.jsonl"
            done
        "${KUBECTL[@]}" delete pod -l "realset/session=$SESSION" --wait=false >/dev/null
        host_stop_all
    done
    at_s "$(awk -v e="$end" -v c="$tail" 'BEGIN { print e + c * 60 }')"
    mark session end
}

# ── export ───────────────────────────────────────────────────────────────────
# labelgen export-live (cmd/labelgen/exportlive.go) turns a valid session's journal
# generations and capture directory into labelgen records with label "unassigned" and
# their h1_stratum; labels.py applies the table, checks h1_stratum, and drops every pair
# it does not label. Deterministic output:
#   <dataset>/sessions/<session>.jsonl, manifests/<session>.json, snapshots/<id>.json,
#   candidates.jsonl (every session, sorted by id: the frozen file)

# export_live_args <session-dir> <out>: export-live's arguments for one session, one per
# line. The journal generations are the ones validate.py checked (journal_files: every
# rotated generation the watcher copied, oldest first, then the current file); export-live
# orders lines by (incarnation, seq) itself and applies the same continuity rule.
export_live_args() {
    local sdir="$1" out="$2" journals rules
    journals=$("$PY" "$HERE/validate.py" --journal-files "$sdir") || die "$sdir: no journal generations"
    [ -f "$sdir/capture/index.jsonl" ] || die "$sdir: no capture directory (capture/index.jsonl)"
    rules=$(cfg_rules); [ -n "$rules" ] || die "$CONFIG names no loops.review.rules"
    printf '%s\n' export-live -session "$(jq -r .session "$sdir/plan.json")" -journal "$journals" \
        -capture "$sdir/capture" -phases "$sdir/phases.jsonl" -rules "$rules" -out "$out"
}

export_sessions() {
    local ds="$1"; shift
    "$LABELGEN" export-live -h >/dev/null 2>&1 ||
        die "this labelgen has no export-live subcommand"
    mkdir -p "$ds/sessions" "$ds/snapshots"
    for sdir in "$@"; do
        [ "$(jq -r .valid "$sdir/validity.json" 2>/dev/null)" = true ] ||
            die "$sdir: not a valid session (validity.json): discard it whole and rerun the same plan"
        local s tmp args=(); s=$(jq -r .session "$sdir/plan.json"); tmp=$(mktemp -d)
        while IFS= read -r a; do args+=("$a"); done < <(export_live_args "$sdir" "$tmp")
        [ "${#args[@]}" -gt 0 ] || die "$sdir: export-live arguments not built"
        "$LABELGEN" "${args[@]}"
        "$PY" "$HERE/labels.py" apply --session-dir "$sdir" --records "$tmp/records.jsonl" \
            --out "$ds/sessions/$s.jsonl"
        cp "$tmp"/snapshots/*.json "$ds/snapshots/" 2>/dev/null || true
        rm -rf "$tmp"
    done
    "$PY" "$HERE/labels.py" assemble --dataset "$ds"
    "$PY" "$HERE/labels.py" summary --dataset "$ds"
}

stage_list() (
    local root path
    root=$(cd "$HERE/../.." && pwd)
    cd "$root" || exit 1
    local files=(
        ladder-study/STUDY.lock
        ladder-study/realset/agent-realset.yaml
        ladder-study/realset/collect.sh
        ladder-study/realset/sessions.json
        ladder-study/realset/validate.py
        poc/casestudy/agent
        poc/casestudy/capture.sh
    )
    shopt -s nullglob
    local workloads=(poc/casestudy/workloads/*.yaml)
    [ "${#workloads[@]}" -gt 0 ] || die "stage-list: no casestudy workload YAML files"
    files+=("${workloads[@]}")
    for path in "${files[@]}"; do
        [ -f "$path" ] || die "stage-list: required file is missing: $path"
    done
    if command -v sha256sum >/dev/null 2>&1; then
        for path in "${files[@]}"; do
            sha256sum -- "$path"
        done
    elif command -v shasum >/dev/null 2>&1; then
        for path in "${files[@]}"; do
            shasum -a 256 "$path"
        done
    else
        die "stage-list: sha256sum or shasum is required"
    fi
)

cmd="${1:-}"; shift || true
case "$cmd" in
    preflight) OUT="$(realpath -m "${1:?out-dir}")"; preflight "$OUT" ;;
    run) run "${1:?session-id}" "${2:?out-dir}" "${3:-}" ;;
    validate) "$PY" "$HERE/validate.py" "${1:?session-dir}" ;;
    export) export_sessions "${1:?dataset-dir}" "${@:2}" ;;
    export-args) export_live_args "${1:?session-dir}" "${2:?out-dir}" ;;   # dry run: what export passes
    stage-list) stage_list ;;
    *) sed -n '2,9p' "$0"; exit 2 ;;
esac
