# Shared by the Bash training launchers. Pass $! immediately after each launch.
batch_pids=()
batch_logs=()
batch_labels=()
completed_jobs=0

record_training_job() {
    batch_pids+=("$1")
    batch_logs+=("$2")
    batch_labels+=("$3")
}

draw_progress_bar() {
    local done_count=$1 total=$2 bar
    local filled=$((40 * done_count / total))
    printf -v bar '%*s' "$filled" ''
    printf '\r[%s%*s] %d%% (%d/%d) 正在运行中...' \
        "${bar// /█}" "$((40 - filled))" '' "$((100 * done_count / total))" "$done_count" "$total"
}

wait_for_training_batch() {
    local total=$1 i status first_failure=0
    local count=${#batch_pids[@]}
    if (( count == 0 )); then
        return 0
    fi

    # Drain every sibling and report every failure, even if a later job succeeds.
    for i in "${!batch_pids[@]}"; do
        if wait "${batch_pids[i]}"; then
            continue
        else
            status=$?
        fi
        printf '\n训练任务失败 %s exit=%d log=%s\n' \
            "${batch_labels[i]}" "$status" "${batch_logs[i]}" >&2
        if (( first_failure == 0 )); then
            first_failure=$status
        fi
    done
    batch_pids=()
    batch_logs=()
    batch_labels=()
    if (( first_failure != 0 )); then
        return "$first_failure"
    fi
    completed_jobs=$((completed_jobs + count))
    draw_progress_bar "$completed_jobs" "$total"
}
