#!/bin/bash

usage() {
    echo "Usage: bash train_UDT.sh [--variant full|wo_gating|wo_weighting|wo_both] [--dry-run]"
    echo "Default: full. Dry runs only print commands and preview paths."
}

VARIANT=full
DRY_RUN=0
while (( $# )); do
    case "$1" in
        --variant)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            VARIANT=$2
            shift 2
            ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

# All four variants retain the UDT architecture.
case "$VARIANT" in
    full)         GATING=True;  WEIGHTING=True ;;
    wo_gating)    GATING=False; WEIGHTING=True ;;
    wo_weighting) GATING=True;  WEIGHTING=False ;;
    wo_both)      GATING=False; WEIGHTING=False ;;
    *) usage >&2; exit 2 ;;
esac

ENVS=(
"door-expert-v0"
"halfcheetah-medium-replay-v2"
"hammer-expert-v0"
"hopper-medium-replay-v2"
"kitchen-complete-v0"
"kitchen-mixed-v0"
"kitchen-partial-v0"
"relocate-expert-v0"
"walker2d-medium-replay-v2"
)
MODES=(
"random"
"adversarial"
)

TAGS=(
"obs"
"act"
"rew"
)

SEEDS=(
#0
#1
2026
)

# The Python logger puts params and checkpoints under <logdir>/UDT/<env>/...
VARIANT_DIR="results/udt_runs/$VARIANT"
if (( DRY_RUN )); then
    BATCH_DIR="$VARIANT_DIR/preview"
else
    mkdir -p "$VARIANT_DIR" || exit 1
    BATCH_DIR=$(mktemp -d "$VARIANT_DIR/batch.XXXXXXXX") || exit 1
    mkdir "$BATCH_DIR/logs" || exit 1
fi
LOG_DIR="$BATCH_DIR/logs"
SUMMARY_FILE="$BATCH_DIR/UDT_Summary_Scores.csv"

MAX_PARALLEL=6
current_batch=0
completed_jobs=0

total_jobs=$(( ${#ENVS[@]} * ${#MODES[@]} * ${#TAGS[@]} * ${#SEEDS[@]} ))

echo "UDT $VARIANT (gating=$GATING, uncertainty_weighting=$WEIGHTING)"
echo "日志目录: $LOG_DIR"
echo "汇总文件: $SUMMARY_FILE"
echo "计划运行总任务数: $total_jobs"
echo ""

if [ "$total_jobs" -eq 0 ]; then
    echo "没有需要运行的任务，请检查数组配置。"
    exit 0
fi

draw_progress_bar() {
    local _progress=$1
    local _total=$2
    local _percent=$(( ${_progress} * 100 / ${_total} ))
    local _filled=$(( ${_progress} * 40 / ${_total} ))
    local _empty=$(( 40 - ${_filled} ))
    local _bar=$(printf "%${_filled}s" | tr ' ' '█')
    local _space=$(printf "%${_empty}s" | tr ' ' ' ')
    printf "\r[${_bar}${_space}] ${_percent}%% (${_progress}/${_total}) 正在运行中..."
}

if (( ! DRY_RUN )); then
    draw_progress_bar $completed_jobs $total_jobs
fi

for ENV in "${ENVS[@]}"; do
    for MODE in "${MODES[@]}"; do
        for TAG in "${TAGS[@]}"; do
            for SEED in "${SEEDS[@]}"; do

                LOG_FILE="${LOG_DIR}/${ENV}_${MODE}_${TAG}_${SEED}.txt"

                cmd=(
                    python -B algos/UDT.py
                    --env "$ENV" --seed "$SEED"
                    --corruption_mode "$MODE" --corruption_tag "$TAG"
                    --corruption_rate 0.3
                    --eval_attack True --test_attack_mode nsaop
                    --use_wandb 0 --save_model True
                    --use_udt True
                    --use_gating "$GATING"
                    --use_uncertainty_weighting "$WEIGHTING"
                    --logdir "$BATCH_DIR"
                )
                if (( DRY_RUN )); then
                    printf '%q ' "${cmd[@]}"
                    printf '> %q 2>&1\n' "$LOG_FILE"
                    continue
                fi
                "${cmd[@]}" > "$LOG_FILE" 2>&1 &

                let current_batch++

                if [ "$current_batch" -ge "$MAX_PARALLEL" ]; then
                    wait
                    completed_jobs=$((completed_jobs + current_batch))
                    current_batch=0
                    draw_progress_bar $completed_jobs $total_jobs
                    sleep 2
                fi

            done
        done
    done
done
if (( DRY_RUN )); then
    exit 0
fi
if [ "$current_batch" -gt 0 ]; then
    wait
    completed_jobs=$((completed_jobs + current_batch))
    draw_progress_bar $completed_jobs $total_jobs
fi

echo -e "\n\n$total_jobs 项训练任务已全部执行完毕！"

echo "正在自动提取各 Case 的最高分..."
echo "Environment,Seed,Noise_Type,Attack_Type,UDT_Att,UDT_Raw" > "$SUMMARY_FILE"

for ENV in "${ENVS[@]}"; do
    for MODE in "${MODES[@]}"; do
        for TAG in "${TAGS[@]}"; do
            for SEED in "${SEEDS[@]}"; do
                LOG_FILE="${LOG_DIR}/${ENV}_${MODE}_${TAG}_${SEED}.txt"

                if [ -f "$LOG_FILE" ]; then
                    RUN_DIR=$(grep "Logging to" "$LOG_FILE" | awk '{print $NF}')
                    BEST_ATT="NaN"
                    BEST_RAW="NaN"
                    if [ -n "$RUN_DIR" ] && [ -f "${RUN_DIR}/best_score.txt" ]; then
                        BEST_LINE=$(cat "${RUN_DIR}/best_score.txt")
                        BEST_ATT=$(echo "$BEST_LINE" | cut -d'_' -f1)
                        BEST_RAW=$(echo "$BEST_LINE" | cut -d'_' -f2)
                    fi
                    CAP_MODE="$(tr '[:lower:]' '[:upper:]' <<< ${MODE:0:1})${MODE:1}"
                    echo "$ENV,$SEED,$CAP_MODE,$TAG,$BEST_ATT,$BEST_RAW" >> "$SUMMARY_FILE"
                fi
            done
        done
    done
done

echo "✅ 收集完成！成绩汇总已保存至: $SUMMARY_FILE"
