#!/bin/bash
ENVS=(
#"door-expert-v0"
#"halfcheetah-medium-replay-v2"
"hammer-expert-v0"
#"hopper-medium-replay-v2"
#"kitchen-complete-v0"
#"kitchen-mixed-v0"
#"kitchen-partial-v0"
#"relocate-expert-v0"
#"walker2d-medium-replay-v2"
)
MODES=(
#"random"
"adversarial"
)

TAGS=(
#"obs"
"act"
#"rew"
)

SEEDS=(
0
#1
)

LOG_DIR="full_logs_rdt"          # 1. 改为 RDT 日志目录
mkdir -p "$LOG_DIR" || exit 1

MAX_PARALLEL=3
source "$(dirname -- "${BASH_SOURCE[0]}")/utils/training_batch.sh" || exit 1

total_jobs=$(( ${#ENVS[@]} * ${#MODES[@]} * ${#TAGS[@]} * ${#SEEDS[@]} ))

echo "日志目录: $LOG_DIR"
echo "计划运行总任务数: $total_jobs"
echo ""

if [ "$total_jobs" -eq 0 ]; then
    echo "没有需要运行的任务，请检查数组配置。"
    exit 0
fi

draw_progress_bar $completed_jobs $total_jobs

for ENV in "${ENVS[@]}"; do
    for MODE in "${MODES[@]}"; do
        for TAG in "${TAGS[@]}"; do
            for SEED in "${SEEDS[@]}"; do

                LOG_FILE="${LOG_DIR}/${ENV}_${MODE}_${TAG}_${SEED}.txt"

                # 2. 调用 RDT.py，并保留 NSAOP 评估模式
                python algos/RDT.py \
                    --env "$ENV" \
                    --seed "$SEED" \
                    --corruption_mode "$MODE" \
                    --corruption_tag "$TAG" \
                    --corruption_rate 0.3 \
                    --eval_attack True \
                    --test_attack_mode "nsaop" \
                    --use_wandb 0 \
                    --save_model True \
                    > "$LOG_FILE" 2>&1 &

                record_training_job "$!" "$LOG_FILE" \
                    "algo=RDT env=$ENV mode=$MODE tag=$TAG seed=$SEED"
                if (( ${#batch_pids[@]} >= MAX_PARALLEL )); then
                    wait_for_training_batch "$total_jobs" || exit $?
                    sleep 2
                fi

            done
        done
    done
done

wait_for_training_batch "$total_jobs" || exit $?

echo -e "\n\n$total_jobs 项训练任务已全部执行完毕！"

echo "正在自动提取各 Case 的最高分..."
SUMMARY_FILE="RDT_Summary_Scores.csv"   # 4. 改为 RDT 汇总文件

# 5. 表头列名改为 RDT
echo "正在自动提取各 Case 的最高分..."
SUMMARY_FILE="RDT_Summary_Scores.csv"

# 表头改为双分数列
echo "Environment,Seed,Noise_Type,Attack_Type,RDT_Att,RDT_Raw" > $SUMMARY_FILE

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
                    echo "$ENV,$SEED,$CAP_MODE,$TAG,$BEST_ATT,$BEST_RAW" >> $SUMMARY_FILE
                fi
            done
        done
    done
done

echo "✅ 收集完成！成绩汇总已保存至: $SUMMARY_FILE"