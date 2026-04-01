#!/bin/bash
# Runs all three translation jobs sequentially in the background.
# Each job waits for the previous to finish before starting.
# All logs saved separately so you can tail any of them.
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh
#
# Monitor:
#   tail -f logs/sharegpt4v_mix.log
#   tail -f logs/sharegpt4v_instruct.log
#   tail -f logs/llava_instruct.log

set -e

PYTHON=~/venv/bin/python3
SCRIPT=~/NeeThodu/translation_pipeline/translate.py
LOG_DIR=~/NeeThodu/translation_pipeline/logs

mkdir -p $LOG_DIR

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Starting Telugu Translation Pipeline ==="
echo "Logs are in: $LOG_DIR"
echo ""

run_dataset() {
    local dataset=$1
    local logfile="$LOG_DIR/${dataset}.log"

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting: $dataset"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Log: $logfile"

    $PYTHON $SCRIPT --dataset $dataset --batch_size 32 >> $logfile 2>&1

    if [ $? -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE: $dataset"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED: $dataset — check $logfile"
        exit 1
    fi
}

{
    run_dataset sharegpt4v_mix
    run_dataset sharegpt4v_instruct
    run_dataset llava_instruct
    echo ""
    echo "=== All translations complete ==="
} >> $LOG_DIR/pipeline.log 2>&1 &

PIPELINE_PID=$!
echo "Pipeline running in background. PID: $PIPELINE_PID"
echo ""
echo "Monitor overall progress:"
echo "  tail -f $LOG_DIR/pipeline.log"
echo ""
echo "Monitor individual datasets:"
echo "  tail -f $LOG_DIR/sharegpt4v_mix.log"
echo "  tail -f $LOG_DIR/sharegpt4v_instruct.log"
echo "  tail -f $LOG_DIR/llava_instruct.log"
echo ""
echo "Check S3 checkpoints:"
echo "  aws s3 ls s3://neethodu-telugu-llm/checkpoints/translation/"
echo "  aws s3 ls s3://neethodu-telugu-llm/translated/"
