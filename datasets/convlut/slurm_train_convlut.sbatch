#!/bin/bash
#SBATCH --job-name=convlut
#SBATCH --partition=GPUQ
#SBATCH --account=share-ie-idi
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-12:00:00
#SBATCH --output=/cluster/work/%u/project-odin-sparse/convlut-results/slurm-%x-%j.out
#SBATCH --error=/cluster/work/%u/project-odin-sparse/convlut-results/slurm-%x-%j.err

set -eo pipefail

ARCH="${1:-CNN-S}"
DATA_DIR="${2:-/cluster/work/$USER/project-odin-sparse/convlut-data}"
OUT_DIR="/cluster/work/$USER/project-odin-sparse/convlut-results/${ARCH}-${SLURM_JOB_ID}"

STATUS_DIR="/cluster/work/$USER/job_status"
mkdir -p "$STATUS_DIR" "$OUT_DIR" "$DATA_DIR"

cleanup() {
    EXIT_CODE=$?
    echo "{\"job_id\": $SLURM_JOB_ID, \"arch\": \"$ARCH\", \"exit_code\": $EXIT_CODE, \"finished_at\": \"$(date -Iseconds)\"}" \
        > "$STATUS_DIR/${SLURM_JOB_ID}.status"
}
trap cleanup EXIT

echo "=========================================================="
echo "Starting ConvLUT (arXiv:2611.11507) Reproduction on IDUN"
echo "Architecture: $ARCH"
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Date: $(date -Iseconds)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "=========================================================="

module purge
module load Anaconda3/2025.06-1
source activate lonnx

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export WANDB_DIR="/cluster/work/$USER/wandb"

REPO_ROOT="/cluster/work/$USER/project-odin-sparse"
export PYTHONPATH="${REPO_ROOT}/NeuraLUT/src:${PYTHONPATH:-}"

# Reuse existing CIFAR-10 data if present
if [ -d "/cluster/work/$USER/project-odin/data-cifar/cifar-10-batches-py" ] && [ ! -e "$DATA_DIR/cifar-10-batches-py" ]; then
    ln -sfn "/cluster/work/$USER/project-odin/data-cifar/cifar-10-batches-py" "$DATA_DIR/cifar-10-batches-py"
fi

# Select batch size to keep GPU memory and speed optimal per model size
BATCH_SIZE=128
if [ "$ARCH" = "CNN-L" ] || [ "$ARCH" = "DS-CNN-D" ]; then
    BATCH_SIZE=64
fi

python -u "${REPO_ROOT}/NeuraLUT/datasets/convlut/train_convlut.py" \
    --arch "$ARCH" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUT_DIR" \
    --batch-size "$BATCH_SIZE" \
    --lr 0.002 \
    --finetune-lr 0.001 \
    --weight-decay 0.0001 \
    --wd 0.00001 \
    --wd1 0.03 \
    --width-n 16 \
    --tau 10.0 \
    --warmup-epochs 20 \
    --num-stages 15 \
    --early-epochs 40 \
    --mid-epochs 10 \
    --late-epochs 20 \
    --finetune-epochs 150 \
    --num-workers 4 \
    --seed 42 \
    --resume

echo "=========================================================="
echo "ConvLUT $ARCH training completed at $(date -Iseconds)"
echo "Results saved to: $OUT_DIR"
echo "=========================================================="
