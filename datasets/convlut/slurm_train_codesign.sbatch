#!/bin/bash
#SBATCH --job-name=convlut-fold
#SBATCH --partition=GPUQ
#SBATCH --account=share-ie-idi
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100|a100|v100"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00-18:00:00
#SBATCH --output=/cluster/work/%u/project-odin-sparse/convlut-results/slurm-%x-%j.out
#SBATCH --error=/cluster/work/%u/project-odin-sparse/convlut-results/slurm-%x-%j.err

set -eo pipefail

ARCH="${1:-CNN-Fold}"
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
echo "Starting M2.4 Co-Designed ConvLUT Training on IDUN"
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline
export WANDB_DIR="/cluster/work/$USER/wandb"

REPO_ROOT="/cluster/work/$USER/project-odin-sparse"
export PYTHONPATH="${REPO_ROOT}/NeuraLUT/src:${PYTHONPATH:-}"

if [ -d "/cluster/work/$USER/project-odin/data-cifar/cifar-10-batches-py" ] && [ ! -e "$DATA_DIR/cifar-10-batches-py" ]; then
    ln -sfn "/cluster/work/$USER/project-odin/data-cifar/cifar-10-batches-py" "$DATA_DIR/cifar-10-batches-py"
fi

BATCH_SIZE=128
WARMUP=15
NUM_STAGES=12
EARLY_EP=25
MID_EP=10
LATE_EP=15
FT_EP=120

if [ "$ARCH" = "DS-CNN-Fold-VWW" ]; then
    BATCH_SIZE=128
    WARMUP=10
    NUM_STAGES=10
    EARLY_EP=15
    MID_EP=10
    LATE_EP=12
    FT_EP=80
elif [ "$ARCH" = "CNN-Iso" ]; then
    BATCH_SIZE=32
    WARMUP=5
    NUM_STAGES=8
    EARLY_EP=8
    MID_EP=6
    LATE_EP=8
    FT_EP=45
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
    --warmup-epochs "$WARMUP" \
    --num-stages "$NUM_STAGES" \
    --early-epochs "$EARLY_EP" \
    --mid-epochs "$MID_EP" \
    --late-epochs "$LATE_EP" \
    --finetune-epochs "$FT_EP" \
    --num-workers 4 \
    --seed 42 \
    --resume

echo "=========================================================="
echo "Co-Designed ConvLUT $ARCH training completed at $(date -Iseconds)"
echo "Results saved to: $OUT_DIR"
echo "=========================================================="
