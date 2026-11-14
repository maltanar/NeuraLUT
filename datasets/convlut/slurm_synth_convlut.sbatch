#!/bin/bash
#SBATCH --job-name=convlut-vivado
#SBATCH --partition=CPUQ,GPUQ
#SBATCH --account=share-ie-idi
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --output=/cluster/work/%u/project-odin-sparse/convlut-results/slurm-%x-%j.out
#SBATCH --error=/cluster/work/%u/project-odin-sparse/convlut-results/slurm-%x-%j.err

set -eo pipefail

ARCH="${1:-CNN-S}"
CKPT_PATH="${2:?Checkpoint path required}"
TARGET_MODE="${3:-both}"
RUN_DIR="$(dirname "$CKPT_PATH")"

STATUS_DIR="/cluster/work/$USER/job_status"
mkdir -p "$STATUS_DIR"

cleanup() {
    EXIT_CODE=$?
    echo "{\"job_id\": $SLURM_JOB_ID, \"arch\": \"$ARCH\", \"stage\": \"vivado_ooc\", \"exit_code\": $EXIT_CODE, \"finished_at\": \"$(date -Iseconds)\"}" \
        > "$STATUS_DIR/vivado_${SLURM_JOB_ID}.status"
}
trap cleanup EXIT

module purge
module load Anaconda3/2025.06-1
source activate lonnx

REPO_ROOT="/cluster/work/$USER/project-odin-sparse"
export PYTHONPATH="${REPO_ROOT}/NeuraLUT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

if [ ! -f "${RUN_DIR}/verilog_minimal/run_vivado_ooc.tcl" ] || [ ! -f "${RUN_DIR}/verilog_full/run_vivado_ooc.tcl" ]; then
    echo "=== Exporting Verilog for $ARCH from $CKPT_PATH ==="
    python -u "${REPO_ROOT}/NeuraLUT/datasets/convlut/export_and_synth_convlut.py" \
        --arch "$ARCH" \
        --checkpoint "$CKPT_PATH" \
        --output-dir "$RUN_DIR" \
        --pipeline-mode both
else
    echo "=== Verilog already exported for $ARCH in $RUN_DIR ==="
fi

export XILINXD_LICENSE_FILE="27000@xilinx.lisens.ntnu.no"
VIVADO_SETTINGS="/cluster/projects/itea_lille-ie-idi/opt/Xilinx-2024/Vivado/2024.2/settings64.sh"
if [ -f "$VIVADO_SETTINGS" ]; then
    set +u
    source "$VIVADO_SETTINGS"
fi

if [ "$TARGET_MODE" = "both" ]; then
    MODES="minimal full"
else
    MODES="$TARGET_MODE"
fi

for MODE in $MODES; do
    V_DIR="${RUN_DIR}/verilog_${MODE}"
    if [ -d "$V_DIR" ] && [ ! -f "$V_DIR/vivado_${MODE}.log" ]; then
        echo "=== Running Vivado OOC Synthesis & Place-and-Route for $ARCH ($MODE) ==="
        cd "$V_DIR"
        vivado -mode batch -source run_vivado_ooc.tcl -nojournal -log "vivado_${MODE}.log"
    fi
done

echo "=== Vivado OOC Synthesis Completed for $ARCH ==="
