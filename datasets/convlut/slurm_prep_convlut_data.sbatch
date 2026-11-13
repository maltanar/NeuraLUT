#!/bin/bash
#SBATCH --job-name=convlut-prep-data
#SBATCH --partition=CPUQ
#SBATCH --account=share-ie-idi
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --output=/cluster/work/%u/project-odin-sparse/convlut-results/slurm-%x-%j.out
#SBATCH --error=/cluster/work/%u/project-odin-sparse/convlut-results/slurm-%x-%j.err

set -eo pipefail

DATASET="${1:-all}"
DATA_DIR="${2:-/cluster/work/$USER/project-odin-sparse/convlut-data}"
mkdir -p "$DATA_DIR" "/cluster/work/$USER/project-odin-sparse/convlut-results"

module purge
module load Anaconda3/2025.06-1
source activate lonnx

export PYTHONUNBUFFERED=1
REPO_ROOT="/cluster/work/$USER/project-odin-sparse"
export PYTHONPATH="${REPO_ROOT}/NeuraLUT/src:${PYTHONPATH:-}"

if [ -d "/cluster/work/$USER/project-odin/data-cifar/cifar-10-batches-py" ] && [ ! -e "$DATA_DIR/cifar-10-batches-py" ]; then
    ln -sfn "/cluster/work/$USER/project-odin/data-cifar/cifar-10-batches-py" "$DATA_DIR/cifar-10-batches-py"
fi

python -u -c "
import sys
from neuralut.convlut_datasets import get_cifar10_datasets, get_kws_datasets, get_vww_datasets

ds_type = '$DATASET'
data_dir = '$DATA_DIR'
if ds_type in ('cifar10', 'all'):
    print('=== Preparing CIFAR-10 ===')
    d = get_cifar10_datasets(data_dir)
    print('CIFAR-10 ready:', len(d['train']), len(d['valid']), len(d['test']))
if ds_type in ('kws', 'all'):
    print('=== Preparing KWS (Speech Commands v2) ===')
    d = get_kws_datasets(data_dir)
    print('KWS ready:', len(d['train']), len(d['valid']), len(d['test']))
if ds_type in ('vww', 'all'):
    print('=== Preparing VWW (COCO 2014 96x96) ===')
    d = get_vww_datasets(data_dir)
    print('VWW ready:', len(d['train']), len(d['valid']), len(d['test']))
"
