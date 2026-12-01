#!/bin/bash
#SBATCH --job-name=lc_norm_stats
#SBATCH --output=/scratch/lcanto/scDINO/lc_norm_%j.out
#SBATCH --error=/scratch/lcanto/scDINO/lc_norm_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

PROJECT_DIR="/scratch/lcanto/scDINO"
DATA_DIR="/shares/prbour.biovision.uzh/2_research/out/lcanto/scDINO_data/LC_testdata"
PYTHON="/home/lcanto/.venvs/scdino_venv/bin/python"
NORM_FILE="$PROJECT_DIR/configs/norm_lc_testdata.json"

cd "$PROJECT_DIR"
module load miniforge3

for class_name in MSC live_leukemia dead; do
    if [[ ! -d "$DATA_DIR/$class_name" ]]; then
        echo "Missing class folder: $DATA_DIR/$class_name" >&2
        exit 1
    fi
done

"$PYTHON" pyscripts/compute_tiff_norm_stats.py \
    --dataset_dir "$DATA_DIR" \
    --output_json "$NORM_FILE" \
    --channels 0 1
