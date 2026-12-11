#!/bin/bash
#SBATCH --job-name=lc_features_100ep
#SBATCH --output=/scratch/lcanto/scDINO/lc_features_100ep_%j.out
#SBATCH --error=/scratch/lcanto/scDINO/lc_features_100ep_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G

set -euo pipefail

PROJECT_DIR="/scratch/lcanto/scDINO"
DATA_DIR="/shares/prbour.biovision.uzh/2_research/out/lcanto/scDINO_data/LC_testdata"
CKPT="$PROJECT_DIR/lc_testdata_100ep_output/recent_run/scDINO_ViTs/lc_vit_tiny_2ch/checkpoint.pth"
NORM_FILE="$PROJECT_DIR/configs/norm_lc_testdata.json"
OUT_DIR="/shares/prbour.biovision.uzh/2_research/out/lcanto/scDINO_data/lc_testdata_100ep_features"
PYTHON="/home/lcanto/.venvs/scdino_venv/bin/python"

cd "$PROJECT_DIR"
module load miniforge3
export CATALYST_CV_REQUIRED=0
export WORLD_SIZE=1
export RANK=0
export LOCAL_RANK=0
export MASTER_ADDR=localhost
export MASTER_PORT=29500

if [[ ! -s "$CKPT" ]]; then
    echo "Missing checkpoint: $CKPT" >&2
    echo "Submit submit_scdino_lc_testdata_100ep.sh and wait for it to finish." >&2
    exit 1
fi
if [[ ! -s "$NORM_FILE" ]]; then
    echo "Missing channel normalization file: $NORM_FILE" >&2
    exit 1
fi
if [[ ! -d "$DATA_DIR" ]]; then
    echo "Missing dataset directory: $DATA_DIR" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
echo "Extracting features from $DATA_DIR"
echo "Using checkpoint: $CKPT"
echo "Output directory: $OUT_DIR"

"$PYTHON" pyscripts/compute_CLS_features.py \
    --pretrained_weights "$CKPT" \
    --dataset_dir "$DATA_DIR" \
    --output_dir "$OUT_DIR" \
    --name_of_run "lc_testdata_100ep" \
    --arch vit_tiny \
    --batch_size_per_gpu 64 \
    --num_workers 4 \
    --use_cuda True \
    --images_are_RGB False \
    --selected_channels 01 \
    --channel_dict "{0: 'Hoechst', 1: 'NucFix'}" \
    --norm_per_channel_file "$NORM_FILE" \
    --normalize True \
    --test_datasetsplit_fraction 1