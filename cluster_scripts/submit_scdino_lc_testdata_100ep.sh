#!/bin/bash
#SBATCH --job-name=scdino_lc_100ep
#SBATCH --output=/scratch/lcanto/scDINO/lc_train_100ep_%j.out
#SBATCH --error=/scratch/lcanto/scDINO/lc_train_100ep_%j.err
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G

set -euo pipefail

PROJECT_DIR="/scratch/lcanto/scDINO"
DATA_DIR="/shares/prbour.biovision.uzh/2_research/out/lcanto/scDINO_data/LC_testdata"
OUTPUT_DIR="/scratch/lcanto/scDINO/lc_testdata_100ep_output"
NORM_FILE="$PROJECT_DIR/configs/norm_lc_testdata.json"
PYTHON="/home/lcanto/.venvs/scdino_venv/bin/python"

cd "$PROJECT_DIR"
module load miniforge3
export CATALYST_CV_REQUIRED=0
export WORLD_SIZE=1
export RANK=0
export LOCAL_RANK=0
export MASTER_ADDR=localhost
export MASTER_PORT=29500

for class_name in MSC live_leukemia dead; do
    if [[ ! -d "$DATA_DIR/$class_name" ]]; then
        echo "Missing class folder: $DATA_DIR/$class_name" >&2
        exit 1
    fi
done

if [[ ! -s "$NORM_FILE" ]]; then
    echo "Missing channel normalization file: $NORM_FILE" >&2
    echo "Submit submit_lc_testdata_norm.sh first and wait for it to finish." >&2
    exit 1
fi

IMAGE_COUNT=$(find "$DATA_DIR" -type f \( -iname '*.tif' -o -iname '*.tiff' \) | wc -l)
if [[ "$IMAGE_COUNT" -eq 0 ]]; then
    echo "No TIFF files found under $DATA_DIR" >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
echo "Training on $IMAGE_COUNT images from $DATA_DIR"
echo "Normalization: $NORM_FILE"
echo "Checkpoint output: $OUTPUT_DIR/recent_run/scDINO_ViTs/lc_vit_tiny_2ch/checkpoint.pth"

"$PYTHON" pyscripts/main_dino.py \
    --parse_params "{'dataset_dir': '$DATA_DIR', 'output_dir': '$OUTPUT_DIR', 'name_of_run': 'recent_run', 'full_ViT_name': 'lc_vit_tiny_2ch', 'norm_per_channel_file': '$NORM_FILE', 'images_are_RGB': False, 'selected_channels': [0, 1], 'channel_dict': {0: 'Hoechst', 1: 'NucFix'}, 'epochs': 100, 'warmup_epochs': 0, 'batch_size_per_gpu': 16, 'num_workers': 4, 'arch': 'vit_tiny', 'train_datasetsplit_fraction': 0.8, 'seed': 42}"