#!/bin/bash
# Phase 1.1: Single 8h job that runs all 3 datasets sequentially.
# More reliable than 3 parallel short jobs.

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
RESULTS="$PROJECT_DIR/results/phase1"
LOGS="$PROJECT_DIR/results/logs"
MODEL="OpenGVLab/InternVL3_5-8B"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS" "$RESULTS"

JOB=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p1_all
#SBATCH --output=$LOGS/p1_all_%j.out
#SBATCH --error=$LOGS/p1_all_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=08:00:00

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "\$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

echo "=== Phase 1.1: LAI-GAI (480 imgs, 6 dims, n=5) ==="
python -u scripts/phase1/eval_save_predictions.py \
    --dataset laigai \
    --output_dir $RESULTS/laigai_zs \
    --model_id $MODEL \
    --n_samples 5 \
    --temperature 0.5 \
    --subsample 480 \
    --subsample_seed 42

echo "=== Phase 1.1: IAPS (692 imgs, 2 dims, n=5) ==="
python -u scripts/phase1/eval_save_predictions.py \
    --dataset iaps \
    --output_dir $RESULTS/iaps_zs \
    --model_id $MODEL \
    --n_samples 5 \
    --temperature 0.5

echo "=== Phase 1.1: NAPS (504 imgs, 2 dims, n=5) ==="
python -u scripts/phase1/eval_save_predictions.py \
    --dataset naps \
    --output_dir $RESULTS/naps_zs \
    --model_id $MODEL \
    --n_samples 5 \
    --temperature 0.5

echo "=== Phase 1.1+1.2: Bias Analysis + Calibration ==="
python -u scripts/phase1/analyze_bias.py \
    --pred_dirs $RESULTS/laigai_zs $RESULTS/iaps_zs $RESULTS/naps_zs \
    --output_dir $RESULTS/bias_analysis

python -u scripts/phase1/calibrate.py \
    --pred_dirs $RESULTS/laigai_zs $RESULTS/iaps_zs $RESULTS/naps_zs \
    --output_dir $RESULTS/calibration

echo "Done: \$(date)"
EOF
)
echo "Submitted Phase 1 combined job: $JOB"
