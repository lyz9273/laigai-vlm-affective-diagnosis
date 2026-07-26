#!/bin/bash
# InternVL3.5-8B zero-shot on the LAI-GAI 367-image held-out set.
# Match paper's phase1 protocol: n_samples=5, T=0.5. Explicit gen_seed=42.
#
# Wall clock estimate: ~6-7h on A100 80GB (scales linearly from 480→367 phase1 job).
#
# Usage: sbatch scripts/phase4b_heldout/slurm_internvl_heldout367.sh

#SBATCH --job-name=hg_internvl367
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=08:00:00
#SBATCH --output=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/hg_internvl367_%j.out
#SBATCH --error=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/hg_internvl367_%j.err

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
RESULTS="$PROJECT_DIR/results/heldout/internvl35_heldout367"
MANIFEST="$PROJECT_DIR/results/heldout/manifests/heldout_367.csv"
MODEL="OpenGVLab/InternVL3_5-8B"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$RESULTS" "$PROJECT_DIR/results/logs"

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_XET=1

source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

echo "=== InternVL3.5-8B on 367-image held-out ==="
echo "  manifest: $MANIFEST"
echo "  n_samples=5, T=0.5, gen_seed=42"
python -u scripts/phase1/eval_save_predictions.py \
    --dataset laigai \
    --output_dir "$RESULTS" \
    --model_id "$MODEL" \
    --n_samples 5 \
    --temperature 0.5 \
    --manifest "$MANIFEST" \
    --gen_seed 42

echo ""
echo "=== Done. Expected: predictions.csv with 367×6 = 2202 rows ==="
wc -l "$RESULTS/predictions.csv" 2>/dev/null || echo "(predictions.csv not written)"
