#!/bin/bash
# Qwen2-VL-7B zero-shot on the LAI-GAI 367-image held-out set.
# Cross-VLM replication of the held-out experiment.
# Match paper's phase4 protocol: n_samples=5, T=0.5. Explicit gen_seed=42.
#
# Wall clock estimate: ~5-6h on A100 80GB.
#
# Usage: sbatch scripts/phase4b_heldout/slurm_qwen2vl_heldout367.sh

#SBATCH --job-name=hg_qwen367
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=08:00:00
#SBATCH --output=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/hg_qwen367_%j.out
#SBATCH --error=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/hg_qwen367_%j.err

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
RESULTS="$PROJECT_DIR/results/heldout/qwen2vl_heldout367"
MANIFEST="$PROJECT_DIR/results/heldout/manifests/heldout_367.csv"
MODEL="Qwen/Qwen2-VL-7B-Instruct"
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

echo "=== Qwen2-VL-7B on 367-image held-out ==="
echo "  manifest: $MANIFEST"
echo "  n_samples=5, T=0.5, gen_seed=42"
python -u scripts/phase4/qwen2vl_diagnosis.py \
    --model "$MODEL" \
    --dataset laigai \
    --out "$RESULTS" \
    --n_samples 5 \
    --temperature 0.5 \
    --manifest "$MANIFEST" \
    --gen_seed 42

echo ""
echo "=== Done. Expected: predictions.csv with 367×6 = 2202 rows ==="
wc -l "$RESULTS/predictions.csv" 2>/dev/null || echo "(predictions.csv not written)"
