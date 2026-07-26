#!/bin/bash
#SBATCH --job-name=qwen2vl_diag
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=60G
#SBATCH --output=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/qwen2vl_diag_%j.out
#SBATCH --error=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/qwen2vl_diag_%j.err

# Phase 4: Second-VLM diagnosis — Qwen2-VL-7B
# Reviewers R3/R5: "the one thing to move from Weak Accept to clean Accept"
# Expected wall clock: ~3-5 hours per dataset
#
# Usage: sbatch scripts/phase4/slurm_qwen2vl_diagnosis.sh <dataset>
#   where <dataset> in {laigai, iaps, naps}. Defaults to laigai.

set -e

DATASET="${1:-laigai}"

source ~/.bashrc
conda activate text-image-py310 2>/dev/null || source /home/user/lyz9273/miniforge3/bin/activate text-image-py310

# Model is pre-cached on login node; disable xet backend (which crashes on GPU nodes)
# and force offline-first loading.
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0

cd /scr/user/lyz9273/LAI-GAI-vlm
mkdir -p results/phase4 results/logs

python -u scripts/phase4/qwen2vl_diagnosis.py \
    --model Qwen/Qwen2-VL-7B-Instruct \
    --dataset "${DATASET}" \
    --n_samples 5 \
    --temperature 0.5

echo ""
echo "=== Done (${DATASET}). Next: run decompose_second_vlm.py to compare to InternVL3.5 ==="
