#!/bin/bash
# Qwen bootstrap on CPU partition (10k stratified draws + margin sensitivity).
# Uses cpu-epyc — per user policy, do NOT run CPU-intensive jobs on login node.

#SBATCH --job-name=hg_boot_qwen
#SBATCH --partition=cpu-epyc-genoa
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/hg_boot_qwen_%j.out
#SBATCH --error=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/hg_boot_qwen_%j.err

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"

source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR
export PYTHONUNBUFFERED=1

python -u scripts/phase4b_heldout/bootstrap_heldout.py \
    --pred480 results/phase4/qwen2vl_laigai/predictions.csv \
    --pred367 results/heldout/qwen2vl_heldout367/predictions.csv \
    --output_dir results/heldout/qwen2vl_statistics \
    --n_boot 10000 --seed 42 --eq_margin 0.10
