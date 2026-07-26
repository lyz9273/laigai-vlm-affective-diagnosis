#!/bin/bash
#SBATCH --job-name=naps_fix
#SBATCH --output=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/naps_fix_%j.out
#SBATCH --error=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/naps_fix_%j.err
#SBATCH --partition=cpu-epyc-genoa
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:55:00

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "$(conda shell.bash hook)"
conda activate /home/user/lyz9273/miniforge3/envs/text-image-py310

cd /scr/user/lyz9273/LAI-GAI-vlm
python -u scripts/phase2/naps_recompute_scale9.py
echo "Done: $(date)"
