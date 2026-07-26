#!/bin/bash
#SBATCH --job-name=naps_s9
#SBATCH --output=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/naps_s9_%j.out
#SBATCH --error=/scr/user/lyz9273/LAI-GAI-vlm/results/logs/naps_s9_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=00:55:00

# Re-run NAPS zero-shot on its native 1-9 SAM scale. The original run prompted
# on 1-7 while scoring against 1-9 ground truth, which inflated NAPS MAE.
export HF_HOME=/scr/user/lyz9273/.cache/huggingface
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "$(conda shell.bash hook)"
conda activate /home/user/lyz9273/miniforge3/envs/text-image-py310

cd /scr/user/lyz9273/LAI-GAI-vlm
python -u scripts/phase1/eval_save_predictions.py \
    --dataset naps \
    --output_dir /scr/user/lyz9273/LAI-GAI-vlm/results/phase1/naps_zs_scale9 \
    --model_id OpenGVLab/InternVL3_5-8B \
    --n_samples 5 \
    --temperature 0.5 \
    --gen_seed 42

echo "Done: $(date)"
