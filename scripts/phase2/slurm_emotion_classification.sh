#!/bin/bash
# Phase 2.3 prep: VLM zero-shot emotion classification for closed-loop context calibration
set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
LOGS="$PROJECT_DIR/results/logs"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS"

JOB=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p2_eclass
#SBATCH --output=$LOGS/p2_eclass_%j.out
#SBATCH --error=$LOGS/p2_eclass_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=04:00:00

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "\$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

python -u scripts/phase2/emotion_classification.py \
    --output_dir results/phase2/emotion_classification \
    --subsample 480 \
    --n_samples 3

echo "Done: \$(date)"
EOF
)
echo "Submitted emotion classification: job $JOB"
