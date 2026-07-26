#!/bin/bash
# Phase 2.2 v2: Multi-turn CoT (200 img × 6 dim × n=3 + turn1 description)
set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
LOGS="$PROJECT_DIR/results/logs"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS"

JOB=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p2_mturn
#SBATCH --output=$LOGS/p2_mturn_%j.out
#SBATCH --error=$LOGS/p2_mturn_%j.err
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

python -u scripts/phase2/multiturn_cot.py \
    --output_dir results/phase2/multiturn_cot \
    --subsample 200 \
    --n_samples 3

echo "Done: \$(date)"
EOF
)
echo "Submitted multi-turn CoT: job $JOB"
