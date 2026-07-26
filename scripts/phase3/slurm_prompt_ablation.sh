#!/bin/bash
# Phase 3.1: Prompt ablation — run key conditions (not full factorial)
# Strategy: vary one factor at a time, keep others at Nowicki baseline

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
LOGS="$PROJECT_DIR/results/logs"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS"

# Run with max_conditions=16 (4 system roles × 2 definition × 2 output formats)
# Skip scale_anchor variations for now — smallest effect expected
JOB=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p3_ablation
#SBATCH --output=$LOGS/p3_ablation_%j.out
#SBATCH --error=$LOGS/p3_ablation_%j.err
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

echo "=== Phase 3.1: Prompt Ablation (16 conditions, 200 imgs, n=3) ==="
python -u scripts/phase3/prompt_ablation.py \
    --output_dir results/phase3/prompt_ablation \
    --subsample 200 \
    --n_samples 3 \
    --max_conditions 16

echo "Done: \$(date)"
EOF
)
echo "Submitted prompt ablation: job $JOB"
