#!/bin/bash
# Phase 1.1: Run zero-shot eval saving per-image predictions on all 3 datasets.
# After all 3 complete, run analyze_bias.py locally (no GPU needed).

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
RESULTS="$PROJECT_DIR/results/phase1"
LOGS="$PROJECT_DIR/results/logs"
MODEL="OpenGVLab/InternVL3_5-8B"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS" "$RESULTS"

# LAI-GAI: 480 imgs, 6 dims, n=5 → ~50 min
J1=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p1_laigai
#SBATCH --output=$LOGS/p1_laigai_%j.out
#SBATCH --error=$LOGS/p1_laigai_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=00:55:00

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "\$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

python -u scripts/phase1/eval_save_predictions.py \
    --dataset laigai \
    --output_dir $RESULTS/laigai_zs \
    --model_id $MODEL \
    --n_samples 5 \
    --temperature 0.5 \
    --subsample 480 \
    --subsample_seed 42

echo "Done LAI-GAI: \$(date)"
EOF
)
echo "Submitted LAI-GAI: job $J1"

# IAPS: 692 imgs, 2 dims, n=5 → ~25 min
J2=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p1_iaps
#SBATCH --output=$LOGS/p1_iaps_%j.out
#SBATCH --error=$LOGS/p1_iaps_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=00:55:00

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "\$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

python -u scripts/phase1/eval_save_predictions.py \
    --dataset iaps \
    --output_dir $RESULTS/iaps_zs \
    --model_id $MODEL \
    --n_samples 5 \
    --temperature 0.5

echo "Done IAPS: \$(date)"
EOF
)
echo "Submitted IAPS: job $J2"

# NAPS: 504 imgs, 2 dims, n=5 → ~18 min
J3=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p1_naps
#SBATCH --output=$LOGS/p1_naps_%j.out
#SBATCH --error=$LOGS/p1_naps_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=00:55:00

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "\$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

python -u scripts/phase1/eval_save_predictions.py \
    --dataset naps \
    --output_dir $RESULTS/naps_zs \
    --model_id $MODEL \
    --n_samples 5 \
    --temperature 0.5

echo "Done NAPS: \$(date)"
EOF
)
echo "Submitted NAPS: job $J3"

echo ""
echo "Submitted 3 Phase 1.1 jobs: LAI-GAI=$J1, IAPS=$J2, NAPS=$J3"
echo "After all complete, run:"
echo "  python scripts/phase1/analyze_bias.py --pred_dirs results/phase1/laigai_zs results/phase1/iaps_zs results/phase1/naps_zs --output_dir results/phase1/bias_analysis"
