#!/bin/bash
# C5 sanity: InternVL-3.5-8B on LAI-GAI arousal ONLY, n=50 @ T=0.5.
# Matches Nowicki [8] sampling protocol to test whether their r=.56 vs our r=.463
# reflects sampling variance (n=5 → n=50) or pipeline choices.
# ~85 min expected (10× n=5 single-dim wall-clock ≈ 8.5 min). Use qos=normal.

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
RESULTS="$PROJECT_DIR/results/phase1/laigai_zs_aroused_n50"
LOGS="$PROJECT_DIR/results/logs"
MODEL="OpenGVLab/InternVL3_5-8B"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS" "$RESULTS"

J=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p1_lai_ar_n50
#SBATCH --output=$LOGS/p1_lai_ar_n50_%j.out
#SBATCH --error=$LOGS/p1_lai_ar_n50_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=02:00:00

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
    --output_dir $RESULTS \
    --model_id $MODEL \
    --n_samples 50 \
    --temperature 0.5 \
    --subsample 480 \
    --subsample_seed 42 \
    --dims aroused \
    --gen_seed 42

echo "Done: \$(date)"
EOF
)
echo "Submitted C5 n=50 replication: job $J"
echo "  Output → $RESULTS/predictions.csv"
echo "  Log    → $LOGS/p1_lai_ar_n50_${J}.out"
