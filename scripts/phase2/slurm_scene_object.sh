#!/bin/bash
# Phase 2.2: Scene-Object reasoning — direct vs CoT JSON on 200 LAI-GAI imgs.
# Est: 2 conditions × 200 img × 6 dim × n=3 ≈ 7200 queries, cot ~2x slower
# → ~10-12h total; submit 16h for safety.

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
LOGS="$PROJECT_DIR/results/logs"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS"

JOB=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p2_scene
#SBATCH --output=$LOGS/p2_scene_%j.out
#SBATCH --error=$LOGS/p2_scene_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=16:00:00

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "\$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

echo "=== Phase 2.2: direct vs cot_json (200 imgs, 6 dims, n=3) ==="
python -u scripts/phase2/scene_object_reasoning.py \
    --output_dir results/phase2/scene_object \
    --subsample 200 \
    --n_samples 3 \
    --conditions direct cot_json

echo "Done: \$(date)"
EOF
)
echo "Submitted Phase 2.2 scene-object: job $JOB"
