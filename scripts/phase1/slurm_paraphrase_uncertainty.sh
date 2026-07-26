#!/bin/bash
# Phase 1.3 v2: Prompt paraphrase uncertainty (200 img × 6 dim × 5 paraphrases × 1)
set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
LOGS="$PROJECT_DIR/results/logs"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS"

JOB=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p1_paraph
#SBATCH --output=$LOGS/p1_paraph_%j.out
#SBATCH --error=$LOGS/p1_paraph_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=06:00:00

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "\$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

python -u scripts/phase1/paraphrase_uncertainty.py \
    --output_dir results/phase1/paraphrase_uncertainty \
    --subsample 200

echo "Done: \$(date)"
EOF
)
echo "Submitted paraphrase uncertainty: job $JOB"
