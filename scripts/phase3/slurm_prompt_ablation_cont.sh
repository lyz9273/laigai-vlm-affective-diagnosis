#!/bin/bash
# Phase 3.1 续跑:补齐 index 10–47(38 conditions)到新目录 prompt_ablation_cont
# 之前 job 343450 跑完 index 0–9(affective_scientist 的 10 个),第 11 被 8h 超时杀

set -euo pipefail

PROJECT_DIR="/scr/user/lyz9273/LAI-GAI-vlm"
LOGS="$PROJECT_DIR/results/logs"
CONDA_ENV="/home/user/lyz9273/miniforge3/envs/text-image-py310"
HF_CACHE="/scr/user/lyz9273/.cache/huggingface"

mkdir -p "$LOGS"

JOB=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH --job-name=p3_abl_cont
#SBATCH --output=$LOGS/p3_abl_cont_%j.out
#SBATCH --error=$LOGS/p3_abl_cont_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --qos=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100:1
#SBATCH --time=60:00:00

export HF_HOME=$HF_CACHE
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
source /etc/profile.d/z00_lmod.sh
module load miniconda
eval "\$(conda shell.bash hook)"
conda activate $CONDA_ENV
cd $PROJECT_DIR

echo "=== Phase 3.1 cont: conditions 10-47 (38 conds, 200 imgs, n=3) ==="
python -u scripts/phase3/prompt_ablation.py \
    --output_dir results/phase3/prompt_ablation_cont \
    --subsample 200 \
    --n_samples 3 \
    --start_condition 10

echo "Done: \$(date)"
EOF
)
echo "Submitted prompt ablation cont: job $JOB"
