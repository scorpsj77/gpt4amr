#! /bin/sh

#SBATCH --job-name=qwen3-structadapt-3.0
#SBATCH --partition gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output %j.out
#SBATCH --error %j.err

source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate base
#conda activate /home/common/ACNLP/conda_envs/conda-openai
conda activate /home/common/ACNLP/conda_envs/conda-deepseek

python /home/common/ACNLP/gpt4amr/prompting.py
