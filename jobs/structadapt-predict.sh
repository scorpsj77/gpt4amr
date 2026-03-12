#! /bin/sh

#SBATCH --job-name=stramr2t
#SBATCH --partition gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output %j.out
#SBATCH --error %j.err

source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate base
conda activate /home/common/ACNLP/conda_envs/conda-structadapt

/home/common/ACNLP/gpt4amr/structadapt/test.sh t5-large /home/common/ACNLP/gpt4amr/structadapt/checkpoints /home/common/ACNLP/gpt4amr/structadapt/data/amr3.0/processed_amr 0
