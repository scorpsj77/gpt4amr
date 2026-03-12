#! /bin/sh

#SBATCH --job-name=smatch
#SBATCH --partition gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output %j.out
#SBATCH --error %j.err

source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate base
conda activate /home/common/ACNLP/conda_envs/conda-smatch

python /home/common/ACNLP/gpt4amr/smatch/smatch.py -f /home/common/ACNLP/gpt4amr/outputs/BiBL/parsing/zero_shot_amr_2.0.amr /home/common/ACNLP/gpt4amr/outputs/gold_amr_2.0.txt --pr --significant 5
