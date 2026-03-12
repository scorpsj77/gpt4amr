#! /bin/sh

#SBATCH --job-name=smatch-eval
#SBATCH --partition gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output %j.out
#SBATCH --error %j.err

source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate base
conda activate /home/common/ACNLP/conda_envs/conda-smatch

python /home/common/ACNLP/gpt4amr/smatch/smatch.py -f /home/common/ACNLP/gpt4amr/outputs/structadapt/parsing/amr_2.0.amr /home/common/ACNLP/gpt4amr/outputs/structadapt/structadapt_gold_amr_2.0.txt --ms --pr --significant 5 >> /home/common/ACNLP/gpt4amr/eval_logs/structadapt/parsing/smatch_amr_2.0.txt

python /home/common/ACNLP/gpt4amr/smatch/smatch.py -f /home/common/ACNLP/gpt4amr/outputs/structadapt/parsing/amr_3.0.amr /home/common/ACNLP/gpt4amr/outputs/structadapt/structadapt_gold_amr_3.0.txt --ms --pr --significant 5 >> /home/common/ACNLP/gpt4amr/eval_logs/structadapt/parsing/smatch_amr_3.0.txt
