#! /bin/sh

#SBATCH --job-name=spring-amr2text
#SBATCH --partition gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output %j.out
#SBATCH --error %j.err

source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate base
conda activate /home/common/ACNLP/conda_envs/conda-spring

python /home/common/ACNLP/gpt4amr/spring/bin/predict_sentences.py \
  --datasets /home/common/ACNLP/gpt4amr/amr2.0/data/amrs/split/test/amr-release-2.0-amrs-test-dfa.txt \
  --checkpoint /home/common/ACNLP/gpt4amr/spring/spring_checkpoints/AMR2.generation.pt \
  --model facebook/bart-large \
  --beam-size 5 \
  --batch-size 500 \
  --device cuda \
  --penman-linearization \
  --use-pointer-tokens \
  --collapse-name-ops \
  --use-reverse-decoder \
  --pred-path /home/common/ACNLP/gpt4amr/outputs/spring/amr2.0/amr-release-2.0-amrs-test-dfa/pred.txt \
  --gold-path /home/common/ACNLP/gpt4amr/outputs/spring/amr2.0/amr-release-2.0-amrs-test-dfa/gold.txt
