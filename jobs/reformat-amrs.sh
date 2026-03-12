#! /bin/sh

#SBATCH --job-name=reformat-amrs
#SBATCH --partition gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output %j.out
#SBATCH --error %j.err

source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate base
conda activate /home/common/ACNLP/conda_envs/conda-amrbart

# Path to reformat script
REFORMAT_SCRIPT=/home/common/ACNLP/gpt4amr/AMRBART/fine-tune/amrbart-reformat-new.py

# Directories
AMR20_INPUT=/home/common/ACNLP/gpt4amr/amr2.0/data/amrs/split/test
AMR20_OUTPUT=/home/common/ACNLP/gpt4amr/amr2.0/data/reformat

AMR30_INPUT=/home/common/ACNLP/gpt4amr/amr3.0/data/amrs/split/test
AMR30_OUTPUT=/home/common/ACNLP/gpt4amr/amr3.0/data/reformat

# Create output directories if they don't exist
mkdir -p $AMR20_OUTPUT
mkdir -p $AMR30_OUTPUT

# Loop over files in AMR 2.0
for filepath in "$AMR20_INPUT"/*.txt; do
    filename=$(basename "$filepath")
    python $REFORMAT_SCRIPT "$filepath" "$AMR20_OUTPUT/${filename%.txt}.jsonl"
done

# Loop over files in AMR 3.0
for filepath in "$AMR30_INPUT"/*.txt; do
    filename=$(basename "$filepath")
    python $REFORMAT_SCRIPT "$filepath" "$AMR30_OUTPUT/${filename%.txt}.jsonl"
done
