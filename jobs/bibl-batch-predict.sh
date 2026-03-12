#!/bin/bash
#SBATCH --job-name=bibl_amr2text
#SBATCH --partition gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output %j.out
#SBATCH --error %j.err

# Activate environment
source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate base
conda activate /home/common/ACNLP/conda_envs/conda-BIBL
pip install penman

# Paths
TEST_DIR="/home/common/ACNLP/gpt4amr/amr3.0/data/amrs/split/test"
OUTPUT_BASE="/home/common/ACNLP/gpt4amr/outputs/BiBL/amr3.0"
SCRIPT_PATH="/home/common/ACNLP/gpt4amr/BiBL/sh/predict_text.sh"
CHECKPOINT="/home/common/ACNLP/gpt4amr/BiBL/bibl_checkpoints/amr3_text.pt"

# Loop over test files
for test_file in "$TEST_DIR"/*.txt; do
    filename=$(basename "$test_file" .txt)
    output_dir="${OUTPUT_BASE}/${filename}"

    echo "Processing $test_file"
    bash "$SCRIPT_PATH" "$test_file" "$output_dir" "$CHECKPOINT"
done

