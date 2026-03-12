#!/bin/bash

#SBATCH --job-name=eval
#SBATCH --partition gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output %j.out
#SBATCH --error %j.err

# ---- Validate model argument ----
MODEL=$1
if [[ -z "$MODEL" ]]; then
  echo "❌ Error: No model name provided. Usage: sbatch batch-eval.sh <ModelName>"
  exit 1
fi

# ---- Environment ----
source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate base
conda activate /home/cji28/.conda/envs/new-env

# ---- Paths ----
BASE_OUTPUT_DIR="/home/common/ACNLP/gpt4amr/outputs"
DATA_ROOT="/home/common/ACNLP/gpt4amr"
EVAL_SCRIPT="/home/common/ACNLP/gpt4amr/text-evaluate.py"
LOG_FILE="/home/common/ACNLP/gpt4amr/eval_logs/${MODEL}/zero_shot_2.0_eval.txt"

# Create output directory if needed
mkdir -p "$(dirname "$LOG_FILE")"
echo -n "" > "$LOG_FILE"  # Clear file

#VERSIONS=("2.0" "3.0")
METRICS=("bleu" "bertscore" "meteor" "chrf++")

#for version in "${VERSIONS[@]}"; do

pred_file="${BASE_OUTPUT_DIR}/${MODEL}/zero_shot_2.0.txt"
ref_file="${BASE_OUTPUT_DIR}/gold_2.0.txt"

if [[ ! -f "$pred_file" ]]; then
  # Skip silently or optionally uncomment below line
  # echo "Skipping ${MODEL} amr${version}/${file_name}: prediction not found." >> "$LOG_FILE"
  continue
fi

for metric in "${METRICS[@]}"; do
  # Run evaluation, suppress all stdout/stderr except the score itself
  score=$(python "$EVAL_SCRIPT" "$metric" "$pred_file" "$ref_file" 2>/dev/null)

  if [[ $? -eq 0 ]]; then
    # Write: file_name metric score
    echo "$metric $score" >> "$LOG_FILE"
  else
    echo "$metric ERROR" >> "$LOG_FILE"
  fi
done
#done
