#!/bin/bash

#SBATCH --job-name=concat-text
#SBATCH --partition=gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output=%j.out
#SBATCH --error=%j.err

TEXT_DIR="/home/common/ACNLP/gpt4amr/outputs/spring/amr3.0"
OUTPUT_FILE="/home/common/ACNLP/gpt4amr/outputs/spring/all_pred_text_3.0.txt"

# Clear output file if it exists
> "$OUTPUT_FILE"

# Loop through files and add newline between each
for file in "$TEXT_DIR"/*/pred.txt; do
    if [ -f "$file" ]; then
        cat "$file" >> "$OUTPUT_FILE"
        echo "" >> "$OUTPUT_FILE"  # Append a newline
    fi
done

echo "✅ Concatenation complete. Output written to $OUTPUT_FILE"

