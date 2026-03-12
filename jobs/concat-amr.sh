#!/bin/bash

#SBATCH --job-name=concat-amr
#SBATCH --partition=gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output=%j.out
#SBATCH --error=%j.err

AMR_DIR="/home/common/ACNLP/gpt4amr/amr3.0/data/amrs/split/test"
OUTPUT_FILE="/home/common/ACNLP/gpt4amr/outputs/all_amr_3.0.txt"

# Clear output file if it exists
> "$OUTPUT_FILE"

first=1  # flag to track if we're on the first file

for file in "$AMR_DIR"/*.txt; do
    if [ -f "$file" ]; then
        if [ $first -eq 1 ]; then
            first=0
        else
            echo >> "$OUTPUT_FILE"  # append a single blank line before the next file
        fi
        cat "$file" >> "$OUTPUT_FILE"
    fi
done

echo "✅ Concatenation complete. Output written to $OUTPUT_FILE"
