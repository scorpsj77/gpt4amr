#!/bin/bash
#SBATCH --job-name=batch-inference-text
#SBATCH --partition=gpu-a100-q
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output=%j.out
#SBATCH --error=%j.err

# Load conda environment
source /cm/shared/apps/amh-conda/etc/profile.d/conda.sh
conda activate /home/common/ACNLP/conda_envs/conda-amrbart

# Base directories
AMR2_BASE="/home/common/ACNLP/gpt4amr/amr2.0/data/reformat"
AMR3_BASE="/home/common/ACNLP/gpt4amr/amr3.0/data/reformat"
OUTPUT_ROOT="/home/common/ACNLP/gpt4amr/outputs/AMRBART"

process_files() {
    local input_dir="$1"
    local dataset_name="$2"
    
    # Create dataset output directory
    DATASET_OUTPUT="$OUTPUT_ROOT/$dataset_name"
    mkdir -p "$DATASET_OUTPUT"
    
    echo "Processing files from: $input_dir"
    echo "Saving outputs to: $DATASET_OUTPUT"
    
    find "$input_dir" -name "*.jsonl" | while read -r input_file; do
        # Create subdirectory using input filename
        FILE_NAME=$(basename "$input_file" .jsonl)
        FILE_OUTPUT_DIR="$DATASET_OUTPUT/$FILE_NAME"
        mkdir -p "$FILE_OUTPUT_DIR"
        
        echo "Processing: $input_file"
        echo "Output directory: $FILE_OUTPUT_DIR"
        
        # Run inference
        /home/common/ACNLP/gpt4amr/AMRBART/fine-tune/inference-text.sh "$input_file" "$FILE_OUTPUT_DIR"
        
        echo "----------------------------------------"
    done
}

# Process AMR 2.0 files
[ -d "$AMR2_BASE" ] && process_files "$AMR2_BASE" "amr2.0"

# Process AMR 3.0 files
[ -d "$AMR3_BASE" ] && process_files "$AMR3_BASE" "amr3.0"

echo "Batch inference completed!"
echo "Output locations:"
echo "- AMR 2.0: $OUTPUT_ROOT/amr2.0/"
echo "- AMR 3.0: $OUTPUT_ROOT/amr3.0/"
