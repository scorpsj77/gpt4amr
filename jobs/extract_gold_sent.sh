#!/bin/bash
# Usage: bash extract_all_gold_sentences.sh /path/to/amr/files output.txt

input_dir="$1"
output_file="$2"

# Process each .txt file in the directory
for file in "$input_dir"/*.txt; do
    echo "Processing $file..."

    # Extract sentences and count
    count=$(grep '^# ::snt' "$file" | sed 's/^# ::snt //' | tee -a "$output_file" | wc -l)

    echo "Extracted $count sentences from $(basename "$file")"
done

echo "✅ All sentences saved to: $output_file"

