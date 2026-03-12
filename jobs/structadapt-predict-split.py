import os

input_file = "/home/common/ACNLP/gpt4amr/outputs/structadapt/amr2.0_pred_-1.txt"  # StructAdapt combined predictions
count_file = "/home/common/ACNLP/gpt4amr/jobs/file_counts.txt"
base_output_dir = "/home/common/ACNLP/gpt4amr/outputs/structadapt/amr2.0"

# Read all predictions
with open(input_file, 'r', encoding='utf-8') as f:
    all_preds = [line.strip() for line in f]

# Read mapping: file name → number of predictions
file_counts = []
with open(count_file, 'r') as f:
    for line in f:
        fname, count = line.strip().split()
        file_counts.append((fname, int(count)))

# Split predictions
idx = 0
for fname, count in file_counts:
    preds = all_preds[idx:idx+count]

    out_dir = os.path.join(base_output_dir, fname.replace('.txt', ''))
    os.makedirs(out_dir, exist_ok=True)

    out_file = os.path.join(out_dir, "pred_text.txt")
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(preds) + '\n')

    print(f"Wrote {count} lines to {out_file}")
    idx += count

# Final check
if idx != len(all_preds):
    print(f"⚠️ Warning: only used {idx} lines out of {len(all_preds)} in pred.txt")

