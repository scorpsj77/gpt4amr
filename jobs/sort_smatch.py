import re

input_file = "/home/common/ACNLP/gpt4amr/eval_logs/AMRBART/parsing/smatch_amr_2.0.txt"    # <-- change to your file
output_file = "/home/common/ACNLP/gpt4amr/eval_logs/AMRBART/parsing/sorted_smatch_2.0.txt"

# Step 1: Parse all the triplets
with open(input_file, 'r') as f:
    lines = f.readlines()

triplets = []
i = 0
graph_id = 1

while i < len(lines) - 2:
    prec_line = lines[i].strip()
    rec_line = lines[i+1].strip()
    f_line = lines[i+2].strip()

    # Extract floats
    try:
        precision = float(re.search(r"[\d.]+", prec_line).group())
        recall = float(re.search(r"[\d.]+", rec_line).group())
        fscore = float(re.search(r"[\d.]+", f_line).group())
    except AttributeError:
        i += 1
        continue

    triplets.append((graph_id, precision, recall, fscore))
    graph_id += 1
    i += 3

# Step 2: Sort by F-score descending
triplets.sort(key=lambda x: x[3], reverse=True)

# Step 3: Write to file
with open(output_file, 'w') as out:
    out.write("Graph,Precision,Recall,F-score\n")
    for graph_id, p, r, f in triplets:
        out.write(f"{graph_id},{p:.5f},{r:.5f},{f:.5f}\n")

print(f"✅ Done. Results written to: {output_file}")

