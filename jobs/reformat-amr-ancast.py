import re

# Input and output file paths
input_file = "/home/common/ACNLP/gpt4amr/outputs/gold_amr_2.0.txt"
output_file = "/home/common/ACNLP/gpt4amr/outputs/gold_amr_ancast_2.0.txt"

# Fixed metadata
fixed_id = "# ::id bolt12_64556_5627.1 ::date 2012-12-04T17:55:20 ::annotator SDL-AMR-09 ::preferred"
fixed_save = "# ::save-date Sun Dec 8, 2013 ::file bolt12_64556_5627_1.txt"

with open(input_file, "r") as f:
    lines = f.readlines()

output_blocks = []
current_snt = ""
current_amr_lines = []
collecting_amr = False

for i, line in enumerate(lines):
    stripped = line.strip()

    if stripped.startswith("# ::tok"):
        current_snt = "# ::snt" + line[len("# ::tok"):].rstrip()
        collecting_amr = False
        current_amr_lines = []
    elif stripped.startswith("# ::alignments") or (stripped.startswith("# ::") and not stripped.startswith("# ::tok")):
        continue
    elif stripped.startswith("("):
        collecting_amr = True
        current_amr_lines.append(line.rstrip())
    elif collecting_amr:
        current_amr_lines.append(line.rstrip())

    next_line = lines[i+1] if i+1 < len(lines) else ""
    if collecting_amr and (next_line.strip().startswith("# ::tok") or i+1 == len(lines)):
        block = [
            fixed_id,
            current_snt,
            fixed_save
        ] + current_amr_lines
        output_blocks.append("\n".join(block))
        current_amr_lines = []
        current_snt = ""
        collecting_amr = False

with open(output_file, "w") as f:
    f.write("\n\n".join(output_blocks) + "\n")
