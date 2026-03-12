import re

input_file = "/home/common/ACNLP/gpt4amr/eval_logs/AMRBART/bleu_2.0.txt"
output_file = "/home/common/ACNLP/gpt4amr/eval_logs/AMRBART/sorted_bleu_2.0.txt"

with open(input_file, 'r') as f:
    lines = f.readlines()

lines.sort(key=lambda x: float(x.strip().split()[1]), reverse=True)

with open(output_file, 'w') as out:
    for line in lines:
        out.write(line)
