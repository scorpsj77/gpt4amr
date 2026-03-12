from openai import OpenAI

import torch
import evaluate
import sys
from evaluate import load

# use generated texts as target sentences
text = open('/home/common/ACNLP/gpt4amr/outputs/AMRBART/all_pred_text_2.0.txt', 'r')
#text = open('/home/common/ACNLP/gpt4amr/prompt-test.txt', 'r')
text_lines = text.readlines()
text.close()

# use gold texts as target paraphrases
para = open('/home/common/ACNLP/gpt4amr/outputs/gold_2.0.txt', 'r')
#para = open('/home/common/ACNLP/gpt4amr/gold-test.txt', 'r')
para_lines = para.readlines()
para.close()

# load amr graphs into blocks accessible by ids
def get_amr_dict(input_amr):
    amr_dict = {}
    with open(input_amr, 'r') as f:
        current_block = []
        current_id = None
        for line in f:
            if line.strip() == "":
                if current_block and current_id:
                    amr_dict[current_id] = "".join(current_block)
                    current_block = []
                    current_id = None
            else:
                if line.startswith("# ::id"):
                    parts = line.strip().split()
                    for part in parts:
                        if "." in part:
                            id_field = part  # e.g. bolt12_64556_5627.2
                            try:
                                id_number = id_field.split('.')[-1]
                                current_id = int(id_number)
                            except ValueError:
                                print(f"Warning: could not parse id_number from '{id_field}'")
                                current_id = None
                            break
                elif not line.startswith("#"):
                    current_block.append(line)
        if current_block and current_id:
            amr_dict[current_id] = "".join(current_block)
    return amr_dict

# load amr graphs into blocks accessible by ids
#amr_dict = get_amr_dict('/home/common/ACNLP/gpt4amr/outputs/AMRBART/parsing/amr_2.0.amr')
amr_dict = get_amr_dict('/home/common/ACNLP/gpt4amr/gold-amr-test.txt')

print(text_lines[0])
print(para_lines[0])
print(amr_dict[1])
