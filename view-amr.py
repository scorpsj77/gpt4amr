from openai import OpenAI

import torch
import evaluate
import sys
from evaluate import load

# use generated texts as target sentences
#text = open('/home/common/ACNLP/gpt4amr/outputs/AMRBART/all_pred_text_2.0.txt', 'r')
text = open('/home/common/ACNLP/gpt4amr/prompt-test.txt', 'r')
text_lines = text.readlines()
text.close()

# use gold texts as target paraphrases
#para = open('/home/common/ACNLP/gpt4amr/outputs/gold_2.0.txt', 'r')
para = open('/home/common/ACNLP/gpt4amr/gold-test.txt', 'r')
para_lines = para.readlines()
para.close()

#sent = []
#para = []
#
#with open("/home/common/ACNLP/gpt4amr/three-shot-examples.txt", "r") as f:
#    lines = [line.strip() for line in f.readlines()]
#    for i in range(len(lines)):
#        if i % 2 == 0:
#            sent.append(lines[i])
#        else:
#            para.append(lines[i])

#amrs = open('/home/common/ACNLP/gpt4amr/outputs/AMRBART/parsing/ancast_amr_2.0.txt', 'r')
amrs = open('/home/common/ACNLP/gpt4amr/gold-amr-test.txt', 'r')
amr_lines = amrs.readlines()
amrs.close()

print(text_lines[0])
print(para_lines[0])
print(amr_lines[0])

## change evaluation metric here!
#eval_metric = evaluate.load("chrf")
#
##### NEAREST NEIGHBORS #####
#def get_related_sents(n, input_sent):
#    eval_scores = []
#    for item in text_lines:
#        results = eval_metric.compute(predictions=[item], references=[input_sent], word_order=2)
#        eval_scores.append(results['score'])
#
#    indices = ([x[0] for x in sorted(enumerate(eval_scores), key=lambda x: x[1])[-(n+1):]])
#
#    output_para = []
#    output_sent = []
#    output_amrs = []
#
#    for idx in indices[:-1]:
#        output_sent.append(text_lines[idx])
#        output_para.append(para_lines[idx])
#        output_amrs.append(amr_lines[idx])
#
#    print(output_sent[0])
#    print(output_para[0])
#    print(output_amrs[0])
