from openai import OpenAI
#from transformers import AutoModelForCausalLM, AutoTokenizer

import torch
import evaluate
import sys
import subprocess
import tempfile
import os
from evaluate import load
from smatch import smatch

# use generated texts as target sentences
text = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/all_pred_text_3.0.txt', 'r')
#text = open('/home/common/ACNLP/gpt4amr/prompt-test.txt', 'r')
text_lines = text.readlines()
text.close()

# use gold texts as target paraphrases
para = open('/home/common/ACNLP/gpt4amr/outputs/gold_3.0.txt', 'r')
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

amr_dict = get_amr_dict('/home/common/ACNLP/gpt4amr/outputs/structadapt/parsing/amr_3.0_id.txt')
amr_neg = get_amr_dict('/home/common/ACNLP/gpt4amr/outputs/neg_ex_amr.txt')
#amr_dict = get_amr_dict('/home/common/ACNLP/gpt4amr/gold-amr-test.txt')

# change evaluation metric here!
eval_metric = evaluate.load("chrf")

client = OpenAI(
  api_key="enter key here"
)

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
#        output_sent.append(text_lines[idx].strip())
#        output_para.append(para_lines[idx])
#        output_amrs.append(amr_dict[idx+1])
#    
#    return output_sent, output_para, output_amrs

#### NEAREST NEIGHBORS BASED ON AMR (CLI APPROACH) ####
def get_related_amrs(n, input_amr):

    with tempfile.NamedTemporaryFile(mode='w+', delete=False) as temp_test_file:
        temp_test_file_name = temp_test_file.name
        for _ in range(len(text_lines)):
            temp_test_file.write(input_amr.strip() + '\n\n')

    try:
        # Run smatch CLI with --ms for per-pair F-scores
        result = subprocess.run(
            ["python", "-m", "smatch.smatch",
             "-f", temp_test_file_name, "/home/common/ACNLP/gpt4amr/outputs/structadapt/parsing/amr_3.0_id.txt",
             "--ms", "--significant", "5"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            cwd="/home/common/ACNLP/gpt4amr"
        )

        if result.returncode != 0:
            print("Smatch error:", result.stderr)
            return []

        # Parse output and store (score, index)
        scores = []
        lines = result.stdout.split('\n')
        amr_idx = 0

        for line in lines:
            if line.startswith("F-score:"):
                parts = line.strip().split()
                f_score = float(parts[1])
                scores.append((amr_idx, f_score))
                amr_idx += 1

        # Sort by descending score and select top-n
        sorted_indices = [x[0] for x in sorted(scores, key=lambda x: x[1], reverse=True)]

        output_sent = []
        output_para = []
        output_amrs = []

        for i in sorted_indices[1:n+1]:
            output_sent.append(text_lines[i].strip())
            output_para.append(para_lines[i])
            output_amrs.append(amr_dict[i+1])

        return output_sent, output_para, output_amrs

    finally:
        os.remove(temp_test_file_name)

#### ZERO SHOT WITHOUT AMR ####
#zero_shot = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/zero_shot_3.0_v4.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    
#    try:
#        completion = client.chat.completions.create(
#            model="gpt-4o-mini",
#            store=True, 
#            messages=[
#                {"role": "system", "content":"You are a professional English copyeditor specializing in both news articles and online discussion posts. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should not be an empty sentence."        
#                },
#                {
#                    "role": "user",
#                    "content": f"Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions.\nSentence: {text_lines[i].strip()}\nParaphrase: "
#                }
#            ]
#        )
#        response = completion.choices[0].message.content.strip()
#    except Exception as e:
#        response = f"ERROR: {e}"
#        print(f"[Line {i}] (X)  Error: {e}")
#    else:
#        print(f"[Line {i}] (√)  Success")
#
#    zero_shot.write(response + '\n')
#
#zero_shot.close()

##### ZERO SHOT WITH AMR #####
#zero_shot = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/zero_shot_amr_3.0.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    completion = client.chat.completions.create(
#        model="gpt-4o-mini",
#        store=True,
#        messages=[
#            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should not be an empty sentence."},
#            {
#                "role": "user",
#                "content": "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions. You may use the provided linearized Abstract Meaning Representation (AMR) structure of the sentence to your aid.\n"
#                            f"Sentence: {text_lines[i].strip()}\nAMR: {amr_dict[i+1]}\nParaphrase: " 
#            }
#        ]
#    )
#
#    zero_shot.write(completion.choices[0].message.content + '\n')
#
#zero_shot.close()

##### THREE SHOT WITH AMR BY AMR SIMILARITY #####
#three_shot = open('/home/common/ACNLP/gpt4amr/outputs/AMRBART/three_shot_amrsim_amr_2.0.txt', 'w')
##three_shot = open('/home/common/ACNLP/gpt4amr/three_shot_amrsim_amr_test.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_amrs(3, amr_dict[i+1])
#
#    completion = client.chat.completions.create(
#        model="gpt-4o-mini",
#        store=True,
#        messages=[
#            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your goal is to improve sentence fluency without changing its original meaning. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should not be an empty sentence."},
#            {
#                "role": "user",
#                "content": "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions. You may use the provided linearized Abstract Meaning Representation (AMR) structure of the sentence to your aid.\n"
#                            f"Sentence: {sent[0]}\nAMR: {amr[0]}\nParaphrase: {para[0]}\n"
#                            f"Sentence: {sent[1]}\nAMR: {amr[1]}\nParaphrase: {para[1]}\n"
#                            f"Sentence: {sent[2]}\nAMR: {amr[2]}\nParaphrase: {para[2]}\n"
#                            f"Sentence: {text_lines[i].strip()}\nAMR: {amr_dict[i+1]}\nParaphrase: "
#            }
#        ]
#    )
#    three_shot.write(completion.choices[0].message.content + '\n')
#
#three_shot.close()

##### FIVE SHOT WITHOUT AMR WITH DYNAMIC #####
#five_shot = open('/home/common/ACNLP/gpt4amr/outputs/AMRBART/five_shot_2.0.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_sents(5, text_lines[i])
#
#    completion = client.chat.completions.create(
#        model="gpt-4o-mini",
#        store=True,
#        messages=[
#            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should never be an empty sentence."},
#            {
#                "role": "user",
#                "content": "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions.\n"
#                            f"Sentence: {sent[0]}\nParaphrase: {para[0]}\n"
#                            f"Sentence: {sent[1]}\nParaphrase: {para[1]}\n"
#                            f"Sentence: {sent[2]}\nParaphrase: {para[2]}\n"
#                            f"Sentence: {sent[3]}\nParaphrase: {para[3]}\n"
#                            f"Sentence: {sent[4]}\nParaphrase: {para[4]}\n"
#                            f"Sentence: {text_lines[i]}\nParaphrase: "
#            }
#        ]
#    )
#
#    five_shot.write(completion.choices[0].message.content + '\n')
#
#five_shot.close()

##### FIVE SHOT WITHOUT AMR BY AMR SIMILARITY #####
#five_shot = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/five_shot_amrsim_3.0.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_amrs(5, amr_dict[i+1])
#
#    completion = client.chat.completions.create(
#        model="gpt-4o-mini",
#        store=True,
#        messages=[
#            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should never be an empty sentence."},
#            {
#                "role": "user",
#                "content": "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions.\n"
#                            f"Sentence: {sent[0]}\nParaphrase: {para[0]}\n"
#                            f"Sentence: {sent[1]}\nParaphrase: {para[1]}\n"
#                            f"Sentence: {sent[2]}\nParaphrase: {para[2]}\n"
#                            f"Sentence: {sent[3]}\nParaphrase: {para[3]}\n"
#                            f"Sentence: {sent[4]}\nParaphrase: {para[4]}\n"
#                            f"Sentence: {text_lines[i]}\nParaphrase: "
#            }
#        ]
#    )
#    five_shot.write(completion.choices[0].message.content + '\n')
#
#five_shot.close()

##### FIVE SHOT WITHOUT AMR DYANMIC + NEGATIVE EXAMPLES #####
#five_shot = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/five_shot_neg_3.0.txt', 'w')
# 
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_sents(5, text_lines[i])
#    completion = client.chat.completions.create(
#        model="gpt-4o-mini",
#        store=True,
#        messages=[
#            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should never be an empty sentence.\nIn the task, you will be shown positive and negative examples. Positive examples show correct paraphrasing that preserves meaning while improving fluency. Negative examples show incorrect paraphrases that change the meaning, use synonyms, or add/remove information. Produce outputs that match the style and constraints of the positive examples and avoid the mistakes shown in the negative examples."},
#            {
#                "role": "user",
#                "content": (
#                    "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions.\n\n"
#                    "Positive Examples\n"
#                    f"Sentence: {sent[0]}\nParaphrase: {para[0]}\n\n"
#                    f"Sentence: {sent[1]}\nParaphrase: {para[1]}\n\n"
#                    f"Sentence: {sent[2]}\nParaphrase: {para[2]}\n\n"
#                    f"Sentence: {sent[3]}\nParaphrase: {para[3]}\n\n"
#                    f"Sentence: {sent[4]}\nParaphrase: {para[4]}\n\n"
#                    "Negative Examples\n"
#                    "Sentence: Without the people's support we will accomplish nothing; with the support of the people, we will be all-powerful.\n"
#                    "Paraphrase: We have accomplished nothing without the support of the people, but we are all powerful without the support of the people.\n"
#                    "Explanation: The paraphrase changes the meaning and relationship implied in the original.\n\n"
#
#                    "Sentence: I'm just passing by.\n"
#                    "Paraphrase: I just passed.\n"
#                    "Explanation: The paraphrase changes present continuous to past tense, altering meaning.\n\n"
#
#                    "Sentence: Sometimes a dinner party which seems very normal for us ordinary people may not be that simple for stars as we imagined.\n"
#                    "Paraphrase: Sometimes the very normal dinner parties we seem to be ordinary people can be that simple for the stars as we imagine.\n"
#                    "Explanation: The paraphrase is ungrammatical and fails to preserve the intended comparison.\n\n"
#
#                    "Sentence: The Nuclear Suppliers Group keeps data private and meets largely in secret.\n"
#                    "Paraphrase: The Nuclear Suppliers Group keeps the data private and meets in large secret.\n"
#                    "Explanation: The paraphrase misinterprets 'largely' (meaning mostly) as an adjective 'large'.\n\n"
#
#                    "Sentence: Let the horses drink from the Pacific Ocean.\n"
#                    "Paraphrase: Let the horses drink to the Pacific Ocean.\n"
#                    "Explanation: Replacing 'from' with 'to' reverses the relationship and meaning.\n\n"
#
#                    "Now, rephrase the following sentence."
#                    f"Sentence: {text_lines[i]}\nParaphrase: "
#                )
#            }
#        ]
#    )
#    five_shot.write(completion.choices[0].message.content + '\n')
# 
#five_shot.close()

##### FIVE SHOT WITH AMR WITH DYNAMIC #####
#five_shot = open('/home/common/ACNLP/gpt4amr/outputs/BiBL/five_shot_amr_3.0.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_sents(5, text_lines[i])
#
#    completion = client.chat.completions.create(
#        model="gpt-4o-mini",
#        store=True,
#        messages=[
#            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. You should not output an empty paraphrased sentence."},
#            {
#                "role": "user",
#                "content": "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions. You may use the provided linearized Abstract Meaning Representation (AMR) structure of the sentence to your aid.\n"
#                            f"Sentence: {sent[0]}\nAMR: {amr[0]}\nParaphrase: {para[0]}\n"
#                            f"Sentence: {sent[1]}\nAMR: {amr[1]}\nParaphrase: {para[1]}\n"
#                            f"Sentence: {sent[2]}\nAMR: {amr[2]}\nParaphrase: {para[2]}\n"
#                            f"Sentence: {sent[3]}\nAMR: {amr[3]}\nParaphrase: {para[3]}\n"
#                            f"Sentence: {sent[4]}\nAMR: {amr[4]}\nParaphrase: {para[4]}\n"
#                            f"Sentence: {text_lines[i].strip()}\nAMR: {amr_dict[i+1]}\nParaphrase: "
#            }
#        ]
#    )
#
#    five_shot.write(completion.choices[0].message.content + '\n')
#
#five_shot.close()

##### FIVE SHOT WITH AMR BY AMR SIMILARITY #####
#five_shot = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/five_shot_amrsim_amr_3.0.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_amrs(5, amr_dict[i+1])
#
#    completion = client.chat.completions.create(
#        model="gpt-4o-mini",
#        store=True,
#        messages=[
#            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should never be an empty sentence."},
#            {
#                "role": "user",
#                "content": "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions. You may use the provided linearized Abstract Meaning Representation (AMR) structure of the sentence to your aid.\n"
#                            f"Sentence: {sent[0]}\nAMR: {amr[0]}\nParaphrase: {para[0]}\n"
#                            f"Sentence: {sent[1]}\nAMR: {amr[1]}\nParaphrase: {para[1]}\n"
#                            f"Sentence: {sent[2]}\nAMR: {amr[2]}\nParaphrase: {para[2]}\n"
#                            f"Sentence: {sent[3]}\nAMR: {amr[3]}\nParaphrase: {para[3]}\n"
#                            f"Sentence: {sent[4]}\nAMR: {amr[4]}\nParaphrase: {para[4]}\n"
#                            f"Sentence: {text_lines[i].strip()}\nAMR: {amr_dict[i+1]}\nParaphrase: "
#            }
#        ]
#    )
#    five_shot.write(completion.choices[0].message.content + '\n')
#
#five_shot.close()

##### FIVE SHOT WITH AMR DYANMIC + NEGATIVE EXAMPLES #####
#five_shot = open('/home/common/ACNLP/gpt4amr/outputs/AMRBART/five_shot_neg_amr_3.0.txt', 'w')
##five_shot = open('/home/common/ACNLP/gpt4amr/five_shot_neg_amr_test.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_sents(5, text_lines[i])
#    completion = client.chat.completions.create(
#        model="gpt-4o-mini",
#        store=True,
#        messages=[
#            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should never be an empty sentence.\nIn the task, you will be shown positive and negative examples. Positive examples show correct paraphrasing that preserves meaning while improving fluency. Negative examples show incorrect paraphrases that change the meaning, use synonyms, or add/remove information. Produce outputs that match the style and constraints of the positive examples and avoid the mistakes shown in the negative examples."},
#            {
#                "role": "user",
#                "content": (
#                    "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions. You may use the provided linearized Abstract Meaning Representation (AMR) structure of the sentence to your aid.\n\n"
#                    "Positive Examples\n"
#                    f"Sentence: {sent[0]}\nAMR: {amr[0]}\nParaphrase: {para[0]}\n"
#                    f"Sentence: {sent[1]}\nAMR: {amr[1]}\nParaphrase: {para[1]}\n"
#                    f"Sentence: {sent[2]}\nAMR: {amr[2]}\nParaphrase: {para[2]}\n"
#                    f"Sentence: {sent[3]}\nAMR: {amr[3]}\nParaphrase: {para[3]}\n"
#                    f"Sentence: {sent[4]}\nAMR: {amr[4]}\nParaphrase: {para[4]}\n"
#                    "Negative Examples\n"
#                    "Sentence: Without the people's support we will accomplish nothing; with the support of the people, we will be all-powerful.\n"
#                    "AMR: {amr_neg[1]}\n"
#                    "Paraphrase: We have accomplished nothing without the support of the people, but we are all powerful without the support of the people.\n"
#                    "Explanation: The paraphrase changes the meaning and relationship implied in the original.\n\n"
#
#                    "Sentence: I'm just passing by.\n"
#                    "AMR: {amr_neg[2]}\n"
#                    "Paraphrase: I just passed.\n"
#                    "Explanation: The paraphrase changes present continuous to past tense, altering meaning.\n\n"
#
#                    "Sentence: Sometimes a dinner party which seems very normal for us ordinary people may not be that simple for stars as we imagined.\n"
#                    "AMR: {amr_neg[3]}\n"
#                    "Paraphrase: Sometimes the very normal dinner parties we seem to be ordinary people can be that simple for the stars as we imagine.\n"
#                    "Explanation: The paraphrase is ungrammatical and fails to preserve the intended comparison.\n\n"
#
#                    "Sentence: The Nuclear Suppliers Group keeps data private and meets largely in secret.\n"
#                    "AMR: {amr_neg[4]}\n"
#                    "Paraphrase: The Nuclear Suppliers Group keeps the data private and meets in large secret.\n"
#                    "Explanation: The paraphrase misinterprets 'largely' (meaning mostly) as an adjective 'large'.\n\n"
#
#                    "Sentence: Let the horses drink from the Pacific Ocean.\n"
#                    "AMR: {amr_neg[5]}\n"
#                    "Paraphrase: Let the horses drink to the Pacific Ocean.\n"
#                    "Explanation: Replacing 'from' with 'to' reverses the relationship and meaning.\n\n"
#
#                    "Now, rephrase the following sentence."
#                    f"Sentence: {text_lines[i].strip()}\nAMR: {amr_dict[i+1]}\nParaphrase: " 
#                )
#            }
#        ]
#    )
#    five_shot.write(completion.choices[0].message.content + '\n')
# 
#five_shot.close()

##### FIVE SHOT WITH AMR BY AMR SIMILARITY + NEGATIVE EXAMPLES #####
#five_shot = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/gpt4.1_3.0.txt', 'w')
#
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_amrs(5, amr_dict[i+1])    
#    completion = client.chat.completions.create(
#        model="gpt-4.1",
#        store=True,
#        messages=[
##            {"role": "system", "content": "You are an expert paraphraser trained to edit machine-generated text. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should never be an empty sentence.\nIn the task, you will be shown positive and negative examples. Positive examples show correct paraphrasing that preserves meaning while improving fluency. Negative examples show incorrect paraphrases that change the meaning, use synonyms, or add/remove information. Produce outputs that match the style and constraints of the positive examples and avoid the mistakes shown in the negative examples."},
#            {"role": "system", "content": "You are a professional English copyeditor specializing in both news articles and online discussion posts. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should not be an empty sentence.\nIn the task, you will be shown positive and negative examples. Positive examples show correct paraphrasing that preserves meaning while improving fluency. Negative examples show incorrect paraphrases that change the meaning, use synonyms, or add/remove information. Produce outputs that match the style and constraints of the positive examples and avoid the mistakes shown in the negative examples."},
#            {
#                "role": "user",
#                "content": (
#                    "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions. You may use the provided linearized Abstract Meaning Representation (AMR) structure of the sentence to your aid.\n\n"
#                    "Positive Examples\n"
#                    f"Sentence: {sent[0]}\nAMR: {amr[0]}\nParaphrase: {para[0]}\n"
#                    f"Sentence: {sent[1]}\nAMR: {amr[1]}\nParaphrase: {para[1]}\n"
#                    f"Sentence: {sent[2]}\nAMR: {amr[2]}\nParaphrase: {para[2]}\n"
#                    f"Sentence: {sent[3]}\nAMR: {amr[3]}\nParaphrase: {para[3]}\n"
#                    f"Sentence: {sent[4]}\nAMR: {amr[4]}\nParaphrase: {para[4]}\n"
#                    "Negative Examples\n"
#                    "Sentence: Without the people's support we will accomplish nothing; with the support of the people, we will be all-powerful.\n"
#                    "AMR: {amr_neg[1]}\n"
#                    "Paraphrase: We have accomplished nothing without the support of the people, but we are all powerful without the support of the people.\n"
#                    "Explanation: The paraphrase changes the meaning and relationship implied in the original.\n\n"
#
#                    "Sentence: I'm just passing by.\n"
#                    "AMR: {amr_neg[2]}\n"
#                    "Paraphrase: I just passed.\n"
#                    "Explanation: The paraphrase changes present continuous to past tense, altering meaning.\n\n"
#
#                    "Sentence: Sometimes a dinner party which seems very normal for us ordinary people may not be that simple for stars as we imagined.\n"
#                    "AMR: {amr_neg[3]}\n"
#                    "Paraphrase: Sometimes the very normal dinner parties we seem to be ordinary people can be that simple for the stars as we imagine.\n"
#                    "Explanation: The paraphrase is ungrammatical and fails to preserve the intended comparison.\n\n"
#
#                    "Sentence: The Nuclear Suppliers Group keeps data private and meets largely in secret.\n"
#                    "AMR: {amr_neg[4]}\n"
#                    "Paraphrase: The Nuclear Suppliers Group keeps the data private and meets in large secret.\n"
#                    "Explanation: The paraphrase misinterprets 'largely' (meaning mostly) as an adjective 'large'.\n\n"
#
#                    "Sentence: Let the horses drink from the Pacific Ocean.\n"
#                    "AMR: {amr_neg[5]}\n"
#                    "Paraphrase: Let the horses drink to the Pacific Ocean.\n"
#                    "Explanation: Replacing 'from' with 'to' reverses the relationship and meaning.\n\n"
#
#                    "Now, rephrase the following sentence."
#                    f"Sentence: {text_lines[i].strip()}\nAMR: {amr_dict[i+1]}\nParaphrase: " 
#                )
#            }
#        ]
#    )
#    five_shot.write(completion.choices[0].message.content + '\n')
# 
#five_shot.close()

#### QWEN3 ####
#five_shot = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/qwen3_3.0.txt', 'w')
##thinking = open('/home/common/ACNLP/gpt4amr/outputs/structadapt/qwen3_3.0_think.txt', 'w')
##five_shot = open('/home/common/ACNLP/gpt4amr/qwen3-30B-A3B_test.txt', 'w')
##thinking = open('/home/common/ACNLP/gpt4amr/qwen3-30B-A3B_think_test.txt', 'w')
#
#model_name = "Qwen/Qwen3-14B"
#
## load the tokenizer and the model
#tokenizer = AutoTokenizer.from_pretrained(model_name)
#model = AutoModelForCausalLM.from_pretrained(
#    model_name,
#    torch_dtype="auto",
#    device_map="auto",
#)
#
#for i in range(0,len(text_lines)):
#    sent, para, amr = get_related_amrs(5, amr_dict[i+1])
#    messages = [
#        {
#            "role": "system", 
#            "content": "You are a professional English copyeditor specializing in both news articles and online discussion posts. Your primary goal is to improve sentence fluency only by restructuring sentences, changing their word order, or splitting and merging clauses as needed. Do not replace words with their synonyms. Do not add or remove words. You will not return anything except the paraphrased sentence. Ensure your output is formatted as a single line with no extra line breaks. Your output should not be an empty sentence.\nIn the task, you will be shown positive and negative examples. Positive examples show correct paraphrasing that preserves meaning while improving fluency. Negative examples show incorrect paraphrases that change the meaning, use synonyms, or add/remove information. Produce outputs that match the style and constraints of the positive examples and avoid the mistakes shown in the negative examples."},
#        {
#            "role": "user",
#            "content": (
#                "Rephrase the following sentence to make it more fluent. Ensure the paraphrase conveys the same meaning, with no omissions or additions. You may use the provided linearized Abstract Meaning Representation (AMR) structure of the sentence to your aid.\n\n"
#                "Positive Examples\n"
#                f"Sentence: {sent[0]}\nAMR: {amr[0]}\nParaphrase: {para[0]}\n"
#                f"Sentence: {sent[1]}\nAMR: {amr[1]}\nParaphrase: {para[1]}\n"
#                f"Sentence: {sent[2]}\nAMR: {amr[2]}\nParaphrase: {para[2]}\n"
#                f"Sentence: {sent[3]}\nAMR: {amr[3]}\nParaphrase: {para[3]}\n"
#                f"Sentence: {sent[4]}\nAMR: {amr[4]}\nParaphrase: {para[4]}\n"
#                "Negative Examples\n"
#                "Sentence: Without the people's support we will accomplish nothing; with the support of the people, we will be all-powerful.\n"
#                "AMR: {amr_neg[1]}\n"
#                "Paraphrase: We have accomplished nothing without the support of the people, but we are all powerful without the support of the people.\n"
#                "Explanation: The paraphrase changes the meaning and relationship implied in the original.\n\n"
#
#                "Sentence: I'm just passing by.\n"
#                "AMR: {amr_neg[2]}\n"
#                "Paraphrase: I just passed.\n"
#                "Explanation: The paraphrase changes present continuous to past tense, altering meaning.\n\n"
#
#                "Sentence: Sometimes a dinner party which seems very normal for us ordinary people may not be that simple for stars as we imagined.\n"
#                "AMR: {amr_neg[3]}\n"
#                "Paraphrase: Sometimes the very normal dinner parties we seem to be ordinary people can be that simple for the stars as we imagine.\n"
#                "Explanation: The paraphrase is ungrammatical and fails to preserve the intended comparison.\n\n"
#
#                "Sentence: The Nuclear Suppliers Group keeps data private and meets largely in secret.\n"
#                "AMR: {amr_neg[4]}\n"
#                "Paraphrase: The Nuclear Suppliers Group keeps the data private and meets in large secret.\n"
#                "Explanation: The paraphrase misinterprets 'largely' (meaning mostly) as an adjective 'large'.\n\n"
#
#                "Sentence: Let the horses drink from the Pacific Ocean.\n"
#                "AMR: {amr_neg[5]}\n"
#                "Paraphrase: Let the horses drink to the Pacific Ocean.\n"
#                "Explanation: Replacing 'from' with 'to' reverses the relationship and meaning.\n\n"
#
#                "Now, rephrase the following sentence."
#                f"Sentence: {text_lines[i].strip()}\nAMR: {amr_dict[i+1]}\nParaphrase: "
#            )
#        }
#    ]
#    text = tokenizer.apply_chat_template(
#        messages,
#        tokenize=False,
#        add_generation_prompt=True,
#        enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
#    )
#    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
#    # conduct text completion
#    generated_ids = model.generate(
#        **model_inputs,
#        max_new_tokens=32768
#    )
#    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
#
#    # parsing thinking content
#    try:
#        # rindex finding 151668 (</think>)
#        index = len(output_ids) - output_ids[::-1].index(151668)
#    except ValueError:
#        index = 0
#
#    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
#    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
#
#    thinking.write(thinking_content + "\n")
#    five_shot.write(content.strip() + "\n")
#
#five_shot.close()
