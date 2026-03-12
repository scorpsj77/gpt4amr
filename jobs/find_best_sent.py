import sys
import os
import evaluate

# Validate args
if len(sys.argv) < 5:
    print("Usage: python text-evaluate.py <metric> <pred_file> <ref_file> <output_score_file>", file=sys.stderr)
    sys.exit(1)

evaluation_metric = sys.argv[1].lower()
output_file = sys.argv[2]
reference_file = sys.argv[3]
score_output_file = sys.argv[4]

# Check file existence
if not os.path.exists(output_file) or not os.path.exists(reference_file):
    print("Missing file.", file=sys.stderr)
    sys.exit(1)

# Load and clean lines
with open(output_file, 'r') as output:
    out_lines = [line.strip() for line in output if line.strip()]

with open(reference_file, 'r') as reference:
    ref_lines = [line.strip() for line in reference if line.strip()]

# Validate content
if not out_lines or not ref_lines:
    print("Empty prediction or reference file.", file=sys.stderr)
    sys.exit(1)

if len(out_lines) != len(ref_lines):
    print(f"Length mismatch: {len(out_lines)} predictions vs {len(ref_lines)} references", file=sys.stderr)
    sys.exit(1)

# Load metric
metric_name = "chrf" if evaluation_metric in ["chrf++", "chrf"] else evaluation_metric
try:
    metric = evaluate.load(metric_name)
except:
    print(f"Unsupported metric: {evaluation_metric}", file=sys.stderr)
    sys.exit(1)

# Compute sentence-level scores
scores = []
try:
    for pred, ref in zip(out_lines, ref_lines):
        if evaluation_metric == "bleu":
            score = metric.compute(predictions=[pred], references=[[ref]])['bleu']
        elif evaluation_metric == "meteor":
            score = metric.compute(predictions=[pred], references=[ref])['meteor']
        elif evaluation_metric in ["chrf++", "chrf"]:
            score = metric.compute(predictions=[pred], references=[ref])['score']
        else:
            print(f"Invalid metric: {evaluation_metric}", file=sys.stderr)
            sys.exit(1)
        scores.append(score)
except Exception as e:
    print(f"Evaluation failed: {e}", file=sys.stderr)
    sys.exit(1)

# Write scores with line numbers to file
with open(score_output_file, 'w') as fout:
    for i, s in enumerate(scores, 1):
        fout.write(f"{i} {s:.6f}\n")

# Print average
avg = sum(scores) / len(scores)
print(f"Average {evaluation_metric}: {avg:.6f}")

