import sys
import re
import csv
import os

def split_amr_blocks(amr_path):
    blocks = []
    current_block = []
    with open(amr_path, 'r') as f:
        for line in f:
            if line.strip() == "":
                if current_block:
                    blocks.append("\n".join(current_block))
                    current_block = []
            else:
                current_block.append(line.rstrip())
        if current_block:
            blocks.append("\n".join(current_block))
    return blocks

def extract_amrs_by_graph_ids(amr_path, graph_ids, output_path):
    blocks = split_amr_blocks(amr_path)
    selected_blocks = []

    for block in blocks:
        for line in block.splitlines():
            if line.startswith("# ::id"):
                match = re.search(r'\.(\d+)\s+::date', line)
                if match:
                    graph_id = int(match.group(1))
                    if graph_id in graph_ids:
                        selected_blocks.append(block)
                break  # only check the ::id line
    with open(output_path, 'w') as f:
        f.write("\n\n".join(selected_blocks) + "\n")

    print(f"✅ Extracted {len(selected_blocks)} AMRs to {output_path}")

def read_ids_from_csv(csv_path):
    graph_ids = []
    with open(csv_path, 'r') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # skip header
        for row in reader:
            try:
                graph_id = int(row[0])
                f_score = float(row[3])  # 4th column is F-score
                if f_score == 1.0:
                    graph_ids.append(graph_id)
            except (ValueError, IndexError):
                continue
    return graph_ids

def main():
    if len(sys.argv) < 4:
        print("Usage:")
        print("  python extract_amrs_by_graph_ids.py <amr_file> <output_file> <ids_file_or_list>")
        print("  If <ids_file_or_list> is a CSV file, it reads graph IDs from the first column.")
        print("  Else, pass integer IDs directly: 5 9 34 62")
        sys.exit(1)

    amr_file = sys.argv[1]
    output_file = sys.argv[2]

    # Handle IDs as either list of integers or CSV file
    if len(sys.argv) == 4 and os.path.isfile(sys.argv[3]):
        ids_file = sys.argv[3]
        graph_ids = read_ids_from_csv(ids_file)
    else:
        try:
            graph_ids = list(map(int, sys.argv[3:]))
        except ValueError:
            print("Error: Graph IDs must be integers or a CSV file with graph numbers.")
            sys.exit(1)

    extract_amrs_by_graph_ids(amr_file, graph_ids, output_file)


if __name__ == "__main__":
    main()

