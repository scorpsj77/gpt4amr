import re
import sys

def update_amr_ids(input_file, output_file):
    id_counter = 1
    updated_lines = []

    with open(input_file, 'r') as f:
        for line in f:
            if line.startswith("# ::id"):
                # Replace the number after the last dot with current counter
                new_line = re.sub(r'(\.\d+)\b', f".{id_counter}", line, count=1)
                updated_lines.append(new_line.rstrip())
                id_counter += 1
            else:
                updated_lines.append(line.rstrip())

    with open(output_file, 'w') as f:
        f.write("\n".join(updated_lines) + "\n")

    print(f"✅ Updated IDs written to: {output_file}")


# Example usage:
# update_amr_ids("top_smatch_amrs.amr", "top_smatch_amrs_updated_ids.amr")

def main():
    if len(sys.argv) != 3:
        print("Usage: python update_amr_id.py <input_file.amr> <output_file.amr>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]
    update_amr_ids(input_file, output_file)


if __name__ == "__main__":
    main()
