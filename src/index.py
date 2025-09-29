import os
import csv
import argparse


def list_files_to_csv(input_dir, output_csv):
    # Get list of all files in the directory (non-recursive)
    files = [
        f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))
    ]

    # Write file names to CSV
    with open(output_csv, mode="w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["filename"])  # header
        for filename in files:
            writer.writerow([filename])


def main():
    parser = argparse.ArgumentParser(
        description="Create a CSV file with all files in an input directory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input_dir",
        default="output/img/",
        help="Input directory to list files from",
    )
    parser.add_argument(
        "-o",
        "--output_csv",
        default="output/files_list.csv",
        help="Output CSV file path",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: {args.input_dir} is not a valid directory.")
        exit(1)

    list_files_to_csv(args.input_dir, args.output_csv)
    print(f"CSV file created at: {args.output_csv}")


if __name__ == "__main__":
    main()
