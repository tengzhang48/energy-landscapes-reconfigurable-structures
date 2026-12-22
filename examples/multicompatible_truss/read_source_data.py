"""Rebuild the SI Fig. 6 (1111) and prototype force extracts from Ai et al.'s workbook."""
import argparse
import csv
from pathlib import Path


def extract(workbook, output):
    from openpyxl import load_workbook

    book = load_workbook(workbook, read_only=True, data_only=True)
    output.mkdir(parents=True, exist_ok=True)
    try:
        for sheet, name, counts in (("Fig. 5", "2p4b", (22, 16)), ("Fig. 6", "3p6b", (41, 42))):
            rows = list(book[sheet].values)[2:]
            forces = [(i*5, *row[:2]) for i, row in enumerate(rows)
                      if any(isinstance(x, (float, int)) for x in row[:2])]
            if tuple(sum(row[k] is not None for row in forces) for k in (1, 2)) != counts:
                raise ValueError(f"Unexpected force columns in {sheet}")
            # Only forces appear in the workbook. The 5 mm spacing is read from Figs. 5 and 6.
            with (output / f"paper_fig{sheet[-1]}_{name}_force.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["displacement_mm", "force_1_2_N", "force_2_3_N"])
                writer.writerows(forces)

        records = []
        for row in list(book["SI Fig. 6"].values)[2:]:
            if row[0]:
                path = row[0].split()[-1]
            if isinstance(row[15], (float, int)):
                records.append((path, *row[13:16]))
        if [sum(row[0] == tag for row in records) for tag in ("1-2", "2-3")] != [52, 51]:
            raise ValueError("Unexpected path groups for SI Fig. 6 pattern 1111 (columns N–P)")
        with (output / "paper_si_fig6_1111.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "PC1", "PC2", "Ee_J"])
            writer.writerows(records)
    finally:
        book.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    extract(args.workbook, args.output)
