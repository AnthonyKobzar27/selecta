#!/usr/bin/env python3
"""
Convert JSON log response files (high-velocity network events) to CSV data files.
Reads each JSON's "data" array and writes one CSV per JSON into the corresponding
csv/<source_folder>/ with the same base name (.csv).
Skips summary JSONs; processes only raw log JSONs that have a "data" array.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def collect_keys(rows: list[dict]) -> list[str]:
    """Column order: union of all keys, with stable order from first row then rest."""
    if not rows:
        return []
    seen = set()
    order = []
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                order.append(k)
    return order


def json_to_csv(
    json_path: Path,
    csv_path: Path,
    *,
    write_header: bool = True,
) -> int:
    """
    Load JSON from json_path, extract "data" array, write to csv_path.
    Returns number of rows written.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    data = obj.get("data")
    if data is None or not isinstance(data, list):
        return 0
    if not data:
        csv_path.write_text("", encoding="utf-8")
        return 0
    rows = [r for r in data if isinstance(r, dict)]
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        return 0
    order = collect_keys(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=order, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in order})
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert log JSON files (data array) to CSV per file in respective csv folders."
    )
    ap.add_argument(
        "data_dir",
        type=Path,
        help="Root directory containing log_samples_source_01, log_samples_source_02, ...",
    )
    ap.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Root directory for CSV output (default: csv/ next to data_dir)",
    )
    ap.add_argument(
        "--no-header",
        action="store_true",
        help="Omit header row in CSV",
    )
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = (args.output_dir or data_dir.parent / "csv").resolve()

    if not data_dir.is_dir():
        print(f"Error: data directory not found: {data_dir}", file=sys.stderr)
        sys.exit(1)

    total_files = 0
    total_rows = 0
    for source_dir in sorted(data_dir.iterdir()):
        if not source_dir.is_dir():
            continue
        out_source = output_dir / source_dir.name
        for json_file in sorted(source_dir.glob("*.json")):
            # skip summary files
            if "_summary" in json_file.name or json_file.name.endswith("_summary.json"):
                continue
            csv_name = json_file.with_suffix(".csv").name
            csv_path = out_source / csv_name
            try:
                n = json_to_csv(
                    json_file,
                    csv_path,
                    write_header=not args.no_header,
                )
            except Exception as e:
                print(f"Error processing {json_file}: {e}", file=sys.stderr)
                continue
            if n >= 0:
                total_files += 1
                total_rows += n
    print(f"Wrote {total_rows} rows from {total_files} JSON files under {output_dir}")


if __name__ == "__main__":
    main()
