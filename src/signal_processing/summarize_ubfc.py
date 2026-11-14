from pathlib import Path
import csv
import math

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "datasets" / "UBFC"

INPUTS = [
    (
        "5-gt",
        [
            DATA_DIR / "ubfc_evaluation_5-gt.csv",
            DATA_DIR / "ubfc_evaluation_results.csv",
        ],
    ),
    (
        "11-gt",
        [
            DATA_DIR / "ubfc_evaluation_11-gt.csv",
        ],
    ),
]

OUTPUT_CSV = DATA_DIR / "ubfc_combined_window_results.csv"


def read_number(row, key):
    value = row.get(key, "")
    if value is None or not str(value).strip():
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def load_recording(name, candidate_paths):
    path = next(
        (candidate for candidate in candidate_paths
         if candidate.is_file()),
        None,
    )

    if path is None:
        print(f"WARNING: No results CSV found for {name}")
        return []

    records = []

    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            reference = read_number(row, "reference_bpm")
            estimate = read_number(row, "estimated_bpm")
            status = (row.get("status") or "").strip().lower()

            if reference is None:
                continue

            valid = status == "valid" and estimate is not None

            records.append({
                "recording": name,
                "start_seconds": row.get("start_seconds", ""),
                "end_seconds": row.get("end_seconds", ""),
                "reference_bpm": reference,
                "estimated_bpm": estimate if valid else "",
                "absolute_error_bpm": (
                    abs(estimate - reference) if valid else ""
                ),
                "confidence": row.get("confidence", ""),
                "status": "valid" if valid else status,
            })

    print(f"Loaded {len(records)} reference windows from {path.name}")
    return records


def summarize(name, records):
    valid = [
        row for row in records
        if row["status"] == "valid"
        and row["estimated_bpm"] != ""
    ]

    if not records:
        print(f"\n{name}: no evaluable windows")
        return

    rate = 100 * len(valid) / len(records)

    print(f"\n{name}")
    print(f"Windows with reference HR: {len(records)}")
    print(f"Valid BPM estimates:       {len(valid)}")
    print(f"Valid measurement rate:    {rate:.2f}%")

    if not valid:
        print("No valid estimates; error metrics unavailable.")
        return

    errors = [
        float(row["estimated_bpm"]) - float(row["reference_bpm"])
        for row in valid
    ]
    absolute_errors = [abs(error) for error in errors]
    percentages = [
        abs(error) / float(row["reference_bpm"]) * 100
        for error, row in zip(errors, valid)
        if float(row["reference_bpm"]) != 0
    ]

    mae = sum(absolute_errors) / len(absolute_errors)
    rmse = math.sqrt(sum(error ** 2 for error in errors) / len(errors))
    mape = sum(percentages) / len(percentages) if percentages else float("nan")

    print(f"MAE:                      {mae:.2f} BPM")
    print(f"RMSE:                     {rmse:.2f} BPM")
    print(f"MAPE:                     {mape:.2f}%")


def main():
    all_records = []

    for name, candidate_paths in INPUTS:
        records = load_recording(name, candidate_paths)
        summarize(name, records)
        all_records.extend(records)

    if not all_records:
        raise SystemExit(
            "No evaluation results were loaded. Check the CSV paths."
        )

    summarize("COMBINED RESULTS", all_records)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "recording",
        "start_seconds",
        "end_seconds",
        "reference_bpm",
        "estimated_bpm",
        "absolute_error_bpm",
        "confidence",
        "status",
    ]

    with OUTPUT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nCombined window results saved to:\n{OUTPUT_CSV}")


if __name__ == "__main__":
    main()