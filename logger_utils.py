"""
Verification measurement logger for Task 14.

Records actual tape-measured distances vs. camera-estimated distances into CSV
and prints a formatted accuracy summary table for documentation and demo review.
"""

import csv
from datetime import datetime
from pathlib import Path

from config import MEASUREMENTS_CSV
from distance_math import compute_error_metrics

CSV_HEADER = [
    "timestamp",
    "mode",
    "object_label",
    "actual_cm",
    "estimated_cm",
    "abs_error_cm",
    "pct_error",
    "pixel_size",
    "focal_length_px",
    "notes",
]


class MeasurementLogger:
    """Appends real-world verification readings to experiments/measurements.csv."""

    def __init__(self, csv_path: Path = MEASUREMENTS_CSV):
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_HEADER)

    def log(
        self,
        mode: str,
        object_label: str,
        actual_cm: float,
        estimated_cm: float,
        pixel_size: float,
        focal_length_px: float,
        notes: str = "",
    ) -> tuple[float, float]:
        """Log a single verification reading and return (abs_error_cm, pct_error)."""
        abs_err, pct_err = compute_error_metrics(actual_cm, estimated_cm)
        row = [
            datetime.now().isoformat(timespec="seconds"),
            mode,
            object_label,
            f"{actual_cm:.1f}",
            f"{estimated_cm:.1f}",
            f"{abs_err:.2f}",
            f"{pct_err:.2f}",
            f"{pixel_size:.1f}",
            f"{focal_length_px:.2f}",
            notes,
        ]
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        return abs_err, pct_err


def print_summary(csv_path: Path = MEASUREMENTS_CSV) -> None:
    """Print a Markdown-ready accuracy table from logged verification rows."""
    if not csv_path.exists():
        print(f"No measurements file found at: {csv_path}")
        return

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("Measurements file exists, but contains no data rows yet.")
        return

    print("| Mode | Object | Actual (cm) | Estimated (cm) | Abs Error (cm) | Error (%) |")
    print("|---|---|---:|---:|---:|---:|")
    pct_errors = []
    for r in rows:
        pct_errors.append(float(r["pct_error"]))
        print(
            f"| {r['mode']} | {r['object_label']} | {r['actual_cm']} | "
            f"{r['estimated_cm']} | {r['abs_error_cm']} | {r['pct_error']}% |"
        )
    mean_err = sum(pct_errors) / len(pct_errors)
    print(f"\nTotal Samples: {len(rows)} | Mean Percentage Error: {mean_err:.2f}%")


if __name__ == "__main__":
    print_summary()
