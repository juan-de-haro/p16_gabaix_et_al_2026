"""Generate report counts from the committed S12 validation archive."""

import argparse
import csv
from pathlib import Path


def render(path):
    with Path(path).open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    quarters = [row["quarter"] for row in rows]
    expected = [
        f"{year}Q{quarter}" for year in range(2002, 2026) for quarter in range(1, 5)
    ]
    if quarters != expected:
        raise ValueError(
            "S12 archive must contain each quarter from 2002Q1 to 2025Q4 once"
        )
    if any(
        int(row[key])
        for row in rows
        for key in (
            "pytest_failed",
            "pytest_errors",
            "pytest_skipped",
            "pytest_missing",
            "added_flags",
            "cleared_flags",
        )
    ):
        raise ValueError(
            "S12 validation archive contains incomplete or changed results"
        )
    if any(int(row["pytest_passed"]) != 15 for row in rows):
        raise ValueError("S12 archive must report 15 passing checks per quarter")
    current = [row for row in rows if row["quarter"] >= "2005Q1"]
    values = {
        "SOneTwoArchiveQuarters": len(rows),
        "SOneTwoArchivePasses": sum(int(row["pytest_passed"]) for row in rows),
        "SOneTwoArchiveFlags": sum(int(row["observed_flags"]) for row in rows),
        "SOneTwoCurrentQuarters": len(current),
        "SOneTwoCurrentPasses": sum(int(row["pytest_passed"]) for row in current),
        "SOneTwoCurrentFlags": sum(int(row["observed_flags"]) for row in current),
    }
    return "% Generated from the archived quarterly validation results.\n" + "".join(
        f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in values.items()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(args.input), encoding="utf-8")


if __name__ == "__main__":
    main()
