"""Report raw S12 coverage on full builds, including failed and up-to-date runs."""

import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from doit.reporter import ConsoleReporter

from holdings_pipeline.pull_crsp import MAPPINGS, mapping_for_year
from holdings_pipeline.s12_extract import (
    COVERAGE,
    annual_dir,
    missing_sources,
    verified_year_counts,
)
from holdings_pipeline.s12_history import QUARTERS, YEARS
from settings import config


def position_timestamp(year):
    path = annual_dir(year) / "raw_s12_holdings.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())["downloaded_at_utc"]
    except (ValueError, KeyError):
        return None


def pull_rows(started, failed_years):
    try:
        bounds = json.loads(COVERAGE.read_text())
    except (OSError, ValueError):
        bounds = {}
    rows = []
    for year in YEARS:
        directory = annual_dir(year)
        counts, status, reason = {}, "missing", ""
        if year in failed_years:
            status, reason = "failed", "Annual acquisition failed"
        elif (directory / "source_row_counts.json").exists():
            try:
                counts = verified_year_counts(year, directory, mapping_for_year(year))
                status = (
                    "cached"
                    if started[year] == position_timestamp(year)
                    else "downloaded"
                )
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                counts, status, reason = {}, "failed", str(exc)
        for i in range(1, 5):
            q = f"{year}Q{i}"
            missing = missing_sources(q, bounds)
            rows.append(
                dict(
                    quarter=q,
                    name_source=MAPPINGS[mapping_for_year(year)][0],
                    status="missing" if missing else status,
                    rows=None if missing else counts.get(str(i)),
                    reason=", ".join(missing)
                    if missing
                    else (
                        reason or ("No annual receipt" if status == "missing" else "")
                    ),
                )
            )
    return rows


class S12Reporter(ConsoleReporter):
    def initialize(self, tasks, selected_tasks):
        self.full = any(n in {"s12", "s12_preflight"} for n in selected_tasks)
        if self.full:
            self.started = {y: position_timestamp(y) for y in YEARS}

    def complete_run(self):
        super().complete_run()
        if not getattr(self, "full", False):
            return
        failed_years = {
            int(item["task"].name.split(":")[1])
            for item in self.failures
            if item["task"].name.startswith("s12_year:")
        }
        rows = pull_rows(self.started, failed_years)
        path = Path(config("OUTPUT_DIR")) / "s12/pull_summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=["quarter", "name_source", "status", "rows", "reason"]
            )
            writer.writeheader()
            writer.writerows(rows)
        Path(f.name).replace(path)
        self.write(
            f"\nS12 pull summary ({QUARTERS[0]} to {QUARTERS[-1]})\n"
            "quarter  status       rows\n"
        )
        for row in rows:
            n = row["rows"]
            self.write(
                f"{row['quarter']}   {row['status']:<10} "
                f"{n if n is not None else '-'}  {row['name_source']} {row['reason']}\n"
            )
        tally = Counter(r["status"] for r in rows)
        self.write(
            f"{tally['cached'] + tally['downloaded']}/{len(rows)} quarters available "
            f"({tally['downloaded']} downloaded, {tally['cached']} cached, "
            f"{tally['missing']} missing, {tally['failed']} failed).\n"
        )
