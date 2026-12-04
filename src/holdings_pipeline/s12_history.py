"""Summarize quarterly S12 holdings and data checks over the paper's sample."""

import json
import sys
from pathlib import Path

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import config

YEARS = range(config("START_DATE").year, config("END_DATE").year + 1)
QUARTERS = [f"{y}Q{q}" for y in YEARS for q in range(1, 5)]
CHECKS = (
    "nonempty",
    "unique_fund_firm",
    "unique_fund_security",
    "positive_finite_values",
    "portfolio_weights_sum_to_one",
    "aggregation_preserves_value",
    "investor_coverage",
    "firm_coverage",
    "filter_rows_nonincreasing",
    "quarter_keys_are_quarter_end_dates",
    "reports_within_five_days_of_quarter_end",
    "vintage_not_before_report",
    "firm_ownership_at_most_one",
    "annual_rows_match_wrds_count",
    "quarter_rows_match_wrds_count",
)
OUTPUT_FILES = ("quarterly_coverage.csv", "validation_by_quarter.csv", "exceptions.csv")


def quarter_result(quarter, holdings_path, report_path):
    """Reconcile the reported coverage counts with the written holdings table."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checks = report["checks"]
    if report["quarter"] != quarter or checks.keys() != set(CHECKS):
        raise ValueError(f"{quarter}: wrong quarter or unexpected validation checks")
    failed = [k for k in CHECKS if not checks[k]["passed"]]
    if set(failed) - {"firm_ownership_at_most_one"}:
        raise ValueError(f"{quarter}: failed structural checks: {failed}")
    status = "passed_with_warnings" if failed else "passed"
    s = report["summary"]
    holdings_totals = (
        pl.scan_parquet(holdings_path)
        .select(
            pl.len(),
            pl.col("investor_id").n_unique(),
            pl.col("permco").n_unique(),
            pl.col("permco").filter(pl.col("ownership_flag")).n_unique().alias("flags"),
            pl.col("dollar_holding").sum().alias("holdings_usd"),
        )
        .collect()
        .row(0)
    )
    actual = holdings_totals[:4]
    expected = (
        s["final_fund_firm_positions"],
        s["final_funds"],
        s["final_firms"],
        s["firms_with_s12_ownership_above_100pct"],
    )
    if (
        actual != expected
        or report["status"] != status
        or bool(actual[3]) != bool(failed)
    ):
        raise ValueError(
            f"{quarter}: inconsistent holdings counts or validation status"
        )
    positions, funds, firms, flags = actual
    coverage = {
        "quarter": quarter,
        "name_source": s.get("name_source", "crspm.msenames"),
        **(
            {"selected_candidate_rows": s["selected_quarter_rows"]}
            if "selected_quarter_rows" in s
            else {"raw_rows": s["raw_quarter_rows_all_vintages"]}
        ),
        "funds": funds,
        "firms": firms,
        "fund_firm_positions": positions,
        "holdings_usd": round(holdings_totals[4], 2),
        **(
            {"candidate_match_pct": round(100 * s["candidate_match_rate"], 2)}
            if "candidate_match_rate" in s
            else {"cusip_match_pct": round(100 * s["cusip_match_rate"], 2)}
        ),
        "checks_passed": len(checks) - len(failed),
        "checks_run": len(checks),
        "ownership_flags": flags,
        "max_ownership_pct": round(100 * s["max_firm_s12_ownership"], 2),
        "off_quarter_end_funds": s["non_quarter_end_report_funds_retained"],
        "later_vintage_funds": s["first_vintage_after_quarter_funds_retained"],
        "status": status,
    }
    return coverage, {k: "Flag" if k in failed else "Pass" for k in CHECKS}


def summarize():
    """Reconcile every quarter and its documented mapping source."""
    from holdings_pipeline.pull_crsp import MAPPINGS, mapping_for_year
    from holdings_pipeline.s12_extract import COVERAGE, missing_sources

    bounds = json.loads(COVERAGE.read_text())
    data = Path(config("DATA_DIR")) / "clean/s12"
    output = Path(config("OUTPUT_DIR"))
    coverage, exceptions, matrix = [], [], {}
    for q in QUARTERS:
        missing = missing_sources(q, bounds)
        if missing:
            raise ValueError(f"{q}: missing coverage in {missing}")
        path = output / "s12" / q / "validation.json"
        row, matrix[q] = quarter_result(q, data / q / "holdings_s12.parquet", path)
        expected_source = MAPPINGS[mapping_for_year(int(q[:4]))][0]
        if row["name_source"] != expected_source:
            raise ValueError(
                f"{q}: expected {expected_source}, got {row['name_source']}"
            )
        coverage.append(row)
        flagged = json.loads(path.read_text(encoding="utf-8"))["diagnostics"][
            "ownership_companies"
        ]
        if len(flagged) != row["ownership_flags"]:
            raise ValueError(f"{q}: ownership exception count mismatch")
        for company in flagged:
            exceptions.append(
                {
                    "quarter": q,
                    "exception": "ownership_above_one",
                    "source": row["name_source"],
                    "permco": company["permco"],
                    "name": company["name"],
                    "ownership_pct": 100 * company["ownership_total_s12"],
                    "funds": company["n_investors"],
                }
            )
    dest = output / "s12_history"
    dest.mkdir(parents=True, exist_ok=True)
    frames = [
        pd.DataFrame(coverage),
        pd.DataFrame(matrix).rename_axis("check").reset_index(),
        pd.DataFrame(
            exceptions,
            columns=[
                "quarter",
                "exception",
                "source",
                "permco",
                "name",
                "ownership_pct",
                "funds",
            ],
        ),
    ]
    for name, frame in zip(OUTPUT_FILES, frames):
        path = dest / name
        tmp = path.with_suffix(".csv.part")
        frame.convert_dtypes().to_csv(tmp, index=False)
        tmp.replace(path)


if __name__ == "__main__":
    summarize()
