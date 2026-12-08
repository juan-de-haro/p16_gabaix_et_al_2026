"""Run or update the project. This file uses the `doit` Python package. It works
like a Makefile, but is Python-based

"""

#######################################
## Configuration and Helpers for PyDoit
#######################################
## Make sure the src folder is in the path
import sys

sys.path.insert(1, "./src/")

import os
import shutil
from functools import partial
from os import environ
from pathlib import Path

import pandas as pd

from chart_html import write_chart_html
from holdings_pipeline import pull_crsp
from holdings_pipeline import s12_extract as s12_source
from holdings_pipeline.s12_history import OUTPUT_FILES, QUARTERS, YEARS, summarize
from holdings_pipeline.s12_reporter import S12Reporter
from settings import PAPER_CROSS_SECTION_QUARTER, config

DOIT_CONFIG = {
    "backend": "sqlite3",
    "dep_file": "./.doit-db.sqlite",
    "reporter": S12Reporter,
    "default_tasks": [
        "config",
        "s12_preflight",
        "s12",
        "jkp",
        "firm_monthly",
        "preprocess",
        "rs_embeddings",
        "placebo_embeddings",
        "rs_l_embeddings",
        "relative_valuation",
        "return_comovement",
        "managed_portfolio",
        # The data-comparison extension (src/data_comparison/) is left out: it
        # needs S34, which the default run leaves out. Run it by name,
        # `uv run doit data_comparison`.
        "figures",
        "text_embeddings",
        "text_embeddings_k",
        "tables",
        "sample_period_macros",
        "findings_macros",
        "sample_coverage",
        "replication_summary",
        "section_macros",
        "sample_periods_table",
        # The provisional S12/S34 pilot (holdings_provisional,
        # firm_characteristics) is left out. Run it by name.
        "run_notebooks",
        "compile_latex_docs",
        "build_chartbook_site",
        "run_pytest",
    ],
}


BASE_DIR = config("BASE_DIR")
DATA_DIR = config("DATA_DIR")
MANUAL_DATA_DIR = config("MANUAL_DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")
OS_TYPE = config("OS_TYPE")
USER = config("USER")
RV_REPORT_MACROS = (
    OUTPUT_DIR / "figures/figure05_relative_valuation/relative_valuation_macros.tex"
)
RV_FIGURE7_MACROS = (
    OUTPUT_DIR / "figures/figure07_relative_valuation_text/figure7_report_macros.tex"
)

## Helpers for handling Jupyter Notebook tasks
environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
# The notebooks run from src/notebooks/, and import the project's modules
# (settings, embeddings, benchmarks, plots) from src/.
environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (str(Path("./src").resolve()), environ.get("PYTHONPATH")) if p
)


# fmt: off
## Helper functions for automatic execution of Jupyter notebooks
def jupyter_execute_notebook(notebook_path):
    return (
        "jupyter nbconvert --execute --to notebook "
        f"--ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
    )
def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return f"jupyter nbconvert --to html --output-dir={output_dir} {notebook_path}"
def jupyter_to_md(notebook_path, output_dir=OUTPUT_DIR):
    """Requires jupytext"""
    return f"jupytext --to markdown --output-dir={output_dir} {notebook_path}"
def jupyter_clear_output(notebook_path):
    """Clear the output of a notebook"""
    return (
        "jupyter nbconvert --ClearOutputPreprocessor.enabled=True "
        f"--ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
    )
def log_timestamp(label, notebook):
    """Shell command that prints a timestamped progress line to stderr"""
    return (
        'python -c "import sys; from datetime import datetime; '
        f"print(f'{label} {notebook}: {{datetime.now()}}', file=sys.stderr)\" "
    )
# fmt: on


def mv(from_path, to_path):
    """Move a file to a folder"""
    from_path = Path(from_path)
    to_path = Path(to_path)
    to_path.mkdir(parents=True, exist_ok=True)
    if OS_TYPE == "nix":
        command = f"mv {from_path} {to_path}"
    else:
        command = f"move {from_path} {to_path}"
    return command


def copy_file(origin_path, destination_path, mkdir=True):
    """Create a Python action for copying a file."""

    def _copy_file():
        origin = Path(origin_path)
        dest = Path(destination_path)
        if mkdir:
            dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, dest)

    return _copy_file


def chart_html_action(png_path):
    """Python action writing the HTML page of a chart.

    write_chart_html returns the page's Path, which doit does not accept as
    an action's result, so this returns None.
    """
    write_chart_html(png_path)


def cross_section_quarters():
    """The single cross section of each period (PERIODS in settings.py): the
    quarters of the text embeddings, Figures 4, 7, 12 and 13 and Table 2."""
    from settings import PERIODS

    return [spec["cross_section"] for spec in PERIODS.values()]


def cross_section_problem(quarter):
    """Why a cross section cannot be run (it is not in the sample), or None."""
    from holdings_pipeline.pull_s12 import sample_dates

    start, end = sample_dates()
    period = pd.Period(quarter, freq="Q")
    if period.start_time < start or period.end_time.normalize() > end:
        return (
            f"The cross section {quarter} (PERIODS in settings.py) is not in the "
            f"sample period ({start:%Y-%m-%d} to {end:%Y-%m-%d}). Extend "
            "START_DATE and END_DATE in settings.py so that the sample includes it."
        )
    return None


##################################
## Begin rest of PyDoit tasks here
##################################


FROZEN_VALUATION_DIR = OUTPUT_DIR / "figures" / "frozen_valuation_update"
FROZEN_VALUATION_PDF = FROZEN_VALUATION_DIR / "frozen_valuation_update.pdf"
FROZEN_VALUATION_PNG = FROZEN_VALUATION_DIR / "frozen_valuation_update.png"
FROZEN_VALUATION_HTML = FROZEN_VALUATION_DIR / "frozen_valuation_update.html"
FROZEN_VALUATION_MACROS = FROZEN_VALUATION_DIR / "frozen_valuation_macros.tex"


def task_frozen_valuation_figure():
    """Render the fixed-2022Q4 valuation update from the committed aggregates."""
    script = "src/plots/frozen_valuation_update.py"
    summary = "design/frozen_valuation_update/quarterly_results.csv"
    return {
        "actions": [
            [
                sys.executable,
                script,
                "--input",
                summary,
                "--output-dir",
                str(FROZEN_VALUATION_DIR),
            ]
        ],
        "file_dep": [script, summary],
        "targets": [
            FROZEN_VALUATION_PDF,
            FROZEN_VALUATION_PNG,
            FROZEN_VALUATION_HTML,
            FROZEN_VALUATION_MACROS,
        ],
        "clean": True,
    }


def task_config():
    """Create the data and output directories, and a folder per paper figure and table.

    The folders are listed in PAPER_FIGURES and PAPER_TABLES (settings.py). They
    are targets, so the task runs again if any of them is deleted.
    """
    from settings import output_folders

    return {
        "actions": ["python ./src/settings.py"],
        "targets": [DATA_DIR, OUTPUT_DIR, *output_folders()],
        "file_dep": ["./src/settings.py"],
        "clean": [],
    }


S12_SRC = Path("src/holdings_pipeline")
S12_CLEAN_FILES = (
    "holdings_s12",
    "holdings_s12_security",
    "investors_s12",
    "firm_names_s12",
    "filter_log_s12",
    "selected_reports_s12",
)


def task_s12():
    """Build and verify the complete fixed historical sample."""
    return {
        "actions": [summarize],
        "task_dep": ["s12_preflight"] + [f"s12_quarter:{q}" for q in QUARTERS],
        "file_dep": [S12_SRC / "s12_history.py"]
        + [OUTPUT_DIR / "s12" / q / "validation.json" for q in QUARTERS]
        + [DATA_DIR / "clean/s12" / q / "holdings_s12.parquet" for q in QUARTERS],
        "targets": [OUTPUT_DIR / "s12_history" / f for f in OUTPUT_FILES],
    }


def task_s12_legacy_preflight():
    """Check whether the legacy CRSP names cover every requested quarter."""
    return {
        "actions": [(s12_source.require_coverage, [QUARTERS, "msenames"])],
        "task_dep": ["s12_sources"],
    }


def task_s12_sources():
    """Record WRDS date coverage for all S12 and CRSP inputs."""
    return {
        "actions": [s12_source.source_coverage],
        "targets": [s12_source.COVERAGE],
        "file_dep": [S12_SRC / "s12_extract.py"],
        "uptodate": [partial(s12_source.coverage_available, QUARTERS)],
    }


def task_s12_preflight():
    """Stop a full build when a source ends early."""
    return {
        "actions": [(s12_source.require_coverage, [QUARTERS])],
        "task_dep": ["s12_sources"],
    }


def task_s12_year():
    """Cache report headers, selected positions and an independent WRDS receipt."""
    for year in YEARS:
        directory = s12_source.annual_dir(year)
        targets = [
            directory / (name + suffix)
            for name in ("s12type1", "raw_s12_holdings")
            for suffix in (".json", ".parquet")
        ]
        yield {
            "name": str(year),
            "task_dep": ["s12_sources"],
            "file_dep": [S12_SRC / "s12_extract.py", S12_SRC / "pull_s12.py"],
            "uptodate": [partial(s12_source.year_cache_valid, year)],
            "actions": [(s12_source.pull_year, [year])],
            "targets": targets + [directory / "source_row_counts.json"],
        }


def task_crsp():
    """Cache the CRSP name histories and monthly files in DATA_DIR/raw/crsp/.

    Independent of S12: the monthly files run from the first sample year
    through the last year CRSP covers, which includes the later months that
    S12 split factors need. To take newer CRSP data, run `doit forget crsp`.
    """
    from doit.tools import config_changed

    mappings = sorted(pull_crsp.sample_mappings(YEARS[0], YEARS[-1]))
    return {
        "actions": [pull_crsp.pull],
        "file_dep": [S12_SRC / "pull_crsp.py", S12_SRC / "pull_s12.py"],
        "targets": [pull_crsp.names_path(m) for m in mappings] + [pull_crsp.MANIFEST],
        "uptodate": [
            config_changed({"years": list(YEARS)}),
            pull_crsp.files_present,
        ],
    }


def task_s12_quarter():
    """Build a validated fund-company holdings file for a single quarter."""
    for q in QUARTERS:
        year = int(q[:4])
        dest = DATA_DIR / "clean/s12" / q
        report = OUTPUT_DIR / "s12" / q
        raw = s12_source.annual_dir(year)
        yield {
            "name": q,
            "task_dep": [f"s12_year:{year}", "crsp"],
            "actions": [
                [
                    sys.executable,
                    str(S12_SRC / "clean_s12.py"),
                    "--selected-cache",
                    "--quarter",
                    q,
                ]
            ],
            "file_dep": [
                S12_SRC / "clean_s12.py",
                S12_SRC / "s12_extract.py",
                S12_SRC / "pull_crsp.py",
                raw / "raw_s12_holdings.parquet",
                raw / "s12type1.parquet",
                raw / "source_row_counts.json",
                pull_crsp.MANIFEST,
                pull_crsp.names_path(pull_crsp.mapping_for_year(year)),
            ],
            "targets": [dest / (n + ".parquet") for n in S12_CLEAN_FILES]
            + [
                report / "validation.json",
                report / "quality_report.html",
                report / "exceptions/ownership_above_one.parquet",
            ],
        }


def _pipeline_quarter_end():
    """The joint S12/S34/JKP pilot quarter: the paper's cross section (settings.py)."""
    return f"{pd.Period(PAPER_CROSS_SECTION_QUARTER, freq='Q').end_time:%Y-%m-%d}"


def task_s34_pull():
    """Download the raw S34 tables of every sample quarter and the CRSP names (WRDS)."""
    from holdings_pipeline.pull_s34 import (
        NAMES_PATH,
        RAW_TABLES,
        quarter_rdate,
        raw_file,
        sample_quarters,
    )

    script = "src/holdings_pipeline/pull_s34.py"
    yield {
        "name": "names",
        "actions": [[sys.executable, script, "--names"]],
        "file_dep": [script],
        "targets": [NAMES_PATH],
        "clean": [],
    }
    for q in sample_quarters():
        yield {
            "name": q,
            "actions": [[sys.executable, script, "--quarter", q]],
            "file_dep": [script],
            "targets": [raw_file(quarter_rdate(q), table) for table in RAW_TABLES],
            "clean": [],
        }


def task_s34_clean():
    """Clean the raw S34 tables of every sample quarter (no WRDS connection needed)."""
    from holdings_pipeline.clean_s34 import LOG_PATH, quarter_file
    from holdings_pipeline.pull_s34 import (
        NAMES_PATH,
        RAW_TABLES,
        quarter_rdate,
        raw_file,
        sample_quarters,
    )

    script = "src/holdings_pipeline/clean_s34.py"
    logs = []
    for q in sample_quarters():
        rdate = quarter_rdate(q)
        logs.append(quarter_file(rdate, "log"))
        yield {
            "name": q,
            "actions": [[sys.executable, script, "--quarter", q]],
            "file_dep": [
                script,
                "src/holdings_pipeline/pull_s34.py",
                NAMES_PATH,
                *(raw_file(rdate, table) for table in RAW_TABLES),
            ],
            "targets": [
                quarter_file(rdate, kind)
                for kind in ("holdings", "investors", "security", "log")
            ],
            "clean": [],
        }
    # The sample quarters' logs stacked, for the S34 validation tests.
    yield {
        "name": "log",
        "actions": [[sys.executable, script, "--combined-log"]],
        "file_dep": [script, *logs],
        "targets": [LOG_PATH],
        "clean": [],
    }


def task_s34_history():
    """Summarize the clean S34 data of every sample quarter."""
    from holdings_pipeline.clean_s34 import quarter_file
    from holdings_pipeline.pull_s34 import quarter_rdate, sample_quarters
    from holdings_pipeline.s34_history import OUT_DIR, OUTPUT_FILE

    script = "src/holdings_pipeline/s34_history.py"
    inputs = [
        quarter_file(quarter_rdate(q), kind)
        for q in sample_quarters()
        for kind in ("log", "holdings")
    ]
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [script, *inputs],
        "targets": [OUT_DIR / OUTPUT_FILE],
        "clean": True,
        "verbosity": 2,
    }


def task_s12type5():
    """Download the S12 fund-to-manager mapping around the paper's quarter."""
    from doit.tools import config_changed

    from holdings_pipeline.pull_s12type5 import (
        raw_file,
        snapshot_quarters,
        snapshot_window,
    )

    return {
        "actions": [[sys.executable, "src/holdings_pipeline/pull_s12type5.py"]],
        "file_dep": ["src/holdings_pipeline/pull_s12type5.py"],
        "targets": [raw_file(q) for q in snapshot_quarters()],
        "uptodate": [config_changed({"window": snapshot_window()})],
        "clean": True,
        "verbosity": 2,
    }


def task_overlap_audit():
    """Extension: coverage and potential overlap of S12 and S34, quarter by quarter."""
    from data_comparison.overlap_audit import (
        OUT_DIR,
        OUTPUT_FILES,
        QUARTERS,
        input_files,
    )

    script = "src/data_comparison/overlap_audit.py"
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [
            script,
            "src/holdings_pipeline/pull_s12type5.py",
            *(path for q in QUARTERS for path in input_files(q).values()),
        ],
        "targets": [OUT_DIR / name for name in OUTPUT_FILES],
        "clean": True,
        "verbosity": 2,
    }


def task_preprocess_s34():
    """Apply the common sample filters to the clean S34 tables, one quarter each."""
    from holdings_pipeline.preprocess import TABLES
    from holdings_pipeline.preprocess_s34 import OUT_DIR, QUARTERS, input_files

    script = "src/holdings_pipeline/preprocess_s34.py"
    for q in QUARTERS:
        yield {
            "name": q,
            "actions": [[sys.executable, script, "--quarter", q]],
            "file_dep": [
                script,
                "src/holdings_pipeline/preprocess.py",
                *input_files(q).values(),
            ],
            "targets": [OUT_DIR / table / f"{q}.parquet" for table in TABLES],
            "clean": True,
            "verbosity": 2,
        }


def task_sample_comparison():
    """Extension: our S12 and S34 sample rules and counts next to the paper's."""
    from data_comparison.sample_comparison import (
        OUT_DIR,
        OUTPUT_FILES,
        QUARTERS,
        log_files,
    )

    script = "src/data_comparison/sample_comparison.py"
    logs = [
        path
        for q in QUARTERS
        for layers in log_files(q).values()
        for path in layers.values()
    ]
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [script, *logs],
        "targets": [OUT_DIR / name for name in OUTPUT_FILES],
        "clean": True,
        "verbosity": 2,
    }


def task_rs_embeddings_s34():
    """Extension: the RS embeddings of the S34-only sample, one quarter and variant."""
    from data_comparison.s34_embeddings import IN_DIR, MODELS, output_paths
    from holdings_pipeline.preprocess_s34 import QUARTERS

    script = "src/data_comparison/s34_embeddings.py"
    for q in QUARTERS:
        for model in MODELS:
            yield {
                "name": f"{model}:{q}",
                "actions": [[sys.executable, script, "--quarter", q, "--model", model]],
                "file_dep": [
                    script,
                    "src/embeddings/make_rs_embeddings.py",
                    IN_DIR / f"{q}.parquet",
                ],
                "targets": list(output_paths(q, model).values()),
                "clean": True,
            }


def task_source_comparison():
    """Extension: relative valuation with S12-only and S34-only embeddings."""
    from benchmarks.relative_valuation.run_relative_valuation import input_paths
    from data_comparison.source_comparison import (
        OUT_DIR,
        OUTPUT_FILES,
        QUARTERS,
        s34_input_paths,
    )

    script = "src/data_comparison/source_comparison.py"
    code = [
        script,
        "src/data_comparison/s34_embeddings.py",
        "src/benchmarks/relative_valuation/run_relative_valuation.py",
        "src/benchmarks/relative_valuation/compare_embeddings.py",
        "src/benchmarks/relative_valuation/relative_valuation.py",
        "src/embeddings/make_rs_embeddings.py",
    ]
    inputs = []
    for q in QUARTERS:
        s12 = input_paths(q)
        s34 = s34_input_paths(q)
        inputs += [s12["firm_quarterly"], s12["holdings"]]
        inputs += [*s12["embeddings"].values(), *s12["embedding_metadata"].values()]
        inputs += [s34["firm_quarterly"], s34["holdings"]]
        for files in s34["embeddings"].values():
            inputs += [files["asset"], files["metadata"]]
    return {
        "actions": [[sys.executable, script]],
        "file_dep": code + inputs,
        "targets": [OUT_DIR / name for name in OUTPUT_FILES],
        "clean": True,
        "verbosity": 2,
    }


def task_coverage_history():
    """Extension: S12 and S34 coverage over the full history."""
    from doit.tools import config_changed

    from data_comparison.coverage_history import (
        COMPARED,
        OUT_DIR,
        OUTPUT_FILES,
        SOURCES,
        UPDATE,
    )

    script = "src/data_comparison/coverage_history.py"
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [script, *(spec["path"] for spec in SOURCES.values())],
        "targets": [OUT_DIR / name for name in OUTPUT_FILES],
        # The caption names the sample, so a new sample in settings.py reruns it.
        "uptodate": [
            config_changed({"compared": list(COMPARED), "update": list(UPDATE)})
        ],
        "clean": True,
        "verbosity": 2,
    }


def task_data_comparison():
    """Extension only: its outputs, and the team benchmark its validation reads."""
    from holdings_pipeline.preprocess_s34 import QUARTERS

    return {
        "actions": None,
        "task_dep": [
            *(f"relative_valuation:{q}" for q in QUARTERS),
            "s12type5",
            "overlap_audit",
            "preprocess_s34",
            "sample_comparison",
            "rs_embeddings_s34",
            "source_comparison",
            "coverage_history",
        ],
    }


def task_jkp():
    """Pull JKP characteristics for the whole sample and build the firm tables."""
    from doit.tools import config_changed

    from holdings_pipeline.pull_s12 import sample_dates

    # The whole sample (START_DATE to END_DATE), not only its last quarter:
    # preprocessing needs the firm characteristics of every quarter.
    start, end = (str(d.date()) for d in sample_dates())
    raw = [
        DATA_DIR / "raw" / "jkp" / "jkp_raw.parquet",
        DATA_DIR / "raw" / "jkp" / "jkp_full_raw.parquet",
    ]
    yield {
        "name": "pull",
        "doc": "Pull JKP characteristics from WRDS",
        "actions": [
            [sys.executable, "src/holdings_pipeline/pull_jkp.py"],
        ],
        "file_dep": [
            "src/holdings_pipeline/pull_jkp.py",
            "src/settings.py",
            MANUAL_DATA_DIR / "jkp_153_characteristics.csv",
        ],
        "targets": raw,
        "uptodate": [config_changed({"start": start, "end": end})],
        "clean": [],
    }
    yield {
        "name": "clean",
        "doc": "Build firm_quarterly_jkp and firm_quarterly_jkp_full",
        "actions": [[sys.executable, "src/holdings_pipeline/clean_jkp.py"]],
        "file_dep": raw
        + [
            "src/holdings_pipeline/clean_jkp.py",
            "src/holdings_pipeline/pull_jkp.py",
            "src/settings.py",
        ],
        "task_dep": ["jkp:pull"],
        "targets": [
            DATA_DIR / "clean" / "jkp" / "firm_quarterly_jkp.parquet",
            DATA_DIR / "clean" / "jkp" / "firm_quarterly_jkp_full.parquet",
            DATA_DIR / "clean" / "jkp" / "filter_log_jkp.parquet",
        ],
        "clean": [],
    }


def task_firm_monthly():
    """Build firm_monthly, the monthly return and market cap of every CRSP firm.

    Layer 2: reads the raw CRSP monthly files of the sample years
    (_data/raw/crsp/msf_v2/<year>.parquet, task_crsp) and writes
    _data/clean/crsp/firm_monthly.parquet, which the return comovement
    benchmark reads.
    """
    from doit.tools import config_changed

    from holdings_pipeline.clean_firm_monthly import OUT_PATH, sample_years

    script = "src/holdings_pipeline/clean_firm_monthly.py"
    years = list(sample_years())
    return {
        "actions": [[sys.executable, script]],
        "task_dep": ["crsp"],
        "file_dep": [pull_crsp.monthly_path(y) for y in years]
        + [script, "src/holdings_pipeline/clean_s12.py"],
        "targets": [OUT_PATH],
        "uptodate": [config_changed({"years": years})],
        "clean": [],
    }


def task_preprocess():
    """Apply the common sample filters to the clean tables, one quarter at a time.

    Reads the clean S12 tables of each quarter and the JKP firm tables, and
    writes the aligned tables of design/03_preprocessing.md to
    _data/preprocessed/<table>/YYYYQn.parquet.
    """
    from holdings_pipeline.preprocess import TABLES
    from holdings_pipeline.pull_s12 import sample_dates

    start, end = sample_dates()
    jkp = [
        DATA_DIR / "clean" / "jkp" / "firm_quarterly_jkp.parquet",
        DATA_DIR / "clean" / "jkp" / "firm_quarterly_jkp_full.parquet",
    ]
    # Every quarter of the sample: task_s12_quarter builds the clean S12 tables
    # of each one, so the quarters do not depend on which files already exist.
    for period in pd.period_range(start, end, freq="Q"):
        if period.start_time < start or period.end_time.normalize() > end:
            continue
        q = str(period)
        clean = DATA_DIR / "clean" / "s12" / q
        inputs = [
            clean / f"{name}_s12.parquet"
            for name in ("holdings", "investors", "firm_names")
        ]
        yield {
            "name": q,
            "doc": f"Apply the common sample filters to {q}",
            "actions": [
                [sys.executable, "src/holdings_pipeline/preprocess.py", "--quarter", q]
            ],
            "file_dep": inputs + jkp + ["src/holdings_pipeline/preprocess.py"],
            "targets": [
                DATA_DIR / "preprocessed" / table / f"{q}.parquet" for table in TABLES
            ],
            "clean": [],
        }


def task_rs_embeddings():
    """Estimate the PCA recommender system embeddings, one quarter and variant each.

    Reads _data/preprocessed/holdings/YYYYQn.parquet and writes the asset,
    investor and components tables of design/04_models_and_benchmarks.md to
    _data/embeddings/{model}/<table>/YYYYQn.parquet.
    """
    from embeddings.make_rs_embeddings import METADATA, MODELS, TABLES

    script = "src/embeddings/make_rs_embeddings.py"
    # Same quarters as task_preprocess: every quarter of the sample.
    quarters = [task["name"] for task in task_preprocess()]
    for q in quarters:
        holdings = Path(DATA_DIR) / "preprocessed" / "holdings" / f"{q}.parquet"
        for model in MODELS:
            out = Path(DATA_DIR) / "embeddings" / model
            yield {
                "name": f"{model}:{q}",
                "doc": f"Estimate {model} embeddings for {q}",
                "actions": [[sys.executable, script, "--quarter", q, "--model", model]],
                "file_dep": [holdings, script],
                "targets": [out / table / f"{q}.parquet" for table in TABLES]
                + [out / METADATA / f"{q}.json"],
                "clean": [],
            }


def task_rs_l_embeddings():
    """Estimate the RS-L recommender system embeddings, one quarter and dimension each.

    Reads _data/preprocessed/holdings/YYYYQn.parquet and writes the asset and
    investor tables of design/04_application_inputs.md to
    _data/embeddings/rs_l_k{K}/<table>/YYYYQn.parquet, one model per K because
    RS-L is not nested in K. Each run already uses every core (numba), so run
    the subtasks one at a time: about 20 s (K = 4) to 90 s (K = 10) a quarter.
    """
    from embeddings.make_rs_l_embeddings import DIMENSIONS, METADATA, TABLES, model_name

    script = "src/embeddings/make_rs_l_embeddings.py"
    # It imports the shared steps (centered log holdings, RS-L-0 PCA) from here.
    shared = "src/embeddings/make_rs_embeddings.py"
    # Same quarters as task_preprocess, like task_rs_embeddings.
    quarters = [task["name"] for task in task_preprocess()]
    for q in quarters:
        holdings = Path(DATA_DIR) / "preprocessed" / "holdings" / f"{q}.parquet"
        for k in DIMENSIONS:
            out = Path(DATA_DIR) / "embeddings" / model_name(k)
            yield {
                "name": f"k{k}:{q}",
                "doc": f"Estimate RS-L embeddings with K = {k} for {q}",
                "actions": [
                    [sys.executable, script, "--quarter", q, "--dimensions", str(k)]
                ],
                "file_dep": [holdings, script, shared],
                "targets": [out / table / f"{q}.parquet" for table in TABLES]
                + [out / METADATA / f"{q}.json"],
                "clean": [],
            }


def task_placebo_embeddings():
    """Draw the placebo asset embeddings (random N(0, 1)), one quarter each.

    Reads the firms of _data/preprocessed/holdings/YYYYQn.parquet and writes
    _data/embeddings/placebo/{asset,metadata}/YYYYQn.*. Root seed 32800.
    """
    from embeddings.make_placebo_embeddings import METADATA, MODEL, TABLES

    script = "src/embeddings/make_placebo_embeddings.py"
    # Same quarters as task_preprocess, like task_rs_embeddings.
    quarters = [task["name"] for task in task_preprocess()]
    out = Path(DATA_DIR) / "embeddings" / MODEL
    for q in quarters:
        holdings = Path(DATA_DIR) / "preprocessed" / "holdings" / f"{q}.parquet"
        yield {
            "name": q,
            "doc": f"Draw the placebo embeddings for {q}",
            "actions": [[sys.executable, script, "--quarter", q]],
            "file_dep": [holdings, script],
            "targets": [out / table / f"{q}.parquet" for table in TABLES]
            + [out / METADATA / f"{q}.json"],
            "clean": [],
        }


def task_return_comovement():
    """Run the return comovement benchmark (Figures 9-11), one return quarter each.

    Subtask return_comovement:<t> explains the monthly returns of quarter t
    (firm_monthly) by the asset embeddings and characteristics of t - 1, for
    every t with t - 1 and t in one period of the report (benchmark_quarters:
    2005Q2-2022Q4 and 2023Q2-2025Q4); return_comovement:summary pools them,
    one window per period. Writes _data/benchmarks/return_comovement/<table>/<t>.* and
    summary/* (see src/benchmarks/return_comovement.py). RS-L and Word2Vec are
    scored only where their embeddings are saved.
    """
    from doit.exceptions import TaskFailed

    from benchmarks.return_comovement import (
        METADATA,
        OUT_DIR,
        PER_K,
        SUMMARY_TABLES,
        TABLES,
        benchmark_quarters,
        input_paths,
        output_path,
        summary_path,
    )

    script = "src/benchmarks/return_comovement.py"
    quarters = benchmark_quarters()
    for q in quarters:
        inputs = input_paths(q, DATA_DIR)
        # The per-K models (RS-L, Word2Vec) are optional: depend on their files
        # only where they exist, so the task runs without them.
        embeddings = [
            path
            for (model, _), path in inputs["embeddings"].items()
            if model not in PER_K or Path(path).exists()
        ]
        yield {
            "name": q,
            "doc": f"Return comovement benchmark, returns {q}",
            "actions": [[sys.executable, script, "--quarter", q]],
            "task_dep": ["firm_monthly"],
            "file_dep": [
                inputs["firm_monthly"],
                inputs["firm_quarterly"],
                inputs["holdings"],
                inputs["investors"],
            ]
            + embeddings
            + [p.parent.parent / "metadata" / (p.stem + ".json") for p in embeddings]
            + [script],
            "targets": [output_path(table, q) for table in TABLES]
            + [OUT_DIR / METADATA / f"{q}.json"],
            "clean": [],
        }
    if quarters:
        summary = [[sys.executable, script, "--summary", "--quarters", *quarters]]
    else:
        # Fail when run, not when dodo.py loads, so other tasks still work.
        problem = (
            "The sample has no return quarter: the return comovement benchmark "
            "needs two consecutive quarters (t - 1 and t) of one period (PERIODS) "
            "inside START_DATE to END_DATE in settings.py."
        )
        summary = [lambda problem=problem: TaskFailed(problem)]
    yield {
        "name": "summary",
        "doc": "Return comovement benchmark, pooled over the quarters (Figure 9)",
        "actions": summary,
        "file_dep": [
            output_path(table, q)
            for q in quarters
            for table in ("monthly", "bootstrap")
        ]
        + [script],
        "targets": [summary_path(table) for table in SUMMARY_TABLES]
        + [OUT_DIR / "summary" / "metadata.json"],
        "clean": [],
    }


def figure_targets(name):
    """The files of a figure: <name>.{png,pdf,csv,html} in its folder.

    The script writes the first three; task_figures then writes <name>.html,
    the PNG in a page, which is the chart chartbook.toml declares (ChartBook
    shows a chart as HTML).
    """
    return [
        Path(OUTPUT_DIR) / "figures" / name / f"{name}.{ext}"
        for ext in ("png", "pdf", "csv", "html")
    ]


def legacy_outputs_match(snapshot, destination, names):
    """Rerun the installer when an installed artifact changes or disappears."""
    import hashlib

    def digest(path):
        return hashlib.sha256(path.read_bytes()).digest()

    return all(
        (snapshot / name).is_file()
        and (destination / name).is_file()
        and digest(snapshot / name) == digest(destination / name)
        for name in names
    )


def legacy_valuation_snapshot():
    """Return a content-addressed opt-in snapshot, or None in normal mode."""
    import hashlib

    raw = environ.get("P16_LEGACY_FIGURES_DIR")
    if not raw:
        return None
    source = Path(raw).expanduser().resolve()
    output = Path(OUTPUT_DIR).resolve()
    if output == source or source in output.parents:
        raise ValueError("OUTPUT_DIR must be outside P16_LEGACY_FIGURES_DIR")
    summary = source / "_data/benchmarks/relative_valuation/summary"
    names = (
        "figure05_relative_valuation",
        "figure06_relative_valuation_emb_plus_chars",
    )
    inputs = [summary / "results.parquet", summary / "metadata.json"]
    inputs += [
        source / "_output/figures" / name / f"{name}.{ext}"
        for name in names
        for ext in ("csv", "pdf", "png")
    ]
    scripts = [
        Path("src/benchmarks/relative_valuation/convert_legacy_report.py"),
        Path("src/benchmarks/relative_valuation/report_macros.py"),
        Path("src/chart_html.py"),
    ]
    digest = hashlib.sha256()
    for path in inputs + scripts:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return (
        source,
        output / "historical_valuation_snapshots" / digest.hexdigest(),
        inputs + scripts,
    )


def task_legacy_valuation_snapshot():
    """Convert the explicitly selected historical snapshot, without changing it."""
    snapshot = legacy_valuation_snapshot()
    if snapshot is None:
        return
    source, dest, inputs = snapshot
    names = (
        "figure05_relative_valuation",
        "figure06_relative_valuation_emb_plus_chars",
    )
    targets = [dest / target.name for name in names for target in figure_targets(name)]
    targets += [
        dest / name
        for name in (
            "results.parquet",
            "metadata.json",
            "relative_valuation_macros.tex",
            "conversion_receipt.json",
        )
    ]
    yield {
        "name": "convert",
        "actions": [
            [
                sys.executable,
                "src/benchmarks/relative_valuation/convert_legacy_report.py",
                "--source",
                str(source),
                "--destination",
                str(dest),
            ]
        ],
        "file_dep": inputs,
        "targets": targets,
        "clean": [],
    }


def task_figures():
    """Plot the figures of the paper, one subtask per figure and period.

    Each subtask is named after its folder in _output/figures/: the
    replication's after the figure (figures:figure03_rs_variance_explained),
    the update's with "_update" added (figures:figure03_rs_variance_explained_update),
    and runs the figure's script with --period (PERIODS in settings.py). After
    the script, it writes <name>.html, the PNG in a page (src/chart_html.py).
    """
    from benchmarks.managed_portfolio import output_path as mp_output_path
    from benchmarks.relative_valuation.run_relative_valuation import (
        metadata_path as rv_metadata_path,
    )
    from benchmarks.relative_valuation.run_relative_valuation import (
        output_path as rv_output_path,
    )
    from benchmarks.relative_valuation.run_relative_valuation import (
        summary_metadata_path as rv_summary_metadata_path,
    )
    from benchmarks.relative_valuation.run_relative_valuation import (
        summary_path as rv_summary_path,
    )
    from benchmarks.relative_valuation.run_relative_valuation import text_stem
    from benchmarks.return_comovement import summary_path as rc_summary_path
    from plots import (
        plot_figure3,
        plot_figure4,
        plot_figure5,
        plot_figure6,
        plot_figure7,
        plot_figure9,
        plot_figure10,
        plot_figure11,
        plot_figure12,
        plot_figure13,
    )
    from settings import PERIODS, in_period, output_name

    # Every figure draws with the colours and helpers of src/plots/style.py.
    STYLE = "src/plots/style.py"
    # The bar logic of Figures 5-7.
    RV_BARS = "src/plots/relative_valuation_bars.py"
    data = Path(DATA_DIR)
    # The components tables estimated by task_rs_embeddings (Figure 3).
    components = [
        target
        for task in task_rs_embeddings()
        for target in task["targets"]
        if target.parent.name == "components"
    ]

    def script(module):
        return f"src/plots/{module.__name__.split('.')[-1]}.py"

    snapshot = legacy_valuation_snapshot()
    for period, spec in PERIODS.items():
        # The single cross section of the period: Figures 4, 7, 12 and 13.
        q = spec["cross_section"]
        # The inputs of each figure in the period, beyond its script and STYLE.
        inputs = {
            # Figure 3: holdings variance explained by the RS embeddings,
            # averaged over the quarters of the period.
            plot_figure3: [c for c in components if in_period(c.stem, period)],
            # Figure 4: holdings, JKP characteristics and text embeddings
            # explained by one another, in the cross section.
            plot_figure4: [
                data / "preprocessed" / "holdings" / f"{q}.parquet",
                data / "preprocessed" / "firm_quarterly_jkp_full" / f"{q}.parquet",
                *(
                    data / "embeddings" / model / "asset" / f"{q}.parquet"
                    for model in (
                        plot_figure4.HOLDINGS_MODEL,
                        "placebo",
                        "cohere",
                        "openai",
                    )
                ),
                "src/embeddings/pca.py",
            ],
            # Figures 5 and 6: the relative valuation summary (the window of
            # the period) and its metadata, which lists the results left out.
            plot_figure5: [
                rv_summary_path("results"),
                rv_summary_metadata_path(),
                RV_BARS,
            ],
            plot_figure6: [
                rv_summary_path("results"),
                rv_summary_metadata_path(),
                RV_BARS,
                script(plot_figure5),  # imports its style and loader
            ],
            # Figure 7: the text-based run of relative valuation in the cross
            # section, and its metadata.
            plot_figure7: [
                rv_output_path("results", text_stem(q)),
                rv_metadata_path(text_stem(q)),
                RV_BARS,
                script(plot_figure5),  # imports its bars and labels
            ],
            # Figures 9-11: the return comovement summary (the window of the
            # period).
            plot_figure9: [rc_summary_path("results")],
            plot_figure10: [rc_summary_path("results"), script(plot_figure9)],
            plot_figure11: [rc_summary_path("results"), script(plot_figure9)],
            # Figures 12 and 13: the managed portfolio results of the cross
            # section.
            plot_figure12: [mp_output_path("results", q)],
            plot_figure13: [mp_output_path("results", q), script(plot_figure12)],
        }
        for module, file_dep in inputs.items():
            name = output_name(module.OUT_NAME, period)
            if (
                snapshot is not None
                and period == "replication"
                and module in (plot_figure5, plot_figure6)
            ):
                _, dest, _ = snapshot
                targets = figure_targets(name)
                files = [target.name for target in targets]
                installer = (
                    "src/benchmarks/relative_valuation/install_legacy_snapshot.py"
                )
                yield {
                    "name": name,
                    "doc": f"Install verified historical snapshot for {name}",
                    "actions": [
                        [
                            sys.executable,
                            installer,
                            "--snapshot",
                            str(dest),
                            "--destination",
                            str(Path(OUTPUT_DIR) / "figures" / name),
                            *files,
                        ]
                    ],
                    "file_dep": [*(dest / file for file in files), installer],
                    "targets": targets,
                    "uptodate": [
                        partial(
                            legacy_outputs_match,
                            dest,
                            Path(OUTPUT_DIR) / "figures" / name,
                            files,
                        )
                    ],
                    "clean": [],
                }
                continue
            yield {
                "name": name,
                "doc": f"{module.__doc__.splitlines()[0]} ({period})",
                "actions": [
                    [sys.executable, script(module), "--period", period],
                    (chart_html_action, [figure_targets(name)[0]]),
                ],
                "file_dep": file_dep + [script(module), STYLE, "src/chart_html.py"],
                "targets": figure_targets(name),
                "clean": True,
            }


def task_text_embeddings():
    """Download the OpenAI and Cohere embeddings of the firm names, 2022Q4 and 2025Q4.

    One subtask per provider and quarter, each provider with its own script, so
    they can run in parallel: `uv run doit -n 2 -P thread text_embeddings`. Reads
    _data/preprocessed/firm_names/YYYYQn.parquet and writes
    _data/embeddings/{openai,cohere}/{asset,metadata}/YYYYQn.*.

    Only the cross section of each period (PERIODS in settings.py): the text
    embeddings are current snapshots, and the paper uses them in 2022Q4 only
    (Section 5.2); the update uses them in 2025Q4. A subtask fails with a
    clear message if that quarter is not in the sample period, or if its key
    (OPENAI_API_KEY, COHERE_API_KEY) is not in .env.

    The saved embeddings are never replaced on their own: if the firm names
    change, a subtask stops with a message instead of downloading them again
    (keep_saved in text_embeddings.py; --refresh on the script replaces them
    on purpose).

    The OpenAI dimension check of notebook 03 is a separate task, not run by
    default: task_openai_dimension_check.
    """
    from doit.exceptions import TaskFailed

    from embeddings.text_embeddings import METADATA, TABLES

    shared = "src/embeddings/text_embeddings.py"
    providers = (
        ("openai", "src/embeddings/make_openai_embeddings.py"),
        ("cohere", "src/embeddings/make_cohere_embeddings.py"),
    )
    for quarter in cross_section_quarters():
        names = Path(DATA_DIR) / "preprocessed" / "firm_names" / f"{quarter}.parquet"
        problem = cross_section_problem(quarter)
        for model, script in providers:
            out = Path(DATA_DIR) / "embeddings" / model
            task = {
                "name": f"{model}:{quarter}",
                "doc": f"Download {model} embeddings of the firm names for {quarter}",
                "actions": [[sys.executable, script, "--quarter", quarter]],
                "file_dep": [names, script, shared],
                "targets": [out / table / f"{quarter}.parquet" for table in TABLES]
                + [out / METADATA / f"{quarter}.json"],
                "clean": [],
            }
            if problem:
                # Fail when run, not when dodo.py loads, so other tasks still work.
                task["actions"] = [lambda problem=problem: TaskFailed(problem)]
                task["file_dep"] = []
            yield task


def task_text_embeddings_k():
    """Reduce the text embeddings to K = 4 and 10 dimensions (Figure 7), each period.

    One subtask per reduced model, K and quarter,
    text_embeddings_k:<source>:<method>_k<K>:<quarter>
    (text_embeddings_k:cohere:umap_k4:2022Q4): OpenAI by its first K dimensions at
    unit length, Cohere by UMAP, and each by its first K principal components
    (diagnostics). No API call: reads the saved embeddings of
    task_text_embeddings and _data/preprocessed/firm_names/YYYYQn.parquet, and
    writes them next to the full-size vectors, in the folder of their source:
    _data/embeddings/cohere/{umap,pca}_k{4,10}/ and
    _data/embeddings/openai/{truncate,pca}_k{4,10}/, each with
    {asset,metadata}/YYYYQn.* (src/embeddings/make_text_embeddings_k.py).
    The relative valuation benchmark reads them (relative_valuation:text:<quarter>).

    Only the cross section of each period, the quarters of the text embeddings.
    """
    from embeddings.make_text_embeddings_k import (
        DIMENSIONS,
        REDUCTIONS,
        model_name,
        names_path,
        output_paths,
        source_paths,
    )

    script = "src/embeddings/make_text_embeddings_k.py"
    code = [
        script,
        "src/embeddings/text_embeddings.py",
        "src/embeddings/pca.py",
        "src/embeddings/make_rs_embeddings.py",
    ]
    for quarter in cross_section_quarters():
        sources = source_paths(quarter, DATA_DIR)
        for k, (name, (source, _)) in (
            (k, reduction) for k in DIMENSIONS for reduction in REDUCTIONS.items()
        ):
            outputs = output_paths(name, k, quarter, DATA_DIR)
            yield {
                "name": f"{model_name(name, k).replace('/', ':')}:{quarter}",
                "doc": f"Reduce the {source} embeddings to {model_name(name, k)}, "
                f"{quarter}",
                "actions": [
                    [
                        sys.executable,
                        script,
                        "--quarter",
                        quarter,
                        "--model",
                        name,
                        "--dimensions",
                        str(k),
                    ]
                ],
                "file_dep": [
                    sources[source]["asset"],
                    sources[source]["metadata"],
                    names_path(quarter, DATA_DIR),
                ]
                + code,
                "targets": list(outputs.values()),
                "clean": True,
            }


def task_openai_dimension_check():
    """Ask OpenAI for the firm names at 4 and 10 dimensions, 2022Q4. Opt-in.

    Not in default_tasks: run it by name, `uv run doit openai_dimension_check`.
    A one-off check for notebook 03, which shows that Figure 7's truncation of
    the saved 3,072-dimensional vectors equals the API's `dimensions` option
    (the paper's download). Not an input of any benchmark, and it never
    touches the saved embeddings of task_text_embeddings: it writes
    _data/embeddings/openai_dimension_check/YYYYQn/.

    Needs OPENAI_API_KEY in .env. Three requests of every firm name (at 3,072,
    4 and 10 dimensions): about 40,000 tokens, well under a cent, and about
    four minutes at the Free tier limits. The API is called only if its files
    are missing or the firm names changed (src/embeddings/check_openai_dimensions.py).

    Notebook 03 reads its files if they exist; without them, it skips the
    comparison with the API and says how to run this task.
    """
    from embeddings.check_openai_dimensions import output_paths
    from settings import PAPER_CROSS_SECTION_QUARTER as quarter

    names = Path(DATA_DIR) / "preprocessed" / "firm_names" / f"{quarter}.parquet"
    script = "src/embeddings/check_openai_dimensions.py"
    tables, meta_path = output_paths(quarter)
    return {
        "actions": [[sys.executable, script, "--quarter", quarter]],
        "file_dep": [
            names,
            script,
            "src/embeddings/text_embeddings.py",
            "src/embeddings/make_openai_embeddings.py",
        ],
        "targets": [*tables.values(), meta_path],
        "clean": [],
    }


def task_managed_portfolio():
    """Run the managed portfolio benchmark (Figures 12 and 13), 2022Q4 and 2025Q4.

    One subtask per period, in its cross section (PERIODS in settings.py): the
    paper reports the benchmark for 2022Q4 only; the update, for 2025Q4.
    Reads the preprocessed holdings and firm characteristics and the placebo
    embeddings; re-estimates the RS embeddings on the training investors
    itself. Writes
    _data/benchmarks/managed_portfolio/<table>/YYYYQn.* (see
    src/benchmarks/managed_portfolio.py). Fails with a clear message if the
    quarter is not in the sample period.
    """
    from doit.exceptions import TaskFailed

    from benchmarks.managed_portfolio import (
        METADATA,
        OUT_DIR,
        RS_VARIANTS,
        TABLES,
        audit_path,
        input_paths,
        output_path,
    )

    script = "src/benchmarks/managed_portfolio.py"
    # Its functions are imported: build_matrix and pca_embeddings estimate the
    # RS embeddings. RS-L joins once its module is on this branch.
    code = [script, "src/embeddings/make_rs_embeddings.py"]
    rs_l = Path("src/embeddings/make_rs_l_embeddings.py")
    if rs_l.exists():
        code.append(rs_l)
    for quarter in cross_section_quarters():
        inputs = input_paths(quarter, DATA_DIR)
        task = {
            "name": quarter,
            "doc": f"Managed portfolio benchmark for {quarter}",
            "actions": [[sys.executable, script, "--quarter", quarter]],
            "file_dep": list(inputs.values()) + code,
            "targets": [output_path(table, quarter) for table in TABLES]
            + [audit_path(model, quarter) for model in RS_VARIANTS]
            + [OUT_DIR / METADATA / f"{quarter}.json"],
            "clean": [],
        }
        problem = cross_section_problem(quarter)
        if problem:
            # Fail when run, not when dodo.py loads, so other tasks still work.
            task["actions"] = [lambda problem=problem: TaskFailed(problem)]
            task["file_dep"] = []
        yield task


def task_tables():
    """Make the tables of the paper, one subtask per table and period.

    Each subtask is named after its folder in _output/tables/ (such as
    tables:table02_openai_nearest_firms, and tables:table02_openai_nearest_firms_update
    for the update) and writes its files there.
    """
    from embeddings import make_table2
    from settings import PERIODS, output_name

    # Table 2: the ten closest firms to Apple, Citigroup and Walmart, by their
    # OpenAI embeddings written by task_text_embeddings, in the cross section of
    # the period.
    script = "src/embeddings/make_table2.py"
    for period, spec in PERIODS.items():
        quarter = spec["cross_section"]
        name = output_name(make_table2.OUT_NAME, period)
        stem = Path(OUTPUT_DIR) / "tables" / name / name
        yield {
            "name": name,
            "doc": "Table 2: the ten closest firms by their OpenAI embeddings "
            f"({period})",
            "actions": [[sys.executable, script, "--period", period]],
            "file_dep": [
                Path(DATA_DIR)
                / "embeddings"
                / "openai"
                / "asset"
                / f"{quarter}.parquet",
                Path(DATA_DIR) / "preprocessed" / "firm_names" / f"{quarter}.parquet",
                script,
            ],
            "targets": [Path(f"{stem}.csv"), Path(f"{stem}.tex")],
            "clean": True,
        }


def task_holdings_provisional():
    """Combine date-valid S12/S34 firm holdings without economic deduplication."""
    from doit.tools import config_changed

    quarter = str(pd.Period(_pipeline_quarter_end(), freq="Q"))
    return {
        "actions": [
            [
                sys.executable,
                "src/holdings_pipeline/integrate_holdings.py",
                "--quarter",
                quarter,
            ]
        ],
        "file_dep": [
            DATA_DIR / "clean" / "s12" / quarter / "holdings_s12.parquet",
            DATA_DIR / "clean" / "s12" / quarter / "filter_log_s12.parquet",
            DATA_DIR / "clean" / "s12" / quarter / "holdings_s12_security.parquet",
            DATA_DIR / "clean" / "s34" / quarter / "holdings_s34.parquet",
            DATA_DIR / "clean" / "s34" / quarter / "filter_log_s34.parquet",
            DATA_DIR / "clean" / "s34" / quarter / "holdings_s34_security.parquet",
            "src/holdings_pipeline/integrate_holdings.py",
        ],
        "task_dep": [f"s12_quarter:{quarter}", "s34_clean"],
        "targets": [
            DATA_DIR / "clean" / "combined" / quarter / "holdings_provisional.parquet",
            OUTPUT_DIR / "combined" / quarter / "matching_audit.json",
            OUTPUT_DIR / "combined" / quarter / "link_conflicts.parquet",
        ],
        "uptodate": [config_changed({"quarter": quarter})],
        "clean": [],
    }


def task_firm_characteristics():
    """Build CRSP-authoritative Q4 characteristics for matched holdings firms."""
    from doit.tools import config_changed

    period = pd.Period(_pipeline_quarter_end(), freq="Q")
    quarter = str(period)
    return {
        "actions": [
            [
                sys.executable,
                "src/holdings_pipeline/build_q4_firm_characteristics.py",
                "--quarter",
                quarter,
            ]
        ],
        "file_dep": [
            DATA_DIR / "clean" / "combined" / quarter / "holdings_provisional.parquet",
            DATA_DIR / "raw" / "jkp" / "jkp_raw.parquet",
            pull_crsp.monthly_path(period.year),
            "src/holdings_pipeline/build_q4_firm_characteristics.py",
            "src/holdings_pipeline/clean_s12.py",
        ],
        "task_dep": ["holdings_provisional", "jkp:pull"],
        "targets": [
            DATA_DIR
            / "clean"
            / "firm_characteristics"
            / quarter
            / "firm_quarterly_provisional.parquet",
            OUTPUT_DIR / "firm_characteristics" / quarter / "firm_coverage.parquet",
            OUTPUT_DIR / "firm_characteristics" / quarter / "coverage_audit.json",
        ],
        "uptodate": [config_changed({"quarter": quarter})],
        "clean": [],
    }


def task_relative_valuation():
    """Run the relative valuation benchmark (Figures 5-7), one quarter each.

    Subtask relative_valuation:<q> explains the valuation residual of quarter q
    (firm_quarterly) by the asset embeddings of q, for every quarter of the
    sample (2005Q1-2025Q4);
    relative_valuation:summary pools them, one window per period;
    relative_valuation:text:<q> scores the text-based embeddings in the cross
    section q of each period, 2022Q4 and 2025Q4 (Figure 7 and its update). Writes
    _data/benchmarks/relative_valuation/<table>/<q>.* and summary/* (see
    src/benchmarks/relative_valuation/run_relative_valuation.py).

    RS-L and Word2Vec are scored where their estimates are saved. They are not
    file_dep, so this task never runs their estimation (it takes hours); a
    quarter is run again when one of its estimates appears, changes or goes.
    """
    import hashlib

    from doit.exceptions import TaskFailed
    from doit.tools import config_changed

    from benchmarks.relative_valuation.run_relative_valuation import (
        METADATA,
        OUT_DIR,
        SUMMARY_TABLES,
        TABLES,
        input_paths,
        output_path,
        sample_quarters,
        saved_per_k,
        summary_path,
    )

    def saved_estimates(q):
        # The per-K estimates of quarter q that are saved, by the hash of their
        # metadata (which records the hash of the asset file): cheap to read
        # each time dodo.py loads, and it changes with every new estimate.
        return config_changed(
            {
                name: hashlib.sha256(files[METADATA].read_bytes()).hexdigest()
                if files[METADATA].exists()
                else None
                for name, files in saved_per_k(q, DATA_DIR).items()
            }
        )

    folder = "src/benchmarks/relative_valuation"
    script = f"{folder}/run_relative_valuation.py"
    # The scoring modules it runs, and make_rs_embeddings.py, whose
    # file_sha256 and git_state it imports.
    code = [
        script,
        f"{folder}/compare_embeddings.py",
        f"{folder}/relative_valuation.py",
        "src/embeddings/make_rs_embeddings.py",
    ]
    quarters = sample_quarters()
    for q in quarters:
        inputs = input_paths(q, DATA_DIR)
        yield {
            "name": q,
            "doc": f"Relative valuation benchmark, {q}",
            "actions": [[sys.executable, script, "--quarter", q]],
            "file_dep": [inputs["firm_quarterly"], inputs["holdings"]]
            + list(inputs["embeddings"].values())
            + list(inputs["embedding_metadata"].values())
            + code,
            "uptodate": [saved_estimates(q)],
            "targets": [output_path(table, q) for table in TABLES]
            + [OUT_DIR / METADATA / f"{q}.json"],
            "clean": [],
        }
    if quarters:
        summary = [[sys.executable, script, "--summary", "--quarters", *quarters]]
    else:
        # Fail when run, not when dodo.py loads, so other tasks still work.
        problem = (
            "The sample has no quarter: the relative valuation benchmark needs "
            "a whole quarter inside START_DATE to END_DATE in settings.py."
        )
        summary = [lambda problem=problem: TaskFailed(problem)]
    # The text-based embeddings of Figure 7, in the cross section of each period
    # only (the quarters of task_text_embeddings), with the RS variants: the
    # models reduced to K by task_text_embeddings_k.
    from benchmarks.relative_valuation.run_relative_valuation import (
        check_text_quarter,
        text_input_paths,
        text_names_path,
        text_quarter,
        text_source_paths,
        text_stem,
    )
    from settings import PERIODS

    for period in PERIODS:
        q = text_quarter(period)
        try:
            check_text_quarter(q, quarters)
            text_action = [sys.executable, script, "--text", "--period", period]
        except ValueError as error:
            # Fail when run, not when dodo.py loads, so other tasks still work.
            text_action = lambda problem=str(error): TaskFailed(problem)  # noqa: E731
        inputs = input_paths(q, DATA_DIR)
        yield {
            "name": f"text:{q}",
            "doc": f"Relative valuation benchmark, text-based embeddings, {q} "
            "(Figure 7)",
            "actions": [text_action],
            "file_dep": [inputs["firm_quarterly"], inputs["holdings"]]
            + list(inputs["embeddings"].values())
            + list(inputs["embedding_metadata"].values())
            + [
                path
                for files in text_input_paths(q, DATA_DIR).values()
                for path in files.values()
            ]
            # The firm names and the full-size text embeddings the reduced
            # models must come from (load_text checks them), text_embeddings.py,
            # whose names_sha256 it uses, and make_text_embeddings_k.py, whose
            # paths and model names it imports.
            + [text_names_path(q, DATA_DIR)]
            + [files["asset"] for files in text_source_paths(q, DATA_DIR).values()]
            + code
            + [
                "src/embeddings/text_embeddings.py",
                "src/embeddings/make_text_embeddings_k.py",
            ],
            "uptodate": [saved_estimates(q)],
            "targets": [output_path(table, text_stem(q)) for table in TABLES]
            + [OUT_DIR / METADATA / f"{text_stem(q)}.json"],
            "clean": [],
        }
    yield {
        "name": "summary",
        "doc": "Relative valuation benchmark, pooled over the quarters, one window "
        "per period (Figures 5 and 6)",
        "actions": summary,
        "file_dep": [output_path("results", q) for q in quarters] + [script],
        "targets": [summary_path(table) for table in SUMMARY_TABLES]
        + [OUT_DIR / "summary" / "metadata.json"],
        "clean": [],
    }


# The extension's outputs that notebook 08 reads (_data_comparison_notebook_state).
DATA_COMPARISON_NOTEBOOK_OUTPUTS = (
    "sample_rules.parquet",
    "sample_counts.parquet",
    "overlap_audit.parquet",
    "source_comparison.parquet",
    "source_comparison_summary.parquet",
)


def _data_comparison_notebook_deps():
    """Inputs of the notebook on the data-comparison extension (08): its code and
    the committed history tables. The extension's outputs are not file_deps (see
    _data_comparison_notebook_state)."""
    from data_comparison import coverage_history

    return [spec["path"] for spec in coverage_history.SOURCES.values()] + [
        "src/data_comparison/coverage_history.py",
        "src/data_comparison/overlap_audit.py",
        "src/data_comparison/source_comparison.py",
    ]


def _data_comparison_notebook_state():
    """The extension's outputs, for notebook 08's `uptodate`.

    Not file_deps: they are targets of the extension's tasks, which pull and
    clean S34 and are not in the default run, so doit would run them to build
    the notebook. With config_changed, the notebook runs again when the
    extension is run or its outputs are deleted, and never triggers it. Without
    the outputs, the notebook skips the sections that read them.
    """
    import hashlib

    from data_comparison.source_comparison import OUT_DIR

    return {
        name: (
            hashlib.sha256((OUT_DIR / name).read_bytes()).hexdigest()
            if (OUT_DIR / name).exists()
            else "missing"
        )
        for name in DATA_COMPARISON_NOTEBOOK_OUTPUTS
    }


def _text_notebook_deps(model):
    """Inputs of the notebooks on the Figure 7 text reductions (02, 03)."""
    from benchmarks.relative_valuation.run_relative_valuation import (
        OUT_DIR as RV_DIR,
    )
    from benchmarks.relative_valuation.run_relative_valuation import (
        text_names_path,
        text_source_paths,
        text_stem,
    )
    from settings import PAPER_CROSS_SECTION_QUARTER as q

    stem = text_stem(q)
    return [
        # The text run's results and split change with any of its inputs.
        RV_DIR / "results" / f"{stem}.parquet",
        RV_DIR / "split" / f"{stem}.parquet",
        text_names_path(q),
        # The full-size vectors and their metadata, which load_sources of
        # make_text_embeddings_k.py checks against the firm names with
        # text_embeddings.py.
        text_source_paths(q)[model]["asset"],
        text_source_paths(q)[model]["metadata"],
        "src/benchmarks/relative_valuation/run_relative_valuation.py",
        "src/benchmarks/relative_valuation/relative_valuation.py",
        "src/embeddings/make_text_embeddings_k.py",
        "src/embeddings/text_embeddings.py",
        "src/embeddings/pca.py",
        "src/plots/plot_figure7.py",
    ]


def _openai_check_state():
    """The saved OpenAI dimension check, for notebook 03's `uptodate`.

    Not a file_dep: its files are targets of task_openai_dimension_check, so
    doit would run that task (and call the API) to build the notebook. With
    config_changed, the notebook runs again when the check is run or deleted,
    and never triggers it.
    """
    from embeddings.check_openai_dimensions import output_paths
    from settings import PAPER_CROSS_SECTION_QUARTER as q

    _, meta_path = output_paths(q)
    return meta_path.read_text() if meta_path.exists() else "missing"


# Notebooks: the source of each is a jupytext file in src/notebooks/
# (NN_name.ipynb.py), and run_notebooks writes the executed notebook and its
# HTML to _output/notebooks/ (NN_name.ipynb, NN_name.html). Every source in
# the folder is built. Declare the .ipynb in chartbook.toml as
# [notebooks.NN_name], path = "_output/notebooks/NN_name.ipynb".
NOTEBOOKS_SRC_DIR = Path("./src/notebooks")
NOTEBOOKS_OUTPUT_DIR = OUTPUT_DIR / "notebooks"

# The inputs each notebook reads, by source file name, so it runs again when
# they change. A notebook not listed here depends on its source only.
NOTEBOOK_DEPS = {
    "02_umap_cohere_embeddings.ipynb.py": _text_notebook_deps("cohere")
    + [
        "src/benchmarks/relative_valuation/cohere_reductions.py",
        "src/plots/text_reduction_figures.py",
    ],
    "03_openai_embedding_dimensions.ipynb.py": _text_notebook_deps("openai")
    + [
        "src/embeddings/check_openai_dimensions.py",
        "src/benchmarks/relative_valuation/openai_reductions.py",
        "src/benchmarks/relative_valuation/cohere_reductions.py",
        "src/plots/text_reduction_figures.py",
    ],
    "06_validate_s12.ipynb.py": [
        "src/settings.py",
        "design/s12_history/pytest_validation/quarterly_results.csv",
        "design/s12_history/five_day/quarterly_comparison.csv",
        "design/s12_history/quarterly_coverage.csv",
    ],
    "07_validate_s34.ipynb.py": _data_comparison_notebook_deps()
    + ["src/data_comparison/sample_comparison.py"],
    "08_data_comparison.ipynb.py": _data_comparison_notebook_deps(),
}

# Inputs that must not be file_deps (see _openai_check_state): the notebook
# runs again when the value changes.
NOTEBOOK_STATE = {
    "03_openai_embedding_dimensions.ipynb.py": _openai_check_state,
    "07_validate_s34.ipynb.py": _data_comparison_notebook_state,
    "08_data_comparison.ipynb.py": _data_comparison_notebook_state,
}

notebook_tasks = {
    path.name: {
        "path": path,
        "file_dep": NOTEBOOK_DEPS.get(path.name, []),
        "targets": [],
        "state": NOTEBOOK_STATE.get(path.name),
    }
    for path in sorted(NOTEBOOKS_SRC_DIR.glob("*.ipynb.py"))
}
_unknown = (set(NOTEBOOK_DEPS) | set(NOTEBOOK_STATE)) - set(notebook_tasks)
assert not _unknown, f"NOTEBOOK_DEPS: not in {NOTEBOOKS_SRC_DIR}: {_unknown}"


# fmt: off
def task_run_notebooks():
    """Preps the notebooks for presentation format.
    Execute notebooks if the script version of it has been changed.
    """
    from doit.tools import config_changed

    for notebook in notebook_tasks.keys():
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix("")  # strips .py, leaves .ipynb
        notebook_name = notebook_path.stem  # e.g. "06_validate_s12"
        state = notebook_tasks[notebook]["state"]
        yield {
            "name": notebook,
            "actions": [
                log_timestamp("Start", notebook),
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path, NOTEBOOKS_OUTPUT_DIR),
                mv(notebook_path, NOTEBOOKS_OUTPUT_DIR),
                log_timestamp("End", notebook),
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                NOTEBOOKS_OUTPUT_DIR / f"{notebook_name}.ipynb",
                NOTEBOOKS_OUTPUT_DIR / f"{notebook_name}.html",
                *notebook_tasks[notebook]["targets"],
            ],
            "uptodate": [config_changed(state())] if state else [],
            "clean": True,
        }
# fmt: on

###############################################################
## Task below is for LaTeX compilation
###############################################################


def task_relative_valuation_macros():
    """Generate checked numerical macros for the relative valuation report."""
    snapshot = legacy_valuation_snapshot()
    if snapshot is not None:
        _, dest, _ = snapshot
        installer = "src/benchmarks/relative_valuation/install_legacy_snapshot.py"
        name = "relative_valuation_macros.tex"
        return {
            "actions": [
                [
                    sys.executable,
                    installer,
                    "--snapshot",
                    str(dest),
                    "--destination",
                    str(RV_REPORT_MACROS.parent),
                    name,
                ]
            ],
            "file_dep": [dest / name, installer],
            "targets": [RV_REPORT_MACROS],
            "uptodate": [
                partial(legacy_outputs_match, dest, RV_REPORT_MACROS.parent, [name])
            ],
            "clean": [],
        }
    figure5 = (
        OUTPUT_DIR
        / "figures/figure05_relative_valuation/figure05_relative_valuation.csv"
    )
    figure6 = (
        OUTPUT_DIR
        / "figures/figure06_relative_valuation_emb_plus_chars"
        / "figure06_relative_valuation_emb_plus_chars.csv"
    )
    summary = DATA_DIR / "benchmarks/relative_valuation/summary"
    script = "src/benchmarks/relative_valuation/report_macros.py"
    results, metadata = summary / "results.parquet", summary / "metadata.json"
    return {
        "actions": [
            [
                sys.executable,
                script,
                "--figure5",
                figure5,
                "--figure6",
                figure6,
                "--summary",
                results,
                "--metadata",
                metadata,
                "--output",
                RV_REPORT_MACROS,
            ]
        ],
        "file_dep": [figure5, figure6, results, metadata, script],
        "targets": [RV_REPORT_MACROS],
        "clean": True,
    }


def task_figure7_report_macros():
    """Generate Figure 7 macros after checking the saved split and scores."""
    base = DATA_DIR / "benchmarks/relative_valuation"
    figure = (
        OUTPUT_DIR
        / "figures/figure07_relative_valuation_text"
        / "figure07_relative_valuation_text.csv"
    )
    script = "src/benchmarks/relative_valuation/figure7_report_macros.py"
    paths = {
        kind: base / kind / f"text_2022Q4.{ext}"
        for kind, ext in (
            ("results", "parquet"),
            ("split", "parquet"),
            ("predictions", "parquet"),
            ("metadata", "json"),
        )
    }
    args = [sys.executable, script, "--figure", figure]
    for kind, path in paths.items():
        args.extend([f"--{kind}", path])
    args.extend(["--output", RV_FIGURE7_MACROS])
    return {
        "actions": [args],
        "file_dep": [figure, *paths.values(), script],
        "targets": [RV_FIGURE7_MACROS],
        "clean": True,
    }


SAMPLE_PERIOD_MACROS = Path(OUTPUT_DIR) / "sample_period_macros.tex"
S12_VALIDATION_MACROS = Path(OUTPUT_DIR) / "s12_validation_macros.tex"


def task_brookfield_validation_report():
    """Write the S12 sensitivity paragraph from the archived quarterly aggregates."""
    script = "src/holdings_pipeline/brookfield_report.py"
    source = Path("design/s12_history/brookfield")
    target = Path(OUTPUT_DIR) / "brookfield_result.tex"
    return {
        "actions": [
            [sys.executable, script, "--source", str(source), "--output", str(target)]
        ],
        "file_dep": [
            script,
            source / "quarterly_scores.csv",
            source / "provenance.json",
        ],
        "targets": [target],
        "clean": True,
    }


def task_s12_validation_report_macros():
    """Summarize the committed S12 validation archive for the report."""
    script = "src/holdings_pipeline/s12_validation_report.py"
    source = "design/s12_history/pytest_validation/quarterly_results.csv"
    return {
        "actions": [
            [
                sys.executable,
                script,
                "--input",
                source,
                "--output",
                str(S12_VALIDATION_MACROS),
            ]
        ],
        "file_dep": [script, source],
        "targets": [S12_VALIDATION_MACROS],
        "clean": True,
    }


def sample_period_macros():
    """The macros of the report's periods, from PERIODS in settings.py."""
    from settings import PERIODS

    def span(quarters):
        first, last = quarters
        return first if first == last else f"{first}--{last}"

    replication, update = PERIODS["replication"], PERIODS["update"]
    macros = {
        "ReplicationPeriod": span(replication["quarters"]),
        "PaperQuarter": replication["cross_section"],
        "UpdatePeriod": span(update["quarters"]),
        "UpdateQuarter": update["cross_section"],
    }
    return (
        "% Written by dodo.py (task_sample_period_macros) from PERIODS in "
        "src/settings.py. Do not edit.\n"
        + "".join(
            f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()
        )
    )


def task_sample_period_macros():
    """Write the macros of the report's periods, _output/sample_period_macros.tex.

    \\ReplicationPeriod, \\PaperQuarter, \\UpdatePeriod and \\UpdateQuarter, from
    PERIODS in settings.py, so the report never types a period by hand.
    """
    from doit.tools import config_changed

    text = sample_period_macros()

    def write():
        SAMPLE_PERIOD_MACROS.parent.mkdir(parents=True, exist_ok=True)
        SAMPLE_PERIOD_MACROS.write_text(text)

    return {
        "actions": [write],
        "targets": [SAMPLE_PERIOD_MACROS],
        "uptodate": [config_changed(text)],
        "clean": True,
    }


def tex_output_path(output):
    """Use TeX-compatible slashes for Windows drives, rejecting shell syntax."""
    import re

    output = str(output).replace("\\", "/")
    if not re.fullmatch(r"(?:[A-Za-z]:)?[\w ./-]+", output):
        raise ValueError("OUTPUT_DIR contains unsupported shell or TeX characters")
    return output


def compile_report(output_dir):
    """Compile against the configured output directory, not a stale default."""
    import subprocess

    output = tex_output_path(Path(output_dir).resolve())
    pretex = rf"\def\PathToOutput{{\detokenize{{{output}}}}}"
    subprocess.run(
        ["latexmk", "-xelatex", "-halt-on-error", "-usepretex=" + pretex, "report.tex"],
        cwd="reports",
        check=True,
    )
    subprocess.run(
        ["latexmk", "-xelatex", "-c", "report.tex"], cwd="reports", check=True
    )


SAMPLE_COVERAGE_DIR = Path(OUTPUT_DIR) / "figures/sample_coverage"
SAMPLE_COVERAGE_MACROS = SAMPLE_COVERAGE_DIR / "sample_coverage_macros.tex"


def task_sample_coverage():
    """Plot post-filter fund, firm and position counts and write the caption macros."""
    import pandas as pd

    from settings import PERIODS

    script = "src/plots/plot_sample_coverage.py"
    logs = [
        DATA_DIR / "preprocessed/filter_log" / f"{q}.parquet"
        for spec in PERIODS.values()
        for q in pd.period_range(*spec["quarters"], freq="Q").astype(str)
    ]
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [script, "src/plots/style.py", *logs],
        "targets": [
            *[
                SAMPLE_COVERAGE_DIR / f"sample_coverage.{e}"
                for e in ("png", "pdf", "csv")
            ],
            SAMPLE_COVERAGE_MACROS,
        ],
        "clean": True,
    }


FINDINGS_MACROS = Path(OUTPUT_DIR) / "findings_macros.tex"


def task_findings_macros():
    """Write the macros of the main findings of the introduction,
    _output/findings_macros.tex, after checking each finding still holds."""
    from settings import PERIODS, output_name

    script = "src/report_findings.py"
    names = [
        "figure03_rs_variance_explained",
        "figure04_variance_explained_chars_text",
        "figure05_relative_valuation",
        "figure06_relative_valuation_emb_plus_chars",
        "figure09_return_comovement",
        "figure10_return_comovement_emb_plus_chars",
        "figure12_managed_portfolio",
    ]
    csvs = [
        OUTPUT_DIR / "figures" / n / f"{n}.csv"
        for period in PERIODS
        for n in (output_name(name, period) for name in names)
    ]
    benchmarks = DATA_DIR / "benchmarks"
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [
            script,
            *csvs,
            benchmarks / "relative_valuation/summary/results.parquet",
            *[
                benchmarks
                / "managed_portfolio/differences"
                / f"{PERIODS[p]['cross_section']}.parquet"
                for p in PERIODS
            ],
        ],
        "targets": [FINDINGS_MACROS],
        "clean": True,
    }


REPLICATION_SUMMARY_DIR = Path(OUTPUT_DIR) / "tables/replication_summary"
REPLICATION_SUMMARY_TARGETS = [
    REPLICATION_SUMMARY_DIR / "replication_summary.tex",
    REPLICATION_SUMMARY_DIR / "replication_summary_macros.tex",
    Path(OUTPUT_DIR) / "tables/update_summary/update_summary.tex",
]


def task_replication_summary():
    """Write the summary tables of the Replication Approach section and their
    macros, from the figures' CSVs and the benchmarks' paired tests."""
    from settings import PAPER_FIGURES, PERIODS, output_name

    script = "src/replication_summary.py"
    csvs = [
        OUTPUT_DIR / "figures" / n / f"{n}.csv"
        for period in PERIODS
        for n in (output_name(name, period) for name in PAPER_FIGURES)
    ]
    benchmarks = DATA_DIR / "benchmarks"
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [
            script,
            *csvs,
            benchmarks / "return_comovement/summary/differences.parquet",
            *[
                benchmarks
                / "managed_portfolio/differences"
                / f"{PERIODS[p]['cross_section']}.parquet"
                for p in PERIODS
            ],
        ],
        "targets": REPLICATION_SUMMARY_TARGETS,
        "clean": True,
    }


SECTION_MACROS = Path(OUTPUT_DIR) / "section_macros.tex"


def task_section_macros():
    """Write the macros of the takeaways and comparisons of the benchmark
    sections, after checking each claim the text makes."""
    script = "src/section_macros.py"
    replication_summary = task_replication_summary()
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [
            script,
            "src/replication_summary.py",
            "src/embeddings/make_table2.py",
            *replication_summary["file_dep"][1:],
            OUTPUT_DIR
            / "tables/table02_openai_nearest_firms/table02_openai_nearest_firms.csv",
        ],
        "targets": [SECTION_MACROS],
        "clean": True,
    }


SAMPLE_PERIODS_TABLE = Path(OUTPUT_DIR) / "tables/sample_periods/sample_periods.tex"


def task_sample_periods_table():
    """Write the table of the quarters behind each output (Sample section)."""
    from settings import PAPER_FIGURES, PERIODS, output_name

    script = "src/sample_periods_table.py"
    csvs = [
        OUTPUT_DIR / "figures" / n / f"{n}.csv"
        for period in PERIODS
        for n in (output_name(name, period) for name in PAPER_FIGURES)
    ]
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [
            script,
            "src/plots/plot_sample_coverage.py",
            *csvs,
            *task_sample_coverage()["file_dep"][2:],
        ],
        "targets": [SAMPLE_PERIODS_TABLE],
        "clean": True,
    }


def task_compile_latex_docs():
    """Compile the project report, reports/report.tex, to a PDF."""
    import hashlib

    from doit.tools import config_changed

    from data_comparison import (
        coverage_history,
        overlap_audit,
        sample_comparison,
        source_comparison,
    )
    from settings import PAPER_FIGURES, PAPER_TABLES, PERIODS, output_name

    # The project report. Its sections are in reports/sections/; it includes
    # every figure and table of the paper, so they are listed here and doit
    # builds them first. A pull request that writes a macro file for the report
    # adds it to this list as well.
    headers = [
        "./reports/my_article_header.sty",
        "./reports/my_common_header.sty",
        "./reports/bibliography.bib",
    ]
    # The extension's tables, figures and captions that sections/data_comparison.tex
    # reads: the .tex and .pdf outputs of its tasks. They are not file_deps: the
    # extension needs S34, which the default run leaves out, so doit would run it
    # to build the report. With config_changed, the report is compiled again when
    # the extension is run or its outputs are deleted, and never triggers it.
    extension = {
        name: (
            hashlib.sha256((module.OUT_DIR / name).read_bytes()).hexdigest()
            if (module.OUT_DIR / name).exists()
            else "missing"
        )
        for module in (
            sample_comparison,
            coverage_history,
            overlap_audit,
            source_comparison,
        )
        for name in module.OUTPUT_FILES
        if name.endswith((".tex", ".pdf"))
    }
    yield {
        "name": "report",
        "actions": [(compile_report, (OUTPUT_DIR,))],
        "file_dep": [
            "./reports/report.tex",
            FROZEN_VALUATION_PDF,
            FROZEN_VALUATION_MACROS,
            *headers,
            *sorted(Path("reports/sections").glob("*.tex")),
            RV_REPORT_MACROS,
            RV_FIGURE7_MACROS,
            SAMPLE_PERIOD_MACROS,
            S12_VALIDATION_MACROS,
            OUTPUT_DIR / "brookfield_result.tex",
            FINDINGS_MACROS,
            SAMPLE_COVERAGE_MACROS,
            SAMPLE_COVERAGE_DIR / "sample_coverage.pdf",
            *REPLICATION_SUMMARY_TARGETS,
            SECTION_MACROS,
            SAMPLE_PERIODS_TABLE,
            *[
                OUTPUT_DIR / kind / n / f"{n}.{ext}"
                for period in PERIODS
                for kind, names, ext in (
                    ("figures", PAPER_FIGURES, "pdf"),
                    ("tables", PAPER_TABLES, "tex"),
                )
                for n in (output_name(name, period) for name in names)
            ],
        ],
        "uptodate": [
            config_changed(
                {"extension": extension, "output_dir": str(OUTPUT_DIR.resolve())}
            )
        ],
        "targets": ["./reports/report.pdf"],
        "clean": True,
    }


sphinx_targets = ["./docs/index.html", "./docs/index.json", "./docs/searchindex.js"]


def task_build_chartbook_site():
    """Render the public catalog again when an approved input changes."""
    import tomllib

    manifest = Path("chartbook.toml")
    with manifest.open("rb") as stream:
        public = tomllib.load(stream)
    # Only concrete public paths are registered. The research inventory and
    # licensed inputs must not be direct inputs to the documentation renderer.
    file_dep = [
        manifest,
        Path("README.md"),
        *sorted(p for p in Path("docs_src").rglob("*") if p.is_file()),
        *(
            Path(entry["path"])
            for kind in ("dataframes", "charts", "notebooks")
            for entry in public.get(kind, {}).values()
        ),
    ]

    return {
        "actions": [
            "chartbook docs build -f",
        ],  # Use docs as build destination
        "targets": sphinx_targets,
        "file_dep": file_dep,
        # Every task that writes an output declared in chartbook.toml: the site
        # checks that they exist, so running this task alone builds them first
        # (the up-to-date ones are skipped).
        "task_dep": [
            "s12",
            "jkp",
            "firm_monthly",
            "preprocess",
            "rs_embeddings",
            "rs_l_embeddings",
            "placebo_embeddings",
            "text_embeddings",
            "relative_valuation",
            "return_comovement",
            "managed_portfolio",
            "figures",
            "tables",
            "run_notebooks",
        ],
        "clean": True,
    }


def task_run_pytest():
    """Run pytest and save results to OUTPUT_DIR"""
    src_py_files = list(Path("./src").rglob("*.py"))
    test_output = OUTPUT_DIR / "pytest_results.xml"

    def run_pytest():
        import subprocess

        result = subprocess.run(
            ["pytest", f"--junitxml={test_output}"],
        )
        if result.returncode != 0:
            # Remove the XML so doit won't consider the target up-to-date
            Path(test_output).unlink(missing_ok=True)
            raise RuntimeError(f"pytest failed with exit code {result.returncode}")

    return {
        "actions": [run_pytest],
        "targets": [test_output],
        "file_dep": src_py_files
        + [DATA_DIR / "clean" / "jkp" / "filter_log_jkp.parquet"],
        "task_dep": ["jkp:clean"],
        "clean": True,
        "verbosity": 2,
    }
