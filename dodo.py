"""Run or update the project. This file uses the `doit` Python package. It works
like a Makefile, but is Python-based

"""

#######################################
## Configuration and Helpers for PyDoit
#######################################
## Make sure the src folder is in the path
import sys

sys.path.insert(1, "./src/")

import shutil
from os import environ
from pathlib import Path

import pandas as pd

from settings import config

DOIT_CONFIG = {"backend": "sqlite3", "dep_file": "./.doit-db.sqlite"}


BASE_DIR = config("BASE_DIR")
DATA_DIR = config("DATA_DIR")
MANUAL_DATA_DIR = config("MANUAL_DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")
OS_TYPE = config("OS_TYPE")
USER = config("USER")

## Helpers for handling Jupyter Notebook tasks
environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"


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


##################################
## Begin rest of PyDoit tasks here
##################################


def task_config():
    """Create empty directories for data and output if they don't exist"""
    return {
        "actions": ["python ./src/settings.py"],
        "targets": [DATA_DIR, OUTPUT_DIR],
        "file_dep": ["./src/settings.py"],
        "clean": [],
    }


def task_s12():
    """Download the configured S12 sample, then process its final quarter."""
    from doit.tools import config_changed

    from holdings_pipeline.pull_s12 import raw_directory, sample_dates

    start, end = sample_dates()
    quarter = str(end.to_period("Q"))
    raw = raw_directory(start, end)
    inputs = [
        raw / f"raw_{name}.parquet"
        for name in ("s12_holdings", "crsp_monthly", "crsp_names")
    ]
    manifests = [path.with_suffix(".json") for path in inputs]
    settings = {"start": str(start.date()), "end": str(end.date()), "quarter": quarter}
    yield {
        "name": "pull",
        "doc": "Cache S12 reports and CRSP inputs without cleaning",
        "actions": [[sys.executable, "src/holdings_pipeline/pull_s12.py"]],
        "file_dep": ["src/holdings_pipeline/pull_s12.py", "src/settings.py"],
        "targets": inputs + manifests,
        "uptodate": [config_changed(settings)],
        "clean": [],
    }
    clean_dir = DATA_DIR / "clean" / "s12" / quarter
    report_dir = OUTPUT_DIR / "s12" / quarter
    yield {
        "name": "process",
        "doc": "Clean and validate the S12-only contribution before combined filters",
        "actions": [
            [sys.executable, "src/holdings_pipeline/clean_s12.py", "--quarter", quarter]
        ],
        "file_dep": inputs
        + manifests
        + [
            "src/holdings_pipeline/clean_s12.py",
            "src/holdings_pipeline/pull_s12.py",
            "src/settings.py",
        ],
        "task_dep": ["s12:pull"],
        "targets": [
            clean_dir / f"{name}.parquet"
            for name in (
                "holdings_s12",
                "holdings_s12_security",
                "investors_s12",
                "firm_names_s12",
                "filter_log_s12",
                "selected_reports_s12",
            )
        ]
        + [
            report_dir / "validation.json",
            report_dir / "quality_report.html",
            report_dir / "exceptions" / "ownership_security_review.parquet",
            report_dir / "exceptions" / "ownership_report_dates.parquet",
        ],
        "uptodate": [config_changed(settings)],
        "clean": [],
    }


def _pipeline_quarter_end():
    """Quarter-end date of END_DATE, shared by the S12, S34, and JKP tasks."""
    from holdings_pipeline.pull_s12 import sample_dates

    _, end = sample_dates()
    return end.to_period("Q").end_time.strftime("%Y-%m-%d")


def task_s34_pull():
    """Download the raw S34 tables for the same quarter as the S12 task (WRDS)."""
    from doit.tools import config_changed

    q = _pipeline_quarter_end()
    raw_dir = DATA_DIR / "raw" / "s34" / str(pd.Period(q, freq="Q"))
    return {
        "actions": [
            [
                sys.executable,
                "src/holdings_pipeline/pull_s34.py",
                f"--S34_START={q}",
                f"--S34_END={q}",
            ]
        ],
        "file_dep": ["src/holdings_pipeline/pull_s34.py"],
        "targets": [
            raw_dir / "s34type1.parquet",
            raw_dir / "s34type3.parquet",
            raw_dir / "msf_v2.parquet",
            DATA_DIR / "raw" / "crsp" / "stocknames_v2.parquet",
        ],
        "uptodate": [config_changed({"quarter": q})],
        "clean": [],
    }


def task_s34_clean():
    """Clean the raw S34 tables (no WRDS connection needed)."""
    from doit.tools import config_changed

    q = _pipeline_quarter_end()
    period = str(pd.Period(q, freq="Q"))
    raw_dir = DATA_DIR / "raw" / "s34" / period
    s34_dir = DATA_DIR / "clean" / "s34" / period
    return {
        "actions": [
            [
                sys.executable,
                "src/holdings_pipeline/clean_s34.py",
                f"--S34_START={q}",
                f"--S34_END={q}",
            ]
        ],
        "file_dep": [
            "src/holdings_pipeline/clean_s34.py",
            "src/holdings_pipeline/pull_s34.py",
            raw_dir / "s34type1.parquet",
            raw_dir / "s34type3.parquet",
            raw_dir / "msf_v2.parquet",
            DATA_DIR / "raw" / "crsp" / "stocknames_v2.parquet",
        ],
        "targets": [
            s34_dir / "holdings_s34.parquet",
            s34_dir / "investors_s34.parquet",
            s34_dir / "filter_log_s34.parquet",
            s34_dir / "holdings_s34_security.parquet",
            DATA_DIR / "clean" / "s34" / "filter_log_s34.parquet",
        ],
        "uptodate": [
            config_changed(
                {
                    "quarter": q,
                    "historical_fallback": config(
                        "S34_HISTORICAL_FALLBACK", default="False", cast=str
                    ),
                }
            )
        ],
        "clean": [],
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
            [
                sys.executable,
                "src/holdings_pipeline/pull_jkp.py",
                f"--JKP_START={start}",
                f"--JKP_END={end}",
            ]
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
    # task_s12 builds only the last quarter of the sample for now (issue #15).
    # Earlier quarters are preprocessed only if their clean files already exist,
    # so a fresh checkout does not fail on files no task can build yet.
    last = str(end.to_period("Q"))
    for period in pd.period_range(start, end, freq="Q"):
        if period.start_time < start or period.end_time.normalize() > end:
            continue
        q = str(period)
        clean = DATA_DIR / "clean" / "s12" / q
        inputs = [
            clean / f"{name}_s12.parquet"
            for name in ("holdings", "investors", "firm_names")
        ]
        if q != last and not all(path.exists() for path in inputs):
            continue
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
    investor and components tables of design/04_application_inputs.md to
    _data/embeddings/{model}/<table>/YYYYQn.parquet.
    """
    from embeddings.make_rs_embeddings import METADATA, MODELS, TABLES

    script = "src/embeddings/make_rs_embeddings.py"
    # Same quarters as task_preprocess, so a quarter is embedded only when it
    # can be preprocessed.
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


def task_figure3():
    """Plot Figure 3: holdings variance explained by the RS embeddings.

    Averages the components tables of every quarter estimated by
    task_rs_embeddings and writes _output/figure3_rs_variance_explained.*.
    """
    from embeddings.plot_figure3 import OUT_NAME

    script = "src/embeddings/plot_figure3.py"
    components = [
        target
        for task in task_rs_embeddings()
        for target in task["targets"]
        if target.parent.name == "components"
    ]
    return {
        "actions": [[sys.executable, script]],
        "file_dep": components + [script],
        "targets": [
            Path(OUTPUT_DIR) / f"{OUT_NAME}.{ext}" for ext in ("png", "pdf", "csv")
        ],
        "clean": True,
    }


def task_text_embeddings():
    """Download the OpenAI and Cohere embeddings of the firm names, 2022Q4.

    One subtask per provider, each with its own script, so they can run in
    parallel: `uv run doit -n 2 -P thread text_embeddings`. Reads
    _data/preprocessed/firm_names/YYYYQn.parquet and writes
    _data/embeddings/{openai,cohere}/{asset,metadata}/YYYYQn.*.

    Only PAPER_CROSS_SECTION_QUARTER (settings.py): the text embeddings are
    current snapshots, and the paper uses them in 2022Q4 only (Section 5.2).
    A subtask fails with a clear message if that quarter is not in the sample
    period, or if its key (OPENAI_API_KEY, COHERE_API_KEY) is not in .env.
    """
    from doit.exceptions import TaskFailed

    from embeddings.text_embeddings import METADATA, TABLES
    from holdings_pipeline.pull_s12 import sample_dates
    from settings import PAPER_CROSS_SECTION_QUARTER

    shared = "src/embeddings/text_embeddings.py"
    quarter = PAPER_CROSS_SECTION_QUARTER
    names = Path(DATA_DIR) / "preprocessed" / "firm_names" / f"{quarter}.parquet"
    start, end = sample_dates()
    period = pd.Period(quarter, freq="Q")
    if period.start_time < start or period.end_time.normalize() > end:
        problem = (
            f"PAPER_CROSS_SECTION_QUARTER = {quarter} is not in the sample period "
            f"({start:%Y-%m-%d} to {end:%Y-%m-%d}). Extend START_DATE and END_DATE "
            "in settings.py so that the sample includes it."
        )
    elif quarter not in [task["name"] for task in task_preprocess()]:
        problem = (
            f"PAPER_CROSS_SECTION_QUARTER = {quarter} is in the sample period but "
            "cannot be preprocessed: its clean S12 tables "
            f"(_data/clean/s12/{quarter}/) do not exist, and task_s12 builds only "
            "the last quarter of the sample for now (issue #15)."
        )
    else:
        problem = None
    providers = (
        ("openai", "src/embeddings/make_openai_embeddings.py"),
        ("cohere", "src/embeddings/make_cohere_embeddings.py"),
    )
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


def task_table2():
    """Table 2: the ten closest firms to Apple, Citigroup and Walmart (OpenAI).

    Reads the OpenAI embeddings written by task_text_embeddings and writes
    _output/table2_openai_nearest_firms.{csv,tex}.
    """
    from settings import PAPER_CROSS_SECTION_QUARTER

    script = "src/embeddings/make_table2.py"
    quarter = PAPER_CROSS_SECTION_QUARTER
    stem = Path(OUTPUT_DIR) / "table2_openai_nearest_firms"
    return {
        "actions": [[sys.executable, script]],
        "file_dep": [
            Path(DATA_DIR) / "embeddings" / "openai" / "asset" / f"{quarter}.parquet",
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
        "task_dep": ["s12:process", "s34_clean"],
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

    from holdings_pipeline.pull_s12 import raw_directory, sample_dates

    start, end = sample_dates()
    quarter = str(end.to_period("Q"))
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
            raw_directory(start, end) / "raw_crsp_monthly.parquet",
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
        "uptodate": [
            config_changed(
                {"quarter": quarter, "start": str(start.date()), "end": str(end.date())}
            )
        ],
        "clean": [],
    }


def task_relative_valuation():
    """Run provisional single-quarter relative valuation reference models."""
    from doit.tools import config_changed

    quarter = str(pd.Period(_pipeline_quarter_end(), freq="Q"))
    report = OUTPUT_DIR / "relative_valuation" / quarter
    return {
        "actions": [
            [
                sys.executable,
                "src/valuation/relative_valuation.py",
                "--quarter",
                quarter,
            ]
        ],
        "file_dep": [
            DATA_DIR
            / "clean"
            / "firm_characteristics"
            / quarter
            / "firm_quarterly_provisional.parquet",
            "src/valuation/relative_valuation.py",
        ],
        "task_dep": ["firm_characteristics"],
        "targets": [
            report / "model_metrics.csv",
            report / "firm_predictions.parquet",
            report / "run_metadata.json",
        ],
        "uptodate": [config_changed({"quarter": quarter, "seed": 32800})],
        "clean": [],
    }


def task_summary_stats():
    """Generate summary statistics tables"""
    file_dep = ["./src/example_table.py"]
    file_output = [
        "example_table.tex",
        "pandas_to_latex_simple_table1.tex",
    ]
    targets = [OUTPUT_DIR / file for file in file_output]

    return {
        "actions": [
            "python ./src/example_table.py",
            "python ./src/pandas_to_latex_demo.py",
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }


def task_example_plot():
    """Example plots"""
    file_dep = [Path("./src") / file for file in ["example_plot.py"]]
    file_output = ["example_plot.png"]
    targets = [OUTPUT_DIR / file for file in file_output]

    return {
        "actions": [
            "python ./src/example_plot.py",
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }


notebook_tasks = {
    "01_example_notebook_interactive.ipynb.py": {
        "path": "./src/01_example_notebook_interactive.ipynb.py",
        "file_dep": [],
        "targets": [],
    },
}


# fmt: off
def task_run_notebooks():
    """Preps the notebooks for presentation format.
    Execute notebooks if the script version of it has been changed.
    """
    for notebook in notebook_tasks.keys():
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix("")  # strips .py, leaves .ipynb
        notebook_name = notebook_path.stem  # e.g. "01_example_notebook_interactive"
        yield {
            "name": notebook,
            "actions": [
                log_timestamp("Start", notebook),
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
                log_timestamp("End", notebook),
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                OUTPUT_DIR / f"{notebook_name}.html",
                *notebook_tasks[notebook]["targets"],
            ],
            "clean": True,
        }
# fmt: on

###############################################################
## Task below is for LaTeX compilation
###############################################################


def task_compile_latex_docs():
    """Compile the LaTeX documents to PDFs"""
    file_dep = [
        "./reports/report_example.tex",
        "./reports/my_article_header.sty",
        "./reports/slides_example.tex",
        "./reports/my_beamer_header.sty",
        "./reports/my_common_header.sty",
        "./reports/report_simple_example.tex",
        "./reports/slides_simple_example.tex",
        # Generated inputs. The reports typeset a placeholder for a missing one
        # instead of failing, so list them here to have doit build them first.
        OUTPUT_DIR / "example_plot.png",
        OUTPUT_DIR / "example_table.tex",
        OUTPUT_DIR / "pandas_to_latex_simple_table1.tex",
    ]
    targets = [
        "./reports/report_example.pdf",
        "./reports/slides_example.pdf",
        "./reports/report_simple_example.pdf",
        "./reports/slides_simple_example.pdf",
    ]

    return {
        # For each .tex file: compile, then clean auxiliary files.
        # report_example / slides_example are my custom LaTeX templates;
        # the *_simple_* ones are small adjustments to Overleaf templates.
        "actions": [
            f"latexmk -xelatex -halt-on-error {flag}-cd {tex}"
            for tex in [
                "./reports/report_example.tex",
                "./reports/slides_example.tex",
                "./reports/report_simple_example.tex",
                "./reports/slides_simple_example.tex",
            ]
            for flag in ["", "-c "]
        ],
        "targets": targets,
        "file_dep": file_dep,
        "clean": True,
    }


sphinx_targets = [
    "./docs/index.html",
]


def task_build_chartbook_site():
    """Compile Sphinx Docs"""
    notebook_scripts = [
        Path(notebook_tasks[notebook]["path"]) for notebook in notebook_tasks.keys()
    ]
    file_dep = [
        "./README.md",
        "./chartbook.toml",
        *notebook_scripts,
    ]

    return {
        "actions": [
            "chartbook docs build -f",
        ],  # Use docs as build destination
        "targets": sphinx_targets,
        "file_dep": file_dep,
        "task_dep": [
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
        + [
            DATA_DIR / "clean" / "s34" / "filter_log_s34.parquet",
            DATA_DIR / "clean" / "jkp" / "filter_log_jkp.parquet",
        ],
        "task_dep": ["s34_clean", "jkp:clean"],
        "clean": True,
        "verbosity": 2,
    }
