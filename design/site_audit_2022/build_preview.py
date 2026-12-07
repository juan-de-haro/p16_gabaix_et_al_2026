"""Build a local ChartBook preview from the three reviewed 2022 summaries."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import jupytext
import nbformat
import tomlkit

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path("design/site_audit_2022")
SNAPSHOTS = {
    "relative_valuation_results": "relative_valuation/summary/results.parquet",
    "return_comovement_results": "return_comovement/summary/results.parquet",
    "managed_portfolio_results": "managed_portfolio/results/2022Q4.parquet",
}

# Only the isolated preview uses these descriptions. Its two pooled tables
# predate the production catalog's split into replication and update windows.
SNAPSHOT_TEXT = {
    "relative_valuation_results": (
        "Both window labels, paper and sample, use the same four quarters "
        "from 2022Q1 through 2022Q4 in this relative valuation snapshot.",
        """Each `window` contains the same 29 model specifications. Each row gives
the score for one model, specification and dimension. The model uses the
quarter's embeddings to explain valuation residuals on held-out firms.

`rv` is the mean quarterly out-of-sample R² (equation 15). The bounds are
in `first_quarter` and `last_quarter`, and `n_quarters` is four in every row.
`rv_se_quarters` reports the standard error across quarters.""",
    ),
    "return_comovement_results": (
        "Both window labels, paper and sample, use the same nine months of returns "
        "from 2022Q2 through 2022Q4. The score is retrospective because S12 "
        "FDATE does not establish when holdings became public.",
        """Each `window` contains the same 26 model specifications. Each row gives
the score for one model, specification and dimension. Embeddings from the
previous quarter explain monthly returns on held-out firms, so the first
quarter of returns in this snapshot is Q2.

`rc` is the mean monthly out-of-sample R² (equation 17). The bounds in
`first_quarter` and `last_quarter` refer to return quarters. Each row
has three return quarters (`n_quarters`) and nine months (`n_months`).
`rc_se` is the bootstrap standard error across test firms, and `rc_se_months`
reports the standard error across months.

S12 `FDATE` records the database vintage. The one-quarter lag does not
establish that the holdings
were publicly available before the returns were observed.""",
    ),
}


def prepare_project(root, stage):
    """Copy site sources and reviewed files. Leave the live data and outputs alone."""
    manifest = tomlkit.parse((root / "chartbook.toml").read_text(encoding="utf-8"))
    # A temporary directory has no Git remote to identify the project.
    manifest["project"]["id"] = "juan-de-haro/p16_gabaix_et_al_2026"
    manifest["project"]["repo_url"] = (
        "https://github.com/juan-de-haro/p16_gabaix_et_al_2026"
    )
    if set(manifest["dataframes"]) != set(SNAPSHOTS):
        raise ValueError(
            "Review the snapshot list against the current ChartBook catalog"
        )
    for name, rel in SNAPSHOTS.items():
        snapshot = AUDIT / "benchmarks" / rel
        (stage / snapshot).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / snapshot, stage / snapshot)
        entry = manifest["dataframes"][name]
        entry["path"] = snapshot.as_posix()
        if name in SNAPSHOT_TEXT:
            description, details = SNAPSHOT_TEXT[name]
            entry["description"] = description
            entry["docs"] = f"{description}\n\n{details}\n"

    (stage / "chartbook.toml").write_text(tomlkit.dumps(manifest), encoding="utf-8")
    shutil.copyfile(root / "README.md", stage / "README.md")
    shutil.copytree(root / "docs_src/site", stage / "docs_src/site")
    for source in (root / "src").rglob("*.py"):
        dest = stage / source.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    return manifest


def build_preview(root=ROOT):
    output = root / "_output/site_audit_2022/docs"
    with TemporaryDirectory(prefix="p16-preview-") as temp:
        stage = Path(temp)
        manifest = prepare_project(root, stage)
        env = {
            **os.environ,
            "CHARTBOOK_SNAPSHOT_PREVIEW": "1",
            "PYTHONPATH": str(stage / "src"),
            "DATA_DIR": str(stage / "_data"),
            "MANUAL_DATA_DIR": str(stage / "data_manual"),
            "OUTPUT_DIR": str(stage / "_output"),
        }
        # Run the notebook sources directly. The production doit tasks also
        # request the private inputs, which the snapshot preview does not use.
        for spec in manifest["notebooks"].values():
            dest = stage / spec["path"]
            source = stage / "src/notebooks" / (dest.name + ".py")
            dest.parent.mkdir(parents=True, exist_ok=True)
            nbformat.write(jupytext.read(source, fmt="py:percent"), dest)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "nbconvert",
                    "--execute",
                    "--to",
                    "notebook",
                    "--ClearMetadataPreprocessor.enabled=True",
                    "--inplace",
                    str(dest),
                ],
                cwd=stage,
                env=env,
                check=True,
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "chartbook.cli",
                "docs",
                "build",
                "--strict",
                "-f",
                str(output),
            ],
            cwd=stage,
            env=env,
            check=True,
        )
    return output


if __name__ == "__main__":
    print(build_preview() / "index.html")
