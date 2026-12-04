"""The figure and table scripts write to the folders that `doit config` creates.

uv run pytest tests/test_output_folders.py
"""

from embeddings import make_table2, plot_figure3
from settings import PAPER_FIGURES, PAPER_TABLES, output_folders


def test_scripts_write_to_listed_folders():
    folders = output_folders()
    assert plot_figure3.OUT_NAME in PAPER_FIGURES
    assert plot_figure3.FIGURE_DIR in folders
    assert make_table2.OUT_NAME in PAPER_TABLES
    assert make_table2.TABLE_DIR in folders


def test_folder_names_are_unique():
    assert len(set(PAPER_FIGURES)) == len(PAPER_FIGURES)
    assert len(set(PAPER_TABLES)) == len(PAPER_TABLES)
