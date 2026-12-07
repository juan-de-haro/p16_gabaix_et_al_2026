# Notebooks

This folder holds the source of every ChartBook notebook of the project. A
notebook is written as a Python script in
[jupytext percent format](https://jupytext.readthedocs.io/en/latest/formats-scripts.html),
not as an `.ipynb`: it diffs and reviews like code, and the pipeline runs it to
produce the notebook with its outputs.

| | Where |
|---|---|
| Source (edit this) | `src/notebooks/NN_name.ipynb.py` |
| Executed notebook and its HTML (generated) | `_output/notebooks/NN_name.ipynb`, `_output/notebooks/NN_name.html` |

## How a notebook is built

`uv run doit run_notebooks` (also part of `chartbook run`) takes every
`*.ipynb.py` in this folder and, for each:

1. converts it to `src/notebooks/NN_name.ipynb` (jupytext);
2. runs it, from `src/notebooks/`, with `src/` on the Python path;
3. exports it to `_output/notebooks/NN_name.html`;
4. moves the executed `.ipynb` to `_output/notebooks/`.

The `.ipynb` in this folder only exists during the build and is ignored by
Git. A notebook runs again when its source or one of its declared inputs
changes (see step 2 below).

The separate [2022 snapshot preview](../../design/site_audit_2022/README.md)
executes the same notebook sources without reading the private Figure 7
inputs. Notebooks 02 and 03 label this mode and skip the corresponding
calculations and output checks. A regular research build retains those checks.

```bash
uv run doit run_notebooks                                        # every notebook
uv run doit run_notebooks:02_umap_cohere_embeddings.ipynb.py     # one notebook
open _output/notebooks/02_umap_cohere_embeddings.html            # look at it
```

## Adding a notebook

1. **Create `NN_name.ipynb.py` here.** `NN` is the next free number; `name` is
   short, lower case, with underscores. There is no list to register it in:
   every file in this folder is built.
2. **Declare its inputs** in `NOTEBOOK_DEPS` in `dodo.py`, under its file
   name: the data files and the modules it reads. Without them, the notebook
   does not run again when the data change.
3. **Declare it in `chartbook.toml`:**

   ```toml
   [notebooks.NN_name]
   name = "Title shown on the site"
   description = "One or two sentences: what the notebook shows and why."
   path = "_output/notebooks/NN_name.ipynb"
   ```

4. **Build and check:** `uv run doit run_notebooks:NN_name.ipynb.py`, then
   `uv run chartbook run --check`.

## Writing the script

Start from this header, then alternate markdown and code cells:

```python
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # NN. Title
#
# What the notebook shows, and the question it answers.

# %%
"""Compare replicated estimates with the results in the paper."""

from IPython.display import HTML, display

from settings import PAPER_CROSS_SECTION_QUARTER

# After constructing a Plotly figure named fig:
# display(HTML(fig.to_html(full_html=False, include_plotlyjs=True)))
```

A markdown cell starts with `# %% [markdown]`, and each of its lines with
`# ` (a bare `#` for a blank line). A code cell starts with `# %%`.

Rules:

- **Import the project's code as usual**, for example
  `from benchmarks.relative_valuation import run_relative_valuation as rv`.
  `src/` is on the path, so never add `sys.path.insert` or use `__file__`:
  neither works in a notebook.
- **Load data the way the pipeline does.** Use the project's loaders, and the
  paths of `settings.config` (`DATA_DIR`, `OUTPUT_DIR`), never a hard-coded
  path. Read another pipeline's data with `chartbook.data.load`.
- **Never call a paid or slow external API in a notebook.** Put the call in a
  script under `src/` with its own doit task, save its result in `_data/`, and
  have the notebook read it. `check_openai_dimensions.py` and notebook 03 are
  the example. If the call is a one-off check, keep its task out of
  `default_tasks` and do not list its files in `NOTEBOOK_DEPS`: doit would run
  the task to build the notebook. Put a function in `NOTEBOOK_STATE` instead
  (the notebook runs again when its value changes), and have the notebook
  skip that part, saying how to run the task, when the files are missing.
- **Make it reproducible:** fix every seed. Where the notebook recomputes a
  result of the pipeline, `assert` that it matches the saved one, so the
  notebook stops if the two ever diverge.
- **Keep the build short:** a few minutes at most. Parallelise heavy loops
  (`joblib`), and leave long estimations to the pipeline.
- **Lint:** the pre-commit hook runs `ruff check .` and `ruff format --check .`
  on the whole repository, including files not yet added to Git. Run
  `uv run ruff format src/notebooks/` before committing. Long lines are
  allowed in notebooks (markdown tables cannot wrap); everything else applies.
- **Plotly** for interactive figures. Display the embedded HTML directly as
  in the example above. It works offline without loading a static renderer.
  Every trace, coordinate and hover field can be read in the downloaded
  notebook. Aggregate licensed data before creating traces and omit firm
  names and identifiers from hidden fields such as `customdata`.
- **Tables** can render natively. End a cell with the aggregate DataFrame
  or call `display(df)`; inspect its index as well as its columns.
- **No defensive code:** assume the declared inputs exist; doit builds them
  first.
- **Write nothing outside `_output/notebooks/`**, which doit fills. A table or
  figure that other code or the report needs belongs in a pipeline script, not
  a notebook.
- **Say what the outputs show.** Each figure or table gets a markdown cell
  that states its conclusion with the numbers, and the notebook ends with a
  short conclusion. If a result can change when the inputs change, say so,
  or compute the sentence from the data.

The notebooks already here are examples: `01_example_notebook_interactive` is
the smallest, and `02_umap_cohere_embeddings` and
`03_openai_embedding_dimensions` show the full pattern (project loaders,
`NOTEBOOK_DEPS`, checks against the saved results, interactive figures).
