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
# # 02. Reducing the Cohere embeddings with UMAP (Figure 7)
#
# Figure 7 of Gabaix, Koijen, Richmond and Yogo scores text-based embeddings
# in the relative valuation benchmark at a **small dimension**: K = 4 (base)
# and K = 10 (large), the dimensions of the holdings-based embeddings. Cohere
# gives a **large** one: 1,024 numbers per firm. So we have to go from 1,024
# dimensions to 4 or 10.
#
# There are several ways to do that. The paper uses UMAP, but does not say with
# which parameters. This notebook documents the parameters we use.

# %%
"""Compare truncation, PCA and UMAP for Cohere embeddings in Figure 7."""

import os

import pandas as pd
from IPython.display import HTML, Markdown, display

from benchmarks.relative_valuation import cohere_reductions as cr
from benchmarks.relative_valuation import run_relative_valuation as rv
from embeddings import make_text_embeddings_k as text_k
from plots import text_reduction_figures as figures
from settings import PAPER_CROSS_SECTION_QUARTER

QUARTER = PAPER_CROSS_SECTION_QUARTER
preview = os.getenv("CHARTBOOK_SNAPSHOT_PREVIEW") == "1"
if preview:
    display(
        Markdown(
            "**Snapshot preview.** The three benchmark snapshots do not include "
            "the private Figure 7 inputs. The methods and prior run’s reported "
            "results are shown below. No embedding fit or score was recomputed here."
        )
    )
else:
    firms, placebo, names, cohere = cr.load_cohere(QUARTER)
    display(
        pd.Series(
            {"firms": len(names), "dimensions": cohere.shape[1], "quarter": QUARTER},
            name="Cohere embed-english-v3.0",
        ).to_frame()
    )

# %% [markdown]
# ## 1. Three ways to go from 1,024 to K dimensions
#
# - **Truncation**: keep the first K numbers of each vector. This works for
#   OpenAI, whose models are trained so that their first dimensions form an
#   embedding on their own (notebook 03). Cohere's embed-english-v3.0 is not.
# - **PCA**: keep the K linear directions along which the firms vary most.
# - **UMAP**: look for K-dimensional points that keep each firm's nearest
#   neighbours close. It is nonlinear. This is what the paper uses (Appendix
#   D.2):
#
# > We use the embed-english-v3.0 model from Cohere. [...] The embeddings have
# > 1,024 dimensions. For the relative valuation benchmark, we reduce the
# > embeddings to four and ten dimensions by Uniform Manifold Approximation and
# > Projection (McInnes et al., 2020).
#
# The figure compares the mean two-dimensional position of each broad
# firm-name group under the three reductions. Groups with fewer than ten
# firms are omitted.

# %%
if not preview:
    fig = figures.three_views(cohere, names)
    display(HTML(fig.to_html(full_html=False, include_plotlyjs=True)))

# %% [markdown]
# The group means show how the relative positions of name groups vary by
# method. They do not show dispersion within each group.
#
# What each reduction gives in the benchmark, at K = 4 and 10, with the UMAP
# parameters of Section 2 (the dark marks are the paper's Cohere values):

# %%
if not preview:
    scores = cr.reduction_scores(cohere, firms, placebo)
    fig = figures.rv_by_reduction(scores)
    display(HTML(fig.to_html(full_html=False, include_plotlyjs=True)))

# %% [markdown]
# Truncation is useless for Cohere. All three reductions lose much of what the
# full 1,024 dimensions explain (dotted line).
#
# ## 2. The UMAP parameters we use
#
# UMAP first builds a graph that links each firm to its `n_neighbors` nearest
# firms under `metric`. It then places the firms in K dimensions so that
# linked firms end up close, and no closer than `min_dist`. A small
# `n_neighbors` keeps only very local structure (tight islands of near-
# identical names); a large one keeps more of the global structure. The fit
# is random, so it needs a seed.
#
# The paper gives none of these. Ours are in `UMAP_PARAMS` of
# `make_text_embeddings_k.py`, the script that reduces the text embeddings
# for Figure 7, and this table is read from there:

# %%
pd.DataFrame(
    {
        "ours (Figure 7)": {
            "n_components": "4 and 10",
            **text_k.UMAP_PARAMS,
            "random_state": text_k.SEED,
        },
        "umap-learn default": {
            "n_components": 2,
            "n_neighbors": 15,
            "min_dist": 0.1,
            "metric": "euclidean",
            "random_state": "none",
        },
    }
).rename_axis("parameter").astype(str)

# %% [markdown]
# - `n_components` is K: one UMAP per K, fitted on the 2,088 benchmark firms.
#   UMAP never sees the valuations.
# - `n_neighbors` = 100 instead of the default 15: the layout keeps more of
#   the global structure of the Cohere vectors, and the Cohere scores come
#   close to the paper's. With the default, Cohere scores about 0.08 and 0.09.
#   These values were chosen by comparing the scores with the paper's, so the
#   Cohere bar of Figure 7 is not a strictly out-of-sample result.
# - `min_dist` = 0 instead of 0.1: firms with near-identical vectors may sit
#   on top of each other.
# - `metric`: Cohere recommends cosine similarity. For vectors of length 1, as
#   Cohere's are, Euclidean distance ranks neighbours the same way, so we keep
#   the default.
# - `random_state` is the benchmark's seed, so Figure 7 is reproducible.
#
# ## 3. The result in Figure 7
#
# The Figure 7 run uses these parameters: its saved Cohere scores are the UMAP
# scores computed above.

# %%
if not preview:
    saved = pd.read_parquet(rv.output_path("results", rv.text_stem(QUARTER)))
    saved = saved.query("spec == 'embeddings' and model == 'cohere'")
    saved = saved.set_index("n_dimensions")["rv"]
    umap_scores = scores.query("method == 'UMAP'").set_index("K")["rv"]
    check = pd.DataFrame(
        {
            "Figure 7 (results/text_2022Q4.parquet)": saved.loc[list(figures.TARGETS)],
            "this notebook": umap_scores.loc[list(figures.TARGETS)],
            "paper": list(figures.TARGETS.values()),
        }
    ).rename_axis("K")
    assert (check.iloc[:, 0] - check.iloc[:, 1]).abs().max() < 1e-12, (
        "Figure 7 used other parameters"
    )
    display(check.round(4))

# %% [markdown]
# ## Conclusion
#
# - Figure 7 needs Cohere's 1,024-dimensional embeddings at 4 and 10
#   dimensions. Truncation does not work for Cohere; the paper uses UMAP, and
#   so do we.
# - The paper gives no UMAP parameters. Ours, in `UMAP_PARAMS` of
#   `make_text_embeddings_k.py`: **`n_neighbors` = 100, `min_dist` = 0,
#   Euclidean metric**, one fit per K, seed 32800.
# - The project's prior 2022Q4 run reported Cohere RV of 0.101 at K = 4
#   and 0.111 at K = 10. The paper reports 0.126 and 0.110, respectively.
