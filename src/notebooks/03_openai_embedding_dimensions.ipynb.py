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
# # 03. Smaller OpenAI embeddings: truncation, the API and PCA (Figure 7)
#
# Figure 7 of Gabaix, Koijen, Richmond and Yogo scores text-based embeddings
# in the relative valuation benchmark at a **small dimension**: K = 4 (base)
# and K = 10 (large), the dimensions of the holdings-based embeddings. The
# OpenAI embeddings we downloaded (`text-embedding-3-large`) have **3,072**
# numbers per firm. So we have to go from 3,072 dimensions to 4 or 10.

# %%
"""Compare OpenAI embedding truncation, API dimensions and PCA for Figure 7."""

import os

import pandas as pd
from IPython.display import HTML, Markdown, display

from benchmarks.relative_valuation import openai_reductions as oar
from benchmarks.relative_valuation import run_relative_valuation as rv
from embeddings import make_text_embeddings_k as text_k
from plots import text_reduction_figures as figures
from plots.plot_figure7 import PAPER
from settings import PAPER_CROSS_SECTION_QUARTER

QUARTER = PAPER_CROSS_SECTION_QUARTER
OPENAI_PAPER = {4: PAPER[("openai", "base")], 10: PAPER[("openai", "large")]}
preview = os.getenv("CHARTBOOK_SNAPSHOT_PREVIEW") == "1"
if preview:
    display(
        Markdown(
            "**Snapshot preview.** The three benchmark snapshots do not include "
            "the private Figure 7 inputs or the optional API comparison. The text "
            "describes the prior run. No API check or score was recomputed here."
        )
    )
else:
    firms, placebo, names, saved, api = oar.load_openai(QUARTER)
    display(
        pd.Series(
            {"firms": len(names), "dimensions": saved.shape[1], "quarter": QUARTER},
            name="OpenAI text-embedding-3-large",
        ).to_frame()
    )

# %% [markdown]
# ## 1. Asking the API for K dimensions is truncating
#
# The OpenAI API can return a smaller embedding directly: its `dimensions`
# option. This is what the paper did (Appendix D.2): "OpenAI allows us to
# download their embeddings at any desired dimension up to 3,072. Thus, we
# download the embeddings at four and ten dimensions."
#
# OpenAI's [embeddings guide](https://developers.openai.com/api/docs/guides/embeddings)
# ("Reducing embedding dimensions") explains what that option does: it
# shortens the embedding, that is, it removes numbers from the end of the
# vector. If you shorten it yourself, the guide adds, you must normalise it
# again, and its example does exactly that:
#
# ```python
# cut_dim = response.data[0].embedding[:256]
# norm_dim = normalize_l2(cut_dim)
# ```
#
# So the K-dimensional embedding is the first K of the 3,072 numbers, divided
# by their length so that the result has length 1:
#
# $$v^{(K)} = \frac{(v_1, \dots, v_K)}{\lVert (v_1, \dots, v_K) \rVert}.$$
#
# That is what Figure 7 does with the 3,072-dimensional vectors we saved
# (`reduce_text(..., "truncate", k)` in `make_text_embeddings_k.py`), with no
# new request. To check that it is the same, we also asked the API for the
# firm names at K = 4 and 10 (`check_openai_dimensions.py`). The chart
# summarizes the mean absolute coordinate difference across firms for each K.
#
# That request is a one-off check, not part of the default build (the
# `openai_dimension_check` task). If its files are not in `_data/`, the cells
# of this section say so and show nothing; the text describes what the check
# found when we ran it.

# %%
MISSING_CHECK = (
    "**The API check has not been run here**, so this section is skipped. "
    "To run it: `uv run doit openai_dimension_check` (needs `OPENAI_API_KEY` "
    "in `.env`; about 40,000 tokens, well under a cent, and four minutes). It "
    "does not touch the saved embeddings that Figure 7 uses."
)
SKIPPED = "*Skipped: the API check has not been run (see above).*"
if not preview and api is None:
    display(Markdown(MISSING_CHECK))
elif not preview:
    truncated = {k: text_k.reduce_text(saved, "truncate", k) for k in oar.K_VALUES}
    fig = figures.api_vs_truncation({k: api[k] for k in oar.K_VALUES}, truncated)
    display(HTML(fig.to_html(full_html=False, include_plotlyjs=True)))

# %% [markdown]
# The table compares directions across the full sample. It reports the median
# of 1 − cosine similarity and the fraction of firms below the agreement threshold.

# %%
if not preview and api is None:
    display(Markdown(SKIPPED))
elif not preview:
    with pd.option_context("display.float_format", "{:.2g}".format):
        display(oar.agreement(saved, api))

# %% [markdown]
# The project's previous API check found that for about 95% of the firms,
# the two vectors were identical up to rounding.
# The other few percent differ because the API does not return exactly the
# same numbers from one call to the next: two identical full-size requests
# (last row) differ for as many firms. In the benchmark the two give the same
# score:

# %%
if not preview:
    scores = oar.reduction_scores(saved, api, firms, placebo)
    if api is None:
        display(Markdown(SKIPPED))
    else:
        display(
            scores.pivot(index="method", columns="K", values="rv")
            .loc[["API", "Truncation"]]
            .round(4)
        )

# %% [markdown]
# So truncating the saved vectors **is** the paper's download. Figure 7 uses
# the truncation: one download serves every K (and Figure 4, which needs all
# 3,072 dimensions), and Figure 7 can be rebuilt without a new request.
#
# ## 2. Trying PCA
#
# Out of curiosity, we also reduced the 3,072 dimensions with principal
# components (PCA): the K directions along which our firms' vectors vary
# most. The Figure 7 run scores it as a diagnostic, `openai_pca`; the figure
# does not draw it. It scores better:

# %%
if not preview:
    fig = figures.rv_by_reduction(
        scores,
        paper=OPENAI_PAPER,
        paper_method="API" if api is not None else "Truncation",
        title="OpenAI in the relative valuation benchmark, 2022Q4, by reduction",
    )
    display(HTML(fig.to_html(full_html=False, include_plotlyjs=True)))

# %% [markdown]
# This makes sense, for two reasons:
#
# - **Truncation keeps K coordinates whose meaning we do not know.** They are
#   the first ones because of how OpenAI trained the model, not because they
#   are the ones that matter for firms. PCA keeps the K directions that
#   separate our firms the most, so it keeps more of the useful information.
# - **PCA uses information beyond each firm's own embedding.** It looks at all
#   3,072 dimensions, not just the first K, and the directions it keeps are
#   estimated from the vectors of all 2,088 firms of the sample. A firm's
#   reduced vector depends on the other firms; the truncated one depends on
#   its own name only.
#
# PCA is therefore a different, sample-dependent reduction, not the one in
# the paper. Figure 7 keeps the truncation, the paper's method; PCA stays a
# diagnostic.
#
# The scores of this notebook are those of the Figure 7 run:

# %%
if not preview:
    saved_results = pd.read_parquet(rv.output_path("results", rv.text_stem(QUARTER)))
    saved_results = saved_results.query("spec == 'embeddings'").set_index(
        ["model", "n_dimensions"]
    )["rv"]
    check = pd.DataFrame(
        [
            {
                "method": method,
                "K": k,
                "this notebook": scores.query("method == @method and K == @k")[
                    "rv"
                ].item(),
                "Figure 7 run": saved_results[(model, k)],
            }
            for method, model in (("Truncation", "openai"), ("PCA", "openai_pca"))
            for k in oar.K_VALUES
        ]
    ).set_index(["method", "K"])
    assert (check.iloc[:, 0] - check.iloc[:, 1]).abs().max() < 1e-12
    display(
        check.assign(paper=[OPENAI_PAPER[4], OPENAI_PAPER[10], None, None]).round(4)
    )

# %% [markdown]
# ## Conclusion
#
# - Figure 7 needs the 3,072-dimensional OpenAI embeddings at 4 and 10
#   dimensions.
# - Asking the API for K dimensions, as the paper did, is the same as keeping
#   the first K of the 3,072 numbers and rescaling them to length 1, as
#   OpenAI's documentation says and our check confirms. **Figure 7 uses this
#   truncation** of the saved vectors.
# - PCA scores better, because it keeps the directions that matter for our
#   firms and uses all dimensions and all firms to find them. It is not the
#   paper's method, so it is only a diagnostic.
