"""Interactive (Plotly) figures on reducing the text embeddings of Figure 7.

Used by the notebooks src/notebooks/02_umap_cohere_embeddings.ipynb.py
(Cohere, UMAP) and 03_openai_embedding_dimensions.ipynb.py (OpenAI). The
scores come from benchmarks/relative_valuation/cohere_reductions.py and
openai_reductions.py; the UMAP parameters from
run_relative_valuation.UMAP_PARAMS, the ones of Figure 7.
"""

import re

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from benchmarks.relative_valuation import run_relative_valuation as rv
from benchmarks.relative_valuation.cohere_reductions import fit_umap
from plots.plot_figure7 import PAPER

# The paper's Cohere bars of Figure 7.
TARGETS = {4: PAPER[("cohere", "base")], 10: PAPER[("cohere", "large")]}
TEMPLATE = "plotly_white"
INK = "#191919"
GREY = "#666666"
# The paper's base / large bar colours of Figure 7.
K_COLORS = {4: "#ff0000", 10: "#008000"}

# Groups of firm names by a keyword: not an industry classification, a way to
# see whether firms with similar names sit together.
NAME_GROUPS = {
    "Banks & finance": r"\bBANC|BANK|FINANCIAL|\bCAPITAL\b",
    "Pharma & biotech": r"THERAPEUTIC|PHARMA|\bBIO|MEDICAL|HEALTH|GENETIC"
    r"|ONCOLOG|SCIENCES|DIAGNOSTIC",
    "Energy & utilities": r"ENERGY|\bOIL\b|PETROLEUM|\bGAS\b|POWER|ELECTRIC"
    r"|RESOURCES|MIDSTREAM",
    "Technology": r"TECHNOLOG|SOFTWARE|SYSTEMS|SEMICONDUCTOR|NETWORK|DIGITAL"
    r"|\bDATA\b|COMMUNICATIONS",
}
GROUP_COLORS = {
    "Banks & finance": "#257de0",
    "Pharma & biotech": "#ee7fac",
    "Energy & utilities": "#f2a600",
    "Technology": "#00b894",
    "Other": "#d6d6d6",
}


def name_group(name):
    for group, pattern in NAME_GROUPS.items():
        if re.search(pattern, name):
            return group
    return "Other"


def three_views(cohere, names):
    """The Cohere vectors in 2 dimensions by truncation, PCA and UMAP,
    coloured by a keyword in the firm's name."""
    groups = np.array([name_group(n) for n in names])
    names = np.asarray(names)
    views = {
        "Truncation: first 2 coordinates": cohere[:, :2],
        "PCA: first 2 components": rv.reduce_text(cohere, "pca", 2),
        "UMAP: 2 dimensions": fit_umap(cohere, 2),
    }
    fig = make_subplots(
        rows=1, cols=3, subplot_titles=list(views), horizontal_spacing=0.05
    )
    for col, xy in enumerate(views.values(), start=1):
        # "Other" first, so the named groups are drawn on top.
        for group in ["Other", *NAME_GROUPS]:
            mask = groups == group
            fig.add_trace(
                go.Scattergl(
                    x=xy[mask, 0],
                    y=xy[mask, 1],
                    mode="markers",
                    marker=dict(
                        size=4 if group == "Other" else 5, color=GROUP_COLORS[group]
                    ),
                    text=names[mask],
                    hovertemplate="%{text}<extra>" + group + "</extra>",
                    name=group,
                    legendgroup=group,
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    fig.update_layout(
        template=TEMPLATE,
        title="The Cohere vectors in 2 dimensions, three ways "
        "(colour: keyword in the name)",
        height=480,
        legend=dict(orientation="h", y=-0.08),
    )
    return fig


def rv_by_reduction(
    scores,
    paper=TARGETS,
    paper_method="UMAP",
    title="Cohere in the relative valuation benchmark, 2022Q4, by reduction",
):
    """RV of each reduction at K = 4 and 10, the paper's values (`paper`, by
    K) on the bars of `paper_method`, and, if scores has the method "All
    dimensions", a ridge on all dimensions as a line.

    scores: method, K, rv, with the methods in the order of the bars
    (cohere_reductions.reduction_scores, openai_reductions.reduction_scores).
    """
    methods = [m for m in scores["method"].unique() if m != "All dimensions"]
    offset = {4: -0.2, 10: 0.2}
    fig = go.Figure()
    for k in paper:
        part = scores[scores["K"].eq(k)].set_index("method").loc[methods]
        fig.add_trace(
            go.Bar(
                x=np.arange(len(methods)) + offset[k],
                y=part["rv"],
                width=0.38,
                name=f"K = {k}",
                marker_color=K_COLORS[k],
                text=part["rv"].round(3),
                textposition="outside",
                customdata=methods,
                hovertemplate="%{customdata}, K = "
                + str(k)
                + "<br>RV %{y:.4f}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[methods.index(paper_method) + offset[k] for k in paper],
            y=list(paper.values()),
            mode="markers",
            marker=dict(symbol="line-ew", size=26, line=dict(width=3, color=INK)),
            name="Paper",
            hovertemplate="paper %{y:.4f}<extra></extra>",
        )
    )
    full = scores.query("method == 'All dimensions'")
    if len(full):
        full = full.iloc[0]
        fig.add_hline(
            y=full["rv"],
            line=dict(color=GREY, dash="dot"),
            annotation_text=f"all {int(full['K']):,} dimensions: {full['rv']:.3f}",
            annotation_position="top left",
        )
    fig.update_layout(
        template=TEMPLATE,
        title=title,
        xaxis=dict(tickvals=list(range(len(methods))), ticktext=methods),
        yaxis=dict(title="RV (out-of-sample R²)", rangemode="tozero"),
        height=450,
    )
    return fig


def api_vs_truncation(api, truncated, names):
    """Every coordinate of every firm: the API's K-dimensional vector against
    the truncated one, one colour per K, with the 45-degree line.

    api, truncated: {K: firms x K}; names: the firms, in the same order.
    """
    names = np.asarray(names)
    fig = go.Figure()
    for k in api:
        firm = np.repeat(names, k)
        dim = np.tile(np.arange(k), len(names))
        fig.add_trace(
            go.Scattergl(
                x=truncated[k].ravel(),
                y=api[k].ravel(),
                mode="markers",
                marker=dict(size=3, color=K_COLORS[k], opacity=0.4),
                customdata=np.column_stack([firm, dim]),
                hovertemplate="%{customdata[0]}<br>dimension %{customdata[1]}<br>"
                "truncation %{x:.4f}<br>API %{y:.4f}<extra></extra>",
                name=f"K = {k}",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[-1, 1],
            y=[-1, 1],
            mode="lines",
            line=dict(color=INK, dash="dot", width=1),
            name="45° line",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        template=TEMPLATE,
        title="Each coordinate of each firm: the API at K dimensions vs truncation",
        xaxis=dict(title="truncation of the saved 3,072 dimensions", range=[-1, 1]),
        yaxis=dict(title="API at K dimensions", range=[-1, 1], scaleanchor="x"),
        height=600,
        width=650,
    )
    return fig
