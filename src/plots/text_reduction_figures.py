"""Interactive (Plotly) figures on reducing the text embeddings of Figure 7.

Used by the notebooks src/notebooks/02_umap_cohere_embeddings.ipynb.py
(Cohere, UMAP) and 03_openai_embedding_dimensions.ipynb.py (OpenAI). The
scores come from benchmarks/relative_valuation/cohere_reductions.py and
openai_reductions.py; the UMAP parameters from
embeddings.make_text_embeddings_k.UMAP_PARAMS, the ones of Figure 7.
"""

import re

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from benchmarks.relative_valuation.cohere_reductions import fit_umap
from embeddings.make_text_embeddings_k import reduce_text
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


MIN_GROUP_FIRMS = 10


def three_views(cohere, names):
    """Mean 2-D position for each broad name group and reduction.

    Plotly serializes every point and hover field in the downloadable notebook.
    Construct each trace from group means, omitting groups below ten firms.
    """
    groups = np.array([name_group(n) for n in names])
    views = {
        "Truncation: first 2 coordinates": cohere[:, :2],
        "PCA: first 2 components": reduce_text(cohere, "pca", 2),
        "UMAP: 2 dimensions": fit_umap(cohere, 2),
    }
    fig = make_subplots(
        rows=1, cols=3, subplot_titles=list(views), horizontal_spacing=0.05
    )
    for col, xy in enumerate(views.values(), start=1):
        for group in ["Other", *NAME_GROUPS]:
            mask = groups == group
            if mask.sum() < MIN_GROUP_FIRMS:
                continue
            x, y = xy[mask].mean(axis=0)
            fig.add_trace(
                go.Scatter(
                    x=[x],
                    y=[y],
                    mode="markers",
                    marker=dict(size=10, color=GROUP_COLORS[group]),
                    hovertemplate=group + " mean<extra></extra>",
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
        title="Mean position by firm-name group and reduction",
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


def api_vs_truncation(api, truncated):
    """Mean absolute coordinate difference across all firms, one bar per K."""
    fig = go.Figure()
    dimensions = [k for k in api if len(api[k]) >= MIN_GROUP_FIRMS]
    fig.add_trace(
        go.Bar(
            x=[f"K = {k}" for k in dimensions],
            y=[float(np.abs(api[k] - truncated[k]).mean()) for k in dimensions],
            marker_color=[K_COLORS[k] for k in dimensions],
            hovertemplate="%{x}<br>Mean absolute difference: %{y:.4g}<extra></extra>",
        )
    )
    fig.update_layout(
        template=TEMPLATE,
        title="Difference between the API and truncated coordinates",
        yaxis=dict(title="Mean absolute difference", rangemode="tozero"),
    )
    return fig
