"""The public Figure 7 notebooks may serialize aggregates, never individual firms."""

import numpy as np
import pytest

from plots import text_reduction_figures as figures


def test_cohere_plot_only_serializes_means_of_sufficiently_large_groups(monkeypatch):
    # Two full groups and one identifiable singleton. Use deterministic linear
    # projections so the expected coordinates are independent of UMAP versions.
    names = [f"SENTINEL BANK {i}" for i in range(10)]
    names += [f"SENTINEL MEDICAL {i}" for i in range(12)]
    names += ["SENTINEL ENERGY 991827"]
    embeddings = np.arange(46, dtype=float).reshape(23, 2)
    embeddings[-1, 0] = 16259417.25
    monkeypatch.setattr(figures, "reduce_text", lambda a, method, k: a[:, :k] * 2)
    monkeypatch.setattr(figures, "fit_umap", lambda a, k: a[:, :k] * 3)

    figure = figures.three_views(embeddings, names)
    assert len(figure.data) == 6
    for col, multiple in enumerate((1, 2, 3)):
        for trace, label, values in zip(
            figure.data[col * 2 : col * 2 + 2],
            ["Banks & finance", "Pharma & biotech"],
            [embeddings[:10], embeddings[10:22]],
            strict=True,
        ):
            assert trace.name == label
            assert list(trace.x) == pytest.approx([values[:, 0].mean() * multiple])
            assert list(trace.y) == pytest.approx([values[:, 1].mean() * multiple])
            assert trace.customdata is None and trace.text is None and trace.ids is None
    html = figure.to_html(full_html=False, include_plotlyjs=False)
    assert all(word not in html for word in ("SENTINEL", "991827", "16259417.25"))


def test_openai_plot_only_serializes_one_error_summary_per_eligible_dimension():
    # A singleton in the ten-dimensional input must not contribute a bar.
    api = {4: np.arange(48).reshape(12, 4).astype(float), 10: np.ones((1, 10))}
    api[4][0, 0] = 16259417.25
    truncated = {k: np.zeros_like(v) for k, v in api.items()}
    figure = figures.api_vs_truncation(api, truncated)
    assert len(figure.data) == 1
    trace = figure.data[0]
    assert trace.type == "bar"
    assert list(trace.x) == ["K = 4"]
    assert list(trace.y) == pytest.approx([np.abs(api[4]).mean()])
    assert trace.customdata is None and trace.text is None and trace.ids is None
    html = figure.to_html(full_html=False, include_plotlyjs=False)
    assert "16259417.25" not in html
