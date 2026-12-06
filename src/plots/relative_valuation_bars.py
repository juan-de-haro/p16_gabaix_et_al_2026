"""The bars of the relative valuation figures (5, 6 and 7), from the benchmark.

Figures 5, 6 and 7 draw one bar per result (model, spec, K) of a results table
of run_relative_valuation.py: the summary (Figures 5 and 6) or the text-based
run (Figure 7). Each figure lists the bars it expects (Bar). Some may have no
result, because their embeddings are not saved (RS-L and Word2Vec are
optional, one estimate per K, so one K can be saved without the other) or, in
the summary, because they were not scored in every quarter. The benchmark
lists those in its metadata (`left_out`; load_left_out reads it).

select() keeps every bar with a result and leaves out only the bars the
benchmark reports as left out, with a warning that names them and why. The
other bars of the same model stay: with RS-L saved at K = 4 only, its K = 4
bar is drawn. Bad data is never hidden: it raises if a bar has no result and
the benchmark does not report it as left out (the results and their metadata
disagree), if a bar has more than one result, or if its RV is not finite.
omitted_labels() names the bars left out for the subtitle (the model alone if
all its bars are out, else the model and the bars, "RS-L (K = 10)"), and
check_common() checks that the bars drawn share their sample.
"""

import json
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np

# One bar of a figure: the model, the bar's key (a key of style.BAR_COLORS, the
# `bar` column of the figure table) and the result it draws, spec and
# n_dimensions. n_dimensions None: the model's only result in spec (Beta, Chars).
Bar = namedtuple("Bar", ["model", "bar", "spec", "n_dimensions"])

RERUN = "rerun `uv run doit relative_valuation`"


def load_left_out(path, window=None):
    """{(model, spec, n_dimensions): reason} of the results the benchmark left
    out, from the metadata of a run (models.left_out) or of the summary
    (left_out, by window: give `window`)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No benchmark metadata at {path}: {RERUN}")
    meta = json.loads(path.read_text())
    entries = meta.get("left_out") if window else meta.get("models", {}).get("left_out")
    if entries is None:
        raise ValueError(
            f"{path} does not list the results it left out (written by an older "
            f"version of run_relative_valuation.py): {RERUN}"
        )
    if window:
        if window not in entries:
            raise ValueError(f"{path} has no {window!r} window: {RERUN}")
        entries = entries[window]
    return {
        (e["model"], e["spec"], int(e["n_dimensions"])): e["reason"] for e in entries
    }


def _describe(bar):
    k = "" if bar.n_dimensions is None else f" K={bar.n_dimensions}"
    return f"{bar.model} {bar.spec}{k}"


def _reported(bar, left_out):
    """The reasons the benchmark gives for leaving out the result of bar."""
    return [
        reason
        for (model, spec, k), reason in left_out.items()
        if model == bar.model
        and spec == bar.spec
        and (bar.n_dimensions is None or k == bar.n_dimensions)
    ]


def select(results, bars, left_out, labels, parts, figure):
    """[(bar, row)] of the bars with a result, in the order of bars.

    left_out is load_left_out's; labels maps a model to its label and parts a
    bar key to its name in the notes ({"large": "K = 10"}); figure names the
    figure in the messages. Warns once, naming the bars left out and why.
    Raises if a bar without a result is not in left_out, if a bar has more
    than one result, or if its RV is not finite.
    """
    found, omitted = [], {}
    for bar in bars:
        match = results[results["model"].eq(bar.model) & results["spec"].eq(bar.spec)]
        if bar.n_dimensions is not None:
            match = match[match["n_dimensions"].eq(bar.n_dimensions)]
        if len(match) > 1:
            raise ValueError(
                f"{figure}: {len(match)} results for {_describe(bar)}, expected one"
            )
        if match.empty:
            reasons = _reported(bar, left_out)
            if not reasons:
                raise ValueError(
                    f"{figure}: no result for {_describe(bar)}, and the benchmark "
                    "does not report it as left out: the results and their "
                    f"metadata disagree; {RERUN}"
                )
            omitted[bar] = reasons[0]
            continue
        row = match.iloc[0]
        if not np.isfinite(float(row["rv"])):
            raise ValueError(f"{figure}: the RV of {_describe(bar)} is not finite")
        found.append((bar, row))
    if omitted:
        warnings.warn(
            f"Left out of {figure}: "
            + ", ".join(_with_reasons(omitted, bars, labels, parts)),
            stacklevel=3,
        )
    return found


def _grouped(omitted, bars, labels, parts):
    """(label, reasons) per model with bars in omitted, in the order of bars."""
    out = []
    for model in dict.fromkeys(b.model for b in bars):
        mine = [b for b in bars if b.model == model]
        gone = [b for b in mine if b in omitted]
        if not gone:
            continue
        label = labels[model]
        if len(gone) < len(mine):
            label += f" ({', '.join(parts[b.bar] for b in gone)})"
        out.append((label, list(dict.fromkeys(omitted[b] for b in gone))))
    return out


def _with_reasons(omitted, bars, labels, parts):
    return [
        f"{label}: {'; '.join(reasons)}"
        for label, reasons in _grouped(omitted, bars, labels, parts)
    ]


def omitted_labels(table, bars, labels, parts):
    """Labels of the bars of `bars` that are not in the figure table, for the
    subtitle: ["RS-L (K = 10)", "W2V"]."""
    drawn = set(zip(table["model"], table["bar"]))
    omitted = {b: None for b in bars if (b.model, b.bar) not in drawn}
    return [label for label, _ in _grouped(omitted, bars, labels, parts)]


def check_common(table, columns, figure):
    """Raise unless every bar of the figure table has the same value in each
    column: the bars must come from the same sample."""
    for column in columns:
        values = table[column].unique()
        if len(values) > 1:
            raise ValueError(
                f"{figure}: the bars do not share their sample ({column}: "
                f"{', '.join(map(str, values))})"
            )
