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
# # 01. Example Notebook with Interactive Elements
#
# This example comes from here: https://jupyterbook.org/en/stable/interactive/interactive.html

# %%
"""Demonstrate an interactive Plotly scatterplot with the iris dataset."""

import plotly.express as px
from IPython.display import HTML, display

df = px.data.iris()
fig = px.scatter(
    df, x="sepal_width", y="sepal_length", color="species", size="sepal_length"
)
# The chartbook embeds interactive HTML. This also works offline without a
# static image renderer or an external copy of Plotly.js.
display(HTML(fig.to_html(full_html=False, include_plotlyjs=True)))

# %%
