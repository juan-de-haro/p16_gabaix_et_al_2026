Placebo asset embeddings: 128 independent N(0, 1) draws per firm and quarter,
for the firms of the preprocessed holdings. They are the "Placebo" method of
the paper's figures, the benchmark that carries no information about the
firms. Built by `doit placebo_embeddings`
(`src/embeddings/make_placebo_embeddings.py`), one file per quarter,
`_data/embeddings/placebo/asset/YYYYQn.parquet`, from a root seed of 32800
and a seed per quarter, so every run gives the same draws.

| Column | Description |
|---|---|
| `quarter` | Quarter-end date |
| `permco` | Firm (CRSP) |
| `emb_0` … `emb_127` | The draws |
