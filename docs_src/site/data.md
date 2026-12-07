# Data

Every table the build writes, grouped by the layer of the pipeline that makes
it. Each layer reads only from the one before it (see
[Methodology](project_overview/methodology.md)). Each page lists the table's
columns, sources and licence. The WRDS data may be used for research by
subscribers only, so no rows are published here.

| Level | What it holds | Tables |
|---|---|---|
| [Layer 2: clean tables](data/clean_tables.md) | One table per source: S12 holdings and funds, JKP characteristics, CRSP returns | 5 |
| [Layer 3: the common sample](data/common_sample.md) | The holdings, investors and firms that every model and benchmark shares | 6 |
| [Layer 4: embeddings](data/embeddings.md) | The asset and investor embeddings of every model, one file per quarter | 23 |
| [Benchmark results](data/benchmark_results.md) | The score of each model and dimension in the three benchmarks | 4 |
| [Plotted values of the figures](data/figure_values.md) | The numbers behind each figure and table, for both periods | 22 |
| [Validation of the S12 sample](data/s12_validation.md) | The checks run on every quarter of S12 | 4 |

```{toctree}
:hidden:
:titlesonly:

data/clean_tables
data/common_sample
data/embeddings
data/benchmark_results
data/figure_values
data/s12_validation
```
