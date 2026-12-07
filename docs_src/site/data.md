# Data

The tables of each layer of the pipeline. Each layer reads only from the one
before it (see [Methodology](project_overview/methodology.md)). Layer 1, the
raw downloads, is not published. Each page lists the table's
columns, sources and licence. The WRDS data may be used for research by
subscribers only, so no rows are published here.

| Level | What it holds | Tables |
|---|---|---|
| [Layer 2: clean tables](data/clean_tables.md) | One table per source: S12 holdings and funds, JKP characteristics, CRSP returns | 5 |
| [Layer 3: the common sample](data/common_sample.md) | The holdings, investors and firms that every model and benchmark shares | 6 |
| [Layer 4: embeddings](data/embeddings.md) | The asset and investor embeddings of every model, one file per quarter | 23 |

The other tables the build writes are next to the pages that explain them:
the scores of the benchmarks under [Benchmarks](benchmarks.md), the plotted
values of each figure under [Figures and Tables](figures.md), and the S12
checks under [Data Validation](data_validation.md).

```{toctree}
:hidden:
:titlesonly:

data/clean_tables
data/common_sample
data/embeddings
```
