# Data

The public data pages document the sources and construction of the research
sample. The underlying Thomson Reuters, CRSP and JKP records require WRDS
access and remain in the research environment. Charts and notebooks present
sample counts, model scores and other aggregate results.

| Stage | Contents |
|---|---|
| [Clean tables](data/clean_tables.md) | Fund holdings, fund attributes, firm characteristics and monthly returns |
| [Common sample](data/common_sample.md) | The firm and fund filters used before model fitting |
| [Embeddings](data/embeddings.md) | How investor and asset vectors are produced and evaluated |

[Data Validation](data_validation.md) reports quarterly coverage and check
outcomes. [Benchmark results](benchmarks/results.md) and [plotted values](figures/plotted_values.md)
provide the model and period summaries behind the public exhibits.

```{toctree}
:hidden:
:titlesonly:

data/clean_tables
data/common_sample
data/embeddings
```
