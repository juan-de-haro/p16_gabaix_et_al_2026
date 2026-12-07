# Public ChartBook catalog

The root `chartbook.toml` is the catalog for `uv run doit build_chartbook_site`.
Use it for the public build. The research inventory in
[`config/chartbook-internal.toml`](../config/chartbook-internal.toml) records
the locally available tables and files for authorized researchers. Keep builds
using the research inventory out of `docs/` and the Pages publishing workflow.

ChartBook 0.6.0 previews the first five rows of a registered dataframe when
its files exist. It writes values into generated pages and the catalog index.
A source restriction in a catalog entry does not disable that preview. An
empty checkout can therefore miss a disclosure that occurs on a machine with
WRDS data.

## What the public site contains

| Assets | Contents |
|---|---|
| 4 benchmark dataframes | Relative valuation and return comovement summaries, plus the two managed portfolio cross sections. Each record is a model result. |
| 20 figure dataframes and 20 charts | Model statistics for Figures 3–7 and 9–13 in the replication and update periods. |
| 2 S12 validation dataframes | Coverage totals by quarter and pass/flag outcomes by check and quarter. |
| 1 frozen-valuation dataframe and 1 chart | Quarterly counts, coverage and held-out model scores for the 12 quarters after 2022Q4. |
| 7 research notebooks | The Figure 7 methods, data checks and data-comparison extension (02–08). The public notebooks present aggregate diagnostics. Notebook 01 was a template example and is retired. |

## What stays out of the public build

The following inventory accounts for the 35 dataframes and 3 file entries in
the research catalog that are absent from the public catalog. Where a row lists
several model variants, the indicated names expand to one registration per
variant and suffix.

| Entries in the research catalog | Count | Reason |
|---|---:|---|
| `holdings_s12`, `preprocessed_holdings` | 2 | Each row links a fund and a firm to a position in a quarter. |
| `investors_s12`, `preprocessed_investors` | 2 | Fund identifiers, names or characteristics can identify individual investors. |
| `firm_quarterly_jkp`, `firm_quarterly_jkp_full`, `preprocessed_firm_quarterly`, `preprocessed_firm_quarterly_jkp_full` | 4 | Firm-quarter JKP records with CRSP identifiers and characteristics. |
| `firm_monthly`, `preprocessed_firm_names` | 2 | CRSP company-level monthly returns, market caps or names. |
| `preprocessed_filter_log` | 1 | Internal quarter-by-step diagnostics. The public site already provides quarterly coverage and validation outcomes. |
| `embeddings_{variant}_{asset,investor,components}` for `rs_binary`, `rs_ranks`, `rs_l_0` and `rs_l_min` | 12 | Asset and investor vectors identify members of the sample. Component-level diagnostics stay with the model outputs. The public figures provide the summary statistics. |
| `embeddings_rs_l_k{4,6,10}_{asset,investor}` | 6 | Vectors for individual firms and funds. |
| `embeddings_placebo_asset`, `embeddings_openai_asset`, `embeddings_cohere_asset` | 3 | Firm-level vectors keyed to the licensed sample. |
| `s12_exceptions` | 1 | Company identifiers and ownership statistics for flagged firm-quarters. |
| `table02_openai_nearest_firms`, `table02_openai_nearest_firms_update` | 2 | Individual companies, CRSP identifiers, neighbour ranks and similarity scores. The local report contains Table 2. |
| `openai_metadata`, `cohere_metadata` (file entries) | 2 | Provider run metadata and local provenance files. |
| `s12_quality_reports` (file entry) | 1 | Detailed HTML reports may include company- and security-level evidence for ownership exceptions. |

The public [data guide](../docs_src/site/data.md) describes the input sources,
table schemas and cleaning methods without reading or linking to the private tables.

## Check the rendered site

Run `uv run pytest -q tests/test_public_chartbook.py` after changing the catalog.
The synthetic test exercises the public build with private inputs present and
checks its generated files, including `index.json` and `searchindex.js`.
When adding a public notebook or chart, also inspect its rendered output and
downloads. Interactive traces, hover labels, embedded figure data and warnings
can expose identifiers even when the underlying table is absent from the catalog.
