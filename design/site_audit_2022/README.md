# 2022 benchmark summaries and local site review

The ChartBook site was built locally with real benchmark outputs for [issue #53](https://github.com/juan-de-haro/p16_gabaix_et_al_2026/issues/53). The three dataframe pages and `index.json` preview model-level results. The review found no row-level WRDS records in the generated site. No site files were published.

## Results included

Each link points to the exact Parquet used for the review. The scores shown here are for RS-L-Min with 10 dimensions. RV and RC use the embeddings-only specification in the sample window.

| Summary file | Observations used | Rows × columns | Example score |
| --- | --- | ---: | ---: |
| [Relative valuation](benchmarks/relative_valuation/summary/results.parquet) | 2022Q1–Q4, four quarters | 58 × 14 | RV = 0.6473 |
| [Return comovement](benchmarks/return_comovement/summary/results.parquet) | 2022Q2–Q4, nine months | 52 × 17 | RC = 0.0563 |
| [Managed portfolio](benchmarks/managed_portfolio/results/2022Q4.parquet) | 2022Q4, 1,067 held-out funds | 21 × 22 | MP = 0.1812 |

RV has 29 model specifications per window and RC has 26. The `paper` and `sample` windows cover the same observations in this 2022 run. RC starts in Q2 because it uses the previous quarter’s holdings to explain monthly returns. Recomputing the mean from the four quarterly RV scores or the nine monthly RC scores reproduced every corresponding summary score.

MP contains 20 estimated model-and-dimension combinations and one popularity benchmark. All rows refer to the same test funds. The single distinct `cases_sha256` value identifies the entire test set. Nonlinear RS-L is included in RC and MP. Word2Vec was unavailable in the reviewed version.

## What the site exposed

The local build used ChartBook 0.6.0, based on commit `38adcc88d06abbecf82f68b74ed615a18d60e15b` with the notebook and catalog edits in this change. The inspection covered 174 generated files, including 16 HTML files.

| Surface | What was checked |
| --- | --- |
| Three dataframe pages and their Markdown sources | The displayed preview for each table matched the preview computed from the first five rows of its Parquet. Rows were unique by model, specification, dimension and window for RV and RC, and by quarter, model and dimension for MP. |
| Machine index | All three file hashes, row counts, column names and preview values matched the Parquets. Of the 58 records in the index, 53 describe columns. The other five describe the pipeline, the three tables and the notebook. |
| Rendered and downloadable notebook | Both contained the interactive Plotly Iris example. The coordinates and marker sizes for all three species matched the bundled Iris dataset. The downloaded notebook had no warning or error output. The local filesystem path seen in the earlier Kaleido warning was absent from the generated site. |
| Search index, page links and downloadable files | Mentions of CUSIP, PERMCO and GVKEY described the matching method or schema. No fund positions, security-level returns, company financial records or individual predictions were found. The only CSV contained four rows of site metadata. No raw-data downloads were present. |

The notebook now renders interactive HTML directly and embeds Plotly.js. The example remains usable offline. The catalog descriptions for RC and MP also reflect the model coverage above.

## Recheck a local build

The reviewed snapshots live under `design/` so they can be inspected without adding generated working data to Git. The pipeline continues to read and write its usual paths under `_data/`. From a fresh checkout, these commands copy just the three snapshots into the paths in `chartbook.toml`. On Windows, use Git Bash and a checkout path without spaces for this version’s notebook export command.

```bash
for file in relative_valuation/summary/results.parquet \
            return_comovement/summary/results.parquet \
            managed_portfolio/results/2022Q4.parquet
do
    target="_data/benchmarks/$file"
    if test -e "$target"; then echo "Existing result: $target"; exit 1; fi
    mkdir -p "$(dirname "$target")" && cp "design/site_audit_2022/benchmarks/$file" "$target" || exit 1
done
uv run doit build_chartbook_site
```

Open the three dataframe pages and `docs/index.json`. Compare the indexed content hashes against these reviewed files.

| Parquet | SHA-256 |
| --- | --- |
| Relative valuation | `d99fb226b6dcbb6e94692dccb033bf0e46603e931e7804c51a5b37e833cd99b1` |
| Return comovement | `6bc62d98a3997357bbbb14669c46a67c79c7093179c5bfbc762ce9d80564bf9f` |
| Managed portfolio | `8147e459d130c21f2cffb755479fe588f5876ced5dfa8a1e69a9b8c4f53281a4` |

This finding applies to the local build reviewed here. A change to registered assets, inputs, notebook outputs or download settings calls for another inspection. Publication and verification of a deployed site remain open under issue #53.
