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

## Recheck after syncing main at `3194329`

The strict local snapshot build executed all seven registered notebooks from
the merged sources in a fresh directory. We inspected 188 generated files,
including 23 HTML pages, seven downloadable notebooks, the search index and
the 64 records in `index.json`. The three benchmark previews matched the
model-level Parquets above. Notebooks 04–07 displayed the checked-in validation
checklists. We found no WRDS row-level data or build-machine paths in these
artifacts.

The real Figure 7 inputs were unavailable. In this build, notebook 02 showed
the snapshot notice and UMAP parameter table, and notebook 03 showed its
snapshot notice. We also executed both notebooks with 120 synthetic firms
in a separate test build. The four plots embedded in those pages matched the
downloadable notebooks. No synthetic firm identifiers, individual coordinates
or local paths were found. Repeat the artifact check on the exact output before
publishing a site built with the private Figure 7 inputs.

## Earlier three-notebook review

The three summaries were originally produced against `38adcc8`. After merging `main` at `c63bccb`, the local site was rebuilt with ChartBook 0.6.0 and the isolated preview command below. The inspection covered all 178 generated files, including 18 HTML files and the three downloadable notebooks. No WRDS pull or embedding API request was made for the preview.

| Surface | What was checked |
| --- | --- |
| Three dataframe pages and their Markdown sources | The displayed preview for each table matched the preview computed from the first five rows of its Parquet. Rows were unique by model, specification, dimension and window for RV and RC, and by quarter, model and dimension for MP. |
| Machine index | All three file hashes, row counts, column names and previews matched the Parquets. The 60 records cover one pipeline, three tables, 53 columns and three notebooks. Both the RC page and its index entry flag the retrospective timing. S12 `FDATE` does not verify when holdings became public. |
| Iris notebook | The rendered chart and downloadable notebook matched the bundled public Iris dataset for all three species, including each coordinate and marker size. |
| Cohere and OpenAI notebooks | Both executed in snapshot mode. Their pages and downloadable notebooks distinguish earlier reported results from computations performed in this preview. The Cohere preview shows the method and parameter table. Neither preview contains firm names, per-firm vectors or row-level hover values. |
| Search index, page links and downloadable files | Mentions of CUSIP, PERMCO and GVKEY described the matching method or schema. No fund positions, security-level returns, company financial records or individual predictions were found. The only CSV contained four rows of site metadata. No raw-data downloads were present. |

None of the three downloadable notebooks contained warning streams or error output. No build-machine path was found in the notebook outputs, HTML pages, search index or machine index.

The private Figure 7 embeddings and run-level score file were unavailable for this review. In a separate regression run, 120 synthetic firms exercised both notebooks with inputs, including the optional cached API comparison. No external API was called. The resulting Cohere chart contained nine group centroids across three reductions. Groups of one and nine firms were left out. The OpenAI comparison contained one mean absolute difference per dimension. The rendered chart payloads and notebook downloads contained no synthetic firm names, identifiers, per-firm coordinates or local paths. These test outputs are excluded from the reviewed preview. Before deploying a build that uses the private inputs, repeat the artifact inspection on that exact build.

### Test results

After the isolated preview, the full suite in a clean Windows checkout had 342 passing tests, 23 skips and one failure. Unmodified `main` on the same machine had 338 passes, the same 23 skips and the same failure. Windows denied permission to create a temporary directory symlink in `test_metadata_keeps_the_table_names_under_symlinks`. All four new regression cases passed. Ruff passed across the repository.

The clean checkout contained no live managed-portfolio result after the preview, so its saved-run test took its normal skip. In a second checkout with complete research outputs, the result and its metadata retained their original hashes and the saved-run test passed.

## Recheck a local build

From the repository root, run this command to preview the three reviewed Parquets and the registered notebooks.

```bash
uv run python design/site_audit_2022/build_preview.py
```

Open `_output/site_audit_2022/docs/index.html` and `_output/site_audit_2022/docs/index.json`. The preview uses a temporary ChartBook project whose table paths point to the reviewed snapshots. It executes the registered notebook sources in snapshot mode, without running WRDS pulls or requesting embeddings. The Figure 7 notebooks label the calculations that require additional inputs. The temporary project is removed after the build.

The preview leaves the checkout’s `_data/`, `_output/notebooks/` and regular `docs/` alone. On a clean checkout the benchmark tests still see no saved run. With a complete local run, the tests continue to check the original outputs and their metadata. Use `uv run doit build_chartbook_site` with the complete research inputs for a production build. A standalone managed-portfolio snapshot does not include the run’s metadata and cannot stand in for that run.

The temporary catalog describes the RV and RC files using their original
`paper` and `sample` labels. Both labels cover 2022Q1 through 2022Q4 for RV
and 2022Q2 through 2022Q4 for RC. To verify a rebuild, compare each
dataframe page and its `index.json` entry with the corresponding Parquet.
The production catalog keeps its full-period `replication` and `update`
definitions.

Compare the indexed content hashes against these reviewed files.

| Parquet | SHA-256 |
| --- | --- |
| Relative valuation | `d99fb226b6dcbb6e94692dccb033bf0e46603e931e7804c51a5b37e833cd99b1` |
| Return comovement | `6bc62d98a3997357bbbb14669c46a67c79c7093179c5bfbc762ce9d80564bf9f` |
| Managed portfolio | `8147e459d130c21f2cffb755479fe588f5876ced5dfa8a1e69a9b8c4f53281a4` |

This finding applies to the local build reviewed here. A change to registered assets, inputs, notebook outputs or download settings calls for another inspection. Publication and verification of a deployed site remain open under issue #53.
