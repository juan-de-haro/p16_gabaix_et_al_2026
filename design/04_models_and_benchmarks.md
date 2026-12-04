# Layer 4: Models and Benchmarks

> **Status:** The provisional relative valuation pilot is implemented. The PCA recommender system (RS) embeddings are implemented (`uv run doit rs_embeddings`), and so are the text-based embeddings of the firm names (`uv run doit -n 2 -P thread text_embeddings`). The placebo embeddings are implemented (`uv run doit placebo_embeddings`), and so is the return comovement benchmark with Figure 9 (`uv run doit return_comovement`), except for RS-L and Word2Vec, which it scores once their embeddings are saved. The other layer 4 interfaces remain to be designed.

**Goal:** estimate the models and run the benchmarks on the layer 3 preprocessed tables. This layer is analysis, not cleaning. It reads only layer 3 tables (and model outputs); the one exception is `firm_monthly`, read from layer 2 because the comovement benchmark needs every CRSP firm. The preprocessed tables are already the input of every model and benchmark, so there is no separate folder of application inputs (no `_data/app/`). The steps used by only some models or benchmarks run in memory, inside their own script: centered log holdings for the RS-L models, winsorizing firm characteristics, and train/test splits (see [03_preprocessing.md](03_preprocessing.md#what-this-layer-does-not-do)).

**Where this layer writes:**

| What | Folder |
|---|---|
| Model outputs (embeddings) | `_data/embeddings/{model}/`, see [Model outputs](#model-outputs-common-format) |
| Benchmark data: the split, the cases and the results (scores) of each model | `_data/benchmarks/{benchmark}/`, with `{benchmark}` one of `relative_valuation`, `return_comovement`, `managed_portfolio`; see [Benchmark inputs](#benchmark-inputs) |
| Figures and tables of the paper | `_output/figures/{figure}/` and `_output/tables/{table}/` |

## Shared inputs

| Table | Built from | Purpose |
|---|---|---|
| `splits` | `holdings`, `firm_quarterly` | Train/test split for each benchmark, made once with a fixed seed so every model uses the same split. Saved in `_data/benchmarks/{benchmark}/` |

## Model inputs

| Application | Built from | Input |
|---|---|---|
| Recommender system (RS), PCA variants | `holdings` | Investor × firm matrix built in memory; see [Recommender system embeddings](#recommender-system-embeddings) |
| Recommender system, RS-L | `holdings` | TBD (regularized, ten-fold cross-validation) |
| Word2Vec, PS-BERT | `holdings` | TBD |
| OS-BERT | `holdings` | TBD |
| Text embeddings (OpenAI, Cohere) | `firm_names` | CRSP company name of each firm, 2022Q4 only; see [Text-based embeddings](#text-based-embeddings) |
| Placebo | `holdings` (firms only) | Random N(0, 1) draws; see [Placebo embeddings](#placebo-embeddings) |

## Model outputs (common format)

Every embedding model writes the same three tables and a metadata file, one file per model and quarter, under `_data/embeddings/`: they are model outputs that the benchmarks read.

| Table | Path | One row per | Columns |
|---|---|---|---|
| `asset_embeddings` | `_data/embeddings/{model}/asset/YYYYQn.parquet` | firm | `quarter`, `permco`, `emb_0` … `emb_{K-1}` |
| `investor_embeddings` | `_data/embeddings/{model}/investor/YYYYQn.parquet` | investor | `quarter`, `investor_id`, `emb_0` … `emb_{K-1}` |
| `components` | `_data/embeddings/{model}/components/YYYYQn.parquet` | embedding dimension | `quarter`, `k`, `singular_value`, `explained_variance_ratio`, `cumulative_explained_variance` |
| `metadata` | `_data/embeddings/{model}/metadata/YYYYQn.json` | run | see [Run metadata](#run-metadata) |

- Keys are unique and non-null, and every `emb_*` value is finite.
- `asset_embeddings` has exactly the firms of `_data/preprocessed/holdings/YYYYQn.parquet`, and `investor_embeddings` exactly its investors. The relative valuation benchmark already accepts `asset_embeddings` as is ([handoff §5](q4_firm_matching_valuation_handoff.md#5-interface-for-asset-embeddings)).
- `emb_0` is the first (most important) dimension. For nested models (PCA), a model with K dimensions is the first K columns.
- `components` is written only by models that have one (the PCA variants). `k` is the dimension number (1 = `emb_0`), so `cumulative_explained_variance` at `k` is the share explained by a model with `k` dimensions. It produces Figure 3 directly.
- Embeddings from different quarters are **not comparable** without alignment: each quarter is estimated separately, and the embeddings are identified only up to rotation and sign.

### Run metadata

Each run writes a JSON file recording what it used and what it wrote, so anyone can check that two runs match:

| Key | Content |
|---|---|
| `input` | path of the holdings file (relative to `DATA_DIR`), `file_sha256` (hash of the file), `content_sha256` (hash of `investor_id`, `permco` and `dollar_holding`, sorted, so it is the same for the same data in another row order or Parquet version), and the position, investor and firm counts |
| `parameters` | `n_dimensions`, `min_degree`, `winsor_quantiles`, `blas_threads` |
| `code` | script, git `commit`, and `dirty` (true if tracked files differed from the commit) |
| `versions` | Python, numpy, pandas, pyarrow |
| `outputs` | SHA-256 of each table written |
| `created_at` | UTC time of the run |

To compare your run with a colleague's: equal `content_sha256` means the same input data; equal output hashes (with the versions pinned in `uv.lock`) mean the same embeddings. The saved-output tests fail if the preprocessed holdings changed after the embeddings were estimated.

`{model}` is one of `rs_binary`, `rs_ranks`, `rs_l_0`, `rs_l_min` (implemented first), `openai`, `cohere` (text-based, asset table only), `placebo`, later `rs_l`, `word2vec`, `ps_bert`, `os_bert`.

## Recommender system embeddings

PCA variants of the recommender system: RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min.

- **Script:** `src/embeddings/make_rs_embeddings.py`
- **Run:** `uv run python src/embeddings/make_rs_embeddings.py --quarter 2022Q4 --model rs_l_min`. One quarter and one variant per run, about 3 seconds each. `uv run doit rs_embeddings` runs every quarter × variant as subtasks (`rs_embeddings:rs_l_min:2022Q4`, …).
- **Tests:** `uv run pytest tests/test_rs_embeddings.py`
- **Figure 3:** `uv run doit figures:figure03_rs_variance_explained` (or `uv run doit figures` for every figure) (`src/embeddings/plot_figure3.py`) averages the `components` tables of every estimated quarter and writes `_output/figures/figure03_rs_variance_explained/figure03_rs_variance_explained.{png,pdf,csv}`.
- **Reads:** `_data/preprocessed/holdings/YYYYQn.parquet` only
- **Writes:** the three tables of [Model outputs](#model-outputs-common-format)
- **Paper reference:** Section 3.2 (pp. 12–13), equation (7); Table 1; Appendix B, step 4 (normalization); Appendix D.1.3 (centered log holdings); Section 6.1 and Figure 3 (explained variance)
- **Not covered here:** RS-L, which estimates equation (7) on positive positions only, with regularization chosen by ten-fold cross-validation. It is not nested in K, so it needs a separate estimate for each dimension. It will be specified separately.

### Input

| Column | Use |
|---|---|
| `quarter` | Quarter-end date, the same in every row |
| `investor_id` | Matrix row |
| `permco` | Matrix column |
| `dollar_holding` | Ranks (RS-Ranks) |
| `log_h` | Centered log holdings (RS-L-0, RS-L-Min) |

Other columns are ignored. The script raises an error unless `(investor_id, permco)` is unique, `dollar_holding` is positive and finite, `log_h` equals `log(dollar_holding)`, every investor holds at least 20 firms, and every firm has at least 20 investors. These are the layer 3 guarantees; checking them prevents a model from silently using a different sample.

### Steps

1. **Build the matrix** `H` of size I × A (investors × firms), rows sorted by `investor_id` and columns sorted by `permco`. It is built in memory and never written to disk: it takes a few seconds to rebuild and is about 200 MB dense per variant and quarter. Cells depend on the variant:

   | Variant | Held position (a ∈ N_i) | Zero position |
   |---|---|---|
   | `rs_binary` | 1 | 0 |
   | `rs_ranks` | percentile rank within the investor: rank of `dollar_holding` / \|N_i\|, so the largest position is 1 and the smallest is 1/\|N_i\|. Ties get the average rank | 0 |
   | `rs_l_0` | centered log holding ĥ_ia (step 2) | 0 |
   | `rs_l_min` | centered log holding ĥ_ia (step 2) | min of ĥ_ia over the investor's positions |

2. **Centered log holdings ĥ** (RS-L-0 and RS-L-Min only), computed on held positions only, following Appendix D.1.3:
   1. Subtract the median of `log_h` by investor.
   2. Subtract the median of the result by firm.
   3. Winsorize at the 2.5th and 97.5th percentiles of all positions in the quarter.
   4. Recenter: subtract the mean by investor (δ_i), then the mean of the result by firm (δ_a).

   Section 3.2 describes only the mean-based fixed effects (step 4). We follow D.1.3, which is the more detailed description of the implementation.

3. **Remove the asset fixed effect.** Subtract each column's mean from `H` (the mean over all I investors, zeros included). This is δ_a in equation (7), and it makes the decomposition a standard PCA. The investor fixed effect is not estimated: the paper sets δ_i = 0 for RS-Binary, and for RS-L-0 and RS-L-Min ĥ has already had it removed in step 2.

4. **Decompose.** Exact thin SVD of the centered matrix, `H_c = U S Vᵀ` (`numpy.linalg.svd`, `full_matrices=False`). Being exact, it needs no random seed and also gives every singular value, which the explained variance needs. The script caps OpenBLAS at 8 threads: with one thread per core, Apple Silicon machines run the SVD about 50 times slower.

5. **Normalize** (Appendix B, step 4) so that (1/A) xᵀx = I_K:
   - asset embeddings x = √A · V[:, :K]
   - investor embeddings λ = U[:, :K] · S[:K] / √A

   so that H_c ≈ λ xᵀ.

6. **Fix the sign** of each dimension so that its largest asset embedding in absolute value is positive. This makes runs reproducible. It does **not** align quarters.

7. **Keep K = 128** dimensions. PCA is nested, so the base (4 or 6) and large (10) models are the first columns of the same estimate.

8. **Explained variance:** `explained_variance_ratio` for dimension k is s_k² / Σ_j s_j², where the sum runs over all singular values, so the denominator is the total variance of `H_c`.

### Check against the paper (2022)

Share of the variance of the holdings explained (`cumulative_explained_variance`), average of the four quarters of 2022. Section 6.1 reports, for K = 128 and averaged over 2005–2022, 63% for RS-L-0 and 83% for RS-L-Min, with RS-L-Min first and RS-Ranks second.

| Model | K = 4 | K = 10 | K = 128 |
|---|---|---|---|
| RS-Binary | 47.8% | 54.6% | 74.2% |
| RS-Ranks | 48.2% | 55.6% | 77.5% |
| RS-L-0 | 25.7% | 33.5% | 63.4% |
| RS-L-Min | 66.7% | 71.4% | 84.6% |

### Open points

- **Investor fixed effect in RS-Ranks.** The paper sets δ_i = 0 explicitly only for RS-Binary. For RS-Ranks it says only "PCA". We use plain PCA (columns centered only) for both. If Figure 3 does not match the paper for RS-Ranks, try also removing row means.

## Text-based embeddings

Embeddings of the firm names from OpenAI and Cohere (Section 5.2 and Appendix D.2). They are the "Cohere" and "OpenAI" methods of Figures 4 and 7.

- **Scripts:** `src/embeddings/make_openai_embeddings.py` and `src/embeddings/make_cohere_embeddings.py`, one per provider so they run in parallel. Shared code is in `src/embeddings/text_embeddings.py`.
- **Run:** `uv run doit -n 2 -P thread text_embeddings` (subtasks `text_embeddings:openai:2022Q4` and `text_embeddings:cohere:2022Q4`), or each script alone. They need `OPENAI_API_KEY` and `COHERE_API_KEY` in `.env`; without its key, a subtask fails with a one-line message saying so.
- **Tests:** `uv run pytest tests/test_text_embeddings.py` (fake clients, no API calls)
- **Reads:** `_data/preprocessed/firm_names/YYYYQn.parquet` only
- **Writes:** `_data/embeddings/{openai,cohere}/asset/YYYYQn.parquet` and `metadata/YYYYQn.json`. There is no investor or components table: a text model embeds firms only, and is not a PCA.
- **Quarter:** only `PAPER_CROSS_SECTION_QUARTER` in `settings.py` (2022Q4), the paper's single cross section, also used by Figures 4, 7 and 12 and Table 2 (`uv run doit tables:table02_openai_nearest_firms`, written to `_output/tables/table02_openai_nearest_firms/`). It is a constant apart from the sample period, so it stays 2022Q4 when `END_DATE` is extended, and the results compare with the paper. The text embeddings are current snapshots, and using them in earlier quarters would be a look-ahead bias (Section 5.2). If the sample period does not include the quarter, the doit subtasks fail and say why.

| | OpenAI | Cohere |
|---|---|---|
| Model | `text-embedding-3-large` | `embed-english-v3.0`, `input_type="clustering"` |
| Dimensions | 3,072 (full) | 1,024 |
| Text | `name` of `firm_names`: CRSP `issuernm` of the firm's largest share class at the quarter end, as is (upper case) | same |
| Per request | ≤ 2,048 inputs, ≤ 8,192 tokens per input, ≤ 300,000 tokens; batches of 512 | ≤ 96 texts, ≤ 512 tokens per text; batches of 96, `truncate="NONE"` |
| Per minute | Free tier (the lowest): 100 requests, 40,000 tokens | 2,000 inputs (trial and production); trial keys also 1,000 calls per month |
| One run of 2,094 names | 5 requests, about a minute | 22 calls, about a minute and a half |

Limits checked on 2026-12-03 in the API references and rate limit pages linked in each script. The scripts stay at 80% of each per-minute limit with a sliding one-minute window, whatever the tier of the key. For OpenAI, the tokens of a request are bounded by the UTF-8 bytes of its texts (each byte-level BPE token is at least one byte). On a 429, both SDKs retry up to 5 times, following `Retry-After`.

- The vectors are saved as the API returns them, not normalized again; the metadata records the range of their L2 norms. The paper uses cosine similarity.
- **The APIs are called once.** A run is skipped while the saved output has the same names (`content_sha256`), the same parameters and unchanged files; `--refresh` forces a new download. This avoids paying twice and keeps the results fixed if a provider changes its model.
- The 4 and 10 dimensional versions of Figure 7 need no other download: for OpenAI, asking for fewer `dimensions` is the same as keeping the first ones and normalizing again. The paper reduces Cohere with UMAP.
- **Run metadata:** as for the RS embeddings, plus `api` (requests or calls, tokens, time, time waited for the rate limits) and `checks` (L2 norms). `input` hashes `permco` and `name`.
- **Table 2:** `uv run doit table2` (`src/embeddings/make_table2.py`) writes the ten closest firms to Apple, Citigroup and Walmart by the cosine similarity of the OpenAI embeddings to `_output/table2_openai_nearest_firms.{csv,tex}`; `--model cohere` gives the same table for Cohere. On 2026-12-03 it matched the paper: Citigroup and Walmart 10 of 10 in the same order; Apple 9 of 10, because BlackBerry (4th, not in the paper's table) pushes Appfolio to 11th. BlackBerry is probably not in the paper's FactSet sample.
- **Differences from the paper:** the paper downloaded the embeddings in March 2024. The same model name does not guarantee the same vectors today. `embed-english-v3.0` may be retired in 2027 (third-party trackers list 2027-02-15; Cohere's docs gave no date on 2026-12-03).

## Placebo embeddings

Random vectors that carry no information (Section 5.2, Table 1: "random N(0, 1) vectors, same dimension as the base model"). Every benchmark should score the placebo near 0; a clearly positive score means the training and test samples leak into each other.

- **Script:** `src/embeddings/make_placebo_embeddings.py`
- **Run:** `uv run python src/embeddings/make_placebo_embeddings.py --quarter 2022Q4`. `uv run doit placebo_embeddings` runs every quarter of `task_preprocess` as subtasks (`placebo_embeddings:2022Q4`, …).
- **Tests:** `uv run pytest tests/test_placebo_embeddings.py`
- **Reads:** the `permco` of `_data/preprocessed/holdings/YYYYQn.parquet` only, so the placebo has exactly the firms of the RS models
- **Writes:** `asset` and `metadata` of [Model outputs](#model-outputs-common-format). No `investor` or `components` tables: the placebo embeds firms only and is not a PCA.

### Steps

1. **Firms.** The unique `permco` of the quarter's holdings, sorted, so the result does not depend on the row order of the input.
2. **Seed.** Root seed `ROOT_SEED = 32800` (a nod to FINM 32800). Each quarter has its own stream, `np.random.SeedSequence(32800, spawn_key=(year, quarter))` with NumPy's default PCG64 generator, so a quarter's draws do not depend on which other quarters were run, or in which order.
3. **Draw** K = 128 independent standard normals per firm, one dimension at a time (the rows of a K × A draw), so the first k columns are the same whatever K the run uses. The base (4 or 6) and large (10) models are the first columns, as for the PCA models.
4. **No normalization.** The draws are saved as drawn; the benchmarks standardize the embeddings anyway.

The metadata records `firms_sha256` (hash of the sorted permcos) and `n_firms` as input, and `n_dimensions`, `distribution`, `root_seed`, `spawn_key` and `bit_generator` as parameters. With the same firms and the numpy version of `uv.lock`, two runs write the same file.

### Relation to the relative valuation pilot

`src/valuation/relative_valuation.py` still draws its own four-dimensional placebo (`placebo_4`) inside the pilot, also with seed 32800 but not from this stream. When the benchmarks read `_data/embeddings/`, they should use this placebo instead, so every benchmark scores the same draws.

## Benchmark inputs

Each benchmark keeps its data in `_data/benchmarks/{benchmark}/`: the split, the cases it scores, and the results (scores of each model). Its figure goes in `_output/figures/` (Figures 5–7 for relative valuation, 9 for return comovement, 12–13 for the managed portfolio benchmark). The relative valuation pilot still writes to `_output/relative_valuation/{quarter}/`; it should move to `_data/benchmarks/relative_valuation/`.

| Benchmark | Built from | Input |
|---|---|---|
| Relative valuation (RV) | `firm_quarterly`, optional `asset_embeddings`, shared firm split | See the Q4 team handoff below |
| Return comovement (RC) | `firm_monthly` (layer 2), `firm_quarterly` and the saved `asset_embeddings` of quarter t − 1 | See [Return comovement benchmark](#return-comovement-benchmark) |
| Portfolio prediction (MP) | `holdings`, `asset_embeddings`, `investor_embeddings`, `splits` | TBD |

## Return comovement benchmark

Do firms that are close in embedding space move together? The return comovement (RC) benchmark of Section 4.2 (eqs. 16–17) explains the cross section of monthly returns in quarter t by the asset embeddings of quarter t − 1. Figure 9 reports it over 2005Q1–2022Q4 (Section 7.2), Figure 10 with the characteristics added, Figure 11 at high dimensions.

- **Scripts:** `src/holdings_pipeline/clean_firm_monthly.py` (layer 2: `firm_monthly`), `src/benchmarks/return_comovement.py`; figures `src/benchmarks/plot_figure9.py`, `plot_figure10.py` and `plot_figure11.py`
- **Run:** `uv run doit firm_monthly return_comovement figures:figure09_return_comovement figures:figure10_return_comovement_emb_plus_chars figures:figure11_return_comovement_high_dim`. One subtask per return quarter (`return_comovement:2022Q4`, about 5 seconds each) and `return_comovement:summary`, which pools them. By hand: `uv run python src/benchmarks/return_comovement.py --quarter 2022Q4`, then `--summary`, then the plot scripts.
- **Tests:** `uv run pytest tests/test_firm_monthly.py tests/test_return_comovement.py tests/test_plot_figure9_11.py`
- **Quarters:** every return quarter t with t − 1 and t in the sample (2022Q2–2022Q4 for the 2022 sample: 9 months). The summary has two windows: `paper`, the return quarters of the paper's sample, `PAPER_SAMPLE_QUARTERS` in `settings.py` (t − 1 and t in 2005Q1–2022Q4), which Figure 9 draws; and `sample`, every quarter scored. They are equal while the sample is inside 2005–2022.
- **Reads:** `_data/clean/crsp/firm_monthly.parquet` (the months of t), `_data/preprocessed/firm_quarterly/` (t − 1: the universe and the characteristics), and the saved asset embeddings of t − 1 in `_data/embeddings/`: `placebo`, the four RS variants, and, when they exist, `rs_l_k{K}` and `word2vec_k{K}` (one estimate per K)
- **Scope:** Placebo, Beta, Chars, RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min, at K = 6 and 10; RS-L-Min also at 4, 8, 16, 32, 64, 128 (Figure 11); every large model plus the six characteristics (Figure 10). RS-L and Word2Vec are left out (with a warning) until their embeddings are saved. OS-BERT (Figure 11) is not replicated.

### `firm_monthly`

One row per month × firm (`permco`): `ret`, `me` (millions of USD), `n_securities`, `n_return_securities`. Built from the raw CRSP v2 monthly files of the sample years (`task_crsp`). Securities: the common stocks of `clean_s12.py` (`common_stock_mask`), the ones the holdings are linked to. A firm's return is the mean of its securities' `mthret`, weighted by their market cap at the end of the previous month (the current month's for a security's first month or after a gap). CRSP v2 `mthret` already includes the delisting return. Its `me` equals JKP's `me` for every firm of the 2022Q4 universe.

### Steps

1. **Universe:** the firms of the preprocessed tables of t − 1. Their returns in each month of t come from `firm_monthly`; a firm without a return in a month (it delisted, or left the exchanges) drops out of that month only. 2022: 2,064–2,080 firms, of which 2,048–2,078 have a return in a given month.
2. **Split** the firms once, for every model: `train_test_split` of the sorted `permco`, 20% test, seed 32800. 2022Q4: 1,664 training and 416 test firms.
3. **Asset embeddings x_a** of t − 1: the saved embeddings (first K columns for the nested PCA models and the placebo), `beta_60m` for Beta, the six characteristics of Table 1 for Chars (`beta_60m`, `log_me`, −`log_be_me`, `at_gr1`, `gp_at`, `ret_12_1`; the last four winsorized at 1/99%). Every column is standardized across the universe.
4. **Eq. (16)**, month by month: a ridge regression of `ret` on [1, x_a] over the training firms, intercept δ_m not penalized.
5. **Ridge penalty:** one per model, K and quarter ("In each quarter, we … estimate the ridge penalty by ten-fold cross validation within the training sample"): the value of `logspace(-2, 6, 17)` with the highest cross-validated R², the mean over the quarter's months of eq. (17) on the out-of-fold residuals. Folds are of training firms (seeded by quarter), the same in the three months.
6. **Eq. (17):** R²_m = 1 − Var(r − β̂'x − δ̂) / Var(r) over the test firms with a return in month m. RC averages R²_m over the months (eq. 17 averages over all M months of the sample).
7. **Standard errors:** 1,000 bootstrap resamples of the test firms per quarter, the same draws for every model, so the SE of a difference between two models is that of the paired differences (`summary/differences`). The summary also gives `rc_se_months`, the SD of the monthly R² over √M.

### Choices where the paper is silent

- **No leakage from the embeddings.** The saved embeddings are estimated on every firm, the test firms included. They use holdings of t − 1 only, never returns, so they carry no information about the test returns. The run checks that test and training firms are disjoint, and the tests check that changing the test returns moves neither the penalty nor the training fit.
- **One penalty per quarter**, shared by the three months, as the paper's "in each quarter". Choosing it by the mean cross-validated R², rather than the pooled squared error, weights the months as eq. (17) does.
- **Var, not sums of squares.** Eq. (17) divides variances, so an error in δ_m does not count. `rc_sse` (1 − Σe² / Σ(r − r̄)²) is in the results as a diagnostic. Under Var, a fully shrunk placebo scores exactly 0; the paper's −0.004 is closer to our `rc_sse` for the placebo (−0.002), which may be how the authors computed it.
- **Returns are not winsorized**, and firms are weighted equally, as eq. (17) states.
- **The paper's window:** its embeddings start in 2005Q1 (Appendix D.1.3), so its first return quarter is 2005Q2. We read "2005.Q1 to 2022.Q4" as t − 1 and t both inside it.

### Outputs

In `_data/benchmarks/return_comovement/`, one file per return quarter t:

| Table | One row per | Columns |
|---|---|---|
| `split` | firm | `quarter`, `embedding_quarter`, `permco`, `split` (`train`, `test`) |
| `alpha_cv` | model × spec × K × alpha | `cv_r2`, the cross-validated eq. (17) |
| `monthly` | model × spec × K × month | `r2` (eq. 17), `r2_sse`, `alpha`, `intercept`, firm counts |
| `predictions` | model × spec × K × test firm-month | `ret`, `fitted` |
| `bootstrap` | model × spec × K × month × draw | `r2` of the resample |
| `results` | model × spec × K | `rc`, `rc_se`, `alpha`, `size` (`base`, `large`, `high_dim`, `plus_chars`), `spec` (`embeddings`, `plus_chars`), the diagnostics `rc_sse`, `rc_ols`, and `sample_sha256` |
| `metadata` (json) | run | input hashes, parameters, checks, git state, versions, output hashes |

and in `summary/`: `results` (model × spec × K × window: `rc`, `rc_se`, `rc_se_months`, `n_months`, the window's quarters), `differences` (pairs: `rc_diff`, `rc_diff_se`, `z`) and `metadata.json`. A result not scored in every quarter of a window is left out of it, with a warning, so every row averages the same months. `summary/results` is declared in `chartbook.toml` (`return_comovement_results`).

The run raises after saving if the placebo's RC exceeds 0.01 (it warns above 0.005), and before scoring if a month has fewer than 20 training or test firms with a return. It warns for a model left out and for a penalty on the edge of its grid (except the placebo's, expected at the top).

Figure: `_output/figures/figure09_return_comovement/`, `.png`, `.pdf` and `.csv` (with the paper's values, measured from the pixels of its figure: 0.01 = 71 pixels, within about 0.0005). Placebo, Beta and Chars are single bars in a third colour, as in the paper (Placebo at 6 dimensions). The whiskers are 95% bootstrap intervals of each RC; for a comparison, use the paired SEs of `summary/differences`.

Figure 10: `_output/figures/figure10_return_comovement_emb_plus_chars/`. For each large model, its RC alone (the large bar of Figure 9) and with the six characteristics in the same regression (`spec` = `plus_chars`). Placebo (at 10 dimensions), Beta and Chars are single bars, as in the paper. The placebo plus the characteristics is in the CSV but not drawn, also as in the paper.

Figure 11: `_output/figures/figure11_return_comovement_high_dim/`. RS-L-Min at K = 4 to 128 with its 95% band, and Chars as a dotted line. OS-BERT, the paper's second line, is not replicated; the paper's RS-L-Min and OS-BERT lines are drawn thin for reference.

The paper's values of both figures are measured from the pixels of the rendered figures (Figure 10: 0.01 = 63 pixels; Figure 11: the markers, 0.01 = 75 pixels; within about 0.001), and Figure 10's embeddings-only bars agree with Figure 9's large bars.

### Check against the paper (2022Q2–2022Q4)

| Model | Ours, base / large | Paper, base / large (2005–2022, approx.) |
|---|---|---|
| Placebo | −0.000 / 0.000 | −0.004 |
| Beta | 0.032 | 0.020 |
| Chars | 0.079 | 0.053 |
| RS-Binary | 0.032 / 0.055 | 0.017 / 0.030 |
| RS-Ranks | 0.023 / 0.050 | 0.015 / 0.029 |
| RS-L-0 | 0.020 / 0.033 | 0.010 / 0.018 |
| RS-L-Min | 0.038 / 0.056 | 0.020 / 0.035 |

Bootstrap SEs: 0.004–0.007 for the RS models, 0.011 for Chars; the paired SE of a difference between two RS models is 0.002–0.005 at the same K (up to 0.006 between a base and a large model). Across the 9 months the R² varies much more (`rc_se_months` 0.007–0.019): with three quarters, these are point estimates of a noisy average.

The levels are 1.5–2 times the paper's, plausibly because 2022, a year of large factor moves, has more cross-sectional comovement than the 2005–2022 average. The orderings are the paper's:

- **Placebo** is 0 and **Beta** is about 0.03; **Chars** is above every base and large RS model (by 0.022 over RS-L-Min large, paired SE 0.011).
- **Base and large RS order:** RS-L-Min > RS-Binary > RS-Ranks > RS-L-0 in both, as in the paper; RS-L-Min is the best large model (by 0.002 over RS-Binary, SE 0.004, so not distinguishable here).
- **Embeddings plus characteristics (Figure 10):** every RS model plus Chars beats Chars alone (RS-L-Min + Chars by 0.024, SE 0.004), and the placebo plus Chars does not (−0.004, SE 0.003). Ours, the combined models score 0.090–0.103 against Chars' 0.079; the paper's, 0.056–0.063 against 0.053.
- **High dimensions (Figure 11):** RS-L-Min rises from 0.028 (K = 4) to 0.116 (K = 64) and 0.118 (K = 128), above Chars from K = 32 (K = 16: 0.075 against 0.079; the gap is significant from K = 64, +0.037, SE 0.011) (paper: 0.015 to a peak of 0.072 at K = 64, 0.065 at 128).

## Initial relative valuation pilot

The method, run steps, input/output contract, embedding interface, Q4 results,
and unresolved S12/S34 overlap are consolidated in the
[Q4 team handoff](q4_firm_matching_valuation_handoff.md).
