# Layer 4: Models and Benchmarks

> **Status:** The relative valuation benchmark is implemented (`uv run doit relative_valuation`). The PCA recommender system (RS) embeddings are implemented (`uv run doit rs_embeddings`), and so are the RS-L embeddings (`uv run doit rs_l_embeddings`) and the text-based embeddings of the firm names (`uv run doit -n 2 -P thread text_embeddings`). The placebo embeddings are implemented (`uv run doit placebo_embeddings`), and so are the return comovement benchmark with Figures 9, 10 and 11 (`uv run doit return_comovement`) and the managed portfolio benchmark with Figures 12 and 13 (`uv run doit managed_portfolio`), except for RS-L and Word2Vec, which the return comovement benchmark scores once their embeddings are saved. The other layer 4 interfaces remain to be designed.

Return comovement is a retrospective association, not a point-in-time trading
backtest. The runner verifies embedding metadata against current holdings and
asset files, and records retained S12 investor FDATE coverage and late vintages.
FDATE is not a verified public release date. A point-in-time sensitivity requires
rebuilding preprocessing and embeddings using a justified as-of information
set; filtering after fitting full-sample embeddings would not remove leakage.
See [Timing: a retrospective benchmark](#timing-a-retrospective-benchmark).

The return benchmark uses a deterministic 80/20 split of sorted firm IDs;
sharing the identical split with relative valuation is optional, not assumed
to be a paper requirement. It selects one ridge penalty per model and quarter
using the mean cross-validated score over the three months; this is an
interpretation of the paper's quarterly wording. Its primary score uses the
variance ratio of equation (17), while SSE R² is a separate diagnostic, as in
the relative valuation benchmark. Only return quarters with both t and t-1
inside the configured sample are included: a 2022-only run covers Q2–Q4,
not the paper's full historical interval. Figure period labels show the
actual included window.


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
| Recommender system, RS-L | `holdings` | Held positions only, as sparse matrices built in memory; see [RS-L embeddings](#rs-l-embeddings) |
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
- `emb_0` is the first (most important) dimension. For nested models (PCA, placebo), a model with K dimensions is the first K columns. A model that is not nested (RS-L) is estimated separately for each K, and each K is its own `{model}`, such as `rs_l_k4`, so every model keeps this format.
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

`{model}` is one of `rs_binary`, `rs_ranks`, `rs_l_0`, `rs_l_min` (implemented first), `rs_l_k4`, `rs_l_k6`, `rs_l_k10` (RS-L, one per K), `openai`, `cohere` (text-based, asset table only; their versions reduced to K for Figure 7 are in subfolders, `openai/truncate_k4`, `cohere/umap_k4`, …, see [Text-based embeddings](#text-based-embeddings)), `placebo`, later `word2vec`, `ps_bert`, `os_bert`.

## Recommender system embeddings

PCA variants of the recommender system: RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min.

- **Script:** `src/embeddings/make_rs_embeddings.py`
- **Run:** `uv run python src/embeddings/make_rs_embeddings.py --quarter 2022Q4 --model rs_l_min`. One quarter and one variant per run, about 3 seconds each. `uv run doit rs_embeddings` runs every quarter × variant as subtasks (`rs_embeddings:rs_l_min:2022Q4`, …).
- **Tests:** `uv run pytest tests/test_rs_embeddings.py`
- **Figure 3:** `uv run doit figures:figure03_rs_variance_explained` (or `uv run doit figures` for every figure) (`src/plots/plot_figure3.py`) averages the `components` tables of every estimated quarter and writes `_output/figures/figure03_rs_variance_explained/figure03_rs_variance_explained.{png,pdf,csv}`.
- **Reads:** `_data/preprocessed/holdings/YYYYQn.parquet` only
- **Writes:** the three tables of [Model outputs](#model-outputs-common-format)
- **Paper reference:** Section 3.2 (pp. 12–13), equation (7); Table 1; Appendix B, step 4 (normalization); Appendix D.1.3 (centered log holdings); Section 6.1 and Figure 3 (explained variance)
- **Not covered here:** RS-L, which is not a PCA; see [RS-L embeddings](#rs-l-embeddings).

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

## RS-L embeddings

The last recommender system variant (Section 3.2, p. 13; Table 1): equation (7) on log dollar holdings, summed over **held positions only** (the intensive margin), estimated by alternating least squares (Appendix B) with the regularization chosen by ten-fold cross-validation. It is used in the benchmarks (Figures 5–7, 9, 10, 12), not in Figure 3.

- **Script:** `src/embeddings/make_rs_l_embeddings.py`. It imports the shared steps (input checks, centered log holdings, the RS-L-0 PCA, the metadata helpers) from `make_rs_embeddings.py`.
- **Run:** `uv run python src/embeddings/make_rs_l_embeddings.py --quarter 2022Q4 --dimensions 4`. One quarter and one K per run: about 20 s for K = 4, 35 s for K = 6 and 75–95 s for K = 10 in the quarters of 2022, about 2 minutes a quarter for the three. Other jobs on the machine slow it down a lot: a 2022Q4 run with K = 10 took 308 s while another project's jobs held the load average near 50. A run uses every core, so run them one at a time: `uv run doit rs_l_embeddings` runs every quarter × K as subtasks (`rs_l_embeddings:k4:2022Q4`, …).
- **Tests:** `uv run pytest tests/test_rs_l_embeddings.py`
- **Reads:** `_data/preprocessed/holdings/YYYYQn.parquet` only, with the same input checks as the PCA variants
- **Writes:** `asset`, `investor` and `metadata` of [Model outputs](#model-outputs-common-format) to `_data/embeddings/rs_l_k{K}/`, for K = 4, 6, 10. No `components` table: RS-L is not a PCA.
- **Paper reference:** Section 3.2 (pp. 12–13), equation (7); Table 1; Appendix B, equations (B1)–(B9); Appendix D.1.3

### Objective

Equation (B1) without the target task (ϕ = 0):

ϕ_h Σ_i Σ_{a ∈ N_i} (h_ia − λ_iᵀx_a − δ_i − δ_a)² + η_λ/(IK) Σ_i λ_iᵀλ_i + η_x/(AK) Σ_a x_aᵀx_a,

with ϕ_h = 1/(N_h σ_h²), N_h the number of held positions and σ_h² the variance of h over them. The first term is the mean squared error as a share of the variance of h. The fixed effects are not regularized.

### Steps

1. **Input h:** the centered, winsorized log holdings ĥ of Appendix D.1.3 on the held positions, exactly as for RS-L-0 and RS-L-Min ([step 2 above](#steps)). Appendix D.1.3 applies to the whole sample, and the ALS still estimates δ_i and δ_a.
2. **Start at RS-L-0** (Appendix B): the K-dimensional PCA of ĥ with zeros at the positions not held, its asset fixed effect (the column means, which are zero on the full sample because ĥ has firm means zero) and δ_i = 0. Only K singular vectors are needed, so a truncated SVD (`scipy.sparse.linalg.svds`, ARPACK, fixed start vector) of the sparse matrix with its column means removed replaces the full dense SVD of the PCA script; a test checks that the two agree to 10⁻¹⁰.
3. **Iterate** the investor step (B4), which solves for (λ_i, δ_i) given (x_a, δ_a), and the asset step, which solves for (x_a, δ_a) given (λ_i, δ_i). Each is a ridge regression per investor or firm, with a (K + 1) × (K + 1) system (solved by Cholesky) and no penalty on the fixed effect. **(B8) as printed has a typo:** it writes λ̄ᵀλ̄ over every investor, but the first-order condition (B7) multiplies the whole residual by 1(a ∈ N_i), so its solution sums λ̄_i λ̄_iᵀ only over the investors that hold a. We solve (B7); a test checks both first-order conditions at the converged fit. The two steps are compiled with numba and run in parallel over investors or firms; each system is solved on its own, so the result does not depend on the number of threads. Dividing the first-order conditions by ϕ_h turns the penalties into ridges of η_λ N_h σ_h²/(IK) and η_x N_h σ_h²/(AK). Stop when the objective falls by less than `TOL` = 10⁻⁶ of its value in one iteration (at most `MAX_ITER` = 1,000 iterations).
4. **Cross-validate (η_λ, η_x)** over ten folds of the held positions, **stratified by investor**: each investor's positions are shuffled and dealt to the folds in turn, so every investor keeps at least 90% of its positions (rounded down, so at least 18) for training. Each fold is held out in turn; the model is estimated on the other positions, starting from RS-L-0 on those same positions, and predicts the held-out ĥ. The chosen η minimizes the mean squared error averaged over the folds. The folds are seeded with `np.random.SeedSequence(32800, spawn_key=(year, quarter))`, the same for every K, so a quarter's folds do not depend on what else was run.
5. **One η, not two.** Scaling λ by c and x by 1/c leaves the fit unchanged, and the penalty is then minimized at a c that makes it depend on η_λ and η_x only through their product. Every pair with the same product gives the same predictions as η_λ = η_x = √(product), so the search is over η_λ = η_x = η, on the grid `ETA_GRID` = {0.01, 0.03, 0.1, 0.3, 1, 3, 10}. A test checks the invariance numerically. The run warns if the chosen η is on the edge of the grid; 0.01 was added because 2022Q3 with K = 4 chose 0.03 when the grid started there.
6. **Re-estimate** on all held positions at the chosen η, from RS-L-0.
7. **Normalize** (Appendix B, step 4): scale and rotate so that (1/A) xᵀx = I_K, keeping λxᵀ unchanged. Of the rotations that keep this, take the one that makes λᵀλ diagonal with decreasing elements, so `emb_0` is the dimension that explains the most variance, as in PCA.
8. **Fix the sign** of each dimension as for the PCA variants (largest asset embedding in absolute value positive).

### Choices the paper does not state

- **Fold unit:** held positions, stratified by investor, as is usual for recommender systems (a held-out investor or firm would have no embedding to predict with).
- **Grid, and per quarter:** the paper gives neither. η is chosen separately for each quarter and K, like the estimation itself. η = 0 is left out: on 2022Q4 with K = 10 the unregularized fit has a held-out error about 40 times the variance of ĥ, because an investor keeps as few as 18 training positions for K + 1 parameters.
- **Every fit starts from RS-L-0**, as Appendix B says, including each η of the cross-validation. Starting each η from the solution of the previous (larger) η halves the iterations but changes the result: on 2022Q4 with K = 4, η = 10 shrinks the embeddings to zero, and the fits at η = 3 and η = 1 that start there stay stuck (held-out error 0.491 instead of 0.416 and 0.332).
- **Speed:** each half-step is one ridge regression per investor or firm, run in parallel with numba (capped at 10 threads: the efficiency cores of Apple Silicon slow the others down). The layouts by investor and by firm are built once per sample and shared by the RS-L-0 start and the seven η. The kernels are limited by memory, so what is left is the number of iterations, about 10,000 a quarter for the three K.
- **Convergence:** relative fall in the objective. The cross-validation fits use `CV_TOL` = 10⁻⁵: on one fold of 2022Q4 with K = 10, 10⁻⁶ moved the held-out errors by at most 0.3% of the variance of ĥ, did not change their ranking, and took 2 to 3 times longer.

### Run metadata

As for the PCA variants, plus `n_folds`, `folds`, `eta_grid`, `root_seed`, `tol`, `cv_tol` and `max_iter` under `parameters`, scipy under `versions`, and an `estimation` key: the chosen `eta_lambda` and `eta_x`, the mean held-out error (and its standard deviation across folds, and the mean number of iterations) for every η, whether every fit converged, and the final fit's iterations, objective and in-sample R² of ĥ.

### First run (2022Q4)

10,662 investors × 2,088 firms, 1.43 million held positions, variance of ĥ 0.567. Held-out mean squared error of ĥ, mean of the 10 folds (chosen η in bold):

| K | η = 0.01 | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 | Final fit: iterations, in-sample R² |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.2986 | 0.2973 | **0.2969** | 0.3024 | 0.3315 | 0.4156 | 0.4914 | 128, 0.522 |
| 6 | 0.2863 | 0.2832 | **0.2811** | 0.2831 | 0.3033 | 0.3756 | 0.4913 | 201, 0.569 |
| 10 | 0.2845 | 0.2746 | 0.2673 | **0.2642** | 0.2727 | 0.3219 | 0.4434 | 136, 0.621 |

The chosen η is inside the grid for every K, and in every quarter of 2022: 0.1 for K = 4 and 6 (0.03 for K = 4 in 2022Q3, by 0.0002, well below the standard deviation across folds of about 0.002), 0.3 for K = 10. The first version (numpy and scipy.sparse, one core) took 14 minutes for K = 4 and gave the same embeddings to 10⁻¹³. The four quarters of 2022 took 7 minutes with the six-point grid (14–16 s for K = 4, 20–26 s for K = 6, 50–65 s for K = 10, more for the larger quarters); η = 0.01 adds about 30%. The check against the paper (relative valuation R² of 0.545 at K = 4 in Figure 5 and 0.620 in Figure 7 for 2022Q4, issue #19) needs the benchmarks to read `_data/embeddings/rs_l_k*/`.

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
- **The saved embeddings are final.** Each script calls the API only when there are none. If they no longer match (other firm names, other parameters or a changed file), it stops with a one-line message and keeps them, and so does its subtask (`text_embeddings:openai:2022Q4`, `text_embeddings:cohere:2022Q4`); only `--refresh` replaces them (`keep_saved` in `text_embeddings.py`).
- The 4 and 10 dimensional versions of Figure 7 need no other download: for OpenAI, asking for fewer `dimensions` is the same as keeping the first ones and normalizing again. The paper reduces Cohere with UMAP.
- **Reduced to K = 4 and 10:** `uv run doit text_embeddings_k` (`src/embeddings/make_text_embeddings_k.py`, in the default build, no API call) reduces the saved vectors and writes one model per K, inside the folder of its source, next to the full-size vectors: `openai/truncate_k{K}` (first K dimensions at unit length), `cohere/umap_k{K}` (UMAP, `UMAP_PARAMS`, seed 32800), and `openai/pca_k{K}`, `cohere/pca_k{K}` (first K principal components, diagnostics), each with `{asset,metadata}/2022Q4.*` (so `_data/embeddings/cohere/umap_k4/asset/2022Q4.parquet`). Subtasks `text_embeddings_k:cohere:umap_k4`, …, one per model and K. The metadata records the hashes of the source file and of the firm names; the relative valuation benchmark (`relative_valuation:text`, Figure 7) reads these files and rejects one made from other firm names or another source file than those on disk. Notebooks 02 and 03 still reduce the full vectors themselves, to compare the methods. Tests: `uv run pytest tests/test_text_embeddings_k.py`.
- **OpenAI dimension check (opt-in):** `uv run doit openai_dimension_check` (`src/embeddings/check_openai_dimensions.py`) asks OpenAI for the firm names at 4 and 10 dimensions, and at 3,072 again, and writes them to `_data/embeddings/openai_dimension_check/2022Q4/`, never over the saved embeddings. It is a one-off check for notebook 03 (truncation equals the API's `dimensions` option), not an input of any benchmark, so it is not in the default build. It needs `OPENAI_API_KEY`, and costs about 40,000 tokens (well under a cent) and four minutes at the Free tier limits. Notebook 03 reads its files if they exist (and runs again when they change); without them, it skips the comparison with the API and says how to run the check. Tests: `uv run pytest tests/test_check_openai_dimensions.py`.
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

### Relation to the relative valuation benchmark

The relative valuation benchmark reads this placebo, at the same number of dimensions as the RS models it compares. `evaluate()` in `src/benchmarks/relative_valuation/relative_valuation.py` draws its own placebo (seed 32800, but not from this stream) only when it is called without one.

## Benchmark inputs

Each benchmark keeps its data in `_data/benchmarks/{benchmark}/`: the split, the cases it scores, and the results (scores of each model). Its figure goes in `_output/figures/` (Figures 5–7 for relative valuation, 9–11 for return comovement, 12–13 for the managed portfolio benchmark). Relative valuation writes one file per quarter in `_data/benchmarks/relative_valuation/{split,predictions,results,metadata}/` and the mean over quarters in `summary/`; Figures 5 and 6 are drawn from `summary/results.parquet`. Figures 5–7 share their bar logic (`src/plots/relative_valuation_bars.py`, issue #57): each bar is one result (model, spec, K), and a bar with no result is left out, with a warning and a note in the subtitle, only if the benchmark's metadata lists it as left out (`models.left_out` of a run, `left_out` of the summary by window: a per-K model not saved, or a result not scored in every quarter). The model's other bars stay, so RS-L saved at K = 4 only is drawn at K = 4. A bar missing without that record, a duplicate result or a non-finite RV raises, and so do bars from different samples (other quarters in Figures 5 and 6, other test firms in Figure 7).

| Benchmark | Built from | Input |
|---|---|---|
| Relative valuation (RV) | `firm_quarterly`, `asset_embeddings`, shared firm split | See the [2022 handoff](relative_valuation_2022_handoff.md) |
| Return comovement (RC) | `firm_monthly` (layer 2), `firm_quarterly` and the saved `asset_embeddings` of quarter t − 1 | See [Return comovement benchmark](#return-comovement-benchmark) |
| Managed portfolio (MP) | `holdings`, `firm_quarterly`, placebo `asset_embeddings`; re-estimates the RS embeddings on its training investors | See [Managed portfolio benchmark](#managed-portfolio-benchmark) |

## Return comovement benchmark

Do firms that are close in embedding space move together? The return comovement (RC) benchmark of Section 4.2 (eqs. 16–17) explains the cross section of monthly returns in quarter t by the asset embeddings of quarter t − 1. Figure 9 reports it over 2005Q1–2022Q4 (Section 7.2), Figure 10 with the characteristics added, Figure 11 at high dimensions.

- **Scripts:** `src/holdings_pipeline/clean_firm_monthly.py` (layer 2: `firm_monthly`), `src/benchmarks/return_comovement.py`; figures `src/plots/plot_figure9.py`, `plot_figure10.py` and `plot_figure11.py`
- **Run:** `uv run doit firm_monthly return_comovement figures:figure09_return_comovement figures:figure10_return_comovement_emb_plus_chars figures:figure11_return_comovement_high_dim`. One subtask per return quarter (`return_comovement:2022Q4`, about 5 seconds each) and `return_comovement:summary`, which pools them. By hand: `uv run python src/benchmarks/return_comovement.py --quarter 2022Q4`, then `--summary`, then the plot scripts.
- **Tests:** `uv run pytest tests/test_firm_monthly.py tests/test_return_comovement.py tests/test_plot_figure9_11.py`
- **Quarters:** every return quarter t with t − 1 and t in one period of the report (`PERIODS` in `settings.py`). The summary has one window per period: `replication`, t − 1 and t in 2005Q1–2022Q4 (return quarters 2005Q2–2022Q4), which Figure 9 draws; and `update`, t − 1 and t in 2023Q1–2025Q4 (return quarters 2023Q2–2025Q4), which its update draws. The return quarter 2023Q1 (embeddings of 2022Q4) is not scored.
- **Reads:** `_data/clean/crsp/firm_monthly.parquet` (the months of t), `_data/preprocessed/firm_quarterly/` (t − 1: the universe and the characteristics), `_data/preprocessed/holdings/` and `investors/` of t − 1 (the embeddings' provenance check and the `fdate` diagnostic), and the saved asset embeddings of t − 1 in `_data/embeddings/`: `placebo`, the four RS variants, and, when they exist, `rs_l_k{K}` and `word2vec_k{K}` (one estimate per K)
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

### Timing: a retrospective benchmark

**Context.** The benchmark asks whether firms with similar investors move together in the stock market. It builds the embeddings from the fund holdings at the end of quarter t − 1 and uses them to explain the monthly returns of quarter t. Each S12 report has two dates: `rdate`, the date of the portfolio snapshot, and `fdate`, the database vintage in which the report first appears. The five-day rule (Appendix D.1.1) only requires `rdate` to fall in the last five days of the quarter. It says nothing about when the report was made public.

**The problem.** Neither date says when the public could see the holdings. A fund may report holdings after the portfolio snapshot date, potentially during the quarter whose returns the benchmark explains. In a few cases the report enters the database months later: 16 of the 10,198 retained 2022Q3 funds have an `fdate` after 2022Q4. The available dates do not establish that all holdings were publicly available at the start of the quarter. The result is a retrospective association, not a verified real-time strategy. The paper may face a similar timing limitation. It uses FactSet, selects reports by report date (filing date only breaks ties, Appendix D.1.1), presents the benchmark as *explaining* comovement (Sections 4.2 and 7.2), and discusses look-ahead bias only for the text-based embeddings (Section 5.2).

**What the pipeline does.** For the replication this timing limitation is documented, not corrected. Figures 9–11 are labelled "Retrospective S12 sample". Each run's metadata records how many retained funds have a missing `fdate` or one after the embedding or return quarter (`vintage_diagnostic`). A warning is raised for missing dates or when more than 1% of retained funds have an `fdate` after the return quarter; this is an operational threshold, not a point-in-time validity test. The run also checks that the saved embeddings were built from the current holdings (`validate_embedding_provenance`). Dropping the late funds after estimating the embeddings would not remove the bias, because those funds already shape every firm's vector. A true point-in-time version needs a justified availability rule, for example verified report-specific publication dates, and then a rebuild of the preprocessing and every embedding from only the reports public by then. That would be an extension of the paper, not part of the replication.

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

## Managed portfolio benchmark

Can a model tell which firm a fund holds, from the other firms it holds? The managed portfolio (MP) benchmark of Section 4.3 (eqs. 18–19) hides the second largest position of each test fund and scores the probability a model gives it. Figures 12 and 13 report it for 2022Q4 (Section 7.3).

- **Script:** `src/benchmarks/managed_portfolio.py`; figures `src/plots/plot_figure12.py` and `plot_figure13.py`
- **Run:** `uv run doit managed_portfolio figures:figure12_managed_portfolio figures:figure13_managed_portfolio_high_dim`, or `uv run python src/benchmarks/managed_portfolio.py --quarter 2022Q4` (about a minute), then the two plot scripts
- **Tests:** `uv run pytest tests/test_managed_portfolio.py tests/test_plot_figure12_13.py`
- **Quarter:** `PAPER_CROSS_SECTION_QUARTER` (2022Q4), as for the text embeddings; the doit task fails with a message if the sample period does not include it
- **Reads:** `_data/preprocessed/holdings/` (only `quarter`, `investor_id`, `permco`, `dollar_holding`, `log_h`: `portfolio_weight`, `ownership_share` and the like are computed with the masked position, so they would leak it), `_data/preprocessed/firm_quarterly/`, and `_data/embeddings/placebo/asset/`
- **Scope:** Placebo, Beta, Chars, RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min. RS-L and Word2Vec have slots (below). PS-BERT is not replicated.

The split, the masking and the form of eq. (19) follow the pilot of Shuxin Zhang (branch `shuxin/managed-portfolio-benchmark`, `design/managed_portfolio_benchmark.md` there).

### Steps

1. **Split** the investors once, for every model: `train_test_split` of the sorted `investor_id`, 10% test, seed 32800 (the pilot's split). 2022Q4: 9,595 training and 1,067 test funds.
2. **Mask** the second largest position (k = 2) of each test fund, by `dollar_holding`, ties by ascending `permco` (no tie at ranks 1–3 in 2022Q4). The model sees the other positions, the *context*, with their log dollar holdings.
   - **Information set.** For each test fund, the model sees the permcos of its context and their `log_h` (log dollar holdings), and nothing else: not the masked firm, its dollar holding, the fund's total, or any weight or share computed with the masked position. The fold-in of eq. (6) needs the dollar holdings. They do not say which firm was masked, but they do show the gap between the largest and the third largest holding, so they bound the size of the masked one. The pilot's design notes leave weights out of what the model sees; this information set was agreed in the review of PR #34, on condition that it is documented here.
3. **Candidates:** every firm of the quarter except the context, so the hidden firm is one of them: C_i = 2,088 − |context| (1,960 on average). Every model scores the same cases; their hash is in the results.
4. **Asset embeddings x_a**, without the test funds: the four RS variants are re-estimated on the **training funds only**, with `build_matrix` and `pca_embeddings` of `make_rs_embeddings.py` (at the largest K scored: 10, and 128 for RS-L-Min; smaller K are the first columns), so the centering statistics of the log holdings come from training funds too; Chars are the six characteristics below; Beta is `beta_60m`; Placebo is the first 6 or 10 columns of the shared placebo draws. Every column is standardized across firms. Copies of the train-only RS embeddings are saved for audit.
5. **Investor embedding of a test fund** (eq. 6 on its context): a ridge regression of its log dollar holdings on [1, x_a], over its held positions only, intercept not penalized. The same estimator for every model, so the models differ only in x_a.
6. **Ridge penalty alpha:** for each model and dimension, the value of `logspace(-2, 5, 15)` with the lowest error in 10-fold cross-validation of that regression on 2,000 training funds (folds are each fund's positions; seed 32800). This is the convention of the other two benchmarks, which choose their ridge penalty by ten-fold cross-validation.
   - **Caveat: the CV is not nested over the embeddings.** The asset embeddings of step 4 are fitted once on every training fund, the 2,000 CV funds included, and the CV then predicts held-out positions of those same funds, positions that were used to fit the embeddings. The test funds are excluded from both, so the MP score itself is out of sample. But the CV error is optimistic, and so may be its choice of alpha, probably toward too little penalty. A nested CV would re-estimate the embeddings without the CV funds (or without each fold's positions). It applies to the RS models; the placebo, Beta and Chars use no holdings.
7. **Probabilities (eq. 18):** softmax of λ_i'x_a over the candidates, logit scale 1, no asset fixed effect (see the choices below).
8. **Score (eq. 19):** MP = 1 − Σ_i ln Pr(target_i) / Σ_i ln(1/C_i): 0 for a uniform guess, 1 for a perfect one. Standard errors: 1,000 bootstrap resamples of the test funds, the same draws for every model, so the SE of a difference between two models is that of the paired differences (the `differences` table).

Characteristics, as in Table 1 for this benchmark: `beta_60m`, `log_me`, −`log_be_me` (log market-to-book), `at_gr1`, `gp_at`, `ret_12_1`. Log B/M, asset growth, profitability and momentum are winsorized at 1/99% across the quarter's firms (Appendix D.1.2); beta and size are not. Clipping size as well lowers Chars from 0.179 to 0.143.

### Choices where the paper is silent or inconsistent

The paper does not say how an RS model or the characteristics give a test fund its λ_i, nor how the scale of eq. (18) is set. Several designs were compared on the 2022Q4 data; the one implemented is the closest to the paper's bars. The diagnostic columns named in the table are in the results; the projection row comes from scratch experiments that were not committed, so its numbers cannot be checked against the saved outputs:

| Specification | Placebo | Beta | Chars | RS (base) | Verdict |
|---|---|---|---|---|---|
| Ridge of log holdings on held positions, tau = 1, no delta_a (implemented) | 0.000 | 0.005 | 0.179 | 0.15–0.17 | matches the paper's Placebo, Beta and Chars; RS bars 0.00–0.04 higher, and the ordering differs (below) |
| Same, with the RS asset fixed effect delta_a (column means of the training matrix) | — | — | — | 0.19–0.22 | above the paper (`mp_delta_colmean`; not reported for RS-L-0, whose matrix is demeaned by firm, so its delta_a is 0) |
| Same, logit scale fitted to the test cases | 0.000 | 0.008 | 0.256 | 0.28–0.33 | far above the paper's "below 20%" (`mp_tau_oracle`, an oracle) |
| Project the fund's RS cell row on the PCA basis, delta_a, tau = 1 | about 0.05 (scratch, untraced) | — | — | 0.02–0.13 (scratch, untraced) | far below the paper |
| Unpenalized OLS fold-in | −0.006 | 0.008 | 0.181 | 0.07–0.16 | collapses for K ≥ 10 (`mp_ols`) |

- **No asset fixed effect.** Eq. (18) prints δ_a. A popularity term gives the placebo a large positive score (0.186 with δ_a = log of the number of training holders), but the paper's placebo is about 0, so the authors' scoring cannot have one. A popularity-only model, log of the number of training holders, scores 0.186 by itself: about as much as Chars. It is in the results as a diagnostic.
- **Logit scale 1.** Eq. (6) is in log dollars, so a logistic error in eq. (18) has unit scale. No scale is fitted.
- **Eq. (19), main score:** the candidate-normalized form of the authors' September 2024 draft, which is the same task with the complement as candidates and a score of (Σ ln p + Σ ln C)/Σ ln C, equal to our formula. This is `mp`, and the pilot's form too.
- **Eq. (19) as printed in the 2026 paper: a diagnostic, pending clarification.** The printed form is ratio − 1, which gives −1 for a perfect prediction, and its denominator uses |A_i(k)| while eq. (18) sums over the firms not held. `mp_eq19_printed` reads |A_i(k)| as the number of **context holdings** (`n_context`, the fund's holdings minus the masked one). The pilot reads it as the number of candidates. Neither reading changes `mp`. We will choose one once the authors clarify it; until then, do not report `mp_eq19_printed` as the paper's score.
- **The 20 × 20 screen** of layer 3 ran on all investors, so one firm has only 19 training holders. The universe is not re-screened (the candidate set would then depend on the split); the run checks that every firm has a training holder.
- **Leakage.** The run raises if a test fund is in the training or cross-validation samples, and the tests check that the train-only embeddings and the penalties do not move when the test funds' holdings change. The paper estimates the embeddings "in the training data" (Section 4.3), and so does the benchmark. A one-off check, not in the paper and not kept in the code, scored RS-L-Min (K = 6) with the saved embeddings of `_data/embeddings/rs_l_min/asset/`, which are estimated on every fund, the test funds and their masked positions included: 0.1744, against 0.1742 with the train-only ones (paired difference 0.0001, SE 0.0001; commit bb9aa54). The train-only estimate matters little here, but it is the paper's procedure.
- **The placebo check** tests the scorer, not leakage: the placebo uses no holdings, and cross-validation puts its penalty at the top of the grid, which shrinks λ_i to about 0. Its |MP| above 0.02 would mean that eq. (18) and the uniform benchmark of eq. (19) count different candidates.

### Outputs

In `_data/benchmarks/managed_portfolio/`, one file per quarter:

| Table | One row per | Columns |
|---|---|---|
| `split` | investor | `quarter`, `investor_id`, `split` (`train`, `test`) |
| `cases` | test investor | `investor_id`, `target_permco`, `tie_at_mask`, `n_holdings`, `n_context`, `n_candidates` |
| `alpha_cv` | model × K × alpha | `cv_mse`, the cross-validated error |
| `case_scores` | model × K × test investor | `log_p` of the target, `log_uniform`, `n_candidates` |
| `differences` | pair of results | `mp_diff` (MP of `model_a` minus `model_b`), `mp_diff_se` (paired bootstrap), `z` |
| `results` | model × K | `mp`, `mp_se`, `alpha`, `status` (`estimated`, `diagnostic`; a model that could not be estimated has no rows), `size` (`base`, `large`, `high_dim`), the sums behind `mp`, the diagnostics `mp_ols`, `mp_delta_colmean`, `tau_oracle`, `mp_tau_oracle`, `mp_eq19_printed`, and `cases_sha256` |
| `embeddings/{model}/asset` | firm | the train-only RS embeddings at the largest K scored (10; 128 for RS-L-Min), for audit |
| `metadata` (json) | run | input hashes, parameters, checks, git state, versions, output hashes |

The run raises an error before scoring if a test fund is in the training or cross-validation samples, and after saving if the placebo's |MP| exceeds 0.02 (a scorer check, above). It warns if the placebo exceeds 0.01, if a penalty other than the placebo's is on the edge of its grid, or if Beta scores at least as high as Chars. The placebo's penalty is expected on the edge; the metadata records it (`placebo_alpha_on_grid_edge`) and, for each outside model, which module estimated it or why it was not estimated (`estimators`); a model not estimated makes the run warn. `case_scores` and `cases` are fund-level: keep them local. `results` is declared in `chartbook.toml` (`managed_portfolio_results`).

Figures: `_output/figures/figure12_managed_portfolio/` and `_output/figures/figure13_managed_portfolio_high_dim/`, each `.png`, `.pdf` and `.csv` (with the paper's values read off its figures, approximate). Figure 12 draws Placebo, Beta and Chars as single bars in a third colour, as the paper does (Placebo at 6 dimensions; its 10-dimension score is in the results). A model with no results for the quarter (RS-L and Word2Vec, until they are estimated) is left out of the figure, with a warning, and the subtitle names it. Its whiskers and Figure 13's band are the marginal 95% intervals of each MP; they overstate the uncertainty of a comparison between models, for which `differences` gives the paired SE.

### Check against the paper (2022Q4)

| Model | Ours, base / large | Paper, base / large (approx.) |
|---|---|---|
| Placebo | 0.000 / 0.000 | −0.001 |
| Beta | 0.005 | 0.004 |
| Chars | 0.179 | 0.181 |
| RS-Binary | 0.164 / 0.160 | 0.147 / 0.143 |
| RS-Ranks | 0.174 / 0.189 | 0.143 / 0.162 |
| RS-L-0 | 0.152 / 0.150 | 0.110 / 0.146 |
| RS-L-Min | 0.174 / 0.181 | 0.150 / 0.161 |

Each MP has a standard error of about 0.006, but every model is scored on the same cases, so a difference between two RS models has a paired SE of only 0.001–0.003 (0.003–0.0035 against Chars). Differences of about 0.005 or more between RS models are therefore real on these cases, although the whiskers overlap.

Placebo, Beta and Chars match the paper. The RS bars are 0.00–0.04 above it (from +0.004 for RS-L-0 large to +0.042 for RS-L-0 base), and the ordering is not the paper's:

- **Chars vs RS.** In the paper Chars (0.181) is above every RS bar. Ours, RS-Ranks large beats Chars by 0.010 (paired SE 0.0035), and RS-L-Min large is level with it (+0.003, SE 0.003). The paper's point that characteristics beat the recommender systems on this benchmark is not reproduced.
- **Base RS order.** The paper has RS-Binary (0.147) above RS-Ranks (0.143). Ours, RS-Ranks is above RS-Binary by 0.010 (SE 0.002).
- **RS-L-0.** The paper's RS-L-0 base (0.110) sits well below its large model (0.146) and below the other RS models. Ours (0.152 base, 0.150 large) does not.

Figure 13, RS-L-Min at K = 4, 8, 16, 32, 64, 128: ours 0.156, 0.178, 0.173, 0.181, 0.167, 0.168; paper 0.134, 0.150, 0.158, 0.163, 0.165, 0.159. Ours rises from K = 4 to 8 (+0.022, SE 0.002), stays at 0.173–0.181 to K = 32, then falls by 0.014 at K = 64 (SE 0.001) and stays there at 128. The paper's line keeps rising to K = 64 and falls only at 128.

The likeliest cause of the RS gaps is the sample: S12 mutual funds only, where the paper also has ETFs, closed-end funds, variable annuities and hedge funds from FactSet.

### RS-L and Word2Vec slots

RS-L and Word2Vec are estimated by modules of their own, listed in `ESTIMATORS` in `managed_portfolio.py`. Neither is nested in K, so each is estimated once per K. When its module is on this branch, the benchmark calls its `estimate_quarter(train_holdings, quarter, K, **kwargs)` on the **training funds only** for K = 6 and 10 and scores the returned `asset` table with the same fold-in. Any cross-validation of the model's own hyperparameters stays inside the module.

- **RS-L:** `src/embeddings/make_rs_l_embeddings.py` (branch `juan/rs-l-embeddings`), called with `min_degree=1`.
- **Word2Vec:** `src/embeddings/make_word2vec_embeddings.py`, not written yet. It must provide `estimate_quarter(holdings, quarter, n_dimensions)` returning `({"asset": table, ...}, metadata)`, the asset table with `permco` and `emb_0` … `emb_{K-1}`, one row per firm of the quarter.

Until a module exists, its model has no rows in `results`, the run warns, and Figure 12 leaves it out (with a warning).

**Models trained outside this script** (Word2Vec or PS-BERT trained separately) are handed in through the pilot's probability table (`investor_id`, `permco`, `probability`, on `shuxin/managed-portfolio-benchmark`), scored there. That interface, and the pilot's `src/valuation/managed_portfolio.py`, stay until an adapter here validates a table before scoring it:

- **Candidate completeness:** for every case, one row for each candidate (every firm of the quarter outside the context), the masked firm included, and none for a context firm.
- **Normalization:** the probabilities are positive and sum to 1 over each case's candidates.
- **Common cases:** the same test funds and masked positions as `cases` (its `cases_sha256`), so that the table's MP is comparable with every model here, and its paired differences are valid.

Then the two implementations will be consolidated into this one. Saved embeddings in `_data/embeddings/` must not be used for these models: they are estimated on every fund, the test funds and their masked positions included, so the score would be biased upward.

## Initial relative valuation pilot (removed)

The first, single-quarter pilot (2022Q4, provisional S12/S34 sample) was
removed; `uv run doit relative_valuation` replaces it. Its method, input/output
contract, embedding interface, Q4 results, and the unresolved S12/S34 overlap
are in the [Q4 team handoff](q4_firm_matching_valuation_handoff.md).
