# Layer 4: Application Inputs

> **Status:** The provisional relative valuation pilot is implemented. The PCA recommender system (RS) embeddings are implemented (`uv run doit rs_embeddings`), and so are the RS-L embeddings (`uv run doit rs_l_embeddings`) and the text-based embeddings of the firm names (`uv run doit -n 2 -P thread text_embeddings`). The placebo embeddings are implemented (`uv run doit placebo_embeddings`). The other layer 4 interfaces remain to be designed.

**Goal:** reshape the layer 3 preprocessed tables into the exact input each model or benchmark needs. This layer is analysis, not cleaning. It reads only layer 3 tables (and model outputs); the one exception is `firm_monthly`, read from layer 2 because the comovement benchmark needs every CRSP firm. It is also where the steps used by only some models or benchmarks run: centered log holdings for the RS-L models, winsorizing firm characteristics, and train/test splits (see [03_preprocessing.md](03_preprocessing.md#what-this-layer-does-not-do)).

## Shared inputs

| Table | Built from | Purpose |
|---|---|---|
| `splits` | `holdings`, `firm_quarterly` | Train/test split for each benchmark, made once with a fixed seed so every model uses the same split |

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

Every embedding model writes the same three tables and a metadata file, one file per model and quarter, under `_data/embeddings/` (not `_data/app/`: embeddings are model outputs that the benchmarks read, not inputs to a model).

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

`{model}` is one of `rs_binary`, `rs_ranks`, `rs_l_0`, `rs_l_min` (implemented first), `rs_l_k4`, `rs_l_k6`, `rs_l_k10` (RS-L, one per K), `openai`, `cohere` (text-based, asset table only), `placebo`, later `word2vec`, `ps_bert`, `os_bert`.

## Recommender system embeddings

PCA variants of the recommender system: RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min.

- **Script:** `src/embeddings/make_rs_embeddings.py`
- **Run:** `uv run python src/embeddings/make_rs_embeddings.py --quarter 2022Q4 --model rs_l_min`. One quarter and one variant per run, about 3 seconds each. `uv run doit rs_embeddings` runs every quarter × variant as subtasks (`rs_embeddings:rs_l_min:2022Q4`, …).
- **Tests:** `uv run pytest tests/test_rs_embeddings.py`
- **Figure 3:** `uv run doit figure3` (`src/embeddings/plot_figure3.py`) averages the `components` tables of every estimated quarter and writes `_output/figure3_rs_variance_explained.{png,pdf,csv}`.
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
- **Speed:** each half-step is one ridge regression per investor or firm, run in parallel with numba (capped at 10 threads: the efficiency cores of Apple Silicon slow the others down). The layouts by investor and by firm are built once per sample and shared by the RS-L-0 start and the six η. The kernels are limited by memory, so what is left is the number of iterations, about 10,000 a quarter for the three K.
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
- **Quarter:** only `PAPER_CROSS_SECTION_QUARTER` in `settings.py` (2022Q4), the paper's single cross section, also used by Figures 4, 7 and 12 and Table 2. It is a constant apart from the sample period, so it stays 2022Q4 when `END_DATE` is extended, and the results compare with the paper. The text embeddings are current snapshots, and using them in earlier quarters would be a look-ahead bias (Section 5.2). If the sample period does not include the quarter, the doit subtasks fail and say why.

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

| Benchmark | Built from | Input |
|---|---|---|
| Relative valuation (RV) | `firm_quarterly`, optional `asset_embeddings`, shared firm split | See the Q4 team handoff below |
| Return comovement (RC) | `firm_monthly`, `asset_embeddings`, `splits` | TBD |
| Portfolio prediction (MP) | `holdings`, `asset_embeddings`, `investor_embeddings`, `splits` | TBD |

## Initial relative valuation pilot

The method, run steps, input/output contract, embedding interface, Q4 results,
and unresolved S12/S34 overlap are consolidated in the
[Q4 team handoff](q4_firm_matching_valuation_handoff.md).
