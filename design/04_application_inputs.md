# Layer 4: Application Inputs

> **Status:** The provisional relative valuation pilot is implemented. The PCA recommender system (RS) embeddings are implemented (`uv run doit rs_embeddings`). The placebo embeddings are implemented (`uv run doit placebo_embeddings`). The other layer 4 interfaces remain to be designed.

**Goal:** reshape the layer 3 preprocessed tables into the exact input each model or benchmark needs. This layer is analysis, not cleaning. It reads only layer 3 tables (and model outputs); the one exception is `firm_monthly`, read from layer 2 because the comovement benchmark needs every CRSP firm. It is also where the steps used by only some models or benchmarks run: centered log holdings for the RS-L models, winsorizing firm characteristics, and train/test splits (see [03_preprocessing.md](03_preprocessing.md#what-this-layer-does-not-do)).

## Shared inputs

| Table | Built from | Purpose |
|---|---|---|
| `splits` | `holdings`, `firm_quarterly` | Train/test split for each benchmark, made once with a fixed seed so every model uses the same split |

## Model inputs

| Application | Built from | Input |
|---|---|---|
| Recommender system (RS), PCA variants | `holdings` | Investor × firm matrix built in memory; see [Recommender system embeddings](#recommender-system-embeddings) |
| Recommender system, RS-L | `holdings` | TBD (regularized, ten-fold cross-validation) |
| Word2Vec, PS-BERT | `holdings` | TBD |
| OS-BERT | `holdings` | TBD |
| Text embeddings (OpenAI, Cohere) | `firm_names` | TBD |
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

`{model}` is one of `rs_binary`, `rs_ranks`, `rs_l_0`, `rs_l_min` (implemented first), `placebo`, later `rs_l`, `word2vec`, `ps_bert`, `os_bert`.

## Recommender system embeddings

PCA variants of the recommender system: RS-Binary, RS-Ranks, RS-L-0 and RS-L-Min.

- **Script:** `src/embeddings/make_rs_embeddings.py`
- **Run:** `uv run python src/embeddings/make_rs_embeddings.py --quarter 2022Q4 --model rs_l_min`. One quarter and one variant per run, about 3 seconds each. `uv run doit rs_embeddings` runs every quarter × variant as subtasks (`rs_embeddings:rs_l_min:2022Q4`, …).
- **Tests:** `uv run pytest tests/test_rs_embeddings.py`
- **Figure 3:** `uv run doit figure3` (`src/embeddings/plot_figure3.py`) averages the `components` tables of every estimated quarter and writes `_output/figure3_rs_variance_explained.{png,pdf,csv}`.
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
