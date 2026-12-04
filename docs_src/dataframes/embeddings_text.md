Text embeddings of the firm names (Section 5.2 and Appendix D.2 of Gabaix,
Koijen, Richmond and Yogo): the "OpenAI" and "Cohere" methods of Figures 4
and 7 and of Table 2. The text is the CRSP company name of each firm in the
preprocessed `firm_names`, as is.

| | OpenAI | Cohere |
|---|---|---|
| Model | `text-embedding-3-large` | `embed-english-v3.0`, `input_type="clustering"` |
| Dimensions | 3,072 | 1,024 |
| File | `_data/embeddings/openai/asset/2022Q4.parquet` | `_data/embeddings/cohere/asset/2022Q4.parquet` |

Columns: `quarter`, `permco`, `emb_0` … `emb_{K-1}`. The vectors are saved as
the API returns them, not normalized again.

**One quarter only,** `PAPER_CROSS_SECTION_QUARTER` in `src/settings.py`
(2022Q4): the embeddings are current snapshots of the providers' models, and
using them in earlier quarters would be a look-ahead bias.

**Paid, and kept.** Each download is a paid API call (`doit text_embeddings`,
with `OPENAI_API_KEY` and `COHERE_API_KEY` in `.env`), and the same model name
does not guarantee the same vectors later. So these dataframes are marked
`keep = true`: every version stays in the ChartBook store, and
`chartbook restore` puts them back after a clean or on a new machine, together
with their run metadata (`openai_metadata`, `cohere_metadata`), which the
scripts check before calling the APIs again.
