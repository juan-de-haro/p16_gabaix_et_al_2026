# Benchmarks

The paper scores every embedding with three benchmarks (Section 4), each
asking a different question of the same vectors. Each fits a ridge regression
on part of the firms (or funds) and scores it out of sample on the rest. Every
model is scored on the same split, so the models can be compared directly.
Each benchmark compares the holdings-based embeddings (RS, RS-L) with a
placebo of random vectors, the market beta and the firm characteristics.

| Benchmark | Question | Score | Figures |
|---|---|---|---|
| [Relative valuation](#relative-valuation) | Why are some firms valued higher than others? | RV, eq. (15) | 5, 6, 7 |
| [Return comovement](#return-comovement) | Do firms close in embedding space move together? | RC, eq. (17) | 9, 10, 11 |
| [Managed portfolio](#managed-portfolio) | Which firm does a fund hold, given its other holdings? | MP, eq. (19) | 12, 13 |

The scores of every model and dimension, for the three benchmarks, are on
[Benchmark results](benchmarks/results.md). Each figure is made for the two periods: the **replication**, the paper's
window, and the **update**, 2023–2025. Each figure link opens the figure's page.

## Relative valuation

Do the asset embeddings of quarter t explain why some firms are valued higher
than others in that quarter? (Sections 4.1 and 7.1.)

- **Target:** the residual of log market equity on log book equity across
  the firms of the quarter (eq. 13).
- **Fit:** a ridge regression of the target on the embeddings (eq. 14), on
  80% of the firms, with the penalty chosen by ten-fold cross-validation.
- **Score:** RV = 1 − Var(test error) / Var(test target) on the other 20%
  (eq. 15), averaged over the quarters of the period.
- **Quarters:** 2005Q1–2022Q4 (replication) and 2023Q1–2025Q4 (update);
  Figure 7, which needs the text embeddings, uses one cross section, 2022Q4
  or 2025Q4.

| Figure | What it shows | Replication | Update |
|---|---|---|---|
| 5 | Each model at the base (4) and large (10) dimensions | [Figure 5](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure05_relative_valuation.md>) | [Figure 5](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure05_relative_valuation_update.md>) |
| 6 | Embeddings alone and with the four characteristics | [Figure 6](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure06_relative_valuation_emb_plus_chars.md>) | [Figure 6](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure06_relative_valuation_emb_plus_chars_update.md>) |
| 7 | Holdings-based against text-based embeddings (Cohere, OpenAI) | [Figure 7](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure07_relative_valuation_text.md>) | [Figure 7](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure07_relative_valuation_text_update.md>) |

Scores of every model and dimension:
[relative valuation results](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/relative_valuation_results.md>).

## Return comovement

Do firms that are close in embedding space move together? The embeddings of
quarter t − 1 explain the monthly returns of quarter t. (Sections 4.2 and 7.2.)

- **Fit:** each month, a ridge regression of the firms' returns on the
  embeddings of the previous quarter (eq. 16), on 80% of the firms, with one
  penalty per quarter chosen by ten-fold cross-validation.
- **Score:** RC = 1 − Var(test error) / Var(test return) on the other 20%
  (eq. 17), averaged over the months.
- **Quarters:** return quarters 2005Q2–2022Q4 (replication) and 2023Q2–2025Q4
  (update): both t − 1 and t must be in the period.
- **Compared also:** RS-L-Min at 4 to 128 dimensions (Figure 11).

| Figure | What it shows | Replication | Update |
|---|---|---|---|
| 9 | Each model at the base (6) and large (10) dimensions | [Figure 9](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure09_return_comovement.md>) | [Figure 9](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure09_return_comovement_update.md>) |
| 10 | Embeddings alone and with the six characteristics | [Figure 10](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure10_return_comovement_emb_plus_chars.md>) | [Figure 10](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure10_return_comovement_emb_plus_chars_update.md>) |
| 11 | RS-L-Min at 4 to 128 dimensions | [Figure 11](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure11_return_comovement_high_dim.md>) | [Figure 11](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure11_return_comovement_high_dim_update.md>) |

Scores of every model and dimension:
[return comovement results](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/return_comovement_results.md>).
The benchmark is retrospective: an association, not a trading backtest.

## Managed portfolio

Can a model tell which firm a fund holds, from the other firms it holds?
(Sections 4.3 and 7.3.)

- **Cases:** 10% of the funds are held out. Each one's second largest
  position is hidden; the model sees the other positions and their log dollar
  holdings.
- **Fit:** the RS embeddings are re-estimated on the other 90% of the funds.
  Each test fund gets an investor embedding from a ridge regression on its
  visible positions (eq. 6), with the penalty chosen by ten-fold
  cross-validation on training funds.
- **Score:** each firm the fund does not visibly hold gets a probability
  (eq. 18). MP = 1 − Σ ln Pr(hidden firm) / Σ ln(1 / number of candidates)
  (eq. 19): 0 for a uniform guess, 1 for a perfect one.
- **Quarters:** one cross section, 2022Q4 (replication: 1,067 test funds) and
  2025Q4 (update: 1,005).

| Figure | What it shows | Replication | Update |
|---|---|---|---|
| 12 | Each model at the base (6) and large (10) dimensions | [Figure 12](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure12_managed_portfolio.md>) | [Figure 12](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure12_managed_portfolio_update.md>) |
| 13 | RS-L-Min at 4 to 128 dimensions | [Figure 13](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure13_managed_portfolio_high_dim.md>) | [Figure 13](<project:/cb/charts/juan-de-haro--p16_gabaix_et_al_2026.figure13_managed_portfolio_high_dim_update.md>) |

Scores of every model and dimension:
[managed portfolio results, 2022Q4](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/managed_portfolio_results.md>) and
[2025Q4](<project:/cb/dataframes/juan-de-haro--p16_gabaix_et_al_2026/managed_portfolio_results_update.md>).

The code and the choices the paper leaves open are in
`design/04_models_and_benchmarks.md` in the
[repository](https://github.com/juan-de-haro/p16_gabaix_et_al_2026).

```{toctree}
:hidden:

benchmarks/results
```
