# Goals

## Objectives

- **Replicate** Figures 3–7 and 9–13 and Table 2 of Gabaix, Koijen, Richmond
  and Yogo, on S12 mutual fund holdings instead of FactSet.
- **Update** them with data after the paper's sample, which ends in 2022Q4.
- **Extend** the replication: document how S12 differs from FactSet, and how
  the 13F institutional holdings of S34 could be added to it.

## Sample period

One build covers the S12 holdings from **2005Q1 to 2025Q4**, and it serves
both periods of the report. There are no separate builds.

| Output | Replication | Update |
|--------|-------------|--------|
| Figure 3 and the benchmarks of Figures 5, 6 and 9–11 | Averages over 2005Q1–2022Q4, the paper's sample (return quarters 2005Q2–2022Q4) | Averages over 2023Q1–2025Q4 (return quarters 2023Q2–2025Q4) |
| Figures 4, 7, 12 and 13, and Table 2 | A single cross section, 2022Q4, as in the paper | A single cross section, 2025Q4 |

The sample is fixed in `src/settings.py` (`FIXED_SETTINGS`), and so are the two
periods (`PERIODS`). Each figure and table is drawn once per period; the
update's have `_update` added to their name. Both are compared with the
paper's values.

## Success criteria

- Every figure shows the paper's values next to ours. The paper's values are
  read from the coordinates of its vector graphics, so they are exact to the
  plotting precision.
- Every replicated output is built by `chartbook run` from the raw data, with
  no manual step.
- The ranking of models in each benchmark is compared with the paper's, and
  any difference is explained: S12 against FactSet, the sample, or a choice the
  paper does not state.
