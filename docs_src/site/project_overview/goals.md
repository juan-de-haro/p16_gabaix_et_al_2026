# Goals

## Objectives

- **Replicate** Figures 3–7 and 9–13 and Table 2 of Gabaix, Koijen, Richmond
  and Yogo, on S12 mutual fund holdings instead of FactSet.
- **Update** them with data after the paper's sample, which ends in 2022Q4.
- **Extend** the replication: document how S12 differs from FactSet, and how
  the 13F institutional holdings of S34 could be added to it.

## Sample period

One build covers the S12 holdings from **2002Q1 to 2025Q4**, and it serves
both the replication and the update. There are no separate builds.

| Output | Replication | Update |
|--------|-------------|--------|
| Figure 3 and the benchmarks of Figures 5, 6 and 9–11 | Averages over the quarters of the paper's window, 2005Q1–2022Q4 | The same outputs over the full sample, through 2025Q4 |
| Figures 4, 7, 12 and 13, and Table 2 | A single cross section, 2022Q4, as in the paper | A later quarter of the sample |

The sample is set once in `src/settings.py` (`FIXED_SETTINGS`). The paper's
windows are separate constants in the same file (`PAPER_SAMPLE_QUARTERS` and
`PAPER_CROSS_SECTION_QUARTER`), so the replicated figures stay comparable with
the paper whatever the sample.

## Success criteria

- Every figure shows the paper's values next to ours. The paper's values are
  read from the coordinates of its vector graphics, so they are exact to the
  plotting precision.
- Every replicated output is built by `chartbook run` from the raw data, with
  no manual step.
- The ranking of models in each benchmark is compared with the paper's, and
  any difference is explained: S12 against FactSet, the sample, or a choice the
  paper does not state.
