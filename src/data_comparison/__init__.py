"""Extension: compare our Thomson Reuters S12/S34 data with the paper's FactSet data.

Why: the paper uses FactSet holdings, fund by fund for mutual funds, ETFs and
other funds, and from 13F filings for hedge funds (Section 5.1). We have Thomson
Reuters instead, in two sources: S12, the holdings of mutual funds, fund by
fund, and S34, the holdings of every 13F institution (banks, insurers, pension
funds and hedge funds as well as fund managers), filer by filer. The extension
asks how far these two sources stand in for the paper's data.

Quarters: every part uses the compared quarters, QUARTERS in
holdings_pipeline/preprocess_s34.py: the sample quarters (START_DATE to END_DATE
in settings.py) inside the paper's window, PAPER_SAMPLE_QUARTERS, so
2005Q1-2022Q4 with the committed sample of 2005Q1-2025Q4: the update after the
paper's sample period is left out. The averages are then over the paper's
quarters, as in the `paper` window of the team's relative valuation benchmark
(Figure 5). Two exceptions:
- The coverage figure spans the full history of the tables committed to design/,
  2002Q1-2025Q4 for S12 and 2005Q1-2025Q4 for S34; a shaded band marks the
  update.
- The overlap audit covers only the compared quarters inside the S12TYPE5
  mapping window (2021Q1-2023Q4), so 2021Q1-2022Q4.

Part 1, the samples: how do our S12 and S34 samples differ from the paper's?
    sample_comparison.py   Table A (sample_rules): every data rule the paper
                           discloses, next to what we do with S12 and S34.
                           Table B (sample_counts): the holdings, investors and
                           firms left after each cleaning and preprocessing
                           step, by source and quarter.
    coverage_history.py    S12 and S34 coverage by quarter over the full
                           history (investors, firms and match rates), with the
                           two Thomson Reuters breaks, 2011Q1 and 2017Q4.

Part 2, the overlap: if S12 and S34 were stacked, how much could the same
holdings appear in both?
    overlap_audit.py       links each S12 fund to the 13F manager that files
                           for it, with the S12TYPE5 mapping that
                           holdings_pipeline/pull_s12type5.py downloads, and
                           compares their holdings. The result is a potential
                           overlap, a mechanical statistic, not a duplication
                           rate.

Part 3, the valuation benchmark: do fund-level holdings give better embeddings
than 13F holdings, as footnote 10 of the paper reports?
    s34_embeddings.py      the RS embeddings estimated on S34 alone, with the
                           team's code.
    source_comparison.py   the relative valuation benchmark (Section 4.1) with
                           S12-only and S34-only embeddings, on the same firms,
                           target, split and placebo, averaged over the
                           compared quarters, with a Newey-West SE over the
                           quarters, and quarter by quarter in the Markdown
                           table. Besides
                           granularity, the sources differ in coverage, so the
                           result is the effect of the source as a whole.

Data and outputs: holdings_pipeline/preprocess_s34.py puts S34 through the same
preprocessing as S12 (DATA_DIR/preprocessed_s34/), and parts 1 and 3 read its
tables. The S12TYPE5 snapshots go to DATA_DIR/raw/s12type5/, the S34 embeddings
to DATA_DIR/embeddings_s34/, and every table and figure to
OUTPUT_DIR/data_comparison/.

Run and check: `uv run doit data_comparison` builds the extension and the team's
relative valuation that its checks read. The extension is not in the default
`doit` run, since it pulls and cleans S34 for every compared quarter. The
validation tests skip without the WRDS outputs, as in CI.
- tests/test_validation_sample_counts.py: in Table B, the counts never rise
  within a section, and the cleaning and preprocessing layers agree.
- tests/test_validation_coverage_history.py: every quarter is there, no quarter
  moves more than the limits outside the two known breaks, the known breaks
  still do, and the committed history tables match the pipeline in the sample
  quarters.
- tests/test_validation_overlap.py: the 2022Q4 snapshot matches the exploratory
  pull, each fund has one manager per snapshot, the audit shares lie between 0
  and 1, and the audit covers every quarter it should.
- tests/test_validation_source_comparison.py: every quarter, model and K was
  compared, the standard errors are finite and positive, and the S12 scores
  match the team's relative valuation at every K.
"""
