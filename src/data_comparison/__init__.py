"""Extension: compare our Thomson Reuters S12/S34 data with the paper's FactSet data.

The paper uses FactSet holdings: fund-level for mutual funds, ETFs and other
funds, and 13F filings for hedge funds (Section 5.1). We have Thomson Reuters
S12 (funds) and S34 (13F filers) instead. The extension has three parts.

Part 1, the samples: how our S12 and S34 samples differ from the paper's.
    sample_comparison.py   Table A (sample_rules), the data rules next to the
                           paper's, and Table B (sample_counts), the holdings,
                           investors and firms that each step leaves
    coverage_history.py    S12 and S34 coverage by quarter over the full
                           history, with the two Thomson Reuters breaks

Part 2, the overlap: how far S12 and S34 could overlap if they were stacked
(a potential overlap, not a duplication rate).
    overlap_audit.py       the audit, with the S12TYPE5 fund-to-manager mapping
                           of holdings_pipeline/pull_s12type5.py

Part 3, the valuation benchmark: footnote 10, fund versus 13F holdings.
    s34_embeddings.py      the RS embeddings of the S34-only sample
    source_comparison.py   relative valuation with S12-only and S34-only
                           embeddings, averaged and quarter by quarter

Parts 1 and 3 read the S34 tables of holdings_pipeline/preprocess_s34.py. Build
the whole extension with `uv run doit data_comparison`, then check it with its
four validation files: tests/test_validation_sample_counts.py,
test_validation_coverage_history.py, test_validation_overlap.py and
test_validation_source_comparison.py.
"""
