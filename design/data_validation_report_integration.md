# Data validation report integration — local working note

This worktree prepares the report-level synthesis in
`reports/sections/data_validation.tex`. It does not implement a new validation
test, notebook, coverage figure or data-comparison extension. Yanne owns the
extension and its exhibits (#39, #65, #67); Zonglin's #66 tracks S12 independent
real-data tests. Juan's #70 proposes the overall validation structure. Confirm
their final commits and coordinate before integrating.

## Inputs and references still to agree

1. **S12:** #66's real-data test results, quarter coverage, named tolerances and
   ownership-exception handling. The historical audit is evidence, not proof
   that the new independent tests already passed.
2. **S34:** Yanne's selected filter table and coverage figure; reconcile #9 and
   #39 only where definitions and denominators match. The S34 history note on
   main starts in 2005Q1; #39 describes a 2002–2025 figure. Verify the actual
   sources and range rather than assuming they are identical.
3. **Extension:** #65 contains the detailed source comparison, overlap audit,
   coverage and filter exhibits. Use references to its final labels rather than
   duplicate them. Its section is not yet included by the report at this base.
4. **Report build:** replace each `\placeholder` with a verified statement and
   code-generated values. Add the chosen macros, tables and figures as explicit
   dependencies of `compile_latex_docs:report`; make sure the generating tasks
   and the extension section are included. Do not treat preview boxes or a
   successful compile alone as proof that the final artifacts exist.

## Final checks

- Confirm the actual sample dates, dataset provenance and test results; record
  real-data passes, CI skips and unresolved ownership warnings separately.
- Check figure and table captions, counts and denominators against their source
  files and the ChartBook, with no duplicate or inconsistent exhibits.
- Verify changes to source outputs trigger rebuilds; check absent inputs fail
  appropriately in the release workflow. Account for optional S34 inputs and
  do not silently require a WRDS pull in a previously offline notebook.
- Review final prose and numbers with Yanne and Zonglin. Compile the complete
  report with real artifacts and check cross-references and remaining
  placeholders. Validate the clean-clone build in the intended environment.

## Current integration boundary

This draft retains placeholders for
CRSP, JKP, the S12/S34 results, and the two report exhibits. The table and figure
are deliberately pending, not connected to an unmerged task or a missing file.
Do not ship the placeholders as final results. Once Yanne's exhibits and
Zonglin's validation are available on the agreed main revision, replace these
slots with the chosen pipeline-generated outputs, add report dependencies and
run the full report build. Confirm the S12 and S34 coverage ranges separately.

Juan indicated that S34 should be required for the final extension build and
that 2005Q1–2025Q4 is the preferred comparison period if feasible; the 2022
comparison remains the verified result until the longer run is complete.

This is a draft for coordination. It has no final outcome counts and does not
claim that #66, #67 or a complete clean-clone run has passed.
