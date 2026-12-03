# Q4 S12–S34 overlap: exploratory audit

Status: 2022Q4 diagnostic, not a verified deduplication method or final sample.
The current run is reproducible from locally cached inputs but is not the
original WhatsApp calculation; its exact query and denominators were not found.

## Inputs and reproduction

On 2026-11-27, read only the following WRDS snapshot (no names or credentials):

```sql
SELECT fdate, fundno, mgrcocd
FROM tr_mutualfunds.s12type5
WHERE fdate = '2022-12-31';
```

It is saved locally as `_data/raw/overlap/2022Q4/s12type5_q4.parquet`.
Reproduce after obtaining the same date snapshot and the project's locally
produced Q4 S12 and S34 files:

```bash
PYTHONPATH=src python src/holdings_pipeline/audit_s12_s34_overlap.py
```

The original run used the legacy S34 pickle outputs. The current scripts read
the Q4 Parquet outputs produced by the current S34 pipeline; reruns should record
new hashes and may differ if inputs or cleaning rules changed.

The run output at `_output/overlap/2022Q4/audit_20261127.txt` records SHA-256
hashes of all four inputs. Raw/cached data and output are git-ignored; each
teammate needs WRDS access. S12 and S34 holdings are already matched, cleaned
and aggregated to positive-valued `investor × permco` positions. S12's sample
was selected from reports with `rdate` in 2022Q4 (October, November or
December) and first available `fdate`; some reports have 2023 vintage dates. S34 uses its first manager report vintage.
The S12TYPE5 snapshot uses `fdate=2022-12-31`, which is a snapshot convention,
not proof that the mapping applies unchanged to later-vintage reports. Timing,
fund-class and manager mapping semantics require review before deduplication.

## Mapping and manager exposure

| Measure | Q4 result | Denominator |
|---|---:|---|
| Snapshot funds | 17,906 | unique `fundno`, unique in snapshot |
| Snapshot managers | 966 | unique non-null `mgrcocd` |
| Snapshot managers in S34 | 911 / 966 = 94.31% | unique snapshot manager codes |
| Snapshot funds with manager in S34 | 17,638 / 17,906 = 98.50% | snapshot funds, **fund-weighted** |
| Snapshot-linked S34 managers | 911 / 6,763 = 13.47% | all clean S34 managers |
| S34 value held by snapshot-linked managers | 74.94% | all clean S34 dollar holdings |
| Clean S12 funds in snapshot | 8,163 / 21,101 = 38.69% | clean S12 investors |
| Clean S12 funds whose manager is in S34 | 8,126 / 21,101 = 38.51% | clean S12 investors |
| S34 managers linked to actual clean S12 funds | 770 / 6,763 = 11.39% | all clean S34 managers |
| S34 value at those 770 managers | 73.36% | all clean S34 dollar holdings |

The earlier WhatsApp 911, 6,763 and approximately 75% are reproduced under
the snapshot-manager definition. The earlier 98.7% is not exactly reproduced:
98.50% is the **fund-weighted** match rate in this snapshot; the manager-code
match rate is 94.31%. Do not claim the earlier denominator has been recovered.

## Manager–company comparison

Aggregate the matched clean S12 funds to `(mgrcocd, permco)`, compare with the
same manager and `permco` in clean S34, and use identical Q4 snapshot keys.
This yields 236,255 S12 manager–company groups, of which 178,341 are present
in both sources, involving 752 managers and 4,641 companies. They account for:

- 98.28% of the dollar value of the S12 positions linked to an available S34
  manager, or 50.18% of **all** clean S12 holdings value.
- 69.07% of **all** clean S34 holdings value, using the S34 values for these
  common manager–company keys. These are manager totals, not the overlapping
  portion of each manager's holdings.
- For scale only, the sum of `min(S12 aggregated value, S34 value)` over common
  keys is $7.78 trillion: 47.70% of all clean S12 value and 25.77% of all
  clean S34 value. This is a **mechanical comparable-value statistic**, not
  an estimate or proven bound on true duplication.

In 14,929 common groups (8.37%) S12 aggregate value exceeds S34 by more than
1%; this suggests the two measures are not interchangeable, but does not by
itself identify the cause. Partial mapping, different reporting coverage,
portfolio scope, identifiers, vintages, valuations and timing all matter.
Sharing a manager and company does not prove that a specific fund position is
included in that manager's 13F report. `permco` can aggregate share classes.
Thus neither the 74.94%, 69.07% nor $7.78 trillion is a duplication rate.

## Decisions and next checks

1. Confirm WRDS definition and time validity of `fundno`–`mgrcocd` associations,
   the reason for low coverage of clean S12 funds, fund/share-class treatment,
   and later report vintages. Investigate unmatched and one-to-many cases.
2. Inspect a small set of common and discrepant manager–company positions at
   security and report level, and check comparable share units and dates.
3. Keep sources separate for main pilot and comparative diagnostics until team
   review. Do not mechanically subtract matched values or remove all 911
   managers: such actions may eliminate genuine non-overlapping investments.
4. Review whether these coverage and overlap statistics, together with the
   paper's disclosed FactSet sample comparison, fit the proposed extension.


## Follow-up: unmatched funds, timing and security-level evidence (2026-11-29)

The initial sentence above has been corrected: the S12 Q4 pipeline selects the
latest available report **within the quarter**, not necessarily a December 31
report. Of 21,101 clean funds, the selected report dates are October 31: 796,
November 30: 1,121, and December 31: 19,184. Report vintage dates are December
2022: 20,665, June 2023: 418, and September 2023: 18. S34's cleaned security
records in this run have December 31 report and first-vintage dates. October or
November S12 holdings must not be presented as synchronized December holdings.

Downloaded with a read-only query, using snapshot dates between 2021-01-01 and
2023-12-31, the same five source fields `fdate`, `fundno`, `mgrcocd`,
`fundname`, `mgrco` from `tr_mutualfunds.s12type5`. The 12 quarterly snapshots
contain 211,374 rows; input and result paths are git-ignored. Run:

```bash
PYTHONPATH=src python src/holdings_pipeline/audit_s12_s34_timing.py
```

The result and SHA-256 input hashes are in
`_output/overlap/2022Q4/timing_security_audit_20261129.txt`. Date-specific fund
numbers and manager IDs are matching keys, not independently validated legal
ownership relationships; no cross-quarter fallback is applied to the sample.

### Unmatched S12 funds

- Of 12,938 clean funds absent from the December 2022 snapshot, 482 appear in
  at least one of the other eleven snapshots; 12,456 appear in none of the
  twelve. They represent $7.84T of the retained clean equity positions, not
  necessarily total fund AUM. Their nonappearance does not establish that they
  have no S34 manager, or reveal why they are absent.
- 4,021 of the 12,938 unmatched records have country field `UNITED STATES`;
  other countries also appear. Fund country is not a security eligibility
  filter, and this distribution alone does not explain mapping coverage.
- As a name diagnostic only, 377 unmatched funds have the same normalized name
  as at least one December snapshot name, including 246 with one snapshot fund
  ID for that normalized name. Names may be truncated or shared; none are
  accepted as links or used in the overlap calculations.

### Time consistency

Matching a fund's **selected S12 FDATE exactly** to the TYPE5 snapshot with the
same FDATE yields 8,173 mapped funds; 8,162 appear under both this rule and the
December snapshot, with zero code disagreements. Exact vintage adds 11 funds
and loses one relative to the December snapshot. This is an observed
same-vintage diagnostic, not independent validation that a manager filed a
specific fund's holdings or that TYPE5 defines report-date validity.

Among clean S12 fund IDs present in both relevant snapshots, 0/7,869 manager
codes changed between September and December 2022, 0/8,039 between December
2022 and March 2023, 41/7,896 by June 2023 and 99/7,829 by September 2023.
These comparisons condition on presence in both snapshots and do not justify
assuming mapping stability for missing funds or extrapolating a manager link.

### Same-security, same-date comparison

For a narrower sensitivity check, select S12 records with **both report and
first vintage date December 31, 2022**, match their fund to the December TYPE5
snapshot and compare with S34 at the same manager and CRSP `permno`. Aggregate
adjusted S12 shares over mapped funds within manager × security. The cleaned
S34 records use the same report and first vintage date. There are 169,195
common manager–security groups from 692 managers. Among these:

- 26,603 groups have S12/S34 share ratios between 0.99 and 1.01. They contain
  2.27% of S12 value in the common groups; 16,568 have one mapped S12 fund.
- 129,076 groups have ratios below 0.99 and 13,516 above 1.01; the median ratio
  is 0.4601. These are counts of groups, not counts of unique securities or
  independent investors. Low ratios can be consistent with a manager's other
  accounts; high ratios signal differences requiring investigation.

This closer security/date match is evidence consistent with economic overlap,
not conclusive proof of fund-to-filing inclusion: reporting, ownership scope,
share classes, mapping errors and fund coverage remain possible explanations.
The near-equality rule is a diagnostic, not a duplicate classifier. The 2.27%
denominator is S12 value in these common security groups, not all holdings.
We have not checked actual 13F filing-level evidence or obtained the original
FactSet dataset. No subtraction or exclusion has been performed.

## Parquet pipeline rerun (2026-12-03)

Regenerated 2022Q4 S34 directly from WRDS using the current `pull_s34.py`, with
historical CUSIP fallback disabled. It produced 1,203,720 clean holdings and
6,763 investors. Both overlap scripts were rerun using the current S34 Parquet
outputs and the previously cached S12 and TYPE5 inputs. All printed statistics
match the 2026-11-27 and 2026-11-29 audit outputs exactly; input file hashes
and formats differ and are recorded in the new local reports at
`_output/overlap/2022Q4/20261203_s34_parquet/`. This confirms consistency for
this Q4 rerun, not independently confirmed duplication or mapping validity.
