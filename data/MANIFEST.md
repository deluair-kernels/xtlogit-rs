# National Longitudinal Survey of Young Women

VERIFIED on 2026-12-30 (US Eastern) with StataNow 19.5 SE. The [Stata Press release 19 file](https://www.stata-press.com/data/r19/nlswork.dta) identifies the cohort as women aged 14–24 in 1968. Stata's `describe` reports a dataset timestamp of 27 Nov 2024 08:14, 28,534 observations and 21 variables.

Run Stata in batch mode from the repository root with `-b do data/export.do`. This selects six columns in source order and sorts by person and interview year. It preserves the numeric codes and missing fields. Tenure uses 17 significant digits to preserve the stored float.

| File | Rows excluding header | Columns | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| [nlswork.csv](nlswork.csv) | 28,534 | 6 | 793,509 | `36ae4082a8f58885d48f10de1e5315099b1e4fed07d56b0b7f187e42f03e8be9` |

`idcode` is the NLS ID, `year` the two-digit interview year, `age` age in years, `south` the South indicator, `union` the union indicator and `tenure` job tenure in years. A blank indicates missing information.

The benchmark drops rows missing any of these fields, leaving 19,007 observations in 4,134 panels. Six copies with disjoint IDs yield 114,042 rows and 24,804 panels. Repetition changes the likelihood scale and model-based SEs. Only the original data support empirical interpretation. The [receipt](../benchmarks/results.json) records SHA-256 for both the transient CSV and the little-endian XTLOGT01 representation of each workload.

The separate [binary manifest](manifest.json) covers generated regression fixtures only.
