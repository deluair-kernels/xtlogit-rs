# xtlogit-rs

Rust estimators for binary panel data. The core uses only the standard library and forbids unsafe code. The CLI uses `csv` and `serde_json` for input.

## Union membership in the NLS

The [Stata Press NLS extract](data/MANIFEST.md) contains 28,534 interviews. There are 19,007 complete records for 4,134 women. Conditional logit identifies slopes from the 7,522 interviews of 1,235 women who changed union status. The estimator removes 2,509 panels with no observed union membership and 390 with membership at every observed interview.

Holding age and the South indicator fixed, one additional year of job tenure is associated with **6.44% higher odds** of union membership within a woman. This is a conditional association. A change in odds is distinct from a change in probability. The conditional log likelihood is −2,776.093358.

| Covariate | Log odds | OIM SE | Odds ratio |
|---|---:|---:|---:|
| age | -0.00299854 | 0.00618108 | 0.997006 |
| tenure | 0.06239280 | 0.01098537 | 1.064380 |
| south | -1.03508259 | 0.17531320 | 0.355197 |

## Same-host conditional logit

| Input rows | Engine | Fit ms | Wall ms | Fit / Rust | Max abs Δβ | Max abs ΔSE | Abs ΔLL |
|---:|---|---:|---:|---:|---:|---:|---:|
| 19,007 | Rust | 0.848 | 4.042 | 1.00× | 0 | 0 | 0 |
| 19,007 | Clang | 1.106 | 3.412 | 1.30× | 4.44e-16 | 1.73e-18 | 0 |
| 19,007 | Clang reference | 9.778 | 12.026 | 11.53× | 8.67e-18 | 1.67e-16 | 0 |
| 19,007 | Stata | 321.000 | 1023.495 | 378.57× | 1.63e-11 | 3.38e-13 | 4.55e-13 |
| 19,007 | R | 40.000 | 416.753 | 47.17× | 1.39e-17 | 4.16e-16 | 0 |
| 19,007 | Python | 16.910 | 155.980 | 19.94× | 2.22e-16 | 8.67e-19 | 4.55e-13 |
| 114,042 | Rust | 2.861 | 6.977 | 1.00× | 0 | 0 | 0 |
| 114,042 | Clang | 5.215 | 8.353 | 1.82× | 2.22e-16 | 6.94e-17 | 0 |
| 114,042 | Clang reference | 56.595 | 59.672 | 19.78× | 2.22e-16 | 2.78e-17 | 0 |
| 114,042 | Stata | 695.000 | 1457.768 | 242.90× | 1.39e-17 | 4.16e-17 | 3.64e-11 |
| 114,042 | R | 265.000 | 705.655 | 92.62× | 8.88e-16 | 5.55e-17 | 7.28e-12 |
| 114,042 | Python | 39.198 | 196.414 | 13.70× | 1.39e-17 | 1.39e-17 | 3.64e-12 |
| 114,042 | Rust serial | 4.607 | 9.045 | 1.61× | 2.22e-16 | 5.55e-17 | 0 |

## Additional Stata comparisons

| Model | Rust fit ms | Rust wall ms | Stata fit ms | Stata wall ms | Fit / Rust | Max abs Δβ | Max abs ΔSE | Abs ΔLL | Abs Δρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pa logit | 5.861 | 19.701 | 51.000 | 752.458 | 8.70× | 3.1e-13 | 4.16e-14 | n/a | n/a |
| pa probit | 8.157 | 24.130 | 51.000 | 744.050 | 6.25× | 2.66e-14 | 3.89e-14 | n/a | n/a |
| re logit | 513.961 | 536.227 | 1186.000 | 1882.774 | 2.31× | 0.000625 | 6.8e-05 | 0.0383 | 6.79e-05 |
| re probit | 1523.399 | 1536.989 | 1847.000 | 2546.349 | 1.21× | 3.15e-05 | 7.91e-07 | 0.000323 | 7.2e-06 |
| re cloglog | 552.452 | 566.414 | 1425.000 | 2129.654 | 2.58× | 0.000698 | 4.13e-05 | 0.0523 | 6.32e-05 |
| cre logit | 612.976 | 626.721 | 1666.000 | 2365.360 | 2.72× | 0.000848 | 0.000128 | 0.0479 | 9.19e-05 |

## How to read the comparisons

[Measured results and all seven samples per timing](benchmarks/results.json) come from one Apple M4 running macOS 26.7.5. Each row reports medians. Fit timing runs inside the process after input loading. Wall timing includes process startup, file parsing, estimation, output and shutdown. The ratio divides the engine's median fit time by Rust's. It says nothing about speed on a different design.

- **Conditional logit.** All engines estimate the same three slopes and observed-information SEs. Rust and C read the same binary representation. StataNow 19.5 SE, R and Python read the corresponding CSV. File creation is outside both timers. The [Stata timer](benchmarks/bench_stata.do) includes the pooled starting fit and `clogit`. R uses `survival::clogit(method="exact")`. Python uses NumPy and SciPy to enumerate subsets and solve the likelihood by Newton iteration. Enumeration is practical here because the longest complete panel has 12 rows.
- **Native comparison.** Clang 21 builds both C paths with `-O3 -mcpu=native` and no fast math. Clang uses the bounded moment recursion. Clang reference uses independent forward and backward log tables. The C solver uses a separate likelihood pass for line search. Rust reuses accepted derivatives. Both use one thread on the original sample. Rust can use eight scoped workers on the stress run. The serial row isolates this effect. BLAS thread limits are one.
- **Scale.** The replay assigns new IDs to six copies of each complete panel. Of 114,042 input rows, 45,132 contribute to the likelihood. The replay is for timing only. The runner checks that slopes stay fixed, log likelihood scales by six and OIM SEs shrink by the square root of six.
- **Additional models.** Both engines read the same 19,007 complete rows with an intercept. [Stata](benchmarks/bench_panel.do) uses `xtlogit`, `xtprobit` and `xtcloglog`. PA uses working independence. To compare its robust SEs, the runner multiplies the raw Rust SEs by `sqrt(G/(G−1))` with G = 4,134. The receipt keeps the unadjusted estimates. CRE includes estimation of all three panel means.
- **Precision.** Deltas are absolute differences from Rust. The coefficient and SE columns take maxima across regression terms, including the intercept and any means. FE slopes, SEs and total LL, plus PA coefficients and adjusted SEs, must agree within `1e-10`. The RE and CRE fits use 24 nodes with mode and curvature adaptation in Rust and mean and variance adaptation in Stata. Their finite quadrature approximations differ. Check node sensitivity and the reported score norm before using them. The conditional-logit speedups do not extend to every model.

## Usage

```bash
cargo build --release --locked
xt=./target/release/xtlogit
"$xt" fit --input data/nlswork.csv --model fe --y-col union \
  --panel-col idcode --time-col year --x-cols age,tenure,south --vce cluster
"$xt" fit --input data/nlswork.csv --model re --link probit --intercept \
  --y-col union --panel-col idcode --time-col year --x-cols age,tenure,south --nquad 24
"$xt" fit --input data/nlswork.csv --model hdfe --link logit --bias both \
  --y-col union --fe-cols idcode,year --x-cols age,tenure,south
```

CSV requires a header. JSON accepts an array of records in a `.json` file. Defaults are `y`, `panel_id`, `time_id` and all remaining columns except optional `cluster_id`. Use `--x-cols` to fix column order and ignore unrelated fields. Add `--intercept` for an explicit constant. IDs must be nonnegative integers below 2⁵³. Panel models sort by ID and time. A cluster must contain whole panels.

Rows missing any selected field are counted on stderr and excluded. Missing codes include blanks, null, NA, N/A, NaN and Stata missing codes. Outcomes must be numeric 0 or 1. Results are JSON on stdout. Check `converged` before interpreting any estimate.

## Estimation and inference

| Model | Method and controls |
|---|---|
| `fe` or `clogit` | Chamberlain conditional likelihood. Pivoted QR on within-panel differences removes dependent columns. `kept` and `omitted` use zero-based covariate indices. The elementary symmetric polynomial recursion tracks conditional moments in log space, with a bounded short-panel fast path. |
| `re` | Random intercept, logit, probit or complementary log-log. Use `--adaptive false` for fixed Gauss-Hermite nodes. The information matrix uses central differences of integrated scores. |
| `cre` | `--cre-mode mundlak` adds panel means. `chamberlain` adds period-specific projections for 2–24 distinct dates, substituting a panel mean for absent dates. |
| `pa` | Liang-Zeger GEE with `--corr indep`, `exch`, `ar1` or `unstr`. Robust sandwich by default, `--vce oim` for model-based covariance. AR(1) uses integer time gaps and estimates correlation from adjacent periods. Unstructured correlation supports up to 64 dates. |
| `hdfe` | Weighted alternating projections and recursive removal of constant-outcome levels. `--bias none`, `analytical`, `jackknife` or `both`. With both, the primary result is analytical. For positive `--bandwidth`, sort within the first FE dimension chronologically before fitting. |

FE, RE and CRE accept `--vce oim`, `opg`, `hc0`–`hc3`, `crv1`–`crv3`, `hac:L` and `bootstrap:B`. HC uses one score per panel. CRV sums scores by cluster, defaulting to panel ID. HC1 and CRV1 multiply the sandwich by the group count divided by that count minus one. `cluster` aliases CRV1. HC2/CRV2 and HC3/CRV3 are linearized score adjustments using the inverse square root or inverse of `I − H_g B`, with group information `H_g` and inverse total information `B`. These are not delete-group refits. HAC uses Bartlett weights over **ordered panel scores**. Only use it if panel order is meaningful. Bootstrap uses B fixed-seed Rademacher wild cluster score draws.

Pooled and absorbed rank failures return errors. Constant-outcome screening does not detect every form of separation. The HDFE analytical correction follows the two-way framework of [Fernández-Val and Weidner](https://arxiv.org/abs/1311.7065). Extensions beyond two dimensions are experimental. Corrected slopes retain the uncorrected model covariance. Partial effects are continuous derivatives. The benchmark makes no HDFE speed or corrected-SE parity claim.

## Local verification

```bash
./scripts/verify.sh
# Regenerate the full timing receipt after building both native baselines
/tmp/sota-venv/bin/python benchmarks/run_benchmarks.py
/tmp/sota-venv/bin/python benchmarks/run_benchmarks.py --tables
```

Full verification requires Apple Silicon macOS, Rust, Clang, uv, R with survival and fixest, StataNow 19.5 SE and Python with NumPy and SciPy. Override paths with `STATA`, `RSCRIPT` and `SOTA_PYTHON`. The local script checks tracked-file hygiene, fixture digests, formatting, Clippy, Rust release tests, reproducible ARM64 Mach-O emission, C compilation, Python parity checks, one fresh run per benchmark and the published tables. The legacy binary fixtures exercise regression and binary hygiene only.

See the [Stata xtlogit manual](https://www.stata.com/manuals/xtxtlogit.pdf), [dataset provenance](data/MANIFEST.md) and [codebase ledger](docs/CODEBASE_LEDGER.md).
