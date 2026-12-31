# Codebase ledger

## 2026-12-30 (US Eastern)

**VERIFIED** against the [Stata 19 NLS work panel](https://www.stata-press.com/data/r19/nlswork.dta) and its [six-field export](../data/MANIFEST.md). Raw rows are interviews. A panel is one NLS ID, time is the interview year and tenure is in years. Blank values are missing. Of 28,534 interviews, 9,527 are incomplete. Of 4,134 complete-case panels, 1,235 contribute to the conditional likelihood. The stress replay adds no independent observations.

### Architecture and resolved issues

- The core owns estimators, column-pivoted QR, group scores and covariance. The CLI owns CSV and JSON parsing, selected-column missingness and ID validation. Cargo.lock pins the CLI dependencies.
- The conditional estimator previously allocated forward, backward and tangent tables per group. Rolling mass, mean and covariance states now use the smaller outcome count. The stack path requires at most 16 observations, four columns and absolute predictors at most 20. Other panels use log masses. The packed design subtracts each panel's first row. FE omits dependent columns. Pooled and absorbed designs reject rank loss.
- Adaptive RE now brackets the posterior mode and discards mode updates from rejected line searches. A local Newton solve targets the integrated score. The covariance is internally on the log SD scale. The displayed variance parameter is log variance. The default of 24 nodes replaces 12 after the NLS node-sensitivity check.
- GEE no longer allocates a global dates-squared array for independence, exchangeable or AR(1) fits. Cluster scores combine complete panels. HDFE rejects stalled projections and unconverged subfits. Expected information supplies final weights for the analytical correction.
- Removed the synthetic-only timing report and old machine labels. Synthetic fixtures remain for regression checks. The raw ARM64 emitter is verified separately. The [receipt](../benchmarks/results.json) contains repeated real-data fits and absolute differences. The timing runner checks the likelihood and SE scaling identities on the replay.

### Verification evidence

- NLS CSV and JSON with nulls, NaN strings and a duplicated age regressor gave identical FE coefficients after omission. Independent subset enumeration with NumPy and SciPy reproduced OIM, HC0–HC3, CRV1–CRV3 with panel clusters and Bartlett lag 2 covariance to within 1e-12. The 199-draw wild score covariance was repeatable and positive definite on this sample.
- NLS two-way logit and probit both completed analytical and split-panel fits. Existing independent checks cover the HDFE logit MLE against R fixest. They do not establish finite-sample unbiasedness.

### Open limitations

- **High, 2026-12-30.** Finite adaptive integrals can change with node count and adaptation method. Several 12-node NLS fits missed the score tolerance. Check convergence and sensitivity before inference. No blanket Stata parity guarantee.
- **Medium, 2026-12-30.** The C and Rust short-panel kernels share a recurrence but use different line searches. Wall times include engine-specific loaders. The benchmark covers short panels with three predictors.
- **Medium, 2026-12-30.** The multi-way extension beyond two effects and adjusted-slope inference need separate validation. HC and CRV leverage corrections use linearized scores. Ordered-panel HAC is inappropriate when IDs carry no ordering information.

**VERIFIED** locally with `./scripts/verify.sh` on 2026-12-30. All six gates passed, including six Rust integration tests, 15 Python checks, deterministic Mach-O emission and a fresh comparison against the committed seven-run medians and estimates. The largest absolute discrepancy across the two published conditional fits was 3.64e-11. In an earlier 16-copy pilot the R total log likelihood differed from Rust by more than 1e-10. The six-copy replay keeps the absolute check on the unnormalized total and exceeds 100,000 input rows. No tolerance was relaxed.
