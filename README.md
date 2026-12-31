# xtlogit-rs

Panel binary-choice econometrics (`xtlogit`, `xtprobit`, `xtcloglog`, `clogit`, and bias-corrected multi-way HDFE) in zero-dependency `#![forbid(unsafe_code)]` Rust plus an ultra-compact raw Apple Silicon ARM64+NEON Mach-O kernel.

## Scope & Estimators

1. **Chamberlain (1980) Conditional Fixed-Effects Logit (`xtlogit, fe` / `clogit`):** Log-space Krailo-Pike / Howard forward-backward recursive elementary symmetric polynomials with exact directional-tangent Hessian, immune to underflow/overflow even at large $T_i$, automatic separation/all-invariant panel dropping, and `OIM`, `OPG`, `HC1`, and panel `Cluster` VCEs.
2. **Butler-Moffitt & Rabe-Hesketh Random-Effects (`xtlogit, re` / `xtprobit, re` / `xtcloglog, re`):** Adaptive and non-adaptive Gauss-Hermite quadrature (orthonormal Hermite Golub-Welsch rules) with exact intra-class correlation $\rho = \sigma_u^2 / (\sigma_u^2 + \sigma_e^2)$ ($\sigma_e^2 = \pi^2/3$ for Logit, $1$ for Probit, $\pi^2/6$ for CLogLog), $\ln(\sigma_u^2)$, and likelihood-ratio test of $\rho = 0$ against pooled MLE.
3. **Mundlak-Chamberlain Correlated Random Effects (CRE):** Both Mundlak (1978) cluster means and Chamberlain (1980) full lead-lag time-slot projections estimated via adaptive GHQ, with joint Mundlak Wald test against strict RE.
4. **Liang-Zeger (1986) Population-Averaged GEE (`xtlogit, pa` / `xtprobit, pa` / `xtcloglog, pa`):** `Independent`, `Exchangeable`, `AR(1)`, and `Unstructured` working correlation matrices with model-based and robust sandwich VCE plus `QIC` / `QICu`.
5. **Fernández-Val & Weidner (2016) Multi-Way HDFE Logit / Probit / CLogLog:** Weighted alternating-projections IRLS with separation detection, 2-way and $M$-way analytical bias correction (exact Bartlett/Bartlett-spectrum score-Hessian bias terms + optional split-panel cross-over jackknife), and average partial effects (APEs).

## Architecture

- `crates/xtlogit-core`: Pure `std`-only Rust library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero `.unwrap()`/`.expect()`/`panic!`).
- `crates/xtlogit-cli`: Standalone CLI (`xtlogit fit ...` and `xtlogit bench-bin <fixture.bin>`).
- `silicon/`: Pure Python ARM64+NEON Mach-O binary emitter (`build/silicon_xtlogit`, **33,148 bytes / 32.371 KiB**, **3,900** instructions including **116** `.2d` NEON vector FP64 instructions, ad-hoc codesigned, `nm -u` empty, linking only `/usr/lib/libSystem.B.dylib`, `svc #0x80` file I/O + `CNTVCT_EL0` cycle timing). Supports Mode 0 (`xtlogit, re`), Mode 1 (`clogit`), and Mode 2 (`xtprobit, re`).
- `baselines/c/xtlogit.c`: Strict IEEE-754 C reference compiled with `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm` (no `-ffast-math`).

## Benchmark & Parity (`m5`, Single-Threaded)

All five engines execute strictly single-threaded (`threads = 1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`) on the `xtlogit_scale_20k` workload (`N = 20,000`, `G = 2,000` panels, `T = 10`, `K = 6` covariates, `Q = 12` adaptive Gauss-Hermite nodes, BFGS + central-difference OIM Hessian SEs, `tol = 1e-9`):

| Engine | Median (ms) | Min–Max (ms) | Peak RSS (MiB) | Threads | Speedup vs R | Speedup vs Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pure Rust (`std`-only)** (`target/release/xtlogit`) | **395.6** | 386.296–398.199 | 4.516 | 1 | **2.95x** | **1.12x** |
| Python (`numpy` + `scipy.optimize` BFGS) | 441.804 | 440.879–476.444 | 86.406 | 1 | 2.64x | 1.00x |
| **Raw ARM64+NEON Mach-O** (`build/silicon_xtlogit`) | **525.318** | 509.382–548.641 | **2.672** | 1 | **2.22x** | 0.84x |
| C (`clang -O3 -mcpu=native -lm`, strict IEEE-754) | 824.226 | 669.355–1013.492 | 4.031 | 1 | 1.41x | 0.54x |
| R (`stats::optim` BFGS + Golub-Welsch AGQ) | 1165.37 | 1024.786–1318.925 | 169.875 | 1 | 1.00x | 0.38x |

- **Numerical Parity (Silicon vs C vs Rust):** `max_abs_diff = 1.819e-12`, `max_rel_diff = 1.616e-16`.
- **Silicon Mach-O Footprint:** `33,148` bytes (`32.371 KiB`), `3,900` total instructions, `116` `.2d` NEON vector FP64 instructions (`1.57x` vs C `-O3`, `2.22x` vs R).
- **Measured Receipt:** [`benchmarks/results.json`](benchmarks/results.json) (recorded `2026-12-31T01:30:18Z`).

## Usage

### Rust CLI

```bash
cargo build --release
./target/release/xtlogit fit --input panel.csv --model fe --vce cluster
./target/release/xtlogit fit --input panel.csv --model re --link probit --nquad 12
./target/release/xtlogit fit --input panel.csv --model cre --cre-mode chamberlain --nquad 12
./target/release/xtlogit fit --input panel.csv --model pa --corr ar1 --vce cluster
./target/release/xtlogit fit --input panel.csv --model hdfe --fe-cols id_fe,time_fe --bias both
```

### Verification

Run the 6-gate local verification suite (dataset SHA-256 verification, Rust `fmt`/`clippy -D warnings`/`test --release`, Silicon byte-reproducibility + C build, `ruff` + `pytest` binary hygiene & parity vs `R survival`/`R fixest`/`statsmodels`/`scipy`, and idempotent benchmark check):

```bash
./scripts/verify.sh
```
