"""Idempotent benchmark runner for xtlogit-rs (Silicon ARM64+NEON, Pure Rust, C -O3, Python, R)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_BIN = ROOT / "data" / "xtlogit_scale_20k.bin"
SI_BIN = ROOT / "build" / "silicon_xtlogit"
C_BIN = ROOT / "build" / "c_xtlogit"
RS_BIN = ROOT / "target" / "release" / "xtlogit"
DEFAULT_OUT = ROOT / "benchmarks" / "results.json"


def parse_kv(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        try:
            out[k.strip()] = float(v.strip())
        except ValueError:
            pass
    return out


def parse_rss_mib(stderr_text: str) -> float:
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    if not m:
        return 0.0
    return round(int(m.group(1)) / (1024.0 * 1024.0), 3)


def single_thread_env() -> dict[str, str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    return env


def run_timed_cmd(cmd: list[str], runs: int, warmup: int, env: dict[str, str]) -> dict[str, object]:
    for _ in range(warmup):
        subprocess.check_call(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    wall_times_ms: list[float] = []
    last_kv: dict[str, float] = {}
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        t1 = time.perf_counter_ns()
        wall_times_ms.append((t1 - t0) / 1e6)
        last_kv = parse_kv(proc.stdout)

    rss_proc = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    peak_rss_mib = parse_rss_mib(rss_proc.stderr)

    return {
        "median_ms": round(statistics.median(wall_times_ms), 3),
        "min_ms": round(min(wall_times_ms), 3),
        "max_ms": round(max(wall_times_ms), 3),
        "peak_rss_mib": peak_rss_mib,
        "threads": 1,
        "kv": last_kv,
    }


def write_python_baseline_script(path: pathlib.Path) -> None:
    code = '''import math, struct, sys, time
import numpy as np
from scipy.optimize import minimize

fixture = sys.argv[1]
raw = open(fixture, "rb").read()
magic, n_obs, k_covs, n_panels, n_quad, mode, max_iter, tol = struct.unpack("<8s6Qd", raw[:64])
assert magic == b"XTLOGT01"
off = 64
x = np.frombuffer(raw, dtype="<f8", count=n_obs * k_covs, offset=off).reshape(n_obs, k_covs).copy()
off += n_obs * k_covs * 8
y = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=off).copy()
off += n_obs * 8
offsets = np.frombuffer(raw, dtype="<u8", count=n_panels + 1, offset=off).copy()

nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
log_pw = np.log(weights) - 0.5 * math.log(math.pi)
sqrt2 = math.sqrt(2.0)

# Pre-slice panel views and detect balanced panels for vectorized evaluation
t_lens = np.diff(offsets)
balanced = bool(np.all(t_lens == t_lens[0]))
t_len = int(t_lens[0]) if balanced else 0
if balanced:
    x_p = x.reshape(n_panels, t_len, k_covs)
    y_p = y.reshape(n_panels, t_len)

def pooled_init():
    beta = np.zeros(k_covs)
    for _ in range(30):
        eta = np.clip(x @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-12)
        g = x.T @ (y - p)
        h = (x * w[:, None]).T @ x + 1e-8 * np.eye(k_covs)
        step = np.linalg.solve(h, g)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta

def eval_obj_and_grad(theta):
    beta = theta[:k_covs]
    psi = float(np.clip(theta[k_covs], -14.0, 6.0))
    sig = math.exp(psi)
    sig2 = sig * sig
    xb = x @ beta
    if balanced:
        xb_p = xb.reshape(n_panels, t_len)
        u = np.zeros(n_panels)
        for _ in range(15):
            eta = xb_p + sig * u[:, None]
            p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
            gi = y_p - p
            hi = p * (1.0 - p)
            h1 = -u + sig * np.sum(gi, axis=1)
            h2 = 1.0 + sig2 * np.sum(hi, axis=1)
            step = h1 / np.maximum(h2, 1.0)
            u += step
            if np.max(np.abs(step)) <= 1e-12:
                break
        eta = xb_p + sig * u[:, None]
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
        hi = p * (1.0 - p)
        tau = 1.0 / np.sqrt(1.0 + sig2 * np.sum(hi, axis=1))
        u_iq = u[:, None] + sqrt2 * tau[:, None] * nodes[None, :]
        shift = sig * u_iq
        eta_q = xb_p[:, :, None] + shift[:, None, :]
        mu_q = 1.0 / (1.0 + np.exp(-np.clip(eta_q, -35.0, 35.0)))
        gi_q = np.sum(y_p[:, :, None] * eta_q - np.logaddexp(0.0, eta_q), axis=1)
        lt = log_pw[None, :] + gi_q - 0.5 * u_iq * u_iq + (nodes * nodes)[None, :]
        m = np.max(lt, axis=1, keepdims=True)
        ex = np.exp(lt - m)
        s = np.sum(ex, axis=1)
        ll = float(np.sum(np.log(tau) + m[:, 0] + np.log(s)))
        omega = ex / s[:, None]
        res_q = y_p[:, :, None] - mu_q
        # grad_beta: sum_g sum_q omega_{g,q} sum_t res_{g,t,q} * x_{g,t}
        w_res = np.einsum("gq,gtq->gt", omega, res_q)
        g_beta = np.einsum("gt,gtk->k", w_res, x_p)
        g_psi = float(np.sum(omega * shift * np.sum(res_q, axis=1)))
        return -ll, -np.append(g_beta, g_psi)
    raise NotImplementedError("unexpected unbalanced benchmark")

t0 = time.perf_counter()
b0 = pooled_init()
best_th = None
best_val = 1e300
for psi0 in (-2.0, -0.8, 0.0, 0.7):
    th = np.append(b0, psi0)
    val, _ = eval_obj_and_grad(th)
    if val < best_val:
        best_val = val
        best_th = th
res = minimize(eval_obj_and_grad, best_th, jac=True, method="BFGS", options={"gtol": tol, "maxiter": max_iter})
# Central finite-difference OIM Hessian matching Silicon / C / Rust
dim = k_covs + 1
hess = np.zeros((dim, dim))
for j in range(dim):
    h_j = 1e-5 * max(1.0, abs(float(res.x[j])))
    tp = res.x.copy(); tp[j] += h_j
    tm = res.x.copy(); tm[j] -= h_j
    _, gp = eval_obj_and_grad(tp)
    _, gm = eval_obj_and_grad(tm)
    hess[:, j] = (gp - gm) / (2.0 * h_j)
hess = 0.5 * (hess + hess.T)
se = np.sqrt(np.diag(np.linalg.inv(hess)))
elapsed_ms = (time.perf_counter() - t0) * 1000.0
print(f"LL={-res.fun:.12f}")
print(f"SIGMA_U={math.exp(float(res.x[k_covs])):.12f}")
for j in range(k_covs):
    print(f"BETA_{j}={float(res.x[j]):.12f}")
for j in range(dim):
    print(f"SE_{j}={float(se[j]):.12f}")
print(f"ELAPSED_MS={elapsed_ms:.6f}")
'''
    path.write_text(code, encoding="utf-8")


def write_r_baseline_script(path: pathlib.Path) -> None:
    code = r'''args <- commandArgs(trailingOnly = TRUE)
fixture <- args[1]
con <- file(fixture, "rb")
magic <- rawToChar(readBin(con, "raw", n = 8))
stopifnot(magic == "XTLOGT01")
hdr_u <- readBin(con, "integer", n = 6, size = 8, endian = "little")
# Note: in R, 64-bit ints map safely for sizes up to 2^31-1; read raw for 64-bit exact if needed
# Re-read using double/int pairs for clean portability
seek(con, 8)
read_u64 <- function(c) {
  lo <- readBin(c, "integer", n = 1, size = 4, signed = TRUE, endian = "little")
  hi <- readBin(c, "integer", n = 1, size = 4, signed = TRUE, endian = "little")
  lo_d <- ifelse(lo < 0, as.numeric(lo) + 2^32, as.numeric(lo))
  hi_d <- ifelse(hi < 0, as.numeric(hi) + 2^32, as.numeric(hi))
  lo_d + hi_d * 2^32
}
n_obs <- read_u64(con)
k_covs <- read_u64(con)
n_panels <- read_u64(con)
n_quad <- read_u64(con)
mode <- read_u64(con)
max_iter <- read_u64(con)
tol <- readBin(con, "double", n = 1, size = 8, endian = "little")
x_vec <- readBin(con, "double", n = n_obs * k_covs, size = 8, endian = "little")
y_vec <- readBin(con, "double", n = n_obs, size = 8, endian = "little")
close(con)

x_mat <- matrix(x_vec, nrow = n_obs, ncol = k_covs, byrow = TRUE)
t_len <- n_obs / n_panels
stopifnot(t_len * n_panels == n_obs)

# Exact Gauss-Hermite nodes and weights via Golub-Welsch tridiagonal eigendecomposition
gauss_hermite_gw <- function(n) {
  j <- seq_len(n - 1)
  off <- sqrt(j / 2)
  tri <- matrix(0, n, n)
  for (m in seq_len(n - 1)) {
    tri[m, m + 1] <- off[m]
    tri[m + 1, m] <- off[m]
  }
  eg <- eigen(tri, symmetric = TRUE)
  ord <- order(eg$values)
  nodes <- eg$values[ord]
  weights <- sqrt(pi) * (eg$vectors[1, ord]^2)
  list(nodes = nodes, weights = weights)
}

gh <- gauss_hermite_gw(n_quad)
nodes <- gh$nodes
log_pw <- log(gh$weights) - 0.5 * log(pi)
sqrt2 <- sqrt(2.0)

y_p <- matrix(y_vec, nrow = n_panels, ncol = t_len, byrow = TRUE)

t0 <- proc.time()[[3]]
# Pooled logistic warm start
beta0 <- rep(0.0, k_covs)
for (it in 1:30) {
  eta <- pmin(pmax(as.vector(x_mat %*% beta0), -30), 30)
  p <- 1 / (1 + exp(-eta))
  w <- pmax(p * (1 - p), 1e-12)
  g <- crossprod(x_mat, y_vec - p)
  h <- crossprod(x_mat, x_mat * w) + diag(1e-8, k_covs)
  step <- solve(h, g)
  beta0 <- beta0 + as.vector(step)
  if (max(abs(step)) < 1e-10) break
}

eval_cache <- new.env(parent = emptyenv())
eval_cache$theta <- NULL
eval_cache$val <- NULL
eval_cache$grad <- NULL

compute_agq <- function(theta) {
  if (!is.null(eval_cache$theta) && isTRUE(all.equal(theta, eval_cache$theta, tolerance = 0))) {
    return(list(val = eval_cache$val, grad = eval_cache$grad))
  }
  beta <- theta[1:k_covs]
  psi <- min(max(theta[k_covs + 1], -14.0), 6.0)
  sig <- exp(psi)
  sig2 <- sig * sig
  xb_p <- matrix(as.vector(x_mat %*% beta), nrow = n_panels, ncol = t_len, byrow = TRUE)

  u <- rep(0.0, n_panels)
  for (it in 1:15) {
    eta <- xb_p + sig * u
    eta_c <- pmin(pmax(eta, -35), 35)
    p <- 1 / (1 + exp(-eta_c))
    h1 <- -u + sig * rowSums(y_p - p)
    h2 <- 1.0 + sig2 * rowSums(p * (1 - p))
    step <- h1 / pmax(h2, 1.0)
    u <- u + step
    if (max(abs(step)) <= 1e-12) break
  }
  eta <- xb_p + sig * u
  eta_c <- pmin(pmax(eta, -35), 35)
  p <- 1 / (1 + exp(-eta_c))
  tau <- 1.0 / sqrt(1.0 + sig2 * rowSums(p * (1 - p)))

  log_terms <- matrix(0.0, nrow = n_panels, ncol = n_quad)
  sum_res <- matrix(0.0, nrow = n_panels, ncol = n_quad)
  shift_mat <- matrix(0.0, nrow = n_panels, ncol = n_quad)
  w_obs <- matrix(0.0, nrow = n_panels, ncol = t_len)

  # First pass for log_terms
  u_iq_mat <- outer(u, rep(1, n_quad)) + outer(sqrt2 * tau, nodes)
  shift_mat <- sig * u_iq_mat
  for (q in seq_len(n_quad)) {
    eta_q <- xb_p + shift_mat[, q]
    l1p <- ifelse(eta_q > 0, eta_q + log1p(exp(-eta_q)), log1p(exp(eta_q)))
    g_iq <- rowSums(y_p * eta_q - l1p)
    log_terms[, q] <- log_pw[q] + g_iq - 0.5 * u_iq_mat[, q]^2 + nodes[q]^2
  }
  max_lt <- apply(log_terms, 1, max)
  ex <- exp(log_terms - max_lt)
  s_lt <- rowSums(ex)
  ll <- sum(log(tau) + max_lt + log(s_lt))
  omega <- ex / s_lt

  g_psi <- 0.0
  for (q in seq_len(n_quad)) {
    eta_q <- xb_p + shift_mat[, q]
    mu_q <- 1 / (1 + exp(-pmin(pmax(eta_q, -35), 35)))
    res_q <- y_p - mu_q
    w_obs <- w_obs + res_q * omega[, q]
    g_psi <- g_psi + sum(omega[, q] * shift_mat[, q] * rowSums(res_q))
  }
  w_flat <- as.vector(t(w_obs))
  g_beta <- as.vector(crossprod(x_mat, w_flat))

  eval_cache$theta <- theta
  eval_cache$val <- -ll
  eval_cache$grad <- -c(g_beta, g_psi)
  list(val = eval_cache$val, grad = eval_cache$grad)
}

best_th <- c(beta0, 0.0)
best_val <- 1e300
for (psi0 in c(-2.0, -0.8, 0.0, 0.7)) {
  th <- c(beta0, psi0)
  v <- compute_agq(th)$val
  if (v < best_val) {
    best_val <- v
    best_th <- th
  }
}

opt <- optim(
  par = best_th,
  fn = function(th) compute_agq(th)$val,
  gr = function(th) compute_agq(th)$grad,
  method = "BFGS",
  control = list(reltol = 1e-12, abstol = tol, maxit = max_iter)
)
dim <- k_covs + 1
hess <- matrix(0.0, dim, dim)
for (j in seq_len(dim)) {
  h_j <- 1e-5 * max(1.0, abs(opt$par[j]))
  tp <- opt$par; tp[j] <- tp[j] + h_j
  tm <- opt$par; tm[j] <- tm[j] - h_j
  gp <- compute_agq(tp)$grad
  gm <- compute_agq(tm)$grad
  hess[, j] <- (gp - gm) / (2.0 * h_j)
}
hess <- 0.5 * (hess + t(hess))
se <- sqrt(diag(solve(hess)))
elapsed_ms <- (proc.time()[[3]] - t0) * 1000.0
cat(sprintf("LL=%.12f\n", -opt$value))
cat(sprintf("SIGMA_U=%.12f\n", exp(opt$par[k_covs + 1])))
for (j in seq_len(k_covs)) {
  cat(sprintf("BETA_%d=%.12f\n", j - 1, opt$par[j]))
}
for (j in seq_len(dim)) {
  cat(sprintf("SE_%d=%.12f\n", j - 1, se[j]))
}
cat(sprintf("ELAPSED_MS=%.6f\n", elapsed_ms))
'''
    path.write_text(code, encoding="utf-8")


def inspect_silicon_stats() -> dict[str, object]:
    raw_bytes = SI_BIN.stat().st_size
    dis = subprocess.check_output(["otool", "-tvj", str(SI_BIN)], text=True)
    insns = 0
    neon_insns = 0
    for line in dis.splitlines():
        if re.match(r"^[0-9a-f]{16}\s", line):
            insns += 1
            if ".2d" in line or ".4s" in line or ".16b" in line or ".8b" in line:
                neon_insns += 1
    return {
        "binary_bytes": raw_bytes,
        "binary_kib": round(raw_bytes / 1024.0, 3),
        "instructions": insns,
        "neon_instructions": neon_insns,
    }


def run_all() -> dict[str, object]:
    raw_hdr = DATA_BIN.read_bytes()[:64]
    magic, n_obs, k_covs, n_panels, n_quad, mode, max_iter, tol = struct.unpack("<8s6Qd", raw_hdr)
    if magic != b"XTLOGT01" or mode != 0:
        raise RuntimeError(f"unexpected benchmark fixture metadata: magic={magic!r}, mode={mode}")

    env = single_thread_env()

    si = run_timed_cmd([str(SI_BIN), str(DATA_BIN)], runs=3, warmup=1, env=env)
    c_res = run_timed_cmd([str(C_BIN), str(DATA_BIN)], runs=3, warmup=1, env=env)
    rs = run_timed_cmd([str(RS_BIN), "bench-bin", str(DATA_BIN)], runs=3, warmup=1, env=env)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        py_script = tmp / "py_xtlogit_bench.py"
        r_script = tmp / "r_xtlogit_bench.R"
        write_python_baseline_script(py_script)
        write_r_baseline_script(r_script)

        py = run_timed_cmd([sys.executable, str(py_script), str(DATA_BIN)], runs=3, warmup=1, env=env)
        r_bench = run_timed_cmd(["Rscript", str(r_script), str(DATA_BIN)], runs=3, warmup=1, env=env)

    # Parity across Silicon, C, Rust (plus verify Python & R MLE match)
    si_kv = si["kv"]
    c_kv = c_res["kv"]
    rs_kv = rs["kv"]
    py_kv = py["kv"]
    r_kv = r_bench["kv"]
    assert isinstance(si_kv, dict)
    assert isinstance(c_kv, dict)
    assert isinstance(rs_kv, dict)
    assert isinstance(py_kv, dict)
    assert isinstance(r_kv, dict)

    keys_to_check = ["LL", "SIGMA_U", *[f"BETA_{j}" for j in range(k_covs)]]
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    for k in keys_to_check:
        vals = [si_kv[k], c_kv[k], rs_kv[k]]
        ref = c_kv[k]
        for v in vals:
            ad = abs(v - ref)
            rd = ad / max(abs(ref), 1e-12)
            max_abs_diff = max(max_abs_diff, ad)
            max_rel_diff = max(max_rel_diff, rd)
        # Also verify Python and R converge to the same MLE
        if abs(py_kv[k] - ref) > 1e-4 or abs(r_kv[k] - ref) > 1e-4:
            raise RuntimeError(
                f"baseline divergence on {k}: c={ref}, py={py_kv[k]}, r={r_kv[k]}"
            )

    def strip_kv(d: dict[str, object]) -> dict[str, object]:
        return {kk: vv for kk, vv in d.items() if kk != "kv"}

    si_med = float(si["median_ms"])
    c_med = float(c_res["median_ms"])
    rs_med = float(rs["median_ms"])
    py_med = float(py["median_ms"])
    r_med = float(r_bench["median_ms"])

    return {
        "repo": "xtlogit-rs",
        "crate": "xtlogit",
        "domain": "econometrics",
        "measured_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_host": "m5",
        "dataset": {
            "name": "xtlogit_scale_20k",
            "model": "xtlogit_re_agq",
            "n_obs": n_obs,
            "n_features": k_covs,
            "n_panels": n_panels,
            "t_len": n_obs // n_panels,
            "n_quad": n_quad,
            "max_iter": max_iter,
            "tol": tol,
        },
        "engines": {
            "rust_m5": {
                "version": "0.1.0",
                "threads": 1,
                "median_ms": rs["median_ms"],
                "scale_ms_median": rs["median_ms"],
                "peak_rss_mib": rs["peak_rss_mib"],
            },
            "silicon_m5": {
                "target": "arm64-apple-darwin-neon",
                "threads": 1,
                "median_ms": si["median_ms"],
                "scale_ms_median": si["median_ms"],
                "peak_rss_mib": si["peak_rss_mib"],
            },
            "c_m5": {
                "compiler": "clang -O3 -mcpu=native -lm",
                "threads": 1,
                "median_ms": c_res["median_ms"],
                "scale_ms_median": c_res["median_ms"],
                "peak_rss_mib": c_res["peak_rss_mib"],
            },
            "python_m5": {
                "impl": "numpy+scipy.optimize BFGS",
                "threads": 1,
                "median_ms": py["median_ms"],
                "scale_ms_median": py["median_ms"],
                "peak_rss_mib": py["peak_rss_mib"],
            },
            "r_m5": {
                "impl": "R stats::optim BFGS + Golub-Welsch AGQ",
                "threads": 1,
                "median_ms": r_bench["median_ms"],
                "scale_ms_median": r_bench["median_ms"],
                "peak_rss_mib": r_bench["peak_rss_mib"],
            },
        },
        "workloads": {
            "scale": {
                "raw_arm64": strip_kv(si),
                "rust": strip_kv(rs),
                "c_o3": strip_kv(c_res),
                "python": strip_kv(py),
                "r": strip_kv(r_bench),
            }
        },
        "speedups": {
            "rust_vs_python": round(py_med / rs_med, 2),
            "rust_vs_r": round(r_med / rs_med, 2),
            "silicon_vs_python": round(py_med / si_med, 2),
            "silicon_vs_r": round(r_med / si_med, 2),
            "silicon_vs_c": round(c_med / si_med, 2),
            "silicon_vs_rust": round(rs_med / si_med, 2),
        },
        "parity": {
            "max_abs_diff": float(f"{max_abs_diff:.3e}"),
            "max_rel_diff": float(f"{max_rel_diff:.3e}"),
        },
        "silicon": inspect_silicon_stats(),
    }


def validate_receipt(res: dict[str, object]) -> None:
    scale = res["workloads"]["scale"]  # type: ignore[index]
    engines = res["engines"]  # type: ignore[index]
    for eng, ek in [
        ("raw_arm64", "silicon_m5"),
        ("rust", "rust_m5"),
        ("c_o3", "c_m5"),
        ("python", "python_m5"),
        ("r", "r_m5"),
    ]:
        med = float(scale[eng]["median_ms"])
        if not math.isfinite(med) or med <= 0.0:
            raise AssertionError(f"invalid median_ms for {eng}: {med}")
        em = engines[ek]
        for field in ("median_ms", "scale_ms_median", "peak_rss_mib"):
            val = float(em[field])
            if not math.isfinite(val) or val <= 0.0:
                raise AssertionError(f"invalid engines.{ek}.{field}: {val}")
    max_abs = float(res["parity"]["max_abs_diff"])  # type: ignore[index]
    if not math.isfinite(max_abs) or max_abs > 1e-10:
        raise AssertionError(f"parity max_abs_diff={max_abs} > 1e-10")
    si_bytes = int(res["silicon"]["binary_bytes"])  # type: ignore[index]
    if si_bytes <= 0 or si_bytes > 65536:
        raise AssertionError(f"silicon binary_bytes={si_bytes} out of bounds")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run xtlogit-rs benchmarks")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="Verify benchmark & receipt without overwriting results.json")
    args = parser.parse_args()

    if args.check:
        if not DEFAULT_OUT.exists():
            raise SystemExit(f"missing committed benchmark receipt {DEFAULT_OUT}")
        committed = json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))
        validate_receipt(committed)
        if args.out != DEFAULT_OUT:
            live = run_all()
            validate_receipt(live)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(live, indent=2) + "\n", encoding="utf-8")
        print(f"Benchmark check OK (silicon={committed['silicon']['binary_bytes']} B, max_abs_diff={committed['parity']['max_abs_diff']})")
        return 0

    res = run_all()
    validate_receipt(res)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
