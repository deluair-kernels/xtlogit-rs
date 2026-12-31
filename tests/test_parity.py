"""Class A numerical parity tests across Silicon ARM64+NEON, C -O3, Pure Rust, Python, and R."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import struct
import subprocess
import tempfile

import numpy as np
import pytest
import statsmodels.api as sm
from scipy.optimize import minimize
from statsmodels.genmod import cov_struct, families

ROOT = pathlib.Path(__file__).resolve().parent.parent
SI_BIN = ROOT / "build" / "silicon_xtlogit"
C_BIN = ROOT / "build" / "c_xtlogit"
RS_BIN = ROOT / "target" / "release" / "xtlogit"
DATA_DIR = ROOT / "data"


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


def read_xtlogt01(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    raw = path.read_bytes()
    _magic, n_obs, k_covs, n_panels, n_quad, mode, _mi, _tol = struct.unpack("<8s6Qd", raw[:64])
    off = 64
    x = np.frombuffer(raw, dtype="<f8", count=n_obs * k_covs, offset=off).reshape(n_obs, k_covs).copy()
    off += n_obs * k_covs * 8
    y = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=off).copy()
    off += n_obs * 8
    panel_offsets = np.frombuffer(raw, dtype="<u8", count=n_panels + 1, offset=off).copy()
    off += (n_panels + 1) * 8
    time_ids = np.frombuffer(raw, dtype="<u4", count=n_obs, offset=off).copy()
    return x, y, panel_offsets, time_ids, n_quad, mode


def run_rust_csv(csv_path: pathlib.Path, args: list[str]) -> dict:
    proc = subprocess.run(
        [str(RS_BIN), "fit", "--input", str(csv_path), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    "fixture_name",
    ["xtlogit_parity_re.bin", "xtlogit_parity_fe.bin", "xtlogit_parity_probit.bin"],
)
def test_three_way_binary_parity_silicon_c_rust(fixture_name: str) -> None:
    fixture = DATA_DIR / fixture_name
    assert fixture.is_file(), f"Missing fixture {fixture}"

    si_kv = parse_kv(subprocess.check_output([str(SI_BIN), str(fixture)], text=True))
    c_kv = parse_kv(subprocess.check_output([str(C_BIN), str(fixture)], text=True))
    rs_kv = parse_kv(subprocess.check_output([str(RS_BIN), "bench-bin", str(fixture)], text=True))

    assert si_kv["CONVERGED"] == 1.0
    assert c_kv["CONVERGED"] == 1.0
    assert rs_kv["CONVERGED"] == 1.0

    skip = {"TICKS_TOTAL", "CNTFRQ", "ELAPSED_MS", "LR_RHO_P"}
    shared_keys = [k for k in c_kv if k in si_kv and k in rs_kv and k not in skip]
    assert len(shared_keys) >= 10

    max_diff = 0.0
    for k in shared_keys:
        for ref in (c_kv[k], rs_kv[k]):
            diff = abs(si_kv[k] - ref)
            max_diff = max(max_diff, diff)
            assert diff <= 1e-10, f"{fixture_name} key={k}: si={si_kv[k]} vs ref={ref} (diff={diff})"
    assert max_diff <= 1e-10


def test_clogit_exact_parity_against_r_survival() -> None:
    fixture = DATA_DIR / "xtlogit_parity_fe.bin"
    x, y, offsets, tids, _, _ = read_xtlogt01(fixture)
    n_obs, k_covs = x.shape
    n_panels = len(offsets) - 1
    pids = np.empty(n_obs, dtype=np.int64)
    for g in range(n_panels):
        pids[offsets[g] : offsets[g + 1]] = g

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        csv_path = tmp / "fe.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["y", "panel_id", "time_id", *[f"x{j}" for j in range(k_covs)]])
            for i in range(n_obs):
                w.writerow([int(y[i]), int(pids[i]), int(tids[i]), *[float(x[i, j]) for j in range(k_covs)]])

        rs_res = run_rust_csv(csv_path, ["--model", "fe", "--tol", "1e-11"])

        r_script = tmp / "r_clogit.R"
        r_script.write_text(
            f"""
library(survival)
df <- read.csv("{csv_path}")
m <- clogit(y ~ x0 + x1 + x2 + strata(panel_id), data=df, method="exact", control=coxph.control(eps=1e-12, iter.max=100))
s <- summary(m)$coefficients
cat(sprintf("LL=%.12f\\n", as.numeric(m$loglik[2])))
for (i in 1:3) {{
  cat(sprintf("BETA_%d=%.12f\\n", i-1, coef(m)[i]))
  cat(sprintf("SE_%d=%.12f\\n", i-1, s[i, "se(coef)"]))
}}
""",
            encoding="utf-8",
        )
        r_out = subprocess.check_output(["Rscript", str(r_script)], text=True)
        r_kv = parse_kv(r_out)

        assert abs(rs_res["log_likelihood"] - r_kv["LL"]) <= 1e-9
        for j in range(k_covs):
            assert abs(rs_res["beta"][j] - r_kv[f"BETA_{j}"]) <= 1e-9
            assert abs(rs_res["params"][j]["std_error"] - r_kv[f"SE_{j}"]) <= 1e-9


def _agq_nll(
    theta: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    offsets: np.ndarray,
    nodes: np.ndarray,
    log_pw: np.ndarray,
    is_probit: bool,
) -> float:
    from scipy.special import log_ndtr

    k_covs = x.shape[1]
    n_panels = len(offsets) - 1
    beta = theta[:k_covs]
    sig = math.exp(float(np.clip(theta[k_covs], -14.0, 6.0)))
    xb = x @ beta
    tot_ll = 0.0
    for g in range(n_panels):
        r0, r1 = int(offsets[g]), int(offsets[g + 1])
        yg = y[r0:r1]
        xbg = xb[r0:r1]
        u = 0.0
        for _ in range(15):
            eta = xbg + sig * u
            if is_probit:
                ec = np.clip(eta, -35.0, 35.0)
                phi = np.exp(-0.5 * ec * ec) / math.sqrt(2.0 * math.pi)
                p1 = np.exp(log_ndtr(ec))
                p0 = np.exp(log_ndtr(-ec))
                r1v = phi / np.maximum(p1, 1e-300)
                r0v = phi / np.maximum(p0, 1e-300)
                gi = yg * r1v - (1.0 - yg) * r0v
                hi = yg * r1v * (r1v + ec) + (1.0 - yg) * r0v * (r0v - ec)
            else:
                p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
                gi = yg - p
                hi = p * (1.0 - p)
            h1 = -u + sig * float(np.sum(gi))
            h2 = 1.0 + (sig * sig) * float(np.sum(hi))
            step = h1 / max(h2, 1.0)
            u += step
            if abs(step) <= 1e-12 * (1.0 + abs(u)):
                break
        eta = xbg + sig * u
        if is_probit:
            ec = np.clip(eta, -35.0, 35.0)
            phi = np.exp(-0.5 * ec * ec) / math.sqrt(2.0 * math.pi)
            r1v = phi / np.maximum(np.exp(log_ndtr(ec)), 1e-300)
            r0v = phi / np.maximum(np.exp(log_ndtr(-ec)), 1e-300)
            hi = yg * r1v * (r1v + ec) + (1.0 - yg) * r0v * (r0v - ec)
        else:
            p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
            hi = p * (1.0 - p)
        tau = 1.0 / math.sqrt(1.0 + (sig * sig) * float(np.sum(hi)))

        u_iq = u + math.sqrt(2.0) * tau * nodes
        eta_q = xbg[:, None] + sig * u_iq[None, :]
        if is_probit:
            ec = np.clip(eta_q, -35.0, 35.0)
            gi_q = np.sum(yg[:, None] * log_ndtr(ec) + (1.0 - yg[:, None]) * log_ndtr(-ec), axis=0)
        else:
            gi_q = np.sum(yg[:, None] * eta_q - np.logaddexp(0.0, eta_q), axis=0)
        lt = log_pw + gi_q - 0.5 * u_iq * u_iq + nodes * nodes
        m = float(np.max(lt))
        tot_ll += math.log(tau) + m + math.log(float(np.sum(np.exp(lt - m))))
    return -tot_ll


def test_re_logit_and_probit_parity_against_scipy_agq_and_lr_test() -> None:
    for fname, is_probit in [("xtlogit_parity_re.bin", False), ("xtlogit_parity_probit.bin", True)]:
        fixture = DATA_DIR / fname
        x, y, offsets, tids, n_quad, _ = read_xtlogt01(fixture)
        n_obs, k_covs = x.shape
        n_panels = len(offsets) - 1
        pids = np.empty(n_obs, dtype=np.int64)
        for g in range(n_panels):
            pids[offsets[g] : offsets[g + 1]] = g

        # Independent Python AGQ log-likelihood evaluator at Rust MLE
        nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
        log_pw = np.log(weights) - 0.5 * math.log(math.pi)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            csv_path = tmp / "re.csv"
            with csv_path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["y", "panel_id", "time_id", *[f"x{j}" for j in range(k_covs)]])
                for i in range(n_obs):
                    w.writerow([int(y[i]), int(pids[i]), int(tids[i]), *[float(x[i, j]) for j in range(k_covs)]])

            link_name = "probit" if is_probit else "logit"
            rs_res = run_rust_csv(
                csv_path, ["--model", "re", "--link", link_name, "--nquad", str(n_quad), "--tol", "1e-10"]
            )

        theta_rs = np.array([*rs_res["beta"], math.log(rs_res["sigma_u"])], dtype=np.float64)
        py_ll_at_rs = -_agq_nll(theta_rs, x, y, offsets, nodes, log_pw, is_probit)
        assert abs(rs_res["log_likelihood"] - py_ll_at_rs) <= 1e-10

        opt = minimize(
            _agq_nll,
            theta_rs,
            args=(x, y, offsets, nodes, log_pw, is_probit),
            method="BFGS",
            options={"gtol": 1e-7},
        )
        assert abs(-opt.fun - rs_res["log_likelihood"]) <= 1e-7
        assert float(np.max(np.abs(opt.x[:k_covs] - np.array(rs_res["beta"])))) <= 1e-4

        # Check rho identity and LR test
        sig_e2 = 1.0 if is_probit else (math.pi**2) / 3.0
        expected_rho = (rs_res["sigma_u"] ** 2) / ((rs_res["sigma_u"] ** 2) + sig_e2)
        assert abs(rs_res["rho"] - expected_rho) <= 1e-12
        assert abs(rs_res["lr_rho_chi2"] - 2.0 * (rs_res["log_likelihood"] - rs_res["log_likelihood_pooled"])) <= 1e-10


def test_gee_parity_against_statsmodels() -> None:
    rng = np.random.default_rng(777)
    n_panels, t_len, k_covs = 120, 6, 3
    n_obs = n_panels * t_len
    pids = np.repeat(np.arange(n_panels), t_len)
    tids = np.tile(np.arange(t_len), n_panels)
    x = np.column_stack([np.ones(n_obs), rng.normal(0.0, 1.0, size=(n_obs, k_covs - 1))])
    u = np.repeat(rng.normal(0.0, 0.8, size=n_panels), t_len)
    eta = -0.2 + 0.9 * x[:, 1] - 0.6 * x[:, 2] + u
    y = (rng.uniform(size=n_obs) < 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = pathlib.Path(tmpdir) / "gee.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["y", "panel_id", "time_id", "const", "x1", "x2"])
            for i in range(n_obs):
                w.writerow([int(y[i]), int(pids[i]), int(tids[i]), float(x[i, 0]), float(x[i, 1]), float(x[i, 2])])

        for corr_cli, sm_cov, beta_tol, se_tol in [
            ("indep", cov_struct.Independence(), 1e-6, 1e-5),
            ("exch", cov_struct.Exchangeable(), 1e-6, 1e-5),
            # statsmodels Autoregressive(grid=False) fits alpha via Brent WLS over all lag pairs,
            # whereas Stata/Liang-Zeger xtgee uses the lag-1 Pearson product moment estimator.
            ("ar1", cov_struct.Autoregressive(grid=False), 1e-3, 1e-3),
        ]:
            rs_res = run_rust_csv(
                csv_path,
                [
                    "--model",
                    "pa",
                    "--link",
                    "logit",
                    "--corr",
                    corr_cli,
                    "--estimate-scale",
                    "true",
                    "--tol",
                    "1e-10",
                ],
            )
            mod = sm.GEE(y, x, groups=pids, time=tids, family=families.Binomial(), cov_struct=sm_cov)
            sm_res = mod.fit(cov_type="robust", maxiter=100, ctol=1e-10, ddof_scale=k_covs)
            max_beta_diff = float(np.max(np.abs(np.array(rs_res["beta"]) - sm_res.params)))
            assert max_beta_diff <= beta_tol, f"corr={corr_cli} beta diff={max_beta_diff}"
            # Verify sandwich VCE diagonal closely matches statsmodels
            rs_se = np.array([row["std_error"] for row in rs_res["params"]])
            max_se_diff = float(np.max(np.abs(rs_se - sm_res.bse)))
            assert max_se_diff <= se_tol, f"corr={corr_cli} se diff={max_se_diff}"

        # Independently verify exact Liang-Zeger score == 0 and sandwich VCE for AR(1) and Unstructured
        for corr_cli in ["ar1", "unstr"]:
            rs_res = run_rust_csv(
                csv_path,
                [
                    "--model",
                    "pa",
                    "--link",
                    "logit",
                    "--corr",
                    corr_cli,
                    "--estimate-scale",
                    "true",
                    "--tol",
                    "1e-10",
                ],
            )
            beta_hat = np.array(rs_res["beta"], dtype=np.float64)
            mu_hat = 1.0 / (1.0 + np.exp(-(x @ beta_hat)))
            v_hat = mu_hat * (1.0 - mu_hat)
            phi_hat = float(rs_res["scale_phi"])

            if corr_cli == "ar1":
                a_hat = float(rs_res["alpha"])
                idx_t = np.arange(t_len)
                r_mat = a_hat ** np.abs(idx_t[:, None] - idx_t[None, :])
            else:
                pr = (y - mu_hat) / np.sqrt(v_hat)
                r_mat = np.eye(t_len)
                for a in range(t_len):
                    for b in range(a + 1, t_len):
                        s_ab = float(np.sum(pr[a::t_len] * pr[b::t_len]))
                        val = float(np.clip(s_ab / (phi_hat * max(n_panels - k_covs, 1)), -0.95, 0.95))
                        r_mat[a, b] = r_mat[b, a] = val
            r_inv = np.linalg.inv(r_mat)

            score = np.zeros(k_covs)
            bread_h = np.zeros((k_covs, k_covs))
            meat = np.zeros((k_covs, k_covs))
            for g in range(n_panels):
                s0, s1 = g * t_len, (g + 1) * t_len
                xg = x[s0:s1]
                wg = np.sqrt(v_hat[s0:s1])
                dg = xg * wg[:, None]  # A_i^{-1/2} D_i
                rg = (y[s0:s1] - mu_hat[s0:s1]) / wg
                ug = dg.T @ (r_inv @ rg)
                score += ug
                bread_h += dg.T @ (r_inv @ dg)
                meat += np.outer(ug, ug)
            assert float(np.max(np.abs(score))) <= 1e-8
            h_inv = np.linalg.inv(bread_h)
            vce_sw = h_inv @ meat @ h_inv
            se_py = np.sqrt(np.diag(vce_sw))
            se_rs = np.array([row["std_error"] for row in rs_res["params"]])
            assert float(np.max(np.abs(se_py - se_rs))) <= 1e-9


def test_hdfe_mle_parity_against_r_fixest_and_fw_bias_reduction() -> None:
    rng = np.random.default_rng(999)
    n_ind, n_time = 60, 14
    n_obs = n_ind * n_time
    id_fe = np.repeat(np.arange(n_ind), n_time)
    t_fe = np.tile(np.arange(n_time), n_ind)
    alpha_i = rng.normal(0.0, 0.7, size=n_ind)
    gamma_t = rng.normal(0.0, 0.4, size=n_time)
    x1 = rng.normal(0.0, 1.0, size=n_obs) + 0.3 * alpha_i[id_fe]
    x2 = rng.normal(0.0, 1.0, size=n_obs) - 0.2 * gamma_t[t_fe]
    true_beta = np.array([1.0, -0.8])
    eta = true_beta[0] * x1 + true_beta[1] * x2 + alpha_i[id_fe] + gamma_t[t_fe]
    y = (rng.uniform(size=n_obs) < 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        csv_path = tmp / "hdfe.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["y", "id_fe", "t_fe", "x1", "x2"])
            for i in range(n_obs):
                w.writerow([int(y[i]), int(id_fe[i]), int(t_fe[i]), float(x1[i]), float(x2[i])])

        rs_res = run_rust_csv(
            csv_path,
            ["--model", "hdfe", "--link", "logit", "--bias", "both", "--fe-cols", "id_fe,t_fe"],
        )

        r_script = tmp / "r_fixest.R"
        r_script.write_text(
            f"""
library(fixest)
df <- read.csv("{csv_path}")
m <- feglm(y ~ x1 + x2 | id_fe + t_fe, data=df, family=binomial("logit"))
cat(sprintf("LL=%.12f\\n", as.numeric(logLik(m))))
cat(sprintf("BETA_0=%.12f\\n", coef(m)[1]))
cat(sprintf("BETA_1=%.12f\\n", coef(m)[2]))
cat(sprintf("N_USED=%d\\n", nobs(m)))
""",
            encoding="utf-8",
        )
        r_kv = parse_kv(subprocess.check_output(["Rscript", str(r_script)], text=True))

        assert rs_res["n_obs_used"] == int(r_kv["N_USED"])
        assert abs(rs_res["log_likelihood"] - r_kv["LL"]) <= 1e-8
        assert abs(rs_res["beta_mle"][0] - r_kv["BETA_0"]) <= 1e-7
        assert abs(rs_res["beta_mle"][1] - r_kv["BETA_1"]) <= 1e-7

        # Fernández-Val & Weidner analytical and jackknife BC must both reduce upward incidental-parameter bias
        b_mle = np.array(rs_res["beta_mle"])
        b_ana = np.array(rs_res["beta_analytical_bc"])
        b_sj = np.array(rs_res["beta_jackknife_bc"])
        assert np.linalg.norm(b_ana - true_beta) < np.linalg.norm(b_mle - true_beta)
        assert np.linalg.norm(b_sj - true_beta) < np.linalg.norm(b_mle - true_beta)


def test_malformed_truncated_singular_and_nan_guards() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # 1. Truncated / bad magic binary guards for Silicon, C, and Rust
        bad_magic = tmp / "bad_magic.bin"
        bad_magic.write_bytes(b"BADMAGIC" + b"\x00" * 100)
        trunc = tmp / "trunc.bin"
        trunc.write_bytes(b"XTLOGT01" + b"\x00" * 16)

        for bad in (bad_magic, trunc):
            for binary, extra in [(SI_BIN, []), (C_BIN, []), (RS_BIN, ["bench-bin"])]:
                proc = subprocess.run([str(binary), *extra, str(bad)], check=False, capture_output=True)
                assert proc.returncode != 0, f"{binary} accepted invalid fixture {bad}"

        # 2. Non-finite X entry (NaN and Inf) in binary fixture
        good = (DATA_DIR / "xtlogit_parity_fe.bin").read_bytes()
        for bad_name, bad_val in [("nan_x.bin", float("nan")), ("inf_x.bin", float("inf"))]:
            bad_x_bin = tmp / bad_name
            arr = bytearray(good)
            arr[64:72] = struct.pack("<d", bad_val)
            bad_x_bin.write_bytes(bytes(arr))
            for binary, extra in [(SI_BIN, []), (C_BIN, []), (RS_BIN, ["bench-bin"])]:
                proc = subprocess.run([str(binary), *extra, str(bad_x_bin)], check=False, capture_output=True, timeout=10)
                assert proc.returncode != 0, f"{binary} accepted {bad_val} in X"

        # 2b. Non-finite or non-positive tol, zero max_iter, and NaN in y across RE & FE fixtures
        for ref_fixture in ("xtlogit_parity_re.bin", "xtlogit_parity_fe.bin"):
            x_r, y_r, off_r, tids_r, nq_r, mode_r = read_xtlogt01(DATA_DIR / ref_fixture)
            for tag, bad_mi, bad_tol in [
                ("nan_tol", 50, float("nan")),
                ("inf_tol", 50, float("inf")),
                ("zero_tol", 50, 0.0),
                ("neg_tol", 50, -1e-6),
                ("zero_iter", 0, 1e-9),
            ]:
                bad_hdr_bin = tmp / f"{ref_fixture}_{tag}.bin"
                hdr = struct.pack(
                    "<8s6Qd",
                    b"XTLOGT01",
                    x_r.shape[0],
                    x_r.shape[1],
                    len(off_r) - 1,
                    nq_r,
                    mode_r,
                    bad_mi,
                    bad_tol,
                )
                bad_hdr_bin.write_bytes(hdr + x_r.tobytes() + y_r.tobytes() + off_r.tobytes() + tids_r.tobytes())
                for binary, extra in [(SI_BIN, []), (C_BIN, []), (RS_BIN, ["bench-bin"])]:
                    proc = subprocess.run(
                        [str(binary), *extra, str(bad_hdr_bin)], check=False, capture_output=True, timeout=10
                    )
                    assert proc.returncode != 0, f"{binary} accepted {tag} on {ref_fixture}"

            nan_y_bin = tmp / f"{ref_fixture}_nan_y.bin"
            y_nan = y_r.copy()
            y_nan[0] = float("nan")
            hdr_ok = struct.pack(
                "<8s6Qd", b"XTLOGT01", x_r.shape[0], x_r.shape[1], len(off_r) - 1, nq_r, mode_r, 50, 1e-9
            )
            nan_y_bin.write_bytes(hdr_ok + x_r.tobytes() + y_nan.tobytes() + off_r.tobytes() + tids_r.tobytes())
            for binary, extra in [(SI_BIN, []), (C_BIN, []), (RS_BIN, ["bench-bin"])]:
                proc = subprocess.run(
                    [str(binary), *extra, str(nan_y_bin)], check=False, capture_output=True, timeout=10
                )
                assert proc.returncode != 0, f"{binary} accepted NaN in y on {ref_fixture}"

        # 3. Non-binary outcome y=2.0
        bad_y_bin = tmp / "bad_y.bin"
        x, y, off, tids, nq, mode = read_xtlogt01(DATA_DIR / "xtlogit_parity_fe.bin")
        y_bad = y.copy()
        y_bad[0] = 2.0
        hdr = struct.pack("<8s6Qd", b"XTLOGT01", x.shape[0], x.shape[1], len(off) - 1, nq, mode, 50, 1e-9)
        bad_y_bin.write_bytes(hdr + x.tobytes() + y_bad.tobytes() + off.tobytes() + tids.tobytes())
        for binary, extra in [(SI_BIN, []), (C_BIN, []), (RS_BIN, ["bench-bin"])]:
            proc = subprocess.run([str(binary), *extra, str(bad_y_bin)], check=False, capture_output=True)
            assert proc.returncode != 0, f"{binary} accepted y=2.0"

        # 4. Rust CLI guards: all-zero outcome panels for FE clogit & singular collinear CSV
        all_zero_csv = tmp / "all_zero.csv"
        all_zero_csv.write_text("y,panel_id,time_id,x0\n0,0,0,1.0\n0,0,1,2.0\n1,1,0,1.0\n1,1,1,2.0\n")
        proc_fe = subprocess.run(
            [str(RS_BIN), "fit", "--input", str(all_zero_csv), "--model", "fe"],
            check=False,
            capture_output=True,
        )
        assert proc_fe.returncode != 0

        collinear_csv = tmp / "collinear.csv"
        collinear_csv.write_text(
            "y,panel_id,time_id,const,x0,x1\n"
            "0,0,0,1,1.0,2.0\n1,0,1,1,2.0,4.0\n"
            "0,1,0,1,-1.0,-2.0\n1,1,1,1,0.5,1.0\n"
        )
        proc_re = subprocess.run(
            [str(RS_BIN), "fit", "--input", str(collinear_csv), "--model", "re"],
            check=False,
            capture_output=True,
        )
        assert proc_re.returncode != 0
