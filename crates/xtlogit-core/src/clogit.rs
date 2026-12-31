//! Chamberlain (1980) Conditional Fixed-Effects Logit (`xtlogit, fe` / `clogit`)
//! via log-space Krailo-Pike / Howard recursive elementary symmetric polynomials.
//!
//! Log-space forward/backward dynamic programming prevents overflow and underflow
//! for arbitrarily large panel lengths `T_i`, while directional tangent differentiation
//! yields exact analytical gradients and observed Hessians in `O(K * T_i * k_i)`.

use crate::error::{Result, XtlogitError};
use crate::linalg::{
    chi2_sf, dot, invert_matrix, log_add_exp, mat_mul, max_abs, sandwich, solve_linear_system,
};
use crate::panel::{summarize_params, wald_zero_test, CoefRow, PanelBinaryData, VceKind};

/// Configuration for Chamberlain conditional fixed-effects logit.
#[derive(Debug, Clone)]
pub struct ClogitConfig {
    /// VCE estimator (`Oim`, `Opg`, `RobustHc1`, or `Cluster`).
    pub vce: VceKind,
    /// Maximum Newton-Raphson iterations.
    pub max_iter: usize,
    /// Convergence tolerance on gradient sup-norm and step norm.
    pub tol: f64,
    /// Automatically drop covariates with zero within-panel variation (Stata behavior).
    pub drop_time_invariant: bool,
}

impl Default for ClogitConfig {
    fn default() -> Self {
        Self {
            vce: VceKind::Oim,
            max_iter: 100,
            tol: 1e-10,
            drop_time_invariant: true,
        }
    }
}

/// Fitted Chamberlain conditional fixed-effects logit model.
#[derive(Debug, Clone)]
pub struct ClogitResult {
    /// Estimated slope coefficients for kept time-varying covariates.
    pub beta: Vec<f64>,
    /// Odds ratios `exp(beta)`.
    pub odds_ratios: Vec<f64>,
    /// Parameter inference summary table.
    pub params: Vec<CoefRow>,
    /// Variance-covariance matrix (`K_kept x K_kept`, row-major).
    pub vce_matrix: Vec<f64>,
    /// Indices of original covariates retained.
    pub kept_col_indices: Vec<usize>,
    /// Indices of time-invariant covariates omitted.
    pub dropped_col_indices: Vec<usize>,
    /// Conditional log-likelihood at the optimum.
    pub log_likelihood: f64,
    /// Conditional log-likelihood at `beta = 0`.
    pub log_likelihood_null: f64,
    /// McFadden pseudo-R^2 (`1 - ll / ll_null`).
    pub pseudo_r2: f64,
    /// Likelihood-ratio chi-squared statistic vs `beta = 0`.
    pub lr_chi2: f64,
    /// Likelihood-ratio p-value.
    pub lr_pvalue: f64,
    /// Joint Wald chi-squared statistic.
    pub wald_chi2: f64,
    /// Joint Wald p-value.
    pub wald_pvalue: f64,
    /// Number of observations used (after dropping all-0/all-1 panels).
    pub n_obs_used: usize,
    /// Number of informative panels used.
    pub n_panels_used: usize,
    /// Number of panels dropped because `sum_t y_it == 0`.
    pub n_panels_dropped_zero: usize,
    /// Number of panels dropped because `sum_t y_it == T_i`.
    pub n_panels_dropped_one: usize,
    /// Number of Newton-Raphson iterations taken.
    pub iterations: usize,
    /// Convergence flag.
    pub converged: bool,
}

/// Log-space Krailo-Pike evaluation for a single panel `i` with `T` rows and `k_sum = sum(y)`.
///
/// Computes `(ll_i, score_i [K], neg_hess_i [K x K])` using exact forward-backward
/// log-space elementary symmetric polynomials and directional tangent differentiation.
pub fn clogit_panel_eval(
    x_panel: &[f64],
    y_panel: &[f64],
    t_len: usize,
    k_covs: usize,
    k_sum: usize,
    beta: &[f64],
    compute_hessian: bool,
) -> (f64, Vec<f64>, Vec<f64>) {
    let mut eta = vec![0.0; t_len];
    for t in 0..t_len {
        eta[t] = dot(&x_panel[t * k_covs..(t + 1) * k_covs], beta);
    }

    // Shift eta by max(eta) for extra numerical calm; shift cancels identically in ll, p, dp.
    let eta_max = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut eta_s = vec![0.0; t_len];
    for t in 0..t_len {
        eta_s[t] = eta[t] - eta_max;
    }

    let stride = k_sum + 1;
    let mut f_dp = vec![f64::NEG_INFINITY; (t_len + 1) * stride];
    f_dp[0] = 0.0;
    for t in 0..t_len {
        f_dp[(t + 1) * stride] = 0.0;
        let max_s = (t + 1).min(k_sum);
        let et = eta_s[t];
        for s in 1..=max_s {
            let a = f_dp[t * stride + s];
            let b = f_dp[t * stride + (s - 1)] + et;
            f_dp[(t + 1) * stride + s] = log_add_exp(a, b);
        }
    }

    let log_r = f_dp[t_len * stride + k_sum];
    let sum_y_eta: f64 = y_panel.iter().zip(eta_s.iter()).map(|(&y, &e)| y * e).sum();
    let ll = sum_y_eta - log_r;

    let mut b_dp = vec![f64::NEG_INFINITY; (t_len + 1) * stride];
    b_dp[t_len * stride] = 0.0;
    for t in (0..t_len).rev() {
        b_dp[t * stride] = 0.0;
        let max_s = (t_len - t).min(k_sum);
        let et = eta_s[t];
        for s in 1..=max_s {
            let a = b_dp[(t + 1) * stride + s];
            let b = b_dp[(t + 1) * stride + (s - 1)] + et;
            b_dp[t * stride + s] = log_add_exp(a, b);
        }
    }

    let mut l_t = vec![f64::NEG_INFINITY; t_len];
    let mut p_t = vec![0.0; t_len];
    for t in 0..t_len {
        let mut lt = f64::NEG_INFINITY;
        for s in 0..k_sum {
            let ft = f_dp[t * stride + s];
            let bt = b_dp[(t + 1) * stride + (k_sum - 1 - s)];
            if ft.is_finite() && bt.is_finite() {
                lt = log_add_exp(lt, ft + bt);
            }
        }
        l_t[t] = lt;
        if lt.is_finite() {
            p_t[t] = (eta_s[t] + lt - log_r).exp();
        }
    }

    let mut score = vec![0.0; k_covs];
    for t in 0..t_len {
        let diff = y_panel[t] - p_t[t];
        let row = &x_panel[t * k_covs..(t + 1) * k_covs];
        for j in 0..k_covs {
            score[j] += diff * row[j];
        }
    }

    if !compute_hessian {
        return (ll, score, Vec::new());
    }

    let mut hess = vec![0.0; k_covs * k_covs];
    let mut df = vec![0.0; (t_len + 1) * stride];
    let mut db = vec![0.0; (t_len + 1) * stride];

    for col in 0..k_covs {
        df.fill(0.0);
        for t in 0..t_len {
            let max_s = (t + 1).min(k_sum);
            let et = eta_s[t];
            let vt = x_panel[t * k_covs + col];
            for s in 1..=max_s {
                let m = f_dp[(t + 1) * stride + s];
                if !m.is_finite() {
                    continue;
                }
                let a = f_dp[t * stride + s];
                let b = f_dp[t * stride + (s - 1)] + et;
                let wa = if a.is_finite() { (a - m).exp() } else { 0.0 };
                let wb = if b.is_finite() { (b - m).exp() } else { 0.0 };
                df[(t + 1) * stride + s] =
                    wa * df[t * stride + s] + wb * (df[t * stride + (s - 1)] + vt);
            }
        }

        db.fill(0.0);
        for t in (0..t_len).rev() {
            let max_s = (t_len - t).min(k_sum);
            let et = eta_s[t];
            let vt = x_panel[t * k_covs + col];
            for s in 1..=max_s {
                let m = b_dp[t * stride + s];
                if !m.is_finite() {
                    continue;
                }
                let a = b_dp[(t + 1) * stride + s];
                let b = b_dp[(t + 1) * stride + (s - 1)] + et;
                let wa = if a.is_finite() { (a - m).exp() } else { 0.0 };
                let wb = if b.is_finite() { (b - m).exp() } else { 0.0 };
                db[t * stride + s] =
                    wa * db[(t + 1) * stride + s] + wb * (db[(t + 1) * stride + (s - 1)] + vt);
            }
        }

        let d_log_r = df[t_len * stride + k_sum];
        for t in 0..t_len {
            let lt = l_t[t];
            if !lt.is_finite() {
                continue;
            }
            let mut dlt = 0.0;
            for s in 0..k_sum {
                let ft = f_dp[t * stride + s];
                let bt = b_dp[(t + 1) * stride + (k_sum - 1 - s)];
                if ft.is_finite() && bt.is_finite() {
                    let w = ((ft + bt) - lt).exp();
                    dlt += w * (df[t * stride + s] + db[(t + 1) * stride + (k_sum - 1 - s)]);
                }
            }
            let vt = x_panel[t * k_covs + col];
            let dp_t = p_t[t] * (vt + dlt - d_log_r);
            let row = &x_panel[t * k_covs..(t + 1) * k_covs];
            for r in 0..k_covs {
                hess[r * k_covs + col] += row[r] * dp_t;
            }
        }
    }

    // Symmetrize negative Hessian for floating-point cleanliness
    for r in 0..k_covs {
        for c in (r + 1)..k_covs {
            let avg = 0.5 * (hess[r * k_covs + c] + hess[c * k_covs + r]);
            hess[r * k_covs + c] = avg;
            hess[c * k_covs + r] = avg;
        }
    }

    (ll, score, hess)
}

/// Fit Chamberlain (1980) conditional fixed-effects logit on `data`.
pub fn fit_clogit(data: &PanelBinaryData, cfg: &ClogitConfig) -> Result<ClogitResult> {
    if cfg.max_iter == 0 || !cfg.tol.is_finite() || cfg.tol <= 0.0 {
        return Err(XtlogitError::InvalidInput(
            "max_iter must be >= 1 and tol > 0".to_string(),
        ));
    }

    // Identify informative panels (1 <= sum_t y_it <= T_i - 1)
    let mut active_panels = Vec::new();
    let mut dropped_zero = 0_usize;
    let mut dropped_one = 0_usize;
    let mut n_obs_used = 0_usize;
    for g in 0..data.n_panels {
        let range = data.panel_range(g);
        let t_len = range.len();
        let k_sum = data.y[range.clone()].iter().filter(|&&v| v > 0.5).count();
        if k_sum == 0 {
            dropped_zero += 1;
        } else if k_sum == t_len {
            dropped_one += 1;
        } else {
            n_obs_used += t_len;
            active_panels.push((g, range, k_sum));
        }
    }

    if active_panels.is_empty() {
        return Err(XtlogitError::EmptyEffectiveSample(
            "no informative panels remain (all panels are all-zero or all-one)".to_string(),
        ));
    }

    // Check within-panel variation for each covariate across active panels
    let mut kept_cols = Vec::new();
    let mut dropped_cols = Vec::new();
    for j in 0..data.k_covs {
        let mut max_within_dev = 0.0_f64;
        for (_, range, _) in &active_panels {
            let t_len = range.len() as f64;
            let mean: f64 = range
                .clone()
                .map(|r| data.x[r * data.k_covs + j])
                .sum::<f64>()
                / t_len;
            for r in range.clone() {
                max_within_dev = max_within_dev.max((data.x[r * data.k_covs + j] - mean).abs());
            }
        }
        if max_within_dev > 1e-12 {
            kept_cols.push(j);
        } else if cfg.drop_time_invariant {
            dropped_cols.push(j);
        } else {
            return Err(XtlogitError::SingularMatrix(format!(
                "covariate '{}' (col {j}) has zero within-panel variation",
                data.col_names[j]
            )));
        }
    }

    if kept_cols.is_empty() {
        return Err(XtlogitError::EmptyEffectiveSample(
            "all covariates are time-invariant within informative panels".to_string(),
        ));
    }

    let k_kept = kept_cols.len();
    let mut kept_names = Vec::with_capacity(k_kept);
    for &j in &kept_cols {
        kept_names.push(data.col_names[j].clone());
    }

    // Compact packed design slices for active panels
    let mut packed_x = Vec::with_capacity(n_obs_used * k_kept);
    let mut packed_y = Vec::with_capacity(n_obs_used);
    let mut packed_ranges = Vec::with_capacity(active_panels.len());
    let mut packed_clusters = Vec::with_capacity(active_panels.len());
    let mut off = 0_usize;
    for &(g, ref range, k_sum) in &active_panels {
        let t_len = range.len();
        for r in range.clone() {
            for &j in &kept_cols {
                packed_x.push(data.x[r * data.k_covs + j]);
            }
            packed_y.push(data.y[r]);
        }
        packed_ranges.push((off, t_len, k_sum));
        packed_clusters.push(data.cluster_ids[range.start]);
        let _ = g;
        off += t_len;
    }

    // Helper evaluating (ll, grad, neg_hess, panel_scores)
    let eval_all = |beta: &[f64], need_hess: bool, need_scores: bool| {
        let mut total_ll = 0.0;
        let mut total_grad = vec![0.0; k_kept];
        let mut total_hess = if need_hess {
            vec![0.0; k_kept * k_kept]
        } else {
            Vec::new()
        };
        let mut panel_scores = if need_scores {
            Vec::with_capacity(packed_ranges.len())
        } else {
            Vec::new()
        };

        for &(p_off, t_len, k_sum) in &packed_ranges {
            let xp = &packed_x[p_off * k_kept..(p_off + t_len) * k_kept];
            let yp = &packed_y[p_off..p_off + t_len];
            let (ll_i, g_i, h_i) = clogit_panel_eval(xp, yp, t_len, k_kept, k_sum, beta, need_hess);
            total_ll += ll_i;
            for j in 0..k_kept {
                total_grad[j] += g_i[j];
            }
            if need_hess {
                for idx in 0..(k_kept * k_kept) {
                    total_hess[idx] += h_i[idx];
                }
            }
            if need_scores {
                panel_scores.push(g_i);
            }
        }
        (total_ll, total_grad, total_hess, panel_scores)
    };

    let mut beta = vec![0.0; k_kept];
    let (ll_null, mut grad, mut neg_hess, _) = eval_all(&beta, true, false);
    let mut ll = ll_null;
    let mut converged = max_abs(&grad) <= cfg.tol;
    let mut iters = 0_usize;

    while !converged && iters < cfg.max_iter {
        iters += 1;
        // Solve (-H) * step = grad; add tiny ridge only if numerically needed
        let step = match solve_linear_system(&neg_hess, &grad, k_kept) {
            Ok(s) => s,
            Err(_) => {
                let mut reg = neg_hess.clone();
                let diag_scale = (0..k_kept)
                    .map(|j| reg[j * k_kept + j].abs())
                    .fold(1.0_f64, f64::max);
                let ridge = 1e-8 * diag_scale;
                for j in 0..k_kept {
                    reg[j * k_kept + j] += ridge;
                }
                solve_linear_system(&reg, &grad, k_kept)?
            }
        };

        let slope: f64 = dot(&grad, &step);
        if !slope.is_finite() || slope < 0.0 {
            return Err(XtlogitError::SingularMatrix(
                "clogit Newton direction is not an ascent direction".to_string(),
            ));
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut next_beta = beta.clone();
        while alpha >= 1e-12 {
            for j in 0..k_kept {
                next_beta[j] = beta[j] + alpha * step[j];
            }
            let (cand_ll, _, _, _) = eval_all(&next_beta, false, false);
            if cand_ll.is_finite() && cand_ll >= ll + 1e-4 * alpha * slope - 1e-12 {
                ll = cand_ll;
                beta = next_beta;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Err(XtlogitError::ConvergenceFailed {
                iterations: iters,
                metric: max_abs(&grad),
                context: "clogit Armijo line search failed".to_string(),
            });
        }

        let (_, g_new, h_new, _) = eval_all(&beta, true, false);
        grad = g_new;
        neg_hess = h_new;
        let step_norm = alpha * max_abs(&step);
        if max_abs(&grad) <= cfg.tol || step_norm <= cfg.tol * 1e-2 {
            converged = true;
        }
    }

    if !converged {
        return Err(XtlogitError::ConvergenceFailed {
            iterations: iters,
            metric: max_abs(&grad),
            context: "clogit did not converge within max_iter".to_string(),
        });
    }

    // Final evaluation with panel scores for VCE computation
    let (_, _, neg_hess, panel_scores) = eval_all(&beta, true, cfg.vce != VceKind::Oim);
    let bread = invert_matrix(&neg_hess, k_kept)?;

    let vce_matrix = match cfg.vce {
        VceKind::Oim => bread,
        VceKind::Opg => {
            let mut opg = vec![0.0; k_kept * k_kept];
            for s in &panel_scores {
                for r in 0..k_kept {
                    for c in 0..k_kept {
                        opg[r * k_kept + c] += s[r] * s[c];
                    }
                }
            }
            invert_matrix(&opg, k_kept)?
        }
        VceKind::RobustHc1 => {
            let n_p = panel_scores.len();
            let scale = if n_p > 1 {
                (n_p as f64) / ((n_p - 1) as f64)
            } else {
                1.0
            };
            let mut meat = vec![0.0; k_kept * k_kept];
            for s in &panel_scores {
                for r in 0..k_kept {
                    for c in 0..k_kept {
                        meat[r * k_kept + c] += scale * s[r] * s[c];
                    }
                }
            }
            sandwich(&bread, &meat, k_kept)
        }
        VceKind::Cluster => {
            let mut cluster_sums: std::collections::BTreeMap<usize, Vec<f64>> =
                std::collections::BTreeMap::new();
            for (idx, s) in panel_scores.iter().enumerate() {
                let cid = packed_clusters[idx];
                let entry = cluster_sums.entry(cid).or_insert_with(|| vec![0.0; k_kept]);
                for j in 0..k_kept {
                    entry[j] += s[j];
                }
            }
            let m_c = cluster_sums.len();
            let scale = if m_c > 1 {
                (m_c as f64) / ((m_c - 1) as f64)
            } else {
                1.0
            };
            let mut meat = vec![0.0; k_kept * k_kept];
            for s in cluster_sums.values() {
                for r in 0..k_kept {
                    for c in 0..k_kept {
                        meat[r * k_kept + c] += scale * s[r] * s[c];
                    }
                }
            }
            let _ = mat_mul;
            sandwich(&bread, &meat, k_kept)
        }
    };

    let odds_ratios: Vec<f64> = beta.iter().map(|&b| b.exp()).collect();
    let params = summarize_params(&beta, &vce_matrix, Some(&kept_names));
    let lr_chi2 = (2.0 * (ll - ll_null)).max(0.0);
    let lr_pvalue = chi2_sf(lr_chi2, k_kept);
    let indices: Vec<usize> = (0..k_kept).collect();
    let (wald_chi2, _, wald_pvalue) = wald_zero_test(&beta, &vce_matrix, &indices)?;
    let pseudo_r2 = if ll_null < 0.0 {
        1.0 - ll / ll_null
    } else {
        0.0
    };

    Ok(ClogitResult {
        beta,
        odds_ratios,
        params,
        vce_matrix,
        kept_col_indices: kept_cols,
        dropped_col_indices: dropped_cols,
        log_likelihood: ll,
        log_likelihood_null: ll_null,
        pseudo_r2,
        lr_chi2,
        lr_pvalue,
        wald_chi2,
        wald_pvalue,
        n_obs_used,
        n_panels_used: active_panels.len(),
        n_panels_dropped_zero: dropped_zero,
        n_panels_dropped_one: dropped_one,
        iterations: iters,
        converged,
    })
}
