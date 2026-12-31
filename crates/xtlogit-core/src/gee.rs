//! Liang & Zeger (1986) Population-Averaged Generalized Estimating Equations (GEE)
//! for binary panel data: `xtlogit, pa`, `xtprobit, pa`, and `xtcloglog, pa`.
//!
//! Supports `Independent`, `Exchangeable`, `Ar1`, and `Unstructured` working
//! correlation structures, moment-based correlation updates, model-based &
//! Liang-Zeger sandwich VCEs, and Pan (2001) QIC/QICu criteria.

use std::collections::BTreeMap;

use crate::error::{Result, XtlogitError};
use crate::linalg::{
    dot, invert_matrix, link_mu_dmu, max_abs, sandwich, solve_linear_system, LinkFamily,
};
use crate::panel::{summarize_params, wald_zero_test, CoefRow, PanelBinaryData};
use crate::re_quad::fit_pooled_glm;

/// Working correlation structure for GEE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkingCorrelation {
    /// Independence: `R = I`.
    Independent,
    /// Exchangeable (equicorrelated): `R_{ts} = alpha` for `t != s`.
    Exchangeable,
    /// First-order autoregressive: `R_{ts} = alpha^{|time_t - time_s|}`.
    Ar1,
    /// Unstructured correlation matrix across observed panel time slots.
    Unstructured,
}

/// Configuration for Liang-Zeger GEE estimation.
#[derive(Debug, Clone)]
pub struct GeeConfig {
    /// Binary response link function (`Logit`, `Probit`, or `CLogLog`).
    pub link: LinkFamily,
    /// Working correlation structure.
    pub corr: WorkingCorrelation,
    /// Whether to use the Liang-Zeger robust sandwich VCE (`true`, Stata `vce(robust)`)
    /// or the model-based VCE (`false`).
    pub robust_vce: bool,
    /// Whether to estimate dispersion `phi` via Pearson chi2 / `(N - K)` (`true`, `statsmodels` default)
    /// or fix `phi = 1.0` (`false`, Stata `scale(1)` default for binary GEE).
    pub estimate_scale: bool,
    /// Maximum IRLS/Fisher-scoring iterations.
    pub max_iter: usize,
    /// Parameter convergence tolerance.
    pub tol: f64,
}

impl Default for GeeConfig {
    fn default() -> Self {
        Self {
            link: LinkFamily::Logit,
            corr: WorkingCorrelation::Exchangeable,
            robust_vce: true,
            estimate_scale: false,
            max_iter: 100,
            tol: 1e-9,
        }
    }
}

/// Fitted Liang-Zeger GEE population-averaged model.
#[derive(Debug, Clone)]
pub struct GeeResult {
    /// Link function used.
    pub link: LinkFamily,
    /// Working correlation structure used.
    pub corr: WorkingCorrelation,
    /// Estimated population-averaged coefficients `beta`.
    pub beta: Vec<f64>,
    /// Parameter summary table.
    pub params: Vec<CoefRow>,
    /// Selected VCE matrix (`K x K`, sandwich if `robust_vce`, else model-based).
    pub vce_matrix: Vec<f64>,
    /// Model-based (naive) covariance matrix (`K x K`).
    pub vce_model_based: Vec<f64>,
    /// Liang-Zeger sandwich covariance matrix (`K x K`).
    pub vce_robust: Vec<f64>,
    /// Estimated working correlation parameter `alpha` (for `Exchangeable` / `Ar1`; `0.0` for `Independent`).
    pub alpha: f64,
    /// Correlation on the longest panel, all slots for unstructured, empty for independence.
    pub working_corr_matrix: Vec<f64>,
    /// Estimated scale/dispersion parameter `phi`.
    pub scale_phi: f64,
    /// Independence quasi-likelihood `Q(beta)`.
    pub quasi_likelihood: f64,
    /// Pan (2001) QIC criterion.
    pub qic: f64,
    /// Pan (2001) QICu criterion.
    pub qic_u: f64,
    /// Joint Wald chi-squared statistic on slopes.
    pub wald_chi2: f64,
    /// Degrees of freedom for joint Wald test.
    pub wald_df: usize,
    /// Joint Wald p-value.
    pub wald_pvalue: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of panels.
    pub n_panels: usize,
    /// Iterations taken.
    pub iterations: usize,
    /// Convergence flag.
    pub converged: bool,
}

/// Invert a `t x t` correlation matrix with light diagonal stabilization if needed.
fn invert_corr_safe(r_mat: &[f64], t: usize) -> Result<Vec<f64>> {
    match invert_matrix(r_mat, t) {
        Ok(inv) => Ok(inv),
        Err(_) => {
            let mut reg = r_mat.to_vec();
            for j in 0..t {
                reg[j * t + j] += 1e-4;
            }
            invert_matrix(&reg, t)
        }
    }
}

/// Build `R_i^{-1}` for panel `i` with `time_ids[range]`.
fn panel_corr_inv(
    corr: WorkingCorrelation,
    alpha: f64,
    unstr_corr: &[f64],
    unstr_dim: usize,
    panel_time_slots: &[usize],
    panel_times: &[u64],
) -> Result<Vec<f64>> {
    let t = panel_times.len();
    match corr {
        WorkingCorrelation::Independent => {
            let mut id = vec![0.0; t * t];
            for i in 0..t {
                id[i * t + i] = 1.0;
            }
            Ok(id)
        }
        WorkingCorrelation::Exchangeable => {
            // Exact Sherman-Morrison inverse of (1 - alpha) * I + alpha * 1 1'
            let a = alpha.clamp(-1.0 / ((t as f64).max(2.0)) + 1e-4, 0.9999);
            let denom = (1.0 - a) * (1.0 + ((t as f64) - 1.0) * a);
            let diag = (1.0 + ((t as f64) - 2.0) * a) / denom;
            let off = -a / denom;
            let mut inv = vec![off; t * t];
            for i in 0..t {
                inv[i * t + i] = diag;
            }
            Ok(inv)
        }
        WorkingCorrelation::Ar1 => {
            let a = alpha.clamp(-0.995, 0.995);
            let mut r_mat = vec![0.0; t * t];
            for r in 0..t {
                r_mat[r * t + r] = 1.0;
                for c in (r + 1)..t {
                    let gap = panel_times[c].abs_diff(panel_times[r]).min(i32::MAX as u64) as i32;
                    let v = a.powi(gap);
                    r_mat[r * t + c] = v;
                    r_mat[c * t + r] = v;
                }
            }
            invert_corr_safe(&r_mat, t)
        }
        WorkingCorrelation::Unstructured => {
            let mut r_mat = vec![0.0; t * t];
            for r in 0..t {
                let sr = panel_time_slots[r];
                r_mat[r * t + r] = 1.0;
                for c in (r + 1)..t {
                    let sc = panel_time_slots[c];
                    let v = unstr_corr[sr * unstr_dim + sc];
                    r_mat[r * t + c] = v;
                    r_mat[c * t + r] = v;
                }
            }
            invert_corr_safe(&r_mat, t)
        }
    }
}

/// Fit Liang-Zeger (1986) population-averaged GEE binary panel model.
pub fn fit_gee_panel(data: &PanelBinaryData, cfg: &GeeConfig) -> Result<GeeResult> {
    if cfg.max_iter == 0 || !cfg.tol.is_finite() || cfg.tol <= 0.0 {
        return Err(XtlogitError::InvalidInput(
            "max_iter >= 1 and tol > 0 required".to_string(),
        ));
    }

    let k = data.k_covs;
    let pooled = fit_pooled_glm(&data.x, &data.y, data.n_obs, k, cfg.link, 100, 1e-10)?;
    let mut beta = pooled.beta.clone();

    // Map unique sorted time_ids to 0..T_max for Unstructured correlation
    let mut time_slot_map = BTreeMap::new();
    let mut obs_time_slots = vec![0; data.n_obs];
    if matches!(
        cfg.corr,
        WorkingCorrelation::Unstructured | WorkingCorrelation::Ar1
    ) {
        for g in 0..data.n_panels {
            if data.time_ids[data.panel_range(g)]
                .windows(2)
                .any(|w| w[0] >= w[1])
            {
                return Err(XtlogitError::InvalidInput(
                    "time-dependent GEE needs unique ordered times".into(),
                ));
            }
        }
    }
    if cfg.corr == WorkingCorrelation::Unstructured {
        for (slot, &t) in obs_time_slots.iter_mut().zip(&data.time_ids) {
            let next = time_slot_map.len();
            *slot = *time_slot_map.entry(t).or_insert(next);
        }
    }
    let t_max = time_slot_map.len();
    if cfg.corr == WorkingCorrelation::Unstructured && t_max > 64 {
        return Err(XtlogitError::InvalidInput(format!(
            "Unstructured GEE correlation supports <= 64 distinct time periods (found {t_max})"
        )));
    }

    let mut alpha = 0.0_f64;
    let mut unstr_corr = vec![0.0; t_max * t_max];
    for i in 0..t_max {
        unstr_corr[i * t_max + i] = 1.0;
    }
    let mut scale_phi = 1.0_f64;

    let mut converged = false;
    let mut iters = 0_usize;

    let mut cluster_scores = vec![vec![0.; k]; data.n_clusters()];

    for iter in 0..cfg.max_iter {
        iters = iter + 1;

        // Compute mu, dmu, and Pearson residuals r_i = (y_i - mu_i) / sqrt(mu_i * (1 - mu_i))
        let mut mu_all = vec![0.0; data.n_obs];
        let mut dmu_all = vec![0.0; data.n_obs];
        let mut inv_sqrt_v = vec![0.0; data.n_obs];
        let mut pearson_r = vec![0.0; data.n_obs];
        let mut pearson_ss = 0.0_f64;

        for i in 0..data.n_obs {
            let eta = dot(&data.x[i * k..(i + 1) * k], &beta);
            let (mu, dmu) = link_mu_dmu(eta, cfg.link);
            let var = (mu * (1.0 - mu)).max(1e-12);
            let isv = 1.0 / var.sqrt();
            let pr = (data.y[i] - mu) * isv;
            mu_all[i] = mu;
            dmu_all[i] = dmu;
            inv_sqrt_v[i] = isv;
            pearson_r[i] = pr;
            pearson_ss += pr * pr;
        }

        let denom_n = ((data.n_obs as isize) - (k as isize)).max(1) as f64;
        let phi_est = (pearson_ss / denom_n).max(1e-8);
        scale_phi = if cfg.estimate_scale { phi_est } else { 1.0 };

        // Update working correlation parameters from Pearson residuals
        match cfg.corr {
            WorkingCorrelation::Independent => {
                alpha = 0.0;
            }
            WorkingCorrelation::Exchangeable => {
                let mut sum_prod = 0.0;
                let mut n_pairs = 0_usize;
                for g in 0..data.n_panels {
                    let range = data.panel_range(g);
                    let t_len = range.len();
                    if t_len < 2 {
                        continue;
                    }
                    n_pairs += t_len * (t_len - 1) / 2;
                    for a in range.start..range.end {
                        for b in (a + 1)..range.end {
                            sum_prod += pearson_r[a] * pearson_r[b];
                        }
                    }
                }
                if n_pairs > 0 {
                    let eff = ((n_pairs as f64) - (k as f64)).max(1.0);
                    alpha = (sum_prod / (phi_est * eff)).clamp(-0.95, 0.99);
                }
            }
            WorkingCorrelation::Ar1 => {
                let mut sum_prod = 0.0;
                let mut n_lag1 = 0_usize;
                for g in 0..data.n_panels {
                    let range = data.panel_range(g);
                    if range.len() < 2 {
                        continue;
                    }
                    for r in range.start..(range.end - 1) {
                        if data.time_ids[r + 1].abs_diff(data.time_ids[r]) == 1 {
                            sum_prod += pearson_r[r] * pearson_r[r + 1];
                            n_lag1 += 1;
                        }
                    }
                }
                if n_lag1 > 0 {
                    let eff = ((n_lag1 as f64) - (k as f64)).max(1.0);
                    alpha = (sum_prod / (phi_est * eff)).clamp(-0.95, 0.95);
                }
            }
            WorkingCorrelation::Unstructured => {
                let mut sum_mat = vec![0.0; t_max * t_max];
                let mut cnt_mat = vec![0_usize; t_max * t_max];
                for g in 0..data.n_panels {
                    let range = data.panel_range(g);
                    for a in range.clone() {
                        let sa = obs_time_slots[a];
                        for b in (a + 1)..range.end {
                            let sb = obs_time_slots[b];
                            let prod = pearson_r[a] * pearson_r[b];
                            sum_mat[sa * t_max + sb] += prod;
                            sum_mat[sb * t_max + sa] += prod;
                            cnt_mat[sa * t_max + sb] += 1;
                            cnt_mat[sb * t_max + sa] += 1;
                        }
                    }
                }
                unstr_corr.fill(0.0);
                for r in 0..t_max {
                    unstr_corr[r * t_max + r] = 1.0;
                    for c in (r + 1)..t_max {
                        let cnt = cnt_mat[r * t_max + c];
                        let val = if cnt > 0 {
                            let eff = ((cnt as f64) - (k as f64).min(cnt as f64 - 1.0)).max(1.0);
                            (sum_mat[r * t_max + c] / (phi_est * eff)).clamp(-0.95, 0.95)
                        } else {
                            0.0
                        };
                        unstr_corr[r * t_max + c] = val;
                        unstr_corr[c * t_max + r] = val;
                    }
                }
            }
        }

        // Accumulate GEE Fisher matrix H = sum_i D_i' V_i^{-1} D_i and score U = sum_i D_i' V_i^{-1} (y_i - mu_i)
        let mut h_mat = vec![0.0; k * k];
        let mut u_vec = vec![0.0; k];

        for g in 0..data.n_panels {
            let range = data.panel_range(g);
            let t_len = range.len();
            let r_inv = panel_corr_inv(
                cfg.corr,
                alpha,
                &unstr_corr,
                t_max,
                &obs_time_slots[range.clone()],
                &data.time_ids[range.clone()],
            )?;

            // Let S_i[t, j] = (dmu_t / sqrt(var_t)) * X[t, j], e_i[t] = (y_t - mu_t) / sqrt(var_t)
            let mut s_mat = vec![0.0; t_len * k];
            let mut e_vec = vec![0.0; t_len];
            for (loc, r) in range.clone().enumerate() {
                let scale_d = dmu_all[r] * inv_sqrt_v[r];
                let row = &data.x[r * k..(r + 1) * k];
                for j in 0..k {
                    s_mat[loc * k + j] = scale_d * row[j];
                }
                e_vec[loc] = pearson_r[r];
            }

            // r_inv * s_mat (t_len x k) and r_inv * e_vec (t_len)
            let mut rs = vec![0.0; t_len * k];
            let mut re = vec![0.0; t_len];
            let inv_phi = 1.0 / scale_phi;
            for a in 0..t_len {
                let mut sum_e = 0.0;
                for b in 0..t_len {
                    let w = r_inv[a * t_len + b] * inv_phi;
                    sum_e += w * e_vec[b];
                    for j in 0..k {
                        rs[a * k + j] += w * s_mat[b * k + j];
                    }
                }
                re[a] = sum_e;
            }

            let mut u_i = vec![0.0; k];
            for a in 0..t_len {
                for j in 0..k {
                    u_i[j] += s_mat[a * k + j] * re[a];
                }
            }
            for j in 0..k {
                u_vec[j] += u_i[j];
            }
            for r in 0..k {
                for c in 0..k {
                    let mut h_rc = 0.0;
                    for a in 0..t_len {
                        h_rc += s_mat[a * k + r] * rs[a * k + c];
                    }
                    h_mat[r * k + c] += h_rc;
                }
            }
        }

        let step = solve_linear_system(&h_mat, &u_vec, k)?;
        let step_norm = max_abs(&step);
        for j in 0..k {
            beta[j] += step[j];
        }

        if step_norm <= cfg.tol || max_abs(&u_vec) <= cfg.tol * 1e-2 {
            converged = true;
            break;
        }
    }

    // Recompute final bread/meat at converged beta so VCE matches final point estimate
    let mut h_final = vec![0.0; k * k];
    let mut meat = vec![0.0; k * k];
    let mut quasi_ll = 0.0_f64;

    for g in 0..data.n_panels {
        let range = data.panel_range(g);
        let t_len = range.len();
        let r_inv = panel_corr_inv(
            cfg.corr,
            alpha,
            &unstr_corr,
            t_max,
            &obs_time_slots[range.clone()],
            &data.time_ids[range.clone()],
        )?;
        let mut s_mat = vec![0.0; t_len * k];
        let mut e_vec = vec![0.0; t_len];
        for (loc, r) in range.clone().enumerate() {
            let eta = dot(&data.x[r * k..(r + 1) * k], &beta);
            let (mu, dmu) = link_mu_dmu(eta, cfg.link);
            quasi_ll += data.y[r] * mu.ln() + (1.0 - data.y[r]) * (1.0 - mu).ln();
            let var = (mu * (1.0 - mu)).max(1e-12);
            let isv = 1.0 / var.sqrt();
            let scale_d = dmu * isv;
            let row = &data.x[r * k..(r + 1) * k];
            for j in 0..k {
                s_mat[loc * k + j] = scale_d * row[j];
            }
            e_vec[loc] = (data.y[r] - mu) * isv;
        }

        let inv_phi = 1.0 / scale_phi;
        let mut re = vec![0.0; t_len];
        let mut rs = vec![0.0; t_len * k];
        for a in 0..t_len {
            let mut sum_e = 0.0;
            for b in 0..t_len {
                let w = r_inv[a * t_len + b] * inv_phi;
                sum_e += w * e_vec[b];
                for j in 0..k {
                    rs[a * k + j] += w * s_mat[b * k + j];
                }
            }
            re[a] = sum_e;
        }
        let mut u_i = vec![0.0; k];
        for a in 0..t_len {
            for j in 0..k {
                u_i[j] += s_mat[a * k + j] * re[a];
            }
        }
        for (v, u) in cluster_scores[data.cluster_ids[range.start]]
            .iter_mut()
            .zip(u_i)
        {
            *v += u
        }
        for r in 0..k {
            for c in 0..k {
                let mut h_rc = 0.0;
                for a in 0..t_len {
                    h_rc += s_mat[a * k + r] * rs[a * k + c];
                }
                h_final[r * k + c] += h_rc;
            }
        }
    }

    for s in cluster_scores {
        for r in 0..k {
            for c in 0..k {
                meat[r * k + c] += s[r] * s[c]
            }
        }
    }
    let vce_model_based = invert_matrix(&h_final, k)?;
    let vce_robust = sandwich(&vce_model_based, &meat, k);
    let vce_matrix = if cfg.robust_vce {
        vce_robust.clone()
    } else {
        vce_model_based.clone()
    };

    // Pan (2001) QIC = -2 Q + 2 trace(Omega_I * V_R), QICu = -2 Q + 2 K
    // where Omega_I is negative Hessian of independence quasi-likelihood
    let mut omega_indep = vec![0.0; k * k];
    for i in 0..data.n_obs {
        let row = &data.x[i * k..(i + 1) * k];
        let eta = dot(row, &beta);
        let (mu, dmu) = link_mu_dmu(eta, cfg.link);
        let var = (mu * (1.0 - mu)).max(1e-12);
        let w = (dmu * dmu) / var;
        for r in 0..k {
            for c in 0..k {
                omega_indep[r * k + c] += w * row[r] * row[c];
            }
        }
    }
    let mut trace_ov = 0.0;
    for r in 0..k {
        for c in 0..k {
            trace_ov += omega_indep[r * k + c] * vce_robust[c * k + r];
        }
    }
    let qic = -2.0 * quasi_ll + 2.0 * trace_ov;
    let qic_u = -2.0 * quasi_ll + 2.0 * (k as f64);

    // Report the fitted structure on the longest observed panel.
    let longest = (0..data.n_panels)
        .map(|g| data.panel_range(g))
        .max_by_key(|r| r.len())
        .unwrap_or_default();
    let times = &data.time_ids[longest];
    let t_max = times.len();
    let working_corr_matrix = match cfg.corr {
        WorkingCorrelation::Independent => Vec::new(),
        WorkingCorrelation::Exchangeable => {
            let mut m = vec![alpha; t_max * t_max];
            for i in 0..t_max {
                m[i * t_max + i] = 1.0;
            }
            m
        }
        WorkingCorrelation::Ar1 => {
            let mut m = vec![0.0; t_max * t_max];
            for i in 0..t_max {
                m[i * t_max + i] = 1.0;
                for j in (i + 1)..t_max {
                    let v = alpha.powi(times[j].abs_diff(times[i]).min(i32::MAX as u64) as i32);
                    m[i * t_max + j] = v;
                    m[j * t_max + i] = v;
                }
            }
            m
        }
        WorkingCorrelation::Unstructured => unstr_corr,
    };

    let params = summarize_params(&beta, &vce_matrix, Some(&data.col_names));
    let has_const_col0 = data.x.iter().step_by(k).all(|&v| (v - 1.0).abs() <= 1e-12);
    let wald_indices: Vec<usize> = if has_const_col0 && k > 1 {
        (1..k).collect()
    } else {
        (0..k).collect()
    };
    let (wald_chi2, wald_df, wald_pvalue) = wald_zero_test(&beta, &vce_matrix, &wald_indices)?;

    Ok(GeeResult {
        link: cfg.link,
        corr: cfg.corr,
        beta,
        params,
        vce_matrix,
        vce_model_based,
        vce_robust,
        alpha,
        working_corr_matrix,
        scale_phi,
        quasi_likelihood: quasi_ll,
        qic,
        qic_u,
        wald_chi2,
        wald_df,
        wald_pvalue,
        n_obs: data.n_obs,
        n_panels: data.n_panels,
        iterations: iters,
        converged,
    })
}
