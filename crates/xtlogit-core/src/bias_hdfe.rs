//! Fernández-Val & Weidner (2016) analytical & split-panel jackknife bias-corrected
//! multi-way high-dimensional fixed-effects (HDFE) binary choice (`2-way` and `M-way` FE)
//! for `Logit`, `Probit`, and `CLogLog` links.

use std::collections::BTreeMap;

use crate::error::{Result, XtlogitError};
use crate::linalg::{
    dot, invert_matrix, link_eval, max_abs, norm_pdf, sigmoid, solve_linear_system, LinkFamily,
};
use crate::panel::{summarize_params, CoefRow};

/// Bias correction method for multi-way HDFE binary panel estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiasCorrectionKind {
    /// Uncorrected HDFE maximum likelihood (no bias correction).
    None,
    /// Fernández-Val & Weidner (2016) analytical bias correction.
    Analytical,
    /// Cross-over split-panel jackknife bias correction (Dhaene & Jochmans / FW 2016).
    SplitPanelJackknife,
    /// Compute both analytical and split-panel jackknife (primary `beta` uses analytical).
    Both,
}

/// Configuration for multi-way HDFE binary panel estimation.
#[derive(Debug, Clone)]
pub struct HdfeConfig {
    /// Binary response link function (`Logit`, `Probit`, or `CLogLog`).
    pub link: LinkFamily,
    /// Bias correction scheme.
    pub bias_correction: BiasCorrectionKind,
    /// Bartlett HAC lag truncation parameter `L` for dynamic/serial bias in dimension 0 (`0` for static).
    pub bandwidth_l: usize,
    /// Maximum outer IRLS/Newton iterations.
    pub max_iter: usize,
    /// Outer parameter convergence tolerance.
    pub tol: f64,
    /// Inner weighted alternating projection tolerance.
    pub inner_tol: f64,
}

impl Default for HdfeConfig {
    fn default() -> Self {
        Self {
            link: LinkFamily::Logit,
            bias_correction: BiasCorrectionKind::Analytical,
            bandwidth_l: 0,
            max_iter: 100,
            tol: 1e-9,
            inner_tol: 1e-11,
        }
    }
}

/// Input dataset for multi-way (`M >= 1`) fixed-effects binary models.
#[derive(Debug, Clone)]
pub struct MultiWayBinaryData {
    /// Total observations `N`.
    pub n_obs: usize,
    /// Number of slope covariates `K` (do not include an intercept; absorbed by FEs).
    pub k_covs: usize,
    /// Number of fixed-effect dimensions `M >= 1`.
    pub n_fe_dims: usize,
    /// Row-major `N x K` covariate matrix.
    pub x: Vec<f64>,
    /// Binary outcomes (`0.0` or `1.0`) of length `N`.
    pub y: Vec<f64>,
    /// `fe_ids[m][r]` gives the raw group ID of observation `r` along FE dimension `m`.
    pub fe_ids: Vec<Vec<u64>>,
    /// Covariate names.
    pub col_names: Vec<String>,
}

impl MultiWayBinaryData {
    /// Construct and validate a multi-way HDFE binary dataset.
    pub fn new(
        x: &[f64],
        y: &[f64],
        fe_ids: Vec<Vec<u64>>,
        n_obs: usize,
        k_covs: usize,
        col_names: Option<Vec<String>>,
    ) -> Result<Self> {
        if n_obs == 0 || k_covs == 0 || fe_ids.is_empty() {
            return Err(XtlogitError::InvalidInput(
                "n_obs >= 1, k_covs >= 1, and at least one FE dimension required".to_string(),
            ));
        }
        if Some(x.len()) != n_obs.checked_mul(k_covs) || y.len() != n_obs {
            return Err(XtlogitError::InvalidInput(
                "x or y length mismatch in MultiWayBinaryData".to_string(),
            ));
        }
        for (m, dim) in fe_ids.iter().enumerate() {
            if dim.len() != n_obs {
                return Err(XtlogitError::InvalidInput(format!(
                    "fe_ids[{m}] length {} != n_obs {n_obs}",
                    dim.len()
                )));
            }
        }
        for (i, &val) in x.iter().enumerate() {
            if !val.is_finite() {
                return Err(XtlogitError::NonFiniteData(format!(
                    "non-finite X entry at flat index {i}"
                )));
            }
        }
        for (i, &val) in y.iter().enumerate() {
            if !val.is_finite() || (val != 0.0 && val != 1.0) {
                return Err(XtlogitError::InvalidInput(format!(
                    "y[{i}]={val} must be strictly binary (0.0 or 1.0)"
                )));
            }
        }
        let n_fe_dims = fe_ids.len();
        let names = match col_names {
            Some(ns) => {
                if ns.len() != k_covs {
                    return Err(XtlogitError::InvalidInput(
                        "col_names length mismatch".to_string(),
                    ));
                }
                ns
            }
            None => (0..k_covs).map(|j| format!("x{j}")).collect(),
        };
        Ok(Self {
            n_obs,
            k_covs,
            n_fe_dims,
            x: x.to_vec(),
            y: y.to_vec(),
            fe_ids,
            col_names: names,
        })
    }
}

/// Fitted Fernández-Val & Weidner (2016) bias-corrected HDFE binary panel result.
#[derive(Debug, Clone)]
pub struct HdfeResult {
    /// Link function used.
    pub link: LinkFamily,
    /// Primary reported slope vector `beta` (analytical BC, jackknife BC, or MLE per config).
    pub beta: Vec<f64>,
    /// Uncorrected HDFE MLE slope vector `beta_mle`.
    pub beta_mle: Vec<f64>,
    /// Analytical bias-corrected slope vector (populated when requested).
    pub beta_analytical_bc: Option<Vec<f64>>,
    /// Split-panel jackknife bias-corrected slope vector (populated when requested).
    pub beta_jackknife_bc: Option<Vec<f64>>,
    /// Average Partial Effects (APE) under the primary `beta`.
    pub ape: Vec<f64>,
    /// Uncorrected MLE Average Partial Effects.
    pub ape_mle: Vec<f64>,
    /// Parameter summary rows for primary `beta`.
    pub params: Vec<CoefRow>,
    /// Covariance matrix `(K x K)` (`J^{-1}` from concentrated Fisher matrix).
    pub vce_matrix: Vec<f64>,
    /// Log-likelihood at the unconstrained HDFE MLE.
    pub log_likelihood: f64,
    /// Number of active (non-separated) observations retained.
    pub n_obs_used: usize,
    /// Number of observations dropped due to FE separation.
    pub n_obs_dropped_separated: usize,
    /// Number of retained FE levels per dimension.
    pub fe_levels_used: Vec<usize>,
    /// Outer Newton/IRLS iterations taken.
    pub iterations: usize,
    /// Convergence flag.
    pub converged: bool,
}

struct TrimmedSubsample {
    n: usize,
    k: usize,
    m_dims: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    /// Dense FE indices `dense_fe[m][r]` in `0..n_levels[m]`.
    dense_fe: Vec<Vec<usize>>,
    n_levels: Vec<usize>,
    n_dropped: usize,
}

/// Iteratively trim separated (all-0 or all-1) FE levels across all `M` dimensions
/// and re-index surviving FE levels densely `0..n_levels[m]`.
fn trim_separated_observations(
    data: &MultiWayBinaryData,
    subset_mask: &[bool],
) -> Result<TrimmedSubsample> {
    let n_raw = data.n_obs;
    let m_dims = data.n_fe_dims;
    let mut active = subset_mask.to_vec();

    loop {
        let mut changed = false;
        for m in 0..m_dims {
            let mut stats: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
            for (r, is_act) in active.iter().enumerate() {
                if !*is_act {
                    continue;
                }
                let entry = stats.entry(data.fe_ids[m][r]).or_insert((0, 0));
                entry.0 += 1;
                if data.y[r] > 0.5 {
                    entry.1 += 1;
                }
            }
            for (r, is_act) in active.iter_mut().enumerate() {
                if !*is_act {
                    continue;
                }
                let (tot, ones) = stats[&data.fe_ids[m][r]];
                if ones == 0 || ones == tot {
                    *is_act = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let kept_indices: Vec<usize> = (0..n_raw).filter(|&r| active[r]).collect();
    let initial_count = subset_mask.iter().filter(|&&b| b).count();
    let n = kept_indices.len();
    if n == 0 {
        return Err(XtlogitError::EmptyEffectiveSample(
            "all observations trimmed due to FE separation".to_string(),
        ));
    }

    let k = data.k_covs;
    let mut x = Vec::with_capacity(n * k);
    let mut y = Vec::with_capacity(n);
    for &r in &kept_indices {
        x.extend_from_slice(&data.x[r * k..(r + 1) * k]);
        y.push(data.y[r]);
    }

    let mut dense_fe = vec![vec![0_usize; n]; m_dims];
    let mut n_levels = vec![0_usize; m_dims];
    for m in 0..m_dims {
        let mut map = BTreeMap::new();
        for (new_r, &orig_r) in kept_indices.iter().enumerate() {
            let raw_id = data.fe_ids[m][orig_r];
            let next_id = map.len();
            let dense = *map.entry(raw_id).or_insert(next_id);
            dense_fe[m][new_r] = dense;
        }
        n_levels[m] = map.len();
    }

    Ok(TrimmedSubsample {
        n,
        k,
        m_dims,
        x,
        y,
        dense_fe,
        n_levels,
        n_dropped: initial_count - n,
    })
}

/// Weighted alternating projections (symmetric Gauss-Seidel / Halperin) to project out
/// `M` fixed-effect dimensions from `vals` (length `n`) under positive weights `w`.
fn project_out_fes(
    vals: &mut [f64],
    w: &[f64],
    dense_fe: &[Vec<usize>],
    n_levels: &[usize],
    inner_tol: f64,
) -> Result<()> {
    let n = vals.len();
    let m_dims = dense_fe.len();
    if m_dims == 0 || n == 0 {
        return Ok(());
    }

    // Precompute weighted group denominators for this weight vector
    let mut denoms: Vec<Vec<f64>> = (0..m_dims).map(|m| vec![0.0; n_levels[m]]).collect();
    for m in 0..m_dims {
        for r in 0..n {
            denoms[m][dense_fe[m][r]] += w[r];
        }
    }

    let max_sweeps = if m_dims == 1 { 1 } else { 200 };
    let mut nums = Vec::new();
    let mut last = 0.;
    for _ in 0..max_sweeps {
        let mut max_delta = 0.0_f64;
        // Forward + backward Kaczmarz order for symmetric convergence
        for m in (0..m_dims).chain((0..m_dims.saturating_sub(1)).rev()) {
            let n_lvl = n_levels[m];
            nums.clear();
            nums.resize(n_lvl, 0.0);
            for r in 0..n {
                nums[dense_fe[m][r]] += w[r] * vals[r];
            }
            for g in 0..n_lvl {
                if denoms[m][g] > 1e-15 {
                    nums[g] /= denoms[m][g];
                } else {
                    nums[g] = 0.0;
                }
            }
            for r in 0..n {
                let shift = nums[dense_fe[m][r]];
                vals[r] -= shift;
                max_delta = max_delta.max(shift.abs());
            }
        }
        if m_dims == 1 || max_delta <= inner_tol {
            return Ok(());
        }
        last = max_delta;
    }
    Err(XtlogitError::ConvergenceFailed {
        iterations: max_sweeps,
        metric: last,
        context: "weighted FE projections".into(),
    })
}

struct MleFitState {
    beta: Vec<f64>,
    eta: Vec<f64>,
    ll: f64,
    x_tilde: Vec<f64>,
    weights: Vec<f64>,
    fisher_info: Vec<f64>,
    iterations: usize,
    converged: bool,
}

/// Solve concentrated M-way HDFE MLE via IRLS + weighted alternating projections.
fn solve_hdfe_mle(
    sub: &TrimmedSubsample,
    link: LinkFamily,
    max_iter: usize,
    tol: f64,
    inner_tol: f64,
) -> Result<MleFitState> {
    let n = sub.n;
    let k = sub.k;

    // Initialize eta at logit/probit/cloglog(mean(y))
    let p_bar = (sub.y.iter().sum::<f64>() / (n as f64)).clamp(0.05, 0.95);
    let eta0 = match link {
        LinkFamily::Logit => (p_bar / (1.0 - p_bar)).ln(),
        LinkFamily::Probit => crate::linalg::norm_ppf(p_bar),
        LinkFamily::CLogLog => (-(1.0 - p_bar).ln()).ln(),
    };
    let mut beta = vec![0.0; k];
    let mut eta = vec![eta0; n];

    let eval_ll = |eta_vec: &[f64]| -> f64 {
        let mut sum = 0.0;
        for (r, &e) in eta_vec.iter().enumerate().take(n) {
            let (lli, _, _, _) = link_eval(sub.y[r], e, link);
            sum += lli;
        }
        sum
    };

    let mut ll = eval_ll(&eta);
    let mut converged = false;
    let mut iters = 0_usize;

    let mut w = vec![0.0; n];
    let mut z_tilde = vec![0.0; n];
    let mut x_tilde = vec![0.0; n * k];
    let mut col_buf = vec![0.0; n];
    let mut fisher = vec![0.0; k * k];

    for iter in 0..max_iter {
        iters = iter + 1;
        for r in 0..n {
            let (_, _, gi, hi) = link_eval(sub.y[r], eta[r], link);
            let h_safe = hi.max(1e-10);
            w[r] = h_safe;
            z_tilde[r] = gi / h_safe;
        }

        project_out_fes(&mut z_tilde, &w, &sub.dense_fe, &sub.n_levels, inner_tol)?;

        for j in 0..k {
            for (r, cb) in col_buf.iter_mut().enumerate().take(n) {
                *cb = sub.x[r * k + j];
            }
            project_out_fes(&mut col_buf, &w, &sub.dense_fe, &sub.n_levels, inner_tol)?;
            for (r, &cb) in col_buf.iter().enumerate().take(n) {
                x_tilde[r * k + j] = cb;
            }
        }

        if iter == 0 {
            let columns = (0..k)
                .map(|j| x_tilde.iter().skip(j).step_by(k).copied().collect())
                .collect();
            let kept = crate::linalg::pivoted_rank(columns)?;
            if kept.len() != k {
                return Err(XtlogitError::SingularMatrix(format!(
                    "absorbed design rank {} of {k}, independent columns {kept:?}",
                    kept.len()
                )));
            }
        }
        // Normal equations: (X_tilde' W X_tilde) d_beta = X_tilde' W z_tilde
        fisher.fill(0.0);
        let mut rhs = vec![0.0; k];
        for r in 0..n {
            let wr = w[r];
            let wz = wr * z_tilde[r];
            for a in 0..k {
                let xa = x_tilde[r * k + a];
                rhs[a] += xa * wz;
                let wxa = wr * xa;
                for b in a..k {
                    fisher[a * k + b] += wxa * x_tilde[r * k + b];
                }
            }
        }
        for a in 0..k {
            for b in (a + 1)..k {
                fisher[b * k + a] = fisher[a * k + b];
            }
        }

        let d_beta = solve_linear_system(&fisher, &rhs, k)?;
        // d_eta = X_tilde * d_beta + (z - z_tilde) = (gi/wi - z_tilde) + X_tilde * d_beta
        let mut d_eta = vec![0.0; n];
        for r in 0..n {
            let (_, _, gi, hi) = link_eval(sub.y[r], eta[r], link);
            let z_orig = gi / hi.max(1e-10);
            let mut xdb = 0.0;
            for j in 0..k {
                xdb += x_tilde[r * k + j] * d_beta[j];
            }
            d_eta[r] = (z_orig - z_tilde[r]) + xdb;
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut next_eta = vec![0.0; n];
        while alpha >= 1e-10 {
            for r in 0..n {
                next_eta[r] = (eta[r] + alpha * d_eta[r]).clamp(-25.0, 25.0);
            }
            let cand_ll = eval_ll(&next_eta);
            if cand_ll.is_finite() && cand_ll >= ll - 1e-10 {
                ll = cand_ll;
                eta = next_eta;
                for j in 0..k {
                    beta[j] += alpha * d_beta[j];
                }
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }

        let step_norm = alpha * max_abs(&d_beta).max(max_abs(&d_eta) * 1e-2);
        if step_norm <= tol || (max_abs(&rhs) <= tol && max_abs(&d_eta) <= tol.sqrt()) {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(XtlogitError::ConvergenceFailed {
            iterations: iters,
            metric: ll,
            context: "HDFE IRLS (log likelihood)".into(),
        });
    }
    // Expected information for the analytical correction and model covariance.
    for r in 0..n {
        let (_, _, _, h1) = link_eval(1., eta[r], link);
        let (_, mu, _, h0) = link_eval(0., eta[r], link);
        w[r] = (mu * h1 + (1. - mu) * h0).max(1e-10);
    }
    for j in 0..k {
        for (r, cb) in col_buf.iter_mut().enumerate().take(n) {
            *cb = sub.x[r * k + j];
        }
        project_out_fes(&mut col_buf, &w, &sub.dense_fe, &sub.n_levels, inner_tol)?;
        for (r, &cb) in col_buf.iter().enumerate().take(n) {
            x_tilde[r * k + j] = cb;
        }
    }
    fisher.fill(0.0);
    for r in 0..n {
        let wr = w[r];
        for a in 0..k {
            let wxa = wr * x_tilde[r * k + a];
            for b in a..k {
                fisher[a * k + b] += wxa * x_tilde[r * k + b];
            }
        }
    }
    for a in 0..k {
        for b in (a + 1)..k {
            fisher[b * k + a] = fisher[a * k + b];
        }
    }

    Ok(MleFitState {
        beta,
        eta,
        ll,
        x_tilde,
        weights: w,
        fisher_info: fisher,
        iterations: iters,
        converged,
    })
}

/// Evaluate link density `f(eta)` and log-density derivative `f'(eta) / f(eta)`.
#[inline]
fn link_density_and_log_deriv(eta: f64, link: LinkFamily) -> (f64, f64) {
    match link {
        LinkFamily::Logit => {
            let p = sigmoid(eta);
            (p * (1.0 - p), 1.0 - 2.0 * p)
        }
        LinkFamily::Probit => (norm_pdf(eta), -eta),
        LinkFamily::CLogLog => {
            let e = eta.min(700.).exp();
            let f = e * (-e).exp();
            (f, 1.0 - e)
        }
    }
}

/// Refit only the fixed effects (holding `beta` fixed at `beta_fixed`) to obtain
/// consistent `eta_bc` for bias-corrected Average Partial Effects (APE).
fn solve_fe_given_beta(
    sub: &TrimmedSubsample,
    beta_fixed: &[f64],
    beta_mle: &[f64],
    eta_mle: &[f64],
    link: LinkFamily,
    inner_tol: f64,
) -> Result<Vec<f64>> {
    let n = sub.n;
    let k = sub.k;
    let mut eta = vec![0.0; n];
    for r in 0..n {
        let row = &sub.x[r * k..(r + 1) * k];
        let xb_new = dot(row, beta_fixed);
        let xb_old = dot(row, beta_mle);
        eta[r] = (xb_new + (eta_mle[r] - xb_old)).clamp(-25.0, 25.0);
    }
    let mut w = vec![0.0; n];
    let mut z = vec![0.0; n];

    let mut last = 0.;
    for _ in 0..50 {
        for r in 0..n {
            let (_, _, gi, hi) = link_eval(sub.y[r], eta[r], link);
            w[r] = hi.max(1e-10);
            z[r] = gi / w[r];
        }
        let mut z_proj = z.clone();
        project_out_fes(&mut z_proj, &w, &sub.dense_fe, &sub.n_levels, inner_tol)?;
        let mut max_step = 0.0_f64;
        for r in 0..n {
            let d_alpha = z[r] - z_proj[r];
            eta[r] = (eta[r] + d_alpha).clamp(-25.0, 25.0);
            max_step = max_step.max(d_alpha.abs());
        }
        if max_step <= 1e-10 {
            return Ok(eta);
        }
        last = max_step;
    }
    Err(XtlogitError::ConvergenceFailed {
        iterations: 50,
        metric: last,
        context: "FE refit for partial effects".into(),
    })
}

/// Compute Average Partial Effects `APE_j = (1/N) * sum_r beta_j * f(eta_r)`.
fn compute_ape(beta: &[f64], eta: &[f64], link: LinkFamily) -> Vec<f64> {
    let n = eta.len() as f64;
    let avg_f: f64 = eta
        .iter()
        .map(|&e| link_density_and_log_deriv(e, link).0)
        .sum::<f64>()
        / n;
    beta.iter().map(|&b| b * avg_f).collect()
}

/// Fit Fernández-Val & Weidner (2016) bias-corrected multi-way HDFE binary panel model.
pub fn fit_hdfe_panel(data: &MultiWayBinaryData, cfg: &HdfeConfig) -> Result<HdfeResult> {
    if !cfg.inner_tol.is_finite()
        || cfg.inner_tol <= 0.
        || cfg.max_iter == 0
        || !cfg.tol.is_finite()
        || cfg.tol <= 0.0
    {
        return Err(XtlogitError::InvalidInput(
            "max_iter >= 1 and tol > 0 required".to_string(),
        ));
    }

    let full_mask = vec![true; data.n_obs];
    let sub = trim_separated_observations(data, &full_mask)?;
    let fit = solve_hdfe_mle(&sub, cfg.link, cfg.max_iter, cfg.tol, cfg.inner_tol)?;
    let k = sub.k;
    let n = sub.n;
    let m_dims = sub.m_dims;

    let inv_fisher = invert_matrix(&fit.fisher_info, k)?;
    let ape_mle = compute_ape(&fit.beta, &fit.eta, cfg.link);

    let want_analytical = matches!(
        cfg.bias_correction,
        BiasCorrectionKind::Analytical | BiasCorrectionKind::Both
    );
    let want_jackknife = matches!(
        cfg.bias_correction,
        BiasCorrectionKind::SplitPanelJackknife | BiasCorrectionKind::Both
    );

    let beta_analytical_bc = if want_analytical {
        // Fernández-Val & Weidner (2016) Theorem 4.1:
        // B_m = sum_{g in G_m} (1 / sum_{r in g} H_r) * [ sum_{r in g} tilde_X_r * (-0.5 * H_r * (f'/f))
        //       + Bartlett HAC lag terms if m == 0 and bandwidth_l > 0 ]
        let mut total_bias_score = vec![0.0; k];
        let mut obs_bias_weight = vec![0.0; n];
        let mut obs_score = vec![0.0; n];
        let mut obs_hess_signed = vec![0.0; n];

        for (r, &eta_r) in fit.eta.iter().enumerate().take(n) {
            let (_, _, gi, hi) = link_eval(sub.y[r], eta_r, cfg.link);
            let (_, log_f_prime) = link_density_and_log_deriv(eta_r, cfg.link);
            let h_r = fit.weights[r];
            obs_bias_weight[r] = -0.5 * h_r * log_f_prime;
            obs_score[r] = gi;
            obs_hess_signed[r] = -hi;
        }

        for m in 0..m_dims {
            let n_lvl = sub.n_levels[m];
            let mut denom = vec![0.0; n_lvl];
            let mut num_vec = vec![0.0; n_lvl * k];
            for (r, &bw) in obs_bias_weight.iter().enumerate().take(n) {
                let g = sub.dense_fe[m][r];
                denom[g] += fit.weights[r];
                for j in 0..k {
                    num_vec[g * k + j] += fit.x_tilde[r * k + j] * bw;
                }
            }

            // Optional dynamic Bartlett spectral bias correction along FE dimension 0
            if m == 0 && cfg.bandwidth_l > 0 {
                let mut group_rows: Vec<Vec<usize>> = vec![Vec::new(); n_lvl];
                for r in 0..n {
                    group_rows[sub.dense_fe[0][r]].push(r);
                }
                let l_max = cfg.bandwidth_l.min(n);
                for (g, rows) in group_rows.iter().enumerate() {
                    for lag in 1..=l_max.min(rows.len().saturating_sub(1)) {
                        let kern = 1.0 - (lag as f64) / ((l_max + 1) as f64);
                        for idx in lag..rows.len() {
                            let r_curr = rows[idx];
                            let r_prev = rows[idx - lag];
                            let prod = kern * obs_hess_signed[r_curr] * obs_score[r_prev];
                            for j in 0..k {
                                num_vec[g * k + j] += fit.x_tilde[r_curr * k + j] * prod;
                            }
                        }
                    }
                }
            }

            for g in 0..n_lvl {
                if denom[g] > 1e-12 {
                    let inv_d = 1.0 / denom[g];
                    for j in 0..k {
                        total_bias_score[j] += num_vec[g * k + j] * inv_d;
                    }
                }
            }
        }

        let mut bias_beta = vec![0.0; k];
        for r in 0..k {
            bias_beta[r] = dot(&inv_fisher[r * k..(r + 1) * k], &total_bias_score);
        }
        let beta_bc: Vec<f64> = fit
            .beta
            .iter()
            .zip(bias_beta.iter())
            .map(|(&b, &db)| b - db)
            .collect();
        Some(beta_bc)
    } else {
        None
    };

    let beta_jackknife_bc = if want_jackknife {
        // Cross-over split-panel jackknife across M FE dimensions:
        // beta_SJ = (M + 1) * beta_full - sum_{m=0}^{M-1} 0.5 * (beta_{m, A} + beta_{m, B})
        // where sub-panels for FE dimension `m` partition levels of `(m + 1) % M` (or alternating rows if M == 1).
        let mut sum_half_means = vec![0.0; k];
        for m in 0..m_dims {
            let mut mask_a = vec![false; data.n_obs];
            let mut mask_b = vec![false; data.n_obs];
            if m_dims >= 2 {
                let split_dim = (m + 1) % m_dims;
                let mut unique_split_ids: Vec<u64> = data.fe_ids[split_dim].clone();
                unique_split_ids.sort_unstable();
                unique_split_ids.dedup();
                let cutoff_idx = unique_split_ids.len() / 2;
                let mut in_first_half = BTreeMap::new();
                for (pos, &id) in unique_split_ids.iter().enumerate() {
                    in_first_half.insert(id, pos < cutoff_idx);
                }
                for r in 0..data.n_obs {
                    if in_first_half[&data.fe_ids[split_dim][r]] {
                        mask_a[r] = true;
                    } else {
                        mask_b[r] = true;
                    }
                }
            } else {
                let mut seen: BTreeMap<u64, usize> = BTreeMap::new();
                for r in 0..data.n_obs {
                    let cnt = seen.entry(data.fe_ids[0][r]).or_insert(0);
                    if (*cnt).is_multiple_of(2) {
                        mask_a[r] = true;
                    } else {
                        mask_b[r] = true;
                    }
                    *cnt += 1;
                }
            }

            let sub_a = trim_separated_observations(data, &mask_a)?;
            let sub_b = trim_separated_observations(data, &mask_b)?;
            let fit_a = solve_hdfe_mle(&sub_a, cfg.link, cfg.max_iter, cfg.tol, cfg.inner_tol)?;
            let fit_b = solve_hdfe_mle(&sub_b, cfg.link, cfg.max_iter, cfg.tol, cfg.inner_tol)?;
            for (j, shm) in sum_half_means.iter_mut().enumerate().take(k) {
                *shm += 0.5 * (fit_a.beta[j] + fit_b.beta[j]);
            }
        }
        let mult = (m_dims + 1) as f64;
        let beta_sj: Vec<f64> = (0..k)
            .map(|j| mult * fit.beta[j] - sum_half_means[j])
            .collect();
        Some(beta_sj)
    } else {
        None
    };

    let primary_beta = match cfg.bias_correction {
        BiasCorrectionKind::None => fit.beta.clone(),
        BiasCorrectionKind::Analytical | BiasCorrectionKind::Both => beta_analytical_bc
            .clone()
            .unwrap_or_else(|| fit.beta.clone()),
        BiasCorrectionKind::SplitPanelJackknife => beta_jackknife_bc
            .clone()
            .unwrap_or_else(|| fit.beta.clone()),
    };

    let eta_primary = if cfg.bias_correction == BiasCorrectionKind::None {
        fit.eta.clone()
    } else {
        solve_fe_given_beta(
            &sub,
            &primary_beta,
            &fit.beta,
            &fit.eta,
            cfg.link,
            cfg.inner_tol,
        )?
    };
    let ape = compute_ape(&primary_beta, &eta_primary, cfg.link);
    let params = summarize_params(&primary_beta, &inv_fisher, Some(&data.col_names));

    Ok(HdfeResult {
        link: cfg.link,
        beta: primary_beta,
        beta_mle: fit.beta,
        beta_analytical_bc,
        beta_jackknife_bc,
        ape,
        ape_mle,
        params,
        vce_matrix: inv_fisher,
        log_likelihood: fit.ll,
        n_obs_used: n,
        n_obs_dropped_separated: sub.n_dropped,
        fe_levels_used: sub.n_levels,
        iterations: fit.iterations,
        converged: fit.converged,
    })
}
