//! Butler-Moffitt (1982) & Rabe-Hesketh, Skrondal, and Pickles (2002)
//! Adaptive Gauss-Hermite Quadrature Random-Effects binary panel models:
//! `xtlogit, re`, `xtprobit, re`, and `xtcloglog, re`.

use std::f64::consts::PI;

use crate::error::{Result, XtlogitError};
use crate::linalg::{
    chi2_sf, dot, gauss_hermite, invert_matrix, link_eval, log_add_exp, max_abs, norm_cdf,
    sandwich, sigmoid, solve_linear_system, LinkFamily,
};
use crate::panel::{summarize_params, wald_zero_test, CoefRow, PanelBinaryData, VceKind};

/// Configuration for Random-Effects binary panel estimation (`xtlogit, re` / `xtprobit, re` / `xtcloglog, re`).
#[derive(Debug, Clone)]
pub struct ReConfig {
    /// Link function (`Logit`, `Probit`, or `CLogLog`).
    pub link: LinkFamily,
    /// Number of Gauss-Hermite quadrature points (Stata default: 12).
    pub n_quad: usize,
    /// Use Rabe-Hesketh adaptive Gauss-Hermite quadrature (`true`) or Butler-Moffitt standard GHQ (`false`).
    pub adaptive: bool,
    /// Variance-covariance estimator.
    pub vce: VceKind,
    /// Maximum optimizer iterations.
    pub max_iter: usize,
    /// Convergence tolerance on gradient sup-norm.
    pub tol: f64,
}

impl Default for ReConfig {
    fn default() -> Self {
        Self {
            link: LinkFamily::Logit,
            n_quad: 12,
            adaptive: true,
            vce: VceKind::Oim,
            max_iter: 200,
            tol: 1e-9,
        }
    }
}

/// Fitted pooled binary GLM baseline (used for RE warm-start and LR test of `rho = 0`).
#[derive(Debug, Clone)]
pub struct PooledBinaryResult {
    /// Estimated regression coefficients `beta`.
    pub beta: Vec<f64>,
    /// Log-likelihood at optimum.
    pub log_likelihood: f64,
    /// Null log-likelihood (intercept-only).
    pub log_likelihood_null: f64,
    /// OIM inverse Hessian `(K x K)`.
    pub vce_oim: Vec<f64>,
    /// Iterations taken.
    pub iterations: usize,
}

/// Fitted Random-Effects binary panel model.
#[derive(Debug, Clone)]
pub struct ReResult {
    /// Link family used.
    pub link: LinkFamily,
    /// Quadrature points used.
    pub n_quad: usize,
    /// Whether adaptive Gauss-Hermite quadrature was used.
    pub adaptive: bool,
    /// Estimated slope/intercept vector `beta` (length `K`).
    pub beta: Vec<f64>,
    /// Log standard deviation parameter `psi = ln(sigma_u)`.
    pub ln_sigma_u: f64,
    /// `lnsig2u = ln(sigma_u^2) = 2 * ln(sigma_u)`.
    pub lnsig2u: f64,
    /// Random-intercept standard deviation `sigma_u`.
    pub sigma_u: f64,
    /// Intra-panel correlation `rho = sigma_u^2 / (sigma_u^2 + sigma_e^2)`.
    pub rho: f64,
    /// Delta-method standard error of `sigma_u`.
    pub sigma_u_se: f64,
    /// Delta-method standard error of `rho`.
    pub rho_se: f64,
    /// Full parameter summary rows (`beta[0..K]` followed by `lnsig2u`).
    pub params: Vec<CoefRow>,
    /// Full `(K+1) x (K+1)` covariance matrix for `(beta, ln_sigma_u)` in row-major order.
    pub vce_matrix: Vec<f64>,
    /// Panel log-likelihood at the RE MLE.
    pub log_likelihood: f64,
    /// Pooled binary GLM log-likelihood (`sigma_u = 0`).
    pub log_likelihood_pooled: f64,
    /// Likelihood-ratio chi-squared statistic for `H0: rho = 0`.
    pub lr_rho_chi2: f64,
    /// Stata boundary-adjusted LR p-value (`0.5 * P(chi2_1 >= lr_rho_chi2)`).
    pub lr_rho_pvalue: f64,
    /// Joint Wald chi-squared statistic on slope covariates (excluding intercept if present).
    pub wald_chi2: f64,
    /// Degrees of freedom for joint Wald test.
    pub wald_df: usize,
    /// Joint Wald p-value.
    pub wald_pvalue: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of panels.
    pub n_panels: usize,
    /// Optimizer iterations taken.
    pub iterations: usize,
    /// Convergence status.
    pub converged: bool,
}

impl ReResult {
    /// Population-averaged linear prediction and marginal probability `P(y=1)`
    /// for covariate vector `x_row` (integrated over `u ~ N(0, 1)`).
    pub fn predict_marginal(&self, x_row: &[f64]) -> Result<f64> {
        if x_row.len() != self.beta.len() {
            return Err(XtlogitError::InvalidInput(format!(
                "x_row len {} != beta len {}",
                x_row.len(),
                self.beta.len()
            )));
        }
        let xb = dot(x_row, &self.beta);
        if self.link == LinkFamily::Probit {
            let denom = (1.0 + self.sigma_u * self.sigma_u).sqrt();
            return Ok(norm_cdf(xb / denom));
        }
        let (nodes, weights) = gauss_hermite(self.n_quad.max(21))?;
        let inv_sqrt_pi = 1.0 / PI.sqrt();
        let mut p = 0.0;
        for (&z, &w) in nodes.iter().zip(weights.iter()) {
            let eta = xb + self.sigma_u * std::f64::consts::SQRT_2 * z;
            let mu = match self.link {
                LinkFamily::Logit => sigmoid(eta),
                LinkFamily::Probit => norm_cdf(eta),
                LinkFamily::CLogLog => {
                    let e = eta.clamp(-30.0, 3.5).exp();
                    1.0 - (-e).exp()
                }
            };
            p += (w * inv_sqrt_pi) * mu;
        }
        Ok(p)
    }
}

/// Fit pooled binary GLM via damped Newton-Raphson.
pub fn fit_pooled_glm(
    x: &[f64],
    y: &[f64],
    n_obs: usize,
    k_covs: usize,
    link: LinkFamily,
    max_iter: usize,
    tol: f64,
) -> Result<PooledBinaryResult> {
    let mut beta = vec![0.0; k_covs];
    let p_bar = (y.iter().sum::<f64>() / (n_obs as f64)).clamp(1e-4, 1.0 - 1e-4);
    let ll_null: f64 = y
        .iter()
        .map(|&yi| yi * p_bar.ln() + (1.0 - yi) * (1.0 - p_bar).ln())
        .sum();

    let eval_pooled = |b: &[f64]| {
        let mut ll = 0.0;
        let mut grad = vec![0.0; k_covs];
        let mut hess = vec![0.0; k_covs * k_covs];
        for i in 0..n_obs {
            let row = &x[i * k_covs..(i + 1) * k_covs];
            let eta = dot(row, b);
            let (lli, _mu, gi, hi) = link_eval(y[i], eta, link);
            ll += lli;
            for r in 0..k_covs {
                grad[r] += gi * row[r];
                let h_r = hi * row[r];
                for c in 0..k_covs {
                    hess[r * k_covs + c] += h_r * row[c];
                }
            }
        }
        (ll, grad, hess)
    };

    let (mut ll, mut grad, mut hess) = eval_pooled(&beta);
    let mut iters = 0_usize;
    while max_abs(&grad) > tol && iters < max_iter {
        iters += 1;
        let step = match solve_linear_system(&hess, &grad, k_covs) {
            Ok(s) => s,
            Err(_) => {
                let mut reg = hess.clone();
                for j in 0..k_covs {
                    reg[j * k_covs + j] += 1e-6;
                }
                solve_linear_system(&reg, &grad, k_covs)?
            }
        };
        let slope = dot(&grad, &step).max(0.0);
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        while alpha >= 1e-12 {
            let cand: Vec<f64> = beta
                .iter()
                .zip(step.iter())
                .map(|(&b, &s)| b + alpha * s)
                .collect();
            let (cand_ll, cand_g, cand_h) = eval_pooled(&cand);
            if cand_ll.is_finite() && cand_ll >= ll + 1e-4 * alpha * slope - 1e-12 {
                ll = cand_ll;
                beta = cand;
                grad = cand_g;
                hess = cand_h;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        if alpha * max_abs(&step) <= tol * 1e-2 {
            break;
        }
    }

    let vce_oim = invert_matrix(&hess, k_covs)?;
    Ok(PooledBinaryResult {
        beta,
        log_likelihood: ll,
        log_likelihood_null: ll_null,
        vce_oim,
        iterations: iters,
    })
}

struct QuadCtx<'a> {
    data: &'a PanelBinaryData,
    link: LinkFamily,
    nodes: &'a [f64],
    log_prob_w: &'a [f64],
    adaptive: bool,
}

struct PanelScratch {
    log_terms: Vec<f64>,
    omega: Vec<f64>,
    gi_tq: Vec<f64>,
    grad_psi_q: Vec<f64>,
    score_i: Vec<f64>,
}

impl PanelScratch {
    fn new(q_len: usize, k: usize) -> Self {
        Self {
            log_terms: vec![0.0; q_len],
            omega: vec![0.0; q_len],
            gi_tq: Vec::new(),
            grad_psi_q: vec![0.0; q_len],
            score_i: vec![0.0; k + 1],
        }
    }
}

#[inline]
fn logit_mu_l1p(eta: f64) -> (f64, f64) {
    let ec = eta.clamp(-38.0, 38.0);
    let e = (-ec.abs()).exp();
    let l1p = e.ln_1p() + if ec > 0.0 { ec } else { 0.0 };
    let mu = if ec >= 0.0 {
        1.0 / (1.0 + e)
    } else {
        e / (1.0 + e)
    };
    (mu, l1p)
}

/// Evaluate panel log-likelihood, analytical gradient wrt `(beta, psi = ln(sigma_u))`,
/// and per-panel scores using either Adaptive Gauss-Hermite Quadrature (`adaptive=true`)
/// or standard Butler-Moffitt GHQ (`adaptive=false`).
fn eval_re_panel(
    ctx: &QuadCtx<'_>,
    xb_all: &[f64],
    sigma_u: f64,
    g: usize,
    u_modes: &mut [f64],
    need_grad: bool,
    scratch: &mut PanelScratch,
) -> f64 {
    let data = ctx.data;
    let link = ctx.link;
    let nodes = ctx.nodes;
    let log_prob_w = ctx.log_prob_w;
    let adaptive = ctx.adaptive;
    let range = data.panel_range(g);
    let t_len = range.len();
    let k = data.k_covs;
    let q_len = nodes.len();

    let (u_hat, tau_hat) = if adaptive {
        let mut u = u_modes[g];
        let s2 = sigma_u * sigma_u;
        if link == LinkFamily::Logit {
            for _ in 0..12 {
                let mut h1 = -u;
                let mut h2 = 1.0;
                for r in range.clone() {
                    let mu = sigmoid(xb_all[r] + sigma_u * u);
                    h1 += sigma_u * (data.y[r] - mu);
                    h2 += s2 * (mu * (1.0 - mu));
                }
                let step = h1 / h2.max(1.0);
                u += step;
                if step.abs() <= 1e-12 * (1.0 + u.abs()) {
                    break;
                }
            }
            let mut h2 = 1.0;
            for r in range.clone() {
                let mu = sigmoid(xb_all[r] + sigma_u * u);
                h2 += s2 * (mu * (1.0 - mu));
            }
            u_modes[g] = u;
            (u, 1.0 / h2.max(1.0).sqrt())
        } else {
            for _ in 0..12 {
                let mut h1 = -u;
                let mut h2 = 1.0;
                for r in range.clone() {
                    let eta = xb_all[r] + sigma_u * u;
                    let (_, _, gi, hi) = link_eval(data.y[r], eta, link);
                    h1 += sigma_u * gi;
                    h2 += s2 * hi;
                }
                let step = h1 / h2.max(1.0);
                u += step;
                if step.abs() <= 1e-12 * (1.0 + u.abs()) {
                    break;
                }
            }
            let mut h2 = 1.0;
            for r in range.clone() {
                let eta = xb_all[r] + sigma_u * u;
                let (_, _, _, hi) = link_eval(data.y[r], eta, link);
                h2 += s2 * hi;
            }
            u_modes[g] = u;
            (u, 1.0 / h2.max(1.0).sqrt())
        }
    } else {
        (0.0, 1.0)
    };

    if need_grad {
        let needed = q_len * t_len;
        if scratch.gi_tq.len() < needed {
            scratch.gi_tq.resize(needed, 0.0);
        }
        scratch.grad_psi_q.fill(0.0);
    }

    let mut max_lt = f64::NEG_INFINITY;
    if link == LinkFamily::Logit {
        for q in 0..q_len {
            let z = nodes[q];
            let u_iq = u_hat + std::f64::consts::SQRT_2 * tau_hat * z;
            let shift = sigma_u * u_iq;
            let mut g_i = 0.0;
            if need_grad {
                let mut sum_gi = 0.0;
                let q_off = q * t_len;
                for (lr, r) in range.clone().enumerate() {
                    let eta = xb_all[r] + shift;
                    let (mu, l1p) = logit_mu_l1p(eta);
                    g_i += data.y[r] * eta - l1p;
                    let gi = data.y[r] - mu;
                    sum_gi += gi;
                    scratch.gi_tq[q_off + lr] = gi;
                }
                scratch.grad_psi_q[q] = sum_gi * shift;
            } else {
                for r in range.clone() {
                    let eta = xb_all[r] + shift;
                    let l1p = if eta > 0.0 {
                        eta + (-eta).exp().ln_1p()
                    } else {
                        eta.exp().ln_1p()
                    };
                    g_i += data.y[r] * eta - l1p;
                }
            }
            let lt = if adaptive {
                log_prob_w[q] + g_i - 0.5 * u_iq * u_iq + z * z
            } else {
                log_prob_w[q] + g_i
            };
            scratch.log_terms[q] = lt;
            if lt > max_lt {
                max_lt = lt;
            }
        }
    } else {
        for q in 0..q_len {
            let z = nodes[q];
            let u_iq = u_hat + std::f64::consts::SQRT_2 * tau_hat * z;
            let shift = sigma_u * u_iq;
            let mut g_i = 0.0;
            let q_off = q * t_len;
            for (lr, r) in range.clone().enumerate() {
                let eta = xb_all[r] + shift;
                let (lli, _, gi, _) = link_eval(data.y[r], eta, link);
                g_i += lli;
                if need_grad {
                    scratch.gi_tq[q_off + lr] = gi;
                    scratch.grad_psi_q[q] += gi * shift;
                }
            }
            let lt = if adaptive {
                log_prob_w[q] + g_i - 0.5 * u_iq * u_iq + z * z
            } else {
                log_prob_w[q] + g_i
            };
            scratch.log_terms[q] = lt;
            if lt > max_lt {
                max_lt = lt;
            }
        }
    }

    let mut sum_exp = 0.0;
    for &lt in &scratch.log_terms {
        sum_exp += (lt - max_lt).exp();
    }
    let log_tau = if adaptive { tau_hat.ln() } else { 0.0 };
    let ll_i = log_tau + max_lt + sum_exp.ln();

    if !need_grad {
        return ll_i;
    }

    let inv_sum = 1.0 / sum_exp;
    scratch.score_i.fill(0.0);
    let mut grad_psi = 0.0;
    for q in 0..q_len {
        let om = (scratch.log_terms[q] - max_lt).exp() * inv_sum;
        scratch.omega[q] = om;
        grad_psi += om * scratch.grad_psi_q[q];
    }
    scratch.score_i[k] = grad_psi;

    let score_beta = &mut scratch.score_i[..k];
    for (lr, r) in range.enumerate() {
        let mut w_r = 0.0;
        for q in 0..q_len {
            w_r += scratch.omega[q] * scratch.gi_tq[q * t_len + lr];
        }
        let row = &data.x[r * k..(r + 1) * k];
        for (dst, &xij) in score_beta.iter_mut().zip(row.iter()) {
            *dst += w_r * xij;
        }
    }
    ll_i
}

fn eval_re_all(
    ctx: &QuadCtx<'_>,
    theta: &[f64],
    u_modes: &mut [f64],
    need_grad: bool,
    need_scores: bool,
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let data = ctx.data;
    let k = data.k_covs;
    let beta = &theta[0..k];
    let psi = theta[k].clamp(-14.0, 6.0);
    let sigma_u = psi.exp();

    let mut xb_all = vec![0.0; data.n_obs];
    for (i, xb) in xb_all.iter_mut().enumerate() {
        *xb = dot(&data.x[i * k..(i + 1) * k], beta);
    }

    let mut total_ll = 0.0;
    let mut total_grad = if need_grad {
        vec![0.0; k + 1]
    } else {
        Vec::new()
    };
    let mut panel_scores = if need_scores {
        Vec::with_capacity(data.n_panels)
    } else {
        Vec::new()
    };
    let mut scratch = PanelScratch::new(ctx.nodes.len(), k);

    for g in 0..data.n_panels {
        let ll_i = eval_re_panel(ctx, &xb_all, sigma_u, g, u_modes, need_grad, &mut scratch);
        total_ll += ll_i;
        if need_grad {
            for (dst, &src) in total_grad.iter_mut().zip(scratch.score_i.iter()) {
                *dst += src;
            }
            if need_scores {
                panel_scores.push(scratch.score_i.clone());
            }
        }
    }

    (total_ll, total_grad, panel_scores)
}

/// Fit Random-Effects binary panel model (`xtlogit, re` / `xtprobit, re` / `xtcloglog, re`).
pub fn fit_re_panel(data: &PanelBinaryData, cfg: &ReConfig) -> Result<ReResult> {
    if cfg.n_quad == 0 || cfg.max_iter == 0 || !cfg.tol.is_finite() || cfg.tol <= 0.0 {
        return Err(XtlogitError::InvalidInput(
            "n_quad >= 1, max_iter >= 1, and tol > 0 required".to_string(),
        ));
    }

    let (nodes, weights) = gauss_hermite(cfg.n_quad)?;
    let log_inv_sqrt_pi = -0.5 * PI.ln();
    let log_prob_w: Vec<f64> = weights.iter().map(|&w| w.ln() + log_inv_sqrt_pi).collect();

    let pooled = fit_pooled_glm(
        &data.x,
        &data.y,
        data.n_obs,
        data.k_covs,
        cfg.link,
        100,
        1e-10,
    )?;
    let k = data.k_covs;
    let d = k + 1;

    let ctx = QuadCtx {
        data,
        link: cfg.link,
        nodes: &nodes,
        log_prob_w: &log_prob_w,
        adaptive: cfg.adaptive,
    };

    // Pick initial psi via a quick coarse grid over sigma_u in {0.25, 0.5, 1.0, 1.5}
    let mut u_modes = vec![0.0; data.n_panels];
    let mut best_theta = vec![0.0; d];
    best_theta[0..k].copy_from_slice(&pooled.beta);
    best_theta[k] = (-0.7_f64).clamp(-6.0, 3.0);
    let mut best_ll = f64::NEG_INFINITY;
    for &sig0 in &[0.25_f64, 0.6, 1.1, 1.7] {
        let mut cand = vec![0.0; d];
        // Scale beta approximately by sqrt(1 + sig^2 / sig_e^2)
        let scale = (1.0 + sig0 * sig0 / cfg.link.latent_error_variance()).sqrt();
        for (c, &pb) in cand[0..k].iter_mut().zip(pooled.beta.iter()) {
            *c = pb * scale;
        }
        cand[k] = sig0.ln();
        let mut tmp_modes = vec![0.0; data.n_panels];
        let (ll_c, _, _) = eval_re_all(&ctx, &cand, &mut tmp_modes, false, false);
        if ll_c.is_finite() && ll_c > best_ll {
            best_ll = ll_c;
            best_theta = cand;
            u_modes = tmp_modes;
        }
    }

    let mut theta = best_theta;
    let (mut ll, mut grad, _) = eval_re_all(&ctx, &theta, &mut u_modes, true, false);

    // BFGS quasi-Newton on negative log-likelihood (-ll), initialized with pooled inverse Hessian + 1.0
    let mut inv_h = vec![0.0; d * d];
    for r in 0..k {
        for c in 0..k {
            inv_h[r * d + c] = pooled.vce_oim[r * k + c];
        }
    }
    inv_h[k * d + k] = 0.05;

    let mut converged = max_abs(&grad) <= cfg.tol;
    let mut iters = 0_usize;

    while !converged && iters < cfg.max_iter {
        iters += 1;
        // Ascent direction = inv_h * grad (since inv_h approximates (-H)^{-1})
        let mut dir = vec![0.0; d];
        for r in 0..d {
            dir[r] = dot(&inv_h[r * d..(r + 1) * d], &grad);
        }
        let mut slope = dot(&grad, &dir);
        if !slope.is_finite() || slope <= 0.0 {
            // Reset inverse Hessian to identity if curvature degraded
            inv_h.fill(0.0);
            for j in 0..d {
                inv_h[j * d + j] = 0.1;
            }
            for j in 0..d {
                dir[j] = 0.1 * grad[j];
            }
            slope = dot(&grad, &dir);
        }

        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut next_theta = theta.clone();
        let mut next_ll = ll;
        while alpha >= 1e-12 {
            for j in 0..d {
                next_theta[j] = theta[j] + alpha * dir[j];
            }
            next_theta[k] = next_theta[k].clamp(-12.0, 5.0);
            let (cand_ll, _, _) = eval_re_all(&ctx, &next_theta, &mut u_modes, false, false);
            if cand_ll.is_finite() && cand_ll >= ll + 1e-4 * alpha * slope - 1e-12 {
                next_ll = cand_ll;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }

        let (_, next_grad, _) = eval_re_all(&ctx, &next_theta, &mut u_modes, true, false);

        let s: Vec<f64> = next_theta
            .iter()
            .zip(theta.iter())
            .map(|(a, b)| a - b)
            .collect();
        // Minimize f = -ll => g_min = -grad => y = g_min_next - g_min = grad - next_grad
        let y_vec: Vec<f64> = grad
            .iter()
            .zip(next_grad.iter())
            .map(|(g0, g1)| g0 - g1)
            .collect();
        let ys = dot(&y_vec, &s);

        theta = next_theta;
        ll = next_ll;
        grad = next_grad;

        if ys
            > 1e-14
                * s.iter().map(|v| v * v).sum::<f64>().sqrt()
                * y_vec.iter().map(|v| v * v).sum::<f64>().sqrt()
        {
            let rho_bfgs = 1.0 / ys;
            let mut hy = vec![0.0; d];
            for r in 0..d {
                hy[r] = dot(&inv_h[r * d..(r + 1) * d], &y_vec);
            }
            let yhy = dot(&y_vec, &hy);
            let coef_ss = rho_bfgs + rho_bfgs * rho_bfgs * yhy;
            for r in 0..d {
                for c in 0..d {
                    inv_h[r * d + c] +=
                        coef_ss * s[r] * s[c] - rho_bfgs * (s[r] * hy[c] + hy[r] * s[c]);
                }
            }
        }

        if max_abs(&grad) <= cfg.tol || max_abs(&s) <= cfg.tol * 1e-2 {
            converged = true;
        }
    }

    // Polish up to 2 central-difference Newton steps ONLY if BFGS did not yet reach cfg.tol
    let mut neg_hess = vec![0.0; d * d];
    for _polish_iter in 0..2 {
        if max_abs(&grad) <= cfg.tol {
            converged = true;
            break;
        }
        let eps_step = 1e-6_f64;
        neg_hess.fill(0.0);
        for col in 0..d {
            let h_c = eps_step * (1.0 + theta[col].abs());
            let mut tp = theta.clone();
            let mut tm = theta.clone();
            tp[col] += h_c;
            tm[col] -= h_c;
            let (_, gp, _) = eval_re_all(&ctx, &tp, &mut u_modes, true, false);
            let (_, gm, _) = eval_re_all(&ctx, &tm, &mut u_modes, true, false);
            for row in 0..d {
                neg_hess[row * d + col] = -(gp[row] - gm[row]) / (2.0 * h_c);
            }
        }
        for r in 0..d {
            for c in (r + 1)..d {
                let avg = 0.5 * (neg_hess[r * d + c] + neg_hess[c * d + r]);
                neg_hess[r * d + c] = avg;
                neg_hess[c * d + r] = avg;
            }
        }

        if let Ok(step) = solve_linear_system(&neg_hess, &grad, d) {
            let slope = dot(&grad, &step);
            if slope > 0.0 && slope.is_finite() {
                let mut alpha = 1.0_f64;
                let mut moved = false;
                while alpha >= 1e-8 {
                    let mut cand = theta.clone();
                    for j in 0..d {
                        cand[j] += alpha * step[j];
                    }
                    cand[k] = cand[k].clamp(-12.0, 5.0);
                    let (cand_ll, cand_g, _) = eval_re_all(&ctx, &cand, &mut u_modes, true, false);
                    if cand_ll.is_finite() && cand_ll >= ll - 1e-12 {
                        theta = cand;
                        ll = cand_ll;
                        grad = cand_g;
                        moved = true;
                        iters += 1;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !moved || max_abs(&grad) <= cfg.tol {
                    converged = max_abs(&grad) <= cfg.tol;
                    break;
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }

    // Compute final neg_hess & panel_scores at final theta
    let eps_h = 1e-6_f64;
    neg_hess.fill(0.0);
    for col in 0..d {
        let h_c = eps_h * (1.0 + theta[col].abs());
        let mut tp = theta.clone();
        let mut tm = theta.clone();
        tp[col] += h_c;
        tm[col] -= h_c;
        let (_, gp, _) = eval_re_all(&ctx, &tp, &mut u_modes, true, false);
        let (_, gm, _) = eval_re_all(&ctx, &tm, &mut u_modes, true, false);
        for row in 0..d {
            neg_hess[row * d + col] = -(gp[row] - gm[row]) / (2.0 * h_c);
        }
    }
    for r in 0..d {
        for c in (r + 1)..d {
            let avg = 0.5 * (neg_hess[r * d + c] + neg_hess[c * d + r]);
            neg_hess[r * d + c] = avg;
            neg_hess[c * d + r] = avg;
        }
    }

    let (_, _, panel_scores) = eval_re_all(
        &ctx,
        &theta,
        &mut u_modes,
        cfg.vce != VceKind::Oim,
        cfg.vce != VceKind::Oim,
    );

    let bread = match invert_matrix(&neg_hess, d) {
        Ok(inv) => inv,
        Err(_) => {
            let mut reg = neg_hess.clone();
            for j in 0..d {
                reg[j * d + j] += 1e-8;
            }
            invert_matrix(&reg, d)?
        }
    };

    let vce_matrix = match cfg.vce {
        VceKind::Oim => bread,
        VceKind::Opg => {
            let mut opg = vec![0.0; d * d];
            for s in &panel_scores {
                for r in 0..d {
                    for c in 0..d {
                        opg[r * d + c] += s[r] * s[c];
                    }
                }
            }
            invert_matrix(&opg, d)?
        }
        VceKind::RobustHc1 => {
            let g_cnt = panel_scores.len();
            let scale = if g_cnt > 1 {
                (g_cnt as f64) / ((g_cnt - 1) as f64)
            } else {
                1.0
            };
            let mut meat = vec![0.0; d * d];
            for s in &panel_scores {
                for r in 0..d {
                    for c in 0..d {
                        meat[r * d + c] += scale * s[r] * s[c];
                    }
                }
            }
            sandwich(&bread, &meat, d)
        }
        VceKind::Cluster => {
            let mut cluster_sums: std::collections::BTreeMap<usize, Vec<f64>> =
                std::collections::BTreeMap::new();
            for (g, s) in panel_scores.iter().enumerate() {
                let cid = data.cluster_ids[data.panel_range(g).start];
                let entry = cluster_sums.entry(cid).or_insert_with(|| vec![0.0; d]);
                for j in 0..d {
                    entry[j] += s[j];
                }
            }
            let m_c = cluster_sums.len();
            let scale = if m_c > 1 {
                (m_c as f64) / ((m_c - 1) as f64)
            } else {
                1.0
            };
            let mut meat = vec![0.0; d * d];
            for s in cluster_sums.values() {
                for r in 0..d {
                    for c in 0..d {
                        meat[r * d + c] += scale * s[r] * s[c];
                    }
                }
            }
            sandwich(&bread, &meat, d)
        }
    };

    let beta = theta[0..k].to_vec();
    let ln_sigma_u = theta[k];
    let lnsig2u = 2.0 * ln_sigma_u;
    let sigma_u = ln_sigma_u.exp();
    let sig_e2 = cfg.link.latent_error_variance();
    let sig_u2 = sigma_u * sigma_u;
    let rho = sig_u2 / (sig_u2 + sig_e2);

    let psi_var = vce_matrix[k * d + k].max(0.0);
    let psi_se = psi_var.sqrt();
    let sigma_u_se = sigma_u * psi_se;
    let rho_se = 2.0 * rho * (1.0 - rho) * psi_se;

    let mut full_names = data.col_names.clone();
    full_names.push("/lnsig2u".to_string());
    let mut display_theta = beta.clone();
    display_theta.push(lnsig2u);
    let mut display_vce = vce_matrix.clone();
    for j in 0..k {
        display_vce[j * d + k] *= 2.0;
        display_vce[k * d + j] *= 2.0;
    }
    display_vce[k * d + k] *= 4.0;
    let params = summarize_params(&display_theta, &display_vce, Some(&full_names));

    let lr_rho_chi2 = (2.0 * (ll - pooled.log_likelihood)).max(0.0);
    let lr_rho_pvalue = if lr_rho_chi2 <= 0.0 {
        1.0
    } else {
        0.5 * chi2_sf(lr_rho_chi2, 1)
    };

    // Detect whether column 0 is an all-1.0 intercept to exclude it from joint slope Wald test
    let has_const_col0 = data.x.iter().step_by(k).all(|&v| (v - 1.0).abs() <= 1e-12);
    let wald_indices: Vec<usize> = if has_const_col0 && k > 1 {
        (1..k).collect()
    } else {
        (0..k).collect()
    };
    let (wald_chi2, wald_df, wald_pvalue) = wald_zero_test(&theta, &vce_matrix, &wald_indices)?;

    let _ = log_add_exp;
    Ok(ReResult {
        link: cfg.link,
        n_quad: cfg.n_quad,
        adaptive: cfg.adaptive,
        beta,
        ln_sigma_u,
        lnsig2u,
        sigma_u,
        rho,
        sigma_u_se,
        rho_se,
        params,
        vce_matrix,
        log_likelihood: ll,
        log_likelihood_pooled: pooled.log_likelihood,
        lr_rho_chi2,
        lr_rho_pvalue,
        wald_chi2,
        wald_df,
        wald_pvalue,
        n_obs: data.n_obs,
        n_panels: data.n_panels,
        iterations: iters,
        converged,
    })
}
