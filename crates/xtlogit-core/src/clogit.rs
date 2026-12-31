//! Chamberlain (1980) Conditional Fixed-Effects Logit (`xtlogit, fe` / `clogit`)
//! via log-space Krailo-Pike / Howard recursive elementary symmetric polynomials.
//!
//! Rolling log masses and conditional moments require O(min(s,T-s) K²) storage.

use crate::error::{Result, XtlogitError};
use crate::linalg::{chi2_sf, dot, invert_matrix, max_abs, pivoted_rank, solve_linear_system};
use crate::panel::{summarize_params, wald_zero_test, CoefRow, PanelBinaryData, VceKind};

/// Configuration for Chamberlain conditional fixed-effects logit.
#[derive(Debug, Clone)]
pub struct ClogitConfig {
    /// Covariance estimator for conditional likelihood scores.
    pub vce: VceKind,
    /// Maximum Newton-Raphson iterations.
    pub max_iter: usize,
    /// Convergence tolerance on gradient sup-norm and step norm.
    pub tol: f64,
    /// Automatically omit dependent columns of the within-panel design.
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
    /// Indices of dependent within-panel covariates omitted.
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

/// Conditional log likelihood, score and optional observed information.
/// The state at degree s stores log mass and the mean and covariance of
/// the selected covariate sum. Descending updates preserve the previous row.
pub fn clogit_panel_eval(
    x_panel: &[f64],
    y_panel: &[f64],
    t_len: usize,
    k_covs: usize,
    k_sum: usize,
    beta: &[f64],
    compute_hessian: bool,
) -> (f64, Vec<f64>, Vec<f64>) {
    let mut work = Moments::default();
    let ll = work.eval(
        x_panel,
        &y_panel[..t_len],
        k_sum,
        &beta[..k_covs],
        compute_hessian,
    );
    (ll, work.score, work.info)
}

#[derive(Default)]
struct Moments {
    log_mass: Vec<f64>,
    mean: Vec<f64>,
    cov: Vec<f64>,
    delta: Vec<f64>,
    score: Vec<f64>,
    info: Vec<f64>,
}
impl Moments {
    // With T <= 16, |eta| <= 20 and degree <= 8 all masses lie between
    // exp(-160) and 2^16 exp(160). Only this bounded path uses ordinary masses.
    fn short<const K: usize>(
        &mut self,
        x: &[f64],
        y: &[f64],
        count: usize,
        b: &[f64],
    ) -> Option<f64> {
        let m = count.min(y.len() - count);
        let sign = if m == count { 1. } else { -1. };
        let mut mass = [0.; 9];
        mass[0] = 1.;
        let mut means = [[0.; K]; 9];
        let mut cov = [[[0.; K]; K]; 9];
        let mut obs = 0.;
        self.score.resize(K, 0.);
        self.score.fill(0.);
        for (i, (&out, row)) in y.iter().zip(x.as_chunks::<K>().0).enumerate() {
            let eta = sign * dot(row, b);
            if eta.abs() > 20. {
                return None;
            }
            let w = eta.exp();
            if (out > 0.5) == (sign > 0.) {
                obs += eta;
                for j in 0..K {
                    self.score[j] += sign * row[j]
                }
            }
            for s in (1..=m.min(i + 1)).rev() {
                let inc = w * mass[s - 1];
                let total = mass[s] + inc;
                let inv = total.recip();
                let p = inc * inv;
                let q = mass[s] * inv;
                mass[s] = total;
                let mut diff = [0.; K];
                for r in 0..K {
                    let u = means[s - 1][r] + sign * row[r];
                    diff[r] = u - means[s][r];
                    means[s][r] = q * means[s][r] + p * u;
                    for c in 0..=r {
                        cov[s][r][c] =
                            q * cov[s][r][c] + p * cov[s - 1][r][c] + p * q * diff[r] * diff[c];
                    }
                }
            }
        }
        self.info.resize(K * K, 0.);
        for r in 0..K {
            self.score[r] -= means[m][r];
            for c in 0..=r {
                self.info[r * K + c] = cov[m][r][c];
                self.info[c * K + r] = cov[m][r][c];
            }
        }
        Some(obs - mass[m].ln())
    }

    fn eval(&mut self, x: &[f64], y: &[f64], count: usize, b: &[f64], hess: bool) -> f64 {
        if hess && y.len() <= 16 {
            let fast = match b.len() {
                1 => self.short::<1>(x, y, count, b),
                2 => self.short::<2>(x, y, count, b),
                3 => self.short::<3>(x, y, count, b),
                4 => self.short::<4>(x, y, count, b),
                _ => None,
            };
            if let Some(ll) = fast {
                return ll;
            }
        }
        match b.len() {
            1 => self.update(x, y, count, b, hess, 1),
            2 => self.update(x, y, count, b, hess, 2),
            3 => self.update(x, y, count, b, hess, 3),
            4 => self.update(x, y, count, b, hess, 4),
            k => self.update(x, y, count, b, hess, k),
        }
    }
    #[inline(always)]
    fn update(
        &mut self,
        x: &[f64],
        y: &[f64],
        count: usize,
        b: &[f64],
        hess: bool,
        k: usize,
    ) -> f64 {
        // Complementing y and negating X leaves the conditional probability unchanged.
        let m = count.min(y.len() - count);
        let sign = if m == count { 1. } else { -1. };
        let kk = k * k;
        self.log_mass.resize(m + 1, 0.);
        self.mean.resize((m + 1) * k, 0.);
        self.delta.resize(k, 0.);
        self.score.resize(k, 0.);
        self.score.fill(0.);
        if hess {
            self.cov.resize((m + 1) * kk, 0.);
            self.info.resize(kk, 0.)
        }
        let mut obs = 0.;
        for (i, (&out, row)) in y.iter().zip(x.chunks_exact(k)).enumerate() {
            let eta = sign * dot(row, b);
            if (out > 0.5) == (sign > 0.) {
                obs += eta;
                for j in 0..k {
                    self.score[j] += sign * row[j]
                }
            }
            for s in (1..=m.min(i + 1)).rev() {
                let incl = self.log_mass[s - 1] + eta;
                let (p, q) = if s > i {
                    self.log_mass[s] = incl;
                    (1., 0.)
                } else {
                    let excl = self.log_mass[s];
                    let z = (-(incl - excl).abs()).exp();
                    self.log_mass[s] = incl.max(excl) + z.ln_1p();
                    let w = 1. / (1. + z);
                    if incl >= excl {
                        (w, z * w)
                    } else {
                        (z * w, w)
                    }
                };
                let a = s * k;
                for j in 0..k {
                    let prev = self.mean[a - k + j] + sign * row[j];
                    let old = self.mean[a + j];
                    self.delta[j] = prev - old;
                    self.mean[a + j] = p * prev + q * old;
                }
                if hess {
                    // Total covariance includes the between-branch outer product.
                    for r in 0..k {
                        let d = p * q * self.delta[r];
                        for c in 0..=r {
                            let pos = s * kk + r * k + c;
                            self.cov[pos] =
                                q * self.cov[pos] + p * self.cov[pos - kk] + d * self.delta[c];
                        }
                    }
                }
            }
        }
        for r in 0..k {
            self.score[r] -= self.mean[m * k + r];
            if hess {
                for c in 0..=r {
                    let v = self.cov[m * kk + r * k + c];
                    self.info[r * k + c] = v;
                    self.info[c * k + r] = v;
                }
            }
        }
        obs - self.log_mass[m]
    }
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

    // Difference against the first row of each stratum to remove nuisance levels.
    let mut columns = vec![Vec::with_capacity(n_obs_used); data.k_covs];
    for (_, range, _) in &active_panels {
        for (j, col) in columns.iter_mut().enumerate() {
            let base = data.x[range.start * data.k_covs + j];
            col.extend(range.clone().map(|r| data.x[r * data.k_covs + j] - base));
        }
    }
    let kept_cols = pivoted_rank(columns)?;
    let dropped_cols: Vec<_> = (0..data.k_covs)
        .filter(|j| !kept_cols.contains(j))
        .collect();
    if !cfg.drop_time_invariant && !dropped_cols.is_empty() {
        return Err(XtlogitError::SingularMatrix(format!(
            "dependent within-panel columns {dropped_cols:?}"
        )));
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
    for &(_, ref range, k_sum) in &active_panels {
        let t_len = range.len();
        for r in range.clone() {
            for &j in &kept_cols {
                packed_x.push(data.x[r * data.k_covs + j] - data.x[range.start * data.k_covs + j]);
            }
            packed_y.push(data.y[r]);
        }
        packed_ranges.push((off, t_len, k_sum));
        packed_clusters.push(data.cluster_ids[range.start]);

        off += t_len;
    }

    let block = |ranges: &[(usize, usize, usize)], beta: &[f64], need_scores: bool| {
        let mut ll = 0.;
        let mut grad = vec![0.; k_kept];
        let mut hess = vec![0.; k_kept * k_kept];
        let mut scores = Vec::new();
        let mut infos = Vec::new();
        let mut scratch = Moments::default();
        let mut compensation = 0.;
        for &(start, t, count) in ranges {
            let end = start + t;
            let value = scratch.eval(
                &packed_x[start * k_kept..end * k_kept],
                &packed_y[start..end],
                count,
                beta,
                true,
            );
            let y = value - compensation;
            let next = ll + y;
            compensation = (next - ll) - y;
            ll = next;
            for (v, x) in grad.iter_mut().zip(&scratch.score) {
                *v += x
            }
            for (v, x) in hess.iter_mut().zip(&scratch.info) {
                *v += x
            }
            if need_scores {
                scores.push(scratch.score.clone());
                if cfg.vce.leverage() {
                    infos.push(scratch.info.clone())
                }
            }
        }
        (ll, grad, hess, scores, infos)
    };

    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let limit = std::env::var("XTLOGIT_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(available);
    let workers = limit
        .min(available)
        .min(packed_ranges.len() / 850)
        .clamp(1, 8);
    let eval_all = |beta: &[f64], need_scores: bool| {
        if workers == 1 {
            return block(&packed_ranges, beta, need_scores);
        }
        std::thread::scope(|scope| {
            let mut chunks = packed_ranges.chunks(packed_ranges.len().div_ceil(workers));
            let first = chunks.next().unwrap_or_default();
            let handles: Vec<_> = chunks
                .map(|chunk| scope.spawn(move || block(chunk, beta, need_scores)))
                .collect();
            let (mut ll, mut grad, mut hess, mut scores, mut infos) =
                block(first, beta, need_scores);
            for handle in handles {
                let (part, g, h, s, i) = handle
                    .join()
                    .unwrap_or_else(|err| std::panic::resume_unwind(err));
                ll += part;
                for (v, x) in grad.iter_mut().zip(g) {
                    *v += x
                }
                for (v, x) in hess.iter_mut().zip(h) {
                    *v += x
                }
                scores.extend(s);
                infos.extend(i);
            }
            (ll, grad, hess, scores, infos)
        })
    };

    let mut beta = vec![0.0; k_kept];
    let (ll_null, mut grad, mut neg_hess, _, _) = eval_all(&beta, false);
    let mut ll = ll_null;
    let mut converged = max_abs(&grad) <= cfg.tol;
    let mut iters = 0_usize;

    while !converged && iters < cfg.max_iter {
        iters += 1;
        let step = solve_linear_system(&neg_hess, &grad, k_kept)?;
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
            let (cand_ll, g, h, _, _) = eval_all(&next_beta, false);
            if cand_ll.is_finite()
                && cand_ll >= ll + 1e-4 * alpha * slope - 8. * f64::EPSILON * ll.abs()
            {
                grad = g;
                neg_hess = h;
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

        let step_norm = alpha * max_abs(&step);
        if max_abs(&step) <= cfg.tol.sqrt()
            && (max_abs(&grad) <= cfg.tol || step_norm <= cfg.tol * 1e-2)
        {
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

    let bread = invert_matrix(&neg_hess, k_kept)?;
    let vce_matrix = if cfg.vce == VceKind::Oim {
        bread
    } else {
        let (_, _, _, scores, infos) = eval_all(&beta, true);
        crate::inference::covariance(cfg.vce, &bread, scores, infos, &packed_clusters, k_kept)?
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
