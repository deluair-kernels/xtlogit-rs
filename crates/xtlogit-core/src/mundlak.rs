//! Mundlak (1978) and Chamberlain (1980) Correlated Random Effects (CRE)
//! binary panel models (`xtlogit` / `xtprobit` / `xtcloglog` with cluster means
//! or Chamberlain period-specific projections + Hausman-Mundlak Wald test).

use std::collections::BTreeSet;

use crate::error::{Result, XtlogitError};
use crate::linalg::LinkFamily;
use crate::panel::{wald_zero_test, PanelBinaryData, VceKind};
use crate::re_quad::{fit_re_panel, ReConfig, ReResult};

/// Correlated Random Effects parameterization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CreMode {
    /// Mundlak (1978): augment `X_{it}` with panel cluster means `\bar{X}_i`
    /// for all time-varying covariates. Slope `beta` is the within effect and
    /// `gamma` is the contextual effect (`beta_between - beta_within`).
    MundlakMeans,
    /// Chamberlain (1980): augment `X_{it}` with leads/lags (`X_{i,1}, ..., X_{i,T}`)
    /// for all time-varying covariates across unique panel time periods.
    ChamberlainProjection,
}

/// Configuration for Mundlak-Chamberlain Correlated Random Effects estimation.
#[derive(Debug, Clone)]
pub struct CreConfig {
    /// CRE augmentation mode (`MundlakMeans` or `ChamberlainProjection`).
    pub mode: CreMode,
    /// Underlying random-effects quadrature configuration.
    pub re: ReConfig,
}

impl Default for CreConfig {
    fn default() -> Self {
        Self {
            mode: CreMode::MundlakMeans,
            re: ReConfig {
                link: LinkFamily::Logit,
                n_quad: 24,
                adaptive: true,
                vce: VceKind::Oim,
                max_iter: 200,
                tol: 1e-9,
            },
        }
    }
}

/// Result of Mundlak-Chamberlain Correlated Random Effects estimation.
#[derive(Debug, Clone)]
pub struct CreResult {
    /// CRE mode used.
    pub mode: CreMode,
    /// Underlying fitted RE model on the augmented design matrix.
    pub re_result: ReResult,
    /// Original covariate indices that exhibited within-panel variation and were augmented.
    pub time_varying_cols: Vec<usize>,
    /// Within-effect coefficients (corresponding to original `X` columns).
    pub beta_within: Vec<f64>,
    /// Contextual / correlated-effect coefficients `gamma` (for augmented cluster means / projections).
    pub gamma_contextual: Vec<f64>,
    /// Between-effect coefficients `beta_within[col] + gamma[k]` (populated in `MundlakMeans` mode).
    pub beta_between: Vec<f64>,
    /// Mundlak-Hausman joint Wald chi-squared statistic for `H0: gamma = 0`.
    pub mundlak_wald_chi2: f64,
    /// Degrees of freedom for the Mundlak-Hausman Wald test.
    pub mundlak_wald_df: usize,
    /// P-value for `H0: gamma = 0` (rejecting standard uncorrelated RE when small).
    pub mundlak_wald_pvalue: f64,
}

/// Fit Mundlak (1978) or Chamberlain (1980) Correlated Random Effects binary panel model.
pub fn fit_cre_panel(data: &PanelBinaryData, cfg: &CreConfig) -> Result<CreResult> {
    let k = data.k_covs;

    // Identify covariates with genuine within-panel variation (skip intercept & time-invariant cols)
    let mut time_varying_cols = Vec::new();
    for j in 0..k {
        let mut max_within_dev = 0.0_f64;
        for g in 0..data.n_panels {
            let range = data.panel_range(g);
            let t_len = range.len() as f64;
            let mean: f64 = range.clone().map(|r| data.x[r * k + j]).sum::<f64>() / t_len;
            for r in range {
                max_within_dev = max_within_dev.max((data.x[r * k + j] - mean).abs());
            }
        }
        if max_within_dev > 1e-10 {
            time_varying_cols.push(j);
        }
    }

    if time_varying_cols.is_empty() {
        return Err(XtlogitError::EmptyEffectiveSample(
            "no time-varying covariates available for Mundlak-Chamberlain CRE".to_string(),
        ));
    }

    let (aug_x, aug_names, n_aug_cols) = match cfg.mode {
        CreMode::MundlakMeans => {
            let m = time_varying_cols.len();
            let k_aug = k + m;
            let mut ax = vec![0.0; data.n_obs * k_aug];
            for g in 0..data.n_panels {
                let range = data.panel_range(g);
                let t_len = range.len() as f64;
                let mut means = vec![0.0; m];
                for (idx, &col) in time_varying_cols.iter().enumerate() {
                    means[idx] = range.clone().map(|r| data.x[r * k + col]).sum::<f64>() / t_len;
                }
                for r in range {
                    ax[r * k_aug..r * k_aug + k].copy_from_slice(&data.x[r * k..(r + 1) * k]);
                    ax[r * k_aug + k..r * k_aug + k_aug].copy_from_slice(&means);
                }
            }
            let mut names = data.col_names.clone();
            for &col in &time_varying_cols {
                names.push(format!("mean_{}", data.col_names[col]));
            }
            (ax, names, m)
        }
        CreMode::ChamberlainProjection => {
            let unique_times: Vec<u64> = data
                .time_ids
                .iter()
                .copied()
                .collect::<BTreeSet<u64>>()
                .into_iter()
                .collect();
            let t_periods = unique_times.len();
            if !(2..=24).contains(&t_periods) {
                return Err(XtlogitError::InvalidInput(format!(
                    "Chamberlain period projection requires 2..=24 distinct time periods (found {t_periods})"
                )));
            }
            let m = time_varying_cols.len() * t_periods;
            let k_aug = k + m;
            let mut ax = vec![0.0; data.n_obs * k_aug];
            // Fill panel period values (or panel mean fallback if a period is missing in an unbalanced panel)
            for g in 0..data.n_panels {
                let range = data.panel_range(g);
                let t_len = range.len() as f64;
                let mut proj = vec![0.0; m];
                for (c_idx, &col) in time_varying_cols.iter().enumerate() {
                    let p_mean: f64 =
                        range.clone().map(|r| data.x[r * k + col]).sum::<f64>() / t_len;
                    for (t_idx, &t_val) in unique_times.iter().enumerate() {
                        let found = range
                            .clone()
                            .find(|&r| data.time_ids[r] == t_val)
                            .map(|r| data.x[r * k + col]);
                        proj[c_idx * t_periods + t_idx] = found.unwrap_or(p_mean);
                    }
                }
                for r in range {
                    ax[r * k_aug..r * k_aug + k].copy_from_slice(&data.x[r * k..(r + 1) * k]);
                    ax[r * k_aug + k..r * k_aug + k_aug].copy_from_slice(&proj);
                }
            }
            let mut names = data.col_names.clone();
            for &col in &time_varying_cols {
                for &t_val in &unique_times {
                    names.push(format!("{}_t{}", data.col_names[col], t_val));
                }
            }
            (ax, names, m)
        }
    };

    let k_aug = k + n_aug_cols;
    // Build PanelBinaryData directly preserving sorted order
    let mut raw_panel_ids = vec![0_u64; data.n_obs];
    let mut raw_cluster_ids = vec![0_u64; data.n_obs];
    for g in 0..data.n_panels {
        let range = data.panel_range(g);
        let pid = data.panel_ids[g];
        for r in range {
            raw_panel_ids[r] = pid;
            raw_cluster_ids[r] = data.cluster_ids[r] as u64;
        }
    }
    let aug_data = PanelBinaryData::new(
        &aug_x,
        &data.y,
        &raw_panel_ids,
        &data.time_ids,
        data.n_obs,
        k_aug,
        Some(&raw_cluster_ids),
        Some(aug_names),
    )?;

    let re_result = fit_re_panel(&aug_data, &cfg.re)?;
    let beta_within = re_result.beta[0..k].to_vec();
    let gamma_contextual = re_result.beta[k..k_aug].to_vec();
    let beta_between = if cfg.mode == CreMode::MundlakMeans {
        time_varying_cols
            .iter()
            .enumerate()
            .map(|(i, &col)| beta_within[col] + gamma_contextual[i])
            .collect()
    } else {
        Vec::new()
    };

    let gamma_indices: Vec<usize> = (k..k_aug).collect();
    let mut theta_full = re_result.beta.clone();
    theta_full.push(re_result.ln_sigma_u);
    let (mundlak_wald_chi2, mundlak_wald_df, mundlak_wald_pvalue) =
        wald_zero_test(&theta_full, &re_result.vce_matrix, &gamma_indices)?;

    Ok(CreResult {
        mode: cfg.mode,
        re_result,
        time_varying_cols,
        beta_within,
        gamma_contextual,
        beta_between,
        mundlak_wald_chi2,
        mundlak_wald_df,
        mundlak_wald_pvalue,
    })
}
