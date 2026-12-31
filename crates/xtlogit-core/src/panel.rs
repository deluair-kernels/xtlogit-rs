//! Panel binary dataset representation, validation, CSR panel indexing, and `XTLOGT01` binary I/O.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::{Result, XtlogitError};
use crate::linalg::{chi2_sf, norm_cdf};

/// Magic header bytes for the `XTLOGT01` binary fixture format.
pub const XTLOGT01_MAGIC: &[u8; 8] = b"XTLOGT01";

/// Variance-covariance estimator choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VceKind {
    /// Observed Information Matrix (`-H^{-1}`).
    Oim,
    /// Outer Product of Gradients (`(sum s_i s_i')^{-1}`).
    Opg,
    /// White/Huber heteroskedasticity-robust sandwich (`HC1` finite-sample adjustment).
    RobustHc1,
    /// Cluster-robust sandwich (`CRV1`, clustered by panel ID or supplied cluster ID).
    Cluster,
    /// Unscaled panel sandwich.
    Hc0,
    /// Panel information half-leverage correction.
    Hc2,
    /// Panel information full-leverage correction.
    Hc3,
    /// Cluster information half-leverage correction.
    Crv2,
    /// Cluster information full-leverage correction.
    Crv3,
    /// Bartlett HAC in ascending panel order, with specified maximum lag.
    Hac(usize),
    /// Rademacher wild cluster score bootstrap with specified draw count.
    Bootstrap(usize),
}

/// Per-parameter inference summary row.
#[derive(Debug, Clone, PartialEq)]
pub struct CoefRow {
    /// Zero-based parameter index.
    pub index: usize,
    /// Parameter name.
    pub name: String,
    /// Point estimate.
    pub estimate: f64,
    /// Standard error under the selected VCE.
    pub std_error: f64,
    /// Asymptotic z-statistic (`estimate / std_error`).
    pub z_stat: f64,
    /// Two-sided normal p-value.
    pub p_value: f64,
    /// Lower 95% confidence bound.
    pub ci_low: f64,
    /// Upper 95% confidence bound.
    pub ci_high: f64,
}

/// Build inference summary rows from estimates, variance matrix, and optional names.
pub fn summarize_params(estimates: &[f64], vce: &[f64], names: Option<&[String]>) -> Vec<CoefRow> {
    let p = estimates.len();
    let mut rows = Vec::with_capacity(p);
    for (j, &est) in estimates.iter().enumerate() {
        let var = vce.get(j * p + j).copied().unwrap_or(f64::NAN);
        let se = if var >= 0.0 && var.is_finite() {
            var.sqrt()
        } else {
            f64::NAN
        };
        let z = if se > 0.0 && se.is_finite() {
            est / se
        } else {
            f64::NAN
        };
        let pval = if z.is_finite() {
            2.0 * norm_cdf(-z.abs())
        } else {
            f64::NAN
        };
        let half = if se.is_finite() {
            1.959963984540054 * se
        } else {
            f64::NAN
        };
        let name = names
            .and_then(|ns| ns.get(j).cloned())
            .unwrap_or_else(|| format!("x{j}"));
        rows.push(CoefRow {
            index: j,
            name,
            estimate: est,
            std_error: se,
            z_stat: z,
            p_value: pval,
            ci_low: est - half,
            ci_high: est + half,
        });
    }
    rows
}

/// Compute joint Wald chi-squared test `beta[indices]' * V[indices, indices]^{-1} * beta[indices]`.
pub fn wald_zero_test(
    estimates: &[f64],
    vce: &[f64],
    indices: &[usize],
) -> Result<(f64, usize, f64)> {
    let m = indices.len();
    if m == 0 {
        return Ok((0.0, 0, 1.0));
    }
    let p = estimates.len();
    let mut sub_v = vec![0.0; m * m];
    let mut sub_b = vec![0.0; m];
    for (r, &ir) in indices.iter().enumerate() {
        if ir >= p || indices.iter().any(|&i| i >= p) || vce.len() != p * p {
            return Err(XtlogitError::InvalidInput(format!(
                "Wald index {ir} out of bounds for p={p}"
            )));
        }
        sub_b[r] = estimates[ir];
        for (c, &ic) in indices.iter().enumerate() {
            sub_v[r * m + c] = vce[ir * p + ic];
        }
    }
    let sol = crate::linalg::solve_linear_system(&sub_v, &sub_b, m)?;
    let stat: f64 = sub_b.iter().zip(sol.iter()).map(|(a, b)| a * b).sum();
    let stat = stat.max(0.0);
    let pval = chi2_sf(stat, m);
    Ok((stat, m, pval))
}

/// Validated panel binary-choice dataset stored contiguously by panel and sorted by time.
#[derive(Debug, Clone)]
pub struct PanelBinaryData {
    /// Total observations `N`.
    pub n_obs: usize,
    /// Number of covariates `K` per observation.
    pub k_covs: usize,
    /// Number of distinct panels `G`.
    pub n_panels: usize,
    /// Row-major `N x K` design matrix.
    pub x: Vec<f64>,
    /// Binary outcomes (`0.0` or `1.0`) of length `N`.
    pub y: Vec<f64>,
    /// CSR panel boundaries of length `G + 1` (`0..n_obs`).
    pub panel_offsets: Vec<usize>,
    /// Original panel identifier for each panel `0..G`.
    pub panel_ids: Vec<u64>,
    /// Integer time index for each observation `0..N`.
    pub time_ids: Vec<u64>,
    /// Optional cluster ID per observation (defaults to dense panel index `0..G`).
    pub cluster_ids: Vec<usize>,
    /// Optional covariate names.
    pub col_names: Vec<String>,
}

impl PanelBinaryData {
    /// Construct and validate a panel dataset from flat arrays, sorting observations
    /// stably by `(panel_id, time_id)` so every panel occupies a contiguous slice.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x: &[f64],
        y: &[f64],
        panel_ids: &[u64],
        time_ids: &[u64],
        n_obs: usize,
        k_covs: usize,
        cluster_ids: Option<&[u64]>,
        col_names: Option<Vec<String>>,
    ) -> Result<Self> {
        if n_obs == 0 || k_covs == 0 {
            return Err(XtlogitError::InvalidInput(
                "n_obs and k_covs must both be >= 1".to_string(),
            ));
        }
        if n_obs.checked_mul(k_covs).is_none() {
            return Err(XtlogitError::InvalidInput("design size overflow".into()));
        }
        if x.len() != n_obs * k_covs {
            return Err(XtlogitError::InvalidInput(format!(
                "x length {} != n_obs*k_covs ({})",
                x.len(),
                n_obs * k_covs
            )));
        }
        if y.len() != n_obs || panel_ids.len() != n_obs || time_ids.len() != n_obs {
            return Err(XtlogitError::InvalidInput(
                "y, panel_ids, and time_ids must all have length n_obs".to_string(),
            ));
        }
        if let Some(cids) = cluster_ids {
            if cids.len() != n_obs {
                return Err(XtlogitError::InvalidInput(
                    "cluster_ids length must match n_obs".to_string(),
                ));
            }
        }
        for (i, &val) in x.iter().enumerate() {
            if !val.is_finite() {
                return Err(XtlogitError::NonFiniteData(format!(
                    "non-finite value in X at flat index {i}"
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

        // Group and sort stably by (panel_id, time_id, original_row)
        let mut order: Vec<usize> = (0..n_obs).collect();
        order.sort_by_key(|&i| (panel_ids[i], time_ids[i], i));

        let mut sorted_x = vec![0.0; n_obs * k_covs];
        let mut sorted_y = vec![0.0; n_obs];
        let mut sorted_t = vec![0_u64; n_obs];
        let mut sorted_panels = Vec::new();
        let mut panel_offsets = vec![0_usize];

        let mut cluster_map: BTreeMap<u64, usize> = BTreeMap::new();
        let mut sorted_clusters = vec![0_usize; n_obs];

        for (new_idx, &old_idx) in order.iter().enumerate() {
            sorted_x[new_idx * k_covs..(new_idx + 1) * k_covs]
                .copy_from_slice(&x[old_idx * k_covs..(old_idx + 1) * k_covs]);
            sorted_y[new_idx] = y[old_idx];
            sorted_t[new_idx] = time_ids[old_idx];
            let pid = panel_ids[old_idx];
            if sorted_panels.last() != Some(&pid) {
                if !sorted_panels.is_empty() {
                    panel_offsets.push(new_idx);
                }
                sorted_panels.push(pid);
            }
            let raw_cid = cluster_ids.map_or(pid, |c| c[old_idx]);
            let next_c = cluster_map.len();
            let dense_c = *cluster_map.entry(raw_cid).or_insert(next_c);
            sorted_clusters[new_idx] = dense_c;
        }
        panel_offsets.push(n_obs);
        for w in panel_offsets.windows(2) {
            if sorted_clusters[w[0]..w[1]]
                .iter()
                .any(|&c| c != sorted_clusters[w[0]])
            {
                return Err(XtlogitError::InvalidInput(
                    "panel crosses cluster boundaries".into(),
                ));
            }
        }
        let n_panels = sorted_panels.len();

        let names = match col_names {
            Some(ns) => {
                if ns.len() != k_covs {
                    return Err(XtlogitError::InvalidInput(format!(
                        "col_names length {} != k_covs {}",
                        ns.len(),
                        k_covs
                    )));
                }
                ns
            }
            None => (0..k_covs).map(|j| format!("x{j}")).collect(),
        };

        Ok(Self {
            n_obs,
            k_covs,
            n_panels,
            x: sorted_x,
            y: sorted_y,
            panel_offsets,
            panel_ids: sorted_panels,
            time_ids: sorted_t,
            cluster_ids: sorted_clusters,
            col_names: names,
        })
    }

    /// Return the contiguous row range `start..end` for panel `g`.
    #[inline]
    pub fn panel_range(&self, g: usize) -> std::ops::Range<usize> {
        self.panel_offsets[g]..self.panel_offsets[g + 1]
    }

    /// Number of distinct clusters present.
    pub fn n_clusters(&self) -> usize {
        self.cluster_ids.iter().copied().max().map_or(0, |m| m + 1)
    }
}

/// Binary fixture header metadata from an `XTLOGT01` file.
#[derive(Debug, Clone)]
pub struct BinaryFixture {
    /// Model mode (`0 = RE Logit`, `1 = FE Clogit`, `2 = RE Probit`).
    pub model_mode: u64,
    /// Gauss-Hermite quadrature points `Q`.
    pub n_quad: usize,
    /// Maximum optimizer iterations.
    pub max_iter: usize,
    /// Gradient convergence tolerance.
    pub tol: f64,
    /// Loaded panel dataset.
    pub data: PanelBinaryData,
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| XtlogitError::Io("unexpected EOF reading u64".to_string()))?;
    let mut arr = [0_u8; 8];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
}

fn read_f64_le(buf: &[u8], off: usize) -> Result<f64> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| XtlogitError::Io("unexpected EOF reading f64".to_string()))?;
    let mut arr = [0_u8; 8];
    arr.copy_from_slice(slice);
    Ok(f64::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let slice = buf
        .get(off..off + 4)
        .ok_or_else(|| XtlogitError::Io("unexpected EOF reading u32".to_string()))?;
    let mut arr = [0_u8; 4];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

/// Read an `XTLOGT01` binary fixture file into a validated [`BinaryFixture`].
pub fn read_xtlogt01(path: &Path) -> Result<BinaryFixture> {
    let mut f = File::open(path)?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)?;
    if raw.len() < 64 {
        return Err(XtlogitError::Io(format!(
            "XTLOGT01 file too small: {} bytes",
            raw.len()
        )));
    }
    if &raw[0..8] != XTLOGT01_MAGIC {
        return Err(XtlogitError::Io(
            "invalid magic header (expected XTLOGT01)".to_string(),
        ));
    }
    let n_obs = read_u64_le(&raw, 8)? as usize;
    let k_covs = read_u64_le(&raw, 16)? as usize;
    let n_panels = read_u64_le(&raw, 24)? as usize;
    let n_quad = read_u64_le(&raw, 32)? as usize;
    let model_mode = read_u64_le(&raw, 40)?;
    let max_iter = read_u64_le(&raw, 48)? as usize;
    let tol = read_f64_le(&raw, 56)?;

    if n_obs == 0
        || k_covs == 0
        || n_panels == 0
        || n_quad == 0
        || max_iter == 0
        || !tol.is_finite()
        || tol <= 0.0
    {
        return Err(XtlogitError::InvalidInput(
            "XTLOGT01 requires n_obs, k_covs, n_panels, n_quad, max_iter >= 1 and finite tol > 0"
                .to_string(),
        ));
    }
    let expected_bytes = k_covs
        .checked_mul(8)
        .and_then(|v| v.checked_add(12))
        .and_then(|v| v.checked_mul(n_obs))
        .and_then(|v| v.checked_add(n_panels.checked_mul(8)?))
        .and_then(|v| v.checked_add(72))
        .ok_or_else(|| XtlogitError::Io("XTLOGT01 size overflow".to_string()))?;
    if raw.len() < expected_bytes {
        return Err(XtlogitError::Io(format!(
            "truncated XTLOGT01 file: got {} bytes, expected at least {}",
            raw.len(),
            expected_bytes
        )));
    }

    let mut off = 64;
    let mut x = Vec::with_capacity(n_obs * k_covs);
    for _ in 0..(n_obs * k_covs) {
        let v = read_f64_le(&raw, off)?;
        if !v.is_finite() {
            return Err(XtlogitError::NonFiniteData(
                "non-finite X entry in XTLOGT01".to_string(),
            ));
        }
        x.push(v);
        off += 8;
    }

    let mut y = Vec::with_capacity(n_obs);
    for _ in 0..n_obs {
        let v = read_f64_le(&raw, off)?;
        if !v.is_finite() || (v != 0.0 && v != 1.0) {
            return Err(XtlogitError::InvalidInput(format!(
                "non-binary y={v} in XTLOGT01"
            )));
        }
        y.push(v);
        off += 8;
    }

    let mut panel_offsets = Vec::with_capacity(n_panels + 1);
    for _ in 0..=n_panels {
        panel_offsets.push(read_u64_le(&raw, off)? as usize);
        off += 8;
    }
    if panel_offsets[0] != 0 || panel_offsets[n_panels] != n_obs {
        return Err(XtlogitError::InvalidInput(
            "invalid panel_offsets endpoints in XTLOGT01".to_string(),
        ));
    }
    for w in panel_offsets.windows(2) {
        if w[1] <= w[0] {
            return Err(XtlogitError::InvalidInput(
                "non-increasing panel_offsets in XTLOGT01".to_string(),
            ));
        }
    }

    let mut time_ids = Vec::with_capacity(n_obs);
    for _ in 0..n_obs {
        time_ids.push(read_u32_le(&raw, off)? as u64);
        off += 4;
    }

    let mut cluster_ids = vec![0_usize; n_obs];
    let mut panel_ids = Vec::with_capacity(n_panels);
    for g in 0..n_panels {
        panel_ids.push(g as u64);
        for c in &mut cluster_ids[panel_offsets[g]..panel_offsets[g + 1]] {
            *c = g;
        }
    }

    let col_names = (0..k_covs).map(|j| format!("x{j}")).collect();
    let data = PanelBinaryData {
        n_obs,
        k_covs,
        n_panels,
        x,
        y,
        panel_offsets,
        panel_ids,
        time_ids,
        cluster_ids,
        col_names,
    };

    Ok(BinaryFixture {
        model_mode,
        n_quad,
        max_iter,
        tol,
        data,
    })
}
