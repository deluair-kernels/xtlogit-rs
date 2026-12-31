//! Likelihood inference with panels as independent sampling units.
use crate::linalg::{invert_matrix, mat_mul, sandwich, solve_linear_system};
use crate::{Result, VceKind, XtlogitError};
use std::collections::BTreeMap;
use VceKind::*;

impl VceKind {
    pub(crate) fn leverage(self) -> bool {
        matches!(self, Hc2 | Hc3 | Crv2 | Crv3)
    }
    pub(crate) fn grouped(self) -> bool {
        matches!(self, Cluster | Crv2 | Crv3 | Bootstrap(_))
    }
}

fn outer(m: &mut [f64], a: &[f64], b: &[f64], scale: f64) {
    for (row, &v) in m.chunks_exact_mut(b.len()).zip(a) {
        for (dest, x) in row.iter_mut().zip(b) {
            *dest += scale * v * x
        }
    }
}

// Apply (I - H_g B)^(-1/2) or (I - H_g B)^(-1) to a score.
// For rank-one information this reduces to the usual scalar HC2/HC3.
fn adjust(score: &[f64], info: &[f64], bread: &[f64], half: bool) -> Result<Vec<f64>> {
    let k = score.len();
    let mut a = mat_mul(info, bread, k, k, k);
    for (i, v) in a.iter_mut().enumerate() {
        *v = f64::from(i % (k + 1) == 0) - *v
    }
    if !half {
        return solve_linear_system(&a, score, k);
    }
    // Newton iteration for the principal matrix square root starting at I.
    let mut root = vec![0.; k * k];
    for j in 0..k {
        root[j * k + j] = 1.
    }
    for _ in 0..40 {
        let next = mat_mul(&a, &invert_matrix(&root, k)?, k, k, k);
        let mut delta = 0.0_f64;
        for (v, w) in root.iter_mut().zip(next) {
            if !w.is_finite() {
                return Err(XtlogitError::SingularMatrix("nonfinite leverage".into()));
            }
            delta = delta.max((*v - w).abs());
            *v = 0.5 * (*v + w);
        }
        if delta < 1e-12 {
            return solve_linear_system(&root, score, k);
        }
    }
    Err(XtlogitError::SingularMatrix(
        "unstable leverage adjustment".into(),
    ))
}

pub(crate) fn covariance(
    kind: VceKind,
    bread: &[f64],
    mut scores: Vec<Vec<f64>>,
    mut infos: Vec<Vec<f64>>,
    clusters: &[usize],
    k: usize,
) -> Result<Vec<f64>> {
    if kind.grouped() {
        let mut groups = BTreeMap::new();
        for (i, &id) in clusters.iter().enumerate() {
            let (score, info) = groups
                .entry(id)
                .or_insert_with(|| (vec![0.; k], vec![0.; k * k]));
            for (dest, v) in score.iter_mut().zip(&scores[i]) {
                *dest += v
            }
            if kind.leverage() {
                for (dest, v) in info.iter_mut().zip(&infos[i]) {
                    *dest += v
                }
            }
        }
        (scores, infos) = groups.into_values().unzip();
    }
    let n = scores.len();
    if n < 2 {
        return Err(XtlogitError::InvalidInput(
            "need at least two independent score groups".into(),
        ));
    }
    let mut meat = vec![0.; k * k];
    let scale = if matches!(kind, Cluster | RobustHc1) {
        n as f64 / (n - 1) as f64
    } else {
        1.
    };
    for (i, s) in scores.iter().enumerate() {
        if kind.leverage() {
            let u = adjust(s, &infos[i], bread, matches!(kind, Hc2 | Crv2))?;
            outer(&mut meat, &u, &u, 1.);
        } else {
            outer(&mut meat, s, s, scale)
        }
    }
    match kind {
        Opg => return invert_matrix(&meat, k),
        Hac(lags) => {
            if lags >= n {
                return Err(XtlogitError::InvalidInput(
                    "HAC lag must be smaller than panel count".into(),
                ));
            }
            for l in 1..=lags {
                let w = 1. - l as f64 / (lags + 1) as f64;
                for (a, b) in scores[l..].iter().zip(&scores) {
                    outer(&mut meat, a, b, w);
                    outer(&mut meat, b, a, w);
                }
            }
        }
        Bootstrap(draws) => {
            if draws <= k {
                return Err(XtlogitError::InvalidInput(
                    "bootstrap draws must exceed parameter count".into(),
                ));
            }
            // Rademacher wild score bootstrap, fixed seed for reproducibility.
            let mut state = 0x517cc1b727220a95u64;
            let mut draw = vec![0.; k];
            let mut mean = vec![0.; k];
            meat.fill(0.);
            for _ in 0..draws {
                draw.fill(0.);
                for s in &scores {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let w = if state >> 63 == 0 { 1. } else { -1. };
                    for (v, x) in draw.iter_mut().zip(s) {
                        *v += w * x
                    }
                }
                for (v, x) in mean.iter_mut().zip(&draw) {
                    *v += x / draws as f64
                }
                outer(&mut meat, &draw, &draw, 1. / (draws - 1) as f64);
            }
            outer(
                &mut meat,
                &mean,
                &mean,
                -(draws as f64) / (draws - 1) as f64,
            );
        }
        _ => {}
    }
    Ok(sandwich(bread, &meat, k))
}
