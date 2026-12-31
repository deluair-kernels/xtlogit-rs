//! Pure-Rust dense linear algebra, link functions, normal CDF/PDF/quantile,
//! chi-squared p-values, and Gauss-Hermite quadrature.

use std::f64::consts::{FRAC_2_SQRT_PI, PI, SQRT_2};

use crate::error::{Result, XtlogitError};

/// Binary response link family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkFamily {
    /// Canonical logistic link: `mu = 1 / (1 + exp(-eta))`, `sigma_e^2 = pi^2 / 3`.
    Logit,
    /// Gaussian probit link: `mu = Phi(eta)`, `sigma_e^2 = 1`.
    Probit,
    /// Complementary log-log link: `mu = 1 - exp(-exp(eta))`, `sigma_e^2 = pi^2 / 6`.
    CLogLog,
}

impl LinkFamily {
    /// Idiosyncratic error variance `sigma_e^2` in latent-index formulation.
    pub fn latent_error_variance(self) -> f64 {
        match self {
            Self::Logit => PI * PI / 3.0,
            Self::Probit => 1.0,
            Self::CLogLog => PI * PI / 6.0,
        }
    }
}

/// Standard normal density `phi(z)`.
#[inline]
pub fn norm_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.3989422804014327;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Accurate `erfc(x)` for `x >= 0` using rational Chebyshev approximation (Cody 1969),
/// accurate to ~1e-15 across all real arguments.
pub fn erfc_approx(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x > 0.0 {
            0.0
        } else {
            2.0
        };
    }
    if x < 0.0 {
        return 2.0 - erfc_approx(-x);
    }
    if x > 27.0 {
        return 0.0;
    }
    if x < 0.46875 {
        // Cody region 1: erf(x) = x * P(x^2) / Q(x^2), erfc(x) = 1 - erf(x)
        const P: [f64; 5] = [
            3.161_123_743_870_565_5,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_4e3,
            1.857_777_061_846_031_5e-1,
        ];
        const Q: [f64; 4] = [
            2.360_129_095_234_412_2e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
        ];
        let x2 = x * x;
        let num = (((P[4] * x2 + P[0]) * x2 + P[1]) * x2 + P[2]) * x2 + P[3];
        let den = (((x2 + Q[0]) * x2 + Q[1]) * x2 + Q[2]) * x2 + Q[3];
        return 1.0 - x * (num / den);
    }
    if x <= 4.0 {
        const P: [f64; 9] = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_377,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_7e3,
            2.051_078_377_826_071_6e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_3e-8,
        ];
        const Q: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_3e3,
            3.290_799_235_733_459_7e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_5e3,
        ];
        let mut num = P[8] * x + P[0];
        let mut den = x + Q[0];
        for i in 1..8 {
            num = num * x + P[i];
            den = den * x + Q[i];
        }
        return (-x * x).exp() * (num / den);
    }
    // x > 4.0: erfc(x) = exp(-x^2) / x * [1/sqrt(pi) - (1/x^2) * R(1/x^2)/S(1/x^2)]
    const P: [f64; 6] = [
        3.053_266_349_612_323_6e-1,
        3.603_448_999_498_044_5e-1,
        1.257_817_261_112_292_6e-1,
        1.608_378_514_874_227_5e-2,
        6.587_491_615_298_378e-4,
        1.631_538_713_730_209_7e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_4,
        5.279_051_029_514_285e-1,
        6.051_834_131_244_132e-2,
        2.335_204_976_268_691_8e-3,
    ];
    let z = 1.0 / (x * x);
    let mut num = P[5] * z + P[0];
    let mut den = z + Q[0];
    for i in 1..5 {
        num = num * z + P[i];
        den = den * z + Q[i];
    }
    let inv_sqrt_pi = 0.5 * FRAC_2_SQRT_PI;
    ((-x * x).exp() / x) * (inv_sqrt_pi - z * (num / den))
}

/// Standard normal CDF `Phi(z)` accurate to ~1e-15.
#[inline]
pub fn norm_cdf(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 - 0.5 * erfc_approx(z / SQRT_2)
    } else {
        0.5 * erfc_approx(-z / SQRT_2)
    }
}

/// Accurate `log(Phi(z))` immune to underflow in the far left tail (`z < -30`).
#[inline]
pub fn log_norm_cdf(z: f64) -> f64 {
    if z >= 0. {
        return (-norm_cdf(-z)).ln_1p();
    }
    if z >= -30. {
        return norm_cdf(z).ln();
    }
    let inv = 1. / (z * z);
    let corr =
        inv * (-1. + inv * (3. + inv * (-15. + inv * (105. + inv * (-945. + inv * 10395.)))));
    -0.5 * z * z - 0.5 * (2. * PI).ln() - (-z).ln() + corr.ln_1p()
}

/// Inverse standard normal CDF `Phi^{-1}(p)` using Acklam's rational approximation
/// refined by one Halley step to full IEEE-754 precision.
pub fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -39.696_830_286_653_76,
        220.946_098_424_520_5,
        -275.928_510_446_968_7,
        138.357_751_867_269,
        -30.664_798_066_147_16,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838e0,
        -2.549732539343734e0,
        4.374664141464968e0,
        2.938163982698783e0,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996e0,
        3.754408661907416e0,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // One Halley refinement step
    let err = norm_cdf(x) - p;
    let u = err / norm_pdf(x).max(1e-300);
    x -= u / (1.0 + 0.5 * x * u);
    x
}

/// Logistic sigmoid `1 / (1 + exp(-eta))`, overflow-safe.
#[inline]
pub fn sigmoid(eta: f64) -> f64 {
    if eta >= 0.0 {
        let e = (-eta).exp();
        1.0 / (1.0 + e)
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable `log(1 + exp(x))`.
#[inline]
pub fn log1p_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Numerically stable `log(exp(a) + exp(b))`.
#[inline]
pub fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a >= b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// Evaluate binary log-likelihood contribution, mean `mu`, first derivative `dmu/deta`,
/// and second-derivative / IRLS quantities for a single observation `(y, eta)` under `link`.
///
/// Returns `(ll_i, mu, d_ll_deta, neg_d2_ll_deta2)`.
#[inline]
pub fn link_eval(y: f64, eta: f64, link: LinkFamily) -> (f64, f64, f64, f64) {
    match link {
        LinkFamily::Logit => {
            let mu = sigmoid(eta);
            let ll = y * eta - log1p_exp(eta);
            let g = y - mu;
            let h = mu * (1.0 - mu);
            (ll, mu, g, h)
        }
        LinkFamily::Probit => {
            let sign = if y == 1. { 1. } else { -1. };
            let z = sign * eta;
            let ll = log_norm_cdf(z);
            let (r, h) = if z >= -30. {
                let r = norm_pdf(z) / norm_cdf(z);
                (r, r * (r + z))
            } else {
                let t = -1. / z;
                let u = t * t;
                let tail = t * (1. + u * (-2. + u * (10. + u * (-74. + u * (706. - 8162. * u)))));
                (tail - z, (tail - z) * tail)
            };
            (ll, norm_cdf(eta), sign * r, h.max(1e-15))
        }
        LinkFamily::CLogLog => {
            let eta_c = eta.min(700.);
            let exp_eta = eta_c.exp();
            let q = (-exp_eta).exp(); // 1 - mu = exp(-exp(eta))
            let mu = (1.0 - q).clamp(1e-15, 1.0 - 1e-15);
            let ll = if y > 0.5 {
                if exp_eta < 1e-6 {
                    // log(1 - exp(-e)) = log(e) + log(1 - e/2 + e^2/6)
                    eta_c + (-0.5 * exp_eta + exp_eta * exp_eta / 6.0).ln_1p()
                } else {
                    (-(-exp_eta).exp_m1()).max(1e-300).ln()
                }
            } else {
                -exp_eta
            };
            // d ll / d eta:
            // y=0: -exp_eta
            // y=1: exp_eta * q / (1 - q)
            let g = if y > 0.5 {
                if exp_eta < 1e-6 {
                    1.0 - 0.5 * exp_eta + exp_eta * exp_eta / 12.0
                } else {
                    exp_eta * q / (-(-exp_eta).exp_m1()).max(1e-300)
                }
            } else {
                -exp_eta
            };
            // - d^2 ll / d eta^2:
            // y=0: exp_eta
            // y=1: -(exp_eta * q / (1-q) * (1 - exp_eta / (1 - q)))
            let h = if y > 0.5 {
                if exp_eta < 1e-6 {
                    0.5 * exp_eta
                } else {
                    let denom = (-(-exp_eta).exp_m1()).max(1e-300);
                    let r = exp_eta * q / denom;
                    -(r * (1.0 - exp_eta / denom))
                }
            } else {
                exp_eta
            };
            (ll, mu, g, h.max(1e-15))
        }
    }
}

/// Evaluate `mu = g^{-1}(eta)` and `dmu/deta` for GEE / GLM links.
#[inline]
pub fn link_mu_dmu(eta: f64, link: LinkFamily) -> (f64, f64) {
    match link {
        LinkFamily::Logit => {
            let mu = sigmoid(eta).clamp(1e-12, 1.0 - 1e-12);
            (mu, mu * (1.0 - mu))
        }
        LinkFamily::Probit => {
            let eta_c = eta.clamp(-30.0, 30.0);
            let mu = norm_cdf(eta_c).clamp(1e-12, 1.0 - 1e-12);
            let dmu = norm_pdf(eta_c).max(1e-15);
            (mu, dmu)
        }
        LinkFamily::CLogLog => {
            let eta_c = eta.min(700.);
            let exp_eta = eta_c.exp();
            let q = (-exp_eta).exp();
            let mu = (1.0 - q).clamp(1e-12, 1.0 - 1e-12);
            let dmu = (exp_eta * q).max(1e-15);
            (mu, dmu)
        }
    }
}

/// Compute `(nodes, normalized_weights)` for `n`-point Gauss-Hermite quadrature
/// integrating `E[f(Z)] = \int (1/sqrt(2*pi)) exp(-z^2/2) f(z) dz`.
///
/// Specifically, returns `(nodes_x, weights_w)` for the standard physicist's integral:
/// `\int_{-\infty}^{\infty} e^{-x^2} g(x) dx \approx \sum_{q=1}^n w_q g(x_q)`
/// where `\sum w_q = \sqrt{\pi}`.
/// Equivalently, normalized probability weights `prob_w_q = w_q / sqrt(pi)` sum to `1.0`,
/// and `u_q = sqrt(2) * x_q` is a `N(0, 1)` quadrature node.
pub fn gauss_hermite(n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 || n > 128 {
        return Err(XtlogitError::InvalidInput(format!(
            "quadrature points n={n} must be in 1..=128"
        )));
    }
    if n == 1 {
        return Ok((vec![0.0], vec![PI.sqrt()]));
    }
    // Symmetric Golub-Welsch Jacobi tridiagonal matrix or Newton-Raphson on orthonormal Hermite polynomials.
    // Using orthonormal Hermite polynomials psi_m(x):
    // psi_0(x) = pi^(-1/4), psi_{-1}(x) = 0,
    // psi_m(x) = x * sqrt(2/m) * psi_{m-1}(x) - sqrt((m-1)/m) * psi_{m-2}(x)
    // psi'_n(x) = sqrt(2*n) * psi_{n-1}(x)
    // Weight w_i = 1.0 / (n * psi_{n-1}(x_i)^2)
    let m = n.div_ceil(2);
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let pim4 = PI.powf(-0.25);

    let mut x = 0.0_f64;
    for i in 0..m {
        // Classic Numerical Recipes initial guesses for positive roots descending
        if i == 0 {
            x = ((2 * n + 1) as f64).sqrt() - 1.85575 * ((2 * n + 1) as f64).powf(-1.0 / 6.0);
        } else if i == 1 {
            x -= 1.14 * (n as f64).powf(0.426) / x;
        } else if i == 2 {
            x = 1.86 * x - 0.86 * nodes[n - 1];
        } else if i == 3 {
            x = 1.91 * x - 0.91 * nodes[n - 2];
        } else {
            x = 2.0 * x - nodes[n - i + 1];
        }

        let mut p1 = pim4;
        for _ in 0..25 {
            p1 = pim4;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                let jf = j as f64;
                p1 = x * (2.0 / jf).sqrt() * p2 - ((jf - 1.0) / jf).sqrt() * p3;
            }
            let pp = (2.0 * (n as f64)).sqrt() * p2;
            let dx = p1 / pp;
            x -= dx;
            if dx.abs() <= 1e-15 * (1.0 + x.abs()) {
                break;
            }
        }
        // Re-evaluate psi_{n-1} at converged root
        let mut q1 = pim4;
        let mut q2 = 0.0;
        for j in 1..=n {
            let q3 = q2;
            q2 = q1;
            let jf = j as f64;
            q1 = x * (2.0 / jf).sqrt() * q2 - ((jf - 1.0) / jf).sqrt() * q3;
        }
        let _ = q1;
        let _ = p1;
        let pp = (2.0 * (n as f64)).sqrt() * q2;
        let w = 2.0 / (pp * pp);

        let hi = n - 1 - i;
        let lo = i;
        if hi == lo {
            nodes[lo] = 0.0;
            weights[lo] = w;
        } else {
            nodes[hi] = x;
            nodes[lo] = -x;
            weights[hi] = w;
            weights[lo] = w;
        }
    }
    Ok((nodes, weights))
}

/// Upper-tail chi-squared p-value `P(chi^2_df >= stat)` for integer `df >= 1`.
pub fn chi2_sf(stat: f64, df: usize) -> f64 {
    if df == 0 || !stat.is_finite() {
        return f64::NAN;
    }
    if stat <= 0.0 {
        return 1.0;
    }
    let a = 0.5 * (df as f64);
    let x = 0.5 * stat;
    regularized_gamma_q(a, x)
}

fn log_gamma(z: f64) -> f64 {
    // Lanczos approximation (g=7, 9 coeffs)
    const C: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().ln() - log_gamma(1.0 - z);
    }
    let z1 = z - 1.0;
    let mut x = C[0];
    for (i, &c) in C.iter().enumerate().skip(1) {
        x += c / (z1 + i as f64);
    }
    let t = z1 + 7.5;
    0.5 * (2.0 * PI).ln() + (z1 + 0.5) * t.ln() - t + x.ln()
}

fn regularized_gamma_q(a: f64, x: f64) -> f64 {
    if x < a + 1.0 {
        // Series for P(a, x), return 1 - P
        let gln = log_gamma(a);
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..500 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - gln).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Continued fraction for Q(a, x)
        let gln = log_gamma(a);
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-300;
        let mut d = 1.0 / b.max(1e-300);
        let mut h = d;
        for i in 1..=500 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = b + an / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0)
    }
}

/// Solve `A x = b` where `A` is `n x n` row-major, via Gaussian elimination with partial pivoting.
pub fn solve_linear_system(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n || b.len() != n {
        return Err(XtlogitError::InvalidInput(
            "linear system dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = mat[col * n + col].abs();
        for row in (col + 1)..n {
            let v = mat[row * n + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = row;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1e-14 {
            return Err(XtlogitError::SingularMatrix(format!(
                "singular matrix at pivot column {col} (max |pivot|={piv_val:.3e})"
            )));
        }
        if piv_row != col {
            for k in col..n {
                mat.swap(col * n + k, piv_row * n + k);
            }
            rhs.swap(col, piv_row);
        }
        let inv_diag = 1.0 / mat[col * n + col];
        for row in (col + 1)..n {
            let factor = mat[row * n + col] * inv_diag;
            if factor == 0.0 {
                continue;
            }
            mat[row * n + col] = 0.0;
            for k in (col + 1)..n {
                mat[row * n + k] -= factor * mat[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for k in (i + 1)..n {
            sum -= mat[i * n + k] * x[k];
        }
        x[i] = sum / mat[i * n + i];
    }
    Ok(x)
}

/// Invert an `n x n` row-major matrix via Gauss-Jordan with partial pivoting.
pub fn invert_matrix(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(XtlogitError::InvalidInput(
            "matrix inversion dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut aug = vec![0.0; n * 2 * n];
    let stride = 2 * n;
    for r in 0..n {
        aug[r * stride..r * stride + n].copy_from_slice(&a[r * n..(r + 1) * n]);
        aug[r * stride + n + r] = 1.0;
    }

    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = aug[col * stride + col].abs();
        for row in (col + 1)..n {
            let v = aug[row * stride + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = row;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1e-14 {
            return Err(XtlogitError::SingularMatrix(format!(
                "singular matrix at inverse column {col} (max |pivot|={piv_val:.3e})"
            )));
        }
        if piv_row != col {
            for k in 0..stride {
                aug.swap(col * stride + k, piv_row * stride + k);
            }
        }
        let inv_diag = 1.0 / aug[col * stride + col];
        for k in 0..stride {
            aug[col * stride + k] *= inv_diag;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row * stride + col];
            if factor == 0.0 {
                continue;
            }
            for k in 0..stride {
                aug[row * stride + k] -= factor * aug[col * stride + k];
            }
        }
    }

    let mut inv = vec![0.0; n * n];
    for r in 0..n {
        inv[r * n..(r + 1) * n].copy_from_slice(&aug[r * stride + n..r * stride + stride]);
    }
    Ok(inv)
}

/// Matrix product `C = A * B` for `A` (`m x k`), `B` (`k x n`), row-major.
pub fn mat_mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            if aip == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += aip * b[p * n + j];
            }
        }
    }
    out
}

/// Sandwich covariance `B * M * B` for symmetric `B` and `M` (`n x n`).
pub fn sandwich(bread: &[f64], meat: &[f64], n: usize) -> Vec<f64> {
    let bm = mat_mul(bread, meat, n, n, n);
    let mut v = mat_mul(&bm, bread, n, n, n);
    // Symmetrize
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (v[i * n + j] + v[j * n + i]);
            v[i * n + j] = avg;
            v[j * n + i] = avg;
        }
    }
    v
}

/// Dot product of two equal-length slices.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Maximum absolute value in a slice.
#[inline]
pub fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// Column-pivoted modified Gram-Schmidt QR with reorthogonalization.
/// Returns independent columns in input order, using a relative rank threshold.
pub fn pivoted_rank(mut columns: Vec<Vec<f64>>) -> Result<Vec<usize>> {
    let n = columns.first().map_or(0, Vec::len);
    let k = columns.len();
    if columns.iter().any(|col| col.len() != n) {
        return Err(XtlogitError::InvalidInput("unequal column lengths".into()));
    }
    let mut order: Vec<_> = (0..k).collect();
    let mut norms: Vec<_> = columns.iter().map(|c| dot(c, c)).collect();
    if norms.iter().any(|v| !v.is_finite()) {
        return Err(XtlogitError::NonFiniteData(
            "QR norm overflow, rescale X".into(),
        ));
    }
    let cutoff =
        norms.iter().copied().fold(0., f64::max) * (f64::EPSILON * n.max(k) as f64).powi(2);
    for j in 0..k {
        let mut p = j;
        for c in j + 1..k {
            if norms[c] > norms[p] {
                p = c
            }
        }
        if norms[p] <= cutoff {
            order.truncate(j);
            break;
        }
        columns.swap(p, j);
        order.swap(p, j);
        norms.swap(p, j);
        let (basis, rest) = columns.split_at_mut(j + 1);
        let q = &mut basis[j];
        let scale = norms[j].sqrt().recip();
        for x in q.iter_mut() {
            *x *= scale
        }
        for (c, norm) in rest.iter_mut().zip(&mut norms[j + 1..]) {
            for _ in 0..2 {
                let proj = dot(q, c);
                for (v, &u) in c.iter_mut().zip(q.iter()) {
                    *v -= proj * u
                }
            }
            *norm = dot(c, c);
        }
    }
    order.sort_unstable();
    Ok(order)
}
