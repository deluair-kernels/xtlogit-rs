//! `xtlogit-core`: Pure-Rust, zero-dependency binary panel econometrics.
//!
//! Panel binary-choice estimators:
//! - Chamberlain (1980) conditional fixed-effects logit (`xtlogit, fe` / `clogit`) via
//!   log-space Krailo-Pike / Howard recursive elementary symmetric polynomials;
//! - Butler-Moffitt & Rabe-Hesketh adaptive Gauss-Hermite quadrature random-effects
//!   models (`xtlogit, re`, `xtprobit, re`, `xtcloglog, re`) with quadrature log-likelihood,
//!   `rho`, and LR test vs pooled;
//! - Mundlak-Chamberlain correlated random effects (`CreMode::MundlakMeans`,
//!   `CreMode::ChamberlainProjection`);
//! - Liang-Zeger population-averaged GEE (`xtlogit, pa`, `xtprobit, pa`, `xtcloglog, pa`)
//!   with `Independent`, `Exchangeable`, `Ar1`, and `Unstructured` working correlations
//!   and sandwich VCE;
//! - Fernández-Val & Weidner (2016) analytical & split-panel jackknife bias-corrected
//!   multi-way HDFE binary choice (`2-way` and `M-way` FE).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bias_hdfe;
pub mod clogit;
pub mod error;
pub mod gee;
mod inference;
pub mod linalg;
pub mod mundlak;
pub mod panel;
pub mod re_quad;

pub use bias_hdfe::{
    fit_hdfe_panel, BiasCorrectionKind, HdfeConfig, HdfeResult, MultiWayBinaryData,
};
pub use clogit::{clogit_panel_eval, fit_clogit, ClogitConfig, ClogitResult};
pub use error::{Result, XtlogitError};
pub use gee::{fit_gee_panel, GeeConfig, GeeResult, WorkingCorrelation};
pub use linalg::{gauss_hermite, LinkFamily};
pub use mundlak::{fit_cre_panel, CreConfig, CreMode, CreResult};
pub use panel::{read_xtlogt01, BinaryFixture, CoefRow, PanelBinaryData, VceKind};
pub use re_quad::{fit_pooled_glm, fit_re_panel, PooledBinaryResult, ReConfig, ReResult};
