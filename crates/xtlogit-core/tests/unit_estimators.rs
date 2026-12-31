use xtlogit_core::{
    clogit_panel_eval, fit_clogit, fit_cre_panel, fit_gee_panel, fit_hdfe_panel, fit_re_panel,
    gauss_hermite, BiasCorrectionKind, ClogitConfig, CreConfig, CreMode, GeeConfig, HdfeConfig,
    LinkFamily, MultiWayBinaryData, PanelBinaryData, ReConfig, WorkingCorrelation,
};

fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 11) as f64) / ((1_u64 << 53) as f64);
    bits.clamp(1e-12, 1.0 - 1e-12)
}

fn lcg_normal(state: &mut u64) -> f64 {
    let u1 = lcg_next(state);
    let u2 = lcg_next(state);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[test]
fn gauss_hermite_exactness_and_orthogonality() {
    for &q in &[7_usize, 12, 21] {
        let (nodes, weights) = gauss_hermite(q).expect("quadrature");
        assert_eq!(nodes.len(), q);
        let sum_w: f64 = weights.iter().sum();
        assert!((sum_w - std::f64::consts::PI.sqrt()).abs() < 1e-13);

        // E[Z^4] for Z = sqrt(2)*X ~ N(0,1) should equal 3.0
        let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
        let ez4: f64 = nodes
            .iter()
            .zip(weights.iter())
            .map(|(&x, &w)| (w * inv_sqrt_pi) * (std::f64::consts::SQRT_2 * x).powi(4))
            .sum();
        assert!((ez4 - 3.0).abs() < 1e-12, "q={q}, ez4={ez4}");
    }
}

#[test]
fn clogit_large_t_no_overflow_and_exact_gradient_hessian() {
    // T = 40 with large eta values: naive exp(sum eta) would overflow, log-space Krailo-Pike must stay exact
    let mut seed = 123456789_u64;
    let t_len = 40_usize;
    let k_covs = 3_usize;
    let mut x = Vec::with_capacity(t_len * k_covs);
    let mut y = Vec::with_capacity(t_len);
    for t in 0..t_len {
        x.push(lcg_normal(&mut seed) + 0.3 * (t as f64 / 40.0));
        x.push(lcg_normal(&mut seed));
        x.push(if t % 3 == 0 { 1.0 } else { -0.5 });
        y.push(if t % 2 == 0 { 1.0 } else { 0.0 });
    }
    let beta = [2.5, -1.8, 0.9];
    let (ll, grad, hess) = clogit_panel_eval(&x, &y, t_len, k_covs, 20, &beta, true);
    assert!(ll.is_finite());

    // Central finite difference check on analytical gradient and analytical Hessian
    let eps = 3e-5;
    for j in 0..k_covs {
        let mut bp = beta;
        let mut bm = beta;
        bp[j] += eps;
        bm[j] -= eps;
        let (llp, gp, _) = clogit_panel_eval(&x, &y, t_len, k_covs, 20, &bp, false);
        let (llm, gm, _) = clogit_panel_eval(&x, &y, t_len, k_covs, 20, &bm, false);
        let fd_g = (llp - llm) / (2.0 * eps);
        assert!(
            (grad[j] - fd_g).abs() < 1e-8,
            "grad[{j}]={} fd={}",
            grad[j],
            fd_g
        );
        for r in 0..k_covs {
            let fd_h = -(gp[r] - gm[r]) / (2.0 * eps);
            assert!(
                (hess[r * k_covs + j] - fd_h).abs() < 5e-8,
                "hess[{r},{j}]={} fd={}",
                hess[r * k_covs + j],
                fd_h
            );
        }
    }
}

#[test]
fn end_to_end_fe_re_cre_pa_hdfe_consistency() {
    let mut seed = 42_u64;
    let n_panels = 180_usize;
    let t_len = 8_usize;
    let n_obs = n_panels * t_len;
    let k_covs = 3_usize; // intercept + x1 + x2

    let mut x = Vec::with_capacity(n_obs * k_covs);
    let mut y = Vec::with_capacity(n_obs);
    let mut pids = Vec::with_capacity(n_obs);
    let mut tids = Vec::with_capacity(n_obs);

    for g in 0..n_panels {
        let u_g = 0.8 * lcg_normal(&mut seed);
        for t in 0..t_len {
            let x1 = 0.4 * u_g + lcg_normal(&mut seed);
            let x2 = lcg_normal(&mut seed);
            let eta = -0.3 + 1.1 * x1 - 0.7 * x2 + u_g;
            let p = 1.0 / (1.0 + (-eta).exp());
            let yi = if lcg_next(&mut seed) < p { 1.0 } else { 0.0 };
            x.push(1.0);
            x.push(x1);
            x.push(x2);
            y.push(yi);
            pids.push(g as u64);
            tids.push(t as u64);
        }
    }

    let panel_data = PanelBinaryData::new(
        &x,
        &y,
        &pids,
        &tids,
        n_obs,
        k_covs,
        None,
        Some(vec!["const".into(), "x1".into(), "x2".into()]),
    )
    .expect("panel data");

    // 1. Chamberlain FE (automatically drops intercept col 0)
    let fe_res = fit_clogit(&panel_data, &ClogitConfig::default()).expect("clogit");
    assert!(fe_res.converged);
    assert_eq!(fe_res.dropped_col_indices, vec![0]);
    assert!((fe_res.beta[0] - 1.1).abs() < 0.25);
    assert!((fe_res.beta[1] + 0.7).abs() < 0.25);

    // 2. Adaptive GHQ RE Logit & Probit & CLogLog
    let re_logit = fit_re_panel(&panel_data, &ReConfig::default()).expect("re logit");
    assert!(re_logit.converged);
    assert!(re_logit.rho > 0.05 && re_logit.rho < 0.6);
    assert!(re_logit.lr_rho_pvalue < 0.01);

    let re_probit = fit_re_panel(
        &panel_data,
        &ReConfig {
            link: LinkFamily::Probit,
            ..ReConfig::default()
        },
    )
    .expect("re probit");
    assert!(re_probit.converged);

    let re_cloglog = fit_re_panel(
        &panel_data,
        &ReConfig {
            link: LinkFamily::CLogLog,
            ..ReConfig::default()
        },
    )
    .expect("re cloglog");
    assert!(re_cloglog.converged);

    // 3. Mundlak-Chamberlain CRE: correlated u_g with x1 should trigger strong Mundlak test on x1
    let cre_res = fit_cre_panel(&panel_data, &CreConfig::default()).expect("cre");
    assert!(cre_res.re_result.converged);
    assert!(cre_res.mundlak_wald_pvalue < 0.01);
    // Mundlak within coefficient on x1 should closely match Chamberlain FE!
    assert!((cre_res.beta_within[1] - fe_res.beta[0]).abs() < 0.12);

    let cre_chamb = fit_cre_panel(
        &panel_data,
        &CreConfig {
            mode: CreMode::ChamberlainProjection,
            re: ReConfig::default(),
        },
    )
    .expect("chamberlain cre");
    assert!(cre_chamb.re_result.converged);

    // 4. Liang-Zeger GEE across all 4 working correlations
    for &corr in &[
        WorkingCorrelation::Independent,
        WorkingCorrelation::Exchangeable,
        WorkingCorrelation::Ar1,
        WorkingCorrelation::Unstructured,
    ] {
        let gee_res = fit_gee_panel(
            &panel_data,
            &GeeConfig {
                corr,
                ..GeeConfig::default()
            },
        )
        .expect("gee");
        assert!(gee_res.converged);
        assert!(gee_res.qic.is_finite());
    }

    // 5. Fernández-Val & Weidner 2-way HDFE (without intercept col)
    let mut x_no_int = Vec::with_capacity(n_obs * 2);
    for i in 0..n_obs {
        x_no_int.push(x[i * 3 + 1]);
        x_no_int.push(x[i * 3 + 2]);
    }
    let hdfe_data = MultiWayBinaryData::new(
        &x_no_int,
        &y,
        vec![pids, tids],
        n_obs,
        2,
        Some(vec!["x1".into(), "x2".into()]),
    )
    .expect("hdfe data");
    let hdfe_res = fit_hdfe_panel(
        &hdfe_data,
        &HdfeConfig {
            link: LinkFamily::Logit,
            bias_correction: BiasCorrectionKind::Both,
            ..HdfeConfig::default()
        },
    )
    .expect("hdfe");
    assert!(hdfe_res.converged);
    let b_ana = hdfe_res.beta_analytical_bc.expect("analytical bc");
    let b_sj = hdfe_res.beta_jackknife_bc.expect("jackknife bc");
    // Bias correction should shrink MLE magnitude toward true beta
    assert!(b_ana[0].abs() < hdfe_res.beta_mle[0].abs());
    assert!((b_ana[0] - b_sj[0]).abs() < 0.25);
}
