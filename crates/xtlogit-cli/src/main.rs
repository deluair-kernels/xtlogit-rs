//! Command-line interface and `XTLOGT01` binary benchmark harness for `xtlogit-rs`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::env;
mod input;
use std::process;
use std::time::Instant;

use xtlogit_core::{
    fit_clogit, fit_cre_panel, fit_gee_panel, fit_hdfe_panel, fit_re_panel, read_xtlogt01,
    BiasCorrectionKind, ClogitConfig, CreConfig, CreMode, GeeConfig, HdfeConfig, LinkFamily,
    MultiWayBinaryData, PanelBinaryData, ReConfig, VceKind, WorkingCorrelation,
};

fn print_usage() {
    eprintln!(
        "Usage:
  xtlogit bench-bin <fixture.bin>
  xtlogit fit --input <data.csv|data.json> --model <fe|re|cre|pa|hdfe> [options]

CSV format:
  Header row required. Columns: y,panel_id,time_id,x0[,x1,...]
  For --model hdfe with M FE dimensions: --fe-cols colA,colB[,colC...] specifies FE column names,
  with outcome column `y` and remaining numeric columns as covariates (or --y-col / --x-cols).

Options:
  --y-col NAME --panel-col NAME --time-col NAME --x-cols a,b [--intercept]
  --link <logit|probit|cloglog>         (default: logit)
  --vce <oim|opg|hc0..hc3|cluster|crv1..crv3|hac:L|bootstrap:B>           (default: oim; pa defaults to robust sandwich)
  --nquad <int>                         (default: 24)
  --adaptive <true|false>               (default: true)
  --cre-mode <mundlak|chamberlain>      (default: mundlak)
  --corr <indep|exch|ar1|unstr>         (default: exch)
  --estimate-scale <true|false>         (default: false)
  --bias <none|analytical|jackknife|both> (default: analytical)
  --bandwidth <int>                     (default: 0)
  --fe-cols <c1,c2,...>                 (FE columns for hdfe)
  --max-iter <int>                      (default: 100)
  --tol <float>                         (default: 1e-9)"
    );
}

fn json_escape(s: &str) -> String {
    serde_json::Value::String(s.into()).to_string()
}

fn fmt_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.15e}")
    } else {
        "null".to_string()
    }
}

fn fmt_f64_vec(vs: &[f64]) -> String {
    let parts: Vec<String> = vs.iter().map(|&v| fmt_f64(v)).collect();
    format!("[{}]", parts.join(", "))
}

fn fmt_usize_vec(vs: &[usize]) -> String {
    let parts: Vec<String> = vs.iter().map(|v| v.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn fmt_params_json(params: &[xtlogit_core::CoefRow]) -> String {
    let rows: Vec<String> = params
        .iter()
        .map(|r| {
            format!(
                "{{\"name\": {}, \"estimate\": {}, \"std_error\": {}, \"z_stat\": {}, \"p_value\": {}, \"ci_low\": {}, \"ci_high\": {}}}",
                json_escape(&r.name),
                fmt_f64(r.estimate),
                fmt_f64(r.std_error),
                fmt_f64(r.z_stat),
                fmt_f64(r.p_value),
                fmt_f64(r.ci_low),
                fmt_f64(r.ci_high),
            )
        })
        .collect();
    format!("[{}]", rows.join(", "))
}

fn run_bench_bin(path_str: &str) -> Result<(), String> {
    let fixture = read_xtlogt01(std::path::Path::new(path_str)).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    match fixture.model_mode {
        0 | 2 => {
            let link = if fixture.model_mode == 2 {
                LinkFamily::Probit
            } else {
                LinkFamily::Logit
            };
            let cfg = ReConfig {
                link,
                n_quad: fixture.n_quad,
                adaptive: true,
                vce: VceKind::Oim,
                max_iter: fixture.max_iter,
                tol: fixture.tol,
            };
            let res = fit_re_panel(&fixture.data, &cfg).map_err(|e| e.to_string())?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("MODE={}", fixture.model_mode);
            println!("LL={:.12}", res.log_likelihood);
            println!("LL_POOLED={:.12}", res.log_likelihood_pooled);
            println!("LR_RHO={:.12}", res.lr_rho_chi2);
            println!("LR_RHO_P={:.12}", res.lr_rho_pvalue);
            println!("SIGMA_U={:.12}", res.sigma_u);
            println!("LNSIG2U={:.12}", res.lnsig2u);
            println!("RHO={:.12}", res.rho);
            println!("ITERS={}", res.iterations);
            println!("CONVERGED={}", usize::from(res.converged));
            for (j, &b) in res.beta.iter().enumerate() {
                println!("BETA_{j}={b:.12}");
            }
            for (j, row) in res.params.iter().enumerate() {
                println!("SE_{j}={:.12}", row.std_error);
            }
            println!("ELAPSED_MS={elapsed_ms:.6}");
        }
        1 => {
            let cfg = ClogitConfig {
                vce: VceKind::Oim,
                max_iter: fixture.max_iter,
                tol: fixture.tol,
                drop_time_invariant: true,
            };
            let res = fit_clogit(&fixture.data, &cfg).map_err(|e| e.to_string())?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("MODE=1");
            println!("LL={:.17}", res.log_likelihood);
            println!("LL_NULL={:.17}", res.log_likelihood_null);
            println!("PSEUDO_R2={:.17}", res.pseudo_r2);
            println!("LR_CHI2={:.17}", res.lr_chi2);
            println!("N_USED={}", res.n_obs_used);
            println!("G_USED={}", res.n_panels_used);
            println!("ITERS={}", res.iterations);
            println!("CONVERGED={}", usize::from(res.converged));
            for (j, &b) in res.beta.iter().enumerate() {
                println!("BETA_{j}={b:.17}");
            }
            for (j, row) in res.params.iter().enumerate() {
                println!("SE_{j}={:.17}", row.std_error);
            }
            println!("ELAPSED_MS={elapsed_ms:.6}");
        }
        other => {
            return Err(format!(
                "unsupported model_mode={other} in XTLOGT01 fixture"
            ));
        }
    }
    Ok(())
}

fn find_col(headers: &[String], target: &str) -> Option<usize> {
    headers.iter().position(|h| h == target)
}

fn parse_bool(s: &str) -> Result<bool, String> {
    match s.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(format!("invalid boolean: {s}")),
    }
}

fn run_fit(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<String> = None;
    let mut model = String::new();
    let mut link = LinkFamily::Logit;
    let mut vce_opt: Option<VceKind> = None;
    let mut n_quad = 24_usize;
    let mut adaptive = true;
    let mut cre_mode = CreMode::MundlakMeans;
    let mut corr = WorkingCorrelation::Exchangeable;
    let mut estimate_scale = false;
    let mut bias_corr = BiasCorrectionKind::Analytical;
    let mut bandwidth_l = 0_usize;
    let mut fe_cols_arg: Option<String> = None;
    let mut max_iter = 100_usize;
    let mut tol = 1e-9_f64;

    let (mut outcome, mut panel, mut time, mut xs, mut intercept) =
        ("y", "panel_id", "time_id", None, false);
    let mut i = 0_usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--y-col" => {
                outcome = next_val(i)?;
                i += 2;
            }
            "--panel-col" => {
                panel = next_val(i)?;
                i += 2;
            }
            "--time-col" => {
                time = next_val(i)?;
                i += 2;
            }
            "--x-cols" => {
                xs = Some(next_val(i)?);
                i += 2;
            }
            "--intercept" => {
                intercept = true;
                i += 1;
            }
            "--input" => {
                input_path = Some(next_val(i)?.to_string());
                i += 2;
            }
            "--model" => {
                model = next_val(i)?.to_ascii_lowercase();
                i += 2;
            }
            "--link" => {
                link = match next_val(i)?.to_ascii_lowercase().as_str() {
                    "logit" => LinkFamily::Logit,
                    "probit" => LinkFamily::Probit,
                    "cloglog" => LinkFamily::CLogLog,
                    other => return Err(format!("unknown --link {other}")),
                };
                i += 2;
            }
            "--vce" => {
                vce_opt = Some(match next_val(i)?.to_ascii_lowercase().as_str() {
                    "oim" | "model" => VceKind::Oim,
                    "opg" => VceKind::Opg,
                    "hc1" | "robust" => VceKind::RobustHc1,
                    "cluster" | "crv1" => VceKind::Cluster,
                    "hc0" => VceKind::Hc0,
                    "hc2" => VceKind::Hc2,
                    "hc3" => VceKind::Hc3,
                    "crv2" => VceKind::Crv2,
                    "crv3" => VceKind::Crv3,
                    v if v.starts_with("hac:") => {
                        VceKind::Hac(v[4..].parse().map_err(|_| "invalid HAC lag")?)
                    }
                    v if v.starts_with("bootstrap:") => {
                        VceKind::Bootstrap(v[10..].parse().map_err(|_| "invalid bootstrap draws")?)
                    }
                    other => return Err(format!("unknown --vce {other}")),
                });
                i += 2;
            }
            "--nquad" => {
                n_quad = next_val(i)?
                    .parse()
                    .map_err(|_| "invalid --nquad".to_string())?;
                i += 2;
            }
            "--adaptive" => {
                adaptive = parse_bool(next_val(i)?)?;
                i += 2;
            }
            "--cre-mode" => {
                cre_mode = match next_val(i)?.to_ascii_lowercase().as_str() {
                    "mundlak" => CreMode::MundlakMeans,
                    "chamberlain" => CreMode::ChamberlainProjection,
                    other => return Err(format!("unknown --cre-mode {other}")),
                };
                i += 2;
            }
            "--corr" => {
                corr = match next_val(i)?.to_ascii_lowercase().as_str() {
                    "indep" | "independent" => WorkingCorrelation::Independent,
                    "exch" | "exchangeable" => WorkingCorrelation::Exchangeable,
                    "ar1" => WorkingCorrelation::Ar1,
                    "unstr" | "unstructured" => WorkingCorrelation::Unstructured,
                    other => return Err(format!("unknown --corr {other}")),
                };
                i += 2;
            }
            "--estimate-scale" => {
                estimate_scale = parse_bool(next_val(i)?)?;
                i += 2;
            }
            "--bias" => {
                bias_corr = match next_val(i)?.to_ascii_lowercase().as_str() {
                    "none" => BiasCorrectionKind::None,
                    "analytical" => BiasCorrectionKind::Analytical,
                    "jackknife" => BiasCorrectionKind::SplitPanelJackknife,
                    "both" => BiasCorrectionKind::Both,
                    other => return Err(format!("unknown --bias {other}")),
                };
                i += 2;
            }
            "--bandwidth" => {
                bandwidth_l = next_val(i)?
                    .parse()
                    .map_err(|_| "invalid --bandwidth".to_string())?;
                i += 2;
            }
            "--fe-cols" => {
                fe_cols_arg = Some(next_val(i)?.to_string());
                i += 2;
            }
            "--max-iter" => {
                max_iter = next_val(i)?
                    .parse()
                    .map_err(|_| "invalid --max-iter".to_string())?;
                i += 2;
            }
            "--tol" => {
                tol = next_val(i)?
                    .parse()
                    .map_err(|_| "invalid --tol".to_string())?;
                i += 2;
            }
            other => return Err(format!("unknown option {other}")),
        }
    }

    let path = input_path.ok_or_else(|| "--input is required".to_string())?;
    let fe_names = fe_cols_arg
        .as_deref()
        .map(|s| s.split(',').map(str::trim).collect::<Vec<_>>())
        .unwrap_or_else(|| vec![panel, time]);
    let mut keys = vec![outcome];
    if model == "hdfe" {
        keys.extend(&fe_names)
    } else {
        keys.extend([panel, time])
    }
    if matches!(model.as_str(), "fe" | "clogit") && link != LinkFamily::Logit {
        return Err("conditional FE requires logit".into());
    }
    if model == "hdfe" && vce_opt.is_some_and(|v| v != VceKind::Oim) {
        return Err("HDFE supports model covariance only".into());
    }
    if matches!(model.as_str(), "pa" | "gee")
        && vce_opt
            .is_some_and(|v| !matches!(v, VceKind::Oim | VceKind::Cluster | VceKind::RobustHc1))
    {
        return Err("PA supports oim or cluster".into());
    }
    let csv = input::read(&path, &keys, xs, intercept, model != "hdfe")?;
    let n_obs = csv.rows.len();
    let y_idx = 0;
    if model == "hdfe" {
        let fe_col_indices: Vec<_> = (1..keys.len()).collect();
        let x_indices: Vec<usize> = (0..csv.headers.len())
            .filter(|c| *c != y_idx && !fe_col_indices.contains(c))
            .collect();
        let x_names: Vec<String> = x_indices.iter().map(|&c| csv.headers[c].clone()).collect();
        let mut x = Vec::with_capacity(n_obs * x_indices.len());
        let mut y = Vec::with_capacity(n_obs);
        let mut fe_ids = vec![Vec::with_capacity(n_obs); fe_col_indices.len()];
        for row in &csv.rows {
            y.push(row[y_idx]);
            for &c in &x_indices {
                x.push(row[c]);
            }
            for (m, &fc) in fe_col_indices.iter().enumerate() {
                fe_ids[m].push(input::id(row[fc])?);
            }
        }
        let data = MultiWayBinaryData::new(&x, &y, fe_ids, n_obs, x_indices.len(), Some(x_names))
            .map_err(|e| e.to_string())?;
        let cfg = HdfeConfig {
            link,
            bias_correction: bias_corr,
            bandwidth_l,
            max_iter,
            tol,
            inner_tol: 1e-11,
        };
        let res = fit_hdfe_panel(&data, &cfg).map_err(|e| e.to_string())?;
        let ana_json = res
            .beta_analytical_bc
            .as_ref()
            .map_or("null".to_string(), |v| fmt_f64_vec(v));
        let sj_json = res
            .beta_jackknife_bc
            .as_ref()
            .map_or("null".to_string(), |v| fmt_f64_vec(v));
        println!(
            "{{\"model\": \"hdfe\", \"beta\": {}, \"beta_mle\": {}, \"beta_analytical_bc\": {}, \"beta_jackknife_bc\": {}, \"ape\": {}, \"ape_mle\": {}, \"log_likelihood\": {}, \"n_obs_used\": {}, \"n_obs_dropped_separated\": {}, \"fe_levels_used\": {}, \"iterations\": {}, \"converged\": {}, \"params\": {}}}",
            fmt_f64_vec(&res.beta),
            fmt_f64_vec(&res.beta_mle),
            ana_json,
            sj_json,
            fmt_f64_vec(&res.ape),
            fmt_f64_vec(&res.ape_mle),
            fmt_f64(res.log_likelihood),
            res.n_obs_used,
            res.n_obs_dropped_separated,
            fmt_usize_vec(&res.fe_levels_used),
            res.iterations,
            res.converged,
            fmt_params_json(&res.params),
        );
        return Ok(());
    }

    let (p_idx, t_idx) = (1, 2);
    let c_idx = find_col(&csv.headers, "cluster_id");
    let x_indices: Vec<usize> = (0..csv.headers.len())
        .filter(|c| *c != y_idx && *c != p_idx && *c != t_idx && Some(*c) != c_idx)
        .collect();
    let x_names: Vec<String> = x_indices.iter().map(|&c| csv.headers[c].clone()).collect();
    let mut x = Vec::with_capacity(n_obs * x_indices.len());
    let mut y = Vec::with_capacity(n_obs);
    let mut pids = Vec::with_capacity(n_obs);
    let mut tids = Vec::with_capacity(n_obs);
    let mut cids = if c_idx.is_some() {
        Some(Vec::with_capacity(n_obs))
    } else {
        None
    };

    for row in &csv.rows {
        y.push(row[y_idx]);
        pids.push(input::id(row[p_idx])?);
        tids.push(input::id(row[t_idx])?);
        if let (Some(ci), Some(ref mut cv)) = (c_idx, &mut cids) {
            cv.push(input::id(row[ci])?);
        }
        for &c in &x_indices {
            x.push(row[c]);
        }
    }

    let data = PanelBinaryData::new(
        &x,
        &y,
        &pids,
        &tids,
        n_obs,
        x_indices.len(),
        cids.as_deref(),
        Some(x_names),
    )
    .map_err(|e| e.to_string())?;

    match model.as_str() {
        "fe" | "clogit" => {
            let cfg = ClogitConfig {
                vce: vce_opt.unwrap_or(VceKind::Oim),
                max_iter,
                tol,
                drop_time_invariant: true,
            };
            let res = fit_clogit(&data, &cfg).map_err(|e| e.to_string())?;
            println!(
                "{{\"model\": \"fe\", \"kept\": {}, \"omitted\": {}, \"vce_matrix\": {}, \"beta\": {}, \"odds_ratios\": {}, \"log_likelihood\": {}, \"log_likelihood_null\": {}, \"pseudo_r2\": {}, \"lr_chi2\": {}, \"lr_pvalue\": {}, \"wald_chi2\": {}, \"wald_pvalue\": {}, \"n_obs_used\": {}, \"n_panels_used\": {}, \"n_panels_dropped_zero\": {}, \"n_panels_dropped_one\": {}, \"iterations\": {}, \"converged\": {}, \"params\": {}}}",
                fmt_usize_vec(&res.kept_col_indices),fmt_usize_vec(&res.dropped_col_indices),fmt_f64_vec(&res.vce_matrix),
                fmt_f64_vec(&res.beta),
                fmt_f64_vec(&res.odds_ratios),
                fmt_f64(res.log_likelihood),
                fmt_f64(res.log_likelihood_null),
                fmt_f64(res.pseudo_r2),
                fmt_f64(res.lr_chi2),
                fmt_f64(res.lr_pvalue),
                fmt_f64(res.wald_chi2),
                fmt_f64(res.wald_pvalue),
                res.n_obs_used,
                res.n_panels_used,
                res.n_panels_dropped_zero,
                res.n_panels_dropped_one,
                res.iterations,
                res.converged,
                fmt_params_json(&res.params),
            );
        }
        "re" => {
            let cfg = ReConfig {
                link,
                n_quad,
                adaptive,
                vce: vce_opt.unwrap_or(VceKind::Oim),
                max_iter,
                tol,
            };
            let start = Instant::now();
            let res = fit_re_panel(&data, &cfg).map_err(|e| e.to_string())?;
            println!(
                "{{\"model\": \"re\", \"fit_ms\": {}, \"nquad\": {}, \"score_norm\": {}, \"beta\": {}, \"sigma_u\": {}, \"lnsig2u\": {}, \"rho\": {}, \"sigma_u_se\": {}, \"rho_se\": {}, \"log_likelihood\": {}, \"log_likelihood_pooled\": {}, \"lr_rho_chi2\": {}, \"lr_rho_pvalue\": {}, \"wald_chi2\": {}, \"wald_df\": {}, \"wald_pvalue\": {}, \"n_obs\": {}, \"n_panels\": {}, \"iterations\": {}, \"converged\": {}, \"params\": {}}}",
                fmt_f64(start.elapsed().as_secs_f64()*1000.),n_quad,fmt_f64(res.score_norm),
                fmt_f64_vec(&res.beta),
                fmt_f64(res.sigma_u),
                fmt_f64(res.lnsig2u),
                fmt_f64(res.rho),
                fmt_f64(res.sigma_u_se),
                fmt_f64(res.rho_se),
                fmt_f64(res.log_likelihood),
                fmt_f64(res.log_likelihood_pooled),
                fmt_f64(res.lr_rho_chi2),
                fmt_f64(res.lr_rho_pvalue),
                fmt_f64(res.wald_chi2),
                res.wald_df,
                fmt_f64(res.wald_pvalue),
                res.n_obs,
                res.n_panels,
                res.iterations,
                res.converged,
                fmt_params_json(&res.params),
            );
        }
        "cre" | "mundlak" => {
            let cfg = CreConfig {
                mode: cre_mode,
                re: ReConfig {
                    link,
                    n_quad,
                    adaptive,
                    vce: vce_opt.unwrap_or(VceKind::Oim),
                    max_iter,
                    tol,
                },
            };
            let start = Instant::now();
            let res = fit_cre_panel(&data, &cfg).map_err(|e| e.to_string())?;
            println!(
                "{{\"model\": \"cre\", \"fit_ms\": {}, \"nquad\": {}, \"score_norm\": {}, \"beta_within\": {}, \"gamma_contextual\": {}, \"beta_between\": {}, \"sigma_u\": {}, \"rho\": {}, \"log_likelihood\": {}, \"mundlak_wald_chi2\": {}, \"mundlak_wald_df\": {}, \"mundlak_wald_pvalue\": {}, \"iterations\": {}, \"converged\": {}, \"params\": {}}}",
                fmt_f64(start.elapsed().as_secs_f64()*1000.),n_quad,fmt_f64(res.re_result.score_norm),
                fmt_f64_vec(&res.beta_within),
                fmt_f64_vec(&res.gamma_contextual),
                fmt_f64_vec(&res.beta_between),
                fmt_f64(res.re_result.sigma_u),
                fmt_f64(res.re_result.rho),
                fmt_f64(res.re_result.log_likelihood),
                fmt_f64(res.mundlak_wald_chi2),
                res.mundlak_wald_df,
                fmt_f64(res.mundlak_wald_pvalue),
                res.re_result.iterations,
                res.re_result.converged,
                fmt_params_json(&res.re_result.params),
            );
        }
        "pa" | "gee" => {
            let robust = !matches!(vce_opt, Some(VceKind::Oim));
            let cfg = GeeConfig {
                link,
                corr,
                robust_vce: robust,
                estimate_scale,
                max_iter,
                tol,
            };
            let start = Instant::now();
            let res = fit_gee_panel(&data, &cfg).map_err(|e| e.to_string())?;
            println!(
                "{{\"model\": \"pa\", \"fit_ms\": {}, \"beta\": {}, \"alpha\": {}, \"scale_phi\": {}, \"quasi_likelihood\": {}, \"qic\": {}, \"qic_u\": {}, \"wald_chi2\": {}, \"wald_df\": {}, \"wald_pvalue\": {}, \"n_obs\": {}, \"n_panels\": {}, \"iterations\": {}, \"converged\": {}, \"params\": {}, \"vce_matrix\": {}, \"vce_model_based\": {}}}",
                fmt_f64(start.elapsed().as_secs_f64()*1000.),
                fmt_f64_vec(&res.beta),
                fmt_f64(res.alpha),
                fmt_f64(res.scale_phi),
                fmt_f64(res.quasi_likelihood),
                fmt_f64(res.qic),
                fmt_f64(res.qic_u),
                fmt_f64(res.wald_chi2),
                res.wald_df,
                fmt_f64(res.wald_pvalue),
                res.n_obs,
                res.n_panels,
                res.iterations,
                res.converged,
                fmt_params_json(&res.params),
                fmt_f64_vec(&res.vce_matrix),
                fmt_f64_vec(&res.vce_model_based),
            );
        }
        other => return Err(format!("unknown --model {other}")),
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let res = match args.get(1).map(|s| s.as_str()) {
        Some("bench-bin") => match args.get(2) {
            Some(p) => run_bench_bin(p),
            None => Err("bench-bin requires a path argument".to_string()),
        },
        Some("fit") => run_fit(&args[2..]),
        Some("-h" | "--help") | None => {
            print_usage();
            if args.len() <= 1 {
                process::exit(1);
            }
            return;
        }
        Some(cmd) => Err(format!("unknown subcommand {cmd}")),
    };
    if let Err(err) = res {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}
