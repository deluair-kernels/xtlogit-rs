#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn xtlogit_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_xtlogit"))
}

fn temp_csv_path(tag: &str) -> PathBuf {
    let mut p = env::temp_dir();
    let pid = std::process::id();
    p.push(format!("xtlogit_cli_test_{pid}_{tag}.csv"));
    p
}

fn write_panel_csv(path: &PathBuf, include_const: bool) {
    // Deterministic 24-panel x 8-period synthetic binary dataset with variation in y and 2-way FEs
    let mut out = if include_const {
        String::from("y,panel_id,time_id,const,x1,x2\n")
    } else {
        String::from("y,panel_id,time_id,x1,x2\n")
    };
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next_u01 = || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    };
    for g in 0..24_usize {
        let u_g = (g as f64 - 11.5) * 0.08;
        for t in 0..8_usize {
            let x1 = (next_u01() - 0.5) * 2.4 + 0.1 * (t as f64 - 3.5);
            let x2 = (next_u01() - 0.5) * 2.0 - 0.05 * (g as f64 - 11.5);
            let eta = -0.1 + 1.1 * x1 - 0.7 * x2 + u_g + 0.15 * ((t as f64) - 3.5);
            let prob = 1.0 / (1.0 + (-eta).exp());
            let y = usize::from(next_u01() < prob);
            if include_const {
                out.push_str(&format!("{y},{g},{t},1,{x1:.8},{x2:.8}\n"));
            } else {
                out.push_str(&format!("{y},{g},{t},{x1:.8},{x2:.8}\n"));
            }
        }
    }
    fs::write(path, out).expect("temp test CSV writable");
}

#[test]
fn cli_bench_bin_parity_re_fixture() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture = manifest_dir
        .join("..")
        .join("..")
        .join("data")
        .join("xtlogit_parity_re.bin");
    let output = Command::new(xtlogit_bin())
        .args(["bench-bin", fixture.to_string_lossy().as_ref()])
        .output()
        .expect("spawn xtlogit bench-bin");
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("MODE=0"), "stdout={stdout}");
    assert!(stdout.contains("CONVERGED=1"), "stdout={stdout}");
    assert!(stdout.contains("SIGMA_U="), "stdout={stdout}");
}

#[test]
fn cli_fit_all_five_models_json_output() {
    let csv_const = temp_csv_path("all_models_const");
    let csv_fe = temp_csv_path("all_models_fe");
    write_panel_csv(&csv_const, true);
    write_panel_csv(&csv_fe, false);

    let cases: Vec<(PathBuf, Vec<&str>)> = vec![
        (csv_fe.clone(), vec!["fit", "--model", "fe"]),
        (
            csv_const.clone(),
            vec!["fit", "--model", "re", "--link", "logit", "--nquad", "12"],
        ),
        (
            csv_const.clone(),
            vec!["fit", "--model", "re", "--link", "probit", "--nquad", "12"],
        ),
        (
            csv_const.clone(),
            vec![
                "fit",
                "--model",
                "cre",
                "--cre-mode",
                "mundlak",
                "--nquad",
                "12",
            ],
        ),
        (
            csv_const.clone(),
            vec!["fit", "--model", "pa", "--corr", "exch", "--vce", "cluster"],
        ),
        (
            csv_fe.clone(),
            vec![
                "fit",
                "--model",
                "hdfe",
                "--fe-cols",
                "panel_id,time_id",
                "--bias",
                "both",
            ],
        ),
    ];

    for (csv_path, mut args) in cases {
        args.push("--input");
        args.push(csv_path.to_str().unwrap_or(""));
        let output = Command::new(xtlogit_bin())
            .args(&args)
            .output()
            .expect("spawn xtlogit fit");
        assert!(
            output.status.success(),
            "args={args:?} stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.starts_with('{'), "expected JSON stdout: {stdout}");
        assert!(
            stdout.contains("\"converged\": true"),
            "args={args:?} stdout={stdout}"
        );
    }

    let _ = fs::remove_file(&csv_const);
    let _ = fs::remove_file(&csv_fe);
}

#[test]
fn cli_rejects_invalid_args_and_missing_files() {
    let bad_args = Command::new(xtlogit_bin())
        .args(["fit", "--model", "unknown"])
        .output()
        .expect("spawn xtlogit");
    assert!(!bad_args.status.success());

    let missing_file = Command::new(xtlogit_bin())
        .args(["bench-bin", "/nonexistent/xtlogit_missing.bin"])
        .output()
        .expect("spawn xtlogit");
    assert!(!missing_file.status.success());
}
