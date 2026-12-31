"""Measure the same exact conditional logit and OIM standard errors on NLS panels."""

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
SOURCE = ROOT / "data/nlswork.csv"
STATA = os.getenv("STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
R = os.getenv("RSCRIPT", "/opt/homebrew/bin/Rscript")
RUST = ROOT / "target/release/xtlogit"
C = ROOT / "build/c_xtlogit"
COLS = ["age", "tenure", "south"]
ENV = os.environ.copy()
for key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]:
    ENV[key] = "1"


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(folder, copies):
    with SOURCE.open() as f:
        rows = [
            [float(row[c]) for c in ["idcode", "year", "union", *COLS]]
            for row in csv.DictReader(f)
            if all(row.values())
        ]
    orig = np.array(rows)
    data = np.tile(orig, (copies, 1))
    data[:, 0] += np.repeat(np.arange(copies) * int(orig[:, 0].max() + 1), len(orig))
    bounds = np.r_[0, 1 + np.flatnonzero(np.diff(data[:, 0])), len(data)]
    n = len(data)
    groups = len(bounds) - 1
    f = folder / "panel.csv"
    b = folder / "panel.bin"
    np.savetxt(
        f,
        data,
        delimiter=",",
        fmt="%.17g",
        header="panel_id,time_id,y,age,tenure,south",
        comments="",
    )
    b.write_bytes(
        struct.pack("<8s6Qd", b"XTLOGT01", n, 3, groups, 12, 1, 100, 1e-9)
        + data[:, 3:].astype("<f8").tobytes()
        + data[:, 2].astype("<f8").tobytes()
        + bounds.astype("<u8").tobytes()
        + data[:, 1].astype("<u4").tobytes()
    )
    counts = np.add.reduceat(data[:, 2], bounds[:-1])
    active = (counts > 0) & (counts < np.diff(bounds))
    return {
        "copies": copies,
        "rows": n,
        "panels": groups,
        "used": int(np.diff(bounds)[active].sum()),
        "switchers": int(active.sum()),
        "csv_sha256": checksum(f),
        "binary_sha256": checksum(b),
    }


def commands(folder):
    return {
        "Rust": [RUST, "bench-bin", "panel.bin"],
        "Clang": [C, "panel.bin", "--moments"],
        "Clang reference": [C, "panel.bin"],
        "Stata": [STATA, "-b", "do", ROOT / "benchmarks/bench_stata.do", "panel.csv"],
        "R": [R, "--vanilla", ROOT / "benchmarks/bench_r.R", "panel.csv"],
        "Python": [sys.executable, ROOT / "benchmarks/bench_python.py", "panel.csv"],
    }


def run(folder, name, cmd):
    start = time.perf_counter_ns()
    p = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env={**ENV, "XTLOGIT_THREADS": "1" if name == "Rust serial" else "8"},
        cwd=folder,
        check=True,
        timeout=180,
    )
    wall = (time.perf_counter_ns() - start) / 1e6
    if name == "Rust panel":
        r = json.loads(p.stdout)
        assert r["converged"] and not p.stderr.strip()
        v = {"ELAPSED_MS": r["fit_ms"]}
        for j, param in enumerate(r["params"]):
            if param["name"] == "/lnsig2u":
                continue
            v[f"BETA_{j}"] = param["estimate"]
            v[f"SE_{j}"] = param["std_error"]
        if r["model"] != "pa":
            assert r["nquad"] == 24 and r["score_norm"] <= 1e-9
            v["RHO"] = r["rho"]
            v["LL"] = r["log_likelihood"]
        return v, wall
    raw = (
        (folder / Path(cmd[3]).with_suffix(".log").name).read_text()
        if name == "Stata"
        else p.stdout
    )
    v = {}
    for line in raw.splitlines():
        k, _, value = line.partition("=")
        try:
            v[k.strip()] = float(value)
        except ValueError:
            pass
    if v.get("CONVERGED") != 1 or v.get("ELAPSED_MS", 0) <= 0 or p.stderr.strip():
        raise ValueError((name, p.stderr, raw[-650:]))
    return v, wall


FIELDS = ["LL", *(f"BETA_{j}" for j in range(3)), *(f"SE_{j}" for j in range(3))]
RECEIPT = ROOT / "benchmarks/results.json"


def output(*cmd):
    return subprocess.check_output(cmd, text=True, env=ENV).strip()


def measure(folder, copies, runs):
    workload = prepare(folder, copies)
    engines = workload["engines"] = {}
    cmds = commands(folder)
    if copies > 1:
        cmds["Rust serial"] = cmds["Rust"]
    for i in range(runs):
        names = list(cmds)
        for name in names[i % len(names) :] + names[: i % len(names)]:
            v, wall = run(folder, name, cmds[name])
            if "N_USED" in v:
                assert v["N_USED"] == workload["used"]
            if name == "Stata":
                workload["stata_version"] = v["STATA_VERSION"]
            fit = {k: v[k] for k in FIELDS}
            row = engines.setdefault(
                name, {"compute_ms": [], "wall_ms": [], "fit": fit}
            )
            assert all(
                math.isfinite(value) and abs(value - row["fit"][k]) <= 1e-10
                for k, value in fit.items()
            ), (name, fit)
            row["compute_ms"].append(v["ELAPSED_MS"])
            row["wall_ms"].append(wall)
            for k, value in fit.items():
                row.setdefault("max_repeat_delta", {})[k] = max(
                    abs(value - row["fit"][k]),
                    row.get("max_repeat_delta", {}).get(k, 0.0),
                )
        print(f"{workload['rows']} rows, round {i + 1}/{runs}", flush=True)
    for name, row in engines.items():
        for metric in ("compute_ms", "wall_ms"):
            row["median_" + metric] = statistics.median(row[metric])
        row["abs_delta_vs_rust"] = {
            key: abs(row["fit"][key] - engines["Rust"]["fit"][key]) for key in FIELDS
        }
    return workload


SPECS = [
    ("pa", "logit"),
    ("pa", "probit"),
    ("re", "logit"),
    ("re", "probit"),
    ("re", "cloglog"),
    ("cre", "logit"),
]


def panel_comparisons(folder, runs, panels):
    results = {}
    for model, link in SPECS:
        key = f"{model} {link}"
        rust = [
            RUST,
            "fit",
            "--input",
            "panel.csv",
            "--model",
            model,
            "--link",
            link,
            "--intercept",
            "--nquad",
            "24",
            "--corr",
            "indep",
        ]
        stata = [STATA, "-b", "do", ROOT / "benchmarks/bench_panel.do", model, link]
        pair = {}
        for i in range(runs):
            order = [("Rust panel", rust), ("Stata", stata)]
            for name, cmd in order[::-1] if i % 2 else order:
                v, wall = run(folder, name, cmd)
                if name == "Stata":
                    assert v["N_USED"] == 19007
                fit = {
                    k: x
                    for k, x in v.items()
                    if k.startswith(("BETA_", "SE_")) or k in ("LL", "RHO")
                }
                row = pair.setdefault(
                    name, {"compute_ms": [], "wall_ms": [], "fit": fit}
                )
                assert all(abs(x - row["fit"][k]) <= 1e-10 for k, x in fit.items())
                row["compute_ms"].append(v["ELAPSED_MS"])
                row["wall_ms"].append(wall)
        for row in pair.values():
            for metric in ("compute_ms", "wall_ms"):
                row["median_" + metric] = statistics.median(row[metric])
        results[key] = pair
        pair["abs_delta"] = panel_delta(key, pair, panels)
        print(
            key,
            "max coefficient gap",
            max(v for k, v in pair["abs_delta"].items() if k.startswith("BETA")),
            flush=True,
        )
    return results


def panel_delta(key, pair, panels):
    rust = pair["Rust panel"]["fit"]
    stata = pair["Stata"]["fit"]
    assert rust.keys() == stata.keys()
    return {
        k: abs(
            v
            * (
                math.sqrt(panels / (panels - 1))
                if key.startswith("pa") and k.startswith("SE")
                else 1.0
            )
            - stata[k]
        )
        for k, v in rust.items()
    }


def verify(receipt):
    assert receipt["sha256"] == checksum(SOURCE)
    assert checksum(SOURCE) in (ROOT / "data/MANIFEST.md").read_text()
    for model, link in SPECS:
        key = f"{model} {link}"
        pair = receipt["panel"][key]
        delta = panel_delta(key, pair, receipt["workloads"]["sample"]["panels"])
        assert delta == pair["abs_delta"]
        if model == "pa":
            assert max(delta.values()) <= 1e-10, delta
        for name in ("Rust panel", "Stata"):
            for metric in ("compute_ms", "wall_ms"):
                series = pair[name][metric]
                assert len(series) == receipt["runs"] and min(series) > 0
                assert statistics.median(series) == pair[name]["median_" + metric]
    base = receipt["workloads"]["sample"]["engines"]["Rust"]["fit"]
    for case, w in receipt["workloads"].items():
        engines = w["engines"]
        assert set(engines) == set(commands(None)) | (
            {"Rust serial"} if case == "stress" else set()
        )
        assert w["stata_version"] == 19.5
        assert (
            w["rows"] == 19007 * w["copies"]
            and w["switchers"] == 1235 * w["copies"]
            and w["used"] == 7522 * w["copies"]
        )
        for name, row in engines.items():
            for metric in ("compute_ms", "wall_ms"):
                values = row[metric]
                assert len(values) == receipt["runs"] and all(
                    math.isfinite(t) and t > 0 for t in values
                )
                assert statistics.median(values) == row["median_" + metric]
            for k in FIELDS:
                gap = abs(row["fit"][k] - engines["Rust"]["fit"][k])
                assert (
                    gap == row["abs_delta_vs_rust"][k]
                    and gap + row["max_repeat_delta"][k] <= 1e-10
                ), (case, name, k, gap)
                factor = (
                    w["copies"]
                    if k == "LL"
                    else (1 / math.sqrt(w["copies"]) if k.startswith("SE") else 1.0)
                )
                assert abs(row["fit"][k] - base[k] * factor) <= 1e-10, (
                    name,
                    k,
                    row["fit"][k],
                    base[k] * factor,
                )


def tables(r):
    sample = r["workloads"]["sample"]
    est = sample["engines"]["Rust"]["fit"]
    lines = ["| Covariate | Log odds | OIM SE | Odds ratio |", "|---|---:|---:|---:|"]
    for j, x in enumerate(COLS):
        b = est[f"BETA_{j}"]
        se = est[f"SE_{j}"]
        lines.append(f"| {x} | {b:.8f} | {se:.8f} | {math.exp(b):.6f} |")
    lines.extend(
        [
            "",
            "## Same-host conditional logit",
            "",
            "| Input rows | Engine | Fit ms | Wall ms | Fit / Rust | Max abs Δβ | Max abs ΔSE | Abs ΔLL |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for w in r["workloads"].values():
        engines = w["engines"]
        for name, row in engines.items():
            d = row["abs_delta_vs_rust"]
            b = max(d[f"BETA_{j}"] for j in range(3))
            se = max(d[f"SE_{j}"] for j in range(3))
            ms = row["median_compute_ms"]
            ratio = ms / engines["Rust"]["median_compute_ms"]
            lines.append(
                f"| {w['rows']:,} | {name} | {ms:.3f} | {row['median_wall_ms']:.3f} | {ratio:.2f}× | {b:.3g} | {se:.3g} | {d['LL']:.3g} |"
            )
    lines.extend(
        [
            "",
            "## Additional Stata comparisons",
            "",
            "| Model | Rust fit ms | Rust wall ms | Stata fit ms | Stata wall ms | Fit / Rust | Max abs Δβ | Max abs ΔSE | Abs ΔLL | Abs Δρ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, pair in r["panel"].items():
        a, b = pair["Rust panel"], pair["Stata"]
        d = pair["abs_delta"]
        beta = max(v for k, v in d.items() if k.startswith("BETA"))
        se = max(v for k, v in d.items() if k.startswith("SE"))
        ll = f"{d['LL']:.3g}" if "LL" in d else "n/a"
        rho = f"{d['RHO']:.3g}" if "RHO" in d else "n/a"
        lines.append(
            f"| {key} | {a['median_compute_ms']:.3f} | {a['median_wall_ms']:.3f} | {b['median_compute_ms']:.3f} | {b['median_wall_ms']:.3f} | {b['median_compute_ms'] / a['median_compute_ms']:.2f}× | {beta:.3g} | {se:.3g} | {ll} | {rho} |"
        )
    return "\n".join(lines)


def verify_input(reference):
    args = [
        RUST,
        "fit",
        "--model",
        "fe",
        "--panel-col",
        "idcode",
        "--time-col",
        "year",
        "--y-col",
        "union",
        "--input",
    ]
    with SOURCE.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 28534 and len(rows[0]) == 6
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "panel.json"
        for row in rows:
            row["union"] = row["union"] or None
            row["tenure"] = row["tenure"] or "NaN"
            row["age_copy"] = row["age"]
        path.write_text(json.dumps(rows))
        for source, cols in [(SOURCE, COLS), (path, [*COLS, "age_copy"])]:
            res = json.loads(output(*args, source, "--x-cols", ",".join(cols)))
            assert res["converged"] and res["n_obs_used"] == reference["used"]
            assert res["n_panels_used"] == reference["switchers"]
            assert res["omitted"] == ([3] if source == path else [])
            fit = reference["engines"]["Rust"]["fit"]
            assert abs(res["log_likelihood"] - fit["LL"]) <= 1e-10
            for j, name in enumerate(COLS):
                assert res["params"][j]["name"] == name
                assert abs(res["beta"][j] - fit[f"BETA_{j}"]) <= 1e-10
                assert abs(res["params"][j]["std_error"] - fit[f"SE_{j}"]) <= 1e-10


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--tables", action="store_true")
    args = cli.parse_args()
    if args.tables:
        print(tables(json.loads(RECEIPT.read_text())))
        return
    result = {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "sha256": checksum(SOURCE),
        "host": {
            "cpu": output("sysctl", "-n", "machdep.cpu.brand_string"),
            "cores": int(output("sysctl", "-n", "hw.physicalcpu")),
            "memory_bytes": int(output("sysctl", "-n", "hw.memsize")),
            "os": output("sw_vers", "-productVersion"),
            "arch": platform.machine(),
        },
        "versions": {
            "rustc": output("rustc", "--version"),
            "clang": output("clang", "--version").splitlines()[0],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "R": output(R, "--version"),
            "survival": output(
                R, "--vanilla", "-e", 'cat(as.character(packageVersion("survival")))'
            ),
        },
        "binaries": {
            p.name: checksum(p) for p in [C, RUST, ROOT / "build/silicon_xtlogit"]
        },
        "method": "Exact conditional logit, union on age tenure south, OIM. Fresh process per fit, rotating order. Stata timer includes pooled start. Rust/C read binary, others CSV. BLAS capped at one thread. Rust FE uses 1 thread on sample and up to 8 on stress. Additional panel fits read CSV in both engines. PA SE deltas scale Rust by sqrt(G/(G-1)). RE/CRE use 24 nodes, mode in Rust versus mean/variance in Stata.",
        "build": "cargo build --release; clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/xtlogit.c -lm -o build/c_xtlogit",
        "runs": 1 if args.check else 7,
        "workloads": {},
    }
    for case, copies in [("sample", 1), ("stress", 6)]:
        with tempfile.TemporaryDirectory() as tmp:
            result["workloads"][case] = measure(Path(tmp), copies, result["runs"])
            if case == "sample":
                result["panel"] = panel_comparisons(
                    Path(tmp), result["runs"], result["workloads"][case]["panels"]
                )
    verify(result)
    if args.check:
        old = json.loads(RECEIPT.read_text())
        verify(old)
        verify_input(old["workloads"]["sample"])
        for key, pair in result["panel"].items():
            for name in ("Rust panel", "Stata"):
                for field, v in pair[name]["fit"].items():
                    assert abs(v - old["panel"][key][name]["fit"][field]) <= 1e-10
        assert old["runs"] >= 7 and tables(old) in (ROOT / "README.md").read_text()
        assert (
            old["binaries"]["silicon_xtlogit"] == result["binaries"]["silicon_xtlogit"]
        )
        for case, w in result["workloads"].items():
            ref = old["workloads"][case]
            assert all(
                w[key] == ref[key]
                for key in (
                    "csv_sha256",
                    "binary_sha256",
                    "panels",
                    "rows",
                    "switchers",
                    "used",
                    "copies",
                )
            )
            for name, row in w["engines"].items():
                assert (
                    max(
                        abs(row["fit"][k] - ref["engines"][name]["fit"][k])
                        for k in FIELDS
                    )
                    <= 1e-10
                )
    else:
        RECEIPT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(tables(result))


if __name__ == "__main__":
    main()
