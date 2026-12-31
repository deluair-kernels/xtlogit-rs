#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TMP_RES="$(mktemp "${TMPDIR:-/tmp}/xtlogit_results.XXXXXX.json")"
TMP_ARM="$(mktemp "${TMPDIR:-/tmp}/xtlogit_silicon.XXXXXX")"
cleanup() {
    rm -f "$TMP_RES" "$TMP_ARM"
}
trap cleanup EXIT

echo "[1/6] Zero CI-cost, zero-leakage, and std-only Rust policy checks..."
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -type f 2>/dev/null || true)" ]; then
    echo "FAIL: .github/workflows must be absent" >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
fi

python3 - <<'PY'
import pathlib, re, sys

root = pathlib.Path(".")
# Dynamically assembled patterns so verify.sh itself stays leakage-free
p_user_dir = "/" + "Users" + "/"
p_vol_dir = "/" + "Volumes" + "/"
p_home_dir = "/" + "home" + "/" + "rat" + "na"
p_host_a = "dulal" + "m5"
p_host_b = "agent" + "box"
p_email = "deluair" + "bb@"
bad_tokens = [p_user_dir, p_vol_dir, p_home_dir, p_host_a, p_host_b, p_email]

skip_dirs = {"build", "target", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv"}
for p in root.rglob("*"):
    if any(part in skip_dirs for part in p.parts) or not p.is_file():
        continue
    if p.suffix in {".bin", ".png", ".jpg", ".o", ".a", ".pyc"}:
        continue
    if p.as_posix().endswith("tests/test_binary_hygiene.py"):
        continue
    text = p.read_text(encoding="utf-8", errors="ignore")
    for tok in bad_tokens:
        if tok in text:
            print(f"FAIL: leaked private token in {p}", file=sys.stderr)
            sys.exit(1)

for rs in (root / "crates" / "xtlogit-core" / "src").rglob("*.rs"):
    src = rs.read_text(encoding="utf-8")
    for forbidden in (".unwrap(", ".expect(", "panic!(", "todo!(", "unimplemented!(", "unsafe "):
        if forbidden in src:
            print(f"FAIL: forbidden Rust token {forbidden!r} in {rs}", file=sys.stderr)
            sys.exit(1)
    if rs.name == "lib.rs" and "#![forbid(unsafe_code)]" not in src:
        print(f"FAIL: missing #![forbid(unsafe_code)] in {rs}", file=sys.stderr)
        sys.exit(1)

for toml in (root / "crates").rglob("Cargo.toml"):
    txt = toml.read_text(encoding="utf-8")
    m = re.search(r"\[dependencies\]\s*(.*?)(\n\[|\Z)", txt, re.S)
    if m:
        deps = [ln.strip() for ln in m.group(1).splitlines() if ln.strip() and not ln.strip().startswith("#")]
        non_path = [ln for ln in deps if "path =" not in ln]
        if non_path:
            print(f"FAIL: non-std external dependencies in {toml}: {non_path}", file=sys.stderr)
            sys.exit(1)

print("Policy & std-only checks OK")
PY

echo "[2/6] Verifying deterministic dataset manifest (SHA-256)..."
uv run --with numpy python3 data/build_dataset.py --check

echo "[3/6] Verifying Pure Rust workspace (fmt, clippy -D warnings, release tests, build)..."
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo build --release

echo "[4/6] Verifying Apple Silicon ARM64+NEON Mach-O determinism & IEEE-754 C baseline..."
mkdir -p build
python3 -m silicon.kernel_xtlogit --out build/silicon_xtlogit
python3 -m silicon.kernel_xtlogit --out "$TMP_ARM"
cmp -s build/silicon_xtlogit "$TMP_ARM" || { echo "FAIL: silicon binary not byte-reproducible" >&2; exit 1; }
codesign -vvv build/silicon_xtlogit >/dev/null
if [ -n "$(nm -u build/silicon_xtlogit 2>/dev/null || true)" ]; then
    echo "FAIL: undefined symbols in build/silicon_xtlogit" >&2
    exit 1
fi
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/xtlogit.c -lm -o build/c_xtlogit

echo "[5/6] Running ruff lint + pytest hygiene and numerical parity suites..."
uvx ruff check --no-cache silicon/ baselines/ tests/ benchmarks/ data/
uv run --with pytest,numpy,scipy,statsmodels pytest -q

echo "[6/6] Running idempotent benchmark check into temporary receipt..."
uv run --with numpy,scipy python3 benchmarks/run_benchmarks.py --check --out "$TMP_RES"
python3 - "$TMP_RES" benchmarks/results.json <<'PY'
import json, math, sys

live = json.loads(open(sys.argv[1], encoding="utf-8").read())
committed = json.loads(open(sys.argv[2], encoding="utf-8").read())

for eng, stats in live["workloads"]["scale"].items():
    med = float(stats["median_ms"])
    assert math.isfinite(med) and med > 0.0, f"invalid timing for {eng}: {med}"

for ek in ("rust_m5", "silicon_m5", "c_m5", "python_m5", "r_m5"):
    for field in ("median_ms", "scale_ms_median", "peak_rss_mib"):
        for src_name, src in (("live", live), ("committed", committed)):
            val = float(src["engines"][ek][field])
            assert math.isfinite(val) and val > 0.0, f"invalid {src_name}.engines.{ek}.{field}: {val}"

assert float(live["parity"]["max_abs_diff"]) <= 1e-10
assert int(live["silicon"]["binary_bytes"]) <= 65536
assert live["silicon"] == committed["silicon"], (live["silicon"], committed["silicon"])
print("Benchmark receipt matches committed silicon metadata & parity constraints")
PY

echo "ALL 6 VERIFICATION GATES PASSED"
