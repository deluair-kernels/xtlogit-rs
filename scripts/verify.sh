#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TMP_ARM="$(mktemp "${TMPDIR:-/tmp}/xtlogit_silicon.XXXXXX")"
cleanup() {
    rm -f "$TMP_ARM"
}
trap cleanup EXIT

echo "[1/6] Zero CI-cost, zero-leakage, and std-only Rust core policy checks..."
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -type f 2>/dev/null || true)" ]; then
    echo "FAIL: .github/workflows must be absent" >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
fi

python3 - <<'PY'
import pathlib, re, sys, subprocess

root = pathlib.Path(".")
# Dynamically assembled patterns so verify.sh itself stays leakage-free
p_user_dir = "/" + "Users" + "/"
p_vol_dir = "/" + "Volumes" + "/"
p_home_dir = "/" + "home" + "/" + "rat" + "na"
p_host_a = "dulal" + "m5"
p_host_b = "agent" + "box"
p_email = "deluair" + "bb@"
bad_tokens = [p_user_dir, p_vol_dir, p_home_dir, p_host_a, p_host_b, p_email]

tracked = subprocess.check_output(["git","ls-files","-z"]).decode().split("\0")
junk={".status",".prompt.txt",".runner.sh",".run.log",".events.jsonl",".last.md","target","__pycache__"}
for name in filter(None,tracked):
    p=pathlib.Path(name)
    if junk.intersection(p.parts) or p.suffix in {".DONE",".log",".dta"}:
        sys.exit(f"runner file tracked: {name}")
    if not p.is_file() or p.stat().st_size>3_000_000:
        sys.exit(f"missing or oversized file: {name}")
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

for toml in (root / "crates" / "xtlogit-core").rglob("Cargo.toml"):
    txt = toml.read_text(encoding="utf-8")
    m = re.search(r"\[dependencies\]\s*(.*?)(\n\[|\Z)", txt, re.S)
    if m:
        deps = [ln.strip() for ln in m.group(1).splitlines() if ln.strip() and not ln.strip().startswith("#")]
        non_path = [ln for ln in deps if "path =" not in ln]
        if non_path:
            print(f"FAIL: non-std external dependencies in {toml}: {non_path}", file=sys.stderr)
            sys.exit(1)

print("Policy and std-only core checks OK")
PY

echo "[2/6] Verifying deterministic dataset manifest (SHA-256)..."
uv run --with numpy python3 data/build_dataset.py --check

echo "[3/6] Verifying Pure Rust workspace (fmt, clippy -D warnings, release tests, build)..."
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo build --locked --release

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

echo "[6/6] Rechecking the measured NLS receipt against all five local engines..."
"${SOTA_PYTHON:-/tmp/sota-venv/bin/python}" benchmarks/run_benchmarks.py --check
echo "ALL 6 VERIFICATION GATES PASSED"
