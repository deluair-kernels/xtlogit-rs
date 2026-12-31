"""Deterministic XTLOGT01 binary dataset generator and SHA-256 manifest verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys

import numpy as np

DATA_DIR = pathlib.Path(__file__).resolve().parent
MANIFEST_PATH = DATA_DIR / "manifest.json"
MAGIC = b"XTLOGT01"


def write_xtlogt01(
    path: pathlib.Path,
    x: np.ndarray,
    y: np.ndarray,
    panel_offsets: np.ndarray,
    time_ids: np.ndarray,
    n_quad: int,
    model_mode: int,
    max_iter: int,
    tol: float,
) -> None:
    n_obs, k_covs = x.shape
    n_panels = len(panel_offsets) - 1
    assert y.shape == (n_obs,)
    assert time_ids.shape == (n_obs,)
    header = struct.pack(
        "<8s6Qd",
        MAGIC,
        n_obs,
        k_covs,
        n_panels,
        n_quad,
        model_mode,
        max_iter,
        tol,
    )
    assert len(header) == 64
    payload = (
        np.ascontiguousarray(x, dtype="<f8").tobytes()
        + np.ascontiguousarray(y, dtype="<f8").tobytes()
        + np.ascontiguousarray(panel_offsets, dtype="<u8").tobytes()
        + np.ascontiguousarray(time_ids, dtype="<u4").tobytes()
    )
    path.write_bytes(header + payload)


def simulate_panel(
    seed: int,
    n_panels: int,
    t_len: int,
    k_covs: int,
    include_intercept: bool,
    sigma_u: float,
    probit: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_obs = n_panels * t_len
    x = np.empty((n_obs, k_covs), dtype=np.float64)
    y = np.empty(n_obs, dtype=np.float64)
    time_ids = np.tile(np.arange(t_len, dtype=np.uint32), n_panels)
    panel_offsets = np.arange(0, n_obs + 1, t_len, dtype=np.uint64)

    true_beta = np.array([-0.35, 0.85, -0.65, 0.45, -0.30, 0.25][:k_covs], dtype=np.float64)
    if not include_intercept:
        true_beta = np.array([0.85, -0.65, 0.45, -0.30, 0.25, 0.20][:k_covs], dtype=np.float64)

    u = rng.normal(0.0, sigma_u, size=n_panels)
    idx = 0
    for g in range(n_panels):
        ug = u[g]
        for t in range(t_len):
            col0 = 0
            if include_intercept:
                x[idx, 0] = 1.0
                col0 = 1
            for c in range(col0, k_covs):
                base = rng.normal(0.0, 1.0)
                if c == col0:
                    x[idx, c] = 0.2 * np.sin(0.5 * t) + base
                else:
                    x[idx, c] = base
            eta = float(x[idx] @ true_beta) + ug
            if probit:
                # Normal CDF via erf approximation using numpy/math
                import math

                p = 0.5 * (1.0 + math.erf(eta / math.sqrt(2.0)))
            else:
                p = 1.0 / (1.0 + np.exp(-eta))
            y[idx] = 1.0 if rng.uniform() < p else 0.0
            idx += 1

    return x, y, panel_offsets, time_ids


def build_all() -> dict:
    specs = [
        {
            "file": "data/xtlogit_scale_20k.bin",
            "seed": 20261231,
            "n_panels": 2000,
            "t_len": 10,
            "k_covs": 6,
            "include_intercept": True,
            "sigma_u": 0.9,
            "n_quad": 12,
            "model_mode": 0,
            "max_iter": 100,
            "tol": 1e-9,
            "probit": False,
        },
        {
            "file": "data/xtlogit_parity_re.bin",
            "seed": 101,
            "n_panels": 150,
            "t_len": 8,
            "k_covs": 4,
            "include_intercept": True,
            "sigma_u": 0.85,
            "n_quad": 12,
            "model_mode": 0,
            "max_iter": 100,
            "tol": 1e-10,
            "probit": False,
        },
        {
            "file": "data/xtlogit_parity_fe.bin",
            "seed": 202,
            "n_panels": 150,
            "t_len": 8,
            "k_covs": 3,
            "include_intercept": False,
            "sigma_u": 0.95,
            "n_quad": 12,
            "model_mode": 1,
            "max_iter": 100,
            "tol": 1e-10,
            "probit": False,
        },
        {
            "file": "data/xtlogit_parity_probit.bin",
            "seed": 303,
            "n_panels": 150,
            "t_len": 8,
            "k_covs": 4,
            "include_intercept": True,
            "sigma_u": 0.75,
            "n_quad": 12,
            "model_mode": 2,
            "max_iter": 100,
            "tol": 1e-10,
            "probit": True,
        },
    ]

    entries = []
    for sp in specs:
        out_path = DATA_DIR.parent / sp["file"]
        x, y, offsets, tids = simulate_panel(
            seed=sp["seed"],
            n_panels=sp["n_panels"],
            t_len=sp["t_len"],
            k_covs=sp["k_covs"],
            include_intercept=sp["include_intercept"],
            sigma_u=sp["sigma_u"],
            probit=sp["probit"],
        )
        write_xtlogt01(
            out_path,
            x,
            y,
            offsets,
            tids,
            n_quad=sp["n_quad"],
            model_mode=sp["model_mode"],
            max_iter=sp["max_iter"],
            tol=sp["tol"],
        )
        raw = out_path.read_bytes()
        entries.append(
            {
                "file": sp["file"],
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "n_obs": int(x.shape[0]),
                "k_covs": int(x.shape[1]),
                "n_panels": int(len(offsets) - 1),
                "n_quad": sp["n_quad"],
                "model_mode": sp["model_mode"],
            }
        )

    manifest = {"format": "XTLOGT01", "files": entries}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_manifest() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        target = DATA_DIR.parent / entry["file"]
        if not target.is_file():
            raise FileNotFoundError(f"Missing dataset file: {target}")
        raw = target.read_bytes()
        if len(raw) != entry["size_bytes"]:
            raise ValueError(f"Size mismatch for {entry['file']}: {len(raw)} != {entry['size_bytes']}")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {entry['file']}: {digest} != {entry['sha256']}")
    print(f"Verified {len(manifest['files'])} XTLOGT01 dataset receipts.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or check XTLOGT01 datasets")
    parser.add_argument("--check", action="store_true", help="Verify manifest SHA-256 receipts")
    args = parser.parse_args()
    if args.check:
        try:
            check_manifest()
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        manifest = build_all()
        print(f"Generated {len(manifest['files'])} XTLOGT01 fixtures and {MANIFEST_PATH}.")


if __name__ == "__main__":
    main()
