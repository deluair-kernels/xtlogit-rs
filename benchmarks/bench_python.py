"""Independent exact conditional Newton fit by enumerating short strata with NumPy."""

import itertools
import sys
import time

import numpy as np
from scipy.special import logsumexp

data = np.loadtxt(sys.argv[1], skiprows=1, delimiter=",")
start = time.perf_counter_ns()
offsets = np.r_[0, 1 + np.flatnonzero(np.diff(data[:, 0])), len(data)]
sizes = np.diff(offsets)
counts = np.add.reduceat(data[:, 2], offsets[:-1]).astype(int)
blocks = []
for t in np.unique(sizes):
    for m in range(1, t):
        at = offsets[:-1][(sizes == t) & (counts == m)]
        if not len(at):
            continue
        rows = data[at[:, None] + np.arange(t)]
        x = rows[:, :, 3:]
        observed = (x * rows[:, :, 2:3]).sum(axis=1)
        choices = np.array(list(itertools.combinations(range(t), m)))
        design = np.zeros((len(choices), t))
        design[np.arange(len(choices))[:, None], choices] = 1
        blocks.append(design @ x - observed[:, None, :])

beta = np.zeros(3)
for iteration in range(100):
    ll = 0.0
    score = np.zeros(3)
    info = np.zeros((3, 3))
    for block in blocks:
        logits = block @ beta
        den = logsumexp(logits, axis=1)
        ll -= den.sum()
        prob = np.exp(logits - den[:, None])
        weighted = block * prob[:, :, None]
        mean = weighted.sum(axis=1)
        score -= mean.sum(axis=0)
        info += block.reshape(-1, 3).T @ weighted.reshape(-1, 3) - mean.T @ mean
    step = np.linalg.solve(info, score)
    if np.max(np.abs(step)) < 1e-13:
        break
    beta += step
else:
    raise RuntimeError("Newton did not converge")
se = np.sqrt(np.diag(np.linalg.inv(info)))
print("ELAPSED_MS=", (time.perf_counter_ns() - start) / 1e6)
print("LL=", ll)
print("CONVERGED=1")
for j in range(len(beta)):
    print(f"BETA_{j}={beta[j]:.17g}\nSE_{j}={se[j]:.17g}")
