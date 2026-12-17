"""Rebuild the pilot design once. Store reader-level matrices locally only."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "alignment"))
from design import build, cache
from shared import base, stim, tid, variables

out = ROOT / "results" / "recovery"
out.mkdir(exist_ok=True, parents=True)
models = {
    "released": ("GPT2", "XGLM"),
    "compact": ("qwen25", "smol1"),
    "gpt": ("GPT2", "gpt_nae"),
}


def design_matrix(group):
    z = variables(base + list(models[group]), blend=group != "gpt")
    return np.ascontiguousarray(stim @ z[:, 1:-1])


def matrix(X, W):
    a = X[W]
    j = np.unique(tid[W], return_inverse=True)[1]
    return np.column_stack((np.eye(j.max() + 1)[j], a))


def compute(group, r, w, y, drawn, order):
    n = 871
    x = design_matrix(group)
    b = np.empty((n, 2, 2))
    sig = np.empty((n, 2))
    inv = np.empty((3, n, 2, 2, 2))
    per_half = np.empty((3, n, 2), int)
    q = np.empty((len(y), 2))
    residual = np.empty_like(y)
    for i, ii in enumerate(order):
        a, h = divmod(i, 2)
        for z, use in enumerate((ii, ii[drawn[ii]], ii[~drawn[ii]])):
            m = matrix(x, w[use])
            g = np.linalg.inv(m.T @ m)
            per_half[z, a, h] = len(m)
            inv[z, a, h] = g[-2:, -2:]
            if z:
                continue
            P = g @ m.T
            v = P @ y[ii]
            e = y[ii] - m @ v
            b[a, h] = v[-2:]
            sig[a, h] = np.sqrt(e @ e / (len(e) - len(v)))
            q[ii] = P[-2:].T
            residual[ii] = e
    assert per_half[0].sum() == 791855 and np.array_equal(
        per_half[0], per_half[1] + per_half[2]
    )
    F = inv * sig[None, :, :, None, None] ** 2
    # Pooled residual spread after projecting out every other regressor.
    spread = np.sqrt((1 / np.diagonal(inv[0], axis1=-1, axis2=-2)).sum((0, 1)) / len(y))
    np.savez(
        cache / ("rec_" + group + ".npz"),
        cov=F,
        counts=per_half,
        b=b,
        spread=spread,
        sig=sig,
        Q=q,
        res=residual,
    )
    return b, F, spread, sig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--reuse-rows", action="store_true")
    opt = parser.parse_args()
    fp = cache / "recovery_rows.npz"
    if not opt.reuse_rows:
        r, w, y = build(opt.data_dir, True, recovery_rows=True)
        np.savez(fp, r=r, w=w.astype("int16"), y=y)
    data = np.load(fp)
    r, w, y = [data[k] for k in ("r", "w", "y")]
    index = 2 * r + tid[w] % 2
    order = np.split(
        np.argsort(index, kind="stable"), np.cumsum(np.bincount(index))[:-1]
    )
    # Make two complementary thinnings for each reader / passage.
    draw = np.zeros(len(y), bool)
    rng = np.random.default_rng(20261217)
    key = r * 12 + tid[w]
    for a in np.split(np.argsort(key, kind="stable"), np.cumsum(np.bincount(key))[:-1]):
        draw[rng.permutation(a)[: (len(a) + rng.integers(2)) // 2]] = True
    reference = pd.read_csv(ROOT / "results/alignment/stability.csv")
    rows = []
    for g in models:
        b, F, spread, sig = compute(g, r, w, y, draw, order)
        for j, measure in enumerate(
            ("M", "D") if g != "gpt" else ("surprisal", "entropy")
        ):
            d = reference[
                (reference.analysis == g) & (reference.measure == measure)
            ].iloc[0]
            obs = float(np.corrcoef(b[:, :, j].T)[0, 1])
            np.testing.assert_allclose(obs, d.r, atol=1e-9, rtol=0)
            sdev = b[:, :, j].std(0, ddof=1)
            np.testing.assert_allclose(sdev, [d.sd_A, d.sd_B], atol=1e-9, rtol=0)
            noisesd = np.sqrt(F[0, :, :, j, j].mean(0))
            rows.append(
                {
                    "pair": g,
                    "measure": measure,
                    "observed_r": obs,
                    "partial_x_sd": spread[j],
                    "observed_sd_A": sdev[0],
                    "observed_sd_B": sdev[1],
                    "model_noise_sd_A": noisesd[0],
                    "model_noise_sd_B": noisesd[1],
                    "median_resid_sd": np.median(sig),
                    "moment_tau": np.sqrt(max(0, (sdev**2 - noisesd**2).mean())),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration.csv", index=False, float_format="%.10g")
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
