"""Two-stage Gaussian measurement model for a common, incomplete reader x passage design."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/hierarchy"
CACHE = ROOT / "analysis_outputs/alignment"
N, J, K = 871, 12, 4
LABELS = ("G", "D1", "D2", "pair_gap")


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), flush=True)


class Index:
    def __init__(self, cells):
        self.r, self.p = divmod(cells, J)
        self.starts = np.flatnonzero(np.r_[1, np.diff(self.r)])
        assert len(self.starts) == N and np.all(np.diff(cells) > 0)

    def sum(self, x):
        return np.add.reduceat(x, self.starts, axis=0)

    def dense(self, x):
        z = np.zeros((N, J) + x.shape[1:])
        z[self.r, self.p] = x
        return z


def products(matrix, starts):
    """Compute grouped X'X, X'y and y'y without materializing row outer products."""
    k = matrix.shape[1]
    h = np.empty((len(starts), k, k))
    for i in range(k):
        v = np.add.reduceat(matrix[:, i : i + 1] * matrix[:, i:], starts, axis=0)
        h[:, i, i:] = v
        h[:, i:, i] = v
    return h


class Design:
    def __init__(self):
        f = np.load(CACHE / "design.npz")
        data = np.load(CACHE / "recovery_rows.npz")
        r, w, y = data["r"].astype(int), data["w"].astype(int), data["y"]
        self.w = w
        self.text = f["t"]
        self.g = r * J + self.text[w]
        assert len(y) == 791855 and np.all(np.diff(self.g) >= 0)
        self.start = np.flatnonzero(np.r_[1, np.diff(self.g)])
        self.cells = self.g[self.start]
        self.index = Index(self.cells)
        self.n = len(self.cells)
        assert self.n == 8177
        cols = [1, 2, 3, 4, 5, 10, 11]
        assert list(f["names"][cols]) == [
            "length",
            "freq",
            "wordnum",
            "GPT2",
            "XGLM",
            "qwen25",
            "smol1",
        ]
        raw = f["stim"][:, cols]
        z = (raw - raw.mean(0)) / raw.std(0)
        a, b, c, d = z[:, 3:].T
        x = np.column_stack(
            (
                np.ones(len(z)),
                z[:, :3],
                (a + b + c + d) / 4,
                (a - b) / 2,
                (c - d) / 2,
                (a + b - c - d) / 4,
            )
        )[w]
        self.total = np.column_stack((x, y))
        self.h = products(self.total, self.start)
        self.df = np.diff(np.r_[self.start, len(y)]) - x.shape[1]
        assert self.df.min() > 0
        inv = np.linalg.inv(self.h[:, :-1, :-1])
        beta = (inv @ self.h[:, :-1, -1:])[..., 0]
        # Compare selected cell fits against independent least squares.
        for j in [0, 1333, 5378, self.n - 1]:
            sl = slice(self.start[j], self.start[j] + self.df[j] + 8)
            np.testing.assert_allclose(
                beta[j], np.linalg.lstsq(x[sl], y[sl], rcond=None)[0], atol=1e-9
            )
        resid = y - (x * np.repeat(beta, self.df + 8, axis=0)).sum(1)
        self.sig = np.add.reduceat(resid**2, self.start) / self.df
        self.scale = 100 * np.sqrt(
            (1 / inv.diagonal(axis1=1, axis2=2)[:, 4:]).sum(0) / len(y)
        )
        self.b = beta[:, 4:] * self.scale
        self.geom = inv[:, 4:, 4:] * np.outer(self.scale, self.scale)
        self.e = self.geom * self.sig[:, None, None]
        self.wts = np.random.default_rng(20261219).multinomial(
            N, np.full(N, 1 / N), size=2000
        )


def psd(a):
    vals, v = np.linalg.eigh((a + a.swapaxes(-1, -2)) / 2)
    return (v * np.maximum(vals[..., None, :], 0)) @ v.swapaxes(-1, -2)


def fit(ix, y, e):
    """Profile fixed passage means. Project both random covariance updates onto the PSD cone."""
    eye = np.eye(K)

    def loss(par):
        between, within = par[0], 3 * par[1]
        cov = e + within
        prec = np.linalg.inv(cov)
        sums = ix.sum(prec)
        h = eye + between @ sums
        post = np.linalg.solve(h, np.broadcast_to(between, h.shape))
        # Precision blocks after integrating out the shared reader effect.
        dense = ix.dense(prec)
        blocks = dense.transpose(0, 1, 3, 2).reshape(N, J * K, K)
        big = np.zeros((J, K, J, K))
        big[np.arange(J), :, np.arange(J), :] = dense.sum(0)
        dt = blocks.transpose(0, 2, 1)
        normal = big.reshape(J * K, J * K) - dt.reshape(-1, J * K).T @ (
            post @ dt
        ).reshape(-1, J * K)
        score = ix.sum(prec @ y[..., None])
        rhs = ix.dense((prec @ (y[..., None] - (post @ score)[ix.r]))[..., 0]).sum(0)
        # A held-out passage has a zero block and contributes no estimates.
        mu = np.linalg.solve(
            normal + np.diag(normal.diagonal() == 0), rhs.ravel()
        ).reshape(J, K)
        resid = (y - mu[ix.p])[..., None]
        prediction = post @ ix.sum(prec @ resid)
        v = prec @ (resid - prediction[ix.r])
        obj = 0.5 * (
            np.linalg.slogdet(cov)[1].sum()
            + np.linalg.slogdet(h)[1].sum()
            + (resid * v).sum()
        )
        s = ix.sum(v)
        gb = 0.5 * (sums - sums @ post @ sums - s @ s.swapaxes(-1, -2)).sum(0)
        gu = 0.5 * (prec - prec @ post[ix.r] @ prec - v @ v.swapaxes(-1, -2)).sum(0)
        return obj, np.stack([gb, 3 * gu]), prediction[..., 0]

    x = np.zeros((2, K, K))
    x[0, 0, 0] = 3.0
    obj, g, pred = loss(x)
    rate = 0.008
    for step in range(120):
        while True:
            xx = psd(x - rate * g)
            fx, gg, pred = loss(xx)
            change = xx - x
            if fx <= obj + 0.0001 * (change * g).sum() + 1e-9:
                break
            rate /= 2
            if rate < 1e-11:
                raise ArithmeticError("line search")
        rate = np.clip(
            (change**2).sum() / max(1e-14, ((gg - g) * change).sum()), 0.00001, 2
        )
        obj, g, x = fx, gg, xx
        if np.max(abs(change)) < 1e-6:
            break
    return (
        x[0],
        3 * x[1],
        pred,
        {
            "iterations": step + 1,
            "projected_gradient": np.max(abs(psd(x - g) - x)),
            "objective": obj,
        },
    )


def corrs(ix, w, a, b):
    pieces = ix.sum(np.column_stack([a, b, a * a, b * b, a * b, np.ones(len(a))]))

    def corr(z):
        u, v, uu, vv, uv = np.split(z[:, :-1] / z[:, -1:], 5, axis=1)
        return (uv - u * v) / np.sqrt((uu - u * u) * (vv - v * v))

    return corr(pieces.sum(axis=0, keepdims=True))[0], np.quantile(
        corr(w @ pieces), [0.025, 0.975], axis=0
    )


def run():
    d = Design()
    summaries = []
    folds = []
    diagnostics = []
    effects = []
    save(
        "design",
        [
            {
                "readers": N,
                "passages": J,
                "cells": d.n,
                "observations": len(d.g),
                "word_positions": len(d.text),
                "min_passages": np.bincount(d.index.r).min(),
                "max_passages": np.bincount(d.index.r).max(),
                "min_records_per_cell": d.df.min() + 8,
            }
        ],
    )
    for pooled in (False, True):
        name = "pooled" if pooled else "separate"
        a, b = np.empty_like(d.b), np.empty_like(d.b)
        for j in range(-1, J):
            tr = d.index.p != j
            ix = Index(d.cells[tr])
            noise = d.e[tr]
            if pooled:
                sig = ix.sum(d.sig[tr] * d.df[tr]) / ix.sum(d.df[tr])
                noise = d.geom[tr] * sig[ix.r, None, None]
            v, u, pred, diag = fit(ix, d.b[tr], noise)
            diagnostics.append(dict(noise=name, held_out=j + 1, **diag))
            alpha = v[0, 1:] / v[0, 0]
            if j == -1:
                for k, term in enumerate(LABELS):
                    cond = v[k, k] - (v[0, k] ** 2 / v[0, 0] if k else 0.0)
                    effects.append(
                        {
                            "noise": name,
                            "term": term,
                            "scale": d.scale[k],
                            "raw_stable_var": v[k, k],
                            "stable_sd_after_G": np.sqrt(max(0.0, cond)),
                            "interaction_sd": np.sqrt(u[k, k]),
                        }
                    )
                print(name, effects[-4:], flush=True)
                continue
            pp = pred[d.index.r[~tr]].copy()
            obs = d.b[~tr].copy()
            for val, output in [(pp, a), (obs, b)]:
                val[:, 1:] -= val[:, :1] * alpha
                output[~tr] = val - val.mean(0)
            rr = np.diag(np.corrcoef(np.column_stack([pp, obs]).T), K)
            folds.append(
                dict(
                    noise=name,
                    held_out=j + 1,
                    n=int((~tr).sum()),
                    **dict(zip(LABELS, rr)),
                )
            )
            print(name, j + 1, rr.round(4), diag, flush=True)
        r, (low, high) = corrs(d.index, d.wts, a, b)
        for i, term in enumerate(LABELS):
            summaries.append(
                {
                    "noise": name,
                    "term": term,
                    "r": r[i],
                    "lo": low[i],
                    "hi": high[i],
                    "positive": sum(
                        row[term] > 0 for row in folds if row["noise"] == name
                    ),
                }
            )
    save("effects", effects)
    save("validation", summaries)
    save("passages", folds)
    save("fits", diagnostics)


if __name__ == "__main__":
    run()
