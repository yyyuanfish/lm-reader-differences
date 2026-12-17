"""Equal-quota, word-priority subsampling of the filtered eye-tracking design."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/alignment"))
from shared import (
    A,
    B,
    S,
    base,
    cache,
    center,
    cor,
    n,
    names,
    pairs,
    solve,
    stim,
    tid,
    trans,
    variables,
)

out = ROOT / "results/selection"
local = ROOT / "analysis_outputs/selection"
for d in [out, local]:
    d.mkdir(exist_ok=True, parents=True)
seed = 20261218
grid = np.array([0.0, 0.1, 0.25, 0.50, 0.75, 1.0])


# Raw sufficient statistics are projected into training-only coordinates for prediction.
def read_rows():
    d = np.load(cache / "recovery_rows.npz")
    return d["r"].astype(int), d["w"].astype(int), d["y"]


def prepare(pair, tight=False):
    feat = base + list(pairs[pair])
    r, w, y = read_rows()
    g = r * 12 + tid[w]
    assert np.all(np.diff(g) >= 0) and len(y) == 791855
    cols = [names.index(k) for k in ["one"] + feat + ["y"]]
    mat = stim[:, cols].copy()
    # Replace the outcome placeholder with zero, then insert each reader's actual time.
    mat[:, -1] = 0
    v = mat[w]
    v[:, -1] = y
    # All sampling scores use just the words in the current text, even inside inner CV.
    attr = np.zeros((len(stim), 7))
    strata = np.zeros(len(stim), dtype=int)
    for t in range(12):
        idx = tid == t
        length, freq, position, x1, x2 = mat[idx, 1:6].T
        a, b = [(x - x.mean()) / x.std() for x in (x1, x2)]
        d = (a - b) / 2
        m = (a + b) / 2
        code = np.digitize(length, [4, 7])
        for x in [freq, position]:
            code = 2 * code + (x > np.median(x))
        code = 2 * code + (d >= 0)
        if tight:
            code = 3 * code + np.digitize(m, np.quantile(m, [1 / 3, 2 / 3]))
        strata[idx] = code
        attr[idx] = np.column_stack((length, freq, position, m, d, abs(d), d * d))
    code = g * 100 + strata[w]
    seq = np.argsort(code, kind="stable")
    fst = np.flatnonzero(np.r_[True, np.diff(code[seq]) != 0])
    ends = np.r_[fst[1:], len(w)]
    size = ends - fst
    cell = np.empty_like(seq)
    cell[seq] = np.repeat(np.arange(len(size)), size)
    group = g[seq[fst]]
    begin = fst[np.r_[True, np.diff(group) != 0]]
    offset = np.repeat(
        begin,
        np.diff(np.r_[np.flatnonzero(np.r_[True, np.diff(group) != 0]), len(group)]),
    )

    def ranks(key):
        order = np.argsort(cell + (key[w] + 0.25) / (len(key) + 1))
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order)) - np.repeat(fst, size)
        return rank

    high = ranks(np.argsort(np.argsort(-attr[:, 5], kind="stable")))

    def sample(draw, frac):
        rng = np.random.default_rng([seed, draw])
        random = ranks(rng.permutation(len(stim)))
        # Systematic randomized rounding sums to the requested budget per reader/text.
        # Each stratum is assigned either floor(f*N) or ceil(f*N) in both conditions.
        shift = rng.random(n * 12)[group]
        quota = (
            np.floor((ends - offset) * frac + shift)
            - np.floor((fst - offset) * frac + shift)
        ).astype(int)
        k = quota[cell]
        i, j = random < k, high < k
        assert np.array_equal(np.bincount(cell[i], minlength=len(size)), quota)
        assert np.array_equal(np.bincount(cell[j], minlength=len(size)), quota)
        return i, j

    def moments(mask):
        x = v[mask]
        gg = g[mask]
        ids = np.flatnonzero(np.r_[True, np.diff(gg) != 0])
        a = np.zeros((12 * n, 7, 7))
        for i in range(7):
            z = np.add.reduceat(x[:, i : i + 1] * x[:, i:], ids, axis=0)
            a[gg[ids], i, i:] = z
            a[gg[ids], i:, i] = z
        return a.reshape(n, 12, 7, 7).transpose(1, 0, 2, 3)

    scale = attr[w].std(0)

    def balance(mask):
        return np.bincount(w[mask], minlength=len(stim)) @ attr / mask.sum()

    ref = S[:, :, cols, :][:, :, :, cols]
    z = {
        (tuple(t)): variables(feat, t, True)[cols]
        for h in (A, B)
        for t in [h] + [h[h != k] for k in h]
    }
    Z = variables(feat, blend=True)[cols]
    full = trans(ref, Z)
    direct = trans(moments(np.ones(len(w), dtype=bool)), Z)
    np.testing.assert_allclose(direct, full, atol=2e-8, rtol=1e-10)

    def slopes(T):
        c = center(trans(T, Z))
        q = np.stack([c[ix].sum(0) for ix in (A, B)], axis=1)
        inv = np.linalg.inv(q[..., :-1, :-1])
        # Columns M and D after adjusting lexical effects and passage intercepts.
        return (inv @ q[..., :-1, -1:])[..., -2:, 0], np.diagonal(
            inv, axis1=-2, axis2=-1
        )[..., -2:]

    def predict(T):
        return np.stack(
            [predict_one(T, ref, z, train, test) for train, test in [(A, B), (B, A)]]
        )

    return sample, moments, balance, scale, slopes, predict, ref


def fit(u):
    # Reader intercepts and a shared set of lexical, M and D slopes.
    q = center(u)
    b = np.zeros((n, 7))
    b[:, -1] = -1
    b[:, 1:6] = solve(q.sum(0))
    b[:, 0] = -(u[:, 0] * b).sum(1) / u[:, 0, 0]
    return q, b


def adjust(u, q, b, j):
    d = np.zeros_like(b)
    d[:, j] = -(q[:, j - 1] * b[:, 1:]).sum(1) / q[:, j - 1, j - 1]
    d[:, 0] = -d[:, j] * u[:, 0, j] / u[:, 0, 0]
    return d


def dot(q, a, b):
    return ((q @ a[..., None])[..., 0] * b).sum(-1)


methods = [
    "shared",
    "personal_D",
    "personal_M",
    "personal_MD",
    "fixed_D",
    "personal_controls",
    "lexical_M",
    "lexical_MD",
]


def predict_one(T, ref, z, train, test):
    def block(ids, x):
        Z = z[tuple(ids)]
        u = trans(T[ids].sum(0), Z)
        assert u[:, 0, 0].min() > 0
        q, b = fit(u)
        return [u, q, b, trans(x, Z)]

    U, Q, B0, V = block(train, ref[test].sum(0))
    inner = [block(train[train != k], T[k]) for k in train]
    # Only selected rows enter validation. All unselected test words remain in V.
    weights = []

    def step(idx, prev, store):
        ab = np.zeros(2)
        for fold in inner:
            u, q, b, v = fold
            if idx == "lex":
                d = np.zeros_like(b)
                d[:, 1:4] = np.linalg.solve(q[:, :3, :3], -(q[:, :3] @ b[:, 1:, None]))[
                    :, :, 0
                ]
                d[:, 0] = -(u[:, 0] * d).sum(1) / u[:, 0, 0]
            else:
                d = adjust(u, q, b, idx)
            ab += dot(v, b, d).sum(), dot(v, d, d).sum()
            fold.append(d)
        a = grid[np.argmin(2 * grid * ab[0] + grid**2 * ab[1])]
        weights.append(a)
        for fold in inner:
            d = fold.pop()
            if store:
                fold[2] = fold[2] + a * d
        if idx == "lex":
            change = np.zeros_like(prev)
            change[:, 1:4] = np.linalg.solve(
                Q[:, :3, :3], -(Q[:, :3] @ prev[:, 1:, None])
            )[:, :, 0]
            change[:, 0] = -(U[:, 0] * change).sum(1) / U[:, 0, 0]
        else:
            change = adjust(U, Q, prev, idx)
        return prev + a * change

    D = step(5, B0, False)
    M = step(4, B0, True)
    MD = step(5, M, False)
    fixed = B0 + 0.10 * adjust(U, Q, B0, 5)
    for fold in inner:
        fold[2] = fit(fold[0])[1]
    lex = step("lex", B0, True)
    lm = step(4, lex, True)
    lmd = step(5, lm, False)
    coef = np.stack([B0, D, M, MD, fixed, lex, lm, lmd])
    np.testing.assert_allclose((coef * U[:, 0]).sum(-1), 0, atol=1e-7)
    errors = dot(V, coef, coef)
    assert np.isfinite(errors).all() and (errors >= -1e-8).all()
    return np.vstack(
        [errors, np.broadcast_to(np.array(weights)[:, None], (len(weights), n))]
    )


def run(pair, tight, draws):
    import time

    t = time.monotonic()
    sample, moments, balance, scale, slopes, predict, ref = prepare(pair, tight)
    full_b, _ = slopes(ref)
    baseline = predict(ref)
    check = pd.read_csv(ROOT / "results/alignment/prediction.csv")
    stability = pd.read_csv(ROOT / "results/alignment/stability.csv")
    for j, name in enumerate(["M", "D"]):
        row = stability.query("analysis==@pair and measure==@name").iloc[0]
        np.testing.assert_allclose(
            cor(full_b[:, 0, j], full_b[:, 1, j]), row.r, atol=1e-9
        )
    for j, name in enumerate(methods):
        if name == "fixed_D":
            continue
        wanted = {
            "shared": "both",
            "lexical_M": "lexical_plus_M",
            "lexical_MD": "lexical_plus_MD",
        }.get(name, name)
        row = check[(check["analysis"] == pair) & (check["method"] == wanted)].iloc[0]
        np.testing.assert_allclose(
            np.sqrt(baseline[:, j].sum() / 791855), row.rmse, atol=2e-10, rtol=0
        )
    print("Full-data recovery OK", pair, tight, flush=True)
    for frac, reps in [(0.50, draws)] + (
        [] if tight else [(0.25, draws // 2), (0.75, draws // 2)]
    ):
        both = []
        scores = []
        precision = []
        bal = []
        counts = []
        overlap = []
        for rep in range(reps):
            a, b = sample(rep, frac)
            overlap.append((a & b).sum() / a.sum())
            T = [moments(m) for m in (a, b)]
            np.testing.assert_array_equal(T[0][:, :, 0, 0], T[1][:, :, 0, 0])
            assert np.max(abs(T[0][:, :, 0, 0] - frac * ref[:, :, 0, 0])) < 1.00001
            counts.append(a.sum())
            bal.append([balance(m) for m in (a, b)])
            val = [slopes(q) for q in T]
            scores.append([v[0] for v in val])
            precision.append([v[1] for v in val])
            both.append([predict(q) for q in T])
            if rep % 10 == 0:
                print(
                    pair, tight, frac, rep, round(time.monotonic() - t, 1), flush=True
                )
        name = pair + ("_tight" if tight else "") + "_" + str(int(100 * frac))
        np.savez(
            local / (name + ".npz"),
            b=scores,
            inv=precision,
            err=np.array(both)[:, :, :, : len(methods)],
            tune=np.array(both)[:, :, :, len(methods) :, 0],
            counts=counts,
            overlap=overlap,
            bal=bal,
            scale=scale,
            full_b=full_b,
            baseline=baseline,
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--draws", type=int, default=50)
    p.add_argument("--pair", choices=list(pairs) + ["both"], default="both")
    p.add_argument("--match", choices=["both", "primary", "tight"], default="both")
    args = p.parse_args()
    for tight in (False, True):
        if args.match != "both" and (args.match == "tight") != tight:
            continue
        for pair in pairs:
            if args.pair == "both" or pair == args.pair:
                run(pair, tight, args.draws if not tight else args.draws // 2)
