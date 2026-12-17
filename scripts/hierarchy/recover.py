"""Coefficient-level recovery using a degree-of-freedom adjusted one-step score."""

import numpy as np
from model import Design, J, K, N, fit, save


def one_step(d, between, within):
    """Freeze GLS precision at the empirical fit. Map centered score moments to variance components."""
    h = J * K
    idx = np.triu_indices(K)
    size = len(idx[0])

    def pack(m):
        return m[..., idx[0], idx[1]]

    def expand(x):
        v = np.zeros(x.shape[:-1] + (K, K))
        v[..., idx[0], idx[1]] = x
        v[..., idx[1], idx[0]] = x
        return v

    prec = d.index.dense(np.linalg.inv(d.e + within))
    post = np.linalg.solve(
        np.eye(K) + between @ prec.sum(1), np.broadcast_to(between, (N, K, K))
    )
    z = prec.reshape(N, h, K)
    # Padded block precision, using zeros for missing reader-passage cells.
    m = (-(z @ post) @ z.transpose(0, 2, 1)).reshape(N, J, K, J, K)
    ix = np.arange(J)
    m[:, ix, :, ix, :] += prec.transpose(1, 0, 2, 3)
    xx = m.sum(3)

    def transform(x):
        a = x.reshape(-1, K * K)
        mat = (a.T @ a).reshape(K, K, K, K).transpose(0, 2, 1, 3).reshape(K * K, K * K)
        return pack(
            (expand(np.eye(size)).reshape(size, -1) @ mat.T).reshape(size, K, K)
        ).T

    info = np.block(
        [
            [transform(xx.sum(1)), transform(xx.transpose(0, 1, 3, 2))],
            [transform(xx), transform(m.transpose(0, 1, 3, 2, 4))],
        ]
    )
    km = m.reshape(N, h, h)
    f = np.linalg.inv(km.sum(0))
    # Profile out fixed passage means before subtracting expected quadratic forms.
    proj = m - ((km @ f) @ km).reshape(m.shape)
    df = np.column_stack(
        [pack(proj.sum((1, 3))), pack(proj[:, ix, :, ix, :].sum(0))]
    ).sum(0)
    h_inv = np.linalg.inv(info).T
    base = np.r_[pack(between), pack(within)]

    def score(data):
        v = data.reshape(N, h, -1)
        mu = f @ (km @ v).sum(0)
        a = (km @ (v - mu)).reshape(N, J, K, -1)
        b = a.sum(1).transpose(2, 0, 1)
        c = a.reshape(-1, K, a.shape[-1]).transpose(2, 0, 1)
        moment = np.column_stack(
            [pack(b.transpose(0, 2, 1) @ b), pack(c.transpose(0, 2, 1) @ c)]
        )
        z = (moment - df) @ h_inv + base
        return expand(z[:, :size]), expand(z[:, size:])

    return score


def metrics(v, u, has_g):
    b = v.diagonal(axis1=-1, axis2=-2)
    # Conditional D is undefined for zero population G variance or a nonpositive estimated denominator.
    cond = np.full_like(b[:, 1:3], np.nan)
    keep = (b[:, 0] > 0) & has_g
    cond[keep] = b[keep, 1:3] - v[keep, 0, 1:3] ** 2 / b[keep, 0, None]
    return np.column_stack([b[:, :3], cond, u.diagonal(axis1=-1, axis2=-2)[:, :3]])


def root(x):
    w, q = np.linalg.eigh(x)
    return q * np.sqrt(np.maximum(w, 0))[None, :]


def main():
    d = Design()
    v, u, _, _ = fit(d.index, d.b, d.e)
    score = one_step(d, v, u)
    blank = np.zeros_like(v)
    gen = np.outer(v[0], v[0]) / v[0, 0]

    def plus(val):
        return gen + np.diag([0, val**2, val**2, 0])

    cases = [
        ("noise", blank, blank, 1),
        ("G", gen, blank, 1),
        ("G_U", gen, u, 1),
        ("D_only", np.diag([0, 0.25, 0.25, 0]), blank, 1),
        ("D022", plus(0.22), u, 1),
        ("D050", plus(0.50), u, 1),
        ("D100", plus(1.0), u, 1),
        ("fitted", v, u, 1),
        ("noise105", gen, blank, np.sqrt(1.05)),
        ("U_only", blank, np.eye(K), 1),
    ]
    runs = {}
    for i, (tag, cv, cu, scale) in enumerate(cases):
        rng = np.random.default_rng(23317 + i)
        sample = []
        c1, c2, e = root(cv), root(cu), np.linalg.cholesky(d.e) * scale
        for _ in range(25):
            r = c1 @ rng.standard_normal((N, K, 40))
            a = c2 @ rng.standard_normal((d.n, K, 40))
            y = r[d.index.r] + a + e @ rng.standard_normal((d.n, K, 40))
            sample.append(metrics(*score(d.index.dense(y)), cv[0, 0] > 0))
        runs[tag] = np.concatenate(sample)
        print(tag, np.mean(runs[tag], 0).round(4), flush=True)
    records = []
    labels = ["G", "D1_raw", "D2_raw", "D1_unique", "D2_unique", "U_G", "U_D1", "U_D2"]
    null = ["noise"] * 3 + ["G_U"] * 2 + ["G"] * 3
    for tag, cv, cu, scale in cases:
        truth = metrics(cv[None], cu[None], cv[0, 0] > 0)[0]
        for j, term in enumerate(labels):
            series = runs[tag][:, j]
            if not np.isfinite(truth[j]):
                assert np.isnan(series).all()
                continue
            x = series[np.isfinite(series)]
            assert len(x) == 1000
            threshold = np.quantile(runs[null[j]][:, j], 0.95)
            lo, median, hi = np.quantile(x, [0.025, 0.5, 0.975])
            records.append(
                {
                    "scenario": tag,
                    "measure": term,
                    "repetitions": len(x),
                    "true_variance": truth[j],
                    "noise_multiplier": scale**2,
                    "null_case": null[j],
                    "cutoff": threshold,
                    "detected": int((x > threshold).sum()),
                    "rate": (x > threshold).mean(),
                    "mean": x.mean(),
                    "p025": lo,
                    "median": median,
                    "p975": hi,
                }
            )
    save("recovery", records)
    # Small diagnostic only. Compare on the same draws, not as a second power experiment.
    rng = np.random.default_rng(17301)
    checks = []
    for tag, cv, cu in [
        ("fitted", v, u),
        ("G", gen, blank),
        ("D100", plus(1.0), u),
        ("noise", blank, blank),
        ("estimated", gen, blank),
    ]:
        for rep in range(3):
            y = (
                (rng.standard_normal((N, K)) @ root(cv).T)[d.index.r]
                + rng.standard_normal((d.n, K)) @ root(cu).T
                + (np.linalg.cholesky(d.e) @ rng.standard_normal((d.n, K, 1)))[..., 0]
            )
            err = (
                d.e
                if tag != "estimated"
                else d.e * (rng.chisquare(d.df) / d.df)[:, None, None]
            )
            bb, uu, _, diag = fit(d.index, y, err)
            vals = metrics(bb[None], uu[None], cv[0, 0] > 0)[0]
            approx = metrics(*score(d.index.dense(y[..., None])), cv[0, 0] > 0)[0]
            record = dict(scenario=tag, draw=rep + 1, **diag)
            for i, key in enumerate(labels):
                for estimator, z in [("ML", vals), ("one_step", approx)]:
                    record[estimator + "_" + key] = z[i] if np.isfinite(z[i]) else ""
            checks.append(record)
            print(tag, rep, diag, flush=True)
    save("refits", checks)


if __name__ == "__main__":
    main()
