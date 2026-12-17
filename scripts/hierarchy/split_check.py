"""Compare within-passage and cross-passage moments after splitting the retained word positions."""

import numpy as np
from model import LABELS, Design, J, products, save


def main():
    d = Design()
    rows = []
    for size in (8, 1):
        text = d.text
        pos = np.arange(len(text)) - np.repeat(
            np.r_[0, np.cumsum(np.bincount(text))[:-1]], np.bincount(text)
        )
        block = pos // size
        subcell = d.g * 200 + block[d.w]
        ix = np.flatnonzero(np.r_[1, np.diff(subcell)])
        group = np.flatnonzero(np.r_[1, np.diff(d.g[ix])])
        first = d.w[ix]
        assert len(group) == d.n and block.max() < 200
        rng = np.random.default_rng(9912)
        stats = products(d.total, ix)
        parts = []
        skipped = []
        for _ in range(30):
            # In each adjacent pair, randomly choose which goes to the first half.
            left = np.zeros(len(text), bool)
            for j in range(J):
                use = text == j
                bid = block[use]
                flag = rng.integers(0, 2, (bid.max() + 2) // 2)
                left[use] = flag[bid // 2] == bid % 2
            h1 = np.add.reduceat(stats * left[first, None, None], group, axis=0)
            h2 = d.h - h1
            ok = (h1[:, 0, 0] >= 14) & (h2[:, 0, 0] >= 14)
            skipped.append((~ok).sum())

            def half(h, ok=ok):
                inv = np.linalg.inv(h[ok, :-1, :-1])
                v = np.zeros_like(d.b)
                weight = np.zeros_like(v)
                v[ok] = (inv @ h[ok, :-1, -1:])[:, 4:, 0] * d.scale
                weight[ok] = 1 / inv.diagonal(axis1=1, axis2=2)[:, 4:] / d.scale**2
                w, x = d.index.dense(weight), d.index.dense(v)
                return w, x - (w * x).sum(0, keepdims=True) / w.sum(0, keepdims=True)

            w1, x1 = half(h1)
            w2, x2 = half(h2)
            den = (w1 * w2).sum(1)
            same = (w1 * w2 * x1 * x2).sum(1)
            other = (w1 * x1).sum(1) * (w2 * x2).sum(1) - same
            wt = w1.sum(1) * w2.sum(1) - den
            parts.append((same, den, other, wt))
        a, c, b, e = np.mean(parts, axis=0)
        stable = b.sum(0) / e.sum(0)
        extra = a.sum(0) / c.sum(0) - stable
        boot = (d.wts @ b) / (d.wts @ e)
        boot_u = (d.wts @ a) / (d.wts @ c) - boot
        for j, term in enumerate(LABELS):
            lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
            ulo, uhi = np.quantile(boot_u[:, j], [0.025, 0.975])
            rows.append(
                {
                    "block_size": size,
                    "term": term,
                    "splits": 30,
                    "mean_cells_excluded": np.mean(skipped),
                    "stable_var": stable[j],
                    "lo": lo,
                    "hi": hi,
                    "extra_var": extra[j],
                    "extra_lo": ulo,
                    "extra_hi": uhi,
                }
            )
            print(rows[-1], flush=True)
        del stats
    save("split_check", rows)


if __name__ == "__main__":
    main()
