"""Whole-passage sensitivity check in the fixed subset with data in all 12 texts."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from designs import base, models, out, variables
from shared import A, B, C, S, cor, solve, trans
from simulate import measures, seed


def main():
    counts = S[..., 0, 0].T
    valid = (counts > 0).all(axis=1)
    assert valid.sum() == 144
    counts = counts[valid]
    names = [(group, m) for group in models for m in measures[group]]
    mats = [
        trans(C[:, valid], variables(base + list(cols), blend=(group != "gpt"))[1:, 1:])
        for group, cols in models.items()
    ]

    def slopes(idx):
        return np.column_stack([solve(v[list(idx)].sum(0))[:, -2:] for v in mats])

    full = slopes(A), slopes(B)
    full_r = cor(*full)
    parts = {i: slopes(i) for side in (A, B) for i in combinations(side, 3)}
    rng = np.random.default_rng(seed + 333)
    pooled = []
    for a, b in product(combinations(A, 3), combinations(B, 3)):
        # Both strategies use exactly 864 reader–passages, not necessarily equal fixations.
        # Average the two random complementary groups of 72 on the long version.
        p, q = np.split(rng.permutation(144), 2)
        long = (cor(full[0][p], full[1][p]) + cor(full[0][q], full[1][q])) / 2
        pooled.append(
            [cor(parts[a], parts[b]), long, np.full(6, counts[:, a + b].sum())]
        )
    short, long, obs = np.stack(pooled).transpose(1, 0, 2)
    assert len(short) == 400 and np.allclose(obs.mean(), counts.sum() / 2)
    records = []
    for j, (g, m) in enumerate(names):
        delta = long[:, j] - short[:, j]
        records.append(
            {
                "pair": g,
                "measure": m,
                "allocations": len(delta),
                "reader_passages": 864,
                "mean_rows_per_arm": obs.mean(),
                "r_144_six": short[:, j].mean(),
                "r_72_twelve": long[:, j].mean(),
                "pooled_r_144_twelve": full_r[j],
                "mean_difference": delta.mean(),
                "fraction_higher": (delta > 0).mean(),
                "q025_diff": np.quantile(delta, 0.025),
                "q975_diff": np.quantile(delta, 0.975),
            }
        )
    df = pd.DataFrame(records)
    df.to_csv(out / "whole_passages.csv", index=False, float_format="%.10g")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
