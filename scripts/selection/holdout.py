"""Post hoc change of holdout after inspecting the two training directions."""

import numpy as np
import pandas as pd
from selection import (
    base,
    local,
    methods,
    names,
    out,
    pairs,
    predict_one,
    prepare,
    seed,
    variables,
)
from shared import boots


def run(pair):
    sample, moments, _, _, _, _, ref = prepare(pair)
    cols = base + list(pairs[pair])
    subset = [names.index(k) for k in ["one"] + cols + ["y"]]
    folds = [(np.delete(np.arange(12), j), np.array([j])) for j in range(12)]
    z = {
        tuple(idx): variables(cols, idx, True)[subset]
        for h, _ in folds
        for idx in [h] + [h[h != i] for i in h]
    }
    data = []
    for j in range(25):
        masks = sample(j, 0.5)
        arms = []
        for mask in masks:
            t = moments(mask)
            arms.append(
                [predict_one(t, ref, z, turn, test)[:3] for turn, test in folds]
            )
        data.append(arms)
        if j % 5 == 0:
            print(pair, j, flush=True)
    np.save(local / (pair + "_hold.npy"), data)


def gains(u):
    return 100 * (1 - np.sqrt(u[..., 1:] / u[..., :1]))


def summarize():
    rows = []
    W = boots(seed + 111)
    for pair in pairs:
        data = np.load(local / (pair + "_hold.npy"))
        for i in range(-1, 12):
            a = data.sum(2) if i == -1 else data[:, :, i]
            val = gains(a.sum(-1))
            sampled = gains(
                (W @ a.transpose(3, 0, 1, 2).reshape(len(W[0]), -1)).reshape(
                    len(W), 25, 2, 3
                )
            )
            for j, measure in enumerate(methods[1:3]):
                dif = val[:, 1, j] - val[:, 0, j]
                lo, hi = np.quantile(
                    (sampled[:, :, 1, j] - sampled[:, :, 0, j]).mean(1), [0.025, 0.975]
                )
                rows.append(
                    {
                        "pair": pair,
                        "method": measure,
                        "test": "pooled" if i == -1 else str(i + 1),
                        "draws": len(dif),
                        "random_gain_pct": val[:, 0, j].mean(),
                        "enriched_gain_pct": val[:, 1, j].mean(),
                        "change_pp": dif.mean(),
                        "lo_pp": lo,
                        "hi_pp": hi,
                    }
                )
    pd.DataFrame(rows).to_csv(
        out / "passage_holdout.csv", index=False, float_format="%.11g"
    )
    print(pd.DataFrame(rows).query('test=="pooled"').round(7).to_string(index=False))


if __name__ == "__main__":
    for pair in pairs:
        run(pair)
    summarize()
