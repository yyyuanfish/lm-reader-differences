"""Post hoc loss-of-information check on real times. No synthetic participants."""

from designs import cache, design_matrix, models, np, out, pd, tid
from simulate import measures, seed


def run():
    d = np.load(cache / "recovery_rows.npz")
    r, w, y = [d[k] for k in ("r", "w", "y")]
    ref = [np.load(cache / ("rec_" + g + ".npz"))["b"] for g in models]
    full = np.concatenate(ref, axis=2)
    x = np.column_stack(
        [design_matrix("released")[:, :3]] + [design_matrix(g)[:, -2:] for g in models]
    )
    X = np.ascontiguousarray(np.column_stack([x[w], y]))
    # Within-passage centering, then full rank regression for each reader by text set.
    group = r * 12 + tid[w]
    assert np.all(np.diff(group) >= 0)

    def fit(ids):
        a = X[ids]
        grp = group[ids]
        ii = np.r_[0, np.flatnonzero(np.diff(grp)) + 1]
        lens = np.diff(np.r_[ii, len(a)])
        mean = np.add.reduceat(a, ii, axis=0) / lens[:, None]
        a -= np.repeat(mean, lens, axis=0)
        m = np.zeros((871 * 12, 10, 10))
        for j in range(10):
            col = np.add.reduceat(a[:, j : j + 1] * a[:, j:], ii, axis=0)
            m[grp[ii], j, j:] = col
            m[grp[ii], j:, j] = col
        t = m.reshape(871, 6, 2, 10, 10).sum(axis=1)
        out = []
        for j in (3, 5, 7):
            ix = [0, 1, 2, j, j + 1]
            q = t[:, :, ix, :]
            out.append(np.linalg.solve(q[:, :, :, ix], q[:, :, :, -1:])[:, :, -2:, 0])
        return np.concatenate(out, axis=2)

    np.testing.assert_allclose(fit(np.arange(len(y))), full, atol=1e-9, rtol=0)

    def corr(b):
        tmp = b - b.mean(0)
        return (tmp[:, 0] * tmp[:, 1]).sum(0) / np.sqrt(
            np.prod((tmp**2).sum(0), axis=0)
        )

    rng = np.random.default_rng(seed + 111)
    totals = np.bincount(r)
    label = [(g, m) for g in models for m in measures[g]]
    results = []
    num = []
    # 50 independent partitions and both complements. Select comparable totals,
    # without consulting the outcome or predictor values.
    for j in range(50):
        rank = np.argsort(group.astype(float) + rng.random(len(y)))
        i = np.flatnonzero(np.r_[True, np.diff(group) != 0])
        lg = np.diff(np.r_[i, len(y)])
        mask = np.zeros(len(y), bool)
        choice = np.arange(len(y)) - np.repeat(i, lg) < np.repeat(
            (lg + rng.integers(2, size=len(i))) // 2, lg
        )
        mask[rank[choice]] = True
        for first in (mask, ~mask):
            b = fit(np.flatnonzero(first))
            cnt = np.bincount(r[first])
            for z in range(5):
                while True:
                    perm = rng.permutation(871)
                    short = perm[:870]
                    long = short[:435]
                    s = cnt[short].sum()
                    f = totals[long].sum()
                    if abs(s - f) <= 0.005 * f:
                        break
                num.append([s, f])
                results.append([corr(b[short]), corr(full[long]), corr(b[long])])
        if j % 10 == 0:
            print("Completed split", j + 1, flush=True)
    totals = np.array(num)
    results = np.array(results)
    records = []
    for j, (pair, measure) in enumerate(label):
        sh, lo, base = results[:, :, j].T
        records.append(
            {
                "pair": pair,
                "measure": measure,
                "comparisons": len(lo),
                "mean_obs_people": totals[:, 0].mean(),
                "mean_obs_words": totals[:, 1].mean(),
                "max_fraction_diff": np.max(np.abs(totals[:, 0] / totals[:, 1] - 1)),
                "baseline_435_half": base.mean(),
                "more_readers_870_half": sh.mean(),
                "more_words_435_full": lo.mean(),
                "mean_difference": (lo - sh).mean(),
                "q025_diff": np.quantile(lo - sh, 0.025),
                "q975_diff": np.quantile(lo - sh, 0.975),
                "fraction_higher": (lo > sh).mean(),
                "full_cohort_r": corr(full)[j],
            }
        )
    df = pd.DataFrame(records)
    df.to_csv(out / "observed_thinning.csv", index=False, float_format="%.10g")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
