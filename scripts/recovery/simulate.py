"""Monte Carlo study of estimating cross-passage correlations. Run after designs.py."""

from designs import cache, models, np, out, pd

R = 500
seed = 20261217
measures = {
    "released": ["M", "D"],
    "compact": ["M", "D"],
    "gpt": ["surprisal", "entropy"],
}
cal = pd.read_csv(out / "calibration.csv")


def base_moments(u, e):
    # The covariance of these four basic variates lets us reuse identical random draws
    # for all signal scales and target correlations. Predictor means cancel in Pearson r.
    a = np.stack([u[:, :, 0], u[:, :, 1], e[:, :, 0], e[:, :, 1]], axis=-1)
    a -= a.mean(axis=1, keepdims=True)
    return np.einsum("bnki,bnkj->bkij", a, a) / (a.shape[1] - 1)


def from_cov(V, rho, tau, nv):
    # shape: replicate, predictor. A = tau*u, B = tau*(rho*u + h*v).
    h = np.sqrt(1 - rho * rho)
    aa = V[:, :, 0, 0]
    bb = V[:, :, 1, 1]
    ab = V[:, :, 0, 1]
    ta = aa * tau**2
    tb = (rho**2 * aa + 2 * rho * h * ab + h * h * bb) * tau**2
    tab = (rho * aa + h * ab) * tau**2
    va = ta + V[:, :, 2, 2] + 2 * tau * V[:, :, 0, 2]
    vb = tb + V[:, :, 3, 3] + 2 * tau * (rho * V[:, :, 0, 3] + h * V[:, :, 1, 3])
    cv = (
        tab
        + tau * (V[:, :, 0, 3] + rho * V[:, :, 0, 2] + h * V[:, :, 1, 2])
        + V[:, :, 2, 3]
    )
    r = cv / np.sqrt(va * vb)
    real = (rho * aa + h * ab) / np.sqrt(
        aa * (rho**2 * aa + 2 * rho * h * ab + h * h * bb)
    )
    # Oracle diagnostic assumes exact average measurement noise, no cross-half error covariance.
    pred = np.where(
        (va > nv[0]) & (vb > nv[1]),
        cv / np.sqrt(np.maximum((va - nv[0]) * (vb - nv[1]), 1e-100)),
        np.nan,
    )
    valid = np.abs(pred) <= 1
    return r, real, valid, pred


def summary(key, condition, v, nv, truth, tau, dataset, n, rows, scheme="gaussian"):
    rho = np.array(truth)
    tau = np.array(tau)
    r, real, valid, pred = from_cov(v, rho, tau, nv)
    observed = cal[cal.pair == key].observed_r.to_numpy()
    rec = []
    if not np.any(tau == 0):
        for j, var in enumerate(measures[key]):
            est = r[:, j]
            actual = real[:, j]
            z = pred[valid[:, j], j]
            rec.append(
                {
                    "pair": key,
                    "design": dataset,
                    "measure": var,
                    "noise": scheme,
                    "mode": condition,
                    "people": n,
                    "obs": rows,
                    "words": rows / n,
                    "true_r": rho[j],
                    "other_r": rho[1 - j],
                    "tau": tau[j],
                    "reps": len(est),
                    "mean": est.mean(),
                    "sd": est.std(ddof=1),
                    "q025": np.quantile(est, 0.025),
                    "q975": np.quantile(est, 0.975),
                    "bias": est.mean() - rho[j],
                    "bias_vs_real": (est - actual).mean(),
                    "rmse": np.sqrt(((est - rho[j]) ** 2).mean()),
                    "rmse_vs_real": np.sqrt(((est - actual) ** 2).mean()),
                    "mcse_mean": est.std(ddof=1) / np.sqrt(len(est)),
                    "slope_noise_sd": np.sqrt(nv[:, j].mean()),
                    "oracle_valid": len(z) / len(est),
                    "oracle_rmse_if_valid": np.sqrt(np.mean((z - rho[j]) ** 2))
                    if len(z)
                    else np.nan,
                }
            )
    gap = r[:, 0] - r[:, 1]
    cut = observed[0] - observed[1]
    dif = {
        "pair": key,
        "design": dataset,
        "noise": scheme,
        "mode": condition,
        "people": n,
        "obs": rows,
        "reps": len(gap),
        "r1": rho[0],
        "r2": rho[1],
        "tau1": tau[0],
        "tau2": tau[1],
        "mean1": r[:, 0].mean(),
        "mean2": r[:, 1].mean(),
        "observed_gap": cut,
        "mean_gap": gap.mean(),
        "q025": np.quantile(gap, 0.025),
        "q975": np.quantile(gap, 0.975),
        "at_least_observed": int((gap >= cut).sum()),
        "fraction_ge_observed": (gap >= cut).mean(),
        "first_higher": (gap > 0).mean(),
        "mcse_gap": gap.std(ddof=1) / np.sqrt(len(gap)),
    }
    return rec, dif, r


def errors(z, cov):
    return np.einsum("nhij,bnhj->bnhi", np.linalg.cholesky(cov), z[:, : len(cov)])


def avg_noise(cov):
    return cov.diagonal(axis1=-1, axis2=-2).mean(0)


def check_raw(u, e, v, nv):
    for rho, tau in [(0.60, 0.03), (0.9, 0.01), (0.0, 0.05)]:
        a = u[:, :, 0] * tau
        b = (rho * u[:, :, 0] + np.sqrt(1 - rho * rho) * u[:, :, 1]) * tau
        r, real, _, _ = from_cov(v, np.repeat(rho, 2), np.repeat(tau, 2), nv)
        for i in (0, 13, 233, 499):
            for j in [0, 1]:
                np.testing.assert_allclose(
                    np.corrcoef(a[i, :, j] + e[i, :, 0, j], b[i, :, j] + e[i, :, 1, j])[
                        0, 1
                    ],
                    r[i, j],
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    np.corrcoef(a[i, :, j], b[i, :, j])[0, 1], real[i, j], atol=1e-10
                )


def main():
    allrows = []
    diffs = []
    budgets = []
    for j, key in enumerate(models):
        dat = np.load(cache / ("rec_" + key + ".npz"))
        F = dat["cov"]
        n = F.shape[1]
        counts = dat["counts"]
        spread = dat["spread"]
        rng = np.random.default_rng(np.random.SeedSequence([seed, j]))
        u, z = rng.standard_normal((2, R, 2 * n, 2, 2))
        designs = {
            "half": (F[1], int(counts[1].sum())),
            "split_people": (np.concatenate((F[1], F[2])), int(counts[1:].sum())),
            "observed": (F[0], int(counts[0].sum())),
            "twice_people": (np.concatenate((F[0], F[0])), int(counts[0].sum() * 2)),
            "twice_words": (F[0] / 2, int(counts[0].sum() * 2)),
        }
        stats = {}
        for name, (cov, size) in designs.items():
            k = len(cov)
            err = errors(z, cov)
            v = base_moments(u[:, :k], err)
            nv = avg_noise(cov)
            if name == "observed":
                check_raw(u[:, :k], err, v, nv)
            del err
            conds = [(rho, rho) for rho in [0, 0.30, 0.60, 0.90]] + [
                (0.60, 0),
                (0, 0.60),
            ]
            for t in [0.01, 0.02, 0.03, 0.05]:
                for mode, scale in [
                    ("same_slope", np.array([t, t])),
                    ("same_signal", t * spread[0] / spread),
                ]:
                    for truth in conds:
                        rec, d, r = summary(
                            key, mode, v, nv, truth, scale, name, k, size
                        )
                        allrows.extend(rec)
                        diffs.append(d)
                        if truth[0] == truth[1]:
                            stats[name, mode, t, truth[0]] = r
            if name == "observed":
                _, d, _ = summary(
                    key, "noise_only", v, nv, (0.0, 0.0), [0.0, 0.0], name, k, size
                )
                d["r1"] = d["r2"] = None
                diffs.append(d)
                for mult in [0.5, 1.5]:
                    w = np.array([1, 1, mult, mult])
                    rec, d, _ = summary(
                        key,
                        "same_slope",
                        v * w[:, None] * w[None, :],
                        nv * mult**2,
                        (0.60, 0.60),
                        [0.03, 0.03],
                        name,
                        k,
                        size,
                        "sigma_x" + str(mult),
                    )
                    allrows.extend(rec)
                    diffs.append(d)
                # A diagnostic condition calibrated to the two observed marginal slope variances.
                tau = cal[cal.pair == key].moment_tau.to_numpy()
                if min(tau) > 0:
                    for r0 in [0.3, 0.6, 0.9]:
                        rec, d, _ = summary(
                            key, "moment_scale", v, nv, (r0, r0), tau, name, k, size
                        )
                        allrows.extend(rec)
                        diffs.append(d)
            print(key, name, k, size, round(size / k, 2), flush=True)
        for label, sm, pep, words in [
            ("restore", "half", "split_people", "observed"),
            ("expand", "observed", "twice_people", "twice_words"),
        ]:
            assert designs[pep][1] == designs[words][1]
            for mode in ["same_slope", "same_signal"]:
                for t in [0.01, 0.02, 0.03, 0.05]:
                    for rho in [0, 0.3, 0.6, 0.9]:
                        for k, measure in enumerate(measures[key]):
                            a, b, c = (
                                stats[q, mode, t, rho][:, k] for q in [sm, pep, words]
                            )
                            p = (b - rho) ** 2
                            w = (c - rho) ** 2
                            se = (p - w).std(ddof=1) / np.sqrt(R)
                            rec = {
                                "budget": label,
                                "pair": key,
                                "mode": mode,
                                "tau_ref": t,
                                "true_r": rho,
                                "measure": measure,
                                "base_n": len(designs[sm][0]),
                                "new_total": designs[pep][1],
                            }
                            for nm, v in [("base", a), ("people", b), ("words", c)]:
                                rec[nm + "_mean"] = v.mean()
                                rec[nm + "_sd"] = v.std(ddof=1)
                                rec[nm + "_rmse"] = np.sqrt(np.mean((v - rho) ** 2))
                            rec.update(
                                delta_mse=(p - w).mean(),
                                mcse_delta_mse=se,
                                words_closer=(p > w).mean(),
                            )
                            budgets.append(rec)
    for name, arr in [("estimates", allrows), ("gaps", diffs), ("budgets", budgets)]:
        pd.DataFrame(arr).to_csv(
            out / (name + ".csv"), index=False, float_format="%.10g"
        )
    print(
        pd.DataFrame(budgets)
        .query('budget=="expand" & mode=="same_slope" & tau_ref==0.03 & true_r==0.60')
        .round(4)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(diffs)
        .query(
            'design=="observed" & r1==0.6 & r2==0.6 & (tau1==0.03 | mode=="moment_scale")'
        )
        .round(4)
        .to_string(index=False)
    )
    print("Finished", len(diffs), "scenarios", R, "reps each")


if __name__ == "__main__":
    main()
