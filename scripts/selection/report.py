"""Paired contrasts over word draws, conditional reader resamples and known-signal checks."""

import numpy as np
import pandas as pd
from selection import A, B, S, cache, local, methods, n, out, seed
from shared import boots

W = boots(seed + 111)
Wn = W / n
labels = ["length", "frequency", "position", "M", "D", "abs_D", "D_squared"]
names = [
    "personal_D",
    "personal_M",
    "personal_MD",
    "fixed_D",
    "personal_controls",
    "lexical_M",
    "lexical_MD",
]


def corr(x, y):
    # Last axis is the reader, earlier axes are draws and sampling policies.
    xx = x - x.mean(-1, keepdims=True)
    yy = y - y.mean(-1, keepdims=True)
    return (xx * yy).sum(-1) / np.sqrt((xx * xx).sum(-1) * (yy * yy).sum(-1))


def draw_corr(x, y):
    if x.shape != y.shape:
        x, y = np.broadcast_arrays(x, y)
    k = x.shape[0]
    a, b, c, d, e = (
        (
            Wn
            @ np.stack([x, y, x * x, y * y, x * y], -1)
            .transpose(2, 0, 1, 3)
            .reshape(n, -1)
        )
        .reshape(len(W), k, 2, 5)
        .transpose(3, 0, 1, 2)
    )
    return (e - a * b) / np.sqrt((c - a * a) * (d - b * b))


def contrast(vals, draws, delta=None, con=None):
    gap = vals[:, 1] - vals[:, 0] if delta is None else delta
    z = (draws[:, :, 1] - draws[:, :, 0] if con is None else con).mean(1)
    low, high = np.quantile(z, [0.025, 0.975])
    lo, hi = np.quantile(gap, [0.025, 0.975])
    return {
        "random": vals[:, 0].mean(),
        "enriched": vals[:, 1].mean(),
        "difference": gap.mean(),
        "reader_lo": low,
        "reader_hi": high,
        "draw_lo": lo,
        "draw_hi": hi,
        "above": (gap > 1e-12).sum(),
        "ties": (np.abs(gap) <= 1e-12).sum(),
        "mcse": gap.std(ddof=1) / np.sqrt(len(gap)),
    }


def pooled(loss):
    # bootstrapped SSE summed within each policy and draw
    return (W @ loss.transpose(2, 0, 1).reshape(n, -1)).reshape(len(W), len(loss), 2)


def pct(x, y):
    return 100 * (1 - np.sqrt(x / y))


def save(records, key):
    pd.DataFrame(records).to_csv(
        out / (key + ".csv"), index=False, float_format="%.11g"
    )


rel = []
pred = []
gains = []
simulation = []
checks = []
tune = []
by_draw = []
for pair_idx, pair in enumerate(["released", "compact"]):
    for frac, tight in [(50, False), (25, False), (75, False), (50, True)]:
        f = local / (pair + ("_tight" if tight else "") + "_" + str(frac) + ".npz")
        data = np.load(f)
        b = data["b"]
        full = data["full_b"]
        R = len(b)
        meta = {
            "pair": pair,
            "budget": frac,
            "matching": "plus_M" if tight else "lexical",
            "draws": R,
        }
        counts = data["counts"]
        assert R == (50 if frac == 50 and not tight else 25)
        for j, label in enumerate(labels):
            mean = data["bal"][:, :, j].mean(0)
            checks.append(
                dict(
                    **meta,
                    feature=label,
                    rows_per_arm=counts.mean(),
                    min_rows=counts.min(),
                    max_rows=counts.max(),
                    overlap=data["overlap"].mean(),
                    random=mean[0],
                    enriched=mean[1],
                    std_diff=(mean[1] - mean[0]) / data["scale"][j],
                )
            )
        for j, label in enumerate(["M", "D"]):
            a = b[:, :, :, 0, j]
            c = b[:, :, :, 1, j]
            x, y = full[:, 0, j], full[:, 1, j]
            r = corr(a, c)
            rel.append(
                dict(
                    **meta,
                    feature=label,
                    comparison="selected_both",
                    full=corr(x, y),
                    **contrast(r, draw_corr(a, c)),
                )
            )
            cross = (corr(a, y) + corr(c, x)) / 2
            rel.append(
                dict(
                    **meta,
                    feature=label,
                    comparison="selected_to_full",
                    full=corr(x, y),
                    **contrast(cross, (draw_corr(a, y) + draw_corr(c, x)) / 2),
                )
            )
            if label == "D":
                D_r = r
            # Independent Gaussian slope errors between halves. Common random numbers for policy contrasts.
            sig = np.load(cache / ("rec_" + pair + ".npz"))["sig"]
            sd = np.sqrt(data["inv"][..., j]) * sig
            rng = np.random.default_rng([seed, 888, pair_idx, j])
            u, v, ea, eb = rng.standard_normal((4, 500, 1, n))
            design = np.arange(500) % R
            for rho in (0.0, 0.60):
                for tau in (0.02, 0.03):
                    s = sd[design]
                    x0 = tau * u + s[:, :, :, 0] * ea
                    y0 = (
                        tau * (rho * u + np.sqrt(1 - rho * rho) * v)
                        + s[:, :, :, 1] * eb
                    )
                    z = corr(x0, y0)
                    diff = z[:, 1] - z[:, 0]
                    q = np.sqrt(np.mean((z - rho) ** 2, axis=0))
                    noise = np.sqrt((sd * sd).mean((0, 2, 3)))
                    simulation.append(
                        dict(
                            **meta,
                            feature=label,
                            true_r=rho,
                            tau=tau,
                            reps=500,
                            random=z[:, 0].mean(),
                            enriched=z[:, 1].mean(),
                            difference=diff.mean(),
                            mcse=diff.std(ddof=1) / np.sqrt(500),
                            random_rmse=q[0],
                            enriched_rmse=q[1],
                            random_noise_sd=noise[0],
                            enriched_noise_sd=noise[1],
                        )
                    )
        err = data["err"]
        for direction, arr, ids in [
            ("both", err.sum(2), np.arange(12)),
            ("A_to_B", err[:, :, 0], B),
            ("B_to_A", err[:, :, 1], A),
        ]:
            count = S[ids, :, 0, 0].sum(0)
            nobs = int(count.sum())
            bootsize = (W @ count)[:, None, None]
            stats = {k: v.sum(-1) for k, v in zip(methods, arr.transpose(2, 0, 1, 3))}
            bootsse = {k: pooled(v) for k, v in zip(methods, arr.transpose(2, 0, 1, 3))}
            for k in methods:
                s = stats[k]
                bb = bootsse[k]
                vals = np.sqrt(s / nobs)
                qr = np.sqrt(bb / bootsize)
                pred.append(
                    dict(
                        **meta,
                        direction=direction,
                        method=k,
                        test_rows=nobs,
                        **contrast(
                            vals,
                            qr,
                            pct(s[:, 1], s[:, 0]),
                            pct(bb[:, :, 1], bb[:, :, 0]),
                        ),
                    )
                )
            for k, ref in [
                ("personal_D", "shared"),
                ("personal_M", "shared"),
                ("personal_MD", "personal_M"),
                ("fixed_D", "shared"),
                ("lexical_MD", "lexical_M"),
            ]:
                vals = pct(stats[k], stats[ref])
                boot = pct(bootsse[k], bootsse[ref])
                gains.append(
                    dict(
                        **meta,
                        direction=direction,
                        method=k,
                        baseline=ref,
                        **contrast(vals, boot),
                    )
                )
                if k == "personal_D" and direction == "both":
                    for d in range(R):
                        by_draw.append(
                            dict(
                                **meta,
                                draw=d,
                                rows_per_arm=counts[d],
                                random_D_r=D_r[d, 0],
                                enriched_D_r=D_r[d, 1],
                                random_D_gain_pct=vals[d, 0],
                                enriched_D_gain_pct=vals[d, 1],
                                shared_policy_gain_pct=pct(
                                    stats[ref][d, 1], stats[ref][d, 0]
                                ),
                                personal_policy_gain_pct=pct(
                                    stats[k][d, 1], stats[k][d, 0]
                                ),
                            )
                        )
        for i, direction in enumerate(["A_to_B", "B_to_A"]):
            for j, k in enumerate(
                [
                    "personal_D",
                    "personal_M",
                    "personal_MD",
                    "personal_controls",
                    "lexical_M",
                    "lexical_MD",
                ]
            ):
                a = data["tune"][:, :, i, j]
                tune.append(
                    dict(
                        **meta,
                        method=k,
                        direction=direction,
                        random_mean=a[:, 0].mean(),
                        enriched_mean=a[:, 1].mean(),
                        random_zero=(a[:, 0] == 0).sum(),
                        enriched_zero=(a[:, 1] == 0).sum(),
                    )
                )
        print(meta, flush=True)

for rows, key in [
    (rel, "reliability"),
    (gains, "personalization_pp"),
    (pred, "prediction_rmse"),
    (checks, "balance"),
    (tune, "shrinkage"),
    (by_draw, "by_draw"),
    (simulation, "simulation"),
]:
    save(rows, key)
for q in (rel, gains, pred, simulation):
    df = pd.DataFrame(q).query('budget==50 & matching=="lexical"')
    if "direction" in df:
        df = df.query('direction=="both"')
    if "true_r" in df:
        df = df.query("true_r==0.6 & tau==.03")
    print(df.round(6).to_string(index=False))
