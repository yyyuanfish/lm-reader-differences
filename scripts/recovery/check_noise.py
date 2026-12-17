"""Verify fixed-design simulation using explicit regressions, then stress-test assumptions."""

import json
import sys

from designs import cache, design_matrix, matrix, models, np, out, pd, tid
from simulate import R, avg_noise, base_moments, errors, seed, summary


def verify():
    data = np.load(cache / "recovery_rows.npz")
    r, w, y = [data[k] for k in ["r", "w", "y"]]
    key = 2 * r + tid[w] % 2
    order = np.split(np.argsort(key, kind="stable"), np.cumsum(np.bincount(key))[:-1])
    rows = []
    checks = []
    for j, group in enumerate(models):
        vals = np.load(cache / ("rec_" + group + ".npz"))
        Q = vals["Q"]
        orig = vals["b"]
        sig = vals["sig"]
        res = vals["res"]
        f = vals["cov"][0]
        n = len(orig)
        X = design_matrix(group)
        rng = np.random.default_rng(seed + 555 + j)
        u = rng.standard_normal((R, n, 2, 2))
        z = rng.standard_normal(u.shape)
        empirical = np.zeros_like(u)
        word = np.zeros_like(u)
        per_word = rng.standard_normal((R, 1574))
        # Directly rebuild row-level outcomes on all readers in three replicates.
        b = u[:3].copy() * 0.03
        b[:, :, 1] += 0.6 * 0.03 * u[:3, :, 0] - 0.2 * 0.03 * u[:3, :, 1]
        b += orig.mean(0)
        mx = 0.0
        mx2 = 0.0
        mx3 = 0.0
        for i, ii in enumerate(order):
            a, h = divmod(i, 2)
            nn = len(ii)
            q = Q[ii]
            s = sig[a, h]
            m = matrix(X, w[ii])
            beta = np.linalg.lstsq(m, y[ii], rcond=None)[0]
            mu = m[:, :-2] @ beta[:-2]
            eps = rng.normal(0, s, (nn, 3))
            new = mu[:, None] + m[:, -2:] @ b[:, a, h].T + eps
            actual = np.linalg.lstsq(m, new, rcond=None)[0][-2:].T
            expected = b[:, a, h] + eps.T @ q
            mx = max(mx, np.abs(actual - expected).max())
            mx2 = max(mx2, np.abs(s**2 * q.T @ q - f[a, h]).max())
            mx3 = max(mx3, np.abs(beta[-2:] - orig[a, h]).max())
            # Center, restore the per-reader residual SD, and resample within reader and set.
            e = res[ii]
            e = (e - e.mean()) * s / e.std()
            empirical[:, a, h] = (
                e[rng.integers(0, nn, size=(R, nn), dtype=np.int32)] @ q
            )
            word[:, a, h] = per_word[:, w[ii]] @ q * s
        assert max(mx, mx2, mx3) < 1e-9
        checks.append(
            {
                "pair": group,
                "synthetic_fits": 3 * n * 2,
                "all_readers": n,
                "all_rows": len(w),
                "max_synthetic_slope_error": float(mx),
                "max_cov_error": float(mx2),
                "max_pilot_slope_error": float(mx3),
            }
        )
        eps = errors(z, f)
        for label, noise in [
            ("residual_resample", empirical),
            ("shared_word_10pct", np.sqrt(0.90) * eps + np.sqrt(0.10) * word),
            ("gaussian_check", eps),
        ]:
            V = base_moments(u, noise)
            for tau in [[0.03, 0.03], [0.03, 0.01], [0.03, 0.02], [0.02, 0.03]]:
                _, d, _ = summary(
                    group,
                    "same_slope" if tau[0] == tau[1] else "scale_stress",
                    V,
                    avg_noise(f),
                    [0.6, 0.6],
                    tau,
                    "observed",
                    n,
                    len(y),
                    label,
                )
                rows.append(d)
        print(group, checks[-1], flush=True)
    pd.DataFrame(rows).to_csv(
        out / "noise_checks.csv", index=False, float_format="%.10g"
    )
    info = {
        "seed": seed,
        "draws_per_condition": R,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "checks": checks,
        "gaussian_conditions": len(pd.read_csv(out / "gaps.csv")),
        "stress_conditions": len(rows),
    }
    (out / "verification.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        pd.DataFrame(rows).query('mode=="same_slope"').round(4).to_string(index=False)
    )


if __name__ == "__main__":
    verify()
