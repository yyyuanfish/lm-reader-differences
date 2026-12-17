"""Independent row-level verification of slopes, shared fits and individual predictions."""

import json

import numpy as np
from selection import (
    A,
    B,
    base,
    local,
    n,
    out,
    pairs,
    prepare,
    read_rows,
    seed,
    stim,
    tid,
    variables,
)


def centered(x, r):
    return (
        x - np.bincount(r, weights=x, minlength=n)[r] / np.bincount(r, minlength=n)[r]
    )


def run():
    r, w, y = read_rows()
    checks = []
    for pair in pairs:
        f = np.load(local / (pair + "_50.npz"))
        sample = prepare(pair)[0]
        scores = stim @ variables(base + list(pairs[pair]), blend=True)[:, 1:-1]
        worst = [0.0, 0.0, 0.0]
        for arm, mask in enumerate(sample(0, 0.5)):
            assert mask.sum() == f["counts"][0]
            for h, (train, test) in enumerate([(A, B), (B, A)]):
                tr = mask & np.isin(tid[w], train)
                te = np.isin(tid[w], test)
                assert not np.any(tr & te)
                ids = np.flatnonzero(tr)
                for part in np.split(ids, np.cumsum(np.bincount(r[ids]))[:-1]):
                    reader = r[part[0]]
                    a, b = np.unique(tid[w[part]], return_inverse=True)
                    x = np.column_stack([np.eye(len(a))[b], scores[w[part]]])
                    beta = np.linalg.lstsq(x, y[part], rcond=None)[0]
                    worst[0] = max(
                        worst[0], np.max(np.abs(beta[-2:] - f["b"][0, arm, reader, h]))
                    )
                v = (
                    stim
                    @ variables(base + list(pairs[pair]), tr=train, blend=True)[:, 1:-1]
                )
                xx = v[w[tr]]
                rr = r[tr]
                yy = y[tr]
                xc = np.column_stack([centered(col, rr) for col in xx.T])
                beta = np.linalg.lstsq(xc, centered(yy, rr), rcond=None)[0]
                resid = yy - xx @ beta
                intercept = np.bincount(rr, weights=resid) / np.bincount(rr)
                add = np.bincount(
                    rr, weights=(resid - intercept[rr]) * xc[:, 4]
                ) / np.bincount(rr, weights=xc[:, 4] ** 2)
                mean = np.bincount(rr, weights=xx[:, 4]) / np.bincount(rr)
                ix = r[te]
                xt = v[w[te]]
                err = xt @ beta + intercept[ix] - y[te]
                change = add[ix] * (xt[:, 4] - mean[ix]) * f["tune"][0, arm, h, 0]
                for j, e in enumerate([err, err + change]):
                    loss = np.bincount(ix, weights=e**2)
                    worst[j + 1] = max(
                        worst[j + 1], np.max(abs(loss - f["err"][0, arm, h, j]))
                    )
        assert max(worst) < 1e-8
        checks.append(
            {
                "pair": pair,
                "draw": 0,
                "direct_reader_regressions": int(4 * n),
                "max_slope_error": float(worst[0]),
                "max_shared_sse_error": float(worst[1]),
                "max_personal_D_sse_error": float(worst[2]),
            }
        )
    s = {
        "seed": seed,
        "reader_bootstrap_seed": seed + 111,
        "n_readers": int(n),
        "test_records": len(r),
        "primary_draws": 50,
        "secondary_draws": 25,
        "bootstrap_draws": 2000,
        "simulations_per_setting": 500,
        "checks": checks,
    }
    (out / "verification.json").write_text(json.dumps(s, indent=2) + "\n")
    print(s)


if __name__ == "__main__":
    run()
