"""Check the public tables independently of the local data and cached designs."""

import csv
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2] / "results/hierarchy"


def read(name):
    with (BASE / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    count = read("design")[0]
    assert (int(count["readers"]), int(count["cells"]), int(count["observations"])) == (
        871,
        8177,
        791855,
    )
    valid = read("validation")
    folds = read("passages")
    assert len(valid) == 8 and len(folds) == 24
    for row in valid:
        group = [r for r in folds if r["noise"] == row["noise"]]
        assert len(group) == 12 and sum(int(r["n"]) for r in group) == 8177
        assert float(row["lo"]) <= float(row["r"]) <= float(row["hi"])
        assert sum(float(r[row["term"]]) > 0 for r in group) == int(row["positive"])
        if row["term"] == "G":
            assert int(row["positive"]) == 12 and 0.23 < float(row["r"]) < 0.25
    assert max(abs(float(r["r"])) for r in valid if r["term"].startswith("D")) < 0.03
    checks = read("refits")
    models = read("fits")
    assert len(models) == 26 and len(checks) == 15
    assert all(
        int(row["iterations"]) < 120 and float(row["projected_gradient"]) < 0.01
        for row in models + checks
    )
    assert all(
        row["ML_D1_unique"] == row["one_step_D2_unique"] == ""
        for row in checks
        if row["scenario"] == "noise"
    )
    runs = {(r["scenario"], r["measure"]): r for r in read("recovery")}
    assert len(runs) == 74 and len({tag for tag, key in runs}) == 10
    for (tag, key), r in runs.items():
        if tag in ("noise", "D_only", "U_only"):
            assert "unique" not in key
        assert int(r["repetitions"]) == 1000 and int(r["detected"]) / 1000 == float(
            r["rate"]
        )
        assert runs[r["null_case"], key]["cutoff"] == r["cutoff"]
    for term in ("D1_unique", "D2_unique"):
        curve = [float(runs[t, term]["rate"]) for t in ("G_U", "D022", "D050", "D100")]
        assert 0.05 == curve[0] < curve[1] < 0.25 < curve[2] < curve[3]
    assert (
        float(runs["G", "U_G"]["rate"]) == 0.05
        and float(runs["noise105", "U_G"]["rate"]) > 0.75
    )
    for row in read("split_check"):
        if row["term"] == "G":
            assert float(row["extra_lo"]) < 0 < float(row["extra_hi"])
            np.testing.assert_allclose(float(row["stable_var"]), 3.345, atol=0.015)
    print(
        "Verified design, 24 held-out folds, 26 empirical fits, 10 simulation scenarios, 15 full refits and both split rules."
    )


if __name__ == "__main__":
    main()
