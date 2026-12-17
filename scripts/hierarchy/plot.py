"""Regenerate the public presentation figures using only aggregate CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "figures/hierarchy"
DEST.mkdir(parents=True, exist_ok=True)


def load(name):
    with (ROOT / "results/hierarchy" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


ink, blue, orange, green, gray = "#142745", "#244DCB", "#BB401B", "#006F66", "#435979"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#8DA4C2",
        "xtick.color": gray,
        "ytick.color": ink,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "axes.labelpad": 9,
        "axes.axisbelow": True,
    }
)


def finish(fig, key):
    fig.savefig(
        DEST / (key + ".png"),
        dpi=210,
        facecolor="white",
        metadata={"Software": "Matplotlib"},
    )
    plt.close(fig)


def validation():
    rows = load("validation")
    fig, ax = plt.subplots(figsize=(12.1, 4.6))
    fig.subplots_adjust(left=0.229, right=0.765, bottom=0.235, top=0.79)
    ax.axvline(0, color=gray, ls="--", lw=1.4)
    ax.grid(axis="x", color="#DFE7F1", lw=0.8)
    ax.set_xlim(-0.057, 0.295)
    ax.set_ylim(-0.56, 2.53)
    ax.set_yticks(
        [2, 1, 0],
        ["General response G", "Unique D1\nGPT-2 vs XGLM", "Unique D2\nQwen vs SmolLM"],
        weight="bold",
    )
    ax.set_xticks(np.arange(-0.05, 0.30, 0.05))
    for k, (name, label, c, m) in enumerate(
        [
            ("separate", "Separate error for each reader and passage", blue, "o"),
            ("pooled", "One error per reader across training passages", orange, "D"),
        ]
    ):
        records = [r for r in rows if r["noise"] == name][:3]
        for i, row in enumerate(records):
            x, lo, hi = (float(row[key]) for key in ["r", "lo", "hi"])
            y = 2 - i + (0.165 if k == 0 else -0.165)
            ax.errorbar(
                x,
                y,
                xerr=[[x - lo], [hi - x]],
                fmt=m,
                capsize=4,
                ms=8.8,
                color=c,
                lw=2.5,
                label=label if not i else None,
            )
            text = f"{x:.3f}  [{lo:.3f}, {hi:.3f}]".replace("-", "−")
            ax.text(
                1.025,
                y,
                text,
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                color=c,
                fontsize=13,
            )
    fig.legend(
        loc="upper center",
        ncol=2,
        fontsize=13,
        handletextpad=0.4,
        columnspacing=1.3,
        bbox_to_anchor=(0.5, 1.00),
    )
    ax.text(
        1.025,
        1.045,
        "r  [95% interval]",
        transform=ax.transAxes,
        weight="bold",
        fontsize=13,
    )
    ax.set_xlabel("Predicted vs. observed reader slopes on held-out passages (r)")
    finish(fig, "held_out")


def recovery():
    rows = {(r["scenario"], r["measure"]): r for r in load("recovery")}
    fig, ax = plt.subplots(figsize=(9.35, 4.8))
    fig.subplots_adjust(left=0.127, right=0.945, bottom=0.235, top=0.828)
    ax.grid(axis="y", color="#D8E1EF")
    for j, (key, c, label, marker, style) in enumerate(
        [
            ("D1_unique", blue, "D1   GPT-2 vs XGLM", "o", "-"),
            ("D2_unique", orange, "D2   Qwen vs SmolLM", "s", "--"),
        ]
    ):
        sel = [rows[k, key] for k in ("G_U", "D022", "D050", "D100")]
        x = [np.sqrt(max(float(r["true_variance"]), 0)) for r in sel]
        y = [100 * float(r["rate"]) for r in sel]
        ax.plot(
            x, y, marker=marker, ls=style, color=c, lw=2.8, ms=10 - j * 3, label=label
        )
        for i in range(4):
            if j and i in (0, 3):
                continue
            offset = (
                [(0, 12), (-5, 11), (0, 11), (0, -24)][i]
                if not j
                else [(0, 0), (25, -8), (8, -23), (0, 0)][i]
            )
            ax.annotate(
                f"{y[i]:g}%",
                (x[i], y[i]),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                weight="bold",
                color=ink if i in (0, 3) else c,
            )
    ax.set_xticks([0, 0.22, 0.5, 1], ["0", "0.22%", "0.50%", "1.00%"])
    ax.set_yticks(np.arange(0, 101, 25))
    ax.set_ylim(-5, 106)
    ax.set_xlim(-0.055, 1.07)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Detection rate")
    ax.set_xlabel("True SD of the unique reader effect (approx. % of reading time)")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.014), fontsize=13.5)
    finish(fig, "detection")


def stress():
    rows = {r["scenario"]: r for r in load("recovery") if r["measure"] == "U_G"}
    rates = [100 * float(rows[key]["rate"]) for key in ("G", "noise105")]
    fig, ax = plt.subplots(figsize=(10.6, 4))
    fig.subplots_adjust(left=0.345, right=0.945, bottom=0.28, top=0.76)
    fig.text(
        0.5,
        0.91,
        "Simulation only  •  No true reader × passage effect",
        ha="center",
        color=ink,
        weight="bold",
        size=17,
    )
    bars = ax.barh([1, 0], rates, height=0.48, color=[green, orange])
    ax.set_yticks(
        [1, 0],
        ["Correct noise variance", "True variance 5% higher\nthan the model assumes"],
        size=15,
    )
    ax.grid(axis="x", color="#D8E1EF")
    ax.set_xlim(0, 102)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("False alarms for a reader × passage effect on G")
    ax.bar_label(bars, fmt="%g%%", weight="bold", padding=8, size=17)
    finish(fig, "stress")


def check():
    table = [r for r in load("split_check") if r["term"] == "G"]
    fig, ax = plt.subplots(figsize=(10.9, 4.1))
    fig.subplots_adjust(left=0.225, right=0.962, bottom=0.245, top=0.78)
    ax.axvline(0, color=gray, ls="--", lw=1.3)
    ax.set_xlim(-1.19, 4.42)
    ax.set_ylim(-0.52, 1.51)
    ax.set_yticks([0, 1], ["8-word blocks", "Single words"], weight="bold")
    ax.grid(axis="x", color="#DFE7F1")
    for i, (v, lo, hi, label, c, m) in enumerate(
        [
            ("stable_var", "lo", "hi", "Stable reader variance", blue, "o"),
            (
                "extra_var",
                "extra_lo",
                "extra_hi",
                "Extra reader × passage variance",
                orange,
                "D",
            ),
        ]
    ):
        for j, row in enumerate(table):
            y = j + 0.15 - i * 0.32
            r, l, h = [float(row[key]) for key in (v, lo, hi)]
            ax.errorbar(
                r,
                y,
                xerr=[[r - l], [h - r]],
                fmt=m,
                capsize=5,
                ms=9,
                color=c,
                lw=2.7,
                label=label if not j else None,
            )
            ax.text(
                r,
                y + 0.107 if not i else y - 0.113,
                f"{r:.2f}",
                va="bottom" if not i else "top",
                ha="center",
                weight="bold",
                color=c,
            )
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.43, 1.024), fontsize=14)
    ax.set_xlabel("Variance of the scaled G slope (squared units)")
    finish(fig, "split_check")


if __name__ == "__main__":
    validation()
    recovery()
    stress()
    check()
