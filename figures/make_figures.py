"""Draw the result figures from the saved CSV tables.

Reads only files under results/ and writes PNGs to figures/.
No inference, rescoring or resampling: every plotted number is a saved value
(Fig 4 divides saved differences by R0's saved mean to show percent change).

    python -m pip install matplotlib
    python figures/make_figures.py

Model names: R0 = unchanged pretrained CELL-Diff, end to end (baseline).
Adapted models: frozen CELL-Diff sequence encoder (+ PEGASUS for PG)
-> trainable bridge -> frozen ProtiCelli generator.
B = bridge only, L = bridge + LoRA on ProtiCelli's DiT.
SEQ = CELL-Diff sequence features, PG = sequence + PEGASUS features.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
KOLF = ROOT / "results" / "kolf_full_v1"
BROAD = ROOT / "results" / "broad_cap_quality_v1"
OUT = Path(__file__).resolve().parent

NOMINEE, BASELINE = "L-PG", "R0"
BLUE, DARK, LIGHT = "#257de0", "#4a4a4a", "#b0b0b0"
RED = "#ec4647"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = ["R0", "B-SEQ", "B-PG", "L-SEQ", "L-PG"]
NOTE = "Bars: 95% interval over 14 protein groups. One seed."

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT2,
    "ytick.color": TEXT,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def color(model: str) -> str:
    return {NOMINEE: BLUE, BASELINE: DARK}.get(model, LIGHT)


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def interval(text: str) -> tuple[float, float]:
    lo, hi = json.loads(text)
    return float(lo), float(hi)


def dot(ax, x, y, lo, hi, c, size=10):
    ax.plot([lo, hi], [y, y], color=c, linewidth=2.5, solid_capstyle="round")
    ax.plot(x, y, "o", color=c, markersize=size, markeredgecolor="white", markeredgewidth=1.5)


def clean(ax, axis="x") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name: str, note: str | None = NOTE) -> None:
    if note:
        fig.text(0.01, -0.01, note, ha="left", va="top", fontsize=9, color=TEXT2)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print(f"wrote figures/{name}")


# Fig 1 ---------------------------------------------------------------------
def fig1() -> None:
    data = {r["model"]: r for r in rows(KOLF / "model_scores.csv")}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for y, m in enumerate(MODELS):
        mean = float(data[m]["protein_mean"])
        lo, hi = interval(data[m]["protein_mean_ci95"])
        dot(ax, mean, y, lo, hi, color(m))
        ax.text(hi + 0.001, y, f"{mean:.3f}", va="center", fontsize=10, color=TEXT2)
    ax.set_yticks(range(len(MODELS)), MODELS)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlabel("KOLF score (higher = better)")
    ax.set_title("KOLF: all adapted models beat R0")
    ax.set_xlim(0.53, 0.588)
    clean(ax)
    save(fig, "fig1_kolf_pixel_score.png")


# Fig 2 ---------------------------------------------------------------------
def fig2() -> None:
    data = {r["contrast"]: r for r in rows(KOLF / "pixel_paired_comparisons.csv")}
    shown = [  # contrast, label
        ("L-PG minus R0", "L-PG vs R0\n(baseline)"),
        ("L-PG minus B-PG", "Adding LoRA\n(L-PG vs B-PG)"),
        ("L-PG minus L-SEQ", "Adding PEGASUS\n(L-PG vs L-SEQ)"),
    ]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axvline(0, color=TEXT2, linewidth=1)
    for y, (contrast, _) in enumerate(shown):
        r = data[contrast]
        dot(ax, float(r["mean_difference"]), y, float(r["ci95_low"]), float(r["ci95_high"]), BLUE)
        ax.text(float(r["ci95_high"]) + 0.0008, y, f'better on {r["protein_wins"]}/14 proteins',
                va="center", fontsize=10, color=TEXT2)
    ax.set_yticks(range(len(shown)), [label for _, label in shown])
    ax.set_ylim(len(shown) - 0.5, -0.5)
    ax.set_xlim(-0.003, 0.037)
    ax.set_xlabel("Score gain (right of 0 = improvement)")
    ax.set_title("Where L-PG's KOLF gain comes from")
    clean(ax)
    save(fig, "fig2_kolf_paired_differences.png", "Paired on the same images. " + NOTE)


# Fig 3 ---------------------------------------------------------------------
def fig3() -> None:
    scores = {(r["model"], r["group_id"]): float(r["score"]) for r in rows(KOLF / "protein_scores.csv")}
    meta = {r["group_id"]: r for r in rows(KOLF / "protein_metadata.csv")}
    groups = sorted(meta, key=lambda g: scores[(NOMINEE, g)] - scores[(BASELINE, g)])
    fig, ax = plt.subplots(figsize=(7, 5.4))
    wins = 0
    for y, g in enumerate(groups):
        a, b = scores[(BASELINE, g)], scores[(NOMINEE, g)]
        wins += b > a
        ax.plot([a, b], [y, y], color=GRID if b > a else "#f4b4b4", linewidth=3, zorder=1)
        ax.plot(a, y, "o", color=DARK, markersize=8, zorder=2)
        ax.plot(b, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    ax.set_yticks(range(len(groups)), [json.loads(meta[g]["gene_ids"])[0] for g in groups], fontsize=9)
    ax.set_xlabel("KOLF score (higher = better)")
    ax.set_title(f"L-PG beats R0 on {wins} of {len(groups)} proteins")
    ax.plot([], [], "o", color=DARK, label="R0")
    ax.plot([], [], "o", color=BLUE, label="L-PG")
    ax.legend(loc="lower right", frameon=False)
    clean(ax)
    save(fig, "fig3_kolf_per_protein.png", None)


# Fig 4 ---------------------------------------------------------------------
QUALITY = [  # metric, label, lower_is_better
    ("cell_mask.rmse", "Pixel error", True),
    ("cell_mask.ssim", "Structure (SSIM)", False),
    ("cell_mask.gradient_rmse", "Edge error", True),
    ("cell_mask.high_frequency_residual_rms", "Fine-detail error", True),
]


def fig4() -> None:
    diffs = {r["metric"]: r for r in rows(KOLF / "quality_paired_comparisons.csv")
             if r["contrast"] == "L-PG minus R0"}
    base = {r["metric"]: float(r["protein_mean"]) for r in rows(KOLF / "quality_model_summary.csv")
            if r["model"] == BASELINE}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axvline(0, color=TEXT2, linewidth=1)
    for y, (metric, label, lower_better) in enumerate(QUALITY):
        sign = -100 / base[metric] if lower_better else 100 / base[metric]  # % of R0, right = better
        d = sign * float(diffs[metric]["mean_difference"])
        lo, hi = sorted(sign * v for v in interval(diffs[metric]["ci95"]))
        verdict, c = ("unclear", LIGHT) if lo < 0 < hi else (("better", BLUE) if d > 0 else ("worse", RED))
        dot(ax, d, y, lo, hi, c)
        ax.text(16, y, verdict, va="center", fontsize=11, color=c, fontweight="bold")
    ax.set_yticks(range(len(QUALITY)), [q[1] for q in QUALITY])
    ax.set_ylim(len(QUALITY) - 0.5, -0.5)
    ax.set_xlim(-16, 19)
    ax.set_xlabel("L-PG vs R0, % change (right = better)")
    ax.set_title("KOLF image quality: L-PG vs R0")
    clean(ax)
    save(fig, "fig4_kolf_quality_vs_r0.png", "Inside the cell mask. " + NOTE)


# Fig 6 ---------------------------------------------------------------------
def fig6() -> None:
    q = {(r["model"], r["metric"]): float(r["protein_mean"]) for r in rows(KOLF / "quality_model_summary.csv")}
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    offsets = {"L-PG": (10, -10), "L-SEQ": (10, 2), "B-PG": (-10, 6), "B-SEQ": (-10, -12), "R0": (10, -4)}
    for m in MODELS:
        x, y = q[(m, "cell_mask.sharpness_ratio")], q[(m, "cell_mask.gradient_rmse")]
        ax.plot(x, y, "o", color=color(m), markersize=12, markeredgecolor="white", markeredgewidth=1.5)
        dx, dy = offsets[m]
        ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=10,
                    ha="left" if dx > 0 else "right", color=TEXT,
                    fontweight="bold" if m == NOMINEE else "normal")
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("Sharpness (1 = as sharp as real image) →")
    ax.set_ylabel("Edge error (lower = better)")
    ax.set_title("Sharper, but edges in the wrong place")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, "fig6_kolf_sharpness_vs_edge_error.png", "KOLF, mean over 14 protein groups.")


# Fig 8 ---------------------------------------------------------------------
def fig8() -> None:
    kolf = {r["model"]: float(r["protein_mean"]) for r in rows(KOLF / "model_scores.csv")}
    broad = {r["model"]: float(r["protein_mean"]) for r in rows(BROAD / "model_scores.csv")}
    fig, ax = plt.subplots(figsize=(6, 4.8))
    for m in MODELS:
        c = color(m)
        ax.plot([0, 1], [kolf[m], broad[m]], color=c, linewidth=3 if c != LIGHT else 1.5,
                zorder=2 if c == LIGHT else 3)
        for x, v in ((0, kolf[m]), (1, broad[m])):
            ax.plot(x, v, "o", color=c, markersize=9, markeredgecolor="white", markeredgewidth=1.2, zorder=4)
    for m in (NOMINEE, BASELINE):
        weight = "bold" if m == NOMINEE else "normal"
        ax.text(-0.06, kolf[m], m, ha="right", va="center", fontsize=11, fontweight=weight)
        ax.text(1.06, broad[m], m, ha="left", va="center", fontsize=11, fontweight=weight)
    ax.text(1.06, 0.4935, "other\nadapted", ha="left", va="center", fontsize=9, color=TEXT2)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(0.488, 0.57)
    ax.set_xticks([0, 1], ["KOLF\n(main)", "Broad cohort\n(1,049 proteins)"])
    ax.set_ylabel("Score (higher = better)")
    ax.spines["bottom"].set_visible(False)
    clean(ax, "y")
    ax.set_title("The KOLF gain does not generalize")
    save(fig, "fig8_kolf_vs_broad_generalization.png", "Broad cohort: mostly HPA images, same public release.")


def main() -> None:
    for f in (fig1, fig2, fig3, fig4, fig6, fig8):
        f()


if __name__ == "__main__":
    main()
