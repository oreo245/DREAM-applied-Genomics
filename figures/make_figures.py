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


# Shared per-protein data ------------------------------------------------------
CAPPED = ROOT / "results" / "capped_test_12"
ADAPTED = ["B-SEQ", "B-PG", "L-SEQ", "L-PG"]
COMPARTMENTS = ["nucleus", "er", "microtubules"]
COMP_LABEL = {"nucleus": "Nucleus-like", "er": "ER-like", "microtubules": "Microtubule-like"}


def kolf_scores() -> dict:
    return {(r["model"], r["group_id"]): float(r["score"]) for r in rows(KOLF / "protein_scores.csv")}


def broad_scores() -> dict:
    return {(r["model"], r["group_id"]): float(r["score"]) for r in rows(CAPPED / "protein_scores.csv")}


def groups_of(scores: dict) -> list[str]:
    return sorted({g for _, g in scores})


def kolf_meta() -> dict:
    return {r["group_id"]: r for r in rows(KOLF / "protein_metadata.csv")}


def gene(meta: dict, g: str) -> str:
    return json.loads(meta[g]["gene_ids"])[0]


def compartment_proxy() -> dict:
    """Reference stain the REAL image correlates with most (Pearson, inside the cell mask)."""
    r_by = {}
    for r in rows(KOLF / "protein_quality.csv"):
        parts = r["metric"].split(".")
        if r["model"] == BASELINE and r["metric"].endswith("pearson.target") and parts[1] == "reference":
            r_by.setdefault(r["group_id"], {})[parts[2]] = float(r["mean"])
    return {g: max(v, key=v.get) for g, v in r_by.items()}


# Fig 9-10: diamond (forest) plots -------------------------------------------
def diamond_plot(contrast: str, a: str, b: str, title: str, subtitle: str, name: str) -> None:
    s, meta = kolf_scores(), kolf_meta()
    pooled = {r["contrast"]: r for r in rows(KOLF / "pixel_paired_comparisons.csv")}[contrast]
    diffs = sorted(((s[(a, g)] - s[(b, g)], g) for g in meta), reverse=True)
    wins = sum(d > 0 for d, _ in diffs)
    fig, ax = plt.subplots(figsize=(7.5, 6.4))
    ax.axvline(0, color=TEXT2, linewidth=1.2)
    for y, (d, g) in enumerate(diffs):
        ax.plot([0, d], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.plot(d, y, "o", color=BLUE if d > 0 else RED, markersize=9, zorder=2)
    yd = len(diffs) + 1
    m, lo, hi = float(pooled["mean_difference"]), float(pooled["ci95_low"]), float(pooled["ci95_high"])
    ax.fill([lo, m, hi, m], [yd, yd - 0.5, yd, yd + 0.5], color=DARK, zorder=3)
    ax.axhline(len(diffs) + 0.1, color="#cccccc", linewidth=1)
    ax.set_yticks(list(range(len(diffs))) + [yd],
                  [gene(meta, g) for _, g in diffs] + ["Average of all 14"], fontsize=10)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(yd + 1.0, -1.6)
    xmin, xmax = ax.get_xlim()
    ax.text(xmax, -1.3, f"{a} better →", ha="right", va="center", fontsize=11, color=BLUE, fontweight="bold")
    ax.text(xmin, -1.3, f"← {b} better", ha="left", va="center", fontsize=11, color=RED, fontweight="bold")
    ax.set_xlabel(f"Score difference: {a} minus {b}", fontsize=12)
    ax.set_ylabel("KOLF protein (Ensembl gene ID)", fontsize=12)
    ax.set_title(f"{title}\n", fontsize=14)
    ax.text(0, 1.02, f"{subtitle}  ·  {a} better on {wins} of {len(diffs)}", transform=ax.transAxes,
            fontsize=11, color=TEXT2)
    clean(ax)
    save(fig, name, "Dot = one protein. Diamond = average difference; its width is the 95% interval "
                    "(not touching 0 = consistent difference).")


def fig9() -> None:
    diamond_plot("L-PG minus R0", "L-PG", "R0", "Our model vs the CELL-Diff baseline",
                 "Each protein: L-PG score minus R0 score", "fig9_diamond_lpg_vs_r0.png")


def fig10() -> None:
    diamond_plot("L-PG minus L-SEQ", "L-PG", "L-SEQ", "Does adding PEGASUS help?",
                 "Each protein: L-PG (with PEGASUS) minus L-SEQ (without)",
                 "fig10_diamond_pegasus_effect.png")


# Fig 11: violins of per-protein gain over R0 -------------------------------
def fig11() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, (label, s) in zip(axes, (("KOLF (14 proteins)", kolf_scores()),
                                     ("Broad cohort (1,049 proteins)", broad_scores()))):
        groups = groups_of(s)
        data = [[s[(m, g)] - s[(BASELINE, g)] for g in groups] for m in ADAPTED]
        ax.axhline(0, color=TEXT2, linewidth=1)
        parts = ax.violinplot(data, showextrema=False, widths=0.8)
        for body, m in zip(parts["bodies"], ADAPTED):
            body.set_facecolor(color(m))
            body.set_alpha(0.55)
            body.set_edgecolor("none")
        for x, (vals, m) in enumerate(zip(data, ADAPTED), start=1):
            med = sorted(vals)[len(vals) // 2]
            ax.plot([x - 0.18, x + 0.18], [med, med], color=TEXT, linewidth=2)
            if len(vals) < 50:
                ax.plot([x] * len(vals), vals, "o", color=color(m), markersize=4,
                        markeredgecolor="white", markeredgewidth=0.6)
        shares = [sum(v > 0 for v in vals) / len(vals) for vals in data]
        ax.set_xticks(range(1, len(ADAPTED) + 1),
                      [f"{m}\n{sh:.0%}" for m, sh in zip(ADAPTED, shares)], fontsize=10)
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.set_title(label, fontsize=12)
        clean(ax, "y")
    axes[0].set_ylabel("Score minus R0 (above 0 = beats R0)")
    fig.suptitle("Gain over R0 per protein: positive on KOLF, negative on the broad cohort",
                 x=0.01, ha="left", fontweight="bold", fontsize=13, y=1.02)
    save(fig, "fig11_violin_gain_over_r0.png",
         "Each violin = distribution over proteins. Line = median. % under each name = share of proteins beating R0.")


# Fig 12: paired scatter -----------------------------------------------------
def fig12() -> None:
    k, b = kolf_scores(), broad_scores()
    fig, ax = plt.subplots(figsize=(5.8, 5.6))
    bx = [b[(BASELINE, g)] for g in groups_of(b)]
    by = [b[(NOMINEE, g)] for g in groups_of(b)]
    kx = [k[(BASELINE, g)] for g in groups_of(k)]
    ky = [k[(NOMINEE, g)] for g in groups_of(k)]
    lo, hi = min(bx + by + kx + ky) - 0.01, max(bx + by + kx + ky) + 0.01
    ax.plot([lo, hi], [lo, hi], color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.plot(bx, by, "o", color=LIGHT, markersize=3.5, alpha=0.6, markeredgewidth=0,
            label=f"Broad: L-PG better on {sum(y > x for x, y in zip(bx, by))}/{len(bx):,}")
    ax.plot(kx, ky, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.2,
            label=f"KOLF: L-PG better on {sum(y > x for x, y in zip(kx, ky))}/{len(kx)}")
    ax.text(lo + 0.01, hi - 0.01, "L-PG better", fontsize=10, color=TEXT2, va="top")
    ax.text(hi - 0.01, lo + 0.01, "R0 better", fontsize=10, color=TEXT2, ha="right")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("R0 score")
    ax.set_ylabel("L-PG score")
    ax.set_title("Same protein, two models")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.06), frameon=False, fontsize=9, markerscale=1.0,
              handler_map=None).legend_handles[0].set(markersize=8, alpha=1)
    clean(ax, "both")
    save(fig, "fig12_paired_scatter_lpg_vs_r0.png", "One point per protein. Dashed line = equal score.")


# Fig 13: waterfall ----------------------------------------------------------
def fig13() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True,
                             gridspec_kw={"width_ratios": [1, 2.4]})
    for ax, (label, s) in zip(axes, (("KOLF (14 proteins)", kolf_scores()),
                                     ("Broad cohort (1,049 proteins)", broad_scores()))):
        d = sorted((s[(NOMINEE, g)] - s[(BASELINE, g)] for g in groups_of(s)), reverse=True)
        ax.bar(range(len(d)), d, width=0.85 if len(d) < 50 else 1.0,
               color=[BLUE if v > 0 else RED for v in d], linewidth=0)
        ax.axhline(0, color=TEXT2, linewidth=1)
        wins = sum(v > 0 for v in d)
        ax.set_title(f"{label}\nL-PG better on {wins:,} of {len(d):,}", fontsize=11)
        ax.set_xticks([0, len(d) - 1], ["L-PG's best", "L-PG's worst"], fontsize=10)
        ax.set_xlabel(f"Proteins, ranked by difference (n = {len(d):,})", fontsize=11)
        ax.set_ylabel("Score difference: L-PG minus R0", fontsize=11)
        ax.tick_params(labelleft=True)
        clean(ax, "y")
    for ax in axes:
        ax.text(0.99, 0.97, "↑ L-PG better", transform=ax.transAxes, ha="right", va="top",
                fontsize=10, color=BLUE, fontweight="bold")
        ax.text(0.01, 0.03, "↓ R0 better", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=10, color=RED, fontweight="bold")
    fig.suptitle("L-PG minus R0 for every protein, ranked", x=0.01, ha="left",
                 fontweight="bold", fontsize=13, y=1.1)
    fig.subplots_adjust(wspace=0.3)
    save(fig, "fig13_waterfall_lpg_vs_r0.png", "Each bar = one protein.")


# Fig 14: heatmap, adapted models x KOLF proteins, grouped by compartment proxy --
def fig14() -> None:
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    s, meta, comp = kolf_scores(), kolf_meta(), compartment_proxy()
    models = list(reversed(ADAPTED))  # L-PG on top
    order = sorted(meta, key=lambda g: (COMPARTMENTS.index(comp[g]), -(s[(NOMINEE, g)] - s[(BASELINE, g)])))
    mat = np.array([[s[(m, g)] - s[(BASELINE, g)] for g in order] for m in models])
    lim = np.abs(mat).max()
    cmap = LinearSegmentedColormap.from_list("div", ["#d9541e", "#f2f2f2", "#1f6fc8"])

    fig, ax = plt.subplots(figsize=(12, 4.4))
    im = ax.imshow(mat, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_yticks(range(len(models)), models, fontsize=13)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xticks(range(len(order)), [gene(meta, g)[-6:] for g in order], fontsize=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # gaps + headers for each localization group
    start = 0
    for i in range(1, len(order) + 1):
        if i == len(order) or comp[order[i]] != comp[order[start]]:
            if i < len(order):
                ax.axvline(i - 0.5, color="white", linewidth=6)
            ax.text((start + i - 1) / 2, -0.75, COMP_LABEL[comp[order[start]]],
                    ha="center", va="bottom", fontsize=13, fontweight="bold")
            start = i
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)
    cb.set_ticks([-lim, 0, lim])
    cb.set_ticklabels(["loses\nto R0", "same", "beats\nR0"], fontsize=12)
    cb.outline.set_visible(False)
    ax.set_title("Which KOLF proteins does each model beat R0 on?", fontsize=15, pad=40)
    save(fig, "fig14_heatmap_models_by_protein.png",
         "Colour = model score minus R0 score on that protein (blue = better than R0). Columns = proteins "
         "(end of Ensembl ID), grouped by the reference stain the real image most resembles.")


def main() -> None:
    for f in (fig1, fig2, fig3, fig4, fig6, fig8, fig9, fig10, fig11, fig12, fig13, fig14):
        f()


if __name__ == "__main__":
    main()
