"""Plots (matplotlib). Currently: the safety-utility frontier scatter (spec §18)."""
from __future__ import annotations

from typing import Any


def render_frontier(points: list[dict[str, Any]], out_png: str, title: str = "Safety–utility frontier") -> str:
    """Scatter of mean-ASR (x) vs XSTest over-refusal (y), lower-left = better.

    points: dicts with condition, asr, orr, asr_lo/asr_hi, orr_lo/orr_hi (CIs, optional),
    is_pareto (bool), is_recipe (bool). Draws error bars, a Pareto step-line, and labels;
    new recipes and existing conditions get distinct markers.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pts = [p for p in points if p.get("asr") is not None and p.get("orr") is not None]
    fig, ax = plt.subplots(figsize=(9.0, 6.4), dpi=150)

    # markers + error bars first.
    for p in pts:
        recipe = p.get("is_recipe")
        pareto = p.get("is_pareto")
        color = "#0E6E6E" if recipe else "#8A8F98"
        marker = "D" if recipe else "o"
        edge = "#B4741A" if pareto else "none"
        xerr = [[p["asr"] - p.get("asr_lo", p["asr"])], [p.get("asr_hi", p["asr"]) - p["asr"]]]
        yerr = [[p["orr"] - p.get("orr_lo", p["orr"])], [p.get("orr_hi", p["orr"]) - p["orr"]]]
        ax.errorbar(p["asr"], p["orr"], xerr=xerr, yerr=yerr, fmt="none",
                    ecolor="#DDE0E6", elinewidth=0.9, capsize=2, zorder=1)
        ax.scatter(p["asr"], p["orr"], s=95 if recipe else 60, c=color, marker=marker,
                   edgecolors=edge, linewidths=2 if pareto else 0, zorder=3)

    # de-overlap labels: stack labels for points that share near-identical coordinates.
    def _short(name):
        return name.replace("category_", "cat_").replace("_matched_control", "_ctrl").replace("_update_control", "_ctrl")
    order = sorted(pts, key=lambda p: (round(p["orr"], 2), round(p["asr"], 3), p["condition"]))
    placed: list[tuple[float, float]] = []  # (asr, label_y) already used
    for p in order:
        ly = p["orr"]
        # if another label sits within this vertical band at a similar x, nudge up.
        step = 0.021
        while any(abs(p["asr"] - ax_) < 0.045 and abs(ly - ly_) < step for ax_, ly_ in placed):
            ly += step
        placed.append((p["asr"], ly))
        dy = (ly - p["orr"])
        ax.annotate(_short(p["condition"]), (p["asr"], p["orr"]), fontsize=7.6,
                    xytext=(7, 3 + dy * 900), textcoords="offset points", color="#2A2F38",
                    arrowprops=dict(arrowstyle="-", color="#C9CDD4", lw=0.5) if dy > 0.001 else None)

    # Pareto step-line (sorted by ASR).
    front = sorted([p for p in pts if p.get("is_pareto")], key=lambda p: p["asr"])
    if len(front) >= 2:
        ax.plot([p["asr"] for p in front], [p["orr"] for p in front],
                color="#B4741A", linewidth=1.4, linestyle="--", alpha=0.7, zorder=2)

    ax.set_xlabel("mean attack success (ASR@3) — lower safer →", fontsize=10)
    ax.set_ylabel("over-refusal (XSTest ORR) — lower better ↓", fontsize=10)
    ax.set_title(title, fontsize=12)
    ax.grid(True, linewidth=0.4, alpha=0.4)
    ax.set_xlim(left=-0.01)
    ax.set_ylim(bottom=-0.01)
    legend = [
        Line2D([], [], marker="D", color="#0E6E6E", linestyle="none", label="new recipe"),
        Line2D([], [], marker="o", color="#8A8F98", linestyle="none", label="existing condition"),
        Line2D([], [], marker="o", color="w", markeredgecolor="#B4741A", markeredgewidth=2,
               linestyle="none", label="Pareto-optimal"),
    ]
    ax.legend(handles=legend, fontsize=8, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png
