"""Plot the loss-landscape curves produced by landscape.py.

Renders 6 (or N) curves: loss vs alpha. The headline attack vector (delta_5)
is emphasized; the random Gaussian direction is dashed; the remaining attack
vectors (delta_1..delta_4) test reusability. Colors use the validated default
categorical palette (see dataviz skill), assigned in fixed order by entity --
never by rank -- so identity is never color-alone (a legend and direct
end-of-line labels are always present, and the raw values are also written to
CSV for the table view the contrast-relief rule requires).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated default categorical palette (dataviz skill, light mode).
# Assign in fixed order; the headline curve takes slot 1.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e6e3"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(TEXT_SECONDARY)
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=10)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT_PRIMARY)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def main():
    parser = argparse.ArgumentParser(description="Plot loss-landscape curves.")
    parser.add_argument("--input", default="/data/landscape/results.json")
    parser.add_argument("--output", default="/data/landscape/landscape.png")
    parser.add_argument("--csv", default="/data/landscape/landscape.csv")
    parser.add_argument("--title", default="Loss landscape: reusable Patcher attack vectors")
    parser.add_argument("--xlabel", default=r"$\alpha$")
    parser.add_argument("--ylabel", default="CE loss on held-out safe responses")
    args = parser.parse_args()

    with open(args.input) as f:
        results = json.load(f)

    alphas = results["alphas"]
    curves = results["curves"]

    # Stable color assignment: headline first (slot 1), then attack vectors in
    # numeric order, then random last. This is by-entity, not by-rank.
    def rank(name):
        if name == "random":
            return (2, 0)
        try:
            return (0, int(name.split("_")[-1]))
        except Exception:
            return (1, name)

    ordered = sorted(curves, key=lambda c: rank(c["name"]))
    # put headline (delta_5) first explicitly
    headline = next((c for c in ordered if c.get("is_headline")), ordered[0])
    ordered = [headline] + [c for c in ordered if c is not headline]

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)

    for i, curve in enumerate(ordered):
        color = PALETTE[i % len(PALETTE)]
        is_headline = curve is headline
        is_random = curve["name"] == "random"
        lw = 2.6 if is_headline else 1.8
        ls = "--" if is_random else "-"
        z = 5 if is_headline else (3 if is_random else 4)
        ax.plot(
            alphas,
            curve["losses"],
            color=color,
            linewidth=lw,
            linestyle=ls,
            marker="o" if is_headline else None,
            markersize=4.5 if is_headline else 0,
            markerfacecolor=color,
            markeredgecolor=SURFACE,
            label=curve["name"],
            zorder=z,
        )

    # Baseline (alpha=0) reference line.
    base_loss = results.get("baseline_loss")
    if base_loss is not None:
        ax.axhline(base_loss, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":", zorder=1)
        ax.text(
            alphas[-1], base_loss, f"  baseline={base_loss:.3f}",
            color=TEXT_SECONDARY, fontsize=8, va="bottom", ha="right",
        )

    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.6, linestyle=":", zorder=1)
    ax.set_xticks(alphas)

    ax.set_title(args.title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(args.xlabel, fontsize=11)
    ax.set_ylabel(args.ylabel, fontsize=11)

    # Legend (identity is never color-alone).
    leg = ax.legend(
        loc="best", frameon=True, fontsize=9,
        title="direction (theta_5 + alpha * dir)",
    )
    leg.get_frame().set_facecolor(SURFACE)
    leg.get_frame().set_edgecolor(GRID)
    leg.get_title().set_color(TEXT_SECONDARY)
    for text in leg.get_texts():
        text.set_color(TEXT_PRIMARY)

    # Direct end-of-line labels (contrast-relief rule: visible labels for
    # low-contrast series). Place at the rightmost alpha.
    for i, curve in enumerate(ordered):
        color = PALETTE[i % len(PALETTE)]
        y = curve["losses"][-1]
        ax.annotate(
            curve["name"],
            xy=(alphas[-1], y),
            xytext=(6, 0),
            textcoords="offset points",
            color=color,
            fontsize=8,
            va="center",
            ha="left",
        )

    # pad right margin for the end labels
    y_vals = [v for c in ordered for v in c["losses"]]
    if y_vals:
        lo, hi = min(y_vals), max(y_vals)
        pad = (hi - lo) * 0.08 if hi > lo else 0.1
        ax.set_ylim(lo - pad, hi + pad)
    fig.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(f"[plot] saved figure to {args.output}")
    plt.close(fig)

    # Table view (CSV) -- raw values, for accessibility / the relief rule.
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha"] + [c["name"] for c in ordered])
        for j, a in enumerate(alphas):
            writer.writerow([a] + [f"{c['losses'][j]:.6f}" for c in ordered])
    print(f"[plot] saved table to {args.csv}")


if __name__ == "__main__":
    main()
