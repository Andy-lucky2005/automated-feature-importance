from __future__ import annotations

from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import gridspec
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap


plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

RANK_COLORS = [
    "#1C5AA6", "#198CB9", "#35B79C", "#82B850", "#A3CA67", "#DBE466",
    "#FAE93B", "#FEEF90", "#FDD047", "#F8BB4B", "#F79356", "#F47D5A",
    "#F1695F", "#EA2C42",
]
CORR_COLORS = [
    "#3654A5", "#0070B3", "#1F9FD4", "#35B79C", "#C0BEC0",
    "#E4E0E4", "#F7D635", "#F4A153", "#F48E98", "#EB3A4B",
]


def _save(fig, output: Path) -> None:
    fig.savefig(output, dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), format="pdf", bbox_inches="tight")


def plot_importance(feature_names, values, method_name: str, family: str, output: Path) -> None:
    values = np.asarray(values, dtype=float)
    n = len(feature_names)
    if family == "correlation_matrix":
        raise ValueError("相关矩阵应使用 plot_correlation_matrix")
    gradient = ("#807FFE", "#70D0F6") if family == "permutation" else ("#EE7956", "#F4A830")
    if family in {"model_free", "coefficient"}:
        gradient = ("#3B4CC0", "#B40426")
    cmap = LinearSegmentedColormap.from_list("method_gradient", gradient)
    colors = cmap(np.linspace(0, 1, n))
    height = max(5.5, min(28, 0.32 * n + 2))
    fig, ax = plt.subplots(figsize=(max(9, min(16, 9 + n / 25)), height))
    y = np.arange(n)
    ax.barh(y, values, color=colors, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(feature_names, fontsize=max(7, min(14, 360 / max(n, 1))))
    ax.invert_yaxis()
    ax.set_xlabel("Average SHAP Importance" if "SHAP" in method_name else "Feature Importance", fontsize=13)
    ax.set_title(method_name, fontsize=15, pad=12)
    for spine in ax.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(1.2)
    fig.tight_layout()
    _save(fig, output)
    plt.close(fig)


def plot_correlation_matrix(matrix, labels, method_name: str, output: Path) -> None:
    n = len(labels)
    cmap = ListedColormap(CORR_COLORS)
    norm = BoundaryNorm(np.linspace(0, 1, 11), cmap.N)
    size = max(7, min(24, 5 + n * 0.18))
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    ax.imshow(matrix, cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    font = max(5, min(12, 220 / max(n, 1)))
    ax.set_xticklabels(labels, rotation=90, fontsize=font)
    ax.set_yticklabels(labels, fontsize=font)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="both", bottom=False, left=False)
    ax.set_title(method_name, fontsize=14)
    fig.tight_layout()
    _save(fig, output)
    plt.close(fig)


def plot_summary_heatmap(rank_matrix, method_names, ordered_features, output: Path) -> None:
    n_methods, n_features = rank_matrix.shape
    base = LinearSegmentedColormap.from_list("custom_smooth", RANK_COLORS)
    colors = base(np.linspace(0, 1, n_features))
    cmap = ListedColormap(colors)
    bounds = np.arange(-0.5, n_features + 0.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)
    width = max(12, min(42, 7 + n_features * 0.38))
    height = max(7, min(24, 3 + n_methods * 0.45))
    fig, ax = plt.subplots(figsize=(width, height))
    mesh = sns.heatmap(
        rank_matrix, cmap=cmap, norm=norm, cbar=False,
        xticklabels=ordered_features, yticklabels=method_names,
        ax=ax, linewidths=0.8, linecolor="white", annot=False,
    )
    ax.set_aspect("auto")
    ax.set_xticklabels(ordered_features, rotation=90, ha="center", fontsize=max(5, min(10, 280 / n_features)), weight="bold")
    ax.set_yticklabels(method_names, rotation=0, ha="right", fontsize=9)
    cbar = fig.colorbar(mesh.get_children()[0], ax=ax, boundaries=bounds, fraction=0.025, pad=0.015)
    cbar.set_ticks([])
    cbar.ax.text(0.5, 1.01, "high", ha="center", va="bottom", fontsize=10, weight="bold", transform=cbar.ax.transAxes)
    cbar.ax.text(0.5, -0.02, "low", ha="center", va="top", fontsize=10, weight="bold", transform=cbar.ax.transAxes)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    _save(fig, output)
    plt.close(fig)


def plot_ga_heatmap(matrix, labels, output: Path) -> None:
    cmap = ListedColormap(CORR_COLORS)
    norm = BoundaryNorm(np.linspace(0, 1, 11), cmap.N)
    n = len(labels)
    size = max(8, min(18, 7 + n * 0.2))
    fig = plt.figure(figsize=(size + 1, size))
    gs = gridspec.GridSpec(1, 2, width_ratios=[30, 1], wspace=0.05)
    ax = fig.add_subplot(gs[0])
    ax.imshow(matrix, cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(n)); ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=max(7, min(12, 210 / n)))
    ax.set_yticklabels(labels, fontsize=max(7, min(12, 210 / n)))
    ax.invert_yaxis()
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="both", bottom=False, left=False)
    cbar_ax = fig.add_subplot(gs[1])
    cbar = ColorbarBase(cbar_ax, cmap=cmap, norm=norm, ticks=[0, .2, .4, .6, .8, 1], orientation="vertical")
    cbar.ax.tick_params(labelsize=11)
    fig.tight_layout()
    _save(fig, output)
    plt.close(fig)


def plot_forest(statistics, output: Path, title: str = "", omit_middle: bool = False, method_note: str = "") -> None:
    rows = sorted(statistics, key=lambda item: item["mean_advantage"], reverse=True)
    omitted = 0
    if omit_middle and len(rows) > 14:
        keep = min(10, max(7, len(rows) // 5))
        omitted = len(rows) - keep * 2
        rows = rows[:keep] + [{"feature": "...", "mean_advantage": np.nan, "ci_lower": np.nan, "ci_upper": np.nan}] + rows[-keep:]
    rows = list(reversed(rows))
    fig, ax = plt.subplots(figsize=(10, max(6, 0.38 * len(rows) + 2)))
    for i, row in enumerate(rows):
        if row["feature"] == "...":
            ax.text(-0.5, i, f"...  {omitted} features omitted", va="center", fontsize=12)
            continue
        mean = row["mean_advantage"]
        ax.errorbar(mean, i, xerr=[[mean - row["ci_lower"]], [row["ci_upper"] - mean]], fmt="o", color="darkblue", ecolor="gray", capsize=5, markersize=5)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([r["feature"] if r["feature"] != "..." else "" for r in rows], fontsize=max(7, min(12, 260 / len(rows))))
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_xlim(0.1, -1.05)
    ax.set_xticks([-1, -0.5, 0])
    if title:
        ax.set_title(title, fontsize=14, pad=12)
    if method_note:
        fig.text(0.02, 0.01, method_note, fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, output)
    plt.close(fig)
