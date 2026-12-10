# -*- coding: utf-8 -*-
"""
Publication-ready grayscale plots (300 DPI) comparing OLS Normal vs Student-t MLE DCF valuations.
"""
import pathlib
from typing import Dict, Any
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.stats import gaussian_kde


def setup_plot_style() -> None:
    """Configure clean monochrome academic chart styling at 300 DPI."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Calibri", "Arial"]
    plt.rcParams["font.size"] = 9.5
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = "#E6E6E6"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.85


def _format_pln(val: float, _pos: int) -> str:
    """Format PLN axis values cleanly based on magnitude."""
    if abs(val) >= 1000:
        return f"{val:,.0f}"
    if abs(val) >= 100:
        return f"{val:.0f}"
    return f"{val:.1f}"


def plot_density_comparison(
    sim_results: Dict[str, Any],
    company_key: str,
    company_name: str,
    output_path: pathlib.Path,
) -> None:
    """Generate KDE density comparison between Variant A (Normal) and Variant B (Student-t)."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))

    p_norm = sim_results["prices_norm"]
    p_stud = sim_results["prices_stud"]

    low_lim = max(0.0, float(min(np.percentile(p_norm, 0.5), np.percentile(p_stud, 0.5)) * 0.96))
    high_lim = float(max(np.percentile(p_norm, 99.5), np.percentile(p_stud, 99.5)) * 1.04)
    x_grid = np.linspace(low_lim, high_lim, 500)

    y_norm = gaussian_kde(p_norm)(x_grid)
    y_stud = gaussian_kde(p_stud)(x_grid)

    ax.plot(x_grid, y_norm, color="#666666", linestyle="--", linewidth=1.6, label="Variant A: Normal (OLS)")
    ax.plot(x_grid, y_stud, color="#111111", linestyle="-", linewidth=1.9, label="Variant B: Student-t (MLE)")
    ax.fill_between(x_grid, y_stud, color="#CCCCCC", alpha=0.28)

    med_norm = sim_results["summary_norm"]["median_q50"]
    med_stud = sim_results["summary_stud"]["median_q50"]
    ax.axvline(med_norm, color="#777777", linestyle=":", linewidth=1.1, label=f"Median A: {med_norm:,.2f} PLN")
    ax.axvline(med_stud, color="#111111", linestyle=":", linewidth=1.2, label=f"Median B: {med_stud:,.2f} PLN")

    ax.set_title(f"{company_name} ({company_key}) - DCF valuation density (N = 10,000)", fontsize=10, fontweight="bold", pad=8)
    ax.set_xlabel("Implied value per share (PLN)", fontsize=9.5)
    ax.set_ylabel("Probability density", fontsize=9.5)
    ax.set_xlim(low_lim, high_lim)
    ax.xaxis.set_major_formatter(FuncFormatter(_format_pln))
    ax.legend(fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", loc="best")

    plt.tight_layout()
    with open(output_path, "wb") as handle:
        fig.savefig(handle, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  Saved figure: {output_path.name}")


def plot_all_boxplots(all_results: Dict[str, Dict[str, Any]], output_path: pathlib.Path) -> None:
    """Generate side-by-side boxplots comparing valuation dispersion across all four GPW companies."""
    setup_plot_style()
    n_comp = len(all_results)
    fig, axes = plt.subplots(1, n_comp, figsize=(8.8, 3.4), sharey=False)
    if n_comp == 1:
        axes = [axes]

    for idx, (_comp_key, data) in enumerate(all_results.items()):
        ax = axes[idx]
        plot_data = [data["sim"]["prices_norm"], data["sim"]["prices_stud"]]

        try:
            bp = ax.boxplot(
                plot_data,
                tick_labels=["A (OLS)", "B (t-MLE)"],
                patch_artist=True,
                showmeans=True,
                meanline=True,
                widths=0.48,
                showfliers=False,
            )
        except TypeError:
            bp = ax.boxplot(
                plot_data,
                labels=["A (OLS)", "B (t-MLE)"],
                patch_artist=True,
                showmeans=True,
                meanline=True,
                widths=0.48,
                showfliers=False,
            )

        for patch, color in zip(bp["boxes"], ("#EAEAEA", "#BDBDBD")):
            patch.set_facecolor(color)
            patch.set_edgecolor("#333333")
            patch.set_linewidth(1.0)
        for median in bp["medians"]:
            median.set_color("#000000")
            median.set_linewidth(1.6)
        for mean in bp["means"]:
            mean.set_color("#555555")
            mean.set_linestyle(":")

        ax.set_title(data["info"]["ticker"], fontsize=10, fontweight="bold")
        ax.yaxis.set_major_formatter(FuncFormatter(_format_pln))
        ax.tick_params(axis="x", labelsize=8.5)
        ax.tick_params(axis="y", labelsize=8.5)
        if idx == 0:
            ax.set_ylabel("Implied value per share (PLN)", fontsize=9.5)

    fig.suptitle("DCF valuation dispersion: Variant A (Normal OLS) vs Variant B (Student-t MLE)", fontsize=10.5, fontweight="bold", y=1.02)
    plt.tight_layout(pad=0.6)
    with open(output_path, "wb") as handle:
        fig.savefig(handle, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  Saved figure: {output_path.name}")
