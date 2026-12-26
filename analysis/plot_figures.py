from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mpl_toolkits.axes_grid1.inset_locator import inset_axes


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "analysis_data"
DEFAULT_OUTPUT_DIR = ROOT / "figures"

NAVY = "#17324D"
BLUE = "#2878A5"
TEAL = "#2A9D8F"
ORANGE = "#E58B3A"
RED = "#C65353"
GREY = "#667085"
LIGHT = "#E9EEF3"
DARK = "#182230"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.edgecolor": "#B8C2CC",
    "axes.linewidth": 0.8,
    "axes.labelcolor": DARK,
    "text.color": DARK,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "grid.color": LIGHT,
    "grid.linewidth": 0.7,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


REQUIRED_COLUMNS = {
    "h_sweep_descriptives.csv": {
        "A", "H", "C", "net_pnl_mean", "gross_pnl_mean",
        "temporary_impact_cost_mean", "net_pnl_ci95_low",
        "net_pnl_ci95_high",
    },
    "theta_sweep_descriptives.csv": {
        "theta_ai", "H", "C", "net_pnl_mean",
        "net_pnl_ci95_low", "net_pnl_ci95_high",
    },
    "microstructure_descriptives.csv": {
        "market_depth", "coefficient_multiplier", "H", "net_pnl",
    },
    "robustness_h_effects.csv": {
        "hypothesis", "mean_difference", "ci95_low", "ci95_high",
    },
}


def polish(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid, alpha=0.65, linestyle="--", linewidth=0.65)
    ax.set_axisbelow(True)


def save_figure(fig, output_dir: Path, name: str, dpi: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def load_csv(data_dir: Path, filename: str) -> pd.DataFrame:
    path = data_dir / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Required input is missing: {path}\n"
            "Place the manuscript's analysis_data files in the specified data directory."
        )
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS[filename] - set(df.columns)
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {', '.join(sorted(missing))}"
        )
    if df.empty:
        raise ValueError(f"{filename} contains no data rows.")
    return df


def load_figure_inputs(root: Path) -> dict:
    path = root / "analysis" / "figure_inputs.json"
    if not path.is_file():
        raise FileNotFoundError(f"Figure configuration file is missing: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def figure_1(data_dir: Path, output_dir: Path, dpi: int):
    h = load_csv(data_dir, "h_sweep_descriptives.csv")
    h = h[h["A"] == 1].groupby("H", as_index=False)[
        ["net_pnl_mean", "gross_pnl_mean", "temporary_impact_cost_mean"]
    ].mean()
    if h.empty:
        raise ValueError("Figure 1 requires observations with A == 1.")
    h = h.rename(columns={
        "net_pnl_mean": "net_pnl",
        "gross_pnl_mean": "gross_pnl",
        "temporary_impact_cost_mean": "temporary_impact_cost",
    })
    # Accounting identity: net PnL = gross PnL - spread cost - temporary impact cost.
    h["spread_cost"] = h["gross_pnl"] - h["temporary_impact_cost"] - h["net_pnl"]

    fig, ax = plt.subplots(figsize=(7.1, 4.0))
    x = np.arange(len(h))
    width = 0.23
    ax.bar(x - width, h["gross_pnl"], width, label="Gross PnL", color=BLUE)
    ax.bar(x, h["spread_cost"], width, label="Spread cost", color=ORANGE)
    ax.bar(
        x + width, h["temporary_impact_cost"], width,
        label="Temporary impact cost", color=RED,
    )
    ax.plot(
        x, h["net_pnl"], color=NAVY, marker="o", linewidth=2.0,
        label="Net PnL", zorder=5,
    )
    ax.axhline(0, color="#7A8793", linewidth=0.8)
    ax.set_xticks(x, [f"{v:g}" for v in h["H"]])
    ax.set_xlabel("Information homogeneity (H)")
    ax.set_ylabel("Mean PnL / cost (model units)")
    ax.legend(frameon=False, ncol=2, loc="best")
    polish(ax)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig01_homogeneity_pnl_decomposition", dpi)


def figure_2(data_dir: Path, output_dir: Path, dpi: int):
    hd = load_csv(data_dir, "h_sweep_descriptives.csv")
    theta = load_csv(data_dir, "theta_sweep_descriptives.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for c, color, linestyle in [(0, BLUE, "-"), (1, ORANGE, "--")]:
        d = hd[(hd["A"] == 1) & (hd["C"] == c)].sort_values("H")
        if d.empty:
            raise ValueError(f"Figure 2 H-sweep panel has no rows for C={c}, A=1.")
        ax1.plot(
            d["H"], d["net_pnl_mean"], marker="o", color=color,
            linestyle=linestyle, linewidth=1.8, label=f"C = {c}",
        )
        ax1.fill_between(
            d["H"], d["net_pnl_ci95_low"], d["net_pnl_ci95_high"],
            color=color, alpha=0.14, linewidth=0,
        )
    ax1.set_xlabel("Information homogeneity (H)")
    ax1.set_ylabel("Mean net PnL (model units)")
    ax1.set_title("A. Homogeneity sweep")
    ax1.legend(frameon=False)
    polish(ax1)

    for (hh, cc), group in theta.groupby(["H", "C"]):
        group = group.sort_values("theta_ai")
        color = BLUE if hh == 0 else RED
        linestyle = "-" if cc == 0 else "--"
        ax2.plot(
            group["theta_ai"], group["net_pnl_mean"], marker="o",
            color=color, linestyle=linestyle, linewidth=1.5,
            label=f"H={int(hh)}, C={int(cc)}",
        )
        ax2.fill_between(
            group["theta_ai"], group["net_pnl_ci95_low"],
            group["net_pnl_ci95_high"], color=color, alpha=0.10, linewidth=0,
        )
    ax2.set_xlabel(r"AI predictive advantage ($\theta_{AI}$)")
    ax2.set_ylabel("Mean net PnL (model units)")
    ax2.set_title("B. Predictive-advantage sweep")
    ax2.legend(frameon=False, fontsize=7.0, ncol=2, loc="lower right")
    polish(ax2)

    # Inset preserves the original manuscript's detail view for C=0.
    inset = inset_axes(ax2, width="36%", height="30%", loc="upper left", borderpad=1.0)
    for hh, color in [(0, BLUE), (1, RED)]:
        group = theta[(theta["H"] == hh) & (theta["C"] == 0)].sort_values("theta_ai")
        if group.empty:
            raise ValueError(f"Figure 2 inset has no rows for H={hh}, C=0.")
        inset.plot(
            group["theta_ai"], group["net_pnl_mean"], marker="o",
            color=color, linewidth=1.35, markersize=3,
        )
        inset.fill_between(
            group["theta_ai"], group["net_pnl_ci95_low"],
            group["net_pnl_ci95_high"], color=color, alpha=0.12, linewidth=0,
        )
    inset.set_ylim(-1.1, 0.12)
    inset.set_xlim(-0.02, 0.62)
    inset.tick_params(labelsize=6.5)
    inset.grid(alpha=0.35, linestyle="--", linewidth=0.5)
    inset.text(0.04, 0.92, "C = 0 detail", transform=inset.transAxes,
               fontsize=6.5, va="top")

    fig.tight_layout(w_pad=2.0)
    save_figure(fig, output_dir, "fig02_sensitivity_panels", dpi)


def figure_3(data_dir: Path, output_dir: Path, dpi: int):
    micro = load_csv(data_dir, "microstructure_descriptives.csv")
    pivot = micro.pivot(
        index="coefficient_multiplier",
        columns=["market_depth", "H"],
        values="net_pnl",
    )
    depths = sorted(micro["market_depth"].unique())
    multipliers = sorted(micro["coefficient_multiplier"].unique())

    required_pairs = [(depth, h) for depth in depths for h in (0, 1)]
    missing = [pair for pair in required_pairs if pair not in pivot.columns]
    if missing:
        raise ValueError(f"Microstructure data lacks market_depth/H pairs: {missing}")

    matrix = np.column_stack([
        pivot[(depth, 1)].reindex(multipliers).to_numpy()
        - pivot[(depth, 0)].reindex(multipliers).to_numpy()
        for depth in depths
    ])

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    image = ax.imshow(matrix, aspect="auto", cmap="YlOrRd_r", vmin=-16, vmax=0)
    ax.set_xticks(range(len(depths)), [f"{v:g}" for v in depths])
    ax.set_yticks(range(len(multipliers)), [f"{v:g}" for v in multipliers])
    ax.set_xlabel("Market depth (D)")
    ax.set_ylabel("Temporary-impact coefficient multiplier")
    ax.set_title(r"Net-PnL contrast: $H=1$ minus $H=0$")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            rgba = image.cmap(image.norm(value))
            luminance = (
                0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            )
            ax.text(
                j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="white" if luminance < 0.48 else DARK,
            )
    colorbar = fig.colorbar(image, ax=ax, pad=0.025)
    colorbar.set_label("Net-PnL difference (model units)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_figure(fig, output_dir, "fig03_microstructure_heatmap", dpi)


def figure_4(data_dir: Path, output_dir: Path, dpi: int, inputs: dict):
    robustness = load_csv(data_dir, "robustness_h_effects.csv")
    baseline = float(inputs["figure_4"]["baseline_estimate"])

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    y = np.arange(len(robustness))
    ax.errorbar(
        robustness["mean_difference"], y,
        xerr=[
            robustness["mean_difference"] - robustness["ci95_low"],
            robustness["ci95_high"] - robustness["mean_difference"],
        ],
        fmt="o", color=BLUE, ecolor=BLUE, capsize=3,
        markersize=5, linewidth=1.2,
    )
    ax.axvline(0, color=GREY, linewidth=0.9, linestyle="--")
    ax.axvline(
        baseline, color=ORANGE, linewidth=1.25, linestyle=":",
        label=f"Baseline estimate ({baseline:.3f})",
    )
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax.set_yticks(y, robustness["hypothesis"].str.replace("_", " ", regex=False))
    ax.invert_yaxis()
    ax.set_xlabel(r"$H=1$ minus $H=0$ net-PnL contrast (95% CI)")
    polish(ax, grid="x")
    fig.tight_layout()
    save_figure(fig, output_dir, "fig04_robustness_forest", dpi)


def figure_5(output_dir: Path, dpi: int, inputs: dict):
    # These are the manuscript's reported decomposition values. They are
    # explicit inputs rather than hidden constants in the plotting code.
    cfg = inputs["figure_5"]
    components = cfg["components"]
    net_effect = float(cfg["net_pnl_effect"])

    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    cumulative = 0.0
    for item in components:
        label = item["label"]
        value = float(item["value"])
        color = item["color"]

        # Waterfall segment starts at the previous cumulative total.
        # Negative contributions extend left; positive contributions extend right.
        next_cumulative = cumulative + value
        segment_left = min(cumulative, next_cumulative)
        segment_width = abs(value)
        segment_center = (cumulative + next_cumulative) / 2

        ax.barh(
            [0], [segment_width], left=[segment_left], height=0.42,
            color=color, label=label,
        )

        if item.get("annotation") == "above":
            ax.annotate(
                f"{value:+.3f}",
                xy=(segment_center, 0.19),
                xytext=(segment_center, 0.38),
                ha="center", va="bottom", fontsize=8,
                arrowprops={"arrowstyle": "-", "lw": 0.7, "color": GREY},
            )
        else:
            ax.text(
                segment_center, 0, f"{value:+.3f}",
                ha="center", va="center", color="white",
                fontsize=8, weight="semibold",
            )

        cumulative = next_cumulative

    # The manuscript reports some component inputs at limited precision
    # (0.119 and 1.46), while the net effect is stored at higher precision.
    # Validate consistency at the figure's displayed precision (3 decimals).
    if round(cumulative, 3) != round(net_effect, 3):
        raise ValueError(
            "Figure 5 component values do not match net_pnl_effect "
            "at the displayed 3-decimal precision: "
            f"components={cumulative:.9f}, net_pnl_effect={net_effect:.9f}"
        )

    ax.axvline(
        net_effect, color=NAVY, linewidth=1.8, linestyle="--",
        label=f"Net PnL effect ({net_effect:+.3f})",
    )
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.set_yticks([0], ["AI accessibility: $A=1$ vs. $A=0$"])
    ax.set_ylim(-0.48, 0.55)
    ax.set_xlabel("Contribution to net PnL (model units)")
    ax.set_xlim(*cfg["x_limits"])
    ax.legend(
        frameon=False, ncol=2, loc="lower center",
        bbox_to_anchor=(0.5, -0.58), fontsize=8,
    )
    polish(ax, grid="x")
    fig.tight_layout()
    save_figure(fig, output_dir, "fig05_ai_accessibility_decomposition", dpi)


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the five AQCM manuscript figures from analysis_data CSVs."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help=f"Directory containing manuscript descriptive CSVs (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for PDF and PNG figures (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300)")
    args = parser.parse_args()

    if args.dpi < 100:
        parser.error("--dpi must be at least 100.")

    inputs = load_figure_inputs(ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    figure_1(args.data_dir, args.output_dir, args.dpi)
    figure_2(args.data_dir, args.output_dir, args.dpi)
    figure_3(args.data_dir, args.output_dir, args.dpi)
    figure_4(args.data_dir, args.output_dir, args.dpi, inputs)
    figure_5(args.output_dir, args.dpi, inputs)

    print(f"Generated 5 figures in: {args.output_dir.resolve()}")
    print("Each figure was saved as both PDF and PNG.")


if __name__ == "__main__":
    main()
