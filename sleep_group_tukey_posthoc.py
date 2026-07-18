from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".matplotlib_cache")))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multicomp import pairwise_tukeyhsd


DATA_PATH = Path(__file__).with_name("Master_Statistics_Practice_Dataset_en.csv")
OUTPUT_PATH = Path(__file__).with_name("tukey_posthoc_sleep_group.png")
GROUP_ORDER = ["Low", "Medium", "High"]
PAIR_ORDER = [
    ("Medium", "Low"),
    ("High", "Medium"),
    ("High", "Low"),
]


def clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Sleep_Group", "Memory_Score"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Missing required column(s): {', '.join(sorted(missing))}")

    clean = df[["Sleep_Group", "Memory_Score"]].copy()
    clean["Memory_Score"] = pd.to_numeric(clean["Memory_Score"], errors="coerce")
    clean = clean.dropna(subset=["Sleep_Group", "Memory_Score"])
    clean["Sleep_Group"] = clean["Sleep_Group"].astype(str).str.strip()
    clean = clean[clean["Sleep_Group"].isin(GROUP_ORDER)].copy()
    clean["Sleep_Group"] = pd.Categorical(clean["Sleep_Group"], categories=GROUP_ORDER, ordered=True)
    return clean


def extract_ordered_results(clean: pd.DataFrame, tukey_result) -> pd.DataFrame:
    group_means = clean.groupby("Sleep_Group", observed=True)["Memory_Score"].mean().to_dict()
    exact_rows = {}
    for (group1, group2), mean_diff, p_value, confint, reject in zip(
        combinations(tukey_result.groupsunique.tolist(), 2),
        tukey_result.meandiffs,
        tukey_result.pvalues,
        tukey_result.confint,
        tukey_result.reject,
        strict=True,
    ):
        exact_rows[frozenset({str(group1), str(group2)})] = {
            "group1": str(group1),
            "group2": str(group2),
            "mean_diff": float(mean_diff),
            "p_value": float(p_value),
            "lower": float(confint[0]),
            "upper": float(confint[1]),
            "reject": bool(reject),
        }

    rows = []
    for first, second in PAIR_ORDER:
        row = exact_rows[frozenset({first, second})]
        mean_diff = float(group_means[first] - group_means[second])
        half_width = (row["upper"] - row["lower"]) / 2.0
        rows.append(
            {
                "Comparison": f"{first} vs {second}",
                "Mean difference": mean_diff,
                "Lower": mean_diff - half_width,
                "Upper": mean_diff + half_width,
                "Adjusted p-value": row["p_value"],
                "Significant": row["reject"],
            }
        )

    return pd.DataFrame(rows)


def format_p_value(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    if value < 0.001:
        return f"p = {value:.2e}"
    return f"p = {value:.3f}"


def format_ci(lower: float, upper: float) -> str:
    return f"[{lower:.2f}, {upper:.2f}]"


def print_results_table(results: pd.DataFrame) -> None:
    table = pd.DataFrame(
        {
            "Comparison": results["Comparison"],
            "Mean difference": results["Mean difference"].map(lambda x: f"{x:.2f}"),
            "95% CI": [
                format_ci(lower, upper)
                for lower, upper in zip(results["Lower"], results["Upper"], strict=True)
            ],
            "Adjusted p-value": results["Adjusted p-value"].map(format_p_value),
            "Significant": results["Significant"].map(lambda x: "Significant" if x else "Not significant"),
        }
    )

    print("\nTukey HSD post-hoc comparisons for Sleep_Group")
    print("Pairwise comparisons following the significant main effect of Sleep Group in the two-way ANOVA.")
    print(table.to_string(index=False))


def render_plot(results: pd.DataFrame, output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(13.5, 6.8), facecolor="white")
    ax.set_facecolor("white")

    y_positions = np.arange(len(results))[::-1]
    x_min = float(min(0.0, results["Lower"].min()))
    x_max = float(results["Upper"].max())
    span = max(x_max - x_min, 1.0)
    x_pad = max(span * 0.12, 1.0)
    ax.set_xlim(x_min - x_pad, x_max + x_pad * 1.7)

    ax.axvline(0, color="#666666", linestyle="--", linewidth=1.3, zorder=1)
    ax.grid(axis="x", color="#e8e8e8", linewidth=0.9)
    ax.grid(axis="y", visible=False)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#bdbdbd")
    ax.spines["bottom"].set_color("#bdbdbd")

    for y, (_, row) in zip(y_positions, results.iterrows(), strict=True):
        significant = bool(row["Significant"])
        color = "#D55E00" if significant else "#0072B2"
        lower = float(row["Lower"])
        upper = float(row["Upper"])
        mean_diff = float(row["Mean difference"])
        p_value = float(row["Adjusted p-value"])
        xerr = np.array([[mean_diff - lower], [upper - mean_diff]])

        ax.errorbar(
            mean_diff,
            y,
            xerr=xerr,
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=2.4,
            capsize=8,
            markersize=9,
            markerfacecolor="white",
            markeredgewidth=2.2,
            zorder=3,
        )

        status = "Significant" if significant else "Not significant"
        ax.text(
            upper + x_pad * 0.18,
            y,
            f"MD = {mean_diff:.2f}   {format_p_value(p_value)}   {status}",
            ha="left",
            va="center",
            fontsize=11,
            color=color,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(results["Comparison"], fontsize=12)
    ax.set_xlabel("Mean difference in Memory_Score", fontsize=13)
    ax.set_title("Tukey Post-hoc Comparisons for Sleep Groups", fontsize=18, fontweight="bold", pad=16)
    ax.text(
        0.5,
        1.015,
        "Pairwise comparisons following the significant main effect of Sleep Group in the two-way ANOVA.",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=11,
        color="#555555",
    )
    ax.text(
        0.0,
        -0.18,
        "A confidence interval that does not cross 0 is statistically significant after Tukey adjustment.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color="#666666",
        style="italic",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    clean = clean_data(DATA_PATH)
    tukey_result = pairwise_tukeyhsd(endog=clean["Memory_Score"], groups=clean["Sleep_Group"], alpha=0.05)
    ordered_results = extract_ordered_results(clean, tukey_result)
    print_results_table(ordered_results)
    render_plot(ordered_results, OUTPUT_PATH)
    print(f"\nSaved plot: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
