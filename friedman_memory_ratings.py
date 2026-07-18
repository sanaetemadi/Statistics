from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import norm


DATA_PATH = BASE_DIR / "Master_Statistics_Practice_Dataset_en.csv"
SUMMARY_PLOT_PATH = BASE_DIR / "memory_rating_simple_summary.png"
POSTHOC_PLOT_PATH = BASE_DIR / "memory_rating_simple_posthoc.png"
POSTHOC_PATH = BASE_DIR / "memory_rating_posthoc_table.csv"

COLS = ["Memory_Rating_Pre", "Memory_Rating_Post", "Memory_Rating_Follow"]
LABELS = ["Pre", "Post", "Follow-up"]
PALETTE = ["#1f4e79", "#4f6d7a", "#2a9d8f"]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    missing = [col for col in COLS if col not in df.columns]
    if missing:
        raise KeyError(f"Missing expected columns: {missing}")

    clean = df.loc[:, COLS].copy()
    clean = clean.apply(pd.to_numeric, errors="coerce")
    clean = clean.dropna(axis=0, how="any").reset_index(drop=True)
    return clean


def friedman_test(df: pd.DataFrame) -> tuple[float, float]:
    stat, p_value = stats.friedmanchisquare(*(df[col].to_numpy() for col in COLS))
    return float(stat), float(p_value)


def kendalls_w(friedman_stat: float, n: int, k: int) -> float:
    if n <= 0 or k <= 1:
        return float("nan")
    return float(friedman_stat / (n * (k - 1)))


def wilcoxon_r(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    diff = diff[diff != 0]
    n = len(diff)
    if n == 0:
        return float("nan")

    res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", correction=False, mode="auto")
    p = float(res.pvalue)
    if p == 0.0:
        z_abs = np.inf
    else:
        z_abs = float(norm.isf(p / 2.0))

    direction = 1.0 if np.mean(diff) > 0 else -1.0
    return float(direction * (z_abs / np.sqrt(n)))


def wilcoxon_posthoc(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("Pre vs Post", "Memory_Rating_Pre", "Memory_Rating_Post", "Pre", "Post"),
        ("Post vs Follow-up", "Memory_Rating_Post", "Memory_Rating_Follow", "Post", "Follow-up"),
        ("Pre vs Follow-up", "Memory_Rating_Pre", "Memory_Rating_Follow", "Pre", "Follow-up"),
    ]

    rows = []
    for label, a_col, b_col, a_name, b_name in pairs:
        a = df[a_col].to_numpy()
        b = df[b_col].to_numpy()
        res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", correction=False, mode="auto")
        p_raw = float(res.pvalue)
        p_adj = min(p_raw * len(pairs), 1.0)
        r = wilcoxon_r(a, b)
        rows.append(
            {
                "Comparison": label,
                "A": a_name,
                "B": b_name,
                "W_statistic": float(res.statistic),
                "p_raw": p_raw,
                "p_bonferroni": p_adj,
                "r_effect_size": r,
                "Significant_0.05": "Yes" if p_adj < 0.05 else "No",
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(POSTHOC_PATH, index=False)
    return out


def descriptive_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label in zip(COLS, LABELS):
        values = df[col].to_numpy(dtype=float)
        n = len(values)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        se = float(sd / np.sqrt(n)) if n > 1 else np.nan
        rows.append(
            {
                "Time": label,
                "N": n,
                "Mean": mean,
                "SD": sd,
                "SE": se,
            }
        )
    return pd.DataFrame(rows)


def make_summary_plot(df: pd.DataFrame, friedman_stat: float, friedman_p: float) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    summary = descriptive_summary(df)
    w = kendalls_w(friedman_stat, len(df), len(LABELS))

    fig, ax = plt.subplots(figsize=(10, 6.5))
    x = np.arange(len(LABELS))
    means = summary["Mean"].to_numpy(dtype=float)
    ses = summary["SE"].to_numpy(dtype=float)

    bars = ax.bar(
        x,
        means,
        yerr=ses,
        capsize=6,
        color=PALETTE,
        edgecolor="#2f2f2f",
        linewidth=1.0,
        alpha=0.92,
    )

    ax.plot(x, means, color="#224b6b", marker="o", linewidth=2.2, markersize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel("Mean Memory Rating", fontsize=13)
    ax.set_xlabel("Time Point", fontsize=13)
    ax.set_title("Memory Ratings Across Time", fontsize=18, weight="bold", pad=14)
    ax.set_ylim(0.5, max(means + ses) + 0.8)
    ax.grid(axis="y", alpha=0.18)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, mean in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
            color="#222222",
        )

    summary_text = (
        "Friedman test results\n"
        f"Chi-square = {friedman_stat:.3f}\n"
        f"Kendall's W = {w:.3f}\n"
        f"p-value = {friedman_p:.4g}\n"
        "Interpretation: memory ratings changed across time."
    )
    ax.text(
        0.02,
        0.98,
        summary_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#1f4e79", linewidth=1.1, alpha=0.97),
    )

    fig.tight_layout()
    fig.savefig(SUMMARY_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_posthoc_plot(posthoc: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(10, 4.8))

    if posthoc.empty:
        ax.text(0.5, 0.5, "No post-hoc tests were available.", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        fig.savefig(POSTHOC_PLOT_PATH, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    plot_df = posthoc.copy().reset_index(drop=True)
    plot_df["y"] = np.arange(len(plot_df))[::-1]
    colors = np.where(plot_df["Significant_0.05"] == "Yes", "#2a9d8f", "#9aa5b1")

    ax.axvline(0.05, color="#6b7280", linestyle="--", linewidth=1.2)
    ax.scatter(plot_df["p_bonferroni"], plot_df["y"], s=90, c=colors, edgecolor="#2f2f2f", linewidth=0.8)

    for _, row in plot_df.iterrows():
        ax.text(
            row["p_bonferroni"] + 0.01,
            row["y"],
            f"r = {row['r_effect_size']:.2f}, {'significant' if row['Significant_0.05'] == 'Yes' else 'not significant'}",
            va="center",
            ha="left",
            fontsize=11,
        )

    ax.set_yticks(plot_df["y"])
    ax.set_yticklabels(plot_df["Comparison"])
    ax.set_xlabel("Bonferroni-adjusted p-value", fontsize=13)
    ax.set_title("Simple Post-hoc Summary", fontsize=18, weight="bold", pad=14)
    ax.set_xlim(0, max(0.08, float(plot_df["p_bonferroni"].max()) + 0.08))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(POSTHOC_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = load_data()
    friedman_stat, friedman_p = friedman_test(df)
    posthoc = wilcoxon_posthoc(df)

    make_summary_plot(df, friedman_stat, friedman_p)
    make_posthoc_plot(posthoc)

    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 20)

    print("Friedman Test on Memory Rating Variables")
    print(f"Rows analyzed: {len(df)}")
    print(f"Friedman chi-square = {friedman_stat:.4f}")
    print(f"Kendall's W = {kendalls_w(friedman_stat, len(df), len(LABELS)):.4f}")
    print(f"p-value = {friedman_p:.6g}")
    print()
    print("Descriptive summary")
    summary = descriptive_summary(df)
    print(summary.to_string(index=False, formatters={"Mean": "{:.3f}".format, "SD": "{:.3f}".format, "SE": "{:.3f}".format}))
    print()
    print("Post-hoc Wilcoxon Signed-Rank Tests with Bonferroni correction")
    pretty = posthoc.copy()
    pretty["W_statistic"] = pretty["W_statistic"].map(lambda x: f"{x:.3f}")
    pretty["p_raw"] = pretty["p_raw"].map(lambda x: f"{x:.6g}")
    pretty["p_bonferroni"] = pretty["p_bonferroni"].map(lambda x: f"{x:.6g}")
    pretty["r_effect_size"] = pretty["r_effect_size"].map(lambda x: f"{x:.3f}")
    print(pretty.to_string(index=False))
    print()
    print(f"Saved summary plot to: {SUMMARY_PLOT_PATH}")
    print(f"Saved post-hoc plot to: {POSTHOC_PLOT_PATH}")
    print(f"Saved post-hoc table to: {POSTHOC_PATH}")


if __name__ == "__main__":
    main()
