from __future__ import annotations

import os
import math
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
from statsmodels.stats.anova import AnovaRM


DATA_PATH = BASE_DIR / "Master_Statistics_Practice_Dataset_en.csv"
MAIN_FIG_PATH = BASE_DIR / "memory_rm_anova_main_plot.png"
POSTHOC_FIG_PATH = BASE_DIR / "memory_rm_anova_posthoc_plot.png"
REPORT_PATH = BASE_DIR / "memory_rm_anova_report.txt"
DESCRIPTIVES_PATH = BASE_DIR / "memory_rm_anova_descriptives.csv"
PAIRWISE_PATH = BASE_DIR / "memory_rm_anova_pairwise.csv"
LONG_PATH = BASE_DIR / "memory_rm_anova_long.csv"

TIME_ORDER = ["Pre-test", "Post-test", "Follow-up"]
TIME_MAP = {
    "Memory_Pre": "Pre-test",
    "Memory_Post": "Post-test",
    "Memory_Follow": "Follow-up",
}


def format_p(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}"


def format_p_plain(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 0.001:
        return "< .001"
    return f"= {p:.3f}"


def t_critical(alpha: float, df: float) -> float:
    return stats.t.ppf(1 - alpha / 2, df)


def build_helmert_matrix(k: int) -> np.ndarray:
    if k < 2:
        raise ValueError("Need at least two conditions.")
    h = np.zeros((k - 1, k), dtype=float)
    for i in range(1, k):
        scale = math.sqrt(i * (i + 1))
        h[i - 1, :i] = 1.0 / scale
        h[i - 1, i] = -i / scale
    return h


def mauchly_test(data_wide: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    n, k = data_wide.shape
    cov = np.cov(data_wide.to_numpy(dtype=float), rowvar=False, ddof=1)
    helmert = build_helmert_matrix(k)
    contrast_cov = helmert @ cov @ helmert.T

    sign, logdet = np.linalg.slogdet(contrast_cov)
    if sign <= 0:
        w = 0.0
        chi2 = np.inf
        p = 0.0
    else:
        trace = np.trace(contrast_cov)
        w = math.exp(logdet) / (trace / (k - 1)) ** (k - 1)
        correction = 1 - ((2 * k * k + k + 2) / (6 * (k - 1) * (n - 1)))
        chi2 = -(n - 1) * correction * math.log(max(w, np.finfo(float).tiny))
        df = (k * (k - 1) // 2) - 1
        p = stats.chi2.sf(chi2, df)

    return {
        "W": float(w),
        "chi2": float(chi2),
        "df": float((k * (k - 1) // 2) - 1),
        "p": float(p),
    }


def greenhouse_geisser_epsilon(data_wide: pd.DataFrame) -> float:
    k = data_wide.shape[1]
    cov = np.cov(data_wide.to_numpy(dtype=float), rowvar=False, ddof=1)
    helmert = build_helmert_matrix(k)
    contrast_cov = helmert @ cov @ helmert.T
    eigvals = np.linalg.eigvalsh(contrast_cov)
    eigvals = eigvals[eigvals > 1e-12]
    if len(eigvals) == 0:
        return 1.0
    eps = (eigvals.sum() ** 2) / ((k - 1) * np.square(eigvals).sum())
    return float(np.clip(eps, 1.0 / (k - 1), 1.0))


def repeated_measures_anova(data_long: pd.DataFrame) -> pd.DataFrame:
    aov = AnovaRM(data_long, depvar="Memory_Score", subject="Participant_ID", within=["Time"]).fit()
    table = aov.anova_table.reset_index().rename(columns={"index": "Effect"})
    return table


def rm_anova_ss(data_wide: pd.DataFrame) -> dict[str, float]:
    x = data_wide.to_numpy(dtype=float)
    n, k = x.shape
    grand_mean = x.mean()
    subject_means = x.mean(axis=1)
    time_means = x.mean(axis=0)

    ss_time = n * np.sum((time_means - grand_mean) ** 2)
    ss_subjects = k * np.sum((subject_means - grand_mean) ** 2)
    ss_total = np.sum((x - grand_mean) ** 2)
    ss_error = ss_total - ss_time - ss_subjects

    df_time = k - 1
    df_subjects = n - 1
    df_error = df_time * df_subjects
    ms_time = ss_time / df_time
    ms_error = ss_error / df_error
    f = ms_time / ms_error
    p = stats.f.sf(f, df_time, df_error)
    eta_p2 = ss_time / (ss_time + ss_error)

    return {
        "ss_time": float(ss_time),
        "ss_subjects": float(ss_subjects),
        "ss_error": float(ss_error),
        "ss_total": float(ss_total),
        "df_time": float(df_time),
        "df_subjects": float(df_subjects),
        "df_error": float(df_error),
        "f": float(f),
        "p": float(p),
        "eta_p2": float(eta_p2),
    }


def paired_bonferroni(a: np.ndarray, b: np.ndarray, alpha: float = 0.05, m: int = 3) -> dict[str, float]:
    diff = a - b
    n = len(diff)
    mean_diff = diff.mean()
    sd_diff = diff.std(ddof=1)
    se_diff = sd_diff / math.sqrt(n)
    t_stat = mean_diff / se_diff
    df = n - 1
    p_raw = stats.ttest_rel(a, b).pvalue
    p_adj = min(p_raw * m, 1.0)
    crit = t_critical(alpha / m, df)
    ci_half = crit * se_diff
    dz = mean_diff / sd_diff
    return {
        "n": float(n),
        "mean_diff": float(mean_diff),
        "t": float(t_stat),
        "df": float(df),
        "p_raw": float(p_raw),
        "p_adj": float(p_adj),
        "ci_low": float(mean_diff - ci_half),
        "ci_high": float(mean_diff + ci_half),
        "cohen_dz": float(dz),
    }


def descriptive_stats(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for time in TIME_ORDER:
        vals = long_df.loc[long_df["Time"] == time, "Memory_Score"].to_numpy(dtype=float)
        n = len(vals)
        mean = vals.mean()
        sd = vals.std(ddof=1)
        se = sd / math.sqrt(n)
        crit = t_critical(0.05, n - 1)
        ci_half = crit * se
        rows.append(
            {
                "Time": time,
                "N": n,
                "Mean": mean,
                "SD": sd,
                "SE": se,
                "CI_Lower": mean - ci_half,
                "CI_Upper": mean + ci_half,
            }
        )
    return pd.DataFrame(rows)


def load_and_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA_PATH)
    required = ["ID", "Memory_Pre", "Memory_Post", "Memory_Follow"]
    df = raw.loc[:, required].copy()
    for col in required[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    clean = df.dropna(subset=required[1:]).copy()
    clean = clean.rename(columns={"ID": "Participant_ID"})
    clean["Participant_ID"] = clean["Participant_ID"].astype(str)
    return raw, clean


def to_long(clean: pd.DataFrame) -> pd.DataFrame:
    long_df = clean.melt(
        id_vars=["Participant_ID"],
        value_vars=["Memory_Pre", "Memory_Post", "Memory_Follow"],
        var_name="Time_Source",
        value_name="Memory_Score",
    )
    long_df["Time"] = long_df["Time_Source"].map(TIME_MAP)
    long_df = long_df.drop(columns=["Time_Source"]).loc[:, ["Participant_ID", "Time", "Memory_Score"]]
    long_df["Time"] = pd.Categorical(long_df["Time"], categories=TIME_ORDER, ordered=True)
    return long_df


def significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def make_main_plot(desc: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10.5, 7.2))

    x_positions = np.arange(len(TIME_ORDER))
    summary = desc.set_index("Time").loc[TIME_ORDER]

    means = summary["Mean"].to_numpy(dtype=float)
    ci_low = summary["CI_Lower"].to_numpy(dtype=float)
    ci_high = summary["CI_Upper"].to_numpy(dtype=float)

    ax.fill_between(
        x_positions,
        ci_low,
        ci_high,
        color="#1f77b4",
        alpha=0.12,
        linewidth=0,
        zorder=1,
    )
    ax.plot(
        x_positions,
        means,
        color="#1f77b4",
        lw=3.0,
        marker="o",
        markersize=9,
        markerfacecolor="#1f77b4",
        markeredgecolor="#1f77b4",
        zorder=3,
    )
    ax.errorbar(
        x_positions,
        means,
        yerr=[means - ci_low, ci_high - means],
        fmt="none",
        ecolor="#1f77b4",
        elinewidth=1.8,
        capsize=5,
        capthick=1.8,
        zorder=2,
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(TIME_ORDER)
    ax.set_xlabel("Measurement Time", fontsize=13)
    ax.set_ylabel("Mean Memory Score", fontsize=13)
    ax.set_title("Changes in Memory Scores Across Time", fontsize=16, weight="bold", pad=16)

    ymin = summary["CI_Lower"].min()
    ymax = summary["CI_Upper"].max()
    yrange = ymax - ymin
    if yrange <= 0:
        yrange = 1.0
    ax.set_ylim(ymin - 0.12 * yrange, ymax + 0.14 * yrange)

    ax.grid(axis="y", alpha=0.14)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(MAIN_FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_posthoc_plot(pairwise: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10.2, 5.8))

    if pairwise.empty:
        ax.text(0.5, 0.5, "No post-hoc comparisons were run.", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        fig.savefig(POSTHOC_FIG_PATH, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    desired_order = [
        "Pre-test vs Post-test",
        "Pre-test vs Follow-up",
        "Post-test vs Follow-up",
    ]
    plot_df = pairwise.copy()
    plot_df["Comparison"] = plot_df["A"] + " vs " + plot_df["B"]
    plot_df["Significant"] = plot_df["p_adj"] < 0.05
    plot_df["Comparison"] = pd.Categorical(plot_df["Comparison"], categories=desired_order, ordered=True)
    plot_df = plot_df.sort_values("Comparison").reset_index(drop=True)
    y_positions = np.arange(len(plot_df))[::-1]

    colors = np.where(plot_df["Significant"], "#2ca02c", "#d62728")
    ax.axvline(0, color="#555555", lw=1.2, ls="--", zorder=0)
    ax.errorbar(
        plot_df["mean_diff"],
        y_positions,
        xerr=[plot_df["mean_diff"] - plot_df["ci_low"], plot_df["ci_high"] - plot_df["mean_diff"]],
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=2,
        capsize=5,
        markersize=8,
        zorder=2,
    )
    ax.scatter(plot_df["mean_diff"], y_positions, c=colors, s=55, zorder=3)

    x_span = plot_df["ci_high"].max() - plot_df["ci_low"].min()
    label_offset = 0.04 * x_span if x_span > 0 else 0.3
    for x, y, p in zip(plot_df["mean_diff"], y_positions, plot_df["p_adj"]):
        label_x = x + label_offset if x < 0 else x - label_offset
        ha = "left" if x < 0 else "right"
        ax.text(label_x, y, f"{format_p_plain(p)}", va="center", ha=ha, fontsize=10, color="#333333")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(plot_df["Comparison"])
    ax.set_xlabel("Mean difference in Memory Score", fontsize=13)
    ax.set_title("Post-hoc Pairwise Comparisons", fontsize=16, weight="bold", pad=14)
    ax.set_xlim(
        min(plot_df["ci_low"].min(), 0) - 0.15 * abs(plot_df["ci_low"].min()),
        max(plot_df["ci_high"].max(), 0) + 0.15 * abs(plot_df["ci_high"].max()),
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markersize=8, label="Significant"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markersize=8, label="Not significant"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="lower right", title="Adjusted p-value")
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(POSTHOC_FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    raw, clean = load_and_clean()
    long_df = to_long(clean)
    desc = descriptive_stats(long_df)
    wide = clean.loc[:, ["Memory_Pre", "Memory_Post", "Memory_Follow"]].copy()
    wide.columns = TIME_ORDER

    sphericity = mauchly_test(wide, TIME_ORDER)
    eps_gg = greenhouse_geisser_epsilon(wide)
    anova_table = repeated_measures_anova(long_df)
    anova = rm_anova_ss(wide)

    corrected = sphericity["p"] < 0.05
    df1 = anova["df_time"] * eps_gg if corrected else anova["df_time"]
    df2 = anova["df_error"] * eps_gg if corrected else anova["df_error"]
    p_report = stats.f.sf(anova["f"], df1, df2)

    pairwise_rows = []
    if p_report < 0.05:
        comparisons = [
            ("Pre-test", "Post-test"),
            ("Pre-test", "Follow-up"),
            ("Post-test", "Follow-up"),
        ]
        lookup = {
            "Pre-test": clean["Memory_Pre"].to_numpy(dtype=float),
            "Post-test": clean["Memory_Post"].to_numpy(dtype=float),
            "Follow-up": clean["Memory_Follow"].to_numpy(dtype=float),
        }
        for a, b in comparisons:
            res = paired_bonferroni(lookup[a], lookup[b])
            pairwise_rows.append({"A": a, "B": b, **res})
    pairwise = pd.DataFrame(pairwise_rows)

    long_df.to_csv(LONG_PATH, index=False)
    desc.to_csv(DESCRIPTIVES_PATH, index=False)
    pairwise.to_csv(PAIRWISE_PATH, index=False)
    make_main_plot(desc)
    make_posthoc_plot(pairwise)

    effect_label = "small" if anova["eta_p2"] < 0.06 else "medium" if anova["eta_p2"] < 0.14 else "large"
    direction = (
        "Memory scores increased steadily from pre-test to post-test to follow-up."
        if desc["Mean"].is_monotonic_increasing
        else "Memory scores changed across the three time points."
    )

    print("Data cleaning")
    print(f"- Rows in original dataset: {len(raw)}")
    print(f"- Rows retained after removing missing values in Memory_Pre, Memory_Post, and Memory_Follow: {len(clean)}")
    print(f"- Rows removed: {len(raw) - len(clean)}")

    print("\nLong-format data preview")
    print(long_df.sort_values(["Participant_ID", "Time"]).head(9).to_string(index=False))

    print("\nDescriptive statistics by time point")
    print(desc.assign(
        Mean=desc["Mean"].round(3),
        SD=desc["SD"].round(3),
        SE=desc["SE"].round(3),
        CI_Lower=desc["CI_Lower"].round(3),
        CI_Upper=desc["CI_Upper"].round(3),
    ).to_string(index=False))

    print("\nSphericity check")
    print(
        f"- Mauchly's W = {sphericity['W']:.4f}, "
        f"chi-square({int(sphericity['df'])}) = {sphericity['chi2']:.4f}, {format_p(sphericity['p'])}"
    )
    print(f"- Greenhouse-Geisser epsilon = {eps_gg:.4f}")

    print("\nRepeated measures ANOVA")
    if corrected:
        print(
            f"- Greenhouse-Geisser corrected: F({df1:.3f}, {df2:.3f}) = {anova['f']:.4f}, "
            f"{format_p(p_report)}, partial eta squared = {anova['eta_p2']:.4f}"
        )
    else:
        print(
            f"- Standard RM ANOVA: F({anova['df_time']:.0f}, {anova['df_error']:.0f}) = {anova['f']:.4f}, "
            f"{format_p(anova['p'])}, partial eta squared = {anova['eta_p2']:.4f}"
        )
    print(f"- Statistically significant at alpha = .05: {'Yes' if p_report < 0.05 else 'No'}")

    if not pairwise.empty:
        print("\nPairwise comparisons with Bonferroni correction")
        pretty = pairwise.copy()
        pretty["Mean_Difference"] = pretty["mean_diff"].round(3)
        pretty["t"] = pretty["t"].round(3)
        pretty["df"] = pretty["df"].astype(int)
        pretty["Adjusted_p"] = pretty["p_adj"].map(format_p_plain)
        pretty["CI_Lower"] = pretty["ci_low"].round(3)
        pretty["CI_Upper"] = pretty["ci_high"].round(3)
        pretty["Cohen_dz"] = pretty["cohen_dz"].round(3)
        pretty["Significant"] = np.where(pretty["p_adj"] < 0.05, "Yes", "No")
        print(
            pretty[
                ["A", "B", "Mean_Difference", "t", "df", "Adjusted_p", "CI_Lower", "CI_Upper", "Cohen_dz", "Significant"]
            ].to_string(index=False)
        )
    else:
        print("\nPairwise comparisons with Bonferroni correction")
        print("- No pairwise tests were run because the overall time effect was not significant.")

    report_lines = [
        "Repeated Measures ANOVA on Memory Scores",
        "",
        "Data cleaning",
        f"- Rows in original dataset: {len(raw)}",
        f"- Rows retained after removing missing values: {len(clean)}",
        f"- Rows removed: {len(raw) - len(clean)}",
        "",
        "Descriptive statistics",
        desc.to_string(index=False),
        "",
        "Sphericity",
        f"- Mauchly's W = {sphericity['W']:.4f}",
        f"- Chi-square({int(sphericity['df'])}) = {sphericity['chi2']:.4f}",
        f"- {format_p(sphericity['p'])}",
        f"- Greenhouse-Geisser epsilon = {eps_gg:.4f}",
        "",
        "Repeated measures ANOVA",
        (
            f"- Greenhouse-Geisser corrected F({df1:.3f}, {df2:.3f}) = {anova['f']:.4f}, "
            f"{format_p(p_report)}, partial eta squared = {anova['eta_p2']:.4f}"
            if corrected
            else f"- Standard F({anova['df_time']:.0f}, {anova['df_error']:.0f}) = {anova['f']:.4f}, "
            f"{format_p(anova['p'])}, partial eta squared = {anova['eta_p2']:.4f}"
        ),
        f"- Effect magnitude: {effect_label}",
        "",
        "Pairwise comparisons (Bonferroni corrected)",
        pairwise.to_string(index=False) if not pairwise.empty else "No pairwise comparisons were required.",
        "",
        "Interpretation",
        f"- {('Memory scores changed significantly over time.' if p_report < 0.05 else 'Memory scores did not change significantly over time.')}",
        f"- {direction}",
        (
            f"- Significant pairwise differences after Bonferroni correction: {', '.join(pairwise.loc[pairwise['p_adj'] < 0.05, 'A'] + ' vs. ' + pairwise.loc[pairwise['p_adj'] < 0.05, 'B'])}."
            if not pairwise.empty and (pairwise["p_adj"] < 0.05).any()
            else "- No pairwise differences remained significant after Bonferroni correction."
        ),
        f"- The partial eta squared indicates a {effect_label} effect.",
        "",
        f"Main figure saved to: {MAIN_FIG_PATH}",
        f"Post-hoc figure saved to: {POSTHOC_FIG_PATH}",
    ]
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nConcise interpretation")
    print(f"- {'Memory scores changed significantly over time.' if p_report < 0.05 else 'Memory scores did not change significantly over time.'}")
    print(f"- {direction}")
    if not pairwise.empty and (pairwise["p_adj"] < 0.05).any():
        sig = pairwise.loc[pairwise["p_adj"] < 0.05, ["A", "B"]]
        sig_text = "; ".join(f"{a} vs. {b}" for a, b in sig.to_numpy())
        print(f"- Significant pairwise differences after Bonferroni correction: {sig_text}.")
    else:
        print("- No pairwise differences remained significant after Bonferroni correction.")
    print(f"- The partial eta squared indicates a {effect_label} effect.")
    print(f"\nMain figure saved to: {MAIN_FIG_PATH}")
    print(f"Post-hoc figure saved to: {POSTHOC_FIG_PATH}")
    print(f"Statistical outputs saved to: {REPORT_PATH}, {DESCRIPTIVES_PATH}, {PAIRWISE_PATH}, {LONG_PATH}")


if __name__ == "__main__":
    main()
