from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib_cache"))

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests


DATA_PATH = BASE_DIR / "Master_Statistics_Practice_Dataset_en.csv"
LONG_PATH = BASE_DIR / "mixed_anova_long.csv"
DESCRIPTIVES_PATH = BASE_DIR / "mixed_anova_descriptives.csv"
ANOVA_PATH = BASE_DIR / "mixed_anova_results.csv"
NORMALITY_PATH = BASE_DIR / "mixed_anova_normality.csv"
OUTLIERS_PATH = BASE_DIR / "mixed_anova_outliers.csv"
POSTHOC_PATH = BASE_DIR / "mixed_anova_posthoc.csv"
REPORT_PATH = BASE_DIR / "mixed_anova_report.txt"
MAIN_PLOT_PATH = BASE_DIR / "mixed_anova_interaction_plot.png"
POSTHOC_PLOT_PATH = BASE_DIR / "mixed_anova_posthoc_plot.png"
QQ_PLOT_PATH = BASE_DIR / "mixed_anova_qq_plots.png"

SUBJECT_COL = "ID"
TREATMENT_COL = "Treatment"
TIME_COLS = ["Memory_Pre", "Memory_Post", "Memory_Follow"]
TIME_ORDER = ["Pre-test", "Post-test", "Follow-up"]
TIME_MAP = {
    "Memory_Pre": "Pre-test",
    "Memory_Post": "Post-test",
    "Memory_Follow": "Follow-up",
}
TREATMENT_ORDER = ["Intervention", "Control"]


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
    if not np.isfinite(df) or df <= 0:
        return np.nan
    return float(stats.t.ppf(1 - alpha / 2, df))


def build_helmert_matrix(k: int) -> np.ndarray:
    if k < 2:
        raise ValueError("Need at least two repeated measurements.")
    h = np.zeros((k - 1, k), dtype=float)
    for i in range(1, k):
        scale = math.sqrt(i * (i + 1))
        h[i - 1, :i] = 1.0 / scale
        h[i - 1, i] = -i / scale
    return h


def mauchly_test(data_wide: pd.DataFrame) -> dict[str, float]:
    data = data_wide.dropna(axis=0, how="any").to_numpy(dtype=float)
    n, k = data.shape
    cov = np.cov(data, rowvar=False, ddof=1)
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
    data = data_wide.dropna(axis=0, how="any").to_numpy(dtype=float)
    k = data.shape[1]
    cov = np.cov(data, rowvar=False, ddof=1)
    helmert = build_helmert_matrix(k)
    contrast_cov = helmert @ cov @ helmert.T
    eigvals = np.linalg.eigvalsh(contrast_cov)
    eigvals = eigvals[eigvals > 1e-12]
    if len(eigvals) == 0:
        return 1.0
    eps = (eigvals.sum() ** 2) / ((k - 1) * np.square(eigvals).sum())
    return float(np.clip(eps, 1.0 / (k - 1), 1.0))


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    required = [SUBJECT_COL, TREATMENT_COL, *TIME_COLS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    clean = df.loc[:, required].copy()
    for col in TIME_COLS:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    return clean


def report_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in [SUBJECT_COL, TREATMENT_COL, *TIME_COLS]:
        rows.append({"Variable": col, "Missing": int(df[col].isna().sum())})
    return pd.DataFrame(rows)


def complete_cases(df: pd.DataFrame) -> pd.DataFrame:
    cols = [SUBJECT_COL, TREATMENT_COL, *TIME_COLS]
    return df.dropna(subset=cols).copy()


def to_long(df: pd.DataFrame) -> pd.DataFrame:
    long_df = df.melt(
        id_vars=[SUBJECT_COL, TREATMENT_COL],
        value_vars=TIME_COLS,
        var_name="Time_Source",
        value_name="Memory_Score",
    )
    long_df["Time"] = long_df["Time_Source"].map(TIME_MAP)
    long_df["Time"] = pd.Categorical(long_df["Time"], categories=TIME_ORDER, ordered=True)
    long_df[TREATMENT_COL] = pd.Categorical(
        long_df[TREATMENT_COL], categories=TREATMENT_ORDER, ordered=True
    )
    long_df = long_df.drop(columns=["Time_Source"])
    long_df = long_df.loc[:, [SUBJECT_COL, TREATMENT_COL, "Time", "Memory_Score"]]
    return long_df


def descriptive_stats(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = long_df.groupby([TREATMENT_COL, "Time"], observed=True)["Memory_Score"]
    for treatment in TREATMENT_ORDER:
        for time in TIME_ORDER:
            vals = grouped.get_group((treatment, time)).to_numpy(dtype=float)
            n = len(vals)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if n > 1 else np.nan
            se = float(sd / math.sqrt(n)) if n > 1 else np.nan
            crit = t_critical(0.05, n - 1)
            ci_half = crit * se if np.isfinite(crit) and np.isfinite(se) else np.nan
            rows.append(
                {
                    "Treatment": treatment,
                    "Time": time,
                    "N": n,
                    "Mean": mean,
                    "SD": sd,
                    "SE": se,
                    "CI_Lower": mean - ci_half if np.isfinite(ci_half) else np.nan,
                    "CI_Upper": mean + ci_half if np.isfinite(ci_half) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def subject_means(long_df: pd.DataFrame) -> pd.Series:
    return long_df.groupby([TREATMENT_COL, SUBJECT_COL], observed=True)["Memory_Score"].mean()


def cell_means(long_df: pd.DataFrame) -> pd.Series:
    return long_df.groupby([TREATMENT_COL, "Time"], observed=True)["Memory_Score"].mean()


def mixed_anova(long_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    treatments = TREATMENT_ORDER
    times = TIME_ORDER
    a = len(treatments)
    b = len(times)
    n_total = long_df[SUBJECT_COL].nunique()
    n_by_group = long_df.groupby(TREATMENT_COL, observed=True)[SUBJECT_COL].nunique().reindex(treatments)

    grand_mean = float(long_df["Memory_Score"].mean())
    group_means = long_df.groupby(TREATMENT_COL, observed=True)["Memory_Score"].mean().reindex(treatments)
    time_means = long_df.groupby("Time", observed=True)["Memory_Score"].mean().reindex(times)
    subj_means = subject_means(long_df)
    cell_mean_lookup = cell_means(long_df)

    ss_treat = 0.0
    for treatment in treatments:
        ss_treat += b * n_by_group[treatment] * (group_means[treatment] - grand_mean) ** 2

    ss_subj_treat = 0.0
    for (treatment, _subject), sm in subj_means.items():
        ss_subj_treat += b * (sm - group_means[treatment]) ** 2

    ss_time = n_total * sum((time_means[time] - grand_mean) ** 2 for time in times)

    ss_interaction = 0.0
    for treatment in treatments:
        for time in times:
            cell_mean = cell_mean_lookup[(treatment, time)]
            ss_interaction += n_by_group[treatment] * (
                cell_mean - group_means[treatment] - time_means[time] + grand_mean
            ) ** 2

    ss_within_total = 0.0
    for (treatment, subject), sm in subj_means.items():
        subj_rows = long_df[(long_df[TREATMENT_COL] == treatment) & (long_df[SUBJECT_COL] == subject)]
        ss_within_total += float(np.sum((subj_rows["Memory_Score"].to_numpy(dtype=float) - sm) ** 2))

    ss_error = max(ss_within_total - ss_time - ss_interaction, 0.0)

    df_treat = a - 1
    df_subj_treat = n_total - a
    df_time = b - 1
    df_interaction = (a - 1) * (b - 1)
    df_error = (n_total - a) * (b - 1)

    ms_treat = ss_treat / df_treat
    ms_subj_treat = ss_subj_treat / df_subj_treat
    ms_time = ss_time / df_time
    ms_interaction = ss_interaction / df_interaction
    ms_error = ss_error / df_error

    f_treat = ms_treat / ms_subj_treat
    f_time = ms_time / ms_error
    f_interaction = ms_interaction / ms_error

    p_treat = stats.f.sf(f_treat, df_treat, df_subj_treat)
    p_time = stats.f.sf(f_time, df_time, df_error)
    p_interaction = stats.f.sf(f_interaction, df_interaction, df_error)

    eta_treat = ss_treat / (ss_treat + ss_subj_treat)
    eta_time = ss_time / (ss_time + ss_error)
    eta_interaction = ss_interaction / (ss_interaction + ss_error)

    anova = pd.DataFrame(
        [
            {
                "Effect": "Treatment",
                "SS": ss_treat,
                "DF1": df_treat,
                "DF2": df_subj_treat,
                "F": f_treat,
                "p": p_treat,
                "Partial_Eta_Squared": eta_treat,
                "Correction": "None",
            },
            {
                "Effect": "Time",
                "SS": ss_time,
                "DF1": df_time,
                "DF2": df_error,
                "F": f_time,
                "p": p_time,
                "Partial_Eta_Squared": eta_time,
                "Correction": "None",
            },
            {
                "Effect": "Time x Treatment",
                "SS": ss_interaction,
                "DF1": df_interaction,
                "DF2": df_error,
                "F": f_interaction,
                "p": p_interaction,
                "Partial_Eta_Squared": eta_interaction,
                "Correction": "None",
            },
        ]
    )

    return anova, {
        "ss_treat": ss_treat,
        "ss_subj_treat": ss_subj_treat,
        "ss_time": ss_time,
        "ss_interaction": ss_interaction,
        "ss_error": ss_error,
        "df_treat": df_treat,
        "df_subj_treat": df_subj_treat,
        "df_time": df_time,
        "df_interaction": df_interaction,
        "df_error": df_error,
        "f_treat": f_treat,
        "f_time": f_time,
        "f_interaction": f_interaction,
        "p_treat": p_treat,
        "p_time": p_time,
        "p_interaction": p_interaction,
        "eta_treat": eta_treat,
        "eta_time": eta_time,
        "eta_interaction": eta_interaction,
        "grand_mean": grand_mean,
    }


def apply_sphericity_correction(anova: pd.DataFrame, epsilon: float, mauchly_p: float) -> pd.DataFrame:
    corrected = anova.copy()
    corrected[["DF1", "DF2"]] = corrected[["DF1", "DF2"]].astype(float)
    if mauchly_p < 0.05:
        for effect in ["Time", "Time x Treatment"]:
            idx = corrected.index[corrected["Effect"] == effect][0]
            corrected.loc[idx, "DF1"] = corrected.loc[idx, "DF1"] * epsilon
            corrected.loc[idx, "DF2"] = corrected.loc[idx, "DF2"] * epsilon
            corrected.loc[idx, "p"] = stats.f.sf(
                corrected.loc[idx, "F"], corrected.loc[idx, "DF1"], corrected.loc[idx, "DF2"]
            )
            corrected.loc[idx, "Correction"] = f"Greenhouse-Geisser (epsilon={epsilon:.4f})"
    return corrected


def residuals_for_diagnostics(long_df: pd.DataFrame) -> pd.DataFrame:
    cell_mean_lookup = cell_means(long_df)
    out = long_df.copy()
    out["Cell_Mean"] = out.apply(lambda row: cell_mean_lookup[(row[TREATMENT_COL], row["Time"])], axis=1)
    out["Residual"] = out["Memory_Score"] - out["Cell_Mean"]
    return out


def shapiro_by_cell(residual_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pooled = residual_df["Residual"].to_numpy(dtype=float)
    if len(pooled) >= 3:
        stat, p = stats.shapiro(pooled)
        rows.append({"Treatment": "All", "Time": "All", "W": stat, "p": p, "N": len(pooled)})
    for treatment in TREATMENT_ORDER:
        for time in TIME_ORDER:
            vals = residual_df.loc[
                (residual_df[TREATMENT_COL] == treatment) & (residual_df["Time"] == time), "Residual"
            ].to_numpy(dtype=float)
            if len(vals) >= 3:
                stat, p = stats.shapiro(vals)
            else:
                stat, p = np.nan, np.nan
            rows.append({"Treatment": treatment, "Time": time, "W": stat, "p": p, "N": len(vals)})
    return pd.DataFrame(rows)


def detect_outliers(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for treatment in TREATMENT_ORDER:
        for time in TIME_ORDER:
            subset = long_df[(long_df[TREATMENT_COL] == treatment) & (long_df["Time"] == time)].copy()
            values = subset["Memory_Score"].to_numpy(dtype=float)
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            extreme_lower = q1 - 3.0 * iqr
            extreme_upper = q3 + 3.0 * iqr
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            for _, row in subset.iterrows():
                score = float(row["Memory_Score"])
                z = (score - mean) / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
                is_outlier = score < lower or score > upper
                is_extreme = score < extreme_lower or score > extreme_upper
                rows.append(
                    {
                        SUBJECT_COL: row[SUBJECT_COL],
                        "Treatment": treatment,
                        "Time": time,
                        "Memory_Score": score,
                        "Z_Score": z,
                        "IQR_Lower": lower,
                        "IQR_Upper": upper,
                        "Is_Outlier": bool(is_outlier),
                        "Is_Extreme": bool(is_extreme),
                    }
                )
    return pd.DataFrame(rows)


def hedges_g_independent(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sda = np.var(a, ddof=1)
    sdb = np.var(b, ddof=1)
    pooled = math.sqrt(((na - 1) * sda + (nb - 1) * sdb) / (na + nb - 2))
    d = (np.mean(a) - np.mean(b)) / pooled
    correction = 1 - (3 / (4 * (na + nb) - 9))
    return float(d * correction)


def cohens_dz(diff: np.ndarray) -> float:
    sd = np.std(diff, ddof=1)
    if sd == 0:
        return np.nan
    return float(np.mean(diff) / sd)


def between_group_posthoc(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for time in TIME_ORDER:
        a = long_df[(long_df[TREATMENT_COL] == "Intervention") & (long_df["Time"] == time)][
            "Memory_Score"
        ].to_numpy(dtype=float)
        b = long_df[(long_df[TREATMENT_COL] == "Control") & (long_df["Time"] == time)][
            "Memory_Score"
        ].to_numpy(dtype=float)
        t_stat, p = stats.ttest_ind(a, b, equal_var=False)
        mean_diff = float(np.mean(a) - np.mean(b))
        se = float(math.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
        df_num = (np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)) ** 2
        df_den = ((np.var(a, ddof=1) / len(a)) ** 2) / (len(a) - 1) + ((np.var(b, ddof=1) / len(b)) ** 2) / (
            len(b) - 1
        )
        df = df_num / df_den
        crit = t_critical(0.05, df)
        ci_half = crit * se
        rows.append(
            {
                "Comparison": f"Intervention vs Control at {time}",
                "Family": "Between-group",
                "Time": time,
                "Group": "All",
                "Mean_Difference": mean_diff,
                "SE": se,
                "df": df,
                "t": t_stat,
                "p_raw": p,
                "CI_Lower": mean_diff - ci_half,
                "CI_Upper": mean_diff + ci_half,
                "Effect_Size": hedges_g_independent(a, b),
                "Effect_Size_Label": "Hedges g",
            }
        )
    out = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(out["p_raw"].to_numpy(dtype=float), method="holm")
    out["p_adj"] = p_adj
    out["Significant"] = reject
    return out


def within_group_posthoc(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [("Pre-test", "Post-test"), ("Pre-test", "Follow-up"), ("Post-test", "Follow-up")]
    wide_lookup = {}
    for treatment in TREATMENT_ORDER:
        wide_lookup[treatment] = (
            long_df[long_df[TREATMENT_COL] == treatment]
            .pivot(index=SUBJECT_COL, columns="Time", values="Memory_Score")
            .reindex(columns=TIME_ORDER)
        )
        for a, b in pairs:
            aa = wide_lookup[treatment][a].to_numpy(dtype=float)
            bb = wide_lookup[treatment][b].to_numpy(dtype=float)
            diff = aa - bb
            t_stat, p = stats.ttest_rel(aa, bb)
            mean_diff = float(np.mean(diff))
            se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
            df = len(diff) - 1
            crit = t_critical(0.05, df)
            ci_half = crit * se
            rows.append(
                {
                    "Comparison": f"{treatment}: {a} vs {b}",
                    "Family": treatment,
                    "Time": "Within-group",
                    "Group": treatment,
                    "Mean_Difference": mean_diff,
                    "SE": se,
                    "df": df,
                    "t": t_stat,
                    "p_raw": p,
                    "CI_Lower": mean_diff - ci_half,
                    "CI_Upper": mean_diff + ci_half,
                    "Effect_Size": cohens_dz(diff),
                    "Effect_Size_Label": "Cohen dz",
                }
            )

    out = pd.DataFrame(rows)
    adjusted_frames = []
    for treatment in TREATMENT_ORDER:
        mask = out["Family"] == treatment
        reject, p_adj, _, _ = multipletests(out.loc[mask, "p_raw"].to_numpy(dtype=float), method="holm")
        out.loc[mask, "p_adj"] = p_adj
        out.loc[mask, "Significant"] = reject
        adjusted_frames.append(out.loc[mask].copy())
    out = pd.concat(adjusted_frames, ignore_index=True)
    return out


def run_posthoc(long_df: pd.DataFrame) -> pd.DataFrame:
    between = between_group_posthoc(long_df)
    within = within_group_posthoc(long_df)
    posthoc = pd.concat([between, within], ignore_index=True)
    posthoc["Adjusted_P_Formatted"] = posthoc["p_adj"].map(format_p_plain)
    return posthoc


def make_main_plot(desc: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    palette = {"Intervention": "#1f77b4", "Control": "#d62728"}

    for treatment in TREATMENT_ORDER:
        subset = desc[desc["Treatment"] == treatment].set_index("Time").reindex(TIME_ORDER)
        x = np.arange(len(TIME_ORDER))
        means = subset["Mean"].to_numpy(dtype=float)
        ci_low = subset["CI_Lower"].to_numpy(dtype=float)
        ci_high = subset["CI_Upper"].to_numpy(dtype=float)
        ax.plot(
            x,
            means,
            marker="o",
            markersize=8,
            linewidth=2.8,
            color=palette[treatment],
            label=treatment,
        )
        ax.errorbar(
            x,
            means,
            yerr=[means - ci_low, ci_high - means],
            fmt="none",
            ecolor=palette[treatment],
            elinewidth=1.8,
            capsize=5,
            alpha=0.9,
        )

    ax.set_xticks(np.arange(len(TIME_ORDER)))
    ax.set_xticklabels(TIME_ORDER)
    ax.set_xlabel("Time")
    ax.set_ylabel("Mean Memory Score")
    ax.set_title("Memory Change Over Time by Treatment Group", pad=14, weight="bold")
    ax.legend(title="Treatment", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(MAIN_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_posthoc_plot(posthoc: pd.DataFrame, desc: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    palette = {"Intervention": "#1f77b4", "Control": "#d62728"}
    x_positions = np.array([0, 1], dtype=float)
    dodge = 0.14

    wanted = [
        ("Post-test", "Intervention vs Control at Post-test"),
        ("Follow-up", "Intervention vs Control at Follow-up"),
    ]

    rows = []
    for label, comp in wanted:
        match = posthoc.loc[posthoc["Comparison"] == comp]
        if match.empty:
            continue
        rows.append((label, match.iloc[0]))

    if not rows:
        ax.text(
            0.5,
            0.5,
            "No post-hoc results available to plot.",
            ha="center",
            va="center",
            fontsize=14,
            transform=ax.transAxes,
        )
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(POSTHOC_PLOT_PATH, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return

    for i, (time_label, posthoc_row) in enumerate(rows):
        time_desc = desc[desc["Time"] == time_label].copy()
        time_desc[TREATMENT_COL] = pd.Categorical(
            time_desc[TREATMENT_COL], categories=TREATMENT_ORDER, ordered=True
        )
        time_desc = time_desc.sort_values(TREATMENT_COL)

        xs = x_positions[i]
        for offset, treatment in zip([-dodge, dodge], TREATMENT_ORDER):
            cell = time_desc[time_desc[TREATMENT_COL] == treatment].iloc[0]
            lower = float(cell["Mean"] - cell["CI_Lower"])
            upper = float(cell["CI_Upper"] - cell["Mean"])
            ax.errorbar(
                xs + offset,
                float(cell["Mean"]),
                yerr=np.array([[lower], [upper]]),
                fmt="o",
                markersize=8.5,
                color=palette[treatment],
                ecolor=palette[treatment],
                elinewidth=1.8,
                capsize=5,
                capthick=1.5,
                zorder=3,
            )

        pair_df = time_desc.set_index(TREATMENT_COL).reindex(TREATMENT_ORDER)
        ci_top = float(pair_df["CI_Upper"].max())
        star = "***" if posthoc_row["p_adj"] < 0.001 else "**" if posthoc_row["p_adj"] < 0.01 else "*" if posthoc_row["p_adj"] < 0.05 else "ns"
        y_star = ci_top + 1.15
        bracket_y = ci_top + 0.42
        ax.plot(
            [xs - 0.14, xs - 0.14, xs + 0.14, xs + 0.14],
            [bracket_y, bracket_y + 0.18, bracket_y + 0.18, bracket_y],
            color="#333333",
            linewidth=1.1,
            zorder=2,
        )
        ax.text(
            xs,
            y_star,
            star,
            ha="center",
            va="bottom",
            fontsize=13,
            weight="bold",
            color="#111111",
        )

    min_y = float(desc.loc[desc["Time"].isin([label for label, _ in rows]), "CI_Lower"].min())
    max_y = float(desc.loc[desc["Time"].isin([label for label, _ in rows]), "CI_Upper"].max())
    y_pad = max(2.8, 0.11 * (max_y - min_y))
    ax.set_xticks(x_positions)
    ax.set_xticklabels(["Post-test", "Follow-up"])
    ax.set_xlabel("Time")
    ax.set_ylabel("Mean Memory Score")
    ax.set_title("Post-hoc Group Differences", pad=12, weight="bold")
    ax.set_ylim(min_y - 0.8, max_y + y_pad)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", alpha=0.2)
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=palette["Intervention"], markersize=8, label="Intervention"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=palette["Control"], markersize=8, label="Control"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="upper left", ncol=2, handletextpad=0.4, columnspacing=1.0)
    ax.text(
        0.99,
        0.98,
        "* p < .05   ** p < .01   *** p < .001",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        color="#555555",
    )
    fig.tight_layout()
    fig.savefig(POSTHOC_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_qq_plots(residual_df: pd.DataFrame) -> None:
    sns.set_theme(style="white", context="notebook")
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.4))
    axes = axes.flatten()
    index = 0
    for treatment in TREATMENT_ORDER:
        for time in TIME_ORDER:
            ax = axes[index]
            vals = residual_df.loc[
                (residual_df[TREATMENT_COL] == treatment) & (residual_df["Time"] == time), "Residual"
            ].to_numpy(dtype=float)
            stats.probplot(vals, dist="norm", plot=ax)
            ax.set_title(f"{treatment} - {time}", fontsize=11)
            ax.get_lines()[0].set_markerfacecolor("#1f77b4")
            ax.get_lines()[0].set_markersize(4)
            index += 1
    fig.suptitle("Q-Q Plots of Mixed ANOVA Residuals", y=0.995, fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(QQ_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)


def format_results_table(anova: pd.DataFrame) -> pd.DataFrame:
    table = anova.copy()
    table["SS"] = table["SS"].round(4)
    table["DF1"] = table["DF1"].round(4)
    table["DF2"] = table["DF2"].round(4)
    table["F"] = table["F"].round(4)
    table["p"] = table["p"].round(6)
    table["Partial_Eta_Squared"] = table["Partial_Eta_Squared"].round(4)
    return table


def format_descriptives_table(desc: pd.DataFrame) -> pd.DataFrame:
    out = desc.copy()
    for col in ["Mean", "SD", "SE", "CI_Lower", "CI_Upper"]:
        out[col] = out[col].round(3)
    return out


def format_posthoc_table(posthoc: pd.DataFrame) -> pd.DataFrame:
    out = posthoc.copy()
    for col in ["Mean_Difference", "SE", "CI_Lower", "CI_Upper", "Effect_Size", "t", "p_raw", "p_adj"]:
        out[col] = out[col].round(4)
    out["df"] = out["df"].round(2)
    return out


def main() -> None:
    raw = load_dataset()
    missing_table = report_missing_values(raw)
    clean = complete_cases(raw)
    clean[SUBJECT_COL] = clean[SUBJECT_COL].astype(str)
    clean[TREATMENT_COL] = clean[TREATMENT_COL].astype(str).str.strip()
    long_df = to_long(clean)
    long_df["Time"] = pd.Categorical(long_df["Time"], categories=TIME_ORDER, ordered=True)
    long_df[TREATMENT_COL] = pd.Categorical(long_df[TREATMENT_COL], categories=TREATMENT_ORDER, ordered=True)

    desc = descriptive_stats(long_df)
    residual_df = residuals_for_diagnostics(long_df)
    normality = shapiro_by_cell(residual_df)
    outliers = detect_outliers(long_df)
    wide = clean.loc[:, TIME_COLS].copy()
    wide.columns = TIME_ORDER
    sphericity = mauchly_test(wide)
    epsilon_gg = greenhouse_geisser_epsilon(wide)
    anova_raw, anova_meta = mixed_anova(long_df)
    anova = apply_sphericity_correction(anova_raw, epsilon_gg, sphericity["p"])
    posthoc = run_posthoc(long_df) if float(anova.loc[anova["Effect"] == "Time x Treatment", "p"].iloc[0]) < 0.05 else pd.DataFrame()

    long_df.to_csv(LONG_PATH, index=False)
    format_descriptives_table(desc).to_csv(DESCRIPTIVES_PATH, index=False)
    format_results_table(anova).to_csv(ANOVA_PATH, index=False)
    normality.to_csv(NORMALITY_PATH, index=False)
    outliers.to_csv(OUTLIERS_PATH, index=False)
    if not posthoc.empty:
        format_posthoc_table(posthoc).to_csv(POSTHOC_PATH, index=False)
    else:
        pd.DataFrame(columns=["Comparison"]).to_csv(POSTHOC_PATH, index=False)

    make_main_plot(desc)
    make_posthoc_plot(posthoc, desc)
    make_qq_plots(residual_df)

    n_by_group = clean.groupby(TREATMENT_COL)[SUBJECT_COL].nunique().reindex(TREATMENT_ORDER)
    sig_interaction = float(anova.loc[anova["Effect"] == "Time x Treatment", "p"].iloc[0]) < 0.05
    sig_time = float(anova.loc[anova["Effect"] == "Time", "p"].iloc[0]) < 0.05
    sig_treat = float(anova.loc[anova["Effect"] == "Treatment", "p"].iloc[0]) < 0.05

    report_lines = [
        "Mixed ANOVA on Memory Scores",
        "",
        "Data preparation",
        f"- Original sample size: {len(raw)}",
        f"- Complete cases retained for the mixed ANOVA: {len(clean)}",
        f"- Missing values by variable: {missing_table.to_string(index=False)}",
        f"- Intervention group N: {int(n_by_group['Intervention'])}",
        f"- Control group N: {int(n_by_group['Control'])}",
        "",
        "Descriptive statistics by Treatment x Time",
        format_descriptives_table(desc).to_string(index=False),
        "",
        "Assumption checks",
        f"- Mauchly's test: W = {sphericity['W']:.4f}, chi-square({int(sphericity['df'])}) = {sphericity['chi2']:.4f}, {format_p(sphericity['p'])}",
        f"- Greenhouse-Geisser epsilon = {epsilon_gg:.4f}",
        "Normality of residuals (Shapiro-Wilk)",
        normality.assign(W=normality["W"].round(4), p=normality["p"].round(4)).to_string(index=False),
        "",
        "Outliers",
        f"- Observations flagged as IQR outliers: {int(outliers['Is_Outlier'].sum())}",
        f"- Observations flagged as extreme outliers: {int(outliers['Is_Extreme'].sum())}",
        "",
        "Mixed ANOVA results",
        format_results_table(anova).to_string(index=False),
        "",
        "Post-hoc analysis",
        (
            format_posthoc_table(posthoc).to_string(index=False)
            if not posthoc.empty
            else "No post-hoc tests were run because the Time x Treatment interaction was not significant."
        ),
        "",
        "Interpretation",
        f"- Memory changed over time: {'Yes' if sig_time else 'No'}",
        f"- Groups differed overall: {'Yes' if sig_treat else 'No'}",
        f"- The intervention changed the pattern over time: {'Yes' if sig_interaction else 'No'}",
        (
            "- The significant interaction suggests the Intervention group improved faster than the Control group."
            if sig_interaction
            else "- No statistically reliable interaction was found, so post-hoc follow-up is not warranted."
        ),
        "",
        f"Files saved: {LONG_PATH.name}, {DESCRIPTIVES_PATH.name}, {ANOVA_PATH.name}, {NORMALITY_PATH.name}, {OUTLIERS_PATH.name}, {POSTHOC_PATH.name}",
        f"Figures saved: {MAIN_PLOT_PATH.name}, {POSTHOC_PLOT_PATH.name}, {QQ_PLOT_PATH.name}",
    ]
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
