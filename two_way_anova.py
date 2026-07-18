from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_DATASET = Path(__file__).with_name("Master_Statistics_Practice_Dataset_en.csv")


def _normalise_level(value: object) -> str:
    return str(value).strip().lower()


def _ordered_levels(series: pd.Series, factor_name: str | None = None) -> list[str]:
    levels = list(dict.fromkeys(series.astype(str).tolist()))
    if factor_name is None:
        return levels

    normalized = {_normalise_level(level): level for level in levels}
    factor_key = factor_name.strip().lower()
    preferred_orders: dict[str, list[str]] = {
        "sleep_group": ["low", "medium", "high"],
        "exercise": ["no", "yes"],
    }

    preferred = preferred_orders.get(factor_key)
    if preferred is None:
        return levels

    ordered = [normalized[key] for key in preferred if key in normalized]
    ordered.extend(level for level in levels if level not in ordered)
    return ordered


def _display_factor_name(name: str) -> str:
    mapping = {
        "sleep_group": "Sleep group",
        "exercise": "Exercise",
        "memory_score": "Memory score",
    }
    return mapping.get(name.strip().lower(), name.replace("_", " "))


def _display_level_label(factor_name: str, level: object) -> str:
    factor_key = factor_name.strip().lower()
    value_key = _normalise_level(level)
    if factor_key == "exercise":
        if value_key in {"no", "0", "false", "does not exercise", "non-exerciser", "non exerciser"}:
            return "Does not exercise"
        if value_key in {"yes", "1", "true", "exercises", "exercise"}:
            return "Exercises"
    if factor_key == "sleep_group":
        if value_key == "low":
            return "Low"
        if value_key == "medium":
            return "Medium"
        if value_key == "high":
            return "High"
    return str(level)


def _format_p_value(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "n/a"
    if p_value < 0.001:
        return "p < .001"
    return f"p = {p_value:.3f}".replace("0.", ".")


def _format_ci(lower: float, upper: float) -> str:
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return "n/a"
    return f"[{lower:.2f}, {upper:.2f}]"


def _mean_and_ci(series: pd.Series, alpha: float = 0.05) -> dict[str, float]:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "sem": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    sem = float(std / np.sqrt(n)) if n > 0 else float("nan")
    if n > 1 and np.isfinite(sem):
        critical = float(stats.t.ppf(1 - alpha / 2.0, n - 1))
        half_width = critical * sem
    else:
        half_width = 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
    }


def _clean_frame(df: pd.DataFrame, factor_a: str, factor_b: str, value_col: str) -> pd.DataFrame:
    missing = [col for col in (factor_a, factor_b, value_col) if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {', '.join(missing)}")

    cleaned = df[[factor_a, factor_b, value_col]].copy()
    cleaned[value_col] = pd.to_numeric(cleaned[value_col], errors="coerce")
    cleaned = cleaned.dropna(subset=[factor_a, factor_b, value_col])
    cleaned[factor_a] = cleaned[factor_a].astype(str).str.strip()
    cleaned[factor_b] = cleaned[factor_b].astype(str).str.strip()
    return cleaned


def _build_design_matrix(
    df: pd.DataFrame,
    factor_a: str,
    factor_b: str,
    include_a: bool = True,
    include_b: bool = True,
    include_interaction: bool = False,
) -> pd.DataFrame:
    parts = [pd.Series(1.0, index=df.index, name="Intercept")]

    a_dummies = pd.DataFrame(index=df.index)
    b_dummies = pd.DataFrame(index=df.index)

    if include_a:
        a_dummies = pd.get_dummies(df[factor_a], prefix=factor_a, drop_first=True, dtype=float)
        parts.append(a_dummies)

    if include_b:
        b_dummies = pd.get_dummies(df[factor_b], prefix=factor_b, drop_first=True, dtype=float)
        parts.append(b_dummies)

    if include_interaction:
        interaction_parts = {}
        if include_a and include_b and not a_dummies.empty and not b_dummies.empty:
            for a_col in a_dummies.columns:
                for b_col in b_dummies.columns:
                    interaction_parts[f"{a_col}:{b_col}"] = a_dummies[a_col] * b_dummies[b_col]
        if interaction_parts:
            parts.append(pd.DataFrame(interaction_parts, index=df.index))

    return pd.concat(parts, axis=1)


def _fit_ols(design: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    x = design.to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ beta
    residuals = y - fitted
    sse = float(np.sum(residuals**2))
    rank = int(np.linalg.matrix_rank(x))
    df_resid = len(y) - rank
    return {
        "sse": sse,
        "df_resid": df_resid,
        "rank": rank,
        "fitted": fitted,
        "residuals": residuals,
    }


def _run_two_way_anova(df: pd.DataFrame, factor_a: str, factor_b: str, value_col: str) -> dict[str, object]:
    if df.empty:
        raise ValueError("No usable rows remain after cleaning.")

    levels_a = _ordered_levels(df[factor_a], factor_a)
    levels_b = _ordered_levels(df[factor_b], factor_b)
    if len(levels_a) < 2:
        raise ValueError(f"Need at least two levels in {factor_a} for a two-way ANOVA.")
    if len(levels_b) < 2:
        raise ValueError(f"Need at least two levels in {factor_b} for a two-way ANOVA.")

    y = df[value_col].to_numpy(dtype=float)
    grand_mean = float(np.mean(y))
    ss_total = float(np.sum((y - grand_mean) ** 2))

    additive = _build_design_matrix(df, factor_a, factor_b, include_a=True, include_b=True, include_interaction=False)
    full = _build_design_matrix(df, factor_a, factor_b, include_a=True, include_b=True, include_interaction=True)
    model_a = _build_design_matrix(df, factor_a, factor_b, include_a=True, include_b=False, include_interaction=False)
    model_b = _build_design_matrix(df, factor_a, factor_b, include_a=False, include_b=True, include_interaction=False)

    fit_additive = _fit_ols(additive, y)
    fit_full = _fit_ols(full, y)
    fit_a = _fit_ols(model_a, y)
    fit_b = _fit_ols(model_b, y)

    ss_a = float(fit_b["sse"] - fit_additive["sse"])
    ss_b = float(fit_a["sse"] - fit_additive["sse"])
    ss_interaction = float(fit_additive["sse"] - fit_full["sse"])

    df_a = int(fit_additive["rank"] - fit_b["rank"])
    df_b = int(fit_additive["rank"] - fit_a["rank"])
    df_interaction = int(fit_full["rank"] - fit_additive["rank"])
    df_error = int(fit_full["df_resid"])
    ms_error = float(fit_full["sse"] / df_error) if df_error > 0 else float("nan")

    f_a = float((ss_a / df_a) / ms_error) if df_a > 0 and ms_error > 0 else float("nan")
    f_b = float((ss_b / df_b) / ms_error) if df_b > 0 and ms_error > 0 else float("nan")
    f_interaction = float((ss_interaction / df_interaction) / ms_error) if df_interaction > 0 and ms_error > 0 else float("nan")

    p_a = float(stats.f.sf(f_a, df_a, df_error)) if np.isfinite(f_a) else float("nan")
    p_b = float(stats.f.sf(f_b, df_b, df_error)) if np.isfinite(f_b) else float("nan")
    p_interaction = float(stats.f.sf(f_interaction, df_interaction, df_error)) if np.isfinite(f_interaction) else float("nan")

    eta_a = float(ss_a / (ss_a + fit_full["sse"])) if (ss_a + fit_full["sse"]) else float("nan")
    eta_b = float(ss_b / (ss_b + fit_full["sse"])) if (ss_b + fit_full["sse"]) else float("nan")
    eta_interaction = float(ss_interaction / (ss_interaction + fit_full["sse"])) if (ss_interaction + fit_full["sse"]) else float("nan")

    cell_summary = (
        df.groupby([factor_a, factor_b], sort=False)[value_col]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    marginal_a = df.groupby(factor_a, sort=False)[value_col].agg(["count", "mean", "std"]).reset_index()
    marginal_b = df.groupby(factor_b, sort=False)[value_col].agg(["count", "mean", "std"]).reset_index()

    return {
        "factor_a": factor_a,
        "factor_b": factor_b,
        "value_col": value_col,
        "levels_a": levels_a,
        "levels_b": levels_b,
        "grand_mean": grand_mean,
        "ss_total": ss_total,
        "anova": {
            "factor_a": {
                "label": factor_a,
                "ss": ss_a,
                "df": df_a,
                "ms": ss_a / df_a if df_a > 0 else float("nan"),
                "f": f_a,
                "p": p_a,
                "eta_sq_partial": eta_a,
            },
            "factor_b": {
                "label": factor_b,
                "ss": ss_b,
                "df": df_b,
                "ms": ss_b / df_b if df_b > 0 else float("nan"),
                "f": f_b,
                "p": p_b,
                "eta_sq_partial": eta_b,
            },
            "interaction": {
                "label": f"{factor_a} x {factor_b}",
                "ss": ss_interaction,
                "df": df_interaction,
                "ms": ss_interaction / df_interaction if df_interaction > 0 else float("nan"),
                "f": f_interaction,
                "p": p_interaction,
                "eta_sq_partial": eta_interaction,
            },
            "error": {
                "label": "Residual",
                "ss": float(fit_full["sse"]),
                "df": df_error,
                "ms": ms_error,
            },
            "total": {
                "label": "Total",
                "ss": ss_total,
                "df": len(y) - 1,
            },
        },
        "cell_summary": cell_summary,
        "marginal_a": marginal_a,
        "marginal_b": marginal_b,
    }


def _run_tukey_posthoc(df: pd.DataFrame, group_col: str, value_col: str, alpha: float) -> dict[str, object]:
    grouped = [(name, group[value_col].to_numpy(dtype=float)) for name, group in df.groupby(group_col, sort=False, dropna=False)]
    if len(grouped) < 2:
        raise ValueError("Need at least two groups for post-hoc comparisons.")

    group_stats = (
        df.groupby(group_col, sort=False, dropna=False)[value_col]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    ordered_groups = _ordered_levels(df[group_col], group_col)
    group_stats = group_stats.set_index(group_col).reindex(ordered_groups).reset_index()
    group_names = group_stats.iloc[:, 0].astype(str).tolist()
    group_lookup = {
        str(row.iloc[0]): {
            "count": int(row["count"]),
            "mean": float(row["mean"]),
        }
        for _, row in group_stats.iterrows()
    }

    all_values = df[value_col].to_numpy(dtype=float)
    group_values = [values for _, values in grouped]
    ss_within = float(sum(((values - values.mean()) ** 2).sum() for values in group_values))
    df_within = int(len(all_values) - len(group_values))
    mse = float(ss_within / df_within) if df_within > 0 else float("nan")
    q_crit = float(stats.studentized_range.ppf(1 - alpha, len(group_names), df_within)) if df_within > 0 else float("nan")

    comparisons = []
    for i, group_a in enumerate(group_names):
        for group_b in group_names[i + 1:]:
            mean_a = group_lookup[group_a]["mean"]
            mean_b = group_lookup[group_b]["mean"]
            n_a = group_lookup[group_a]["count"]
            n_b = group_lookup[group_b]["count"]
            diff = float(mean_a - mean_b)

            if not np.isfinite(mse) or mse <= 0:
                se = 0.0
                q_stat = float("inf") if diff != 0 else 0.0
                p_value = 0.0 if diff != 0 else 1.0
                half_width = 0.0
            else:
                se = float(np.sqrt(mse / 2.0 * (1.0 / n_a + 1.0 / n_b)))
                q_stat = float(abs(diff) / se) if se else float("inf")
                p_value = float(stats.studentized_range.sf(q_stat, len(group_names), df_within))
                half_width = float(q_crit * se)

            comparisons.append(
                {
                    "group_a": group_a,
                    "group_b": group_b,
                    "mean_diff": diff,
                    "lower": diff - half_width,
                    "upper": diff + half_width,
                    "q_stat": q_stat,
                    "p_value": p_value,
                    "reject": p_value < alpha,
                }
            )

    comparisons.sort(key=lambda row: (not row["reject"], abs(row["mean_diff"])))

    return {
        "test": "Tukey-Kramer HSD",
        "alpha": alpha,
        "q_crit": q_crit,
        "mse": mse,
        "df_within": df_within,
        "comparisons": comparisons,
        "group_stats": group_stats,
    }


def _simple_effect_posthoc(
    df: pd.DataFrame,
    factor_a: str,
    factor_b: str,
    value_col: str,
    alpha: float,
    interaction_p: float,
) -> list[dict[str, object]]:
    sections: list[dict[str, object]] = []
    if interaction_p < alpha:
        for level_b in _ordered_levels(df[factor_b]):
            subset = df[df[factor_b].astype(str) == level_b].copy()
            if subset[factor_a].nunique(dropna=True) < 2:
                continue
            result = _run_tukey_posthoc(subset, factor_a, value_col, alpha)
            sections.append(
                {
                    "title": f"{factor_a} within {factor_b} = {level_b}",
                    "group_col": factor_a,
                    "comparisons": result["comparisons"],
                    "test": result["test"],
                    "alpha": result["alpha"],
                    "q_crit": result["q_crit"],
                    "mse": result["mse"],
                    "df_within": result["df_within"],
                    "group_stats": result["group_stats"],
                }
            )
    else:
        if df[factor_a].nunique(dropna=True) >= 2:
            result = _run_tukey_posthoc(df, factor_a, value_col, alpha)
            sections.append(
                {
                    "title": f"{factor_a} marginal means",
                    "group_col": factor_a,
                    "comparisons": result["comparisons"],
                    "test": result["test"],
                    "alpha": result["alpha"],
                    "q_crit": result["q_crit"],
                    "mse": result["mse"],
                    "df_within": result["df_within"],
                    "group_stats": result["group_stats"],
                }
            )
    return sections


def _cell_summary_lookup(cell_summary: pd.DataFrame, factor_a: str, factor_b: str) -> dict[tuple[str, str], dict[str, float]]:
    lookup: dict[tuple[str, str], dict[str, float]] = {}
    for _, row in cell_summary.iterrows():
        lookup[(str(row[factor_a]), str(row[factor_b]))] = {
            "count": int(row["count"]),
            "mean": float(row["mean"]),
            "std": float(row["std"]) if pd.notna(row["std"]) else float("nan"),
        }
    return lookup


def _anova_rows(result: dict[str, object], alpha: float) -> list[dict[str, str]]:
    rows = []
    for key in ("factor_a", "factor_b", "interaction"):
        row = result["anova"][key]
        conclusion = "Significant" if row["p"] < alpha else "Not significant"
        rows.append(
            {
                "Effect": _display_factor_name(row["label"]),
                "F statistic": f"{row['f']:.2f}",
                "df": f"{row['df']}, {result['anova']['error']['df']}",
                "p-value": _format_p_value(row["p"]),
                "Conclusion": conclusion,
            }
        )
    return rows


def _interpretation_lines(result: dict[str, object], alpha: float) -> list[str]:
    a_row = result["anova"]["factor_a"]
    b_row = result["anova"]["factor_b"]
    i_row = result["anova"]["interaction"]

    lines = [
        f"Sleep group has a {'significant' if a_row['p'] < alpha else 'not significant'} main effect on memory score.",
        f"Exercise has a {'significant' if b_row['p'] < alpha else 'not significant'} main effect on memory score.",
        f"The Sleep group x Exercise interaction is {'not significant' if i_row['p'] >= alpha else 'significant'}.",
    ]
    if i_row["p"] >= alpha and a_row["p"] < alpha and b_row["p"] < alpha:
        lines.append("Therefore, exercise appears to improve memory similarly across the sleep groups.")
    return lines


def _print_report(result: dict[str, object], alpha: float) -> None:
    print("\nANOVA table")
    table = pd.DataFrame(_anova_rows(result, alpha))
    print(table.to_string(index=False))

    print("\nInterpretation")
    for line in _interpretation_lines(result, alpha):
        print(f"- {line}")


def _print_posthoc_report(posthoc_result: dict[str, object] | None) -> None:
    if posthoc_result is None:
        return

    print(f"\nTukey HSD post-hoc: {posthoc_result['test']}")
    print(f"Familywise alpha: {posthoc_result['alpha']}")
    rows = []
    for comp in posthoc_result["comparisons"]:
        rows.append(
            {
                "Comparison": f"{comp['group_a']} vs {comp['group_b']}",
                "Mean difference": f"{comp['mean_diff']:.2f}",
                "Adjusted p-value": _format_p_value(comp["p_value"]),
                "95% CI": _format_ci(comp["lower"], comp["upper"]),
                "Significant": "Yes" if comp["reject"] else "No",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


def _render_result_plot(result: dict[str, object], alpha: float) -> plt.Figure:
    factor_a = result["factor_a"]
    factor_b = result["factor_b"]
    levels_a = result["levels_a"]
    levels_b = result["levels_b"]

    cell_lookup = _cell_summary_lookup(result["cell_summary"].copy(), factor_a, factor_b)

    fig = plt.figure(figsize=(12.5, 10.2), facecolor="white")
    gs = fig.add_gridspec(3, 1, height_ratios=[2.8, 1.1, 0.95], hspace=0.42)

    ax_interaction = fig.add_subplot(gs[0, 0])
    ax_table = fig.add_subplot(gs[1, 0])
    ax_text = fig.add_subplot(gs[2, 0])

    for ax in (ax_interaction,):
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.grid(axis="x", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    title = "Two-way ANOVA: Memory score by sleep group and exercise"
    fig.suptitle(title, fontsize=20, fontweight="bold", y=0.985)

    # Interaction plot
    x = np.arange(len(levels_a))
    line_colors = ["#0072B2", "#D55E00"]
    markers = ["o", "s"]
    for idx, level_b in enumerate(levels_b):
        means = []
        ci_half_widths = []
        for level_a in levels_a:
            row = cell_lookup.get((str(level_a), str(level_b)))
            if row is None:
                means.append(np.nan)
                ci_half_widths.append(0.0)
                continue
            means.append(row["mean"])
            n = row["count"]
            std = row["std"]
            if n > 1 and np.isfinite(std):
                sem = std / np.sqrt(n)
                critical = float(stats.t.ppf(1 - alpha / 2.0, n - 1))
                ci_half_widths.append(float(critical * sem))
            else:
                ci_half_widths.append(0.0)

        label = _display_level_label(factor_b, level_b)
        ax_interaction.errorbar(
            x,
            means,
            yerr=ci_half_widths,
            color=line_colors[idx % len(line_colors)],
            marker=markers[idx % len(markers)],
            markersize=7,
            linewidth=2.2,
            capsize=4,
            label=label,
        )

    ax_interaction.set_xticks(x)
    ax_interaction.set_xticklabels([_display_level_label(factor_a, level) for level in levels_a], fontsize=11)
    ax_interaction.set_xlabel("Sleep group", fontsize=12)
    ax_interaction.set_ylabel("Mean memory score", fontsize=12)
    ax_interaction.set_title("Interaction plot", loc="left", fontsize=14, fontweight="bold")
    ax_interaction.legend(frameon=False, ncol=2, loc="upper left")
    ax_interaction.text(
        0.5,
        -0.22,
        "Error bars represent 95% confidence intervals.",
        transform=ax_interaction.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        style="italic",
        color="#444444",
    )

    # ANOVA results table
    ax_table.axis("off")
    anova_df = pd.DataFrame(_anova_rows(result, alpha))
    table = ax_table.table(
        cellText=anova_df.values.tolist(),
        colLabels=anova_df.columns.tolist(),
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    ax_table.set_title("ANOVA results", loc="left", fontsize=13, fontweight="bold", pad=10)

    # Interpretation block
    ax_text.axis("off")
    interpretation = "\n".join(f"- {line}" for line in _interpretation_lines(result, alpha))
    ax_text.text(
        0.01,
        0.95,
        interpretation,
        ha="left",
        va="top",
        fontsize=11.5,
        color="#222222",
        linespacing=1.5,
    )

    fig.tight_layout(rect=(0, 0.01, 1, 0.965))
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a two-way ANOVA.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the CSV file.",
    )
    parser.add_argument(
        "--factor-a",
        default="Sleep_Group",
        help="First categorical independent variable.",
    )
    parser.add_argument(
        "--factor-b",
        default="Exercise",
        help="Second categorical independent variable.",
    )
    parser.add_argument(
        "--value",
        default="Memory_Score",
        help="Numeric dependent variable.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level.",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Optional path to save the result plot image.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.data.exists():
        print(f"Dataset not found: {args.data}", file=sys.stderr)
        return 1

    df = pd.read_csv(args.data)
    cleaned = _clean_frame(df, args.factor_a, args.factor_b, args.value)

    print(f"Data file: {args.data}")
    print(f"Independent variable A: {args.factor_a}")
    print(f"Independent variable B: {args.factor_b}")
    print(f"Dependent variable: {args.value}")
    print(f"Rows used: {len(cleaned)}")

    result = _run_two_way_anova(cleaned, args.factor_a, args.factor_b, args.value)
    _print_report(result, args.alpha)

    posthoc_sections = _simple_effect_posthoc(
        cleaned,
        args.factor_a,
        args.factor_b,
        args.value,
        args.alpha,
        result["anova"]["interaction"]["p"],
    )
    _print_posthoc_report(posthoc_sections[0] if posthoc_sections else None)

    fig = _render_result_plot(result, args.alpha)
    if args.plot is not None:
        fig.savefig(args.plot, dpi=200, bbox_inches="tight")
        print(f"Saved plot: {args.plot}")

    plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
