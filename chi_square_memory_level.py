from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".matplotlib_cache")))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats


DEFAULT_DATASET = Path(__file__).with_name("Master_Statistics_Practice_Dataset_en.csv")
DEFAULT_MAIN_FIGURE = Path(__file__).with_name("memory_level_gof.png")
DEFAULT_RESIDUAL_FIGURE = Path(__file__).with_name("memory_level_residuals.png")


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def inspect_unique_values(df: pd.DataFrame, column: str) -> list[str]:
    if column not in df.columns:
        raise KeyError(f"Column '{column}' was not found in the dataset.")

    unique_values = df[column].dropna().astype(str).unique().tolist()
    print(f"Unique raw values in {column}: {unique_values}")
    return unique_values


def determine_category_order(
    cleaned_values: pd.Series,
    original_df: pd.DataFrame,
    column: str,
    code_column: str | None = "Memory_Level_Code",
) -> list[str]:
    unique_values = cleaned_values.dropna().astype(str).unique().tolist()
    unique_set = set(unique_values)

    if unique_set == {"Low", "Medium", "High"}:
        return ["Low", "Medium", "High"]

    if code_column and code_column in original_df.columns:
        code_frame = original_df[[code_column, column]].copy()
        code_frame = code_frame.dropna(subset=[code_column, column])
        code_frame[column] = (
            code_frame[column]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.title()
        )
        code_frame = code_frame[code_frame[column].str.lower() != "nan"]
        code_frame[code_column] = pd.to_numeric(code_frame[code_column], errors="coerce")
        code_frame = code_frame.dropna(subset=[code_column])

        ordered = (
            code_frame.groupby(column, sort=True)[code_column]
            .min()
            .sort_values()
            .index.astype(str)
            .tolist()
        )
        ordered = [value for value in ordered if value in unique_set]
        leftovers = [value for value in unique_values if value not in ordered]
        return ordered + leftovers

    return unique_values


def clean_memory_level(
    df: pd.DataFrame,
    column: str = "Memory_Level",
    code_column: str | None = "Memory_Level_Code",
) -> tuple[pd.Series, dict[str, object]]:
    if column not in df.columns:
        raise KeyError(f"Column '{column}' was not found in the dataset.")

    raw = df[column]
    missing_count = int(raw.isna().sum())

    cleaned = raw.dropna().astype(str).str.strip()
    blank_count = int(cleaned.eq("").sum())
    cleaned = cleaned[cleaned.ne("")]

    whitespace_trimmed = int((raw.dropna().astype(str) != raw.dropna().astype(str).str.strip()).sum())
    standardized = cleaned.str.replace(r"\s+", " ", regex=True).str.title()
    capitalization_changed = int((cleaned != standardized).sum())
    cleaned = standardized

    literal_nan_count = int(cleaned.str.lower().eq("nan").sum())
    cleaned = cleaned[cleaned.str.lower().ne("nan")]

    removed_total = missing_count + blank_count + literal_nan_count
    categories = determine_category_order(cleaned, df, column, code_column=code_column)
    cleaned = pd.Categorical(cleaned, categories=categories, ordered=True)
    cleaned_series = pd.Series(cleaned, name=column).dropna()

    report = {
        "missing_count": missing_count,
        "blank_count": blank_count,
        "literal_nan_count": literal_nan_count,
        "removed_total": removed_total,
        "whitespace_trimmed": whitespace_trimmed,
        "capitalization_changed": capitalization_changed,
        "categories": categories,
    }
    return cleaned_series, report


def compute_chi_square_gof(cleaned: pd.Series, alpha: float = 0.05) -> dict[str, object]:
    categories = cleaned.cat.categories.tolist() if hasattr(cleaned.dtype, "categories") else cleaned.unique().tolist()
    observed = cleaned.value_counts(sort=False).reindex(categories, fill_value=0).astype(int)
    observed = observed[observed > 0]
    categories = observed.index.astype(str).tolist()

    if len(categories) < 2:
        raise ValueError("Need at least two observed categories for a chi-square goodness-of-fit test.")

    total_n = int(observed.sum())
    k = len(observed)
    expected_count = total_n / k
    expected = pd.Series([expected_count] * k, index=observed.index, dtype=float)

    chi_square, p_value = stats.chisquare(f_obs=observed.to_numpy(), f_exp=expected.to_numpy())
    df = k - 1
    expected_percentage = 100.0 / k
    observed_percentage = observed / total_n * 100.0

    pearson_residual = (observed - expected) / expected.pow(0.5)
    standardized_residual = (observed - expected) / (expected * (1.0 - (1.0 / k))).pow(0.5)

    assumption_met = bool((expected >= 5).all())

    effect_size_w = math.sqrt(chi_square / total_n)
    if effect_size_w < 0.10:
        effect_label = "approximately small"
    elif effect_size_w < 0.30:
        effect_label = "approximately between small and medium"
    elif effect_size_w < 0.50:
        effect_label = "approximately medium"
    else:
        effect_label = "approximately large"

    results = pd.DataFrame(
        {
            "Memory level": observed.index.astype(str),
            "Observed count": observed.values,
            "Observed %": observed_percentage.values,
            "Expected count": expected.values,
            "Expected %": [expected_percentage] * k,
            "Pearson residual": pearson_residual.values,
            "Standardized residual": standardized_residual.values,
        }
    )

    compact = results[
        [
            "Memory level",
            "Observed count",
            "Expected count",
            "Observed %",
            "Expected %",
            "Standardized residual",
        ]
    ].copy()

    notable = results.loc[results["Standardized residual"].abs() >= 1.96, ["Memory level", "Standardized residual"]]
    notable = notable.sort_values("Standardized residual", key=lambda s: s.abs(), ascending=False)

    return {
        "results_table": results,
        "compact_table": compact,
        "notable_categories": notable,
        "observed": observed,
        "expected": expected,
        "chi_square": float(chi_square),
        "df": int(df),
        "p_value": float(p_value),
        "total_n": total_n,
        "alpha": alpha,
        "assumption_met": assumption_met,
        "effect_size_w": float(effect_size_w),
        "effect_label": effect_label,
    }


def format_p_value(p_value: float) -> str:
    if p_value < 0.001:
        return "p < .001"
    return f"p = {p_value:.3f}"


def format_statistical_result(chi_square: float, df: int, total_n: int, p_value: float) -> str:
    return f"χ²({df}, N = {total_n}) = {chi_square:.3f}, {format_p_value(p_value)}"


def print_tables(clean_report: dict[str, object], results: dict[str, object]) -> None:
    print("\nCleaning summary")
    print(f"Missing values removed: {clean_report['missing_count']}")
    print(f"Blank values removed after trimming: {clean_report['blank_count']}")
    print(f"Literal 'nan' strings removed: {clean_report['literal_nan_count']}")
    print(f"Total removed observations: {clean_report['removed_total']}")
    print(f"Whitespace-trimmed entries: {clean_report['whitespace_trimmed']}")
    print(f"Entries with capitalization standardized: {clean_report['capitalization_changed']}")
    print(
        "Category order used: "
        + ", ".join(clean_report["categories"])
        + " (no valid categories were merged or renamed)"
    )

    print("\nChi-square assumption check")
    if results["assumption_met"]:
        print("Satisfied: all expected frequencies are at least 5.")
    else:
        print(
            "Warning: at least one expected frequency is below 5. "
            "The asymptotic p-value should not be treated as fully reliable."
        )

    print("\nDetailed frequency and residual table")
    detail = results["results_table"].copy()
    detail["Observed %"] = detail["Observed %"].map(lambda x: f"{x:.1f}%")
    detail["Expected %"] = detail["Expected %"].map(lambda x: f"{x:.1f}%")
    detail["Observed count"] = detail["Observed count"].astype(int)
    detail["Expected count"] = detail["Expected count"].map(lambda x: f"{x:.1f}")
    detail["Pearson residual"] = detail["Pearson residual"].map(lambda x: f"{x:.3f}")
    detail["Standardized residual"] = detail["Standardized residual"].map(lambda x: f"{x:.3f}")
    print(detail.to_string(index=False))

    print("\nCompact results table")
    compact = results["compact_table"].copy()
    compact["Observed %"] = compact["Observed %"].map(lambda x: f"{x:.1f}%")
    compact["Expected %"] = compact["Expected %"].map(lambda x: f"{x:.1f}%")
    compact["Observed count"] = compact["Observed count"].astype(int)
    compact["Expected count"] = compact["Expected count"].map(lambda x: f"{x:.1f}")
    compact["Standardized residual"] = compact["Standardized residual"].map(lambda x: f"{x:.3f}")
    print(compact.to_string(index=False))

    print("\nTest result")
    print(
        format_statistical_result(
            results["chi_square"],
            results["df"],
            results["total_n"],
            results["p_value"],
        )
    )
    print(f"Alpha = {results['alpha']:.2f}")
    print(f"Cohen's w = {results['effect_size_w']:.3f} ({results['effect_label']})")

    if results["notable_categories"].empty:
        print("No category had |standardized residual| >= 1.96.")
    else:
        print("Categories with notable deviations (|standardized residual| >= 1.96):")
        for _, row in results["notable_categories"].iterrows():
            direction = "more" if row["Standardized residual"] > 0 else "fewer"
            print(
                f"  - {row['Memory level']}: {row['Standardized residual']:.3f} "
                f"({direction} observations than expected)"
            )


def _bar_labels(ax: plt.Axes, bars: list[plt.Axes], values: list[float]) -> None:
    for bar, value in zip(bars, values):
        label = f"{int(round(value))}" if abs(value - round(value)) < 1e-8 else f"{value:.1f}"
        ax.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )


def plot_observed_vs_expected(results: dict[str, object], output_path: Path) -> None:
    data = results["results_table"]
    categories = data["Memory level"].tolist()
    observed = data["Observed count"].astype(float).tolist()
    expected = data["Expected count"].astype(float).tolist()

    fig, ax = plt.subplots(figsize=(9.5, 6.0), facecolor="white")
    ax.set_facecolor("white")

    x = range(len(categories))
    width = 0.36
    observed_color = "#4C78A8"
    expected_color = "#F58518"

    observed_bars = ax.bar(
        [idx - width / 2 for idx in x],
        observed,
        width=width,
        label="Observed frequency",
        color=observed_color,
        edgecolor="white",
        linewidth=0.8,
    )
    expected_bars = ax.bar(
        [idx + width / 2 for idx in x],
        expected,
        width=width,
        label="Expected frequency",
        color=expected_color,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_xlabel("Memory level", fontsize=12)
    ax.set_ylabel("Number of participants", fontsize=12)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper right")

    max_height = max(max(observed), max(expected))
    ax.set_ylim(0, max_height * 1.22 if max_height > 0 else 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _bar_labels(ax, list(observed_bars), observed)
    _bar_labels(ax, list(expected_bars), expected)

    annotation = format_statistical_result(
        results["chi_square"],
        results["df"],
        results["total_n"],
        results["p_value"],
    )
    annotation = f"{annotation}, Cohen’s w = {results['effect_size_w']:.3f}"

    fig.suptitle(
        "One-way chi-square goodness-of-fit test for Memory Level",
        fontsize=16,
        fontweight="bold",
        y=0.975,
    )
    fig.text(0.5, 0.925, annotation, ha="center", va="top", fontsize=11)
    fig.subplots_adjust(top=0.82)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_standardized_residuals(results: dict[str, object], output_path: Path) -> None:
    data = results["results_table"]
    categories = data["Memory level"].tolist()
    residuals = data["Standardized residual"].astype(float).tolist()

    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor="white")
    ax.set_facecolor("white")

    colors = ["#4C78A8" if value >= 0 else "#F58518" for value in residuals]
    bars = ax.bar(categories, residuals, color=colors, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color="#4D4D4D", linewidth=1.0)
    ax.axhline(1.96, color="#7A7A7A", linestyle="--", linewidth=1.0)
    ax.axhline(-1.96, color="#7A7A7A", linestyle="--", linewidth=1.0)

    ax.set_xlabel("Memory level", fontsize=12)
    ax.set_ylabel("Standardized residual", fontsize=12)
    ax.set_title("Standardized residuals by memory level", fontsize=15, fontweight="bold")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    limit = max(2.5, max(abs(value) for value in residuals) * 1.2)
    ax.set_ylim(-limit, limit)

    for bar, value in zip(bars, residuals):
        ax.annotate(
            f"{value:.2f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4 if value >= 0 else -10),
            textcoords="offset points",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=10,
        )

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_beginner_interpretation(results: dict[str, object]) -> str:
    if results["p_value"] < 0.001:
        p_text = "p < .001"
    else:
        p_text = f"p = {results['p_value']:.3f}"

    if results["p_value"] < results["alpha"]:
        decision = "The memory-level frequencies differ from an equal distribution."
    else:
        decision = "The memory-level frequencies do not clearly differ from an equal distribution."

    notable = results["notable_categories"]
    if notable.empty:
        category_text = "No category showed a standardized residual large enough to stand out at about the .05 level."
    else:
        parts: list[str] = []
        for _, row in notable.iterrows():
            direction = "overrepresented" if row["Standardized residual"] > 0 else "underrepresented"
            parts.append(f"{row['Memory level']} ({direction})")
        category_text = "Notable categories: " + "; ".join(parts) + "."

    return (
        f"Beginner-friendly interpretation: {decision} "
        f"{category_text} Cohen's w was {results['effect_size_w']:.3f}, which is {results['effect_label']}. "
        f"The test result was {format_statistical_result(results['chi_square'], results['df'], results['total_n'], results['p_value'])}."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a one-way chi-square goodness-of-fit test for Memory_Level."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to the CSV file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MAIN_FIGURE,
        help="Path for the main observed-versus-expected figure.",
    )
    parser.add_argument(
        "--residual-output",
        type=Path,
        default=DEFAULT_RESIDUAL_FIGURE,
        help="Path for the standardized residual figure.",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level.")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = parse_args()

    try:
        df = load_dataset(args.data)
        print(f"Data file: {args.data}")
        inspect_unique_values(df, "Memory_Level")

        cleaned, clean_report = clean_memory_level(df, column="Memory_Level", code_column="Memory_Level_Code")
        results = compute_chi_square_gof(cleaned, alpha=args.alpha)

        print_tables(clean_report, results)
        plot_observed_vs_expected(results, args.output)
        print(f"\nSaved main figure: {args.output}")

        if results["notable_categories"].empty:
            print("Residual plot not created because no category exceeded the |1.96| threshold.")
        else:
            plot_standardized_residuals(results, args.residual_output)
            print(f"Saved residual figure: {args.residual_output}")

        print("\n" + build_beginner_interpretation(results))
        return 0
    except (FileNotFoundError, KeyError, ValueError, pd.errors.ParserError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
