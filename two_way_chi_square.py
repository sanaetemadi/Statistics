from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib_cache"))

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DATA_PATH = BASE_DIR / "Master_Statistics_Practice_Dataset_en.csv"
FIGURE_PATH = BASE_DIR / "two_way_chi_square_gender_memory_level.png"

GENDER_ORDER = ["Female", "Male"]
MEMORY_LEVEL_ORDER = ["Weak", "Medium", "Strong"]
LEVEL_COLORS = {
    "Weak": "#D55E00",
    "Medium": "#0072B2",
    "Strong": "#009E73",
}


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def _standardize_label(value: object) -> str:
    return str(value).strip().title()


def _ordered_from_code_column(
    df: pd.DataFrame,
    label_col: str,
    code_col: str | None,
    fallback_order: list[str],
) -> list[str]:
    if code_col and code_col in df.columns:
        lookup = df[[label_col, code_col]].dropna().copy()
        lookup[label_col] = (
            lookup[label_col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.title()
        )
        lookup[code_col] = pd.to_numeric(lookup[code_col], errors="coerce")
        lookup = lookup.dropna(subset=[code_col])
        if not lookup.empty:
            ordered = (
                lookup.groupby(label_col, sort=True)[code_col]
                .min()
                .sort_values()
                .index.astype(str)
                .tolist()
            )
            ordered = [item for item in ordered if item in lookup[label_col].unique()]
            if ordered:
                remaining = [item for item in fallback_order if item not in ordered]
                return ordered + remaining

    available = [item for item in fallback_order if item in df[label_col].dropna().astype(str).str.strip().str.title().unique()]
    if available:
        return available
    return fallback_order


def clean_frame(
    df: pd.DataFrame,
    gender_col: str = "Gender",
    memory_col: str = "Memory_Level",
    gender_code_col: str | None = "Gender_Code",
    memory_code_col: str | None = "Memory_Level_Code",
) -> tuple[pd.DataFrame, dict[str, object]]:
    missing = [col for col in (gender_col, memory_col) if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {', '.join(missing)}")

    selected_cols = [gender_col, memory_col]
    for code_col in (gender_code_col, memory_code_col):
        if code_col and code_col in df.columns:
            selected_cols.append(code_col)

    cleaned = df[selected_cols].copy()
    initial_rows = len(cleaned)

    cleaned[gender_col] = cleaned[gender_col].map(_standardize_label)
    cleaned[memory_col] = cleaned[memory_col].map(_standardize_label)
    cleaned = cleaned.dropna(subset=[gender_col, memory_col])
    cleaned = cleaned[
        (cleaned[gender_col] != "")
        & (cleaned[memory_col] != "")
        & (cleaned[gender_col] != "Nan")
        & (cleaned[memory_col] != "Nan")
    ]

    gender_order = _ordered_from_code_column(
        cleaned,
        gender_col,
        gender_code_col if gender_code_col in cleaned.columns else None,
        GENDER_ORDER,
    )
    memory_order = _ordered_from_code_column(
        cleaned,
        memory_col,
        memory_code_col if memory_code_col in cleaned.columns else None,
        MEMORY_LEVEL_ORDER,
    )

    cleaned[gender_col] = pd.Categorical(cleaned[gender_col], categories=gender_order, ordered=True)
    cleaned[memory_col] = pd.Categorical(cleaned[memory_col], categories=memory_order, ordered=True)
    cleaned = cleaned.dropna(subset=[gender_col, memory_col]).copy()

    report = {
        "initial_rows": initial_rows,
        "used_rows": len(cleaned),
        "removed_rows": initial_rows - len(cleaned),
        "gender_order": gender_order,
        "memory_order": memory_order,
    }
    return cleaned, report


def run_chi_square(
    df: pd.DataFrame,
    gender_col: str = "Gender",
    memory_col: str = "Memory_Level",
) -> dict[str, object]:
    contingency = pd.crosstab(df[gender_col], df[memory_col], dropna=False)
    contingency = contingency.reindex(index=GENDER_ORDER, columns=MEMORY_LEVEL_ORDER)
    contingency = contingency.fillna(0).astype(int)

    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        raise ValueError("Need at least two categories in each variable for a chi-square test of independence.")

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency.to_numpy(dtype=float), correction=False)
    expected_df = pd.DataFrame(expected, index=contingency.index, columns=contingency.columns)
    total_n = int(contingency.to_numpy().sum())
    min_dim = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / (total_n * min_dim))) if total_n > 0 and min_dim > 0 else float("nan")

    row_percent = contingency.div(contingency.sum(axis=1), axis=0) * 100.0
    col_percent = contingency.div(contingency.sum(axis=0), axis=1) * 100.0

    return {
        "contingency": contingency,
        "expected": expected_df,
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "total_n": total_n,
        "cramers_v": cramers_v,
        "row_percent": row_percent,
        "col_percent": col_percent,
        "assumption_met": bool((expected_df >= 5).all().all()),
    }


def format_p_value(p_value: float) -> str:
    if p_value < 0.001:
        return "p < .001"
    return f"p = {p_value:.3f}".replace("0.", ".")


def print_report(
    clean_report: dict[str, object],
    results: dict[str, object],
    data_path: Path,
    alpha: float,
) -> None:
    print(f"Data file: {data_path}")
    print(f"Rows available: {clean_report['initial_rows']}")
    print(f"Rows used: {clean_report['used_rows']}")
    print(f"Rows removed during cleaning: {clean_report['removed_rows']}")
    print(f"Gender order: {', '.join(clean_report['gender_order'])}")
    print(f"Memory level order: {', '.join(clean_report['memory_order'])}")

    print("\nContingency table (counts)")
    print(results["contingency"].to_string())

    print("\nExpected frequencies")
    print(results["expected"].round(3).to_string())

    print("\nRow percentages")
    row_percent = results["row_percent"].round(1).astype(str) + "%"
    print(row_percent.to_string())

    print("\nChi-square test of independence")
    print(
        f"chi-square({results['dof']}, N = {results['total_n']}) = {results['chi2']:.3f}, "
        f"{format_p_value(results['p_value'])}"
    )
    print(f"Cramer's V = {results['cramers_v']:.3f}")
    if results["assumption_met"]:
        print("Assumption check: all expected frequencies are at least 5.")
    else:
        print("Assumption check: at least one expected frequency is below 5.")

    interpretation = (
        "There is evidence of an association between Gender and Memory_Level."
        if results["p_value"] < alpha
        else "There is not enough evidence to conclude that Gender and Memory_Level are associated."
    )
    print(f"Interpretation: {interpretation}")


def _segment_label(pct: float) -> str:
    return f"{pct:.0f}%" if pct >= 8 else ""


def plot_distribution(results: dict[str, object], output_path: Path, alpha: float = 0.05) -> None:
    contingency = results["contingency"]
    row_percent = results["row_percent"]
    genders = contingency.index.astype(str).tolist()
    levels = contingency.columns.astype(str).tolist()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, 7.2), facecolor="white")
    ax.set_facecolor("white")

    x = np.arange(len(genders))
    width = 0.62
    bottoms = np.zeros(len(genders), dtype=float)

    for level in levels:
        values = row_percent[level].to_numpy(dtype=float)
        bars = ax.bar(
            x,
            values,
            width=width,
            bottom=bottoms,
            color=LEVEL_COLORS.get(level, "#999999"),
            edgecolor="white",
            linewidth=1.0,
            label=level,
        )
        for bar, value, bottom in zip(bars, values, bottoms):
            label = _segment_label(value)
            if label:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom + value / 2,
                    label,
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white",
                    fontweight="bold",
                )
        bottoms += values

    ax.set_xticks(x)
    ax.set_xticklabels(genders, fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Gender", fontsize=13)
    ax.set_ylabel("Memory_Level within gender (%)", fontsize=13)
    ax.set_title("Gender and Memory Level", fontsize=17, fontweight="bold", pad=14)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06))

    stat_line = (
        f"Chi-square({results['dof']}, N = {results['total_n']}) = {results['chi2']:.2f}, "
        f"{format_p_value(results['p_value'])}, Cramer's V = {results['cramers_v']:.3f}"
    )
    fig.text(0.5, 0.945, stat_line, ha="center", va="top", fontsize=11)
    if results["p_value"] < alpha:
        fig.text(
            0.5,
            0.915,
            "Association significant at alpha = 0.05",
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="#9A1F1F",
        )

    fig.subplots_adjust(top=0.80, bottom=0.12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a chi-square test of independence for Gender and Memory_Level."
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to the CSV dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=FIGURE_PATH,
        help="Path for the publication-style figure.",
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
        cleaned, clean_report = clean_frame(df)
        results = run_chi_square(cleaned)
        print_report(clean_report, results, args.data, args.alpha)
        plot_distribution(results, args.output, alpha=args.alpha)
        print(f"\nSaved figure: {args.output}")
        return 0
    except (FileNotFoundError, KeyError, ValueError, pd.errors.ParserError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
