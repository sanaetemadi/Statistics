from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".matplotlib_cache")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "Master_Statistics_Practice_Dataset_en.csv"
DEFAULT_PLOT_PATH = BASE_DIR / "regression_plot.png"

X_COL = "Stress_Score"
Y_COL = "Memory_Score"


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = [X_COL, Y_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    clean = df.loc[:, required].copy()
    clean[X_COL] = pd.to_numeric(clean[X_COL], errors="coerce")
    clean[Y_COL] = pd.to_numeric(clean[Y_COL], errors="coerce")
    clean = clean.dropna(subset=required)
    if len(clean) < 2:
        raise ValueError("Need at least two valid rows to fit a regression model.")
    return clean


def fit_linear_regression(df: pd.DataFrame) -> dict[str, float]:
    x = df[X_COL].to_numpy(dtype=float)
    y = df[Y_COL].to_numpy(dtype=float)
    result = stats.linregress(x, y)
    r_squared = float(result.rvalue**2)
    return {
        "intercept": float(result.intercept),
        "slope": float(result.slope),
        "r_value": float(result.rvalue),
        "r_squared": r_squared,
        "p_value": float(result.pvalue),
        "std_err": float(result.stderr),
    }


def format_equation(intercept: float, slope: float) -> str:
    sign = "+" if intercept >= 0 else "-"
    return f"Y = {slope:.3f}X {sign} {abs(intercept):.3f}"


def print_report(stats_result: dict[str, float]) -> None:
    equation = format_equation(stats_result["intercept"], stats_result["slope"])
    print("Simple Linear Regression")
    print(f"Dependent variable (Y): {Y_COL}")
    print(f"Independent variable (X): {X_COL}")
    print(f"Intercept: {stats_result['intercept']:.6f}")
    print(f"Slope (beta): {stats_result['slope']:.6f}")
    print(f"R^2: {stats_result['r_squared']:.6f}")
    print(f"p-value: {stats_result['p_value']:.6f}")
    print(f"Regression equation: {equation}")


def create_plot(df: pd.DataFrame, stats_result: dict[str, float], output_path: Path) -> None:
    x = df[X_COL].to_numpy(dtype=float)
    y = df[Y_COL].to_numpy(dtype=float)

    x_line = np.linspace(float(np.min(x)), float(np.max(x)), 200)
    y_line = stats_result["intercept"] + stats_result["slope"] * x_line

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
    ax.scatter(
        x,
        y,
        s=36,
        color="#2C7FB8",
        alpha=0.8,
        edgecolor="white",
        linewidth=0.7,
        label="Observed data",
    )
    ax.plot(x_line, y_line, color="#D95F0E", linewidth=2.2, label="Regression line")

    ax.set_xlabel("Stress Score", fontsize=11)
    ax.set_ylabel("Memory Score", fontsize=11)
    ax.set_title("Simple Linear Regression: Stress Score and Memory Score", fontsize=13, pad=12)

    equation = format_equation(stats_result["intercept"], stats_result["slope"])
    annotation = f"{equation}\nR^2 = {stats_result['r_squared']:.3f}\np = {stats_result['p_value']:.3f}"
    ax.text(
        0.03,
        0.97,
        annotation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#B0B0B0", alpha=0.95),
    )

    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.3)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a simple linear regression with Stress_Score predicting Memory_Score."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PLOT_PATH,
        help="Path for the output plot image.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset(args.data)
    stats_result = fit_linear_regression(df)
    print_report(stats_result)
    create_plot(df, stats_result, args.output)
    print(f"Plot saved to: {args.output}")


if __name__ == "__main__":
    main()
