from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".matplotlib_cache")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import statsmodels.api as sm


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "Master_Statistics_Practice_Dataset_en.csv"
DEFAULT_PLOT_PATH = BASE_DIR / "path_analysis.png"

X_COL = "Sleep_Hours"
M_COL = "Stress_Score"
Y_COL = "Memory_Score"


@dataclass(frozen=True)
class PathResult:
    model_name: str
    formula: str
    coef: float
    p_value: float
    ci_low: float
    ci_high: float
    r_squared: float
    nobs: int


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = [X_COL, M_COL, Y_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    clean = df.loc[:, required].copy()
    for col in required:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.dropna(subset=required)
    if len(clean) < 5:
        raise ValueError("Need at least five valid rows to run mediation analysis.")
    return clean


def fit_ols(df: pd.DataFrame, y_col: str, x_cols: list[str]) -> sm.regression.linear_model.RegressionResultsWrapper:
    X = sm.add_constant(df[x_cols], has_constant="add")
    y = df[y_col]
    model = sm.OLS(y, X).fit()
    return model


def get_path_result(
    model_name: str,
    formula: str,
    model: sm.regression.linear_model.RegressionResultsWrapper,
    predictor: str,
) -> PathResult:
    ci = model.conf_int(alpha=0.05).loc[predictor]
    return PathResult(
        model_name=model_name,
        formula=formula,
        coef=float(model.params[predictor]),
        p_value=float(model.pvalues[predictor]),
        ci_low=float(ci[0]),
        ci_high=float(ci[1]),
        r_squared=float(model.rsquared),
        nobs=int(model.nobs),
    )


def bootstrap_effects(
    df: pd.DataFrame,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    boot_a: list[float] = []
    boot_b: list[float] = []
    boot_c_prime: list[float] = []
    boot_c: list[float] = []
    boot_indirect: list[float] = []

    n = len(df)
    for _ in range(n_boot):
        sample = df.iloc[rng.integers(0, n, size=n)].reset_index(drop=True)
        try:
            a_model = fit_ols(sample, M_COL, [X_COL])
            b_model = fit_ols(sample, Y_COL, [X_COL, M_COL])
            c_model = fit_ols(sample, Y_COL, [X_COL])

            a = float(a_model.params[X_COL])
            b = float(b_model.params[M_COL])
            c_prime = float(b_model.params[X_COL])
            c_total = float(c_model.params[X_COL])

            boot_a.append(a)
            boot_b.append(b)
            boot_c_prime.append(c_prime)
            boot_c.append(c_total)
            boot_indirect.append(a * b)
        except Exception:
            continue

    if not boot_indirect:
        raise RuntimeError("Bootstrap failed to generate valid resamples.")

    return {
        "a": np.asarray(boot_a, dtype=float),
        "b": np.asarray(boot_b, dtype=float),
        "c_prime": np.asarray(boot_c_prime, dtype=float),
        "c": np.asarray(boot_c, dtype=float),
        "indirect": np.asarray(boot_indirect, dtype=float),
    }


def percentile_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lower = float(np.percentile(values, 100 * (alpha / 2)))
    upper = float(np.percentile(values, 100 * (1 - alpha / 2)))
    return lower, upper


def p_stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def fmt_p(p_value: float) -> str:
    if p_value < 0.001:
        return "< .001"
    return f"= {p_value:.3f}"


def print_result(result: PathResult) -> None:
    print(f"{result.model_name}")
    print(f"  Formula: {result.formula}")
    print(f"  beta: {result.coef:.6f}")
    print(f"  p-value: {result.p_value:.6f}")
    print(f"  95% CI: [{result.ci_low:.6f}, {result.ci_high:.6f}]")
    print(f"  R^2: {result.r_squared:.6f}")
    print(f"  n: {result.nobs}")


def create_path_diagram(
    output_path: Path,
    a_result: PathResult,
    b_result: PathResult,
    c_result: PathResult,
    indirect_ci: tuple[float, float],
    indirect_effect: float,
    total_ci: tuple[float, float],
    direct_ci: tuple[float, float],
    bootstrap_n: int,
    n_obs: int,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.8), dpi=180)
    fig.patch.set_facecolor("#F6F1E8")
    ax.set_facecolor("#F6F1E8")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    nodes = {
        "X": {"xy": (0.12, 0.50), "label": "Sleep Hours", "face": "#143642"},
        "M": {"xy": (0.50, 0.50), "label": "Stress Score", "face": "#4D7C8A"},
        "Y": {"xy": (0.88, 0.50), "label": "Memory Score", "face": "#8F5B34"},
    }

    for node in nodes.values():
        x, y = node["xy"]
        box = FancyBboxPatch(
            (x - 0.085, y - 0.055),
            0.17,
            0.11,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            linewidth=1.4,
            edgecolor="#2B2B2B",
            facecolor=node["face"],
            alpha=0.96,
        )
        ax.add_patch(box)
        ax.text(
            x,
            y,
            node["label"],
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="white",
        )

    def draw_arrow(start: tuple[float, float], end: tuple[float, float], text: str, y_offset: float, color: str) -> None:
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=2.4,
            color=color,
            connectionstyle="arc3,rad=0.0",
        )
        ax.add_patch(arrow)
        x_mid = (start[0] + end[0]) / 2
        y_mid = (start[1] + end[1]) / 2 + y_offset
        ax.text(
            x_mid,
            y_mid,
            text,
            ha="center",
            va="center",
            fontsize=11,
            color="#1E1E1E",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=color, alpha=0.95),
        )

    draw_arrow(
        (0.205, 0.56),
        (0.415, 0.56),
        f"β = {a_result.coef:.3f}  {p_stars(a_result.p_value)}\np {fmt_p(a_result.p_value)}",
        0.09,
        "#1B9E77",
    )
    draw_arrow(
        (0.585, 0.44),
        (0.795, 0.44),
        f"β = {b_result.coef:.3f}  {p_stars(b_result.p_value)}\np {fmt_p(b_result.p_value)}",
        -0.10,
        "#D95F02",
    )
    draw_arrow(
        (0.205, 0.40),
        (0.795, 0.40),
        f"β = {c_result.coef:.3f}  {p_stars(c_result.p_value)}\np {fmt_p(c_result.p_value)}",
        -0.18,
        "#7570B3",
    )

    title = "Path Analysis: Sleep Hours, Stress Score, and Memory Score"
    subtitle = (
        f"n = {n_obs} | Bootstrap resamples = {bootstrap_n} | "
        f"Indirect effect = {indirect_effect:.3f} "
        f"[{indirect_ci[0]:.3f}, {indirect_ci[1]:.3f}]"
    )
    ax.text(0.5, 0.93, title, ha="center", va="center", fontsize=18, fontweight="bold", color="#222222")
    ax.text(0.5, 0.885, subtitle, ha="center", va="center", fontsize=10.5, color="#333333")

    stats_text = (
        f"R^2 (X→M) = {a_result.r_squared:.3f}\n"
        f"R^2 (X,M→Y) = {b_result.r_squared:.3f}\n"
        f"R^2 (X→Y) = {c_result.r_squared:.3f}\n"
        f"Total effect CI: [{total_ci[0]:.3f}, {total_ci[1]:.3f}]\n"
        f"Direct effect CI: [{direct_ci[0]:.3f}, {direct_ci[1]:.3f}]"
    )
    ax.text(
        0.02,
        0.05,
        stats_text,
        ha="left",
        va="bottom",
        fontsize=10,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#B8B0A8", alpha=0.96),
    )

    ax.text(
        0.5,
        0.02,
        "Stars: *** p < .001, ** p < .01, * p < .05, ns not significant",
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="#444444",
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a mediation/path analysis for Sleep_Hours, Stress_Score, and Memory_Score."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the CSV dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PLOT_PATH,
        help="Path for the output path diagram image.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=5000,
        help="Number of bootstrap resamples for indirect effect confidence intervals.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap resampling.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset(args.data)

    a_model = fit_ols(df, M_COL, [X_COL])
    b_model = fit_ols(df, Y_COL, [X_COL, M_COL])
    c_model = fit_ols(df, Y_COL, [X_COL])

    a_result = get_path_result("Path a", f"{M_COL} ~ {X_COL}", a_model, X_COL)
    b_result = get_path_result("Path b", f"{Y_COL} ~ {X_COL} + {M_COL}", b_model, M_COL)
    c_prime_result = get_path_result("Path c'", f"{Y_COL} ~ {X_COL} + {M_COL}", b_model, X_COL)
    total_result = get_path_result("Path c", f"{Y_COL} ~ {X_COL}", c_model, X_COL)

    bootstrap = bootstrap_effects(df, n_boot=args.bootstrap_samples, seed=args.seed)
    indirect = bootstrap["indirect"]
    total = bootstrap["c"]
    direct = bootstrap["c_prime"]

    indirect_effect = float(a_result.coef * b_result.coef)
    indirect_ci = percentile_ci(indirect)
    total_ci = percentile_ci(total)
    direct_ci = percentile_ci(direct)

    print(f"Sample size used: {len(df)}")
    print_result(a_result)
    print_result(b_result)
    print_result(c_prime_result)
    print_result(total_result)
    print("Indirect effect")
    print(f"  a * b: {indirect_effect:.6f}")
    print(f"  bootstrap 95% CI: [{indirect_ci[0]:.6f}, {indirect_ci[1]:.6f}]")
    print(f"  bootstrap resamples used: {len(indirect)}")

    create_path_diagram(
        output_path=args.output,
        a_result=a_result,
        b_result=b_result,
        c_result=c_prime_result,
        indirect_ci=indirect_ci,
        indirect_effect=indirect_effect,
        total_ci=total_ci,
        direct_ci=direct_ci,
        bootstrap_n=args.bootstrap_samples,
        n_obs=len(df),
    )
    print(f"Visualization saved to: {args.output}")


if __name__ == "__main__":
    main()
