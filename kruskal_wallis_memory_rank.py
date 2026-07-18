from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_DATASET = Path(__file__).with_name("Master_Statistics_Practice_Dataset_en.csv")
DEFAULT_PLOT = Path(__file__).with_name("kruskal_wallis_memory_rank.png")
DEFAULT_POSTHOC_PLOT = Path(__file__).with_name("dunn_posthoc_memory_rank.png")
GROUP_ORDER = ["Low", "Medium", "High"]
GROUP_COL = "Phone_Use_Group"
VALUE_COL = "Memory_Rank"


def _prepare_matplotlib_cache() -> None:
  cache_dir = Path(__file__).with_name(".matplotlib_cache")
  cache_dir.mkdir(parents=True, exist_ok=True)
  os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))


_prepare_matplotlib_cache()

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import scikit_posthocs as sp  # noqa: E402


def _format_p_value(p_value: float) -> str:
  if math.isnan(p_value):
    return "nan"
  if p_value < 0.001:
    return "p < .001"
  return f"p = {p_value:.3f}"


def _format_number(value: float, digits: int = 3) -> str:
  if math.isnan(value):
    return "nan"
  return f"{value:.{digits}f}"


def _safe_read_csv(data_path: Path) -> pd.DataFrame:
  if not data_path.exists():
    raise FileNotFoundError(f"Dataset not found: {data_path}")
  return pd.read_csv(data_path)


def _standardize_group_label(value: object) -> str | None:
  if pd.isna(value):
    return None
  text = str(value).strip()
  if not text:
    return None

  lookup = {
      "low": "Low",
      "medium": "Medium",
      "high": "High",
  }
  return lookup.get(text.casefold())


def load_and_clean_data(data_path: Path) -> tuple[pd.DataFrame, int]:
  df = _safe_read_csv(data_path)

  missing_columns = [col for col in (GROUP_COL, VALUE_COL) if col not in df.columns]
  if missing_columns:
    raise KeyError(f"Missing required column(s): {', '.join(missing_columns)}")

  cleaned = df[[GROUP_COL, VALUE_COL]].copy()
  original_count = len(cleaned)

  cleaned[GROUP_COL] = cleaned[GROUP_COL].map(_standardize_group_label)
  cleaned[VALUE_COL] = pd.to_numeric(cleaned[VALUE_COL], errors="coerce")
  cleaned = cleaned.dropna(subset=[GROUP_COL, VALUE_COL])
  cleaned[GROUP_COL] = pd.Categorical(cleaned[GROUP_COL], categories=GROUP_ORDER, ordered=True)
  cleaned = cleaned.dropna(subset=[GROUP_COL]).copy()
  cleaned[GROUP_COL] = cleaned[GROUP_COL].astype(str)

  removed_rows = original_count - len(cleaned)
  return cleaned, removed_rows


def _group_series(cleaned: pd.DataFrame) -> list[np.ndarray]:
  series_list: list[np.ndarray] = []
  for group_name in GROUP_ORDER:
    group_values = cleaned.loc[cleaned[GROUP_COL] == group_name, VALUE_COL].to_numpy()
    if len(group_values) == 0:
      raise ValueError(f"Group '{group_name}' has no valid observations after cleaning.")
    series_list.append(group_values)
  return series_list


def describe_groups(cleaned: pd.DataFrame) -> pd.DataFrame:
  rows = []
  for group_name in GROUP_ORDER:
    values = cleaned.loc[cleaned[GROUP_COL] == group_name, VALUE_COL].astype(float)
    rows.append(
        {
            "Group": group_name,
            "n": int(values.size),
            "Median": float(values.median()),
            "Q1": float(values.quantile(0.25)),
            "Q3": float(values.quantile(0.75)),
            "IQR": float(values.quantile(0.75) - values.quantile(0.25)),
            "Mean rank": float(values.mean()),
        }
    )
  return pd.DataFrame(rows)


def run_kruskal_wallis(cleaned: pd.DataFrame) -> dict[str, float]:
  group_values = _group_series(cleaned)
  h_stat, p_value = stats.kruskal(*group_values)
  k = len(group_values)
  n = int(sum(len(values) for values in group_values))
  df = k - 1
  epsilon_squared = (h_stat - k + 1) / (n - k) if n > k else float("nan")

  return {
      "H": float(h_stat),
      "p": float(p_value),
      "df": float(df),
      "k": float(k),
      "n": float(n),
      "epsilon_squared": float(epsilon_squared),
  }


def classify_epsilon_squared(value: float) -> str:
  if math.isnan(value):
    return "unavailable"
  if value < 0.06:
    return "small"
  if value < 0.14:
    return "moderate"
  return "large"


def effect_size_thresholds_text() -> str:
  return "Thresholds used: small < 0.06, moderate 0.06-0.14, large >= 0.14."


def run_dunn_posthoc(cleaned: pd.DataFrame) -> pd.DataFrame:
  matrix = sp.posthoc_dunn(
      cleaned,
      val_col=VALUE_COL,
      group_col=GROUP_COL,
      p_adjust="holm",
  )
  matrix = matrix.reindex(index=GROUP_ORDER, columns=GROUP_ORDER)

  comparisons = [
      ("Low vs Medium", ("Low", "Medium")),
      ("Low vs High", ("Low", "High")),
      ("Medium vs High", ("Medium", "High")),
  ]

  rows = []
  for label, (group_a, group_b) in comparisons:
    p_value = float(matrix.loc[group_a, group_b])
    rows.append(
        {
            "Comparison": label,
            "group_a": group_a,
            "group_b": group_b,
            "holm_p": p_value,
            "significant": "Yes" if p_value < 0.05 else "No",
        }
    )
  return pd.DataFrame(rows)


def build_posthoc_results(cleaned: pd.DataFrame, posthoc_df: pd.DataFrame) -> pd.DataFrame:
  medians = cleaned.groupby(GROUP_COL, observed=False)[VALUE_COL].median().reindex(GROUP_ORDER)

  rows = []
  for _, row in posthoc_df.iterrows():
    group_a = str(row["group_a"])
    group_b = str(row["group_b"])
    median_a = float(medians[group_a])
    median_b = float(medians[group_b])

    if median_a > median_b:
      direction = f"{group_a} > {group_b}"
    elif median_b > median_a:
      direction = f"{group_b} > {group_a}"
    else:
      direction = "Same median"

    rows.append(
        {
            "Comparison": row["Comparison"],
            "Holm-adjusted p-value": float(row["holm_p"]),
            "Significant at alpha = .05": row["significant"],
            "Median first group": f"{group_a}: {median_a:.3f}",
            "Median second group": f"{group_b}: {median_b:.3f}",
            "Direction from medians": direction,
        }
    )

  return pd.DataFrame(rows)


def _set_plot_style() -> None:
  plt.rcParams.update(
      {
          "figure.facecolor": "white",
          "axes.facecolor": "white",
          "axes.edgecolor": "#444444",
          "axes.labelcolor": "#222222",
          "xtick.color": "#222222",
          "ytick.color": "#222222",
          "font.size": 11,
          "axes.titlesize": 15,
          "axes.labelsize": 12,
          "legend.frameon": False,
      }
  )


def create_figure(cleaned: pd.DataFrame, kruskal_result: dict[str, float], output_path: Path) -> None:
  _set_plot_style()
  rng = np.random.default_rng(42)

  fig, ax = plt.subplots(figsize=(8.6, 6.4))
  positions = np.arange(1, len(GROUP_ORDER) + 1)
  data = [cleaned.loc[cleaned[GROUP_COL] == group, VALUE_COL].astype(float).to_numpy() for group in GROUP_ORDER]

  box = ax.boxplot(
      data,
      positions=positions,
      widths=0.5,
      patch_artist=True,
      showfliers=False,
      medianprops={"color": "#8b1e3f", "linewidth": 2.4},
      boxprops={"linewidth": 1.2, "edgecolor": "#3b3b3b"},
      whiskerprops={"linewidth": 1.2, "color": "#3b3b3b"},
      capprops={"linewidth": 1.2, "color": "#3b3b3b"},
  )

  colors = ["#cfe8f3", "#d9ead3", "#fce5cd"]
  for patch, color in zip(box["boxes"], colors):
    patch.set_facecolor(color)

  for x_pos, values in zip(positions, data):
    jitter = rng.normal(0, 0.06, size=len(values))
    ax.scatter(
        np.full(len(values), x_pos) + jitter,
        values,
        s=22,
        color="#666666",
        alpha=0.35,
        edgecolors="none",
        zorder=2,
    )

  ax.set_xticks(positions)
  ax.set_xticklabels(GROUP_ORDER)
  ax.set_xlabel("Phone use group")
  ax.set_ylabel("Memory rank")
  ax.set_title("Memory rank by phone use group", pad=18)
  fig.text(0.5, 0.925, "Kruskal-Wallis test", ha="center", va="center", fontsize=11, color="#555555")

  min_value = float(cleaned[VALUE_COL].min())
  max_value = float(cleaned[VALUE_COL].max())
  ax.set_ylim(min_value - 6, max_value + 12)
  ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
  ax.grid(axis="x", visible=False)
  ax.set_axisbelow(True)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

  annotation = (
      f"Kruskal-Wallis: H({int(kruskal_result['df'])}) = {_format_number(kruskal_result['H'])}, "
      f"{_format_p_value(kruskal_result['p'])}, "
      f"epsilon-squared = {_format_number(kruskal_result['epsilon_squared'])}"
  )
  ax.text(
      0.02,
      0.03,
      annotation,
      transform=ax.transAxes,
      ha="left",
      va="bottom",
      fontsize=10.5,
      bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#c9c9c9"},
  )

  fig.tight_layout(rect=(0, 0, 1, 0.92))
  fig.savefig(output_path, dpi=300, bbox_inches="tight")
  plt.close(fig)


def create_posthoc_figure(posthoc_results: pd.DataFrame, output_path: Path) -> None:
  _set_plot_style()

  fig, ax = plt.subplots(figsize=(8.8, 4.3))
  y_positions = np.arange(len(posthoc_results))
  p_values = posthoc_results["Holm-adjusted p-value"].to_numpy(dtype=float)
  significant_flags = posthoc_results["Significant at alpha = .05"].tolist()
  colors = ["#c44e52" if sig == "Yes" else "#8a8a8a" for sig in significant_flags]

  ax.barh(y_positions, p_values, color=colors, edgecolor="#4a4a4a", height=0.58, alpha=0.92)
  ax.axvline(0.05, color="#2f4f4f", linestyle="--", linewidth=1.4, label="alpha = .05")
  ax.set_yticks(y_positions)
  ax.set_yticklabels(posthoc_results["Comparison"])
  ax.invert_yaxis()
  ax.set_xlim(0, max(0.1, float(np.nanmax(p_values)) + 0.02))
  ax.set_xlabel("Holm-adjusted p-value")
  ax.set_title("Dunn post-hoc test", pad=14)
  ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
  ax.grid(axis="y", visible=False)
  ax.set_axisbelow(True)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)

  for y_pos, p_value, sig in zip(y_positions, p_values, significant_flags):
    label = "p < .001" if p_value < 0.001 else f"p = {p_value:.3f}"
    suffix = " *" if sig == "Yes" else ""
    ax.text(
        p_value + 0.003,
        y_pos,
        f"{label}{suffix}",
        va="center",
        ha="left",
        fontsize=10,
        color="#222222",
    )

  fig.tight_layout()
  fig.savefig(output_path, dpi=300, bbox_inches="tight")
  plt.close(fig)


def print_group_stats(summary: pd.DataFrame) -> None:
  print("\nDescriptive statistics by group")
  print(
      summary.to_string(
          index=False,
          formatters={
              "Median": lambda x: f"{x:.3f}",
              "Q1": lambda x: f"{x:.3f}",
              "Q3": lambda x: f"{x:.3f}",
              "IQR": lambda x: f"{x:.3f}",
              "Mean rank": lambda x: f"{x:.3f}",
          },
      )
  )


def print_kruskal_report(kruskal_result: dict[str, float], alpha: float) -> bool:
  h_stat = kruskal_result["H"]
  p_value = kruskal_result["p"]
  df = int(kruskal_result["df"])
  epsilon_squared = kruskal_result["epsilon_squared"]
  epsilon_label = classify_epsilon_squared(epsilon_squared)

  print("\nKruskal-Wallis test")
  print(f"H({df}) = {_format_number(h_stat)}")
  print(f"Degrees of freedom: {df}")
  print(f"{_format_p_value(p_value)}")
  print(f"alpha = {alpha:.2f}")
  print(f"epsilon-squared = {_format_number(epsilon_squared)} ({epsilon_label})")
  print(effect_size_thresholds_text())

  significant = p_value < alpha
  if significant:
    print("Conclusion: Reject the null hypothesis. At least one phone-use group differs in memory-rank distribution.")
  else:
    print("Conclusion: Fail to reject the null hypothesis. The test does not show a reliable difference among groups.")
  return significant


def print_posthoc_report(posthoc_results: pd.DataFrame) -> None:
  print("\nDunn post-hoc test with Holm correction")
  table = posthoc_results.copy()
  table["Holm-adjusted p-value"] = table["Holm-adjusted p-value"].map(
      lambda value: "p < .001" if value < 0.001 else f"p = {value:.3f}"
  )
  print(table.to_string(index=False))


def print_beginner_interpretation(
    cleaned: pd.DataFrame,
    significant: bool,
    posthoc_results: pd.DataFrame | None,
) -> None:
  medians = cleaned.groupby(GROUP_COL, observed=False)[VALUE_COL].median().reindex(GROUP_ORDER)

  print("\nBeginner-friendly interpretation")
  print(
      "Lower Memory_Rank values correspond to lower Memory_Score values in this dataset, "
      "so lower ranks indicate worse memory performance and higher ranks indicate better performance."
  )
  print(
      f"The group medians were Low = {medians['Low']:.3f}, Medium = {medians['Medium']:.3f}, "
      f"and High = {medians['High']:.3f}."
  )

  if significant and posthoc_results is not None:
    significant_rows = posthoc_results.loc[posthoc_results["Significant at alpha = .05"] == "Yes"]
    non_significant_rows = posthoc_results.loc[posthoc_results["Significant at alpha = .05"] == "No"]

    if significant_rows.empty:
      print(
          "The omnibus test was significant, but the Holm-adjusted Dunn comparisons did not show any pairwise differences at alpha = 0.05."
      )
      return

    print(
        "The overall Kruskal-Wallis test showed that at least one group differs, and Dunn's test shows where that difference occurs."
    )
    print("Significant pairwise differences:")
    for _, row in significant_rows.iterrows():
      left, right = row["Comparison"].split(" vs ")
      left_median = medians[left]
      right_median = medians[right]
      if left_median > right_median:
        higher = left
        lower = right
      elif right_median > left_median:
        higher = right
        lower = left
      else:
        higher = left
        lower = right
      print(
          f"- {row['Comparison']} ({_format_p_value(float(row['Holm-adjusted p-value']))}): "
          f"{higher} had the higher median rank than {lower}."
      )

    if not non_significant_rows.empty:
      print("Non-significant pairwise comparisons:")
      for _, row in non_significant_rows.iterrows():
        print(f"- {row['Comparison']} ({_format_p_value(float(row['Holm-adjusted p-value']))})")
  else:
    print(
        "Because the omnibus Kruskal-Wallis test was not significant, we do not have enough evidence to say that any phone-use group differs from another."
    )


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Run a Kruskal-Wallis analysis and Dunn post-hoc tests for phone-use groups and memory rank.")
  parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to the CSV dataset.")
  parser.add_argument("--output", type=Path, default=DEFAULT_PLOT, help="Path to save the Kruskal-Wallis box plot.")
  parser.add_argument("--posthoc-output", type=Path, default=DEFAULT_POSTHOC_PLOT, help="Path to save the Dunn post-hoc figure.")
  parser.add_argument("--alpha", type=float, default=0.05, help="Significance level.")
  return parser.parse_args()


def main() -> int:
  args = parse_args()

  try:
    cleaned, removed_rows = load_and_clean_data(args.data)
  except (FileNotFoundError, KeyError, ValueError, pd.errors.ParserError) as exc:
    print(f"Error: {exc}", file=sys.stderr)
    return 1

  print(f"Data file: {args.data}")
  print(f"Independent grouping variable: {GROUP_COL}")
  print(f"Dependent variable: {VALUE_COL}")
  print(f"Removed rows during cleaning: {removed_rows}")
  print(f"Rows used in analysis: {len(cleaned)}")

  summary = describe_groups(cleaned)
  print_group_stats(summary)

  kruskal_result = run_kruskal_wallis(cleaned)
  significant = print_kruskal_report(kruskal_result, args.alpha)

  posthoc_results = None
  if significant:
    posthoc_df = run_dunn_posthoc(cleaned)
    posthoc_results = build_posthoc_results(cleaned, posthoc_df)
    print_posthoc_report(posthoc_results)
    create_posthoc_figure(posthoc_results, args.posthoc_output)
    print(f"Saved post-hoc figure: {args.posthoc_output}")
  else:
    print("\nDunn post-hoc test with Holm correction")
    print("Skipped because the omnibus Kruskal-Wallis test was not significant.")

  create_figure(cleaned, kruskal_result, args.output)
  print(f"\nSaved figure: {args.output}")

  print_beginner_interpretation(cleaned, significant, posthoc_results)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
