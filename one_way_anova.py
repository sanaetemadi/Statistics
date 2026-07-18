from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".matplotlib_cache")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_DATASET = Path(__file__).with_name("Master_Statistics_Practice_Dataset_en.csv")
DEFAULT_MAIN_PLOT = Path(__file__).with_name("one_way_anova_main_plot.png")
DEFAULT_POSTHOC_PLOT = Path(__file__).with_name("tukey_posthoc_plot.png")
SLEEP_GROUP_ORDER = ("Low", "Medium", "High")
GROUP_COLORS = {
    "Low": "#0072B2",
    "Medium": "#E69F00",
    "High": "#009E73",
}


def _clean_frame(df: pd.DataFrame, group_col: str, value_col: str) -> pd.DataFrame:
  if group_col not in df.columns:
    raise KeyError(f"Group column '{group_col}' was not found.")
  if value_col not in df.columns:
    raise KeyError(f"Value column '{value_col}' was not found.")

  cleaned = df[[group_col, value_col]].copy()
  cleaned[value_col] = pd.to_numeric(cleaned[value_col], errors="coerce")
  cleaned = cleaned.dropna(subset=[group_col, value_col])
  cleaned[group_col] = cleaned[group_col].astype(str)
  return cleaned


def _run_anova(df: pd.DataFrame, group_col: str, value_col: str) -> dict[str, object]:
  grouped = [(name, group[value_col].to_numpy()) for name, group in df.groupby(group_col, dropna=False)]
  if len(grouped) < 2:
    raise ValueError("Need at least two groups for one-way ANOVA.")

  group_names = [name for name, _ in grouped]
  group_values = [values for _, values in grouped]
  f_stat, p_value = stats.f_oneway(*group_values)

  all_values = df[value_col].to_numpy()
  grand_mean = all_values.mean()

  ss_between = sum(len(values) * (values.mean() - grand_mean) ** 2 for values in group_values)
  ss_within = sum(((values - values.mean()) ** 2).sum() for values in group_values)
  ss_total = ((all_values - grand_mean) ** 2).sum()

  df_between = len(group_values) - 1
  df_within = len(all_values) - len(group_values)
  ms_between = ss_between / df_between
  ms_within = ss_within / df_within
  eta_squared = ss_between / ss_total if ss_total else float("nan")

  return {
      "group_names": group_names,
      "f_stat": f_stat,
      "p_value": p_value,
      "ss_between": ss_between,
      "ss_within": ss_within,
      "ss_total": ss_total,
      "df_between": df_between,
      "df_within": df_within,
      "ms_between": ms_between,
      "ms_within": ms_within,
      "eta_squared": eta_squared,
      "group_summary": df.groupby(group_col)[value_col].agg(["count", "mean", "std"]).reset_index(),
  }


def _run_tukey_posthoc(df: pd.DataFrame, group_col: str, value_col: str, alpha: float) -> dict[str, object]:
  grouped = df.groupby(group_col, dropna=False)
  group_stats = grouped[value_col].agg(["count", "mean", "std"]).reset_index()
  group_names = group_stats.iloc[:, 0].astype(str).tolist()
  group_lookup = {
      row.iloc[0]: {
          "count": int(row["count"]),
          "mean": float(row["mean"]),
      }
      for _, row in group_stats.iterrows()
  }

  all_values = df[value_col].to_numpy()
  grand_mean = all_values.mean()
  group_values = [group[value_col].to_numpy() for _, group in grouped]
  ss_within = sum(((values - values.mean()) ** 2).sum() for values in group_values)
  df_within = len(all_values) - len(group_values)
  mse = ss_within / df_within
  q_crit = stats.studentized_range.ppf(1 - alpha, len(group_names), df_within)

  comparisons = []
  for i, group_a in enumerate(group_names):
    for group_b in group_names[i + 1:]:
      mean_a = group_lookup[group_a]["mean"]
      mean_b = group_lookup[group_b]["mean"]
      n_a = group_lookup[group_a]["count"]
      n_b = group_lookup[group_b]["count"]
      diff = mean_a - mean_b

      if mse <= 0:
        se = 0.0
        q_stat = float("inf") if diff != 0 else 0.0
        p_value = 0.0 if diff != 0 else 1.0
        half_width = 0.0
      else:
        se = (mse / 2.0 * (1.0 / n_a + 1.0 / n_b)) ** 0.5
        q_stat = abs(diff) / se if se else float("inf")
        p_value = stats.studentized_range.sf(q_stat, len(group_names), df_within)
        half_width = q_crit * se

      lower = diff - half_width
      upper = diff + half_width
      comparisons.append(
          {
              "group_a": group_a,
              "group_b": group_b,
              "mean_diff": diff,
              "lower": lower,
              "upper": upper,
              "q_stat": q_stat,
              "p_value": p_value,
              "reject": p_value < alpha,
          }
      )

  comparisons.sort(key=lambda row: (not row["reject"], abs(row["mean_diff"])), reverse=False)

  return {
      "test": "Tukey-Kramer HSD",
      "alpha": alpha,
      "q_crit": q_crit,
      "mse": mse,
      "df_within": df_within,
      "comparisons": comparisons,
      "group_stats": group_stats,
      "grand_mean": grand_mean,
  }


def _print_report(result: dict[str, object], alpha: float) -> None:
  print("\nGroup summary")
  summary = result["group_summary"]
  print(summary.to_string(index=False))

  print("\nANOVA table")
  print(f"{'Source':<12}{'SS':>14}{'df':>8}{'MS':>14}{'F':>14}{'p-value':>14}")
  print(
      f"{'Between':<12}{result['ss_between']:>14.6f}{result['df_between']:>8}"
      f"{result['ms_between']:>14.6f}{result['f_stat']:>14.6f}{result['p_value']:>14.6f}"
  )
  print(
      f"{'Within':<12}{result['ss_within']:>14.6f}{result['df_within']:>8}"
      f"{result['ms_within']:>14.6f}{'':>14}{'':>14}"
  )
  print(
      f"{'Total':<12}{result['ss_total']:>14.6f}{(result['df_between'] + result['df_within']):>8}"
      f"{'':>14}{'':>14}{'':>14}"
  )

  print("\nInterpretation")
  if result["p_value"] < alpha:
    print(
        f"- Reject H0 at alpha = {alpha}. "
        "There is evidence that at least one group mean differs."
    )
  else:
    print(
        f"- Fail to reject H0 at alpha = {alpha}. "
        "There is not enough evidence that the group means differ."
    )
  print(f"- Effect size (eta squared): {result['eta_squared']:.6f}")


def _print_posthoc_report(posthoc_result: dict[str, object]) -> None:
  print(f"\nPost-hoc test: {posthoc_result['test']}")
  print(f"Familywise alpha: {posthoc_result['alpha']}")
  print(f"q critical: {posthoc_result['q_crit']:.6f}")
  print(f"Mean square within: {posthoc_result['mse']:.6f}")
  print(f"Within-group df: {posthoc_result['df_within']}")

  rows = []
  for comp in posthoc_result["comparisons"]:
    rows.append(
        {
            "group_a": comp["group_a"],
            "group_b": comp["group_b"],
            "mean_diff": comp["mean_diff"],
            "ci_lower": comp["lower"],
            "ci_upper": comp["upper"],
            "q_stat": comp["q_stat"],
            "p_value": comp["p_value"],
            "reject": comp["reject"],
        }
    )

  posthoc_df = pd.DataFrame(rows)
  print(posthoc_df.to_string(index=False))

  significant = posthoc_df[posthoc_df["reject"]]
  if significant.empty:
    print("- No pairwise differences were significant after Tukey adjustment.")
  else:
    print("- Significant pairwise differences after Tukey adjustment:")
    for _, row in significant.iterrows():
      print(
          f"  - {row['group_a']} vs {row['group_b']}: "
          f"mean diff={row['mean_diff']:.6f}, p={row['p_value']:.6f}"
        )


def _mean_ci(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
  mean = float(np.mean(values))
  if len(values) < 2:
    return mean, mean, mean

  sem = float(stats.sem(values))
  t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, len(values) - 1))
  margin = t_crit * sem
  return mean, mean - margin, mean + margin


def _render_main_anova_plot(cleaned: pd.DataFrame, result: dict[str, object]) -> plt.Figure:
  plt.style.use("seaborn-v0_8-whitegrid")
  fig, ax = plt.subplots(figsize=(10.5, 7.2), facecolor="white")
  ax.set_facecolor("white")

  grouped_values = []
  group_labels = []
  for label in SLEEP_GROUP_ORDER:
    values = cleaned.loc[cleaned["Sleep_Group"] == label, "Memory_Score"].to_numpy(dtype=float)
    if values.size == 0:
      raise ValueError(f"Missing data for group '{label}'.")
    grouped_values.append(values)
    group_labels.append(label)

  positions = np.arange(1, len(group_labels) + 1)
  rng = np.random.default_rng(7)
  box = ax.boxplot(
      grouped_values,
      positions=positions,
      widths=0.52,
      patch_artist=True,
      showfliers=False,
      medianprops=dict(color="#1f1f1f", linewidth=1.8),
      whiskerprops=dict(color="#6b6b6b", linewidth=1.2),
      capprops=dict(color="#6b6b6b", linewidth=1.2),
  )

  for patch, label in zip(box["boxes"], group_labels):
    color = GROUP_COLORS[label]
    patch.set_facecolor(color)
    patch.set_alpha(0.16)
    patch.set_edgecolor(color)
    patch.set_linewidth(1.8)

  means = []
  ci_lowers = []
  ci_uppers = []
  for pos, values, label in zip(positions, grouped_values, group_labels):
    mean, lower, upper = _mean_ci(values)
    means.append(mean)
    ci_lowers.append(lower)
    ci_uppers.append(upper)
    jitter = rng.normal(pos, 0.05, size=len(values))
    ax.scatter(
        jitter,
        values,
        s=28,
        color=GROUP_COLORS[label],
        alpha=0.72,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )

  yerr = np.vstack([np.array(means) - np.array(ci_lowers), np.array(ci_uppers) - np.array(means)])
  ax.errorbar(
      positions,
      means,
      yerr=yerr,
      fmt="none",
      ecolor="#1f1f1f",
      elinewidth=1.6,
      capsize=6,
      zorder=4,
  )
  ax.scatter(
      positions,
      means,
      marker="D",
      s=92,
      color="white",
      edgecolor="#1f1f1f",
      linewidth=1.4,
      zorder=5,
  )

  ax.set_xticks(positions)
  ax.set_xticklabels(group_labels)
  ax.set_xlabel("Sleep Group")
  ax.set_ylabel("Memory Score")
  ax.set_title("Memory Scores Across Sleep Groups", pad=22, fontsize=17, fontweight="bold")
  ax.text(
      0.5,
      1.01,
      f"F({result['df_between']}, {result['df_within']}) = {result['f_stat']:.2f}, "
      f"p = {result['p_value']:.3g}, \u03b7\u00b2 = {result['eta_squared']:.3f}",
      transform=ax.transAxes,
      ha="center",
      va="bottom",
      fontsize=10.5,
      color="#4d4d4d",
  )

  ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
  ax.grid(axis="x", visible=False)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_color("#bdbdbd")
  ax.spines["bottom"].set_color("#bdbdbd")

  all_values = np.concatenate(grouped_values)
  spread = float(np.max(all_values) - np.min(all_values)) if all_values.size else 1.0
  pad = max(spread * 0.12, 1.0)
  ax.set_ylim(float(np.min(all_values) - pad), float(np.max(all_values) + pad))

  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch

  legend_handles = [
      Patch(facecolor="#d9d9d9", edgecolor="#6b6b6b", label="Box = score spread"),
      Line2D([0], [0], marker="o", color="none", markerfacecolor="#6b6b6b", markeredgecolor="white", markersize=6, label="Dots = individual scores"),
      Line2D([0], [0], marker="D", color="#1f1f1f", markerfacecolor="white", markersize=7, label="Diamond = mean"),
      Line2D([0], [0], color="#1f1f1f", linewidth=1.6, label="Bars = 95% CI"),
  ]
  ax.legend(handles=legend_handles, loc="upper left", frameon=False, fontsize=9)

  fig.tight_layout()
  return fig


def _find_directed_comparison(
    comparisons: list[dict[str, object]],
    first: str,
    second: str,
) -> dict[str, object]:
  for comp in comparisons:
    if comp["group_a"] == first and comp["group_b"] == second:
      return {
          "label": f"{first} vs {second}",
          "mean_diff": float(comp["mean_diff"]),
          "lower": float(comp["lower"]),
          "upper": float(comp["upper"]),
          "p_value": float(comp["p_value"]),
          "reject": bool(comp["reject"]),
      }
    if comp["group_a"] == second and comp["group_b"] == first:
      return {
          "label": f"{first} vs {second}",
          "mean_diff": float(-comp["mean_diff"]),
          "lower": float(-comp["upper"]),
          "upper": float(-comp["lower"]),
          "p_value": float(comp["p_value"]),
          "reject": bool(comp["reject"]),
      }
  raise KeyError(f"Comparison not found for {first} and {second}.")


def _render_tukey_posthoc_plot(posthoc_result: dict[str, object]) -> plt.Figure:
  plt.style.use("seaborn-v0_8-whitegrid")
  fig, ax = plt.subplots(figsize=(10.6, 5.9), facecolor="white")
  ax.set_facecolor("white")

  desired_pairs = [
      ("Medium", "Low"),
      ("High", "Medium"),
      ("High", "Low"),
  ]
  rows = [_find_directed_comparison(posthoc_result["comparisons"], first, second) for first, second in desired_pairs]

  y_positions = np.arange(len(rows))[::-1]
  ax.axvline(0, color="#666666", linestyle="--", linewidth=1.2, zorder=1)
  ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
  ax.grid(axis="y", visible=False)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_color("#bdbdbd")
  ax.spines["bottom"].set_color("#bdbdbd")

  x_values = []
  for row, y in zip(rows, y_positions):
    mean_diff = row["mean_diff"]
    lower = row["lower"]
    upper = row["upper"]
    p_value = row["p_value"]
    significant = row["reject"]
    color = "#D55E00" if significant else "#0072B2"
    x_values.extend([lower, upper, mean_diff])

    ax.errorbar(
        mean_diff,
        y,
        xerr=np.array([[mean_diff - lower], [upper - mean_diff]]),
        fmt="o",
        color=color,
        ecolor=color,
        elinewidth=2.2,
        capsize=7,
        markersize=7.5,
        markerfacecolor="white",
        markeredgewidth=2.0,
        zorder=3,
    )

    status = "Significant" if significant else "Not significant"
    ax.text(
        upper + max(0.12, (abs(upper - lower) * 0.12)),
        y,
        f"MD = {mean_diff:.2f}   p_adj = {p_value:.3g}   {status}",
        ha="left",
        va="center",
        fontsize=10,
        color="#333333",
    )

  ax.set_yticks(y_positions)
  ax.set_yticklabels([row["label"] for row in rows])
  ax.set_xlabel("Mean difference")
  ax.set_title("Tukey Post-hoc Pairwise Comparisons", pad=20, fontsize=17, fontweight="bold")
  ax.text(
      0.0,
      0.955,
      "Positive values mean the first group scored higher than the second group.",
      transform=ax.transAxes,
      ha="left",
      va="bottom",
      fontsize=9.5,
      color="#4d4d4d",
  )

  all_min = min(x_values) if x_values else -1.0
  all_max = max(x_values) if x_values else 1.0
  span = max(all_max - all_min, 1.0)
  ax.set_xlim(all_min - span * 0.12, all_max + span * 0.35)
  ax.set_ylim(-0.6, len(rows) - 0.4)

  fig.tight_layout()
  fig.text(
      0.01,
      0.01,
      "CI bars that do not cross 0 are statistically significant after Tukey adjustment.",
      ha="left",
      va="bottom",
      fontsize=9,
      color="#666666",
  )
  return fig


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Run a one-way ANOVA.")
  parser.add_argument(
      "--data",
      type=Path,
      default=DEFAULT_DATASET,
      help="Path to the CSV file.",
  )
  parser.add_argument(
      "--group",
      default="Sleep_Group",
      help="Categorical independent variable.",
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
      help="Optional path to save a legacy combined plot image.",
  )
  parser.add_argument(
      "--main-plot",
      type=Path,
      default=DEFAULT_MAIN_PLOT,
      help="Path to save the redesigned main ANOVA figure.",
  )
  parser.add_argument(
      "--posthoc-plot",
      type=Path,
      default=DEFAULT_POSTHOC_PLOT,
      help="Path to save the redesigned Tukey post-hoc figure.",
  )
  return parser.parse_args()


def main() -> int:
  args = parse_args()

  if not args.data.exists():
    print(f"Dataset not found: {args.data}", file=sys.stderr)
    return 1

  df = pd.read_csv(args.data)
  cleaned = _clean_frame(df, args.group, args.value)

  print(f"Data file: {args.data}")
  print(f"Independent variable: {args.group}")
  print(f"Dependent variable: {args.value}")
  print(f"Rows used: {len(cleaned)}")

  result = _run_anova(cleaned, args.group, args.value)
  _print_report(result, args.alpha)

  posthoc_result = _run_tukey_posthoc(cleaned, args.group, args.value, args.alpha)
  _print_posthoc_report(posthoc_result)

  main_fig = _render_main_anova_plot(cleaned, result)
  posthoc_fig = _render_tukey_posthoc_plot(posthoc_result)

  if args.plot is not None:
    main_fig.savefig(args.plot, dpi=220, bbox_inches="tight")
    print(f"Saved plot: {args.plot}")

  main_fig.savefig(args.main_plot, dpi=220, bbox_inches="tight")
  posthoc_fig.savefig(args.posthoc_plot, dpi=220, bbox_inches="tight")
  print(f"Saved plot: {args.main_plot}")
  print(f"Saved plot: {args.posthoc_plot}")

  plt.close(main_fig)
  plt.close(posthoc_fig)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
