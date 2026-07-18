from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy import stats


DEFAULT_DATASET = Path(__file__).with_name("Master_Statistics_Practice_Dataset_en.csv")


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


def _check_normality(df: pd.DataFrame, group_col: str, value_col: str, alpha: float) -> pd.DataFrame:
  rows = []
  for group_name, group_df in df.groupby(group_col, dropna=False):
    values = group_df[value_col].to_numpy()
    n = len(values)
    if n < 3:
      rows.append(
          {
              "group": group_name,
              "n": n,
              "test": "Shapiro-Wilk",
              "statistic": float("nan"),
              "p_value": float("nan"),
              "passed": False,
              "note": "Need at least 3 observations.",
          }
      )
      continue

    stat, p_value = stats.shapiro(values)
    rows.append(
        {
            "group": group_name,
            "n": n,
            "test": "Shapiro-Wilk",
            "statistic": stat,
            "p_value": p_value,
            "passed": p_value > alpha,
            "note": "Approx. normal" if p_value > alpha else "Evidence against normality",
        }
    )

  return pd.DataFrame(rows)


def _check_equal_variance(df: pd.DataFrame, group_col: str, value_col: str, alpha: float) -> dict[str, object]:
  grouped = [group[value_col].to_numpy()
             for _, group in df.groupby(group_col, dropna=False)]
  labels = list(df.groupby(group_col, dropna=False).groups.keys())

  if len(grouped) < 2:
    raise ValueError("Need at least two groups to test equal variances.")

  levene_stat, levene_p = stats.levene(*grouped, center="median")
  bartlett_stat, bartlett_p = stats.bartlett(*grouped)

  return {
      "labels": labels,
      "levene": {
          "test": "Levene (median center)",
          "statistic": levene_stat,
          "p_value": levene_p,
          "passed": levene_p > alpha,
      },
      "bartlett": {
          "test": "Bartlett",
          "statistic": bartlett_stat,
          "p_value": bartlett_p,
          "passed": bartlett_p > alpha,
      },
  }


def _print_report(normality_df: pd.DataFrame, variance_result: dict[str, object], alpha: float) -> None:
  print("\nNormality check by group")
  print(normality_df.to_string(index=False))

  levene = variance_result["levene"]
  bartlett = variance_result["bartlett"]

  print("\nEqual variance checks")
  print(
      f"{levene['test']}: statistic={levene['statistic']:.6f}, p-value={levene['p_value']:.6f}, "
      f"{'passed' if levene['passed'] else 'failed'} at alpha={alpha}"
  )
  print(
      f"{bartlett['test']}: statistic={bartlett['statistic']:.6f}, p-value={bartlett['p_value']:.6f}, "
      f"{'passed' if bartlett['passed'] else 'failed'} at alpha={alpha}"
  )

  normality_passed = bool(normality_df["passed"].fillna(False).all())
  print("\nQuick interpretation")
  print(
      f"- Normality: {'looks acceptable' if normality_passed else 'at least one group shows non-normality'}")
  print(
      f"- Equal variances: {'looks acceptable' if levene['passed'] else 'Levene suggests unequal variances'}")
  print("- For ANOVA, Levene's result is usually the main variance check; Bartlett is more sensitive to non-normality.")


def _auto_suggest_columns(df: pd.DataFrame) -> None:
  print("Available candidate grouping columns with 2+ distinct values:")
  for col in df.columns:
    if df[col].dtype == "object" or df[col].dtype.name == "category":
      distinct = df[col].dropna().astype(str).nunique()
      if distinct >= 2:
        print(f"  - {col}: {distinct} groups")

  print("\nAvailable numeric columns:")
  for col in df.columns:
    numeric = pd.to_numeric(df[col], errors="coerce")
    if numeric.notna().sum() >= 3:
      print(f"  - {col}")


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Check ANOVA assumptions: normality and equal variances."
  )
  parser.add_argument(
      "--data",
      type=Path,
      default=DEFAULT_DATASET,
      help="Path to the CSV file.",
  )
  parser.add_argument(
      "--group",
      default="Sleep_Group",
      help="Categorical grouping column to compare.",
  )
  parser.add_argument(
      "--value",
      default="Memory_Score",
      help="Numeric outcome column.",
  )
  parser.add_argument(
      "--alpha",
      type=float,
      default=0.05,
      help="Significance level for the hypothesis checks.",
  )
  parser.add_argument(
      "--list-columns",
      action="store_true",
      help="Print suggested columns and exit.",
  )
  return parser.parse_args()


def main() -> int:
  args = parse_args()

  if not args.data.exists():
    print(f"Dataset not found: {args.data}", file=sys.stderr)
    return 1

  df = pd.read_csv(args.data)

  if args.list_columns:
    _auto_suggest_columns(df)
    return 0

  cleaned = _clean_frame(df, args.group, args.value)

  group_sizes = cleaned.groupby(
      args.group).size().sort_values(ascending=False)
  print(f"Data file: {args.data}")
  print(f"Group column: {args.group}")
  print(f"Value column: {args.value}")
  print(f"Rows used: {len(cleaned)}")
  print("Group sizes:")
  for group_name, size in group_sizes.items():
    print(f"  - {group_name}: {size}")

  normality_df = _check_normality(
      cleaned, args.group, args.value, args.alpha)
  variance_result = _check_equal_variance(
      cleaned, args.group, args.value, args.alpha)
  _print_report(normality_df, variance_result, args.alpha)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
