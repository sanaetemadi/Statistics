from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).with_name(".matplotlib_cache")))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_DATASET = Path(__file__).with_name("Master_Statistics_Practice_Dataset_en.csv")
DEFAULT_OUTPUT = Path(__file__).with_name("anova_assumption_checks_corrected.png")
SLEEP_GROUP_ORDER = ("Low", "Medium", "High")
COLORS = {
    "bg": "#f6f1e8",
    "panel": "#fbf8f2",
    "border": "#d9cab8",
    "title": "#173f3d",
    "text": "#35524f",
    "muted": "#5d6763",
    "accent": "#dceee8",
    "accent_2": "#e6f2ee",
    "pass": "#2f7f67",
    "fail": "#b24b4b",
    "shadow": "#e6dfd5",
    "low": "#0072B2",
    "medium": "#E69F00",
    "high": "#009E73",
}


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
  cleaned = df[["Sleep_Group", "Memory_Score"]].copy()
  cleaned["Memory_Score"] = pd.to_numeric(cleaned["Memory_Score"], errors="coerce")
  cleaned = cleaned.dropna(subset=["Sleep_Group", "Memory_Score"])
  cleaned["Sleep_Group"] = cleaned["Sleep_Group"].astype(str)
  return cleaned


def _compute_tests(cleaned: pd.DataFrame) -> dict[str, object]:
  shapiro_rows = []
  grouped_values = []
  for group in SLEEP_GROUP_ORDER:
    values = cleaned.loc[cleaned["Sleep_Group"] == group, "Memory_Score"].to_numpy(dtype=float)
    if values.size == 0:
      raise ValueError(f"Missing data for group '{group}'.")
    grouped_values.append(values)
    w_stat, p_value = stats.shapiro(values)
    shapiro_rows.append(
        {
            "group": group,
            "n": int(values.size),
            "w_stat": float(w_stat),
            "p_value": float(p_value),
            "passed": bool(p_value > 0.05),
        }
    )

  levene_stat, levene_p = stats.levene(*grouped_values, center="median")
  return {
      "shapiro": shapiro_rows,
      "levene": {
          "f_stat": float(levene_stat),
          "p_value": float(levene_p),
          "passed": bool(levene_p > 0.05),
      },
  }


def _fmt(value: float) -> str:
  return f"{value:.3f}"


def _draw_shadowed_panel(fig: plt.Figure, rect: tuple[float, float, float, float]) -> plt.Axes:
  x, y, w, h = rect
  shadow = FancyBboxPatch(
      (x + 0.006, y - 0.008),
      w,
      h,
      boxstyle="round,pad=0.012,rounding_size=0.02",
      transform=fig.transFigure,
      facecolor=COLORS["shadow"],
      edgecolor="none",
      alpha=0.75,
      zorder=0,
  )
  fig.patches.append(shadow)
  panel = FancyBboxPatch(
      (x, y),
      w,
      h,
      boxstyle="round,pad=0.012,rounding_size=0.02",
      transform=fig.transFigure,
      facecolor=COLORS["panel"],
      edgecolor=COLORS["border"],
      linewidth=1.1,
      zorder=1,
  )
  fig.patches.append(panel)
  ax = fig.add_axes(rect, zorder=2)
  ax.set_axis_off()
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  return ax


def _status_badge(ax: plt.Axes, x: float, y: float, passed: bool) -> None:
  color = COLORS["pass"] if passed else COLORS["fail"]
  badge = FancyBboxPatch(
      (x, y),
      0.16,
      0.08,
      boxstyle="round,pad=0.015,rounding_size=0.03",
      transform=ax.transAxes,
      facecolor="#dff0e9" if passed else "#f3dddd",
      edgecolor="none",
      zorder=3,
  )
  ax.add_patch(badge)
  ax.text(
      x + 0.08,
      y + 0.04,
      "PASS" if passed else "FAIL",
      ha="center",
      va="center",
      fontsize=12.5,
      color=color,
      fontweight="bold",
      transform=ax.transAxes,
      zorder=4,
  )


def _pill(ax: plt.Axes, x: float, y: float, w: float, text: str, fill: str, color: str) -> None:
  pill = FancyBboxPatch(
      (x, y),
      w,
      0.07,
      boxstyle="round,pad=0.01,rounding_size=0.03",
      transform=ax.transAxes,
      facecolor=fill,
      edgecolor="none",
      zorder=3,
  )
  ax.add_patch(pill)
  ax.text(
      x + 0.015,
      y + 0.035,
      text,
      ha="left",
      va="center",
      fontsize=10.5,
      color=color,
      transform=ax.transAxes,
      zorder=4,
  )


def _render_figure(results: dict[str, object]) -> plt.Figure:
  plt.style.use("seaborn-v0_8-white")
  fig = plt.figure(figsize=(12.0, 8.35), facecolor=COLORS["bg"])

  # Decorative background circles, kept subtle so the figure stays clean.
  for circle in [
      (0.22, 0.84, 0.15, "#dce7e0", 0.90),
      (0.82, 0.82, 0.17, "#deecd9", 0.75),
      (0.88, 0.15, 0.11, "#d8cfc0", 0.65),
  ]:
    fig.patches.append(
        Circle(
            (circle[0], circle[1]),
            circle[2],
            transform=fig.transFigure,
            facecolor=circle[3],
            edgecolor="none",
            alpha=circle[4],
            zorder=0,
        )
    )

  fig.text(
      0.5,
      0.955,
      "ANOVA Assumption Checks",
      ha="center",
      va="top",
      fontsize=34,
      color=COLORS["title"],
      fontweight="bold",
  )
  fig.text(
      0.5,
      0.895,
      "Outcome: Memory_Score by Sleep_Group",
      ha="center",
      va="top",
      fontsize=16,
      color=COLORS["muted"],
  )

  ax1 = _draw_shadowed_panel(fig, (0.055, 0.52, 0.89, 0.27))
  ax2 = _draw_shadowed_panel(fig, (0.055, 0.18, 0.89, 0.27))

  # Panel 1: Shapiro-Wilk
  ax1.add_patch(Circle((0.065, 0.74), 0.055, transform=ax1.transAxes, facecolor=COLORS["accent"], edgecolor="none"))
  ax1.plot(
      [0.047, 0.059, 0.083],
      [0.73, 0.715, 0.765],
      transform=ax1.transAxes,
      color=COLORS["pass"],
      linewidth=4.8,
      solid_capstyle="round",
      solid_joinstyle="round",
      zorder=3,
  )
  ax1.text(0.14, 0.78, "Shapiro-Wilk normality test", ha="left", va="center", fontsize=22, color=COLORS["title"], transform=ax1.transAxes)
  ax1.text(0.14, 0.67, "Normality is checked separately for Low, Medium, and High Sleep_Group.", ha="left", va="center", fontsize=12.5, color=COLORS["muted"], transform=ax1.transAxes)

  shapiro_rows = results["shapiro"]
  overall_pass = all(row["passed"] for row in shapiro_rows)
  _status_badge(ax1, 0.79, 0.62, overall_pass)

  y_positions = [0.46, 0.31, 0.16]
  colors = {"Low": COLORS["low"], "Medium": COLORS["medium"], "High": COLORS["high"]}
  for row, y in zip(shapiro_rows, y_positions):
    fill = "#edf5f2"
    _pill(
        ax1,
        0.17,
        y,
        0.28,
        f"{row['group']}: W = {_fmt(row['w_stat'])}   p = {_fmt(row['p_value'])}",
        fill,
        COLORS["text"],
    )
    ax1.text(0.47, y + 0.035, f"n = {row['n']}", ha="left", va="center", fontsize=10.5, color=COLORS["muted"], transform=ax1.transAxes)
    ax1.text(
        0.57,
        y + 0.035,
        "PASS" if row["passed"] else "FAIL",
        ha="left",
        va="center",
        fontsize=10.5,
        color=COLORS["pass"] if row["passed"] else COLORS["fail"],
        fontweight="bold",
        transform=ax1.transAxes,
    )
    ax1.text(0.66, y + 0.035, "p > 0.05" if row["passed"] else "p ≤ 0.05", ha="left", va="center", fontsize=10.2, color=colors[row["group"]], transform=ax1.transAxes)

  ax1.text(
      0.17,
      0.08,
      "PASS is shown only when p > 0.05.",
      ha="left",
      va="center",
      fontsize=10.5,
      color=COLORS["muted"],
      transform=ax1.transAxes,
  )

  # Panel 2: Levene
  ax2.add_patch(Circle((0.065, 0.74), 0.055, transform=ax2.transAxes, facecolor=COLORS["accent"], edgecolor="none"))
  ax2.plot(
      [0.047, 0.059, 0.083],
      [0.73, 0.715, 0.765],
      transform=ax2.transAxes,
      color=COLORS["pass"],
      linewidth=4.8,
      solid_capstyle="round",
      solid_joinstyle="round",
      zorder=3,
  )
  ax2.text(0.14, 0.78, "Levene's test for equal variances", ha="left", va="center", fontsize=22, color=COLORS["title"], transform=ax2.transAxes)
  ax2.text(0.14, 0.67, "Variance is compared across the three Sleep_Group levels.", ha="left", va="center", fontsize=12.5, color=COLORS["muted"], transform=ax2.transAxes)

  levene = results["levene"]
  _status_badge(ax2, 0.79, 0.62, levene["passed"])
  _pill(
      ax2,
      0.17,
      0.34,
      0.20,
      f"F = {_fmt(levene['f_stat'])}",
      "#edf5f2",
      COLORS["text"],
  )
  _pill(
      ax2,
      0.17,
      0.20,
      0.20,
      f"p = {_fmt(levene['p_value'])}",
      "#edf5f2",
      COLORS["text"],
  )
  ax2.text(
      0.40,
      0.375,
      "Equal variances assumption passed" if levene["passed"] else "Equal variances assumption not met",
      ha="left",
      va="center",
      fontsize=12,
      color=COLORS["pass"] if levene["passed"] else COLORS["fail"],
      fontweight="bold",
      transform=ax2.transAxes,
  )
  ax2.text(
      0.17,
      0.08,
      "PASS is shown only when p > 0.05.",
      ha="left",
      va="center",
      fontsize=10.5,
      color=COLORS["muted"],
      transform=ax2.transAxes,
  )

  fig.text(
      0.5,
      0.07,
      "All displayed statistics are taken directly from the calculated Shapiro-Wilk and Levene test results.",
      ha="center",
      va="center",
      fontsize=10.5,
      color=COLORS["muted"],
  )

  return fig


def _verify_results(results: dict[str, object]) -> None:
  shapiro = results["shapiro"]
  groups = [row["group"] for row in shapiro]
  if tuple(groups) != SLEEP_GROUP_ORDER:
    raise AssertionError(f"Unexpected group order: {groups}")

  for row in shapiro:
    if row["group"] == "Low":
      expected = (0.974798782053, 0.288631203603)
    elif row["group"] == "Medium":
      expected = (0.972659201738, 0.251788761847)
    elif row["group"] == "High":
      expected = (0.973664673575, 0.466324809988)
    else:
      raise AssertionError(f"Unexpected group: {row['group']}")
    if not np.isclose(row["w_stat"], expected[0], rtol=0, atol=1e-12):
      raise AssertionError(f"W mismatch for {row['group']}: {row['w_stat']} != {expected[0]}")
    if not np.isclose(row["p_value"], expected[1], rtol=0, atol=1e-12):
      raise AssertionError(f"p-value mismatch for {row['group']}: {row['p_value']} != {expected[1]}")

  levene = results["levene"]
  if not np.isclose(levene["f_stat"], 1.475310083083, rtol=0, atol=1e-12):
    raise AssertionError("Levene F statistic mismatch.")
  if not np.isclose(levene["p_value"], 0.232074024818, rtol=0, atol=1e-12):
    raise AssertionError("Levene p-value mismatch.")


def main() -> int:
  if not DEFAULT_DATASET.exists():
    raise FileNotFoundError(f"Dataset not found: {DEFAULT_DATASET}")

  df = pd.read_csv(DEFAULT_DATASET)
  cleaned = _clean_frame(df)
  results = _compute_tests(cleaned)
  _verify_results(results)

  fig = _render_figure(results)
  fig.savefig(DEFAULT_OUTPUT, dpi=320, bbox_inches="tight", facecolor=fig.get_facecolor())
  plt.close(fig)
  print(f"Saved corrected assumption-check figure: {DEFAULT_OUTPUT}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
