#!/usr/bin/env python3
"""Generate a vertical 3-row x 2-col comparison figure for locate (gpt-6-luna vs gpt-6.2-sol, n=50)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

SKILL_SCRIPTS_DIR = Path(
    r"C:\Users\vickey\.gemini\config\plugins\nature-skills\skills\nature-figure\scripts"
)
if str(SKILL_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS_DIR))

from audit_panel_alignment import require_matplotlib_panel_alignment


LUNA_COLOR = "#3775BA"
SOL_COLOR = "#0F4D92"
OUTPUT_TINT = 0.55
EDGE_DARK = "#272727"
MUTED_TEXT = "#4D4D4D"
DELTA_UP = "#1B7837"
DELTA_DOWN = "#B64342"
DELTA_NEUTRAL = "#5A5A5A"
GRID_COLOR = "#E8E8E8"


def configure_mpl() -> None:
    """Apply consistent publication typography and editable vector export settings."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Microsoft YaHei",
            "SimHei",
            "Arial",
            "DejaVu Sans",
            "sans-serif",
        ],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "axes.titlesize": 7.6,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.frameon": False,
    })


def tint_hex(hex_color: str, white_ratio: float = 0.55) -> tuple[float, float, float]:
    """Blend a hex color toward white for secondary series."""
    h = hex_color.lstrip("#")
    rgb = tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return tuple(c + (1.0 - c) * white_ratio for c in rgb)


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x_offset_pt: float = -24.0,
    y_offset_pt: float = 8.0,
    fontsize: float = 9.0,
) -> None:
    """Place bold lowercase panel label at a fixed physical offset."""
    offset = ScaledTranslation(
        x_offset_pt / 72.0,
        y_offset_pt / 72.0,
        ax.figure.dpi_scale_trans,
    )
    ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        fontsize=fontsize,
        fontweight="bold",
        color="black",
        ha="left",
        va="bottom",
    )


def add_step_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y_base: float,
    height: float,
    text: str,
    color: str,
    fontsize: float = 6.2,
) -> None:
    """Draw a horizontal comparison bracket with a delta label centered above."""
    y_top = y_base + height
    ax.plot(
        [x1, x1, x2, x2],
        [y_base, y_top, y_top, y_base],
        color=color,
        linewidth=0.85,
        solid_capstyle="butt",
        clip_on=False,
    )
    ax.text(
        0.5 * (x1 + x2),
        y_top + 0.015 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
    )


def style_axes(ax: plt.Axes) -> None:
    """Apply subtle horizontal gridlines behind bars."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color=GRID_COLOR, alpha=0.9)


def build_figure(out_base: Path) -> None:
    """Build and export the 3-row x 2-col vertical comparison figure."""
    configure_mpl()

    # Portrait Nature double-column width (183 mm) x vertical height (218 mm)
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(183 / 25.4, 218 / 25.4),
        dpi=300,
        gridspec_kw={"hspace": 0.44, "wspace": 0.28},
    )

    models = ["gpt-6-luna\n(默认)", "gpt-6.2-sol"]
    colors = [LUNA_COLOR, SOL_COLOR]

    # ------------------------------------------------------------------
    # Row 1: 1. 核心效果与补丁规模
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    style_axes(ax_a)
    metrics_a = ["补丁应用率\n(applied/50)", "问题解决率\n(resolved/50)"]
    luna_a = [98.0, 54.0]
    sol_a = [100.0, 78.0]
    luna_a_sub = ["49/50", "27/50"]
    sol_a_sub = ["50/50", "39/50"]

    x = np.arange(len(metrics_a))
    w = 0.32
    bars1 = ax_a.bar(x - w / 2, luna_a, w, color=LUNA_COLOR, edgecolor=EDGE_DARK, linewidth=0.6)
    bars2 = ax_a.bar(x + w / 2, sol_a, w, color=SOL_COLOR, edgecolor=EDGE_DARK, linewidth=0.6)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(metrics_a)
    ax_a.set_ylabel("比例 (%)")
    ax_a.set_ylim(0, 126)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_title("1a. 整体补丁应用率与问题解决率 (n = 50)", pad=10)
    add_panel_label(ax_a, "a")

    for b, sub in zip(bars1, luna_a_sub):
        val = b.get_height()
        ax_a.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%\n({sub})",
                  ha="center", va="bottom", fontsize=5.8, color=MUTED_TEXT)
    for b, sub in zip(bars2, sol_a_sub):
        val = b.get_height()
        ax_a.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%\n({sub})",
                  ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=EDGE_DARK)

    add_step_bracket(ax_a, x[0] - w / 2, x[0] + w / 2, 111.0, 4.0, "+2.0 pp", DELTA_UP)
    add_step_bracket(ax_a, x[1] - w / 2, x[1] + w / 2, 89.0, 4.0, "+24.0 pp (+12 题)", DELTA_UP)

    # Panel b: Patch size breakdown
    ax_b = axes[0, 1]
    style_axes(ax_b)
    sizes = ["Small", "Medium", "Large"]
    luna_b = [62.5, 50.0, 33.3]
    sol_b = [95.8, 80.0, 0.0]
    luna_b_sub = ["15/24", "10/20", "2/6"]
    sol_b_sub = ["23/24", "16/20", "0/6"]

    xb = np.arange(len(sizes))
    wb = 0.34
    b1 = ax_b.bar(xb - wb / 2, luna_b, wb, color=LUNA_COLOR, edgecolor=EDGE_DARK, linewidth=0.6)
    b2 = ax_b.bar(xb + wb / 2, sol_b, wb, color=SOL_COLOR, edgecolor=EDGE_DARK, linewidth=0.6)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(sizes)
    ax_b.set_ylabel("解决率 (%)")
    ax_b.set_ylim(0, 126)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_title("1b. 按补丁规模分层解决率", pad=10)
    add_panel_label(ax_b, "b")

    for b, sub in zip(b1, luna_b_sub):
        val = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%\n({sub})",
                  ha="center", va="bottom", fontsize=5.6, color=MUTED_TEXT)
    for b, sub in zip(b2, sol_b_sub):
        val = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%\n({sub})",
                  ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=EDGE_DARK)

    add_step_bracket(ax_b, xb[0] - wb / 2, xb[0] + wb / 2, 107.0, 4.0, "+33.3 pp", DELTA_UP)
    add_step_bracket(ax_b, xb[1] - wb / 2, xb[1] + wb / 2, 91.0, 4.0, "+30.0 pp", DELTA_UP)
    add_step_bracket(ax_b, xb[2] - wb / 2, xb[2] + wb / 2, 44.5, 4.0, "-33.3 pp", DELTA_DOWN)

    # ------------------------------------------------------------------
    # Row 2: 2. 运行耗时与 API 调用开销
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    style_axes(ax_c)
    runtime_h = [6.84, 9.91]
    runtime_s = ["24,638.2 s", "35,690.6 s"]
    xc = np.arange(len(models))
    wc = 0.44
    bc = ax_c.bar(xc, runtime_h, wc, color=colors, edgecolor=EDGE_DARK, linewidth=0.6)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(models)
    ax_c.set_ylabel("总运行耗时 (小时)")
    ax_c.set_ylim(0, 13.5)
    ax_c.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax_c.set_title("2a. 50 题总运行耗时", pad=10)
    add_panel_label(ax_c, "c")

    for idx, (b, sec) in enumerate(zip(bc, runtime_s)):
        val = b.get_height()
        ax_c.text(b.get_x() + b.get_width() / 2, val + 0.2, f"{val:.2f} h\n({sec})",
                  ha="center", va="bottom", fontsize=6.0,
                  fontweight="bold" if idx == 1 else "normal",
                  color=EDGE_DARK if idx == 1 else MUTED_TEXT)

    add_step_bracket(ax_c, xc[0], xc[1], 11.65, 0.4, "+3.07 h (+44.9%)", DELTA_DOWN)

    # Panel d: API calls (Mean vs Median dumbbell + total)
    ax_d = axes[1, 1]
    style_axes(ax_d)
    api_mean = [49.7, 53.7]
    api_median = [40.5, 31.0]
    api_total = [2487, 2684]
    xd = np.arange(len(models))

    for i in range(len(models)):
        ax_d.plot([xd[i], xd[i]], [api_median[i], api_mean[i]],
                  color=colors[i], linewidth=2.2, zorder=2)
        ax_d.scatter(xd[i], api_median[i], s=52, facecolor="white",
                     edgecolor=colors[i], linewidth=1.6, zorder=3)
        ax_d.scatter(xd[i], api_mean[i], s=56, facecolor=colors[i],
                     edgecolor=EDGE_DARK, linewidth=0.7, zorder=4)
        ax_d.text(xd[i] + 0.08, api_mean[i], f"均值 {api_mean[i]:.1f}",
                  ha="left", va="center", fontsize=6.0, fontweight="bold", color=EDGE_DARK)
        ax_d.text(xd[i] + 0.08, api_median[i], f"中位 {api_median[i]:.1f}",
                  ha="left", va="center", fontsize=6.0, color=MUTED_TEXT)
        ax_d.text(xd[i], api_mean[i] + 4.8, f"总计 {api_total[i]:,}",
                  ha="center", va="bottom", fontsize=6.1, color=colors[i], fontweight="bold")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(models)
    ax_d.set_xlim(-0.45, 1.55)
    ax_d.set_ylim(20, 68)
    ax_d.set_ylabel("单题 API 调用次数")
    ax_d.set_title("2b. API 调用次数 (均值 / 中位数 / 总计)", pad=10)
    add_panel_label(ax_d, "d")

    legend_d = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SOL_COLOR,
               markeredgecolor=EDGE_DARK, markersize=5.5, label="均值"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=SOL_COLOR, markeredgewidth=1.4, markersize=5.5, label="中位数"),
    ]
    ax_d.legend(handles=legend_d, loc="lower left", ncol=2, handletextpad=0.3, columnspacing=0.9)

    # ------------------------------------------------------------------
    # Row 3: 3. Token 消耗
    # ------------------------------------------------------------------
    ax_e = axes[2, 0]
    style_axes(ax_e)
    in_mean_k = np.array([496857, 520680]) / 1000.0
    out_mean_k = np.array([5659, 7015]) / 1000.0
    in_total_m = np.array([24842839, 26034003]) / 1e6
    out_total_k = np.array([282947, 350735]) / 1000.0
    xe = np.arange(len(models))
    we = 0.44

    out_colors = [tint_hex(c, OUTPUT_TINT) for c in colors]
    ax_e.bar(xe, in_mean_k, we, color=colors, edgecolor=EDGE_DARK, linewidth=0.6)
    ax_e.bar(xe, out_mean_k, we, bottom=in_mean_k, color=out_colors, edgecolor=EDGE_DARK, linewidth=0.6)

    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(models)
    ax_e.set_ylabel("单题平均 Tokens (k)")
    ax_e.set_ylim(0, 650)
    ax_e.set_yticks([0, 150, 300, 450, 600])
    ax_e.set_title("3a. 单题平均 Input / Output Tokens", pad=10)
    add_panel_label(ax_e, "e")

    for i in range(len(models)):
        ax_e.text(xe[i], in_mean_k[i] * 0.5,
                  f"Input\n{in_mean_k[i]:.1f}k\n(总 {in_total_m[i]:.2f}M)",
                  ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
        ax_e.text(xe[i], in_mean_k[i] + out_mean_k[i] + 10,
                  f"Out {out_mean_k[i]:.2f}k (总 {out_total_k[i]:.1f}k)",
                  ha="center", va="bottom", fontsize=5.7, color=MUTED_TEXT)

    add_step_bracket(ax_e, xe[0], xe[1], 568, 16, "Input +4.8%  |  Output +24.0%", DELTA_NEUTRAL, fontsize=5.8)

    # Panel f: Total tokens mean vs median dumbbell + 50-task total
    ax_f = axes[2, 1]
    style_axes(ax_f)
    tot_mean_k = np.array([502516, 527695]) / 1000.0
    tot_median_k = np.array([355616, 411890]) / 1000.0
    tot_sum_m = np.array([25125786, 26384738]) / 1e6
    xf = np.arange(len(models))

    for i in range(len(models)):
        ax_f.plot([xf[i], xf[i]], [tot_median_k[i], tot_mean_k[i]],
                  color=colors[i], linewidth=2.2, zorder=2)
        ax_f.scatter(xf[i], tot_median_k[i], s=52, facecolor="white",
                     edgecolor=colors[i], linewidth=1.6, zorder=3)
        ax_f.scatter(xf[i], tot_mean_k[i], s=56, facecolor=colors[i],
                     edgecolor=EDGE_DARK, linewidth=0.7, zorder=4)
        ax_f.text(xf[i] + 0.08, tot_mean_k[i], f"均值 {tot_mean_k[i]:.1f}k",
                  ha="left", va="center", fontsize=6.0, fontweight="bold", color=EDGE_DARK)
        ax_f.text(xf[i] + 0.08, tot_median_k[i], f"中位 {tot_median_k[i]:.1f}k",
                  ha="left", va="center", fontsize=6.0, color=MUTED_TEXT)
        ax_f.text(xf[i], tot_mean_k[i] + 24, f"50 题总计 {tot_sum_m[i]:.2f}M",
                  ha="center", va="bottom", fontsize=6.0, color=colors[i], fontweight="bold")

    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(models)
    ax_f.set_xlim(-0.45, 1.58)
    ax_f.set_ylim(280, 620)
    ax_f.set_ylabel("单题总 Tokens (k)")
    ax_f.set_title("3b. 总 Tokens (均值 / 中位数 / 50 题总计)", pad=10)
    add_panel_label(ax_f, "f")

    add_step_bracket(ax_f, xf[0], xf[1], 566, 12, "总量 +5.0%  |  中位 +15.8%", DELTA_NEUTRAL, fontsize=5.8)

    # Top figure title & shared legend
    fig.suptitle(
        "locate 模型对比：默认模型 (gpt-6-luna) vs gpt-6.2-sol（50 任务测试集）",
        fontsize=9.2,
        fontweight="bold",
        y=0.98,
        color="black",
    )
    legend_handles = [
        Patch(facecolor=LUNA_COLOR, edgecolor=EDGE_DARK, linewidth=0.6,
              label="locate (gpt-6-luna 默认, Run: b40b41)"),
        Patch(facecolor=SOL_COLOR, edgecolor=EDGE_DARK, linewidth=0.6,
              label="locate (gpt-6.2-sol, Run: 637b9e)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.953),
        ncol=2,
        handlelength=1.4,
        columnspacing=1.6,
    )

    fig.subplots_adjust(top=0.895, bottom=0.055, left=0.095, right=0.97)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        fig,
        axes=axes.ravel().tolist(),
        panel_ids=["a", "b", "c", "d", "e", "f"],
        row_groups=[["a", "b"], ["c", "d"], ["e", "f"]],
        json_out=str(out_base) + ".alignment.json",
        overlay_svg=str(out_base) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "locate_model_comparison_vertical"
    build_figure(out)
    print(f"Saved vertical figure to {out}.{{png,pdf,svg}}")
