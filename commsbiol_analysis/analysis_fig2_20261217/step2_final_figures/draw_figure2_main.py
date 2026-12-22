"""
Figure 2 Publication-Grade Vector Renderer (Communications Biology, v3.3 Post-Re-Audit, 2026-12-18 PT)
Reads ONLY frozen cache:
  <DUALTASK_OUT_ROOT>/analysis_fig2_20261217/step2_final_figures/fig2_plot_cache.json

Palette: Scheme A (Nature Editorial — Slate / Steel Cerulean / Vermilion Coral / Teal)
Canvas: 180 mm x 214 mm, Arial, pdf.fonttype=42, svg.fonttype='none', 600 DPI PNG
"""
import json
import os
import shutil
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches

# --- Global Nature / Communications Biology Style ---
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#222222",
    "axes.labelcolor": "#111111",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "font.size": 7.2,
    "axes.titlesize": 7.3,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.0,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

# Scheme A — Locked Independent Communications Biology Palette
COL = {
    "Blank": "#2F3E4E",
    "Dual": "#2A6F68",
    "No-Go": "#3B8EA5",
    "Go": "#C84B31",
    "Olf6": "#2A6F68",
    "Olf5": "#7FA99B",
    "Unfilt": "#6C7A89",
    "Strict": "#1D5B79",
    "GrayLine": "#B8C0CC",
    "CueShade": "#F6ECEA",
    "MidShade": "#EAF3F5",
}

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", r"D:\Data\结题项目\DualTask_Final_Analysis_20261217"))
BASE_DIR = OUT_ROOT / "analysis_fig2_20261217" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
CACHE_PATH = BASE_DIR / "fig2_plot_cache.json"


def style_ax(ax, grid_y=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, linestyle=":", linewidth=0.45, color="#D5DCE4", alpha=0.85)
        ax.set_axisbelow(True)


def add_panel_label(ax, label, dx=-0.10, dy=1.05):
    ax.text(dx, dy, label, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            va="bottom", ha="left", color="#111111")


def fmt_p(p):
    if p < 0.1:
        return f"{p:.4f}"
    return f"{p:.3f}"


# =============================================================================
# Panel a: Leave-One-Block-Out 24-trial Balanced Block Framework (Vector)
# =============================================================================
def draw_panel_a(fig, gs_slot):
    ax = fig.add_subplot(gs_slot)
    ax.axis("off")
    ax.set_xlim(0, 10.25)
    ax.set_ylim(0, 8.4)
    add_panel_label(ax, "a", dx=-0.06, dy=1.06)

    ax.text(0.0, 8.28, "Leave-one-block-out cross-condition readout",
            fontsize=7.3, fontweight="bold", color="#111111", va="top")
    ax.text(0.0, 7.66, "242 outer-sample × inner-condition balanced 24-trial blocks",
            fontsize=5.65, color="#4A5568", va="top")

    # Column 1: Session blocks stack (Train blocks above, Held-out Block k at bottom -> ZERO arrow crossings)
    ax.text(1.42, 6.94, "Session blocks\n(24 trials each)", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color="#222222")

    blk_specs = [
        (5.90, "Block 1 (Train)", "#EEF2F6", "#6C7A89", "#2F3E4E", False),
        (5.16, "Block 2 (Train)", "#EEF2F6", "#6C7A89", "#2F3E4E", False),
        (4.06, "Block K (Train)", "#EEF2F6", "#6C7A89", "#2F3E4E", False),
        (3.16, "Held-out Block k", "#FBECE8", COL["Go"], COL["Go"], True),
    ]
    for y0, txt, fc, ec, tc, is_hold in blk_specs:
        rect = patches.FancyBboxPatch(
            (0.12, y0), 2.60, 0.58,
            boxstyle="round,pad=0.04,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=1.1 if is_hold else 0.72,
        )
        ax.add_patch(rect)
        ax.text(1.42, y0 + 0.29, txt, ha="center", va="center",
                fontsize=5.35, fontweight="bold" if is_hold else "normal", color=tc)

    # Three crisp edge-free vector dots centered in the gap between Block 2 (5.12) and Block K (4.68)
    for dy_dot in (4.99, 4.90, 4.81):
        ax.scatter([1.42], [dy_dot], s=1.35, color="#6C7A89", edgecolors="none", zorder=4)

    # Balanced block badge (generous horizontal padding so text never approaches border)
    comp_box = patches.FancyBboxPatch(
        (0.06, 1.80), 2.74, 0.84,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.65,
    )
    ax.add_patch(comp_box)
    ax.text(1.43, 2.38, "Within each block:", ha="center", va="center",
            fontsize=4.95, fontweight="bold", color="#2F3E4E")
    ax.text(1.43, 2.02, "2 samples × 3 conds × 4", ha="center", va="center",
            fontsize=4.35, color="#4A5568")

    # Column 2: Training Blank template box (generous internal padding on all 4 sides)
    train_box = patches.FancyBboxPatch(
        (3.32, 4.78), 2.94, 1.56,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor="#F4F6F8", edgecolor=COL["Blank"], linewidth=0.92,
    )
    ax.add_patch(train_box)
    ax.text(4.79, 6.02, "Train on K−1 blocks", ha="center", va="center",
            fontsize=5.20, fontweight="bold", color=COL["Blank"])
    ax.text(4.79, 5.56, "Blank trials only", ha="center", va="center",
            fontsize=5.05, color="#334155")
    ax.text(4.79, 5.08, r"$\mathbf{w}_B = \boldsymbol{\mu}_{B,S1} - \boldsymbol{\mu}_{B,S2}$",
            ha="center", va="center", fontsize=5.25, color="#111111")

    # Arrows from train blocks -> train_box (all strictly above Held-out Block k)
    ax.annotate("", xy=(3.26, 5.95), xytext=(2.78, 6.19),
                arrowprops=dict(arrowstyle="-|>", color="#556270", lw=0.80, mutation_scale=6.8))
    ax.annotate("", xy=(3.26, 5.52), xytext=(2.78, 5.45),
                arrowprops=dict(arrowstyle="-|>", color="#556270", lw=0.80, mutation_scale=6.8))
    ax.annotate("", xy=(3.26, 5.04), xytext=(2.78, 4.35),
                arrowprops=dict(arrowstyle="-|>", color="#556270", lw=0.75, ls="--",
                                connectionstyle="arc3,rad=-0.10", mutation_scale=6.5))

    # Column 3: Test projections on held-out block k (shifted slightly left to leave open right red bus)
    ax.text(8.30, 6.94, "Project held-out\nblock k (ROC-AUC)", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color="#222222")

    proj_specs = [
        (5.76, "Blank → Blank (BB)", COL["Blank"], "#EEF2F6"),
        (4.74, "Blank → No-Go (BN)", COL["No-Go"], "#EAF4F7"),
        (3.72, "Blank → Go (BG)", COL["Go"], "#FBECE8"),
    ]
    for y0, lbl, col, fc in proj_specs:
        r = patches.FancyBboxPatch(
            (6.88, y0), 2.82, 0.68,
            boxstyle="round,pad=0.04,rounding_size=0.09",
            facecolor=fc, edgecolor=col, linewidth=0.92,
        )
        ax.add_patch(r)
        ax.text(8.29, y0 + 0.34, lbl, ha="center", va="center",
                fontsize=5.00, fontweight="bold", color=col)
        # Blank-trained weight vector arrow entering LEFT edge of each test branch
        ax.annotate("", xy=(6.83, y0 + 0.34), xytext=(6.31, 5.56),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0.78, mutation_scale=6.2))

    # Held-out block k -> planar zero-crossing red bus underneath BG & up RIGHT side into BB, BN, BG
    x_bus = 10.04
    y_hold = 3.34
    ax.plot([2.78, x_bus], [y_hold, y_hold], color=COL["Go"], lw=0.95, zorder=5)
    ax.plot([x_bus, x_bus], [y_hold, 6.10], color=COL["Go"], lw=0.95, zorder=5)
    for y_t in (6.10, 5.08, 4.06):
        ax.annotate("", xy=(9.75, y_t), xytext=(x_bus, y_t),
                    arrowprops=dict(arrowstyle="-|>", color=COL["Go"], lw=0.95, mutation_scale=6.2),
                    zorder=6)
    ax.text(6.38, 3.16, "held-out test trials (to BB, BN, BG)", ha="center", va="top",
            fontsize=5.05, color=COL["Go"], style="italic")

    # Bottom summary metrics bar (clean three-row layout, zero overlap/clipping)
    bot_box = patches.FancyBboxPatch(
        (0.12, 0.12), 9.96, 1.32,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.72,
    )
    ax.add_patch(bot_box)
    ax.text(0.32, 1.12, "Metrics:", fontsize=5.35, fontweight="bold", color="#111111", va="center")
    ax.text(1.72, 1.12, "BD = (BG + BN) / 2", fontsize=5.30, color=COL["Dual"], fontweight="bold", va="center")
    ax.text(5.25, 1.12, r"$\Delta_{\mathrm{transfer}}$ = BN − BG", fontsize=5.30, color=COL["No-Go"], fontweight="bold", va="center")
    ax.text(0.32, 0.68, "Control:", fontsize=5.35, fontweight="bold", color="#111111", va="center")
    ax.text(1.72, 0.68, "Pre-stimulus (−3..−1 s) negative control (chance AUC = 0.50)",
            fontsize=5.00, color="#334155", va="center")
    ax.text(0.32, 0.28, "Unit:", fontsize=5.35, fontweight="bold", color="#111111", va="center")
    ax.text(1.72, 0.28, "Block-averaged per session → nominal mouse Wilcoxon (N = 9)",
            fontsize=5.00, color="#334155", va="center")


# =============================================================================
# Panel b: ALL (22,685 units) 7-epoch BB vs BD + Outer-sample Perm Inset
# =============================================================================
def draw_panel_b(fig, gs_slot, data_b):
    ax = fig.add_subplot(gs_slot)
    style_ax(ax, grid_y=True)
    add_panel_label(ax, "b", dx=-0.11, dy=1.06)

    epochs = data_b["epochs"]
    x = np.arange(len(epochs))
    x_seq = x[:6]   # Sequential epochs: Base .. Late (7-9)
    x_sub = x[6]    # Nested sub-window: Last s (8-9, within 7-9)
    mice = data_b["mice"]

    ax.axhline(0.50, color="#8D99AE", ls="--", lw=0.75, zorder=1)
    # Subtle vertical separator highlighting that 8-9 s is a nested sub-window of 7-9 s
    ax.axvline(5.48, color="#94A3B8", ls=":", lw=0.80, zorder=1)
    ax.axvspan(5.48, 6.50, color="#F4F6F9", alpha=0.65, zorder=0)

    for m in mice:
        y_m = data_b["mouse_trajectories"]["BD"][m]
        ax.plot(x_seq, y_m[:6], color=COL["Dual"], alpha=0.22, lw=0.68, zorder=6)
        ax.plot([x_seq[-1], x_sub + 0.06], [y_m[5], y_m[6]], color=COL["Dual"], alpha=0.18, ls=":", lw=0.55, zorder=2)
        ax.scatter([x_sub + 0.06], [y_m[6]], s=7.0, color=COL["Dual"], alpha=0.38, edgecolors="none", zorder=6)

    bb_mean = np.array([data_b["per_epoch"][e]["BB"]["mean"] for e in epochs])
    bb_sem = np.array([data_b["per_epoch"][e]["BB"]["sem"] for e in epochs])
    bd_mean = np.array([data_b["per_epoch"][e]["BD"]["mean"] for e in epochs])
    bd_sem = np.array([data_b["per_epoch"][e]["BD"]["sem"] for e in epochs])

    # Sequential trajectories (indices 0..5)
    ax.errorbar(x_seq - 0.06, bb_mean[:6], yerr=bb_sem[:6], color=COL["Blank"], ls="--", lw=1.20,
                marker="D", ms=3.6, mfc="#FFFFFF", mew=0.95, capsize=2.0, elinewidth=0.8,
                label="Blank → Blank (BB)", zorder=4)
    ax.errorbar(x_seq + 0.06, bd_mean[:6], yerr=bd_sem[:6], color=COL["Dual"], ls="-", lw=1.60,
                marker="o", ms=4.3, mfc=COL["Dual"], mec="#FFFFFF", mew=0.5, capsize=2.0, elinewidth=0.92,
                label="Blank → Dual (BD)", zorder=5)

    # Nested sub-window summary points offset symmetrically (5.80 / 6.20) clear of mouse dots (6.06)
    ax.errorbar([5.80], [bb_mean[6]], yerr=[bb_sem[6]], color=COL["Blank"], fmt="D",
                ms=3.6, mfc="#FFFFFF", mew=0.95, capsize=2.0, elinewidth=0.8, zorder=4)
    ax.errorbar([6.20], [bd_mean[6]], yerr=[bd_sem[6]], color=COL["Dual"], fmt="o",
                ms=4.3, mfc=COL["Dual"], mec="#FFFFFF", mew=0.5, capsize=2.0, elinewidth=0.92, zorder=5)

    # Aligned two-row exact nominal p-value strip strictly BELOW x-axis (ZERO covered mouse vertices!)
    xtrans = ax.get_xaxis_transform()
    y_row_bd = -0.215
    y_row_bb = -0.285
    ax.text(-0.48, y_row_bd, "BD vs 0.5:", transform=xtrans, ha="right", va="center",
            fontsize=5.0, color=COL["Dual"], fontweight="bold", clip_on=False)
    ax.text(-0.48, y_row_bb, "BB − BD:", transform=xtrans, ha="right", va="center",
            fontsize=5.0, color=COL["Blank"], fontweight="bold", clip_on=False)

    show_drop_eps = {"in_samp", "mid", "in_resp"}
    for i, ep in enumerate(epochs):
        p_bd = data_b["per_epoch"][ep]["BD_vs_05"]["p"]
        ax.text(x[i], y_row_bd, fmt_p(p_bd), transform=xtrans, ha="center", va="center",
                fontsize=5.05, color=COL["Dual"], fontweight="bold" if p_bd < 0.05 else "normal",
                clip_on=False)
        if ep in show_drop_eps:
            p_drop = data_b["per_epoch"][ep]["BB_minus_BD_test"]["p"]
            ax.text(x[i], y_row_bb, fmt_p(p_drop), transform=xtrans, ha="center", va="center",
                    fontsize=5.05, color=COL["Blank"], fontweight="bold" if p_drop < 0.05 else "normal",
                    clip_on=False)
        else:
            ax.text(x[i], y_row_bb, "–", transform=xtrans, ha="center", va="center",
                    fontsize=5.0, color="#94A3B8", clip_on=False)

    xlabels = [
        "Base\n(-3..-1)", "Early\n(1-3)", "In-cue\n(3-4)", "Mid\n(4-6)",
        "In-resp\n(6-7)", "Late\n(7-9)", "Last s\n(8-9; sub)"
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=5.7)
    ax.set_ylabel("Outer-sample ROC-AUC")
    ax.set_ylim(0.445, 1.015)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlim(-0.45, 6.50)
    ax.set_title("Whole-brain readout (ALL, 22,685 units, 26 sess, N = 9)",
                 fontsize=6.95, fontweight="bold", loc="left", pad=14)

    # Legend moved cleanly out of plot interior into header strip (zero overlap with M31 peak)
    ax.legend(loc="lower left", bbox_to_anchor=(0.00, 1.005), frameon=False, ncol=2,
              handlelength=1.8, columnspacing=1.0, borderaxespad=0.0, fontsize=5.7)

    # Inset: 8-9 s conditional null distribution + Mid & Last s observed values + ROC-AUC x-label
    ax_in = ax.inset_axes([0.55, 0.63, 0.44, 0.35])
    style_ax(ax_in, grid_y=False)
    pm_mid = data_b["perm_last_second"]["mid"]
    pm_late = data_b["perm_last_second"]["late89"]
    edges = np.array(pm_late["hist_edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    ax_in.bar(centers, pm_late["hist_counts"], width=width * 0.92,
              color="#CBD5E1", edgecolor="#94A3B8", lw=0.35, alpha=0.92)
    ax_in.axvline(pm_late["obs"], color="#3B8EA5", lw=1.25, ls="-")
    ax_in.axvline(pm_mid["obs"], color=COL["Dual"], lw=1.25, ls="-")
    ax_in.set_xlim(0.450, 0.625)
    max_h = max(pm_late["hist_counts"])
    ymax_in = max_h * 1.75
    ax_in.set_ylim(0, ymax_in)
    ax_in.set_yticks([])
    ax_in.set_xticks([0.45, 0.50, 0.56, 0.61])
    ax_in.tick_params(axis="x", labelsize=4.8, length=1.8, pad=0.8)
    ax_in.set_xlabel("ROC-AUC", fontsize=4.9, labelpad=0.8, color="#222222")
    ax_in.set_title("Outer-sample perm (4,999; 8–9 s null)", fontsize=5.0, fontweight="bold", pad=2, color="#222222")
    ax_in.text(0.500, max_h * 1.03, "8–9 s null", ha="center", va="bottom",
               fontsize=4.55, color="#475569", fontweight="bold")
    ax_in.text(pm_late["obs"] - 0.003, ymax_in * 0.88, f"Last s\n{pm_late['obs']:.3f}",
               ha="right", va="top", fontsize=4.75, color="#1D5B79", fontweight="bold")
    ax_in.text(pm_mid["obs"] - 0.003, ymax_in * 0.54, f"Mid\n{pm_mid['obs']:.3f}",
               ha="right", va="top", fontsize=4.75, color=COL["Dual"], fontweight="bold")
    ax_in.text(0.453, ymax_in * 0.97, "each vs own\nnull: p=0.0002", ha="left", va="top",
               fontsize=4.35, color="#222222", fontweight="bold", linespacing=1.08)


# =============================================================================
# Panel c: Olf6 250 ms Descriptive Trajectory (-1..10 s) + Predefined Windows
# =============================================================================
def draw_panel_c(fig, gs_slot, data_c, data_d_olf6):
    ax = fig.add_subplot(gs_slot)
    style_ax(ax, grid_y=True)
    add_panel_label(ax, "c", dx=-0.055, dy=1.04)

    t = np.array(data_c["t_sec"])
    bb_m, bb_s = np.array(data_c["BB_mean"]), np.array(data_c["BB_sem"])
    bn_m, bn_s = np.array(data_c["BN_mean"]), np.array(data_c["BN_sem"])
    bg_m, bg_s = np.array(data_c["BG_mean"]), np.array(data_c["BG_sem"])
    p_raw = np.array(data_c["p_raw"])

    bands = [
        (0.0, 1.0, "#EAECEF", "S1/S2"),
        (3.0, 4.0, COL["CueShade"], "In-cue"),
        (4.0, 6.0, COL["MidShade"], "Mid delay"),
        (6.0, 7.0, "#F5EFE6", "In-resp"),
        (9.0, 10.0, "#EAECEF", "T1/T2"),
    ]
    for x0, x1, fc, lbl in bands:
        ax.axvspan(x0, x1, color=fc, alpha=0.80, zorder=0)
        ax.text(0.5 * (x0 + x1), 0.968, lbl, ha="center", va="top",
                fontsize=5.75, color="#334155", fontweight="bold")

    ax.axhline(0.50, color="#8D99AE", ls="--", lw=0.75, zorder=1)

    ax.fill_between(t, bb_m - bb_s, bb_m + bb_s, color=COL["Blank"], alpha=0.11, lw=0, zorder=2)
    ax.fill_between(t, bn_m - bn_s, bn_m + bn_s, color=COL["No-Go"], alpha=0.18, lw=0, zorder=3)
    ax.fill_between(t, bg_m - bg_s, bg_m + bg_s, color=COL["Go"], alpha=0.18, lw=0, zorder=3)

    ax.plot(t, bb_m, color=COL["Blank"], ls="--", lw=1.25, label="Blank → Blank (BB)", zorder=4)
    ax.plot(t, bn_m, color=COL["No-Go"], ls="-", lw=1.65, label="Blank → No-Go (BN)", zorder=5)
    ax.plot(t, bg_m, color=COL["Go"], ls="-", lw=1.65, label="Blank → Go (BG)", zorder=5)

    # Predefined-window primary inference bars (clear of legend)
    win_bars = [
        (3.05, 3.95, "in_samp", 0.900, COL["Go"]),
        (4.05, 5.95, "mid", 0.900, COL["No-Go"]),
        (6.05, 6.95, "in_resp", 0.900, "#8C5A2B"),
        (7.05, 8.95, "late79", 0.900, "#64748B"),
    ]
    for x0, x1, ep_key, ybar, col in win_bars:
        st_ep = data_d_olf6["per_epoch"][ep_key]
        diff_v = st_ep["BN_minus_BG"]["mean"]
        p_v = st_ep["test"]["p"]
        pos_v = st_ep["test"]["pos"]
        ax.plot([x0, x1], [ybar, ybar], color=col, lw=1.35, zorder=6)
        ax.plot([x0, x0], [ybar - 0.011, ybar], color=col, lw=0.9, zorder=6)
        ax.plot([x1, x1], [ybar - 0.011, ybar], color=col, lw=0.9, zorder=6)
        if ep_key == "late79":
            lbl = f"Δ={diff_v:+.3f}\np={fmt_p(p_v)}"
        else:
            lbl = f"Δ={diff_v:+.3f} ({pos_v}/9)\np={fmt_p(p_v)}"
        ax.text(0.5 * (x0 + x1), ybar - 0.015, lbl, ha="center", va="top",
                fontsize=5.35, color=col, fontweight="bold" if p_v < 0.05 else "normal")

    # Descriptive 250 ms nominal p < 0.05 tick markers along dedicated bottom track (clear of BG SEM at -0.875 s)
    sig_mask = p_raw < 0.05
    ax.scatter(t[sig_mask], np.full(np.sum(sig_mask), 0.432), s=13, marker="o",
               facecolor="#FFFFFF", edgecolor="#222222", lw=0.75, zorder=6)
    ax.text(0.10, 0.432, "○ Nominal p < 0.05 (250 ms)\n   44-bin min BH q = 0.0573 (descriptive)",
            ha="left", va="center", fontsize=5.15, color="#475569", style="italic", linespacing=1.18)

    ax.set_xlim(-1.05, 10.05)
    ax.set_ylim(0.405, 0.985)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xticks(np.arange(-1, 11, 1))
    ax.set_xlabel("Time from outer sample onset (s)")
    ax.set_ylabel("Olf6 ROC-AUC")
    ax.set_title("Olf6 transfer trajectory (250 ms descriptive; window-averaged decoders above; 22 sess, N = 9)",
                 fontsize=6.95, fontweight="bold", loc="left", pad=15)
    # Place legend cleanly in the header strip above plot right side (zero overlap with bars!)
    ax.legend(loc="lower right", bbox_to_anchor=(1.00, 1.005), frameon=False, ncol=3,
              handlelength=1.7, columnspacing=0.95, borderaxespad=0.0, fontsize=5.85)


# =============================================================================
# Panel d: Olf6 & Olf5 (minus PIR) Paired Mouse BN vs BG
# =============================================================================
def draw_panel_d(fig, gs_slot, data_d):
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.14)
    ep_order = data_d["epochs"]
    ep_short = ["In-cue\n(3-4)", "Mid\n(4-6)", "In-resp\n(6-7)", "Late\n(7-9)"]
    pool_specs = [
        ("olf6", "Olf6 (3,521 units, 22 sess)", True),
        ("olf5", "Olf5 minus PIR (2,810 units, 22 sess)", False),
    ]

    for idx, (pkey, title, is_left) in enumerate(pool_specs):
        ax = fig.add_subplot(sub[0, idx])
        style_ax(ax, grid_y=True)
        if is_left:
            add_panel_label(ax, "d", dx=-0.16, dy=1.09)

        ax.axhline(0.50, color="#8D99AE", ls="--", lw=0.75, zorder=1)
        pdata = data_d["pools"][pkey]["per_epoch"]

        x_centers = np.arange(len(ep_order))
        dx = 0.17

        for i, ep in enumerate(ep_order):
            ep_d = pdata[ep]
            bn_m_arr = np.array(ep_d["mouse_BN"])
            bg_m_arr = np.array(ep_d["mouse_BG"])
            x_bn = x_centers[i] - dx
            x_bg = x_centers[i] + dx

            for bni, bgi in zip(bn_m_arr, bg_m_arr):
                ax.plot([x_bn, x_bg], [bni, bgi], color=COL["GrayLine"], lw=0.65, alpha=0.85, zorder=2)
            ax.scatter(np.full_like(bn_m_arr, x_bn), bn_m_arr, s=11, color=COL["No-Go"],
                       alpha=0.55, edgecolors="none", zorder=3)
            ax.scatter(np.full_like(bg_m_arr, x_bg), bg_m_arr, s=11, color=COL["Go"],
                       alpha=0.55, edgecolors="none", zorder=3)

            ax.errorbar(x_bn, ep_d["BN"]["mean"], yerr=ep_d["BN"]["sem"],
                        fmt="o", ms=4.4, color=COL["No-Go"], mfc=COL["No-Go"], mec="#111111", mew=0.6,
                        ecolor="#111111", elinewidth=0.9, capsize=2.0, zorder=5,
                        label="BN (No-Go)" if (i == 0 and is_left) else None)
            ax.errorbar(x_bg, ep_d["BG"]["mean"], yerr=ep_d["BG"]["sem"],
                        fmt="o", ms=4.4, color=COL["Go"], mfc=COL["Go"], mec="#111111", mew=0.6,
                        ecolor="#111111", elinewidth=0.9, capsize=2.0, zorder=5,
                        label="BG (Go)" if (i == 0 and is_left) else None)

            p_v = ep_d["test"]["p"]
            pos_v = ep_d["test"]["pos"]
            y_top = max(float(np.max(bn_m_arr)), float(np.max(bg_m_arr))) + 0.018
            ax.plot([x_bn, x_bn, x_bg, x_bg], [y_top, y_top + 0.012, y_top + 0.012, y_top],
                    color="#333333", lw=0.65, zorder=6)
            ax.text(x_centers[i], y_top + 0.017, f"p={fmt_p(p_v)}\n({pos_v}/9)",
                    ha="center", va="bottom", fontsize=5.10,
                    color="#111111" if p_v < 0.05 else "#64748B",
                    fontweight="bold" if p_v < 0.05 else "normal")

        ax.set_xticks(x_centers)
        ax.set_xticklabels(ep_short, fontsize=5.85)
        ax.set_xlim(-0.52, 3.52)
        ax.set_ylim(0.34, 1.115)
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_title(title, fontsize=6.6, fontweight="bold", loc="left", pad=14)
        if is_left:
            ax.set_ylabel("Cross-condition ROC-AUC")
            ax.legend(loc="lower left", bbox_to_anchor=(0.00, 1.005), frameon=False, ncol=2,
                      handletextpad=0.28, columnspacing=0.9, borderaxespad=0.0, fontsize=5.65)
        else:
            ax.set_yticklabels([])


# =============================================================================
# Panel e: Strict Train+Test 0-6 s bit-0 No-Lick Control (19 Olf6 sess, N=7)
# =============================================================================
def draw_panel_e(fig, gs_slot, data_e):
    ax = fig.add_subplot(gs_slot)
    style_ax(ax, grid_y=True)
    add_panel_label(ax, "e", dx=-0.16, dy=1.09)

    ax.axhline(0.0, color="#8D99AE", ls="--", lw=0.75, zorder=1)
    # Visual boundary separating epochs covered by 0-6 s filter from In-resp (6-7 s)
    ax.axvline(1.50, color="#94A3B8", ls=":", lw=0.80, zorder=1)
    ax.axvspan(1.50, 2.54, color="#F6F3EE", alpha=0.65, zorder=0)
    ax.text(0.50, 0.344, "Within 0–6 s filter", ha="center", va="top",
            fontsize=4.95, color="#1D5B79", style="italic")
    ax.text(2.02, 0.344, "Outside\n0–6 s filter", ha="center", va="top",
            fontsize=4.85, color="#7C5E3B", style="italic")

    ep_order = data_e["epochs"]
    ep_short = ["In-cue\n(3-4)", "Mid\n(4-6)", "In-resp\n(6-7)"]
    x_centers = np.arange(len(ep_order))
    dx = 0.18

    u_mod = data_e["modes"]["unfiltered_same_sessions"]
    s_mod = data_e["modes"]["strict_nolic_0_6s"]

    for i, ep in enumerate(ep_order):
        u_arr = np.array(u_mod[ep]["mouse_diff"])
        s_arr = np.array(s_mod[ep]["mouse_diff"])
        x_u = x_centers[i] - dx
        x_s = x_centers[i] + dx

        for ui, si in zip(u_arr, s_arr):
            ax.plot([x_u, x_s], [ui, si], color=COL["GrayLine"], lw=0.7, alpha=0.9, zorder=2)

        ax.scatter(np.full_like(u_arr, x_u), u_arr, s=12.5, color=COL["Unfilt"], alpha=0.60, edgecolors="none", zorder=3)
        ax.scatter(np.full_like(s_arr, x_s), s_arr, s=12.5, color=COL["Strict"], alpha=0.65, edgecolors="none", zorder=3)

        ax.errorbar(x_u, u_mod[ep]["BN_minus_BG"]["mean"], yerr=u_mod[ep]["BN_minus_BG"]["sem"],
                    fmt="s", ms=4.4, color=COL["Unfilt"], mfc="#FFFFFF", mec=COL["Unfilt"], mew=1.1,
                    ecolor=COL["Unfilt"], elinewidth=0.92, capsize=2.0, zorder=5,
                    label="Unfiltered (same 7 mice)" if i == 0 else None)
        ax.errorbar(x_s, s_mod[ep]["BN_minus_BG"]["mean"], yerr=s_mod[ep]["BN_minus_BG"]["sem"],
                    fmt="o", ms=4.7, color=COL["Strict"], mfc=COL["Strict"], mec="#111111", mew=0.55,
                    ecolor="#111111", elinewidth=0.92, capsize=2.0, zorder=5,
                    label="Strict no-lick 0–6 s (train & test)" if i == 0 else None)

        pu = u_mod[ep]["test_BN_minus_BG"]["p"]
        ps = s_mod[ep]["test_BN_minus_BG"]["p"]
        pos_s = s_mod[ep]["test_BN_minus_BG"]["pos"]
        y_top = max(float(np.max(u_arr)), float(np.max(s_arr))) + 0.018
        ax.text(x_u - 0.02, y_top, f"p={fmt_p(pu)}", ha="center", va="bottom",
                fontsize=4.95, color=COL["Unfilt"])
        ax.text(x_s + 0.04, y_top + 0.025, f"p={fmt_p(ps)}\n({pos_s}/7)", ha="center", va="bottom",
                fontsize=4.95, color=COL["Strict"], fontweight="bold" if ps < 0.05 else "normal")

    ax.set_xticks(x_centers)
    ax.set_xticklabels(ep_short, fontsize=5.85)
    ax.set_xlim(-0.54, 2.54)
    ax.set_ylim(-0.085, 0.355)
    ax.set_ylabel("Transfer gap (BN − BG)")
    ax.set_title("Strict 0–6 s bit-0 no-lick control\n(19 Olf6 sess, N = 7; 62/4,296 dropped)",
                 fontsize=6.45, fontweight="bold", loc="left", pad=5)
    ax.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="none",
              framealpha=0.90, handletextpad=0.35, fontsize=5.4)


def main():
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    # 180 mm x 214 mm (Nature / Communications Biology double-column full width)
    fig = plt.figure(figsize=(180 / 25.4, 214 / 25.4), dpi=300)
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.00, 1.00, 1.08],
        left=0.068, right=0.985, top=0.952, bottom=0.046,
        hspace=0.52,
    )

    row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.44, 0.56], wspace=0.22)
    draw_panel_a(fig, row1[0, 0])
    draw_panel_b(fig, row1[0, 1], cache["panel_b"])

    draw_panel_c(fig, outer[1], cache["panel_c"], cache["panel_d"]["pools"]["olf6"])

    row3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[0.62, 0.38], wspace=0.22)
    draw_panel_d(fig, row3[0, 0], cache["panel_d"])
    draw_panel_e(fig, row3[0, 1], cache["panel_e"])

    class _PdfPtTzWorkaround(tzinfo):
        """Work around matplotlib backend_pdf._datetime_to_pdf sign/seconds bug so PDF emits -08'00'/-07'00'."""
        def __init__(self, west_seconds: int):
            self._off = timedelta(seconds=west_seconds)

        def utcoffset(self, dt):
            return self._off

        def dst(self, dt):
            return timedelta(0)

        def tzname(self, dt):
            return "PT"

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    west_sec = int(round(-now_pt.utcoffset().total_seconds()))
    pdf_dt = now_pt.replace(tzinfo=_PdfPtTzWorkaround(west_sec))
    svg_iso = now_pt.isoformat(timespec="seconds")

    out_png = BASE_DIR / "Figure2_Main.png"
    out_pdf = BASE_DIR / "Figure2_Main.pdf"
    out_svg = BASE_DIR / "Figure2_Main.svg"
    fig.savefig(out_png, dpi=600)
    fig.savefig(out_pdf, metadata={"CreationDate": pdf_dt})
    fig.savefig(out_svg, metadata={"Date": svg_iso})
    plt.close(fig)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for src in (out_png, out_pdf, out_svg):
        shutil.copy2(src, FIG_DIR / src.name)
    print(f"Rendered & synced Fig. 2 v3.3 outputs ({svg_iso}, zero warnings expected):")
    for p in (out_png, out_pdf, out_svg):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
