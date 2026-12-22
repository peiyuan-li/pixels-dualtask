"""
Figure 4 Publication-Grade Vector Renderer (Communications Biology, v3.2 Post-Audit Revision, 2026-12-18 PT)
Reads ONLY frozen cache:
  D:\\Data\\结题项目\\DualTask_Final_Analysis_20261217\\analysis_fig4_20261218\\step2_final_figures\\fig4_plot_cache.json

Visual & statistical upgrades implemented from independent audit (audit/Fig4_review_20261218_v1):
  1. Canvas expanded to 180 mm x 214 mm (within <=230 mm SOP); verbose footnotes & TT full name moved
     to Legend so typography rises cleanly across all panels (titles 7.8-8.0 pt, axes 7.6 pt, ticks 6.4-6.8 pt,
     cell/table numbers 5.6-6.0 pt).
  2. Panel a: mid (circle) and late79 (diamond) vertically dodged within each region row (zero overlap in
     RHP/ACB/CP/VENT/AI/etc.); N, p (mid), and p (late) separated into explicit aligned columns; sort key stated.
  3. Panel b: diverging color scale widened to [-0.20, +0.20] so MSC (+0.195) does not saturate; nominal
     p < 0.05 boxes refined to subtle thin borders (lw=0.65) with explicit nominal/BH scope; sort key stated.
  4. Panel c: Blank and Dual scatter panels share a COMMON y-axis (-0.011 to +0.065) for direct visual
     comparison of amplitude and anatomical correlation; y-axis labeled 'Cross-block signal power (per unit)';
     sensitivity excl. AON (n=20) reported cleanly.
  5. Panel d: pre-match full-Olf6 Blank AUC difference (+0.159, p=0.0039) & median m* = 4 u annotated on left;
     right panel renames 'inter' -> 'Δ cue gap' with explicit 95% CI [-0.027, +0.057] and p = 0.359, while
     de-emphasizing secondary within-group p vs 0 values.
"""
from decimal import Decimal, ROUND_HALF_UP
import json
import os
import shutil
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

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
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "font.size": 7.4,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 5.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

COL = {
    "Olf6": "#2A6F68",
    "PIR": "#C88A2E",
    "Other": "#8D99AE",
    "Mid": "#2A6F68",
    "Late": "#3B8EA5",
    "Blank": "#2F3E4E",
    "Go": "#C84B31",
    "GrayLine": "#B8C0CC",
}

DIV_CMAP = LinearSegmentedColormap.from_list(
    "schemeA_div", ["#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#C84B31"]
)

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", r"D:\Data\结题项目\DualTask_Final_Analysis_20261217"))
BASE_DIR = OUT_ROOT / "analysis_fig4_20261218" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
CACHE_PATH = BASE_DIR / "fig4_plot_cache.json"


def style_ax(ax, grid_y=False, grid_x=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, linestyle=":", linewidth=0.45, color="#D5DCE4", alpha=0.85)
        ax.set_axisbelow(True)
    if grid_x:
        ax.xaxis.grid(True, linestyle=":", linewidth=0.45, color="#D5DCE4", alpha=0.85)
        ax.set_axisbelow(True)


def add_panel_label(ax, label, dx=-0.16, dy=1.03):
    ax.text(dx, dy, label, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="bottom", ha="left", color="#111111")


def fmt_p(p):
    if p < 0.001:
        return f"{p:.2e}"
    if p < 0.1:
        return str(Decimal(str(p)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    return str(Decimal(str(p)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def fmt_p4(p):
    return str(Decimal(str(p)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


# =============================================================================
# Row 1 Left — Panel a: 27-Region Dodged Readout Plot + Aligned N / p_mid / p_late
# =============================================================================
def draw_panel_a(fig, gs_slot, data_a):
    ax = fig.add_subplot(gs_slot)
    style_ax(ax, grid_x=True)
    add_panel_label(ax, "a", dx=-0.16, dy=1.028)

    rows = data_a["rows"]
    n_reg = len(rows)
    ys = np.arange(n_reg)[::-1].astype(float)

    # Subtle alternating row bands across data + aligned right columns
    for idx, y in enumerate(ys):
        if idx % 2 == 0:
            ax.axhspan(y - 0.48, y + 0.48, color="#F8FAFC", zorder=0)

    ax.axvline(0.50, color="#8D99AE", ls="--", lw=0.75, zorder=1)
    # Separator between data region and aligned N / nominal p table
    ax.axvline(0.718, color="#CBD5E1", ls="-", lw=0.6, zorder=1)

    dy = 0.22  # Vertical dodge cleanly separating mid (top) and late79 (bottom) with zero touch
    x_N = 0.742
    x_pm = 0.808
    x_pl = 0.888

    # Column headers aligned cleanly above top row
    y_hdr = n_reg - 0.15
    ax.text(x_N, y_hdr, "N", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#334155")
    ax.text(x_pm, y_hdr, "p (mid)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=COL["Mid"])
    ax.text(x_pl, y_hdr, "p (late)", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=COL["Late"])

    for y, r in zip(ys, rows):
        # Light horizontal baseline guide within row
        ax.plot([0.45, 0.712], [y, y], color="#E2E8F0", lw=0.35, zorder=1)

        mid_sig = r["mid_p"] < 0.05
        late_sig = r["late_p"] < 0.05

        # Mid (4-6 s): upper sub-row, circle
        ax.scatter([r["mid_BD"]], [y + dy], s=14.5, marker="o",
                   facecolor=COL["Mid"] if mid_sig else "#FFFFFF",
                   edgecolor=COL["Mid"], lw=0.85, zorder=4)
        # Late (7-9 s): lower sub-row, diamond
        ax.scatter([r["late_BD"]], [y - dy], s=13.5, marker="D",
                   facecolor=COL["Late"] if late_sig else "#FFFFFF",
                   edgecolor=COL["Late"], lw=0.8, zorder=5)

        # Aligned N, nominal p (mid), nominal p (late)
        ax.text(x_N, y, f"{r['N']}", ha="center", va="center", fontsize=5.6, color="#334155")
        if mid_sig:
            ax.text(x_pm, y, fmt_p4(r["mid_p"]), ha="center", va="center",
                    fontsize=5.55, color=COL["Mid"], fontweight="bold")
        else:
            ax.text(x_pm, y, "–", ha="center", va="center", fontsize=5.55, color="#CBD5E1")

        if late_sig:
            ax.text(x_pl, y, fmt_p4(r["late_p"]), ha="center", va="center",
                    fontsize=5.55, color=COL["Late"], fontweight="bold")
        else:
            ax.text(x_pl, y, "–", ha="center", va="center", fontsize=5.55, color="#CBD5E1")

    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=6.1)
    for tick_lbl, r in zip(ax.get_yticklabels(), rows):
        if r["group"] == "PIR":
            tick_lbl.set_color(COL["PIR"])
            tick_lbl.set_fontweight("bold")
        elif r["group"] == "Olf6":
            tick_lbl.set_color(COL["Olf6"])
            tick_lbl.set_fontweight("bold")
        else:
            tick_lbl.set_color("#334155")

    ax.set_xlim(0.45, 0.935)
    ax.set_xticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.set_ylim(-0.75, n_reg + 0.55)
    # Center x-label under the actual data range [0.45..0.70]
    ax.set_xlabel("Cross-condition readout (BD ROC-AUC)", fontsize=7.4, labelpad=3)
    ax.xaxis.set_label_coords(0.28, -0.055)
    ax.set_title("Regional BD readout (sorted by mid, ≥4 mice)",
                 fontsize=7.6, fontweight="bold", loc="left", pad=6)

    # Compact legend kept strictly inside data area (left of x = 0.718 separator)
    h_m1 = ax.scatter([], [], s=19, marker="o", facecolor=COL["Mid"], edgecolor=COL["Mid"], lw=0.95, label="Mid 4–6 s, p<0.05")
    h_m0 = ax.scatter([], [], s=19, marker="o", facecolor="#FFFFFF", edgecolor=COL["Mid"], lw=0.95, label="Mid, p≥0.05")
    h_l1 = ax.scatter([], [], s=17, marker="D", facecolor=COL["Late"], edgecolor=COL["Late"], lw=0.85, label="Late 7–9 s, p<0.05")
    h_l0 = ax.scatter([], [], s=17, marker="D", facecolor="#FFFFFF", edgecolor=COL["Late"], lw=0.85, label="Late, p≥0.05")
    ax.legend(handles=[h_m1, h_m0, h_l1, h_l0], loc="lower left", bbox_to_anchor=(0.195, 0.010),
              frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.96,
              handletextpad=0.18, borderpad=0.28, labelspacing=0.26, fontsize=5.25)

    ax.text(0.0, -0.098,
            "Nominal p shown (–: p ≥ 0.05); 54-test BH min q = 0.0844 (none q < 0.05)",
            transform=ax.transAxes, fontsize=5.55, color="#475569", style="italic", ha="left", va="top")


# =============================================================================
# Row 1 Right — Panel b: 24-Region x 4-Column Unified Dual-Metric Heatmap
# =============================================================================
def draw_panel_b(fig, gs_slot, data_b):
    ax = fig.add_subplot(gs_slot)
    add_panel_label(ax, "b", dx=-0.22, dy=1.028)

    rows = data_b["rows"]
    n_reg = len(rows)
    mat = np.zeros((n_reg, 4))
    pmat = np.ones((n_reg, 4))

    for i, r in enumerate(rows):
        mat[i, 0] = r["ins_rotG"]; pmat[i, 0] = r["ins_p_rotG"]
        mat[i, 1] = r["ins_I"];    pmat[i, 1] = r["ins_p_I"]
        mat[i, 2] = r["inr_rotG"]; pmat[i, 2] = r["inr_p_rotG"]
        mat[i, 3] = r["inr_I"];    pmat[i, 3] = r["inr_p_I"]

    # Symmetrical scale [-0.20, +0.20] prevents saturation of MSC (+0.195)
    im = ax.imshow(mat, cmap=DIV_CMAP, vmin=-0.20, vmax=0.20, aspect="auto")

    for i in range(n_reg):
        for j in range(4):
            val = mat[i, j]
            pv = pmat[i, j]
            txt_col = "#FFFFFF" if abs(val) > 0.145 else "#111111"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center",
                    fontsize=5.65, color=txt_col, fontweight="normal")
            if pv < 0.05:
                # Subtle thin frame so nominal significance does not overpower effect distribution
                rect = patches.Rectangle((j - 0.47, i - 0.45), 0.94, 0.90,
                                         fill=False, edgecolor="#1E293B", linewidth=0.65, zorder=5)
                ax.add_patch(rect)

    # Vertical divider between In-cue (3-4 s) and In-resp (6-7 s)
    ax.axvline(1.5, color="#334155", lw=0.95, zorder=6)

    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["3–4 s\nGG−BG", "3–4 s\nI", "6–7 s\nGG−BG", "6–7 s\nI"], fontsize=6.4)
    ax.set_yticks(np.arange(n_reg))
    ax.set_yticklabels([f"{r['label']} ({r['N']})" for r in rows], fontsize=6.1)
    for tick_lbl, r in zip(ax.get_yticklabels(), rows):
        if r["group"] == "PIR":
            tick_lbl.set_color(COL["PIR"])
            tick_lbl.set_fontweight("bold")
        elif r["group"] == "Olf6":
            tick_lbl.set_color(COL["Olf6"])
            tick_lbl.set_fontweight("bold")
        else:
            tick_lbl.set_color("#334155")

    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_linewidth(0.55)
        sp.set_color("#94A3B8")
    ax.set_title("Within-condition gain & I (sorted by mean I, ≥5 mice)",
                 fontsize=7.45, fontweight="bold", loc="left", pad=6)

    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.03, shrink=0.56)
    cbar.set_label("ΔROC-AUC", fontsize=6.5, labelpad=2.0)
    cbar.ax.tick_params(labelsize=6.0, length=2.2, pad=1.5)
    cbar.set_ticks([-0.20, -0.10, 0.0, 0.10, 0.20])
    cbar.set_ticklabels(["−0.20", "−0.10", "0", "+0.10", "+0.20"])

    ax.text(0.0, -0.092,
            "Thin box: nominal p < 0.05 (AI 0.0195/0.0195/0.0273; PIR 0.0273/0.0195;\n"
            "EPd 0.0391; SS 0.0391). 48-test BH min q = 0.3125 (GG−BG), 0.4375 (I)",
            transform=ax.transAxes, fontsize=5.3, color="#475569", style="italic",
            ha="left", va="top", linespacing=1.22)


# =============================================================================
# Row 2 Left — Panel c: 21-Region log10(AON Density) vs Cross-Block Signal (COMMON Y-AXIS)
# =============================================================================
def draw_panel_c(fig, gs_slot, data_c):
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.11)
    rows = data_c["rows"]
    x_log = np.array([r["log10_aon"] for r in rows], float)
    x_line = np.linspace(x_log.min() - 0.15, x_log.max() + 0.15, 50)
    sens_ex = data_c["sensitivity"]["exclude_AON"]

    # Non-overlapping label offsets tuned for shared y-axis [-0.0115, 0.0685]
    lbl_pos_B = {
        "AON": (-0.20, -0.0055, "right"),
        "PIR": (-0.36,  0.0045, "right"),
        "EPd": ( 0.22,  0.0055, "left"),
        "ORB": (-0.36,  0.0080, "right"),
        "DP":  ( 0.62,  0.0008, "left"),
        "TT":  ( 0.14, -0.0085, "left"),
        "AI":  (-0.42,  0.0010, "right"),
        "MO":  (-0.20,  0.0095, "right"),
        "HIP": ( 0.22, -0.0045, "left"),
        "VIS": ( 0.22, -0.0040, "left"),
        "AUD": ( 0.18,  0.0055, "left"),
    }
    lbl_pos_D = {
        "AON": (-0.24,  0.0075, "right"),
        "PIR": (-0.34,  0.0070, "right"),
        "EPd": ( 0.22,  0.0065, "left"),
        "ORB": (-0.36,  0.0095, "right"),
        "DP":  ( 0.22, -0.0125, "left"),
        "TT":  ( 0.18, -0.0080, "left"),
        "AI":  (-0.45,  0.0055, "right"),
        "MO":  (-0.20,  0.0095, "right"),
        "HIP": ( 0.22, -0.0045, "left"),
        "VIS": ( 0.22, -0.0055, "left"),
        "AUD": ( 0.18,  0.0065, "left"),
    }

    specs = [
        (0, "B", "Blank (4–6 s)", True, lbl_pos_B, sens_ex["rho_B"], sens_ex["p_B"]),
        (1, "D", "Dual-task (4–6 s)", False, lbl_pos_D, sens_ex["rho_D"], sens_ex["p_D"]),
    ]
    ax_left = None
    for idx, col_key, title, is_left, lbl_map, rho_ex, p_ex in specs:
        ax = fig.add_subplot(sub[0, idx], sharey=ax_left if not is_left else None)
        if is_left:
            ax_left = ax
            add_panel_label(ax, "c", dx=-0.26, dy=1.055)
        style_ax(ax, grid_y=True)

        corr = data_c["correlations"][col_key]
        ax.axhline(0.0, color="#CBD5E1", ls="--", lw=0.7, zorder=1)
        ax.plot(x_line, corr["log10_slope"] * x_line + corr["log10_intercept"],
                color="#475569", ls="--", lw=0.95, alpha=0.8, zorder=2)

        for r in rows:
            c_pt = COL["PIR"] if r["group"] == "PIR" else (COL["Olf6"] if r["group"] == "Olf6" else COL["Other"])
            ec = "#111111" if r["group"] in ("PIR", "Olf6") else "#475569"
            sz = 28 if r["group"] in ("PIR", "Olf6") else 20
            ax.scatter([r["log10_aon"]], [r[col_key]], s=sz, color=c_pt, edgecolor=ec, lw=0.55, zorder=4)

            if r["region"] in lbl_map:
                dx_o, dy_o, ha = lbl_map[r["region"]]
                ax.annotate(
                    r["region"],
                    xy=(r["log10_aon"], r[col_key]),
                    xytext=(r["log10_aon"] + dx_o, r[col_key] + dy_o),
                    ha=ha, va="center", fontsize=5.45,
                    color=c_pt if r["group"] != "Other" else "#334155",
                    fontweight="bold" if r["group"] != "Other" else "normal",
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.45, shrinkA=1, shrinkB=2.5),
                    zorder=6,
                )

        wb = dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.88, pad=1.0)
        p_txt = f"p = {corr['p']:.2e}" if corr["p"] < 1e-4 else f"p = {corr['p']:.5f}"
        ax.text(0.03, 0.97,
                f"ρ = {corr['rho']:+.3f}, {p_txt}\n"
                f"excl. AON (n=20): ρ = {rho_ex:+.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.65,
                color="#111111", fontweight="bold", bbox=wb, zorder=7)

        if is_left:
            h1 = ax.scatter([], [], s=24, color=COL["PIR"], edgecolor="#111111", lw=0.5, label="PIR")
            h2 = ax.scatter([], [], s=24, color=COL["Olf6"], edgecolor="#111111", lw=0.5, label="Other Olf6")
            h3 = ax.scatter([], [], s=19, color=COL["Other"], edgecolor="#475569", lw=0.5, label="Other (15)")
            ax.legend(handles=[h1, h2, h3], loc="upper left", bbox_to_anchor=(0.01, 0.78),
                      frameon=True, facecolor="#FFFFFF", edgecolor="none", framealpha=0.88,
                      handletextpad=0.25, labelspacing=0.28, fontsize=5.6)
            ax.set_ylabel("Cross-block signal power (per unit)", fontsize=7.5)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            c_bd = data_c["correlations"]["B_minus_D"]
            c_ov = data_c["correlations"]["overlap"]
            ax.text(0.03, 0.77,
                    f"B−D: ρ = {c_bd['rho']:+.3f} (p = {c_bd['p']:.4f})\n"
                    f"Cross-dot: ρ = {c_ov['rho']:+.3f} (p = {c_ov['p']:.4f})",
                    transform=ax.transAxes, ha="left", va="top", fontsize=5.45,
                    color="#334155", bbox=wb, zorder=7)

        ax.set_xlim(-5.95, 0.15)
        ax.set_xticks([-5, -3, -1])
        ax.set_xticklabels([r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$"], fontsize=6.5)
        ax.set_ylim(-0.0115, 0.0685)
        ax.set_yticks([0.00, 0.02, 0.04, 0.06])
        ax.set_xlabel("Allen AON projection density", fontsize=7.3)
        ax.set_title(title, fontsize=7.5, fontweight="bold", loc="left", pad=5)


# =============================================================================
# Row 2 Right — Panel d: Strict Independent 2-Fold Baseline Matching (mid 4-6 s)
# =============================================================================
def draw_panel_d(fig, gs_slot, data_d):
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.40)
    mv = data_d["mouse_values"]
    met = data_d["metrics"]
    sa = data_d["subsample_audit"]

    # --- d1: Held-out Blank AUC match check ---
    ax1 = fig.add_subplot(sub[0, 0])
    style_ax(ax1, grid_y=True)
    add_panel_label(ax1, "d", dx=-0.34, dy=1.055)

    ax1.axhline(0.50, color="#8D99AE", ls="--", lw=0.75, zorder=1)
    y_ol = np.array(mv["ev_B_olf"], float)
    y_ot = np.array(mv["ev_B_other"], float)

    for a, b in zip(y_ol, y_ot):
        ax1.plot([0, 1], [a, b], color=COL["GrayLine"], lw=0.8, alpha=0.88, zorder=2)
    ax1.scatter(np.zeros_like(y_ol), y_ol, s=17, color=COL["Olf6"], alpha=0.62, edgecolors="none", zorder=3)
    ax1.scatter(np.ones_like(y_ot), y_ot, s=17, color=COL["Other"], alpha=0.78, edgecolors="none", zorder=3)

    ax1.errorbar(0, met["ev_B_olf"]["summary"]["mean"], yerr=met["ev_B_olf"]["summary"]["sem"],
                 fmt="o", ms=5.3, color=COL["Olf6"], mfc=COL["Olf6"], mec="#111111", mew=0.65,
                 ecolor="#111111", elinewidth=1.0, capsize=2.4, zorder=5)
    ax1.errorbar(1, met["ev_B_other"]["summary"]["mean"], yerr=met["ev_B_other"]["summary"]["sem"],
                 fmt="s", ms=5.0, color=COL["Other"], mfc=COL["Other"], mec="#111111", mew=0.65,
                 ecolor="#111111", elinewidth=1.0, capsize=2.4, zorder=5)

    y_br = max(float(y_ol.max()), float(y_ot.max())) + 0.016
    ax1.plot([0, 0, 1, 1], [y_br, y_br + 0.012, y_br + 0.012, y_br], color="#222222", lw=0.75, zorder=6)
    ax1.text(0.5, y_br + 0.017,
             f"Δ = {met['B_diff']['summary']['mean']:+.3f}\np = {fmt_p(met['B_diff']['wilc_vs_null']['p'])}",
             ha="center", va="bottom", fontsize=5.8, color="#111111", fontweight="bold")

    # Subtle pre-match reference & median subsample size
    ax1.text(0.5, 0.483,
             f"Pre-match Δ={met['full_diff']['summary']['mean']:+.3f}\nmed. m*={int(sa['median_m_star'])} u",
             ha="center", va="top", fontsize=5.2, color="#475569", linespacing=1.18)

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Olf6\n(sub.)", "Other"], fontsize=6.5)
    ax1.set_xlim(-0.45, 1.45)
    ax1.set_ylim(0.435, 0.745)
    ax1.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70])
    ax1.set_ylabel("Held-out Blank AUC", fontsize=7.4)
    ax1.set_title("Blank match", fontsize=7.5, fontweight="bold", loc="left", pad=5)

    # --- d2: Matched cue gap (BN - BG) & Δ cue gap ---
    ax2 = fig.add_subplot(sub[0, 1])
    style_ax(ax2, grid_y=True)
    ax2.axhline(0.0, color="#8D99AE", ls="--", lw=0.75, zorder=1)

    c_ol = np.array(mv["cue_olf"], float)
    c_ot = np.array(mv["cue_oth"], float)
    for a, b in zip(c_ol, c_ot):
        ax2.plot([0, 1], [a, b], color=COL["GrayLine"], lw=0.8, alpha=0.88, zorder=2)
    ax2.scatter(np.zeros_like(c_ol), c_ol, s=17, color=COL["Olf6"], alpha=0.62, edgecolors="none", zorder=3)
    ax2.scatter(np.ones_like(c_ot), c_ot, s=17, color=COL["Other"], alpha=0.78, edgecolors="none", zorder=3)

    ax2.errorbar(0, met["cue_olf"]["summary"]["mean"], yerr=met["cue_olf"]["summary"]["sem"],
                 fmt="o", ms=5.3, color=COL["Olf6"], mfc=COL["Olf6"], mec="#111111", mew=0.65,
                 ecolor="#111111", elinewidth=1.0, capsize=2.4, zorder=5)
    ax2.errorbar(1, met["cue_oth"]["summary"]["mean"], yerr=met["cue_oth"]["summary"]["sem"],
                 fmt="s", ms=5.0, color=COL["Other"], mfc=COL["Other"], mec="#111111", mew=0.65,
                 ecolor="#111111", elinewidth=1.0, capsize=2.4, zorder=5)

    # Secondary within-group p vs 0 (muted)
    ax2.text(0.0, -0.095, f"p={fmt_p(met['cue_olf']['wilc_vs_null']['p'])}", ha="center", va="top",
             fontsize=5.2, color="#64748B")
    ax2.text(1.0, -0.095, f"p={fmt_p(met['cue_oth']['wilc_vs_null']['p'])}", ha="center", va="top",
             fontsize=5.2, color="#64748B")

    ci_lo, ci_hi = met["inter"]["summary"]["ci95"]
    y_br2 = max(float(c_ol.max()), float(c_ot.max())) + 0.013
    ax2.plot([0, 0, 1, 1], [y_br2, y_br2 + 0.009, y_br2 + 0.009, y_br2], color="#222222", lw=0.75, zorder=6)
    ax2.text(0.5, y_br2 + 0.014,
             f"Δ cue gap = {met['inter']['summary']['mean']:+.3f}\n"
             f"CI [{ci_lo:+.3f}, {ci_hi:+.3f}]\n"
             f"p = {fmt_p(met['inter']['wilc_vs_null']['p'])} (7/9)",
             ha="center", va="bottom", fontsize=5.55, color="#111111", fontweight="bold", linespacing=1.18)

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Olf6\n(sub.)", "Other"], fontsize=6.5)
    ax2.set_xlim(-0.45, 1.45)
    ax2.set_ylim(-0.125, 0.215)
    ax2.set_yticks([-0.10, -0.05, 0.00, 0.05, 0.10, 0.15])
    ax2.set_ylabel("Matched BN − BG", fontsize=7.4)
    ax2.set_title("Matched cue gap", fontsize=7.5, fontweight="bold", loc="left", pad=5)

    ax1.text(1.18, -0.185,
             "Mid 4–6 s only (N = 9, 21 sess / 42 folds);\ndoes not test event-epoch reorganization",
             transform=ax1.transAxes, fontsize=5.55, color="#475569", style="italic",
             ha="center", va="top", linespacing=1.2)


def main():
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    # 180 mm x 214 mm (Communications Biology double-column full width, <= 230 mm)
    fig = plt.figure(figsize=(180 / 25.4, 214 / 25.4), dpi=300)
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.54, 0.96],
        left=0.072, right=0.928, top=0.962, bottom=0.082,
        hspace=0.28,
    )

    row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.50, 0.50], wspace=0.23)
    draw_panel_a(fig, row1[0, 0], cache["panel_a"])
    draw_panel_b(fig, row1[0, 1], cache["panel_b"])

    row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.56, 0.44], wspace=0.26)
    draw_panel_c(fig, row2[0, 0], cache["panel_c"])
    draw_panel_d(fig, row2[0, 1], cache["panel_d"])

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

    out_png = BASE_DIR / "Figure4_Main.png"
    out_pdf = BASE_DIR / "Figure4_Main.pdf"
    out_svg = BASE_DIR / "Figure4_Main.svg"
    fig.savefig(out_png, dpi=600)
    fig.savefig(out_pdf, metadata={"CreationDate": pdf_dt})
    fig.savefig(out_svg, metadata={"Date": svg_iso})
    plt.close(fig)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for src in (out_png, out_pdf, out_svg):
        shutil.copy2(src, FIG_DIR / src.name)
    print(f"Rendered & synced Fig. 4 v3.3 outputs ({svg_iso}):")
    for p in (out_png, out_pdf, out_svg):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
