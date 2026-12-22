"""
Figure 3 Publication-Grade Vector Renderer (Communications Biology, v2.2 Post-Audit, 2026-12-20 PT)
Reads ONLY frozen cache:
  D:\\Data\\结题项目\\DualTask_Final_Analysis_20261217\\analysis_fig3_20261218\\step2_final_figures\\fig3_plot_cache.json

Fixes applied from Round-1 & Round-2 AllFigures/Fig. 3 audits:
  - Panel a: expanded y-axis (0.33-1.095, ticks 0.4-1.0) so all 108 within-condition mouse points sit unclipped;
    stat boxes moved to x = 2, 4, y = 0.350 (bottom-aligned) -> 0 trajectory/box intersections.
  - Panel b (left): uniform header bracket row above max individual point (M32 +0.3594), zero occlusion.
  - Panel b (right): accurate "4 population pools" wording (Olf6 & Other are disjoint, not all nested).
  - Panel c (left): added post-hoc 5-epoch Holm5 on Olf6 denCos(B,N) - denCos(B,G) above extrema (ylim -1.45 to 2.52).
  - Single-pass export + shutil.copy2 with explicit Pacific Time (America/Los_Angeles) PDF/SVG metadata.

Palette: Scheme A (Nature Editorial — Vermilion / Muted Plum / Steel Cerulean / Deep Cadet / Ochre)
Canvas: 180 mm x 208 mm, 3-row balanced budget (54 / 65 / 69 mm), Arial, pdf.fonttype=42, svg.fonttype='none'
"""
import json
import os
import shutil
from datetime import datetime, timedelta, tzinfo
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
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
    "font.size": 7.1,
    "axes.titlesize": 7.1,
    "axes.labelsize": 6.8,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.6,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

# Scheme A — Locked Independent Communications Biology Palette
COL = {
    "BG": "#C84B31",      # Blank -> Go (Vermilion Coral)
    "GG": "#7A5195",      # Go -> Go (Muted Plum)
    "BN": "#3B8EA5",      # Blank -> No-Go (Steel Cerulean)
    "NN": "#1D5B79",      # No-Go -> No-Go (Deep Cadet)
    "FixedGo": "#C88A2E", # Fixed early Blank -> Go (Ochre)
    "GrayLine": "#BCC4CF",
    "CueShade": "#F7ECEA",
    "RespShade": "#F5EFE6",
    "BaseShade": "#F1F5F9",
}

DIV_CMAP = LinearSegmentedColormap.from_list(
    "schemeA_div", ["#2166AC", "#92C5DE", "#F7F7F7", "#F4A582", "#C84B31"]
)

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))
BASE_DIR = OUT_ROOT / "analysis_fig3_20261218" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
CACHE_PATH = BASE_DIR / "fig3_plot_cache.json"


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


def style_ax(ax, grid_y=False, grid_x=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, linestyle=":", linewidth=0.45, color="#D5DCE4", alpha=0.85)
        ax.set_axisbelow(True)
    if grid_x:
        ax.xaxis.grid(True, linestyle=":", linewidth=0.45, color="#D5DCE4", alpha=0.85)
        ax.set_axisbelow(True)


def add_panel_label(ax, label, dx=-0.12, dy=1.05):
    ax.text(dx, dy, label, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            va="bottom", ha="left", color="#111111")


def fmt_p(p):
    if p < 0.1:
        return str(Decimal(f"{p:.12f}").quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    return str(Decimal(f"{p:.12f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


# =============================================================================
# Row 1 — Panel a: Two equal-width Olf6 subplots (Go: BG/GG; No-Go: BN/NN)
# =============================================================================
def draw_panel_a(fig, gs_slot, data_a):
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.09)
    epochs = data_a["epochs"]
    x = np.arange(len(epochs))
    xlabels = ["Base\n(-3..-1)", "Early\n(1–3)", "In-cue\n(3–4)", "Mid\n(4–6)", "In-resp\n(6–7)", "Late\n(7–9)"]
    mice = data_a["mice"]

    specs = [
        (0, "BG", "GG", "Blank → Go", "Go → Go", COL["BG"], COL["GG"],
         "Go test trials (Olf6: 3,521 units, 22 sess, 205 blocks, N = 9)", True),
        (1, "BN", "NN", "Blank → No-Go", "No-Go → No-Go", COL["BN"], COL["NN"],
         "No-Go test trials (Olf6)", False),
    ]

    for idx, k_cross, k_within, lbl_cross, lbl_within, c_cross, c_within, title, is_left in specs:
        ax = fig.add_subplot(sub[0, idx])
        style_ax(ax, grid_y=True)
        if is_left:
            add_panel_label(ax, "a", dx=-0.12, dy=1.05)

        ax.axvspan(1.62, 2.38, color=COL["CueShade"], alpha=0.85, zorder=0)
        ax.axvspan(3.62, 4.38, color=COL["RespShade"], alpha=0.85, zorder=0)
        ax.axhline(0.50, color="#8D99AE", ls="--", lw=0.75, zorder=1)

        for m in mice:
            ax.plot(x, data_a["mouse_trajectories"][k_within][m], color=c_within, alpha=0.14, lw=0.6, zorder=2)

        m_cr = np.array([data_a["per_epoch"][e][k_cross]["mean"] for e in epochs])
        s_cr = np.array([data_a["per_epoch"][e][k_cross]["sem"] for e in epochs])
        m_wi = np.array([data_a["per_epoch"][e][k_within]["mean"] for e in epochs])
        s_wi = np.array([data_a["per_epoch"][e][k_within]["sem"] for e in epochs])

        ax.errorbar(x - 0.06, m_cr, yerr=s_cr, color=c_cross, ls="-", lw=1.55,
                    marker="o", ms=4.1, mfc=c_cross, mec="#FFFFFF", mew=0.45,
                    capsize=2.0, elinewidth=0.9, label=lbl_cross, zorder=4)
        ax.errorbar(x + 0.06, m_wi, yerr=s_wi, color=c_within, ls="--", lw=1.45,
                    marker="s", ms=4.0, mfc="#FFFFFF", mec=c_within, mew=1.1,
                    capsize=2.0, elinewidth=0.9, label=lbl_within, zorder=5)

        wb = dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.88, pad=0.6)
        if is_left:
            # Uniform bottom band below all mouse trajectories -> 0 intersections
            for xi, x_txt, y_lo, ep in [
                (2, 2.00, 0.350, "in_samp"),
                (4, 4.00, 0.350, "in_resp"),
            ]:
                p_gt = data_a["per_epoch"][ep]["GG_vs_05"]["p"]
                p_dg = data_a["per_epoch"][ep]["rot_G_test"]["p"]
                dg = data_a["per_epoch"][ep]["rot_G"]["mean"]
                ax.text(x_txt, y_lo, f"GG>0.5: p={fmt_p(p_gt)}\nΔ={dg:+.3f}, p={fmt_p(p_dg)}",
                        ha="center", va="bottom", fontsize=4.95, color=c_within,
                        fontweight="bold" if p_dg < 0.05 else "normal", bbox=wb, zorder=7)
            ax.set_ylabel("Outer-sample ROC-AUC")
        else:
            for xi, x_txt, y_lo, ep in [
                (2, 2.00, 0.350, "in_samp"),
                (4, 4.00, 0.350, "in_resp"),
            ]:
                p_dn = data_a["per_epoch"][ep]["rot_N_test"]["p"]
                dn = data_a["per_epoch"][ep]["rot_N"]["mean"]
                ax.text(x_txt, y_lo, f"NN−BN={dn:+.3f}\np={fmt_p(p_dn)}",
                        ha="center", va="bottom", fontsize=4.95, color=c_within, bbox=wb, zorder=7)
            ax.set_yticklabels([])

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=5.75)
        ax.set_xlim(-0.48, 5.48)
        ax.set_ylim(0.33, 1.095)
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_title(title, fontsize=6.65, fontweight="bold", loc="left", pad=4)
        ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="none",
                  framealpha=0.92, handlelength=1.8, columnspacing=0.9, fontsize=5.4)


# =============================================================================
# Row 2 — Panel b1 (Olf6 paired Go gain vs No-Go gain) & Panel b2 (4x4 heatmap)
# =============================================================================
def draw_panel_b(fig, gs_slot, data_b1, data_b2):
    sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, width_ratios=[0.57, 0.43], wspace=0.25)

    # --- b1: Olf6 paired mouse Go gain vs No-Go gain ---
    ax1 = fig.add_subplot(sub[0, 0])
    style_ax(ax1, grid_y=True)
    add_panel_label(ax1, "b", dx=-0.12, dy=1.05)

    ax1.axvspan(-0.48, 0.48, color=COL["BaseShade"], alpha=0.90, zorder=0)
    ax1.axhline(0.0, color="#8D99AE", ls="--", lw=0.75, zorder=1)

    ep_list = ["base", "in_samp", "in_resp"]
    ep_lbls = ["Base control\n(-3..-1 s)", "In-cue\n(3–4 s)", "In-resp\n(6–7 s)"]
    x_pos = np.array([0.0, 1.15, 2.30])
    dx = 0.21

    for i, ep in enumerate(ep_list):
        d = data_b1["per_epoch"][ep]
        rg = np.array(d["mouse_rot_G"])
        rn = np.array(d["mouse_rot_N"])
        xg = x_pos[i] - dx
        xn = x_pos[i] + dx

        for gi, ni in zip(rg, rn):
            ax1.plot([xg, xn], [gi, ni], color=COL["GrayLine"], lw=0.7, alpha=0.88, zorder=2)
        ax1.scatter(np.full_like(rg, xg), rg, s=13, color=COL["GG"], alpha=0.58, edgecolors="none", zorder=3)
        ax1.scatter(np.full_like(rn, xn), rn, s=13, color=COL["NN"], alpha=0.58, edgecolors="none", zorder=3)

        ax1.errorbar(xg, d["rot_G"]["mean"], yerr=d["rot_G"]["sem"],
                     fmt="o", ms=4.7, color=COL["GG"], mfc=COL["GG"], mec="#111111", mew=0.6,
                     ecolor="#111111", elinewidth=0.95, capsize=2.2, zorder=5,
                     label="Go gain (Go→Go − Blank→Go)" if i == 1 else None)
        ax1.errorbar(xn, d["rot_N"]["mean"], yerr=d["rot_N"]["sem"],
                     fmt="s", ms=4.4, color=COL["NN"], mfc=COL["NN"], mec="#111111", mew=0.6,
                     ecolor="#111111", elinewidth=0.95, capsize=2.2, zorder=5,
                     label="No-Go gain (No-Go→No-Go − Blank→No-Go)" if i == 1 else None)

        # Uniform dedicated header band cleanly above all individual points (max M32 in_resp = +0.3594)
        y_top = 0.382
        ax1.plot([xg, xg, xn, xn], [y_top, y_top + 0.012, y_top + 0.012, y_top],
                 color="#222222", lw=0.7, zorder=6)
        i_val = d["I"]["mean"]
        p_m = d["I_test"]["p"]
        pos = d["I_test"]["pos"]
        if ep == "base":
            txt = f"I = {i_val:+.3f} ({pos}/9)\nmouse p = {fmt_p(p_m)}"
            col_t = "#475569"
            fw = "normal"
        else:
            p_h8 = d["perm_holm8"]
            txt = f"I = {i_val:+.3f} ({pos}/9)\nmouse p={fmt_p(p_m)}\nperm Holm8={fmt_p(p_h8)}"
            col_t = "#111111"
            fw = "bold"
        ax1.text(x_pos[i], y_top + 0.020, txt, ha="center", va="bottom",
                 fontsize=5.05, color=col_t, fontweight=fw, linespacing=1.16, zorder=7)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ep_lbls, fontsize=5.9)
    ax1.set_xlim(-0.52, 2.84)
    ax1.set_ylim(-0.255, 0.555)
    ax1.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
    ax1.set_ylabel("Within-condition gain (ΔROC-AUC)")
    ax1.set_title("Olf6 cue difference in within-condition advantage (I = Go gain − No-Go gain)",
                  fontsize=6.55, fontweight="bold", loc="left", pad=4)
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="none",
               framealpha=0.92, handletextpad=0.35, fontsize=5.25)

    # --- b2: 4 pools x 4 epochs heatmap (centered at I=0; clean colorbar inside right margin) ---
    ax2 = fig.add_subplot(sub[0, 1])
    pools = data_b2["pools"]
    epochs = data_b2["epochs"]
    mat = np.zeros((len(pools), len(epochs)))
    for r, pool in enumerate(pools):
        for c, ep in enumerate(epochs):
            mat[r, c] = data_b2["cells"][pool][ep]["I"]["mean"]

    im = ax2.imshow(mat, cmap=DIV_CMAP, vmin=-0.11, vmax=0.11, aspect="auto")

    for r, pool in enumerate(pools):
        for c, ep in enumerate(epochs):
            cell = data_b2["cells"][pool][ep]
            iv = cell["I"]["mean"]
            qv = cell["perm_q16"]
            txt_col = "#FFFFFF" if abs(iv) > 0.082 else "#111111"
            fw = "bold" if qv < 0.05 else "normal"
            ax2.text(c, r, f"{iv:+.3f}\nq={qv:.3f}", ha="center", va="center",
                     fontsize=5.25, color=txt_col, fontweight=fw, linespacing=1.18)

    for col_ev in (0, 2):
        rect = patches.Rectangle((col_ev - 0.5, -0.5), 1.0, len(pools),
                                 fill=False, edgecolor="#111111", linewidth=1.15, zorder=5)
        ax2.add_patch(rect)

    ax2.set_xticks(np.arange(len(epochs)))
    ax2.set_xticklabels(data_b2["epoch_labels"], fontsize=5.6)
    ax2.set_yticks(np.arange(len(pools)))
    ax2.set_yticklabels(data_b2["pool_labels"], fontsize=5.7)
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color("#94A3B8")
    ax2.set_title("4 population pools × 4 epochs (I & perm BH16 q)",
                  fontsize=6.35, fontweight="bold", loc="left", pad=4)

    cbar = fig.colorbar(im, ax=ax2, fraction=0.050, pad=0.03, shrink=0.88)
    cbar.set_label("I", fontsize=5.8, labelpad=1.5)
    cbar.ax.tick_params(labelsize=5.3, length=2, pad=1.5)
    cbar.set_ticks([-0.1, 0.0, 0.1])
    cbar.set_ticklabels(["−0.1", "0", "+0.1"])

    ax2.text(0.0, -0.20, "BH16 q on 4,999× perm p (post-hoc; overlapping, Olf6 & Other disjoint)",
             transform=ax2.transAxes, fontsize=4.65, color="#475569", style="italic", ha="left", va="top")


# =============================================================================
# Row 3 — Panel c (c1 + c2, left 61%) & Panel d (Forest plot, right 39%)
# =============================================================================
def draw_panel_c_and_d(fig, gs_slot, data_c1, data_c2, data_d):
    # Outer split between Panel c (left 61%) and Panel d (right 39%) with generous gap for d y-labels
    row3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, width_ratios=[0.61, 0.39], wspace=0.35)
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=row3[0, 0], width_ratios=[0.54, 0.46], wspace=0.28)

    ep5 = data_c1["epochs"]
    x5 = np.arange(len(ep5))
    ep5_lbl = ["Early\n(1–3)", "In-cue\n(3–4)", "Mid\n(4–6)", "In-resp\n(6–7)", "Late\n(7–9)"]
    mice = data_c1["mice"]
    m36_idx = mice.index("M36")
    wb = dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.85, pad=0.5)

    # --- c1: Olf6 same-epoch mouse denCos (unclipped, M36 flagged) ---
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    style_ax(ax_c1, grid_y=True)
    add_panel_label(ax_c1, "c", dx=-0.22, dy=1.05)

    ax_c1.axhline(0.0, color="#94A3B8", ls="--", lw=0.7, zorder=1)
    ax_c1.axhline(1.0, color="#CBD5E1", ls=":", lw=0.7, zorder=1)

    dx = 0.13
    bg_means_plot, bg_sems_plot = [], []
    bn_means_plot, bn_sems_plot = [], []

    for i, ep in enumerate(ep5):
        d = data_c1["per_epoch"][ep]
        bg_vals = np.array([np.nan if v is None else v for v in d["mouse_BG"]], float)
        bn_vals = np.array([np.nan if v is None else v for v in d["mouse_BN"]], float)
        both = np.isfinite(bg_vals) & np.isfinite(bn_vals)

        ax_c1.scatter(np.full(np.sum(both), i - dx), bg_vals[both], s=9, color=COL["BG"],
                      alpha=0.45, edgecolors="none", zorder=3)
        ax_c1.scatter(np.full(np.sum(both), i + dx), bn_vals[both], s=9, color=COL["BN"],
                      alpha=0.45, edgecolors="none", zorder=3)

        if ep == "in_resp" and np.isfinite(bg_vals[m36_idx]):
            ax_c1.scatter([i - dx], [bg_vals[m36_idx]], s=22, marker="^",
                          facecolor="#FFFFFF", edgecolor=COL["BG"], lw=0.95, zorder=6,
                          label="M36 BG (pN<0)")

        bg_means_plot.append(d["paired_common"]["BG"]["mean"])
        bg_sems_plot.append(d["paired_common"]["BG"]["sem"])
        bn_means_plot.append(d["paired_common"]["BN"]["mean"])
        bn_sems_plot.append(d["paired_common"]["BN"]["sem"])

    ax_c1.errorbar(x5 - dx, bg_means_plot, yerr=bg_sems_plot, color=COL["BG"], ls="-", lw=1.4,
                   marker="o", ms=3.9, mfc=COL["BG"], mec="#111111", mew=0.5,
                   capsize=1.7, elinewidth=0.85, label="Blank vs Go (paired)", zorder=5)
    ax_c1.errorbar(x5 + dx, bn_means_plot, yerr=bn_sems_plot, color=COL["BN"], ls="-", lw=1.4,
                   marker="s", ms=3.7, mfc=COL["BN"], mec="#111111", mew=0.5,
                   capsize=1.7, elinewidth=0.85, label="Blank vs No-Go", zorder=5)

    p_ins = data_c1["per_epoch"]["in_samp"]["paired_common"]["test"]["p"]
    h5_ins = data_c1["per_epoch"]["in_samp"]["paired_common"]["posthoc_holm5"]
    p_inr = data_c1["per_epoch"]["in_resp"]["paired_common"]["test"]["p"]
    h5_inr = data_c1["per_epoch"]["in_resp"]["paired_common"]["posthoc_holm5"]
    ax_c1.text(1.0, 1.88, f"p={fmt_p(p_ins)} (9/9)\nHolm5={fmt_p(h5_ins)}", ha="center", va="bottom",
               fontsize=4.55, color="#111111", fontweight="bold", bbox=wb, linespacing=1.15, zorder=7)
    ax_c1.text(3.0, 1.88, f"p={fmt_p(p_inr)} (8/8*)\nHolm5={fmt_p(h5_inr)}", ha="center", va="bottom",
               fontsize=4.55, color="#111111", fontweight="bold", bbox=wb, linespacing=1.15, zorder=7)

    ax_c1.set_xticks(x5)
    ax_c1.set_xticklabels(ep5_lbl, fontsize=5.35)
    ax_c1.set_xlim(-0.50, 4.50)
    ax_c1.set_ylim(-1.45, 2.52)
    ax_c1.set_yticks([-1.0, 0.0, 1.0, 2.0])
    ax_c1.set_ylabel("Mouse denoised cosine")
    ax_c1.set_title("Same-epoch alignment (unclipped)", fontsize=6.25, fontweight="bold", loc="left", pad=4)
    ax_c1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="none",
                 framealpha=0.88, handlelength=1.4, handletextpad=0.3, fontsize=4.85)
    ax_c1.text(0.0, -0.22, "*Excl. M36 (pN<0). Holm5: post-hoc across 5 epochs.",
               transform=ax_c1.transAxes, fontsize=4.55, color="#475569", style="italic", ha="left", va="top")

    # --- c2: Same-metric comparison: Same-epoch vs Fixed early (1-3 s) Blank -> Go AUC ---
    ax_c2 = fig.add_subplot(sub_c[0, 1])
    style_ax(ax_c2, grid_y=True)
    ax_c2.axhline(0.50, color="#8D99AE", ls="--", lw=0.75, zorder=1)

    same_bg_m = [data_c2["same_epoch"][e]["BG"]["mean"] for e in ep5]
    same_bg_s = [data_c2["same_epoch"][e]["BG"]["sem"] for e in ep5]
    fix_bg_m = [data_c2["fixed_early"][e]["BG"]["mean"] for e in ep5]
    fix_bg_s = [data_c2["fixed_early"][e]["BG"]["sem"] for e in ep5]
    fix_bn_m = [data_c2["fixed_early"][e]["BN"]["mean"] for e in ep5]

    ax_c2.plot(x5, fix_bn_m, color=COL["BN"], ls=":", lw=1.1, alpha=0.65,
               label="Fixed early → No-Go", zorder=2)
    ax_c2.errorbar(x5 - 0.06, same_bg_m, yerr=same_bg_s, color=COL["BG"], ls="-", lw=1.45,
                   marker="o", ms=3.8, mfc=COL["BG"], mec="#FFFFFF", mew=0.45,
                   capsize=1.7, elinewidth=0.85, label="Same-epoch → Go", zorder=4)
    ax_c2.errorbar(x5 + 0.06, fix_bg_m, yerr=fix_bg_s, color=COL["FixedGo"], ls="--", lw=1.35,
                   marker="D", ms=3.6, mfc="#FFFFFF", mec=COL["FixedGo"], mew=1.0,
                   capsize=1.7, elinewidth=0.85, label="Fixed early (1–3 s) → Go", zorder=5)

    p_fix67 = data_c2["fixed_early"]["in_resp"]["BN_minus_BG_test"]["p"]
    p_td1 = data_c2["template_diff_same_minus_fixed"]["Reb1"]["BG_AUC_test"]["p"]
    p_td2 = data_c2["template_diff_same_minus_fixed"]["Reb2"]["BG_AUC_test"]["p"]
    ax_c2.text(3.0, 0.452, f"Fixed 6–7 s\nBN−BG p={fmt_p(p_fix67)}", ha="center", va="bottom",
               fontsize=4.75, color="#475569", bbox=wb, zorder=6)
    ax_c2.text(2.45, 0.805, f"Same vs Fixed Δ:\nReb1 p={fmt_p(p_td1)}\nReb2 p={fmt_p(p_td2)}",
               ha="center", va="top", fontsize=4.75, color="#334155", linespacing=1.18, bbox=wb, zorder=6)

    ax_c2.set_xticks(x5)
    ax_c2.set_xticklabels(ep5_lbl, fontsize=5.35)
    ax_c2.set_xlim(-0.48, 4.48)
    ax_c2.set_ylim(0.44, 0.995)
    ax_c2.set_ylabel("Blank → Test ROC-AUC")
    ax_c2.set_title("Same-epoch vs fixed template", fontsize=6.25, fontweight="bold", loc="left", pad=4)
    ax_c2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="none",
                 framealpha=0.88, handlelength=1.5, handletextpad=0.3, fontsize=4.8)

    # --- d: Olf6 4-variant sensitivity forest plot (legend cleanly at top, zero overlap) ---
    ax_d = fig.add_subplot(row3[0, 1])
    style_ax(ax_d, grid_x=True)
    add_panel_label(ax_d, "d", dx=-0.38, dy=1.05)

    ax_d.axvline(0.0, color="#8D99AE", ls="--", lw=0.8, zorder=1)
    variants = data_d["variants"]
    y_centers = np.arange(len(variants))[::-1]
    dy = 0.16

    for idx, v in enumerate(variants):
        yc = y_centers[idx]
        for ep, offset, col, mkr, lbl in [
            ("in_samp", +dy, COL["BG"], "o", "In-cue (3–4 s)"),
            ("in_resp", -dy, COL["GG"], "s", "In-resp (6–7 s)"),
        ]:
            ed = v["epochs"][ep]
            mu = ed["I"]["mean"]
            lo, hi = ed["I"]["ci95"]
            pv = ed["I_test"]["p"]
            mv = ed["I_test"]["m"]
            ax_d.errorbar(mu, yc + offset, xerr=[[mu - lo], [hi - mu]],
                          fmt=mkr, ms=4.2, color=col, mfc=col, mec="#111111", mew=0.5,
                          ecolor=col, elinewidth=1.2, capsize=2.1, zorder=4,
                          label=lbl if idx == 0 else None)
            p_str = f"p={fmt_p(pv)}" + (f" (m={mv})" if mv < 9 else "")
            ax_d.text(hi + 0.008, yc + offset, p_str, ha="left", va="center",
                      fontsize=4.85, color=col, fontweight="bold" if pv < 0.05 else "normal")

    ax_d.set_yticks(y_centers)
    ax_d.set_yticklabels([v["label"] for v in variants], fontsize=5.3)
    ax_d.set_ylim(-0.55, len(variants) - 0.10)
    ax_d.set_xlim(-0.025, 0.305)
    ax_d.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_d.set_xlabel("Interaction I (mean ± 95% t-CI)")
    ax_d.set_title("Olf6 sensitivity (N = 9, 22 sess, 205 blk)",
                   fontsize=6.2, fontweight="bold", loc="left", pad=4)
    # Place legend cleanly in top strip inside ylim [-0.55, 3.90] — zero collision with Waveform QC!
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=True,
                facecolor="#FFFFFF", edgecolor="none", framealpha=0.92,
                handletextpad=0.25, columnspacing=0.85, fontsize=5.05)
    ax_d.text(0.0, -0.22, "Bars: 95% t-CI across mice; labels: exact Wilcoxon p",
              transform=ax_d.transAxes, fontsize=4.8, color="#475569", style="italic", ha="left", va="top")


def main():
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    # 180 mm x 208 mm, 3-row budget (54 / 65 / 69 mm)
    fig = plt.figure(figsize=(180 / 25.4, 208 / 25.4), dpi=300)
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[54, 65, 69],
        left=0.072, right=0.962, top=0.958, bottom=0.072,
        hspace=0.40,
    )

    draw_panel_a(fig, outer[0], cache["panel_a"])
    draw_panel_b(fig, outer[1], cache["panel_b1"], cache["panel_b2"])
    draw_panel_c_and_d(fig, outer[2], cache["panel_c1"], cache["panel_c2"], cache["panel_d"])

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    west_sec = int(round(-now_pt.utcoffset().total_seconds()))
    pdf_dt = now_pt.replace(tzinfo=_PdfPtTzWorkaround(west_sec))
    svg_iso = now_pt.isoformat(timespec="seconds")

    # Export each format ONCE to BASE_DIR and copy2 to FIG_DIR -> 100% identical dual SHA-256!
    outs = [
        (BASE_DIR / "Figure3_Main.png", dict(dpi=600)),
        (BASE_DIR / "Figure3_Main.pdf", dict(metadata={"CreationDate": pdf_dt})),
        (BASE_DIR / "Figure3_Main.svg", dict(metadata={"Date": svg_iso})),
    ]
    print(f"Rendered & synced Fig. 3 v2.2 outputs ({svg_iso}):")
    for path, kw in outs:
        fig.savefig(path, **kw)
        shutil.copy2(path, FIG_DIR / path.name)
        print(f"  {path} ({path.stat().st_size:,} bytes) -> copied to {FIG_DIR / path.name}")
    plt.close(fig)


if __name__ == "__main__":
    main()
