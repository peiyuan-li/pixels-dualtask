"""
Render Supplementary Figure 4 (Fig. S4a-c, v2 Post-Audit) from frozen figS4_plot_cache.json
Communications Biology (Nature Portfolio) vector standards:
  - 180 x 228 mm (<= 230 mm), Arial, pdf.fonttype=42, svg.fonttype='none'
  - Project SOP font sizes: panel letters 10.0 pt, axis titles 8.0 pt, tick labels 7.0 pt
  - Scheme A colorblind-safe palette
  - Blocker A fixes:
      * Mouse |Delta Blank| = 0.0318 computed dynamically from cache without pre-rounding
      * S4b header 'Blank rho / r (test p)' / 'Dual rho / r (test p)' (no 'exact p' conflation)
      * S4c header 'Mean Delta' / 'Wilcoxon p' & title 'Sensitivity to random subsampling'
  - Blocker B fix:
      * S4b LOMO row expanded with separate min-max range tracks and deterministic vertical
        lane staggering (in physical points) so all 18 markers are distinct with ZERO dot-dot
        or dot-bar ink intersections (incl. tied Dual M34 & M37 at rho = 0.6442)
  - Blocker C fix:
      * Explicit Pacific Time (America/Los_Angeles) PDF/SVG vector metadata via _PdfPtTzWorkaround
      * Single-pass export + shutil.copy2 for 100% identical dual SHA-256 across PNG/PDF/SVG

Run with: <analysis-python> -B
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
from matplotlib.gridspec import GridSpec

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", r"D:\Data\结题项目\DualTask_Final_Analysis_20261217"))
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Scheme A Palette
C_BLANK = "#2F3E4E"
C_GO = "#C84B31"
C_OLF6 = "#2A6F68"
C_SHADE_OLF = "#EDF5F3"
C_SHADE_GRAY = "#F2F4F7"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#2B2B2B",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
})


def fmt(val, dec=3, sign=False):
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "—"
    q = Decimal("1." + "0" * dec) if dec > 0 else Decimal("1")
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0." + "0" * dec) if dec > 0 else Decimal("0")
    s = f"{d:f}"
    if sign and d > 0:
        return "+" + s
    return s.replace("-", "−")


def fmt_p_sci(p):
    if p is None or not np.isfinite(p):
        return "—"
    if p < 0.0001:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"{fmt(mant, 2)}×10^{{{exp}}}"
    return fmt(p, 4)


def assign_vertical_lanes_pt(xs, lane_ys, x_pt_per_unit, y_pt_per_unit, min_dist_pt):
    """Deterministically assign each x-value (true coordinate preserved) to a vertical lane
    such that every pair of assigned points has physical Euclidean distance >= min_dist_pt."""
    order = np.argsort(xs, kind="mergesort")
    placed = []  # (x_pt, y_pt)
    out_y = np.empty(len(xs), dtype=float)
    for idx in order:
        xp = xs[idx] * x_pt_per_unit
        chosen = None
        for ly in lane_ys:
            yp = ly * y_pt_per_unit
            if all(np.hypot(xp - px, yp - py) >= min_dist_pt for px, py in placed):
                chosen = ly
                break
        if chosen is None:
            raise AssertionError(f"Could not place LOMO point x={xs[idx]:.4f} without overlap in lanes {lane_ys}")
        placed.append((xp, chosen * y_pt_per_unit))
        out_y[idx] = chosen
    return out_y


def draw_panel_a(fig, cache):
    gs_a = GridSpec(1, 1, figure=fig, left=0.112, right=0.985, top=0.930, bottom=0.742)
    ax = fig.add_subplot(gs_a[0, 0])

    by_src = {}
    for row in cache["panel_a_10sources"]:
        by_src.setdefault(row["source"], {})[row["condition"]] = row

    olf_srcs = {"AON", "PIR", "PAA", "AAA", "TT"}
    olf_ord = sorted([s for s in by_src if s in olf_srcs], key=lambda s: by_src[s]["D"]["rho"], reverse=True)
    non_ord = sorted([s for s in by_src if s not in olf_srcs], key=lambda s: by_src[s]["D"]["rho"], reverse=True)
    order = olf_ord + non_ord

    xs = np.arange(len(order))
    w = 0.34

    ax.axvspan(-0.55, 4.5, color=C_SHADE_OLF, zorder=0, lw=0)
    ax.axvline(4.5, color="#B6C0C9", lw=0.85, ls=":", zorder=1)
    ax.axhline(0.0, color="#555555", lw=0.75, zorder=2)

    for i, src in enumerate(order):
        rB = by_src[src]["B"]
        rD = by_src[src]["D"]
        ax.bar(i - w / 2, rB["rho"], width=w * 0.92, color=C_BLANK, alpha=0.88, edgecolor="white", lw=0.4, zorder=3)
        ax.bar(i + w / 2, rD["rho"], width=w * 0.92, color=C_GO, alpha=0.88, edgecolor="white", lw=0.4, zorder=3)

        pB = rB["p_holm_20"]
        pD = rD["p_holm_20"]
        # Unified 4-decimal Holm-20 p labels across all 10 sources
        if src in olf_srcs:
            y_top = max(rB["rho"], rD["rho"]) + 0.045
            ax.text(i, y_top, f"B:{fmt(pB,4)}\nD:{fmt(pD,4)}",
                    fontsize=5.0, ha="center", va="bottom", linespacing=1.14,
                    color="#1A1A1A", fontweight="normal")
        else:
            y_bot = min(rB["rho"], rD["rho"]) - 0.045
            ax.text(i, y_bot, f"B:{fmt(pB,4)}\nD:{fmt(pD,4)}",
                    fontsize=5.0, ha="center", va="top", linespacing=1.14,
                    color="#333333", fontweight="normal")

    pdiag = cache["panel_a_diagnostics"]
    ax.text(2.0, 1.24,
            f"Olfactory sources (21 targets; pairwise ρ = {fmt(pdiag['olf_pairwise_rho_min'],2)}–{fmt(pdiag['olf_pairwise_rho_max'],2)})",
            fontsize=5.65, fontweight="bold", color=C_OLF6, ha="center", va="top")
    ax.text(7.0, 1.24,
            "Non-olfactory (Dual: 0/5 Holm < 0.05; Blank: 4/5 neg. < 0.05)",
            fontsize=5.45, fontweight="bold", color="#4B5563", ha="center", va="top")

    ax.set_ylim(-1.12, 1.32)
    ax.set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax.set_xlim(-0.58, 9.58)
    ax.set_xticks(xs)
    ax.set_xticklabels(order, fontsize=7.0)
    for idx, lbl in enumerate(ax.get_xticklabels()):
        if order[idx] in olf_srcs:
            lbl.set_fontweight("bold")
            lbl.set_color(C_OLF6)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.set_ylabel("Spearman ρ with 21-region\nmid-delay signal power", fontsize=8.0, labelpad=3.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        [mpl.patches.Patch(fc=C_BLANK, alpha=0.88), mpl.patches.Patch(fc=C_GO, alpha=0.88)],
        ["Blank (4–6 s)", "Dual-task (4–6 s)"],
        loc="lower left", bbox_to_anchor=(0.01, 0.02), frameon=True, facecolor="white",
        edgecolor="#DDE2E7", framealpha=0.95, fontsize=6.4, ncol=2, handlelength=1.1, columnspacing=0.9,
    )

    fig.text(0.014, 0.979, "a", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.112, 0.977,
             "All 10 atlas projection source profiles vs 21-region mid-delay signal power (20-test Holm-adjusted p)",
             fontsize=7.3, fontweight="bold", va="top", ha="left")
    fig.text(0.548, 0.703,
             r"Excl. self-target (20-test Holm): TT–Dual p = 0.0981 (ρ = +0.540; other 4 < 0.05). AON: 2 mice, 3 sess, 177 u. Frozen AUD matrix: 82 WT exps, bilateral, CCFv3 API max |Δ| = 1.12×10$^{-16}$ (manifest date unarchived).",
             fontsize=4.55, color="#4B5563", ha="center", va="top")


def draw_panel_b(fig, cache):
    left_b, right_b, top_b, bot_b = 0.282, 0.985, 0.608, 0.362
    wr = [0.43, 0.57]
    gs_b = GridSpec(1, 2, figure=fig, left=left_b, right=right_b, top=top_b, bottom=bot_b,
                    width_ratios=wr, wspace=0.025)
    ax = fig.add_subplot(gs_b[0, 0])
    ax_tbl = fig.add_subplot(gs_b[0, 1])

    sens = cache["panel_b_sensitivity"]
    lomo = cache["panel_b_lomo"]
    ga = cache["panel_b_group_adjusted"]

    rows = [
        ("all_21", "All 21 regions (main)", sens["all_21"]["rho_B"], sens["all_21"]["p_B"], sens["all_21"]["rho_D"], sens["all_21"]["p_D"], False),
        ("exclude_AON", "Exclude AON (n = 20)", sens["exclude_AON"]["rho_B"], sens["exclude_AON"]["p_B"], sens["exclude_AON"]["rho_D"], sens["exclude_AON"]["p_D"], False),
        ("exclude_PIR_AON", "Exclude AON & PIR (n = 19)", sens["exclude_PIR_AON"]["rho_B"], sens["exclude_PIR_AON"]["p_B"], sens["exclude_PIR_AON"]["rho_D"], sens["exclude_PIR_AON"]["p_D"], False),
        ("min10_units", "≥10 units/session (n = 21)", sens["min10_units"]["rho_B"], sens["min10_units"]["p_B"], sens["min10_units"]["rho_D"], sens["min10_units"]["p_D"], False),
        ("min10_and_4mice", "≥10 units & ≥4 mice (n = 20)", sens["min10_and_4mice"]["rho_B"], sens["min10_and_4mice"]["p_B"], sens["min10_and_4mice"]["rho_D"], sens["min10_and_4mice"]["p_D"], False),
        ("lomo", "Leave-one-mouse-out (9 mice)", None, None, None, None, False),
        ("group_adj", "Group-demeaned rank (Olf6/Other)", ga["B"]["partial_rank_corr"], ga["B"]["exploratory_p"], ga["D"]["partial_rank_corr"], ga["D"]["exploratory_p"], True),
        ("other_only", "Other regions only (n = 15)", sens["other_only"]["rho_B"], sens["other_only"]["p_B"], sens["other_only"]["rho_D"], sens["other_only"]["p_D"], True),
    ]
    # Expanded vertical band for LOMO row (y=3.60, range bars at 5.42 & 1.82, 4 disjoint dot lanes per condition)
    ys = np.array([10.4, 9.4, 8.4, 7.4, 6.4, 3.60, 1.0, 0.0], dtype=float)
    ylim_lo, ylim_hi = -0.60, 11.05
    xlim_lo, xlim_hi = -0.04, 0.94

    # Compute exact physical pt/unit scale for overlap-free LOMO vertical lane staggering
    fig_w_pt = (180.0 / 25.4) * 72.0
    fig_h_pt = (228.0 / 25.4) * 72.0
    ax_w_pt = fig_w_pt * (right_b - left_b) * (wr[0] / (wr[0] + wr[1])) - 3.0
    ax_h_pt = fig_h_pt * (top_b - bot_b)
    x_pt_u = ax_w_pt / (xlim_hi - xlim_lo)
    y_pt_u = ax_h_pt / (ylim_hi - ylim_lo)

    ax.axhspan(-0.60, 1.50, color=C_SHADE_GRAY, zorder=0, lw=0)
    ax_tbl.axhspan(-0.60, 1.50, color=C_SHADE_GRAY, zorder=0, lw=0)
    ax.axhline(1.50, color="#A8B2BC", lw=0.75, ls="--", zorder=1)
    ax_tbl.axhline(1.50, color="#A8B2BC", lw=0.75, ls="--", zorder=1)
    ax.axvline(0.0, color="#6D7680", lw=0.75, ls="--", zorder=1)

    ax_tbl.set_xlim(0.0, 1.0)
    ax_tbl.set_ylim(ylim_lo, ylim_hi)
    ax_tbl.axis("off")
    col_x = [0.02, 0.52]
    ax_tbl.text(col_x[0], 10.92, "Blank ρ / r (test p)", fontsize=6.25, fontweight="bold", color=C_BLANK, ha="left", va="bottom")
    ax_tbl.text(col_x[1], 10.92, "Dual ρ / r (test p)", fontsize=6.25, fontweight="bold", color=C_GO, ha="left", va="bottom")
    ax_tbl.plot([0.0, 0.99], [10.78, 10.78], color="#333333", lw=0.65, clip_on=False)

    lomo_keys = sorted(lomo.keys())
    lomo_B = np.array([lomo[k]["rho_B"] for k in lomo_keys], dtype=float)
    lomo_D = np.array([lomo[k]["rho_D"] for k in lomo_keys], dtype=float)
    lomo_pB_max = max(lomo[k]["p_B"] for k in lomo_keys)
    lomo_pD_max = max(lomo[k]["p_D"] for k in lomo_keys)

    for yi, (key, label, rB, pB, rD, pD, is_bnd) in zip(ys, rows):
        if key == "lomo":
            # Separate range tracks & non-overlapping staggered dot lanes (true x preserved!)
            y_bar_B = 5.42
            lanes_B = [5.04, 4.68, 4.32, 3.96]
            y_bar_D = 1.82
            lanes_D = [2.20, 2.56, 2.92, 3.28]
            # Marker size s=8.5 pt^2 -> circle radius ~1.46 pt, square side ~2.92 pt (half-diag ~2.06 pt)
            ys_pts_B = assign_vertical_lanes_pt(lomo_B, lanes_B, x_pt_u, y_pt_u, min_dist_pt=4.0)
            ys_pts_D = assign_vertical_lanes_pt(lomo_D, lanes_D, x_pt_u, y_pt_u, min_dist_pt=4.2)

            ax.plot([lomo_B.min(), lomo_B.max()], [y_bar_B, y_bar_B], color=C_BLANK, lw=1.55, solid_capstyle="round", zorder=4)
            ax.scatter(lomo_B, ys_pts_B, s=8.5, marker="o", color=C_BLANK, alpha=0.90, edgecolors="none", zorder=5)
            ax.plot([lomo_D.min(), lomo_D.max()], [y_bar_D, y_bar_D], color=C_GO, lw=1.55, solid_capstyle="round", zorder=4)
            ax.scatter(lomo_D, ys_pts_D, s=8.0, marker="s", color=C_GO, alpha=0.90, edgecolors="none", zorder=5)

            ax_tbl.text(col_x[0], yi, f"{fmt(lomo_B.min(),3)}–{fmt(lomo_B.max(),3)} (max p={fmt(lomo_pB_max,4)})",
                        fontsize=5.65, color=C_BLANK, fontweight="bold", ha="left", va="center")
            ax_tbl.text(col_x[1], yi, f"{fmt(lomo_D.min(),3)}–{fmt(lomo_D.max(),3)} (max p={fmt(lomo_pD_max,4)})",
                        fontsize=5.65, color=C_GO, fontweight="bold", ha="left", va="center")
        else:
            yB = yi + 0.18
            yD = yi - 0.18
            ax.plot([0.0, rB], [yB, yB], color=C_BLANK, lw=1.15, alpha=0.55, zorder=3)
            ax.scatter([rB], [yB], s=23, color=C_BLANK, edgecolors="white", lw=0.4, zorder=5)
            ax.plot([0.0, rD], [yD, yD], color=C_GO, lw=1.15, alpha=0.55, zorder=3)
            ax.scatter([rD], [yD], s=21, marker="s", color=C_GO, edgecolors="white", lw=0.4, zorder=5)

            pB_s = f"${fmt_p_sci(pB)}$" if pB < 0.0001 else fmt(pB, 4)
            pD_s = f"${fmt_p_sci(pD)}$" if pD < 0.0001 else fmt(pD, 4)
            ptag = "perm p=" if key == "group_adj" else "p="
            ax_tbl.text(col_x[0], yi, f"{fmt(rB,3,True)} ({ptag}{pB_s})",
                        fontsize=5.7, color=C_BLANK if pB < 0.05 else "#555555",
                        fontweight="bold" if pB < 0.05 else "normal", ha="left", va="center")
            ax_tbl.text(col_x[1], yi, f"{fmt(rD,3,True)} ({ptag}{pD_s})",
                        fontsize=5.7, color=C_GO if pD < 0.05 else "#555555",
                        fontweight="bold" if pD < 0.05 else "normal", ha="left", va="center")

    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rows], fontsize=7.0)
    for idx, lbl in enumerate(ax.get_yticklabels()):
        if idx >= 6:
            lbl.set_style("italic")
            lbl.set_color("#444444")
        elif idx == 0:
            lbl.set_fontweight("bold")
    ax.set_ylim(ylim_lo, ylim_hi)
    ax.set_xlim(xlim_lo, xlim_hi)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlabel("Correlation with AON projection (ρ / r)", fontsize=8.0, labelpad=2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(0.014, 0.680, "b", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.112, 0.678,
             "Robustness of AON–signal correlation and within-group boundary checks (shaded)",
             fontsize=7.3, fontweight="bold", va="top", ha="left")
    fig.legend(
        [mpl.lines.Line2D([], [], color=C_BLANK, marker="o", ms=4.2, lw=1.2, mfc=C_BLANK, mec="white", mew=0.35),
         mpl.lines.Line2D([], [], color=C_GO, marker="s", ms=4.0, lw=1.2, mfc=C_GO, mec="white", mew=0.35)],
        ["Blank (4–6 s)", "Dual-task (4–6 s)  ·  LOMO dots staggered vertically only (true ρ on x); range bars separate"],
        loc="upper left", bbox_to_anchor=(0.095, 0.654), frameon=False, fontsize=5.85, ncol=2,
        handlelength=1.4, columnspacing=1.0,
    )
    fig.text(0.55, 0.634,
             "ρ: large-sample approx. two-sided Spearman p (unadjusted for spatial/mouse dependence); r: 100k within-group perm p (seed 20261218, plus-one).",
             fontsize=4.95, color="#4B5563", ha="center", va="top")


def draw_panel_c(fig, cache):
    gs_c = GridSpec(1, 2, figure=fig, left=0.098, right=0.985, top=0.258, bottom=0.080,
                    width_ratios=[0.35, 0.65], wspace=0.27)
    ax_l = fig.add_subplot(gs_c[0, 0])
    ax_r = fig.add_subplot(gs_c[0, 1])

    folds = cache["panel_c_folds42"]
    diag_c = cache["panel_c_primary_diagnostics"]
    m_vals = np.array([f["n_olf_matched"] for f in folds], dtype=int)
    fold_abs_dB = float(diag_c["fold_mean_abs_B_diff"])
    mouse_abs_dB = float(diag_c["mouse_mean_abs_B_diff"])
    n_out_grid = int(diag_c["n_folds_outside_grid"])
    n_m1 = int(diag_c["n_folds_m1"])

    bin_defs = [
        ("1", (m_vals == 1).sum()),
        ("2–3", ((m_vals >= 2) & (m_vals <= 3)).sum()),
        ("4–7", ((m_vals >= 4) & (m_vals <= 7)).sum()),
        ("8–15", ((m_vals >= 8) & (m_vals <= 15)).sum()),
        ("16–31", ((m_vals >= 16) & (m_vals <= 31)).sum()),
        ("32–63", ((m_vals >= 32) & (m_vals <= 63)).sum()),
        ("64–214", (m_vals >= 64).sum()),
    ]
    xb = np.arange(len(bin_defs))
    cnts = [c for _, c in bin_defs]
    bars = ax_l.bar(xb, cnts, width=0.72, color=C_OLF6, alpha=0.84, edgecolor="white", lw=0.5, zorder=3)
    bars[0].set_facecolor(C_GO)
    for xi, cnt in zip(xb, cnts):
        ax_l.text(xi, cnt + 0.35, str(int(cnt)), fontsize=6.0, fontweight="bold",
                  color=C_GO if xi == 0 else "#222222", ha="center", va="bottom")

    ax_l.axvline(1.5, color="#222222", lw=0.85, ls="--", zorder=4)
    ax_l.text(0.97, 0.96,
              f"Median m* = 4 u (1–214 u)\n"
              f"{n_m1}/42 folds use 1 unit\n"
              f"{n_out_grid}/42 target outside grid\n"
              f"Fold |ΔBlank| = {fmt(fold_abs_dB, 4)}\n"
              f"Mouse |ΔBlank| = {fmt(mouse_abs_dB, 4)}",
              transform=ax_l.transAxes, fontsize=4.85, color="#1A1A1A", ha="right", va="top", linespacing=1.20,
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#D5DCE2", lw=0.45, alpha=0.95))

    ax_l.set_ylim(0, 15.8)
    ax_l.set_yticks([0, 4, 8, 12])
    ax_l.set_xticks(xb)
    ax_l.set_xticklabels([b for b, _ in bin_defs], fontsize=7.0, rotation=36, ha="right")
    ax_l.tick_params(axis="y", labelsize=7.0)
    ax_l.set_xlabel("Matched Olf6 size m* (units)", fontsize=8.0, labelpad=1.5)
    ax_l.set_ylabel("Number of folds (n = 42)", fontsize=8.0, labelpad=3.0)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.set_title("Subsample size m* (seed 2026)", fontsize=7.0, fontweight="bold", loc="left", pad=4)

    # Right: 11-seed sensitivity to random subsampling
    seeds = cache["panel_c_seeds11"]
    prim = [s for s in seeds if s["is_primary"]]
    extra = sorted([s for s in seeds if not s["is_primary"]], key=lambda s: s["seed"])
    s_ord = prim + extra
    ys = np.arange(len(s_ord))[::-1]

    ax_r.axvline(0.0, color="#6D7680", lw=0.8, ls="--", zorder=1)
    ax_r.axhline(9.5, color="#D0D6DC", lw=0.75, ls=":", zorder=1)

    for yi, so in zip(ys, s_ord):
        is_p = so["is_primary"]
        col = C_GO if is_p else C_BLANK
        mk = "D" if is_p else "o"
        sz = 23 if is_p else 17
        ax_r.plot([so["inter_ci_lo"], so["inter_ci_hi"]], [yi, yi], color=col, lw=1.45 if is_p else 1.1,
                  solid_capstyle="round", zorder=4)
        ax_r.scatter([so["inter_mean"]], [yi], s=sz, marker=mk, color=col, edgecolors="white", lw=0.45, zorder=5)

        ax_r.text(0.077, yi, f"{fmt(so['inter_mean'],4,True)}", fontsize=5.35, color=col,
                  fontweight="bold" if is_p else "normal", ha="left", va="center")
        ax_r.text(0.107, yi, f"p={fmt(so['inter_p'],4)}", fontsize=5.35, color="#333333",
                  fontweight="bold" if is_p else "normal", ha="left", va="center")
        ax_r.text(0.143, yi, f"{fmt(so['m_star_median'],1)}", fontsize=5.35, color="#555555",
                  ha="left", va="center")

    ax_r.text(0.077, 10.65, "Mean Δ", fontsize=5.45, fontweight="bold", color="#222222", ha="left", va="bottom")
    ax_r.text(0.107, 10.65, "Wilcoxon p", fontsize=5.45, fontweight="bold", color="#222222", ha="left", va="bottom")
    ax_r.text(0.143, 10.65, "Med. m*", fontsize=5.45, fontweight="bold", color="#222222", ha="left", va="bottom")

    ax_r.set_yticks(ys)
    ax_r.set_yticklabels([f"{s['seed']} (main)" if s["is_primary"] else f"{s['seed']}" for s in s_ord],
                         fontsize=7.0)
    ax_r.get_yticklabels()[0].set_fontweight("bold")
    ax_r.get_yticklabels()[0].set_color(C_GO)
    ax_r.set_ylim(-0.65, 11.25)
    ax_r.set_xlim(-0.042, 0.168)
    ax_r.set_xticks([-0.03, 0.00, 0.03, 0.06])
    ax_r.set_xticklabels(["−0.03", "0.00", "+0.03", "+0.06"])
    ax_r.tick_params(axis="x", labelsize=7.0)
    ax_r.set_xlabel("Matched Δ cue gap (mean ± 95% t CI, N = 9)", fontsize=8.0, labelpad=1.5)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.set_title("Sensitivity to random subsampling (11 seeds, 4–6 s)", fontsize=7.0, fontweight="bold", loc="left", pad=4)

    fig.text(0.014, 0.304, "c", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.098, 0.302,
             "Strict two-fold baseline-subsampling diagnostics (Fig. 4d; 21 paired sessions / 42 folds, N = 9 mice, 4–6 s only)",
             fontsize=7.25, fontweight="bold", va="top", ha="left")
    fig.text(0.50, 0.006,
             "11 seeds (same 9 mice): mean Δ +0.0149 to +0.0231 (Wilcoxon p = 0.2500–0.4961; 10 extra: +0.0176 to +0.0231); residual Blank Δ +0.0073 to +0.0209; target outside grid: 19/42 (215/462 all seeds, argmin ascending grid); no equivalence margin.",
             fontsize=4.35, color="#4B5563", ha="center", va="bottom")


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


def main():
    cache = json.loads((WORK / "figS4_plot_cache.json").read_text(encoding="utf-8"))

    # 180 x 228 mm (<= 230 mm)
    fig = plt.figure(figsize=(180 / 25.4, 228 / 25.4), dpi=300)
    draw_panel_a(fig, cache)
    draw_panel_b(fig, cache)
    draw_panel_c(fig, cache)

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    west_sec = int(round(-now_pt.utcoffset().total_seconds()))
    pdf_dt = now_pt.replace(tzinfo=_PdfPtTzWorkaround(west_sec))
    svg_iso = now_pt.isoformat(timespec="seconds")

    # Export each format ONCE to WORK and copy2 to FIG_DIR -> 100% identical dual SHA-256!
    outs = [
        (WORK / "FigureS4_Supp.png", dict(dpi=600)),
        (WORK / "FigureS4_Supp.pdf", dict(metadata={"CreationDate": pdf_dt})),
        (WORK / "FigureS4_Supp.svg", dict(metadata={"Date": svg_iso})),
    ]
    for path, kw in outs:
        fig.savefig(path, **kw)
        shutil.copy2(path, FIG_DIR / path.name)
    plt.close(fig)
    print(f"Rendered & synced FigureS4_Supp.{{png,pdf,svg}} (v2 Post-Audit, {svg_iso}) to {WORK} and {FIG_DIR}.")


if __name__ == "__main__":
    main()
