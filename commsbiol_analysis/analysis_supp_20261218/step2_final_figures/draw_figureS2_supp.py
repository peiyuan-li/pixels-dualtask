"""
Render Supplementary Figure 2 (Fig. S2a-c, v3 Final Polish) from frozen figS2_plot_cache.json
Communications Biology (Nature Portfolio) vector standards:
  - 180 x 226 mm (<= 230 mm), Arial, pdf.fonttype=42, svg.fonttype='none'
  - Project SOP font sizes: axis titles 8.0 pt, tick labels 7.0 pt, panel letters 10.0 pt
  - Scheme A colorblind-safe palette
  - Panel S2a: Exploratory trial-matched Go_Hit / Go_Miss / NoGo_CR (uniform calm nominal styling,
    +6 pt right display offset on mean/SEM so 100% of individual mouse dots remain visible,
    prominent cross-epoch In-cue - Base delta below each axis, bottom Pool cos box removed)
  - Panel S2b: Descriptive waveform QC parity across 24 overlapping pool-epoch combinations
    (NO Pearson/Spearman p-values; exact true coordinates without jitter; Olf5 (Olf6 excl. PIR))
  - Panel S2c: Reordered with Dual all valid (9-10 s) first; 3 bars only (S x T odor pairing, T, S);
    mouse-mean % labels matching bar heights; +6 pt right offset on right-axis mean/SEM so all 54
    individual dots remain visible; omega^2_S labeled in units of 10^-3 (unscaled in Source Data)
  - Single-pass export + shutil.copy2 for 100% identical dual SHA-256 across PNG/PDF/SVG
    with explicit Pacific Time (America/Los_Angeles) PDF/SVG vector metadata

Run with: <analysis-python>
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
from matplotlib.transforms import ScaledTranslation

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", r"D:\Data\结题项目\DualTask_Final_Analysis_20261217"))
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Scheme A Palette
C_BLANK = "#2F3E4E"
C_NOGO = "#3B8EA5"
C_GO = "#C84B31"
C_MISS = "#D9A05B"
C_OLF6 = "#2A6F68"
C_OLF5 = "#7FA99B"
C_OTHER = "#8D99AE"
C_BASE_SHADE = "#ECEFF3"
C_EVT_SHADE = "#F8ECEA"
C_NOMINAL = "#334155"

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


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "—"
    if p < 0.0001:
        return f"{p:.2e}"
    return fmt(p, 4)


def draw_bracket(ax, x1, x2, y, h, text, color=C_NOMINAL, fontsize=5.35):
    """Uniform non-highlighted bracket style for nominal exploratory comparisons."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=color, lw=0.70, clip_on=False)
    ax.text((x1 + x2) / 2.0, y + h + 0.015, text, ha="center", va="bottom",
            fontsize=fontsize, color=color, fontweight="normal")


def _shift_errorbar_pt(ec, fig, dx_pt=6.0):
    """Apply a pure display-space horizontal offset (points) to an ErrorbarContainer (dot, caps, bars)."""
    dot, caps, bars = ec.lines
    t = ScaledTranslation(dx_pt / 72.0, 0.0, fig.dpi_scale_trans)
    for artist in (dot, *caps, *bars):
        artist.set_transform(artist.get_transform() + t)


def draw_panel_a(fig, cache):
    gs_a = GridSpec(1, 2, figure=fig, left=0.115, right=0.985, top=0.896, bottom=0.706, wspace=0.11)
    specs = [
        ("olf6", f"Olf6 ({cache['panel_a']['olf6']['n_sessions']} sess, N = 7 mice; nominal, exploratory)"),
        ("all", f"ALL units ({cache['panel_a']['all']['n_sessions']} sess, N = 7 mice; nominal, exploratory)"),
    ]
    t_cfg = [
        ("Go_Hit", "Go_Hit", C_GO, "o"),
        ("Go_Miss", "Go_Miss", C_MISS, "^"),
        ("NoGo_CR", "NoGo_CR", C_NOGO, "s"),
    ]
    ep_pos = [
        ("base", [0.0, 1.0, 2.0], "Base (−3 to −1 s)\n[pre-stimulus check]", C_BASE_SHADE),
        ("in_samp", [3.7, 4.7, 5.7], "In-cue (3–4 s)\n[inner odor]", C_EVT_SHADE),
    ]

    for ci, (pool, title) in enumerate(specs):
        ax = fig.add_subplot(gs_a[0, ci])
        ax.axhline(0.0, color="#8A929A", lw=0.7, ls="--", zorder=1)
        ax.axvline(2.85, color="#C8CFD6", lw=0.75, ls=":", zorder=1)

        pobj = cache["panel_a"][pool]
        for ep, xs, ep_title, bgcol in ep_pos:
            ax.axvspan(xs[0] - 0.52, xs[-1] + 0.52, color=bgcol, zorder=0, lw=0)
            eo = pobj["epochs"][ep]
            mice = eo["mice"]

            for m in mice:
                ys = [eo["targets"][t[0]]["mice"][m] for t in t_cfg]
                ax.plot(xs, ys, color="#9BA3AB", alpha=0.35, lw=0.68, zorder=2)

            for xi, (tkey, tlab, col, mk) in zip(xs, t_cfg):
                tobj = eo["targets"][tkey]
                yvals = [tobj["mice"][m] for m in mice]
                ax.scatter(np.full(len(yvals), xi), yvals, s=13.5, marker=mk, color=col,
                           alpha=0.45, edgecolors="none", zorder=3)
                st = tobj["vs_0"]
                ec = ax.errorbar(xi, st["mean"], yerr=st["sem"], color=col, marker=mk, ms=4.5, lw=0,
                                 elinewidth=1.20, capsize=2.3, mfc=col, mec="white", mew=0.48, zorder=6)
                _shift_errorbar_pt(ec, fig, dx_pt=6.0)

            r_hm = eo["Hit_minus_Miss"]
            r_hc = eo["Hit_minus_CR"]
            # Uniform neutral styling (no red/bold significance highlighting for exploratory nominal p!)
            draw_bracket(ax, xs[0], xs[1], 0.435, 0.024,
                         f"H−M {fmt(r_hm['mean'],3,True)}, p={fmt_p(r_hm['p'])}")
            draw_bracket(ax, xs[0], xs[2], 0.575, 0.024,
                         f"H−CR {fmt(r_hc['mean'],3,True)}, p={fmt_p(r_hc['p'])}")

            if ep == "base":
                ax.text(xs[1], -0.405, "Pre-stimulus offset caveat",
                        fontsize=5.35, color="#555555", style="italic", ha="center", va="bottom")

            ax.text(xs[1], 0.865, ep_title, fontsize=5.85, fontweight="bold",
                    color="#222222", ha="center", va="top", linespacing=1.12)

        ax.set_ylim(-0.43, 0.90)
        ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_xlim(-0.65, 6.35)
        ax.set_xticks([0.0, 1.0, 2.0, 3.7, 4.7, 5.7])
        ax.set_xticklabels(["Hit", "Miss", "CR", "Hit", "Miss", "CR"], fontsize=7.0)
        ax.tick_params(axis="y", labelsize=7.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, fontsize=6.75, fontweight="bold", loc="left", pad=4)
        if ci == 0:
            ax.set_ylabel("Within − cross decoding gain\n(TT − BT, trial-matched)", fontsize=8.0, labelpad=3)
        else:
            ax.tick_params(axis="y", labelleft=False)

        # Prominent direct cross-epoch comparison: (In-cue 3-4 s) - (Base -3..-1 s)
        d_hm = pobj["cue_minus_base"]["Hit_minus_Miss"]["delta"]
        d_hc = pobj["cue_minus_base"]["Hit_minus_CR"]["delta"]
        cross_txt = (
            f"In-cue − Base Δ (paired TT − BT):\n"
            f"H−M {fmt(d_hm['mean'],3,True)} [{fmt(d_hm['ci_lo'],3,True)}, {fmt(d_hm['ci_hi'],3,True)}], p = {fmt_p(d_hm['p'])}"
            f"  ·  H−CR {fmt(d_hc['mean'],3,True)}, p = {fmt_p(d_hc['p'])}"
        )
        ax.text(0.50, -0.175, cross_txt, transform=ax.transAxes,
                fontsize=5.25, color="#1F2937", ha="center", va="top", linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.5),
                clip_on=False)

    fig.text(0.014, 0.974, "a", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.115, 0.972, "Exploratory trial-matched outcome stratification (post-hoc inner-lick label; pre-stimulus offset)",
             fontsize=7.65, fontweight="bold", va="top", ha="left")
    fig.legend(
        [mpl.lines.Line2D([], [], color=c, marker=mk, ms=4.5, lw=0, mfc=c, mec="white", mew=0.4, label=lb)
         for _, lb, c, mk in t_cfg],
        ["Go_Hit (lick)", "Go_Miss (no-lick)", "NoGo_CR (no-lick)"],
        loc="upper center", bbox_to_anchor=(0.55, 0.950), ncol=3, frameon=False, fontsize=6.4,
        handletextpad=0.35, columnspacing=1.2,
    )


def draw_panel_b(fig, cache):
    gs_b = GridSpec(1, 3, figure=fig, left=0.115, right=0.985, top=0.564, bottom=0.368, wspace=0.28)
    specs = [
        ("BD", "Cross-condition AUC (BD)", (0.48, 0.96), [0.5, 0.65, 0.8, 0.95]),
        ("BN_minus_BG", "Cue transfer gap (BN − BG)", (-0.03, 0.175), [0.0, 0.05, 0.10, 0.15]),
        ("rot_inter", "Cue interaction (I)", (-0.075, 0.125), [-0.05, 0.0, 0.05, 0.10]),
    ]
    pool_style = {
        "olf6": ("Olf6", C_OLF6, "o", 22),
        "olf5": ("Olf5 (Olf6 excl. PIR)", C_OLF5, "D", 19),
        "all": ("ALL", C_BLANK, "s", 19),
        "other": ("Other", C_OTHER, "^", 21),
    }

    for ci, (mkey, mtitle, lims, ticks) in enumerate(specs):
        ax = fig.add_subplot(gs_b[0, ci])
        mo = cache["panel_b"][mkey]
        ax.plot(lims, lims, color="#7A838C", lw=0.85, ls="--", zorder=1)
        if lims[0] < 0 < lims[1]:
            ax.axhline(0.0, color="#E0E4E8", lw=0.6, zorder=0)
            ax.axvline(0.0, color="#E0E4E8", lw=0.6, zorder=0)

        for pool_k in ["other", "all", "olf5", "olf6"]:
            plab, pcol, pmk, psz = pool_style[pool_k]
            pts = [p for p in mo["points"] if p["pool"] == pool_k]
            xs = [p["all_mean"] for p in pts]
            ys = [p["qc_mean"] for p in pts]
            ax.scatter(xs, ys, s=psz, marker=pmk, color=pcol, edgecolors="white", linewidths=0.45, alpha=0.92, zorder=4)

        # Descriptive summary ONLY (NO invalid Pearson/Spearman p across 24 overlapping cells!)
        txt = (f"r = {fmt(mo['pearson_r_descriptive'], 4)}\n"
               f"mean |Δ| = {fmt(mo['mean_abs_diff'], 4)}\n"
               f"max |Δ| = {fmt(mo['max_abs_diff'], 4)}")
        ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=5.8, color="#1A1A1A",
                ha="left", va="top", linespacing=1.22,
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#D5DCE2", lw=0.45, alpha=0.92))

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=7.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(mtitle, fontsize=7.25, fontweight="bold", pad=4)
        ax.set_xlabel("All units (n = 22,685)", fontsize=8.0, labelpad=3.0)
        if ci == 0:
            ax.set_ylabel("SU_id-matched QC\n(n = 21,516)", fontsize=8.0, labelpad=3.0)

    fig.text(0.014, 0.626, "b", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.115, 0.624, "Sensitivity of population estimates to waveform quality filtering (24 overlapping pool–epoch combinations; descriptive)",
             fontsize=7.05, fontweight="bold", va="top", ha="left")
    fig.legend(
        [mpl.lines.Line2D([], [], color=pool_style[k][1], marker=pool_style[k][2], ms=4.5, lw=0,
                          mfc=pool_style[k][1], mec="white", mew=0.4, label=pool_style[k][0])
         for k in ["olf6", "olf5", "all", "other"]],
        [pool_style[k][0] for k in ["olf6", "olf5", "all", "other"]],
        loc="upper right", bbox_to_anchor=(0.985, 0.604), ncol=4, frameon=False, fontsize=6.3,
        handletextpad=0.3, columnspacing=0.95,
    )


def draw_panel_c(fig, cache):
    gs_c = GridSpec(1, 2, figure=fig, left=0.115, right=0.985, top=0.236, bottom=0.094,
                    width_ratios=[0.60, 0.40], wspace=0.22)
    ax_l = fig.add_subplot(gs_c[0, 0])
    ax_r = fig.add_subplot(gs_c[0, 1])

    # Primary valid-trial condition FIRST; 3 bars only (removed misleading "Pure S" bar)
    groups = ["Dual_all_9_10s", "Dual_correct_9_10s", "Dual_correct_90_95s"]
    group_labels = [
        "Dual all valid\n(9–10 s)",
        "Dual correct\n(9–10 s)",
        "Dual correct\n(early, 9.0–9.5 s)",
    ]
    terms = [
        ("ST", "S × T (odor pairing)", C_GO),
        ("T", "T (outer test odor)", C_NOGO),
        ("S", "S (outer sample)", C_BLANK),
    ]
    xg = np.arange(len(groups))
    w = 0.24
    offsets = [-w, 0.0, +w]
    rng = np.random.default_rng(20261220)

    ax_l.axhline(1.0, color="#6D7680", lw=0.75, ls="--", zorder=1)

    for gi, gkey in enumerate(groups):
        bo = cache["panel_c"]["bars"][gkey]
        for (tk, tlab, col), off in zip(terms, offsets):
            xp = gi + off
            mo = bo["mouse_pct"][tk]
            ax_l.bar(xp, mo["mean"], width=w * 0.86, color=col, alpha=0.84, edgecolor="white", lw=0.45, zorder=3)
            ax_l.errorbar(xp, mo["mean"], yerr=mo["sem"], color="#1A1A1A", lw=0.92, capsize=2.0, zorder=5)
            vals = list(mo["mice"].values())
            jit = rng.uniform(-w * 0.20, w * 0.20, size=len(vals))
            ax_l.scatter(np.full(len(vals), xp) + jit, vals, s=8.0, color="#1A1A1A", alpha=0.44, edgecolors="none", zorder=6)

            # Print MOUSE-MEAN % matching bar height directly!
            y_txt = max(max(vals), mo["mean"] + mo["sem"]) + 1.25
            lbl = f"{fmt(mo['mean'], 1)}%" if tk in ("ST", "T") else f"{fmt(mo['mean'], 2)}%"
            ax_l.text(xp, y_txt, lbl,
                      fontsize=5.45, color=col, fontweight="bold", ha="center", va="bottom")

        r_st_s = bo["mouse_ST_minus_S_pp"]
        top_g = 26.0 if gi == 0 else (52.0 if gi == 1 else 43.2)
        ax_l.plot([gi + offsets[0], gi + offsets[0], gi + offsets[2], gi + offsets[2]],
                  [top_g, top_g + 1.5, top_g + 1.5, top_g], color="#333333", lw=0.72)
        ax_l.text(gi + (offsets[0] + offsets[2]) / 2.0, top_g + 2.0,
                  f"ST−S: {fmt(r_st_s['mean'],1,True)} pp, p = {fmt_p(r_st_s['p'])}",
                  fontsize=5.4, color="#222222", fontweight="bold", ha="center", va="bottom")

    ax_l.set_ylim(0, 60)
    ax_l.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax_l.set_xlim(-0.52, 2.52)
    ax_l.set_xticks(xg)
    ax_l.set_xticklabels(group_labels, fontsize=7.0)
    ax_l.tick_params(axis="y", labelsize=7.0)
    ax_l.set_ylabel("Units with p < 0.01 (%)\nmouse mean ± SEM (N = 9)", fontsize=8.0, labelpad=3)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.set_title("Type-III 2-way ANOVA (S × T; mouse-mean % above bars)", fontsize=7.05, fontweight="bold", loc="left", pad=4)

    leg_items = [mpl.patches.Patch(fc=col, alpha=0.85, label=lb) for _, lb, col in terms] + [
        mpl.lines.Line2D([], [], color="#6D7680", lw=0.85, ls="--", label="1% nominal threshold (α = 0.01)")
    ]
    fig.legend(handles=leg_items, loc="upper left", bbox_to_anchor=(0.108, 0.285),
               frameon=False, fontsize=5.65, ncol=2, handlelength=1.15, columnspacing=1.0,
               labelspacing=0.25)

    # Right: Dual vs Blank mouse-level outer-sample omega^2_S (x 10^-3) — "Unbiased" removed
    pkeys = ["full_all_valid", "full_correct", "early_correct"]
    xp_base = np.arange(len(pkeys))
    dx = 0.16
    ax_r.axhline(0.0, color="#6D7680", lw=0.75, ls="--", zorder=1)
    for xi, pk in enumerate(pkeys):
        po = cache["panel_c"]["om2_S_pairs"][pk]
        mice = list(po["Dual"]["mice"].keys())
        for m in mice:
            yb = po["Blank"]["mice"][m] * 1e3
            yd = po["Dual"]["mice"][m] * 1e3
            ax_r.plot([xi - dx, xi + dx], [yb, yd], color="#9BA3AB", alpha=0.45, lw=0.75, zorder=2)
            ax_r.scatter([xi - dx], [yb], s=13, color=C_BLANK, alpha=0.45, edgecolors="none", zorder=3)
            ax_r.scatter([xi + dx], [yd], s=13, marker="s", color=C_GO, alpha=0.45, edgecolors="none", zorder=3)

        ec_b = ax_r.errorbar(xi - dx, po["Blank"]["mean"] * 1e3, yerr=po["Blank"]["sem"] * 1e3,
                             color=C_BLANK, marker="o", ms=4.5, lw=0, elinewidth=1.2, capsize=2.2,
                             mfc=C_BLANK, mec="white", mew=0.45, zorder=6)
        _shift_errorbar_pt(ec_b, fig, dx_pt=6.0)
        ec_d = ax_r.errorbar(xi + dx, po["Dual"]["mean"] * 1e3, yerr=po["Dual"]["sem"] * 1e3,
                             color=C_GO, marker="s", ms=4.3, lw=0, elinewidth=1.2, capsize=2.2,
                             mfc=C_GO, mec="white", mew=0.45, zorder=6)
        _shift_errorbar_pt(ec_d, fig, dx_pt=6.0)

        rd = po["Dual_minus_Blank"]
        ax_r.text(xi, 3.55, f"p = {fmt_p(rd['p'])}\n({int(rd['pos'])}/9)",
                  fontsize=5.8, color="#333333", ha="center", va="bottom", linespacing=1.12)

    ax_r.set_ylim(-5.2, 4.9)
    ax_r.set_yticks([-4, -2, 0, 2, 4])
    ax_r.set_xlim(-0.55, 2.55)
    ax_r.set_xticks(xp_base)
    ax_r.set_xticklabels([cache["panel_c"]["om2_S_pairs"][k]["label"] for k in pkeys], fontsize=7.0)
    ax_r.tick_params(axis="y", labelsize=7.0)
    ax_r.set_ylabel("Outer-sample effect size\nmean $\\omega^2_S$ (units of $10^{-3}$, N = 9)", fontsize=8.0, labelpad=2.5)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.set_title("Dual vs Blank outer-sample $\\omega^2_S$", fontsize=7.1, fontweight="bold", loc="left", pad=4)
    ax_r.legend(
        [mpl.lines.Line2D([], [], color=C_BLANK, marker="o", ms=4.3, lw=0, mfc=C_BLANK, mec="white", mew=0.4),
         mpl.lines.Line2D([], [], color=C_GO, marker="s", ms=4.1, lw=0, mfc=C_GO, mec="white", mew=0.4)],
        ["Blank", "Dual"], loc="lower right", frameon=False, fontsize=6.25, ncol=2,
        handletextpad=0.3, columnspacing=0.8,
    )

    fig.text(0.014, 0.308, "c", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.115, 0.306, "Sample-by-test interactions were more frequent than sample main effects during the outer test (n = 22,685 units)",
             fontsize=7.05, fontweight="bold", va="top", ha="left")

    # Pooled % (All 22,685 u / QC 21,516 u) & S with p_ST>=0.05 disclosed transparently (3 balanced lines)
    b0 = cache["panel_c"]["bars"]["Dual_all_9_10s"]
    b1 = cache["panel_c"]["bars"]["Dual_correct_9_10s"]
    b2 = cache["panel_c"]["bars"]["Dual_correct_90_95s"]
    b3 = cache["panel_c"]["bars"]["Dual_all_90_95s"]
    fn1 = (
        f"Pooled % (All 22,685 u; QC 21,516 u): Dual all valid 9–10 s — S×T {fmt(b0['pooled_pct_all']['ST'],2)}% ({fmt(b0['pooled_pct_qc']['ST'],2)}%), "
        f"T {fmt(b0['pooled_pct_all']['T'],2)}% ({fmt(b0['pooled_pct_qc']['T'],2)}%), S {fmt(b0['pooled_pct_all']['S'],2)}% ({fmt(b0['pooled_pct_qc']['S'],2)}%), "
        f"S with p_ST≥0.05: {fmt(b0['pooled_pct_all']['S_pST_ge05'],2)}% ({b0['pooled_counts_all']['S_pST_ge05']}/22,685)."
    )
    fn2 = (
        f"Dual correct 9–10 s — S×T {fmt(b1['pooled_pct_all']['ST'],2)}% ({fmt(b1['pooled_pct_qc']['ST'],2)}%), "
        f"T {fmt(b1['pooled_pct_all']['T'],2)}% ({fmt(b1['pooled_pct_qc']['T'],2)}%), S {fmt(b1['pooled_pct_all']['S'],2)}% ({fmt(b1['pooled_pct_qc']['S'],2)}%), "
        f"S with p_ST≥0.05: {fmt(b1['pooled_pct_all']['S_pST_ge05'],2)}% ({b1['pooled_counts_all']['S_pST_ge05']}/22,685; 40 have p_T<0.05)."
    )
    fn3 = (
        f"Dual correct 9.0–9.5 s — S×T {fmt(b2['pooled_pct_all']['ST'],2)}% ({fmt(b2['pooled_pct_qc']['ST'],2)}%), "
        f"T {fmt(b2['pooled_pct_all']['T'],2)}% ({fmt(b2['pooled_pct_qc']['T'],2)}%), S {fmt(b2['pooled_pct_all']['S'],2)}% ({fmt(b2['pooled_pct_qc']['S'],2)}%), "
        f"S with p_ST≥0.05: {fmt(b2['pooled_pct_all']['S_pST_ge05'],2)}%. "
        f"Unshown Dual all valid 9.0–9.5 s: S×T {fmt(b3['pooled_pct_all']['ST'],2)}%, T {fmt(b3['pooled_pct_all']['T'],2)}%, "
        f"S {fmt(b3['pooled_pct_all']['S'],2)}%, mouse ST−S {fmt(b3['mouse_ST_minus_S_pp']['mean'],2,True)} pp (p = {fmt_p(b3['mouse_ST_minus_S_pp']['p'])})."
    )
    fig.text(0.50, 0.008, fn1 + "\n" + fn2 + "\n" + fn3, fontsize=4.65, color="#4B5563", ha="center", va="bottom", linespacing=1.30)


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
    cache = json.loads((WORK / "figS2_plot_cache.json").read_text(encoding="utf-8"))

    # 180 x 226 mm (<= 230 mm)
    fig = plt.figure(figsize=(180 / 25.4, 226 / 25.4), dpi=300)
    draw_panel_a(fig, cache)
    draw_panel_b(fig, cache)
    draw_panel_c(fig, cache)

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    west_sec = int(round(-now_pt.utcoffset().total_seconds()))
    pdf_dt = now_pt.replace(tzinfo=_PdfPtTzWorkaround(west_sec))
    svg_iso = now_pt.isoformat(timespec="seconds")

    # Export each format ONCE to WORK and copy2 to FIG_DIR -> 100% identical dual SHA-256!
    outs = [
        (WORK / "FigureS2_Supp.png", dict(dpi=600)),
        (WORK / "FigureS2_Supp.pdf", dict(metadata={"CreationDate": pdf_dt})),
        (WORK / "FigureS2_Supp.svg", dict(metadata={"Date": svg_iso})),
    ]
    for path, kw in outs:
        fig.savefig(path, **kw)
        shutil.copy2(path, FIG_DIR / path.name)
    plt.close(fig)
    print(f"Rendered & synced FigureS2_Supp.{{png,pdf,svg}} (v3 Final Polish, {svg_iso}) to {WORK} and {FIG_DIR}.")


if __name__ == "__main__":
    main()
