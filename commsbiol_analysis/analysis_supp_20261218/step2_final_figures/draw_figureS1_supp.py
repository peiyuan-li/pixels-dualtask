"""
Render Supplementary Figure 1 (Fig. S1a-c, v3 Post-Audit) from frozen figS1_plot_cache.json
Communications Biology (Nature Portfolio) vector standards:
  - 180 x 228 mm (<= 230 mm), Arial, pdf.fonttype=42, svg.fonttype='none'
  - Project SOP font sizes: axis titles 8.0 pt, tick labels 7.0 pt, panel letters 10.0 pt
  - Scheme A colorblind-safe palette
  - Panel S1a: Equal data-scale broken-y axis (height_ratios=[1.85, 4.03]), paired common-mouse
    primary means (aligned with Fig. 3c), hollow markers for unpaired-only valid mice, physical-scale
    non-overlapping outer-flank mouse dots (0 contour overlaps, 100% exclusive ink, 0 stat-box contacts),
    all 4 edges with Holm-4 p, n-row outside axes
  - Panel S1b: Common ylim(0.32, 1.11) (zero clipped vertices), ±0.14 offset & hollow squares
    (zero overlapping mean contours, visible short SEMs), accurate pool naming
  - Panel S1c: Physical-scale non-overlapping dedicated dot lanes strictly separated from CI/mean bars
    (0 dot-bar contacts, 0 hidden dots), exact window binding of excluded mice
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
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", r"D:\Data\结题项目\DualTask_Final_Analysis_20261217"))
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Scheme A Palette (Comms Biol locked)
C_BLANK = "#2F3E4E"
C_NOGO = "#3B8EA5"
C_GO = "#C84B31"
C_GG = "#7A5195"
C_NN = "#1D5B79"
C_BASE_SHADE = "#ECEFF3"
C_EVT_SHADE = "#F8ECEA"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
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


def fmt_small(val, dec=3, sign=False):
    """Use 4 decimals if non-zero magnitude would otherwise round to 0.000."""
    if val is not None and np.isfinite(val) and 0 < abs(val) < 0.0005 and dec == 3:
        return fmt(val, 4, sign=sign)
    return fmt(val, dec, sign=sign)


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "—"
    if p < 0.0001:
        return f"{p:.2e}"
    return fmt(p, 4)


def add_break_marks(ax_top, ax_bot, d=0.014):
    kw = dict(transform=ax_top.transAxes, color="#2B2B2B", clip_on=False, lw=0.8)
    ax_top.plot((-d, +d), (-d * 1.9, +d * 1.9), **kw)
    kw["transform"] = ax_bot.transAxes
    ax_bot.plot((-d, +d), (1 - d * 0.85, 1 + d * 0.85), **kw)


def _pt_scales(fig, ax):
    """Exact DPI-invariant data-to-points scale factors from subplot geometry."""
    pos = ax.get_position()
    fig_w_pt, fig_h_pt = fig.get_size_inches() * 72.0
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    return (pos.width * fig_w_pt) / (xlim[1] - xlim[0]), (pos.height * fig_h_pt) / (ylim[1] - ylim[0])


def _shapes_clear_pt(x1, y1, r1, sq1, x2, y2, r2, sq2, pad_pt):
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)
    if sq1 or sq2:
        if sq1 and sq2:
            return max(dx, dy) >= (r1 + r2 + pad_pt)
        # circle vs square: exact distance from circle center to square
        rc, rs = (r1, r2) if not sq1 else (r2, r1)
        ex = max(0.0, dx - rs)
        ey = max(0.0, dy - rs)
        return (ex * ex + ey * ey) >= (rc + pad_pt) ** 2
    return (dx * dx + dy * dy) >= (r1 + r2 + pad_pt) ** 2


def place_flank_dots_pt(fig, ax, items_spec, epoch_x, side_sign, pad_pt=0.26):
    """
    Physical-size non-overlapping horizontal beeswarm strictly on the outer flank.
    Preserves exact true y-coordinates; never silently falls back to a colliding slot.
    items_spec: list of (y_val, radius_pt, is_square)
    """
    sx, sy = _pt_scales(fig, ax)
    n = len(items_spec)
    # Outer flank [0.132, 0.468] stays strictly outside errorbar caps (<= 0.116)
    # and leaves >= 0.064 (~2.7 pt) gap to adjacent epoch's opposite flank.
    lo_off, hi_off = 0.132, 0.468
    grid_center = np.linspace(lo_off, hi_off, 241)
    grid_center = grid_center[np.argsort(np.abs(grid_center - 0.270))]
    grid_pack = np.linspace(lo_off, hi_off, 241)

    ys_pt = np.array([it[0] * sy for it in items_spec])
    max_cluster = max(int(np.sum(np.abs(ys_pt - y0) < 2.2)) for y0 in ys_pt) if n else 0
    # Use tight left-to-right packing when >=5 points share a narrow y-band to avoid fragmentation
    use_grid = grid_pack if max_cluster >= 5 else grid_center
    cands = epoch_x + side_sign * use_grid

    order = sorted(range(n), key=lambda i: items_spec[i][0])

    xs_out = np.empty(n, dtype=float)
    placed = []  # (x_pt, y_pt, r_pt, is_sq)
    for idx in order:
        y_val, r_pt, is_sq = items_spec[idx]
        y_pt = y_val * sy
        chosen = None
        for p_try in (pad_pt, 0.18, 0.10):
            for cand in cands:
                x_pt = cand * sx
                if all(_shapes_clear_pt(x_pt, y_pt, r_pt, is_sq, px, py, pr, psq, p_try) for px, py, pr, psq in placed):
                    chosen = cand
                    break
            if chosen is not None:
                break
        assert chosen is not None, f"Failed to find collision-free S1a slot at epoch {epoch_x}, side {side_sign}, y={y_val}"
        xs_out[idx] = chosen
        placed.append((chosen * sx, y_pt, r_pt, is_sq))
    return xs_out


def place_lane_dots_pt(fig, ax, x_vals, r_dot_pt, y_dot, y_lo, y_hi, y_bar, ci_lo, ci_hi, mean_x, r_mean_pt, is_mean_sq, pad_pt=0.45):
    """
    Physical-size non-overlapping vertical beeswarm in S1c dedicated dot lanes.
    Preserves exact true x-coordinates; strictly clears both mean/CI layer and peer dots.
    """
    sx, sy = _pt_scales(fig, ax)
    n = len(x_vals)
    grid = np.linspace(y_lo, y_hi, 121)
    grid = grid[np.argsort(np.abs(grid - y_dot))]

    xs_pt = np.array(x_vals, dtype=float) * sx
    density = [int(np.sum(np.abs(xs_pt - x0) < 3.5)) for x0 in xs_pt]
    order = sorted(range(n), key=lambda i: (-density[i], x_vals[i]))

    ys_out = np.empty(n, dtype=float)
    placed = []  # (x_pt, y_pt)
    bar_y_pt = y_bar * sy
    mean_x_pt = mean_x * sx
    ci_lo_pt, ci_hi_pt = ci_lo * sx, ci_hi * sx
    ci_half_lw_pt = 1.55 / 2.0

    for idx in order:
        x_pt = x_vals[idx] * sx
        chosen = None
        for cand_y in grid:
            y_pt = cand_y * sy
            # Clear mean marker contour
            if not _shapes_clear_pt(x_pt, y_pt, r_dot_pt, False, mean_x_pt, bar_y_pt, r_mean_pt, is_mean_sq, pad_pt + 0.15):
                continue
            # Clear horizontal CI segment
            cx = min(max(x_pt, ci_lo_pt), ci_hi_pt)
            if ((x_pt - cx) ** 2 + (y_pt - bar_y_pt) ** 2) < (r_dot_pt + ci_half_lw_pt + pad_pt) ** 2:
                continue
            # Clear previously placed peer dots
            if all(_shapes_clear_pt(x_pt, y_pt, r_dot_pt, False, px, py, r_dot_pt, False, pad_pt) for px, py in placed):
                chosen = cand_y
                break
        if chosen is None:
            for relaxed_pad in (0.25, 0.12):
                for cand_y in grid:
                    y_pt = cand_y * sy
                    if not _shapes_clear_pt(x_pt, y_pt, r_dot_pt, False, mean_x_pt, bar_y_pt, r_mean_pt, is_mean_sq, 0.45):
                        continue
                    cx = min(max(x_pt, ci_lo_pt), ci_hi_pt)
                    if ((x_pt - cx) ** 2 + (y_pt - bar_y_pt) ** 2) < (r_dot_pt + ci_half_lw_pt + 0.45) ** 2:
                        continue
                    if all(_shapes_clear_pt(x_pt, y_pt, r_dot_pt, False, px, py, r_dot_pt, False, relaxed_pad) for px, py in placed):
                        chosen = cand_y
                        break
                if chosen is not None:
                    break
        assert chosen is not None, f"Failed to find collision-free S1c slot at x={x_vals[idx]}, y_dot={y_dot}"
        ys_out[idx] = chosen
        placed.append((x_pt, chosen * sy))
    return ys_out


def draw_panel_a(fig, cache):
    gs_a = GridSpec(1, 2, figure=fig, left=0.105, right=0.985, top=0.964, bottom=0.750, wspace=0.11)
    specs = [
        ("equal_first_1s", "First 1 s equal-width splits (Olf6; paired common-mouse means)",
         ["Early\n1–2 s", "In-cue\n3–4 s", "Mid\n4–5 s", "In-resp\n6–7 s", "Late\n7–8 s"]),
        ("equal_last_1s", "Last 1 s equal-width splits (Olf6; paired common-mouse means)",
         ["Early\n2–3 s", "In-cue\n3–4 s", "Mid\n5–6 s", "In-resp\n6–7 s", "Late\n8–9 s"]),
    ]
    ep_keys = ["early", "in_samp", "mid", "in_resp", "late79"]
    xs = np.arange(len(ep_keys))
    mice = cache["meta"]["mice"]
    y_bot_lo, y_bot_hi = -1.28, 2.75
    y_top_lo, y_top_hi = 4.60, 6.45
    span_top = y_top_hi - y_top_lo  # 1.85
    span_bot = y_bot_hi - y_bot_lo  # 4.03

    # Compact crisp mouse-dot sizes (diameter ~1.6-1.7 pt = 13.5-14.2 px at 600 dpi)
    # so even 7-mouse tight Early clusters fit cleanly with 0 contour overlap & 100% exclusive ink
    S_GO_P, S_GO_U, LW_U = 2.9, 4.4, 0.65
    S_NG_P, S_NG_U = 2.6, 4.0

    for col_i, (design, title, xlabels) in enumerate(specs):
        # True equal data-unit-per-pixel height ratio across broken y-axis!
        split_gs = GridSpecFromSubplotSpec(
            2, 1, subplot_spec=gs_a[0, col_i],
            height_ratios=[span_top, span_bot], hspace=0.075,
        )
        ax_top = fig.add_subplot(split_gs[0, 0])
        ax_bot = fig.add_subplot(split_gs[1, 0], sharex=ax_top)

        d_obj = cache["panel_a"][design]
        eps = d_obj["epochs"]
        edges = d_obj["edges_dCosBG"]

        for ax in (ax_top, ax_bot):
            for xi in (1, 3):
                ax.axvspan(xi - 0.44, xi + 0.44, color=C_EVT_SHADE, zorder=0, lw=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        ax_top.spines["bottom"].set_visible(False)
        ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax_top.set_ylim(y_top_lo, y_top_hi)
        ax_top.set_yticks([5, 6])
        ax_top.tick_params(axis="y", labelsize=7.0)

        ax_bot.set_ylim(y_bot_lo, y_bot_hi)
        ax_bot.set_xlim(-0.56, 4.56)
        ax_bot.set_yticks([-1, 0, 1, 2])
        ax_bot.tick_params(axis="y", labelsize=7.0)
        ax_bot.axhline(0.0, color="#8A929A", lw=0.65, ls="--", zorder=1)
        ax_bot.axhline(1.0, color="#BCC4CC", lw=0.55, ls=":", zorder=1)
        add_break_marks(ax_top, ax_bot)

        # Common paired-mouse primary means (aligned with Fig. 3c -> matches paired BN-BG direction!)
        mean_g, sem_g, mean_n, sem_n = [], [], [], []
        for xi, ep in enumerate(ep_keys):
            eo = eps[ep]
            mean_g.append(eo["paired_mean_BG"])
            sem_g.append(eo["paired_sem_BG"])
            mean_n.append(eo["paired_mean_BN"])
            sem_n.append(eo["paired_sem_BN"])

            paired_set = set(eo["paired_mice"])
            g_items = [(m, eo["mouse_cosBG"][m]) for m in mice if eo["mouse_cosBG"][m] is not None]
            n_items = [(m, eo["mouse_cosBN"][m]) for m in mice if eo["mouse_cosBN"][m] is not None]

            # Guard: verify zero points fall inside the break gap or outside axis limits
            for _, v in g_items + n_items:
                assert not (y_bot_hi < v < y_top_lo), f"Point {v} falls inside y-axis break!"
                assert y_bot_lo < v < y_top_hi, f"Point {v} outside y-axis bounds!"

            g_bot = [(m, v) for m, v in g_items if v <= y_bot_hi]
            g_top = [(m, v) for m, v in g_items if v > y_bot_hi]
            n_bot = [(m, v) for m, v in n_items if v <= y_bot_hi]
            n_top = [(m, v) for m, v in n_items if v > y_bot_hi]

            if g_bot:
                g_specs = [
                    (v, (np.sqrt(S_GO_P) / 2.0) if (m in paired_set) else ((np.sqrt(S_GO_U) + LW_U) / 2.0), False)
                    for m, v in g_bot
                ]
                gx = place_flank_dots_pt(fig, ax_bot, g_specs, float(xi), side_sign=-1.0)
                for (m, val), xp in zip(g_bot, gx):
                    is_p = m in paired_set
                    ax_bot.scatter(
                        xp, val, s=S_GO_P if is_p else S_GO_U, marker="o",
                        facecolors=C_GO if is_p else "none",
                        edgecolors="none" if is_p else C_GO,
                        alpha=0.72 if is_p else 0.95,
                        linewidths=0.0 if is_p else LW_U,
                        zorder=4,
                    )
            for m, val in g_top:
                is_p = m in paired_set
                xp = xi - 0.24
                ax_top.scatter(
                    xp, val, s=14.0, marker="o",
                    facecolors=C_GO if is_p else "none",
                    edgecolors="white" if is_p else C_GO,
                    alpha=0.92, linewidths=0.4 if is_p else 0.95, zorder=5,
                )
                lbl_txt = fmt(val, 2, sign=True) + ("" if is_p else " (unpaired)")
                ax_top.text(
                    xp - 0.14 if xi == 4 else xp + 0.14, val, lbl_txt,
                    fontsize=5.9, color=C_GO, fontweight="bold",
                    va="center", ha="right" if xi == 4 else "left",
                )

            if n_bot:
                n_specs = [
                    (v, (np.sqrt(S_NG_P) / 2.0) if (m in paired_set) else ((np.sqrt(S_NG_U) + LW_U) / 2.0), True)
                    for m, v in n_bot
                ]
                nx = place_flank_dots_pt(fig, ax_bot, n_specs, float(xi), side_sign=+1.0)
                for (m, val), xp in zip(n_bot, nx):
                    is_p = m in paired_set
                    ax_bot.scatter(
                        xp, val, s=S_NG_P if is_p else S_NG_U, marker="s",
                        facecolors=C_NOGO if is_p else "none",
                        edgecolors="none" if is_p else C_NOGO,
                        alpha=0.72 if is_p else 0.95,
                        linewidths=0.0 if is_p else LW_U,
                        zorder=4,
                    )
            for m, val in n_top:
                is_p = m in paired_set
                xp = xi + 0.24
                ax_top.scatter(
                    xp, val, s=13.5, marker="s",
                    facecolors=C_NOGO if is_p else "none",
                    edgecolors="white" if is_p else C_NOGO,
                    alpha=0.92, linewidths=0.4 if is_p else 0.95, zorder=5,
                )

        # Wide capsize (2.0) + sleek markers (2.8/2.6) guarantee every SEM bar has visible pixels
        ax_bot.errorbar(
            xs - 0.068, mean_g, yerr=sem_g, color=C_GO, marker="o", ms=2.85, lw=1.20,
            elinewidth=0.95, capsize=2.0, mfc=C_GO, mec="white", mew=0.40, zorder=6,
        )
        ax_bot.errorbar(
            xs + 0.068, mean_n, yerr=sem_n, color=C_NOGO, marker="s", ms=2.65, lw=1.20,
            elinewidth=0.95, capsize=2.0, mfc=C_NOGO, mec="white", mew=0.40, zorder=5,
        )

        # Place per-epoch n counts strictly OUTSIDE bottom axis (zero overlap with M32 BG = -0.9905!)
        xtrans = ax_bot.get_xaxis_transform()
        for xi, ep in enumerate(ep_keys):
            eo = eps[ep]
            notes = []
            if int(eo["n_BG"]) < 9:
                notes.append(f"Go n={int(eo['n_BG'])}")
            if int(eo["n_BN"]) < 9:
                notes.append(f"No-Go n={int(eo['n_BN'])}")
            if notes:
                ax_bot.text(xi, -0.258, ", ".join(notes), transform=xtrans,
                            fontsize=5.45, color="#475569", ha="center", va="top", clip_on=False)

        # Raised compact stat boxes strictly above In-cue BN M40 (y = 1.769) -> 0 p-box contacts!
        for xi, ep in [(1, "in_samp"), (3, "in_resp")]:
            rd = eps[ep]["paired_diff_N_minus_G"]
            ax_bot.text(
                xi, 2.74, f"BN−BG\np = {fmt_p(rd['p'])}\n(paired N = {int(rd['n'])})",
                fontsize=5.35, color="#222222", ha="center", va="top", linespacing=1.06,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#D5DCE2", lw=0.42, alpha=0.92),
            )

        ax_top.set_title(title, fontsize=7.1, fontweight="bold", pad=4, loc="left")
        ax_bot.set_xticks(xs)
        ax_bot.set_xticklabels(xlabels, fontsize=7.0)

        if col_i == 0:
            ax_bot.set_ylabel("Same-epoch denoised cosine\n(unclipped, equal-scale break)", fontsize=8.0, labelpad=3)
            ax_bot.yaxis.set_label_coords(-0.155, 0.66)
            ax_top.legend(
                [mpl.lines.Line2D([], [], color=C_GO, marker="o", ms=3.5, lw=1.25, mfc=C_GO, mec="white", mew=0.4),
                 mpl.lines.Line2D([], [], color=C_NOGO, marker="s", ms=3.3, lw=1.25, mfc=C_NOGO, mec="white", mew=0.4),
                 mpl.lines.Line2D([], [], color="none", marker="o", ms=3.4, mfc="none", mec="#555555", mew=0.85)],
                ["Go (paired)", "No-Go (paired)", "Hollow: unpaired valid"],
                loc="upper left", frameon=False, fontsize=5.85, ncol=3, handlelength=1.15, columnspacing=0.65,
                bbox_to_anchor=(-0.01, 1.06),
            )
        else:
            ax_top.tick_params(axis="y", labelleft=False)
            ax_bot.tick_params(axis="y", labelleft=False)

        # Complete 4-edge transition block (ALL 4 edges show Δ, N, nominal p, and Holm-4 H!)
        e1, e2, e3, e4 = edges["Drop1"], edges["Reb1"], edges["Drop2"], edges["Reb2"]
        line1 = (f"Go Δcos: Drop1 {fmt(e1['mean'],2,True)} (N={int(e1['n'])}, p={fmt_p(e1['p'])}, H={fmt_p(e1['p_holm4'])}) · "
                 f"Reb1 {fmt(e2['mean'],2,True)} (N={int(e2['n'])}, p={fmt_p(e2['p'])}, H={fmt_p(e2['p_holm4'])})")
        line2 = (f"Drop2 {fmt(e3['mean'],2,True)} (N={int(e3['n'])}, p={fmt_p(e3['p'])}, H={fmt_p(e3['p_holm4'])}) · "
                 f"Reb2 {fmt(e4['mean'],2,True)} (N={int(e4['n'])}, p={fmt_p(e4['p'])}, H={fmt_p(e4['p_holm4'])})")
        ax_bot.text(0.0, -0.382, line1 + "\n" + line2, transform=ax_bot.transAxes,
                    fontsize=5.05, color="#333333", ha="left", va="top", linespacing=1.22, clip_on=False)

    fig.text(0.014, 0.976, "a", fontsize=10.0, fontweight="bold", va="top", ha="left")


def draw_panel_b(fig, cache):
    gs_b = GridSpec(2, 4, figure=fig, left=0.105, right=0.985, top=0.580, bottom=0.326, hspace=0.145, wspace=0.10)
    pools = [
        ("olf6", f"Olf6 ({cache['meta']['unit_counts']['olf6']:,} u, 22 sess)"),
        ("olf5", f"Olf5 (Olf6 without PIR; {cache['meta']['unit_counts']['olf5']:,} u)"),
        ("all", f"ALL ({cache['meta']['unit_counts']['all']:,} u, 26 sess)"),
        ("other", f"Other ({cache['meta']['unit_counts']['other']:,} u, 26 sess)"),
    ]
    ep_keys = ["base", "early", "in_samp", "mid", "in_resp", "late79"]
    xlabels = ["Base", "Early", "In-cue", "Mid", "In-resp", "Late"]
    xs = np.arange(len(ep_keys))
    mice = cache["meta"]["mice"]

    row_cfg = [
        ("BG", "GG", C_GO, C_GG, "GG_minus_BG", "Go test trials\nROC-AUC"),
        ("BN", "NN", C_NOGO, C_NN, "NN_minus_BN", "No-Go test trials\nROC-AUC"),
    ]

    axes = np.empty((2, 4), dtype=object)
    for ri, (k_cross, k_within, c_cross, c_within, diff_key, ylab) in enumerate(row_cfg):
        for ci, (pool, ptitle) in enumerate(pools):
            ax = fig.add_subplot(gs_b[ri, ci])
            axes[ri, ci] = ax
            pobj = cache["panel_b"][pool]

            ax.axvspan(-0.48, 0.48, color=C_BASE_SHADE, zorder=0, lw=0)
            ax.axvspan(1.60, 2.40, color=C_EVT_SHADE, zorder=0, lw=0)
            ax.axvspan(3.60, 4.40, color=C_EVT_SHADE, zorder=0, lw=0)
            ax.axhline(0.50, color="#8A929A", lw=0.65, ls="--", zorder=1)

            for m in mice:
                yc = [pobj[ep]["curves"][k_cross]["mice"][m] for ep in ep_keys]
                yw = [pobj[ep]["curves"][k_within]["mice"][m] for ep in ep_keys]
                # Guard: assert zero clipped vertices against [0.32, 1.11]
                assert min(yc) > 0.32 and max(yc) < 1.11, f"Clipped cross curve {pool}/{m}"
                assert min(yw) > 0.32 and max(yw) < 1.11, f"Clipped within curve {pool}/{m}"
                ax.plot(xs - 0.14, yc, color=c_cross, alpha=0.14, lw=0.55, zorder=2)
                ax.plot(xs + 0.14, yw, color=c_within, alpha=0.14, lw=0.55, ls="--", zorder=2)

            mc = [pobj[ep]["curves"][k_cross]["mean"] for ep in ep_keys]
            sc = [pobj[ep]["curves"][k_cross]["sem"] for ep in ep_keys]
            mw = [pobj[ep]["curves"][k_within]["mean"] for ep in ep_keys]
            sw = [pobj[ep]["curves"][k_within]["sem"] for ep in ep_keys]

            # Offset ±0.14 + sleek markers + transparent hollow squares + wide caps -> 0 touching pairs & visible short SEMs
            ax.errorbar(
                xs - 0.14, mc, yerr=sc, color=c_cross, marker="o", ms=2.5, lw=1.15,
                elinewidth=0.85, capsize=2.1, mfc=c_cross, mec="white", mew=0.35, zorder=5,
            )
            ax.errorbar(
                xs + 0.14, mw, yerr=sw, color=c_within, marker="s", ms=2.4, lw=1.12, ls="--",
                elinewidth=0.85, capsize=2.1, mfc="none", mec=c_within, mew=0.90, zorder=6,
            )

            d_in = pobj["in_samp"][diff_key]
            d_re = pobj["in_resp"][diff_key]
            txt = (f"In-cue {fmt_small(d_in['mean'],3,True)} (p={fmt_p(d_in['p'])})\n"
                   f"In-resp {fmt_small(d_re['mean'],3,True)} (p={fmt_p(d_re['p'])})")
            ax.text(
                0.98, 0.975, txt, transform=ax.transAxes, fontsize=5.25, color="#222222",
                ha="right", va="top", linespacing=1.14,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#DDE2E7", lw=0.4, alpha=0.92),
            )

            ax.set_ylim(0.32, 1.11)
            ax.set_yticks([0.4, 0.6, 0.8, 1.0])
            ax.set_xlim(-0.56, 5.56)
            ax.set_xticks(xs)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="y", labelsize=7.0)
            if ri == 0:
                ax.set_title(ptitle, fontsize=6.6, fontweight="bold", pad=4)
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xticklabels(xlabels, fontsize=7.0, rotation=34, ha="right")
            if ci == 0:
                ax.set_ylabel(ylab, fontsize=8.0, labelpad=3)
            else:
                ax.tick_params(axis="y", labelleft=False)

    fig.text(0.014, 0.646, "b", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.105, 0.644, "Cross-condition vs within-condition decoding across four population pools (ALL = Olf6 + Other; N = 9 mice)",
             fontsize=7.35, fontweight="bold", va="top", ha="left")

    leg_handles = [
        mpl.lines.Line2D([], [], color=C_GO, marker="o", ms=3.4, lw=1.2, mfc=C_GO, mec="white", mew=0.4, label="Blank → Go (BG)"),
        mpl.lines.Line2D([], [], color=C_GG, marker="s", ms=3.2, lw=1.15, ls="--", mfc="none", mec=C_GG, mew=0.9, label="Go → Go (GG)"),
        mpl.lines.Line2D([], [], color=C_NOGO, marker="o", ms=3.4, lw=1.2, mfc=C_NOGO, mec="white", mew=0.4, label="Blank → No-Go (BN)"),
        mpl.lines.Line2D([], [], color=C_NN, marker="s", ms=3.2, lw=1.15, ls="--", mfc="none", mec=C_NN, mew=0.9, label="No-Go → No-Go (NN)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.54, 0.626),
               ncol=4, frameon=False, fontsize=6.5, handlelength=1.7, columnspacing=1.1)


def draw_panel_c(fig, cache):
    gs_c = GridSpec(1, 2, figure=fig, left=0.190, right=0.985, top=0.224, bottom=0.064,
                    width_ratios=[0.46, 0.54], wspace=0.025)
    ax = fig.add_subplot(gs_c[0, 0])
    ax_tbl = fig.add_subplot(gs_c[0, 1])

    order = ["sqrt_all_gap0", "sqrt_all_gap1", "raw_all_gap0", "sqrt_qc_gap0"]
    pretty_labels = {
        "sqrt_all_gap0": "Main\n(sqrt, all blocks)",
        "sqrt_all_gap1": "Adjacent-block\nisolated (|k−j|>1)",
        "raw_all_gap0": "Raw firing rate\n(untransformed)",
        "sqrt_qc_gap0": "Waveform QC\n(n = 3,415 Olf6)",
    }
    y_base = np.arange(len(order))[::-1]

    ax.set_ylim(-0.58, 3.68)
    ax.set_xlim(-0.30, 2.48)

    ax.axvline(0.0, color="#6D7680", lw=0.8, ls="--", zorder=1)
    for ysep in [0.5, 1.5, 2.5]:
        ax.axhline(ysep, color="#E4E8EC", lw=0.65, zorder=0)
        ax_tbl.axhline(ysep, color="#E4E8EC", lw=0.65, zorder=0)

    ax_tbl.set_xlim(0.0, 1.0)
    ax_tbl.set_ylim(-0.58, 3.68)
    ax_tbl.axis("off")
    col_x = [0.02, 0.42, 0.60, 0.77]
    headers = ["Δcos [95% CI]", "N (pos)", "Exact p", "Pool (BG / BN)"]
    for cx, htxt in zip(col_x, headers):
        ax_tbl.text(cx, 3.57, htxt, fontsize=6.4, fontweight="bold", color="#222222", ha="left", va="bottom")
    ax_tbl.plot([0.0, 0.99], [3.48, 3.48], color="#333333", lw=0.65, clip_on=False)

    S_DOT_C = 3.5
    S_MEAN_C = 20.0
    r_dot_c = np.sqrt(S_DOT_C) / 2.0
    r_mean_c = (np.sqrt(S_MEAN_C) + 0.45) / 2.0

    ylabels = []
    for yi, tag in zip(y_base, order):
        vobj = cache["panel_c"][tag]
        ylabels.append(pretty_labels[tag])
        # Separate mean+CI row (y_bar) from dedicated physical-scale mouse-dot lane -> 0 bar contacts & 0 dot overlaps!
        for ep, dy_bar, dy_tbl, dy_dot, y_lo_off, y_hi_off, col, mk, is_sq in [
            ("in_samp", +0.095, +0.150, +0.305, +0.235, +0.435, C_GO, "o", False),
            ("in_resp", -0.095, -0.150, -0.305, -0.435, -0.235, C_GG, "s", True),
        ]:
            eobj = vobj["epochs"][ep]
            st = eobj["stats"]
            y_bar = yi + dy_bar
            y_tbl = yi + dy_tbl
            y_dot = yi + dy_dot
            vals = sorted(v for v in eobj["mouse_diff"].values() if v is not None)
            ys_dots = place_lane_dots_pt(
                fig, ax, vals, r_dot_c, y_dot,
                yi + y_lo_off, yi + y_hi_off,
                y_bar, st["ci_lo"], st["ci_hi"], st["mean"], r_mean_c, is_sq,
            )
            ax.scatter(vals, ys_dots, s=S_DOT_C, color=col, alpha=0.72, edgecolors="none", linewidths=0.0, zorder=4)

            ax.plot([st["ci_lo"], st["ci_hi"]], [y_bar, y_bar], color=col, lw=1.55, solid_capstyle="round", zorder=5)
            ax.scatter([st["mean"]], [y_bar], s=S_MEAN_C, marker=mk, color=col, edgecolors="white", linewidths=0.45, zorder=6)

            is_sig = st["p"] < 0.05
            tcol = col if is_sig else "#666666"
            fw = "bold" if is_sig else "normal"
            n_int = int(st["n"])
            p_int = int(st["pos"])
            ci_str = f"{fmt(st['mean'],3,True)} [{fmt(st['ci_lo'],2,True)}, {fmt(st['ci_hi'],2,True)}]"
            n_str = f"{n_int} ({p_int}/{n_int})"
            p_str = fmt_p(st["p"])
            pool_str = f"{fmt(eobj['pool_cosBG'],2)} / {fmt(eobj['pool_cosBN'],2)}"
            ax_tbl.text(col_x[0], y_tbl, ci_str, fontsize=6.1, color=tcol, fontweight=fw, ha="left", va="center")
            ax_tbl.text(col_x[1], y_tbl, n_str, fontsize=6.1, color="#222222", ha="left", va="center")
            ax_tbl.text(col_x[2], y_tbl, p_str, fontsize=6.1, color=tcol, fontweight=fw, ha="left", va="center")
            ax_tbl.text(col_x[3], y_tbl, pool_str, fontsize=6.1, color="#333333", ha="left", va="center")

    ax.set_yticks(y_base)
    ax.set_yticklabels(ylabels, fontsize=7.0, fontweight="bold", linespacing=1.10)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.tick_params(axis="x", labelsize=7.0)
    ax.set_xlabel("Paired denoised cosine diff: denCos(B, N) − denCos(B, G)", fontsize=8.0, labelpad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(0.014, 0.258, "c", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.190, 0.256, "Sensitivity of Olf6 alignment divergence across four analytical variants",
             fontsize=7.5, fontweight="bold", va="top", ha="left")
    fig.legend(
        [mpl.lines.Line2D([], [], color=C_GO, marker="o", ms=4.1, lw=1.55, mfc=C_GO, mec="white", mew=0.45),
         mpl.lines.Line2D([], [], color=C_GG, marker="s", ms=3.9, lw=1.55, mfc=C_GG, mec="white", mew=0.45)],
        ["In-cue (3–4 s)", "In-resp (6–7 s)"],
        loc="upper right", bbox_to_anchor=(0.985, 0.260), frameon=False, fontsize=6.5, ncol=2,
        handlelength=1.4, columnspacing=0.9,
    )
    fig.text(
        0.545, 0.008,
        "Note: N < 9 reflects non-positive denoised signal denominator (Main/QC 6–7 s: M36; Adjacent-block isolated 3–4 s: M40, 6–7 s: M32; Raw 6–7 s: M31, M32, M36).",
        fontsize=5.35, color="#555555", ha="center", va="bottom",
    )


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
    cache = json.loads((WORK / "figS1_plot_cache.json").read_text(encoding="utf-8"))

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
        (WORK / "FigureS1_Supp.png", dict(dpi=600)),
        (WORK / "FigureS1_Supp.pdf", dict(metadata={"CreationDate": pdf_dt})),
        (WORK / "FigureS1_Supp.svg", dict(metadata={"Date": svg_iso})),
    ]
    for path, kw in outs:
        fig.savefig(path, **kw)
        shutil.copy2(path, FIG_DIR / path.name)
    plt.close(fig)
    print(f"Rendered & synced FigureS1_Supp.{{png,pdf,svg}} (v3 Post-Audit, {svg_iso}) to {WORK} and {FIG_DIR}.")


if __name__ == "__main__":
    main()
