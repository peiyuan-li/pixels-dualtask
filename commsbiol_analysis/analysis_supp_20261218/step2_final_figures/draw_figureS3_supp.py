"""
Render Supplementary Figure 3 (Fig. S3a-b, v2 Post-Audit) from frozen figS3_plot_cache.json
Communications Biology (Nature Portfolio) vector standards:
  - 180 x 228 mm (<= 230 mm), Arial, pdf.fonttype=42, svg.fonttype='none'
  - Project SOP font sizes: panel letters 10.0 pt, axis titles 8.0 pt, tick labels 7.0 pt
  - Scheme A colorblind-safe palette
  - Panel S3a:
      * Signed denoised cosine cos(w_Mem, w_Cue) unclipped; axis directions stated
        (w_Mem: S1 - S2; w_Cue: Go - No-Go); no orthogonality claim
      * Exact 4-decimal nominal Wilcoxon p-values stacked in 3 color-coded lines per epoch
        (no ambiguous rounded '.05', pooled |cos| moved to Source Data FigS3a_Stats24)
      * Physical-scale separation: individual dots shifted left (-0.060 data units, tight jitter)
        and mean +/- SEM shifted right (+3.0 pt via ScaledTranslation) so 202/202 dots have
        clear exclusive ink and zero text collisions; N row lowered cleanly below M40 (-1.293)
  - Panel S3b:
      * 24 qualifying regions (>=5 mice, >=10 units/sess) x 5 epochs
      * Prominent '0/120 BH q < 0.05' in every column header; heavy black boxes and bold text
        removed so effect sizes display cleanly without implying FDR survival
      * Linear BD color scale (0.45-0.90, chance = 0.50 marked) eliminating piecewise distortion;
        locked diverging #2166AC <-> #F7F7F7 <-> #C84B31 (+/-0.20) for GG-BG and I
  - Single-pass export + shutil.copy2 for 100% identical dual SHA-256 across PNG/PDF/SVG
    with explicit Pacific Time (America/Los_Angeles) PDF/SVG vector metadata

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
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import ScaledTranslation

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", r"D:\Data\结题项目\DualTask_Final_Analysis_20261217"))
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Scheme A Palette
C_BLANK = "#2F3E4E"
C_NOGO = "#3B8EA5"
C_GO = "#C84B31"
C_OLF6 = "#2A6F68"
C_EVT_SHADE = "#F8ECEA"

CMAP_DIV = LinearSegmentedColormap.from_list("schemeA_div", ["#2166AC", "#F7F7F7", "#C84B31"], N=256)
# Linear sequential colormap for BD (0.45-0.90); neutral pale near 0.50, equal AUC steps = equal color steps
CMAP_BD_LIN = LinearSegmentedColormap.from_list(
    "schemeA_bd_linear",
    [
        (0.000, "#E3ECF3"),  # 0.45
        (0.111, "#F5F6F7"),  # 0.50 (chance)
        (0.333, "#F6D9CE"),  # 0.60
        (0.556, "#E39B83"),  # 0.70
        (0.778, "#C84B31"),  # 0.80
        (1.000, "#7C2010"),  # 0.90
    ],
    N=256,
)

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


def fmt_p4(p):
    if p is None or not np.isfinite(p):
        return "—"
    return fmt(p, 4, sign=False)


def _shift_errorbar_pt(eb, fig, dx_pt=3.0):
    mean_line, caps, bars = eb.lines
    shift = ScaledTranslation(dx_pt / 72.0, 0.0, fig.dpi_scale_trans)
    for artist in (mean_line, *caps, *bars):
        artist.set_transform(artist.get_transform() + shift)


def draw_panel_a(fig, cache):
    gs_a = GridSpec(1, 2, figure=fig, left=0.118, right=0.985, top=0.892, bottom=0.678, wspace=0.095)
    specs = [
        ("olf6", "Olf6 (3,521 units, 22 sessions)"),
        ("all", "ALL units (22,685 units, 26 sessions)"),
    ]
    ep_keys = ["in_samp", "mid", "in_resp", "late79"]
    ep_labels = ["In-cue\n3–4 s", "Mid\n4–6 s", "In-resp\n6–7 s", "Late\n7–9 s"]
    pairs = [
        ("BC", "Blank vs Cue (BC)", C_BLANK, "o", -0.26),
        ("GC", "Go vs Cue (GC)", C_GO, "^", 0.00),
        ("NC", "No-Go vs Cue (NC)", C_NOGO, "s", +0.26),
    ]
    xs = np.arange(len(ep_keys))
    rng = np.random.default_rng(20261221)

    for ci, (pool, title) in enumerate(specs):
        ax = fig.add_subplot(gs_a[0, ci])
        ax.axvspan(-0.44, 0.44, color=C_EVT_SHADE, zorder=0, lw=0)
        ax.axvspan(1.56, 2.44, color=C_EVT_SHADE, zorder=0, lw=0)
        ax.axhline(0.0, color="#7A838C", lw=0.75, ls="--", zorder=1)
        ax.axhline(1.0, color="#D5DCE2", lw=0.55, ls=":", zorder=1)
        ax.axhline(-1.0, color="#D5DCE2", lw=0.55, ls=":", zorder=1)

        for xi, ep in enumerate(ep_keys):
            eobj = cache["panel_a"][pool][ep]
            n_list = []
            p_vals = []
            for pk, plab, col, mk, dx in pairs:
                po = eobj[pk]
                st = po["signed_stats"]
                vals = [v for v in po["mice_signed"].values() if v is not None]
                # Separate individual dots left (-0.060 data units, tight jitter) from mean/SEM (+3.0 pt right)
                jit = rng.uniform(-0.015, 0.015, size=len(vals))
                x_pts = np.full(len(vals), xi + dx - 0.060) + jit
                ax.scatter(x_pts, vals, s=9.5, marker=mk, color=col, alpha=0.45,
                           edgecolors="none", zorder=3)
                eb = ax.errorbar(xi + dx, st["mean"], yerr=st["sem"], color=col, marker=mk, ms=4.0, lw=0,
                                 elinewidth=1.05, capsize=1.7, capthick=0.85, mfc=col, mec="white", mew=0.40, zorder=6)
                _shift_errorbar_pt(eb, fig, dx_pt=3.0)
                p_vals.append((pk, col, fmt_p4(st["p"])))
                n_list.append(str(int(st["n"])))

            # 3-line color-coded exact 4-decimal nominal p box (no ambiguous rounded .05, generous margin above +2.179)
            box_w, box_h = 0.78, 0.74
            box_y0 = 2.46
            patch = FancyBboxPatch(
                (xi - box_w / 2.0, box_y0), box_w, box_h,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                fc="white", ec="#D0D7DE", lw=0.48, alpha=0.95, zorder=5,
            )
            ax.add_patch(patch)
            for li, (pk, col, ps) in enumerate(p_vals):
                y_line = box_y0 + box_h - 0.135 - li * 0.235
                ax.text(xi, y_line, f"{pk}: {ps}", fontsize=5.15, color=col,
                        ha="center", va="center", zorder=6)

            if any(int(n) < 9 for n in n_list):
                ax.text(xi, -1.78, f"N={'/'.join(n_list)}", fontsize=5.4, color="#4B5563",
                        ha="center", va="bottom", zorder=5)

        ax.set_ylim(-1.88, 3.28)
        ax.set_yticks([-1, 0, 1, 2])
        ax.set_xlim(-0.58, 3.58)
        ax.set_xticks(xs)
        ax.set_xticklabels(ep_labels, fontsize=7.0)
        ax.tick_params(axis="y", labelsize=7.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, fontsize=7.6, fontweight="bold", loc="left", pad=4)
        if ci == 0:
            ax.set_ylabel("Signed denoised cosine\ncos(w_Mem, w_Cue) (unclipped)", fontsize=8.0, labelpad=3.5)
        else:
            ax.tick_params(axis="y", labelleft=False)

    fig.text(0.014, 0.977, "a", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.118, 0.975,
             "Signed alignment between outer-sample memory axes (w_Mem: S1 − S2) and inner-cue axis (w_Cue: Go − No-Go)",
             fontsize=7.35, fontweight="bold", va="top", ha="left")
    fig.legend(
        [mpl.lines.Line2D([], [], color=c, marker=mk, ms=4.3, lw=0, mfc=c, mec="white", mew=0.4)
         for _, _, c, mk, _ in pairs],
        [plab for _, plab, _, _, _ in pairs],
        loc="upper center", bbox_to_anchor=(0.55, 0.952), ncol=3, frameon=False, fontsize=6.6,
        handletextpad=0.35, columnspacing=1.35,
    )
    fig.text(0.55, 0.629,
             "Boxes report exact two-sided nominal Wilcoxon p vs 0 (post-hoc 24-test BH sensitivity min q = 0.4375, Holm min = 0.9375; no orthogonality established).\n"
             "Mean ± SEM offset +3.0 pt right for visibility; 14/216 cells missing (pMem ≤ 0); pooled |cos| ratios moved to Source Data FigS3a_Stats24. Early (1–3 s) precedes inner cue.",
             fontsize=5.05, color="#4B5563", ha="center", va="top", linespacing=1.28)


def draw_panel_b(fig, cache):
    pb = cache["panel_b"]
    regs = pb["regions"]
    is_olf6 = pb["is_olf6"]
    n_mice = pb["N_mice"]
    ep_labels = ["Early\n1–3 s", "In-cue\n3–4 s", "Mid\n4–6 s", "In-resp\n6–7 s", "Late\n7–9 s"]

    gs_b = GridSpec(1, 3, figure=fig, left=0.145, right=0.985, top=0.525, bottom=0.105, wspace=0.068)
    specs = [
        ("BD", "Cross-condition AUC (BD)", CMAP_BD_LIN, Normalize(vmin=0.45, vmax=0.90), False),
        ("rot_G", "Within-Go advantage (GG − BG)", CMAP_DIV, TwoSlopeNorm(vmin=-0.20, vcenter=0.0, vmax=0.20), True),
        ("rot_inter", "Cue interaction (I)", CMAP_DIV, TwoSlopeNorm(vmin=-0.20, vcenter=0.0, vmax=0.20), True),
    ]

    ims = []
    for ci, (mkey, mtitle, cmap, norm, is_signed) in enumerate(specs):
        ax = fig.add_subplot(gs_b[0, ci])
        mo = pb["matrices"][mkey]
        vals = np.array(mo["values"])

        im = ax.imshow(vals, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ims.append(im)

        # Clean effect-size display: NO black boxes and NO bold text (0/120 BH q < 0.05 in all metrics)
        for r in range(24):
            for c in range(5):
                v = vals[r, c]
                rgba = cmap(norm(v))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                tcol = "white" if lum < 0.55 else "#1A1A1A"
                if is_signed:
                    s = fmt(v, 2, sign=True)
                    s = s.replace("+0.", "+.").replace("−0.", "−.").replace("0.", ".")
                else:
                    s = fmt(v, 2, sign=False)
                ax.text(c, r, s, ha="center", va="center", fontsize=5.35, color=tcol, fontweight="normal")

        ax.set_xticks(np.arange(5))
        ax.set_xticklabels(ep_labels, fontsize=7.0)
        ax.tick_params(axis="x", length=2.2, pad=2.5)
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 24, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.45)
        ax.tick_params(which="minor", length=0)

        for idx, lbl in enumerate(ax.get_xticklabels()):
            if idx in (1, 3):
                lbl.set_color("#8B2C1B")

        ax.set_yticks(np.arange(24))
        if ci == 0:
            ylabels = [f"{r} ({n})" for r, n in zip(regs, n_mice)]
            ax.set_yticklabels(ylabels, fontsize=7.0)
            for idx, lbl in enumerate(ax.get_yticklabels()):
                if is_olf6[idx]:
                    lbl.set_fontweight("bold")
                    lbl.set_color(C_OLF6)
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)

        ax.set_title(
            f"{mtitle}\n0/120 BH q < 0.05 (min q = {fmt(mo['min_q_bh_120'], 4)})\n"
            f"nominal p < 0.05: {mo['n_nom_p05']}/120",
            fontsize=6.25, fontweight="bold", pad=4.5, linespacing=1.20,
        )

    # Colorbars cleanly below heatmaps with SOP 8.0 pt labels and 7.0 pt ticks
    cax_bd = fig.add_axes([0.155, 0.056, 0.275, 0.011])
    cb_bd = fig.colorbar(ims[0], cax=cax_bd, orientation="horizontal")
    cb_bd.set_ticks([0.50, 0.60, 0.70, 0.80, 0.90])
    cb_bd.set_ticklabels(["0.50", "0.60", "0.70", "0.80", "0.90"])
    cb_bd.ax.axvline(0.50, color="#1A1A1A", lw=0.85, ls="--")
    cb_bd.ax.tick_params(labelsize=7.0, length=2.0, pad=1.5)
    cb_bd.set_label("BD ROC-AUC (linear 0.45–0.90; chance = 0.50)", fontsize=8.0, labelpad=2.0)

    cax_diff = fig.add_axes([0.535, 0.056, 0.360, 0.011])
    cb_diff = fig.colorbar(ims[1], cax=cax_diff, orientation="horizontal")
    cb_diff.set_ticks([-0.20, -0.10, 0.0, 0.10, 0.20])
    cb_diff.set_ticklabels(["−0.20", "−0.10", "0.00", "+0.10", "+0.20"])
    cb_diff.ax.tick_params(labelsize=7.0, length=2.0, pad=1.5)
    cb_diff.set_label("ΔROC-AUC (GG − BG or interaction I)", fontsize=8.0, labelpad=2.0)

    fig.text(0.014, 0.586, "b", fontsize=10.0, fontweight="bold", va="top", ha="left")
    fig.text(0.145, 0.584,
             "Brain-wide 24 qualifying regions (≥5 mice, ≥10 units/sess) × 5 epochs (effect sizes; sorted by mid-delay BD)",
             fontsize=7.15, fontweight="bold", va="top", ha="left")
    fig.text(0.50, 0.007,
             "Bold teal labels denote Olf6 regions (TT = Taenia tecta; AON had 2 mice ≥10 u/sess, Table S1); parentheses give N mice. "
             "No cell passes 120-test BH FDR in any metric.\n"
             "30/360 cells have exact zero diffs and 37/360 have non-zero m ≤ 5 (exact two-sided p floor ≥ 0.0625). "
             "Per-cell p, q120, m, and bad-block sensitivity are in Source Data FigS3b_Stats360.",
             fontsize=4.9, color="#4B5563", ha="center", va="bottom", linespacing=1.28)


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
    cache = json.loads((WORK / "figS3_plot_cache.json").read_text(encoding="utf-8"))

    # 180 x 228 mm (<= 230 mm)
    fig = plt.figure(figsize=(180 / 25.4, 228 / 25.4), dpi=300)
    draw_panel_a(fig, cache)
    draw_panel_b(fig, cache)

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    west_sec = int(round(-now_pt.utcoffset().total_seconds()))
    pdf_dt = now_pt.replace(tzinfo=_PdfPtTzWorkaround(west_sec))
    svg_iso = now_pt.isoformat(timespec="seconds")

    # Export each format ONCE to WORK and copy2 to FIG_DIR -> 100% identical dual SHA-256!
    outs = [
        (WORK / "FigureS3_Supp.png", dict(dpi=600)),
        (WORK / "FigureS3_Supp.pdf", dict(metadata={"CreationDate": pdf_dt})),
        (WORK / "FigureS3_Supp.svg", dict(metadata={"Date": svg_iso})),
    ]
    for path, kw in outs:
        fig.savefig(path, **kw)
        shutil.copy2(path, FIG_DIR / path.name)
    plt.close(fig)
    print(f"Rendered & synced FigureS3_Supp.{{png,pdf,svg}} (v2 Post-Audit, {svg_iso}) to {WORK} and {FIG_DIR}.")


if __name__ == "__main__":
    main()
