"""
Figure 1 Publication-Grade Vector Renderer (Communications Biology, v3.4 Pure-Vector Fig. 1a)
Reads ONLY frozen cache:
  <OUT_ROOT>\\analysis_fig1_20261217\\step2_final_figures\\fig1_plot_cache.json
Panel a rig schematic is drawn 100% programmatically as pure matplotlib vector primitives
(zero raster images, zero generative AI; complies with Nature Portfolio / Springer Nature AI policy).

v3.4 Revision (2026-12-22 PT):
  - 1a: Shifted the 4x Neuropixels probe bundle, dorsal brain outline, and headbar clamp
        posteriorly/dorsally so all 4 shanks stay cleanly behind the eye (pure-code clearance
        assertion >= 0.18 data units from eye outer contour); shifted right-box condition
        descriptions slightly left to preserve clean right margin after "withhold". Panels b-e
        remain untouched.

v3.3 Revision (2026-12-22 PT):
  - 1a: Replaced AI-generated raster mouse illustration with crisp, programmatic pure-vector
        head-fixed mouse + acrylic restraint tube + headpost + 4x Neuropixels probes + odor
        delivery nozzle + capacitive lickport schematic. Zero changes to any statistical panel
        (Panels b-e and Panel a timeline/structure remain byte-for-byte faithful to v3.2).

v3.2 Audit Revisions (2026-12-18 PT):
  - 1a: Readable epoch names harmonized with Fig. 3 (Base, Early, In-cue, Mid, In-resp, Late);
        explicit "ER" / "T3 cue + early response" label (avoiding full scoring window ambiguity).
  - 1c: Trial-unit inset ("Trials with >=1 onset") strictly left of x = 6.0 s (zero overlap
        with red Go peak at 6.875 s); larger inset font; readable top epoch labels.
  - 1d: Explicitly notes 5th metric (outer lick rate) in 5-metric Holm subtitle.
  - 1e: Exact sample consistency under every statistical bracket — 4 main N=9 bars/groups on
        left of vertical dashed divider, and explicit paired 6-mouse (14 complete-pair sessions,
        n=1,031 CR vs n=69 FA) connected-line comparisons with BOTH endpoints plotted on right
        in e1 (lick rate), e3a (d'), and e3b (c). Internal code tokens replaced with clean English.

Palette: Scheme A (Nature Editorial — Slate / Steel Cerulean / Vermilion Coral)
Canvas: 180 mm x 212 mm, Arial, pdf.fonttype=42, svg.fonttype='none', 600 DPI PNG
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
from matplotlib.path import Path as MplPath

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
    "font.size": 7.4,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

# Scheme A — Locked Independent Communications Biology Palette
COL = {
    "Blank": "#2F3E4E",
    "No-Go": "#3B8EA5",
    "Go": "#C84B31",
    "GG": "#7A5195",
    "NN": "#1D5B79",
    "Go_Lick": "#C84B31",
    "Go_NoLick": "#D9A05B",
    "NoGo_CR": "#3B8EA5",
    "NoGo_FA": "#BC6C8A",
    "Olf6": "#2A6F68",
    "Olf5": "#7FA99B",
    "PIR": "#C88A2E",
    "Other": "#8D99AE",
    "GrayLine": "#B8C0CC",
}

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))
BASE_DIR = OUT_ROOT / "analysis_fig1_20261217" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
CACHE_PATH = BASE_DIR / "fig1_plot_cache.json"


def style_ax(ax, grid_y=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, linestyle=":", linewidth=0.45, color="#D5DCE4", alpha=0.85)
        ax.set_axisbelow(True)


def add_panel_label(ax, label, dx=-0.10, dy=1.06):
    ax.text(dx, dy, label, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            va="bottom", ha="left", color="#111111")


def _cubic_patch(ax, verts, codes, **kw):
    path = MplPath(verts, codes)
    patch = patches.PathPatch(path, **kw)
    ax.add_patch(patch)
    return patch


def draw_vector_mouse_rig(ax):
    """Draw a clean, publication-grade pure-vector head-fixed mouse + 4x Neuropixels rig schematic.
    Coordinate space: xlim(0, 10), ylim(0, 7.6), nearly isotropic (~42 x 30 mm on canvas).
    """
    ax.axis("off")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 7.6)

    M = MplPath.MOVETO
    C = MplPath.CURVE4
    L = MplPath.LINETO
    Z = MplPath.CLOSEPOLY

    # --- 1. Acrylic restraint tube (back wall + rear ellipse) ---
    tube_x0, tube_x1 = 0.45, 5.25
    tube_y0, tube_y1 = 1.48, 4.32
    tube_yc = 0.5 * (tube_y0 + tube_y1)
    tube_h = tube_y1 - tube_y0
    # Back inner fill of cylinder
    ax.add_patch(patches.Rectangle(
        (tube_x0, tube_y0), tube_x1 - tube_x0, tube_h,
        fc="#EEF3F7", ec="none", alpha=0.72, zorder=1
    ))
    # Rear opening ellipse
    ax.add_patch(patches.Ellipse(
        (tube_x0, tube_yc), width=0.58, height=tube_h,
        fc="#E2EAF1", ec="#7A8899", lw=0.75, zorder=1.5
    ))
    # Floor shadow stripe inside tube
    ax.add_patch(patches.Rectangle(
        (tube_x0, tube_y0), tube_x1 - tube_x0, 0.34,
        fc="#DCE4EC", ec="none", alpha=0.65, zorder=1.6
    ))

    # --- 2. Mouse tail (curled smoothly at rear of tube) ---
    tail_v = [
        (1.65, 2.02),
        (1.00, 2.10), (0.68, 1.80), (0.98, 1.62),
        (1.42, 1.48), (2.25, 1.56), (2.95, 1.56),
        (2.95, 1.67),
        (2.22, 1.68), (1.46, 1.62), (1.16, 1.72),
        (1.00, 1.82), (1.22, 1.94), (1.72, 1.88),
        (1.65, 2.02),
    ]
    tail_c = [M, C, C, C, C, C, C, L, C, C, C, C, C, C, Z]
    _cubic_patch(ax, tail_v, tail_c, fc="#DFB4B6", ec="#7A5A5E", lw=0.65, zorder=2.2)

    # --- 3. Mouse body + head (smooth continuous cubic Bezier silhouette) ---
    body_v = [
        # Start at rump base
        (1.52, 1.88),
        # Rear haunch & arched dorsal back
        (1.55, 3.05), (2.45, 3.92), (3.65, 3.90),
        # Shoulder dipping slightly toward neck
        (4.35, 3.88), (4.80, 3.74), (5.20, 3.82),
        # Dorsal cranium (slightly flattened top for probe entry)
        (5.68, 3.98), (6.32, 3.94), (6.82, 3.60),
        # Snout bridge to nose tip
        (7.12, 3.42), (7.36, 3.24), (7.38, 3.06),
        # Mouth / lower jaw curving back under chin
        (7.36, 2.88), (7.05, 2.74), (6.60, 2.66),
        # Throat & chest
        (6.08, 2.58), (5.68, 2.40), (5.42, 2.12),
        # Belly back to rump
        (4.70, 1.76), (2.90, 1.74), (1.52, 1.88),
        (1.52, 1.88),
    ]
    body_c = [M, C, C, C, C, C, C, C, C, C, C, C, C, C, C, C, C, C, C, C, C, C, Z]
    _cubic_patch(ax, body_v, body_c, fc="#6E7887", ec="#2F3E4E", lw=0.90, zorder=3.0)

    # Subtle dorsal highlight along back/head for clean editorial depth
    hi_v = [
        (2.15, 3.35),
        (2.85, 3.76), (3.85, 3.76), (4.70, 3.62),
    ]
    _cubic_patch(ax, hi_v, [M, C, C, C], fc="none", ec="#98A3B3", lw=0.70, alpha=0.7, zorder=3.1)

    # Hind & front paws (clean minimal vector shapes)
    ax.add_patch(patches.Ellipse((2.75, 1.76), width=0.68, height=0.22, angle=-4,
                                 fc="#DFB4B6", ec="#5C4B51", lw=0.55, zorder=3.2))
    ax.add_patch(patches.Ellipse((5.32, 1.92), width=0.56, height=0.20, angle=-12,
                                 fc="#DFB4B6", ec="#5C4B51", lw=0.55, zorder=3.2))
    ax.add_patch(patches.Ellipse((5.85, 2.16), width=0.52, height=0.18, angle=-16,
                                 fc="#DFB4B6", ec="#5C4B51", lw=0.55, zorder=3.2))

    # --- 4. Translucent cortical/brain outline inside cranium (dorsal, clear of eye) ---
    brain_v = [
        (5.48, 3.54),
        (5.54, 3.88), (6.02, 3.92), (6.30, 3.74),
        (6.34, 3.52), (6.00, 3.42), (5.60, 3.44),
        (5.48, 3.54),
    ]
    _cubic_patch(ax, brain_v, [M, C, C, C, C, C, C, Z],
                 fc="#E0ECEA", ec="#2A6F68", lw=0.55, ls="--", alpha=0.55, zorder=3.3)

    # --- 5. Ear, eye, nose tip, whiskers ---
    ax.add_patch(patches.Ellipse((5.16, 3.74), width=0.54, height=0.76, angle=24,
                                 fc="#7E8897", ec="#2F3E4E", lw=0.75, zorder=3.6))
    ax.add_patch(patches.Ellipse((5.16, 3.70), width=0.32, height=0.50, angle=24,
                                 fc="#DFB4B6", ec="none", alpha=0.88, zorder=3.7))
    # Glossy eye
    eye_cx, eye_cy, eye_r = 6.48, 3.34, 0.13
    ax.add_patch(patches.Circle((eye_cx, eye_cy), radius=eye_r, fc="#18202A", ec="#2F3E4E", lw=0.4, zorder=4.0))
    ax.add_patch(patches.Circle((eye_cx + 0.04, eye_cy + 0.04), radius=0.042, fc="#FFFFFF", ec="none", zorder=4.1))
    # Nose tip
    ax.add_patch(patches.Ellipse((7.34, 3.06), width=0.14, height=0.17, angle=-15,
                                 fc="#D98B96", ec="#7A4C54", lw=0.45, zorder=4.1))
    # Whiskers
    for (wx0, wy0), (wx1, wy1) in [
        ((7.12, 3.16), (7.64, 3.42)),
        ((7.14, 3.06), (7.72, 3.14)),
        ((7.10, 2.94), (7.58, 2.74)),
        ((6.96, 2.88), (7.28, 2.48)),
    ]:
        ax.plot([wx0, wx1], [wy0, wy1], color="#2F3E4E", lw=0.45, alpha=0.75, zorder=4.2)

    # --- 6. Acrylic tube front rim & translucent overlay (wraps around body) ---
    ax.plot([tube_x0, tube_x1], [tube_y1, tube_y1], color="#6C7C8E", lw=0.90, zorder=4.4)
    ax.plot([tube_x0, tube_x1], [tube_y0, tube_y0], color="#6C7C8E", lw=0.90, zorder=4.4)
    # Subtle glass glare line near top of cylinder
    ax.plot([tube_x0 + 0.25, tube_x1 - 0.15], [tube_y1 - 0.24, tube_y1 - 0.24],
            color="#FFFFFF", lw=1.2, alpha=0.75, zorder=4.5)
    # Front opening ellipse (partial foreground wrap)
    ax.add_patch(patches.Ellipse(
        (tube_x1, tube_yc), width=0.58, height=tube_h,
        fc="none", ec="#6C7C8E", lw=0.85, zorder=4.6
    ))

    # --- 7. Head-fixation bar & stainless clamp near lambda ---
    # Skull plate posterior to probe window
    ax.add_patch(patches.FancyBboxPatch(
        (5.12, 3.84), 0.38, 0.15, boxstyle="round,pad=0.03",
        fc="#B8C2CC", ec="#2F3E4E", lw=0.65, zorder=4.8
    ))
    # L-shaped steel headbar to mount block
    bar_pts = [(5.30, 3.99), (5.20, 4.78), (4.58, 4.78)]
    ax.plot([p[0] for p in bar_pts], [p[1] for p in bar_pts],
            color="#2F3E4E", lw=2.4, solid_capstyle="round", solid_joinstyle="round", zorder=4.7)
    ax.plot([p[0] for p in bar_pts], [p[1] for p in bar_pts],
            color="#CBD5E1", lw=1.2, solid_capstyle="round", solid_joinstyle="round", zorder=4.75)
    # Clamp block on tube top
    ax.add_patch(patches.FancyBboxPatch(
        (4.24, 4.52), 0.50, 0.44, boxstyle="round,pad=0.04",
        fc="#9AA5B1", ec="#2F3E4E", lw=0.7, zorder=4.9
    ))
    ax.add_patch(patches.Circle((4.49, 4.74), radius=0.08, fc="#E2E8F0", ec="#2F3E4E", lw=0.5, zorder=5.0))

    # --- 8. Four Neuropixels 1.0 probes (fanned shanks + PCB headstages) ---
    # Each probe: (tip_x, tip_y, top_x, top_y) — all cleanly posterior/dorsal to eye
    probes = [
        (5.64, 3.54, 5.26, 5.95),
        (5.82, 3.56, 5.75, 6.08),
        (6.00, 3.56, 6.25, 6.08),
        (6.18, 3.54, 6.74, 5.95),
    ]
    for tx, ty, bx, by in probes:
        vx, vy = bx - tx, by - ty
        t_proj = float(np.clip(((eye_cx - tx) * vx + (eye_cy - ty) * vy) / (vx * vx + vy * vy), 0.0, 1.0))
        px, py = tx + t_proj * vx, ty + t_proj * vy
        clearance = float(np.hypot(px - eye_cx, py - eye_cy)) - eye_r
        assert clearance >= 0.18, f"Probe ({tx},{ty})->({bx},{by}) too close to eye: clearance={clearance:.4f}"
    for tx, ty, bx, by in probes:
        dx, dy = bx - tx, by - ty
        ang = np.degrees(np.arctan2(dy, dx))
        # Tapered silicon shank entering brain
        ax.plot([tx, bx], [ty, by], color="#2A6F68", lw=1.05, solid_capstyle="round", zorder=5.2)
        # Subtle gold active-site tip segment inside brain
        ix = tx + 0.16 * dx
        iy = ty + 0.16 * dy
        ax.plot([tx, ix], [ty, iy], color="#C88A2E", lw=0.95, solid_capstyle="round", zorder=5.3)
        # Headstage / PCB base oriented along probe axis
        ux, uy = dx / np.hypot(dx, dy), dy / np.hypot(dx, dy)
        nx, ny = -uy, ux
        w_hs, h_hs = 0.16, 0.68
        # Build oriented quad for headstage
        p0 = (bx - w_hs * nx, by - w_hs * ny)
        p1 = (bx + w_hs * nx, by + w_hs * ny)
        p2 = (bx + h_hs * ux + w_hs * 1.15 * nx, by + h_hs * uy + w_hs * 1.15 * ny)
        p3 = (bx + h_hs * ux - w_hs * 1.15 * nx, by + h_hs * uy - w_hs * 1.15 * ny)
        ax.add_patch(patches.Polygon([p0, p1, p2, p3], closed=True,
                                     fc="#2F3E4E", ec="#1A242F", lw=0.60, zorder=5.4))
        # Teal collar at probe base
        c_h = 0.16
        cp2 = (bx + c_h * ux + w_hs * 1.03 * nx, by + c_h * uy + w_hs * 1.03 * ny)
        cp3 = (bx + c_h * ux - w_hs * 1.03 * nx, by + c_h * uy - w_hs * 1.03 * ny)
        ax.add_patch(patches.Polygon([p0, p1, cp2, cp3], closed=True,
                                     fc="#2A6F68", ec="none", zorder=5.5))

    # --- 9. Odor delivery nozzle & airflow streamlines ---
    noz_x0, noz_x1 = 8.32, 9.85
    noz_y0, noz_y1 = 2.94, 3.38
    ax.add_patch(patches.Rectangle(
        (noz_x0, noz_y0), noz_x1 - noz_x0, noz_y1 - noz_y0,
        fc="#3B8EA5", ec="#2F3E4E", lw=0.75, zorder=4.5
    ))
    # Metallic highlight stripe on nozzle
    ax.add_patch(patches.Rectangle(
        (noz_x0 + 0.05, noz_y1 - 0.14), noz_x1 - noz_x0 - 0.08, 0.07,
        fc="#9AD0DE", ec="none", alpha=0.8, zorder=4.6
    ))
    ax.add_patch(patches.Ellipse(
        (noz_x0, 0.5 * (noz_y0 + noz_y1)), width=0.14, height=noz_y1 - noz_y0,
        fc="#1D5B79", ec="#2F3E4E", lw=0.70, zorder=4.7
    ))
    # Odorant airflow curves (cerulean & vermilion matching No-Go / Go Scheme A)
    puff1 = [(8.18, 3.24), (7.92, 3.38), (7.76, 3.32), (7.64, 3.20)]
    puff2 = [(8.18, 3.12), (7.90, 3.14), (7.74, 3.06), (7.54, 3.08)]
    puff3 = [(8.18, 2.98), (7.94, 2.86), (7.78, 2.90), (7.64, 2.96)]
    _cubic_patch(ax, puff1, [M, C, C, C], fc="none", ec=COL["No-Go"], lw=0.80, zorder=4.8)
    _cubic_patch(ax, puff2, [M, C, C, C], fc="none", ec=COL["Blank"], lw=0.75, zorder=4.8)
    _cubic_patch(ax, puff3, [M, C, C, C], fc="none", ec=COL["Go"], lw=0.80, zorder=4.8)

    # --- 10. Capacitive water spout / lickport + water droplet ---
    sp_pts = [(7.18, 2.54), (7.86, 1.96), (8.16, 1.42)]
    ax.plot([p[0] for p in sp_pts], [p[1] for p in sp_pts],
            color="#2F3E4E", lw=3.2, solid_capstyle="butt", solid_joinstyle="round", zorder=4.5)
    ax.plot([p[0] for p in sp_pts], [p[1] for p in sp_pts],
            color="#7B8B9C", lw=1.7, solid_capstyle="butt", solid_joinstyle="round", zorder=4.6)
    ax.add_patch(patches.Circle((7.16, 2.55), radius=0.075, fc="#1D5B79", ec="#2F3E4E", lw=0.45, zorder=4.7))
    # Water droplet hanging cleanly at spout tip (2 cubic Bezier curves + CLOSEPOLY = 8 verts)
    drop_v = [
        (7.10, 2.48),
        (7.01, 2.28), (6.93, 2.06), (7.10, 2.00),
        (7.27, 2.06), (7.19, 2.28), (7.10, 2.48),
        (7.10, 2.48),
    ]
    _cubic_patch(ax, drop_v, [M, C, C, C, C, C, C, Z],
                 fc="#A7D8E6", ec="#3B8EA5", lw=0.60, zorder=4.8)

    # --- 11. Crisp Labels (zero overlap with artwork) ---
    ax.text(6.02, 7.42, "4× Neuropixels probes", ha="center", va="top",
            fontsize=6.2, fontweight="bold", color="#2A6F68")
    ax.text(9.05, 4.48, "Odor\nnozzle", ha="center", va="center",
            fontsize=5.55, color="#2F3E4E",
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.88))
    ax.text(9.75, 0.56, "Lickport (30 kHz bit 0)", ha="right", va="center",
            fontsize=5.55, color="#3B8EA5",
            bbox=dict(boxstyle="round,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.88))


def add_bracket(ax, x1, x2, y, h, text, fontsize=5.8, color="#222222"):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.65, color=color, clip_on=False)
    ax.text((x1 + x2) / 2.0, y + h + h * 0.25, text, ha="center", va="bottom",
            fontsize=fontsize, color=color)


def draw_panel_a(fig, gs_slot):
    sub = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_slot,
                                           height_ratios=[1.12, 1.05], width_ratios=[1.0, 1.15],
                                           hspace=0.14, wspace=0.05)
    ax_rig = fig.add_subplot(sub[0, 0])
    ax_mat = fig.add_subplot(sub[0, 1])
    ax_tl = fig.add_subplot(sub[1, :])

    add_panel_label(ax_rig, "a", dx=-0.12, dy=1.04)

    # --- Top-left: Pure-vector head-fixed mouse + 4-probe Neuropixels schematic ---
    draw_vector_mouse_rig(ax_rig)

    # --- Top-right: 6-Condition Trial Structure Table ---
    ax_mat.axis("off")
    ax_mat.set_xlim(0, 13.30)
    ax_mat.set_ylim(0, 7.6)
    ax_mat.text(0.15, 7.42, "Nested ODPA + ODR structure", fontsize=6.8, fontweight="bold", color="#111111", va="top")

    ax_mat.add_patch(patches.FancyBboxPatch((0.15, 4.45), 12.92, 2.25, boxstyle="round,pad=0.14",
                                            fc="#F7F8FA", ec="#CBD3DC", lw=0.6))
    ax_mat.text(0.45, 6.45, "Outer ODPA (all trials)", fontsize=6.0, fontweight="bold", color="#2F3E4E", va="top")
    ax_mat.text(0.45, 5.62, "S1 (Ethyl prop.) / S2 (Propyl acet.)", fontsize=5.5, color="#333333", va="top")
    ax_mat.text(0.45, 4.95, "Rewarded pairs: S1–T1, S2–T2", fontsize=5.5, color="#333333", va="top")

    ax_mat.add_patch(patches.FancyBboxPatch((0.15, 0.35), 12.92, 3.75, boxstyle="round,pad=0.14",
                                            fc="#FFFFFF", ec="#CBD3DC", lw=0.6))
    ax_mat.text(0.45, 3.88, "Inner ODR (242 complete 24-trial blocks)", fontsize=5.85, fontweight="bold", color="#2F3E4E", va="top")
    conds = [
        ("Blank (1/3)", "No inner odor or T3 cue", COL["Blank"], 2.90),
        ("No-Go (1/3)", "S4 (1-Butanol) + T3 → withhold", COL["No-Go"], 1.92),
        ("Go (1/3)", "S3 (Propyl form.) + T3 → lick", COL["Go"], 0.94),
    ]
    for cname, desc, c_hex, yy in conds:
        ax_mat.add_patch(patches.Rectangle((0.38, yy - 0.16), 0.34, 0.46, fc=c_hex, ec="none"))
        ax_mat.text(0.86, yy + 0.07, cname, fontsize=5.50, fontweight="bold", color=c_hex, va="center")
        ax_mat.text(4.56, yy + 0.07, desc, fontsize=5.22, color="#333333", va="center")

    # --- Bottom: Unified Timeline (-3 to 11.5 s) ---
    ax_tl.axis("off")
    ax_tl.set_xlim(-3.3, 11.6)
    ax_tl.set_ylim(-0.05, 4.55)

    y_out = 2.95
    y_in = 1.78
    ax_tl.plot([-3.0, 11.2], [y_out, y_out], color="#2F3E4E", lw=0.85, zorder=1)
    ax_tl.plot([-3.0, 11.2], [y_in, y_in], color="#8D99AE", lw=0.75, ls="--", zorder=1)
    ax_tl.text(-3.18, y_out, "Outer", ha="right", va="center", fontsize=6.1, fontweight="bold", color="#2F3E4E")
    ax_tl.text(-3.18, y_in, "Inner", ha="right", va="center", fontsize=6.1, fontweight="bold", color="#555E6B")

    outer_blocks = [
        (0.0, 1.0, "S1/S2\n1 s", "#2F3E4E", "#FFFFFF"),
        (9.0, 1.0, "T1/T2\n1 s", "#2F3E4E", "#FFFFFF"),
        (10.0, 1.0, "Resp\n1 s", "#DCE3EB", "#2F3E4E"),
    ]
    for x0, w, lbl, fc, tc in outer_blocks:
        ax_tl.add_patch(patches.FancyBboxPatch((x0, y_out - 0.36), w, 0.72, boxstyle="round,pad=0.04",
                                               fc=fc, ec="#2F3E4E", lw=0.65, zorder=3))
        ax_tl.text(x0 + w / 2.0, y_out, lbl, ha="center", va="center", fontsize=5.6, fontweight="bold", color=tc, zorder=4)

    ax_tl.annotate("", xy=(9.0, 3.68), xytext=(1.0, 3.68),
                   arrowprops=dict(arrowstyle="<->", color="#555E6B", lw=0.65))
    ax_tl.text(5.0, 3.82, "8 s outer working-memory delay", ha="center", va="bottom",
               fontsize=6.1, color="#2F3E4E", fontweight="bold")

    # Inner odor S3/S4 (3-4 s)
    ax_tl.add_patch(patches.Rectangle((3.0, y_in), 1.0, 0.36, fc=COL["Go"], ec="#FFFFFF", lw=0.4, zorder=3))
    ax_tl.add_patch(patches.Rectangle((3.0, y_in - 0.36), 1.0, 0.36, fc=COL["No-Go"], ec="#FFFFFF", lw=0.4, zorder=3))
    ax_tl.add_patch(patches.Rectangle((3.0, y_in - 0.36), 1.0, 0.72, fc="none", ec="#222222", lw=0.55, zorder=4))
    ax_tl.text(3.5, y_in + 0.18, "S3 Go", ha="center", va="center", fontsize=5.15, fontweight="bold", color="#FFFFFF", zorder=5)
    ax_tl.text(3.5, y_in - 0.18, "S4 NG", ha="center", va="center", fontsize=5.15, fontweight="bold", color="#FFFFFF", zorder=5)

    # T3 cue (6.0-6.5) + early response (6.5-7.0) — explicit "ER" + "T3 cue + early response"
    ax_tl.add_patch(patches.Rectangle((6.0, y_in - 0.36), 0.5, 0.72, fc="#5E6D7E", ec="#222222", lw=0.55, zorder=3))
    ax_tl.text(6.25, y_in, "T3", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#FFFFFF", zorder=4)
    ax_tl.add_patch(patches.Rectangle((6.5, y_in - 0.36), 0.5, 0.72, fc="#F3D8D0", ec=COL["Go"], lw=0.55, zorder=3))
    ax_tl.text(6.75, y_in, "ER", ha="center", va="center", fontsize=4.85, fontweight="bold", color=COL["Go"], zorder=4)
    ax_tl.text(6.5, y_in + 0.44, "T3 cue + early response", ha="center", va="bottom", fontsize=5.2, color="#444D5A")

    # Analysis epoch brackets along bottom (harmonized with Fig. 3 clean English names)
    epochs_bar = [
        (-3.0, -1.0, "Base", "#EDF0F3", "#555E6B"),
        (1.0, 3.0, "Early", "#E6ECF2", "#2F3E4E"),
        (3.0, 4.0, "In-\ncue", "#F9E2DC", COL["Go"]),
        (4.0, 6.0, "Mid", "#E4F1F4", "#1D5B79"),
        (6.0, 7.0, "In-\nresp", "#F9E2DC", COL["Go"]),
        (7.0, 9.0, "Late", "#E6ECF2", "#2F3E4E"),
    ]
    for x0, x1, elbl, fc, tc in epochs_bar:
        ax_tl.add_patch(patches.Rectangle((x0 + 0.04, 0.44), (x1 - x0) - 0.08, 0.62,
                                          fc=fc, ec=tc, lw=0.5))
        ax_tl.text((x0 + x1) / 2.0, 0.75, elbl, ha="center", va="center",
                   fontsize=5.15 if "\n" in elbl else 5.6, fontweight="bold", color=tc, linespacing=0.95)

    for tv in [-3, -1, 0, 1, 3, 4, 6, 7, 9, 10, 11]:
        ax_tl.plot([tv, tv], [0.26, 0.38], color="#444444", lw=0.6)
        ax_tl.text(tv, 0.20, f"{tv}", ha="center", va="top", fontsize=5.65, color="#333333")
    ax_tl.text(11.35, 0.20, "s", ha="left", va="top", fontsize=5.75, color="#333333")


def draw_panel_b(ax, pb):
    add_panel_label(ax, "b", dx=-0.18, dy=1.05)
    recs = pb["top28"]
    other = pb["other19_summary"]

    labels, qc_vals, nonqc_vals, colors, mice_txt = [], [], [], [], []
    for r in recs:
        reg = r["region"]
        labels.append("TT (Taenia tecta)" if reg == "TT" else reg)
        qc_vals.append(r["n_units_qc"])
        nonqc_vals.append(r["n_units_total"] - r["n_units_qc"])
        if reg == "PIR":
            colors.append(COL["PIR"])
        elif r["is_olf6"]:
            colors.append(COL["Olf6"])
        else:
            colors.append(COL["Other"])
        mice_txt.append(f"N={r['n_mice_total']}")

    labels.append(other["label"])
    qc_vals.append(other["n_units_qc"])
    nonqc_vals.append(other["n_units_total"] - other["n_units_qc"])
    colors.append("#B9C2CF")
    mice_txt.append("19 reg")

    y = np.arange(len(labels))[::-1]
    h = 0.72
    ax.barh(y, qc_vals, height=h, color=colors, edgecolor="none")
    ax.barh(y, nonqc_vals, left=qc_vals, height=h, color=colors, alpha=0.32, edgecolor="none")

    for yi, qv, nqv, mt, c in zip(y, qc_vals, nonqc_vals, mice_txt, colors):
        ax.text(qv + nqv + 40, yi, mt, va="center", ha="left", fontsize=5.2,
                color="#222222" if c != "#B9C2CF" else "#555555")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.45)
    for tick, r_col in zip(ax.get_yticklabels(), colors):
        if r_col in (COL["Olf6"], COL["PIR"]):
            tick.set_fontweight("bold")
            tick.set_color(r_col)

    ax.set_xlim(0, 2950)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.set_xlabel("Single units recorded (cumulative across 26 sessions)", fontsize=6.9)
    style_ax(ax, grid_y=False)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.45, color="#D5DCE4")
    ax.set_axisbelow(True)

    ax.set_title("47 cumulative regions · 22,685 units (21,516 QC)\n9 mice · 26 sessions · 100/104 valid tracks",
                 fontsize=6.4, fontweight="bold", color="#222222", pad=4, loc="left", linespacing=1.2)

    leg_handles = [
        patches.Patch(fc=COL["PIR"], label="PIR (Olf6)"),
        patches.Patch(fc=COL["Olf6"], label="Other Olf6"),
        patches.Patch(fc=COL["Other"], label="Other regions"),
        patches.Patch(fc="#555555", alpha=0.30, label="Non-QC cap"),
    ]
    ax.legend(handles=leg_handles, loc="lower right", frameon=True, facecolor="#FFFFFF",
              edgecolor="#D5DCE4", framealpha=0.94, fontsize=5.5, handlelength=1.0,
              borderpad=0.35, labelspacing=0.25)


def draw_panel_c(ax, pc):
    add_panel_label(ax, "c", dx=-0.13, dy=1.09)

    ax.axvspan(0.0, 1.0, color="#EEF1F4", alpha=0.9, zorder=0)
    ax.axvspan(3.0, 4.0, color="#F9E2DC", alpha=0.55, zorder=0)
    ax.axvspan(4.0, 6.0, color="#E4F1F4", alpha=0.55, zorder=0)
    ax.axvspan(6.0, 7.0, color="#F9E2DC", alpha=0.55, zorder=0)
    ax.axvspan(9.0, 10.0, color="#EEF1F4", alpha=0.9, zorder=0)

    for gname, lw, ls in [("Blank", 1.25, "--"), ("No-Go", 1.45, "-"), ("Go", 1.55, "-")]:
        d = pc["curves"][gname]
        t = np.array(d["t_center"])
        m = np.array(d["mean"]) * 100.0
        s = np.array(d["sem"]) * 100.0
        ax.fill_between(t, np.clip(m - s, 0, 100), np.clip(m + s, 0, 100),
                        color=COL[gname], alpha=0.18, lw=0, zorder=2)
        ax.plot(t, m, color=COL[gname], lw=lw, ls=ls, label=gname, zorder=3)

    # Clean publication epoch labels along top band (no code tokens)
    for xc, txt, tc in [
        (0.5, "S1/S2", "#2F3E4E"), (3.5, "In-cue", COL["Go"]), (5.0, "Mid", "#1D5B79"),
        (6.5, "T3+resp", COL["Go"]), (9.5, "T1/T2", "#2F3E4E"),
    ]:
        ax.text(xc, 104.5, txt, ha="center", va="top", fontsize=5.55, fontweight="bold", color=tc)

    # Compact trial-unit inset strictly within x < 5.6 s (zero occlusion of Go peak at 6.875 s)
    cnt = pc["counts_all"]
    box_txt = (
        f"Trials with ≥1 lick onset\n"
        f"(N = 7 mice, 23 sessions)\n"
        f"Dual 4–6 s: {cnt['dual_4_6s_trials']}/{cnt['dual_n']:,}\n"
        f"Dual 3–4 s: {cnt['dual_3_4s_trials']}/{cnt['dual_n']:,}\n"
        f"Dual 0–6 s: {cnt['dual_0_6s_trials']}/{cnt['dual_n']:,}\n"
        f"Blank 4–6 s: {cnt['blank_4_6s_trials']}/{cnt['blank_n']:,}"
    )
    ax.text(0.022, 0.855, box_txt, transform=ax.transAxes, ha="left", va="top", fontsize=5.85,
            color="#222222", linespacing=1.28, zorder=6,
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#CBD3DC", lw=0.65, alpha=0.96))

    ax.set_xlim(-1.0, 12.0)
    ax.set_ylim(-2, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks([-1, 0, 1, 3, 4, 6, 7, 9, 10, 12])
    ax.set_xlabel("Time from outer sample onset (s)")
    ax.set_ylabel("Trials with ≥1 onset / 250 ms (%)")
    ax.set_title("Hardware bit-0 lick timing across conditions", fontsize=7.2, fontweight="bold", loc="left", pad=12)
    style_ax(ax, grid_y=True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, frameon=False,
              fontsize=6.2, handlelength=1.4, columnspacing=1.0, borderaxespad=0.0)


def draw_panel_d(fig, gs_slot, pd_data):
    sub = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_slot, wspace=0.84)
    specs = [
        ("acc", "Accuracy (%)", 100.0, (48, 100), [50, 60, 70, 80, 90, 100]),
        ("cr", "Correct rej. (%)", 100.0, (30, 105), [40, 60, 80, 100]),
        ("c", "Criterion c", 1.0, (-1.10, 0.82), [-1.0, -0.5, 0.0, 0.5]),
        ("dprime", "Sensitivity d'", 1.0, (0.30, 3.05), [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
    ]
    conds = ["Blank", "No-Go", "Go"]
    xs = np.array([0, 1, 2])

    for i, (mk, ylabel, scale, ylim, yticks) in enumerate(specs):
        ax = fig.add_subplot(sub[0, i])
        if i == 0:
            add_panel_label(ax, "d", dx=-0.52, dy=1.12)
            ax.text(0.0, 1.045,
                    "Outer-task behavior by inner cue (N = 9 mice, 5,890 valid trials)\n"
                    "Nominal exact Wilcoxon p (5-metric Holm incl. lick = 0.0977)",
                    transform=ax.transAxes, fontsize=6.05, fontweight="bold",
                    color="#222222", va="bottom", ha="left", linespacing=1.22)
        m = pd_data["metrics"][mk]
        mat = np.column_stack([np.array(m[c]) * scale for c in conds])

        for row in mat:
            ax.plot(xs, row, color=COL["GrayLine"], lw=0.65, alpha=0.75, zorder=1)
        for ci, c in enumerate(conds):
            ax.scatter(np.full(len(mat), xs[ci]), mat[:, ci], s=12, color=COL[c],
                       edgecolors="#FFFFFF", linewidths=0.35, alpha=0.85, zorder=3)
            mean_v = m["means"][c] * scale
            sem_v = m["sems"][c] * scale
            ax.errorbar(xs[ci], mean_v, yerr=sem_v, fmt="D", ms=3.4, color="#111111",
                        mfc=COL[c], mec="#111111", mew=0.65, elinewidth=0.95, capsize=1.8, zorder=5)

        if mk == "c":
            ax.axhline(0.0, color="#888888", lw=0.55, ls=":", zorder=0)

        p_val = m["NoGo_vs_Go"]["p"]
        yr = ylim[1] - ylim[0]
        y_top = mat[:, 1:].max() + yr * 0.065
        y_top = min(y_top, ylim[1] - yr * 0.13)
        add_bracket(ax, 1.0, 2.0, y_top, yr * 0.032, f"p = {p_val:.4f}", fontsize=5.65)

        ax.set_xticks(xs)
        ax.set_xticklabels(["B", "NG", "Go"], fontsize=6.3)
        ax.set_yticks(yticks)
        ax.set_xlim(-0.48, 2.48)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=6.5, labelpad=1.0)
        style_ax(ax, grid_y=True)


def draw_panel_e(fig, gs_slot, pe):
    sub = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_slot,
                                           width_ratios=[1.62, 1.06, 1.14, 1.14], wspace=0.40)
    ax_e1 = fig.add_subplot(sub[0, 0])
    ax_e2 = fig.add_subplot(sub[0, 1])
    ax_e3a = fig.add_subplot(sub[0, 2])
    ax_e3b = fig.add_subplot(sub[0, 3])

    add_panel_label(ax_e1, "e", dx=-0.16, dy=1.08)

    # --- e1: 4 main N=9 bars (left) + explicit paired 6-mouse CR vs FA (14 sess, right) ---
    order4 = ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR"]
    x4 = np.array([0.0, 1.0, 2.0, 3.0])
    for ci, cl in enumerate(order4):
        d = pe["e1_cells"][cl]
        vals = np.array(d["out_lick"]) * 100.0
        rng = np.random.default_rng(100 + ci)
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_e1.bar(x4[ci], d["out_lick_mean"] * 100.0, width=0.58,
                  color=COL[cl], alpha=0.28, edgecolor=COL[cl], linewidth=0.85, zorder=1)
        ax_e1.scatter(x4[ci] + jit, vals, s=12, facecolors=COL[cl],
                      edgecolors="#FFFFFF", linewidths=0.35, zorder=3)
        ax_e1.errorbar(x4[ci], d["out_lick_mean"] * 100.0, yerr=d["out_lick_sem"] * 100.0,
                       fmt="none", ecolor="#111111", elinewidth=0.9, capsize=2.0, zorder=4)
        ax_e1.text(x4[ci], 2.2, f"{d['n_trials_raw']:,}", ha="center", va="bottom",
                   fontsize=5.2, color="#333333")

    # Vertical divider separating N=9 (26 sess) from Paired N=6 (14 complete-pair sess)
    ax_e1.axvline(3.58, color="#9AA5B1", lw=0.75, ls="--", zorder=0)

    # Paired 6-mouse CR vs FA (exact same 14 sessions, n=1,031 vs n=69)
    pfa = pe["paired_fa_cr_14sess"]
    x_cr6, x_fa6 = 4.30, 5.30
    cr6_lk = np.array(pfa["out_lick"]["CR"]) * 100.0
    fa6_lk = np.array(pfa["out_lick"]["FA"]) * 100.0
    for v_cr, v_fa in zip(cr6_lk, fa6_lk):
        ax_e1.plot([x_cr6, x_fa6], [v_cr, v_fa], color=COL["NoGo_FA"], lw=0.72, alpha=0.58, zorder=2)
    ax_e1.scatter(np.full(len(cr6_lk), x_cr6), cr6_lk, s=14, marker="o",
                  facecolors="#FFFFFF", edgecolors=COL["NoGo_CR"], linewidths=0.85, zorder=3)
    ax_e1.scatter(np.full(len(fa6_lk), x_fa6), fa6_lk, s=15, marker="D",
                  facecolors="#FFFFFF", edgecolors=COL["NoGo_FA"], linewidths=0.85, zorder=3)
    ax_e1.errorbar(x_cr6, pfa["out_lick"]["CR_mean"] * 100.0, yerr=pfa["out_lick"]["CR_sem"] * 100.0,
                   fmt="D", ms=3.5, mfc="#FFFFFF", mec=COL["NoGo_CR"], mew=1.0,
                   ecolor=COL["NoGo_CR"], elinewidth=0.95, capsize=2.0, zorder=5)
    ax_e1.errorbar(x_fa6, pfa["out_lick"]["FA_mean"] * 100.0, yerr=pfa["out_lick"]["FA_sem"] * 100.0,
                   fmt="D", ms=3.5, mfc="#FFFFFF", mec=COL["NoGo_FA"], mew=1.0,
                   ecolor=COL["NoGo_FA"], elinewidth=0.95, capsize=2.0, zorder=5)
    ax_e1.text(x_cr6, 2.2, f"{pfa['n_trials_cr']:,}", ha="center", va="bottom", fontsize=5.2, color="#333333")
    ax_e1.text(x_fa6, 2.2, f"{pfa['n_trials_fa']:,}", ha="center", va="bottom", fontsize=5.2,
               color="#333333", fontweight="bold")

    st1 = pe["e1_stats"]
    add_bracket(ax_e1, 1.0, 2.0, 93.5, 2.6, f"p = {st1['Go_Lick_vs_Go_NoLick_lick']['p']:.4f}", fontsize=5.6)
    add_bracket(ax_e1, 0.0, 1.0, 106.0, 2.6, f"p = {st1['Go_Lick_vs_Blank_lick']['p']:.4f}", fontsize=5.6)
    add_bracket(ax_e1, x_cr6, x_fa6, 104.5, 2.6, f"p = {pfa['stats']['out_lick']['p']:.4f}", fontsize=5.6)
    ax_e1.text((x_cr6 + x_fa6) / 2.0, 125.0, "Paired N=6\n(14 sess)", ha="center", va="top",
               fontsize=5.45, fontweight="bold", color="#555E6B", linespacing=1.12)

    ax_e1.set_xticks([0.0, 1.0, 2.0, 3.0, x_cr6, x_fa6])
    ax_e1.set_xticklabels(["Blank", "Go\nlick", "Go\nno-lick", "No-Go\nCR", "CR", "FA"], fontsize=5.8)
    ax_e1.set_xlim(-0.55, 5.88)
    ax_e1.set_ylim(0, 128)
    ax_e1.set_yticks([0, 20, 40, 60, 80, 100])
    ax_e1.set_ylabel("Outer-task lick rate (%)")
    ax_e1.set_title("Exploratory 2×2 grouping (recorded resp.)", fontsize=6.35, fontweight="bold", loc="left", pad=4)
    style_ax(ax_e1, grid_y=True)

    # --- e2: Paired-session sensitivity across 3 definitions (N = 7) ---
    defs = [
        ("original_col12", "Recorded\n23 sess"),
        ("t3_onset_1_2s", "T3+1–2 s\n22 sess"),
        ("bit0_65_80s", "6.5–8.0 s\n22 sess"),
    ]
    x3 = np.arange(3)
    sens = pe["e2_paired_sensitivity"]
    mice7 = sens["original_col12"]["mice"]
    mat7 = np.column_stack([[sens[k]["diffs_pp"][sens[k]["mice"].index(m)] for m in mice7] for k, _ in defs])
    for row in mat7:
        ax_e2.plot(x3, row, color=COL["GrayLine"], lw=0.65, alpha=0.8, zorder=1)
    def_cols = [COL["Go"], "#8C5A3C", "#2A6F68"]
    y_lbl_offsets = [4.0, 5.2, 4.0]
    for ci, (k, _) in enumerate(defs):
        d = sens[k]
        ax_e2.scatter(np.full(len(mice7), x3[ci]), mat7[:, ci], s=14, color=def_cols[ci],
                      edgecolors="#FFFFFF", linewidths=0.35, zorder=3)
        ax_e2.errorbar(x3[ci], d["mean_pp"], yerr=d["sem_pp"], fmt="D", ms=3.5,
                       mfc=def_cols[ci], mec="#111111", mew=0.65, ecolor="#111111",
                       elinewidth=0.95, capsize=2.0, zorder=5)
        ax_e2.text(x3[ci], max(mat7[:, ci]) + y_lbl_offsets[ci], f"+{d['mean_pp']:.1f} pp\np={d['p']:.4f}",
                   ha="center", va="bottom", fontsize=5.3, color="#222222")

    ax_e2.axhline(0, color="#666666", lw=0.6, ls=":")
    ax_e2.set_xticks(x3)
    ax_e2.set_xticklabels([lbl for _, lbl in defs], fontsize=5.55)
    ax_e2.set_xlim(-0.52, 2.52)
    ax_e2.set_ylim(-5, 92)
    ax_e2.set_yticks([0, 20, 40, 60, 80])
    ax_e2.set_ylabel("Δ Outer lick: Go lick − no-lick (pp)", fontsize=6.3)
    ax_e2.set_title("Paired sensitivity (N = 7)", fontsize=6.35, fontweight="bold", loc="left", pad=4)
    style_ax(ax_e2, grid_y=True)

    # --- e3a & e3b: Outer SDT d' and criterion c (4 main N=9 on left, explicit paired N=6 CR vs FA on right) ---
    sdt = pe["e3_sdt"]
    s_st = sdt["stats"]
    cells4 = ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR"]
    x_s4 = np.array([0.0, 1.0, 2.0, 3.0])
    x_scr, x_sfa = 4.30, 5.30
    tick_pos = [0.0, 1.0, 2.0, 3.0, x_scr, x_sfa]
    tick_lbls = ["B", "Go\nL", "Go\nNL", "CR", "CR", "FA"]

    for ax_s, metric_key, ylabel, ylim, brk_left, brk_right, hdr_y in [
        (ax_e3a, "dprime", "Outer sensitivity d'", (-0.30, 3.78),
         (0.0, 1.0, 2.86, 0.11, f"p={s_st['Go_Lick_vs_Blank_dprime']['p']:.4f}"),
         (x_scr, x_sfa, 2.70, 0.11, f"p={pfa['stats']['dprime']['p']:.4f}"), 3.72),
        (ax_e3b, "c", "Outer criterion c", (-1.70, 1.66),
         (0.0, 1.0, 0.96, 0.09, f"p={s_st['Go_Lick_vs_Blank_c']['p']:.4f}"),
         (x_scr, x_sfa, 0.68, 0.09, f"p={pfa['stats']['c']['p']:.4f}"), 1.61),
    ]:
        data_m = sdt[metric_key]
        for ci, cl in enumerate(cells4):
            vals = np.array(data_m[cl])
            rng = np.random.default_rng(200 + ci)
            jit = rng.uniform(-0.12, 0.12, size=len(vals))
            ax_s.scatter(x_s4[ci] + jit, vals, s=11.5, color=COL[cl], edgecolors="#FFFFFF", lw=0.35, alpha=0.85, zorder=3)
            mv = float(np.mean(vals))
            sv = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
            ax_s.errorbar(x_s4[ci], mv, yerr=sv, fmt="D", ms=3.4, mfc=COL[cl], mec="#111111", mew=0.65,
                          ecolor="#111111", elinewidth=0.95, capsize=1.8, zorder=5)

        ax_s.axvline(3.58, color="#9AA5B1", lw=0.75, ls="--", zorder=0)

        cr6 = np.array(pfa[metric_key]["CR"])
        fa6 = np.array(pfa[metric_key]["FA"])
        for v_cr, v_fa in zip(cr6, fa6):
            ax_s.plot([x_scr, x_sfa], [v_cr, v_fa], color=COL["NoGo_FA"], lw=0.68, alpha=0.58, zorder=2)
        ax_s.scatter(np.full(len(cr6), x_scr), cr6, s=13, marker="o",
                     facecolors="#FFFFFF", edgecolors=COL["NoGo_CR"], lw=0.85, zorder=3)
        ax_s.scatter(np.full(len(fa6), x_sfa), fa6, s=14, marker="D",
                     facecolors="#FFFFFF", edgecolors=COL["NoGo_FA"], lw=0.85, zorder=4)
        ax_s.errorbar(x_scr, pfa[metric_key]["CR_mean"], yerr=pfa[metric_key]["CR_sem"],
                      fmt="D", ms=3.4, mfc="#FFFFFF", mec=COL["NoGo_CR"], mew=0.95,
                      ecolor=COL["NoGo_CR"], elinewidth=0.9, capsize=1.8, zorder=5)
        ax_s.errorbar(x_sfa, pfa[metric_key]["FA_mean"], yerr=pfa[metric_key]["FA_sem"],
                      fmt="D", ms=3.4, mfc="#FFFFFF", mec=COL["NoGo_FA"], mew=0.95,
                      ecolor=COL["NoGo_FA"], elinewidth=0.9, capsize=1.8, zorder=5)

        if metric_key == "c":
            ax_s.axhline(0.0, color="#888888", lw=0.55, ls=":", zorder=0)

        add_bracket(ax_s, *brk_left, fontsize=5.55)
        add_bracket(ax_s, *brk_right, fontsize=5.6)
        ax_s.text((x_scr + x_sfa) / 2.0, hdr_y, "Paired N=6\n(14 sess)", ha="center", va="top",
                  fontsize=5.35, fontweight="bold", color="#555E6B", linespacing=1.12)

        ax_s.set_xticks(tick_pos)
        ax_s.set_xticklabels(tick_lbls, fontsize=5.75)
        ax_s.set_xlim(-0.58, 5.88)
        ax_s.set_ylim(*ylim)
        ax_s.set_ylabel(ylabel, fontsize=6.5, labelpad=1.0)
        style_ax(ax_s, grid_y=True)

    ax_e3a.set_title("Outer SDT (N = 9; paired N = 6 right)", fontsize=6.35, fontweight="bold", loc="left", pad=4)


def main():
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    mm = 1.0 / 25.4
    fig = plt.figure(figsize=(180 * mm, 212 * mm), dpi=300)

    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.10, 0.96, 1.05],
                              left=0.068, right=0.985, top=0.955, bottom=0.046, hspace=0.33)

    row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.24, 1.0], wspace=0.28)
    row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.88, 1.32], wspace=0.22)

    draw_panel_a(fig, row1[0])
    ax_b = fig.add_subplot(row1[1])
    draw_panel_b(ax_b, cache["panel_b"])

    ax_c = fig.add_subplot(row2[0])
    draw_panel_c(ax_c, cache["panel_c"])
    draw_panel_d(fig, row2[1], cache["panel_d"])

    draw_panel_e(fig, outer[2], cache["panel_e"])

    FIG_DIR.mkdir(parents=True, exist_ok=True)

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

    for ext, kw in [
        ("png", dict(dpi=600)),
        ("pdf", dict(metadata={"CreationDate": pdf_dt})),
        ("svg", dict(metadata={"Date": svg_iso})),
    ]:
        out_p = BASE_DIR / f"Figure1_Main.{ext}"
        fig.savefig(out_p, **kw)
        shutil.copy2(out_p, FIG_DIR / f"Figure1_Main.{ext}")
        print(f"Saved & synced ({svg_iso}): {out_p} -> {FIG_DIR / f'Figure1_Main.{ext}'}")
    plt.close(fig)


if __name__ == "__main__":
    main()
