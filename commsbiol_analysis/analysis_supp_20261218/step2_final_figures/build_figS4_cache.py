"""
Freeze Plot Cache & Source Data for Supplementary Figure 4 (Fig. S4a-c, v2 Post-Audit)
Strictly decoupled from rendering; portable via DUALTASK_DATA_ROOT & DUALTASK_OUT_ROOT.

Panels:
  a: All 10 atlas projection sources x 2 conditions (Blank & Dual mid-delay signal power),
     20-test Holm correction + self-target exclusion sensitivity + olfactory-source collinearity
  b: Robustness & within-group boundary checks of AON-signal correlation (excl. AON/PIR,
     >=10 u, >=4 mice, 9-mouse LOMO, group-demeaned rank 100k permutation, Other-only n=15, Olf6-only n=6)
  c: Strict 2-fold baseline subsampling diagnostics (42-fold m* distribution, dynamic mouse |Delta Blank| = 0.0318,
     target-outside-grid count = 19/42, and 11-seed sensitivity of mean Delta cue gap)

Exports self-contained Source Data tables enabling full independent recomputation:
  - Source_Data_FigS4_panela.csv (20 rows x 10 cols, incl. self-target exclusion)
  - Source_Data_FigS4_panelb.csv (17 rows x 8 cols)
  - Source_Data_FigS4_panelc_folds42.csv (42 rows, primary seed 2026)
  - Source_Data_FigS4_panelc_seeds11.csv (11 rows x 17 cols)
  - Source_Data_FigS4_regions21.csv (21 rows: metadata, B/D means, all 10 source projections)
  - Source_Data_FigS4_session_region.csv (282 rows: mid-delay records underlying S4a/S4b)
  - Source_Data_FigS4_panelc_mice99.csv (99 rows: 11 seeds x 9 mice)
  - Source_Data_FigS4_panelc_folds462.csv (462 rows: 11 seeds x 42 folds incl. target_outside_grid)

Run with: <analysis-python> -B
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import h5py
import numpy as np
import pandas as pd
import scipy.stats as st

DATA_ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))
ALLEN_CSV = Path(os.environ.get(
    "DUALTASK_ALLEN_CSV",
    str(OUT_ROOT / "methods" / "allen_provenance_20261219" / "allen_10x21_AUD_frozen_verified.csv"),
))
EXPECTED_ALLEN_SOURCES = ["AON", "PIR", "PAA", "TT", "AAA", "AUD", "NOT", "LAT", "RSP", "VIS"]
EXPECTED_ALLEN_TARGETS = [
    "ACA", "ACB", "AI", "AON", "AUD", "CP", "DP", "EPd", "HIP", "ILA",
    "LS", "MO", "MSC", "ORB", "PIR", "PL", "RHP", "RSP", "SS", "TT", "VIS",
]
VAL = OUT_ROOT / "validation"
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
BLOCK_SIG = (OUT_ROOT / "inputs_audit" / "block_signal.csv") if (OUT_ROOT / "inputs_audit" / "block_signal.csv").exists() else (OUT_ROOT.parent / "DualTask_Audit_20261217_v1" / "block_signal.csv")
WORK.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_ROOT / "scripts"))
import prep_supp_aux as psa

OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}
KNOWN_EMPTY_TRACKS = frozenset({
    "M33_20201111_g0/M33_20201111_g0_imec0",
    "M33_20201113_g0/M33_20201113_g0_imec0_cleaned",
    "M38_20201212_g0/M38_20201212_g0_imec2",
    "M40_20201217_g0/M40_20201217_g0_imec2",
})
OLF_SRCS = ["AON", "PIR", "PAA", "TT", "AAA"]
SEEDS = [2026, 13, 97, 310, 607, 741, 881, 903, 1527, 4538, 20261218]


def decode_str(h, ref):
    return "".join(map(chr, h[ref][:].ravel()))


def load_mid_sessions():
    with h5py.File(DATA_ROOT / "reactived-neuron.mat", "r") as h:
        g = h["NeuronSet_all"]
        ids = g["id"][0].astype(int)
        regs = np.array([decode_str(h, a) for a in g["reg"][0]])
        refs = {}
        for grp in np.unique(ids // 10000):
            ix = np.where(ids // 10000 == grp)[0]
            refs[decode_str(h, g["path"][0, ix[0]]).replace("\\", "/")] = (ids[ix] % 10000, regs[ix])
    assert len(refs) == 100 and sum(len(u) for u, _ in refs.values()) == 22685

    datasum = DATA_ROOT / "DataSum"
    found = {p.parent.relative_to(datasum).as_posix() for p in datasum.glob("*/*/FR_All_250ms.hdf5")}
    missing_tracks = sorted(set(refs.keys()) - found)
    if missing_tracks:
        raise RuntimeError(f"Missing {len(missing_tracks)}/100 registered FR_All_250ms.hdf5 track(s): {missing_tracks[:5]}")
    unexpected_tracks = sorted((found - set(refs.keys())) - KNOWN_EMPTY_TRACKS)
    if unexpected_tracks:
        raise RuntimeError(f"Unexpected unregistered FR_All_250ms.hdf5 track(s): {unexpected_tracks[:5]}")

    out = []
    loaded_tracks = 0
    loaded_units = 0
    for folder in sorted(datasum.iterdir()):
        if not folder.is_dir():
            continue
        t = None
        units = []
        labels = []
        for p in sorted(folder.glob("*/FR_All_250ms.hdf5")):
            key = p.parent.relative_to(datasum).as_posix()
            if key not in refs:
                if key in KNOWN_EMPTY_TRACKS:
                    continue
                raise RuntimeError(f"Unexpected unregistered track encountered: {key}")
            uid, r = refs[key]
            with h5py.File(p, "r") as h:
                su_all = h["SU_id"][0].astype(int)
                missing_su = np.setdiff1d(uid, su_all)
                if len(missing_su) > 0:
                    raise RuntimeError(f"Missing {len(missing_su)} registered SU_id(s) in {key}: {missing_su[:5].tolist()}")
                pos = {int(c): i for i, c in enumerate(su_all)}
                a = h["Trials"][:].T.astype(int)
                if t is None:
                    t = a
                x = h["FR_All"][:][[pos[c] for c in uid]]  # unit x bin x trial
                mid = x[:, 28:36, :].mean(axis=1, dtype=float).T  # trial x unit
                units.append(mid)
                labels.extend(r)
                loaded_tracks += 1
                loaded_units += len(uid)
        K = len(t) // 24
        ix = np.arange(K * 24).reshape(K, -1)
        ind = np.stack([
            [ix[(t[ix, 4] == s) & (t[ix, 8] == c)].reshape(K, 4) for s in (4, 8)]
            for c in (-1, 2, 16)
        ])  # 3 x 2 x K x 4
        Y_mid = np.sqrt(np.concatenate(units, axis=1)[ind]).astype(np.float32)  # 3 x 2 x K x 4 x U
        out.append((folder.name, np.array(labels), Y_mid))
    if loaded_tracks != 100 or loaded_units != 22685:
        raise RuntimeError(f"Cohort integrity check failed: {loaded_tracks}/100 tracks, {loaded_units}/22685 units.")
    return out


def score_auc(u, w):
    sc = np.einsum("csktu,ku->cskt", u, w)
    d = sc[:, 0, :, :, None] - sc[:, 1, :, None, :]
    return ((d > 0.0) + 0.5 * (d == 0.0)).mean((1, 2, 3))


def loo_mean(d):
    return (d.sum(0) - d) / (len(d) - 1)


def run_seed_matching(sess_list, seeds):
    rngs = {sd: np.random.default_rng(sd) for sd in seeds}
    fold_rows = []
    for folder, regs, u in sess_list:
        ids = np.where(np.isin(regs, list(OLF6)))[0]
        other = np.where(~np.isin(regs, list(OLF6)))[0]
        if min(len(ids), len(other)) < 15:
            continue
        for sd in seeds:
            rng = rngs[sd]
            for fold in (0, 1):
                cal = u[:, :, fold::2]
                ev = u[:, :, 1 - fold::2]
                d = cal[0, 0].mean(1) - cal[0, 1].mean(1)

                def cv(ind):
                    return float(score_auc(cal[..., ind], loo_mean(d[:, ind]))[0])

                def held(ind):
                    w = np.broadcast_to(d[:, ind].mean(0), (ev.shape[2], len(ind)))
                    return score_auc(ev[..., ind], w)

                tgt = cv(other)
                grid = np.unique(np.geomspace(1, len(ids), 16).round().astype(int))
                means = [float(np.mean([cv(rng.choice(ids, size=k, replace=False)) for _ in range(30)])) for k in grid]
                arr_m = np.asarray(means, dtype=float)
                outside = bool((tgt < arr_m.min()) or (tgt > arr_m.max()))
                best_i = int(np.argmin(np.abs(arr_m - tgt)))
                k_star = int(grid[best_i])
                v = np.mean([held(rng.choice(ids, size=k_star, replace=False)) for _ in range(100)], axis=0)
                o = held(other)
                fold_rows.append(dict(
                    seed=int(sd), mouse=folder[:3], session=folder, fold=int(fold),
                    n_olf_matched=k_star, n_olf_total=int(len(ids)), n_other=int(len(other)),
                    cal_B_olf=float(arr_m[best_i]), cal_B_other=tgt,
                    cal_grid_min=float(arr_m.min()), cal_grid_max=float(arr_m.max()),
                    target_outside_grid=outside,
                    ev_B_olf=float(v[0]), ev_G_olf=float(v[1]), ev_N_olf=float(v[2]),
                    ev_B_other=float(o[0]), ev_G_other=float(o[1]), ev_N_other=float(o[2]),
                ))
    return pd.DataFrame(fold_rows)


def build_s4a_and_region_tables(c4):
    """Build 21-region projection+signal table, 282-row session-region table, collinearity, and self-target drop."""
    df_allen = pd.read_csv(ALLEN_CSV)
    sources = df_allen["source_acronym"].astype(str).tolist()
    targets = [str(c) for c in df_allen.columns[1:]]
    idx_mat = df_allen.iloc[:, 1:].to_numpy(dtype=float)  # 10 x 21
    assert sources == EXPECTED_ALLEN_SOURCES, f"Unexpected Allen sources (expect AUD variant): {sources}"
    assert targets == EXPECTED_ALLEN_TARGETS, f"Unexpected Allen targets (expect AUD variant): {targets}"
    assert idx_mat.shape == (10, 21) and np.isfinite(idx_mat).all()
    assert abs(idx_mat[0, targets.index("AON")] - 0.272963000075646) < 1e-12, "AON->AON sentinel mismatch"
    assert abs(idx_mat[sources.index("AUD"), targets.index("AUD")] - 0.153826466550867) < 1e-12, "AUD->AUD sentinel mismatch"

    bs = pd.read_csv(BLOCK_SIG)
    ts1 = pd.read_csv(VAL / "Table_S1_Region_Coverage.csv")
    ts1_map = ts1.set_index("region")

    mid_21 = bs[(bs.epoch == "mid") & (bs.region.isin(targets))].copy()
    assert len(mid_21) == 282, f"Expected 282 mid-delay records, got {len(mid_21)}"
    mid_21 = mid_21.rename(columns={"n": "n_u"})
    mid_21["is_olf6"] = mid_21["region"].isin(OLF6)
    sess_cols = ["mouse", "session", "region", "n_u", "is_olf6", "B", "D", "G", "N", "diff2", "overlap"]
    mid_21 = mid_21[sess_cols].sort_values(["region", "mouse", "session"]).reset_index(drop=True)

    # Mouse-averaged region means (all records & >=10 u/sess)
    def reg_means(df_in):
        mm = df_in.groupby(["region", "mouse"], as_index=False)[["B", "D"]].mean()
        return mm.groupby("region", as_index=False)[["B", "D"]].mean().set_index("region")

    rm_all = reg_means(mid_21)
    rm_ge10 = reg_means(mid_21[mid_21.n_u >= 10])

    reg_rows = []
    for ti, reg in enumerate(targets):
        trow = ts1_map.loc[reg]
        rec = dict(
            region=reg,
            full_name=str(trow["full_name"]),
            is_olf6=bool(reg in OLF6),
            n_units_total=int(trow["n_units_total"]),
            n_sessions_total=int(trow["n_sessions_total"]),
            n_mice_total=int(trow["n_mice_total"]),
            n_mice_ge10units=int(trow["n_mice_ge10units"]),
            B_all=float(rm_all.loc[reg, "B"]),
            D_all=float(rm_all.loc[reg, "D"]),
            B_ge10=float(rm_ge10.loc[reg, "B"]),
            D_ge10=float(rm_ge10.loc[reg, "D"]),
        )
        for si, src in enumerate(sources):
            rec[f"proj_{src}"] = float(idx_mat[si, ti])
        reg_rows.append(rec)
    reg21_df = pd.DataFrame(reg_rows)

    # Verify S4a 20 tests + self-target exclusion sensitivity
    s4a_rows = []
    b_vec = reg21_df["B_all"].values
    d_vec = reg21_df["D_all"].values
    for si, src in enumerate(sources):
        pv = idx_mat[si, :]
        mask_noself = np.array([t != src for t in targets], dtype=bool)
        for cond, yv in (("B", b_vec), ("D", d_vec)):
            rho, p = st.spearmanr(pv, yv)
            rho_ns, p_ns = st.spearmanr(pv[mask_noself], yv[mask_noself])
            s4a_rows.append(dict(
                source=src, condition=cond, n=len(targets),
                rho=float(rho), p=float(p),
                n_drop_self=int(mask_noself.sum()),
                rho_drop_self=float(rho_ns), p_drop_self=float(p_ns),
            ))
    s4a_df = pd.DataFrame(s4a_rows)
    s4a_df["p_holm_20"] = psa.holm_adj(s4a_df["p"].values)
    s4a_df["p_holm_20_drop_self"] = psa.holm_adj(s4a_df["p_drop_self"].values)

    # Verify parity against Fig. 4c cache
    c4_map = {(r["source"], r["condition"]): r for r in c4["panel_c"]["all_10_sources_holm20"]}
    max_d = 0.0
    for _, r in s4a_df.iterrows():
        ref = c4_map[(r["source"], r["condition"])]
        max_d = max(max_d, abs(r["rho"] - float(ref["rho"])), abs(r["p"] - float(ref["p"])), abs(r["p_holm_20"] - float(ref["p_holm_20"])))
    assert max_d < 1e-12, f"S4a parity mismatch vs Fig. 4c: {max_d}"

    # Pairwise Spearman correlation among the 5 olfactory-associated sources
    olf_pair_rhos = []
    for i in range(len(OLF_SRCS)):
        for j in range(i + 1, len(OLF_SRCS)):
            ri = sources.index(OLF_SRCS[i])
            rj = sources.index(OLF_SRCS[j])
            rv, _ = st.spearmanr(idx_mat[ri], idx_mat[rj])
            olf_pair_rhos.append(float(rv))
    olf_corr_min = float(min(olf_pair_rhos))
    olf_corr_max = float(max(olf_pair_rhos))

    tt_d_ns = s4a_df[(s4a_df.source == "TT") & (s4a_df.condition == "D")].iloc[0]
    print(f"  S4a parity OK vs Fig. 4c (max_diff={max_d:.2e}); olfactory pairwise rho={olf_corr_min:.4f}-{olf_corr_max:.4f}; "
          f"TT-Dual drop_self rho={tt_d_ns['rho_drop_self']:.4f}, Holm={tt_d_ns['p_holm_20_drop_self']:.4f}")
    return reg21_df, mid_21, s4a_df, dict(
        olf_pairwise_rho_min=olf_corr_min,
        olf_pairwise_rho_max=olf_corr_max,
        tt_dual_drop_self_rho=float(tt_d_ns["rho_drop_self"]),
        tt_dual_drop_self_holm=float(tt_d_ns["p_holm_20_drop_self"]),
    )


def main():
    now_pt = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M PST")
    c4 = json.loads((OUT_ROOT / "analysis_fig4_20261218" / "step2_final_figures" / "fig4_plot_cache.json").read_text(encoding="utf-8"))
    ref_bm = pd.read_csv(VAL / "baseline_matched_strict.csv")

    print("[1/3] Building 21-region matrix, 282-row session-region table, & S4a self-target sensitivity...")
    reg21_df, mid_21_df, s4a_df, s4a_diag = build_s4a_and_region_tables(c4)

    print("[2/3] Loading mid-delay sessions and running exact 11-seed strict 2-fold matching...")
    sess_list = load_mid_sessions()
    df_folds = run_seed_matching(sess_list, SEEDS)

    df_folds["cue_olf"] = df_folds["ev_N_olf"] - df_folds["ev_G_olf"]
    df_folds["cue_oth"] = df_folds["ev_N_other"] - df_folds["ev_G_other"]
    df_folds["B_diff"] = df_folds["ev_B_olf"] - df_folds["ev_B_other"]
    df_folds["inter"] = df_folds["cue_olf"] - df_folds["cue_oth"]

    # Verify seed 2026 reproduces frozen baseline_matched_strict.csv to machine precision
    df_2026 = df_folds[df_folds.seed == 2026].copy()
    mrg = df_2026.merge(ref_bm, on=["session", "fold"], suffixes=("_new", "_ref"))
    assert len(mrg) == 42
    for col in ["n_olf_matched", "ev_B_olf", "ev_B_other", "ev_N_olf", "ev_G_olf", "ev_N_other", "ev_G_other"]:
        diff = float(np.max(np.abs(mrg[f"{col}_new"] - mrg[f"{col}_ref"])))
        assert diff < 1e-10, f"Seed 2026 mismatch in {col}: {diff}"
    print("  Verified seed 2026 matches frozen baseline_matched_strict.csv across all 42 folds (max_abs_diff < 1e-10).")

    # Build 99-row seed x mouse table & 11-seed summary
    mice99_rows = []
    seed_summary = []
    prim_mouse_abs_bdiff = None
    prim_fold_abs_bdiff = float(np.mean(np.abs(df_2026["B_diff"].values)))
    prim_outside_grid = int(df_2026["target_outside_grid"].sum())
    all_outside_grid = int(df_folds["target_outside_grid"].sum())

    for sd in SEEDS:
        sub = df_folds[df_folds.seed == sd]
        mm = sub.groupby(["mouse", "session"]).mean(numeric_only=True).groupby("mouse").mean(numeric_only=True).reset_index()
        for _, mr in mm.iterrows():
            mice99_rows.append(dict(
                seed=int(sd), is_primary=(sd == 2026), mouse=str(mr["mouse"]),
                ev_B_olf=float(mr["ev_B_olf"]), ev_B_other=float(mr["ev_B_other"]),
                ev_G_olf=float(mr["ev_G_olf"]), ev_N_olf=float(mr["ev_N_olf"]),
                ev_G_other=float(mr["ev_G_other"]), ev_N_other=float(mr["ev_N_other"]),
                cue_olf=float(mr["cue_olf"]), cue_oth=float(mr["cue_oth"]),
                B_diff=float(mr["B_diff"]), inter=float(mr["inter"]),
            ))
        r_int = psa.exact_wilcoxon(mm["inter"].values, null_value=0.0)
        r_res = psa.exact_wilcoxon(mm["B_diff"].values, null_value=0.0)
        if sd == 2026:
            # Dynamic exact computation without pre-rounding individual mice
            prim_mouse_abs_bdiff = float(np.mean(np.abs(mm["B_diff"].values)))
        seed_summary.append(dict(
            seed=int(sd),
            is_primary=(sd == 2026),
            n_folds=int(len(sub)),
            m_star_median=float(sub["n_olf_matched"].median()),
            m_star_min=int(sub["n_olf_matched"].min()),
            m_star_max=int(sub["n_olf_matched"].max()),
            n_folds_m1=int((sub["n_olf_matched"] == 1).sum()),
            n_outside_grid=int(sub["target_outside_grid"].sum()),
            B_diff_mean=float(r_res["mean"]),
            B_diff_p=float(r_res["p"]),
            inter_mean=float(r_int["mean"]),
            inter_sem=float(r_int["sem"]),
            inter_ci_lo=float(r_int["ci_lo"]),
            inter_ci_hi=float(r_int["ci_hi"]),
            inter_pos=int(r_int["pos"]),
            inter_W=float(r_int["W"]),
            inter_p=float(r_int["p"]),
        ))
    print(f"  Primary seed 2026 diagnostics: fold |dB|={prim_fold_abs_bdiff:.6f}, mouse |dB|={prim_mouse_abs_bdiff:.12f}, "
          f"outside_grid={prim_outside_grid}/42 (all 11 seeds: {all_outside_grid}/462)")

    # Export all CSVs
    reg21_df.to_csv(WORK / "Source_Data_FigS4_regions21.csv", index=False)
    mid_21_df.to_csv(WORK / "Source_Data_FigS4_session_region.csv", index=False)
    s4a_df[["source", "condition", "n", "rho", "p", "p_holm_20", "n_drop_self", "rho_drop_self", "p_drop_self", "p_holm_20_drop_self"]].to_csv(
        WORK / "Source_Data_FigS4_panela.csv", index=False
    )

    s4b_rows = []
    for key, label in [
        ("all_21", "All 21 regions (main)"),
        ("exclude_AON", "Exclude AON (n = 20)"),
        ("exclude_PIR_AON", "Exclude AON & PIR (n = 19)"),
        ("min10_units", ">=10 units/session (n = 21)"),
        ("min10_and_4mice", ">=10 units & >=4 mice (n = 20)"),
        ("other_only", "Other regions only (n = 15)"),
        ("olf6_only", "Olf6 regions only (n = 6)"),
    ]:
        v = c4["panel_c"]["sensitivity"][key]
        s4b_rows.append(dict(
            category="subset", key=key, label=label, n=int(v["n"]),
            rho_B=float(v["rho_B"]), p_B=float(v["p_B"]),
            rho_D=float(v["rho_D"]), p_D=float(v["p_D"]),
        ))
    for mkey, v in c4["panel_c"]["leave_one_mouse_out"].items():
        s4b_rows.append(dict(
            category="lomo", key=mkey, label=f"Leave out {mkey.replace('omit_', '')}", n=int(v["n"]),
            rho_B=float(v["rho_B"]), p_B=float(v["p_B"]),
            rho_D=float(v["rho_D"]), p_D=float(v["p_D"]),
        ))
    ga = c4["panel_c"]["group_adjusted_rank"]
    s4b_rows.append(dict(
        category="group_adjusted", key="group_demeaned_rank", label="Group-demeaned rank (Olf6/Other)", n=21,
        rho_B=float(ga["B"]["partial_rank_corr"]), p_B=float(ga["B"]["exploratory_p"]),
        rho_D=float(ga["D"]["partial_rank_corr"]), p_D=float(ga["D"]["exploratory_p"]),
    ))
    pd.DataFrame(s4b_rows).to_csv(WORK / "Source_Data_FigS4_panelb.csv", index=False)

    # Primary-seed 42 folds (backward-compatible) + full 462 folds + 99 seed x mouse + 11 seed summary
    df_2026_out = df_2026[[
        "seed", "mouse", "session", "fold", "n_olf_matched", "n_olf_total", "n_other",
        "cal_B_olf", "cal_B_other", "target_outside_grid",
        "ev_B_olf", "ev_G_olf", "ev_N_olf", "ev_B_other", "ev_G_other", "ev_N_other",
        "B_diff", "inter",
    ]].copy()
    df_2026_out.to_csv(WORK / "Source_Data_FigS4_panelc_folds42.csv", index=False)
    df_folds.to_csv(WORK / "Source_Data_FigS4_panelc_folds462.csv", index=False)
    pd.DataFrame(mice99_rows).to_csv(WORK / "Source_Data_FigS4_panelc_mice99.csv", index=False)
    pd.DataFrame(seed_summary).to_csv(WORK / "Source_Data_FigS4_panelc_seeds11.csv", index=False)

    cache = {
        "meta": {"version": "v2_post_audit", "timestamp_pt": now_pt, "seeds": SEEDS},
        "panel_a_10sources": s4a_df.to_dict(orient="records"),
        "panel_a_diagnostics": s4a_diag,
        "panel_b_sensitivity": c4["panel_c"]["sensitivity"],
        "panel_b_lomo": c4["panel_c"]["leave_one_mouse_out"],
        "panel_b_group_adjusted": ga,
        "panel_c_primary_diagnostics": {
            "fold_mean_abs_B_diff": prim_fold_abs_bdiff,
            "mouse_mean_abs_B_diff": prim_mouse_abs_bdiff,
            "n_folds_m1": int((df_2026["n_olf_matched"] == 1).sum()),
            "n_folds_outside_grid": prim_outside_grid,
            "n_all_folds_outside_grid": all_outside_grid,
        },
        "panel_c_folds42": df_2026[["mouse", "session", "fold", "n_olf_matched", "n_olf_total", "n_other", "target_outside_grid", "ev_B_olf", "ev_B_other", "B_diff", "inter"]].to_dict(orient="records"),
        "panel_c_seeds11": seed_summary,
    }
    out_json = WORK / "figS4_plot_cache.json"
    out_json.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"[3/3] Saved {out_json} ({out_json.stat().st_size} bytes, {now_pt}) and all 8 Fig. S4 Source Data CSVs.")


if __name__ == "__main__":
    main()
