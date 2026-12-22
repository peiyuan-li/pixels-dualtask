"""
Freeze Plot Cache & Source Data for Supplementary Figure 3 (Fig. S3a-b, v2 Post-Audit)
Strictly decoupled from rendering; portable via DUALTASK_OUT_ROOT and DUALTASK_DATA_ROOT.
Read-only access to F:\\Dual task (only M36_20201126_g0 loaded to compute single-bad-block
exclusion sensitivity directly without relying on audit/ outputs).

Panels:
  a: Signed denoised alignment ratio cos(w_Mem, w_Cue) = cross / sqrt(pMem * pCue)
     between outer-sample memory axes (w_Mem: S1 - S2 within Blank / Go / No-Go)
     and inner-cue axis (w_Cue: Go - No-Go balanced across outer samples)
     across 4 post-cue epochs (in_samp, mid, in_resp, late79) in Olf6 & ALL.
     Exports component table (216 rows), 24-row statistics with 95% t CIs,
     post-hoc 24-test BH/Holm sensitivity, LOO p range, common-mouse N,
     and pooled ratios (all mice vs valid mice), plus 96-row sensitivity table
     (main / qc / gap1 / omit_bad_block).
  b: Full brain-wide 24-region (>=5 mice, >=10 units/sess) x 5-epoch unified matrix
     for BD, GG - BG, and I with exact mouse-level Wilcoxon p, m, W, p_floor,
     95% t CI, 120-test BH FDR, and single-bad-block exclusion sensitivity (360 rows).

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

DATA_ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))
VAL = OUT_ROOT / "validation"
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
WORK.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_ROOT / "scripts"))
import prep_supp_aux as psa

MICE = ["M31", "M32", "M33", "M34", "M36", "M37", "M38", "M39", "M40"]
OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}
KNOWN_EMPTY_TRACKS = frozenset({
    "M33_20201111_g0/M33_20201111_g0_imec0",
    "M33_20201113_g0/M33_20201113_g0_imec0_cleaned",
    "M38_20201212_g0/M38_20201212_g0_imec2",
    "M40_20201217_g0/M40_20201217_g0_imec2",
})
EPOCHS_4 = ["in_samp", "mid", "in_resp", "late79"]
EPOCHS_5 = ["early", "in_samp", "mid", "in_resp", "late79"]
PAIRS = [("BC", "pB", "cBC"), ("GC", "pG", "cGC"), ("NC", "pN", "cNC")]
BAD_SESS = "M36_20201126_g0"
WINDOWS_5 = {"early": (16, 24), "in_samp": (24, 28), "mid": (28, 36), "in_resp": (36, 40), "late79": (40, 48)}


def cnum(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return float(v)


def pack_stat(r):
    return {
        "n": int(r["n"]), "m": int(r["m"]), "pos": int(r["pos"]),
        "mean": cnum(r["mean"]), "sem": cnum(r["sem"]),
        "ci_lo": cnum(r["ci_lo"]), "ci_hi": cnum(r["ci_hi"]),
        "W": cnum(r["W"]), "p": cnum(r["p"]),
    }


def compute_bad_block_session_override():
    """Recompute M36_20201126_g0 with the block containing col5==6 (row 215) excluded."""
    with h5py.File(DATA_ROOT / "reactived-neuron.mat", "r") as h:
        g = h["NeuronSet_all"]
        ids = g["id"][0].astype(int)

        def decode(a):
            return "".join(map(chr, h[a][:].ravel()))

        reg_all = np.array([decode(a) for a in g["reg"][0]])
        refs = {}
        for i in np.unique(ids // 10000):
            ix = np.where(ids // 10000 == i)[0]
            refs[decode(g["path"][0, ix[0]]).replace("\\", "/")] = (ids[ix] % 10000, reg_all[ix])
    assert len(refs) == 100 and sum(len(u) for u, _ in refs.values()) == 22685

    sdir = DATA_ROOT / "DataSum" / BAD_SESS
    expected_tracks = {k for k in refs if k.split("/", 1)[0] == BAD_SESS}
    expected_units = sum(len(refs[k][0]) for k in expected_tracks)
    found_tracks = {p.parent.relative_to(DATA_ROOT / "DataSum").as_posix() for p in sdir.glob("*/FR_All_250ms.hdf5")}
    missing_tracks = sorted(expected_tracks - found_tracks)
    if missing_tracks:
        raise RuntimeError(f"Missing {len(missing_tracks)} registered track(s) in {BAD_SESS}: {missing_tracks}")
    unexpected_tracks = sorted((found_tracks - set(refs.keys())) - KNOWN_EMPTY_TRACKS)
    if unexpected_tracks:
        raise RuntimeError(f"Unexpected unregistered track(s) in {BAD_SESS}: {unexpected_tracks}")

    parts, labels, T = [], [], None
    loaded_tracks = 0
    for p in sorted(sdir.glob("*/FR_All_250ms.hdf5")):
        rel = p.parent.relative_to(DATA_ROOT / "DataSum").as_posix()
        with h5py.File(p, "r") as h:
            t = h["Trials"][:].T.astype("int64")
            if T is None:
                T = t
            assert (t[:, [4, 5, 6, 8, 12, 13]] == T[:, [4, 5, 6, 8, 12, 13]]).all()
            if rel not in refs:
                if rel in KNOWN_EMPTY_TRACKS:
                    continue
                raise RuntimeError(f"Unexpected unregistered track encountered in {BAD_SESS}: {rel}")
            uid, regs = refs[rel]
            su_all = h["SU_id"][0].astype(int)
            missing_su = np.setdiff1d(uid, su_all)
            if len(missing_su) > 0:
                raise RuntimeError(f"Missing {len(missing_su)} registered SU_id(s) in {rel}: {missing_su[:5].tolist()}")
            order = {int(k): idx for idx, k in enumerate(su_all)}
            x = h["FR_All"][:]
            parts.append(x[[order[k] for k in uid]])
            labels.extend(regs)
            loaded_tracks += 1
    if loaded_tracks != len(expected_tracks) or len(labels) != expected_units:
        raise RuntimeError(
            f"Single-session integrity check failed in {BAD_SESS}: tracks={loaded_tracks}/{len(expected_tracks)}, units={len(labels)}/{expected_units}."
        )

    n = len(T) // 24 * 24
    assert n == 216
    t = T[:n]
    bad_rows = np.where(t[:, 5] == 6)[0]
    assert bad_rows.tolist() == [215], f"Unexpected bad rows: {bad_rows}"
    X = np.concatenate(parts, axis=0)
    R = np.array(labels)
    assert not np.isin(R, list(OLF6)).any(), "Expected no Olf6 units in M36_20201126_g0"

    # Build balanced block indices (3 inner conds x 2 outer samples x K blocks x 4 trials)
    ix_blk = np.arange(n).reshape(-1, 24)
    K = ix_blk.shape[0]
    valid_blk = (t[ix_blk, 5] != 6).all(axis=1)
    assert valid_blk.sum() == K - 1

    def get_c(cond, samp):
        hit = (t[ix_blk, 4] == samp) & (t[ix_blk, 8] == cond)
        assert (hit.sum(1) == 4).all()
        return ix_blk[hit].reshape(-1, 4)

    idx = np.array([[get_c(c, s) for s in (4, 8)] for c in (-1, 2, 16)])
    idx_v = idx[:, :, valid_blk, :]
    nb = idx_v.shape[2]

    # Mean FR in each epoch then sqrt
    Y = np.sqrt(np.stack([X[:, s:e, :n].mean(1, dtype=float).T for _, (s, e) in WINDOWS_5.items()]))
    # Cross-block unbiased Gram matrix
    u = Y[:, idx_v, :]  # (5, 3, 2, nb, 4, U)
    delta = (u[:, :, 0] - u[:, :, 1]).mean(3)  # (5, 3, nb, U)
    cue = (u[:, 1] - u[:, 2]).mean((1, 3))  # (5, nb, U)
    vec = np.concatenate([delta, cue[:, None, :, :]], axis=1)  # (5, 4, nb, U)
    mask = np.abs(np.arange(nb)[:, None] - np.arange(nb)) > 0

    def gram(sel):
        z = vec[:, :, :, sel]
        return np.einsum("eiku,ejlu,kl->eij", z, z, mask, optimize=True) / mask.sum()

    all_sel = np.ones(len(R), dtype=bool)
    g_all = gram(all_sel)
    s3a_sess = []
    for ei, ep in enumerate(EPOCHS_5):
        if ep in EPOCHS_4:
            g = g_all[ei]
            s3a_sess.append(dict(
                mouse="M36", session=BAD_SESS, pool="all", epoch=ep,
                pB=float(g[0, 0]), pG=float(g[1, 1]), pN=float(g[2, 2]), pC=float(g[3, 3]),
                cBC=float(g[0, 3]), cGC=float(g[1, 3]), cNC=float(g[2, 3]),
            ))
    s3a_df = pd.DataFrame(s3a_sess)

    # Regional leave-one-block-out AUCs for regions with >=10 units in M36_20201126_g0
    def score_region(Yr, j):
        Xr = Yr[:, j, :]  # (5, 3, 2, nb, 4, u)
        mu = Xr.mean(4)  # (5, 3, 2, nb, u)
        D = mu[:, :, 0] - mu[:, :, 1]  # (5, 3, nb, u)
        w = np.stack([D[:, :, np.arange(nb) != k].sum(2) for k in range(nb)], axis=2)  # (5, 3, nb, u)
        out = {}
        for tr_i, tr_c in enumerate("BGN"):
            sc = np.einsum("ecskru,eku->ecskr", Xr, w[:, tr_i])  # (5, 3, nb, 4)
            dt = sc[:, :, 0, :, :, None] - sc[:, :, 1, :, None, :]  # (5, 3, nb, 4, 4)
            auc = ((dt > 1e-11) + 0.5 * (np.abs(dt) <= 1e-11)).mean((-2, -1)).mean(2)  # (5, 3)
            for te_i, te_c in enumerate("BGN"):
                out[tr_c + te_c] = auc[:, te_i]
        out["BD"] = 0.5 * (out["BG"] + out["BN"])
        out["rot_G"] = out["GG"] - out["BG"]
        out["rot_inter"] = (out["GG"] - out["BG"]) - (out["NN"] - out["BN"])
        return out

    s3b_rows = []
    for reg in np.unique(R):
        sel = R == reg
        if sel.sum() < 10:
            continue
        sc = score_region(Y[:, :, sel], idx_v)
        for ei, ep in enumerate(EPOCHS_5):
            s3b_rows.append(dict(
                mouse="M36", session=BAD_SESS, region=reg, epoch=ep, n_u=int(sel.sum()),
                BB=float(sc["BB"][ei]), BG=float(sc["BG"][ei]), GG=float(sc["GG"][ei]),
                BN=float(sc["BN"][ei]), NN=float(sc["NN"][ei]),
                BD=float(sc["BD"][ei]), rot_G=float(sc["rot_G"][ei]),
                rot_inter=float(sc["rot_inter"][ei]),
            ))
    return s3a_df, pd.DataFrame(s3b_rows)


def summarize_s3a_scenario(gs_sub, scenario_label):
    """Build 24-row statistics and 216-row components from session-level dot products."""
    agg = gs_sub.groupby(["pool", "epoch", "mouse"], as_index=False)[
        ["pB", "pG", "pN", "pC", "cBC", "cGC", "cNC"]
    ].sum()
    comp_rows = []
    stat_rows = []

    for pool in ["olf6", "all"]:
        for ep in EPOCHS_4:
            sub_pe = agg[(agg.pool == pool) & (agg.epoch == ep)].set_index("mouse").reindex(MICE)
            # Determine valid mouse set per pair for common_N intersection
            valid_sets = {}
            for pk, pcol, ccol in PAIRS:
                vs = set()
                for m in MICE:
                    pm = float(sub_pe.loc[m, pcol])
                    pc = float(sub_pe.loc[m, "pC"])
                    if pm > 0 and pc > 0:
                        vs.add(m)
                valid_sets[pk] = vs
            common_mice = sorted(valid_sets["BC"] & valid_sets["GC"] & valid_sets["NC"])

            for pk, pcol, ccol in PAIRS:
                signed_all = []
                valid_flags = []
                excl = []
                p_mems, p_cues, crosses = [], [], []
                for m in MICE:
                    pm = float(sub_pe.loc[m, pcol])
                    pc = float(sub_pe.loc[m, "pC"])
                    cr = float(sub_pe.loc[m, ccol])
                    ok = (pm > 0) and (pc > 0)
                    sc = cr / np.sqrt(pm * pc) if ok else np.nan
                    if ok:
                        status = "valid"
                        above = abs(sc) > 1.0
                    else:
                        if pm <= 0 and pc <= 0:
                            status = "both powers nonpositive"
                        elif pm <= 0:
                            status = "memory power nonpositive"
                        else:
                            status = "cue power nonpositive"
                        above = False
                        excl.append(m)
                    signed_all.append(sc)
                    valid_flags.append(ok)
                    p_mems.append(pm)
                    p_cues.append(pc)
                    crosses.append(cr)
                    comp_rows.append(dict(
                        pool=pool, epoch=ep, pair=pk, mouse=m,
                        pMem=pm, pCue=pc, cross=cr,
                        signed_cos=cnum(sc), valid=bool(ok),
                        above_unit_range=bool(above), status=status,
                    ))

                arr_s = np.asarray(signed_all, dtype=float)
                ok_arr = np.asarray(valid_flags, dtype=bool)
                vals = arr_s[ok_arr]
                st_r = psa.exact_wilcoxon(vals, null_value=0.0)

                # Pooled signed across ALL 9 mice vs ONLY valid mice
                pm_all, pc_all, cr_all = sum(p_mems), sum(p_cues), sum(crosses)
                pooled_all = cr_all / np.sqrt(pm_all * pc_all) if (pm_all > 0 and pc_all > 0) else np.nan
                pm_v = sum(v for v, ok in zip(p_mems, ok_arr) if ok)
                pc_v = sum(v for v, ok in zip(p_cues, ok_arr) if ok)
                cr_v = sum(v for v, ok in zip(crosses, ok_arr) if ok)
                pooled_valid = cr_v / np.sqrt(pm_v * pc_v) if (pm_v > 0 and pc_v > 0) else np.nan

                # Leave-one-mouse-out p range
                loo_ps = []
                if len(vals) >= 3:
                    for i in range(len(vals)):
                        loo_ps.append(psa.exact_wilcoxon(np.delete(vals, i), null_value=0.0)["p"])
                loo_min = float(np.min(loo_ps)) if loo_ps else np.nan
                loo_max = float(np.max(loo_ps)) if loo_ps else np.nan

                # Common-mouse intersection summary
                cvals = [arr_s[MICE.index(m)] for m in common_mice]
                c_st = psa.exact_wilcoxon(cvals, null_value=0.0) if len(cvals) >= 2 else dict(n=len(cvals), mean=np.nan, p=np.nan)

                stat_rows.append(dict(
                    scenario=scenario_label, pool=pool, epoch=ep, pair=pk,
                    n=int(st_r["n"]), m=int(st_r["m"]), pos=int(st_r["pos"]),
                    W=cnum(st_r["W"]), p=cnum(st_r["p"]),
                    mean=cnum(st_r["mean"]), sem=cnum(st_r["sem"]),
                    ci_lo_t95=cnum(st_r["ci_lo"]), ci_hi_t95=cnum(st_r["ci_hi"]),
                    pooled_signed=cnum(pooled_all),
                    pool_abs_cos=cnum(abs(pooled_all)) if np.isfinite(pooled_all) else np.nan,
                    mouse_mean_abs_cos=cnum(np.mean(np.abs(vals))) if len(vals) else np.nan,
                    min_cos=cnum(np.min(vals)) if len(vals) else np.nan,
                    max_cos=cnum(np.max(vals)) if len(vals) else np.nan,
                    loo_p_min=cnum(loo_min), loo_p_max=cnum(loo_max),
                    excluded_mice=",".join(excl),
                    pooled_signed_all_mice=cnum(pooled_all),
                    pooled_signed_valid_mice=cnum(pooled_valid),
                    pooled_change_excl_invalid=cnum(pooled_valid - pooled_all) if (np.isfinite(pooled_valid) and np.isfinite(pooled_all)) else np.nan,
                    common_N=int(len(common_mice)),
                    common_mean=cnum(c_st["mean"]),
                    common_p=cnum(c_st["p"]),
                ))

    stat_df = pd.DataFrame(stat_rows)
    stat_df["bh24"] = psa.bh_fdr(stat_df["p"].values)
    stat_df["holm24"] = psa.holm_adj(stat_df["p"].values)
    return pd.DataFrame(comp_rows), stat_df


def main():
    now_pt = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M PST")

    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    mc = pd.read_csv(VAL / "supp_mem_cue_angles_mouse.csv")
    ref_mc = pd.read_csv(VAL / "figS3_mem_cue_angles.csv")
    s24 = pd.read_csv(VAL / "supp_24reg_5epoch_summary.csv")
    pr = pd.read_csv(VAL / "per_region_rotation.csv")

    # Compute bad-block exclusion override for M36_20201126_g0 (single malformed balanced block)
    s3a_bad_ov, s3b_bad_ov = compute_bad_block_session_override()

    # --- Panel S3a: Build from frozen dot products & cross-check vs mc / ref_mc ---
    gs_main = gs[(gs.tag == "sqrt_all_gap0") & (gs.pool.isin(["olf6", "all"])) & (gs.epoch.isin(EPOCHS_4))].copy()
    comp_main, stats_main = summarize_s3a_scenario(gs_main, "main")

    # Sensitivity scenarios: qc, gap1, omit_bad_block
    gs_qc = gs[(gs.tag == "sqrt_qc_gap0") & (gs.pool.isin(["olf6", "all"])) & (gs.epoch.isin(EPOCHS_4))].copy()
    _, stats_qc = summarize_s3a_scenario(gs_qc, "qc")

    gs_gap1 = gs[(gs.tag == "sqrt_all_gap1") & (gs.pool.isin(["olf6", "all"])) & (gs.epoch.isin(EPOCHS_4))].copy()
    _, stats_gap1 = summarize_s3a_scenario(gs_gap1, "gap1")

    gs_bad = gs_main[~((gs_main.session == BAD_SESS) & (gs_main.pool == "all"))].copy()
    cols_dp = ["mouse", "session", "pool", "epoch", "pB", "pG", "pN", "pC", "cBC", "cGC", "cNC"]
    gs_bad = pd.concat([gs_bad[cols_dp], s3a_bad_ov[s3a_bad_ov.epoch.isin(EPOCHS_4)][cols_dp]], ignore_index=True)
    _, stats_bad = summarize_s3a_scenario(gs_bad, "omit_bad_block")

    sens_df = pd.concat([stats_main, stats_qc, stats_gap1, stats_bad], ignore_index=True)

    # Parity check against frozen supp_mem_cue_angles_mouse.csv and figS3_mem_cue_angles.csv
    max_sc_diff, max_pool_diff = 0.0, 0.0
    for _, row in stats_main.iterrows():
        pool, ep, pk = row["pool"], row["epoch"], row["pair"]
        rm = ref_mc[(ref_mc.pool == pool) & (ref_mc.epoch == ep)].iloc[0]
        max_pool_diff = max(max_pool_diff, abs(row["pool_abs_cos"] - float(rm[f"pool_abs_cos_{pk}"])))
        c_sub = comp_main[(comp_main.pool == pool) & (comp_main.epoch == ep) & (comp_main.pair == pk)].set_index("mouse")
        m_sub = mc[(mc.pool == pool) & (mc.epoch == ep)].set_index("mouse")
        for m in MICE:
            v1 = c_sub.loc[m, "signed_cos"]
            v2 = m_sub.loc[m, f"signed_cos_{pk}"]
            if pd.isna(v1) and pd.isna(v2):
                continue
            assert not (pd.isna(v1) or pd.isna(v2)), f"Valid mask mismatch {pool} {ep} {pk} {m}"
            max_sc_diff = max(max_sc_diff, abs(float(v1) - float(v2)))
    assert max_sc_diff < 1e-12 and max_pool_diff < 1e-12, f"Parity failed: {max_sc_diff}, {max_pool_diff}"
    print(f"S3a parity OK vs frozen CSVs: max_signed_diff={max_sc_diff:.2e}, max_pool_abs_diff={max_pool_diff:.2e}")

    # Export S3a CSVs (drop scenario column from stats24 for clean primary table)
    stats24_out = stats_main.drop(columns=["scenario"]).copy()
    comp_main.to_csv(WORK / "Source_Data_FigS3_panela_components.csv", index=False)
    stats24_out.to_csv(WORK / "Source_Data_FigS3_panela_stats.csv", index=False)
    sens_df.to_csv(WORK / "Source_Data_FigS3_panela_sensitivity.csv", index=False)

    # Keep backward-compatible 72-row Source_Data_FigS3_panela.csv
    s3a_rows = []
    cache_a = {}
    for pool in ["olf6", "all"]:
        cache_a[pool] = {}
        for ep in EPOCHS_4:
            sub_mc = mc[(mc.pool == pool) & (mc.epoch == ep)].set_index("mouse").reindex(MICE)
            rref = ref_mc[(ref_mc.pool == pool) & (ref_mc.epoch == ep)].iloc[0]
            ep_obj = {}
            for pk, _, _ in PAIRS:
                st_row = stats24_out[(stats24_out.pool == pool) & (stats24_out.epoch == ep) & (stats24_out.pair == pk)].iloc[0]
                c_sub = comp_main[(comp_main.pool == pool) & (comp_main.epoch == ep) & (comp_main.pair == pk)].set_index("mouse").reindex(MICE)
                ep_obj[pk] = {
                    "signed_stats": {
                        "n": int(st_row["n"]), "m": int(st_row["m"]), "pos": int(st_row["pos"]),
                        "mean": cnum(st_row["mean"]), "sem": cnum(st_row["sem"]),
                        "ci_lo": cnum(st_row["ci_lo_t95"]), "ci_hi": cnum(st_row["ci_hi_t95"]),
                        "W": cnum(st_row["W"]), "p": cnum(st_row["p"]),
                    },
                    "bh24": cnum(st_row["bh24"]),
                    "holm24": cnum(st_row["holm24"]),
                    "pooled_signed": cnum(st_row["pooled_signed"]),
                    "pool_abs_cos": cnum(st_row["pool_abs_cos"]),
                    "pooled_signed_valid_mice": cnum(st_row["pooled_signed_valid_mice"]),
                    "mouse_abs_cos": cnum(st_row["mouse_mean_abs_cos"]),
                    "loo_p_min": cnum(st_row["loo_p_min"]),
                    "loo_p_max": cnum(st_row["loo_p_max"]),
                    "common_N": int(st_row["common_N"]),
                    "common_mean": cnum(st_row["common_mean"]),
                    "common_p": cnum(st_row["common_p"]),
                    "min_cos": cnum(st_row["min_cos"]),
                    "max_cos": cnum(st_row["max_cos"]),
                    "mice_signed": {m: cnum(c_sub.loc[m, "signed_cos"]) for m in MICE},
                    "dropped_mice": [m for m in MICE if not bool(c_sub.loc[m, "valid"])],
                }
            cache_a[pool][ep] = ep_obj
            for m in MICE:
                s3a_rows.append(dict(
                    pool=pool, epoch=ep, mouse=m,
                    signed_cos_BC=sub_mc.loc[m, "signed_cos_BC"],
                    signed_cos_GC=sub_mc.loc[m, "signed_cos_GC"],
                    signed_cos_NC=sub_mc.loc[m, "signed_cos_NC"],
                    abs_cos_BC=sub_mc.loc[m, "abs_cos_BC"],
                    abs_cos_GC=sub_mc.loc[m, "abs_cos_GC"],
                    abs_cos_NC=sub_mc.loc[m, "abs_cos_NC"],
                    pool_abs_cos_BC=float(rref["pool_abs_cos_BC"]),
                    pool_abs_cos_GC=float(rref["pool_abs_cos_GC"]),
                    pool_abs_cos_NC=float(rref["pool_abs_cos_NC"]),
                ))
    pd.DataFrame(s3a_rows).to_csv(WORK / "Source_Data_FigS3_panela.csv", index=False)

    # --- Panel S3b: 24 regions x 5 epochs matrix + 360-row stats + bad-block sensitivity ---
    mid_bd = s24[s24.epoch == "mid"].set_index("region")["BD"].sort_values(ascending=False)
    reg_order = mid_bd.index.tolist()
    assert len(reg_order) == 24
    n_map = s24[s24.epoch == "mid"].set_index("region")["N"].to_dict()

    # Main mouse-level table (1,120 rows)
    pr24 = pr[pr.region.isin(reg_order)].copy()
    pr24["BD"] = 0.5 * (pr24["BG"] + pr24["BN"])
    pr24_m = pr24.groupby(["region", "epoch", "mouse"], as_index=False)[
        ["n_u", "BB", "BG", "GG", "BN", "NN", "BD", "rot_G", "rot_inter"]
    ].mean()

    # Bad-block sensitivity mouse-level table
    pr24_bad = pr24[pr24.session != BAD_SESS].copy()
    ov_cols = ["mouse", "session", "region", "epoch", "n_u", "BB", "BG", "GG", "BN", "NN", "BD", "rot_G", "rot_inter"]
    s3b_ov24 = s3b_bad_ov[s3b_bad_ov.region.isin(reg_order)][ov_cols].copy()
    pr24_bad = pd.concat([pr24_bad[ov_cols], s3b_ov24], ignore_index=True)
    pr24_bad_m = pr24_bad.groupby(["region", "epoch", "mouse"], as_index=False)[
        ["BD", "rot_G", "rot_inter"]
    ].mean()

    stats360_rows = []
    max_s3b_diff = 0.0
    for metric, null_v, pcol, qcol in [
        ("BD", 0.5, "p_BD", "q_bh_120_BD"),
        ("rot_G", 0.0, "p_rot_G", "q_bh_120_rot_G"),
        ("rot_inter", 0.0, "p_rot_inter", "q_bh_120_rot_inter"),
    ]:
        tmp_main, tmp_bad = [], []
        for reg in reg_order:
            for ep in EPOCHS_5:
                v_m = pr24_m[(pr24_m.region == reg) & (pr24_m.epoch == ep)][metric].values
                v_b = pr24_bad_m[(pr24_bad_m.region == reg) & (pr24_bad_m.epoch == ep)][metric].values
                rm = psa.exact_wilcoxon(v_m, null_value=null_v)
                rb = psa.exact_wilcoxon(v_b, null_value=null_v)
                ref_row = s24[(s24.region == reg) & (s24.epoch == ep)].iloc[0]
                max_s3b_diff = max(
                    max_s3b_diff,
                    abs(rm["mean"] - float(ref_row[metric])),
                    abs(rm["p"] - float(ref_row[pcol])),
                )
                tmp_main.append((reg, ep, rm, float(ref_row[qcol])))
                tmp_bad.append(rb)
        q_bad = psa.bh_fdr([rb["p"] for rb in tmp_bad])
        q_main = psa.bh_fdr([rm["p"] for _, _, rm, _ in tmp_main])
        for (reg, ep, rm, q_ref), qm, rb, qb in zip(tmp_main, q_main, tmp_bad, q_bad):
            assert abs(qm - q_ref) < 1e-12
            m_nz = int(rm["m"])
            p_floor = float(2.0 ** (1 - m_nz)) if m_nz >= 1 else 1.0
            stats360_rows.append(dict(
                region=reg, epoch=ep, metric=metric,
                estimate=cnum(rm["mean"]), n=int(rm["n"]), m=m_nz, pos=int(rm["pos"]),
                W=cnum(rm["W"]), p=cnum(rm["p"]), sem=cnum(rm["sem"]),
                ci_lo_t95=cnum(rm["ci_lo"]), ci_hi_t95=cnum(rm["ci_hi"]),
                p_floor=p_floor, q120=float(qm),
                nominal_p05=bool(rm["p"] < 0.05),
                bh_pass_q05=bool(qm < 0.05),
                badblk_estimate=cnum(rb["mean"]),
                badblk_p=cnum(rb["p"]),
                badblk_q120=float(qb),
                badblk_nominal_p05=bool(rb["p"] < 0.05),
            ))
    assert max_s3b_diff < 1e-12, f"S3b parity failed: {max_s3b_diff}"
    s360_df = pd.DataFrame(stats360_rows)
    print(f"S3b parity OK vs frozen CSVs: max_diff={max_s3b_diff:.2e}, m<=5: {(s360_df.m<=5).sum()}, m<n: {(s360_df.m<s360_df.n).sum()}")

    s360_df.to_csv(WORK / "Source_Data_FigS3_panelb_stats360.csv", index=False)

    s24_sorted = s24.copy()
    s24_sorted["reg_rank"] = s24_sorted["region"].map({r: i for i, r in enumerate(reg_order)})
    s24_sorted["ep_rank"] = s24_sorted["epoch"].map({e: i for i, e in enumerate(EPOCHS_5)})
    s24_sorted = s24_sorted.sort_values(["reg_rank", "ep_rank"]).drop(columns=["reg_rank", "ep_rank"])
    s24_sorted.to_csv(WORK / "Source_Data_FigS3_panelb.csv", index=False)
    pr24_m.to_csv(WORK / "Source_Data_FigS3_panelb_mouse.csv", index=False)

    mat_data = {}
    for metric in ("BD", "rot_G", "rot_inter"):
        sub_m = s360_df[s360_df.metric == metric]
        vals_mat = np.zeros((24, 5), dtype=float)
        p_mat = np.zeros((24, 5), dtype=float)
        q_mat = np.zeros((24, 5), dtype=float)
        m_mat = np.zeros((24, 5), dtype=int)
        for ri, reg in enumerate(reg_order):
            for ci, ep in enumerate(EPOCHS_5):
                row = sub_m[(sub_m.region == reg) & (sub_m.epoch == ep)].iloc[0]
                vals_mat[ri, ci] = float(row["estimate"])
                p_mat[ri, ci] = float(row["p"])
                q_mat[ri, ci] = float(row["q120"])
                m_mat[ri, ci] = int(row["m"])
        mat_data[metric] = {
            "values": vals_mat.tolist(),
            "p": p_mat.tolist(),
            "q_bh_120": q_mat.tolist(),
            "m_nonzero": m_mat.tolist(),
            "n_nom_p05": int((p_mat < 0.05).sum()),
            "n_bh_q05": int((q_mat < 0.05).sum()),
            "min_q_bh_120": float(np.min(q_mat)),
            "min_val": float(np.min(vals_mat)),
            "max_val": float(np.max(vals_mat)),
            "n_badblk_nom_p05": int(sub_m["badblk_nominal_p05"].sum()),
        }

    # Record bad-block flips
    flips = s360_df[s360_df.nominal_p05 != s360_df.badblk_nominal_p05][
        ["region", "epoch", "metric", "n", "estimate", "p", "badblk_estimate", "badblk_p"]
    ].to_dict(orient="records")

    # Summary stats for cache metadata / footnote / ledger
    n_total_cells = len(comp_main)
    n_valid = int(comp_main["valid"].sum())
    n_invalid = int((~comp_main["valid"]).sum())
    n_above = int(comp_main["above_unit_range"].sum())
    excl_by_pair = comp_main[~comp_main["valid"]].groupby("pair")["mouse"].count().to_dict()

    cache = {
        "meta": {
            "version": "v2_post_audit",
            "timestamp_pt": now_pt,
            "s3a_total_cells": n_total_cells,
            "s3a_valid_cells": n_valid,
            "s3a_invalid_cells": n_invalid,
            "s3a_invalid_by_pair": {k: int(v) for k, v in excl_by_pair.items()},
            "s3a_above_unit_range": n_above,
            "s3a_min_bh24": float(stats24_out["bh24"].min()),
            "s3a_min_holm24": float(stats24_out["holm24"].min()),
            "s3b_m_le5": int((s360_df["m"] <= 5).sum()),
            "s3b_zero_diff_cells": int((s360_df["m"] < s360_df["n"]).sum()),
            "s3b_badblk_flips": flips,
        },
        "panel_a": cache_a,
        "panel_b": {
            "regions": reg_order,
            "is_olf6": [r in OLF6 for r in reg_order],
            "N_mice": [int(n_map[r]) for r in reg_order],
            "epochs": EPOCHS_5,
            "matrices": mat_data,
        },
    }

    out_json = WORK / "figS3_plot_cache.json"
    out_json.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Saved {out_json} ({out_json.stat().st_size} bytes, {now_pt})")
    print(f"S3a summary: valid={n_valid}/{n_total_cells}, invalid={n_invalid} {excl_by_pair}, |cos|>1={n_above}, min_BH24={cache['meta']['s3a_min_bh24']:.4f}, min_Holm24={cache['meta']['s3a_min_holm24']:.4f}")
    print(f"S3b bad-block nominal flips ({len(flips)}): {flips}")


if __name__ == "__main__":
    main()
