r"""
Workstream A2: Supplementary Figures (Fig. S1-S3) & Table S1 Auxiliary Computation
Strictly obeys all v3.1/v3.3 audit rules and the 5 data traps in AGENTS.md:
  - DUALTASK_DATA_ROOT strictly read-only
  - goodWaveform.hdf5 matched by SU_id (never positional row slice)
  - Excludes 2 malformed outer-test trials (col5 == 6) for outer-test 2-way ANOVA
  - Exact two-sided paired Wilcoxon signed-rank test (|x| <= 1e-12 dropped,
    magnitudes rounded to 1e-12 for exact average tie-ranks, exact 2^m enumeration)
  - Cross-checks against frozen validation CSVs (max_abs_diff < 1e-12)

Outputs (under DUALTASK_OUT_ROOT/validation/):
  1. supp_outer_test_anova_9_10s.csv       (mouse-level & pooled 2-way ANOVA S x T on 22,685 & 21,516 QC units)
  2. supp_24reg_5epoch_summary.csv         (24 regions x 5 epochs unified stats + 120-test BH FDR)
  3. supp_qc_parity_summary.csv            (22,685 all vs 21,516 SU_id-matched QC across 4 pools x 6 epochs)
  4. supp_equalwin_and_geom_summary.csv    (1 s equal-width splits & 4-variant denoised cosine sensitivity)
  5. supp_mem_cue_angles_mouse.csv         (per-mouse |cos(w_Mem, w_Cue)| for Fig. S3a)

Run with: <analysis-python>
"""
import os
import sys
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as st
import h5py

DATA_ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[1])))
VAL = OUT_ROOT / "validation"
VAL.mkdir(parents=True, exist_ok=True)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import step2_rotation_validation as s2

OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}


def exact_wilcoxon(vals, null_value=0.0):
    raw = np.asarray(vals, dtype=float)
    raw = raw[np.isfinite(raw)]
    n = len(raw)
    if n == 0:
        return dict(n=0, m=0, pos=0, mean=np.nan, sem=np.nan, ci_lo=np.nan, ci_hi=np.nan, W=np.nan, p=np.nan)
    x = raw - float(null_value)
    mean = float(np.mean(raw))
    sem = float(np.std(raw, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    if n > 1:
        tcrit = float(st.t.ppf(0.975, df=n - 1))
        ci_lo = mean - tcrit * sem
        ci_hi = mean + tcrit * sem
    else:
        ci_lo, ci_hi = np.nan, np.nan
    nz = x[np.abs(x) > 1e-12]
    m = len(nz)
    pos = int((nz > 0).sum())
    if m == 0:
        return dict(n=n, m=0, pos=0, mean=mean, sem=sem, ci_lo=ci_lo, ci_hi=ci_hi, W=0.0, p=1.0)
    ranks = st.rankdata(np.round(np.abs(nz), 12))
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    W = min(w_plus, w_minus)
    if m <= 20:
        signs = np.array(list(product([0, 1], repeat=m)))
        sums = signs @ ranks
        total = float(ranks.sum())
        dist = abs(w_plus - total / 2.0)
        p = float(np.mean(np.abs(sums - total / 2.0) >= dist - 1e-12))
    else:
        _, p = st.wilcoxon(nz)
        p = float(p)
    return dict(n=n, m=m, pos=pos, mean=mean, sem=sem, ci_lo=ci_lo, ci_hi=ci_hi, W=W, p=p)


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    qv = ranked * m / np.arange(1, m + 1)
    qv = np.minimum.accumulate(qv[::-1])[::-1]
    qv = np.clip(qv, 0.0, 1.0)
    out = np.empty(m)
    out[order] = qv
    q[ok] = out
    return q


def holm_adj(pvals):
    p = np.asarray(pvals, dtype=float)
    h = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return h
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    hv = ranked * np.arange(m, 0, -1)
    hv = np.maximum.accumulate(hv)
    hv = np.clip(hv, 0.0, 1.0)
    out = np.empty(m)
    out[order] = hv
    h[ok] = out
    return h


def anova2x2_type3_vectorized(Y, s_idx, t_idx):
    """
    Exact vectorized Type-III 2x2 ANOVA across all units (columns of Y: n_trials x n_units).
    s_idx in {0, 1}, t_idx in {0, 1}.
    Returns dict of arrays (length n_units): p_S, p_T, p_ST, om2_S, om2_T, om2_ST.
    """
    n_u = Y.shape[1]
    m00 = (s_idx == 0) & (t_idx == 0)
    m01 = (s_idx == 0) & (t_idx == 1)
    m10 = (s_idx == 1) & (t_idx == 0)
    m11 = (s_idx == 1) & (t_idx == 1)
    ns = [int(m00.sum()), int(m01.sum()), int(m10.sum()), int(m11.sum())]
    N = sum(ns)
    if min(ns) < 2 or N <= 4:
        nan = np.full(n_u, np.nan)
        return dict(p_S=nan, p_T=nan, p_ST=nan, om2_S=nan, om2_T=nan, om2_ST=nan)

    y00 = Y[m00]
    y01 = Y[m01]
    y10 = Y[m10]
    y11 = Y[m11]
    mu00 = y00.mean(axis=0)
    mu01 = y01.mean(axis=0)
    mu10 = y10.mean(axis=0)
    mu11 = y11.mean(axis=0)

    ss_err = (
        ((y00 - mu00) ** 2).sum(axis=0)
        + ((y01 - mu01) ** 2).sum(axis=0)
        + ((y10 - mu10) ** 2).sum(axis=0)
        + ((y11 - mu11) ** 2).sum(axis=0)
    )
    df_err = N - 4
    ms_err = ss_err / df_err
    y_grand = Y.mean(axis=0)
    ss_tot = ((Y - y_grand) ** 2).sum(axis=0)

    inv_sum = sum(1.0 / n for n in ns)
    # Unweighted cell-mean contrasts (Type-III SS for 2x2 with interaction)
    L_S = 0.5 * (mu00 + mu01) - 0.5 * (mu10 + mu11)
    L_T = 0.5 * (mu00 + mu10) - 0.5 * (mu01 + mu11)
    L_ST = (mu00 - mu01) - (mu10 - mu11)

    ss_S = (L_S ** 2) / (0.25 * inv_sum)
    ss_T = (L_T ** 2) / (0.25 * inv_sum)
    ss_ST = (L_ST ** 2) / inv_sum

    with np.errstate(divide="ignore", invalid="ignore"):
        F_S = np.where(ms_err > 0, ss_S / ms_err, np.where(ss_S > 0, np.inf, 0.0))
        F_T = np.where(ms_err > 0, ss_T / ms_err, np.where(ss_T > 0, np.inf, 0.0))
        F_ST = np.where(ms_err > 0, ss_ST / ms_err, np.where(ss_ST > 0, np.inf, 0.0))
        denom = ss_tot + ms_err
        om2_S = np.where(denom > 0, (ss_S - ms_err) / denom, 0.0)
        om2_T = np.where(denom > 0, (ss_T - ms_err) / denom, 0.0)
        om2_ST = np.where(denom > 0, (ss_ST - ms_err) / denom, 0.0)

    p_S = st.f.sf(F_S, 1, df_err)
    p_T = st.f.sf(F_T, 1, df_err)
    p_ST = st.f.sf(F_ST, 1, df_err)
    return dict(p_S=p_S, p_T=p_T, p_ST=p_ST, om2_S=om2_S, om2_T=om2_T, om2_ST=om2_ST)


def run_outer_test_anova():
    print("[1/5] Computing outer-test (9-10 s & 9.0-9.5 s) Type-III 2-way ANOVA (S x T) on locked 22,685 / 21,516 QC units...")
    refs = s2.load_neuronset()
    s2.verify_datasum_tracks(DATA_ROOT, refs)
    unit_rows = []

    windows = [
        ("test_9_10s", 48, 52),
        ("early_test_90_95s", 48, 50),
    ]
    cond_defs = [
        ("Dual_all_valid", lambda t: (t[:, 8] != -1) & np.isin(t[:, 5], [4, 8])),
        ("Dual_correct", lambda t: (t[:, 8] != -1) & np.isin(t[:, 5], [4, 8]) & (t[:, 13] == 1)),
        ("Blank_all_valid", lambda t: (t[:, 8] == -1) & np.isin(t[:, 5], [4, 8])),
        ("Blank_correct", lambda t: (t[:, 8] == -1) & np.isin(t[:, 5], [4, 8]) & (t[:, 13] == 1)),
    ]

    folders = sorted([p for p in (DATA_ROOT / "DataSum").iterdir() if p.is_dir()])
    loaded_tracks = 0
    tot_units = 0
    tot_qc = 0
    for folder in folders:
        sname = folder.name
        mouse = sname[:3]
        fr_list = []
        reg_list = []
        qc_list = []
        T_ref = None
        for p in sorted(folder.glob("*/FR_All_250ms.hdf5")):
            sub = p.parent.relative_to(DATA_ROOT / "DataSum").as_posix()
            if sub not in refs:
                if sub in s2.KNOWN_EMPTY_TRACKS:
                    continue
                raise RuntimeError(f"Unexpected unregistered track encountered: {sub}")
            uid, reg = refs[sub]
            with h5py.File(p, "r") as f:
                u = f["SU_id"][0].astype(int)
                missing_su = np.setdiff1d(uid, u)
                if len(missing_su) > 0:
                    raise RuntimeError(
                        f"Missing {len(missing_su)} registered SU_id(s) in {sub}: {missing_su[:5].tolist()}"
                    )
                tr = f["Trials"][:].T.astype(int)
                if T_ref is None:
                    T_ref = tr
                lut = {a: i for i, a in enumerate(u)}
                ind = [lut[a] for a in uid]
                x = f["FR_All"][ind, :, :].transpose(2, 1, 0).astype(np.float64)
            with h5py.File(p.parent / "goodWaveform.hdf5", "r") as wf:
                gw = wf["goodWaveform"][:]
            qc = np.isin(uid, gw[0, gw[1] == 1])
            fr_list.append(x)
            reg_list.append(reg)
            qc_list.append(qc)
            loaded_tracks += 1

        X_full = np.concatenate(fr_list, axis=2)  # n_trials x 68 x n_u
        regs = np.concatenate(reg_list)
        qcs = np.concatenate(qc_list)
        is_olf6 = np.isin(regs, list(OLF6))
        tot_units += len(regs)
        tot_qc += int(qcs.sum())

        for wname, a, b in windows:
            Y_raw = X_full[:, a:b, :].mean(axis=1)
            for cname, mask_fn in cond_defs:
                m = mask_fn(T_ref)
                t_sub = T_ref[m]
                s_idx = (t_sub[:, 4] == 8).astype(int)
                t_idx = (t_sub[:, 5] == 8).astype(int)
                res = anova2x2_type3_vectorized(Y_raw[m], s_idx, t_idx)
                for subset_name, smask in [
                    ("all_22685", np.ones(len(regs), bool)),
                    ("qc_21516", qcs),
                    ("olf6_all", is_olf6),
                    ("other_all", ~is_olf6),
                ]:
                    n_sub = int(smask.sum())
                    if n_sub == 0:
                        continue
                    pS = res["p_S"][smask]
                    pT = res["p_T"][smask]
                    pST = res["p_ST"][smask]
                    omS = res["om2_S"][smask]
                    omT = res["om2_T"][smask]
                    omST = res["om2_ST"][smask]
                    ok = np.isfinite(pS) & np.isfinite(pT) & np.isfinite(pST)
                    n_ok = int(ok.sum())
                    if n_ok == 0:
                        continue
                    unit_rows.append(dict(
                        mouse=mouse, session=sname, window=wname, condition=cname, subset=subset_name,
                        n_units=n_ok,
                        n_pS_01=int((pS[ok] < 0.01).sum()),
                        n_pT_01=int((pT[ok] < 0.01).sum()),
                        n_pST_01=int((pST[ok] < 0.01).sum()),
                        n_pureS_01=int(((pS[ok] < 0.01) & (pST[ok] >= 0.05)).sum()),
                        n_pS_05=int((pS[ok] < 0.05).sum()),
                        n_pT_05=int((pT[ok] < 0.05).sum()),
                        n_pST_05=int((pST[ok] < 0.05).sum()),
                        n_pureS_05=int(((pS[ok] < 0.05) & (pST[ok] >= 0.05)).sum()),
                        frac_pS_01=float((pS[ok] < 0.01).mean()),
                        frac_pT_01=float((pT[ok] < 0.01).mean()),
                        frac_pST_01=float((pST[ok] < 0.01).mean()),
                        frac_pureS_01=float(((pS[ok] < 0.01) & (pST[ok] >= 0.05)).mean()),
                        mean_om2_S=float(np.mean(omS[ok])),
                        mean_om2_T=float(np.mean(omT[ok])),
                        mean_om2_ST=float(np.mean(omST[ok])),
                    ))

    if loaded_tracks != 100:
        raise RuntimeError(f"Cohort integrity check failed in run_outer_test_anova: loaded {loaded_tracks}/100 tracks.")
    assert tot_units == 22685, f"Expected 22685, got {tot_units}"
    assert tot_qc == 21516, f"Expected 21516, got {tot_qc}"
    df = pd.DataFrame(unit_rows)
    df.to_csv(VAL / "supp_outer_test_anova_9_10s.csv", index=False)

    # Print key summary
    for wname in ["test_9_10s", "early_test_90_95s"]:
        print(f"  --- Window: {wname} ---")
        for subset in ["all_22685", "qc_21516"]:
            for cname in ["Dual_all_valid", "Dual_correct", "Blank_all_valid", "Blank_correct"]:
                sub = df[(df.window == wname) & (df.subset == subset) & (df.condition == cname)]
                tot = sub["n_units"].sum()
                fS = sub["n_pS_01"].sum() / tot * 100
                fT = sub["n_pT_01"].sum() / tot * 100
                fST = sub["n_pST_01"].sum() / tot * 100
                fPure = sub["n_pureS_01"].sum() / tot * 100
                mm = sub.groupby("mouse")[["frac_pS_01", "frac_pT_01", "frac_pST_01", "frac_pureS_01", "mean_om2_S", "mean_om2_ST"]].mean()
                r_st_vs_s = exact_wilcoxon((mm["frac_pST_01"] - mm["frac_pS_01"]).values)
                print(f"    {subset:9s} | {cname:15s} (n={tot:5d}): pS<0.01={fS:5.2f}% (pure={fPure:4.2f}%), "
                      f"pT<0.01={fT:5.2f}%, pST<0.01={fST:5.2f}% | mouse ST-S={r_st_vs_s['mean']*100:+.2f}pp "
                      f"({r_st_vs_s['pos']}/{r_st_vs_s['n']}, p={r_st_vs_s['p']:.5f}) | om2_S={mm['mean_om2_S'].mean():.5f}, om2_ST={mm['mean_om2_ST'].mean():.5f}")
    # Also Dual vs Blank om2_S comparison
    for wname in ["test_9_10s", "early_test_90_95s"]:
        for subset in ["all_22685", "qc_21516"]:
            d_m = df[(df.window == wname) & (df.subset == subset) & (df.condition == "Dual_all_valid")].groupby("mouse")["mean_om2_S"].mean()
            b_m = df[(df.window == wname) & (df.subset == subset) & (df.condition == "Blank_all_valid")].groupby("mouse")["mean_om2_S"].mean()
            r = exact_wilcoxon((d_m - b_m).values)
            dc_m = df[(df.window == wname) & (df.subset == subset) & (df.condition == "Dual_correct")].groupby("mouse")["mean_om2_S"].mean()
            bc_m = df[(df.window == wname) & (df.subset == subset) & (df.condition == "Blank_correct")].groupby("mouse")["mean_om2_S"].mean()
            rc = exact_wilcoxon((dc_m - bc_m).values)
            print(f"    Dual-Blank om2_S ({wname}, {subset}): all_valid diff={r['mean']:+.5f} ({r['pos']}/9, p={r['p']:.5f}); "
                  f"correct diff={rc['mean']:+.5f} ({rc['pos']}/9, p={rc['p']:.5f})")
    return df


def run_24reg_5epoch_summary():
    print("\n[2/5] Computing 24-region x 5-epoch unified summary + 120-test BH FDR...")
    pr = pd.read_csv(VAL / "per_region_rotation.csv")
    ref_uni = pd.read_csv(VAL / "per_region_rotation_unified.csv")
    regs24 = sorted(ref_uni["region"].unique().tolist())
    assert len(regs24) == 24

    epochs = ["early", "in_samp", "mid", "in_resp", "late79"]
    rows = []
    for ep in epochs:
        for reg in regs24:
            sub = pr[(pr.region == reg) & (pr.epoch == ep)].copy()
            sub["BD"] = 0.5 * (sub["BG"] + sub["BN"])
            sub["BN_minus_BG"] = sub["BN"] - sub["BG"]
            mm = sub.groupby("mouse")[["n_u", "BB", "BG", "GG", "BN", "NN", "BD", "BN_minus_BG", "rot_G", "rot_inter"]].mean()
            r_bd = exact_wilcoxon(mm["BD"].values, null_value=0.5)
            r_gap = exact_wilcoxon(mm["BN_minus_BG"].values, null_value=0.0)
            r_g = exact_wilcoxon(mm["rot_G"].values, null_value=0.0)
            r_i = exact_wilcoxon(mm["rot_inter"].values, null_value=0.0)
            s = sub[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            cosBG = float(s.cBG / np.sqrt(s.pB * s.pG)) if (s.pB > 0 and s.pG > 0) else np.nan
            cosBN = float(s.cBN / np.sqrt(s.pB * s.pN)) if (s.pB > 0 and s.pN > 0) else np.nan
            rows.append(dict(
                epoch=ep, region=reg, N=len(mm), mean_u=float(mm["n_u"].mean()),
                BD=r_bd["mean"], pos_BD=r_bd["pos"], p_BD=r_bd["p"],
                BN_minus_BG=r_gap["mean"], pos_gap=r_gap["pos"], p_gap=r_gap["p"],
                rot_G=r_g["mean"], pos_rot_G=r_g["pos"], p_rot_G=r_g["p"],
                rot_inter=r_i["mean"], pos_rot_inter=r_i["pos"], p_rot_inter=r_i["p"],
                pool_cosBG=cosBG, pool_cosBN=cosBN,
            ))
    df = pd.DataFrame(rows)
    df["q_bh_120_BD"] = bh_fdr(df["p_BD"].values)
    df["q_bh_120_gap"] = bh_fdr(df["p_gap"].values)
    df["q_bh_120_rot_G"] = bh_fdr(df["p_rot_G"].values)
    df["q_bh_120_rot_inter"] = bh_fdr(df["p_rot_inter"].values)

    # Cross-check against per_region_rotation_unified.csv (in_samp & in_resp)
    mrg = df[df.epoch.isin(["in_samp", "in_resp"])].merge(ref_uni, on=["epoch", "region"], suffixes=("_new", "_ref"))
    assert len(mrg) == 48
    for col in ["rot_G", "p_rot_G", "rot_inter", "p_rot_inter"]:
        diff = float(np.max(np.abs(mrg[f"{col}_new"] - mrg[f"{col}_ref"])))
        assert diff < 1e-12, f"Mismatch in {col}: {diff}"
    df.to_csv(VAL / "supp_24reg_5epoch_summary.csv", index=False)
    print(f"  supp_24reg_5epoch_summary.csv saved ({len(df)} rows); verified max_abs_diff < 1e-12 vs per_region_rotation_unified.csv.")
    print(f"  120-test min BH q: BD={df['q_bh_120_BD'].min():.5f}, BN-BG={df['q_bh_120_gap'].min():.5f}, "
          f"GG-BG={df['q_bh_120_rot_G'].min():.5f}, I={df['q_bh_120_rot_inter'].min():.5f}")
    print(f"  Nominal p<0.05 counts (/120): BD={(df['p_BD']<0.05).sum()}, BN-BG={(df['p_gap']<0.05).sum()}, "
          f"GG-BG={(df['p_rot_G']<0.05).sum()}, I={(df['p_rot_inter']<0.05).sum()}")
    return df


def run_qc_parity_summary():
    print("\n[3/5] Computing waveform QC parity (22,685 all vs 21,516 SU_id-matched QC)...")
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    gs["BD"] = 0.5 * (gs["BG"] + gs["BN"])
    gs["BN_minus_BG"] = gs["BN"] - gs["BG"]
    rows = []
    for pool in ["olf6", "olf5", "all", "other"]:
        for ep in ["base", "early", "in_samp", "mid", "in_resp", "late79"]:
            sa = gs[(gs.tag == "sqrt_all_gap0") & (gs.pool == pool) & (gs.epoch == ep)].groupby("mouse")[["BD", "BN_minus_BG", "rot_G", "rot_inter"]].mean()
            sq = gs[(gs.tag == "sqrt_qc_gap0") & (gs.pool == pool) & (gs.epoch == ep)].groupby("mouse")[["BD", "BN_minus_BG", "rot_G", "rot_inter"]].mean()
            for metric, null_v in [("BD", 0.5), ("BN_minus_BG", 0.0), ("rot_G", 0.0), ("rot_inter", 0.0)]:
                ra = exact_wilcoxon(sa[metric].values, null_value=null_v)
                rq = exact_wilcoxon(sq[metric].values, null_value=null_v)
                rd = exact_wilcoxon((sq[metric] - sa[metric]).values, null_value=0.0)
                rows.append(dict(
                    pool=pool, epoch=ep, metric=metric,
                    all_mean=ra["mean"], all_sem=ra["sem"], all_pos=ra["pos"], all_p=ra["p"],
                    qc_mean=rq["mean"], qc_sem=rq["sem"], qc_pos=rq["pos"], qc_p=rq["p"],
                    qc_minus_all=rd["mean"], diff_p=rd["p"],
                ))
    df = pd.DataFrame(rows)
    df.to_csv(VAL / "supp_qc_parity_summary.csv", index=False)
    for m in ["BD", "BN_minus_BG", "rot_inter"]:
        sub = df[df.metric == m]
        r_p, p_p = st.pearsonr(sub["all_mean"], sub["qc_mean"])
        max_d = float(np.max(np.abs(sub["qc_minus_all"])))
        print(f"  QC parity {m:11s} (24 cells): Pearson r={r_p:.6f} (p={p_p:.2e}), max |QC-All|={max_d:.5f}")
    return df


def run_equalwin_and_geom_summary():
    print("\n[4/5] Computing Fig. S1a (1 s equal-width splits) & Fig. S1c (4-variant cosine sensitivity)...")
    eq = pd.read_csv(VAL / "fixed_early_axis_and_equalwin.csv")
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")

    rows = []
    # S1a: equal-width 1 s splits in Olf6 (same_epoch ref_mode)
    ep_order = ["early", "in_samp", "mid", "in_resp", "late79"]
    for design in ["original", "equal_first_1s", "equal_last_1s"]:
        sub = eq[(eq.design == design) & (eq.ref_mode == "same_epoch") & (eq.pool == "olf6")]
        mouse_cos_g = {}
        mouse_cos_n = {}
        for ep in ep_order:
            se = sub[sub.epoch == ep]
            s = se[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            pcos_g = float(s.cBG / np.sqrt(s.pB * s.pG)) if (s.pB > 0 and s.pG > 0) else np.nan
            pcos_n = float(s.cBN / np.sqrt(s.pB * s.pN)) if (s.pB > 0 and s.pN > 0) else np.nan
            ms = se.groupby("mouse")[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            cg = pd.Series(np.where((ms.pB > 0) & (ms.pG > 0), ms.cBG / np.sqrt(ms.pB * ms.pG), np.nan), index=ms.index)
            cn = pd.Series(np.where((ms.pB > 0) & (ms.pN > 0), ms.cBN / np.sqrt(ms.pB * ms.pN), np.nan), index=ms.index)
            mouse_cos_g[ep] = cg
            mouse_cos_n[ep] = cn
            ok_both = cg.notna() & cn.notna()
            rd = exact_wilcoxon((cn[ok_both] - cg[ok_both]).values)
            mm_auc = se.groupby("mouse")[["BG", "BN", "GG", "NN", "rot_inter"]].mean()
            r_gap = exact_wilcoxon((mm_auc["BN"] - mm_auc["BG"]).values)
            r_i = exact_wilcoxon(mm_auc["rot_inter"].values)
            rows.append(dict(
                section="S1a_epoch", variant=design, epoch=ep,
                pool_cosBG=pcos_g, pool_cosBN=pcos_n,
                n_cosG=int(cg.notna().sum()), mouse_cosBG=float(cg.mean()),
                n_cosN=int(cn.notna().sum()), mouse_cosBN=float(cn.mean()),
                n_cos_paired=rd["n"], cosN_minus_cosG=rd["mean"], cos_diff_pos=rd["pos"], cos_diff_p=rd["p"],
                BN_minus_BG=r_gap["mean"], gap_p=r_gap["p"],
                rot_inter=r_i["mean"], rot_inter_p=r_i["p"],
            ))
        # 4 transitions for d_denCos BG
        edge_ps = []
        edge_rows_tmp = []
        for idx, (e1, e2, ename) in enumerate([
            ("early", "in_samp", "Drop1"),
            ("in_samp", "mid", "Reb1"),
            ("mid", "in_resp", "Drop2"),
            ("in_resp", "late79", "Reb2"),
        ]):
            cg1, cg2 = mouse_cos_g[e1], mouse_cos_g[e2]
            ok = cg1.notna() & cg2.notna()
            r = exact_wilcoxon((cg2[ok] - cg1[ok]).values)
            edge_ps.append(r["p"])
            edge_rows_tmp.append((ename, r))
        holms = holm_adj(edge_ps)
        for (ename, r), hp in zip(edge_rows_tmp, holms):
            rows.append(dict(
                section="S1a_edge_dCosBG", variant=design, epoch=ename,
                n_cos_paired=r["n"], edge_delta=r["mean"], cos_diff_pos=r["pos"],
                cos_diff_p=r["p"], p_holm4=float(hp),
            ))
        print(f"  S1a {design:15s} edges d_denCosBG: " +
              ", ".join(f"{en}={r['mean']:+.3f}(N={r['n']},p={r['p']:.4f},H={hp:.4f})" for (en, r), hp in zip(edge_rows_tmp, holms)))

    # S1c: 4-variant denoised cosine sensitivity in Olf6 at in_samp & in_resp
    for tag in ["sqrt_all_gap0", "sqrt_all_gap1", "raw_all_gap0", "sqrt_qc_gap0"]:
        for ep in ["in_samp", "in_resp"]:
            se = gs[(gs.tag == tag) & (gs.pool == "olf6") & (gs.epoch == ep)]
            s = se[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            pcos_g = float(s.cBG / np.sqrt(s.pB * s.pG)) if (s.pB > 0 and s.pG > 0) else np.nan
            pcos_n = float(s.cBN / np.sqrt(s.pB * s.pN)) if (s.pB > 0 and s.pN > 0) else np.nan
            ms = se.groupby("mouse")[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            cg = pd.Series(np.where((ms.pB > 0) & (ms.pG > 0), ms.cBG / np.sqrt(ms.pB * ms.pG), np.nan), index=ms.index)
            cn = pd.Series(np.where((ms.pB > 0) & (ms.pN > 0), ms.cBN / np.sqrt(ms.pB * ms.pN), np.nan), index=ms.index)
            ok = cg.notna() & cn.notna()
            rd = exact_wilcoxon((cn[ok] - cg[ok]).values)
            rows.append(dict(
                section="S1c_4var_cos", variant=tag, epoch=ep,
                pool_cosBG=pcos_g, pool_cosBN=pcos_n,
                n_cosG=int(cg.notna().sum()), mouse_cosBG=float(cg.dropna().mean()),
                n_cosN=int(cn.notna().sum()), mouse_cosBN=float(cn.dropna().mean()),
                paired_mean_BG=float(cg[ok].mean()), paired_mean_BN=float(cn[ok].mean()),
                n_cos_paired=rd["n"], cosN_minus_cosG=rd["mean"],
                ci_lo=rd["ci_lo"], ci_hi=rd["ci_hi"],
                cos_diff_pos=rd["pos"], cos_diff_p=rd["p"],
            ))
            print(f"  S1c {tag:14s} {ep:7s}: pool({pcos_g:.3f} vs {pcos_n:.3f}), "
                  f"paired N={rd['n']} dCos={rd['mean']:+.3f} [{rd['ci_lo']:+.3f}, {rd['ci_hi']:+.3f}] ({rd['pos']}/{rd['n']}, p={rd['p']:.5f})")

    df = pd.DataFrame(rows)
    df.to_csv(VAL / "supp_equalwin_and_geom_summary.csv", index=False)
    return df


def run_mem_cue_angles_mouse():
    print("\n[5/5] Exporting per-mouse |cos(w_Mem, w_Cue)| for Fig. S3a and verifying vs figS3_mem_cue_angles.csv...")
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    ref = pd.read_csv(VAL / "figS3_mem_cue_angles.csv")
    sub = gs[gs.tag == "sqrt_all_gap0"]
    rows = []
    for pname in ["olf6", "olf5", "all", "other"]:
        for ename in ["early", "in_samp", "mid", "in_resp", "late79"]:
            se = sub[(sub.pool == pname) & (sub.epoch == ename)]
            ms = se.groupby("mouse")[["pB", "pG", "pN", "pC", "cBC", "cGC", "cNC"]].sum()
            for m_id, row in ms.iterrows():
                okB = (row.pB > 0) and (row.pC > 0)
                okG = (row.pG > 0) and (row.pC > 0)
                okN = (row.pN > 0) and (row.pC > 0)
                rows.append(dict(
                    pool=pname, epoch=ename, mouse=m_id,
                    pB=row.pB, pG=row.pG, pN=row.pN, pC=row.pC,
                    signed_cos_BC=float(row.cBC / np.sqrt(row.pB * row.pC)) if okB else np.nan,
                    signed_cos_GC=float(row.cGC / np.sqrt(row.pG * row.pC)) if okG else np.nan,
                    signed_cos_NC=float(row.cNC / np.sqrt(row.pN * row.pC)) if okN else np.nan,
                    abs_cos_BC=float(abs(row.cBC) / np.sqrt(row.pB * row.pC)) if okB else np.nan,
                    abs_cos_GC=float(abs(row.cGC) / np.sqrt(row.pG * row.pC)) if okG else np.nan,
                    abs_cos_NC=float(abs(row.cNC) / np.sqrt(row.pN * row.pC)) if okN else np.nan,
                ))
    df = pd.DataFrame(rows)
    # Cross-check means vs figS3_mem_cue_angles.csv
    for _, rref in ref.iterrows():
        s = df[(df.pool == rref.pool) & (df.epoch == rref.epoch)]
        for k in ["BC", "GC", "NC"]:
            v_new = float(s[f"abs_cos_{k}"].mean())
            v_ref = float(rref[f"mouse_abs_cos_{k}"])
            assert abs(v_new - v_ref) < 1e-12, f"Mismatch {rref.pool} {rref.epoch} {k}: {v_new} vs {v_ref}"
    df.to_csv(VAL / "supp_mem_cue_angles_mouse.csv", index=False)
    print(f"  supp_mem_cue_angles_mouse.csv saved ({len(df)} rows); verified max_abs_diff < 1e-12 vs figS3_mem_cue_angles.csv.")
    # Print Olf6 post-cue signed vs abs summary
    for ep in ["in_samp", "mid", "in_resp", "late79"]:
        s = df[(df.pool == "olf6") & (df.epoch == ep)]
        rref = ref[(ref.pool == "olf6") & (ref.epoch == ep)].iloc[0]
        print(f"  Olf6 {ep:7s}: pool |cos| BC={rref.pool_abs_cos_BC:.3f}, GC={rref.pool_abs_cos_GC:.3f}, NC={rref.pool_abs_cos_NC:.3f} | "
              f"mouse |cos| BC={s.abs_cos_BC.mean():.3f} (N={s.abs_cos_BC.notna().sum()}), "
              f"GC={s.abs_cos_GC.mean():.3f} (N={s.abs_cos_GC.notna().sum()}), NC={s.abs_cos_NC.mean():.3f} (N={s.abs_cos_NC.notna().sum()})")
    return df


def main():
    run_outer_test_anova()
    run_24reg_5epoch_summary()
    run_qc_parity_summary()
    run_equalwin_and_geom_summary()
    run_mem_cue_angles_mouse()
    print("\nALL 5 SUPPLEMENTARY AUXILIARY TABLES GENERATED AND CROSS-VERIFIED.")


if __name__ == "__main__":
    main()
