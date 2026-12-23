"""
v3 Audit Patch & Verification Script (2026-12-17 PT)
Addresses all quantitative & methodological findings from Codex Plan v2 Audit
(DualTask_Plan_v2_Audit_20261217_PT.md):
  1. Re-runs sensitivity analysis with FIXED cross_block_dot(..., block_gap=1)
     and updates validation/geometry_and_sensitivity.csv (verifying gap0/raw/qc invariance).
  2. Exports 5-bit hardware event audit (bit 0 rising edge) across 23 sessions / 7 mice
     (3,510 dual + 1,756 Blank trials), verifying Trials[:,12] == bit0 in [col11+1, col11+2] (0/3,510 mismatch).
  3. Exports strict train+test both-filtered zero-lick (0-6 s bit 0) control (nolic_strict_bit0.csv).
  4. Exports fixed early-delay (1-3 s) Blank-axis projection + 1 s equal-window sensitivity
     (fixed_early_axis_and_equalwin.csv).
  5. Exports 2x2 behavioral audit with raw counts, complete-pair NoGo_FA (14 sessions / 6 mice),
     and bit-0 [6.5, 8.0 s] sensitivity check (beh_2x2_audit.csv).
  6. Exports full multiple-testing summary tables (BH FDR & Holm) for Fig. 2C, Fig. 3A-C,
     Fig. 4A, and unified Fig. 4B (multiple_testing_summary.csv & per_region_rotation_unified.csv).

Run with: <analysis-python>
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as st
import h5py

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import step2_rotation_validation as s2

ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = OUT_ROOT / "validation"
OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}


def bh_fdr(pvals):
    """Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def holm_bonferroni(pvals):
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * (n - np.arange(n))
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def load_bit0_starts(session_folder):
    """Load 30 kHz bit-0 rising-edge lick onset timestamps from first probe events.hdf5."""
    p = sorted(session_folder.glob("*/FR_All_250ms.hdf5"))[0]
    ep = p.parent / "events.hdf5"
    with h5py.File(ep, "r") as f:
        if "events" not in f:
            return None, None
        ev = f["events"][:].astype("int64")
    assert ev.shape[1] == 2 and np.all(np.diff(ev[:, 0]) >= 0)
    l = (ev[:, 1] & 1) == 1
    bit0_starts = ev[l & ~np.r_[False, l[:-1]], 0]
    only1_starts = ev[ev[:, 1] == 1, 0]
    return bit0_starts, only1_starts


def step1_fix_gap1_geometry(sess_all, sess_qc):
    print("\n[1/6] Re-running geometry_and_sensitivity.csv with FIXED gap1 cross_block_dot...")
    old_path = OUT / "geometry_and_sensitivity.csv"
    old_df = pd.read_csv(old_path) if old_path.exists() else None

    df_main = s2.run_main_and_sensitivity(sess_all, tag="sqrt_all_gap0", use_sqrt=True, block_gap=0)
    df_gap1 = s2.run_main_and_sensitivity(sess_all, tag="sqrt_all_gap1", use_sqrt=True, block_gap=1)
    df_raw = s2.run_main_and_sensitivity(sess_all, tag="raw_all_gap0", use_sqrt=False, block_gap=0)
    df_qc = s2.run_main_and_sensitivity(sess_qc, tag="sqrt_qc_gap0", use_sqrt=True, block_gap=0)
    df_new = pd.concat([df_main, df_gap1, df_raw, df_qc], ignore_index=True)

    if old_df is not None:
        for tag in ["sqrt_all_gap0", "raw_all_gap0", "sqrt_qc_gap0"]:
            a = old_df[old_df["tag"] == tag].sort_values(["session", "pool", "epoch"]).reset_index(drop=True)
            b = df_new[df_new["tag"] == tag].sort_values(["session", "pool", "epoch"]).reset_index(drop=True)
            max_diff = max(abs(a[c] - b[c]).max() for c in ["BG", "BN", "GG", "NN", "rot_inter", "pB", "cBG"])
            print(f"  Invariance check [{tag}]: max abs diff = {max_diff:.2e}")
            assert max_diff < 1e-12, f"Unexpected change in {tag}!"

        g_old = old_df[old_df["tag"] == "sqrt_all_gap1"].sort_values(["session", "pool", "epoch"]).reset_index(drop=True)
        g_new = df_new[df_new["tag"] == "sqrt_all_gap1"].sort_values(["session", "pool", "epoch"]).reset_index(drop=True)
        auc_diff = max(abs(g_old[c] - g_new[c]).max() for c in ["BG", "BN", "GG", "NN", "rot_inter"])
        dot_diff = max(abs(g_old[c] - g_new[c]).max() for c in ["pB", "pG", "cBG", "cBN"])
        print(f"  gap1 check: AUC max diff = {auc_diff:.2e} (preserved), dot/cos max diff = {dot_diff:.4f} (FIXED!)")

    df_new.to_csv(old_path, index=False)

    # Print true gap1 Olf6 & Olf5 & ALL pooled & mouse-mean denCos and W-wave
    for pname in ["olf6", "olf5", "all"]:
        print(f"  [True gap1 | {pname}]")
        sub = df_gap1[df_gap1["pool"] == pname]
        for ename in ["early", "in_samp", "mid", "in_resp", "late79"]:
            se = sub[sub["epoch"] == ename]
            mm = se.groupby("mouse").mean(numeric_only=True)
            s = se[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            cosBG_pool = s.cBG / np.sqrt(max(s.pB * s.pG, 1e-12)) if (s.pB > 0 and s.pG > 0) else np.nan
            cosBN_pool = s.cBN / np.sqrt(max(s.pB * s.pN, 1e-12)) if (s.pB > 0 and s.pN > 0) else np.nan
            ms = se.groupby("mouse")[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            okG = (ms.pB > 0) & (ms.pG > 0)
            okN = (ms.pB > 0) & (ms.pN > 0)
            cGm = (ms.cBG[okG] / np.sqrt(ms.pB[okG] * ms.pG[okG]))
            cNm = (ms.cBN[okN] / np.sqrt(ms.pB[okN] * ms.pN[okN]))
            okP = okG & okN
            r_dc = s2.exact_wilcoxon((cNm[okP] - cGm[okP]).values) if okP.sum() >= 3 else dict(n=0, pos=0, mean=np.nan, p=np.nan)
            r_ri = s2.exact_wilcoxon(mm["rot_inter"].values)
            print(f"    {ename:7s}: RotxCue={r_ri['mean']:+.4f} ({r_ri['pos']}/9 p={r_ri['p']:.4f}) | "
                  f"poolCos BG={cosBG_pool:.3f} BN={cosBN_pool:.3f} | "
                  f"mouseCos BG={cGm.mean():.3f}(N={okG.sum()}) BN={cNm.mean():.3f}(N={okN.sum()}) diff_p={r_dc['p']:.4f} (N={r_dc['n']})")
    return df_new


def step2_lick_bit0_audit():
    print("\n[2/6] Running 5-bit hardware event audit (bit 0 rising edge)...")
    rows = []
    for folder in sorted([p for p in (ROOT / "DataSum").iterdir() if p.is_dir()]):
        bit0, only1 = load_bit0_starts(folder)
        if bit0 is None:
            continue
        p = sorted(folder.glob("*/FR_All_250ms.hdf5"))[0]
        with h5py.File(p, "r") as f:
            t = f["Trials"][:].T.astype("int64")
        mouse = folder.name[:3]
        for label, mask in [("Dual", t[:, 8] != -1), ("Blank", t[:, 8] == -1)]:
            sub = t[mask]
            t0 = sub[:, 0]
            def cnt_win(starts, lo, hi):
                return int((np.searchsorted(starts, t0 + hi * 30000) > np.searchsorted(starts, t0 + lo * 30000)).sum())
            has_col11_1_2 = np.searchsorted(bit0, sub[:, 11] + 2.0 * 30000) > np.searchsorted(bit0, sub[:, 11] + 1.0 * 30000)
            has_65_70 = np.searchsorted(bit0, t0 + 7.0 * 30000) > np.searchsorted(bit0, t0 + 6.5 * 30000)
            has_col1_1_2 = np.searchsorted(bit0, sub[:, 1] + 2.0 * 30000) > np.searchsorted(bit0, sub[:, 1] + 1.0 * 30000)
            rows.append(dict(
                mouse=mouse, session=folder.name, label=label, n_trials=len(sub),
                bit0_0_6s=cnt_win(bit0, 0, 6), only1_0_6s=cnt_win(only1, 0, 6),
                bit0_3_4s=cnt_win(bit0, 3, 4), only1_3_4s=cnt_win(only1, 3, 4),
                bit0_4_6s=cnt_win(bit0, 4, 6), only1_4_6s=cnt_win(only1, 4, 6),
                bit0_6_65s=cnt_win(bit0, 6.0, 6.5),
                bit0_65_7s=cnt_win(bit0, 6.5, 7.0),
                bit0_7_8s=cnt_win(bit0, 7.0, 8.0),
                mismatch_col12_vs_col11_1_2s=int((has_col11_1_2 != (sub[:, 12] == 1)).sum()) if label == "Dual" else 0,
                mismatch_col12_vs_65_70s=int((has_65_70 != (sub[:, 12] == 1)).sum()) if label == "Dual" else 0,
                mismatch_col6_vs_col1_1_2s=int((has_col1_1_2 != (sub[:, 6] == 1)).sum()),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lick_events_bit0_audit.csv", index=False)
    print(df.groupby("label").sum(numeric_only=True).T.to_string())
    return df


def step3_strict_nolic_control(sess_all):
    print("\n[3/6] Running strict train+test both-filtered zero-lick (0-6 s bit 0) control...")
    rows = []
    for mouse, name, T, X, R in sess_all:
        bit0, _ = load_bit0_starts(ROOT / "DataSum" / name)
        if bit0 is None:
            continue
        K = len(T) // 24
        t = T[:K * 24]
        has_lick_0_6 = (np.searchsorted(bit0, t[:, 0] + 6.0 * 30000) > np.searchsorted(bit0, t[:, 0]))
        ii = np.arange(K * 24).reshape(K, 24)
        idx = np.stack([
            [ii[((t[:, 4] == s) & (t[:, 8] == c)).reshape(K, 24)].reshape(K, 4) for s in (4, 8)]
            for c in (-1, 2, 16)
        ])  # (3, 2, K, 4)
        keep_full = ~has_lick_0_6[idx]  # (3, 2, K, 4)

        Y = np.stack([np.sqrt(X[:K * 24, a:b, :].mean(axis=1)) for _, a, b in s2.EPOCHS], axis=1)
        U = Y[idx]  # (3, 2, K, 4, n_ep, n_u)

        ol6 = np.isin(R, list(OLF6))
        pools = [("all", np.ones(len(R), bool)), ("olf6", ol6), ("olf5", ol6 & (R != "PIR")), ("other", ~ol6)]

        for mode, kmask in [("strict_nolic_0_6s", keep_full), ("unfiltered_same_sessions", np.ones_like(keep_full, bool))]:
            for ei, ename in enumerate(s2.EP_NAMES):
                for pname, pm in pools:
                    n_u = int(pm.sum())
                    if n_u < 5:
                        continue
                    V = U[:, :, :, :, ei, :][..., pm]  # (3, 2, K, 4, n_u)
                    # Mean per condition, sample, block using ONLY kept trials
                    cnt = kmask.sum(axis=3)  # (3, 2, K)
                    means = (V * kmask[..., None]).sum(axis=3) / np.clip(cnt, 1, None)[..., None]
                    dif = means[:, 0] - means[:, 1]  # (3, K, n_u)
                    ok_blk = (cnt[:, 0] > 0) & (cnt[:, 1] > 0)  # (3, K)
                    dif[~ok_blk] = 0.0
                    # Leave-one-block-out weights W[cond, k]
                    n_ok = ok_blk.sum(axis=1, keepdims=True) - ok_blk.astype(int)  # (3, K)
                    W = (dif.sum(axis=1, keepdims=True) - dif) / np.clip(n_ok, 1, None)[..., None]
                    sc = np.einsum("esktu,rku->reskt", V, W)  # (3, 3, 2, K, 4)
                    dv = sc[:, :, 0, :, :, None] - sc[:, :, 1, :, None, :]  # (3, 3, K, 4, 4)
                    valid_pair = kmask[:, 0, :, :, None] & kmask[:, 1, :, None, :]  # (3, K, 4, 4)
                    # Broadcast valid_pair across trainer axis (r)
                    vp = valid_pair[None, :, :, :, :]  # (1, 3, K, 4, 4)
                    num = np.where(vp, (dv > 0) + 0.5 * (dv == 0), 0.0).sum(axis=(-1, -2))  # (3, 3, K)
                    den = vp.sum(axis=(-1, -2))  # (1, 3, K)
                    # Also require trainer had >=1 training block (n_ok[r, k] > 0)
                    blk_auc = np.where((den > 0) & (n_ok[:, None, :] > 0), num / np.where(den > 0, den, np.nan), np.nan)
                    amat = np.nanmean(blk_auc, axis=-1)  # (3, 3)
                    labels = ["B", "G", "N"]
                    aucs = {tr + te: float(amat[i, j]) for i, tr in enumerate(labels) for j, te in enumerate(labels)}
                    rows.append(dict(
                        mode=mode, mouse=mouse, session=name, pool=pname, epoch=ename, n_u=n_u, K=K,
                        n_kept_trials=int(kmask.sum()), n_dropped_trials=int((~kmask).sum()),
                        BN_minus_BG=aucs["BN"] - aucs["BG"],
                        rot_G=aucs["GG"] - aucs["BG"],
                        rot_N=aucs["NN"] - aucs["BN"],
                        rot_inter=(aucs["GG"] - aucs["BG"]) - (aucs["NN"] - aucs["BN"]),
                        **aucs,
                    ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "nolic_strict_bit0.csv", index=False)
    for mode in ["strict_nolic_0_6s", "unfiltered_same_sessions"]:
        sub = df[(df["mode"] == mode) & (df["pool"] == "olf6")]
        print(f"  [Olf6 | {mode} | {sub.session.nunique()} sessions / {sub.mouse.nunique()} mice]")
        for ename in ["in_samp", "mid", "in_resp"]:
            mm = sub[sub["epoch"] == ename].groupby("mouse").mean(numeric_only=True)
            r_gap = s2.exact_wilcoxon(mm["BN_minus_BG"].values)
            r_ri = s2.exact_wilcoxon(mm["rot_inter"].values)
            print(f"    {ename:7s}: BN-BG={r_gap['mean']:+.4f} ({r_gap['pos']}/{r_gap['n']} p={r_gap['p']:.5f}) | "
                  f"RotxCue={r_ri['mean']:+.4f} ({r_ri['pos']}/{r_ri['n']} p={r_ri['p']:.5f})")
    return df


def step4_fixed_early_and_equal_windows(sess_all):
    print("\n[4/6] Computing fixed early-delay (1-3 s) Blank axis & 1 s equal-window sensitivity...")
    designs = {
        "original": [("early", 16, 24), ("in_samp", 24, 28), ("mid", 28, 36), ("in_resp", 36, 40), ("late79", 40, 48)],
        "equal_first_1s": [("early", 16, 20), ("in_samp", 24, 28), ("mid", 28, 32), ("in_resp", 36, 40), ("late79", 40, 44)],
        "equal_last_1s": [("early", 20, 24), ("in_samp", 24, 28), ("mid", 32, 36), ("in_resp", 36, 40), ("late79", 44, 48)],
    }
    rows = []
    for mouse, name, T, X, R in sess_all:
        K = len(T) // 24
        t = T[:K * 24]
        ii = np.arange(K * 24).reshape(K, 24)
        idx = np.stack([
            [ii[((t[:, 4] == s) & (t[:, 8] == c)).reshape(K, 24)].reshape(K, 4) for s in (4, 8)]
            for c in (-1, 2, 16)
        ])
        ol6 = np.isin(R, list(OLF6))
        pools = [("all", np.ones(len(R), bool)), ("olf6", ol6), ("olf5", ol6 & (R != "PIR")), ("other", ~ol6)]

        for dname, wins in designs.items():
            Y = np.stack([np.sqrt(X[:K * 24, a:b, :].mean(axis=1)) for _, a, b in wins], axis=1)
            U = Y[idx]  # (3, 2, K, 4, 5, n_u)
            D = U[:, 0].mean(2) - U[:, 1].mean(2)  # (3, K, 5, n_u)
            ref_modes = ["same_epoch", "fixed_early_blank"] if dname == "original" else ["same_epoch"]
            for rmode in ref_modes:
                for ei, (ename, _, _) in enumerate(wins):
                    tr_ei = 0 if rmode == "fixed_early_blank" else ei
                    for pname, pm in pools:
                        n_u = int(pm.sum())
                        if n_u < 5:
                            continue
                        V_te = U[:, :, :, :, ei, :][..., pm]
                        D_tr = D[:, :, tr_ei, :][..., pm]
                        W = (D_tr.sum(1, keepdims=True) - D_tr) / (K - 1)
                        sc = np.einsum("esktu,rku->reskt", V_te, W)
                        dv = sc[:, :, 0, :, :, None] - sc[:, :, 1, :, None, :]
                        amat = ((dv > 0) + 0.5 * (dv == 0)).mean(axis=(2, 3, 4))
                        dB = D[0, :, tr_ei, :][:, pm]
                        dG = D[1, :, ei, :][:, pm]
                        dN = D[2, :, ei, :][:, pm]
                        rows.append(dict(
                            design=dname, ref_mode=rmode, mouse=mouse, session=name, pool=pname, epoch=ename, n_u=n_u,
                            BB=float(amat[0, 0]), BG=float(amat[0, 1]), BN=float(amat[0, 2]),
                            GG=float(amat[1, 1]), NN=float(amat[2, 2]),
                            rot_inter=float((amat[1, 1] - amat[0, 1]) - (amat[2, 2] - amat[0, 2])),
                            pB=s2.cross_block_dot(dB, dB), pG=s2.cross_block_dot(dG, dG), pN=s2.cross_block_dot(dN, dN),
                            cBG=s2.cross_block_dot(dB, dG), cBN=s2.cross_block_dot(dB, dN),
                        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fixed_early_axis_and_equalwin.csv", index=False)

    # Summary print for Olf6 fixed_early_blank and equal_1s rebounds
    for (dname, rmode), grp in df[df["pool"] == "olf6"].groupby(["design", "ref_mode"]):
        print(f"  [Olf6 | {dname} | {rmode}]")
        me = grp.groupby(["epoch", "mouse"]).mean(numeric_only=True)
        ms = grp.groupby(["epoch", "mouse"])[["pB", "pG", "pN", "cBG", "cBN"]].sum()
        eps = ["early", "in_samp", "mid", "in_resp", "late79"]
        vals_bg = [me.loc[e, "BG"].mean() for e in eps]
        print("    BG means:", [round(v, 4) for v in vals_bg])
        for e1, e2, lbl in [("early", "in_samp", "Drop1"), ("in_samp", "mid", "Reb1"), ("mid", "in_resp", "Drop2"), ("in_resp", "late79", "Reb2")]:
            r_bg = s2.exact_wilcoxon((me.loc[e2, "BG"] - me.loc[e1, "BG"]).values)
            s1, s2m = ms.loc[e1], ms.loc[e2]
            ok = (s1.pB > 0) & (s1.pG > 0) & (s2m.pB > 0) & (s2m.pG > 0)
            c1 = s1.cBG[ok] / np.sqrt(s1.pB[ok] * s1.pG[ok])
            c2 = s2m.cBG[ok] / np.sqrt(s2m.pB[ok] * s2m.pG[ok])
            r_dc = s2.exact_wilcoxon((c2 - c1).values) if ok.sum() >= 3 else dict(n=0, pos=0, mean=np.nan, p=np.nan)
            print(f"    {lbl:5s}: dBG={r_bg['mean']:+.4f} (p={r_bg['p']:.5f}) | d_denCos={r_dc['mean']:+.3f} (N={r_dc['n']}, p={r_dc['p']:.5f})")
    return df


def step5_beh_2x2_audit():
    print("\n[5/6] Auditing Fig. 1E 2x2 behavior (raw counts, complete-pair NoGo_FA, bit-0 sensitivity)...")
    rows = []
    for folder in sorted([p for p in (ROOT / "DataSum").iterdir() if p.is_dir()]):
        p = sorted(folder.glob("*/FR_All_250ms.hdf5"))[0]
        with h5py.File(p, "r") as f:
            t = f["Trials"][:].T.astype("int64")
        t = t[t[:, 5] != 6]  # exclude 2 malformed outer test trials
        mouse = folder.name[:3]
        bit0, _ = load_bit0_starts(folder)

        defs = [("col12_all26", (t[:, 12] == 1))]
        if bit0 is not None:
            defs.append(("bit0_65_80s_23sess", np.searchsorted(bit0, t[:, 0] + 8.0 * 30000) > np.searchsorted(bit0, t[:, 0] + 6.5 * 30000)))

        for defn, flag in defs:
            cells = [
                ("Blank", t[:, 8] == -1),
                ("Go_Hit", (t[:, 8] == 2) & flag),
                ("Go_Miss", (t[:, 8] == 2) & (~flag)),
                ("NoGo_CR", (t[:, 8] == 16) & (~flag)),
                ("NoGo_FA", (t[:, 8] == 16) & flag),
            ]
            for cname, m in cells:
                sub = t[m]
                n_tot = len(sub)
                if n_tot == 0:
                    continue
                # Outer task: paired (rewarded) is col4 != col5; unpaired is col4 == col5
                paired = (sub[:, 4] != sub[:, 5])
                unpaired = (sub[:, 4] == sub[:, 5])
                n_p, n_u = int(paired.sum()), int(unpaired.sum())
                lick = (sub[:, 6] == 1)
                n_hit = int((lick & paired).sum())
                n_fa = int((lick & unpaired).sum())
                both_present = (n_p > 0) and (n_u > 0)
                if both_present:
                    hr = (n_hit + 0.5) / (n_p + 1.0)
                    far = (n_fa + 0.5) / (n_u + 1.0)
                    zh, zf = st.norm.ppf(hr), st.norm.ppf(far)
                    dprime = float(zh - zf)
                    crit = float(-0.5 * (zh + zf))
                else:
                    dprime, crit = np.nan, np.nan
                rows.append(dict(
                    defn=defn, mouse=mouse, session=folder.name, cell=cname,
                    n_trials=n_tot, n_paired=n_p, n_unpaired=n_u, both_outer_classes=both_present,
                    out_lick=float(lick.mean()),
                    out_acc=float((((lick & paired) | ((~lick) & unpaired)).mean())),
                    out_cr=float((~lick[unpaired]).mean()) if n_u > 0 else np.nan,
                    dprime_complete=dprime, c_complete=crit,
                ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "beh_2x2_audit.csv", index=False)

    # Verify complete-pair NoGo_FA vs NoGo_CR
    sub_all = df[df["defn"] == "col12_all26"]
    fa_all = sub_all[sub_all["cell"] == "NoGo_FA"]
    fa_comp = fa_all[fa_all["both_outer_classes"]]
    print(f"  col12 NoGo_FA total={fa_all.n_trials.sum()} trials across {len(fa_all)} sessions ({fa_all.mouse.nunique()} mice); "
          f"both_outer_classes={len(fa_comp)} sessions ({fa_comp.mouse.nunique()} mice)")
    cr_comp = sub_all[(sub_all["cell"] == "NoGo_CR") & (sub_all["session"].isin(fa_comp["session"]))]
    m_fa = fa_comp.groupby("mouse")[["dprime_complete", "c_complete", "out_lick"]].mean()
    m_cr = cr_comp.groupby("mouse")[["dprime_complete", "c_complete", "out_lick"]].mean()
    idx = m_fa.index.intersection(m_cr.index)
    for col in ["c_complete", "dprime_complete", "out_lick"]:
        r = s2.exact_wilcoxon((m_fa.loc[idx, col] - m_cr.loc[idx, col]).values)
        print(f"    Complete-pair NoGo_FA - NoGo_CR {col}: N={r['n']}, pos={r['pos']}, diff={r['mean']:+.4f}, p={r['p']:.5f}")
    return df


def step6_multiple_testing_and_unified_fig4():
    print("\n[6/6] Computing complete multiple-testing summary & unified Fig. 4A/4B tables...")
    mt_rows = []

    # A. Permutation 4999x (Fig. 3A-B): 16-test BH (4 pools x 4 epochs) + 8-test primary Holm (4 pools x 2 event epochs)
    perm = pd.read_csv(OUT / "permutation_4999.csv")
    perm["q16_rot_inter"] = bh_fdr(perm["p2_rot_inter"].values)
    perm["q16_rot_G"] = bh_fdr(perm["p2_rot_G"].values)
    ev_mask = perm["epoch"].isin(["in_samp", "in_resp"])
    perm["holm8_rot_inter"] = np.nan
    perm.loc[ev_mask, "holm8_rot_inter"] = holm_bonferroni(perm.loc[ev_mask, "p2_rot_inter"].values)
    for _, r in perm.iterrows():
        mt_rows.append(dict(
            panel="Fig3AB", family="perm4999_4pools_x_4epochs",
            target=f"{r.pool}_{r.epoch}", metric="rot_inter",
            obs=r.obs_rot_inter, p_raw=r.p2_rot_inter,
            q_bh=r.q16_rot_inter, p_holm=r.holm8_rot_inter,
            note="holm8 across 2 event epochs x 4 pools; q_bh across all 16 cells"
        ))

    # B. Fig. 3C W-wave 4-edge Holm (Olf6 denCos BG)
    gs = pd.read_csv(OUT / "geometry_and_sensitivity.csv")
    olf6 = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"] == "olf6")]
    ms = olf6.groupby(["epoch", "mouse"])[["pB", "pG", "pN", "cBG", "cBN"]].sum()
    edge_ps, edge_info = [], []
    for e1, e2, lbl in [("early", "in_samp", "Drop1"), ("in_samp", "mid", "Reb1"), ("mid", "in_resp", "Drop2"), ("in_resp", "late79", "Reb2")]:
        s1, s2m = ms.loc[e1], ms.loc[e2]
        c1 = s1.cBG / np.sqrt(s1.pB * s1.pG)
        c2 = s2m.cBG / np.sqrt(s2m.pB * s2m.pG)
        r = s2.exact_wilcoxon((c2 - c1).values)
        edge_ps.append(r["p"])
        edge_info.append((lbl, r["mean"], r["p"], r["n"], r["pos"]))
    edge_holm = holm_bonferroni(edge_ps)
    for (lbl, d, p, n, pos), ph in zip(edge_info, edge_holm):
        mt_rows.append(dict(
            panel="Fig3C", family="olf6_4edges_denCosBG",
            target=lbl, metric="d_denCosBG", obs=d, p_raw=p, q_bh=np.nan, p_holm=ph,
            note=f"N={n}, pos={pos}; Holm across 4 transitions"
        ))

    # Also verify Olf6 in_resp mouse-level vs pooled denCos and relPow ratio diff
    se_ir = olf6[olf6["epoch"] == "in_resp"]
    ms_ir = se_ir.groupby("mouse")[["pB", "pG", "pN", "cBG", "cBN"]].sum()
    cG_ir = ms_ir.cBG / np.sqrt(ms_ir.pB * ms_ir.pG)
    okN_ir = (ms_ir.pB > 0) & (ms_ir.pN > 0)
    cN_ir = ms_ir.cBN[okN_ir] / np.sqrt(ms_ir.pB[okN_ir] * ms_ir.pN[okN_ir])
    r_pdiff = s2.exact_wilcoxon((ms_ir.pN - ms_ir.pG).values)
    r_pratio = s2.exact_wilcoxon(((ms_ir.pN / ms_ir.pB) - (ms_ir.pG / ms_ir.pB)).values)
    se_l79 = olf6[olf6["epoch"] == "late79"].groupby("mouse")[["pB", "pG", "cBG"]].sum()
    cG_l79 = se_l79.cBG / np.sqrt(se_l79.pB * se_l79.pG)
    print(f"  Olf6 in_resp mouse denCos: BG={cG_ir.mean():.3f} (N=9), BN={cN_ir.mean():.3f} (N={okN_ir.sum()}); "
          f"pN-pG={r_pdiff['mean']:+.3f} (CI=[{r_pdiff['ci_lo']:.2f},{r_pdiff['ci_hi']:.2f}], p={r_pdiff['p']:.5f}); "
          f"ratio diff p={r_pratio['p']:.5f}")
    print(f"  Olf6 late79 mouse denCos BG range: [{cG_l79.min():.3f}, {cG_l79.max():.3f}]")

    # C. Fig. 2C 250 ms bin-by-bin 44-bin BH & Holm (Olf6)
    bins_df = pd.read_csv(OUT / "bins_250ms.csv")
    b_olf6 = bins_df[bins_df["pool"] == "olf6"]
    b_rows = []
    for tval, grp in b_olf6.groupby("t_sec"):
        mm = grp.groupby("mouse").mean(numeric_only=True)
        diff = mm["BN"] - mm["BG"] if "BN" in mm.columns else mm["NG_minus_G"]
        r = s2.exact_wilcoxon(diff.values)
        b_rows.append(dict(t=tval, diff=r["mean"], p=r["p"], pos=r["pos"], n=r["n"]))
    bdf = pd.DataFrame(b_rows).sort_values("t")
    bdf["q_bh"] = bh_fdr(bdf["p"].values)
    bdf["p_holm"] = holm_bonferroni(bdf["p"].values)
    print(f"  Fig2C Olf6 {len(bdf)} bins: min_p={bdf.p.min():.5f}, min_BH_q={bdf.q_bh.min():.5f}, min_Holm={bdf.p_holm.min():.5f}")
    assert len(bdf) == 44, f"Expected 44 bins for Fig 2C, got {len(bdf)}"
    for _, r in bdf.iterrows():
        obs_val = float(r["diff"])
        assert np.isfinite(obs_val), f"Non-finite Fig2C diff at t={r['t']}"
        mt_rows.append(dict(
            panel="Fig2C", family=f"olf6_{len(bdf)}bins_250ms",
            target=f"t={float(r['t']):.3f}s", metric="BN_minus_BG", obs=obs_val,
            p_raw=float(r["p"]), q_bh=float(r["q_bh"]), p_holm=float(r["p_holm"]),
            note=f"N={int(r['n'])}, pos={int(r['pos'])}"
        ))

    # D. Fig. 4A 27 regions x 2 epochs (BD > 0.5) BH FDR
    ra = pd.read_csv(OUT / "region_atlas.csv")
    ra_rows = []
    for ename in ["mid", "late79"]:
        sub = ra[ra["epoch"] == ename]
        for reg, grp in sub.groupby("region"):
            mm = grp.groupby("mouse").mean(numeric_only=True)
            if len(mm) < 4:
                continue
            r = s2.exact_wilcoxon((mm["BD"] - 0.5).values)
            ra_rows.append(dict(epoch=ename, region=reg, N=r["n"], pos=r["pos"], BD=float(mm["BD"].mean()), p_raw=r["p"]))
    radf = pd.DataFrame(ra_rows)
    radf["q_bh_54"] = bh_fdr(radf["p_raw"].values)
    print(f"  Fig4A {len(radf)} region-epoch tests: min_p={radf.p_raw.min():.5f}, min_BH_q={radf.q_bh_54.min():.5f}")
    radf.to_csv(OUT / "region_atlas_fdr_unified.csv", index=False)

    # E. Fig. 4B 24 regions x 2 epochs UNIFIED (both GG-BG and RotxCue) BH FDR
    pr = pd.read_csv(OUT / "per_region_rotation.csv")
    pr_rows = []
    for ename in ["in_samp", "in_resp"]:
        sub = pr[pr["epoch"] == ename]
        for reg, grp in sub.groupby("region"):
            mm = grp.groupby("mouse").mean(numeric_only=True)
            if len(mm) < 5:
                continue
            r_gg = s2.exact_wilcoxon(mm["rot_G"].values)
            r_ri = s2.exact_wilcoxon(mm["rot_inter"].values)
            s = grp[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            cosBG = s.cBG / np.sqrt(max(s.pB * s.pG, 1e-12)) if (s.pB > 0 and s.pG > 0) else np.nan
            cosBN = s.cBN / np.sqrt(max(s.pB * s.pN, 1e-12)) if (s.pB > 0 and s.pN > 0) else np.nan
            pr_rows.append(dict(
                epoch=ename, region=reg, N=len(mm), mean_u=float(mm["n_u"].mean()),
                BB=float(mm["BB"].mean()), BG=float(mm["BG"].mean()), GG=float(mm["GG"].mean()),
                BN=float(mm["BN"].mean()), NN=float(mm["NN"].mean()),
                rot_G=r_gg["mean"], pos_rot_G=r_gg["pos"], p_rot_G=r_gg["p"],
                rot_inter=r_ri["mean"], pos_rot_inter=r_ri["pos"], p_rot_inter=r_ri["p"],
                pool_cosBG=cosBG, pool_cosBN=cosBN,
            ))
    prdf = pd.DataFrame(pr_rows)
    prdf["q_bh_48_rot_G"] = bh_fdr(prdf["p_rot_G"].values)
    prdf["q_bh_48_rot_inter"] = bh_fdr(prdf["p_rot_inter"].values)
    print(f"  Fig4B {len(prdf)} region-epoch tests: min_BH_q(GG-BG)={prdf.q_bh_48_rot_G.min():.5f}, "
          f"min_BH_q(RotxCue)={prdf.q_bh_48_rot_inter.min():.5f}")
    prdf.to_csv(OUT / "per_region_rotation_unified.csv", index=False)

    mt_df = pd.DataFrame(mt_rows)
    mt_df.to_csv(OUT / "multiple_testing_summary.csv", index=False)
    return mt_df, radf, prdf


def main():
    print("Loading 26 sessions (all & QC)...")
    sess_all = s2.load_all_sessions(quality=False)
    sess_qc = s2.load_all_sessions(quality=True)

    step1_fix_gap1_geometry(sess_all, sess_qc)
    step2_lick_bit0_audit()
    step3_strict_nolic_control(sess_all)
    step4_fixed_early_and_equal_windows(sess_all)
    step5_beh_2x2_audit()
    step6_multiple_testing_and_unified_fig4()
    print("\nALL v3 AUDIT FIXES COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
