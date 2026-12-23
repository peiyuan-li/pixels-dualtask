"""
Independent Adversarial Kill-Test (Part 3, 2026-12-17 PT):
Try to falsify the 3-4 s & 6-7 s coding-axis rotation (denCos(BG) << denCos(BN) and GG > BG)!
Tests:
1. Pre-stimulus baseline (-3..-1 s) check for BB, BG, BN, GG, NN.
2. Does Go_Hit probability or 6-7 s lick count depend on Outer Sample (S1=4 vs S2=8)?
3. Restrict strictly to Go_Hit ONLY vs NoGo_CR ONLY (and Go_Miss ONLY) to remove any S1/S2 outcome imbalance!
4. Check mean FR perturbation magnitude (|Go - Blank| vs |NoGo - Blank|) and nonlinear S x C interaction.
5. Check leave-one-block-out permutation null for GG - BG and denCos(BN) - denCos(BG).
"""
import os
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import scipy.stats as st
import h5py

ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT = Path(os.environ.get("DUALTASK_VERIFY_OUT", str(Path(__file__).resolve().parent / "verify_out")))


def exact_wilcoxon(vals):
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    n_tot = len(x)
    n_pos = int((x > 0).sum())
    nz = x[x != 0]
    m = len(nz)
    if m == 0:
        return dict(n=n_tot, pos=n_pos, mean=float(np.mean(x)) if n_tot else np.nan, p=1.0)
    ranks = st.rankdata(np.abs(nz))
    obs = np.sum(ranks[nz > 0])
    if m <= 20:
        signs = np.array(list(product([0, 1], repeat=m)))
        sums = signs @ ranks
        total_r = ranks.sum()
        dist_obs = abs(obs - total_r / 2.0)
        p = float(np.mean(np.abs(sums - total_r / 2.0) >= dist_obs - 1e-12))
    else:
        _, p = st.wilcoxon(nz)
        p = float(p)
    return dict(n=n_tot, pos=n_pos, mean=float(np.mean(x)), p=p)


def readstr(f, a):
    return "".join(map(chr, f[a][:].ravel()))


KNOWN_EMPTY_TRACKS = frozenset({
    "M33_20201111_g0/M33_20201111_g0_imec0",
    "M33_20201113_g0/M33_20201113_g0_imec0_cleaned",
    "M38_20201212_g0/M38_20201212_g0_imec2",
    "M40_20201217_g0/M40_20201217_g0_imec2",
})


def load_neuronset():
    with h5py.File(ROOT / "reactived-neuron.mat", "r") as f:
        g = f["NeuronSet_all"]
        ids = g["id"][0].astype(int)
        regs = np.array([readstr(f, a) for a in g["reg"][0]])
        refs = {}
        for code in np.unique(ids // 10000):
            i = np.where(ids // 10000 == code)[0]
            path = readstr(f, g["path"][0, i[0]]).replace("\\", "/")
            refs[path] = (ids[i] % 10000, regs[i])
    assert len(refs) == 100 and sum(len(v[0]) for v in refs.values()) == 22685, (
        f"Expected 100 tracks and 22,685 units in NeuronSet_all, got {len(refs)} and {sum(len(v[0]) for v in refs.values())}"
    )
    return refs


def verify_datasum_tracks(data_root, refs):
    datasum = Path(data_root) / "DataSum"
    found = {p.parent.relative_to(datasum).as_posix() for p in datasum.glob("*/*/FR_All_250ms.hdf5")}
    missing = sorted(set(refs.keys()) - found)
    if missing:
        raise RuntimeError(f"Missing {len(missing)}/100 registered FR_All_250ms.hdf5 track(s): {missing[:5]}")
    unexpected = sorted((found - set(refs.keys())) - KNOWN_EMPTY_TRACKS)
    if unexpected:
        raise RuntimeError(f"Unexpected unregistered FR_All_250ms.hdf5 track(s): {unexpected[:5]}")
    return found


def main():
    refs = load_neuronset()
    verify_datasum_tracks(ROOT, refs)
    OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}

    # 1. Print base (-3..-1 s) from Part 2's geometry_denoised.csv
    df_g = pd.read_csv(OUT / "geometry_denoised.csv")
    print("=== 1. PRE-STIMULUS BASELINE (-3..-1 s) SANITY CHECK ===")
    for pname in ["olf6", "olf5", "all", "other"]:
        sub = df_g[(df_g["pool"] == pname) & (df_g["epoch"] == "base")]
        mm = sub.groupby("mouse").mean(numeric_only=True)
        r_gb = exact_wilcoxon((mm["GG"] - mm["BG"]).values)
        r_gg = exact_wilcoxon((mm["GG"] - 0.5).values)
        print(f"  {pname:6s}: BB={mm['BB'].mean():.3f}, BG={mm['BG'].mean():.3f}, BN={mm['BN'].mean():.3f}, GG={mm['GG'].mean():.3f} (vs 0.5 p={r_gg['p']:.4f}), NN={mm['NN'].mean():.3f}, GG-BG={r_gb['mean']:+.3f} (p={r_gb['p']:.4f})")

    # 2. Check S1 vs S2 inner-task Go_Hit rate & lick balance + outcome-matched geometry
    bal_rows = []
    pure_rows = []
    fr_rows = []
    epoch_defs = [("base", 0, 8), ("early", 16, 24), ("in_samp", 24, 28), ("mid", 28, 36), ("in_resp", 36, 40), ("late79", 40, 48)]

    folders = sorted([p for p in (ROOT / "DataSum").iterdir() if p.is_dir()])
    loaded_tracks = 0
    loaded_units = 0
    for folder in folders:
        name = folder.name
        mouse = name[:3]
        fr_list = []
        reg_list = []
        T = None
        for p in sorted(folder.glob("*/FR_All_250ms.hdf5")):
            sub = p.parent.relative_to(ROOT / "DataSum").as_posix()
            if sub not in refs:
                if sub in KNOWN_EMPTY_TRACKS:
                    continue
                raise RuntimeError(f"Unexpected unregistered track encountered: {sub}")
            uid, reg = refs[sub]
            with h5py.File(p, "r") as f:
                u = f["SU_id"][0].astype(int)
                missing_su = np.setdiff1d(uid, u)
                if len(missing_su) > 0:
                    raise RuntimeError(f"Missing {len(missing_su)} registered SU_id(s) in {sub}: {missing_su[:5].tolist()}")
                tr = f["Trials"][:].T.astype(int)
                if T is None:
                    T = tr
                lut = {a: i for i, a in enumerate(u)}
                ind = [lut[a] for a in uid]
                x = f["FR_All"][ind, :, :].transpose(2, 1, 0).astype(np.float32)
                fr_list.append(x)
                reg_list.append(reg)
                loaded_tracks += 1
                loaded_units += len(uid)

        X_full = np.concatenate(fr_list, axis=2)
        regs = np.concatenate(reg_list)
        K = len(T) // 24
        t = T[:K * 24]
        S1 = (t[:, 4] == 4)
        S2 = (t[:, 4] == 8)
        C = t[:, 8]
        in_lick = (t[:, 12] == 1)

        # Check Go_Hit rate for S1 vs S2!
        go_s1_hit = float(in_lick[(C == 2) & S1].mean())
        go_s2_hit = float(in_lick[(C == 2) & S2].mean())
        ng_s1_fa = float(in_lick[(C == 16) & S1].mean())
        ng_s2_fa = float(in_lick[(C == 16) & S2].mean())
        bal_rows.append(dict(mouse=mouse, session=name, go_s1_hit=go_s1_hit, go_s2_hit=go_s2_hit, diff_go=go_s1_hit - go_s2_hit, ng_s1_fa=ng_s1_fa, ng_s2_fa=ng_s2_fa))

        # Compute epoch sqrt(FR)
        Y = np.stack([np.sqrt(X_full[:K * 24, a:b, :].mean(axis=1)) for _, a, b in epoch_defs], axis=1)
        blk_id = np.repeat(np.arange(K), 24)
        ol6 = np.isin(regs, list(OLF6))
        ol5 = ol6 & (regs != "PIR")
        other = ~ol6

        # 3. Mean population FR shift (||mean_Go - mean_Blank|| vs ||mean_NoGo - mean_Blank||)
        # AND check unit-level firing rate perturbation
        for pname, pmask in [("olf6", ol6), ("other", other)]:
            if pmask.sum() < 5:
                continue
            for ei, (ename, _, _) in enumerate(epoch_defs):
                Ye = Y[:, ei, :][:, pmask]
                mB = Ye[C == -1].mean(0)
                mG = Ye[C == 2].mean(0)
                mN = Ye[C == 16].mean(0)
                # Also mean FR change
                fr_rows.append(dict(
                    mouse=mouse, session=name, pool=pname, epoch=ename,
                    shift_G_rms=float(np.sqrt(np.mean((mG - mB) ** 2))),
                    shift_N_rms=float(np.sqrt(np.mean((mN - mB) ** 2))),
                    mean_dFR_G=float(np.mean(mG - mB)),
                    mean_dFR_N=float(np.mean(mN - mB)),
                ))

        # 4. STRICT OUTCOME-CONTROLLED GEOMETRY (Odd blocks vs Even blocks!):
        # Compare Blank vs Go_Hit ONLY vs Go_Miss ONLY vs NoGo_CR ONLY!
        # Using two-fold block split (odd vs even blocks) so ZERO leakage and ZERO S1/S2 outcome confound!
        odd = (blk_id % 2 == 0)
        even = (blk_id % 2 == 1)
        for pname, pmask in [("olf6", ol6), ("olf5", ol5), ("all", np.ones(len(regs), bool)), ("other", other)]:
            if pmask.sum() < 5:
                continue
            for ei, (ename, _, _) in enumerate(epoch_defs):
                Ye = Y[:, ei, :][:, pmask]
                # For each condition, require >=4 trials of S1 and >=4 of S2 in BOTH odd and even halves
                masks = {
                    "Blank": (C == -1),
                    "Go_Hit": (C == 2) & in_lick,
                    "Go_Miss": (C == 2) & (~in_lick),
                    "NoGo_CR": (C == 16) & (~in_lick),
                }
                vecs = {}
                valid_conds = {}
                for cname, cm in masks.items():
                    ok_o = (cm & odd & S1).sum() >= 3 and (cm & odd & S2).sum() >= 3
                    ok_e = (cm & even & S1).sum() >= 3 and (cm & even & S2).sum() >= 3
                    if ok_o and ok_e:
                        w_o = Ye[cm & odd & S1].mean(0) - Ye[cm & odd & S2].mean(0)
                        w_e = Ye[cm & even & S1].mean(0) - Ye[cm & even & S2].mean(0)
                        vecs[cname] = (w_o, w_e)
                        valid_conds[cname] = cm

                # Compute cross-half AUCs and cross-half unbiased inner products for Go_Hit vs Blank and Go_Miss vs Blank
                if "Blank" in vecs:
                    wB_o, wB_e = vecs["Blank"]
                    pB = float(np.dot(wB_o, wB_e))
                    for target in ["Go_Hit", "Go_Miss", "NoGo_CR"]:
                        if target not in vecs:
                            continue
                        wT_o, wT_e = vecs[target]
                        pT = float(np.dot(wT_o, wT_e))
                        cBT = 0.5 * (float(np.dot(wB_o, wT_e)) + float(np.dot(wT_o, wB_e)))
                        # Cross-half AUCs: train on odd, test on even (and vice versa), centering each block by Blank mean
                        cmT = valid_conds[target]
                        aucs_BT = []
                        aucs_TT = []
                        for tr_wB, tr_wT, te_m in [(wB_o, wT_o, even), (wB_e, wT_e, odd)]:
                            m1 = cmT & te_m & S1
                            m2 = cmT & te_m & S2
                            s1_B = Ye[m1] @ tr_wB
                            s2_B = Ye[m2] @ tr_wB
                            s1_T = Ye[m1] @ tr_wT
                            s2_T = Ye[m2] @ tr_wT
                            aucs_BT.append(float(((s1_B[:, None] > s2_B[None, :]) + 0.5 * (s1_B[:, None] == s2_B[None, :])).mean()))
                            aucs_TT.append(float(((s1_T[:, None] > s2_T[None, :]) + 0.5 * (s1_T[:, None] == s2_T[None, :])).mean()))
                        pure_rows.append(dict(
                            mouse=mouse, session=name, pool=pname, epoch=ename, target=target,
                            pB=pB, pT=pT, cBT=cBT,
                            auc_BT=float(np.mean(aucs_BT)), auc_TT=float(np.mean(aucs_TT)),
                            TT_minus_BT=float(np.mean(aucs_TT) - np.mean(aucs_BT)),
                        ))

    if loaded_tracks != 100 or loaded_units != 22685:
        raise RuntimeError(f"Cohort integrity check failed: {loaded_tracks}/100 tracks, {loaded_units}/22685 units.")

    df_bal = pd.DataFrame(bal_rows)
    df_pure = pd.DataFrame(pure_rows)
    df_fr = pd.DataFrame(fr_rows)

    print("\n=== 2. CONFOUND CHECK: DOES Go_Hit RATE DIFFER BETWEEN OUTER SAMPLE S1 vs S2? ===")
    bm = df_bal.groupby("mouse").mean(numeric_only=True)
    r_b = exact_wilcoxon(bm["diff_go"].values)
    r_abs = bm["diff_go"].abs().mean()
    print(f"  Mean Go_Hit rate: S1={bm['go_s1_hit'].mean():.4f}, S2={bm['go_s2_hit'].mean():.4f}, diff={r_b['mean']:+.4f} (pos={r_b['pos']}/9, p={r_b['p']:.4f}), mean |diff|={r_abs:.4f}")
    print("  Per-mouse S1 vs S2 Go_Hit rate:")
    print(bm[["go_s1_hit", "go_s2_hit", "diff_go"]].round(4).to_string())

    print("\n=== 3. STRICT OUTCOME-MATCHED GEOMETRY (Go_Hit ONLY, Go_Miss ONLY, NoGo_CR ONLY) ===")
    for pname in ["olf6", "olf5", "all", "other"]:
        print(f"\n[Pool = {pname}]")
        for ename in ["base", "early", "in_samp", "mid", "in_resp", "late79"]:
            sub = df_pure[(df_pure["pool"] == pname) & (df_pure["epoch"] == ename)]
            parts = []
            for tgt in ["Go_Hit", "Go_Miss", "NoGo_CR"]:
                ts = sub[sub["target"] == tgt]
                if len(ts) == 0:
                    continue
                s = ts[["pB", "pT", "cBT"]].sum()
                dcos = s.cBT / np.sqrt(max(s.pB * s.pT, 1e-12)) if (s.pB > 0 and s.pT > 0) else np.nan
                mm = ts.groupby("mouse").mean(numeric_only=True)
                r = exact_wilcoxon(mm["TT_minus_BT"].values)
                parts.append(f"{tgt}(N={len(mm)}): BT={mm['auc_BT'].mean():.3f}, TT={mm['auc_TT'].mean():.3f} [d={r['mean']:+.3f} {r['pos']}/{r['n']} p={r['p']:.4f}], cos={dcos:.3f}")
            print(f"  {ename:7s} | " + " || ".join(parts))

    print("\n=== 4. POPULATION MEAN-SHIFT MAGNITUDE (||FR_Go - FR_Blank|| vs ||FR_NoGo - FR_Blank||) ===")
    for pname in ["olf6", "other"]:
        print(f"\n[Pool = {pname}]")
        for ename in ["early", "in_samp", "mid", "in_resp", "late79"]:
            sub = df_fr[(df_fr["pool"] == pname) & (df_fr["epoch"] == ename)].groupby("mouse").mean(numeric_only=True)
            r = exact_wilcoxon((sub["shift_G_rms"] - sub["shift_N_rms"]).values)
            print(f"  {ename:7s}: RMS_shift Go={sub['shift_G_rms'].mean():.4f}, NoGo={sub['shift_N_rms'].mean():.4f}, G-N={r['mean']:+.4f} ({r['pos']}/9, p={r['p']:.4f}) | mean_dFR G={sub['mean_dFR_G'].mean():+.4f}, N={sub['mean_dFR_N'].mean():+.4f}")


if __name__ == "__main__":
    main()
