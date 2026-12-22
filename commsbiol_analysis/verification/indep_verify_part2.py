"""
Independent Verification Part 2 (2026-12-17 PT):
1. Noise-normalized cross-block cosine similarity vs relative signal power (Rotation vs SNR attenuation).
2. Individual brain region brain-wide atlas (every region with >=4 mice across early, mid, in_resp, late79).
3. Strict independent-block baseline-AUC-matched test of Olf6 vs Other (testing Codex's baseline caveat).
4. Within-condition (GG, NN) vs Cross-condition (BG, BN) geometry check across all pools & epochs.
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
OUT.mkdir(parents=True, exist_ok=True)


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
    return dict(n=n_tot, pos=n_pos, mean=float(np.mean(x)), median=float(np.median(x)), p=p)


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


def cross_block_dot(A, B):
    """Unbiased cross-block inner product sum_u mean_{k != j} A[k,u]*B[j,u].
    A, B shape: (K, n_u). Returns scalar sum across units (or mean per unit if divided by n_u)."""
    K = A.shape[0]
    # sum_{k != j} A[k]*B[j] = (sum A)*(sum B) - sum(A*B)
    tot = np.dot(A.sum(0), B.sum(0)) - np.sum(A * B)
    return float(tot / (K * (K - 1)))


def loo_auc(U_ep_sub, d_train):
    """U_ep_sub: (3, 2, K, 4, n_u), d_train: (K, n_u). Returns AUC array (3,) for B, G, N."""
    K = d_train.shape[0]
    w = (d_train.sum(0, keepdims=True) - d_train) / (K - 1)  # (K, n_u)
    sc = np.einsum("csktu,ku->cskt", U_ep_sub, w)
    diff = sc[:, 0, :, :, None] - sc[:, 1, :, None, :]
    return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(1, 2, 3))


def main():
    refs = load_neuronset()
    verify_datasum_tracks(ROOT, refs)
    OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}
    epoch_defs = [
        ("base", 0, 8),
        ("early", 16, 24),
        ("in_samp", 24, 28),
        ("mid", 28, 36),
        ("in_resp", 36, 40),
        ("late79", 40, 48),
        ("late89", 44, 48),
    ]

    geom_rows = []
    reg_rows = []
    base_match_rows = []
    rng = np.random.default_rng(2026)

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
        ii = np.arange(K * 24).reshape(K, 24)
        def get_cell(s_val, c_val):
            m = ((t[:, 4] == s_val) & (t[:, 8] == c_val)).reshape(K, 24)
            return ii[m].reshape(K, 4)
        idx = np.stack([[get_cell(s_val, c_val) for s_val in (4, 8)] for c_val in (-1, 2, 16)])

        Y_ep = np.stack([np.sqrt(X_full[:K * 24, a:b, :].mean(axis=1)) for _, a, b in epoch_defs], axis=1)
        U = Y_ep[idx]  # (3, 2, K, 4, n_ep, n_u)
        D = U[:, 0].mean(2) - U[:, 1].mean(2)  # (3, K, n_ep, n_u): 0=B, 1=G, 2=N
        D_dual = 0.5 * (D[1] + D[2])

        ol6 = np.isin(regs, list(OLF6))
        ol5 = ol6 & (regs != "PIR")
        other = ~ol6
        pools = [("all", np.ones(len(regs), bool)), ("olf6", ol6), ("olf5", ol5), ("other", other)]

        # 1. Cross-block unbiased signal power & noise-normalized cosine similarity
        for ei, (ename, _, _) in enumerate(epoch_defs):
            for pname, pmask in pools:
                n_u = int(pmask.sum())
                if n_u < 5:
                    continue
                dB = D[0, :, ei, :][:, pmask]
                dG = D[1, :, ei, :][:, pmask]
                dN = D[2, :, ei, :][:, pmask]
                dD = D_dual[:, ei, :][:, pmask]

                pB = cross_block_dot(dB, dB)
                pG = cross_block_dot(dG, dG)
                pN = cross_block_dot(dN, dN)
                pD = cross_block_dot(dD, dD)
                cBG = cross_block_dot(dB, dG)
                cBN = cross_block_dot(dB, dN)
                cGN = cross_block_dot(dG, dN)
                cBD = cross_block_dot(dB, dD)

                # Also AUC (BB, BG, BN, GG, NN, GN, NG)
                U_sub = U[:, :, :, :, ei, :][..., pmask]
                auc_B = loo_auc(U_sub, dB)
                auc_G = loo_auc(U_sub, dG)
                auc_N = loo_auc(U_sub, dN)

                geom_rows.append(dict(
                    mouse=mouse, session=name, pool=pname, epoch=ename, n_u=n_u, K=K,
                    pB=pB, pG=pG, pN=pN, pD=pD, cBG=cBG, cBN=cBN, cGN=cGN, cBD=cBD,
                    BB=float(auc_B[0]), BG=float(auc_B[1]), BN=float(auc_B[2]),
                    GG=float(auc_G[1]), GN=float(auc_G[2]),
                    NG=float(auc_N[1]), NN=float(auc_N[2]),
                ))

        # 2. Individual brain regions (every region with >=10 units in this session)
        for reg_name in np.unique(regs):
            rmask = (regs == reg_name)
            n_u = int(rmask.sum())
            if n_u < 10:
                continue
            for ei, (ename, _, _) in enumerate(epoch_defs):
                if ename not in ("early", "in_samp", "mid", "in_resp", "late79", "late89"):
                    continue
                dB = D[0, :, ei, :][:, rmask]
                dG = D[1, :, ei, :][:, rmask]
                dN = D[2, :, ei, :][:, rmask]
                dD = D_dual[:, ei, :][:, rmask]
                U_sub = U[:, :, :, :, ei, :][..., rmask]
                auc_B = loo_auc(U_sub, dB)
                auc_G = loo_auc(U_sub, dG)
                auc_N = loo_auc(U_sub, dN)
                pB = cross_block_dot(dB, dB) / n_u
                pG = cross_block_dot(dG, dG) / n_u
                pN = cross_block_dot(dN, dN) / n_u
                pD = cross_block_dot(dD, dD) / n_u
                cBG = cross_block_dot(dB, dG) / n_u
                cBN = cross_block_dot(dB, dN) / n_u
                reg_rows.append(dict(
                    mouse=mouse, session=name, region=reg_name, epoch=ename, n_u=n_u,
                    BB=float(auc_B[0]), BG=float(auc_B[1]), BN=float(auc_B[2]),
                    BD=float(0.5 * (auc_B[1] + auc_B[2])),
                    NG_minus_G=float(auc_B[2] - auc_B[1]),
                    GG=float(auc_G[1]), NN=float(auc_N[2]),
                    pB=pB, pG=pG, pN=pN, pD=pD, cBG=cBG, cBN=cBN,
                ))

        # 3. Strict independent-block baseline-AUC matching (mid 4-6 s, sessions with both olf6 and other)
        if ol6.sum() >= 15 and other.sum() >= 15 and K >= 4:
            ei = 3  # mid 4-6 s
            U_ei = U[:, :, :, :, ei, :]  # (3, 2, K, 4, n_u)
            # Two-fold split across blocks: odd blocks = calibration, even blocks = held-out eval (and vice versa)
            for fold_i, (cal_idx, ev_idx) in enumerate([(np.arange(0, K, 2), np.arange(1, K, 2)), (np.arange(1, K, 2), np.arange(0, K, 2))]):
                # Eval Blank AUC of `other` on calibration blocks
                U_cal = U_ei[:, :, cal_idx, :, :]
                U_ev = U_ei[:, :, ev_idx, :, :]
                dB_cal = D[0, cal_idx, ei, :]
                dB_ev = D[0, ev_idx, ei, :]

                # For calibration: leave-one-block-out within cal_idx
                target_auc_other = float(loo_auc(U_cal[..., other], dB_cal[:, other])[0])

                # Find optimal subsample size m* of olf6 whose cal Blank AUC matches target_auc_other
                olf_ids = np.where(ol6)[0]
                n_ol = len(olf_ids)
                grid = sorted(set([max(1, int(round(v))) for v in np.geomspace(1, n_ol, 16)]))
                best_m = grid[0]
                best_diff = 999.0
                best_cal_auc = np.nan
                for m_try in grid:
                    # 30 random draws on cal blocks
                    aucs = []
                    for _ in range(30):
                        pick = rng.choice(olf_ids, size=m_try, replace=False)
                        aucs.append(float(loo_auc(U_cal[..., pick], dB_cal[:, pick])[0]))
                    mean_a = float(np.mean(aucs))
                    if abs(mean_a - target_auc_other) < best_diff:
                        best_diff = abs(mean_a - target_auc_other)
                        best_m = m_try
                        best_cal_auc = mean_a

                # Now evaluate on STRICTLY HELD-OUT ev_idx using weights trained on cal_idx (zero leakage!)
                w_cal_other = dB_cal[:, other].mean(0)
                sc_oth = np.einsum("csktu,u->cskt", U_ev[..., other], w_cal_other)
                d_oth = sc_oth[:, 0, :, :, None] - sc_oth[:, 1, :, None, :]
                auc_oth_ev = ((d_oth > 0) + 0.5 * (d_oth == 0)).mean(axis=(1, 2, 3))

                # Evaluate matched olf6 (100 random draws of size best_m) on held-out ev_idx
                ev_aucs = np.zeros((100, 3))
                for r_i in range(100):
                    pick = rng.choice(olf_ids, size=best_m, replace=False)
                    w_cal_ol = dB_cal[:, pick].mean(0)
                    sc_ol = np.einsum("csktu,u->cskt", U_ev[..., pick], w_cal_ol)
                    d_ol = sc_ol[:, 0, :, :, None] - sc_ol[:, 1, :, None, :]
                    ev_aucs[r_i] = ((d_ol > 0) + 0.5 * (d_ol == 0)).mean(axis=(1, 2, 3))
                auc_ol_ev = ev_aucs.mean(0)

                base_match_rows.append(dict(
                    mouse=mouse, session=name, fold=fold_i, n_olf_total=n_ol, n_olf_matched=best_m, n_other=int(other.sum()),
                    cal_B_other=target_auc_other, cal_B_olf=best_cal_auc,
                    ev_B_other=float(auc_oth_ev[0]), ev_G_other=float(auc_oth_ev[1]), ev_N_other=float(auc_oth_ev[2]),
                    ev_B_olf=float(auc_ol_ev[0]), ev_G_olf=float(auc_ol_ev[1]), ev_N_olf=float(auc_ol_ev[2]),
                ))

    if loaded_tracks != 100 or loaded_units != 22685:
        raise RuntimeError(f"Cohort integrity check failed: {loaded_tracks}/100 tracks, {loaded_units}/22685 units.")

    df_geom = pd.DataFrame(geom_rows)
    df_reg = pd.DataFrame(reg_rows)
    df_bm = pd.DataFrame(base_match_rows)

    df_geom.to_csv(OUT / "geometry_denoised.csv", index=False)
    df_reg.to_csv(OUT / "region_atlas.csv", index=False)
    df_bm.to_csv(OUT / "baseline_matched_strict.csv", index=False)

    print("=== 1. NOISE-NORMALIZED GEOMETRY (Pooled sum across sessions & Mouse-level) ===")
    for pname in ["olf6", "olf5", "all", "other"]:
        print(f"\n[Pool = {pname}]")
        for ename in ["early", "in_samp", "mid", "in_resp", "late79", "late89"]:
            sub = df_geom[(df_geom["pool"] == pname) & (df_geom["epoch"] == ename)]
            # Global pooled sums (highest SNR estimate of noise-normalized cosine)
            s = sub[["pB", "pG", "pN", "pD", "cBG", "cBN", "cGN", "cBD"]].sum()
            cos_BG = s.cBG / np.sqrt(max(s.pB * s.pG, 1e-12)) if (s.pB > 0 and s.pG > 0) else np.nan
            cos_BN = s.cBN / np.sqrt(max(s.pB * s.pN, 1e-12)) if (s.pB > 0 and s.pN > 0) else np.nan
            cos_GN = s.cGN / np.sqrt(max(s.pG * s.pN, 1e-12)) if (s.pG > 0 and s.pN > 0) else np.nan
            relG = s.pG / s.pB if s.pB > 0 else np.nan
            relN = s.pN / s.pB if s.pB > 0 else np.nan
            # Mouse-level means for AUCs
            mm = sub.groupby("mouse").mean(numeric_only=True)
            # Mouse-level noise-normalized cosine (summed within each mouse first for stability)
            msum = sub.groupby("mouse")[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            m_cos_BG = msum["cBG"] / np.sqrt(np.maximum(msum["pB"] * msum["pG"], 1e-12))
            m_cos_BN = msum["cBN"] / np.sqrt(np.maximum(msum["pB"] * msum["pN"], 1e-12))
            valid_m = (msum["pB"] > 0) & (msum["pG"] > 0) & (msum["pN"] > 0)
            r_cos = exact_wilcoxon((m_cos_BN[valid_m] - m_cos_BG[valid_m]).values) if valid_m.sum() >= 3 else dict(mean=np.nan, pos=0, n=0, p=np.nan)
            r_pow = exact_wilcoxon((msum["pN"] - msum["pG"]).values)
            r_w_vs_c_G = exact_wilcoxon((mm["GG"] - mm["BG"]).values)
            r_w_vs_c_N = exact_wilcoxon((mm["NN"] - mm["BN"]).values)
            print(
                f"  {ename:7s}: relPow(G/B={relG:.2f}, N/B={relN:.2f}, pN-pG p={r_pow['p']:.4f}) | "
                f"denCos(BG={cos_BG:.3f}, BN={cos_BN:.3f}, GN={cos_GN:.3f}; mBN-BG={r_cos['mean']:+.3f} {r_cos['pos']}/{r_cos['n']} p={r_cos['p']:.4f}) | "
                f"AUC(BB={mm['BB'].mean():.3f}, BG={mm['BG'].mean():.3f}, GG={mm['GG'].mean():.3f}[GG-BG p={r_w_vs_c_G['p']:.4f}], BN={mm['BN'].mean():.3f}, NN={mm['NN'].mean():.3f}[NN-BN p={r_w_vs_c_N['p']:.4f}])"
            )

    print("\n=== 2. STRICT INDEPENDENT-BLOCK BASELINE-MATCHED TEST (Mid 4-6 s) ===")
    bm_m = df_bm.groupby("mouse").mean(numeric_only=True)
    bm_m["cue_olf"] = bm_m["ev_N_olf"] - bm_m["ev_G_olf"]
    bm_m["cue_oth"] = bm_m["ev_N_other"] - bm_m["ev_G_other"]
    bm_m["inter"] = bm_m["cue_olf"] - bm_m["cue_oth"]
    bm_m["B_diff"] = bm_m["ev_B_olf"] - bm_m["ev_B_other"]
    print(bm_m[["n_olf_total", "n_olf_matched", "cal_B_other", "cal_B_olf", "ev_B_other", "ev_B_olf", "ev_G_olf", "ev_N_olf", "cue_olf", "cue_oth", "inter"]].round(4).to_string())
    for col in ["B_diff", "cue_olf", "cue_oth", "inter"]:
        r = exact_wilcoxon(bm_m[col].values)
        print(f"  {col:10s}: mean={r['mean']:+.4f}, pos={r['pos']}/{r['n']}, p={r['p']:.4f}")

    print("\n=== 3. INDIVIDUAL REGION ATLAS (Regions with >=4 mice, Mid 4-6 s & Late 7-9 s) ===")
    for ename in ["mid", "late79"]:
        print(f"\n--- Epoch: {ename} ---")
        sub = df_reg[df_reg["epoch"] == ename]
        rm = sub.groupby(["region", "mouse"]).mean(numeric_only=True).reset_index()
        rows_out = []
        for reg_name, grp in rm.groupby("region"):
            if len(grp) < 4:
                continue
            r_BD = exact_wilcoxon((grp["BD"] - 0.5).values)
            r_NG = exact_wilcoxon(grp["NG_minus_G"].values)
            rows_out.append(dict(
                region=reg_name, N_mice=len(grp), mean_u=grp["n_u"].mean(),
                BB=grp["BB"].mean(), BG=grp["BG"].mean(), BN=grp["BN"].mean(), BD=grp["BD"].mean(),
                p_BD=r_BD["p"], NG_G=grp["NG_minus_G"].mean(), pos_NG=f"{r_NG['pos']}/{r_NG['n']}", p_NG=r_NG["p"],
                pB=grp["pB"].mean(), pD=grp["pD"].mean(),
            ))
        dfr = pd.DataFrame(rows_out).sort_values("BB", ascending=False)
        print(dfr.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
