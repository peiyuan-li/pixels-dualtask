"""
Independent Verification Part 1 (2026-12-17 PT):
1. Raw 30 kHz lick timestamps from events.hdf5 across all 26 sessions / 5,892 trials.
2. Behavioral 2x2 dissociation: Inner Odor (Go S3 vs NoGo S4) x Inner Action (Lick vs No-Lick).
3. High-temporal-resolution (250 ms) leave-one-block-out cross-condition readout (0..10 s).
4. Neural 2x2 dissociation (Go-Hit, Go-Miss, NoGo-CR, NoGo-FA) & premature-lick exclusion control.
"""
import os
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.stats as st
import h5py

ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT = Path(os.environ.get("DUALTASK_VERIFY_OUT", str(Path(__file__).resolve().parent / "verify_out")))
OUT.mkdir(parents=True, exist_ok=True)


def exact_wilcoxon(vals):
    """Exact two-sided paired Wilcoxon signed-rank test (nonzero diffs, average ranks)."""
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    n_tot = len(x)
    n_pos = int((x > 0).sum())
    n_neg = int((x < 0).sum())
    nz = x[x != 0]
    m = len(nz)
    if m == 0:
        return dict(n=n_tot, pos=n_pos, neg=n_neg, mean=float(np.mean(x)) if n_tot else np.nan, p=1.0)
    ranks = st.rankdata(np.abs(nz))
    obs = np.sum(ranks[nz > 0])
    # Exact enumeration for m <= 20
    if m <= 20:
        signs = np.array(list(product([0, 1], repeat=m)))
        sums = signs @ ranks
        total_r = ranks.sum()
        dist_obs = abs(obs - total_r / 2.0)
        p = float(np.mean(np.abs(sums - total_r / 2.0) >= dist_obs - 1e-12))
    else:
        _, p = st.wilcoxon(nz)
        p = float(p)
    return dict(n=n_tot, pos=n_pos, neg=n_neg, mean=float(np.mean(x)), median=float(np.median(x)), p=p)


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


def extract_trial_licks(ev_path, trials):
    """Return lick counts in key windows relative to outer sample onset (trials[:,0], 30 kHz), or None if absent."""
    with h5py.File(ev_path, "r") as f:
        if "events" not in f:
            return None, None
        ev = f["events"][:]
    # Check orientation: (N, 2) or (2, N)
    if ev.shape[0] == 2 and ev.shape[1] != 2:
        ev = ev.T
    lick_on = ev[ev[:, 1] == 1, 0].astype(np.int64)
    t0 = trials[:, 0].astype(np.int64)
    # Windows in seconds relative to t0 (30000 Hz)
    wins = {
        "base": (-3.0, 0.0),
        "samp": (0.0, 1.0),
        "early": (1.0, 3.0),
        "in_samp": (3.0, 4.0),
        "mid": (4.0, 6.0),
        "in_resp": (6.0, 7.0),
        "late79": (7.0, 9.0),
        "late89": (8.0, 9.0),
        "out_test": (9.0, 10.0),
        "out_resp": (10.0, 11.0),
        "pre6": (0.0, 6.0),
    }
    res = {}
    for k, (a, b) in wins.items():
        lo = np.searchsorted(lick_on, t0 + int(a * 30000), side="left")
        hi = np.searchsorted(lick_on, t0 + int(b * 30000), side="left")
        res[k] = hi - lo
    # Also 250 ms bin lick indicator from -1 to 11 s (48 bins: bins 8..56)
    bin_lick = np.zeros((len(t0), 48), dtype=np.int16)
    for bi in range(48):
        s_a = -1.0 + bi * 0.25
        s_b = s_a + 0.25
        lo = np.searchsorted(lick_on, t0 + int(s_a * 30000), side="left")
        hi = np.searchsorted(lick_on, t0 + int(s_b * 30000), side="left")
        bin_lick[:, bi] = hi - lo
    return res, bin_lick


def main():
    refs = load_neuronset()
    verify_datasum_tracks(ROOT, refs)
    ss = dict(sio.loadmat(ROOT / "session_behavior.mat", simplify_cells=True)["session"])
    OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}

    lick_rows = []
    beh2x2_rows = []
    bin_rows = []
    cell2x2_rows = []
    nolic_ctrl_rows = []
    loaded_tracks = 0
    loaded_units = 0

    folders = sorted([p for p in (ROOT / "DataSum").iterdir() if p.is_dir()])
    print(f"Found {len(folders)} sessions.")

    for folder in folders:
        name = folder.name
        mouse = name[:3]
        # Load one events.hdf5 and all probes' FR_All_250ms.hdf5
        ev_file = None
        fr_list = []
        reg_list = []
        T = None
        for p in sorted(folder.glob("*/FR_All_250ms.hdf5")):
            if ev_file is None and (p.parent / "events.hdf5").exists():
                ev_file = p.parent / "events.hdf5"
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
                # x shape: (n_u, 68, n_tr) -> transpose to (n_tr, 68, n_u)
                x = f["FR_All"][ind, :, :].transpose(2, 1, 0).astype(np.float32)
                fr_list.append(x)
                reg_list.append(reg)
                loaded_tracks += 1
                loaded_units += len(uid)

        X_full = np.concatenate(fr_list, axis=2)  # (n_tr, 68, n_units)
        regs = np.concatenate(reg_list)
        n_tr = len(T)

        # 1. Verify raw lick events (available in 23/26 sessions, 7/9 mice)
        lick_cnt, bin_lick = extract_trial_licks(ev_file, T)
        has_lick = lick_cnt is not None
        in_lick_ev = (lick_cnt["in_resp"] > 0) if has_lick else None
        C = T[:, 8]  # -1 Blank, 2 Go, 16 NoGo
        in_lick = (T[:, 12] == 1)
        out_lick = (T[:, 6] == 1)
        valid_outer = np.isin(T[:, 5], [4, 8])
        nonmatch = (T[:, 4] != T[:, 5])
        ok = (T[:, 13] == 1)

        # Define 5 trial types: Blank, Go-Hit, Go-Miss, NoGo-CR, NoGo-FA
        ttype = np.full(n_tr, "", dtype=object)
        ttype[C == -1] = "Blank"
        ttype[(C == 2) & in_lick] = "Go_Hit"
        ttype[(C == 2) & (~in_lick)] = "Go_Miss"
        ttype[(C == 16) & (~in_lick)] = "NoGo_CR"
        ttype[(C == 16) & in_lick] = "NoGo_FA"

        for lab in ["Blank", "Go_Hit", "Go_Miss", "NoGo_CR", "NoGo_FA"]:
            m = (ttype == lab)
            if m.sum() == 0:
                continue
            if has_lick:
                lick_rows.append(dict(
                    mouse=mouse, session=name, cell=lab, n=int(m.sum()),
                    p_lick_pre6=float((lick_cnt["pre6"][m] > 0).mean()),
                    p_lick_mid=float((lick_cnt["mid"][m] > 0).mean()),
                    rate_mid_hz=float(lick_cnt["mid"][m].mean() / 2.0),
                    p_lick_inresp=float((lick_cnt["in_resp"][m] > 0).mean()),
                    p_lick_late79=float((lick_cnt["late79"][m] > 0).mean()),
                    p_lick_late89=float((lick_cnt["late89"][m] > 0).mean()),
                    rate_late79_hz=float(lick_cnt["late79"][m].mean() / 2.0),
                    rate_late89_hz=float(lick_cnt["late89"][m].mean() / 1.0),
                    agree_in=float((in_lick_ev[m] == in_lick[m]).mean()),
                ))
            mv = m & valid_outer
            if mv.sum() > 0:
                n_go = int((mv & nonmatch).sum())
                n_ng = int((mv & (~nonmatch)).sum())
                hits = int((mv & nonmatch & out_lick).sum())
                fas = int((mv & (~nonmatch) & out_lick).sum())
                H = (hits + 0.5) / (n_go + 1.0)
                F = (fas + 0.5) / (n_ng + 1.0)
                beh2x2_rows.append(dict(
                    mouse=mouse, session=name, cell=lab, n=int(mv.sum()),
                    n_nm=n_go, n_m=n_ng,
                    acc=float(ok[mv].mean()),
                    out_lick=float(out_lick[mv].mean()),
                    hit=float(out_lick[mv & nonmatch].mean()) if n_go > 0 else np.nan,
                    cr=float((~out_lick[mv & (~nonmatch)]).mean()) if n_ng > 0 else np.nan,
                    dp=float(st.norm.ppf(H) - st.norm.ppf(F)),
                    bias=float(-0.5 * (st.norm.ppf(H) + st.norm.ppf(F))),
                ))

        # 2. Balanced 24-trial block leave-one-block-out analysis
        K = n_tr // 24
        t = T[:K * 24]
        Xb = np.sqrt(X_full[:K * 24])  # (K*24, 68, n_u)
        ii = np.arange(K * 24).reshape(K, 24)
        def get_cell(s_val, c_val):
            m = ((t[:, 4] == s_val) & (t[:, 8] == c_val)).reshape(K, 24)
            return ii[m].reshape(K, 4)
        idx = np.stack([[get_cell(s_val, c_val) for s_val in (4, 8)] for c_val in (-1, 2, 16)])  # (3, 2, K, 4)

        ol6 = np.isin(regs, list(OLF6))
        ol5 = ol6 & (regs != "PIR")
        other = ~ol6
        pools = [("all", np.ones(len(regs), bool)), ("olf6", ol6), ("olf5", ol5), ("other", other)]

        # 2A. 250 ms bin-by-bin cross-condition readout (bins 8..52 = -1..10 s, 44 bins)
        # Smooth with 1-bin (250 ms) or 2-bin (500 ms)? Use raw 250 ms bins!
        bins_sel = np.arange(8, 52)  # 44 bins: bin 8 = [-1, -0.75), bin 12 = [0, 0.25), ..., bin 51 = [9.75, 10)
        U_bins = Xb[:, bins_sel, :][idx]  # (3, 2, K, 4, 44, n_u)
        # Blank centroid per block: (K, 44, n_u)
        dB_bins = U_bins[0, 0].mean(1) - U_bins[0, 1].mean(1)
        wB_bins = (dB_bins.sum(0, keepdims=True) - dB_bins) / (K - 1)  # (K, 44, n_u)

        for pname, pmask in pools:
            if not pmask.any():
                continue
            sc = np.einsum("csktbu,kbu->csktb", U_bins[..., pmask], wB_bins[..., pmask])
            diff = sc[:, 0, :, :, None, :] - sc[:, 1, :, None, :, :]  # (3, K, 4, 4, 44)
            auc = ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(1, 2, 3))  # (3, 44)
            for bi_i, b_idx in enumerate(bins_sel):
                t_center = (b_idx - 12) * 0.25 + 0.125
                bin_rows.append(dict(
                    mouse=mouse, session=name, pool=pname, bin=int(b_idx), t_sec=t_center,
                    BB=float(auc[0, bi_i]), BG=float(auc[1, bi_i]), BN=float(auc[2, bi_i]),
                    NG_minus_G=float(auc[2, bi_i] - auc[1, bi_i]),
                ))

        # 2B. Neural 2x2 dissociation (Go_Hit, Go_Miss, NoGo_CR, NoGo_FA) + no-premature-lick control
        # Windows: early (16:24), in_samp (24:28), mid (28:36), in_resp (36:40), late79 (40:48), late89 (44:48)
        epoch_defs = [
            ("base", 0, 8),
            ("early", 16, 24),
            ("in_samp", 24, 28),
            ("mid", 28, 36),
            ("in_resp", 36, 40),
            ("late79", 40, 48),
            ("late89", 44, 48),
        ]
        Y_ep = np.stack([np.sqrt(X_full[:K * 24, a:b, :].mean(axis=1)) for _, a, b in epoch_defs], axis=1)  # (K*24, n_ep, n_u)
        U_ep = Y_ep[idx]  # (3, 2, K, 4, n_ep, n_u)
        dB_ep = U_ep[0, 0].mean(1) - U_ep[0, 1].mean(1)  # (K, n_ep, n_u)
        wB_ep = (dB_ep.sum(0, keepdims=True) - dB_ep) / (K - 1)  # (K, n_ep, n_u)

        # Compute held-out projection for EVERY trial in the K*24 balanced blocks
        blk_id = np.repeat(np.arange(K), 24)
        S_b = (t[:, 4] == 4)
        ttype_b = ttype[:K * 24]
        no_pre6 = (lick_cnt["pre6"][:K * 24] == 0) if has_lick else None
        no_mid = (lick_cnt["mid"][:K * 24] == 0) if has_lick else None

        for pname, pmask in pools:
            if not pmask.any():
                continue
            w_sub = wB_ep[..., pmask]  # (K, n_ep, n_sub)
            w_norm = np.maximum(np.linalg.norm(w_sub, axis=2), 1e-10)  # (K, n_ep)
            # Project each trial i onto its held-out block's weight w_sub[blk_id[i]]
            proj_all = np.einsum("teu,teu->te", Y_ep[..., pmask], w_sub[blk_id]) / w_norm[blk_id]  # (K*24, n_ep)

            for ei, (ename, _, _) in enumerate(epoch_defs):
                sc_e = proj_all[:, ei]
                # 2x2 cell AUC (computed within-session pooling across blocks, after z-centering each block's same-context mean?
                # Better: compute exact pair AUC across all S1 vs S2 trials within that cell! Wait: to avoid block drift,
                # center sc_e by each block's overall Blank mean! That uses ZERO sample labels.)
                blk_blank_mean = np.array([sc_e[(blk_id == k) & (t[:, 8] == -1)].mean() for k in range(K)])
                sc_c = sc_e - blk_blank_mean[blk_id]

                for lab in ["Blank", "Go_Hit", "Go_Miss", "NoGo_CR", "NoGo_FA"]:
                    m1 = (ttype_b == lab) & S_b
                    m2 = (ttype_b == lab) & (~S_b)
                    if m1.sum() >= 3 and m2.sum() >= 3:
                        a1 = sc_c[m1]
                        a2 = sc_c[m2]
                        auc_val = float(((a1[:, None] > a2[None, :]) + 0.5 * (a1[:, None] == a2[None, :])).mean())
                        # Signed margin toward true outer sample (standardized by session Blank std)
                        b_std = max(sc_c[t[:, 8] == -1].std(), 1e-8)
                        margin = (a1.mean() - a2.mean()) / b_std
                        cell2x2_rows.append(dict(
                            mouse=mouse, session=name, pool=pname, epoch=ename, cell=lab,
                            n1=int(m1.sum()), n2=int(m2.sum()), auc=auc_val, d_margin=float(margin),
                        ))

                # Premature-lick exclusion control on Go vs NoGo (exact within-block or session-centered)
                ctrls = [("all_tr", np.ones(K * 24, bool))]
                if has_lick:
                    ctrls.extend([("no_lick_0_6s", no_pre6), ("no_lick_4_6s", no_mid)])
                for ctrl_name, keep_m in ctrls:
                    row_c = dict(mouse=mouse, session=name, pool=pname, epoch=ename, ctrl=ctrl_name)
                    ok_all = True
                    for ccode, cname in [(-1, "B"), (2, "G"), (16, "N")]:
                        m1 = keep_m & (t[:, 8] == ccode) & S_b
                        m2 = keep_m & (t[:, 8] == ccode) & (~S_b)
                        if m1.sum() >= 3 and m2.sum() >= 3:
                            a1, a2 = sc_c[m1], sc_c[m2]
                            row_c[cname] = float(((a1[:, None] > a2[None, :]) + 0.5 * (a1[:, None] == a2[None, :])).mean())
                            row_c["n_" + cname] = int(m1.sum() + m2.sum())
                        else:
                            ok_all = False
                    if ok_all:
                        row_c["NG_minus_G"] = row_c["N"] - row_c["G"]
                        nolic_ctrl_rows.append(row_c)

    if loaded_tracks != 100 or loaded_units != 22685:
        raise RuntimeError(f"Cohort integrity check failed: {loaded_tracks}/100 tracks, {loaded_units}/22685 units.")

    df_lick = pd.DataFrame(lick_rows)
    df_beh = pd.DataFrame(beh2x2_rows)
    df_bin = pd.DataFrame(bin_rows)
    df_2x2 = pd.DataFrame(cell2x2_rows)
    df_nolic = pd.DataFrame(nolic_ctrl_rows)

    df_lick.to_csv(OUT / "lick_timing.csv", index=False)
    df_beh.to_csv(OUT / "beh_2x2.csv", index=False)
    df_bin.to_csv(OUT / "bins_250ms.csv", index=False)
    df_2x2.to_csv(OUT / "neural_2x2.csv", index=False)
    df_nolic.to_csv(OUT / "nolic_ctrl.csv", index=False)

    print("\n=== 1. RAW LICK TIMING (mouse-level mean across N=9 mice) ===")
    lm = df_lick.groupby(["cell", "mouse"]).mean(numeric_only=True)
    print(lm.groupby(level=0).mean()[["n", "p_lick_pre6", "p_lick_mid", "rate_mid_hz", "p_lick_inresp", "p_lick_late79", "p_lick_late89", "agree_in"]].round(4).to_string())

    print("\n=== 2. BEHAVIOR 2x2 DISSOCIATION (mouse-level mean, N=9) ===")
    bm = df_beh.groupby(["cell", "mouse"]).mean(numeric_only=True)
    print(bm.groupby(level=0).mean()[["n", "acc", "out_lick", "hit", "cr", "dp", "bias"]].round(4).to_string())
    for metric in ["acc", "out_lick", "cr", "dp", "bias"]:
        print(f"  -- Metric: {metric} --")
        for c1, c2, desc in [
            ("Go_Hit", "Go_Miss", "Action effect within Go odor (Go_Hit - Go_Miss)"),
            ("NoGo_FA", "NoGo_CR", "Action effect within NoGo odor (NoGo_FA - NoGo_CR)"),
            ("Go_Miss", "NoGo_CR", "Pure Odor effect when NO inner lick (Go_Miss - NoGo_CR)"),
            ("Go_Hit", "NoGo_FA", "Pure Odor effect when INNER LICK (Go_Hit - NoGo_FA)"),
            ("Go_Hit", "Blank", "Go_Hit - Blank"),
            ("NoGo_FA", "Blank", "NoGo_FA - Blank"),
        ]:
            s1 = bm.loc[c1, metric] if c1 in bm.index.get_level_values(0) else pd.Series(dtype=float)
            s2 = bm.loc[c2, metric] if c2 in bm.index.get_level_values(0) else pd.Series(dtype=float)
            common = s1.index.intersection(s2.index)
            diff = (s1.loc[common] - s2.loc[common]).dropna()
            res = exact_wilcoxon(diff.values)
            print(f"    {desc}: diff={res['mean']:+.4f}, pos={res['pos']}/{res['n']}, p={res['p']:.4f}")

    print("\n=== 3. NEURAL 2x2 DISSOCIATION (Olf6 & All, mouse-level) ===")
    for pname in ["olf6", "olf5", "all", "other"]:
        print(f"\n  [Pool = {pname}]")
        sub = df_2x2[df_2x2["pool"] == pname]
        for ename in ["early", "in_samp", "mid", "in_resp", "late79", "late89"]:
            esub = sub[sub["epoch"] == ename].groupby(["cell", "mouse"]).mean(numeric_only=True)
            means = esub.groupby(level=0)["auc"].mean()
            counts = esub.groupby(level=0)["auc"].count()
            line = f"    {ename:7s}: " + " | ".join([f"{c}={means.get(c, np.nan):.3f}(N={counts.get(c,0)})" for c in ["Blank", "Go_Hit", "Go_Miss", "NoGo_CR", "NoGo_FA"]])
            print(line)
            if ename in ["in_samp", "mid", "in_resp", "late79"]:
                for c1, c2, lbl in [("Go_Miss", "Go_Hit", "GoMiss-GoHit"), ("NoGo_CR", "NoGo_FA", "NoGoCR-NoGoFA"), ("NoGo_CR", "Go_Miss", "NoGoCR-GoMiss"), ("NoGo_FA", "Go_Hit", "NoGoFA-GoHit")]:
                    if c1 in esub.index.get_level_values(0) and c2 in esub.index.get_level_values(0):
                        common = esub.loc[c1].index.intersection(esub.loc[c2].index)
                        r = exact_wilcoxon((esub.loc[c1].loc[common, "auc"] - esub.loc[c2].loc[common, "auc"]).values)
                        print(f"       {lbl:14s}: {r['mean']:+.4f} ({r['pos']}/{r['n']}, p={r['p']:.4f})")

    print("\n=== 4. PREMATURE LICK EXCLUSION CONTROL (Olf6, mid 4-6 s) ===")
    sub_nl = df_nolic[(df_nolic["pool"] == "olf6") & (df_nolic["epoch"] == "mid")]
    for cname, grp in sub_nl.groupby("ctrl"):
        gm = grp.groupby("mouse").mean(numeric_only=True)
        r = exact_wilcoxon(gm["NG_minus_G"].values)
        print(f"  {cname:14s}: B={gm['B'].mean():.4f}, G={gm['G'].mean():.4f}, N={gm['N'].mean():.4f}, N-G={r['mean']:+.4f} ({r['pos']}/{r['n']}, p={r['p']:.4f})")

    print("\n=== 5. 250ms BIN-BY-BIN PEAK TIMING (Olf6, 0..10 s) ===")
    sb = df_bin[(df_bin["pool"] == "olf6") & (df_bin["t_sec"] >= 2.5) & (df_bin["t_sec"] <= 9.5)]
    bm_t = sb.groupby(["t_sec", "mouse"]).mean(numeric_only=True)
    for tval in sorted(sb["t_sec"].unique()):
        sub_t = bm_t.loc[tval]
        r = exact_wilcoxon(sub_t["NG_minus_G"].values)
        print(f"  t={tval:5.3f}s: B={sub_t['BB'].mean():.3f}, G={sub_t['BG'].mean():.3f}, N={sub_t['BN'].mean():.3f}, N-G={r['mean']:+.3f} ({r['pos']}/9, p={r['p']:.4f})")


if __name__ == "__main__":
    main()
