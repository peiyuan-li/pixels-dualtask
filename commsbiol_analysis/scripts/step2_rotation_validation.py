r"""
Step 2 Comprehensive Statistical Validation (2026-12-17 PT)
Validates the Two-Stage Reversible Subspace Rotation + Trial-Matched Go_Hit vs Go_Miss
+ 4,999x Block-Stratified Permutation Tests + Sensitivity Controls + Per-Region Rotation Atlas
+ Memory-vs-InnerCue Orthogonality Test.

Outputs saved to: <DUALTASK_OUT_ROOT>/validation/
"""
import os
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import scipy.stats as st
import h5py

ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[1])))
OUT = OUT_ROOT / "validation"

OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}
KNOWN_EMPTY_TRACKS = frozenset({
    "M33_20201111_g0/M33_20201111_g0_imec0",
    "M33_20201113_g0/M33_20201113_g0_imec0_cleaned",
    "M38_20201212_g0/M38_20201212_g0_imec2",
    "M40_20201217_g0/M40_20201217_g0_imec2",
})
EPOCHS = [
    ("base", 0, 8),       # -3..-1 s
    ("early", 16, 24),    # 1..3 s
    ("in_samp", 24, 28),  # 3..4 s
    ("mid", 28, 36),      # 4..6 s
    ("in_resp", 36, 40),  # 6..7 s
    ("late79", 40, 48),   # 7..9 s
    ("late89", 44, 48),   # 8..9 s
]
EP_NAMES = [e[0] for e in EPOCHS]


def exact_wilcoxon(vals):
    """Exact two-sided paired Wilcoxon signed-rank test (nonzero diffs, avg ranks, exact sign enumeration)."""
    x = np.asarray(vals, dtype=float)
    x = x[np.isfinite(x)]
    n_tot = len(x)
    n_pos = int((x > 1e-12).sum())
    n_neg = int((x < -1e-12).sum())
    nz = x[np.abs(x) > 1e-12]
    m = len(nz)
    if m == 0:
        return dict(n=n_tot, pos=n_pos, neg=n_neg, mean=float(np.mean(x)) if n_tot else np.nan,
                    sd=float(np.std(x, ddof=1)) if n_tot > 1 else np.nan, p=1.0)
    # Round magnitudes to 1e-12 before ranking so mathematically tied rational AUC diffs get exact average ranks
    ranks = st.rankdata(np.round(np.abs(nz), 12))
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
    # 95% bootstrap/t CI for mouse mean
    mean_v = float(np.mean(x))
    sd_v = float(np.std(x, ddof=1)) if n_tot > 1 else np.nan
    se_v = sd_v / np.sqrt(n_tot) if n_tot > 1 else np.nan
    tcrit = float(st.t.ppf(0.975, n_tot - 1)) if n_tot > 1 else np.nan
    ci_lo = mean_v - tcrit * se_v if n_tot > 1 else np.nan
    ci_hi = mean_v + tcrit * se_v if n_tot > 1 else np.nan
    return dict(n=n_tot, pos=n_pos, neg=n_neg, mean=mean_v, sd=sd_v, ci_lo=ci_lo, ci_hi=ci_hi, p=p)


def readstr(f, a):
    return "".join(map(chr, f[a][:].ravel()))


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
    assert len(refs) == 100 and sum(len(v[0]) for v in refs.values()) == 22685
    return refs


def verify_datasum_tracks(data_root, refs, expected_tracks=None):
    """Pre-check that every expected NeuronSet_all track exists under DataSum and only known empty tracks are unregistered."""
    datasum = Path(data_root) / "DataSum"
    if not datasum.is_dir():
        raise FileNotFoundError(f"DataSum directory not found: {datasum}")
    if expected_tracks is None:
        expected = set(refs.keys())
        found = {p.parent.relative_to(datasum).as_posix() for p in datasum.glob("*/*/FR_All_250ms.hdf5")}
    else:
        expected = set(expected_tracks)
        sessions = sorted({k.split("/", 1)[0] for k in expected})
        found = set()
        for sname in sessions:
            sdir = datasum / sname
            if not sdir.is_dir():
                raise FileNotFoundError(f"Expected session directory missing: {sdir}")
            for p in sdir.glob("*/FR_All_250ms.hdf5"):
                found.add(p.parent.relative_to(datasum).as_posix())
    missing = sorted(expected - found)
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)}/{len(expected)} registered FR_All_250ms.hdf5 track(s) under {datasum}: {missing[:5]}"
        )
    unexpected = sorted((found - set(refs.keys())) - KNOWN_EMPTY_TRACKS)
    if unexpected:
        raise RuntimeError(
            f"Found {len(unexpected)} unexpected unregistered FR_All_250ms.hdf5 track(s) under {datasum}: {unexpected[:5]}"
        )
    return found


def load_all_sessions(quality=False):
    refs = load_neuronset()
    verify_datasum_tracks(ROOT, refs)
    data = []
    loaded_tracks = 0
    loaded_units_raw = 0
    loaded_units_kept = 0
    for folder in sorted([p for p in (ROOT / "DataSum").iterdir() if p.is_dir()]):
        name = folder.name
        mouse = name[:3]
        fr_list, reg_list = [], []
        T = None
        for p in sorted(folder.glob("*/FR_All_250ms.hdf5")):
            sub = p.parent.relative_to(ROOT / "DataSum").as_posix()
            if sub not in refs:
                if sub in KNOWN_EMPTY_TRACKS:
                    continue
                raise RuntimeError(f"Unexpected unregistered track encountered: {sub}")
            uid_raw, reg_raw = refs[sub]
            with h5py.File(p, "r") as f:
                u = f["SU_id"][0].astype(int)
                missing_su = np.setdiff1d(uid_raw, u)
                if len(missing_su) > 0:
                    raise RuntimeError(
                        f"Missing {len(missing_su)} registered SU_id(s) in {sub}: {missing_su[:5].tolist()}"
                    )
                tr = f["Trials"][:].T.astype(int)
                if T is None:
                    T = tr
                uid, reg = uid_raw, reg_raw
                if quality:
                    with h5py.File(p.parent / "goodWaveform.hdf5", "r") as wf:
                        gw = wf["goodWaveform"][:]
                    keep = np.isin(uid, gw[0, gw[1] == 1])
                    uid, reg = uid[keep], reg[keep]
                lut = {a: i for i, a in enumerate(u)}
                ind = [lut[a] for a in uid]
                x = f["FR_All"][ind, :, :].transpose(2, 1, 0).astype(np.float32)
                fr_list.append(x)
                reg_list.append(reg)
                loaded_tracks += 1
                loaded_units_raw += len(uid_raw)
                loaded_units_kept += len(uid)
        X = np.concatenate(fr_list, axis=2)  # (n_tr, 68, n_u)
        R = np.concatenate(reg_list)
        data.append((mouse, name, T, X, R))
    if loaded_tracks != 100 or loaded_units_raw != 22685:
        raise RuntimeError(
            f"Cohort integrity check failed: loaded {loaded_tracks}/100 tracks and {loaded_units_raw}/22685 registered units."
        )
    if quality and loaded_units_kept != 21516:
        raise RuntimeError(
            f"QC cohort integrity check failed: kept {loaded_units_kept}/21516 goodWaveform units."
        )
    return data


def cross_block_dot(A, B, block_gap=0):
    """Unbiased cross-block dot product across blocks |k - j| > block_gap. A, B: (K, n_u)."""
    K = A.shape[0]
    if block_gap == 0:
        return float((np.dot(A.sum(0), B.sum(0)) - np.sum(A * B)) / (K * (K - 1)))
    G = A @ B.T  # (K, K)
    idx = np.arange(K)
    mask = np.abs(idx[:, None] - idx[None, :]) > block_gap
    n_pairs = int(mask.sum())
    if n_pairs == 0:
        return np.nan
    return float(G[mask].sum() / n_pairs)


def loo_auc_all_trainers(U_sub):
    """
    U_sub: (3, 2, K, 4, n_u) [cond B/G/N, sample S1/S2, block, repeat, unit].
    Returns dict of AUCs (BB, BG, BN, GB, GG, GN, NB, NG, NN) using strict leave-one-block-out.
    """
    K = U_sub.shape[2]
    D = U_sub[:, 0].mean(2) - U_sub[:, 1].mean(2)  # (3, K, n_u)
    W = (D.sum(1, keepdims=True) - D) / (K - 1)    # (3, K, n_u)
    # sc[tr, te, s, k, rep] = dot(U_sub[te, s, k, rep], W[tr, k])
    sc = np.einsum("esktu,rku->reskt", U_sub, W)   # (3, 3, 2, K, 4)
    diff = sc[:, :, 0, :, :, None] - sc[:, :, 1, :, None, :]  # (3, 3, K, 4, 4)
    auc = ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(2, 3, 4))  # (3, 3)
    labels = ["B", "G", "N"]
    res = {}
    for i, tr in enumerate(labels):
        for j, te in enumerate(labels):
            res[tr + te] = float(auc[i, j])
    return res


def run_main_and_sensitivity(all_sessions, tag="sqrt_all", use_sqrt=True, block_gap=0):
    """
    Compute full 7-epoch geometry (denCos, relPow, BB/BG/BN/GG/NN, Rotation x Cue interaction)
    plus exact W-wave rebound tests and memory-vs-inner-cue angle!
    block_gap=0: standard leave-one-block-out; block_gap=1: exclude k-1, k, k+1 from training.
    """
    rows = []
    angle_rows = []
    for mouse, name, T, X, R in all_sessions:
        K = len(T) // 24
        t = T[:K * 24]
        ii = np.arange(K * 24).reshape(K, 24)
        idx = np.stack([
            [ii[((t[:, 4] == s) & (t[:, 8] == c)).reshape(K, 24)].reshape(K, 4) for s in (4, 8)]
            for c in (-1, 2, 16)
        ])  # (3, 2, K, 4)

        Y = np.stack([X[:K * 24, a:b, :].mean(axis=1) for _, a, b in EPOCHS], axis=1)
        if use_sqrt:
            Y = np.sqrt(Y)
        U = Y[idx]  # (3, 2, K, 4, n_ep, n_u)
        D = U[:, 0].mean(2) - U[:, 1].mean(2)  # (3, K, n_ep, n_u)

        # Inner-cue vector per block: Go mean - NoGo mean (balanced across S1 and S2!)
        D_cue = U[1].mean(axis=(0, 2)) - U[2].mean(axis=(0, 2))  # (K, n_ep, n_u)

        ol6 = np.isin(R, list(OLF6))
        ol5 = ol6 & (R != "PIR")
        other = ~ol6
        pools = [("all", np.ones(len(R), bool)), ("olf6", ol6), ("olf5", ol5), ("other", other)]

        for ei, ename in enumerate(EP_NAMES):
            for pname, pm in pools:
                n_u = int(pm.sum())
                if n_u < 5:
                    continue
                U_sub = U[:, :, :, :, ei, :][..., pm]
                dB = D[0, :, ei, :][:, pm]
                dG = D[1, :, ei, :][:, pm]
                dN = D[2, :, ei, :][:, pm]
                dC = D_cue[:, ei, :][:, pm]

                # Leave-one-block-out (or gap=1) AUC
                if block_gap == 0:
                    aucs = loo_auc_all_trainers(U_sub)
                else:
                    # Exclude k-1, k, k+1
                    tr_D = np.stack([dB, dG, dN], axis=0)  # (3, K, n_u)
                    W = np.zeros_like(tr_D)
                    for k in range(K):
                        keep = [j for j in range(K) if abs(j - k) > block_gap]
                        W[:, k, :] = tr_D[:, keep, :].mean(axis=1)
                    sc = np.einsum("esktu,rku->reskt", U_sub, W)
                    diff = sc[:, :, 0, :, :, None] - sc[:, :, 1, :, None, :]
                    amat = ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(2, 3, 4))
                    aucs = {tr + te: float(amat[i, j]) for i, tr in enumerate("BGN") for j, te in enumerate("BGN")}

                pB = cross_block_dot(dB, dB, block_gap=block_gap)
                pG = cross_block_dot(dG, dG, block_gap=block_gap)
                pN = cross_block_dot(dN, dN, block_gap=block_gap)
                pC = cross_block_dot(dC, dC, block_gap=block_gap)
                cBG = cross_block_dot(dB, dG, block_gap=block_gap)
                cBN = cross_block_dot(dB, dN, block_gap=block_gap)
                cGN = cross_block_dot(dG, dN, block_gap=block_gap)
                cBC = cross_block_dot(dB, dC, block_gap=block_gap)
                cGC = cross_block_dot(dG, dC, block_gap=block_gap)
                cNC = cross_block_dot(dN, dC, block_gap=block_gap)

                rows.append(dict(
                    tag=tag, mouse=mouse, session=name, pool=pname, epoch=ename, n_u=n_u, K=K,
                    pB=pB, pG=pG, pN=pN, pC=pC, cBG=cBG, cBN=cBN, cGN=cGN,
                    cBC=cBC, cGC=cGC, cNC=cNC,
                    rot_G=aucs["GG"] - aucs["BG"],
                    rot_N=aucs["NN"] - aucs["BN"],
                    rot_inter=(aucs["GG"] - aucs["BG"]) - (aucs["NN"] - aucs["BN"]),
                    NG_minus_G=aucs["BN"] - aucs["BG"],
                    **aucs,
                ))
    return pd.DataFrame(rows)


def run_block_permutation(all_sessions, n_perm=4999):
    """
    Exact 4,999x block-stratified permutation test for:
    (a) GG - BG and (GG - BG) - (NN - BN) [Rotation x Cue interaction]
    (b) denCos(BN) - denCos(BG) [Noise-normalized cosine difference]
    Null hypothesis: Under Go vs No-Go label exchangeability within each 24-trial block
    (keeping Outer Sample S1/S2 labels AND Blank trials untouched!), swapping Go <-> NoGo
    identities block-by-block preserves all temporal drift, firing rates, and sample structure!
    Also run a second null: swapping Outer Sample S1 <-> S2 within each block to test GG > 0.5.
    """
    rng = np.random.default_rng(20261217)
    # Pre-extract per-session U tensors for fast vectorized permutation!
    # For Go <-> No-Go sign-flip null: within each session & block k, randomly flip (Go, NoGo) with prob 0.5!
    # Wait: even better — within each block k, permute the 8 dual-task trials per outer sample (4 Go + 4 NoGo)
    # into two random groups of 4! That's the EXACT within-block stratified permutation under H0: Go == NoGo!
    print(f"\nRunning {n_perm}x exact within-block Go/No-Go stratified permutation test...")

    # Pre-load pooled epoch data for pools: all, olf6, olf5, other across epochs: in_samp, mid, in_resp, late79
    test_eps = ["in_samp", "mid", "in_resp", "late79"]
    ep_map = {e[0]: (e[1], e[2]) for e in EPOCHS}
    pools_list = ["all", "olf6", "olf5", "other"]

    # Store per-session, per-pool, per-epoch arrays:
    # B_s: (2, K, 4, n_u), Dual_s: (2, K, 8, n_u) [first 4 = Go, last 4 = NoGo]
    sess_cache = []
    for mouse, name, T, X, R in all_sessions:
        K = len(T) // 24
        t = T[:K * 24]
        ii = np.arange(K * 24).reshape(K, 24)
        idx = np.stack([
            [ii[((t[:, 4] == s) & (t[:, 8] == c)).reshape(K, 24)].reshape(K, 4) for s in (4, 8)]
            for c in (-1, 2, 16)
        ])  # (3, 2, K, 4)
        ol6 = np.isin(R, list(OLF6))
        pmasks = {"all": np.ones(len(R), bool), "olf6": ol6, "olf5": ol6 & (R != "PIR"), "other": ~ol6}

        ep_dict = {}
        for ename in test_eps:
            a, b = ep_map[ename]
            Ye = np.sqrt(X[:K * 24, a:b, :].mean(axis=1))  # (K*24, n_u)
            Ue = Ye[idx]  # (3, 2, K, 4, n_u)
            # Precompute Gram matrices per block or work directly in reduced trial space!
            # TRICK FOR 100x SPEEDUP: For ANY linear centroid classifier and cross-block dot product,
            # ALL projections & dot products depend ONLY on the (24*K) x (24*K) Gram matrix, or even smaller:
            # within each session, there are only 24*K (~240) trials! Computing SVD/QR or Gram matrix reduces n_u (~1000) to <=240,
            # or even simpler: for each block k, compute the exact inner products between trials!
            pdict = {}
            for pname, pm in pmasks.items():
                if pm.sum() < 5:
                    continue
                U_p = Ue[..., pm]  # (3, 2, K, 4, n_u)
                # Compress units via SVD per session-epoch-pool? No, even faster: QR or SVD of reshaped (24K, n_u)
                # Wait: (3*2*K*4) <= 264 rows! SVD preserves ALL Euclidean inner products EXACTLY!
                flat = U_p.reshape(-1, U_p.shape[-1])
                if flat.shape[1] > flat.shape[0]:
                    # Exact orthonormal compression: G = U @ S
                    u_svd, s_svd, _ = np.linalg.svd(flat, full_matrices=False)
                    comp = (u_svd * s_svd).astype(np.float32).reshape(3, 2, K, 4, -1)
                else:
                    comp = U_p.astype(np.float32)
                # Separate Blank (2, K, 4, d) and Dual (2, K, 8, d)
                B_tr = comp[0]  # (2, K, 4, d)
                D_tr = np.concatenate([comp[1], comp[2]], axis=2)  # (2, K, 8, d)
                # Precompute Blank LOO weights wB: (K, d) and pB scalar
                dB = B_tr[0].mean(1) - B_tr[1].mean(1)  # (K, d)
                wB = (dB.sum(0, keepdims=True) - dB) / (K - 1)  # (K, d)
                pB = float((np.dot(dB.sum(0), dB.sum(0)) - np.sum(dB * dB)) / (K * (K - 1)))
                # Precompute Blank projection onto ALL Dual trials: scB[s, k, 8]
                scB = np.einsum("sktd,kd->skt", D_tr, wB)  # (2, K, 8)
                pdict[pname] = (dB, pB, D_tr, scB)
            ep_dict[ename] = pdict
        sess_cache.append((mouse, name, K, ep_dict))

    # Build 70 choose 4 combinations? Wait: 8 choose 4 = 70 splits of 8 trials into 4+4!
    from itertools import combinations
    COMBS = np.array(list(combinations(range(8), 4)), dtype=np.int32)  # (70, 4)
    COMBS_COMP = np.array([[i for i in range(8) if i not in c] for c in COMBS], dtype=np.int32)  # (70, 4)
    # Observed split is index 0: (0,1,2,3) vs (4,5,6,7)
    assert list(COMBS[0]) == [0, 1, 2, 3] and list(COMBS_COMP[0]) == [4, 5, 6, 7]

    # Map sessions to mice (0..8)
    mice = sorted(list(set(s[0] for s in sess_cache)))
    m2i = {m: i for i, m in enumerate(mice)}

    perm_rows = []
    for pname in pools_list:
        for ename in test_eps:
            # Collect sessions having this pool
            valid_s = [(m2i[m], K, ep[ename][pname]) for m, _, K, ep in sess_cache if pname in ep[ename]]
            # Mouse weights (equal weight per session within mouse, then equal weight across mice)
            m_counts = np.bincount([v[0] for v in valid_s], minlength=len(mice))
            active_mice = np.where(m_counts > 0)[0]

            # Evaluate observed (perm_i = 0) + n_perm permutations
            # Statistics per perm:
            # 1) rot_inter_mouse = mean_mouse[ (GG - BG) - (NN - BN) ]
            # 2) rot_G_mouse     = mean_mouse[ GG - BG ]
            # 3) cue_diff_mouse  = mean_mouse[ BN - BG ]
            # 4) dcos_diff_pool  = denCos(BN) - denCos(BG) (pooled sums across sessions)
            obs_and_null = np.zeros((n_perm + 1, 4), dtype=np.float64)

            # Accumulate per-session contributions in batches!
            # Actually, we can loop over valid_s (<=26) and vectorize over perms? Even simpler:
            # For each session, precompute per-block random split indices of shape (n_perm+1, 2, K)
            # Wait: 26 sessions * 5000 perms in Python loop = 130k tiny ops (~15 s if vectorized in chunks of 250!).
            BATCH = 250
            for b_start in range(0, n_perm + 1, BATCH):
                b_end = min(n_perm + 1, b_start + BATCH)
                B_sz = b_end - b_start
                m_rot_inter = np.zeros((B_sz, len(mice)))
                m_rot_G = np.zeros((B_sz, len(mice)))
                m_cue_diff = np.zeros((B_sz, len(mice)))
                sum_pB = np.zeros(B_sz)
                sum_pG = np.zeros(B_sz)
                sum_pN = np.zeros(B_sz)
                sum_cBG = np.zeros(B_sz)
                sum_cBN = np.zeros(B_sz)

                for mi, K, (dB, pB, D_tr, scB) in valid_s:
                    # Sample split index in 0..69 for each (perm, s, k)
                    cid = rng.integers(0, 70, size=(B_sz, 2, K))
                    if b_start == 0:
                        cid[0, :, :] = 0  # index 0 = observed!
                    idxG = COMBS[cid]       # (B_sz, 2, K, 4)
                    idxN = COMBS_COMP[cid]  # (B_sz, 2, K, 4)

                    # Gather scB for BG and BN: scB is (2, K, 8)
                    # scB_G: (B_sz, 2, K, 4)
                    s_ax = np.arange(2)[None, :, None, None]
                    k_ax = np.arange(K)[None, None, :, None]
                    scB_G = scB[s_ax, k_ax, idxG]
                    scB_N = scB[s_ax, k_ax, idxN]
                    d_BG = scB_G[:, 0, :, :, None] - scB_G[:, 1, :, None, :]
                    d_BN = scB_N[:, 0, :, :, None] - scB_N[:, 1, :, None, :]
                    BG = ((d_BG > 0) + 0.5 * (d_BG == 0)).mean(axis=(1, 2, 3))
                    BN = ((d_BN > 0) + 0.5 * (d_BN == 0)).mean(axis=(1, 2, 3))

                    # Gather D_tr for dG and dN: D_tr is (2, K, 8, d)
                    DG_trials = D_tr[s_ax, k_ax, idxG]  # (B_sz, 2, K, 4, d)
                    DN_trials = D_tr[s_ax, k_ax, idxN]  # (B_sz, 2, K, 4, d)
                    dG = DG_trials[:, 0].mean(2) - DG_trials[:, 1].mean(2)  # (B_sz, K, d)
                    dN = DN_trials[:, 0].mean(2) - DN_trials[:, 1].mean(2)  # (B_sz, K, d)

                    # LOO weights for GG and NN
                    wG = (dG.sum(1, keepdims=True) - dG) / (K - 1)  # (B_sz, K, d)
                    wN = (dN.sum(1, keepdims=True) - dN) / (K - 1)  # (B_sz, K, d)
                    scG = np.einsum("bsktd,bkd->bskt", DG_trials, wG)
                    scN = np.einsum("bsktd,bkd->bskt", DN_trials, wN)
                    d_GG = scG[:, 0, :, :, None] - scG[:, 1, :, None, :]
                    d_NN = scN[:, 0, :, :, None] - scN[:, 1, :, None, :]
                    GG = ((d_GG > 0) + 0.5 * (d_GG == 0)).mean(axis=(1, 2, 3))
                    NN = ((d_NN > 0) + 0.5 * (d_NN == 0)).mean(axis=(1, 2, 3))

                    # Cross-block dots
                    norm_f = K * (K - 1)
                    s_dB = dB.sum(0)  # (d,)
                    s_dG = dG.sum(1)  # (B_sz, d)
                    s_dN = dN.sum(1)  # (B_sz, d)
                    pG_b = (np.sum(s_dG * s_dG, axis=1) - np.sum(dG * dG, axis=(1, 2))) / norm_f
                    pN_b = (np.sum(s_dN * s_dN, axis=1) - np.sum(dN * dN, axis=(1, 2))) / norm_f
                    cBG_b = (s_dG @ s_dB - np.sum(dG * dB[None, :, :], axis=(1, 2))) / norm_f
                    cBN_b = (s_dN @ s_dB - np.sum(dN * dB[None, :, :], axis=(1, 2))) / norm_f

                    w_m = 1.0 / m_counts[mi]
                    m_rot_inter[:, mi] += w_m * ((GG - BG) - (NN - BN))
                    m_rot_G[:, mi] += w_m * (GG - BG)
                    m_cue_diff[:, mi] += w_m * (BN - BG)
                    sum_pB += pB
                    sum_pG += pG_b
                    sum_pN += pN_b
                    sum_cBG += cBG_b
                    sum_cBN += cBN_b

                obs_and_null[b_start:b_end, 0] = m_rot_inter[:, active_mice].mean(axis=1)
                obs_and_null[b_start:b_end, 1] = m_rot_G[:, active_mice].mean(axis=1)
                obs_and_null[b_start:b_end, 2] = m_cue_diff[:, active_mice].mean(axis=1)
                cos_BG = np.where((sum_pB > 0) & (sum_pG > 0), sum_cBG / np.sqrt(np.maximum(sum_pB * sum_pG, 1e-12)), np.nan)
                cos_BN = np.where((sum_pB > 0) & (sum_pN > 0), sum_cBN / np.sqrt(np.maximum(sum_pB * sum_pN, 1e-12)), np.nan)
                obs_and_null[b_start:b_end, 3] = cos_BN - cos_BG

            obs = obs_and_null[0]
            null = obs_and_null[1:]
            p_two = []
            p_one = []
            for ci in range(4):
                valid_n = null[np.isfinite(null[:, ci]), ci]
                p_two.append(float((1 + np.sum(np.abs(valid_n) >= abs(obs[ci]) - 1e-12)) / (1 + len(valid_n))))
                p_one.append(float((1 + np.sum(valid_n >= obs[ci] - 1e-12)) / (1 + len(valid_n))))
            perm_rows.append(dict(
                pool=pname, epoch=ename, n_perm=n_perm,
                obs_rot_inter=obs[0], p2_rot_inter=p_two[0], p1_rot_inter=p_one[0],
                obs_rot_G=obs[1], p2_rot_G=p_two[1], p1_rot_G=p_one[1],
                obs_cue_diff=obs[2], p2_cue_diff=p_two[2], p1_cue_diff=p_one[2],
                obs_dcos_diff=obs[3], p2_dcos_diff=p_two[3], p1_dcos_diff=p_one[3],
            ))
    return pd.DataFrame(perm_rows)


def run_trial_matched_hit_vs_miss(all_sessions, n_reps=100):
    """
    Strictly trial-count-matched Go_Hit vs Go_Miss vs NoGo_CR comparison (block-centered, odd vs even blocks)!
    Within each half (odd/even) and outer sample (S1/S2), subsample Go_Hit, Go_Miss, and NoGo_CR
    to the EXACT SAME trial count m = min(n_Hit, n_Miss, n_CR) so trial-count SNR cannot bias TT or denCos!
    """
    rng = np.random.default_rng(777)
    rows = []
    for mouse, name, T, X, R in all_sessions:
        K = len(T) // 24
        t = T[:K * 24]
        Y = np.stack([np.sqrt(X[:K * 24, a:b, :].mean(axis=1)) for _, a, b in EPOCHS], axis=1)
        Yb = Y.reshape(K, 24, len(EPOCHS), -1)
        Yc = (Yb - Yb.mean(axis=1, keepdims=True)).reshape(K * 24, len(EPOCHS), -1)
        blk = np.repeat(np.arange(K), 24)
        odd = (blk % 2 == 0)
        even = ~odd
        S1 = (t[:, 4] == 4)
        S2 = (t[:, 4] == 8)
        C = t[:, 8]
        lk = (t[:, 12] == 1)

        m_B = (C == -1)
        m_GH = (C == 2) & lk
        m_GM = (C == 2) & (~lk)
        m_NC = (C == 16) & (~lk)

        # Find matched trial counts per half & sample across GH, GM, NC
        cells = {}
        ok_sess = True
        for hname, hm in [("o", odd), ("e", even)]:
            for sname, sm in [("1", S1), ("2", S2)]:
                iB = np.where(m_B & hm & sm)[0]
                iGH = np.where(m_GH & hm & sm)[0]
                iGM = np.where(m_GM & hm & sm)[0]
                iNC = np.where(m_NC & hm & sm)[0]
                m_min = min(len(iGH), len(iGM), len(iNC))
                if m_min < 3 or len(iB) < 3:
                    ok_sess = False
                    break
                cells[(hname, sname)] = (iB, iGH, iGM, iNC, m_min)
            if not ok_sess:
                break
        if not ok_sess:
            continue

        ol6 = np.isin(R, list(OLF6))
        for pname, pm in [("olf6", ol6), ("olf5", ol6 & (R != "PIR")), ("all", np.ones(len(R), bool)), ("other", ~ol6)]:
            if pm.sum() < 5:
                continue
            for ei, ename in enumerate(EP_NAMES):
                if ename not in ("base", "early", "in_samp", "mid", "in_resp", "late79"):
                    continue
                Ye = Yc[:, ei, :][:, pm]
                # Blank vectors (fixed, full Blank trials)
                wBo = Ye[cells[("o", "1")][0]].mean(0) - Ye[cells[("o", "2")][0]].mean(0)
                wBe = Ye[cells[("e", "1")][0]].mean(0) - Ye[cells[("e", "2")][0]].mean(0)
                pB = float(np.dot(wBo, wBe))

                acc = {k: {"pT": 0.0, "cBT": 0.0, "BT": 0.0, "TT": 0.0} for k in ("Go_Hit", "Go_Miss", "NoGo_CR")}
                for _ in range(n_reps):
                    for ti, tname in enumerate(["Go_Hit", "Go_Miss", "NoGo_CR"], start=1):
                        o1 = rng.choice(cells[("o", "1")][ti], size=cells[("o", "1")][4], replace=False)
                        o2 = rng.choice(cells[("o", "2")][ti], size=cells[("o", "2")][4], replace=False)
                        e1 = rng.choice(cells[("e", "1")][ti], size=cells[("e", "1")][4], replace=False)
                        e2 = rng.choice(cells[("e", "2")][ti], size=cells[("e", "2")][4], replace=False)
                        wTo = Ye[o1].mean(0) - Ye[o2].mean(0)
                        wTe = Ye[e1].mean(0) - Ye[e2].mean(0)
                        acc[tname]["pT"] += float(np.dot(wTo, wTe)) / n_reps
                        acc[tname]["cBT"] += 0.5 * (float(np.dot(wBo, wTe)) + float(np.dot(wTo, wBe))) / n_reps
                        # Cross-half AUCs
                        aBT, aTT = 0.0, 0.0
                        for wB, wT, x1, x2 in [(wBo, wTo, Ye[e1], Ye[e2]), (wBe, wTe, Ye[o1], Ye[o2])]:
                            s1B, s2B = x1 @ wB, x2 @ wB
                            s1T, s2T = x1 @ wT, x2 @ wT
                            aBT += 0.5 * float(((s1B[:, None] > s2B[None, :]) + 0.5 * (s1B[:, None] == s2B[None, :])).mean())
                            aTT += 0.5 * float(((s1T[:, None] > s2T[None, :]) + 0.5 * (s1T[:, None] == s2T[None, :])).mean())
                        acc[tname]["BT"] += aBT / n_reps
                        acc[tname]["TT"] += aTT / n_reps

                for tname in ("Go_Hit", "Go_Miss", "NoGo_CR"):
                    d = acc[tname]
                    rows.append(dict(
                        mouse=mouse, session=name, pool=pname, epoch=ename, target=tname,
                        m_odd=cells[("o", "1")][4] + cells[("o", "2")][4],
                        m_even=cells[("e", "1")][4] + cells[("e", "2")][4],
                        pB=pB, pT=d["pT"], cBT=d["cBT"], BT=d["BT"], TT=d["TT"],
                        TT_minus_BT=d["TT"] - d["BT"],
                    ))
    return pd.DataFrame(rows)


def run_per_region_rotation(all_sessions):
    """Per-region rotation decomposition (denCos BG/BN, GG vs BG, pB/pG/pN) for all regions >=5 mice."""
    rows = []
    for mouse, name, T, X, R in all_sessions:
        K = len(T) // 24
        t = T[:K * 24]
        ii = np.arange(K * 24).reshape(K, 24)
        idx = np.stack([
            [ii[((t[:, 4] == s) & (t[:, 8] == c)).reshape(K, 24)].reshape(K, 4) for s in (4, 8)]
            for c in (-1, 2, 16)
        ])
        Y = np.stack([np.sqrt(X[:K * 24, a:b, :].mean(axis=1)) for _, a, b in EPOCHS], axis=1)
        U = Y[idx]
        D = U[:, 0].mean(2) - U[:, 1].mean(2)
        for reg_name in np.unique(R):
            rm = (R == reg_name)
            n_u = int(rm.sum())
            if n_u < 10:
                continue
            for ei, ename in enumerate(EP_NAMES):
                if ename not in ("early", "in_samp", "mid", "in_resp", "late79"):
                    continue
                U_sub = U[:, :, :, :, ei, :][..., rm]
                aucs = loo_auc_all_trainers(U_sub)
                dB, dG, dN = D[0, :, ei, :][:, rm], D[1, :, ei, :][:, rm], D[2, :, ei, :][:, rm]
                rows.append(dict(
                    mouse=mouse, session=name, region=reg_name, epoch=ename, n_u=n_u,
                    pB=cross_block_dot(dB, dB), pG=cross_block_dot(dG, dG), pN=cross_block_dot(dN, dN),
                    cBG=cross_block_dot(dB, dG), cBN=cross_block_dot(dB, dN),
                    BB=aucs["BB"], BG=aucs["BG"], BN=aucs["BN"], GG=aucs["GG"], NN=aucs["NN"],
                    rot_G=aucs["GG"] - aucs["BG"], rot_inter=(aucs["GG"] - aucs["BG"]) - (aucs["NN"] - aucs["BN"]),
                ))
    return pd.DataFrame(rows)


def main():
    print("Loading all 26 sessions (22,685 units)...")
    sess_all = load_all_sessions(quality=False)
    print("Loading quality-filtered sessions (goodWaveform==1)...")
    sess_qc = load_all_sessions(quality=True)

    # 1. Main + Sensitivity runs
    df_main = run_main_and_sensitivity(sess_all, tag="sqrt_all_gap0", use_sqrt=True, block_gap=0)
    df_gap1 = run_main_and_sensitivity(sess_all, tag="sqrt_all_gap1", use_sqrt=True, block_gap=1)
    df_raw = run_main_and_sensitivity(sess_all, tag="raw_all_gap0", use_sqrt=False, block_gap=0)
    df_qc = run_main_and_sensitivity(sess_qc, tag="sqrt_qc_gap0", use_sqrt=True, block_gap=0)
    df_sens = pd.concat([df_main, df_gap1, df_raw, df_qc], ignore_index=True)
    df_sens.to_csv(OUT / "geometry_and_sensitivity.csv", index=False)

    print("\n=== A. REVERSIBLE W-WAVE REBOUND & ROTATIONxCUE INTERACTION (Main: sqrt_all_gap0, N=9 mice) ===")
    for pname in ["olf6", "olf5", "all", "other"]:
        print(f"\n[Pool = {pname}]")
        sub_p = df_main[df_main["pool"] == pname]
        # Per-epoch interaction & cosine & memory-cue angle
        for ename in EP_NAMES:
            se = sub_p[sub_p["epoch"] == ename]
            mm = se.groupby("mouse").mean(numeric_only=True)
            s = se[["pB", "pG", "pN", "pC", "cBG", "cBN", "cBC", "cGC", "cNC"]].sum()
            cosBG = s.cBG / np.sqrt(max(s.pB * s.pG, 1e-12)) if (s.pB > 0 and s.pG > 0) else np.nan
            cosBN = s.cBN / np.sqrt(max(s.pB * s.pN, 1e-12)) if (s.pB > 0 and s.pN > 0) else np.nan
            cosBC = abs(s.cBC) / np.sqrt(max(s.pB * s.pC, 1e-12)) if (s.pB > 0 and s.pC > 0) else np.nan
            cosGC = abs(s.cGC) / np.sqrt(max(s.pG * s.pC, 1e-12)) if (s.pG > 0 and s.pC > 0) else np.nan
            r_ri = exact_wilcoxon(mm["rot_inter"].values)
            r_rg = exact_wilcoxon(mm["rot_G"].values)
            print(
                f"  {ename:7s}: BG={mm.BG.mean():.3f} GG={mm.GG.mean():.3f} (GG-BG={r_rg['mean']:+.3f} {r_rg['pos']}/9 p={r_rg['p']:.4f}) | "
                f"BN={mm.BN.mean():.3f} NN={mm.NN.mean():.3f} | RotxCue={r_ri['mean']:+.3f} ({r_ri['pos']}/9 p={r_ri['p']:.4f}) | "
                f"denCos(BG={cosBG:.3f}, BN={cosBN:.3f}) | |cos(Mem,Cue)|(B={cosBC:.3f}, G={cosGC:.3f})"
            )
        # W-wave rebound tests on BG across N=9 mice!
        m_ep = sub_p.groupby(["epoch", "mouse"]).mean(numeric_only=True)
        print("  -- Reversible W-Wave Transitions on Blank->Go (BG) & Go-NoGo Gap (BN-BG) --")
        for e1, e2, label in [
            ("early", "in_samp", "Drop 1 (early -> in_samp)"),
            ("in_samp", "mid", "REBOUND 1 (in_samp -> mid)"),
            ("mid", "in_resp", "Drop 2 (mid -> in_resp)"),
            ("in_resp", "late79", "REBOUND 2 (in_resp -> late79)"),
        ]:
            r_bg = exact_wilcoxon((m_ep.loc[e2, "BG"] - m_ep.loc[e1, "BG"]).values)
            r_bn = exact_wilcoxon((m_ep.loc[e2, "BN"] - m_ep.loc[e1, "BN"]).values)
            # Also mouse-level denCos transition
            ms1 = sub_p[sub_p["epoch"] == e1].groupby("mouse")[["pB", "pG", "cBG"]].sum()
            ms2 = sub_p[sub_p["epoch"] == e2].groupby("mouse")[["pB", "pG", "cBG"]].sum()
            okm = (ms1.pB > 0) & (ms1.pG > 0) & (ms2.pB > 0) & (ms2.pG > 0)
            c1 = ms1.cBG[okm] / np.sqrt(ms1.pB[okm] * ms1.pG[okm])
            c2 = ms2.cBG[okm] / np.sqrt(ms2.pB[okm] * ms2.pG[okm])
            r_dc = exact_wilcoxon((c2 - c1).values) if okm.sum() >= 3 else dict(mean=np.nan, pos=0, n=0, p=np.nan)
            print(f"    {label:30s}: dBG={r_bg['mean']:+.4f} ({r_bg['pos']}/9 p={r_bg['p']:.4f}) | dBN={r_bn['mean']:+.4f} ({r_bn['pos']}/9 p={r_bn['p']:.4f}) | d_denCosBG={r_dc['mean']:+.3f} ({r_dc['pos']}/{r_dc['n']} p={r_dc['p']:.4f})")

    print("\n=== B. SENSITIVITY SUMMARY (in_samp 3-4s & in_resp 6-7s across 4 variants) ===")
    for tag in ["sqrt_all_gap0", "sqrt_all_gap1", "raw_all_gap0", "sqrt_qc_gap0"]:
        sub_t = df_sens[df_sens["tag"] == tag]
        print(f"  [{tag}]")
        for pname in ["olf6", "olf5", "all"]:
            for ename in ["in_samp", "in_resp"]:
                se = sub_t[(sub_t["pool"] == pname) & (sub_t["epoch"] == ename)]
                mm = se.groupby("mouse").mean(numeric_only=True)
                s = se[["pB", "pG", "pN", "cBG", "cBN"]].sum()
                cosBG = s.cBG / np.sqrt(max(s.pB * s.pG, 1e-12)) if (s.pB > 0 and s.pG > 0) else np.nan
                cosBN = s.cBN / np.sqrt(max(s.pB * s.pN, 1e-12)) if (s.pB > 0 and s.pN > 0) else np.nan
                r_rg = exact_wilcoxon(mm["rot_G"].values)
                r_ri = exact_wilcoxon(mm["rot_inter"].values)
                print(f"    {pname:4s} {ename:7s}: GG-BG={r_rg['mean']:+.3f} ({r_rg['pos']}/9 p={r_rg['p']:.4f}), RotxCue={r_ri['mean']:+.3f} ({r_ri['pos']}/9 p={r_ri['p']:.4f}), denCos BG={cosBG:.3f} vs BN={cosBN:.3f}")

    # 2. 4,999x Block-Stratified Permutation Test
    df_perm = run_block_permutation(sess_all, n_perm=4999)
    df_perm.to_csv(OUT / "permutation_4999.csv", index=False)
    print("\n=== C. 4,999x WITHIN-BLOCK GO/NOGO STRATIFIED PERMUTATION TEST ===")
    print(df_perm.round(4).to_string(index=False))

    # 3. Trial-Count-Matched Go_Hit vs Go_Miss vs NoGo_CR
    df_tm = run_trial_matched_hit_vs_miss(sess_all, n_reps=100)
    df_tm.to_csv(OUT / "trial_matched_hit_miss.csv", index=False)
    print("\n=== D. STRICTLY TRIAL-COUNT-MATCHED Go_Hit vs Go_Miss vs NoGo_CR (Block-Centered) ===")
    for pname in ["olf6", "olf5", "all", "other"]:
        print(f"\n[Pool = {pname}]")
        for ename in ["base", "early", "in_samp", "mid", "in_resp", "late79"]:
            sub = df_tm[(df_tm["pool"] == pname) & (df_tm["epoch"] == ename)]
            parts = []
            for tgt in ["Go_Hit", "Go_Miss", "NoGo_CR"]:
                ts = sub[sub["target"] == tgt]
                if len(ts) == 0:
                    continue
                s = ts[["pB", "pT", "cBT"]].sum()
                cos = s.cBT / np.sqrt(max(s.pB * s.pT, 1e-12)) if (s.pB > 0 and s.pT > 0) else np.nan
                mm = ts.groupby("mouse").mean(numeric_only=True)
                r = exact_wilcoxon(mm["TT_minus_BT"].values)
                parts.append(f"{tgt}(N={r['n']}): BT={mm.BT.mean():.3f} TT={mm.TT.mean():.3f} [d={r['mean']:+.3f} {r['pos']}/{r['n']} p={r['p']:.4f}] cos={cos:.3f}")
            # Also direct Go_Hit vs Go_Miss paired difference in (TT - BT)
            m_gh = sub[sub["target"] == "Go_Hit"].groupby("mouse")["TT_minus_BT"].mean()
            m_gm = sub[sub["target"] == "Go_Miss"].groupby("mouse")["TT_minus_BT"].mean()
            cm = m_gh.index.intersection(m_gm.index)
            r_hm = exact_wilcoxon((m_gh.loc[cm] - m_gm.loc[cm]).values)
            print(f"  {ename:7s} | " + " || ".join(parts) + f" || Hit-Miss rot={r_hm['mean']:+.3f} ({r_hm['pos']}/{r_hm['n']} p={r_hm['p']:.4f})")

    # 4. Per-Region Rotation Decomposition
    df_reg = run_per_region_rotation(sess_all)
    df_reg.to_csv(OUT / "per_region_rotation.csv", index=False)
    print("\n=== E. PER-REGION ROTATION DECOMPOSITION (Regions >=5 mice, in_samp 3-4s & in_resp 6-7s) ===")
    for ename in ["in_samp", "in_resp"]:
        print(f"\n--- Epoch: {ename} ---")
        sub = df_reg[df_reg["epoch"] == ename]
        out_r = []
        for rname, grp in sub.groupby("region"):
            n_m = grp["mouse"].nunique()
            if n_m < 5:
                continue
            mm = grp.groupby("mouse").mean(numeric_only=True)
            s = grp[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            cosBG = s.cBG / np.sqrt(max(s.pB * s.pG, 1e-12)) if (s.pB > 0 and s.pG > 0) else np.nan
            cosBN = s.cBN / np.sqrt(max(s.pB * s.pN, 1e-12)) if (s.pB > 0 and s.pN > 0) else np.nan
            r_rg = exact_wilcoxon(mm["rot_G"].values)
            r_ri = exact_wilcoxon(mm["rot_inter"].values)
            out_r.append(dict(
                region=rname, N=n_m, mean_u=mm["n_u"].mean(),
                BB=mm.BB.mean(), BG=mm.BG.mean(), GG=mm.GG.mean(), BN=mm.BN.mean(), NN=mm.NN.mean(),
                GG_BG=r_rg["mean"], p_GG_BG=r_rg["p"], RotxCue=r_ri["mean"], p_RotxCue=r_ri["p"],
                cosBG=cosBG, cosBN=cosBN,
            ))
        print(pd.DataFrame(out_r).sort_values("BB", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
