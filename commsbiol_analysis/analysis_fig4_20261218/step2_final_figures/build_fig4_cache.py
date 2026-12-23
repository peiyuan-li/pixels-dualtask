"""
Figure 4 Frozen Plot Cache Builder (Communications Biology, v3.2 Post-Audit Revision, 2026-12-18 PT)
Reads frozen validation CSVs, Allen AON projection matrix, and raw F:/Dual task (read-only) for
deterministic pre-match full-Olf6 held-out reference on the exact same 42 odd/even folds.

Fixes applied from independent audit (audit/Fig4_review_20261218_v1):
  1. Panel d: explicitly test ev_B_olf and ev_B_other against null_value = 0.50 (not 0.0), storing
     null_value and wilc_vs_null for every metric, and recording m (non-zero count, e.g. cue_oth m=8).
  2. Panel d: compute deterministic pre-match full-Olf6 held-out Blank AUC difference (+0.1595) on
     the exact same 21 sessions / 42 folds, plus subsample size m* summary and mean absolute diffs.
  3. Panel c: compute sensitivity checks directly from block_signal.csv + frozen AUD Allen CSV
     (allen_10x21_AUD_frozen_verified.csv; exclude_AON, exclude_PIR_AON, min10_units, min10_and_4mice,
     olf6_only, other_only, within_mean, and sparse <10-unit recording counts).
"""
import json
import os
from datetime import datetime
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import pandas as pd
from scipy import stats as st

DATA_ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))

VAL = OUT_ROOT / "validation"
AUD = (OUT_ROOT / "inputs_audit") if (OUT_ROOT / "inputs_audit").exists() else (OUT_ROOT.parent / "DualTask_Audit_20261217_v1")
ALLEN_CSV = Path(os.environ.get(
    "DUALTASK_ALLEN_CSV",
    str(OUT_ROOT / "methods" / "allen_provenance_20261219" / "allen_10x21_AUD_frozen_verified.csv"),
))
EXPECTED_ALLEN_SOURCES = ["AON", "PIR", "PAA", "TT", "AAA", "AUD", "NOT", "LAT", "RSP", "VIS"]
EXPECTED_ALLEN_TARGETS = [
    "ACA", "ACB", "AI", "AON", "AUD", "CP", "DP", "EPd", "HIP", "ILA",
    "LS", "MO", "MSC", "ORB", "PIR", "PL", "RHP", "RSP", "SS", "TT", "VIS",
]


def load_frozen_allen_aud(csv_path):
    """Load frozen 10x21 AUD Allen projection matrix with strict label & variant assertions."""
    df = pd.read_csv(csv_path)
    src_labels = df["source_acronym"].astype(str).tolist()
    targets = [str(c) for c in df.columns[1:]]
    idx_mat = df.iloc[:, 1:].to_numpy(dtype=float)
    assert src_labels == EXPECTED_ALLEN_SOURCES, f"Unexpected Allen sources (expect AUD variant): {src_labels}"
    assert targets == EXPECTED_ALLEN_TARGETS, f"Unexpected Allen targets (expect AUD variant): {targets}"
    assert idx_mat.shape == (10, 21) and np.isfinite(idx_mat).all()
    assert abs(idx_mat[0, targets.index("AON")] - 0.272963000075646) < 1e-12, "AON->AON sentinel mismatch"
    assert abs(idx_mat[src_labels.index("AUD"), targets.index("AUD")] - 0.153826466550867) < 1e-12, "AUD->AUD sentinel mismatch"
    return src_labels, targets, idx_mat
OUT_DIR = OUT_ROOT / "analysis_fig4_20261218" / "step2_final_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "fig4_plot_cache.json"

OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}
KNOWN_EMPTY_TRACKS = frozenset({
    "M33_20201111_g0/M33_20201111_g0_imec0",
    "M33_20201113_g0/M33_20201113_g0_imec0_cleaned",
    "M38_20201212_g0/M38_20201212_g0_imec2",
    "M40_20201217_g0/M40_20201217_g0_imec2",
})


def exact_wilcoxon(x, null_value=0.0):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    diff = x - float(null_value)
    n_all = len(diff)
    nz = diff[np.abs(diff) > 1e-12]
    m = len(nz)
    pos = int(np.sum(nz > 0))
    if m == 0:
        return {"null_value": float(null_value), "n": n_all, "m": 0, "pos": 0, "W": 0.0, "p": 1.0}
    ranks = st.rankdata(np.round(np.abs(nz), 12))
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    w_stat = min(w_plus, w_minus)
    tot = float(np.sum(ranks))
    obs_dev = abs(w_plus - tot / 2.0)
    cnt = 0
    for signs in product([-1, 1], repeat=m):
        s = sum(r for r, sg in zip(ranks, signs) if sg == 1)
        if abs(s - tot / 2.0) >= obs_dev - 1e-9:
            cnt += 1
    return {
        "null_value": float(null_value),
        "n": n_all,
        "m": m,
        "pos": pos,
        "W": w_stat,
        "p": float(cnt / (1 << m)),
    }


def mean_sem_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    sem = float(sd / np.sqrt(n)) if n > 1 else 0.0
    t_crit = float(st.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "sem": sem, "ci95": [mean - t_crit * sem, mean + t_crit * sem]}


def compute_full_olf6_heldout(bm_df):
    """Deterministic full-Olf6 held-out Blank/Go/NoGo AUC on the exact same 21 sessions x 2 odd/even folds."""
    target_sessions = set(bm_df["session"].unique())
    with h5py.File(DATA_ROOT / "reactived-neuron.mat", "r") as h:
        g = h["NeuronSet_all"]
        ids = g["id"][0].astype(int)
        decode = lambda ref: "".join(map(chr, h[ref][:].ravel()))
        regs = np.array([decode(a) for a in g["reg"][0]])
        refs = {}
        for grp in np.unique(ids // 10000):
            ix = np.where(ids // 10000 == grp)[0]
            refs[decode(g["path"][0, ix[0]]).replace("\\", "/")] = (ids[ix] % 10000, regs[ix])
    assert len(refs) == 100 and sum(len(u) for u, _ in refs.values()) == 22685

    datasum = DATA_ROOT / "DataSum"
    expected_tracks = {k for k in refs if k.split("/", 1)[0] in target_sessions}
    expected_units = sum(len(refs[k][0]) for k in expected_tracks)
    found_tracks = set()
    for sname in sorted(target_sessions):
        sdir = datasum / sname
        if not sdir.is_dir():
            raise FileNotFoundError(f"Expected target session directory missing: {sdir}")
        for p in sdir.glob("*/FR_All_250ms.hdf5"):
            found_tracks.add(p.parent.relative_to(datasum).as_posix())
    missing_tracks = sorted(expected_tracks - found_tracks)
    if missing_tracks:
        raise RuntimeError(
            f"Missing {len(missing_tracks)}/{len(expected_tracks)} registered track(s) in Fig. 4d target sessions: {missing_tracks[:5]}"
        )
    unexpected_tracks = sorted((found_tracks - set(refs.keys())) - KNOWN_EMPTY_TRACKS)
    if unexpected_tracks:
        raise RuntimeError(f"Unexpected unregistered track(s) in Fig. 4d target sessions: {unexpected_tracks[:5]}")

    rows = []
    loaded_tracks = 0
    loaded_units = 0
    seen_sessions = set()
    for folder in sorted(datasum.iterdir()):
        if folder.name not in target_sessions:
            continue
        seen_sessions.add(folder.name)
        trials = None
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
                tr = h["Trials"][:].T.astype(int)
                if trials is None:
                    trials = tr
                x = h["FR_All"][:][[pos[c] for c in uid]]
                # mid 4-6 s = bins 28..35 (28:36)
                units.append(x[:, 28:36].mean(axis=1, dtype=float).T)
                labels.extend(r)
                loaded_tracks += 1
                loaded_units += len(uid)
        K = len(trials) // 24
        ix = np.arange(K * 24).reshape(K, 24)
        ind = np.stack([
            [ix[(trials[ix, 4] == s) & (trials[ix, 8] == c)].reshape(K, 4) for s in (4, 8)]
            for c in (-1, 2, 16)
        ])
        U = np.sqrt(np.concatenate(units, axis=1)[ind]).astype(np.float32)  # (3, 2, K, 4, n_u)
        reg_arr = np.array(labels)
        olf_mask = np.isin(reg_arr, list(OLF6))
        for fold in (0, 1):
            cal = U[:, :, fold::2, :, :][..., olf_mask]
            ev = U[:, :, 1 - fold::2, :, :][..., olf_mask]
            w_cal = (cal[0, 0].mean(1) - cal[0, 1].mean(1)).mean(0)
            sc = np.einsum("csktu,u->cskt", ev, w_cal)
            d = sc[:, 0, :, :, None] - sc[:, 1, :, None, :]
            auc = ((d > 0) + 0.5 * (d == 0)).mean(axis=(1, 2, 3))
            rows.append({
                "mouse": folder.name[:3],
                "session": folder.name,
                "fold": fold,
                "ev_B_olf_full": float(auc[0]),
                "ev_G_olf_full": float(auc[1]),
                "ev_N_olf_full": float(auc[2]),
            })
    if seen_sessions != target_sessions or loaded_tracks != len(expected_tracks) or loaded_units != expected_units:
        raise RuntimeError(
            f"Fig. 4d subset integrity check failed: sessions={len(seen_sessions)}/{len(target_sessions)}, "
            f"tracks={loaded_tracks}/{len(expected_tracks)}, units={loaded_units}/{expected_units}."
        )
    return pd.DataFrame(rows)


def main():
    ra = pd.read_csv(VAL / "region_atlas_fdr_unified.csv")
    rr = pd.read_csv(VAL / "per_region_rotation_unified.csv")
    bm = pd.read_csv(VAL / "baseline_matched_strict.csv")
    bs = pd.read_csv(AUD / "block_signal.csv")

    # =========================================================================
    # Panel a: 27 regions (>=4 mice, >=10 units/session) mid & late79 BD
    # =========================================================================
    ra_mid = ra[ra["epoch"] == "mid"].set_index("region")
    ra_late = ra[ra["epoch"] == "late79"].set_index("region")
    regs_a = ra_mid.sort_values("BD", ascending=False).index.tolist()
    assert len(regs_a) == 27

    panel_a_rows = []
    for reg in regs_a:
        rm = ra_mid.loc[reg]
        rl = ra_late.loc[reg]
        group = "PIR" if reg == "PIR" else ("Olf6" if reg in OLF6 else "Other")
        panel_a_rows.append({
            "region": reg,
            "label": reg,  # TT defined as taenia tecta in Legend for clean y-axis typography
            "full_label": "TT (Taenia tecta)" if reg == "TT" else reg,
            "group": group,
            "N": int(rm["N"]),
            "mid_BD": float(rm["BD"]),
            "mid_pos": int(rm["pos"]),
            "mid_p": float(rm["p_raw"]),
            "mid_q54": float(rm["q_bh_54"]),
            "late_BD": float(rl["BD"]),
            "late_pos": int(rl["pos"]),
            "late_p": float(rl["p_raw"]),
            "late_q54": float(rl["q_bh_54"]),
        })

    panel_a = {
        "n_regions": 27,
        "n_tests": 54,
        "sort_key": "mid_BD_desc",
        "min_q_bh_54": float(ra["q_bh_54"].min()),
        "n_nom_mid": int((ra_mid["p_raw"] < 0.05).sum()),
        "n_nom_late": int((ra_late["p_raw"] < 0.05).sum()),
        "rows": panel_a_rows,
    }

    # =========================================================================
    # Panel b: 24 regions (>=5 mice, >=10 units/session) x 4 unified dual-metric columns
    # =========================================================================
    rr_ins = rr[rr["epoch"] == "in_samp"].set_index("region")
    rr_inr = rr[rr["epoch"] == "in_resp"].set_index("region")
    mean_I = 0.5 * (rr_ins["rot_inter"] + rr_inr["rot_inter"])
    regs_b = mean_I.sort_values(ascending=False).index.tolist()
    assert len(regs_b) == 24

    panel_b_rows = []
    for reg in regs_b:
        r1 = rr_ins.loc[reg]
        r2 = rr_inr.loc[reg]
        group = "PIR" if reg == "PIR" else ("Olf6" if reg in OLF6 else "Other")
        panel_b_rows.append({
            "region": reg,
            "label": reg,
            "full_label": "TT (Taenia tecta)" if reg == "TT" else reg,
            "group": group,
            "N": int(r1["N"]),
            "ins_rotG": float(r1["rot_G"]),
            "ins_p_rotG": float(r1["p_rot_G"]),
            "ins_q_rotG": float(r1["q_bh_48_rot_G"]),
            "ins_I": float(r1["rot_inter"]),
            "ins_p_I": float(r1["p_rot_inter"]),
            "ins_q_I": float(r1["q_bh_48_rot_inter"]),
            "inr_rotG": float(r2["rot_G"]),
            "inr_p_rotG": float(r2["p_rot_G"]),
            "inr_q_rotG": float(r2["q_bh_48_rot_G"]),
            "inr_I": float(r2["rot_inter"]),
            "inr_p_I": float(r2["p_rot_inter"]),
            "inr_q_I": float(r2["q_bh_48_rot_inter"]),
        })

    panel_b = {
        "n_regions": 24,
        "n_tests_per_metric": 48,
        "sort_key": "mean_I_desc",
        "min_q_rotG": float(rr["q_bh_48_rot_G"].min()),
        "min_q_I": float(rr["q_bh_48_rot_inter"].min()),
        "rows": panel_b_rows,
    }

    # =========================================================================
    # Panel c: 21 regions Allen AON projection density vs cross-block mid signal
    # =========================================================================
    src_labels, regs21, src_mat = load_frozen_allen_aud(ALLEN_CSV)
    aon_row = src_labels.index("AON")
    aon_dens = src_mat[aon_row]
    assert len(regs21) == 21
    aon_map = dict(zip(regs21, aon_dens))

    mid_bs = bs[(bs["epoch"] == "mid") & (bs["region"].isin(regs21))].copy()
    mid_bs["B_minus_D"] = mid_bs["B"] - mid_bs["D"]
    mid_bs["within_mean"] = 0.5 * (mid_bs["G"] + mid_bs["N"])

    n_rec_total = int(len(mid_bs))
    n_rec_lt10 = int((mid_bs["n"] < 10).sum())
    n_rec_eq1 = int((mid_bs["n"] == 1).sum())
    aon_recs = mid_bs[mid_bs["region"] == "AON"]
    aon_n_mice = int(aon_recs["mouse"].nunique())
    aon_n_sess = int(len(aon_recs))

    def aggregate_regions(df_sub, min_mice=1):
        m_reg = df_sub.groupby(["region", "mouse"], as_index=False)[["B", "D", "B_minus_D", "overlap", "within_mean"]].mean()
        nm = m_reg.groupby("region")["mouse"].nunique()
        keep = nm[nm >= min_mice].index
        m_reg = m_reg[m_reg["region"].isin(keep)]
        reg_agg = m_reg.groupby("region", as_index=False)[["B", "D", "B_minus_D", "overlap", "within_mean"]].mean().set_index("region")
        return reg_agg, nm

    reg_agg, n_mice21 = aggregate_regions(mid_bs, min_mice=1)
    n_sess21 = mid_bs.groupby("region")["session"].nunique()

    c_rows = []
    for reg, ad in zip(regs21, aon_dens):
        group = "PIR" if reg == "PIR" else ("Olf6" if reg in OLF6 else "Other")
        c_rows.append({
            "region": reg,
            "group": group,
            "n_mice": int(n_mice21.loc[reg]),
            "n_sessions": int(n_sess21.loc[reg]),
            "aon_density": float(ad),
            "log10_aon": float(np.log10(ad)),
            "B": float(reg_agg.loc[reg, "B"]),
            "D": float(reg_agg.loc[reg, "D"]),
            "B_minus_D": float(reg_agg.loc[reg, "B_minus_D"]),
            "overlap": float(reg_agg.loc[reg, "overlap"]),
            "within_mean": float(reg_agg.loc[reg, "within_mean"]),
        })

    c_corr = {}
    for col in ["B", "D", "B_minus_D", "overlap", "within_mean"]:
        vals = np.array([r[col] for r in c_rows], float)
        rho, p_sp = st.spearmanr(aon_dens, vals)
        slope, intercept = np.polyfit(np.log10(aon_dens), vals, 1)
        c_corr[col] = {
            "rho": float(rho),
            "p": float(p_sp),
            "log10_slope": float(slope),
            "log10_intercept": float(intercept),
        }

    # Sensitivity checks directly from mid_bs
    def sp_subset(df_sub, exclude=(), only=None, min_mice=1):
        agg, _ = aggregate_regions(df_sub, min_mice=min_mice)
        rlist = [r for r in regs21 if r in agg.index and r not in exclude and (only is None or r in only)]
        x = np.array([aon_map[r] for r in rlist], float)
        res = {"n": len(rlist)}
        for col in ("B", "D", "B_minus_D", "overlap", "within_mean"):
            y = agg.loc[rlist, col].to_numpy(float)
            rho, p = st.spearmanr(x, y)
            res[f"rho_{col}"] = float(rho)
            res[f"p_{col}"] = float(p)
        return res

    c_sens = {
        "all_21": sp_subset(mid_bs),
        "exclude_AON": sp_subset(mid_bs, exclude=("AON",)),
        "exclude_PIR_AON": sp_subset(mid_bs, exclude=("AON", "PIR")),
        "min10_units": sp_subset(mid_bs[mid_bs["n"] >= 10]),
        "min10_and_4mice": sp_subset(mid_bs[mid_bs["n"] >= 10], min_mice=4),
        "other_only": sp_subset(mid_bs, only=[r for r in regs21 if r not in OLF6]),
        "olf6_only": sp_subset(mid_bs, only=list(OLF6)),
    }

    # Leave-one-mouse-out sensitivity across 9 mice
    lomo = {}
    for m_drop in sorted(mid_bs["mouse"].unique()):
        lomo[f"omit_{m_drop}"] = sp_subset(mid_bs[mid_bs["mouse"] != m_drop])

    # Exploratory group-demeaned rank correlation (Olf6 vs Other, 100,000 within-group permutations)
    is_olf = np.array([r in OLF6 for r in regs21], dtype=bool)
    rx = st.rankdata(aon_dens)
    rx_c = rx.copy()
    rx_c[is_olf] -= rx_c[is_olf].mean()
    rx_c[~is_olf] -= rx_c[~is_olf].mean()
    rng_perm = np.random.default_rng(20261218)
    idx_olf = np.where(is_olf)[0]
    idx_oth = np.where(~is_olf)[0]
    group_adj = {}
    n_perm_grp = 100000
    for col in ("B", "D"):
        ry = st.rankdata(np.array([r[col] for r in c_rows], float))
        ry_c = ry.copy()
        ry_c[is_olf] -= ry_c[is_olf].mean()
        ry_c[~is_olf] -= ry_c[~is_olf].mean()
        denom = float(np.sqrt(np.sum(rx_c ** 2) * np.sum(ry_c ** 2)))
        obs_r = float(np.sum(rx_c * ry_c) / denom)
        # Vectorized within-group permutations in chunks of 10,000
        exceed = 0
        rx_olf, rx_oth = rx_c[idx_olf], rx_c[idx_oth]
        ry_olf, ry_oth = ry_c[idx_olf], ry_c[idx_oth]
        for _ in range(10):
            p_olf = np.array([rng_perm.permutation(ry_olf) for _ in range(10000)])
            p_oth = np.array([rng_perm.permutation(ry_oth) for _ in range(10000)])
            null_r = (p_olf @ rx_olf + p_oth @ rx_oth) / denom
            exceed += int(np.sum(np.abs(null_r) >= abs(obs_r) - 1e-12))
        group_adj[col] = {
            "partial_rank_corr": obs_r,
            "exploratory_p": float((exceed + 1) / (n_perm_grp + 1)),
            "n_perm": n_perm_grp,
            "seed": 20261218,
        }

    # 10-source x 2-metric (20-test) Holm sensitivity across all rows of frozen AUD CSV
    src_rows = []
    for si, slbl in enumerate(src_labels):
        xv = src_mat[si]
        for col in ("B", "D"):
            yv = np.array([r[col] for r in c_rows], float)
            rho_s, p_s = st.spearmanr(xv, yv)
            src_rows.append({"source": slbl, "condition": col, "n": len(regs21), "rho": float(rho_s), "p": float(p_s)})
    order = np.argsort([r["p"] for r in src_rows])
    m_tot = len(src_rows)
    holm_vals = np.zeros(m_tot)
    running = 0.0
    for rank_i, orig_i in enumerate(order):
        val = min(1.0, (m_tot - rank_i) * src_rows[orig_i]["p"])
        running = max(running, val)
        holm_vals[orig_i] = running
    for orig_i, hv in enumerate(holm_vals):
        src_rows[orig_i]["p_holm_20"] = float(hv)

    panel_c = {
        "n_regions": 21,
        "coverage_audit": {
            "n_records_total": n_rec_total,
            "n_records_lt10_units": n_rec_lt10,
            "n_records_eq1_unit": n_rec_eq1,
            "aon_n_mice": aon_n_mice,
            "aon_n_sessions": aon_n_sess,
        },
        "correlations": c_corr,
        "sensitivity": c_sens,
        "leave_one_mouse_out": lomo,
        "group_adjusted_rank": group_adj,
        "all_10_sources_holm20": src_rows,
        "rows": c_rows,
    }

    # =========================================================================
    # Panel d: Strict independent 2-fold baseline-AUC matching (mid 4-6 s)
    # =========================================================================
    full_df = compute_full_olf6_heldout(bm)
    bm = bm.merge(full_df, on=["mouse", "session", "fold"], how="left")
    assert bm["ev_B_olf_full"].notna().all()

    bm["B_diff"] = bm["ev_B_olf"] - bm["ev_B_other"]
    bm["full_diff"] = bm["ev_B_olf_full"] - bm["ev_B_other"]
    bm["cue_olf"] = bm["ev_N_olf"] - bm["ev_G_olf"]
    bm["cue_oth"] = bm["ev_N_other"] - bm["ev_G_other"]
    bm["inter"] = bm["cue_olf"] - bm["cue_oth"]
    bm["full_inter"] = (bm["ev_N_olf_full"] - bm["ev_G_olf_full"]) - bm["cue_oth"]

    cols_d = [
        "ev_B_olf", "ev_B_other", "ev_B_olf_full",
        "full_diff", "B_diff", "cue_olf", "cue_oth", "full_inter", "inter",
    ]
    bm_sess = bm.groupby(["mouse", "session"], as_index=False)[cols_d].mean()
    bm_mouse = bm_sess.groupby("mouse", as_index=False)[cols_d].mean().sort_values("mouse")
    mice_d = bm_mouse["mouse"].tolist()
    assert len(bm) == 42 and len(bm_sess) == 21 and len(mice_d) == 9

    null_map = {
        "ev_B_olf": 0.5,
        "ev_B_other": 0.5,
        "ev_B_olf_full": 0.5,
        "full_diff": 0.0,
        "B_diff": 0.0,
        "cue_olf": 0.0,
        "cue_oth": 0.0,
        "full_inter": 0.0,
        "inter": 0.0,
    }

    panel_d = {
        "mice": mice_d,
        "n_paired_sessions": 21,
        "n_folds": 42,
        "subsample_audit": {
            "median_m_star": float(bm["n_olf_matched"].median()),
            "min_m_star": int(bm["n_olf_matched"].min()),
            "max_m_star": int(bm["n_olf_matched"].max()),
            "n_folds_m_star_eq1": int((bm["n_olf_matched"] == 1).sum()),
            "mean_abs_B_diff_mouse": float(np.mean(np.abs(bm_mouse["B_diff"].to_numpy(float)))),
            "mean_abs_B_diff_fold": float(np.mean(np.abs(bm["B_diff"].to_numpy(float)))),
        },
        "metrics": {},
        "mouse_values": {
            col: [float(v) for v in bm_mouse[col].to_numpy(float)]
            for col in cols_d
        },
    }
    for col in cols_d:
        arr = bm_mouse[col].to_numpy(float)
        nv = null_map[col]
        panel_d["metrics"][col] = {
            "null_value": nv,
            "summary": mean_sem_ci(arr),
            "wilc_vs_null": exact_wilcoxon(arr, null_value=nv),
        }

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M %Z")
    cache = {
        "timestamp_pt": now_pt,
        "version": "v3.3_post_round2_audit",
        "figure": "Figure 4",
        "title": "Regional variation in odor coding and its association with olfactory projections",
        "palette_scheme": "Scheme A (Nature Editorial)",
        "panel_a": panel_a,
        "panel_b": panel_b,
        "panel_c": panel_c,
        "panel_d": panel_d,
    }
    OUT_JSON.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Wrote frozen Fig. 4 v3.2 cache: {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) at {now_pt}")
    print("  4a: 27 regions, min q54 =", f"{panel_a['min_q_bh_54']:.5f}")
    print("  4b: 24 regions, min q(rotG/I) =", f"{panel_b['min_q_rotG']:.5f} / {panel_b['min_q_I']:.5f}")
    print("  4c: 21 regions, Blank rho =", f"{panel_c['correlations']['B']['rho']:+.4f}",
          "Dual rho =", f"{panel_c['correlations']['D']['rho']:+.4f}",
          "| excl. AON Dual rho =", f"{panel_c['sensitivity']['exclude_AON']['rho_D']:+.4f}",
          f"(p={panel_c['sensitivity']['exclude_AON']['p_D']:.5f})")
    print("  4d: pre-match full_diff =", f"{panel_d['metrics']['full_diff']['summary']['mean']:+.5f}",
          f"(p={panel_d['metrics']['full_diff']['wilc_vs_null']['p']:.5f})",
          "| matched B_diff =", f"{panel_d['metrics']['B_diff']['summary']['mean']:+.5f}",
          f"(p={panel_d['metrics']['B_diff']['wilc_vs_null']['p']:.5f})",
          "| inter =", f"{panel_d['metrics']['inter']['summary']['mean']:+.5f}",
          f"95% CI {panel_d['metrics']['inter']['summary']['ci95']}",
          f"(p={panel_d['metrics']['inter']['wilc_vs_null']['p']:.5f})")
    print("  4d null check: ev_B_olf vs 0.5 ->", panel_d["metrics"]["ev_B_olf"]["wilc_vs_null"],
          "| cue_oth vs 0.0 ->", panel_d["metrics"]["cue_oth"]["wilc_vs_null"])


if __name__ == "__main__":
    main()
