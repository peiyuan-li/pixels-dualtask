"""
Fig. 1 Frozen Plot Cache Builder (2026-12-18 PT, v3.2 Post-Audit)
Decouples all data aggregation, dynamic raw-record hardware counts, hypergeometric
count-matching stress checks, and exact Wilcoxon stats from matplotlib rendering.

Reads raw F:\\Dual task\\DataSum HDF5 records (for dynamic valid/all lick counts and
inner-task verification) plus frozen validation CSVs & read-only behavior.csv; writes:
  <OUT_ROOT>\\analysis_fig1_20261217\\step2_final_figures\\fig1_plot_cache.json
"""
import json
import os
import sys
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, norm, t as t_dist

DATA_ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))
SCRIPT_DIR = OUT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
import step2_rotation_validation as s2

VAL = OUT_ROOT / "validation"
BEH_REF = (OUT_ROOT / "inputs_audit" / "behavior.csv") if (OUT_ROOT / "inputs_audit" / "behavior.csv").exists() else (OUT_ROOT.parent / "DualTask_Literature_Audit_20261217_v1" / "behavior.csv")
OUT_DIR = OUT_ROOT / "analysis_fig1_20261217" / "step2_final_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (n - np.arange(n)))
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = adj
    return out


def summarize_paired(diff_vals):
    arr = np.asarray(diff_vals, dtype=float)
    r = s2.exact_wilcoxon(arr)
    n = len(arr)
    mean_v = float(np.mean(arr))
    sem_v = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    t_crit = float(t_dist.ppf(0.975, df=n - 1)) if n > 1 else float("nan")
    ci_lo = mean_v - t_crit * sem_v if n > 1 else float("nan")
    ci_hi = mean_v + t_crit * sem_v if n > 1 else float("nan")
    pos = int(np.sum(arr > 1e-12))
    neg = int(np.sum(arr < -1e-12))
    return {
        "diff": mean_v,
        "sem": sem_v,
        "ci95": [ci_lo, ci_hi],
        "n": int(n),
        "pos": pos,
        "neg": neg,
        "p": float(r["p"]),
    }


def compute_dynamic_raw_lick_and_inner_checks():
    """
    Dynamically summarize 30 kHz bit-0 trial counts (trials with >=1 lick onset) and
    total onset event counts for ALL trials and VALID outer-test trials directly from
    DataSum HDF5 files, plus direct inner-task behavioral verification (Go vs No-Go).
    """
    fs = 30000.0
    counts_rows = []
    # Aggregate dict keyed by (scope, cond, window) -> [n_trials, with_lick, total_onsets]
    agg = {}
    for scope in ("all", "valid"):
        for cond in ("Blank", "Dual"):
            for win in ("0_6s", "3_4s", "4_6s"):
                agg[(scope, cond, win)] = [0, 0, 0]

    inner_rows_26 = []
    inner_rows_23_t3 = []
    fa_cr_14_sessions_trials = {}

    for folder in sorted([p for p in (DATA_ROOT / "DataSum").iterdir() if p.is_dir()]):
        sname = folder.name
        mouse = sname[:3]
        p0 = sorted(folder.glob("*/FR_All_250ms.hdf5"))[0]
        with h5py.File(p0, "r") as f:
            tr = f["Trials"][:].T.astype("int64")

        valid_outer = np.isin(tr[:, 5], [4, 8])
        is_blank = tr[:, 8] == -1
        is_go = tr[:, 8] == 2
        is_nogo = tr[:, 8] == 16
        is_dual = is_go | is_nogo

        # Store valid-outer NoGo trials for exact hypergeometric check later
        nogo_valid = tr[valid_outer & is_nogo]
        fa_cr_14_sessions_trials[sname] = {
            "mouse": mouse,
            "paired": (nogo_valid[:, 4] != nogo_valid[:, 5]),
            "out_lick": (nogo_valid[:, 6] == 1),
            "is_fa": (nogo_valid[:, 12] == 1),
        }

        # Direct inner-task response rate (dataset col12, all 26 sessions, valid outer trials)
        go_v = tr[valid_outer & is_go]
        ng_v = tr[valid_outer & is_nogo]
        inner_rows_26.append({
            "mouse": mouse, "session": sname,
            "go_resp": float(np.mean(go_v[:, 12] == 1)),
            "nogo_resp": float(np.mean(ng_v[:, 12] == 1)),
        })

        ep = p0.parent / "events.hdf5"
        with h5py.File(ep, "r") as f:
            if "events" not in f:
                continue
            ev = f["events"][:].astype("int64")

        b0 = (ev[:, 1] & 1) == 1
        b0_on = ev[b0 & ~np.r_[False, b0[:-1]], 0]
        b4 = (ev[:, 1] & 16) == 16
        b4_on = ev[b4 & ~np.r_[False, b4[:-1]], 0]

        t3_go_resps = []
        t3_ng_resps = []

        for idx in range(len(tr)):
            t0 = int(tr[idx, 0])
            cond = "Blank" if is_blank[idx] else ("Dual" if is_dual[idx] else None)
            if cond is None:
                continue
            is_val = bool(valid_outer[idx])
            lo_06, hi_06 = t0, t0 + int(6.0 * fs)
            lo_34, hi_34 = t0 + int(3.0 * fs), t0 + int(4.0 * fs)
            lo_46, hi_46 = t0 + int(4.0 * fs), t0 + int(6.0 * fs)

            c_06 = int(np.searchsorted(b0_on, hi_06, side="left") - np.searchsorted(b0_on, lo_06, side="left"))
            c_34 = int(np.searchsorted(b0_on, hi_34, side="left") - np.searchsorted(b0_on, lo_34, side="left"))
            c_46 = int(np.searchsorted(b0_on, hi_46, side="left") - np.searchsorted(b0_on, lo_46, side="left"))

            for sc in (("all", "valid") if is_val else ("all",)):
                for win, cnt in (("0_6s", c_06), ("3_4s", c_34), ("4_6s", c_46)):
                    rec = agg[(sc, cond, win)]
                    rec[0] += 1
                    rec[1] += int(cnt > 0)
                    rec[2] += cnt

            # T3-aligned inner response verification (valid outer dual trials with unique bit4 in [5.8, 6.2 s])
            if is_val and is_dual[idx]:
                t3_lo = t0 + int(5.8 * fs)
                t3_hi = t0 + int(6.2 * fs)
                i0 = int(np.searchsorted(b4_on, t3_lo, side="left"))
                i1 = int(np.searchsorted(b4_on, t3_hi, side="left"))
                if i1 - i0 == 1:
                    t3 = int(b4_on[i0])
                    r_lo = t3 + int(1.0 * fs)
                    r_hi = t3 + int(2.0 * fs)
                    has_lick = int(np.searchsorted(b0_on, r_hi, side="left") > np.searchsorted(b0_on, r_lo, side="left"))
                    if is_go[idx]:
                        t3_go_resps.append(has_lick)
                    else:
                        t3_ng_resps.append(has_lick)

        inner_rows_23_t3.append({
            "mouse": mouse, "session": sname,
            "go_resp": float(np.mean(t3_go_resps)),
            "nogo_resp": float(np.mean(t3_ng_resps)),
        })

    for (sc, cond, win), (nt, wl, evc) in sorted(agg.items()):
        counts_rows.append({
            "trials_scope": sc, "condition": cond, "window": win,
            "n_trials": nt, "trials_with_ge1_onset": wl, "total_onset_events": evc,
        })

    # Hard assertions against independently verified hardware audit counts
    assert agg[("all", "Dual", "4_6s")] == [3510, 0, 0], f"Unexpected Dual 4-6s all: {agg[('all', 'Dual', '4_6s')]}"
    assert agg[("valid", "Dual", "4_6s")] == [3509, 0, 0], f"Unexpected Dual 4-6s valid: {agg[('valid', 'Dual', '4_6s')]}"
    assert agg[("all", "Dual", "3_4s")] == [3510, 10, 15], f"Unexpected Dual 3-4s all: {agg[('all', 'Dual', '3_4s')]}"
    assert agg[("valid", "Dual", "3_4s")] == [3509, 10, 15], f"Unexpected Dual 3-4s valid: {agg[('valid', 'Dual', '3_4s')]}"
    assert agg[("all", "Dual", "0_6s")] == [3510, 37, 83], f"Unexpected Dual 0-6s all: {agg[('all', 'Dual', '0_6s')]}"
    assert agg[("all", "Blank", "4_6s")] == [1756, 20, 61], f"Unexpected Blank 4-6s all: {agg[('all', 'Blank', '4_6s')]}"
    assert agg[("valid", "Blank", "4_6s")] == [1755, 19, 60], f"Unexpected Blank 4-6s valid: {agg[('valid', 'Blank', '4_6s')]}"

    df26 = pd.DataFrame(inner_rows_26).groupby("mouse")[["go_resp", "nogo_resp"]].mean()
    df23 = pd.DataFrame(inner_rows_23_t3).groupby("mouse")[["go_resp", "nogo_resp"]].mean()
    st26 = summarize_paired((df26["go_resp"] - df26["nogo_resp"]).values)
    st23 = summarize_paired((df23["go_resp"] - df23["nogo_resp"]).values)

    inner_verif = {
        "dataset_col12_26sess": {
            "n_mice": int(len(df26)), "n_sessions": len(inner_rows_26),
            "go_mean": float(df26["go_resp"].mean()),
            "nogo_mean": float(df26["nogo_resp"].mean()),
            **st26,
        },
        "t3_aligned_23sess": {
            "n_mice": int(len(df23)), "n_sessions": len(inner_rows_23_t3),
            "go_mean": float(df23["go_resp"].mean()),
            "nogo_mean": float(df23["nogo_resp"].mean()),
            **st23,
        },
    }
    return agg, counts_rows, inner_verif, fa_cr_14_sessions_trials


def compute_exact_hypergeom_fa_size_check(fa_sessions, raw_nogo_map):
    """
    Exact hypergeometric expectation of log-linear d' and c when downsampling NoGo_CR
    without replacement to match each session's NoGo_FA paired/unpaired trial counts.
    """
    rows = []
    for sname in sorted(fa_sessions):
        d = raw_nogo_map[sname]
        paired = d["paired"]
        lick = d["out_lick"]
        is_fa = d["is_fa"]
        is_cr = ~is_fa

        # FA counts
        n_fa_p = int(np.sum(is_fa & paired))
        n_fa_u = int(np.sum(is_fa & ~paired))
        k_fa_p = int(np.sum(is_fa & paired & lick))
        k_fa_u = int(np.sum(is_fa & ~paired & lick))
        fa_hr = (k_fa_p + 0.5) / (n_fa_p + 1.0)
        fa_far = (k_fa_u + 0.5) / (n_fa_u + 1.0)
        fa_dp = float(norm.ppf(fa_hr) - norm.ppf(fa_far))
        fa_c = float(-0.5 * (norm.ppf(fa_hr) + norm.ppf(fa_far)))

        # CR counts
        n_cr_p = int(np.sum(is_cr & paired))
        n_cr_u = int(np.sum(is_cr & ~paired))
        k_cr_p = int(np.sum(is_cr & paired & lick))
        k_cr_u = int(np.sum(is_cr & ~paired & lick))
        cr_hr = (k_cr_p + 0.5) / (n_cr_p + 1.0)
        cr_far = (k_cr_u + 0.5) / (n_cr_u + 1.0)
        cr_dp = float(norm.ppf(cr_hr) - norm.ppf(cr_far))
        cr_c = float(-0.5 * (norm.ppf(cr_hr) + norm.ppf(cr_far)))

        # Exact hypergeometric expectation of z(HR_CR) and z(FAR_CR) at FA sample sizes
        xp = np.arange(0, n_fa_p + 1)
        pp = hypergeom.pmf(xp, n_cr_p, k_cr_p, n_fa_p)
        ez_hr = float(np.sum(pp * norm.ppf((xp + 0.5) / (n_fa_p + 1.0))))

        xu = np.arange(0, n_fa_u + 1)
        pu = hypergeom.pmf(xu, n_cr_u, k_cr_u, n_fa_u)
        ez_far = float(np.sum(pu * norm.ppf((xu + 0.5) / (n_fa_u + 1.0))))

        exp_cr_dp = ez_hr - ez_far
        exp_cr_c = -0.5 * (ez_hr + ez_far)

        rows.append({
            "mouse": d["mouse"], "session": sname,
            "n_fa": n_fa_p + n_fa_u, "n_fa_paired": n_fa_p, "n_fa_unpaired": n_fa_u,
            "n_cr": n_cr_p + n_cr_u,
            "fa_dp": fa_dp, "cr_dp": cr_dp, "cr_expected_equal_n_dp": exp_cr_dp,
            "orig_diff_dp": fa_dp - cr_dp, "equal_n_diff_dp": fa_dp - exp_cr_dp,
            "fa_c": fa_c, "cr_c": cr_c, "cr_expected_equal_n_c": exp_cr_c,
            "orig_diff_c": fa_c - cr_c, "equal_n_diff_c": fa_c - exp_cr_c,
        })

    df = pd.DataFrame(rows)
    mdf = df.groupby("mouse")[["fa_dp", "cr_dp", "cr_expected_equal_n_dp", "orig_diff_dp", "equal_n_diff_dp",
                               "fa_c", "cr_c", "cr_expected_equal_n_c", "orig_diff_c", "equal_n_diff_c"]].mean()
    st_eq_dp = summarize_paired(mdf["equal_n_diff_dp"].values)
    st_eq_c = summarize_paired(mdf["equal_n_diff_c"].values)
    return {
        "n_sessions": int(len(df)),
        "n_mice": int(len(mdf)),
        "median_n_fa_per_session": float(df["n_fa"].median()),
        "mouse_means": {
            "fa_dp": float(mdf["fa_dp"].mean()),
            "cr_dp": float(mdf["cr_dp"].mean()),
            "cr_expected_equal_n_dp": float(mdf["cr_expected_equal_n_dp"].mean()),
            "orig_diff_dp": float(mdf["orig_diff_dp"].mean()),
            "equal_n_diff_dp": float(mdf["equal_n_diff_dp"].mean()),
            "fa_c": float(mdf["fa_c"].mean()),
            "cr_c": float(mdf["cr_c"].mean()),
            "cr_expected_equal_n_c": float(mdf["cr_expected_equal_n_c"].mean()),
            "orig_diff_c": float(mdf["orig_diff_c"].mean()),
            "equal_n_diff_c": float(mdf["equal_n_diff_c"].mean()),
        },
        "equal_n_dp_stats": st_eq_dp,
        "equal_n_c_stats": st_eq_c,
        "session_rows": rows,
    }


def build_cache():
    cache = {"timestamp_pt": "2026-12-18 16:30 PST", "version": "v3.2_post_audit"}

    # --- Panel b: 47-region cumulative coverage ---
    ts1 = pd.read_csv(VAL / "Table_S1_Region_Coverage.csv")
    top28 = ts1[ts1["ge_100_units"]].copy()
    rest19 = ts1[~ts1["ge_100_units"]].copy()
    cache["panel_b"] = {
        "n_mice": 9,
        "n_sessions": 26,
        "n_tracks_valid": 100,
        "n_tracks_total": 104,
        "n_units_total": int(ts1["n_units_total"].sum()),
        "n_units_qc": int(ts1["n_units_qc"].sum()),
        "n_regions_total": int(len(ts1)),
        "n_regions_ge100": int(len(top28)),
        "n_regions_ge4mice_any": int((ts1["n_mice_total"] >= 4).sum()),
        "n_regions_ge5mice_any": int((ts1["n_mice_total"] >= 5).sum()),
        "top28": top28[["region", "full_name", "is_olf6", "n_units_total", "n_units_qc",
                        "n_mice_total", "n_sessions_total"]].to_dict(orient="records"),
        "other19_summary": {
            "label": "19 regions (<100 u)",
            "n_regions": int(len(rest19)),
            "n_units_total": int(rest19["n_units_total"].sum()),
            "n_units_qc": int(rest19["n_units_qc"].sum()),
        },
    }

    # --- Panel c: 30 kHz bit-0 250 ms lick probability curves + dynamic counts + inner verification ---
    lb = pd.read_csv(VAL / "lick_bins_250ms.csv")
    lb3 = lb[lb["scheme"] == "cue_3cond_all"].copy()
    m_bin = lb3.groupby(["group", "mouse", "t_center"])["p_lick"].mean().reset_index()
    curves = {}
    for gname in ["Blank", "No-Go", "Go"]:
        sub = m_bin[m_bin["group"] == gname]
        piv = sub.pivot(index="mouse", columns="t_center", values="p_lick")
        t_vals = [float(c) for c in piv.columns]
        mean_v = piv.mean(axis=0).values.tolist()
        sem_v = (piv.std(axis=0, ddof=1) / np.sqrt(len(piv))).values.tolist()
        curves[gname] = {"t_center": t_vals, "mean": mean_v, "sem": sem_v, "n_mice": int(len(piv))}

    agg, counts_rows, inner_verif, raw_nogo_map = compute_dynamic_raw_lick_and_inner_checks()
    # Cross-check against frozen lick_events_bit0_audit.csv
    la = pd.read_csv(VAL / "lick_events_bit0_audit.csv")
    la_sum = la.groupby("label").sum(numeric_only=True)
    assert int(la_sum.loc["Dual", "n_trials"]) == agg[("all", "Dual", "4_6s")][0]
    assert int(la_sum.loc["Dual", "bit0_4_6s"]) == agg[("all", "Dual", "4_6s")][1]
    assert int(la_sum.loc["Dual", "bit0_3_4s"]) == agg[("all", "Dual", "3_4s")][1]
    assert int(la_sum.loc["Dual", "bit0_0_6s"]) == agg[("all", "Dual", "0_6s")][1]
    assert int(la_sum.loc["Blank", "n_trials"]) == agg[("all", "Blank", "4_6s")][0]
    assert int(la_sum.loc["Blank", "bit0_4_6s"]) == agg[("all", "Blank", "4_6s")][1]

    cache["panel_c"] = {
        "n_mice": 7,
        "n_sessions": 23,
        "curves": curves,
        "counts_all": {
            "dual_n": agg[("all", "Dual", "4_6s")][0],
            "dual_0_6s_trials": agg[("all", "Dual", "0_6s")][1],
            "dual_0_6s_events": agg[("all", "Dual", "0_6s")][2],
            "dual_3_4s_trials": agg[("all", "Dual", "3_4s")][1],
            "dual_3_4s_events": agg[("all", "Dual", "3_4s")][2],
            "dual_4_6s_trials": agg[("all", "Dual", "4_6s")][1],
            "dual_4_6s_events": agg[("all", "Dual", "4_6s")][2],
            "blank_n": agg[("all", "Blank", "4_6s")][0],
            "blank_4_6s_trials": agg[("all", "Blank", "4_6s")][1],
            "blank_4_6s_events": agg[("all", "Blank", "4_6s")][2],
        },
        "counts_valid_outer": {
            "dual_n": agg[("valid", "Dual", "4_6s")][0],
            "dual_0_6s_trials": agg[("valid", "Dual", "0_6s")][1],
            "dual_3_4s_trials": agg[("valid", "Dual", "3_4s")][1],
            "dual_4_6s_trials": agg[("valid", "Dual", "4_6s")][1],
            "blank_n": agg[("valid", "Blank", "4_6s")][0],
            "blank_4_6s_trials": agg[("valid", "Blank", "4_6s")][1],
        },
        "counts_table": counts_rows,
        "inner_response_verification": inner_verif,
    }

    # --- Panel d: Three-condition outer-task behavior (N=9, 26 sessions, 5,890 valid outer trials) ---
    beh = pd.read_csv(BEH_REF)
    if "mask" in beh.columns:
        beh = beh[beh["mask"] == "all"].copy()
    cmap = {-1: "Blank", 2: "Go", 16: "No-Go", "-1": "Blank", "2": "Go", "16": "No-Go",
            "Blank": "Blank", "Go": "Go", "NoGo": "No-Go", "No-Go": "No-Go"}
    beh["cond_std"] = beh["cond"].map(lambda x: cmap.get(x, cmap.get(str(x), str(x))))
    metrics_map = {"acc": "accuracy", "cr": "cr", "lick": "lick", "c": "bias", "dprime": "dp"}
    assert int(beh["n"].sum()) == 5890, f"Expected 5890 valid outer trials, got {int(beh['n'].sum())}"

    m_beh = beh.groupby(["cond_std", "mouse"])[list(metrics_map.values())].mean().reset_index()
    mice_order = sorted(m_beh["mouse"].unique().tolist())
    panel_d = {"n_mice": len(mice_order), "mice": mice_order, "n_sessions": int(beh["session"].nunique()), "metrics": {}}
    raw_ps = []
    m_keys = ["acc", "cr", "lick", "c", "dprime"]
    for mk in m_keys:
        col = metrics_map[mk]
        piv = m_beh.pivot(index="mouse", columns="cond_std", values=col).loc[mice_order, ["Blank", "No-Go", "Go"]]
        r_ng = summarize_paired((piv["No-Go"] - piv["Go"]).values)
        r_bg = summarize_paired((piv["Blank"] - piv["Go"]).values)
        r_bn = summarize_paired((piv["Blank"] - piv["No-Go"]).values)
        raw_ps.append(r_ng["p"])
        panel_d["metrics"][mk] = {
            "Blank": piv["Blank"].values.tolist(),
            "No-Go": piv["No-Go"].values.tolist(),
            "Go": piv["Go"].values.tolist(),
            "means": {k: float(piv[k].mean()) for k in ["Blank", "No-Go", "Go"]},
            "sems": {k: float(piv[k].std(ddof=1) / np.sqrt(len(piv))) for k in ["Blank", "No-Go", "Go"]},
            "NoGo_vs_Go": r_ng,
            "Blank_vs_Go": r_bg,
            "Blank_vs_NoGo": r_bn,
        }
    holm5 = holm(raw_ps)
    for mk, ph in zip(m_keys, holm5):
        panel_d["metrics"][mk]["NoGo_vs_Go"]["p_holm5"] = float(ph)
    cache["panel_d"] = panel_d

    # --- Panel e: Exploratory 2x2 outcome stratification + paired 6-mouse CR vs FA + 3-definition sensitivity ---
    b2 = pd.read_csv(VAL / "beh_2x2_audit.csv")
    b2_all = b2[b2["defn"] == "col12_all26"].copy()
    cell_rename = {"Blank": "Blank", "Go_Hit": "Go_Lick", "Go_Miss": "Go_NoLick",
                   "NoGo_CR": "NoGo_CR", "NoGo_FA": "NoGo_FA"}
    b2_all["cell_lbl"] = b2_all["cell"].map(cell_rename)
    raw_counts = b2_all.groupby("cell_lbl")["n_trials"].sum().to_dict()
    sess_counts_lick = b2_all.groupby("cell_lbl")["session"].nunique().to_dict()
    sess_counts_sdt = b2_all[b2_all["both_outer_classes"]].groupby("cell_lbl")["session"].nunique().to_dict()
    trial_counts_sdt = b2_all[b2_all["both_outer_classes"]].groupby("cell_lbl")["n_trials"].sum().to_dict()

    # Note: Go_NoLick has 26 sessions (661 trials) for out_lick, and 25 sessions (660 trials)
    # with both outer classes for SDT (M39_20201210_g0 has 1 Go_NoLick trial lacking unpaired class).
    assert sess_counts_lick["Go_NoLick"] == 26 and raw_counts["Go_NoLick"] == 661
    assert sess_counts_sdt["Go_NoLick"] == 25 and trial_counts_sdt["Go_NoLick"] == 660

    m_b2 = b2_all.groupby(["cell_lbl", "mouse"])[["out_lick", "dprime_complete", "c_complete"]].mean().reset_index()
    e1_cells = {}
    for cl in ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR", "NoGo_FA"]:
        sub = m_b2[m_b2["cell_lbl"] == cl].set_index("mouse")
        e1_cells[cl] = {
            "n_trials_raw": int(raw_counts[cl]),
            "n_sessions_lick": int(sess_counts_lick[cl]),
            "n_sessions_sdt": int(sess_counts_sdt[cl]),
            "n_trials_sdt": int(trial_counts_sdt[cl]),
            "mice": sub.index.tolist(),
            "out_lick": sub["out_lick"].values.tolist(),
            "out_lick_mean": float(sub["out_lick"].mean()),
            "out_lick_sem": float(sub["out_lick"].std(ddof=1) / np.sqrt(len(sub))),
        }

    piv_lk = m_b2.pivot(index="mouse", columns="cell_lbl", values="out_lick")
    piv_dp = m_b2.pivot(index="mouse", columns="cell_lbl", values="dprime_complete")
    piv_cr = m_b2.pivot(index="mouse", columns="cell_lbl", values="c_complete")

    # Strict common-25-session sensitivity for Go_Lick vs Go_NoLick SDT
    gnl_25_sess = set(b2_all[(b2_all["cell_lbl"] == "Go_NoLick") & (b2_all["both_outer_classes"])]["session"])
    b2_common25 = b2_all[b2_all["session"].isin(gnl_25_sess) & b2_all["cell_lbl"].isin(["Go_Lick", "Go_NoLick"])]
    m_c25 = b2_common25.groupby(["cell_lbl", "mouse"])[["dprime_complete", "c_complete"]].mean().reset_index()
    p_c25_dp = m_c25.pivot(index="mouse", columns="cell_lbl", values="dprime_complete").loc[mice_order]
    p_c25_c = m_c25.pivot(index="mouse", columns="cell_lbl", values="c_complete").loc[mice_order]
    r_gl_gn_dp_c25 = summarize_paired((p_c25_dp["Go_Lick"] - p_c25_dp["Go_NoLick"]).values)
    r_gl_gn_c_c25 = summarize_paired((p_c25_c["Go_Lick"] - p_c25_c["Go_NoLick"]).values)

    # Complete-pair NoGo_FA vs NoGo_CR (exact same 14 sessions, 6 mice; 69 FA vs 1,031 CR trials)
    fa_comp = b2_all[(b2_all["cell_lbl"] == "NoGo_FA") & (b2_all["both_outer_classes"])].copy()
    fa_sess14 = sorted(fa_comp["session"].unique().tolist())
    cr_comp = b2_all[(b2_all["cell_lbl"] == "NoGo_CR") & (b2_all["session"].isin(fa_sess14))].copy()
    assert len(fa_sess14) == 14
    assert int(fa_comp["n_trials"].sum()) == 69
    assert int(cr_comp["n_trials"].sum()) == 1031

    m_fa6 = fa_comp.groupby("mouse")[["out_lick", "dprime_complete", "c_complete"]].mean()
    m_cr6 = cr_comp.groupby("mouse")[["out_lick", "dprime_complete", "c_complete"]].mean()
    idx6 = sorted(m_fa6.index.intersection(m_cr6.index).tolist())
    assert len(idx6) == 6

    r_gl_b_lk = summarize_paired((piv_lk.loc[mice_order, "Go_Lick"] - piv_lk.loc[mice_order, "Blank"]).values)
    r_gl_gn_lk = summarize_paired((piv_lk.loc[mice_order, "Go_Lick"] - piv_lk.loc[mice_order, "Go_NoLick"]).values)
    r_gl_b_dp = summarize_paired((piv_dp.loc[mice_order, "Go_Lick"] - piv_dp.loc[mice_order, "Blank"]).values)
    r_gl_b_c = summarize_paired((piv_cr.loc[mice_order, "Go_Lick"] - piv_cr.loc[mice_order, "Blank"]).values)
    r_gl_gn_dp = summarize_paired((piv_dp.loc[mice_order, "Go_Lick"] - piv_dp.loc[mice_order, "Go_NoLick"]).values)
    r_gl_gn_c = summarize_paired((piv_cr.loc[mice_order, "Go_Lick"] - piv_cr.loc[mice_order, "Go_NoLick"]).values)
    r_fa_cr_lk6 = summarize_paired((m_fa6.loc[idx6, "out_lick"] - m_cr6.loc[idx6, "out_lick"]).values)
    r_fa_cr_dp6 = summarize_paired((m_fa6.loc[idx6, "dprime_complete"] - m_cr6.loc[idx6, "dprime_complete"]).values)
    r_fa_cr_c6 = summarize_paired((m_fa6.loc[idx6, "c_complete"] - m_cr6.loc[idx6, "c_complete"]).values)

    # Exact hypergeometric small-sample count-matching diagnostic for sparse FA d' / c
    fa_size_check = compute_exact_hypergeom_fa_size_check(fa_sess14, raw_nogo_map)

    # e2: 3-definition paired-session sensitivity (N = 7)
    psens = pd.read_csv(VAL / "fig1_beh_paired_sensitivity.csv")
    sens_dict = {}
    for defn in ["original_col12", "t3_onset_1_2s", "bit0_65_80s"]:
        sub = psens[psens["definition"] == defn]
        mm = sub.groupby("mouse")["out_lick_diff"].mean()
        st = summarize_paired(mm.values)
        sens_dict[defn] = {
            "n_sessions": int(len(sub)),
            "n_mice": int(st["n"]),
            "mice": mm.index.tolist(),
            "diffs_pp": (mm.values * 100.0).tolist(),
            "mean_pp": float(st["diff"] * 100.0),
            "sem_pp": float(st["sem"] * 100.0),
            "ci95_pp": [float(st["ci95"][0] * 100.0), float(st["ci95"][1] * 100.0)],
            "pos": int(st["pos"]),
            "neg": int(st["neg"]),
            "p": float(st["p"]),
        }

    # Explicit Go_NoLick mean c verification (+0.471798 -> +0.472)
    gnl_c_mean = float(piv_cr.loc[mice_order, "Go_NoLick"].mean())
    assert abs(gnl_c_mean - 0.47179753102581745) < 1e-10, f"Unexpected Go_NoLick c: {gnl_c_mean}"

    cache["panel_e"] = {
        "e1_cells": e1_cells,
        "paired_fa_cr_14sess": {
            "mice": idx6,
            "sessions": fa_sess14,
            "n_sessions": 14,
            "n_trials_fa": 69,
            "n_trials_cr": 1031,
            "n_trials_fa_all19": int(raw_counts["NoGo_FA"]),
            "out_lick": {
                "CR": m_cr6.loc[idx6, "out_lick"].values.tolist(),
                "FA": m_fa6.loc[idx6, "out_lick"].values.tolist(),
                "CR_mean": float(m_cr6.loc[idx6, "out_lick"].mean()),
                "CR_sem": float(m_cr6.loc[idx6, "out_lick"].std(ddof=1) / np.sqrt(6)),
                "FA_mean": float(m_fa6.loc[idx6, "out_lick"].mean()),
                "FA_sem": float(m_fa6.loc[idx6, "out_lick"].std(ddof=1) / np.sqrt(6)),
            },
            "dprime": {
                "CR": m_cr6.loc[idx6, "dprime_complete"].values.tolist(),
                "FA": m_fa6.loc[idx6, "dprime_complete"].values.tolist(),
                "CR_mean": float(m_cr6.loc[idx6, "dprime_complete"].mean()),
                "CR_sem": float(m_cr6.loc[idx6, "dprime_complete"].std(ddof=1) / np.sqrt(6)),
                "FA_mean": float(m_fa6.loc[idx6, "dprime_complete"].mean()),
                "FA_sem": float(m_fa6.loc[idx6, "dprime_complete"].std(ddof=1) / np.sqrt(6)),
            },
            "c": {
                "CR": m_cr6.loc[idx6, "c_complete"].values.tolist(),
                "FA": m_fa6.loc[idx6, "c_complete"].values.tolist(),
                "CR_mean": float(m_cr6.loc[idx6, "c_complete"].mean()),
                "CR_sem": float(m_cr6.loc[idx6, "c_complete"].std(ddof=1) / np.sqrt(6)),
                "FA_mean": float(m_fa6.loc[idx6, "c_complete"].mean()),
                "FA_sem": float(m_fa6.loc[idx6, "c_complete"].std(ddof=1) / np.sqrt(6)),
            },
            "stats": {
                "out_lick": r_fa_cr_lk6,
                "dprime": r_fa_cr_dp6,
                "c": r_fa_cr_c6,
            },
            "hypergeom_size_check": fa_size_check,
        },
        "e1_stats": {
            "Go_Lick_vs_Blank_lick": r_gl_b_lk,
            "Go_Lick_vs_Go_NoLick_lick": r_gl_gn_lk,
            "NoGo_FA_vs_CR_complete6_lick": {**r_fa_cr_lk6, "n_sessions": 14},
        },
        "e2_paired_sensitivity": sens_dict,
        "e3_sdt": {
            "mice9": mice_order,
            "mice6_fa": idx6,
            "sessions_by_cell": {cl: int(sess_counts_sdt[cl]) for cl in ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR"]},
            "trials_by_cell": {cl: int(trial_counts_sdt[cl]) for cl in ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR"]},
            "dprime": {
                cl: piv_dp.loc[mice_order, cl].values.tolist() for cl in ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR"]
            } | {
                "NoGo_FA_complete6": m_fa6.loc[idx6, "dprime_complete"].values.tolist(),
                "NoGo_CR_complete6": m_cr6.loc[idx6, "dprime_complete"].values.tolist(),
            },
            "c": {
                cl: piv_cr.loc[mice_order, cl].values.tolist() for cl in ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR"]
            } | {
                "NoGo_FA_complete6": m_fa6.loc[idx6, "c_complete"].values.tolist(),
                "NoGo_CR_complete6": m_cr6.loc[idx6, "c_complete"].values.tolist(),
            },
            "means": {
                "dprime": {cl: float(piv_dp.loc[mice_order, cl].mean()) for cl in ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR"]},
                "c": {cl: float(piv_cr.loc[mice_order, cl].mean()) for cl in ["Blank", "Go_Lick", "Go_NoLick", "NoGo_CR"]},
            },
            "stats": {
                "Go_Lick_vs_Blank_dprime": r_gl_b_dp,
                "Go_Lick_vs_Blank_c": r_gl_b_c,
                "Go_Lick_vs_Go_NoLick_dprime": r_gl_gn_dp,
                "Go_Lick_vs_Go_NoLick_c": r_gl_gn_c,
                "Go_Lick_vs_Go_NoLick_dprime_common25": r_gl_gn_dp_c25,
                "Go_Lick_vs_Go_NoLick_c_common25": r_gl_gn_c_c25,
                "NoGo_FA_vs_CR_complete6_dprime": r_fa_cr_dp6,
                "NoGo_FA_vs_CR_complete6_c": r_fa_cr_c6,
            },
        },
    }

    out_json = OUT_DIR / "fig1_plot_cache.json"
    out_json.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Saved frozen cache (v3.2): {out_json}")
    print("Inner response verification (26 sess N=9):",
          round(inner_verif["dataset_col12_26sess"]["go_mean"] * 100, 2), "% vs",
          round(inner_verif["dataset_col12_26sess"]["nogo_mean"] * 100, 2), "% p =",
          inner_verif["dataset_col12_26sess"]["p"])
    print("Inner response verification (23 sess T3 N=7):",
          round(inner_verif["t3_aligned_23sess"]["go_mean"] * 100, 2), "% vs",
          round(inner_verif["t3_aligned_23sess"]["nogo_mean"] * 100, 2), "% p =",
          inner_verif["t3_aligned_23sess"]["p"])
    print("Go_NoLick mean c (25 sess, 660 trials):", round(gnl_c_mean, 6))
    print("Paired 6-mouse CR vs FA (14 sess, 1031 vs 69):",
          f"lick {cache['panel_e']['paired_fa_cr_14sess']['out_lick']['CR_mean']*100:.2f}% -> "
          f"{cache['panel_e']['paired_fa_cr_14sess']['out_lick']['FA_mean']*100:.2f}% "
          f"(+{r_fa_cr_lk6['diff']*100:.2f} pp, p={r_fa_cr_lk6['p']})")
    print("Hypergeom count-matched FA-CR d':",
          f"orig {fa_size_check['mouse_means']['orig_diff_dp']:.4f} -> "
          f"equal-n {fa_size_check['mouse_means']['equal_n_diff_dp']:.4f} "
          f"(CR {fa_size_check['mouse_means']['cr_dp']:.4f} -> {fa_size_check['mouse_means']['cr_expected_equal_n_dp']:.4f})")


if __name__ == "__main__":
    build_cache()
