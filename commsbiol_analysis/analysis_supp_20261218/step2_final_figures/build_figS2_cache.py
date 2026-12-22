"""
Freeze Plot Cache & Source Data for Supplementary Figure 2 (Fig. S2a-c, v2 Post-Audit)
Strictly decoupled from rendering; portable via DUALTASK_OUT_ROOT.

Panels:
  a: Exploratory trial-count-matched Go_Hit / Go_Miss / NoGo_CR at Base (-3..-1 s) & In-cue (3-4 s)
     in Olf6 (13 sess) & ALL (16 sess), N = 7 mice, WITH direct cross-epoch delta (In-cue - Base)
     and audit Holm-8 across the 8 displayed within-epoch brackets.
  b: Waveform QC parity (21,516 SU_id-matched goodWaveform==1 vs 22,685 all units) across 4 pools x 6 epochs
     (BD, BN-BG, I) — descriptive metrics ONLY (r, rho, mean|Delta|, max|Delta|; no invalid correlation p).
     Exports mouse-level parity CSV directly from validation/geometry_and_sensitivity.csv.
  c: Outer-test (9-10 s & 9.0-9.5 s) Type-III 2-way ANOVA (S x T) on locked 22,685 (and 21,516 QC) units
     with explicit pooled numerators/denominators + complete 27-pair Dual vs Blank omega^2_S CSV.

Run with: <analysis-python>
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import scipy.stats as st

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", r"D:\Data\结题项目\DualTask_Final_Analysis_20261217"))
VAL = OUT_ROOT / "validation"
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
WORK.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_ROOT / "scripts"))
import prep_supp_aux as psa

MICE_9 = ["M31", "M32", "M33", "M34", "M36", "M37", "M38", "M39", "M40"]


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


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * p[idx]))
        adj[idx] = val
        prev = val
    return adj


def main():
    hm = pd.read_csv(VAL / "trial_matched_hit_miss.csv")
    qcp = pd.read_csv(VAL / "supp_qc_parity_summary.csv")
    geom = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    ano = pd.read_csv(VAL / "supp_outer_test_anova_9_10s.csv")

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    cache = {
        "meta": {
            "timestamp_pt": now_pt.strftime("%Y-%m-%d %H:%M PST"),
            "version": "v2_post_audit",
        },
        "panel_a": {},
        "panel_b": {},
        "panel_c": {},
    }

    # --- Panel a: Exploratory trial-count-matched Go_Hit / Go_Miss / NoGo_CR ---
    s2a_rows = []
    s2a_cross_rows = []
    disp_keys = []
    disp_ps = []
    for pool in ["olf6", "all"]:
        n_sess_pool = int(hm[hm.pool == pool]["session"].nunique())
        cache["panel_a"][pool] = {"n_sessions": n_sess_pool, "epochs": {}, "cue_minus_base": {}}
        piv_by_ep = {}
        for ep in ["base", "in_samp", "in_resp"]:
            sub = hm[(hm.pool == pool) & (hm.epoch == ep)]
            piv = sub.groupby(["mouse", "target"])[["BT", "TT", "TT_minus_BT"]].mean().unstack("target")
            piv_by_ep[ep] = piv
            mice_ep = sorted(piv.index.tolist())
            targets = ["Go_Hit", "Go_Miss", "NoGo_CR"]
            t_dict = {}
            for tgt in targets:
                vals = piv[("TT_minus_BT", tgt)].reindex(mice_ep)
                r0 = psa.exact_wilcoxon(vals.dropna().values, null_value=0.0)
                s0 = sub[sub.target == tgt][["pB", "pT", "cBT"]].sum()
                pcos = float(s0.cBT / np.sqrt(s0.pB * s0.pT)) if (s0.pB > 0 and s0.pT > 0) else np.nan
                t_dict[tgt] = {
                    "mice": {m: cnum(vals.loc[m]) for m in mice_ep},
                    "vs_0": pack_stat(r0),
                    "pool_denCos": cnum(pcos),
                }
                for m in mice_ep:
                    s2a_rows.append(dict(
                        pool=pool, epoch=ep, n_sessions=n_sess_pool, target=tgt, mouse=m,
                        BT=piv.loc[m, ("BT", tgt)], TT=piv.loc[m, ("TT", tgt)],
                        TT_minus_BT=piv.loc[m, ("TT_minus_BT", tgt)],
                        pool_denCos=pcos,
                    ))
            r_hm = psa.exact_wilcoxon((piv[("TT_minus_BT", "Go_Hit")] - piv[("TT_minus_BT", "Go_Miss")]).dropna().values)
            r_hc = psa.exact_wilcoxon((piv[("TT_minus_BT", "Go_Hit")] - piv[("TT_minus_BT", "NoGo_CR")]).dropna().values)
            r_mc = psa.exact_wilcoxon((piv[("TT_minus_BT", "Go_Miss")] - piv[("TT_minus_BT", "NoGo_CR")]).dropna().values)
            cache["panel_a"][pool]["epochs"][ep] = {
                "mice": mice_ep,
                "targets": t_dict,
                "Hit_minus_Miss": pack_stat(r_hm),
                "Hit_minus_CR": pack_stat(r_hc),
                "Miss_minus_CR": pack_stat(r_mc),
            }
            if ep in ("base", "in_samp"):
                disp_keys.append((pool, ep, "Hit_minus_Miss"))
                disp_ps.append(float(r_hm["p"]))
                disp_keys.append((pool, ep, "Hit_minus_CR"))
                disp_ps.append(float(r_hc["p"]))

        # Direct cross-epoch change: (In-cue 3-4 s) - (Base -3..-1 s) for TT - BT gain
        p_base = piv_by_ep["base"]["TT_minus_BT"]
        p_cue = piv_by_ep["in_samp"]["TT_minus_BT"]
        common_m = sorted(p_base.index.intersection(p_cue.index).tolist())
        for ckey, t1, t2 in [
            ("Hit_minus_Miss", "Go_Hit", "Go_Miss"),
            ("Hit_minus_CR", "Go_Hit", "NoGo_CR"),
            ("Miss_minus_CR", "Go_Miss", "NoGo_CR"),
        ]:
            d_base = (p_base[t1] - p_base[t2]).reindex(common_m)
            d_cue = (p_cue[t1] - p_cue[t2]).reindex(common_m)
            delta = d_cue - d_base
            r_del = psa.exact_wilcoxon(delta.dropna().values, null_value=0.0)
            cache["panel_a"][pool]["cue_minus_base"][ckey] = {
                "base_mean": cnum(d_base.mean()),
                "in_samp_mean": cnum(d_cue.mean()),
                "delta": pack_stat(r_del),
                "mice_delta": {m: cnum(delta.loc[m]) for m in common_m},
            }
            for m in common_m:
                s2a_cross_rows.append(dict(
                    pool=pool, n_sessions=n_sess_pool, contrast=ckey, mouse=m,
                    base_TT_minus_BT_diff=float(d_base.loc[m]),
                    in_samp_TT_minus_BT_diff=float(d_cue.loc[m]),
                    delta_in_samp_minus_base=float(delta.loc[m]),
                ))

    # Audit sensitivity: Holm across the 8 displayed within-epoch brackets
    adj8 = holm_adjust(disp_ps)
    for (pool, ep, ckey), pa in zip(disp_keys, adj8):
        cache["panel_a"][pool]["epochs"][ep][ckey]["holm_displayed_8"] = float(pa)

    pd.DataFrame(s2a_rows).to_csv(WORK / "Source_Data_FigS2_panela.csv", index=False)
    pd.DataFrame(s2a_cross_rows).to_csv(WORK / "Source_Data_FigS2_panela_cross_epoch.csv", index=False)

    # --- Panel b: Waveform QC parity (22,685 vs 21,516) across 4 pools x 6 epochs ---
    # Descriptive metrics ONLY (no invalid Pearson/Spearman p across 24 overlapping cells!)
    qcp.to_csv(WORK / "Source_Data_FigS2_panelb.csv", index=False)
    geom["BD"] = (geom["BG"] + geom["BN"]) / 2.0
    geom["BN_minus_BG"] = geom["BN"] - geom["BG"]
    g_all = geom[geom.tag == "sqrt_all_gap0"].groupby(["pool", "epoch", "mouse"])[["BD", "BN_minus_BG", "rot_G", "rot_inter"]].mean()
    g_qc = geom[geom.tag == "sqrt_qc_gap0"].groupby(["pool", "epoch", "mouse"])[["BD", "BN_minus_BG", "rot_G", "rot_inter"]].mean()

    b_mouse_rows = []
    pools_b = ["olf6", "olf5", "all", "other"]
    epochs_b = ["base", "early", "in_samp", "mid", "in_resp", "late79"]
    for pool in pools_b:
        for ep in epochs_b:
            for met in ["BD", "BN_minus_BG", "rot_G", "rot_inter"]:
                for m in MICE_9:
                    va = float(g_all.loc[(pool, ep, m), met])
                    vq = float(g_qc.loc[(pool, ep, m), met])
                    b_mouse_rows.append(dict(
                        pool=pool, epoch=ep, metric=met, mouse=m,
                        all_22685=va, qc_21516=vq, qc_minus_all=vq - va,
                    ))
    pd.DataFrame(b_mouse_rows).to_csv(WORK / "Source_Data_FigS2_panelb_mouse.csv", index=False)

    # Cross-check rebuilt mouse parity means against supp_qc_parity_summary.csv
    max_par_err = 0.0
    for _, row in qcp.iterrows():
        ea = abs(g_all.loc[(row["pool"], row["epoch"]), row["metric"]].mean() - row["all_mean"])
        eq = abs(g_qc.loc[(row["pool"], row["epoch"]), row["metric"]].mean() - row["qc_mean"])
        max_par_err = max(max_par_err, ea, eq)
    assert max_par_err < 1e-12, f"Panel b mouse parity mismatch: {max_par_err}"

    for metric in ["BD", "BN_minus_BG", "rot_inter"]:
        sub = qcp[qcp.metric == metric].copy()
        r_p = float(st.pearsonr(sub["all_mean"].values, sub["qc_mean"].values)[0])
        rho_s = float(st.spearmanr(sub["all_mean"].values, sub["qc_mean"].values)[0])
        max_abs = float(np.max(np.abs(sub["qc_minus_all"].values)))
        mean_abs = float(np.mean(np.abs(sub["qc_minus_all"].values)))
        pts = []
        for _, row in sub.iterrows():
            pts.append(dict(
                pool=row["pool"], epoch=row["epoch"],
                all_mean=float(row["all_mean"]), qc_mean=float(row["qc_mean"]),
                qc_minus_all=float(row["qc_minus_all"]), diff_p=float(row["diff_p"]),
            ))
        cache["panel_b"][metric] = {
            "n_cells": int(len(sub)),
            "pearson_r_descriptive": r_p,
            "spearman_rho_descriptive": rho_s,
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "points": pts,
        }

    # --- Panel c: Outer-test (9-10 s & 9.0-9.5 s) Type-III 2-way ANOVA ---
    # Export ALL 8 (window x condition) x 2 (subset) x 9 mice = 144 rows with explicit numerators/denominators!
    all_cfg = [
        ("Dual_all_9_10s", "test_9_10s", "Dual_all_valid", "Dual all valid\n(9–10 s)"),
        ("Dual_correct_9_10s", "test_9_10s", "Dual_correct", "Dual correct\n(9–10 s)"),
        ("Dual_correct_90_95s", "early_test_90_95s", "Dual_correct", "Early outer-test\nDual correct (9.0–9.5 s)"),
        ("Dual_all_90_95s", "early_test_90_95s", "Dual_all_valid", "Early outer-test\nDual all valid (9.0–9.5 s)"),
        ("Blank_all_9_10s", "test_9_10s", "Blank_all_valid", "Blank all valid\n(9–10 s)"),
        ("Blank_correct_9_10s", "test_9_10s", "Blank_correct", "Blank correct\n(9–10 s)"),
        ("Blank_all_90_95s", "early_test_90_95s", "Blank_all_valid", "Blank all valid\n(9.0–9.5 s)"),
        ("Blank_correct_90_95s", "early_test_90_95s", "Blank_correct", "Blank correct\n(9.0–9.5 s)"),
    ]
    bar_dict = {}
    s2c_rows = []
    for key, win, cond, label in all_cfg:
        sub_all = ano[(ano.window == win) & (ano.condition == cond) & (ano.subset == "all_22685")]
        sub_qc = ano[(ano.window == win) & (ano.condition == cond) & (ano.subset == "qc_21516")]
        tot_u = int(sub_all["n_units"].sum())
        tot_qc = int(sub_qc["n_units"].sum())
        assert tot_u == 22685 and tot_qc == 21516

        mm = sub_all.groupby("mouse")[["frac_pST_01", "frac_pT_01", "frac_pS_01", "frac_pureS_01", "mean_om2_S", "mean_om2_T", "mean_om2_ST"]].mean().reindex(MICE_9)
        r_st_s = psa.exact_wilcoxon((mm["frac_pST_01"] - mm["frac_pS_01"]).values * 100.0)
        r_st_s_ge05 = psa.exact_wilcoxon((mm["frac_pST_01"] - mm["frac_pureS_01"]).values * 100.0)

        bar_dict[key] = {
            "label": label, "window": win, "condition": cond,
            "pooled_counts_all": {
                "n_units": tot_u,
                "ST": int(sub_all["n_pST_01"].sum()),
                "T": int(sub_all["n_pT_01"].sum()),
                "S": int(sub_all["n_pS_01"].sum()),
                "S_pST_ge05": int(sub_all["n_pureS_01"].sum()),
            },
            "pooled_counts_qc": {
                "n_units": tot_qc,
                "ST": int(sub_qc["n_pST_01"].sum()),
                "T": int(sub_qc["n_pT_01"].sum()),
                "S": int(sub_qc["n_pS_01"].sum()),
                "S_pST_ge05": int(sub_qc["n_pureS_01"].sum()),
            },
            "pooled_pct_all": {
                "ST": float(sub_all["n_pST_01"].sum() / tot_u * 100.0),
                "T": float(sub_all["n_pT_01"].sum() / tot_u * 100.0),
                "S": float(sub_all["n_pS_01"].sum() / tot_u * 100.0),
                "S_pST_ge05": float(sub_all["n_pureS_01"].sum() / tot_u * 100.0),
            },
            "pooled_pct_qc": {
                "ST": float(sub_qc["n_pST_01"].sum() / tot_qc * 100.0),
                "T": float(sub_qc["n_pT_01"].sum() / tot_qc * 100.0),
                "S": float(sub_qc["n_pS_01"].sum() / tot_qc * 100.0),
                "S_pST_ge05": float(sub_qc["n_pureS_01"].sum() / tot_qc * 100.0),
            },
            "mouse_pct": {
                k: {
                    "mean": float(mm[col].mean() * 100.0),
                    "sem": float(mm[col].std(ddof=1) / np.sqrt(len(MICE_9)) * 100.0),
                    "mice": {m: float(mm.loc[m, col] * 100.0) for m in MICE_9},
                }
                for k, col in [("ST", "frac_pST_01"), ("T", "frac_pT_01"), ("S", "frac_pS_01"), ("S_pST_ge05", "frac_pureS_01")]
            },
            "mouse_ST_minus_S_pp": pack_stat(r_st_s),
            "mouse_ST_minus_S_pST_ge05_pp": pack_stat(r_st_s_ge05),
        }

        for subset_tag, sub_df in [("all_22685", sub_all), ("qc_21516", sub_qc)]:
            cnt_m = sub_df.groupby("mouse")[["n_units", "n_pST_01", "n_pT_01", "n_pS_01", "n_pureS_01"]].sum().reindex(MICE_9)
            frac_m = sub_df.groupby("mouse")[["frac_pST_01", "frac_pT_01", "frac_pS_01", "frac_pureS_01", "mean_om2_S", "mean_om2_T", "mean_om2_ST"]].mean().reindex(MICE_9)
            for m in MICE_9:
                s2c_rows.append(dict(
                    group=key, window=win, condition=cond, subset=subset_tag, mouse=m,
                    n_units=int(cnt_m.loc[m, "n_units"]),
                    n_pST_01=int(cnt_m.loc[m, "n_pST_01"]),
                    n_pT_01=int(cnt_m.loc[m, "n_pT_01"]),
                    n_pS_01=int(cnt_m.loc[m, "n_pS_01"]),
                    n_S_pST_ge05=int(cnt_m.loc[m, "n_pureS_01"]),
                    pct_pST_01=float(frac_m.loc[m, "frac_pST_01"] * 100.0),
                    pct_pT_01=float(frac_m.loc[m, "frac_pT_01"] * 100.0),
                    pct_pS_01=float(frac_m.loc[m, "frac_pS_01"] * 100.0),
                    pct_S_pST_ge05=float(frac_m.loc[m, "frac_pureS_01"] * 100.0),
                    mean_om2_S=float(frac_m.loc[m, "mean_om2_S"]),
                    mean_om2_T=float(frac_m.loc[m, "mean_om2_T"]),
                    mean_om2_ST=float(frac_m.loc[m, "mean_om2_ST"]),
                ))

    # Dual vs Blank omega^2_S comparisons (mouse-level, N = 9) + complete 27-row wide CSV
    om2_pairs = {}
    om2_rows = []
    for pkey, win, dcond, bcond, filt_tag, plab in [
        ("full_all_valid", "test_9_10s", "Dual_all_valid", "Blank_all_valid", "all_valid", "9–10 s\nAll valid"),
        ("full_correct", "test_9_10s", "Dual_correct", "Blank_correct", "correct", "9–10 s\nCorrect"),
        ("early_correct", "early_test_90_95s", "Dual_correct", "Blank_correct", "correct", "9.0–9.5 s\nCorrect"),
    ]:
        dm = ano[(ano.window == win) & (ano.condition == dcond) & (ano.subset == "all_22685")].groupby("mouse")["mean_om2_S"].mean().reindex(MICE_9)
        bm = ano[(ano.window == win) & (ano.condition == bcond) & (ano.subset == "all_22685")].groupby("mouse")["mean_om2_S"].mean().reindex(MICE_9)
        r_diff = psa.exact_wilcoxon((dm - bm).values, null_value=0.0)
        om2_pairs[pkey] = {
            "label": plab,
            "Dual": {"mean": float(dm.mean()), "sem": float(dm.std(ddof=1) / np.sqrt(len(MICE_9))), "mice": {m: float(dm.loc[m]) for m in MICE_9}},
            "Blank": {"mean": float(bm.mean()), "sem": float(bm.std(ddof=1) / np.sqrt(len(MICE_9))), "mice": {m: float(bm.loc[m]) for m in MICE_9}},
            "Dual_minus_Blank": pack_stat(r_diff),
        }
        for m in MICE_9:
            om2_rows.append(dict(
                comparison=pkey, window=win, filter=filt_tag, mouse=m,
                Dual_om2_S=float(dm.loc[m]),
                Blank_om2_S=float(bm.loc[m]),
                Dual_minus_Blank=float(dm.loc[m] - bm.loc[m]),
            ))

    cache["panel_c"] = {"bars": bar_dict, "om2_S_pairs": om2_pairs}
    pd.DataFrame(s2c_rows).to_csv(WORK / "Source_Data_FigS2_panelc.csv", index=False)
    pd.DataFrame(om2_rows).to_csv(WORK / "Source_Data_FigS2_panelc_omega_pairs.csv", index=False)

    out_json = WORK / "figS2_plot_cache.json"
    out_json.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Saved {out_json} ({out_json.stat().st_size} bytes, {cache['meta']['timestamp_pt']}) and 6 Source Data CSVs.")


if __name__ == "__main__":
    main()
