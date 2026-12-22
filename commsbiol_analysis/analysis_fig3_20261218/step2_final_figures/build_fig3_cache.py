"""
Figure 3 Frozen Plot Cache Builder (Communications Biology, v2.2 Post-Audit, 2026-12-20 PT)
Reads frozen validation CSVs only (zero hardcoding) and outputs:
  D:\\Data\\结题项目\\DualTask_Final_Analysis_20261217\\analysis_fig3_20261218\\step2_final_figures\\fig3_plot_cache.json

Sources:
  - validation/geometry_and_sensitivity.csv
  - validation/permutation_4999.csv
  - validation/fixed_early_axis_and_equalwin.csv
  - validation/multiple_testing_summary.csv
"""
import json
import os
from datetime import datetime
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from scipy import stats as st

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))
VAL = OUT_ROOT / "validation"
OUT_DIR = OUT_ROOT / "analysis_fig3_20261218" / "step2_final_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "fig3_plot_cache.json"


def exact_wilcoxon(x):
    """Exact two-sided Wilcoxon signed-rank test matching v3.1 canonical precision."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n_all = len(x)
    nz = x[np.abs(x) > 1e-12]
    m = len(nz)
    pos = int(np.sum(nz > 0))
    if m == 0:
        return {"n": n_all, "m": 0, "pos": 0, "W": 0.0, "p": 1.0}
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
    return {"n": n_all, "m": m, "pos": pos, "W": w_stat, "W_plus": w_plus, "p": float(cnt / (1 << m))}


def mean_sem_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    sem = float(sd / np.sqrt(n)) if n > 1 else 0.0
    if n > 1:
        t_crit = float(st.t.ppf(0.975, df=n - 1))
        lo, hi = mean - t_crit * sem, mean + t_crit * sem
    else:
        lo = hi = mean
    return {"n": n, "mean": mean, "sd": sd, "sem": sem, "ci95": [float(lo), float(hi)]}


def holm_adj(pvals):
    """Step-down Holm-Bonferroni adjustment."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running = 0.0
    for rank_i, orig_i in enumerate(order):
        val = min(1.0, (m - rank_i) * pvals[orig_i])
        running = max(running, val)
        adj[orig_i] = running
    return adj.tolist()


def mouse_dencos_additive(df_sub, num_col, p1_col, p2_col, mice):
    ms = df_sub.groupby("mouse", as_index=False)[[num_col, p1_col, p2_col]].sum().set_index("mouse").loc[mice]
    vals = []
    for m in mice:
        num = float(ms.loc[m, num_col])
        p1 = float(ms.loc[m, p1_col])
        p2 = float(ms.loc[m, p2_col])
        vals.append(float(num / np.sqrt(p1 * p2)) if (p1 > 0 and p2 > 0) else np.nan)
    p1_s, p2_s, num_s = float(df_sub[p1_col].sum()), float(df_sub[p2_col].sum()), float(df_sub[num_col].sum())
    pooled = float(num_s / np.sqrt(p1_s * p2_s)) if (p1_s > 0 and p2_s > 0) else np.nan
    return vals, pooled


def main():
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    p4999 = pd.read_csv(VAL / "permutation_4999.csv")
    fe = pd.read_csv(VAL / "fixed_early_axis_and_equalwin.csv")
    mt = pd.read_csv(VAL / "multiple_testing_summary.csv")

    mice = sorted(gs["mouse"].unique().tolist())
    assert len(mice) == 9

    # =========================================================================
    # Panel a: Olf6 Go (BG vs GG) & No-Go (BN vs NN) across 6 epochs
    # =========================================================================
    ep_a = ["base", "early", "in_samp", "mid", "in_resp", "late79"]
    o6_main = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"] == "olf6")].copy()
    o6_base = o6_main[o6_main["epoch"] == "base"]
    n_olf6_units = int(o6_base["n_u"].sum())
    n_olf6_blocks = int(o6_base["K"].sum())
    n_olf6_sess = int(o6_base["session"].nunique())
    assert n_olf6_units == 3521 and n_olf6_blocks == 205 and n_olf6_sess == 22

    o6_qc_base = gs[(gs["tag"] == "sqrt_qc_gap0") & (gs["pool"] == "olf6") & (gs["epoch"] == "base")]
    n_olf6_qc_units = int(o6_qc_base["n_u"].sum())
    assert n_olf6_qc_units == 3415

    mo6 = o6_main.groupby(["epoch", "mouse"], as_index=False)[["BG", "GG", "BN", "NN", "rot_G", "rot_N", "rot_inter"]].mean()

    panel_a = {
        "mice": mice,
        "n_units": n_olf6_units,
        "n_blocks": n_olf6_blocks,
        "n_sessions": n_olf6_sess,
        "epochs": ep_a,
        "per_epoch": {},
        "mouse_trajectories": {k: {m: [] for m in mice} for k in ["BG", "GG", "BN", "NN"]},
    }
    for ep in ep_a:
        sub = mo6[mo6["epoch"] == ep].set_index("mouse").loc[mice]
        for k in ["BG", "GG", "BN", "NN"]:
            for m, v in zip(mice, sub[k].to_numpy(float)):
                panel_a["mouse_trajectories"][k][m].append(float(v))
        panel_a["per_epoch"][ep] = {
            "BG": mean_sem_ci(sub["BG"].to_numpy(float)),
            "GG": mean_sem_ci(sub["GG"].to_numpy(float)),
            "BN": mean_sem_ci(sub["BN"].to_numpy(float)),
            "NN": mean_sem_ci(sub["NN"].to_numpy(float)),
            "GG_vs_05": exact_wilcoxon(sub["GG"].to_numpy(float) - 0.5),
            "NN_vs_05": exact_wilcoxon(sub["NN"].to_numpy(float) - 0.5),
            "rot_G": mean_sem_ci(sub["rot_G"].to_numpy(float)),
            "rot_G_test": exact_wilcoxon(sub["rot_G"].to_numpy(float)),
            "rot_N": mean_sem_ci(sub["rot_N"].to_numpy(float)),
            "rot_N_test": exact_wilcoxon(sub["rot_N"].to_numpy(float)),
        }

    # =========================================================================
    # Panel b1: Olf6 paired mouse Go gain (GG-BG) vs No-Go gain (NN-BN)
    # Panel b2: 4 pools x 4 epochs heatmap (I and permutation BH16 q + Holm8)
    # =========================================================================
    mt3ab = mt[mt["panel"] == "Fig3AB"].set_index("target")
    p_idx = p4999.set_index(["pool", "epoch"])

    b1_epochs = ["base", "in_samp", "in_resp"]
    panel_b1 = {"mice": mice, "epochs": b1_epochs, "per_epoch": {}}
    for ep in b1_epochs:
        sub = mo6[mo6["epoch"] == ep].set_index("mouse").loc[mice]
        rg = sub["rot_G"].to_numpy(float)
        rn = sub["rot_N"].to_numpy(float)
        ri = sub["rot_inter"].to_numpy(float)
        rec = {
            "rot_G": mean_sem_ci(rg),
            "rot_N": mean_sem_ci(rn),
            "I": mean_sem_ci(ri),
            "I_test": exact_wilcoxon(ri),
            "mouse_rot_G": [float(v) for v in rg],
            "mouse_rot_N": [float(v) for v in rn],
            "mouse_I": [float(v) for v in ri],
        }
        if ("olf6", ep) in p_idx.index:
            mr = mt3ab.loc[f"olf6_{ep}"]
            rec["perm_p2"] = float(p_idx.loc[("olf6", ep), "p2_rot_inter"])
            rec["perm_holm8"] = None if pd.isna(mr["p_holm"]) else float(mr["p_holm"])
            rec["perm_q16"] = float(mr["q_bh"])
        panel_b1["per_epoch"][ep] = rec

    pools_b2 = ["olf6", "olf5", "all", "other"]
    epochs_b2 = ["in_samp", "mid", "in_resp", "late79"]
    panel_b2 = {
        "pools": pools_b2,
        "pool_labels": ["Olf6", "Olf5\n(−PIR)", "ALL", "Other"],
        "epochs": epochs_b2,
        "epoch_labels": ["In-cue\n(3–4 s)", "Mid\n(4–6 s)", "In-resp\n(6–7 s)", "Late\n(7–9 s)"],
        "cells": {},
    }
    for pool in pools_b2:
        sub_p = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"] == pool)]
        mp = sub_p.groupby(["epoch", "mouse"], as_index=False)[["rot_inter"]].mean()
        panel_b2["cells"][pool] = {}
        for ep in epochs_b2:
            ri = mp[mp["epoch"] == ep].set_index("mouse").loc[mice]["rot_inter"].to_numpy(float)
            mr = mt3ab.loc[f"{pool}_{ep}"]
            panel_b2["cells"][pool][ep] = {
                "I": mean_sem_ci(ri),
                "mouse_test": exact_wilcoxon(ri),
                "perm_p2": float(p_idx.loc[(pool, ep), "p2_rot_inter"]),
                "perm_q16": float(mr["q_bh"]),
                "perm_holm8": None if pd.isna(mr["p_holm"]) else float(mr["p_holm"]),
            }

    # =========================================================================
    # Panel c1: Olf6 same-epoch mouse denCos (unclipped, M36 flagged at in_resp)
    # Panel c2: Same-metric comparison: Same-epoch vs Fixed early (1-3 s) Blank->Go AUC
    # =========================================================================
    ep5 = ["early", "in_samp", "mid", "in_resp", "late79"]
    panel_c1 = {"mice": mice, "epochs": ep5, "per_epoch": {}, "edges_BG_9mice": {}}
    bg_mouse_series = {}
    for ep in ep5:
        s = o6_main[o6_main["epoch"] == ep]
        m_bg, pool_bg = mouse_dencos_additive(s, "cBG", "pB", "pG", mice)
        m_bn, pool_bn = mouse_dencos_additive(s, "cBN", "pB", "pN", mice)
        bg_arr = np.array(m_bg, float)
        bn_arr = np.array(m_bn, float)
        bg_mouse_series[ep] = bg_arr
        both = np.isfinite(bg_arr) & np.isfinite(bn_arr)
        missing_bn_mice = [m for m, v in zip(mice, bn_arr) if not np.isfinite(v)]
        ms_pow = s.groupby("mouse", as_index=False)[["pB", "pG", "pN"]].sum().set_index("mouse").loc[mice]
        panel_c1["per_epoch"][ep] = {
            "mouse_BG": [None if np.isnan(v) else float(v) for v in bg_arr],
            "mouse_BN": [None if np.isnan(v) else float(v) for v in bn_arr],
            "missing_BN_mice": missing_bn_mice,
            "BG_avail": mean_sem_ci(bg_arr[np.isfinite(bg_arr)]),
            "BN_avail": mean_sem_ci(bn_arr[np.isfinite(bn_arr)]),
            "paired_common": {
                "n": int(np.sum(both)),
                "BG": mean_sem_ci(bg_arr[both]),
                "BN": mean_sem_ci(bn_arr[both]),
                "diff": mean_sem_ci(bn_arr[both] - bg_arr[both]),
                "test": exact_wilcoxon(bn_arr[both] - bg_arr[both]),
            },
            "pool_BG": pool_bg,
            "pool_BN": pool_bn,
            "power_G_over_B_pool": float(s["pG"].sum() / s["pB"].sum()),
            "power_N_over_B_pool": float(s["pN"].sum() / s["pB"].sum()),
            "power_pN_minus_pG": mean_sem_ci((ms_pow["pN"] - ms_pow["pG"]).to_numpy(float)),
            "power_pN_minus_pG_test": exact_wilcoxon((ms_pow["pN"] - ms_pow["pG"]).to_numpy(float)),
        }

    # Post-hoc 5-epoch Holm-Bonferroni sensitivity across same-epoch denCos(B,N) - denCos(B,G)
    p5_vals = [panel_c1["per_epoch"][ep]["paired_common"]["test"]["p"] for ep in ep5]
    h5_vals = holm_adj(p5_vals)
    for ep, h5 in zip(ep5, h5_vals):
        panel_c1["per_epoch"][ep]["paired_common"]["posthoc_holm5"] = float(h5)
    panel_c1["posthoc_holm5_note"] = (
        "Post-hoc step-down Holm-Bonferroni across the 5 epochs (early, in_samp, mid, in_resp, late79) "
        "applied to Olf6 paired common-mouse exact Wilcoxon p-values for denCos(B,N) - denCos(B,G)."
    )

    # 9-mouse BG 4 transitions (same-epoch)
    edge_defs = [("Drop1", "early", "in_samp"), ("Reb1", "in_samp", "mid"),
                 ("Drop2", "mid", "in_resp"), ("Reb2", "in_resp", "late79")]
    mt3c = mt[mt["panel"] == "Fig3C"].set_index("target")
    for ename, e1, e2 in edge_defs:
        dv = bg_mouse_series[e2] - bg_mouse_series[e1]
        panel_c1["edges_BG_9mice"][ename] = {
            "diff": mean_sem_ci(dv),
            "test": exact_wilcoxon(dv),
            "p_holm4": float(mt3c.loc[ename, "p_holm"]),
        }

    # Panel c2: Same-epoch vs Fixed early (1-3 s) Blank -> Go (and reference Fixed Blank -> No-Go) ROC-AUC
    fe_o6 = fe[(fe["design"] == "original") & (fe["pool"] == "olf6")].copy()
    panel_c2 = {"mice": mice, "epochs": ep5, "same_epoch": {}, "fixed_early": {},
                "fixed_edges_BG": {}, "template_diff_same_minus_fixed": {}}
    bg_same_m, bg_fix_m = {}, {}
    dc_same_m, dc_fix_m = {}, {}
    for rm_key, rm_val in [("same_epoch", "same_epoch"), ("fixed_early", "fixed_early_blank")]:
        sub_rm = fe_o6[fe_o6["ref_mode"] == rm_val]
        for ep in ep5:
            s = sub_rm[sub_rm["epoch"] == ep]
            mm = s.groupby("mouse", as_index=False)[["BG", "BN"]].mean().set_index("mouse").loc[mice]
            bg_v = mm["BG"].to_numpy(float)
            bn_v = mm["BN"].to_numpy(float)
            if rm_key == "same_epoch":
                bg_same_m[ep] = bg_v
                dc_same_m[ep] = np.array(mouse_dencos_additive(s, "cBG", "pB", "pG", mice)[0], float)
            else:
                bg_fix_m[ep] = bg_v
                dc_fix_m[ep] = np.array(mouse_dencos_additive(s, "cBG", "pB", "pG", mice)[0], float)
            panel_c2[rm_key][ep] = {
                "BG": mean_sem_ci(bg_v),
                "BN": mean_sem_ci(bn_v),
                "BN_minus_BG": mean_sem_ci(bn_v - bg_v),
                "BN_minus_BG_test": exact_wilcoxon(bn_v - bg_v),
            }

    for ename, e1, e2 in edge_defs:
        dv_fix = bg_fix_m[e2] - bg_fix_m[e1]
        panel_c2["fixed_edges_BG"][ename] = {"diff": mean_sem_ci(dv_fix), "test": exact_wilcoxon(dv_fix)}
        dv_same = bg_same_m[e2] - bg_same_m[e1]
        d_auc = dv_same - dv_fix
        d_cos = (dc_same_m[e2] - dc_same_m[e1]) - (dc_fix_m[e2] - dc_fix_m[e1])
        panel_c2["template_diff_same_minus_fixed"][ename] = {
            "BG_AUC_diff": mean_sem_ci(d_auc),
            "BG_AUC_test": exact_wilcoxon(d_auc),
            "denCos_diff": mean_sem_ci(d_cos),
            "denCos_test": exact_wilcoxon(d_cos),
            "fixed_denCos_edge_test": exact_wilcoxon(dc_fix_m[e2] - dc_fix_m[e1]),
        }

    # =========================================================================
    # Panel d: Olf6 4 sensitivity variants forest plot (I + 95% t-CI + exact Wilcoxon p)
    # =========================================================================
    variants = [
        ("sqrt_all_gap0", "Main\n(sqrt, all blocks)", n_olf6_units),
        ("sqrt_all_gap1", "Adjacent blocks\nexcluded (gap1)", n_olf6_units),
        ("raw_all_gap0",  "Raw firing rates\n(untransformed)", n_olf6_units),
        ("sqrt_qc_gap0",  "Waveform QC\n(3,415 Olf6 units)", n_olf6_qc_units),
    ]
    panel_d = {"mice": mice, "n_sessions": n_olf6_sess, "n_blocks": n_olf6_blocks, "variants": []}
    for tag, lbl, nu in variants:
        vrec = {"tag": tag, "label": lbl, "n_units": nu, "epochs": {}}
        for ep in ["in_samp", "in_resp"]:
            s = gs[(gs["tag"] == tag) & (gs["pool"] == "olf6") & (gs["epoch"] == ep)]
            mm = s.groupby("mouse", as_index=False)[["rot_inter"]].mean().set_index("mouse").loc[mice]
            ri = mm["rot_inter"].to_numpy(float)
            m_bg, pool_bg = mouse_dencos_additive(s, "cBG", "pB", "pG", mice)
            m_bn, pool_bn = mouse_dencos_additive(s, "cBN", "pB", "pN", mice)
            bg_arr, bn_arr = np.array(m_bg, float), np.array(m_bn, float)
            both = np.isfinite(bg_arr) & np.isfinite(bn_arr)
            vrec["epochs"][ep] = {
                "I": mean_sem_ci(ri),
                "I_test": exact_wilcoxon(ri),
                "pool_cos_BG": pool_bg,
                "pool_cos_BN": pool_bn,
                "mouse_cos_diff_n": int(np.sum(both)),
                "mouse_cos_diff": mean_sem_ci(bn_arr[both] - bg_arr[both]),
                "mouse_cos_diff_test": exact_wilcoxon(bn_arr[both] - bg_arr[both]),
            }
        panel_d["variants"].append(vrec)

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M %Z")
    cache = {
        "timestamp_pt": now_pt,
        "version": "v2.2_post_allfig_audit",
        "figure": "Figure 3",
        "title": "Within-condition decoding and alignment of outer-sample representations across inner-task conditions",
        "palette_scheme": "Scheme A (Nature Editorial)",
        "panel_a": panel_a,
        "panel_b1": panel_b1,
        "panel_b2": panel_b2,
        "panel_c1": panel_c1,
        "panel_c2": panel_c2,
        "panel_d": panel_d,
    }
    OUT_JSON.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Wrote frozen Fig. 3 cache: {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")
    print("  Olf6 base I:", f"{panel_b1['per_epoch']['base']['I']['mean']:+.4f}",
          "p=", panel_b1["per_epoch"]["base"]["I_test"]["p"])
    print("  Olf6 in_samp I:", f"{panel_b1['per_epoch']['in_samp']['I']['mean']:+.4f}",
          "p=", panel_b1["per_epoch"]["in_samp"]["I_test"]["p"],
          "Holm8=", panel_b1["per_epoch"]["in_samp"]["perm_holm8"])
    print("  Olf6 in_resp I:", f"{panel_b1['per_epoch']['in_resp']['I']['mean']:+.4f}",
          "p=", panel_b1["per_epoch"]["in_resp"]["I_test"]["p"],
          "Holm8=", panel_b1["per_epoch"]["in_resp"]["perm_holm8"])
    print("  c1 M36 missing at in_resp:", panel_c1["per_epoch"]["in_resp"]["missing_BN_mice"],
          "M36 BG=", panel_c1["per_epoch"]["in_resp"]["mouse_BG"][mice.index("M36")])
    print("  c2 Reb1/Reb2 BG AUC template diff p:",
          panel_c2["template_diff_same_minus_fixed"]["Reb1"]["BG_AUC_test"]["p"],
          panel_c2["template_diff_same_minus_fixed"]["Reb2"]["BG_AUC_test"]["p"])


if __name__ == "__main__":
    main()
