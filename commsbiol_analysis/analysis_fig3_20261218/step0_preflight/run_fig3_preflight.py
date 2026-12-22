"""
Figure 3 Step 0/1 Preflight Manifest & Exact Statistical Verification (v3.1, 2026-12-18 PT)
Outputs:
  - analysis_fig3_20261218/step0_preflight/Session_Manifest_Fig3_20261218.csv
  - analysis_fig3_20261218/step0_preflight/step0_preflight_summary.json
"""
import json
from itertools import product
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as st

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))
VAL = OUT_ROOT / "validation"
OUT_DIR = OUT_ROOT / "analysis_fig3_20261218" / "step0_preflight"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def exact_wilcoxon(x):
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
    return {"n": n_all, "m": m, "pos": pos, "W": w_stat, "p": float(cnt / (1 << m))}


def mouse_dencos(df_sub, num_col, p1_col, p2_col):
    """Per-mouse and session-pooled denoised cosine using additive neuron-space inner products."""
    ms = df_sub.groupby("mouse", as_index=False)[[num_col, p1_col, p2_col]].sum()
    out = {}
    for r in ms.itertuples(index=False):
        num = getattr(r, num_col)
        p1 = getattr(r, p1_col)
        p2 = getattr(r, p2_col)
        if p1 > 0 and p2 > 0:
            out[r.mouse] = float(num / np.sqrt(p1 * p2))
        else:
            out[r.mouse] = np.nan
    # Session-pooled (neuron-additive) ratio across all sessions
    p1_s = float(df_sub[p1_col].sum())
    p2_s = float(df_sub[p2_col].sum())
    num_s = float(df_sub[num_col].sum())
    pooled = float(num_s / np.sqrt(p1_s * p2_s)) if (p1_s > 0 and p2_s > 0) else np.nan
    return out, pooled


def main():
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    p4999 = pd.read_csv(VAL / "permutation_4999.csv")
    fe = pd.read_csv(VAL / "fixed_early_axis_and_equalwin.csv")
    mt = pd.read_csv(VAL / "multiple_testing_summary.csv")

    # Session Manifest for Fig. 3 (main sqrt_all_gap0 + QC unit counts)
    base_main = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["epoch"] == "base")]
    base_qc = gs[(gs["tag"] == "sqrt_qc_gap0") & (gs["epoch"] == "base") & (gs["pool"] == "all")][
        ["session", "n_u"]
    ].rename(columns={"n_u": "n_u_all_qc"})
    piv = base_main.pivot(index=["mouse", "session", "K"], columns="pool", values="n_u").reset_index()
    piv = piv.rename(columns={"all": "n_u_all", "olf6": "n_u_olf6", "olf5": "n_u_olf5", "other": "n_u_other"})
    manifest = piv.merge(base_qc, on="session", how="left").sort_values(["mouse", "session"])
    manifest["has_olf6"] = manifest["n_u_olf6"].notna()
    manifest["has_olf5"] = manifest["n_u_olf5"].notna()
    manifest.to_csv(OUT_DIR / "Session_Manifest_Fig3_20261218.csv", index=False)

    # Check Panel a/b stats across 4 pools x 5 epochs (base + 4 task epochs)
    mt3ab = mt[mt["panel"] == "Fig3AB"].set_index("target")
    p_idx = p4999.set_index(["pool", "epoch"])
    ab_summary = {}
    for pool in ["olf6", "olf5", "all", "other"]:
        ab_summary[pool] = {}
        sub_p = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"] == pool)]
        mp = sub_p.groupby(["epoch", "mouse"], as_index=False)[["BB", "BG", "BN", "GG", "NN", "rot_G", "rot_N", "rot_inter"]].mean()
        for ep in ["base", "early", "in_samp", "mid", "in_resp", "late79", "late89"]:
            s = mp[mp["epoch"] == ep]
            rec = {
                "BG": float(s["BG"].mean()),
                "GG": float(s["GG"].mean()),
                "BN": float(s["BN"].mean()),
                "NN": float(s["NN"].mean()),
                "rot_G": float(s["rot_G"].mean()),
                "rot_G_wilc": exact_wilcoxon(s["rot_G"].to_numpy()),
                "GG_gt_05_wilc": exact_wilcoxon(s["GG"].to_numpy() - 0.5),
                "rot_inter": float(s["rot_inter"].mean()),
                "rot_inter_wilc": exact_wilcoxon(s["rot_inter"].to_numpy()),
            }
            if (pool, ep) in p_idx.index:
                pr = p_idx.loc[(pool, ep)]
                mr = mt3ab.loc[f"{pool}_{ep}"]
                rec["perm_p2"] = float(pr["p2_rot_inter"])
                rec["perm_q16"] = float(mr["q_bh"])
                rec["perm_holm8"] = None if pd.isna(mr["p_holm"]) else float(mr["p_holm"])
            ab_summary[pool][ep] = rec

    # Panel c: Olf6 same-epoch denCos + signal power + fixed_early template control
    c_summary = {"same_epoch": {}, "fixed_early": {}}
    ep5 = ["early", "in_samp", "mid", "in_resp", "late79"]
    sub_o6 = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"] == "olf6")]
    for ep in ep5:
        s = sub_o6[sub_o6["epoch"] == ep]
        m_bg, pool_bg = mouse_dencos(s, "cBG", "pB", "pG")
        m_bn, pool_bn = mouse_dencos(s, "cBN", "pB", "pN")
        mice = sorted(m_bg.keys())
        arr_bg = np.array([m_bg[m] for m in mice], float)
        arr_bn = np.array([m_bn[m] for m in mice], float)
        both = np.isfinite(arr_bg) & np.isfinite(arr_bn)
        mm_pow = s.groupby("mouse", as_index=False)[["pB", "pG", "pN"]].sum()
        c_summary["same_epoch"][ep] = {
            "pool_BG": pool_bg,
            "pool_BN": pool_bn,
            "mouse_BG_avail": {"n": int(np.sum(np.isfinite(arr_bg))), "mean": float(np.nanmean(arr_bg)),
                               "min": float(np.nanmin(arr_bg)), "max": float(np.nanmax(arr_bg))},
            "mouse_BN_avail": {"n": int(np.sum(np.isfinite(arr_bn))), "mean": float(np.nanmean(arr_bn))},
            "paired_common": {
                "n": int(np.sum(both)),
                "BG_mean": float(np.mean(arr_bg[both])),
                "BN_mean": float(np.mean(arr_bn[both])),
                "diff_mean": float(np.mean(arr_bn[both] - arr_bg[both])),
                "wilc": exact_wilcoxon(arr_bn[both] - arr_bg[both]),
            },
            "power": {
                "pB_mean": float(mm_pow["pB"].mean()),
                "pG_mean": float(mm_pow["pG"].mean()),
                "pN_mean": float(mm_pow["pN"].mean()),
                "G_over_B_pool": float(s["pG"].sum() / s["pB"].sum()),
                "N_over_B_pool": float(s["pN"].sum() / s["pB"].sum()),
                "pN_minus_pG": float((mm_pow["pN"] - mm_pow["pG"]).mean()),
                "pN_minus_pG_wilc": exact_wilcoxon((mm_pow["pN"] - mm_pow["pG"]).to_numpy()),
            },
        }

    # Fixed early 1-3 s Blank template control from fixed_early_axis_and_equalwin.csv
    fe_o6 = fe[(fe["design"] == "original") & (fe["ref_mode"] == "fixed_early_blank") & (fe["pool"] == "olf6")]
    fe_mouse_bg = {}
    for ep in ep5:
        s = fe_o6[fe_o6["epoch"] == ep]
        mm = s.groupby("mouse", as_index=False)[["BG", "BN"]].mean()
        fe_mouse_bg[ep] = mm.set_index("mouse")["BG"]
        diff_fe = (mm["BN"] - mm["BG"]).to_numpy(float)
        c_summary["fixed_early"][ep] = {
            "BG_mean": float(mm["BG"].mean()),
            "BN_mean": float(mm["BN"].mean()),
            "BN_minus_BG": float(diff_fe.mean()),
            "BN_minus_BG_wilc": exact_wilcoxon(diff_fe),
        }
    edges = [("Drop1", "early", "in_samp"), ("Reb1", "in_samp", "mid"),
             ("Drop2", "mid", "in_resp"), ("Reb2", "in_resp", "late79")]
    c_summary["fixed_early_edges_BG"] = {}
    for ename, e1, e2 in edges:
        d = (fe_mouse_bg[e2] - fe_mouse_bg[e1]).to_numpy(float)
        c_summary["fixed_early_edges_BG"][ename] = {"mean": float(d.mean()), "wilc": exact_wilcoxon(d)}

    # Panel d: 4 sensitivity variants on Olf6 & ALL (in_samp, in_resp)
    d_summary = {}
    for tag in ["sqrt_all_gap0", "sqrt_all_gap1", "raw_all_gap0", "sqrt_qc_gap0"]:
        d_summary[tag] = {}
        for pool in ["olf6", "all"]:
            d_summary[tag][pool] = {}
            for ep in ["in_samp", "in_resp"]:
                s = gs[(gs["tag"] == tag) & (gs["pool"] == pool) & (gs["epoch"] == ep)]
                mm = s.groupby("mouse", as_index=False)[["rot_inter", "rot_G"]].mean()
                m_bg, pool_bg = mouse_dencos(s, "cBG", "pB", "pG")
                m_bn, pool_bn = mouse_dencos(s, "cBN", "pB", "pN")
                mice = sorted(m_bg.keys())
                arr_bg = np.array([m_bg[m] for m in mice], float)
                arr_bn = np.array([m_bn[m] for m in mice], float)
                both = np.isfinite(arr_bg) & np.isfinite(arr_bn)
                d_summary[tag][pool][ep] = {
                    "rot_inter_mean": float(mm["rot_inter"].mean()),
                    "rot_inter_wilc": exact_wilcoxon(mm["rot_inter"].to_numpy()),
                    "pool_cos_BG": pool_bg,
                    "pool_cos_BN": pool_bn,
                    "mouse_cos_diff_n": int(np.sum(both)),
                    "mouse_cos_diff_mean": float(np.mean(arr_bn[both] - arr_bg[both])),
                    "mouse_cos_diff_wilc": exact_wilcoxon(arr_bn[both] - arr_bg[both]),
                }

    out = {
        "timestamp_pt": "2026-12-18 00:18 PST",
        "n_sessions_all": int(len(manifest)),
        "n_sessions_olf6": int(manifest["has_olf6"].sum()),
        "n_units_all": int(manifest["n_u_all"].sum()),
        "n_units_all_qc": int(manifest["n_u_all_qc"].sum()),
        "panel_ab": ab_summary,
        "panel_c": c_summary,
        "panel_d": d_summary,
    }
    (OUT_DIR / "step0_preflight_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Fig. 3 Step 0/1 preflight OK!")
    print("  ALL/QC units:", out["n_units_all"], "/", out["n_units_all_qc"], "| Olf6 sess:", out["n_sessions_olf6"])
    print("  Olf6 I in_samp:", f"{ab_summary['olf6']['in_samp']['rot_inter']:+.4f}",
          "wilc=", ab_summary["olf6"]["in_samp"]["rot_inter_wilc"]["p"],
          "perm=", ab_summary["olf6"]["in_samp"]["perm_p2"],
          "q16=", ab_summary["olf6"]["in_samp"]["perm_q16"])
    print("  Olf6 I in_resp:", f"{ab_summary['olf6']['in_resp']['rot_inter']:+.4f}",
          "wilc=", ab_summary["olf6"]["in_resp"]["rot_inter_wilc"]["p"],
          "perm=", ab_summary["olf6"]["in_resp"]["perm_p2"],
          "q16=", ab_summary["olf6"]["in_resp"]["perm_q16"])
    print("  Olf6 in_resp denCos same-8 paired:", c_summary["same_epoch"]["in_resp"]["paired_common"])
    print("  Olf6 fixed_early BG Reb1/Reb2:", c_summary["fixed_early_edges_BG"]["Reb1"],
          c_summary["fixed_early_edges_BG"]["Reb2"])
    print("  True gap1 Olf6 in_samp/in_resp:",
          d_summary["sqrt_all_gap1"]["olf6"]["in_samp"]["rot_inter_wilc"],
          d_summary["sqrt_all_gap1"]["olf6"]["in_resp"]["rot_inter_wilc"],
          "cos p:",
          d_summary["sqrt_all_gap1"]["olf6"]["in_samp"]["mouse_cos_diff_wilc"]["p"],
          d_summary["sqrt_all_gap1"]["olf6"]["in_resp"]["mouse_cos_diff_wilc"]["p"])


if __name__ == "__main__":
    main()
