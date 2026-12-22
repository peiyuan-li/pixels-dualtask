"""
Figure 2 Frozen Plot Cache Builder (Communications Biology, v3.3 Post-Re-Audit, 2026-12-18 PT)
Reads frozen validation CSVs only (zero hardcoding) and outputs:
  <DUALTASK_OUT_ROOT>/analysis_fig2_20261217/step2_final_figures/fig2_plot_cache.json

Sources:
  - validation/geometry_and_sensitivity.csv
  - validation/bins_250ms.csv
  - validation/multiple_testing_summary.csv
  - validation/nolic_strict_bit0.csv
  - DualTask_Audit_20261217_v1/permutation_last_second.csv
"""
import json
import os
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as st

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[2])))
VAL = OUT_ROOT / "validation"
AUD = (OUT_ROOT / "inputs_audit") if (OUT_ROOT / "inputs_audit").exists() else (OUT_ROOT.parent / "DualTask_Audit_20261217_v1")
OUT_DIR = OUT_ROOT / "analysis_fig2_20261217" / "step2_final_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "fig2_plot_cache.json"


def holm_adjust(pvals):
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [float(v) for v in adj]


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
    if m <= 20:
        tot = float(np.sum(ranks))
        obs_dev = abs(w_plus - tot / 2.0)
        cnt = 0
        n_comb = 1 << m
        for signs in product([-1, 1], repeat=m):
            s = sum(r for r, sg in zip(ranks, signs) if sg == 1)
            if abs(s - tot / 2.0) >= obs_dev - 1e-9:
                cnt += 1
        p = float(cnt / n_comb)
    else:
        res = st.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
    return {"n": n_all, "m": m, "pos": pos, "W": w_stat, "W_plus": w_plus, "p": p}


def mean_sem_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    sem = float(sd / np.sqrt(n)) if n > 1 else 0.0
    if n > 1:
        t_crit = float(st.t.ppf(0.975, df=n - 1))
        ci_lo = mean - t_crit * sem
        ci_hi = mean + t_crit * sem
    else:
        ci_lo = ci_hi = mean
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "median": float(np.median(x)),
        "ci95": [float(ci_lo), float(ci_hi)],
    }


def main():
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    b250 = pd.read_csv(VAL / "bins_250ms.csv")
    mt = pd.read_csv(VAL / "multiple_testing_summary.csv")
    nl = pd.read_csv(VAL / "nolic_strict_bit0.csv")
    perm = pd.read_csv(AUD / "permutation_last_second.csv")

    # =========================================================================
    # Panel b: ALL (22,685 units, 26 sessions, N=9 mice) 7 epochs BB vs BD
    # =========================================================================
    epochs_b = ["base", "early", "in_samp", "mid", "in_resp", "late79", "late89"]
    epoch_labels_b = {
        "base": "Base\n(-3..-1)",
        "early": "Early\n(1-3)",
        "in_samp": "In-cue\n(3-4)",
        "mid": "Mid\n(4-6)",
        "in_resp": "In-resp\n(6-7)",
        "late79": "Late\n(7-9)",
        "late89": "Last s\n(8-9, in 7-9)",
    }

    gs_all = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"] == "all")].copy()
    gs_all["BD"] = 0.5 * (gs_all["BG"] + gs_all["BN"])
    gs_all["BB_minus_BD"] = gs_all["BB"] - gs_all["BD"]

    mice_all = sorted(gs_all["mouse"].unique().tolist())
    assert len(mice_all) == 9, f"Expected 9 mice, got {len(mice_all)}"
    assert gs_all["session"].nunique() == 26, f"Expected 26 sessions"

    m_all = gs_all.groupby(["epoch", "mouse"], as_index=False)[["BB", "BG", "BN", "BD", "BB_minus_BD"]].mean()

    panel_b = {
        "mice": mice_all,
        "n_sessions": int(gs_all["session"].nunique()),
        "n_units_total": int(gs_all[gs_all["epoch"] == "base"]["n_u"].sum()),
        "epochs": epochs_b,
        "epoch_labels": epoch_labels_b,
        "per_epoch": {},
        "mouse_trajectories": {
            "BB": {m: [] for m in mice_all},
            "BD": {m: [] for m in mice_all},
        },
        "perm_last_second": {},
    }

    for ep in epochs_b:
        sub = m_all[m_all["epoch"] == ep].set_index("mouse").loc[mice_all]
        bb_vals = sub["BB"].to_numpy(float)
        bd_vals = sub["BD"].to_numpy(float)
        diff_vals = sub["BB_minus_BD"].to_numpy(float)
        for m, bbi, bdi in zip(mice_all, bb_vals, bd_vals):
            panel_b["mouse_trajectories"]["BB"][m].append(float(bbi))
            panel_b["mouse_trajectories"]["BD"][m].append(float(bdi))
        panel_b["per_epoch"][ep] = {
            "BB": mean_sem_ci(bb_vals),
            "BD": mean_sem_ci(bd_vals),
            "BB_vs_05": exact_wilcoxon(bb_vals - 0.5),
            "BD_vs_05": exact_wilcoxon(bd_vals - 0.5),
            "BB_minus_BD": mean_sem_ci(diff_vals),
            "BB_minus_BD_test": exact_wilcoxon(diff_vals),
        }

    # Exploratory 7-window Holm across BD vs 0.50 and BB - BD separately
    holm_bd7 = holm_adjust([panel_b["per_epoch"][ep]["BD_vs_05"]["p"] for ep in epochs_b])
    holm_diff7 = holm_adjust([panel_b["per_epoch"][ep]["BB_minus_BD_test"]["p"] for ep in epochs_b])
    for ep, hb, hd in zip(epochs_b, holm_bd7, holm_diff7):
        panel_b["per_epoch"][ep]["BD_vs_05"]["p_holm7_exploratory"] = hb
        panel_b["per_epoch"][ep]["BB_minus_BD_test"]["p_holm7_exploratory"] = hd

    # Outer-sample permutation null distribution (4,999 perms, all 4 tested windows)
    n_perm = len(perm)
    assert n_perm == 4999
    max_null_4win = perm[["base", "early", "mid", "late"]].max(axis=1).to_numpy(float)
    for ep_key, perm_col in [("base", "base"), ("early", "early"), ("mid", "mid"), ("late89", "late")]:
        obs = panel_b["per_epoch"][ep_key]["BD"]["mean"]
        null_arr = perm[perm_col].to_numpy(float)
        p_one = float((1 + np.sum(null_arr >= obs - 1e-12)) / (n_perm + 1))
        p_max4 = float((1 + np.sum(max_null_4win >= obs - 1e-12)) / (n_perm + 1))
        counts, edges = np.histogram(null_arr, bins=26, range=(0.45, 0.56))
        panel_b["perm_last_second"][ep_key] = {
            "obs": float(obs),
            "n_perm": n_perm,
            "null_mean": float(np.mean(null_arr)),
            "null_sd": float(np.std(null_arr, ddof=1)),
            "null_q95": float(np.quantile(null_arr, 0.95)),
            "null_max": float(np.max(null_arr)),
            "p_perm_one_sided": p_one,
            "p_perm_max4": p_max4,
            "hist_counts": counts.tolist(),
            "hist_edges": edges.tolist(),
        }

    # =========================================================================
    # Panel c: Olf6 250 ms descriptive trajectory (-1..10 s, 44 bins, 22 sess, N=9)
    # =========================================================================
    b_olf6 = b250[b250["pool"] == "olf6"].copy()
    assert b_olf6["session"].nunique() == 22
    assert b_olf6["mouse"].nunique() == 9

    m_b = b_olf6.groupby(["bin", "t_sec", "mouse"], as_index=False)[["BB", "BG", "BN", "NG_minus_G"]].mean()
    bins_sorted = sorted(m_b["bin"].unique().tolist())
    assert len(bins_sorted) == 44

    mt_2c = mt[mt["panel"] == "Fig2C"].copy()
    assert len(mt_2c) == 44
    mt_2c["t_sec"] = mt_2c["target"].str.replace("t=", "", regex=False).str.replace("s", "", regex=False).astype(float)
    mt_2c = mt_2c.set_index("t_sec")

    t_list = []
    bb_m, bb_s = [], []
    bn_m, bn_s = [], []
    bg_m, bg_s = [], []
    diff_m, diff_s = [], []
    p_raw_list, q_bh_list = [], []

    for b_id in bins_sorted:
        sub = m_b[m_b["bin"] == b_id]
        t_val = float(sub["t_sec"].iloc[0])
        t_list.append(t_val)
        s_bb = mean_sem_ci(sub["BB"].to_numpy(float))
        s_bn = mean_sem_ci(sub["BN"].to_numpy(float))
        s_bg = mean_sem_ci(sub["BG"].to_numpy(float))
        s_df = mean_sem_ci(sub["NG_minus_G"].to_numpy(float))
        bb_m.append(s_bb["mean"]); bb_s.append(s_bb["sem"])
        bn_m.append(s_bn["mean"]); bn_s.append(s_bn["sem"])
        bg_m.append(s_bg["mean"]); bg_s.append(s_bg["sem"])
        diff_m.append(s_df["mean"]); diff_s.append(s_df["sem"])
        # Match against frozen multiple_testing_summary.csv
        mt_row = mt_2c.loc[t_val]
        p_raw_list.append(float(mt_row["p_raw"]))
        q_bh_list.append(float(mt_row["q_bh"]))

    panel_c = {
        "n_mice": 9,
        "n_sessions": int(b_olf6["session"].nunique()),
        "n_bins": len(bins_sorted),
        "t_sec": t_list,
        "BB_mean": bb_m, "BB_sem": bb_s,
        "BN_mean": bn_m, "BN_sem": bn_s,
        "BG_mean": bg_m, "BG_sem": bg_s,
        "diff_mean": diff_m, "diff_sem": diff_s,
        "p_raw": p_raw_list,
        "q_bh": q_bh_list,
        "min_q_bh": float(min(q_bh_list)),
        "n_nominal_p_lt_005": int(sum(p < 0.05 for p in p_raw_list)),
    }

    # =========================================================================
    # Panel d: Olf6 & Olf5 (minus PIR) paired BN vs BG (in_samp, mid, in_resp, late79)
    # =========================================================================
    epochs_d = ["in_samp", "mid", "in_resp", "late79"]
    panel_d = {
        "epochs": epochs_d,
        "mice": mice_all,
        "pools": {},
    }
    for pool in ["olf6", "olf5"]:
        sub_p = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"] == pool)].copy()
        assert sub_p["session"].nunique() == 22
        assert sub_p["mouse"].nunique() == 9
        mp = sub_p.groupby(["epoch", "mouse"], as_index=False)[["BB", "BG", "BN", "NG_minus_G"]].mean()
        pool_dict = {
            "n_sessions": int(sub_p["session"].nunique()),
            "n_units_total": int(sub_p[sub_p["epoch"] == "base"]["n_u"].sum()),
            "min_units_per_session": int(sub_p[sub_p["epoch"] == "base"]["n_u"].min()),
            "per_epoch": {},
            "posthoc_gap_contrasts": {},
        }
        for ep in epochs_d:
            sub = mp[mp["epoch"] == ep].set_index("mouse").loc[mice_all]
            bb_v = sub["BB"].to_numpy(float)
            bg_v = sub["BG"].to_numpy(float)
            bn_v = sub["BN"].to_numpy(float)
            df_v = bn_v - bg_v
            bb_bg_v = bb_v - bg_v
            bb_bn_v = bb_v - bn_v
            pool_dict["per_epoch"][ep] = {
                "BB": mean_sem_ci(bb_v),
                "BG": mean_sem_ci(bg_v),
                "BN": mean_sem_ci(bn_v),
                "BN_minus_BG": mean_sem_ci(df_v),
                "test": exact_wilcoxon(df_v),
                "BB_minus_BG": mean_sem_ci(bb_bg_v),
                "test_BB_minus_BG": exact_wilcoxon(bb_bg_v),
                "BB_minus_BN": mean_sem_ci(bb_bn_v),
                "test_BB_minus_BN": exact_wilcoxon(bb_bn_v),
                "mouse_BB": [float(v) for v in bb_v],
                "mouse_BG": [float(v) for v in bg_v],
                "mouse_BN": [float(v) for v in bn_v],
                "mouse_diff": [float(v) for v in df_v],
            }
        # 4-window Holm for BB-BG and BB-BN
        h_bb_bg = holm_adjust([pool_dict["per_epoch"][ep]["test_BB_minus_BG"]["p"] for ep in epochs_d])
        h_bb_bn = holm_adjust([pool_dict["per_epoch"][ep]["test_BB_minus_BN"]["p"] for ep in epochs_d])
        for ep, h1, h2 in zip(epochs_d, h_bb_bg, h_bb_bn):
            pool_dict["per_epoch"][ep]["test_BB_minus_BG"]["p_holm4"] = h1
            pool_dict["per_epoch"][ep]["test_BB_minus_BN"]["p_holm4"] = h2

        # Post-hoc within-mouse epoch-to-epoch gap contrasts (6 contrasts)
        gap_by_ep = {}
        for ep_all in ["early", "in_samp", "mid", "in_resp", "late79"]:
            sub_e = mp[mp["epoch"] == ep_all].set_index("mouse").loc[mice_all]
            gap_by_ep[ep_all] = sub_e["BN"].to_numpy(float) - sub_e["BG"].to_numpy(float)
        contrast_pairs = [
            ("in_samp-early", "in_samp", "early"),
            ("in_samp-late79", "in_samp", "late79"),
            ("in_resp-late79", "in_resp", "late79"),
            ("mid-late79", "mid", "late79"),
            ("in_resp-mid", "in_resp", "mid"),
            ("in_samp-mid", "in_samp", "mid"),
        ]
        c_pvals = []
        for cname, ep_a, ep_b in contrast_pairs:
            d_ab = gap_by_ep[ep_a] - gap_by_ep[ep_b]
            tst = exact_wilcoxon(d_ab)
            c_pvals.append(tst["p"])
            pool_dict["posthoc_gap_contrasts"][cname] = {
                "summary": mean_sem_ci(d_ab),
                "test": tst,
            }
        h_c6 = holm_adjust(c_pvals)
        for (cname, _, _), hc in zip(contrast_pairs, h_c6):
            pool_dict["posthoc_gap_contrasts"][cname]["test"]["p_holm6_posthoc"] = hc

        panel_d["pools"][pool] = pool_dict

    # Exploratory 8-test Holm across 2 pools x 4 epochs for BN - BG
    keys_8 = [(p, ep) for p in ["olf6", "olf5"] for ep in epochs_d]
    p_8 = [panel_d["pools"][p]["per_epoch"][ep]["test"]["p"] for p, ep in keys_8]
    h_8 = holm_adjust(p_8)
    for (p, ep), hval in zip(keys_8, h_8):
        panel_d["pools"][p]["per_epoch"][ep]["test"]["p_holm8_exploratory"] = hval

    # =========================================================================
    # Panel e: Strict train+test 0-6 s bit-0 no-lick control (19 Olf6 sess, N=7)
    # =========================================================================
    epochs_e = ["in_samp", "mid", "in_resp"]
    nl_olf6 = nl[nl["pool"] == "olf6"].copy()
    mice_e = sorted(nl_olf6["mouse"].unique().tolist())
    assert len(mice_e) == 7
    assert nl_olf6["session"].nunique() == 19

    # Total dropped trials in strict mode (use one epoch to avoid double-counting)
    strict_base = nl_olf6[(nl_olf6["mode"] == "strict_nolic_0_6s") & (nl_olf6["epoch"] == "in_samp")]
    panel_e = {
        "mice": mice_e,
        "n_sessions": int(nl_olf6["session"].nunique()),
        "total_kept_trials": int(strict_base["n_kept_trials"].sum()),
        "total_dropped_trials": int(strict_base["n_dropped_trials"].sum()),
        "epochs": epochs_e,
        "modes": {},
        "negative_controls": {},
        "paired_filter_delta": {},
    }

    for mode in ["unfiltered_same_sessions", "strict_nolic_0_6s"]:
        sub_m = nl_olf6[nl_olf6["mode"] == mode]
        mm = sub_m.groupby(["epoch", "mouse"], as_index=False)[["BG", "BN", "BN_minus_BG", "rot_inter"]].mean()
        mode_dict = {}
        for ep in epochs_e:
            sub = mm[mm["epoch"] == ep].set_index("mouse").loc[mice_e]
            df_v = sub["BN_minus_BG"].to_numpy(float)
            ri_v = sub["rot_inter"].to_numpy(float)
            mode_dict[ep] = {
                "BG": mean_sem_ci(sub["BG"].to_numpy(float)),
                "BN": mean_sem_ci(sub["BN"].to_numpy(float)),
                "BN_minus_BG": mean_sem_ci(df_v),
                "test_BN_minus_BG": exact_wilcoxon(df_v),
                "rot_inter": mean_sem_ci(ri_v),
                "test_rot_inter": exact_wilcoxon(ri_v),
                "mouse_diff": [float(v) for v in df_v],
            }
        panel_e["modes"][mode] = mode_dict

        neg_dict = {}
        for ep in ["base", "early"]:
            sub = mm[mm["epoch"] == ep].set_index("mouse").loc[mice_e]
            df_v = sub["BN_minus_BG"].to_numpy(float)
            neg_dict[ep] = {
                "BN_minus_BG": mean_sem_ci(df_v),
                "test_BN_minus_BG": exact_wilcoxon(df_v),
                "mouse_diff": [float(v) for v in df_v],
            }
        panel_e["negative_controls"][mode] = neg_dict

    for ep in epochs_e:
        u_v = np.array(panel_e["modes"]["unfiltered_same_sessions"][ep]["mouse_diff"])
        s_v = np.array(panel_e["modes"]["strict_nolic_0_6s"][ep]["mouse_diff"])
        delta = s_v - u_v
        panel_e["paired_filter_delta"][ep] = {
            "strict_minus_unfilt": mean_sem_ci(delta),
            "test": exact_wilcoxon(delta),
        }

    cache = {
        "timestamp_pt": "2026-12-18 17:35 PST",
        "version": "v3.3_post_reaudit",
        "figure": "Figure 2",
        "palette_scheme": "Scheme A (Nature Editorial)",
        "panel_b": panel_b,
        "panel_c": panel_c,
        "panel_d": panel_d,
        "panel_e": panel_e,
    }
    OUT_JSON.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Wrote frozen Fig. 2 cache: {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")
    print("  Panel b ALL units:", panel_b["n_units_total"], "sess:", panel_b["n_sessions"])
    print("  Panel b BD mid:", f"{panel_b['per_epoch']['mid']['BD']['mean']:.4f}",
          "p=", panel_b["per_epoch"]["mid"]["BD_vs_05"]["p"],
          "perm=", panel_b["perm_last_second"]["mid"]["p_perm_one_sided"])
    print("  Panel b BD late89:", f"{panel_b['per_epoch']['late89']['BD']['mean']:.4f}",
          "p=", panel_b["per_epoch"]["late89"]["BD_vs_05"]["p"],
          "perm=", panel_b["perm_last_second"]["late89"]["p_perm_one_sided"])
    print("  Panel c bins:", panel_c["n_bins"], "min q_bh:", f"{panel_c['min_q_bh']:.4f}")
    print("  Panel d Olf6 units:", panel_d["pools"]["olf6"]["n_units_total"],
          "Olf5 units:", panel_d["pools"]["olf5"]["n_units_total"])
    print("  Panel e kept/dropped trials:", panel_e["total_kept_trials"], "/", panel_e["total_dropped_trials"])


if __name__ == "__main__":
    main()
