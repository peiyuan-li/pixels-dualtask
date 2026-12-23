"""
Figure 4 Step 0/1 Preflight Manifest & Exact Statistical Verification (v3.1, 2026-12-18 PT)
Outputs:
  - analysis_fig4_20261218/step0_preflight/Session_Manifest_Fig4_20261218.csv
  - analysis_fig4_20261218/step0_preflight/step0_preflight_summary.json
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
ALLEN_CSV = Path(os.environ.get("DUALTASK_ALLEN_CSV", str(OUT_ROOT / "methods" / "allen_provenance_20261219" / "allen_10x21_AUD_frozen_verified.csv")))
EXPECTED_ALLEN_SOURCES = ["AON", "PIR", "PAA", "TT", "AAA", "AUD", "NOT", "LAT", "RSP", "VIS"]
EXPECTED_ALLEN_TARGETS = [
    "ACA", "ACB", "AI", "AON", "AUD", "CP", "DP", "EPd", "HIP", "ILA",
    "LS", "MO", "MSC", "ORB", "PIR", "PL", "RHP", "RSP", "SS", "TT", "VIS",
]
OUT_DIR = OUT_ROOT / "analysis_fig4_20261218" / "step0_preflight"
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


def mean_sem_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    sem = float(sd / np.sqrt(n)) if n > 1 else 0.0
    t_crit = float(st.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sem": sem, "ci95": [mean - t_crit * sem, mean + t_crit * sem]}


def main():
    ra = pd.read_csv(VAL / "region_atlas_fdr_unified.csv")
    rr = pd.read_csv(VAL / "per_region_rotation_unified.csv")
    bm = pd.read_csv(VAL / "baseline_matched_strict.csv")
    bs = pd.read_csv(AUD / "block_signal.csv")
    ts1 = pd.read_csv(VAL / "Table_S1_Region_Coverage.csv")

    # Manifest: paired sessions in baseline_matched_strict.csv + regional coverage summary
    bm_sess = bm.groupby(["mouse", "session"], as_index=False).agg(
        n_folds=("fold", "count"),
        n_olf_total=("n_olf_total", "first"),
        mean_olf_matched=("n_olf_matched", "mean"),
        n_other=("n_other", "first"),
        ev_B_olf=("ev_B_olf", "mean"),
        ev_B_other=("ev_B_other", "mean"),
    )
    bm_sess.to_csv(OUT_DIR / "Session_Manifest_Fig4_20261218.csv", index=False)

    # Panel a: 27 regions x 2 epochs (mid, late79), 54-test BH FDR
    assert ra["region"].nunique() == 27 and len(ra) == 54
    pa_top_mid = ra[ra["epoch"] == "mid"].sort_values("BD", ascending=False).head(8)
    pa_top_late = ra[ra["epoch"] == "late79"].sort_values("BD", ascending=False).head(8)

    # Panel b: 24 regions x 2 epochs (in_samp, in_resp), unified rot_G & rot_inter
    assert rr["region"].nunique() == 24 and len(rr) == 48
    pb_top_ins = rr[rr["epoch"] == "in_samp"].sort_values("rot_inter", ascending=False).head(6)
    pb_top_inr = rr[rr["epoch"] == "in_resp"].sort_values("rot_inter", ascending=False).head(6)

    # Panel c: 21 regions Allen AON projection vs mouse-mean unbiased mid signal
    df_allen = pd.read_csv(ALLEN_CSV)
    src_labels = df_allen["source_acronym"].astype(str).tolist()
    regs21 = [str(c) for c in df_allen.columns[1:]]
    idx_mat = df_allen.iloc[:, 1:].to_numpy(dtype=float)
    assert src_labels == EXPECTED_ALLEN_SOURCES, f"Unexpected Allen sources (expect AUD variant): {src_labels}"
    assert regs21 == EXPECTED_ALLEN_TARGETS, f"Unexpected Allen targets (expect AUD variant): {regs21}"
    assert idx_mat.shape == (10, 21) and np.isfinite(idx_mat).all()
    assert abs(idx_mat[0, regs21.index("AON")] - 0.272963000075646) < 1e-12, "AON->AON sentinel mismatch"
    assert abs(idx_mat[src_labels.index("AUD"), regs21.index("AUD")] - 0.153826466550867) < 1e-12, "AUD->AUD sentinel mismatch"
    aon_dens = idx_mat[src_labels.index("AON")]
    assert len(regs21) == 21

    mid_bs = bs[bs["epoch"] == "mid"].copy()
    mid_bs["B_minus_D"] = mid_bs["B"] - mid_bs["D"]
    m_reg = mid_bs.groupby(["region", "mouse"], as_index=False)[["B", "D", "B_minus_D", "overlap", "diff2"]].mean()
    reg_agg = m_reg.groupby("region", as_index=False)[["B", "D", "B_minus_D", "overlap", "diff2"]].mean().set_index("region")
    n_mice_reg = m_reg.groupby("region")["mouse"].nunique()

    aon_stats = {}
    for col in ["B", "D", "B_minus_D", "overlap", "diff2"]:
        vals = reg_agg.loc[regs21, col].to_numpy(float)
        rho, p_sp = st.spearmanr(aon_dens, vals)
        aon_stats[col] = {"rho": float(rho), "p": float(p_sp), "n_regions": 21}

    # Panel d: Strict baseline-matched 2-fold control (mid 4-6 s, 21 paired sessions / 42 folds / N=9 mice)
    bm = bm.copy()
    bm["B_diff"] = bm["ev_B_olf"] - bm["ev_B_other"]
    bm["cue_olf"] = bm["ev_N_olf"] - bm["ev_G_olf"]
    bm["cue_oth"] = bm["ev_N_other"] - bm["ev_G_other"]
    bm["inter"] = bm["cue_olf"] - bm["cue_oth"]
    # Average folds within session, then sessions within mouse (or directly mean within mouse — verify equivalence)
    bm_sess_m = bm.groupby(["mouse", "session"], as_index=False)[
        ["ev_B_olf", "ev_B_other", "B_diff", "cue_olf", "cue_oth", "inter"]
    ].mean()
    bm_mouse = bm_sess_m.groupby("mouse", as_index=False)[
        ["ev_B_olf", "ev_B_other", "B_diff", "cue_olf", "cue_oth", "inter"]
    ].mean().sort_values("mouse")
    assert len(bm) == 42 and len(bm_sess_m) == 21 and len(bm_mouse) == 9

    pd_stats = {}
    for col in ["ev_B_olf", "ev_B_other", "B_diff", "cue_olf", "cue_oth", "inter"]:
        arr = bm_mouse[col].to_numpy(float)
        pd_stats[col] = {
            "summary": mean_sem_ci(arr),
            "wilc_vs_0": exact_wilcoxon(arr),
        }

    out = {
        "timestamp_pt": "2026-12-18 00:54 PST",
        "panel_a": {
            "n_regions": 27,
            "n_tests": 54,
            "min_p_raw": float(ra["p_raw"].min()),
            "min_q_bh_54": float(ra["q_bh_54"].min()),
            "n_nominal_p_lt_005_mid": int(((ra["epoch"] == "mid") & (ra["p_raw"] < 0.05)).sum()),
            "n_nominal_p_lt_005_late79": int(((ra["epoch"] == "late79") & (ra["p_raw"] < 0.05)).sum()),
            "top_mid": pa_top_mid.to_dict(orient="records"),
            "top_late79": pa_top_late.to_dict(orient="records"),
        },
        "panel_b": {
            "n_regions": 24,
            "n_tests_per_metric": 48,
            "min_q_bh_48_rot_G": float(rr["q_bh_48_rot_G"].min()),
            "min_q_bh_48_rot_inter": float(rr["q_bh_48_rot_inter"].min()),
            "top_in_samp_I": pb_top_ins[["region", "N", "rot_G", "p_rot_G", "q_bh_48_rot_G", "rot_inter", "p_rot_inter", "q_bh_48_rot_inter"]].to_dict(orient="records"),
            "top_in_resp_I": pb_top_inr[["region", "N", "rot_G", "p_rot_G", "q_bh_48_rot_G", "rot_inter", "p_rot_inter", "q_bh_48_rot_inter"]].to_dict(orient="records"),
        },
        "panel_c": {
            "n_regions": 21,
            "regions": regs21,
            "aon_correlations": aon_stats,
            "min_mice_in_21": int(n_mice_reg.loc[regs21].min()),
            "max_mice_in_21": int(n_mice_reg.loc[regs21].max()),
        },
        "panel_d": {
            "n_mice": 9,
            "n_paired_sessions": 21,
            "n_folds": 42,
            "metrics": pd_stats,
        },
    }
    (OUT_DIR / "step0_preflight_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Fig. 4 Step 0/1 preflight OK!")
    print("  4a: 27 reg, 54 tests, min q_bh_54 =", f"{out['panel_a']['min_q_bh_54']:.5f}",
          "| nominal p<0.05 mid/late:", out["panel_a"]["n_nominal_p_lt_005_mid"], "/", out["panel_a"]["n_nominal_p_lt_005_late79"])
    print("  4b: 24 reg, 48 tests, min q(rot_G) =", f"{out['panel_b']['min_q_bh_48_rot_G']:.5f}",
          "min q(rot_inter) =", f"{out['panel_b']['min_q_bh_48_rot_inter']:.5f}")
    print("  4c: 21 reg AON rho -> B:", f"{aon_stats['B']['rho']:+.4f} (p={aon_stats['B']['p']:.2e})",
          "| D:", f"{aon_stats['D']['rho']:+.4f} (p={aon_stats['D']['p']:.5f})",
          "| B-D:", f"{aon_stats['B_minus_D']['rho']:+.4f} (p={aon_stats['B_minus_D']['p']:.5f})",
          "| overlap:", f"{aon_stats['overlap']['rho']:+.4f} (p={aon_stats['overlap']['p']:.5f})")
    print("  4d: 21 sess / 42 folds / N=9 ->",
          f"B_diff={pd_stats['B_diff']['summary']['mean']:+.4f} (p={pd_stats['B_diff']['wilc_vs_0']['p']:.5f})",
          f"cue_olf={pd_stats['cue_olf']['summary']['mean']:+.4f} (p={pd_stats['cue_olf']['wilc_vs_0']['p']:.5f})",
          f"cue_oth={pd_stats['cue_oth']['summary']['mean']:+.4f} (p={pd_stats['cue_oth']['wilc_vs_0']['p']:.5f})",
          f"inter={pd_stats['inter']['summary']['mean']:+.4f} (p={pd_stats['inter']['wilc_vs_0']['p']:.5f})")


if __name__ == "__main__":
    main()
