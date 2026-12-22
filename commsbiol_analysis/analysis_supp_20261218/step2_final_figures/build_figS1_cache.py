"""
Freeze Plot Cache & Source Data for Supplementary Figure 1 (Fig. S1a-c, v2 Post-Audit)
Strictly decoupled from rendering; portable via DUALTASK_OUT_ROOT.

Panels:
  a: 1 s equal-width window sensitivity in Olf6 (First 1 s & Last 1 s splits; unclipped mouse denCos + 4-edge stats)
  b: Complete 4-pool (Olf6, Olf5 minus PIR, ALL, Other) cross-condition vs within-condition trajectories across 6 epochs
  c: 4-variant denoised cosine difference denCos(B, N) - denCos(B, G) forest plot in Olf6 (In-cue & In-resp)

Run with: <analysis-python>
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", r"D:\Data\结题项目\DualTask_Final_Analysis_20261217"))
VAL = OUT_ROOT / "validation"
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
WORK.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(OUT_ROOT / "scripts"))
import prep_supp_aux as psa

MICE = ["M31", "M32", "M33", "M34", "M36", "M37", "M38", "M39", "M40"]
EPOCHS_5 = ["early", "in_samp", "mid", "in_resp", "late79"]
EPOCHS_6 = ["base", "early", "in_samp", "mid", "in_resp", "late79"]
POOLS = ["olf6", "olf5", "all", "other"]


def clean_num(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return float(v)


def exclusion_reason(pB, pG, pN):
    reasons = []
    if not (pB > 0):
        reasons.append("pB<=0")
    if not (pG > 0):
        reasons.append("pG<=0")
    if not (pN > 0):
        reasons.append("pN<=0")
    return ";".join(reasons) if reasons else "none"


def main():
    eq = pd.read_csv(VAL / "fixed_early_axis_and_equalwin.csv")
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    ts1 = pd.read_csv(VAL / "Table_S1_Region_Coverage.csv")

    olf6_total = int(ts1.loc[ts1.is_olf6, "n_units_total"].sum())
    olf6_qc = int(ts1.loc[ts1.is_olf6, "n_units_qc"].sum())
    olf5_total = int(ts1.loc[ts1.is_olf6 & (ts1.region != "PIR"), "n_units_total"].sum())
    all_total = int(ts1["n_units_total"].sum())
    all_qc = int(ts1["n_units_qc"].sum())
    other_total = all_total - olf6_total
    assert olf6_total == 3521 and olf6_qc == 3415 and all_total == 22685 and all_qc == 21516

    cache = {
        "meta": {
            "timestamp_pt": "2026-12-18 18:45 PST",
            "version": "v2_post_audit",
            "n_mice": 9,
            "mice": MICE,
            "unit_counts": {
                "olf6": olf6_total, "olf6_qc": olf6_qc,
                "olf5": olf5_total, "all": all_total, "all_qc": all_qc, "other": other_total,
            },
        },
        "panel_a": {},
        "panel_b": {},
        "panel_c": {},
    }

    # --- Panel a: 1 s equal-width splits (First 1 s, Last 1 s, plus Original reference) ---
    s1a_sd_rows = []
    for design in ["equal_first_1s", "equal_last_1s", "original"]:
        sub = eq[(eq.design == design) & (eq.ref_mode == "same_epoch") & (eq.pool == "olf6")]
        ep_dict = {}
        mouse_cg = {}
        mouse_cn = {}
        for ep in EPOCHS_5:
            se = sub[sub.epoch == ep]
            s = se[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            pcos_g = float(s.cBG / np.sqrt(s.pB * s.pG)) if (s.pB > 0 and s.pG > 0) else np.nan
            pcos_n = float(s.cBN / np.sqrt(s.pB * s.pN)) if (s.pB > 0 and s.pN > 0) else np.nan
            ms = se.groupby("mouse")[["pB", "pG", "pN", "cBG", "cBN"]].sum().reindex(MICE)
            cg = pd.Series(
                [float(r.cBG / np.sqrt(r.pB * r.pG)) if (r.pB > 0 and r.pG > 0) else np.nan for _, r in ms.iterrows()],
                index=MICE,
            )
            cn = pd.Series(
                [float(r.cBN / np.sqrt(r.pB * r.pN)) if (r.pB > 0 and r.pN > 0) else np.nan for _, r in ms.iterrows()],
                index=MICE,
            )
            mouse_cg[ep] = cg
            mouse_cn[ep] = cn
            ok_g = cg.dropna()
            ok_n = cn.dropna()
            ok_both = cg.notna() & cn.notna()
            p_g = cg[ok_both]
            p_n = cn[ok_both]
            rd = psa.exact_wilcoxon((p_n - p_g).values)
            ep_dict[ep] = {
                "pool_cosBG": clean_num(pcos_g),
                "pool_cosBN": clean_num(pcos_n),
                "mouse_cosBG": {m: clean_num(cg[m]) for m in MICE},
                "mouse_cosBN": {m: clean_num(cn[m]) for m in MICE},
                "n_BG": int(len(ok_g)),
                "mean_BG": clean_num(ok_g.mean()),
                "sem_BG": clean_num(ok_g.std(ddof=1) / np.sqrt(len(ok_g))) if len(ok_g) > 1 else None,
                "n_BN": int(len(ok_n)),
                "mean_BN": clean_num(ok_n.mean()),
                "sem_BN": clean_num(ok_n.std(ddof=1) / np.sqrt(len(ok_n))) if len(ok_n) > 1 else None,
                "paired_n": int(ok_both.sum()),
                "paired_mice": [m for m in MICE if bool(ok_both[m])],
                "paired_mean_BG": clean_num(p_g.mean()),
                "paired_sem_BG": clean_num(p_g.std(ddof=1) / np.sqrt(len(p_g))) if len(p_g) > 1 else None,
                "paired_mean_BN": clean_num(p_n.mean()),
                "paired_sem_BN": clean_num(p_n.std(ddof=1) / np.sqrt(len(p_n))) if len(p_n) > 1 else None,
                "unpaired_only_BG": [m for m in MICE if pd.notna(cg[m]) and pd.isna(cn[m])],
                "unpaired_only_BN": [m for m in MICE if pd.notna(cn[m]) and pd.isna(cg[m])],
                "paired_diff_N_minus_G": {k: clean_num(v) if isinstance(v, (int, float)) else v for k, v in rd.items()},
                "dropped_BG": [m for m in MICE if pd.isna(cg[m])],
                "dropped_BN": [m for m in MICE if pd.isna(cn[m])],
            }
            for m in MICE:
                rm = ms.loc[m]
                s1a_sd_rows.append(dict(
                    design=design, epoch=ep, mouse=m,
                    pB=float(rm.pB), pG=float(rm.pG), pN=float(rm.pN),
                    denCos_BG=cg[m], denCos_BN=cn[m],
                    in_paired_set=bool(ok_both[m]),
                    exclusion_reason=exclusion_reason(float(rm.pB), float(rm.pG), float(rm.pN)),
                    diff_BN_minus_BG=(cn[m] - cg[m]) if bool(ok_both[m]) else np.nan,
                    pool_cosBG=pcos_g, pool_cosBN=pcos_n,
                ))

        # 4 transitions for d_denCos BG
        edges = {}
        raw_ps = []
        edge_defs = [("Drop1", "early", "in_samp"), ("Reb1", "in_samp", "mid"),
                     ("Drop2", "mid", "in_resp"), ("Reb2", "in_resp", "late79")]
        tmp = []
        for ename, e1, e2 in edge_defs:
            ok = mouse_cg[e1].notna() & mouse_cg[e2].notna()
            r = psa.exact_wilcoxon((mouse_cg[e2][ok] - mouse_cg[e1][ok]).values)
            raw_ps.append(r["p"])
            tmp.append((ename, e1, e2, r, [m for m in MICE if not ok[m]]))
        holms = psa.holm_adj(raw_ps)
        for (ename, e1, e2, r, drp), hp in zip(tmp, holms):
            edges[ename] = {
                "from": e1, "to": e2,
                "n": int(r["n"]), "m": int(r["m"]), "pos": int(r["pos"]),
                "mean": clean_num(r["mean"]), "sem": clean_num(r["sem"]),
                "ci_lo": clean_num(r["ci_lo"]), "ci_hi": clean_num(r["ci_hi"]),
                "W": clean_num(r["W"]), "p": clean_num(r["p"]), "p_holm4": clean_num(hp),
                "dropped": drp,
            }
        cache["panel_a"][design] = {"epochs": ep_dict, "edges_dCosBG": edges}

    pd.DataFrame(s1a_sd_rows).to_csv(WORK / "Source_Data_FigS1_panela.csv", index=False)

    # --- Panel b: Complete 4-pool trajectories (sqrt_all_gap0, 6 epochs) ---
    s1b_sd_rows = []
    sub_b = gs[gs.tag == "sqrt_all_gap0"]
    for pool in POOLS:
        pdict = {}
        for ep in EPOCHS_6:
            se = sub_b[(sub_b.pool == pool) & (sub_b.epoch == ep)]
            mm = se.groupby("mouse")[["BB", "BG", "GG", "BN", "NN", "rot_G", "rot_inter"]].mean().reindex(MICE)
            mm["rot_N"] = mm["NN"] - mm["BN"]
            rg = psa.exact_wilcoxon(mm["rot_G"].values, null_value=0.0)
            rn = psa.exact_wilcoxon(mm["rot_N"].values, null_value=0.0)
            ri = psa.exact_wilcoxon(mm["rot_inter"].values, null_value=0.0)
            rgg = psa.exact_wilcoxon(mm["GG"].values, null_value=0.5)
            rnn = psa.exact_wilcoxon(mm["NN"].values, null_value=0.5)
            pdict[ep] = {
                "n_sessions": int(se["session"].nunique()),
                "curves": {
                    k: {
                        "mean": clean_num(mm[k].mean()),
                        "sem": clean_num(mm[k].std(ddof=1) / np.sqrt(len(MICE))),
                        "mice": {m: clean_num(mm.loc[m, k]) for m in MICE},
                    }
                    for k in ["BG", "GG", "BN", "NN"]
                },
                "GG_minus_BG": {k: clean_num(v) if isinstance(v, (int, float)) else v for k, v in rg.items()},
                "NN_minus_BN": {k: clean_num(v) if isinstance(v, (int, float)) else v for k, v in rn.items()},
                "I": {k: clean_num(v) if isinstance(v, (int, float)) else v for k, v in ri.items()},
                "GG_vs_05": {k: clean_num(v) if isinstance(v, (int, float)) else v for k, v in rgg.items()},
                "NN_vs_05": {k: clean_num(v) if isinstance(v, (int, float)) else v for k, v in rnn.items()},
            }
            for m in MICE:
                s1b_sd_rows.append(dict(
                    pool=pool, epoch=ep, mouse=m,
                    BG=mm.loc[m, "BG"], GG=mm.loc[m, "GG"], GG_minus_BG=mm.loc[m, "rot_G"],
                    BN=mm.loc[m, "BN"], NN=mm.loc[m, "NN"], NN_minus_BN=mm.loc[m, "rot_N"],
                    I=mm.loc[m, "rot_inter"],
                ))
        cache["panel_b"][pool] = pdict

    pd.DataFrame(s1b_sd_rows).to_csv(WORK / "Source_Data_FigS1_panelb.csv", index=False)

    # --- Panel c: 4-variant denoised cosine difference in Olf6 (in_samp & in_resp) ---
    s1c_sd_rows = []
    variants = [
        ("sqrt_all_gap0", "Main (sqrt, all blocks)"),
        ("sqrt_all_gap1", "Adjacent-block isolated"),
        ("raw_all_gap0", "Raw firing rate"),
        ("sqrt_qc_gap0", "Waveform QC (n = 3,415)"),
    ]
    for tag, label in variants:
        vdict = {"label": label, "epochs": {}}
        for ep in ["in_samp", "in_resp"]:
            se = gs[(gs.tag == tag) & (gs.pool == "olf6") & (gs.epoch == ep)]
            s = se[["pB", "pG", "pN", "cBG", "cBN"]].sum()
            pcos_g = float(s.cBG / np.sqrt(s.pB * s.pG)) if (s.pB > 0 and s.pG > 0) else np.nan
            pcos_n = float(s.cBN / np.sqrt(s.pB * s.pN)) if (s.pB > 0 and s.pN > 0) else np.nan
            ms = se.groupby("mouse")[["pB", "pG", "pN", "cBG", "cBN"]].sum().reindex(MICE)
            cg = pd.Series(
                [float(r.cBG / np.sqrt(r.pB * r.pG)) if (r.pB > 0 and r.pG > 0) else np.nan for _, r in ms.iterrows()],
                index=MICE,
            )
            cn = pd.Series(
                [float(r.cBN / np.sqrt(r.pB * r.pN)) if (r.pB > 0 and r.pN > 0) else np.nan for _, r in ms.iterrows()],
                index=MICE,
            )
            ok = cg.notna() & cn.notna()
            d = cn[ok] - cg[ok]
            rd = psa.exact_wilcoxon(d.values, null_value=0.0)
            vdict["epochs"][ep] = {
                "pool_cosBG": clean_num(pcos_g),
                "pool_cosBN": clean_num(pcos_n),
                "n_BG": int(cg.notna().sum()),
                "n_BN": int(cn.notna().sum()),
                "paired_mean_BG": clean_num(cg[ok].mean()),
                "paired_mean_BN": clean_num(cn[ok].mean()),
                "stats": {k: clean_num(v) if isinstance(v, (int, float)) else v for k, v in rd.items()},
                "mouse_diff": {m: clean_num(cn[m] - cg[m]) if ok[m] else None for m in MICE},
                "dropped_mice": [m for m in MICE if not ok[m]],
                "exclusion_reasons": {
                    m: exclusion_reason(float(ms.loc[m, "pB"]), float(ms.loc[m, "pG"]), float(ms.loc[m, "pN"]))
                    for m in MICE if not ok[m]
                },
            }
            for m in MICE:
                rm = ms.loc[m]
                s1c_sd_rows.append(dict(
                    variant=label, tag=tag, epoch=ep, mouse=m,
                    pB=float(rm.pB), pG=float(rm.pG), pN=float(rm.pN),
                    denCos_BG=cg[m], denCos_BN=cn[m],
                    in_paired_set=bool(ok[m]),
                    exclusion_reason=exclusion_reason(float(rm.pB), float(rm.pG), float(rm.pN)),
                    diff_BN_minus_BG=(cn[m] - cg[m]) if bool(ok[m]) else np.nan,
                    pool_cosBG=pcos_g, pool_cosBN=pcos_n,
                ))
        cache["panel_c"][tag] = vdict

    pd.DataFrame(s1c_sd_rows).to_csv(WORK / "Source_Data_FigS1_panelc.csv", index=False)

    out_json = WORK / "figS1_plot_cache.json"
    out_json.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(f"Saved {out_json} ({out_json.stat().st_size} bytes) and 3 Source Data CSVs.")


if __name__ == "__main__":
    main()
