"""
Export Publication-Grade Table S1 (.xlsx) & Supplementary Source Data Workbook
(Source_Data_Supplementary_FigS1_to_FigS4.xlsx)
Reuses zero-dependency OOXML writer from export_source_data_xlsx.py.
Portable via DUALTASK_OUT_ROOT.

Run with: <analysis-python>
"""
import os
import sys
from pathlib import Path
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import export_source_data_xlsx as esd

OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[1])))
VAL = OUT_ROOT / "validation"
WORK = OUT_ROOT / "analysis_supp_20261218" / "step2_final_figures"
FIG_DIR = OUT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def build_table_s1_df():
    ts1 = pd.read_csv(VAL / "Table_S1_Region_Coverage.csv")
    assert len(ts1) == 47
    assert int(ts1["n_units_total"].sum()) == 22685
    assert int(ts1["n_units_qc"].sum()) == 21516
    assert ts1.loc[ts1["region"] == "TT", "full_name"].iloc[0] == "Taenia tecta"

    pub = ts1.rename(columns={
        "rank": "Rank",
        "region": "Region",
        "full_name": "Full Anatomical Name (Allen CCFv3)",
        "macro_group": "Macro Group",
        "is_olf6": "Olf6 Pool",
        "n_units_total": "Total Units",
        "n_units_qc": "QC Units (goodWaveform=1)",
        "qc_fraction": "QC Pass Fraction",
        "n_mice_total": "Mice (All)",
        "n_sessions_total": "Sessions",
        "n_tracks_total": "Valid Tracks",
        "n_mice_ge10units": "Mice (>=10 units/sess)",
        "in_fig4a_ge4mice": "In Fig. 4a (>=4 mice)",
        "in_fig4b_ge5mice": "In Fig. 4b / S3b (>=5 mice)",
        "ge_100_units": ">=100 Units",
    })
    pub["Olf6 Pool"] = pub["Olf6 Pool"].map({True: "Yes", False: "No"})
    pub["In Fig. 4a (>=4 mice)"] = pub["In Fig. 4a (>=4 mice)"].map({True: "Yes", False: "No"})
    pub["In Fig. 4b / S3b (>=5 mice)"] = pub["In Fig. 4b / S3b (>=5 mice)"].map({True: "Yes", False: "No"})
    pub[">=100 Units"] = pub[">=100 Units"].map({True: "Yes", False: "No"})

    tot_row = pd.DataFrame([{
        "Rank": "Total",
        "Region": "47 regions",
        "Full Anatomical Name (Allen CCFv3)": "Cumulative across 9 mice, 26 sessions, 100/104 valid sorted tracks",
        "Macro Group": "All macro groups",
        "Olf6 Pool": "6 regions",
        "Total Units": 22685,
        "QC Units (goodWaveform=1)": 21516,
        "QC Pass Fraction": round(21516 / 22685, 4),
        "Mice (All)": 9,
        "Sessions": 26,
        "Valid Tracks": 100,
        "Mice (>=10 units/sess)": "—",
        "In Fig. 4a (>=4 mice)": "27 regions",
        "In Fig. 4b / S3b (>=5 mice)": "24 regions",
        ">=100 Units": "28 regions",
    }])
    return pd.concat([pub, tot_row], ignore_index=True)


def main():
    pub_tot = build_table_s1_df()
    out_t1 = FIG_DIR / "Table_S1_Region_Coverage.xlsx"
    esd.write_xlsx([("Table_S1_Region_Coverage", pub_tot)], out_t1)
    print(f"Saved {out_t1} ({out_t1.stat().st_size} bytes, {len(pub_tot)} rows).")

    sheet_specs = [
        ("FigS1a_EqualWin1s", WORK / "Source_Data_FigS1_panela.csv"),
        ("FigS1b_FourPools", WORK / "Source_Data_FigS1_panelb.csv"),
        ("FigS1c_FourVarCos", WORK / "Source_Data_FigS1_panelc.csv"),
        ("FigS2a_HitMiss", WORK / "Source_Data_FigS2_panela.csv"),
        ("FigS2a_CrossEpoch", WORK / "Source_Data_FigS2_panela_cross_epoch.csv"),
        ("FigS2b_QCParity", WORK / "Source_Data_FigS2_panelb.csv"),
        ("FigS2b_MouseParity", WORK / "Source_Data_FigS2_panelb_mouse.csv"),
        ("FigS2c_OuterTestANOVA", WORK / "Source_Data_FigS2_panelc.csv"),
        ("FigS2c_OmegaPairs", WORK / "Source_Data_FigS2_panelc_omega_pairs.csv"),
        ("FigS3a_MemCueCos", WORK / "Source_Data_FigS3_panela.csv"),
        ("FigS3a_Components", WORK / "Source_Data_FigS3_panela_components.csv"),
        ("FigS3a_Stats24", WORK / "Source_Data_FigS3_panela_stats.csv"),
        ("FigS3a_Sensitivity", WORK / "Source_Data_FigS3_panela_sensitivity.csv"),
        ("FigS3b_24Reg5Epoch", WORK / "Source_Data_FigS3_panelb.csv"),
        ("FigS3b_Stats360", WORK / "Source_Data_FigS3_panelb_stats360.csv"),
        ("FigS3b_MouseLevel", WORK / "Source_Data_FigS3_panelb_mouse.csv"),
        ("FigS4a_10SourcesHolm", WORK / "Source_Data_FigS4_panela.csv"),
        ("FigS4_Regions21", WORK / "Source_Data_FigS4_regions21.csv"),
        ("FigS4_SessionRegion282", WORK / "Source_Data_FigS4_session_region.csv"),
        ("FigS4b_AonSensitivity", WORK / "Source_Data_FigS4_panelb.csv"),
        ("FigS4c_Folds42", WORK / "Source_Data_FigS4_panelc_folds42.csv"),
        ("FigS4c_Folds462", WORK / "Source_Data_FigS4_panelc_folds462.csv"),
        ("FigS4c_Mice99", WORK / "Source_Data_FigS4_panelc_mice99.csv"),
        ("FigS4c_Seeds11", WORK / "Source_Data_FigS4_panelc_seeds11.csv"),
    ]
    hm_raw = pd.read_csv(VAL / "trial_matched_hit_miss.csv")
    hm_mouse_sess = hm_raw.groupby(["pool", "mouse"])["session"].nunique().to_dict()
    assert sum(v for (pl, _), v in hm_mouse_sess.items() if pl == "olf6") == 13
    assert sum(v for (pl, _), v in hm_mouse_sess.items() if pl == "all") == 16

    sheets = []
    for name, path in sheet_specs:
        df = pd.read_csv(path)
        if name in ("FigS2a_HitMiss", "FigS2a_CrossEpoch"):
            df = df.rename(columns={"n_sessions": "n_sessions_pool_total"})
            nsm = [int(hm_mouse_sess[(pl, ms)]) for pl, ms in zip(df["pool"], df["mouse"])]
            insert_pos = df.columns.get_loc("n_sessions_pool_total") + 1
            df.insert(insert_pos, "n_sessions_mouse", nsm)
            for pl, exp_tot in (("olf6", 13), ("all", 16)):
                sub_u = df[df["pool"] == pl][["mouse", "n_sessions_mouse"]].drop_duplicates()
                assert int(sub_u["n_sessions_mouse"].sum()) == exp_tot, (name, pl, sub_u)
                assert (df.loc[df["pool"] == pl, "n_sessions_pool_total"] == exp_tot).all()
        sheets.append((name, df))
        print(f"  + {name:24s}: {len(df):4d} rows x {len(df.columns):2d} cols")

    # Add session-level Fig. S2c ANOVA table (416 rows: 2 windows x 4 conditions x 2 subsets x 26 sessions)
    ano_full = pd.read_csv(VAL / "supp_outer_test_anova_9_10s.csv")
    ano_sess = ano_full[ano_full["subset"].isin(["all_22685", "qc_21516"])].copy()
    assert len(ano_sess) == 416, f"Expected 416 S2c session rows, got {len(ano_sess)}"
    ano_sess = ano_sess.rename(columns={"n_pureS_01": "n_S_pST_ge05_01", "frac_pureS_01": "frac_S_pST_ge05_01"})
    sheets.append(("FigS2c_BySession", ano_sess))
    print(f"  + {'FigS2c_BySession':24s}: {len(ano_sess):4d} rows x {len(ano_sess.columns):2d} cols")

    # Self-documenting field, weighting, and unit notes for Fig. S2 sheets
    s2_notes = pd.DataFrame([
        {"Sheet": "FigS2a_HitMiss", "Weighting_and_Units": "Session averages nested equally within mouse (Olf6: 13 sess, ALL: 16 sess, same N=7 mice). TT_minus_BT is within minus cross decoding gain (AUC difference)."},
        {"Sheet": "FigS2a_CrossEpoch", "Weighting_and_Units": "Paired difference (In-cue 3-4 s minus Base -3..-1 s) in TT_minus_BT gain differences across the N=7 mice. Legend brackets report 95% t CIs for mean paired changes; p values are two-sided exact Wilcoxon signed-rank tests."},
        {"Sheet": "FigS2b_QCParity", "Weighting_and_Units": "24 overlapping (4 pools x 6 epochs) mouse-averaged combinations comparing SU_id-matched goodWaveform==1 (21,516 u) vs all units (22,685 u). Correlation p values omitted because combinations share mice and overlapping unit pools; diff_p is mouse-level QC-vs-All comparison."},
        {"Sheet": "FigS2b_MouseParity", "Weighting_and_Units": "Mouse-level paired all_22685 vs qc_21516 values (864 rows = 4 pools x 6 epochs x 4 metrics x 9 mice) reconstructing FigS2b_QCParity."},
        {"Sheet": "FigS2c_OuterTestANOVA", "Weighting_and_Units": "Within each mouse, percentages (pct_*) and effect estimates (mean_om2_*) were averaged equally across recording sessions. Counts (n_*) were summed across sessions to calculate pooled percentages (e.g., sum(n_pST_01)/22,685). mean_om2_S is unscaled raw omega^2_S; figure plots units of 10^-3 (multiplied by 1,000)."},
        {"Sheet": "FigS2c_OmegaPairs", "Weighting_and_Units": "27 mouse-level paired Dual vs Blank outer-sample omega^2_S values (unscaled raw estimates; figure plots units of 10^-3). Counts 7/9, 5/9, 2/9 in figure denote mice with Dual > Blank."},
        {"Sheet": "FigS2c_BySession", "Weighting_and_Units": "416 session-level rows (2 windows x 4 conditions x 2 subsets x 26 sessions) from validation/supp_outer_test_anova_9_10s.csv underlying FigS2c_OuterTestANOVA and FigS2c_OmegaPairs."},
    ])
    sheets.append(("FigS2_FieldNotes", s2_notes))
    print(f"  + {'FigS2_FieldNotes':24s}: {len(s2_notes):4d} rows x {len(s2_notes.columns):2d} cols")

    # Self-documenting field, axis-sign, exclusion, and sensitivity notes for Fig. S3 sheets
    s3_notes = pd.DataFrame([
        {"Sheet": "FigS3a_Components", "Field_Definitions_and_Notes": "216 rows = 2 pools (olf6, all) x 4 post-cue epochs x 3 pairs (BC, GC, NC) x 9 mice. cross = cross-block numerator (cBC/cGC/cNC); pMem = memory-axis denoised power (pB/pG/pN); pCue = inner-cue-axis denoised power (pC). None of cross, pMem, or pCue are p values. Axis signs: w_Mem = S1 - S2 (codes 4 - 8) within condition; w_Cue = Go - No-Go balanced across outer samples. 14/216 cells are invalid solely due to pMem <= 0 (GC: 5, NC: 9; all pCue > 0)."},
        {"Sheet": "FigS3a_Stats24", "Field_Definitions_and_Notes": "24 displayed comparisons (2 pools x 4 epochs x 3 pairs). For each mouse, we summed cross, pMem and pCue separately across sessions. We calculated the signed cosine as Σcross / √(ΣpMem × ΣpCue) when both summed powers were positive. ci_lo_t95 / ci_hi_t95 are 95% t confidence intervals for the mouse mean; p is from two-sided exact Wilcoxon signed-rank tests against zero (rank-based). bh24 and holm24 are post-hoc sensitivity adjustments across the 24 displayed tests (min BH q = 0.4375, min Holm = 0.9375). pooled_signed_all_mice sums numerator/powers across all 9 mice including mice invalid individually; pooled_signed_valid_mice restricts sums to individually valid mice."},
        {"Sheet": "FigS3a_Sensitivity", "Field_Definitions_and_Notes": "96 rows = 4 scenarios (main, qc [SU_id-matched goodWaveform==1], gap1 [|k-j|>1 in both AUC and cross-block dot], omit_bad_block [excludes M36_20201126_g0 row 215 block 8]) x 24 comparisons."},
        {"Sheet": "FigS3b_Stats360", "Field_Definitions_and_Notes": "360 rows = 24 regions (>=5 mice, >=10 units/session; AON excluded with 2 mice, see TableS1_RegionCoverage) x 5 epochs x 3 metrics (BD vs 0.50; rot_G = GG-BG vs 0; rot_inter = I vs 0). Reports non-zero diff count m, Wilcoxon W, theoretical exact p floor 2^(1-m), 95% t CI for mean, 120-test BH q120, and single-bad-block exclusion sensitivity (badblk_*). 0/120 cells pass BH q < 0.05 in any metric."},
        {"Sheet": "FigS3b_MouseLevel", "Field_Definitions_and_Notes": "Mouse-averaged session AUCs for the 24 qualifying regions across 5 epochs (865 rows), sufficient to reconstruct primary FigS3b_24Reg5Epoch effects and primary tests in FigS3b_Stats360. Recomputing single-bad-block exclusion sensitivity (badblk_*) additionally requires raw data from session M36_20201126_g0; recomputing extra pool_cosBG and pool_cosBN columns in FigS3b_24Reg5Epoch additionally requires regional inner products."},
        {"Sheet": "FigS3a_MemCueCos", "Field_Definitions_and_Notes": "Backward-compatible 72-row wide mouse-level table (signed and absolute cosines plus pooled |cos|). Use FigS3a_Components to reconstruct pooled ratios from raw cross/power sums."},
    ])
    sheets.append(("FigS3_FieldNotes", s3_notes))
    print(f"  + {'FigS3_FieldNotes':24s}: {len(s3_notes):4d} rows x {len(s3_notes.columns):2d} cols")

    # Self-documenting field, provenance, test-type, and subsampling notes for Fig. S4 sheets
    s4_notes = pd.DataFrame([
        {"Sheet": "FigS4a_10SourcesHolm", "Field_Definitions_and_Notes": "20 rows = 10 atlas projection sources x 2 conditions (B = Blank, D = Dual, mid 4-6 s). rho and p are two-sided large-sample approximate Spearman tests (n = 21 regions; do not account for spatial autocorrelation or shared mice). p_holm_20 applies Holm adjustment across all 20 tests. *_drop_self excludes each source's own target region where present (20-test Holm family; TT-Dual shifts from 0.0374 to 0.0981). Five olfactory sources are strongly collinear (pairwise rho = 0.8481-0.9675)."},
        {"Sheet": "FigS4_Regions21", "Field_Definitions_and_Notes": "21 atlas-matched target regions (TT = Taenia tecta, ORB = Orbital area; AON has 2 mice / 3 sessions / 177 units). Contains mouse-averaged cross-block signal power (B_all, D_all using all 282 records; B_ge10, D_ge10 restricted to >=10 units/session) and all 10 source projection vectors from the archived AUD matrix of bilateral (hemisphere_ids = [3]) projection densities (allen_10x21_AUD_frozen_verified.csv; 82 WT male C57BL/6J experiments, AON n = 3, PAA/TT/AAA/NOT n = 1 each, reproduced against the live Allen API to max |delta| = 1.121e-16 on 2026-12-19 PST; see methods/Allen_Connectivity_Provenance_2026-12-19_PT.md). The original local manifest download date, allensdk version, and final 10x21 wrapper export script remain unavailable."},
        {"Sheet": "FigS4_SessionRegion282", "Field_Definitions_and_Notes": "All 282 mid-delay (4-6 s) (session, region) cross-block power records for the 21 atlas-matched regions (from block_signal.csv; includes 30 records with <10 units, 11 with 1 unit), enabling independent recomputation of Fig. S4a-b subsets, coverage thresholds, LOMO, and within-group analyses."},
        {"Sheet": "FigS4b_AonSensitivity", "Field_Definitions_and_Notes": "17 rows = 7 subsets (incl. unplotted olf6_only n=6), 9 leave-one-mouse-out (LOMO) iterations (overlapping samples, not independent replicates; range is min-max), and 1 group_demeaned_rank row. For subset and lomo rows, rho_B/rho_D are Spearman rho and p_B/p_D are two-sided large-sample approximate p values. For group_demeaned_rank, rho_B/rho_D are Pearson r on globally ranked values centered within Olf6 and Other. Preserve the target order in FigS4_Regions21. Use NumPy 1.26.4 default_rng(20261218), one stream for Blank followed by Dual. For each condition, run ten batches of 10,000. In each batch, process Olf6 first and Other second. Independently shuffle each row of the repeated centered signal ranks with Generator.permuted(axis=1), keeping AON ranks fixed. Count absolute correlations at least as large as observed and report (count + 1)/100001."},
        {"Sheet": "FigS4c_Folds42", "Field_Definitions_and_Notes": "42 folds (21 paired sessions with >=15 Olf6 and >=15 Other units, odd/even balanced 24-trial blocks) for the PRIMARY seed 2026 only (mid 4-6 s). Includes cal_B_olf, cal_B_other, target_outside_grid (19/42 folds outside candidate grid mean AUC range; tie-break = argmin ascending grid), held-out AUCs, B_diff = ev_B_olf - ev_B_other, and inter = (ev_N_olf - ev_G_olf) - (ev_N_other - ev_G_other)."},
        {"Sheet": "FigS4c_Folds462", "Field_Definitions_and_Notes": "462 folds = all 11 deterministic seeds x 42 folds (215/462 target_outside_grid). Provides complete fold-level provenance behind FigS4c_Mice99 and FigS4c_Seeds11."},
        {"Sheet": "FigS4c_Mice99", "Field_Definitions_and_Notes": "99 rows = 11 seeds x 9 mice (fold -> session -> mouse averages, equal weight per mouse). Reconstructs all 11 seed means, 95% t CIs, pos/9, W, and exact two-sided Wilcoxon p values in FigS4c_Seeds11. Primary seed 2026 mouse-level mean |B_diff| = 0.031845823688 -> 0.0318 (computed without pre-rounding)."},
        {"Sheet": "FigS4c_Seeds11", "Field_Definitions_and_Notes": "11-seed sensitivity summary (mid 4-6 s only, same N=9 mice; not independent cohorts). inter_ci_lo/hi are parametric 95% t confidence intervals for the mouse mean; inter_p is from two-sided exact Wilcoxon signed-rank tests against zero (rank-based). All 11 intervals include zero and no equivalence margin was prespecified."},
    ])
    sheets.append(("FigS4_FieldNotes", s4_notes))
    print(f"  + {'FigS4_FieldNotes':24s}: {len(s4_notes):4d} rows x {len(s4_notes.columns):2d} cols")

    sheets.append(("TableS1_RegionCoverage", pub_tot))
    print(f"  + {'TableS1_RegionCoverage':24s}: {len(pub_tot):4d} rows x {len(pub_tot.columns):2d} cols")

    out_sd = FIG_DIR / "Source_Data_Supplementary_FigS1_to_FigS4.xlsx"
    esd.write_xlsx(sheets, out_sd)
    print(f"Saved {out_sd} ({out_sd.stat().st_size} bytes, {len(sheets)} sheets).")


if __name__ == "__main__":
    main()
