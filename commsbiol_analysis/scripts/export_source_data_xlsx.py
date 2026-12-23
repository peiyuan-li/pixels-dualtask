"""
Zero-dependency OOXML (.xlsx) Source Data Exporter for Communications Biology (2026-12-18 PT)
Writes valid multi-sheet Excel 2007+ workbooks using Python standard library (zipfile + xml).
Exports complete Source Data for all 4 Main Figures (Fig. 1–4, 25 sheets total including
Fig. 1c hardware trial/event counts, Fig. 1e paired 6-mouse CR–FA & 14-session count-matching
tables, and mouse-level detail sheets for Fig. 4a–d).
"""
import json
import math
import os
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape
import pandas as pd

DATA_ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[1])))
ALLEN_CSV = Path(os.environ.get(
    "DUALTASK_ALLEN_CSV",
    str(OUT_ROOT / "methods" / "allen_provenance_20261219" / "allen_10x21_AUD_frozen_verified.csv"),
))
EXPECTED_ALLEN_SOURCES = ["AON", "PIR", "PAA", "TT", "AAA", "AUD", "NOT", "LAT", "RSP", "VIS"]
EXPECTED_ALLEN_TARGETS = [
    "ACA", "ACB", "AI", "AON", "AUD", "CP", "DP", "EPd", "HIP", "ILA",
    "LS", "MO", "MSC", "ORB", "PIR", "PL", "RHP", "RSP", "SS", "TT", "VIS",
]
VAL = OUT_ROOT / "validation"
BEH = (OUT_ROOT / "inputs_audit" / "behavior.csv") if (OUT_ROOT / "inputs_audit" / "behavior.csv").exists() else (OUT_ROOT.parent / "DualTask_Literature_Audit_20261217_v1" / "behavior.csv")
AUD = (OUT_ROOT / "inputs_audit") if (OUT_ROOT / "inputs_audit").exists() else (OUT_ROOT.parent / "DualTask_Audit_20261217_v1")
OUT_XLSX = OUT_ROOT / "figures" / "Source_Data_Fig1_to_Fig4.xlsx"
OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)


def col_letter(idx):
    s = ""
    n = idx + 1
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def df_to_sheet_xml(df):
    rows_xml = []
    # Header row (row 1)
    hdr_cells = []
    for ci, cname in enumerate(df.columns):
        ref = f"{col_letter(ci)}1"
        hdr_cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(cname))}</t></is></c>')
    rows_xml.append(f'<row r="1">{"".join(hdr_cells)}</row>')

    # Data rows
    for ri, row in enumerate(df.itertuples(index=False), start=2):
        cells = []
        for ci, val in enumerate(row):
            if val is None:
                continue
            ref = f"{col_letter(ci)}{ri}"
            if isinstance(val, bool):
                cells.append(f'<c r="{ref}" t="b"><v>{1 if val else 0}</v></c>')
            elif isinstance(val, (int, float)):
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    continue
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                txt = str(val)
                if txt == "nan":
                    continue
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(txt)}</t></is></c>')
        rows_xml.append(f'<row r="{ri}">{"".join(cells)}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(rows_xml)}</sheetData>'
        '</worksheet>'
    )


def write_xlsx(sheets, out_path):
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    ]
    wb_sheets = []
    wb_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    for i, (sname, _) in enumerate(sheets, start=1):
        content_types.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        wb_sheets.append(f'<sheet name="{escape(sname[:31])}" sheetId="{i}" r:id="rId{i}"/>')
        wb_rels.append(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
        )
    content_types.append("</Types>")
    wb_rels.append("</Relationships>")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(wb_sheets)}</sheets>'
        '</workbook>'
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(wb_rels))
        for i, (_, df) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", df_to_sheet_xml(df))


def main():
    ts1 = pd.read_csv(VAL / "Table_S1_Region_Coverage.csv")
    lb = pd.read_csv(VAL / "lick_bins_250ms.csv")
    lb_c = lb[lb["scheme"] == "cue_3cond_all"].groupby(
        ["group", "mouse", "t_start", "t_center"], as_index=False
    )["p_lick"].mean()
    fig1_cache = json.loads(
        (OUT_ROOT / "analysis_fig1_20261217" / "step2_final_figures" / "fig1_plot_cache.json").read_text(encoding="utf-8")
    )
    fig1c_counts_df = pd.DataFrame(fig1_cache["panel_c"]["counts_table"])
    beh = pd.read_csv(BEH)
    beh_d = beh[beh["mask"] == "all"].copy()
    b2 = pd.read_csv(VAL / "beh_2x2_audit.csv")
    b2_e = b2[b2["defn"] == "col12_all26"].copy()
    psens = pd.read_csv(VAL / "fig1_beh_paired_sensitivity.csv")

    pfa = fig1_cache["panel_e"]["paired_fa_cr_14sess"]
    fig1e_size_df = pd.DataFrame(pfa["hypergeom_size_check"]["session_rows"])
    mouse_sess_counts = fig1e_size_df.groupby("mouse")["session"].nunique().to_dict()
    assert [mouse_sess_counts[m] for m in pfa["mice"]] == [1, 2, 1, 3, 4, 3], (
        f"Unexpected per-mouse paired session counts: {mouse_sess_counts}"
    )
    assert sum(mouse_sess_counts[m] for m in pfa["mice"]) == int(pfa["n_sessions"]) == 14
    fig1e_paired_rows = []
    for i, m in enumerate(pfa["mice"]):
        fig1e_paired_rows.append({
            "mouse": m,
            "n_sessions_paired_total": pfa["n_sessions"],
            "n_sessions_mouse": int(mouse_sess_counts[m]),
            "CR_out_lick": pfa["out_lick"]["CR"][i],
            "FA_out_lick": pfa["out_lick"]["FA"][i],
            "delta_out_lick": pfa["out_lick"]["FA"][i] - pfa["out_lick"]["CR"][i],
            "CR_dprime": pfa["dprime"]["CR"][i],
            "FA_dprime": pfa["dprime"]["FA"][i],
            "delta_dprime": pfa["dprime"]["FA"][i] - pfa["dprime"]["CR"][i],
            "CR_c": pfa["c"]["CR"][i],
            "FA_c": pfa["c"]["FA"][i],
            "delta_c": pfa["c"]["FA"][i] - pfa["c"]["CR"][i],
        })
    fig1e_paired_df = pd.DataFrame(fig1e_paired_rows)

    # --- Figure 2 sheets ---
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    gs_all = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"] == "all")].copy()
    gs_all["BD"] = 0.5 * (gs_all["BG"] + gs_all["BN"])
    gs_all["BB_minus_BD"] = gs_all["BB"] - gs_all["BD"]
    fig2b_df = gs_all[["mouse", "session", "epoch", "n_u", "K", "BB", "BG", "BN", "BD", "BB_minus_BD"]].copy()

    b250 = pd.read_csv(VAL / "bins_250ms.csv")
    b_olf6 = b250[b250["pool"] == "olf6"].groupby(
        ["bin", "t_sec", "mouse"], as_index=False
    )[["BB", "BG", "BN", "NG_minus_G"]].mean()

    gs_d = gs[(gs["tag"] == "sqrt_all_gap0") & (gs["pool"].isin(["olf6", "olf5"])) &
              (gs["epoch"].isin(["in_samp", "mid", "in_resp", "late79"]))].copy()
    fig2d_df = gs_d[["pool", "mouse", "session", "epoch", "n_u", "K", "BB", "BG", "BN", "NG_minus_G"]].copy()

    nl = pd.read_csv(VAL / "nolic_strict_bit0.csv")
    fig2e_df = nl[(nl["pool"] == "olf6") & (nl["epoch"].isin(["in_samp", "mid", "in_resp"]))][
        ["mode", "mouse", "session", "epoch", "n_u", "K", "n_kept_trials", "n_dropped_trials",
         "BG", "BN", "BN_minus_BG", "rot_inter"]
    ].copy()

    perm_ls = pd.read_csv(AUD / "permutation_last_second.csv")

    # --- Figure 3 sheets ---
    fig3a_df = gs[gs["tag"] == "sqrt_all_gap0"][
        ["pool", "mouse", "session", "epoch", "n_u", "K", "BB", "BG", "BN", "GG", "NN", "rot_G", "rot_N", "rot_inter"]
    ].copy()

    p4999 = pd.read_csv(VAL / "permutation_4999.csv")
    mt = pd.read_csv(VAL / "multiple_testing_summary.csv")
    mt3ab = mt[mt["panel"] == "Fig3AB"].copy()
    fig3b_df = p4999.merge(
        mt3ab[["target", "q_bh", "p_holm"]],
        left_on=p4999["pool"] + "_" + p4999["epoch"],
        right_on="target",
        how="left",
    ).drop(columns=["target"])

    fe = pd.read_csv(VAL / "fixed_early_axis_and_equalwin.csv")
    fig3c_df = fe[(fe["design"] == "original") & (fe["pool"] == "olf6")][
        ["ref_mode", "mouse", "session", "epoch", "n_u", "BG", "BN", "GG", "NN", "rot_inter", "pB", "pG", "pN", "cBG", "cBN"]
    ].copy()

    fig3d_df = gs[(gs["pool"] == "olf6") & (gs["epoch"].isin(["in_samp", "in_resp"]))][
        ["tag", "mouse", "session", "epoch", "n_u", "K", "BG", "BN", "GG", "NN", "rot_G", "rot_N", "rot_inter",
         "pB", "pG", "pN", "cBG", "cBN"]
    ].copy()

    # --- Figure 4 sheets (region/fold summaries + mouse-level underlying tables) ---
    fig4a_df = pd.read_csv(VAL / "region_atlas_fdr_unified.csv")
    fig4b_df = pd.read_csv(VAL / "per_region_rotation_unified.csv")
    fig4_cache = json.loads(
        (OUT_ROOT / "analysis_fig4_20261218" / "step2_final_figures" / "fig4_plot_cache.json").read_text(encoding="utf-8")
    )
    fig4c_df = pd.DataFrame(fig4_cache["panel_c"]["rows"])
    fig4d_df = pd.read_csv(VAL / "baseline_matched_strict.csv")

    # Fig. 4a mouse-level detail (27 regions x 2 epochs)
    ra_raw = pd.read_csv(VAL / "region_atlas.csv")
    regs27 = sorted(fig4a_df["region"].unique())
    fig4a_m = (
        ra_raw[(ra_raw["epoch"].isin(["mid", "late79"])) & (ra_raw["region"].isin(regs27))]
        .groupby(["epoch", "region", "mouse"], as_index=False)
        .agg(n_sessions=("session", "nunique"), mean_n_u=("n_u", "mean"),
             BB=("BB", "mean"), BG=("BG", "mean"), BN=("BN", "mean"), BD=("BD", "mean"))
        .sort_values(["epoch", "region", "mouse"])
    )

    # Fig. 4b mouse-level detail (24 regions x 2 epochs)
    rr_raw = pd.read_csv(VAL / "per_region_rotation.csv")
    regs24 = sorted(fig4b_df["region"].unique())
    fig4b_m = (
        rr_raw[(rr_raw["epoch"].isin(["in_samp", "in_resp"])) & (rr_raw["region"].isin(regs24))]
        .groupby(["epoch", "region", "mouse"], as_index=False)
        .agg(n_sessions=("session", "nunique"), mean_n_u=("n_u", "mean"),
             BB=("BB", "mean"), BG=("BG", "mean"), GG=("GG", "mean"),
             BN=("BN", "mean"), NN=("NN", "mean"),
             rot_G=("rot_G", "mean"), rot_inter=("rot_inter", "mean"))
        .sort_values(["epoch", "region", "mouse"])
    )

    # Fig. 4c mouse-level detail (21 Allen-matched regions, mid 4-6 s, all available recordings)
    bs_raw = pd.read_csv(AUD / "block_signal.csv")
    df_allen = pd.read_csv(ALLEN_CSV)
    src_labels = df_allen["source_acronym"].astype(str).tolist()
    regs21 = [str(c) for c in df_allen.columns[1:]]
    idx_mat = df_allen.iloc[:, 1:].to_numpy(dtype=float)
    assert src_labels == EXPECTED_ALLEN_SOURCES, f"Unexpected Allen sources (expect AUD variant): {src_labels}"
    assert regs21 == EXPECTED_ALLEN_TARGETS, f"Unexpected Allen targets (expect AUD variant): {regs21}"
    assert idx_mat.shape == (10, 21) and (idx_mat == idx_mat).all()
    assert abs(idx_mat[0, regs21.index("AON")] - 0.272963000075646) < 1e-12, "AON->AON sentinel mismatch"
    assert abs(idx_mat[src_labels.index("AUD"), regs21.index("AUD")] - 0.153826466550867) < 1e-12, "AUD->AUD sentinel mismatch"
    aon_map = dict(zip(regs21, [float(v) for v in idx_mat[src_labels.index("AON")]]))
    bs_mid = bs_raw[(bs_raw["epoch"] == "mid") & (bs_raw["region"].isin(regs21))].copy()
    bs_mid["B_minus_D"] = bs_mid["B"] - bs_mid["D"]
    bs_mid["within_mean"] = 0.5 * (bs_mid["G"] + bs_mid["N"])
    fig4c_m = (
        bs_mid.groupby(["region", "mouse"], as_index=False)
        .agg(n_sessions=("session", "nunique"), min_n_u=("n", "min"), max_n_u=("n", "max"),
             B=("B", "mean"), D=("D", "mean"), B_minus_D=("B_minus_D", "mean"),
             overlap=("overlap", "mean"), within_mean=("within_mean", "mean"))
        .sort_values(["region", "mouse"])
    )
    fig4c_m.insert(2, "aon_density", fig4c_m["region"].map(aon_map))

    # Fig. 4d mouse-level detail (N = 9 mice, matched & pre-match full-Olf6)
    mv_d = fig4_cache["panel_d"]["mouse_values"]
    fig4d_m = pd.DataFrame({"mouse": fig4_cache["panel_d"]["mice"], **mv_d})

    sheets = [
        ("Fig1b_TableS1", ts1),
        ("Fig1c_Lick250ms", lb_c),
        ("Fig1c_LickCounts", fig1c_counts_df),
        ("Fig1d_Behavior3Cond", beh_d),
        ("Fig1e_2x2Outcomes", b2_e),
        ("Fig1e_PairedSens", psens),
        ("Fig1e_PairedFA_CR", fig1e_paired_df),
        ("Fig1e_FA_CountMatch14d", fig1e_size_df),
        ("Fig2b_AllCrossCond", fig2b_df),
        ("Fig2b_OuterPerm4999", perm_ls),
        ("Fig2c_Olf6Bins250ms", b_olf6),
        ("Fig2d_Olf6Olf5Paired", fig2d_df),
        ("Fig2e_StrictNoLick", fig2e_df),
        ("Fig3a_CrossVsWithin", fig3a_df),
        ("Fig3b_InteractionAndPerm", fig3b_df),
        ("Fig3c_AlignmentAndFixedAxis", fig3c_df),
        ("Fig3d_SensitivityForest", fig3d_df),
        ("Fig4a_RegionAtlasBD", fig4a_df),
        ("Fig4a_MouseLevel", fig4a_m),
        ("Fig4b_RegionDualMetric", fig4b_df),
        ("Fig4b_MouseLevel", fig4b_m),
        ("Fig4c_AonGradient21", fig4c_df),
        ("Fig4c_MouseLevel", fig4c_m),
        ("Fig4d_BaselineMatched", fig4d_df),
        ("Fig4d_MouseLevel", fig4d_m),
    ]
    write_xlsx(sheets, OUT_XLSX)
    print(f"Exported valid OOXML workbook: {OUT_XLSX} ({OUT_XLSX.stat().st_size:,} bytes)")
    for sname, df in sheets:
        print(f"  Sheet '{sname}': {len(df)} rows x {len(df.columns)} cols")


if __name__ == "__main__":
    main()
