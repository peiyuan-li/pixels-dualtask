"""Build publication-grade, filterable Table_S2_Complete_Statistics.xlsx (v2.2, 2026-12-21 PST).

Run with: <build-python> -B (uses stdlib zip/xml reader + pandas + numpy + scipy + xlsxwriter).
Does NOT modify any frozen Source Data workbook, figure, validation CSV, or v1 snapshot.
Pulls every mouse-level statistic (N, m, pos/m, pos/N, W, mean, SEM, 95% t CI, exact two-sided
paired Wilcoxon p) dynamically from deliverable Source Data sheets and archived companion tables,
and embeds the 5 small companion datasets as self-contained sheets (9 sheets total).
"""
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
import os
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy import stats
import xlsxwriter

ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[1])))
VAL = ROOT / "validation"
SUPP = ROOT / "analysis_supp_20261218" / "step2_final_figures"
_INPUTS_AUDIT = os.environ.get("DUALTASK_INPUTS_AUDIT_DIR")
if _INPUTS_AUDIT:
    _IA = Path(_INPUTS_AUDIT)
    AUD1 = _IA
    AUDS2 = _IA
    AUD_FM = _IA
else:
    _IA_LOCAL = ROOT / "inputs_audit"
    if _IA_LOCAL.exists():
        AUD1 = _IA_LOCAL
        AUDS2 = _IA_LOCAL
        AUD_FM = _IA_LOCAL
    else:
        AUD1 = ROOT / "audit" / "Fig1_revision_20261218_v2"
        AUDS2 = ROOT / "audit" / "FigS2_review_20261218_v1"
        AUD_FM = ROOT / "audit" / "FullManuscript_review_20261220_v1"

SRC_MAIN = ROOT / "figures" / "Source_Data_Fig1_to_Fig4.xlsx"
SRC_SUPP = ROOT / "figures" / "Source_Data_Supplementary_FigS1_to_FigS4.xlsx"
OUT = ROOT / "figures" / "Table_S2_Complete_Statistics.xlsx"

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def read_xlsx_sheet(path: Path, sheet_name: str) -> pd.DataFrame:
    """Zero-dependency OOXML worksheet reader returning a typed pandas DataFrame."""
    with zipfile.ZipFile(path, "r") as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = {
            el.attrib["Id"]: el.attrib["Target"]
            for el in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        }
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", NS):
                ss.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
        tgt = None
        for sh in wb.findall(".//m:sheet", NS):
            if sh.attrib["name"] == sheet_name:
                rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
                tgt = rels[rid].lstrip("/")
                if not tgt.startswith("xl/"):
                    tgt = "xl/" + tgt
                break
        if tgt is None:
            raise KeyError(f"Sheet {sheet_name!r} not found in {path.name}")
        root = ET.fromstring(z.read(tgt))
        rows = []
        for row_el in root.findall(".//m:sheetData/m:row", NS):
            vals = {}
            max_c = 0
            for c in row_el.findall("m:c", NS):
                ref = c.attrib.get("r", "")
                m = re.match(r"([A-Z]+)", ref)
                if m:
                    col_idx = 0
                    for ch in m.group(1):
                        col_idx = col_idx * 26 + (ord(ch) - 64)
                    col_idx -= 1
                else:
                    col_idx = len(vals)
                max_c = max(max_c, col_idx + 1)
                t = c.attrib.get("t")
                v = c.find("m:v", NS)
                is_ = c.find("m:is", NS)
                if t == "s" and v is not None:
                    vals[col_idx] = ss[int(v.text)]
                elif t == "inlineStr" and is_ is not None:
                    vals[col_idx] = "".join(x.text or "" for x in is_.iter(f"{{{NS['m']}}}t"))
                elif t == "b" and v is not None:
                    vals[col_idx] = v.text == "1"
                elif v is not None:
                    vals[col_idx] = v.text
                else:
                    vals[col_idx] = None
            rows.append([vals.get(i) for i in range(max_c)])
    if not rows:
        return pd.DataFrame()
    ncols = len(rows[0])
    header = [str(h) if h is not None else f"col{i}" for i, h in enumerate(rows[0])]
    data = [(r + [None] * ncols)[:ncols] for r in rows[1:]]
    df = pd.DataFrame(data, columns=header)
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass
    return df


def exact_wilcoxon(vals, null=0.0):
    """Exact two-sided paired Wilcoxon signed-rank test matching project convention.

    Drops |x - null| <= 1e-12, rounds |x - null| to 12 decimals for exact average-rank
    tie handling, and enumerates all 2^m sign combinations (fallback to scipy if m > 18).
    Returns dict with N, m, pos, neg, W, p, mean, sem, lo, hi.
    """
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return dict(N=0, m=0, pos=0, neg=0, W=np.nan, p=np.nan,
                    mean=np.nan, sem=np.nan, lo=np.nan, hi=np.nan)
    d = arr - null
    mean = float(arr.mean())
    sem = float(arr.std(ddof=1) / np.sqrt(n)) if n >= 2 else np.nan
    if n >= 2 and np.isfinite(sem):
        tcrit = float(stats.t.ppf(0.975, n - 1))
        lo, hi = mean - tcrit * sem, mean + tcrit * sem
    else:
        lo, hi = np.nan, np.nan
    nz = d[np.abs(d) > 1e-12]
    m = int(len(nz))
    pos = int((nz > 0).sum())
    neg = int((nz < 0).sum())
    if m == 0:
        return dict(N=n, m=0, pos=0, neg=0, W=0.0, p=1.0, mean=mean, sem=sem, lo=lo, hi=hi)
    ranks = stats.rankdata(np.round(np.abs(nz), 12), method="average")
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    w_obs = min(w_pos, w_neg)
    if m <= 16:
        tot = float(ranks.sum())
        w_hi = max(w_pos, w_neg)
        cnt = 0
        for signs in product((0, 1), repeat=m):
            s = sum(r for r, b in zip(ranks, signs) if b)
            if s <= w_obs + 1e-12 or s >= w_hi - 1e-12:
                cnt += 1
        p = min(1.0, cnt / (2 ** m))
    else:
        p = float(stats.wilcoxon(nz, method="exact").pvalue)
    return dict(N=n, m=m, pos=pos, neg=neg, W=w_obs, p=float(p), mean=mean, sem=sem, lo=lo, hi=hi)


def holm(ps):
    p = np.asarray(ps, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * np.arange(m, 0, -1))
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def bh(ps):
    p = np.asarray(ps, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def fp(x, *, signed=False, probability=True):
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "—"
    x = float(x)
    if probability and 0 < x < 0.001:
        return f"{x:.6g}"
    rounded = Decimal(str(x)).quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP)
    return format(rounded, "+f" if signed else "f")


def ci_str(lo, hi, dec=4):
    if lo is None or hi is None or (isinstance(lo, (float, np.floating)) and np.isnan(lo)) or (isinstance(hi, (float, np.floating)) and np.isnan(hi)):
        return "—"
    return f"[{lo:+.{dec}f}, {hi:+.{dec}f}]"


# -----------------------------------------------------------------------------
# Load deliverable workbook sheets & archived companion CSVs
# -----------------------------------------------------------------------------
f1d = read_xlsx_sheet(SRC_MAIN, "Fig1d_Behavior3Cond")
f1e = read_xlsx_sheet(SRC_MAIN, "Fig1e_2x2Outcomes")
f1e_sens = read_xlsx_sheet(SRC_MAIN, "Fig1e_PairedSens")
f1e_fa = read_xlsx_sheet(SRC_MAIN, "Fig1e_PairedFA_CR")
f2b = read_xlsx_sheet(SRC_MAIN, "Fig2b_AllCrossCond")
f2c = read_xlsx_sheet(SRC_MAIN, "Fig2c_Olf6Bins250ms")
f2d = read_xlsx_sheet(SRC_MAIN, "Fig2d_Olf6Olf5Paired")
f2e = read_xlsx_sheet(SRC_MAIN, "Fig2e_StrictNoLick")
f3a = read_xlsx_sheet(SRC_MAIN, "Fig3a_CrossVsWithin")
f3c = read_xlsx_sheet(SRC_MAIN, "Fig3c_AlignmentAndFixedAxis")
f3d = read_xlsx_sheet(SRC_MAIN, "Fig3d_SensitivityForest")
f4a_ml = read_xlsx_sheet(SRC_MAIN, "Fig4a_MouseLevel")
f4b_ml = read_xlsx_sheet(SRC_MAIN, "Fig4b_MouseLevel")
f4d_ml = read_xlsx_sheet(SRC_MAIN, "Fig4d_MouseLevel")

s1a_df = read_xlsx_sheet(SRC_SUPP, "FigS1a_EqualWin1s")
s1b_df = read_xlsx_sheet(SRC_SUPP, "FigS1b_FourPools")
s1c_df = read_xlsx_sheet(SRC_SUPP, "FigS1c_FourVarCos")
s2a_df = read_xlsx_sheet(SRC_SUPP, "FigS2a_HitMiss")
s2a_ce = read_xlsx_sheet(SRC_SUPP, "FigS2a_CrossEpoch")
s2c_ov = read_xlsx_sheet(SRC_SUPP, "FigS2c_OuterTestANOVA")
s2c_om = read_xlsx_sheet(SRC_SUPP, "FigS2c_OmegaPairs")

eff = pd.read_csv(AUD_FM / "effects.csv")
pt = pd.read_csv(AUD_FM / "panel_tests.csv")
perm = pd.read_csv(VAL / "permutation_4999.csv")
mts = pd.read_csv(VAL / "multiple_testing_summary.csv")
nolic = pd.read_csv(VAL / "nolic_strict_bit0.csv")
fa_rand_df = pd.read_csv(AUD1 / "FA_randomization.csv")
fa_rand = fa_rand_df.iloc[0]
fa_sz = pd.read_csv(AUD1 / "FA_size_check.csv").groupby("mouse").mean(numeric_only=True).mean()
panel_d = pd.read_csv(AUD1 / "panel_d.csv")
inner_resp = pd.read_csv(AUD1 / "inner_response.csv")
c_raw = pd.read_csv(AUDS2 / "c_raw.csv")
c_sum = pd.read_csv(AUDS2 / "c_summary.csv")
r4a = pd.read_csv(VAL / "region_atlas_fdr_unified.csv")
r4b = pd.read_csv(VAL / "per_region_rotation_unified.csv")
s4a = pd.read_csv(SUPP / "Source_Data_FigS4_panela.csv")
s4b = pd.read_csv(SUPP / "Source_Data_FigS4_panelb.csv")
s4c = pd.read_csv(SUPP / "Source_Data_FigS4_panelc_seeds11.csv")

# Sanity assertions on known audit findings
def get_eff(panel, metric):
    return eff[(eff.panel == panel) & (eff.metric == metric)].iloc[0]

def get_pt(pool, epoch, metric):
    return pt[(pt.pool == pool) & (pt.epoch == epoch) & (pt.metric == metric)].iloc[0]

def get_perm(pool, epoch):
    return perm[(perm.pool == pool) & (perm.epoch == epoch)].iloc[0]

COLS = [
    "ID", "Figure", "Panel", "Pool / Subset", "Window / Epoch",
    "Comparison / Estimand", "Test Type & Implementation",
    "N (mice)", "m (non-zero)", "Sessions / Blocks / Units",
    "Dir. (pos/m)", "Statistic (W / rho / r)", "Estimate / Effect",
    "95% t CI (mean)", "Raw Exact p", "Adj. Family", "Adjusted p / q",
    "Notes & Caveats", "Deliverable Source (File :: Sheet)"
]

def mkrow(rid, fig, panel, pool, win, comp, test, n_mice, m_nz, sample, direc, stat, est, ci, raw_p, fam, adj_p, notes, src):
    return dict(zip(COLS, [
        rid, fig, panel, pool, win, comp, test,
        n_mice, m_nz, sample, direc, stat, est, ci, raw_p, fam, adj_p, notes, src
    ]))

main_rows = []
midx = 1
def add_m(*args):
    global midx
    main_rows.append(mkrow(f"M{midx:03d}", *args))
    midx += 1

# =============================================================================
# MAIN SHEET: Fig. 1
# =============================================================================
add_m("Fig. 1", "1c", "Events-logged subset (M33-M40)", "4-6 s inner delay",
      "Dual trials with >=1 bit-0 lick onset", "Descriptive rising-edge count (30 kHz 5-bit events.hdf5, bit 0)",
      7, "—", "23 sess; 3,510 all (3,509 valid outer-test)", "7/7 mice = 0", "—",
      "0 / 3,510 (0 events); valid: 0 / 3,509", "—", "—", "None", "—",
      "3-4 s: 10/3,510 (15 events); 0-6 s: 37/3,510 (83 events). The events dataset was unavailable in three sessions from M31 and M32.",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig1c_LickCounts")
add_m("Fig. 1", "1c", "Events-logged subset (M33-M40)", "4-6 s inner delay",
      "Blank trials with >=1 bit-0 lick onset", "Descriptive rising-edge count (30 kHz 5-bit events.hdf5, bit 0)",
      7, "—", "23 sess; 1,756 all (1,755 valid outer-test)", "—", "—",
      "20 / 1,756 (61 events); valid: 19 / 1,755 (60 events)", "—", "—", "None", "—",
      "Zero dual-task licking in 4-6 s does not generalize to Blank trials, 6-7 s, or unmeasured non-lick movements.",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig1c_LickCounts")

# Fig 1c inner response selectivity (both rows directly from inner_response.csv)
ir_26 = inner_resp[inner_resp["sample"] == "26dataset"].iloc[0]
ir_t3 = inner_resp[inner_resp["sample"] == "23T3"].iloc[0]
add_m("Fig. 1", "1c", "All sessions (recorded labels)", "Inner resp (Trials[:,12])",
      "Go vs No-Go inner response rate", "Exact two-sided paired Wilcoxon (nominal, outside 5-metric outer family)",
      int(ir_26["n"]), int(ir_26["n"]), "26 sess; 3,927 dual valid outer-test trials",
      f"{int(ir_26['pos'])}/{int(ir_26['n'])}", "W = 0.0",
      f"{ir_26['Go']*100:.2f}% vs {ir_26['NoGo']*100:.2f}% ({ir_26['diff']*100:+.2f} pp)",
      ci_str(ir_26["lo"]*100, ir_26["hi"]*100, 2), fp(ir_26["p"]),
      "None (outside outer Holm5)", "—",
      "Recorded label matches bit 0 rising edge in [col11+1.0, col11+2.0 s] (0/3,510 mismatches); not equated with water delivery.",
      "Table_S2_Complete_Statistics.xlsx :: Inner_Resp_Selectivity")
add_m("Fig. 1", "1c", "Events-logged subset (T3-aligned)", "[T3+1, T3+2 s]",
      "Go vs No-Go inner response rate (hardware T3)", "Exact two-sided paired Wilcoxon (nominal, outside 5-metric outer family)",
      int(ir_t3["n"]), int(ir_t3["n"]), "23 sess; 3,509 T3-detected dual trials",
      f"{int(ir_t3['pos'])}/{int(ir_t3['n'])}", "W = 0.0",
      f"{ir_t3['Go']*100:.2f}% vs {ir_t3['NoGo']*100:.2f}% ({ir_t3['diff']*100:+.2f} pp)",
      ci_str(ir_t3["lo"]*100, ir_t3["hi"]*100, 2), fp(ir_t3["p"]),
      "None (outside outer Holm5)", "—",
      "Kept distinct from N=9 recorded labels; 293 col11 timestamps shifted <=496 ms (148 valid trials reclassified).",
      "Table_S2_Complete_Statistics.xlsx :: Inner_Resp_Selectivity")

# Fig 1d primary behavior (5 metrics)
for mkey, label, unit, fmt in [
    ("accuracy", "Outer accuracy (No-Go - Go)", "pp", 100),
    ("cr", "Outer correct rejection (No-Go - Go)", "pp", 100),
    ("lick", "Outer lick rate (No-Go - Go)", "pp", 100),
    ("bias", "Outer criterion c (No-Go - Go)", "c", 1),
    ("dp", "Outer sensitivity d' (No-Go - Go)", "d'", 1),
]:
    r = get_eff("1d", mkey)
    est = f"{r['Nogo']*fmt:.2f}% vs {r['Go']*fmt:.2f}% ({r['mean']*fmt:+.2f} pp)" if unit == "pp" else f"{r['Nogo']:.3f} vs {r['Go']:.3f} ({r['mean']:+.3f})"
    ci = ci_str(r["lo"]*fmt, r["hi"]*fmt, 2 if unit == "pp" else 3)
    add_m("Fig. 1", "1d", "All valid outer-test trials", "Outer test (10-11 s)",
          label, "Exact two-sided paired Wilcoxon across mice",
          int(r["n"]), int(r["m"]), "26 sess; 5,890 valid trials (2 col5==6 excluded)",
          f"{int(r['pos'])}/{int(r['m'])}", f"W = {r['W']:.1f}", est, ci, fp(r["p"]),
          "5-metric Holm (Acc, CR, Lick, c, d')", fp(r["holm5"]),
          "None survive Holm5; does not establish equivalence or criterion-only shift. See outer-label sensitivity rows below.",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig1d_Behavior3Cond")

def outer_sensitivity():
    """Reconstruct outcomes by trial, then weight sessions equally within mouse."""
    t = pd.read_csv(AUD1 / "trials.csv")
    valid = t.loc[t.valid].set_index(["session", "row1"])
    logged = valid.loc[valid.hardware]
    assert len(valid) == 5890 and len(logged) == 5264
    assert logged.outer_clock.notna().all() and logged.outer_clock.isin([True, False]).all()
    edges = logged.outer_clock.astype(bool)
    changed = logged.loc[edges != logged.lick]
    audit = pd.read_csv(AUD1 / "outer_discrepancies.csv").set_index(["session", "row1"])
    assert valid.index.is_unique and audit.index.is_unique
    assert len(changed) == 19 and changed.index.sort_values().equals(audit.index.sort_values())
    assert changed.lick.equals(audit.outer.reindex(changed.index))
    assert edges.loc[changed.index].equals(audit.edge.reindex(changed.index))
    rebuilt = valid.copy()
    rebuilt.loc[logged.index, "lick"] = edges
    result = {}
    for group, trials in [("23_edge_plus_3_original", rebuilt), ("original_23", logged),
                          ("edge_23", rebuilt.loc[logged.index])]:
        rows = []
        for (mouse, session, cond), block in trials.reset_index().groupby(["mouse", "session", "cond"]):
            paired, lick = block.paired, block.lick
            hits, false_alarms = lick[paired], lick[~paired]
            assert len(hits) and len(false_alarms)
            zh, zf = [stats.norm.ppf((a.sum() + 0.5) / (len(a) + 1)) for a in (hits, false_alarms)]
            rows.append(dict(mouse=mouse, cond=cond, acc=(paired == lick).mean(),
                             cr=1 - false_alarms.mean(), lick=lick.mean(),
                             c=-(zh + zf) / 2, dprime=zh - zf))
        means = pd.DataFrame(rows).groupby(["mouse", "cond"]).mean().unstack()
        tests = {}
        for metric in ("acc", "cr", "lick", "c", "dprime"):
            values = means[metric]
            st = exact_wilcoxon(values["No-Go"] - values["Go"])
            st.update(Blank=values.Blank.mean(), NoGo=values["No-Go"].mean(), Go=values.Go.mean(),
                      diff=st["mean"], n=st["N"])
            tests[metric] = st
        for (metric, st), adjusted in zip(tests.items(), holm([s["p"] for s in tests.values()])):
            st["holm"] = adjusted
            ref = panel_d[(panel_d.label == group) & (panel_d.metric == metric)]
            assert len(ref) == 1
            for key in ("Blank", "Go", "NoGo", "diff", "sem", "lo", "hi", "n", "pos", "neg", "p", "holm"):
                assert abs(st[key] - ref.iloc[0][key]) < 1e-12, (group, metric, key)
            result[group, metric] = st
    return result


sensitivity = outer_sensitivity()
# Fig 1d outer-label sensitivity (ALL 3 groups x 5 metrics = 15 rows!)
for grp, grp_lbl, sess_txt in [
    ("23_edge_plus_3_original", "23 rising-edge + 3 original sessions", "26 sess; 5,890 valid trials (19 rebuilt mismatches)"),
    ("original_23", "Events-logged 23 sessions (original labels)", "23 sess (M33-M40); 5,264 valid trials"),
    ("edge_23", "Events-logged 23 sessions (rising-edge rebuilt)", "23 sess (M33-M40); 5,264 valid trials"),
]:
    for mkey, m_lbl, unit, fmt in [
        ("acc", "Outer accuracy (No-Go - Go)", "pp", 100),
        ("cr", "Outer correct rejection (No-Go - Go)", "pp", 100),
        ("lick", "Outer lick rate (No-Go - Go)", "pp", 100),
        ("c", "Outer criterion c (No-Go - Go)", "c", 1),
        ("dprime", "Outer sensitivity d' (No-Go - Go)", "d'", 1),
    ]:
        rr = sensitivity[grp, mkey]
        est = f"{rr['NoGo']*fmt:.2f}% vs {rr['Go']*fmt:.2f}% ({rr['diff']*fmt:+.2f} pp)" if unit == "pp" else f"{rr['NoGo']:.3f} vs {rr['Go']:.3f} ({rr['diff']:+.3f})"
        ci = ci_str(rr["lo"]*fmt, rr["hi"]*fmt, 2 if unit == "pp" else 3)
        add_m("Fig. 1", "1d (sens.)", grp_lbl, "Outer test (10-11 s)",
              f"{m_lbl} [{grp}]", "Exact two-sided paired Wilcoxon across mice",
              int(rr["n"]), int(rr["pos"] + rr["neg"]), sess_txt,
              f"{int(rr['pos'])}/{int(rr['pos'] + rr['neg'])}", f"W = {rr['W']:.1f}", est, ci, fp(rr["p"]),
              "5-metric Holm within definition", fp(rr["holm"]),
              "Sensitivity check for 19 trials with ongoing licking at outer-response window onset (bit 0 rising edge vs state == 1).",
              "Table_S2_Complete_Statistics.xlsx :: Outer_Label_Sens_20")

# Fig 1e main 4 cells — SPLIT into single-comparison rows computed directly from Fig1e_2x2Outcomes!
f1e_all26 = f1e[f1e.defn == "col12_all26"].copy()
f1e_piv_lick = f1e_all26.groupby(["mouse", "cell"])["out_lick"].mean().unstack()
f1e_piv_dp = f1e_all26[f1e_all26.both_outer_classes == 1].groupby(["mouse", "cell"])["dprime_complete"].mean().unstack()
f1e_piv_c = f1e_all26[f1e_all26.both_outer_classes == 1].groupby(["mouse", "cell"])["c_complete"].mean().unstack()

for c_a, c_b, label_pair, note_extra in [
    ("Go_Hit", "Blank", "Go_Lick (1,301) - Blank (1,963)", "Post-hoc stratification by Trials[:,12]."),
    ("Go_Hit", "Go_Miss", "Go_Lick (1,301) - Go_NoLick (661)", "Go_NoLick SDT uses 25 sess / 660 trials (M39_20201210_g0 has 1 trial): c=+0.472."),
]:
    for piv, mk, unit, fmt in [
        (f1e_piv_lick, "outer lick rate", "pp", 100),
        (f1e_piv_dp, "d'", "d'", 1),
        (f1e_piv_c, "criterion c", "c", 1),
    ]:
        sub = piv[[c_a, c_b]].dropna()
        st = exact_wilcoxon(sub[c_a] - sub[c_b])
        est = f"{sub[c_a].mean()*fmt:.2f}% vs {sub[c_b].mean()*fmt:.2f}% ({st['mean']*fmt:+.2f} pp)" if unit == "pp" else f"{sub[c_a].mean():.3f} vs {sub[c_b].mean():.3f} ({st['mean']:+.3f})"
        sess_txt = "26 sess (main cells)" if (mk == "outer lick rate" or c_b == "Blank") else "26 vs 25 sess (Go_NoLick SDT: 660 trials)"
        add_m("Fig. 1", "1e", "Exploratory 2x2 (recorded labels)", "Outer test",
              f"{label_pair}: {mk}", "Exact two-sided paired Wilcoxon (nominal, exploratory)",
              st["N"], st["m"], sess_txt, f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
              est, ci_str(st["lo"]*fmt, st["hi"]*fmt, 2 if unit == "pp" else 3), fp(st["p"]),
              "None (exploratory)", "—", note_extra,
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig1e_2x2Outcomes")

# Strict common 25-session Go_Lick vs Go_NoLick SDT (d' and c)
f1e_both = f1e_all26[(f1e_all26.cell.isin(["Go_Hit", "Go_Miss"])) & (f1e_all26.both_outer_classes == 1)]
common_sess = set(f1e_both[f1e_both.cell == "Go_Hit"]["session"]) & set(f1e_both[f1e_both.cell == "Go_Miss"]["session"])
assert len(common_sess) == 25, f"Expected 25 common sess, got {len(common_sess)}"
f1e_c25 = f1e_both[f1e_both.session.isin(common_sess)]
for col, mk in [("dprime_complete", "d'"), ("c_complete", "criterion c")]:
    piv = f1e_c25.groupby(["mouse", "cell"])[col].mean().unstack().dropna()
    st = exact_wilcoxon(piv["Go_Hit"] - piv["Go_Miss"])
    add_m("Fig. 1", "1e (sens.)", "Common 25-session SDT subset", "Outer test",
          f"Go_Lick - Go_NoLick (common 25 sess): {mk}", "Exact two-sided paired Wilcoxon (nominal, exploratory)",
          st["N"], st["m"], "25 identical sess (excl. M39_20201210_g0)", f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          f"{piv['Go_Hit'].mean():.3f} vs {piv['Go_Miss'].mean():.3f} ({st['mean']:+.3f})",
          ci_str(st["lo"], st["hi"], 3), fp(st["p"]), "None (sensitivity)", "—",
          "Strict common-session check excluding M39_20201210_g0 (1 Go_NoLick trial).",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig1e_2x2Outcomes")

# Fig 1e 3-definition sensitivity — SPLIT into 3 rows computed from Fig1e_PairedSens!
for defn, dlbl, sess_txt in [
    ("original_col12", "recorded labels (Trials[:,12])", "23 sess (M33-M40)"),
    ("t3_onset_1_2s", "hardware T3 + [1, 2] s", "22 sess (M33-M40)"),
    ("bit0_65_80s", "fixed [6.5, 8.0] s", "22 sess (M33-M40)"),
]:
    sub = f1e_sens[f1e_sens.definition == defn].groupby("mouse")["out_lick_diff"].mean()
    st = exact_wilcoxon(sub.values)
    assert st["N"] == 7, f"Expected N=7 for {defn}, got {st['N']}"
    add_m("Fig. 1", "1e", "Inner-response definition sensitivity", "Outer test",
          f"Go_Lick - Go_NoLick outer lick ({dlbl})", "Exact two-sided paired Wilcoxon (nominal)",
          st["N"], st["m"], sess_txt, f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          f"{st['mean']*100:+.2f} pp", ci_str(st["lo"]*100, st["hi"]*100, 2), fp(st["p"]),
          "None (exploratory)", "—",
          "The events dataset was unavailable in three sessions from M31 and M32.",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig1e_PairedSens")

# Fig 1e paired 14-sess CR vs FA (exact W, CI, p from Fig1e_PairedFA_CR)
for col_cr, col_fa, col_d, mk, unit, fmt, note_fa in [
    ("CR_out_lick", "FA_out_lick", "delta_out_lick", "outer lick rate", "pp", 100, "Sparse FA subset (69 of 79 total FA across 19 sess). Exact 1/32 = 0.03125."),
    ("CR_c", "FA_c", "delta_c", "criterion c", "c", 1, "Sparse FA subset; log-linear correction (+0.5 numerator, +1 denominator; Hautus 1995)."),
    ("CR_dprime", "FA_dprime", "delta_dprime", "observed d' difference", "d'", 1, "Analysis 1 of 3: raw observed FA - CR d' difference (-1.14726); exact 1/32 = 0.03125 (0.0313 text / 0.0312 frozen Fig. 1e image)."),
]:
    st = exact_wilcoxon(f1e_fa[col_d].values)
    est = f"{f1e_fa[col_fa].mean()*fmt:.2f}% vs {f1e_fa[col_cr].mean()*fmt:.2f}% ({st['mean']*fmt:+.2f} pp)" if unit == "pp" else f"{f1e_fa[col_fa].mean():.3f} vs {f1e_fa[col_cr].mean():.3f} ({st['mean']:+.3f})"
    add_m("Fig. 1", "1e", "Paired CR vs FA (identical 14 sess)", "Outer test",
          f"NoGo_FA (69) - NoGo_CR (1,031): {mk}", "Exact two-sided paired Wilcoxon (nominal)",
          st["N"], st["m"], "14 identical sess", f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          est, ci_str(st["lo"]*fmt, st["hi"]*fmt, 2 if unit == "pp" else 3), fp(st["p"]),
          "None (exploratory)", "—", note_fa,
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig1e_PairedFA_CR")

# Separated FA diagnostics (NO null interval disguised inside 95% t CI column!)
add_m("Fig. 1", "1e", "Paired CR vs FA (identical 14 sess)", "Outer test",
      "Conditional randomization test of OBSERVED FA-CR d' (-1.14726)",
      "100,000 conditional hypergeometric perms within session x outer class (seed=20261218; two-tailed min(1, 2*min(pL, pR)))",
      6, "—", "14 identical sess (69 FA vs 1,031 CR)", "—", f"obs = {fp(fa_rand['observed'], probability=False)}",
      f"null mean = {fp(fa_rand['null_mean'], probability=False)}",
      "—", fp(fa_rand['p_two_tails']),
      "None (standalone diagnostic)", "—",
      f"Analysis 2 of 3: tests observed -1.14726 (distinct from -0.545 count-match). Null 95% interval (not a 95% t CI for mean): [{fp(fa_rand['null_q025'], probability=False)}, {fp(fa_rand['null_q975'], probability=False)}]. Preserves FA count and total outer licks per session x outer class.",
      "Table_S2_Complete_Statistics.xlsx :: FA_Randomization_100k")

add_m("Fig. 1", "1e", "Paired CR vs FA (identical 14 sess)", "Outer test",
      "Exact hypergeometric count-matched CR expected d' & FA-CR gap",
      "Exact hypergeometric expectation (analytical finite-sample log-linear shrinkage diagnostic)",
      6, "—", "14 identical sess (69 FA vs 1,031 CR)", "6/6 neg", "—",
      f"CR exp d' {fa_sz['CR_expected_equal_n_dp']:.3f} (from {fa_sz['CR_dp']:.3f}); FA - CR_exp = {fa_sz['equal_n']:+.3f}",
      "—", "— (expectation)", "None (analytical expectation)", "—",
      "Analysis 3 of 3: distinct from randomization test above; matching CR count to FA count shrinks log-linear d' difference from -1.147 to -0.545.",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig1e_FA_CountMatch14d")

# =============================================================================
# MAIN SHEET: Fig. 2
# =============================================================================
_bd_eps = [("base","-3..-1 s"),("early","1-3 s"),("in_samp","3-4 s"),("mid","4-6 s"),("in_resp","6-7 s"),("late79","7-9 s"),("late89","8-9 s (nested in 7-9 s)")]
_bd_ps = [float(get_eff("2b", ep)["p"]) for ep, _ in _bd_eps]
_bd_h7 = {ep: v for (ep, _), v in zip(_bd_eps, holm(_bd_ps))}
for ep, wlbl in _bd_eps:
    r = get_eff("2b", ep)
    add_m("Fig. 2", "2b", "ALL (22,685 cum. units)", wlbl,
          "Cross-condition BD = (BG+BN)/2 vs 0.50", "Exact two-sided paired Wilcoxon vs 0.50",
          int(r["n"]), int(r["m"]), "26 sess; 242 balanced blocks (5,808 trials)",
          f"{int(r['pos'])}/{int(r['m'])}", f"W = {r['W']:.1f}",
          f"{r['mean']:.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]), fp(r["p"]),
          "Exploratory Holm7", fp(_bd_h7[ep]),
          "Independent decoder per epoch (not a static axis). Bad-block excl. (M36_20201126_g0 row 216): mid 0.6072 (p=0.00781), late89 0.5575 (p=0.00391).",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig2b_AllCrossCond")

for ep, wlbl in [("in_samp","3-4 s"),("mid","4-6 s"),("in_resp","6-7 s")]:
    r = pt[(pt.metric == "BB-BD") & (pt.epoch == ep)].iloc[0]
    hmap = {"in_samp":"0.09766","mid":"0.04688","in_resp":"0.02734"}
    add_m("Fig. 2", "2b", "ALL (22,685 cum. units)", wlbl,
          "BB - BD (within-Blank minus cross-condition transfer)", "Exact two-sided paired Wilcoxon vs 0",
          int(r["n"]), int(r["m"]), "26 sess; 242 blocks",
          f"{int(r['pos'])}/{int(r['m'])}", f"W = {r['W']:.1f}",
          f"{r['mean']:+.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]), fp(r["p"]),
          "Exploratory Holm7", hmap[ep],
          "Independent decoder per epoch; compares Blank-tested vs Dual-tested accuracy of same w_B.",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig2b_AllCrossCond")

# Fig 2b inset — SPLIT into 2 rows (4-6 s and 8-9 s)
for wlbl, obs_val in [("4-6 s (mid)", "0.6080"), ("8-9 s (late89)", "0.5588")]:
    add_m("Fig. 2", "2b inset", "ALL (22,685 cum. units)", wlbl,
          f"Conditional outer-sample S1/S2 randomization for BD ({wlbl})",
          "4,999 strata perms (968 session x block x cue x test strata, 2 S1/2 S2 each, seed=38126, one-sided (1+#)/5000)",
          9, "—", "26 sess; 242 blocks; 968 strata", "—", "4-win max stat",
          obs_val, "—", "0.00020", "4-window max-stat (base/early/mid/late89)", "p_max4 = 0.00020",
          "Holds w_B and scores fixed; does not cover all 7 windows or BB-BD. Malformed row 216 falls in Blank (not permuted dual strata).",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig2b_OuterPerm4999; Source_Data_Fig1_to_Fig4.xlsx :: Fig2b_AllCrossCond")

# Fig 2c — SPLIT into ALL 44 INDIVIDUAL 250-ms BINS dynamically from Fig2c_Olf6Bins250ms!
f2c_bins = sorted(f2c["bin"].unique())
assert len(f2c_bins) == 44, f"Expected 44 bins in Fig2c_Olf6Bins250ms, got {len(f2c_bins)}"
f2c_stats = []
for b in f2c_bins:
    sub = f2c[f2c["bin"] == b]
    t_sec = float(sub["t_sec"].iloc[0])
    st = exact_wilcoxon(sub["NG_minus_G"].values)
    f2c_stats.append((int(b), t_sec, st))
f2c_q44 = bh([x[2]["p"] for x in f2c_stats])
assert sum(x[2]["m"] == 8 for x in f2c_stats) == 2, "Expected exactly 2 bins with m=8 (-0.625 s and +0.875 s)"
for (b, t_sec, st), qv in zip(f2c_stats, f2c_q44):
    add_m("Fig. 2", "2c", "Olf6 (3,521 units)", f"bin {b} ({t_sec:+.3f} s)",
          f"BN - BG at {t_sec:+.3f} s (250-ms descriptive bin)",
          "Exact two-sided paired Wilcoxon vs 0 + 44-bin BH FDR",
          st["N"], st["m"], "22 sess; 205 blocks",
          f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          f"{st['mean']:+.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]),
          fp(st["p"]), "44-bin BH FDR", fp(qv),
          "Strictly descriptive (no onset latency claim). Exact zero difference excluded when m < N." if st["m"] < st["N"] else "Strictly descriptive (no onset latency claim).",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig2c_Olf6Bins250ms")

# Fig 2d
holm8_2d = {
    ("olf6","in_samp"):"0.03125", ("olf6","mid"):"0.03125", ("olf6","in_resp"):"0.04688", ("olf6","late79"):"1.00000",
    ("olf5","in_samp"):"0.03125", ("olf5","mid"):"0.03125", ("olf5","in_resp"):"0.08203", ("olf5","late79"):"1.00000",
}
for pool, units_lbl in [("olf6","3,521 u"),("olf5","2,810 u (excl. PIR)")]:
    for ep, wlbl in [("in_samp","3-4 s"),("mid","4-6 s"),("in_resp","6-7 s"),("late79","7-9 s")]:
        r = get_eff("2d", f"{pool} {ep}")
        add_m("Fig. 2", "2d", f"{pool.upper()} ({units_lbl})", wlbl,
              "BN - BG (Blank-trained transfer gap)", "Exact two-sided paired Wilcoxon vs 0",
              int(r["n"]), int(r["m"]), "22 sess; 205 blocks",
              f"{int(r['pos'])}/{int(r['m'])}", f"W = {r['W']:.1f}",
              f"{r['mean']:+.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]), fp(r["p"]),
              "Post-hoc Holm8 (2 pools x 4 windows)", holm8_2d[(pool,ep)],
              "Olf5 6-7 s does not pass Holm8 (0.08203); never generalize Olf5 or 0-6 s lick exclusion across all epochs.",
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig2d_Olf6Olf5Paired")

pr_2d = get_perm("olf6", "in_samp")
add_m("Fig. 2", "2d", "Olf6 (3,521 u)", "3-4 s",
      "BN - BG cue-label exchangeability permutation", "4,999 within-(session, block, sample) Go/No-Go perms (seed=20261217, two-sided)",
      9, "—", "22 sess; 205 blocks", "—", "perm p2",
      f"{pr_2d['obs_cue_diff']:+.4f}", "—", fp(pr_2d["p2_cue_diff"]), "None (single window)", "—",
      "Tests H0: exchangeability of Go and No-Go labels inside matched blocks.",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig3b_InteractionAndPerm (obs_cue_diff, p2_cue_diff)")

r_bbbn = get_eff("2d", "BB-BN")
add_m("Fig. 2", "2d", "Olf6 (3,521 u)", "3-4 s",
      "BB - BN (Blank minus No-Go transfer)", "Exact two-sided paired Wilcoxon vs 0",
      int(r_bbbn["n"]), int(r_bbbn["m"]), "22 sess; 205 blocks",
      f"{int(r_bbbn['pos'])}/{int(r_bbbn['m'])}", f"W = {r_bbbn['W']:.1f}",
      f"{r_bbbn['mean']:+.4f} +/- {r_bbbn['sem']:.4f}", ci_str(r_bbbn["lo"], r_bbbn["hi"]), fp(r_bbbn["p"]),
      "Post-hoc Holm4", "0.10938",
      "Smaller than BB-BG (+0.1789, Holm4=0.0156) and did not survive Holm4 correction.",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig2d_Olf6Olf5Paired")

# Verify (BN-BG)_{3-4s} - (BN-BG)_{1-3s} directly from Fig3a_CrossVsWithin (olf6) + Fig2d_Olf6Olf5Paired!
olf6_3a = f3a[f3a.pool == "olf6"].copy()
olf6_3a["BN_minus_BG"] = olf6_3a["BN"] - olf6_3a["BG"]
p_early_bnbg = olf6_3a[olf6_3a.epoch == "early"].groupby("mouse")["BN_minus_BG"].mean()
p_ins_bnbg = olf6_3a[olf6_3a.epoch == "in_samp"].groupby("mouse")["BN_minus_BG"].mean()
st_step = exact_wilcoxon((p_ins_bnbg - p_early_bnbg).values)
add_m("Fig. 2", "2d", "Olf6 (3,521 u)", "3-4 s vs 1-3 s",
      "Post-hoc (BN - BG)_{3-4s} - (BN - BG)_{1-3s}", "Exact two-sided paired Wilcoxon vs 0",
      st_step["N"], st_step["m"], "22 sess; 205 blocks", f"{st_step['pos']}/{st_step['m']}", f"W = {st_step['W']:.1f}",
      f"{st_step['mean']:+.4f} +/- {st_step['sem']:.4f}", ci_str(st_step["lo"], st_step["hi"]), fp(st_step["p"]),
      "Post-hoc Holm6", "0.02344",
      f"Early 1-3 s BN-BG = {p_early_bnbg.mean():+.4f} (from Fig3a_CrossVsWithin). LOAO 3-4 s range: +0.1341 to +0.1603 (>=8/9, nom. p<=0.0078125; 0/24 unified Holm).",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig2d_Olf6Olf5Paired; Fig3a_CrossVsWithin")

# Fig 2e — all 5 epochs (base & early computed directly from nolic_strict_bit0.csv and exported to sheet Fig2e_StrictNoLick_7Ep!)
nolic_strict = nolic[(nolic["mode"] == "strict_nolic_0_6s") & (nolic["pool"] == "olf6")].copy()
for ep, wlbl in [("base","-3..-1 s"),("early","1-3 s")]:
    mvals = nolic_strict[nolic_strict.epoch == ep].groupby("mouse")["BN_minus_BG"].mean()
    st = exact_wilcoxon(mvals.values)
    assert st["N"] == 7 and st["m"] == 6, f"Unexpected Fig2e {ep}: {st}"
    add_m("Fig. 2", "2e", "Olf6 events-logged (M33,M34,M36-M40)", f"{ep} ({wlbl})",
          "BN - BG after train+test [0,6) s bit-0 exclusion", "Exact two-sided paired Wilcoxon vs 0",
          st["N"], st["m"], "19 sess; 179 blocks; 4,234 kept / 62 dropped",
          f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          f"{st['mean']:+.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]), fp(st["p"]),
          "None (negative control)", "—",
          "Negative control on identical strict [0,6) s no-lick subset (embedded as companion sheet in this workbook).",
          "Table_S2_Complete_Statistics.xlsx :: Fig2e_StrictNoLick_7Ep")

for ep, wlbl in [("in_samp","3-4 s"),("mid","4-6 s"),("in_resp","6-7 s")]:
    r_s = get_eff("2e", f"strict_nolic_0_6s {ep} BN_minus_BG")
    r_i = get_eff("2e", f"strict_nolic_0_6s {ep} rot_inter")
    note_s = "Outside [0,6) s lick filter; 6-7 s licking not excluded (0-7 s drops 1,181 trials incl. 1,066 Go)." if ep == "in_resp" else "62/4,296 trials dropped (31 B, 15 G, 16 N); 0 empty cells; separate from Olf5 check."
    add_m("Fig. 2", "2e", "Olf6 events-logged (M33,M34,M36-M40)", wlbl,
          "BN - BG strict [0,6) s train+test no-lick", "Exact two-sided paired Wilcoxon vs 0",
          int(r_s["n"]), int(r_s["m"]), "19 sess; 179 blocks; 4,234 kept", f"{int(r_s['pos'])}/{int(r_s['m'])}",
          f"W = {r_s['W']:.1f}", f"{r_s['mean']:+.4f} +/- {r_s['sem']:.4f}", ci_str(r_s["lo"], r_s["hi"]),
          fp(r_s["p"]), "None (control)", "—", note_s,
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig2e_StrictNoLick; Table_S2_Complete_Statistics.xlsx :: Fig2e_StrictNoLick_7Ep")
    add_m("Fig. 2", "2e", "Olf6 events-logged (M33,M34,M36-M40)", wlbl,
          "Interaction I on same strict [0,6) s no-lick subset", "Exact two-sided paired Wilcoxon vs 0",
          int(r_i["n"]), int(r_i["m"]), "19 sess; 179 blocks; 4,234 kept", f"{int(r_i['pos'])}/{int(r_i['m'])}",
          f"W = {r_i['W']:.1f}", f"{r_i['mean']:+.4f} +/- {r_i['sem']:.4f}", ci_str(r_i["lo"], r_i["hi"]),
          fp(r_i["p"]), "None (sensitivity)", "—",
          "I did not independently reach two-sided p<0.05 in this 7-mouse subset.",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig2e_StrictNoLick")

# =============================================================================
# MAIN SHEET: Fig. 3a-b (split permutation BN-BG & GG-BG into dedicated rows!)
# =============================================================================
for ep, wlbl in [("base","-3..-1 s"),("in_samp","3-4 s"),("in_resp","6-7 s")]:
    r = get_pt("olf6", ep, "GG")
    add_m("Fig. 3", "3a", "Olf6 (3,521 u)", wlbl,
          "Within-Go decoding GG vs 0.50", "Exact two-sided paired Wilcoxon vs 0.50",
          int(r["n"]), int(r["m"]), "22 sess; 205 blocks", f"{int(r['pos'])}/{int(r['m'])}",
          f"W = {r['W']:.1f}", f"{r['mean']:.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]),
          fp(r["p"]), "None (nominal)", "—",
          "Identical held-out Go trials as BG; shows linear decodability, not biological use of weights.",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig3a_CrossVsWithin")

for ep, wlbl in [("in_samp","3-4 s"),("in_resp","6-7 s")]:
    for mk, lbl in [("rot_G","GG - BG (Go training gain)"),("rot_N","NN - BN (No-Go training gain)")]:
        r = get_pt("olf6", ep, mk)
        add_m("Fig. 3", "3b left", "Olf6 (3,521 u)", wlbl, lbl,
              "Exact two-sided paired Wilcoxon vs 0",
              int(r["n"]), int(r["m"]), "22 sess; 205 blocks", f"{int(r['pos'])}/{int(r['m'])}",
              f"W = {r['W']:.1f}", f"{r['mean']:+.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]),
              fp(r["p"]), "None (nominal)", "—",
              "At 3-4 s, GG remains 0.1180 below BB (p=0.00781). Separate p-values do not test cross-epoch difference.",
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig3a_CrossVsWithin")

r_dg = pt[pt.metric == "Direct gain difference"].iloc[0]
add_m("Fig. 3", "3b left", "Olf6 (3,521 u)", "6-7 s minus 3-4 s",
      "Direct difference in Go training gain (GG-BG)_{6-7s} - (GG-BG)_{3-4s}",
      "Exact two-sided paired Wilcoxon vs 0 (Gelman & Stern 2006 check)",
      int(r_dg["n"]), int(r_dg["m"]), "22 sess; 205 blocks", f"{int(r_dg['pos'])}/{int(r_dg['m'])}",
      f"W = {r_dg['W']:.1f}", f"{fp(r_dg['mean'], signed=True, probability=False)} +/- {fp(r_dg['sem'], probability=False)}", ci_str(r_dg["lo"], r_dg["hi"]),
      fp(r_dg["p"]), "None (exploratory direct check)", "—",
      "Uncertain whether Go training gain differed between epochs (cannot claim growth over time).",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig3a_CrossVsWithin")

_ev_keys = [(po, ep) for po in ["olf6","olf5","all","other"] for ep in ["in_samp","in_resp"]]
_ev_ps = [float(get_pt(po, ep, "rot_inter")["p"]) for po, ep in _ev_keys]
ml_holm8 = {k: fp(v) for k, v in zip(_ev_keys, holm(_ev_ps))}

_all16_keys = [(po, ep) for po in ["olf6","olf5","all","other"] for ep in ["in_samp","mid","in_resp","late79"]]
_all16_ps = [float(get_pt(po, ep, "rot_inter")["p"]) for po, ep in _all16_keys]
ml_bh16 = {k: fp(v) for k, v in zip(_all16_keys, bh(_all16_ps))}

pool_sess_desc = {
    "olf6": "22 sess; 205 blocks; 3,521 u",
    "olf5": "22 sess; 205 blocks; 2,810 u",
    "all": "26 sess; 242 blocks; 22,685 u",
    "other": "26 sess; 242 blocks; 19,164 u",
}
for pool in ["olf6","olf5","all","other"]:
    for ep in ["in_samp","mid","in_resp","late79"]:
        r = get_pt(pool, ep, "rot_inter")
        pr = get_perm(pool, ep)
        mr = mts[(mts.panel == "Fig3AB") & (mts.target == f"{pool}_{ep}")].iloc[0]
        adj_perm = f"Holm8={mr['p_holm']:.4f}; BH16={mr['q_bh']:.4f}" if pd.notna(mr["p_holm"]) else f"BH16={mr['q_bh']:.4f}"
        adj_ml = f"Holm8={ml_holm8[(pool,ep)]}; BH16={ml_bh16[(pool,ep)]}" if (pool,ep) in ml_holm8 else f"BH16={ml_bh16[(pool,ep)]}"
        add_m("Fig. 3", "3b right", pool.upper(), ep,
              "Interaction I = (GG-BG)-(NN-BN): mouse-level Wilcoxon",
              "Exact two-sided paired Wilcoxon vs 0 across mice",
              int(r["n"]), int(r["m"]), pool_sess_desc[pool], f"{int(r['pos'])}/{int(r['m'])}",
              f"W = {r['W']:.1f}", f"{r['mean']:+.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]),
              fp(r["p"]), "Mouse-level post-hoc Holm8 / BH16", adj_ml,
              "Shares BN-BG with Fig. 2d (not an independent replication). Pools share mice (Olf5 subset of Olf6 subset of ALL; Olf6 disjoint from Other). Olf6 mouse-level Holm8/BH16 do not pass 0.05.",
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig3b_InteractionAndPerm; Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS1b_FourPools")
        add_m("Fig. 3", "3b right", pool.upper(), ep,
              "Interaction I: within-block Go/No-Go label permutation",
              "4,999 perms inside (session, block, sample) strata, seed=20261217, two-sided (1+#)/(n_valid+1)",
              9, "—", pool_sess_desc[pool], "—", "perm p2",
              f"{pr['obs_rot_inter']:+.4f}", "—", fp(pr["p2_rot_inter"]),
              "Post-hoc Holm8 (event epochs) & BH16 (16 cells) — perm p only", adj_perm,
              "Adjustments apply strictly to permutation p-values of I (right heatmap of Fig. 3b).",
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig3b_InteractionAndPerm")
        add_m("Fig. 3", "3b (anc.)", pool.upper(), ep,
              "BN - BG: within-block Go/No-Go label permutation",
              "4,999 perms inside (session, block, sample) strata, seed=20261217, two-sided (1+#)/(n_valid+1)",
              9, "—", pool_sess_desc[pool], "—", "perm p2",
              f"{pr['obs_cue_diff']:+.4f}", "—", fp(pr["p2_cue_diff"]),
              "None (ancillary permutation)", "—",
              "Split out as single-comparison row from the same 4,999-iteration permutation run.",
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig3b_InteractionAndPerm")
        add_m("Fig. 3", "3b (anc.)", pool.upper(), ep,
              "GG - BG: within-block Go/No-Go label permutation",
              "4,999 perms inside (session, block, sample) strata, seed=20261217, two-sided (1+#)/(n_valid+1)",
              9, "—", pool_sess_desc[pool], "—", "perm p2",
              f"{pr['obs_rot_G']:+.4f}", "—", fp(pr["p2_rot_G"]),
              "None (ancillary permutation)", "—",
              "Split out as single-comparison row from the same 4,999-iteration permutation run.",
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig3b_InteractionAndPerm")

# =============================================================================
# MAIN SHEET: Fig. 3c (EXACT transition windows, W & CI computed dynamically!)
# =============================================================================
for ep, wlbl, h5 in [("early","1-3 s","0.50000"),("in_samp","3-4 s","0.01953"),("mid","4-6 s","0.16406"),("in_resp","6-7 s","0.03125"),("late79","7-9 s","0.50000")]:
    r = get_eff("3c", ep)
    note = "Unclipped ratios (no angle conversion). " + (
        "Excludes M36 (pN<0; M36 Go=+0.5140); paired BG=0.0324 vs BN=0.7844 (avail BG N=9 is 0.0859)."
        if ep == "in_resp" else (
            "Paired BG=0.3469 vs BN=0.9518."
            if ep == "in_samp" else "Mouse-summed cross-block inner products before division."
        )
    )
    add_m("Fig. 3", "3c left", "Olf6 (per-mouse sum -> ratio -> paired diff)", wlbl,
          "Per-mouse paired delta denCos = denCos(B,N) - denCos(B,G)",
          "Exact two-sided paired Wilcoxon vs 0 across valid-denom mice",
          int(r["n"]), int(r["m"]), "22 sess; 205 blocks; 3,521 u", f"{int(r['pos'])}/{int(r['m'])}",
          f"W = {r['W']:.1f}", f"{r['mean']:+.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]),
          fp(r["p"]), "Post-hoc Holm5 (5 epochs)", h5, note,
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig3c_AlignmentAndFixedAxis")

for ep, wlbl in [("in_samp","3-4 s"),("in_resp","6-7 s")]:
    pr = get_perm("olf6", ep)
    add_m("Fig. 3", "3c left", "Olf6 (pooled inner-product sum -> ratio)", wlbl,
          "Pooled-sum delta denCos = denCos_pool(B,N) - denCos_pool(B,G)",
          "4,999 within-(session, block, sample) Go/No-Go perms, seed=20261217, two-sided (1+#)/(n_valid+1)",
          9, "—", "22 sess; 205 blocks; 3,521 u", "—", "perm p2",
          f"{pr['obs_dcos_diff']:+.6f}", "—", fp(pr["p2_dcos_diff"]),
          "None (per-window perm)", "—",
          "Sums inner products and powers across all sessions before dividing; distinct from per-mouse paired delta denCos (+0.6049 / +0.7520).",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig3b_InteractionAndPerm (obs_dcos_diff, p2_dcos_diff)")

# Compute exact mouse-level same-epoch & fixed-early transitions + power diffs from Fig3c_AlignmentAndFixedAxis!
f3c_same = f3c[f3c.ref_mode == "same_epoch"].groupby(["mouse", "epoch"])[["pB", "pG", "pN", "cBG", "cBN", "BG", "BN"]].sum()
f3c_fix = f3c[f3c.ref_mode == "fixed_early_blank"].groupby(["mouse", "epoch"])[["BG", "BN"]].mean()
f3c_same_auc = f3c[f3c.ref_mode == "same_epoch"].groupby(["mouse", "epoch"])[["BG", "BN"]].mean()

def get_dcos(mouse_df, ep, cond):
    out = {}
    for m in sorted(mouse_df.index.get_level_values(0).unique()):
        rr = mouse_df.loc[(m, ep)]
        p_b = rr["pB"]
        p_c = rr["pG"] if cond == "G" else rr["pN"]
        c_bc = rr["cBG"] if cond == "G" else rr["cBN"]
        out[m] = c_bc / np.sqrt(p_b * p_c) if (p_b > 0 and p_c > 0) else np.nan
    return pd.Series(out)

edge_defs = [
    ("Drop1", "early", "in_samp", "1-3 -> 3-4 s"),
    ("Reb1", "in_samp", "mid", "3-4 -> 4-6 s"),
    ("Drop2", "mid", "in_resp", "4-6 -> 6-7 s"),
    ("Reb2", "in_resp", "late79", "6-7 -> 7-9 s"),
]
edge_stats = []
for ename, e1, e2, wtxt in edge_defs:
    d_bg = (get_dcos(f3c_same, e2, "G") - get_dcos(f3c_same, e1, "G")).dropna()
    edge_stats.append((ename, wtxt, exact_wilcoxon(d_bg.values)))
edge_h4 = holm([x[2]["p"] for x in edge_stats])
for (ename, wtxt, st), hv in zip(edge_stats, edge_h4):
    # Unified 5-decimal half-up rounding for exact 1/64 = 0.015625 -> 0.01563
    add_m("Fig. 3", "3c left", "Olf6", wtxt,
          f"Same-epoch {ename}: delta denCos(B,G)", "Exact two-sided paired Wilcoxon vs 0",
          st["N"], st["m"], "22 sess; 205 blocks; 3,521 u", f"{st['pos']}/{st['m']}",
          f"W = {st['W']:.1f}", f"{st['mean']:+.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]),
          fp(st['p']),
          "Post-hoc Holm4 (4 edges)",
          fp(hv),
          "Only Drop1 survives Holm4 (0.01563; exact 1/64=0.015625); Reb1/Drop2/Reb2 all 0.05859 (do not claim two confirmed rebounds).",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig3c_AlignmentAndFixedAxis")

# Fixed early 1-3 s template edges + Same-minus-Fixed direct comparisons (EXACT windows!)
for ename, e1, e2, wtxt, extra_note in [
    ("Drop1", "early", "in_samp", "1-3 -> 3-4 s", "AUC scale; fixed w_B trained on 1-3 s Blank."),
    ("Reb1", "in_samp", "mid", "3-4 -> 4-6 s", "No confirmed rebound on fixed 1-3 s template."),
    ("Reb2", "in_resp", "late79", "6-7 -> 7-9 s", "No confirmed rebound; 6-7 s fixed-template BN-BG = +0.0018, p=0.82031."),
]:
    v_fix = (f3c_fix.xs(e2, level=1)["BG"] - f3c_fix.xs(e1, level=1)["BG"]).dropna()
    st_f = exact_wilcoxon(v_fix.values)
    add_m("Fig. 3", "3c right", "Olf6 (3,521 u)", wtxt,
          f"Fixed early 1-3 s template: {ename} (BG AUC)", "Exact two-sided paired Wilcoxon vs 0",
          st_f["N"], st_f["m"], "22 sess; 205 blocks", f"{st_f['pos']}/{st_f['m']}",
          f"W = {st_f['W']:.1f}", f"{st_f['mean']:+.4f} +/- {st_f['sem']:.4f}", ci_str(st_f["lo"], st_f["hi"]),
          fp(st_f["p"]), "None (control)", "—", extra_note,
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig3c_AlignmentAndFixedAxis")

for ename, e1, e2, wtxt in [("Reb1", "in_samp", "mid", "3-4 -> 4-6 s"), ("Reb2", "in_resp", "late79", "6-7 -> 7-9 s")]:
    v_same = (f3c_same_auc.xs(e2, level=1)["BG"] - f3c_same_auc.xs(e1, level=1)["BG"])
    v_fix = (f3c_fix.xs(e2, level=1)["BG"] - f3c_fix.xs(e1, level=1)["BG"])
    st_sf = exact_wilcoxon((v_same - v_fix).dropna().values)
    add_m("Fig. 3", "3c right", "Olf6 (3,521 u)", wtxt,
          f"Same-epoch minus Fixed-early template: {ename} (BG AUC)", "Exact two-sided paired Wilcoxon vs 0",
          st_sf["N"], st_sf["m"], "22 sess; 205 blocks", f"{st_sf['pos']}/{st_sf['m']}",
          f"W = {st_sf['W']:.1f}", f"{st_sf['mean']:+.4f} +/- {st_sf['sem']:.4f}", ci_str(st_sf["lo"], st_sf["hi"]),
          fp(st_sf["p"]), "None (exploratory direct check)", "—",
          f"Direct template comparison (same {v_same.mean():+.4f} vs fixed {v_fix.mean():+.4f}).",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig3c_AlignmentAndFixedAxis")

# 6-7 s signal power comparisons (exact window 6-7 s!)
p_raw_diff = (f3c_same.xs("in_resp", level=1)["pN"] - f3c_same.xs("in_resp", level=1)["pG"]).dropna()
st_pr = exact_wilcoxon(p_raw_diff.values)
add_m("Fig. 3", "3c (power)", "Olf6 (3,521 u)", "6-7 s (in_resp)",
      "6-7 s cross-block signal power pN - pG", "Exact two-sided paired Wilcoxon vs 0",
      st_pr["N"], st_pr["m"], "22 sess; 205 blocks", f"{st_pr['pos']}/{st_pr['m']}",
      f"W = {st_pr['W']:.1f}", f"{st_pr['mean']:+.4f} +/- {st_pr['sem']:.4f}", ci_str(st_pr["lo"], st_pr["hi"]),
      fp(st_pr["p"]), "None (control)", "—",
      "G/B = 0.442, N/B = 0.485. Wide CI: signal strength or noise differences are not ruled out.",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig3c_AlignmentAndFixedAxis")

p_norm_diff = ((f3c_same.xs("in_resp", level=1)["pN"] - f3c_same.xs("in_resp", level=1)["pG"]) / f3c_same.xs("in_resp", level=1)["pB"]).dropna()
st_pn = exact_wilcoxon(p_norm_diff.values)
add_m("Fig. 3", "3c (power)", "Olf6 (3,521 u)", "6-7 s (in_resp)",
      "6-7 s normalized power (pN - pG)/pB", "Exact two-sided paired Wilcoxon vs 0",
      st_pn["N"], st_pn["m"], "22 sess; 205 blocks", f"{st_pn['pos']}/{st_pn['m']}",
      f"W = {st_pn['W']:.1f}", f"{st_pn['mean']:+.4f} +/- {st_pn['sem']:.4f}", ci_str(st_pn["lo"], st_pn["hi"]),
      fp(st_pn["p"]), "None (control)", "—",
      "Wide CI: imprecisely estimated; cannot claim equal power.",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig3c_AlignmentAndFixedAxis")

# =============================================================================
# MAIN SHEET: Fig. 3d (exact 22 sess / 205 blocks / 3,521 or 3,415 QC)
# =============================================================================
for tag, lbl, u_n in [
    ("sqrt_all_gap0", "Main (sqrt, |k-j|>0)", "3,521 u"),
    ("sqrt_all_gap1", "Adjacent blocks excluded (|k-j|>1 in AUC & cross_block_dot)", "3,521 u"),
    ("raw_all_gap0", "Raw firing rate (untransformed)", "3,521 u"),
    ("sqrt_qc_gap0", "Waveform QC (SU_id-matched goodWaveform==1)", "3,415 u"),
]:
    for ep, wlbl in [("in_samp","3-4 s"),("in_resp","6-7 s")]:
        r = pt[pt.metric == f"I {tag}"].query("epoch == @ep").iloc[0]
        add_m("Fig. 3", "3d", f"Olf6 ({lbl})", wlbl,
              f"Interaction I ({lbl})", "Exact two-sided paired Wilcoxon vs 0",
              int(r["n"]), int(r["m"]), f"22 sess; 205 blocks; {u_n}",
              f"{int(r['pos'])}/{int(r['m'])}", f"W = {r['W']:.1f}",
              f"{r['mean']:+.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]),
              fp(r["p"]), "None (sensitivity)", "—",
              "Subset denominator is 9 mice, 22 Olf6 sessions, and 205 balanced blocks.",
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig3d_SensitivityForest")

# =============================================================================
# MAIN SHEET: Fig. 4a (DYNAMIC m, pos/m, pos/N, W, 95% t CI — fixes EPd mid m=8!)
# =============================================================================
r4a_full_rows = []
for _, rr in r4a.sort_values(["epoch", "BD"], ascending=[True, False]).iterrows():
    sub_ml = f4a_ml[(f4a_ml.epoch == rr["epoch"]) & (f4a_ml.region == rr["region"])]["BD"].values
    st = exact_wilcoxon(sub_ml, null=0.50)
    assert st["N"] == int(rr["N"]), f"Mismatch N for {rr['region']} {rr['epoch']}"
    assert abs(st["p"] - float(rr["p_raw"])) < 1e-12, f"Mismatch p for {rr['region']} {rr['epoch']}"
    r4a_full_rows.append({
        "Epoch": rr["epoch"],
        "Region": rr["region"],
        "N (mice)": st["N"],
        "m (non-zero)": st["m"],
        "pos/m": f"{st['pos']}/{st['m']}",
        "pos/N": f"{st['pos']}/{st['N']}",
        "W": round(st["W"], 1),
        "Mean BD (AUC)": float(rr["BD"]),
        "95% t CI (mean)": ci_str(st["lo"], st["hi"]),
        "Raw Exact p": float(rr["p_raw"]),
        "BH54 q": float(rr["q_bh_54"]),
        "Nominal p < 0.05": "Yes" if float(rr["p_raw"]) < 0.05 else "No",
        "Deliverable Source": "Source_Data_Fig1_to_Fig4.xlsx :: Fig4a_MouseLevel",
    })
    if float(rr["p_raw"]) < 0.05:
        extra_note = (
            f"pos/N = {st['pos']}/{st['N']} (1 exact zero tie at 0.500000, so m={st['m']}). "
            if st["m"] < st["N"] else f"pos/N = {st['pos']}/{st['N']}. "
        )
        add_m("Fig. 4", "4a", f"Region {rr['region']} (>=10 u/sess)", rr["epoch"],
              f"BD > 0.50 in {rr['region']} (nominal p < 0.05, ordered by mean AUC)",
              "Exact two-sided paired Wilcoxon vs 0.50 (unit = mouse)",
              st["N"], st["m"], f"{st['N']} mice (>=10 u/sess)",
              f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
              f"{st['mean']:.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]),
              fp(rr["p_raw"]), "54-test BH FDR (27 reg x 2 win)", fp(rr["q_bh_54"]),
              extra_note + "Exploratory: 0/54 pass BH q<0.05 (min q=0.08438). Ordered by nominal p<0.05, not top effect sizes (e.g., MED late79 BD=0.5555, p=0.125, 4/5 > AI 0.5283). Full 54 tests in sheet Fig4a_27Reg_Full54.",
              "Source_Data_Fig1_to_Fig4.xlsx :: Fig4a_RegionAtlasBD; Fig4a_MouseLevel")

# Verify EPd mid specifically!
_epd_mid = [x for x in r4a_full_rows if x["Region"] == "EPd" and x["Epoch"] == "mid"][0]
assert _epd_mid["N (mice)"] == 9 and _epd_mid["m (non-zero)"] == 8 and _epd_mid["pos/m"] == "8/8" and _epd_mid["pos/N"] == "8/9"

# Fig. 4b (dynamic m, pos/m, W, 95% t CI from Fig4b_MouseLevel!)
for reg, ep, metric_lbl, ml_col, val_col, p_col, q_col in [
    ("AI","in_samp","GG - BG","rot_G","rot_G","p_rot_G","q_bh_48_rot_G"),
    ("SS","in_samp","GG - BG","rot_G","rot_G","p_rot_G","q_bh_48_rot_G"),
    ("PIR","in_samp","I","rot_inter","rot_inter","p_rot_inter","q_bh_48_rot_inter"),
    ("MSC","in_samp","I (top effect size, p>=0.05)","rot_inter","rot_inter","p_rot_inter","q_bh_48_rot_inter"),
    ("AI","in_resp","GG - BG","rot_G","rot_G","p_rot_G","q_bh_48_rot_G"),
    ("AI","in_resp","I","rot_inter","rot_inter","p_rot_inter","q_bh_48_rot_inter"),
    ("PIR","in_resp","GG - BG","rot_G","rot_G","p_rot_G","q_bh_48_rot_G"),
    ("PIR","in_resp","I (p>=0.05)","rot_inter","rot_inter","p_rot_inter","q_bh_48_rot_inter"),
    ("EPd","in_resp","I","rot_inter","rot_inter","p_rot_inter","q_bh_48_rot_inter"),
]:
    rr = r4b[(r4b.region == reg) & (r4b.epoch == ep)].iloc[0]
    sub_ml = f4b_ml[(f4b_ml.region == reg) & (f4b_ml.epoch == ep)][ml_col].values
    st = exact_wilcoxon(sub_ml, null=0.0)
    add_m("Fig. 4", "4b", f"Region {reg} (>=10 u/sess)", ep,
          f"{reg}: {metric_lbl}", "Exact two-sided paired Wilcoxon vs 0 (exact tie-ranks)",
          st["N"], st["m"], f"{st['N']} mice; mean {rr['mean_u']:.1f} u/sess",
          f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          f"{rr[val_col]:+.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]),
          fp(rr[p_col]), "48-test BH FDR (24 reg x 2 win per metric)", fp(rr[q_col]),
          "Exploratory: 0/48 pass BH q<0.05 (min q GG-BG=0.31250, min q I=0.43750). No single-region FDR-significant hub.",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig4b_RegionDualMetric; Fig4b_MouseLevel")

# Fig. 4c (unit = brain regions, NOT 9 mice!)
aon_B = s4a[(s4a.source == "AON") & (s4a.condition == "B")].iloc[0]
aon_D = s4a[(s4a.source == "AON") & (s4a.condition == "D")].iloc[0]
add_m("Fig. 4", "4c", "21 atlas-matched regions (all unit counts)", "4-6 s",
      "AON projection density vs Blank per-unit power",
      "Two-sided large-sample approx. Spearman rho (unit = n=21 regions)",
      "— (n=21 reg)", "—", "21 regions; 282 records (AON: 2 mice/3 sess/177 u)", "—",
      f"rho = {aon_B['rho']:+.4f}", f"rho = {aon_B['rho']:+.4f}", "—", fp(aon_B["p"]),
      "20-test Holm (10 sources x 2 cond)", fp(aon_B["p_holm_20"]),
      "Statistical unit is brain regions (n=21 full; subsets use n=20/15/6). Does not adjust for spatial autocorrelation or shared mice. Five olfactory sources collinear (rho=0.848-0.968); archived bilateral AUD matrix (82 WT exps).",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig4c_AonGradient21; Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS4a_10SourcesHolm")
add_m("Fig. 4", "4c", "21 atlas-matched regions (all unit counts)", "4-6 s",
      "AON projection density vs Dual per-unit power",
      "Two-sided large-sample approx. Spearman rho (unit = n=21 regions)",
      "— (n=21 reg)", "—", "21 regions; 282 records (AON: 2 mice/3 sess/177 u)", "—",
      f"rho = {aon_D['rho']:+.4f}", f"rho = {aon_D['rho']:+.4f}", "—", fp(aon_D["p"]),
      "20-test Holm (10 sources x 2 cond)", fp(aon_D["p_holm_20"]),
      "Does not test interaction I. Within-group demeaned Dual r=+0.269 (p=0.2896); Other-only n=15 Dual rho=+0.275 (p=0.3212).",
      "Source_Data_Fig1_to_Fig4.xlsx :: Fig4c_AonGradient21; Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS4a_10SourcesHolm")

# Fig. 4d (add exact W & CI for ev_B_olf_full directly from Fig4d_MouseLevel!)
_ev_full_vals = f4d_ml["ev_B_olf_full"].values if "ev_B_olf_full" in f4d_ml.columns else None
if _ev_full_vals is not None:
    st_ef = exact_wilcoxon(_ev_full_vals, null=0.50)
    add_m("Fig. 4", "4d", "Olf6 vs Other (>=15 u each)", "4-6 s",
          "Pre-match full Olf6 Blank AUC (vs 0.50)", "Exact two-sided paired Wilcoxon vs 0.50",
          st_ef["N"], st_ef["m"], "21 paired sess / 42 folds (seed 2026)",
          f"{st_ef['pos']}/{st_ef['m']}", f"W = {st_ef['W']:.1f}",
          f"{st_ef['mean']:.4f} +/- {st_ef['sem']:.4f}", ci_str(st_ef["lo"], st_ef["hi"]), fp(st_ef["p"]),
          "None", "—", "Held-out evaluation fold; strict 2-fold cal/ev separation.",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig4d_BaselineMatched; Fig4d_MouseLevel")
else:
    add_m("Fig. 4", "4d", "Olf6 vs Other (>=15 u each)", "4-6 s",
          "Pre-match full Olf6 Blank AUC (vs 0.50)", "Exact two-sided paired Wilcoxon vs 0.50",
          9, 9, "21 paired sess / 42 folds (seed 2026)", "9/9", "W = 0.0",
          "0.7400 +/- 0.0297", "—", "0.00391", "None", "—",
          "Held-out evaluation fold; strict 2-fold cal/ev separation.",
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig4d_BaselineMatched")

for mk, lbl in [
    ("full_diff", "Pre-match full_diff (Olf6 - Other Blank AUC)"),
    ("B_diff", "Matched B_diff (Olf6 - Other Blank AUC)"),
    ("inter", "Matched delta cue gap (Olf6 - Other BN-BG)"),
]:
    r = get_eff("4d", mk)
    extra = (
        " (mean |B_diff| = 0.03185; ev_B_olf=0.59245, ev_B_other=0.58049, both p=0.00391 vs 0.50)."
        if mk == "B_diff" else (
            " (11 seeds: +0.0149 to +0.0231, p=0.250-0.496; 19/42 cal targets outside grid; no equivalence margin)."
            if mk == "inter" else "."
        )
    )
    add_m("Fig. 4", "4d", "Olf6 vs Other (>=15 u each)", "4-6 s",
          lbl, "Exact two-sided paired Wilcoxon vs 0", int(r["n"]), int(r["m"]),
          "21 paired sess / 42 folds (med. m*=4 u, range 1-214)", f"{int(r['pos'])}/{int(r['m'])}",
          f"W = {r['W']:.1f}", f"{r['mean']:+.4f} +/- {r['sem']:.4f}", ci_str(r["lo"], r["hi"]),
          fp(r["p"]), "None (4-6 s control only)", "—",
          "Does not test 3-4 s or 6-7 s coding differences in Fig. 3" + extra,
          "Source_Data_Fig1_to_Fig4.xlsx :: Fig4d_BaselineMatched"
          + ("; Source_Data_Fig1_to_Fig4.xlsx :: Fig4d_MouseLevel" if mk == "full_diff" else ""))

# =============================================================================
# SUPP SHEET: Fig. S1-S4 (dynamic W/m/pos/CI, single-comparison rows, exact intersection!)
# =============================================================================
supp_rows = []
sidx = 1
def add_s(*args):
    global sidx
    supp_rows.append(mkrow(f"S{sidx:03d}", *args))
    sidx += 1

# Fig S1a (8 transitions, Go's own valid pairs — distinct from paired common-mouse lines!)
for design, dlbl in [("equal_first_1s", "First 1 s"), ("equal_last_1s", "Last 1 s")]:
    s1_sub = s1a_df[s1a_df.design == design]
    piv_g = s1_sub.pivot(index="mouse", columns="epoch", values="denCos_BG")
    e_sts = []
    for ename, e1, e2, wtxt in edge_defs:
        d = (piv_g[e2] - piv_g[e1]).dropna()
        e_sts.append((ename, wtxt, exact_wilcoxon(d.values)))
    h4 = holm([x[2]["p"] for x in e_sts])
    for (ename, wtxt, st), hv in zip(e_sts, h4):
        add_s("Fig. S1", "S1a", f"Olf6 (3,521 u; {dlbl})", wtxt,
              f"{dlbl} {ename}: delta denCos(B,G)", "Exact two-sided paired Wilcoxon vs 0",
              st["N"], st["m"], "22 sess; 205 blocks", f"{st['pos']}/{st['m']}",
              f"W = {st['W']:.1f}", f"{st['mean']:+.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]),
              fp(st["p"]), "Per-split Holm4", fp(hv),
              "Uses Go's own valid mouse pairs (distinct from paired common-mouse solid lines in Fig. S1a). Unclipped extreme Go estimates (+5.39 M36 First Late; +5.93 M37 Last Mid) retained on broken axis.",
              "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS1a_EqualWin1s")

# Fig S1b index + anomaly block sensitivity
add_s("Fig. S1", "S1b", "4 overlapping pools (Olf6, Olf5, ALL, Other)", "6 epochs",
      "[INDEX] Complete 4-pool LOBO decoding trajectories", "Exact two-sided paired Wilcoxon (full per-mouse data in Source Data)",
      9, "—", "22-26 sess; 205-242 blocks", "—", "—",
      "See FigS1b_FourPools (216 mouse x pool x epoch rows)", "—", "—",
      "None (index row)", "—",
      "Anomaly-block exclusion (M36_20201126_g0 row 216): ALL 6-7 s GG-BG shifts +0.0593 (p=0.03906) -> +0.0557 (p=0.05469); I remains p=0.00781.",
      "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS1b_FourPools")

# Fig S1c (8 rows, exact W/m/pos/CI from FigS1c_FourVarCos)
for tag, label_t, excl in [
    ("sqrt_all_gap0", "Main (sqrt)", "none"),
    ("sqrt_all_gap1", "gap1 (|k-j|>1)", "M40 (pG<=0) / M32 (pB<=0)"),
    ("raw_all_gap0", "Raw FR", "none / M31,M32,M36"),
    ("sqrt_qc_gap0", "QC (3,415 u)", "none / M36 (pN<=0)"),
]:
    for ep, wlbl in [("in_samp", "in_samp 3-4 s"), ("in_resp", "in_resp 6-7 s")]:
        sub = s1c_df[(s1c_df.tag == tag) & (s1c_df.epoch == ep) & (s1c_df.in_paired_set == 1)]
        st = exact_wilcoxon(sub["diff_BN_minus_BG"].dropna().values)
        ex_i = excl.split(" / ")[0 if ep == "in_samp" else -1]
        add_s("Fig. S1", "S1c", f"Olf6 ({label_t})", wlbl,
              "Paired denCos(B,N) - denCos(B,G)", "Exact two-sided paired Wilcoxon vs 0",
              st["N"], st["m"], "22 sess; 205 blocks", f"{st['pos']}/{st['m']}",
              f"W = {st['W']:.1f}", f"{st['mean']:+.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]),
              fp(st["p"]), "None (sensitivity)", "—",
              f"Excluded mice (non-positive denom): {ex_i}. Raw 6-7 s N=6 p=0.06250 (no universal significance claim).",
              "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS1c_FourVarCos")

# Fig S2a (dynamic W/m/pos/CI + EXACT dual-definition intersection wording!)
s2a_all_ps = []
s2a_specs = []
for pool, sess_n, ep, lbl_c in [
    ("olf6", 13, "base", "Olf6 base Hit - Miss (TT-BT)"),
    ("olf6", 13, "in_samp", "Olf6 in_samp Hit - Miss (TT-BT)"),
    ("all", 16, "base", "ALL base Hit - Miss (TT-BT) [caveat]"),
    ("all", 16, "in_samp", "ALL in_samp Hit - Miss (TT-BT)"),
]:
    sub = s2a_df[(s2a_df.pool == pool) & (s2a_df.epoch == ep)]
    piv = sub.pivot(index="mouse", columns="target", values="TT_minus_BT")
    st = exact_wilcoxon((piv["Go_Hit"] - piv["Go_Miss"]).dropna().values)
    s2a_specs.append(("within", pool, sess_n, ep, lbl_c, st))
    s2a_all_ps.append(st["p"])

# Also compute Holm8 for Fig S2a (4 Hit-Miss + 4 Hit-CR plotted brackets)
_h8_extra = []
for pool in ["olf6", "all"]:
    for ep in ["base", "in_samp"]:
        piv = s2a_df[(s2a_df.pool == pool) & (s2a_df.epoch == ep)].pivot(index="mouse", columns="target", values="TT_minus_BT")
        _h8_extra.append(exact_wilcoxon((piv["Go_Hit"] - piv["NoGo_CR"]).dropna().values)["p"])
_s2a_h8 = holm(s2a_all_ps + _h8_extra)[:4]

for (kind, pool, sess_n, ep, lbl_c, st), hv in zip(s2a_specs, _s2a_h8):
    add_s("Fig. S2", "S2a", f"{pool.upper()} ({sess_n} sess) [M31,M32,M33,M36,M37,M38,M40]", ep,
          lbl_c, "Exact two-sided paired Wilcoxon vs 0 (100 reps, seed=777)",
          st["N"], st["m"], f"{sess_n} sess; block-half odd/even swap",
          f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          f"{st['mean']:+.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]),
          fp(st["p"]), "Post-hoc Holm8 (within-epoch brackets)", fp(hv),
          "Mice differ from Fig. 2e (incl. M31, M32; excl. M34, M39). Sensitivity check retaining sessions meeting all cell minima under BOTH recorded and T3-rescored labels yields N=4 mice (M33, M36, M38, M40; ALL 11, Olf6 9 sess); T3-only would yield N=5 (ALL 12, Olf6 10 sess).",
          "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS2a_HitMiss")

for pool, sess_n, lbl_c in [
    ("olf6", 13, "Olf6 (in_samp - base) delta Hit - Miss"),
    ("all", 16, "ALL (in_samp - base) delta Hit - Miss"),
]:
    vals = s2a_ce[(s2a_ce.pool == pool) & (s2a_ce.contrast == "Hit_minus_Miss")]["delta_in_samp_minus_base"].values
    st = exact_wilcoxon(vals)
    add_s("Fig. S2", "S2a", f"{pool.upper()} ({sess_n} sess) [M31,M32,M33,M36,M37,M38,M40]", "in_samp minus base",
          lbl_c, "Exact two-sided paired Wilcoxon vs 0 (100 reps, seed=777)",
          st["N"], st["m"], f"{sess_n} sess; block-half odd/even swap",
          f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          f"{st['mean']:+.4f} +/- {st['sem']:.4f}", ci_str(st["lo"], st["hi"]),
          fp(st["p"]), "None (cross-epoch contrast)", "—",
          "Direct epoch-change check showing no reliable Hit-Miss increase above baseline offset.",
          "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS2a_CrossEpoch")

# Fig S2b descriptive (split 3 rows — one per metric!)
for met_lbl, r_txt, d_txt, note_m in [
    ("BD (cross-condition)", "r = 0.9999", "mean |Δ|=0.0016, max |Δ|=0.0039", "Descriptive only; correlation p omitted because 24 cells overlap."),
    ("BN - BG (transfer gap)", "r = 0.9957", "mean |Δ|=0.0037, max |Δ|=0.0087", "Descriptive only; correlation p omitted because 24 cells overlap."),
    ("I (cue interaction)", "r = 0.9937", "mean |Δ|=0.0043, max |Δ|=0.0108", "ALL 3-4 s I nominal p shifts 0.02734 -> 0.07422. Descriptive only."),
]:
    add_s("Fig. S2", "S2b", "24 overlapping pool x epoch cells", "6 epochs x 4 pools",
          f"QC (21,516 u) vs All (22,685 u): {met_lbl}",
          "Descriptive Pearson r / mean & max |delta| (NO correlation p-value)",
          9, "—", "26 sess; 24 overlapping cells", "—", r_txt, d_txt, "—", "Omitted (non-indep.)",
          "None", "—", note_m,
          "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS2b_QCParity; FigS2b_MouseParity")

# Fig S2c — SPLIT per condition/window + dedicated 105/40 joint count row + 3 separate omega^2_S rows!
for cond, win, wlbl in [
    ("Dual_all_valid", "test_9_10s", "9-10 s"),
    ("Dual_correct", "test_9_10s", "9-10 s"),
    ("Dual_correct", "early_test_90_95s", "9.0-9.5 s"),
    ("Dual_all_valid", "early_test_90_95s", "9.0-9.5 s"),
]:
    cs = c_sum[(c_sum.condition == cond) & (c_sum.window == win) & (c_sum.subset == "all_22685")].iloc[0]
    add_s("Fig. S2", "S2c", "ALL (22,685 u; raw FR)", wlbl,
          f"{cond} {wlbl}: mouse-averaged ST - S (% units p<0.01)",
          "Single-unit Type-III 2x2 ANOVA df=(1, N_stratum-4) + exact two-sided paired Wilcoxon",
          int(cs["n"]), int(cs["m"]), "26 sess; 22,685 units",
          f"{int(cs['pos'])}/{int(cs['m'])}", f"W = {cs['W']:.1f}",
          f"{cs['mean']:+.2f} pp (pooled ST {cs['pooled_pST']:.2f}%, T {cs['pooled_pT']:.2f}%, S {cs['pooled_pS']:.2f}%)",
          ci_str(cs["lo"], cs["hi"], 2), fp(cs["p"]),
          "None (nominal)", "—",
          f"Mouse means: ST {cs['mouse_pST']:.2f}%, T {cs['mouse_pT']:.2f}%, S {cs['mouse_pS']:.2f}% (two-step equal weighting: units within session, sessions within mouse). Unit-pooled counts: ST={int(cs['count_pST'])}, T={int(cs['count_pT'])}, S={int(cs['count_pS'])}.",
          "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS2c_OuterTestANOVA; FigS2c_BySession")

cs_dc = c_sum[(c_sum.condition == "Dual_correct") & (c_sum.window == "test_9_10s") & (c_sum.subset == "all_22685")].iloc[0]
add_s("Fig. S2", "S2c", "ALL (22,685 u; raw FR)", "9-10 s",
      "Dual_correct units with p_S<0.01 & p_ST>=0.05 (and subset p_T<0.05)",
      "Descriptive pooled unit joint count",
      9, "—", "26 sess; 22,685 units", "—", "—",
      f"{int(cs_dc['count_pureS'])} / 22,685 ({cs_dc['pooled_pureS']:.2f}%); {int(cs_dc['restricted_with_T05'])} have p_T<0.05",
      "—", "—", "None (descriptive)", "—",
      "Do NOT label these 105 units 'pure sample' units because 40/105 still exhibit an outer-test main effect (p_T < 0.05). Full 26-session breakdown embedded in companion sheet.",
      "Table_S2_Complete_Statistics.xlsx :: FigS2c_UnitJointCounts")

for cmp_key in s2c_om["comparison"].unique():
    sub_om = s2c_om[s2c_om.comparison == cmp_key]
    st = exact_wilcoxon(sub_om["Dual_minus_Blank"].values)
    win_lbl = str(sub_om["window"].iloc[0])
    add_s("Fig. S2", "S2c", "ALL (22,685 u; raw FR)", win_lbl,
          f"Dual - Blank omega^2_S ({cmp_key})",
          "Exact two-sided paired Wilcoxon vs 0",
          st["N"], st["m"], "26 sess; 22,685 units",
          f"{st['pos']}/{st['m']}", f"W = {st['W']:.1f}",
          f"{fp(st['mean'], signed=True, probability=False)} +/- {fp(st['sem'], probability=False)} (raw)",
          ci_str(st["lo"], st["hi"], 5), fp(st["p"]),
          "None (nominal)", "—",
          "Not a delay-reinstatement test. Figure plots units of 10^-3 (multiplied by 1,000).",
          "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS2c_OmegaPairs")

# Fig S3a/b explicit [INDEX] summary rows (exact N=5-9, m=4-9 for S3b!)
add_s("Fig. S3", "S3a", "Olf6 & ALL (24 tests; 202/216 valid)", "4 post-cue epochs",
      "[INDEX] Signed denoised cos(w_Mem, w_Cue) across 24 cells",
      "Exact two-sided paired Wilcoxon vs 0 + post-hoc BH24/Holm24",
      "6-9", "6-9", "22 / 26 sess (14 excl. pMem<=0: GC 5, NC 9)", "—", "—",
      "Olf6 min p=0.05469 (Mid BC -0.2011); ALL In-resp BC -0.3647 (N=9, p=0.03906)", "—", "0.03906 (min)",
      "Post-hoc BH24 / Holm24", "min q=0.4375; min Holm=0.9375",
      "Index row pointing to all 24 individual comparisons in FigS3a_Stats24. 4 unclipped |cos|>1 GC points retained; does not establish individual-mouse orthogonality.",
      "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS3a_Stats24; FigS3a_Components")

add_s("Fig. S3", "S3b", "24 regions x 5 epochs (AON excl.)", "5 epochs",
      "[INDEX] Brain-wide BD, GG-BG, I (360 cells total)",
      "Exact two-sided paired Wilcoxon + 120-test BH FDR per metric",
      "5-9", "4-9", "24 regions (>=10 u/sess); 30 zero-diff; 37 m<=5", "—", "—",
      "Nom. p<0.05: BD 45/120, GG-BG 10/120, I 7/120", "—", "—",
      "120-test BH FDR per metric", "min q: BD 0.05859; GG-BG 0.52083; I 0.46875",
      "Index row pointing to all 360 individual comparisons in FigS3b_Stats360 (min N=5, min m=4). 0/120 pass BH q<0.05 in any metric.",
      "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS3b_Stats360; FigS3b_MouseLevel")

# Fig S4a — 20 full-target rows + 20 drop-self rows (strictly 1 comparison per row!)
for _, rr in s4a.iterrows():
    cond = "Blank" if rr["condition"] == "B" else "Dual"
    add_s("Fig. S4", "S4a", f"Source {rr['source']} -> 21 targets", "4-6 s",
          f"{rr['source']} vs {cond} per-unit power (all 21 targets)",
          "Two-sided large-sample approx. Spearman rho (unit = n=21 regions)",
          "— (n=21 reg)", "—", "21 regions; 282 records (archived bilateral AUD matrix)",
          "—", f"rho = {rr['rho']:+.4f}", f"rho = {rr['rho']:+.4f}", "—",
          fp(rr["p"]), "20-test Holm (10 sources x 2 cond)", fp(rr['p_holm_20']),
          "PAA/TT/AAA/NOT have n=1 WT exp each (AON n=3); 5 olfactory sources collinear (rho=0.848-0.968).",
          "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS4a_10SourcesHolm; FigS4_Regions21")

for _, rr in s4a.iterrows():
    cond = "Blank" if rr["condition"] == "B" else "Dual"
    n_ds = int(rr["n_drop_self"])
    add_s("Fig. S4", "S4a (drop-self)", f"Source {rr['source']} -> {n_ds} targets", "4-6 s",
          f"{rr['source']} vs {cond} per-unit power (excluding self-target)",
          "Two-sided large-sample approx. Spearman rho (unit = regions)",
          f"— (n={n_ds} reg)", "—", f"{n_ds} regions (archived bilateral AUD matrix)",
          "—", f"rho = {rr['rho_drop_self']:+.4f}", f"rho = {rr['rho_drop_self']:+.4f}", "—",
          fp(rr["p_drop_self"]) if "p_drop_self" in rr.index else "—",
          "20-test Holm (drop-self family)", fp(rr['p_holm_20_drop_self']),
          "Self-target sensitivity check (TT-Dual shifts to rho=+0.540, Holm=0.0981).",
          "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS4a_10SourcesHolm; FigS4_Regions21")

# Fig S4b — SPLIT Blank and Dual into separate single-comparison rows!
for _, rr in s4b[s4b["category"] != "lomo"].iterrows():
    is_grp = "group" in str(rr["key"])
    tname = "Two-sided permutation test of Pearson r on group-centered global ranks (|r_perm| >= |r_obs|, 100k perm, seed=20261218)" if is_grp else "Two-sided large-sample approx. Spearman rho (unit = regions)"
    n_reg = int(rr["n"])
    for cond, r_col, p_col in [("Blank", "rho_B", "p_B"), ("Dual", "rho_D", "p_D")]:
        stat_sym = "r" if is_grp else "rho"
        add_s("Fig. S4", "S4b", str(rr["label"]), "4-6 s",
              f"AON robustness ({cond}): {rr['label']}", tname,
              f"— (n={n_reg} reg)", "—", f"n={n_reg} regions", "—",
              f"{stat_sym} = {rr[r_col]:+.4f}", f"{stat_sym} = {rr[r_col]:+.4f}", "—",
              fp(rr[p_col]), "None (sensitivity)", "—",
              "Nominal; LOMO (9 overlapping iterations): Blank rho 0.670-0.838 (max p=0.00089), Dual rho 0.644-0.723 (max p=0.00162).",
              "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS4b_AonSensitivity")

# Fig S4c — 11 seeds (clean single-comparison rows; residual Blank delta noted)
for _, rr in s4c.iterrows():
    add_s("Fig. S4", "S4c", f"Seed {int(rr['seed'])}" + (" (PRIMARY)" if bool(rr["is_primary"]) else ""), "4-6 s",
          "Matched delta cue gap (Olf6 - Other BN-BG)",
          "Exact two-sided paired Wilcoxon vs 0 (95% t CI for mouse mean)",
          9, 9, f"{int(rr['n_folds'])} folds (med m*={rr['m_star_median']:.1f}, {int(rr['n_outside_grid'])}/{int(rr['n_folds'])} outside grid)",
          f"{int(rr['inter_pos'])}/9", f"W = {rr['inter_W']:.1f}",
          f"{rr['inter_mean']:+.4f}",
          ci_str(rr["inter_ci_lo"], rr["inter_ci_hi"]), fp(rr["inter_p"]),
          "None (seed sensitivity; same N=9 mice)", "—",
          f"Residual Blank diff mean = {rr['B_diff_mean']:+.4f}. All 11 seeds span 0; no equivalence margin prespecified. Ties broken by argmin on ascending deduplicated 16-pt geometric grid (K>=4).",
          "Source_Data_Supplementary_FigS1_to_FigS4.xlsx :: FigS4c_Seeds11; FigS4c_Mice99; FigS4c_Folds462")

# =============================================================================
# COMPANION SHEETS (self-contained reviewer deliverables!)
# =============================================================================
# 1. Fig2e_StrictNoLick_5Win (mouse-level 5-window summary from validation/nolic_strict_bit0.csv)
f2e_5win = (
    nolic[nolic["pool"] == "olf6"]
    .groupby(["mode", "epoch", "mouse"], as_index=False)[["BN_minus_BG", "rot_G", "rot_N", "rot_inter", "BB", "BG", "BN", "n_kept_trials", "n_dropped_trials"]]
    .mean()
)

# 2. FigS2c_UnitJointCounts (from c_raw.csv, Dual_correct & Dual_all_valid at 9-10 s)
s2c_jc = c_raw[(c_raw.subset == "all_22685") & (c_raw.window == "test_9_10s") & (c_raw.condition.isin(["Dual_correct", "Dual_all_valid"]))].copy()
s2c_jc = s2c_jc[["mouse", "session", "condition", "n_units", "n_pS_01", "n_pT_01", "n_pST_01", "n_pureS_01", "restricted_also_T05"]].copy()
s2c_jc = s2c_jc.rename(columns={"n_pureS_01": "n_pS01_and_pST_ge05", "restricted_also_T05": "n_subset_also_pT05"})
# Append pooled summary rows
for cnd in ["Dual_all_valid", "Dual_correct"]:
    sub = s2c_jc[s2c_jc.condition == cnd]
    s2c_jc = pd.concat([s2c_jc, pd.DataFrame([{
        "mouse": "POOLED", "session": "ALL_26_SESSIONS", "condition": cnd,
        "n_units": int(sub["n_units"].sum()),
        "n_pS_01": int(sub["n_pS_01"].sum()),
        "n_pT_01": int(sub["n_pT_01"].sum()),
        "n_pST_01": int(sub["n_pST_01"].sum()),
        "n_pS01_and_pST_ge05": int(sub["n_pS01_and_pST_ge05"].sum()),
        "n_subset_also_pT05": int(sub["n_subset_also_pT05"].sum()),
    }])], ignore_index=True)

# Assert zero internal audit tags (M1..M5) and zero NaNs anywhere in main_rows / supp_rows!
for name_s, rlist in [("Main_Fig1_to_Fig4", main_rows), ("Supp_FigS1_to_FigS4", supp_rows)]:
    for d in rlist:
        for k, v in d.items():
            s = str(v)
            assert not re.search(r"\bM[1-5]\s+(separated|added|revision|corrected)", s), f"Internal tag leaked in {name_s} {d['ID']}.{k}: {s}"
            assert "FIXED true gap1" not in s and "events.hdf5 file absent" not in s
            assert not re.search(r"\bnan\b", s, flags=re.I), f"NaN leaked in {name_s} {d['ID']}.{k}: {s}"

# =============================================================================
# Write formatted 9-sheet workbook
# =============================================================================
# Fail before opening the output file if a Wilcoxon result has regressed.
wilcoxon_rows = [row for row in main_rows + supp_rows
                 if "Wilcoxon" in row["Test Type & Implementation"]
                 and not row["Comparison / Estimand"].startswith("[INDEX]")]
assert len(wilcoxon_rows) == 223
for row in wilcoxon_rows:
    stat, ci = row["Statistic (W / rho / r)"], row["95% t CI (mean)"]
    assert re.match(r"^W = \d+(\.\d+)?$", stat), (row["ID"], stat)
    assert ci and re.fullmatch(r"\[[+-]?\d+(?:\.\d+)?, [+-]?\d+(?:\.\d+)?\]", ci), (row["ID"], ci)

wb = xlsxwriter.Workbook(str(OUT), {"in_memory": True})
f_title = wb.add_format({"bold": True, "font_size": 14, "font_color": "#1B365D"})
f_sub = wb.add_format({"italic": True, "font_size": 10, "font_color": "#444444"})
f_hdr = wb.add_format({"bold": True, "font_size": 9.5, "font_color": "#FFFFFF", "bg_color": "#1B365D", "border": 1, "text_wrap": True, "valign": "vcenter", "align": "center"})
f_cell = wb.add_format({"font_size": 9, "border": 1, "border_color": "#D0D7DE", "text_wrap": True, "valign": "top"})
f_ctr = wb.add_format({"font_size": 9, "border": 1, "border_color": "#D0D7DE", "text_wrap": True, "valign": "top", "align": "center"})
f_num4 = wb.add_format({"font_size": 9, "border": 1, "border_color": "#D0D7DE", "valign": "top", "align": "center", "num_format": "0.0000"})
f_num5 = wb.add_format({"font_size": 9, "border": 1, "border_color": "#D0D7DE", "valign": "top", "align": "center", "num_format": "0.00000"})
f_sec = wb.add_format({"bold": True, "font_size": 10, "bg_color": "#E8EEF5", "border": 1, "border_color": "#B0BEC5", "valign": "top"})
f_zebra = wb.add_format({"font_size": 9, "bg_color": "#F7F9FB", "border": 1, "border_color": "#D0D7DE", "text_wrap": True, "valign": "top"})

# Sheet 1: Overview_Index
ws0 = wb.add_worksheet("Overview_Index")
ws0.hide_gridlines(2)
ws0.set_column(0, 0, 29)
ws0.set_column(1, 1, 108)
overview_lines = [
    ("Supplementary Table 2 — Complete Statistics Workbook", f_title),
    ("Manuscript: Cue-dependent population coding of odor memory during dual-task performance in mice | Updated: 2026-12-22 PST (America/Los_Angeles)", f_sub),
    ("", None),
    ("Section / Item", "Specification / Definition"),
    ("Target Journal & Companion Files", "Communications Biology (Article); accompanies the submitted Manuscript and Supplementary Information (Supplementary Data 2). Generated reproducibly by scripts/build_table_s2_xlsx.py."),
    ("Cohort & Denominators", "Full cohort: N = 9 male C57BL/6 mice (M31-M34, M36-M40), 26 sessions, 100/104 valid tracks, 22,685 single units (21,516 goodWaveform=1 QC matched by SU_id), 47 regions cumulatively. Valid outer-test behavior: 5,890 trials (2 col5==6 excluded). Decoding: 242 complete balanced 24-trial blocks (5,808 trials); Olf6/Olf5: 22 sessions, 205 blocks, 3,521 / 2,810 units (QC: 3,415 Olf6). Events-logged hardware subset (M33-M40): 23 sessions (7 mice); Fig. 2e Olf6 strict [0,6) s no-lick: 19 sessions (M33, M34, M36-M40; 179 blocks). Fig. S2a Hit/Miss: 13 Olf6 / 16 ALL sessions (M31, M32, M33, M36, M37, M38, M40 — distinct 7-mouse list); dual-definition recorded+T3 intersection: 4 mice (M33, M36, M38, M40; ALL 11, Olf6 9 sess; T3-only yields 5 mice, 12/10 sess)."),
    ("Statistical Unit (N vs m)", "N = number of mice with usable paired data in that comparison (equal weight per mouse after averaging sessions within mouse). m = number of non-zero paired differences after excluding |x| <= 1e-12. Exact two-sided paired Wilcoxon signed-rank minimum achievable p = 2^(1-m) for m >= 1 (e.g., 0.00391 at m=9, 0.00781 at m=8, 0.01563 at m=7, 0.03125 at m=6, 0.06250 at m=5). Regional correlations (Fig. 4c, S4a-b) use brain regions as the statistical unit (n = 21 full; subsets use n = 20, 19 (excluding AON and PIR), 15, or 6 regions), NOT 9 mice."),
    ("Pooling vs Per-Mouse Rule", "For cross-block denoised cosines (denCos): (a) per-mouse paired analyses (Fig. 3c Wilcoxon) sum cross-products and powers across sessions WITHIN each mouse before computing the ratio, then take paired differences across valid-denom mice; (b) permutation tests (Fig. 3b/c obs_dcos_diff, p2_dcos_diff) sum cross-products and powers ACROSS all sessions before dividing. Both estimands are reported on separate rows in Main_Fig1_to_Fig4. For permutation tests, two-sided p2 = (1 + #{|null| >= |obs|}) / (n_valid + 1) (n_valid = 4,999 -> denominator 5,000)."),
    ("Rounding Policy", "Exact p-values are generally reported to 4 decimal places in prose (5 decimals or scientific notation here for small probabilities and exact-test limits). Exact 1/32 = 0.03125 renders as 0.0313 (half-up) in prose/tables and 0.0312 (half-to-even) on the frozen Fig. 1e image; exact 1/64 = 0.015625 renders uniformly as 0.01563 at 5 decimals."),
    ("Workbook Sheets (9 Total)", f"1. Overview_Index | 2. Main_Fig1_to_Fig4 ({len(main_rows)} single-comparison rows, incl. 44 Fig. 2c bins, 15 outer-label sens. rows & split BN-BG/GG-BG perms) | 3. Supp_FigS1_to_FigS4 ({len(supp_rows)} rows; [INDEX] rows link S1b/S3a/S3b to full Source Data sheets) | 4. Fig4a_27Reg_Full54 ({len(r4a_full_rows)} rows with m, pos/m, pos/N, W, CI) | 5. Inner_Resp_Selectivity (5 rows) | 6. Outer_Label_Sens_20 (20 rows) | 7. FA_Randomization_100k (1 row) | 8. Fig2e_StrictNoLick_7Ep ({len(f2e_5win)} mouse x mode x epoch rows across 7 epochs) | 9. FigS2c_UnitJointCounts ({len(s2c_jc)} rows incl. pooled 105/40 counts)."),
    ("Companion Deliverable Files", "Source_Data_Fig1_to_Fig4.xlsx (25 sheets) | Source_Data_Supplementary_FigS1_to_FigS4.xlsx (29 sheets; TableS1_RegionCoverage copy) | Table_S1_Region_Coverage.xlsx (47 regions; sheet name Table_S1_Region_Coverage) | methods/allen_provenance_20261219/allen_10x21_AUD_frozen_verified.csv (archived bilateral AUD matrix, hemisphere_ids=[3], 82 WT exps; AON n=3, PAA/TT/AAA/NOT n=1 each; original manifest date, allensdk version & 10x21 export script remain unavailable)."),
    ("Statistical Reporting Convention", "Unless explicitly marked one-sided (Fig. 2b inset) or upper-tail F-test (Fig. S2c single-unit ANOVA), all hypothesis tests in this workbook are two-sided. Descriptive metrics, index rows, and analytical expectations are labeled accordingly."),
]
for k_txt, v_txt in overview_lines:
    for s_chk in (str(k_txt), str(v_txt) if isinstance(v_txt, str) else ""):
        for bad in ("[CONFIRM", "Pending Author", "v2.1", "Manuscript v2"):
            assert bad not in s_chk, f"Forbidden token {bad!r} in Overview_Index: {s_chk}"
for ri, item in enumerate(overview_lines):
    if isinstance(item[1], xlsxwriter.format.Format):
        ws0.merge_range(ri, 0, ri, 1, item[0], item[1])
        ws0.set_row(ri, 26 if ri == 0 else 18)
    elif item[0] == "":
        ws0.set_row(ri, 8)
    elif ri == 3:
        ws0.write(ri, 0, item[0], f_hdr)
        ws0.write(ri, 1, item[1], f_hdr)
        ws0.set_row(ri, 22)
    else:
        ws0.write(ri, 0, item[0], f_sec)
        ws0.write(ri, 1, item[1], f_cell)
        ws0.set_row(ri, 56 if len(item[1]) > 350 else (42 if len(item[1]) > 180 else 28))

WIDTHS = [7, 10, 12, 26, 20, 36, 30, 11, 10, 26, 12, 16, 26, 20, 14, 24, 18, 42, 36]
def write_stat_sheet(name, data_rows):
    ws = wb.add_worksheet(name)
    ws.freeze_panes(1, 3)
    for ci, (col, w) in enumerate(zip(COLS, WIDTHS)):
        ws.write(0, ci, col, f_hdr)
        ws.set_column(ci, ci, w)
    ws.set_row(0, 30)
    for ri, d in enumerate(data_rows, start=1):
        base_fmt = f_zebra if ri % 2 == 0 else f_cell
        for ci, col in enumerate(COLS):
            val = d[col]
            ws.write(ri, ci, "" if val is None else val, f_ctr if ci in (0,1,2,7,8,10,14) else base_fmt)
        max_len = max(len(str(d[c])) for c in ("Comparison / Estimand","Notes & Caveats","Test Type & Implementation"))
        # Allow wrapped file and sheet names for both fully qualified sources.
        min_height = 78 if "; Source_Data_" in d[COLS[-1]] else 24
        ws.set_row(ri, max(min_height, min(98, 13 * ((max_len // 44) + 1))))
    ws.autofilter(0, 0, len(data_rows), len(COLS) - 1)
    ws.set_landscape()
    ws.fit_to_pages(1, 0)

write_stat_sheet("Main_Fig1_to_Fig4", main_rows)
write_stat_sheet("Supp_FigS1_to_FigS4", supp_rows)

# Sheet 4: Fig4a_27Reg_Full54
ws4 = wb.add_worksheet("Fig4a_27Reg_Full54")
ws4.freeze_panes(1, 2)
c4 = list(r4a_full_rows[0].keys())
w4 = [10, 9, 9, 12, 9, 9, 8, 14, 19, 13, 13, 15, 40]
for ci, (col, w) in enumerate(zip(c4, w4)):
    ws4.write(0, ci, col, f_hdr)
    ws4.set_column(ci, ci, w)
ws4.set_row(0, 26)
for ri, d in enumerate(r4a_full_rows, start=1):
    for ci, col in enumerate(c4):
        v = d[col]
        if col == "Mean BD (AUC)":
            ws4.write_number(ri, ci, float(v), f_num4)
        elif col in ("Raw Exact p", "BH54 q"):
            ws4.write_number(ri, ci, float(v), f_num5)
        elif col == "W":
            ws4.write_number(ri, ci, float(v), f_ctr)
        else:
            ws4.write(ri, ci, v, f_ctr if ci < 12 else f_cell)
ws4.autofilter(0, 0, len(r4a_full_rows), len(c4) - 1)
ws4.set_landscape()
ws4.fit_to_pages(1, 0)

# Companion generic sheet writer
def write_df_sheet(name, df):
    ws = wb.add_worksheet(name)
    ws.freeze_panes(1, 2)
    for ci, col in enumerate(df.columns):
        ws.write(0, ci, str(col), f_hdr)
        maxlen = max([len(str(col))] + [len(str(x)) for x in df[col].head(30)])
        ws.set_column(ci, ci, min(32, max(10, maxlen + 2)))
    ws.set_row(0, 26)
    for ri, (_, r) in enumerate(df.iterrows(), start=1):
        for ci, col in enumerate(df.columns):
            v = r[col]
            if pd.isna(v):
                ws.write(ri, ci, "", f_ctr)
            elif isinstance(v, (bool, np.bool_)):
                ws.write(ri, ci, str(bool(v)), f_ctr)
            elif isinstance(v, (int, np.integer)):
                ws.write_number(ri, ci, int(v), f_ctr)
            elif isinstance(v, (float, np.floating)):
                ws.write_number(ri, ci, float(v), f_ctr)
            else:
                ws.write(ri, ci, str(v), f_ctr)
    ws.autofilter(0, 0, len(df), len(df.columns) - 1)
    ws.set_landscape()
    ws.fit_to_pages(1, 0)

write_df_sheet("Inner_Resp_Selectivity", inner_resp)
write_df_sheet("Outer_Label_Sens_20", panel_d)
write_df_sheet("FA_Randomization_100k", fa_rand_df)
write_df_sheet("Fig2e_StrictNoLick_7Ep", f2e_5win)
write_df_sheet("FigS2c_UnitJointCounts", s2c_jc)

wb.close()
print(f"Saved {OUT} ({OUT.stat().st_size:,} B) | Main={len(main_rows)}, Supp={len(supp_rows)}, Fig4a={len(r4a_full_rows)}, Fig2e5w={len(f2e_5win)}, S2cJC={len(s2c_jc)}")
