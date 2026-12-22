"""
Workstream A1 Auxiliary Data Export & Fig. 1 Step 0 Preflight (2026-12-17 PT)
Strictly obeys all v3.1 audit rules and the 5 data traps in AGENTS.md:
  - goodWaveform.hdf5 matched by SU_id (never positional row slice)
  - 2 malformed outer-test trials (col5 == 6) tracked explicitly
  - events.hdf5 checked for 'events' key (23/26 sessions, 7/9 mice) and parsed via bit 0 rising edge
  - Left-closed right-open 250 ms bins [lo, hi) for lick histograms
  - TT -> Taenia tecta; 4 empty tracks documented explicitly

Outputs:
  1. validation/Table_S1_Region_Coverage.csv
  2. validation/lick_bins_250ms.csv
  3. validation/fig1_beh_paired_sensitivity.csv
  4. validation/figS3_mem_cue_angles.csv
  5. analysis_fig1_20261217/step0_preflight/Session_Manifest_Fig1_20261217.csv
  6. analysis_fig1_20261217/step0_preflight/step0_preflight_summary.json

Run with: <analysis-python>
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import step2_rotation_validation as s2

ROOT = Path(os.environ.get("DUALTASK_DATA_ROOT", r"F:\Dual task"))
OUT_ROOT = Path(os.environ.get("DUALTASK_OUT_ROOT", str(Path(__file__).resolve().parents[1])))
VAL = OUT_ROOT / "validation"
FIG1_PRE = OUT_ROOT / "analysis_fig1_20261217" / "step0_preflight"

OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}

REGION_META = {
    "MO":   ("Somatomotor areas", "Isocortex"),
    "HIP":  ("Hippocampal region", "Hippocampal formation"),
    "CP":   ("Caudoputamen", "Striatum & pallidum"),
    "SS":   ("Somatosensory areas", "Isocortex"),
    "LAT":  ("Lateral group of the dorsal thalamus", "Thalamus"),
    "ORB":  ("Orbital area", "Prefrontal / Olfactory-associated"),
    "ACA":  ("Anterior cingulate area", "Isocortex"),
    "LS":   ("Lateral septal nucleus", "Striatum & pallidum"),
    "ILA":  ("Infralimbic area", "Isocortex"),
    "PL":   ("Prelimbic area", "Isocortex"),
    "VENT": ("Ventral group of the dorsal thalamus", "Thalamus"),
    "AI":   ("Agranular insular area", "Isocortex"),
    "MED":  ("Medial group of the dorsal thalamus", "Thalamus"),
    "PIR":  ("Piriform area", "Olfactory areas"),
    "RHP":  ("Retrohippocampal region", "Hippocampal formation"),
    "EPd":  ("Endopiriform nucleus, dorsal part", "Olfactory areas"),
    "DP":   ("Dorsal peduncular area", "Olfactory areas"),
    "AUD":  ("Auditory areas", "Isocortex"),
    "MSC":  ("Medial septal complex", "Striatum & pallidum"),
    "TT":   ("Taenia tecta", "Olfactory areas"),
    "VIS":  ("Visual areas", "Isocortex"),
    "ILM":  ("Intralaminar nuclei of the dorsal thalamus", "Thalamus"),
    "ACB":  ("Nucleus accumbens", "Striatum & pallidum"),
    "GENd": ("Geniculate group, dorsal thalamus", "Thalamus"),
    "RSP":  ("Retrosplenial area", "Isocortex"),
    "AON":  ("Anterior olfactory nucleus", "Olfactory areas"),
    "ZI":   ("Zona incerta", "Hypothalamus / Subthalamus"),
    "EPv":  ("Endopiriform nucleus, ventral part", "Olfactory areas"),
    "TEa":  ("Temporal association areas", "Isocortex"),
    "GU":   ("Gustatory areas", "Isocortex"),
    "GENv": ("Geniculate group, ventral thalamus", "Thalamus"),
    "BLAa": ("Basolateral amygdalar nucleus, anterior part", "Amygdala / Cortical subplate"),
    "APN":  ("Anterior pretectal nucleus", "Midbrain"),
    "VISC": ("Visceral area", "Isocortex"),
    "SH":   ("Septohippocampal nucleus", "Striatum & pallidum"),
    "ATN":  ("Anterior group of the dorsal thalamus", "Thalamus"),
    "EPI":  ("Epithalamus", "Thalamus"),
    "RT":   ("Reticular nucleus of the thalamus", "Thalamus"),
    "GPi":  ("Globus pallidus, internal segment", "Striatum & pallidum"),
    "NOT":  ("Nucleus of the optic tract", "Midbrain"),
    "BLAp": ("Basolateral amygdalar nucleus, posterior part", "Amygdala / Cortical subplate"),
    "STN":  ("Subthalamic nucleus", "Hypothalamus / Subthalamus"),
    "SPF":  ("Subparafascicular nucleus", "Thalamus"),
    "PP":   ("Peripeduncular nucleus", "Midbrain"),
    "OT":   ("Olfactory tubercle", "Olfactory areas"),
    "ECT":  ("Ectorhinal area", "Isocortex"),
    "MEPO": ("Median preoptic nucleus", "Hypothalamus / Subthalamus"),
}


def load_bit0_and_t3(session_folder):
    """Return bit0 rising edges and bit4 (T3 cue) rising edges from first probe events.hdf5."""
    p = sorted(session_folder.glob("*/FR_All_250ms.hdf5"))[0]
    ep = p.parent / "events.hdf5"
    with h5py.File(ep, "r") as f:
        if "events" not in f:
            return None, None
        ev = f["events"][:].astype("int64")
    assert ev.shape[1] == 2 and np.all(np.diff(ev[:, 0]) >= 0)
    b0 = (ev[:, 1] & 1) == 1
    b0_on = ev[b0 & ~np.r_[False, b0[:-1]], 0]
    b4 = (ev[:, 1] & 16) == 16
    b4_on = ev[b4 & ~np.r_[False, b4[:-1]], 0]
    return b0_on, b4_on


def build_table_s1_and_preflight():
    print("[1/4] Building Table_S1_Region_Coverage.csv & Fig. 1 Step 0 Preflight Manifest...")
    refs = s2.load_neuronset()
    s2.verify_datasum_tracks(ROOT, refs)
    unit_records = []
    manifest_rows = []
    empty_tracks = []
    malformed_trials = []
    total_valid_tracks = 0
    total_valid_units = 0

    for folder in sorted([p for p in (ROOT / "DataSum").iterdir() if p.is_dir()]):
        sname = folder.name
        mouse = sname[:3]
        probes = sorted(folder.glob("*/FR_All_250ms.hdf5"))
        n_tracks_total = len(probes)
        n_tracks_valid = 0
        sess_empty = []
        sess_units = 0
        sess_qc = 0
        sess_olf6 = 0
        sess_regs = set()
        T_ref = None

        for p in probes:
            sub = p.parent.relative_to(ROOT / "DataSum").as_posix()
            with h5py.File(p, "r") as f:
                tr = f["Trials"][:].T.astype("int64")
                if T_ref is None:
                    T_ref = tr
                su_all = f["SU_id"][0].astype(int)
            if sub not in refs:
                if sub not in s2.KNOWN_EMPTY_TRACKS:
                    raise RuntimeError(f"Unexpected unregistered track encountered: {sub}")
                sess_empty.append(p.parent.name)
                empty_tracks.append(sub)
                continue
            n_tracks_valid += 1
            total_valid_tracks += 1
            uid, reg = refs[sub]
            missing_su = np.setdiff1d(uid, su_all)
            if len(missing_su) > 0:
                raise RuntimeError(f"Missing {len(missing_su)} registered SU_id(s) in {sub}: {missing_su[:5].tolist()}")
            total_valid_units += len(uid)
            with h5py.File(p.parent / "goodWaveform.hdf5", "r") as wf:
                gw = wf["goodWaveform"][:]
            qc_mask = np.isin(uid, gw[0, gw[1] == 1])
            sess_units += len(uid)
            sess_qc += int(qc_mask.sum())
            sess_olf6 += int(np.isin(reg, list(OLF6)).sum())
            sess_regs.update(reg.tolist())
            for r_name, is_qc in zip(reg, qc_mask):
                unit_records.append((mouse, sname, sub, r_name, int(is_qc)))

        n_trials_total = len(T_ref)
        bad_idx = np.where(T_ref[:, 5] == 6)[0]
        for bi in bad_idx:
            malformed_trials.append(dict(
                session=sname, mouse=mouse, trial_row=int(bi),
                in_complete_24block=bool(bi < (n_trials_total // 24) * 24),
                col4=int(T_ref[bi, 4]), col5=int(T_ref[bi, 5]), col8=int(T_ref[bi, 8]),
            ))
        n_valid_outer = int((T_ref[:, 5] != 6).sum())
        n_blocks_24 = n_trials_total // 24
        b0_on, _ = load_bit0_and_t3(folder)
        has_events = b0_on is not None
        n_dual = int((T_ref[:, 8] != -1).sum())
        n_blank = int((T_ref[:, 8] == -1).sum())

        manifest_rows.append(dict(
            mouse=mouse, session=sname, n_tracks_total=n_tracks_total, n_tracks_valid=n_tracks_valid,
            empty_tracks=";".join(sess_empty), n_units_total=sess_units, n_units_qc=sess_qc,
            n_units_olf6=sess_olf6, n_regions=len(sess_regs),
            n_trials_total=n_trials_total, n_trials_valid_outer=n_valid_outer,
            n_malformed_col5_6=len(bad_idx), n_balanced_24blocks=n_blocks_24,
            n_balanced_trials=n_blocks_24 * 24, n_dual_trials=n_dual, n_blank_trials=n_blank,
            has_events_hdf5=has_events,
        ))

    if total_valid_tracks != 100 or total_valid_units != 22685:
        raise RuntimeError(
            f"Cohort integrity check failed in prep_plot_aux: {total_valid_tracks}/100 tracks, {total_valid_units}/22685 units."
        )
    if set(empty_tracks) != set(s2.KNOWN_EMPTY_TRACKS):
        raise RuntimeError(f"Unexpected empty tracks set: {sorted(empty_tracks)}")

    udf = pd.DataFrame(unit_records, columns=["mouse", "session", "track", "region", "qc"])
    assert len(udf) == 22685, f"Expected 22685 units, got {len(udf)}"
    assert int(udf["qc"].sum()) == 21516, f"Expected 21516 QC units, got {int(udf['qc'].sum())}"

    # Check which regions qualify for Fig. 4A (>=4 mice with >=10 units/session) & Fig. 4B (>=5 mice)
    sess_reg_counts = udf.groupby(["mouse", "session", "region"]).size().reset_index(name="n_u")
    qual_mice = sess_reg_counts[sess_reg_counts["n_u"] >= 10].groupby("region")["mouse"].nunique().to_dict()

    t_rows = []
    for reg, grp in udf.groupby("region"):
        full_name, macro = REGION_META[reg]
        n_m_qual = int(qual_mice.get(reg, 0))
        t_rows.append(dict(
            region=reg,
            full_name=full_name,
            macro_group=macro,
            is_olf6=reg in OLF6,
            n_units_total=len(grp),
            n_units_qc=int(grp["qc"].sum()),
            qc_fraction=round(float(grp["qc"].mean()), 4),
            n_mice_total=int(grp["mouse"].nunique()),
            n_sessions_total=int(grp["session"].nunique()),
            n_tracks_total=int(grp["track"].nunique()),
            n_mice_ge10units=n_m_qual,
            in_fig4a_ge4mice=n_m_qual >= 4,
            in_fig4b_ge5mice=n_m_qual >= 5,
            ge_100_units=len(grp) >= 100,
        ))
    ts1 = pd.DataFrame(t_rows).sort_values(["n_units_total", "region"], ascending=[False, True]).reset_index(drop=True)
    ts1.insert(0, "rank", np.arange(1, len(ts1) + 1))
    ts1.to_csv(VAL / "Table_S1_Region_Coverage.csv", index=False)

    mdf = pd.DataFrame(manifest_rows)
    mdf.to_csv(FIG1_PRE / "Session_Manifest_Fig1_20261217.csv", index=False)

    summary = dict(
        timestamp_pt="2026-12-17 23:45 PST",
        n_mice=int(mdf["mouse"].nunique()),
        mice=sorted(mdf["mouse"].unique().tolist()),
        n_sessions=int(len(mdf)),
        n_tracks_total=int(mdf["n_tracks_total"].sum()),
        n_tracks_valid=int(mdf["n_tracks_valid"].sum()),
        empty_tracks=empty_tracks,
        n_units_total=int(mdf["n_units_total"].sum()),
        n_units_qc=int(mdf["n_units_qc"].sum()),
        n_regions_cumulative=int(len(ts1)),
        n_regions_ge100=int(ts1["ge_100_units"].sum()),
        n_regions_fig4a_ge4mice=int(ts1["in_fig4a_ge4mice"].sum()),
        n_regions_fig4b_ge5mice=int(ts1["in_fig4b_ge5mice"].sum()),
        n_trials_total=int(mdf["n_trials_total"].sum()),
        n_trials_valid_outer=int(mdf["n_trials_valid_outer"].sum()),
        malformed_col5_6_trials=malformed_trials,
        n_balanced_24blocks=int(mdf["n_balanced_24blocks"].sum()),
        n_balanced_trials=int(mdf["n_balanced_trials"].sum()),
        n_sessions_with_events=int(mdf["has_events_hdf5"].sum()),
        n_mice_with_events=int(mdf.loc[mdf["has_events_hdf5"], "mouse"].nunique()),
        n_dual_trials_with_events=int(mdf.loc[mdf["has_events_hdf5"], "n_dual_trials"].sum()),
        n_blank_trials_with_events=int(mdf.loc[mdf["has_events_hdf5"], "n_blank_trials"].sum()),
    )
    (FIG1_PRE / "step0_preflight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  Table_S1: {len(ts1)} regions ({summary['n_regions_ge100']} >=100u, {summary['n_regions_fig4a_ge4mice']} Fig4A, {summary['n_regions_fig4b_ge5mice']} Fig4B)")
    print(f"  Preflight: {summary['n_mice']} mice, {summary['n_sessions']} sess, {summary['n_tracks_valid']}/{summary['n_tracks_total']} tracks, "
          f"{summary['n_units_total']} ({summary['n_units_qc']} QC) units, {summary['n_trials_valid_outer']} valid outer trials")
    return ts1, mdf, summary


def build_lick_bins_250ms():
    print("[2/4] Exporting lick_bins_250ms.csv (bit 0 rising edges, left-closed right-open 250 ms bins)...")
    edges = np.arange(-1.0, 12.01, 0.25)  # 52 bins: [-1.0, -0.75) .. [11.75, 12.0)
    centers = edges[:-1] + 0.125
    rows = []

    for folder in sorted([p for p in (ROOT / "DataSum").iterdir() if p.is_dir()]):
        b0_on, b4_on = load_bit0_and_t3(folder)
        if b0_on is None:
            continue
        p = sorted(folder.glob("*/FR_All_250ms.hdf5"))[0]
        with h5py.File(p, "r") as f:
            t = f["Trials"][:].T.astype("int64")
        mouse = folder.name[:3]
        sname = folder.name

        # Reconstruct T3 digital cue onset (bit 4 rising edge in [5.8, 6.2 s]) per trial
        t3_onset = np.full(len(t), -1, dtype="int64")
        for i, row in enumerate(t):
            if row[8] == -1:
                continue
            k = np.searchsorted(b4_on, row[0] + int(5.8 * 30000))
            if k < len(b4_on) and b4_on[k] < row[0] + int(6.2 * 30000):
                t3_onset[i] = b4_on[k]

        # T3-aligned inner lick flag: bit 0 rising edge in [T3_onset + 1.0, T3_onset + 2.0 s)
        t3_flag = np.zeros(len(t), dtype=bool)
        ok_t3 = t3_onset > 0
        t3_flag[ok_t3] = (
            np.searchsorted(b0_on, t3_onset[ok_t3] + int(2.0 * 30000), side="left")
            > np.searchsorted(b0_on, t3_onset[ok_t3] + int(1.0 * 30000), side="left")
        )
        col12_flag = (t[:, 12] == 1)
        valid_outer = (t[:, 5] != 6)

        # Compute per-trial 52-bin lick counts (left-closed right-open [lo, hi))
        n_tr = len(t)
        bin_counts = np.zeros((n_tr, len(centers)), dtype=np.int32)
        for i in range(n_tr):
            t0 = t[i, 0]
            i0 = np.searchsorted(b0_on, t0 + int(edges[0] * 30000), side="left")
            i1 = np.searchsorted(b0_on, t0 + int(edges[-1] * 30000), side="left")
            if i1 > i0:
                rel = (b0_on[i0:i1] - t0) / 30000.0
                # Exact left-closed right-open bin assignment
                bidx = np.floor((rel - edges[0]) / 0.25).astype(int)
                bidx = bidx[(bidx >= 0) & (bidx < len(centers))]
                for b in bidx:
                    bin_counts[i, b] += 1
        bin_has_lick = (bin_counts > 0).astype(float)
        bin_rate_hz = bin_counts / 0.25

        # Group schemes:
        # 1. cue_3cond (valid_outer & all_trials)
        # 2. col12_5cell (valid_outer)
        # 3. t3_1_2s_5cell (valid_outer & ok_t3 for dual)
        schemes = [
            ("cue_3cond_all", np.ones(n_tr, bool), [
                ("Blank", t[:, 8] == -1), ("Go", t[:, 8] == 2), ("No-Go", t[:, 8] == 16),
            ]),
            ("cue_3cond_valid_outer", valid_outer, [
                ("Blank", t[:, 8] == -1), ("Go", t[:, 8] == 2), ("No-Go", t[:, 8] == 16),
            ]),
            ("col12_5cell_valid_outer", valid_outer, [
                ("Blank", t[:, 8] == -1),
                ("Go_Lick", (t[:, 8] == 2) & col12_flag),
                ("Go_NoLick", (t[:, 8] == 2) & (~col12_flag)),
                ("NoGo_CR", (t[:, 8] == 16) & (~col12_flag)),
                ("NoGo_FA", (t[:, 8] == 16) & col12_flag),
            ]),
            ("t3_aligned_5cell_valid_outer", valid_outer, [
                ("Blank", t[:, 8] == -1),
                ("Go_Lick", (t[:, 8] == 2) & ok_t3 & t3_flag),
                ("Go_NoLick", (t[:, 8] == 2) & ok_t3 & (~t3_flag)),
                ("NoGo_CR", (t[:, 8] == 16) & ok_t3 & (~t3_flag)),
                ("NoGo_FA", (t[:, 8] == 16) & ok_t3 & t3_flag),
            ]),
        ]

        for s_tag, base_m, groups in schemes:
            for gname, gm in groups:
                m = base_m & gm
                cnt = int(m.sum())
                if cnt == 0:
                    continue
                p_lk = bin_has_lick[m].mean(axis=0)
                r_hz = bin_rate_hz[m].mean(axis=0)
                n_lk = bin_has_lick[m].sum(axis=0).astype(int)
                for bi, tc in enumerate(centers):
                    rows.append(dict(
                        scheme=s_tag, mouse=mouse, session=sname, group=gname,
                        n_trials=cnt, bin_idx=bi, t_start=float(edges[bi]), t_center=float(tc),
                        p_lick=float(p_lk[bi]), rate_hz=float(r_hz[bi]), n_trials_with_lick=int(n_lk[bi]),
                    ))

    df = pd.DataFrame(rows)
    df.to_csv(VAL / "lick_bins_250ms.csv", index=False)
    # Cross-verify 4-6 s dual trials have exact zero lick onsets
    mid_dual = df[(df.scheme == "cue_3cond_all") & (df.group.isin(["Go", "No-Go"])) & (df.t_start >= 4.0) & (df.t_start < 6.0)]
    assert int(mid_dual["n_trials_with_lick"].sum()) == 0, "Expected 0 dual licks in [4, 6) s!"
    print(f"  lick_bins_250ms.csv saved ({len(df)} rows); verified 0 dual-task licks in [4, 6) s across 23 sessions.")
    return df


def build_fig1_paired_sensitivity():
    print("[3/4] Exporting fig1_beh_paired_sensitivity.csv (paired-session Go_Lick vs Go_NoLick across 3 definitions)...")
    rows = []
    for folder in sorted([p for p in (ROOT / "DataSum").iterdir() if p.is_dir()]):
        b0_on, b4_on = load_bit0_and_t3(folder)
        if b0_on is None:
            continue
        p = sorted(folder.glob("*/FR_All_250ms.hdf5"))[0]
        with h5py.File(p, "r") as f:
            t = f["Trials"][:].T.astype("int64")
        t = t[t[:, 5] != 6]  # valid outer test only
        mouse = folder.name[:3]
        sname = folder.name

        t3_onset = np.full(len(t), -1, dtype="int64")
        for i, row in enumerate(t):
            if row[8] == -1:
                continue
            k = np.searchsorted(b4_on, row[0] + int(5.8 * 30000))
            if k < len(b4_on) and b4_on[k] < row[0] + int(6.2 * 30000):
                t3_onset[i] = b4_on[k]
        ok_t3 = t3_onset > 0
        flag_t3 = np.zeros(len(t), dtype=bool)
        flag_t3[ok_t3] = (
            np.searchsorted(b0_on, t3_onset[ok_t3] + int(2.0 * 30000), side="left")
            > np.searchsorted(b0_on, t3_onset[ok_t3] + int(1.0 * 30000), side="left")
        )
        flag_col12 = (t[:, 12] == 1)
        flag_65_80 = (
            np.searchsorted(b0_on, t[:, 0] + int(8.0 * 30000), side="left")
            > np.searchsorted(b0_on, t[:, 0] + int(6.5 * 30000), side="left")
        )

        go_mask = (t[:, 8] == 2)
        for defn, fl, valid_m in [
            ("original_col12", flag_col12, go_mask),
            ("t3_onset_1_2s", flag_t3, go_mask & ok_t3),
            ("bit0_65_80s", flag_65_80, go_mask),
        ]:
            m_pos = valid_m & fl
            m_neg = valid_m & (~fl)
            if m_pos.sum() == 0 or m_neg.sum() == 0:
                continue  # strictly paired sessions only
            lk_pos = float((t[m_pos, 6] == 1).mean())
            lk_neg = float((t[m_neg, 6] == 1).mean())
            paired_pos = (t[m_pos, 4] != t[m_pos, 5])
            paired_neg = (t[m_neg, 4] != t[m_neg, 5])
            acc_pos = float((((t[m_pos, 6] == 1) & paired_pos) | ((t[m_pos, 6] != 1) & (~paired_pos))).mean())
            acc_neg = float((((t[m_neg, 6] == 1) & paired_neg) | ((t[m_neg, 6] != 1) & (~paired_neg))).mean())
            rows.append(dict(
                definition=defn, mouse=mouse, session=sname,
                n_pos=int(m_pos.sum()), n_neg=int(m_neg.sum()),
                out_lick_pos=lk_pos, out_lick_neg=lk_neg, out_lick_diff=lk_pos - lk_neg,
                out_acc_pos=acc_pos, out_acc_neg=acc_neg, out_acc_diff=acc_pos - acc_neg,
            ))
    df = pd.DataFrame(rows)
    df.to_csv(VAL / "fig1_beh_paired_sensitivity.csv", index=False)
    for defn, grp in df.groupby("definition"):
        mm = grp.groupby("mouse")["out_lick_diff"].mean()
        r = s2.exact_wilcoxon(mm.values)
        print(f"  {defn:16s}: {len(grp)} paired sess, N={r['n']} mice, out_lick diff={r['mean']*100:+.2f} pp ({r['pos']}/{r['n']}, p={r['p']:.5f})")
    return df


def build_figS3_mem_cue_angles():
    print("[4/4] Exporting figS3_mem_cue_angles.csv...")
    gs = pd.read_csv(VAL / "geometry_and_sensitivity.csv")
    sub = gs[gs["tag"] == "sqrt_all_gap0"]
    rows = []
    for pname in ["olf6", "olf5", "all", "other"]:
        for ename in ["early", "in_samp", "mid", "in_resp", "late79"]:
            se = sub[(sub["pool"] == pname) & (sub["epoch"] == ename)]
            s = se[["pB", "pG", "pN", "pC", "cBC", "cGC", "cNC"]].sum()
            def pcos(c, pa, pb):
                return float(abs(c) / np.sqrt(pa * pb)) if (pa > 0 and pb > 0) else np.nan
            ms = se.groupby("mouse")[["pB", "pG", "pN", "pC", "cBC", "cGC", "cNC"]].sum()
            okB = (ms.pB > 0) & (ms.pC > 0)
            okG = (ms.pG > 0) & (ms.pC > 0)
            okN = (ms.pN > 0) & (ms.pC > 0)
            rows.append(dict(
                pool=pname, epoch=ename,
                pool_abs_cos_BC=pcos(s.cBC, s.pB, s.pC),
                pool_abs_cos_GC=pcos(s.cGC, s.pG, s.pC),
                pool_abs_cos_NC=pcos(s.cNC, s.pN, s.pC),
                n_mice_BC=int(okB.sum()),
                mouse_abs_cos_BC=float((ms.cBC[okB].abs() / np.sqrt(ms.pB[okB] * ms.pC[okB])).mean()) if okB.any() else np.nan,
                n_mice_GC=int(okG.sum()),
                mouse_abs_cos_GC=float((ms.cGC[okG].abs() / np.sqrt(ms.pG[okG] * ms.pC[okG])).mean()) if okG.any() else np.nan,
                n_mice_NC=int(okN.sum()),
                mouse_abs_cos_NC=float((ms.cNC[okN].abs() / np.sqrt(ms.pN[okN] * ms.pC[okN])).mean()) if okN.any() else np.nan,
            ))
    df = pd.DataFrame(rows)
    df.to_csv(VAL / "figS3_mem_cue_angles.csv", index=False)
    print(f"  figS3_mem_cue_angles.csv saved ({len(df)} rows).")
    return df


def main():
    build_table_s1_and_preflight()
    build_lick_bins_250ms()
    build_fig1_paired_sensitivity()
    build_figS3_mem_cue_angles()
    print("\nWORKSTREAM A1 (prep_plot_aux.py) + FIG 1 STEP 0 PREFLIGHT COMPLETED.")


if __name__ == "__main__":
    VAL.mkdir(parents=True, exist_ok=True)
    FIG1_PRE.mkdir(parents=True, exist_ok=True)
    main()
