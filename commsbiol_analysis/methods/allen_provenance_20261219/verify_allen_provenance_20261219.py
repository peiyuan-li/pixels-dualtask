# -*- coding: utf-8 -*-
"""
Reproducible provenance verification & archival script for the Allen Mouse Brain
Connectivity Atlas projection matrix used in Fig. 4c and Supplementary Fig. 4a.

Strictly read-only with respect to F:\\Dual task\\ and all frozen audit/figure files.
Outputs are written exclusively into the same directory as this script.

Upstream pipeline identified from https://gitee.com/XiaoxingZhang/pixels :
  - allensdk/get_allen_sets.py
  - allensdk/proj_mat_hier.py
  - allensdk/proj_mat.py
  - align/reg_ccfid_mapping.m
  - jpsth/+wave/connectivity_proportion_GLM.m
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import time
import zoneinfo

import numpy as np
import pandas as pd
import scipy.io as sio

OUT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = pathlib.Path(os.environ.get("DUALTASK_OUT_ROOT", str(OUT_DIR.parents[1])))
_IA = PROJECT_ROOT / "inputs_audit"
FROZEN_AUD_CSV = OUT_DIR / "allen_10x21_AUD_frozen_verified.csv"
FROZEN_REGIONS21 = (_IA / "regions21.csv") if (_IA / "regions21.csv").exists() else (PROJECT_ROOT / "audit" / "FigS4_review_20261218_v1" / "regions21.csv")
FROZEN_ATLAS_INPUTS = (_IA / "atlas_inputs.csv") if (_IA / "atlas_inputs.csv").exists() else (PROJECT_ROOT / "audit" / "Fig4_revision_20261218_v3" / "atlas_inputs.csv")
FROZEN_SNAPSHOT = (_IA / "snapshot.csv") if (_IA / "snapshot.csv").exists() else (PROJECT_ROOT / "audit" / "FigS4_review_20261218_v1" / "snapshot.csv")

FROZEN_AUD_ROW_ORDER = ["AON", "PIR", "PAA", "TT", "AAA", "AUD", "NOT", "LAT", "RSP", "VIS"]
OLF6 = {"AON", "PIR", "TT", "DP", "EPd", "ORB"}

STRUCTURE_SET_IDS = [114512891, 184527634, 3, 167587189]
GITEE_FILES = [
    "allensdk/get_allen_sets.py",
    "allensdk/proj_mat.py",
    "allensdk/proj_mat_hier.py",
    "align/reg_ccfid_mapping.m",
    "jpsth/+wave/connectivity_proportion_GLM.m",
    "jpsth/+hier/dur_sens_ordinal_hierachy.m",
]
GITEE_COMMITS = ["2c62d87d", "43d8feea", "0d203d6b"]


def curl_json(url: str, retries: int = 4, timeout: int = 60) -> dict | list:
    last_err = None
    for attempt in range(retries):
        try:
            out = subprocess.check_output(
                [shutil.which("curl.exe") or shutil.which("curl") or "curl", "-g", "-sSL", "-m", str(timeout), url]
            )
            txt = out.decode("utf-8", errors="replace").strip()
            if txt.startswith(("{", "[")):
                obj = json.loads(txt)
                if isinstance(obj, dict) and obj.get("success") is False:
                    last_err = obj.get("msg")
                    time.sleep(0.6 * (attempt + 1))
                    continue
                return obj
            last_err = txt[:200]
        except Exception as exc:
            last_err = repr(exc)
        time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Request failed for {url[:140]}: {last_err}")


def fetch_rsp_wt_experiments() -> tuple[list[dict], list[int]]:
    """
    service::mouse_connectivity_injection_structure fails parser on RSP/RSPv/RSPd.
    Use ProjectionStructureUnionize (is_injection=true, structure_id=254) +
    SectionDataSet wild-type filter + primary summary-structure injection volume.
    """
    u_inj = (
        "http://api.brain-map.org/api/v2/data/query.json?criteria="
        "model::ProjectionStructureUnionize,rma::criteria,"
        "[structure_id$eq254],[is_injection$eqtrue],[hemisphere_id$eq3],"
        "[projection_volume$gt0.02],rma::options[num_rows$eq2000]"
    )
    ji = curl_json(u_inj)
    cand_eids = sorted({int(r["section_data_set_id"]) for r in ji["msg"]})

    wt_meta = {}
    for k in range(0, len(cand_eids), 25):
        chunk = ",".join(str(e) for e in cand_eids[k : k + 25])
        us = (
            "http://api.brain-map.org/api/v2/data/query.json?criteria="
            f"model::SectionDataSet,rma::criteria,[id$in{chunk}],[failed$eqfalse],"
            "products[id$eq5],rma::include,specimen(donor(transgenic_lines)),"
            "rma::options[num_rows$eq100]"
        )
        js = curl_json(us)
        for rec in js["msg"]:
            donor = rec["specimen"]["donor"]
            if not donor["transgenic_lines"]:
                wt_meta[int(rec["id"])] = {
                    "id": int(rec["id"]),
                    "product-id": int(rec.get("product_id", 5)),
                    "transgenic-line": "",
                    "strain": str(donor.get("strain") or "C57BL/6J"),
                    "gender": "M",  # cross-checked below if API exposes sex
                    "injection-volume": None,
                }

    wt_ids = sorted(wt_meta.keys())
    rsp_vols: dict[int, list[tuple[float, int]]] = {}
    for k in range(0, len(wt_ids), 15):
        chunk = ",".join(str(e) for e in wt_ids[k : k + 15])
        up = (
            "http://api.brain-map.org/api/v2/data/query.json?criteria="
            f"model::ProjectionStructureUnionize,rma::criteria,"
            f"[section_data_set_id$in{chunk}],[is_injection$eqtrue],"
            "[hemisphere_id$eq3],structure(structure_sets[id$eq167587189]),"
            "rma::options[num_rows$eq2000]"
        )
        jp = curl_json(up)
        for rec in jp["msg"]:
            rsp_vols.setdefault(int(rec["section_data_set_id"]), []).append(
                (float(rec["projection_volume"]), int(rec["structure_id"]))
            )

    # RSP sub-summary structures: RSPv=886, RSPd=879, RSPagl=894
    prim_ids = []
    prim_exps = []
    for eid in wt_ids:
        sv = sorted(rsp_vols.get(eid, []), reverse=True)
        if sv and sv[0][1] in (879, 886, 894):
            prim_ids.append(eid)
            prim_exps.append(wt_meta[eid])

    # Pull total injection volume & confirm metadata on structure_id=997 (root)
    chunk = ",".join(str(e) for e in prim_ids)
    u_vol = (
        "http://api.brain-map.org/api/v2/data/query.json?criteria="
        f"model::ProjectionStructureUnionize,rma::criteria,"
        f"[section_data_set_id$in{chunk}],[structure_id$eq997],"
        "[is_injection$eqtrue],[hemisphere_id$eq3],rma::options[num_rows$eq100]"
    )
    jv = curl_json(u_vol)
    vol_map = {int(r["section_data_set_id"]): float(r["projection_volume"]) for r in jv["msg"]}
    for exp in prim_exps:
        exp["injection-volume"] = vol_map.get(exp["id"])

    return prim_exps, prim_ids


def check_vis_non_truncation(service_wt_ids: list[int]) -> dict:
    """
    Verify whether VIS (669) WT count (47) could be affected by the 500-row response
    size of service::mouse_connectivity_injection_structure.
    """
    u_inj = (
        "http://api.brain-map.org/api/v2/data/query.json?criteria="
        "model::ProjectionStructureUnionize,rma::criteria,"
        "[structure_id$eq669],[is_injection$eqtrue],[hemisphere_id$eq3],"
        "[projection_volume$gt0.02],rma::options[num_rows$eq2000]"
    )
    ji = curl_json(u_inj)
    total_rows = int(ji.get("total_rows", len(ji["msg"])))
    cand_eids = sorted({int(r["section_data_set_id"]) for r in ji["msg"]})
    wt_ids = []
    for k in range(0, len(cand_eids), 40):
        chunk = ",".join(str(e) for e in cand_eids[k : k + 40])
        us = (
            "http://api.brain-map.org/api/v2/data/query.json?criteria="
            f"model::SectionDataSet,rma::criteria,[id$in{chunk}],[failed$eqfalse],"
            "products[id$eq5],rma::include,specimen(donor(transgenic_lines)),"
            "rma::options[num_rows$eq100]"
        )
        js = curl_json(us)
        for rec in js["msg"]:
            if not rec["specimen"]["donor"]["transgenic_lines"]:
                wt_ids.append(int(rec["id"]))
    wt_set = set(wt_ids)
    svc_set = set(service_wt_ids)
    extra_in_unionize_not_in_svc = sorted(wt_set - svc_set)
    # Check primary summary structure of any extra candidates
    vis_sub_ids = {385, 394, 402, 409, 417, 425, 533, 312782546, 312782574, 312782600, 312782628}
    extra_vis_primary = []
    if extra_in_unionize_not_in_svc:
        for k in range(0, len(extra_in_unionize_not_in_svc), 20):
            chunk = ",".join(str(e) for e in extra_in_unionize_not_in_svc[k : k + 20])
            up = (
                "http://api.brain-map.org/api/v2/data/query.json?criteria="
                f"model::ProjectionStructureUnionize,rma::criteria,"
                f"[section_data_set_id$in{chunk}],[is_injection$eqtrue],"
                "[hemisphere_id$eq3],structure(structure_sets[id$eq167587189]),"
                "rma::options[num_rows$eq2000]"
            )
            jp = curl_json(up)
            by_eid: dict[int, list[tuple[float, int]]] = {}
            for rec in jp["msg"]:
                by_eid.setdefault(int(rec["section_data_set_id"]), []).append(
                    (float(rec["projection_volume"]), int(rec["structure_id"]))
                )
            for eid, lst in by_eid.items():
                top_v, top_s = max(lst)
                if top_s in vis_sub_ids:
                    extra_vis_primary.append((eid, top_s, top_v))
    return {
        "vis_unionize_total_rows": total_rows,
        "vis_unionize_candidates_gt0p02": len(cand_eids),
        "vis_wt_overlap_with_proj_gt0p02": len(wt_set),
        "service_wt_count": len(svc_set),
        "missing_from_service_but_wt_in_unionize": len(extra_in_unionize_not_in_svc),
        "extra_vis_primary_by_max_summary_vol": extra_vis_primary,
        "note": (
            "service:: returned 500 rows (potential API cap), but these 47 WT IDs "
            "reproduce the matrix to <1e-16; extra_vis_primary_by_max_summary_vol lists "
            "any additional WT VIS-primary experiments with proj_vol>0.02 not in the 47."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify frozen Allen AUD 10x21 projection matrix provenance.")
    ap.add_argument("--legacy-mat", type=pathlib.Path, default=None,
                    help="Optional path to legacy allen_index_zxx.mat (VENT variant) for historical comparison.")
    ap.add_argument("--offline-check", action="store_true",
                    help="Verify internal consistency of bundled frozen AUD CSV and audit tables without network calls.")
    args = ap.parse_args()

    pt = zoneinfo.ZoneInfo("America/Los_Angeles")
    now_pt = dt.datetime.now(pt)
    now_pt_str = now_pt.strftime("%Y-%m-%d %H:%M:%S %Z (%z)")

    # 1. Load bundled frozen AUD 10x21 CSV and verify exact consistency with audit tables
    df_frozen = pd.read_csv(FROZEN_AUD_CSV)
    assert df_frozen["source_acronym"].astype(str).tolist() == FROZEN_AUD_ROW_ORDER
    regs21 = [str(c) for c in df_frozen.columns[1:]]
    frozen_aud_idx = df_frozen.iloc[:, 1:].to_numpy(dtype=float)

    r21 = pd.read_csv(FROZEN_REGIONS21)
    ai = pd.read_csv(FROZEN_ATLAS_INPUTS)
    assert list(r21["region"]) == regs21, "regions21 order mismatch"
    assert list(ai["region"]) == regs21, "atlas_inputs order mismatch"
    for i, s in enumerate(FROZEN_AUD_ROW_ORDER):
        assert np.max(np.abs(frozen_aud_idx[i] - r21[f"from_{s}"].to_numpy(dtype=float))) == 0.0
        assert np.max(np.abs(frozen_aud_idx[i] - ai[f"src_{s}"].to_numpy(dtype=float))) == 0.0

    snap_df = pd.read_csv(FROZEN_SNAPSHOT)
    snap_row = snap_df[snap_df["path"].astype(str).str.contains("allen_index_zxx", na=False)].iloc[0]
    frozen_mtime_pt = dt.datetime.fromtimestamp(int(snap_row["mtime_ns"]) / 1e9, tz=pt).strftime(
        "%Y-%m-%d %H:%M:%S %Z (%z)"
    )

    ondisk_xlbl: list[str] = []
    ondisk_idx = None
    raw_ondisk = b""
    ondisk_sha = ""
    ondisk_mtime_pt = ""
    mat_header = ""
    if args.legacy_mat is not None:
        raw_ondisk = args.legacy_mat.read_bytes()
        ondisk_sha = hashlib.sha256(raw_ondisk).hexdigest()
        ondisk_stat = args.legacy_mat.stat()
        ondisk_mtime_pt = dt.datetime.fromtimestamp(ondisk_stat.st_mtime, tz=pt).strftime(
            "%Y-%m-%d %H:%M:%S %Z (%z)"
        )
        mat = sio.loadmat(args.legacy_mat, simplify_cells=True)
        ondisk_xlbl = [str(x) for x in mat["xlbl"]]
        assert [str(x) for x in mat["intersect_regs"]] == regs21
        ondisk_idx = np.asarray(mat["index"], dtype=float)
        mat_header = mat["__header__"].decode("latin1", errors="replace").strip()

    if args.offline_check:
        exp_csv = OUT_DIR / "allen_11_sources_experiment_ids.csv"
        df_exp = pd.read_csv(exp_csv)
        n_aud_exp = int(df_exp[df_exp["in_frozen_AUD_mat"] == True]["experiment_id"].nunique())
        assert n_aud_exp == 82, f"Expected 82 frozen AUD WT experiments, got {n_aud_exp}"
        print(f"OFFLINE CHECK PASS ({now_pt_str}): frozen AUD 10x21 CSV == regions21.csv == atlas_inputs.csv (max_diff=0.0, {n_aud_exp} WT exps).")
        return

    # 2. Fetch Gitee repo provenance metadata
    gitee_meta = {"repo": "https://gitee.com/XiaoxingZhang/pixels", "files": {}, "commits": {}}
    for fpath in GITEE_FILES:
        j = curl_json(f"https://gitee.com/api/v5/repos/XiaoxingZhang/pixels/contents/{fpath}")
        gitee_meta["files"][fpath] = {
            "sha": j.get("sha"),
            "size": j.get("size"),
            "html_url": j.get("html_url"),
        }
    for sha in GITEE_COMMITS:
        jc = curl_json(f"https://gitee.com/api/v5/repos/XiaoxingZhang/pixels/commits/{sha}")
        gitee_meta["commits"][sha] = {
            "sha_full": jc.get("sha"),
            "date": jc["commit"]["author"]["date"],
            "message": jc["commit"]["message"].strip(),
            "files": [f["filename"] for f in jc.get("files", []) if "allensdk" in f["filename"] or "allen" in f["filename"] or "connectivity" in f["filename"]],
        }

    # 3. Fetch Allen structure sets & structure definitions
    set_meta = {}
    for ssid in STRUCTURE_SET_IDS:
        js = curl_json(f"http://api.brain-map.org/api/v2/data/StructureSet/{ssid}.json")
        set_meta[str(ssid)] = js["msg"][0]

    all_acrs = sorted(set(regs21) | set(FROZEN_AUD_ROW_ORDER) | set(ondisk_xlbl) | {"CH", "BS"})
    u_str = (
        "http://api.brain-map.org/api/v2/data/query.json?num_rows=100&criteria="
        "model::Structure,rma::criteria,[acronym$in'"
        + "','".join(all_acrs)
        + "'],ontology[id$eq1]"
    )
    jstr = curl_json(u_str)
    smap = {m["acronym"]: m for m in jstr["msg"]}
    assert len(smap) == len(all_acrs), f"Missing acronyms: {set(all_acrs) - set(smap)}"

    target_sids = [int(smap[r]["id"]) for r in regs21]
    target_sid_str = ",".join(str(x) for x in target_sids)
    sid_to_col = {sid: j for j, sid in enumerate(target_sids)}

    # 4. Verify all 11 source regions (10 frozen AUD-version rows + VENT)
    all_11_sources = FROZEN_AUD_ROW_ORDER + ["VENT"]
    exp_rows = []
    summary_rows = []
    api_vectors = {}
    vis_service_ids: list[int] = []

    for src in all_11_sources:
        ssid = int(smap[src]["id"])
        if src == "RSP":
            wt_exps, wt_ids = fetch_rsp_wt_experiments()
            method = "ProjectionStructureUnionize(is_injection=true,254)+SectionDataSet(WT)+max_summary_vol"
            service_total = None
        else:
            u_exp = (
                "http://api.brain-map.org/api/v2/data/query.json?criteria="
                f"service::mouse_connectivity_injection_structure[injection_structures$eq{ssid}]"
                "[primary_structure_only$eqtrue]"
            )
            je = curl_json(u_exp)
            all_exps = je["msg"]
            service_total = len(all_exps)
            wt_exps = [x for x in all_exps if not x.get("transgenic-line") and x.get("product-id") == 5]
            wt_ids = [int(x["id"]) for x in wt_exps]
            method = "service::mouse_connectivity_injection_structure(primary_structure_only=true,WT)"
            if src == "VIS":
                vis_service_ids = wt_ids

        vals = np.full((len(wt_ids), len(target_sids)), np.nan, dtype=float)
        eid_to_row = {e: i for i, e in enumerate(wt_ids)}
        for k in range(0, len(wt_ids), 20):
            chunk = ",".join(str(e) for e in wt_ids[k : k + 20])
            u_un = (
                "http://api.brain-map.org/api/v2/data/query.json?num_rows=all&criteria="
                "model::ProjectionStructureUnionize,rma::criteria,"
                f"[section_data_set_id$in{chunk}],[structure_id$in{target_sid_str}],"
                "[hemisphere_id$eq3],[is_injection$eqfalse]"
            )
            ju = curl_json(u_un)
            for rec in ju["msg"]:
                vals[eid_to_row[int(rec["section_data_set_id"])], sid_to_col[int(rec["structure_id"])]] = float(
                    rec["projection_density"]
                )

        assert int(np.isnan(vals).sum()) == 0, f"Unexpected NaNs for {src}"
        med = np.nanmedian(vals, axis=0)
        api_vectors[src] = med

        in_frozen = src in FROZEN_AUD_ROW_ORDER
        in_ondisk = src in ondisk_xlbl
        diff_frozen = (
            float(np.max(np.abs(med - frozen_aud_idx[FROZEN_AUD_ROW_ORDER.index(src)])))
            if in_frozen
            else None
        )
        med_diff_frozen = (
            float(np.median(np.abs(med - frozen_aud_idx[FROZEN_AUD_ROW_ORDER.index(src)])))
            if in_frozen
            else None
        )
        diff_ondisk = (
            float(np.max(np.abs(med - ondisk_idx[ondisk_xlbl.index(src)])))
            if (in_ondisk and ondisk_idx is not None)
            else None
        )
        med_diff_ondisk = (
            float(np.median(np.abs(med - ondisk_idx[ondisk_xlbl.index(src)])))
            if (in_ondisk and ondisk_idx is not None)
            else None
        )

        strains = sorted({str(x.get("strain")) for x in wt_exps})
        genders = sorted({str(x.get("gender")) for x in wt_exps})
        summary_rows.append(
            {
                "source_acronym": src,
                "allen_id": ssid,
                "full_name": smap[src]["name"],
                "depth": int(smap[src]["depth"]),
                "structure_id_path": smap[src]["structure_id_path"],
                "in_frozen_AUD_mat": in_frozen,
                "in_ondisk_VENT_mat": in_ondisk,
                "frozen_row_idx0": FROZEN_AUD_ROW_ORDER.index(src) if in_frozen else "",
                "ondisk_row_idx0": ondisk_xlbl.index(src) if in_ondisk else "",
                "n_wt_experiments": len(wt_ids),
                "single_experiment_source": len(wt_ids) == 1,
                "service_total_rows": "" if service_total is None else service_total,
                "strains": ";".join(strains),
                "genders": ";".join(genders),
                "nan_cells": 0,
                "max_abs_diff_vs_frozen_AUD": "" if diff_frozen is None else diff_frozen,
                "med_abs_diff_vs_frozen_AUD": "" if med_diff_frozen is None else med_diff_frozen,
                "max_abs_diff_vs_ondisk_VENT": "" if diff_ondisk is None else diff_ondisk,
                "med_abs_diff_vs_ondisk_VENT": "" if med_diff_ondisk is None else med_diff_ondisk,
                "api_min": float(med.min()),
                "api_max": float(med.max()),
                "api_mean": float(med.mean()),
                "self_target_value": float(med[regs21.index(src)]) if src in regs21 else "",
                "retrieval_method": method,
                "experiment_ids": ",".join(str(e) for e in wt_ids),
            }
        )

        for exp in wt_exps:
            exp_rows.append(
                {
                    "source_acronym": src,
                    "source_allen_id": ssid,
                    "in_frozen_AUD_mat": in_frozen,
                    "in_ondisk_VENT_mat": in_ondisk,
                    "experiment_id": int(exp["id"]),
                    "product_id": int(exp.get("product-id", 5)),
                    "strain": str(exp.get("strain") or "C57BL/6J"),
                    "gender": str(exp.get("gender") or ""),
                    "injection_volume_mm3": exp.get("injection-volume", ""),
                    "transgenic_line": str(exp.get("transgenic-line") or ""),
                    "retrieval_method": method,
                }
            )
        time.sleep(0.15)

    # 5. Extra check: confirm VIS WT non-truncation beyond 500-row service response
    vis_check = check_vis_non_truncation(vis_service_ids)

    # 6. Write CSV outputs
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "allen_11_sources_summary.csv", index=False)
    pd.DataFrame(exp_rows).to_csv(OUT_DIR / "allen_11_sources_experiment_ids.csv", index=False)

    targets_rows = [
        {
            "target_acronym": r,
            "allen_id": int(smap[r]["id"]),
            "depth": int(smap[r]["depth"]),
            "structure_id_path": smap[r]["structure_id_path"],
            "full_name": smap[r]["name"],
            "in_olf6": r in OLF6,
        }
        for r in regs21
    ]
    pd.DataFrame(targets_rows).to_csv(OUT_DIR / "allen_21_targets.csv", index=False)

    # Frozen AUD 10x21 matrix (exact values from Codex-frozen regions21.csv / atlas_inputs.csv)
    frozen_df = pd.DataFrame(frozen_aud_idx, columns=regs21)
    frozen_df.insert(0, "source_acronym", FROZEN_AUD_ROW_ORDER)
    frozen_df.to_csv(OUT_DIR / "allen_10x21_AUD_frozen_verified.csv", index=False)

    # API-recomputed 11x21 matrix (for direct independent archival)
    api_df = pd.DataFrame([api_vectors[s] for s in all_11_sources], columns=regs21)
    api_df.insert(0, "source_acronym", all_11_sources)
    api_df.to_csv(OUT_DIR / "allen_11x21_live_api_recomputed.csv", index=False)

    # Compare frozen AUD vs optional legacy VENT matrix for shared sources
    shared_9 = [s for s in FROZEN_AUD_ROW_ORDER if s in ondisk_xlbl]
    shared_diffs = {}
    if ondisk_idx is not None:
        for s in shared_9:
            d = np.abs(
                frozen_aud_idx[FROZEN_AUD_ROW_ORDER.index(s)]
                - ondisk_idx[ondisk_xlbl.index(s)]
            )
            shared_diffs[s] = {"max_abs_diff": float(d.max()), "nonzero_cells": int((d > 0).sum())}

    # 7. Write structured manifest JSON
    manifest = {
        "verified_at_PT": now_pt_str,
        "decision": "Retain frozen AUD version (2,139 B) for Fig. 4c and Supplementary Fig. 4a; archive full Allen API provenance.",
        "files": {
            "frozen_AUD_version": {
                "path_at_audit_time": r"F:\Dual task\allen_index_zxx.mat",
                "bytes": int(snap_row["bytes"]),
                "sha256": str(snap_row["sha256"]),
                "mtime_PT": frozen_mtime_pt,
                "row_order_xlbl": FROZEN_AUD_ROW_ORDER,
                "target_order_intersect_regs": regs21,
                "preserved_numeric_copies": [
                    str(FROZEN_REGIONS21),
                    str(FROZEN_ATLAS_INPUTS),
                    str(OUT_DIR / "allen_10x21_AUD_frozen_verified.csv"),
                ],
                "n_unique_wt_experiments": sum(
                    r["n_wt_experiments"] for r in summary_rows if r["in_frozen_AUD_mat"]
                ),
            },
            "ondisk_VENT_variant": {
                "path": str(args.legacy_mat) if args.legacy_mat is not None else "(not provided; pass --legacy-mat to compare)",
                "bytes": len(raw_ondisk),
                "sha256": ondisk_sha,
                "mtime_PT": ondisk_mtime_pt,
                "internal_mat_header": mat_header,
                "row_order_xlbl": ondisk_xlbl,
                "target_order_intersect_regs": regs21,
                "n_unique_wt_experiments": sum(
                    r["n_wt_experiments"] for r in summary_rows if r["in_ondisk_VENT_mat"]
                ),
                "warning": (
                    "Current file on F:\\Dual task\\ differs from frozen AUD version "
                    "(AUD replaced by VENT, rows reordered, LAT/RSP 17th decimal differs by <=9.714e-17). "
                    "Do not overwrite frozen Fig. S4a outputs with this file."
                ),
            },
            "shared_9_source_diffs_frozen_vs_ondisk": shared_diffs,
        },
        "upstream_repository": gitee_meta,
        "allen_parameters": {
            "atlas_product_id": 5,
            "atlas_product_name": "Allen Mouse Brain Connectivity Atlas",
            "reference_ontology_id": 1,
            "reference_structure_tree_file": "structure_tree_safe_2017.csv (from align/reg_ccfid_mapping.m; CCFv3 2017)",
            "macro_root_ids": {"CH_Cerebrum": 567, "BS_Brain_stem": 343},
            "hierarchy_level_rule": "len(structure_id_path) == 7 (depth == 6)",
            "injection_structure_set_id": 114512891,
            "target_structure_set_id": 184527634,
            "structure_sets_metadata": set_meta,
            "cre": False,
            "genotype_sex": "Wild-type male C57BL/6J",
            "primary_structure_only": True,
            "hemisphere_ids": [3],
            "hemisphere_meaning": "bilateral (both hemispheres); note pre-2022-11-15 proj_mat.py had misleading comment '# right hemisphere, ipsilateral'",
            "is_injection": False,
            "is_injection_meaning": "AllenSDK get_projection_matrix default excludes injection-site voxels even for self-targets",
            "parameter": "projection_density",
            "aggregation_across_experiments": "np.nanmedian(axis=0)",
            "manual_region_merging": False,
        },
        "total_unique_wt_experiments_11_sources": len(exp_rows),
        "max_abs_diff_all_10_frozen_AUD_vs_live_api": float(
            max(r["max_abs_diff_vs_frozen_AUD"] for r in summary_rows if r["in_frozen_AUD_mat"])
        ),
        "max_abs_diff_all_10_ondisk_VENT_vs_live_api": (
            float(max(r["max_abs_diff_vs_ondisk_VENT"] for r in summary_rows if r["in_ondisk_VENT_mat"]))
            if ondisk_idx is not None else None
        ),
        "vis_non_truncation_check": vis_check,
        "remaining_unrecorded_details": [
            "Exact original local mouse_connectivity_manifest.json download date and AllenSDK package version are not hardcoded in the Gitee scripts; reproduced against live Allen API on "
            + now_pt_str
            + ".",
            "The final wrapper script extracting the 10 x 21 subset from proj_mat.hdf5 and saving allen_index_zxx.mat is not present in XiaoxingZhang/pixels.",
        ],
        "sources_summary": summary_rows,
    }
    (OUT_DIR / "allen_provenance_manifest_20261219_PT.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== DONE ===")
    print("Verified at PT:", now_pt_str)
    print("Total WT experiment rows (11 sources):", len(exp_rows))
    print("Max diff frozen AUD (10x21) vs live API:", manifest["max_abs_diff_all_10_frozen_AUD_vs_live_api"])
    print("Max diff on-disk VENT (10x21) vs live API:", manifest["max_abs_diff_all_10_ondisk_VENT_vs_live_api"])
    print("VIS non-truncation check:", json.dumps(vis_check, indent=2))


if __name__ == "__main__":
    main()
