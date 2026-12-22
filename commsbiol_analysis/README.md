# Dual-Task Neuropixels Analysis & Figure Pipeline (*Communications Biology*)

Reproducible Python analysis, figure-generation, Source Data, and Table S2 scripts for:

> **Cue-dependent population coding of odor memory during dual-task performance in mice**  
> Ermeng Huang†, Peiyuan Li†, Zhaoqin Chen, Man Dai, Xiaoxing Zhang & Chengyu Li*

This directory contains the self-contained Python pipeline accompanying the *Communications Biology* manuscript, added alongside the repository's original MATLAB codebase without modifying existing directories.

## 1. Directory Contents

| Path | Contents |
| :--- | :--- |
| `scripts/` | Validation & auxiliary preparation (`step2_rotation_validation.py`, `patch_v3_audit_fixes.py`, `prep_plot_aux.py`, `prep_supp_aux.py`), Source Data exporters (`export_source_data_xlsx.py`, `export_supp_tables_and_source_data.py`), and `build_table_s2_xlsx.py` (`Table S2`, 9 sheets) |
| `analysis_fig{1..4}_*/`, `analysis_supp_*/` | Per-figure cache builders (`build_fig*_cache.py`, `build_figS*_cache.py`), publication-grade vector plotting scripts (`draw_figure*_main.py`, `draw_figureS*_supp.py`, including pure-vector programmatic `Fig. 1a` v3.3 with zero raster/AI-image dependency), preflight checks, and frozen `*_plot_cache.json` files |
| `validation/` | `28` frozen intermediate CSV tables consumed by the cache builders (~5 MB) so all figure caches and plots can be rebuilt without re-reading raw HDF5 files |
| `methods/` | Archived Allen Mouse Brain Connectivity Atlas `AUD` bilateral projection matrix (`allen_10x21_AUD_frozen_verified.csv`), live-API re-computation (`max |Δ| = 1.121e-16`), experiment-ID manifest, verification script, and provenance note |
| `verification/` | Three independent verification scripts used for statistical cross-checking (output controlled via `DUALTASK_VERIFY_OUT`) |
| `requirements-analysis.txt`, `requirements-build.txt` | Exact Python package versions for analysis/plotting and Excel Table S2 build |
| `check_package.py`, `SHA256SUMS.txt` | Syntax compiler and SHA-256 integrity verifier |
| `PATH_MAP.md` | Complete index of default path literals and environment-variable overrides |

**Notes on scope and reproducibility:**
- **Raw data** (`DataSum/`, `FR_All_250ms.hdf5`, `events.hdf5`, `goodWaveform.hdf5`, `reactived-neuron.mat`, `session_behavior.mat`) are not stored in Git due to size; set `DUALTASK_DATA_ROOT` to your local copy of the deposited dataset.
- **Figure 1 (`draw_figure1_main.py`, v3.3)** renders the head-fixed mouse, restraint tube, 4× Neuropixels probes, odor nozzle, and lickport programmatically using pure matplotlib vector primitives (no external image files or generative AI artwork required).
- **Pre-release verification**: Every Python script passes byte-compilation (`check_package.py`) and every bundled file is verified against `SHA256SUMS.txt`. A full clean-machine re-run from raw multi-gigabyte HDF5 files was not executed on GitHub CI; the `28` intermediate `validation/` CSVs and frozen `*_plot_cache.json` files are included directly so all figure renderers can be tested offline.

## 2. Environments

- **Analysis & figure rendering**: Python 3.9.19 (`requirements-analysis.txt`: `h5py 3.11.0`, `numpy 1.26.4`, `scipy 1.13.0`, `pandas 2.2.2`, `matplotlib 3.9.0`, `Pillow 10.3.0`).
- **Table S2 workbook builder** (`scripts/build_table_s2_xlsx.py`): Python 3.14.0 (`requirements-build.txt`: `numpy 2.3.5`, `scipy 1.17.1`, `pandas 3.0.2`, `xlsxwriter 3.2.9`).

## 3. Pipeline Order

```text
raw data (DUALTASK_DATA_ROOT)
  ──► scripts/step2_rotation_validation.py       → validation/geometry_and_sensitivity.csv, permutation_4999.csv, ...
  ──► scripts/patch_v3_audit_fixes.py            → validation/beh_2x2_audit.csv, lick_events_bit0_audit.csv, nolic_strict_bit0.csv, ...
  ──► scripts/prep_plot_aux.py                   → validation/bins_250ms.csv, lick_bins_250ms.csv, Table_S1_Region_Coverage.csv, ...
  ──► scripts/prep_supp_aux.py                   → validation/supp_*.csv
validation/*.csv
  ──► analysis_fig{1..4}_*/…/build_fig*_cache.py → fig*_plot_cache.json
  ──► analysis_supp_*/…/build_figS*_cache.py     → figS*_plot_cache.json
plot caches
  ──► draw_figure*_main.py / draw_figureS*_supp.py → Figure*.png / .pdf / .svg
  ──► scripts/export_*_source_data*.py           → Source_Data_*.xlsx, Table_S1_Region_Coverage.xlsx
  ──► scripts/build_table_s2_xlsx.py             → Table_S2_Complete_Statistics.xlsx (9 sheets)
```

## 4. Quick Verification

```bash
cd commsbiol_analysis
python check_package.py
```

To re-render Figure 1 directly from the bundled frozen cache:

```bash
export DUALTASK_OUT_ROOT="$(pwd)"
python -B analysis_fig1_20261217/step2_final_figures/draw_figure1_main.py
```

## 5. Key Methodological Conventions Encoded in the Scripts

- `goodWaveform.hdf5` is always matched to units by `SU_id`, never by row index.
- Neural decoding uses leave-one-block-out cross-validation across `242` complete, balanced 24-trial blocks (`5,808` trials); `gap1` excludes `|k − j| ≤ 1` in both ROC-AUC and `cross_block_dot`.
- Capacitive licks are extracted as `bit 0` rising edges (`state & 1`) from `30 kHz` 5-bit `events.hdf5` records (`23/26` sessions; scripts check `"events" in f`).
- Statistical unit is the mouse (`N = 9`, `N = 7`, `N = 6`, or `N = 8` where explicitly noted), using exact two-sided paired Wilcoxon signed-rank tests (`|x| ≤ 1e-12` dropped, average-rank ties after rounding to `1e-12`) and `(1 + #) / (n_valid + 1)` permutation *p*-values.
- `TT` denotes *Taenia tecta*; `ORB` denotes the parent orbital area; Allen projection analyses use the archived bilateral `AUD` matrix (`allen_10x21_AUD_frozen_verified.csv`).
