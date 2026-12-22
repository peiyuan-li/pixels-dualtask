# Dual-Task Neuropixels Analysis & Figure Pipeline (*Communications Biology*)

Reproducible Python analysis, figure-generation, Source Data, and Table S2 scripts for:

> **Cue-dependent population coding of odor memory during dual-task performance in mice**  
> Ermeng Huang†, Peiyuan Li†, Zhaoqin Chen, Man Dai, Xiaoxing Zhang & Chengyu Li*

This directory contains the self-contained Python pipeline accompanying the *Communications Biology* manuscript, added alongside the repository's original MATLAB codebase without modifying existing directories. It is released under the repository's root **CC BY-NC 4.0** license (non-commercial reuse; see `../LICENSE`).

## 1. Directory Contents

| Path | Contents |
| :--- | :--- |
| `scripts/` | Core validation & auxiliary preparation (`step2_rotation_validation.py`, `patch_v3_audit_fixes.py`, `prep_plot_aux.py`, `prep_supp_aux.py`), Source Data exporters (`export_source_data_xlsx.py`, `export_supp_tables_and_source_data.py`), and `build_table_s2_xlsx.py` (`Table S2`, 9 sheets) |
| `analysis_fig{1..4}_*/`, `analysis_supp_*/` | Per-figure cache builders (`build_fig*_cache.py`, `build_figS*_cache.py`), publication-grade vector plotting scripts (`draw_figure*_main.py`, `draw_figureS*_supp.py`, including pure-vector programmatic `Fig. 1a` v3.4 with zero raster/AI-image dependency), preflight checks, frozen `*_plot_cache.json` files, and supplementary `Source_Data_FigS*.csv` tables |
| `validation/` | `28` frozen intermediate CSV tables (~5 MB) |
| `inputs_audit/` | `16` lightweight auxiliary intermediate CSV tables (`behavior.csv`, `block_signal.csv`, `permutation_last_second.csv`, behavior/ANOVA/Allen cross-check tables; ~2.3 MB total) required for offline workbook & figure-cache rebuilds |
| `methods/` | Archived Allen Mouse Brain Connectivity Atlas `AUD` bilateral projection matrix (`allen_10x21_AUD_frozen_verified.csv`), live-API re-computation (`max |Δ| = 1.121e-16`), experiment-ID manifest, verification script (`--offline-check` & optional `--legacy-mat`), and provenance note |
| `verification/` | Three independent verification scripts (`indep_verify_part1.py`, `indep_verify_part2.py`, `indep_verify_part3_killtest.py`; output controlled via `DUALTASK_VERIFY_OUT`) |
| `requirements-analysis.txt`, `requirements-build.txt` | Exact Python package versions for analysis/plotting and Excel Table S2 build |
| `check_package.py`, `SHA256SUMS.txt`, `.gitattributes` | Syntax compiler, LF-normalized SHA-256 integrity verifier, and cross-platform line-ending policy |
| `PATH_MAP.md` | Index of environment-variable overrides (`DUALTASK_DATA_ROOT`, `DUALTASK_OUT_ROOT`, `DUALTASK_VERIFY_OUT`) |

## 2. Reproducibility Scope (Offline vs Full Raw-Data Rebuild)

- **Offline rebuild (using only this GitHub directory, no HDF5 files required)**:
  - Re-render **all 8 publication figures** (`Figure1_Main`–`Figure4_Main`, `FigureS1_Supp`–`FigureS4_Supp`) directly from bundled frozen `*_plot_cache.json` caches (`draw_figure*_main.py`, `draw_figureS*_supp.py`).
  - Rebuild **all 4 Excel deliverables** (`Source_Data_Fig1_to_Fig4.xlsx`, `Source_Data_Supplementary_FigS1_to_FigS4.xlsx`, `Table_S1_Region_Coverage.xlsx`, and 9-sheet `Table_S2_Complete_Statistics.xlsx`) from bundled `validation/`, `inputs_audit/`, and caches.
  - Rebuild caches that do not touch raw HDF5 (`build_fig2_cache.py`, `build_fig3_cache.py`, `build_figS1_cache.py`, `build_figS2_cache.py`) and run the offline Allen provenance consistency check (`python methods/allen_provenance_20261219/verify_allen_provenance_20261219.py --offline-check`).
- **Full rebuild from deposited analysis-level dataset (`DUALTASK_DATA_ROOT`)**:
  - Download and unzip the ScienceDB archive (`DOI: 10.57760/sciencedb.01g1v`; contains `DataSum/`, `reactived-neuron.mat`, `session_behavior.mat`, `regs_w2g.mat`) and set `DUALTASK_DATA_ROOT` to the extracted directory containing `DataSum/`.
  - Full-cohort HDF5/MAT scripts (`step2_rotation_validation.py`, `patch_v3_audit_fixes.py`, `prep_plot_aux.py`, `prep_supp_aux.py`, `build_figS4_cache.py`, and `verification/indep_verify_part1..3.py`) normalize track keys to POSIX `/` on Windows/Linux/macOS, pre-check that all `100` registered tracks in `NeuronSet_all` exist under `DataSum/` (allowing only the `4` documented empty tracks and raising on any missing or unexpected track), verify per-track `SU_id` coverage, and assert `100` loaded tracks / `22,685` registered units (`21,516` under `goodWaveform == 1` QC).
  - Subset/single-session scripts (`build_fig4_cache.py` across the `21` baseline-matching sessions and `build_figS3_cache.py` for `M36_20201126_g0`) assert `NeuronSet_all` (`100` tracks / `22,685` units) plus exact expected track and `SU_id` coverage for their target sessions. `build_fig1_cache.py` reads behavioral `Trials` and `events.hdf5` directly without indexing `NeuronSet_all`.
  - Note: `verify_allen_provenance_20261219.py` verifies the bundled frozen `AUD` CSV directly (pass `--legacy-mat PATH` only if comparing against the superseded historical `VENT` `.mat` variant).
  - When running `verification/indep_verify_part3_killtest.py`, keep `DUALTASK_VERIFY_OUT` pointed at the same directory written by `indep_verify_part2.py` (which generates `geometry_denoised.csv`). When rebuilding `validation/` from an empty output directory, run `step2_rotation_validation.py`, `prep_plot_aux.py` (producing `bins_250ms.csv`, `Table_S1_Region_Coverage.csv`, etc.), `patch_v3_audit_fixes.py`, and `prep_supp_aux.py` in order.

## 3. Environments

- **Analysis & figure rendering**: Python 3.9.19 (`requirements-analysis.txt`: `h5py 3.11.0`, `numpy 1.26.4`, `scipy 1.13.0`, `pandas 2.2.2`, `matplotlib 3.9.0`, `Pillow 10.3.0`).
- **Table S2 workbook builder** (`scripts/build_table_s2_xlsx.py`): Python 3.14.0 (`requirements-build.txt`: `numpy 2.3.5`, `scipy 1.17.1`, `pandas 3.0.2`, `xlsxwriter 3.2.9`).

## 4. Quick Verification & Offline Rebuild

```bash
cd commsbiol_analysis
python -B -W error check_package.py

# Re-render Figure 1 (v3.4 pure vector) and rebuild Source Data & Table S2 offline
export DUALTASK_OUT_ROOT="$(pwd)"
python -B -W error analysis_fig1_20261217/step2_final_figures/draw_figure1_main.py
python -B scripts/export_source_data_xlsx.py
python -B scripts/export_supp_tables_and_source_data.py
python -B scripts/build_table_s2_xlsx.py
python -B methods/allen_provenance_20261219/verify_allen_provenance_20261219.py --offline-check
```

## 5. Key Methodological Conventions Encoded in the Scripts

- `goodWaveform.hdf5` is always matched to units by `SU_id`, never by row index.
- Neural decoding uses leave-one-block-out cross-validation across `242` complete, balanced 24-trial blocks (`5,808` trials); `gap1` excludes `|k − j| ≤ 1` in both ROC-AUC and `cross_block_dot`.
- Capacitive licks are extracted as `bit 0` rising edges (`state & 1`) from `30 kHz` 5-bit `events.hdf5` records (`23/26` sessions; scripts check `"events" in f`).
- Statistical unit is the mouse (`N = 9`, `N = 7`, `N = 6`, or `N = 8` where explicitly noted) for behavioral and decoding analyses, and brain regions (`n = 21` full target set; `6, 15, 19, 20` in sensitivity subsets) for anatomical projection correlations.
- `TT` denotes *Taenia tecta*; `ORB` denotes the parent orbital area; Allen projection analyses use the archived bilateral `AUD` matrix (`allen_10x21_AUD_frozen_verified.csv`).
