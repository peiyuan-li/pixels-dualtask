# PATH_MAP — Environment-Variable Overrides in `commsbiol_analysis/`

All `30` Python scripts in `commsbiol_analysis/` resolve workspace paths relative to `commsbiol_analysis/` by default (no hard-coded lab `D:\` paths required) and honor the following environment variables:

| Variable | Scope | Default when unset |
| :--- | :--- | :--- |
| `DUALTASK_OUT_ROOT` | Output & intermediate workspace (`validation/`, `inputs_audit/`, `figures/`, `analysis_*/`) | `commsbiol_analysis/` (auto-detected from `__file__`) |
| `DUALTASK_DATA_ROOT` | Read-only extracted ScienceDB dataset directory containing `DataSum/`, `reactived-neuron.mat`, `session_behavior.mat` | `F:\Dual task` (override on Linux/macOS or any custom path) |
| `DUALTASK_ALLEN_CSV` | Archived bilateral `AUD` 10 × 21 Allen projection matrix CSV | `<DUALTASK_OUT_ROOT>/methods/allen_provenance_20261219/allen_10x21_AUD_frozen_verified.csv` |
| `DUALTASK_INPUTS_AUDIT_DIR` | Optional override for the `16` auxiliary CSVs (`build_table_s2_xlsx.py`) | `<DUALTASK_OUT_ROOT>/inputs_audit/` |
| `DUALTASK_VERIFY_OUT` | Output directory for `verification/indep_verify_part1..3.py` | `<commsbiol_analysis>/verification/verify_out` |

## Cross-Platform Track Key Normalization & Integrity Checks

`reactived-neuron.mat` stores 100 registered tracks (`22,685` single units) with Windows backslashes (`M31_20201026_g0\M31_20201026_g0_imec0`), alongside 4 documented empty tracks (`M33_20201111_g0/M33_20201111_g0_imec0`, `M33_20201113_g0/M33_20201113_g0_imec0_cleaned`, `M38_20201212_g0/M38_20201212_g0_imec2`, `M40_20201217_g0/M40_20201217_g0_imec2`).

- **Full-cohort scripts** (`step2_rotation_validation.py`, `patch_v3_audit_fixes.py`, `prep_plot_aux.py`, `prep_supp_aux.py`, `build_figS4_cache.py`, `verification/indep_verify_part1..3.py`): normalize both `NeuronSet_all` and `DataSum` track keys to POSIX `/`, assert `100` tracks / `22,685` units in `NeuronSet_all`, pre-check the `DataSum` intersection (`100/100` registered tracks present; only the 4 documented empty tracks permitted as unregistered), verify per-track `SU_id` coverage, and assert `100` loaded tracks / `22,685` registered units (`21,516` under `goodWaveform == 1` QC) with explicit `RuntimeError` on any missing track or unit.
- **Subset / single-session scripts** (`build_fig4_cache.py` for the 21 baseline-matching sessions; `build_figS3_cache.py` for `M36_20201126_g0`): assert `NeuronSet_all` (`100` tracks / `22,685` units) and pre-check exact expected registered-track and `SU_id` coverage for their target sessions.
- **Behavior/hardware-only script** (`build_fig1_cache.py`): reads `Trials` and `events.hdf5` across the 26 sessions without indexing `NeuronSet_all`.

## Optional Historical Comparison Flag

- `methods/allen_provenance_20261219/verify_allen_provenance_20261219.py` runs directly against the bundled `allen_10x21_AUD_frozen_verified.csv` and `inputs_audit/` CSVs (`--offline-check` for offline verification; omit for live Allen API check). Pass `--legacy-mat PATH` only when comparing against the superseded local `VENT` variant of `allen_index_zxx.mat`.
