# PATH_MAP — Environment-Variable Overrides in `commsbiol_analysis/`

All `30` Python scripts in `commsbiol_analysis/` resolve workspace paths relative to `commsbiol_analysis/` by default (no hard-coded lab `D:\` paths required) and honor the following environment variables:

| Variable | Scope | Default when unset |
| :--- | :--- | :--- |
| `DUALTASK_OUT_ROOT` | Output & intermediate workspace (`validation/`, `inputs_audit/`, `figures/`, `analysis_*/`) | `commsbiol_analysis/` (auto-detected from `__file__`) |
| `DUALTASK_DATA_ROOT` | Read-only extracted ScienceDB dataset directory containing `DataSum/`, `reactived-neuron.mat`, `session_behavior.mat` | `F:\Dual task` (override on Linux/macOS or any custom path) |
| `DUALTASK_ALLEN_CSV` | Archived bilateral `AUD` 10 × 21 Allen projection matrix CSV | `<DUALTASK_OUT_ROOT>/methods/allen_provenance_20261219/allen_10x21_AUD_frozen_verified.csv` |
| `DUALTASK_INPUTS_AUDIT_DIR` | Optional override for the `16` auxiliary CSVs (`build_table_s2_xlsx.py`) | `<DUALTASK_OUT_ROOT>/inputs_audit/` |
| `DUALTASK_VERIFY_OUT` | Output directory for `verification/indep_verify_part1..3.py` | `<commsbiol_analysis>/verification/out` |

## Cross-Platform Track Key Normalization

`reactived-neuron.mat` stores 100 track paths with Windows backslashes (`M31_20201026_g0\M31_20201026_g0_imec0`). Every script that matches `DataSum` folders against `NeuronSet_all` normalizes both sides to POSIX `/` (`.replace("\\", "/")` and `.as_posix()`) and asserts `len(refs) == 100` and `22,685` total units.

## Optional Historical Comparison Flag

- `methods/allen_provenance_20261219/verify_allen_provenance_20261219.py` runs directly against the bundled `allen_10x21_AUD_frozen_verified.csv` and `inputs_audit/` CSVs (`--offline-check` for offline verification; omit for live Allen API check). Pass `--legacy-mat PATH` only when comparing against the superseded local `VENT` variant of `allen_index_zxx.mat`.
