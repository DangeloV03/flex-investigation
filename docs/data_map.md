# Data on Della

Everything is under `/scratch/gpfs/WJACOBS/vd7294/flex-investigation`, the same folder as
the shared git checkout (`run/`, `src/`, … are the repo; everything else is data and is
untracked). State as of 2026-12-01. "Current" means it feeds the latest results.
"Superseded" means a newer campaign replaced it; keep it as a record, but don't build on it.

Naming: `C2*` = homo, `C3*` = negative-drive, `D3*` = positive-drive coex experiments; the
number after `DMU` is βΔμ (`-1` = −1, `_0.5` = +0.5). Unless noted: βΔf = 0, k = 1.

## Coexistence (slab μ sweeps)

Each folder has `ly16/`, `ly20/` and/or `ly40/`, each with `manage.csv` (one row per ε:
`mu_coex_FITTED`, error, status), `results/` and `samples/`. Only `ly40/` is used for the
susc campaigns. The smaller sizes were for the early BC finite-size work.

| Folder | Scheme | βΔμ | Sizes | Status |
|---|---|---|---|---|
| `COEX_RUNS_C2A` | homo | +1 | 16, 20, 40 | current (source of S2A) |
| `COEX_RUNS_C2B` | homo | −1 | 16, 20, 40 | current |
| `COEX_RUNS_C2C` | homo | +2 | 40 | current |
| `COEX_RUNS_C2D` | homo | +3 | 40 | current |
| `COEX_RUNS_C3A` | negative | +1 | 16, 20, 40 | current. Use `ly40/manage_recovered.csv` (see runner.md §3) |
| `COEX_RUNS_C3B` | negative | −1 | 16, 20, 40 | current (== homo, rate saturates) |
| `COEX_RUNS_C3C` | negative | +2 | 16, 20, 40 | current |
| `COEX_RUNS_C3D` | negative | +3 | 16, 40 | current |
| `COEX_RUNS_C3E` | negative | +4 | 16, 40 | Ly = 40 ran but was never analyzed (μ window far from FLEX, BC flat); not used |
| `COEX_RUNS_C3F` | negative | −2 | 40 | current |
| `COEX_NEG_DMU_0.5` | negative | +0.5 | 40 | current |
| `COEX_NEG_DMU_1.5` | negative | +1.5 | 40 | current |
| `COEX_NEG_DMU_2.5` | negative | +2.5 | 40 | current. Use `ly40/manage_zc.csv` |
| `COEX_RUNS_D3A` | positive | +1 | 16, 20, 40 | current |
| `COEX_RUNS_D3B` | positive | −1 | 16, 20, 40 | current |
| `COEX_RUNS_D3C` | positive | +2 | 16, 20, 40 | current |
| `COEX_RUNS_D3D` | positive | +3 | 16, 20, 40 | current |
| `COEX_RUNS_D3E` | positive | +4 | 16, 20, 40 | done; no susc campaign |
| `COEX_RUNS_D3F` | positive | −2 | 40 | current |

BC-vs-ε curves and their inflection/5-9 crossings for all of these: `plots/bc_all_coex/`
(`inflection.csv`).

## Susceptibility (L × L at coexistence)

Layout of each: see runner.md §3, "What each susc folder holds".

**Current: fitted-coex campaigns** (μ from a cubic fit of the Ly = 40 coex, L = 16–64).
Wrappers `run/susc_runs/susc_fitted_coex_*.sh`.

| Folder | Status |
|---|---|
| `SUSC_RUNS_POS_DMU-2_FITTED_COEX`, `…POS_DMU-1…`, `…POS_DMU1…`, `…POS_DMU2…`, `…POS_DMU3…` | finished; FSS in `<folder>/fss`, `fss_fixnu1` |
| `SUSC_RUNS_NEG_DMU-2_FITTED_COEX`, `…NEG_DMU-1…`, `…NEG_DMU1…`, `…NEG_DMU2…`, `…NEG_DMU3…` | finished (chains stopped 2026-11-10) |
| `SUSC_RUNS_NEG_DMU_0.5_FITTED_COEX`, `…NEG_DMU_1.5…`, `…NEG_DMU_2.5…` | **running at handoff** (runner.md §1) |

**Ising-limit / equilibrium (exact μ):**

| Folder | What |
|---|---|
| `SUSC_RUNS_S1A` | Ising limit (βΔf = −20, k = 0), exact μ = 2ε, L 16–128. Clean reference. |
| `SUSC_RUNS_S1B_IMPROVED_MU` | homo, βΔf = 0, k = 1, βΔμ = 0, exact μ = −ln(e^{2\|ε\|} − 1), L 16–128. Clean reference. |
| `SUSC_RUNS_S1B` | superseded: same physics as S1B_IMPROVED_MU but ran at μ = 2ε (off coexistence). |
| `SUSC_RUNS` | superseded: first smart-sweep campaign (2026-08). |

**Superseded susc campaigns** (μ from per-ε slab fits; ⟨m⟩ off zero at many ε, which is why
the fitted-coex campaigns exist):
`SUSC_RUNS_S2A` (homo βΔμ = 1; see `SUSC_RUNS_S2A_refit` and runner.md §8),
`SUSC_RUNS_POS_DMU1/2/3`, `SUSC_RUNS_POS_DMU2_shift`, `SUSC_RUNS_POS_DMU3_refit` (fit only, never launched),
`SUSC_RUNS_NEG_DMU1/2/3` (NEG_DMU2/3 have a known second-moment problem; don't use),
`SUSC_RUNS_NEG_DMU-1` (empty).

## Spin-spin correlations

`SPIN_CORR_EQ{24,32,48,64,96,128}` (equilibrium), `SPIN_CORR_NEG_DMU3_128` (driven, ε −1.983 / −1.870),
`SPIN_CORR_NEG_DMU3_EQEPS_{24…128}` (driven at the equilibrium ε), `SPIN_CORR_NEG_DMU3_EQEPS_fit` (μ fit).
Each has `plots/`. Code: `experiments/2026-11-10_spin_corr_eq128/`.

## Other folders

| Folder / file | What |
|---|---|
| `logs/` | analyzer/dispatcher logs of the coex campaigns, spin-corr analysis job scripts |
| `slurm_reports/` | Slurm stdout/stderr of every job |
| `plots/` | ad-hoc analysis plots, incl. `bc_all_coex/`, `flex_vs_sim/`, summer exact-μ FSS plots |
| `output/` | FSS job script for the POS campaigns (`fss_pos_all.sh`) and audit scripts |
| `analysis_pos_drive_20261110/` | one-off ⟨m⟩ analysis of POS_DMU2_shift |
| `m_scan_neg_20261110.csv`, `pos_check_20261117.csv` | ⟨m⟩ audits of the NEG / POS fitted-coex campaigns |
| `criticality/` | BC outputs from the early multi-L / scheme-comparison studies |
| `coex/`, `coex_samples/`, `coex_*homo_dmu1p0*`, `results/`, `samples/`, `scheme3/`, `multiplier_test/` | summer-era coex runs and tests (old pipeline). Superseded. |
| `susceptibility/`, `susceptibility_results/`, `susceptibility_samples/`, `susceptibility_*.json`, `susceptibility_manage.csv` | summer-era susc pipeline (before `SUSC_RUNS_*`). Superseded. |
| `.trash/`, `.shims/`, `*.log` in the root | scratch leftovers |
| `~/` | a stray folder literally named `~` (holds old slurm_reports). If you remove it, use `rm -r ./'~'`. Never type `rm -r ~`. |
