# Runner guide

How to run, check, stop and analyse every kind of campaign in this repo. Everything here
is meant to be copy-pasted on Della.

Contents:
[0. Before you start](#0-before-you-start) ·
[1. State at handoff](#1-state-at-handoff-2026-12-01) ·
[2. Coex (Ly = 40)](#2-coex-runners-ly--40) ·
[3. Susceptibility](#3-susceptibility-susc-runners) ·
[4. FSS](#4-finite-size-scaling-fss) ·
[5. ε_c from coex (BC)](#5-ε_c-from-coex-slabs-binder--bimodality) ·
[6. Spin-spin correlations](#6-spin-spin-correlations) ·
[7. Troubleshooting](#7-troubleshooting) ·
[8. Legacy: S2A refit](#8-legacy-s2a-refit-and-rerun)

---

## 0. Before you start

```bash
ssh <netid>@della.princeton.edu
cd /scratch/gpfs/WJACOBS/vd7294/flex-investigation     # the shared checkout + all the data
git pull                                               # stay on main
module load anaconda3/2024.10
conda activate lattice
```

- **Data root.** All campaigns live in `/scratch/gpfs/WJACOBS/vd7294/flex-investigation`.
  The shell runners (`run/coex_runs/coex_ly40_*.sh`, `run/susc_runs/susc_fitted_coex_*.sh`) `cd` there by
  themselves, so you can also run them from your own clone. For the Python entry points
  (`run/*.py`), set `export FLEX_OUTPUT_ROOT=/scratch/gpfs/WJACOBS/vd7294/flex-investigation`
  first. Otherwise relative paths land in `output/` of your clone.
- **Which code runs.** `flexsim` is `pip install -e`'d into *your account's* `lattice` env from
  one checkout. Every Slurm job you submit imports `src/flexsim` from that checkout, even when
  you launched from another clone. Find it with `python -c 'import flexsim; print(flexsim.__file__)'`
  and `git pull` there after a code change. (vd7294's env points at the shared checkout above.)
- **Accounts.** The data folders have ACLs for both vd7294 and mo9089, and the runners
  `umask 002`, so either account can write. Run each campaign from **one** account at a time.
- **Login nodes.** tmux sessions (coex only) belong to the login node they started on
  (della8 / della9 …). If `status` says "not running", check the other login node first.

## 1. State at handoff (2026-12-01)

Still running (all under vd7294, all in Slurm, no tmux needed; wrappers in `run/susc_runs/`):

| Campaign | Wrapper | Last report | Notes |
|---|---|---|---|
| `SUSC_RUNS_NEG_DMU_0.5_FITTED_COEX` | `susc_fitted_coex_neg_dmu_0p5.sh` | round 80, 153/164 pass | only cold L48/L64 left |
| `SUSC_RUNS_NEG_DMU_1.5_FITTED_COEX` | `susc_fitted_coex_neg_dmu_1p5.sh` | round 2, 128/164 pass | chain was dead 11-24 → 12-01 (PS1 bug, §7), restarted 12-01 as check job 18768771 |
| `SUSC_RUNS_NEG_DMU_2.5_FITTED_COEX` | `susc_fitted_coex_neg_dmu_2p5.sh` | round 78, 154/164 pass | only cold L48/L64 left |

The cold L48/L64 points of these chains are deep in the ordered phase. They may never
reach J = 10 (the earlier NEG/POS campaigns were stopped at the same stage). Once the
pass count stops moving for a few rounds, cancel the chain (§3, "Stopping") and run
`analyze`. If vd7294's jobs disappear when the account closes, restart a chain from
mo9089 with the check command in §7.

Finished, `analyze` / FSS can be (re)run any time:

- **POS_DMU −2/−1/1/2/3 fitted-coex susc** (`susc_fitted_coex_pos_dmu*.sh`). Chains stopped 2026-11-15 (cold-end points unconverged). FSS done:
  `SUSC_RUNS_POS_DMU*_FITTED_COEX/fss` and `fss_fixnu1`. ε_c (U₄ collapse): −1.900, −1.831,
  −1.711, −1.680, −1.669 for βΔμ = −2, −1, 1, 2, 3 (equilibrium: −1.7627). DMU2/3 have a systematic
  ⟨m⟩ offset at small L, so many points are cut and their collapses are weaker.
- **NEG_DMU −2/−1/1/2/3 fitted-coex susc** (`susc_fitted_coex_neg_dmu{1,2,3,_m1,_m2}.sh`). Chains stopped 2026-11-10; 149–157 of 164 pass.
- **All Ly = 40 coex campaigns** in the table in §2, including `COEX_NEG_DMU_{0.5,1.5,2.5}`.
  NEG_DMU_2.5 had 22/44 ε marked unstable. `COEX_NEG_DMU_2.5/ly40/manage_zc.csv` fills them
  from the φ = 0 crossing, and its susc wrapper uses that file.
- **Spin-correlation runs** (§6): all done and analysed.

## 2. Coex runners (Ly = 40)

Every `run/coex_runs/coex_ly40_*.sh` script is a thin wrapper around one shared runner,
`run/coex_runs/coex_ly40_extend.sh`. A wrapper only sets the settings below and then
calls the runner.

### Quick start

```bash
bash run/coex_runs/coex_ly40_d3f.sh all       # create the jobs and start
bash run/coex_runs/coex_ly40_d3f.sh status    # progress
bash run/coex_runs/coex_ly40_d3f.sh stop      # stop the tmux session (Slurm jobs already queued keep running)
```

### Actions (first argument)

| Action | What it does |
|---|---|
| `generate` | Backs up `manage.csv` and `queue.json`, then **appends** the new ε × μ jobs to them. Existing rows are never removed, and ε already in the ledger are skipped. Writes a marker file so the same grid isn't added twice. |
| `start` | Starts tmux session `coex-<EXP>-ly40` with two windows: `dispatcher` (submits Slurm jobs) and `analyzer` (fits μ_coex and queues extra μ where needed). It keeps going until every ε in the range is analyzed. |
| `all` | `generate`, then `start`. |
| `status` | Counts the analyzed and fitted ε in the range, the pending and in-flight jobs in the queue, whether the tmux session is running on this login node, and your Slurm job count. |
| `stop` | Kills this campaign's tmux session only. |

### Settings

Set them in a wrapper with `export`, or on the command line before `bash`.

| Setting | Default | Meaning |
|---|---|---|
| `EXP` | **required** | Campaign name. The data goes in `COEX_RUNS_<EXP>/ly40/` (unless `CAMPAIGN_DIR` is set), and the tmux session is `coex-<EXP>-ly40` (`.` and `:` become `p`). |
| `CAMPAIGN_DIR` | `COEX_RUNS_<EXP>` | Campaign folder under `DATA_ROOT`. The NEG_DMU wrappers set it to `COEX_NEG_DMU_<dmu>`. |
| `DELTA_MU` | **required** | βΔμ, the chemical drive. |
| `WRAPPER` | **required** | Absolute path of the script being run. The tmux windows call it again, so the settings carry over. Wrappers set it automatically. |
| `SCHEME` | `positive_drive` | Simulation rate scheme: `homo`, `positive_drive` or `negative_drive`. |
| `FLEX_SCHEME` | `2` | Scheme for the FLEX prediction that picks the starting μ. **It must match `SCHEME`** (see the table below). |
| `DELTA_F` | `0.0` | βΔf. |
| `K` | `1.0` | Base recycling rate k. |
| `EPS_MIN` | `-2.1` | Coldest ε (βε) in the grid. |
| `EPS_MAX` | `-1.6` | Warmest ε in the grid. |
| `EPS_STEP` | `0.01` | ε spacing. 0.02 is enough when the result is only used through the cubic fit. |
| `MU_WINDOW` | `0.05` | The first μ sweep at each ε spans FLEX μ_coex ± this. |
| `N_MU_POINTS` | `10` | Number of μ values in the first sweep. The analyzer adds more later if they don't bracket coexistence. |
| `MAX_CONCURRENT` | `30` | Most Slurm jobs this campaign keeps queued or running at once. |
| `NEW_BASE` | `0` | `1` = create `COEX_RUNS_<EXP>/ly40` if it doesn't exist. Without it, a missing folder is an error, which catches a mistyped `EXP`. |
| `NEW_CAMPAIGN` | `0` | `1` (together with `NEW_BASE=1`) = also create `COEX_RUNS_<EXP>` itself, for a brand-new campaign. New folders get ACLs so both accounts can write in them. |
| `FORCE` | `0` | `1` = run `generate` even if this exact grid was generated before. Duplicate ε are still skipped. |
| `DATA_ROOT` | `/scratch/gpfs/WJACOBS/vd7294/flex-investigation` | Where the data lives. Leave it as is. |

Fixed, not settable: Ly = 40 and Lx = 400. Each job gets 512 MB of memory (`src/flexsim/coex/slurm_config.yml`; Ly = 40 peak is 0.19 GB) and a 12 h wall time (longest Ly = 40 job so far: 2.5 h) (`LY_WALLTIME` in `src/flexsim/coex/dispatcher.py`).

### Scheme values

| Run type | `SCHEME` | `FLEX_SCHEME` | Effective rate k |
|---|---|---|---|
| Homogeneous | `homo` | `1` | k |
| Positive drive | `positive_drive` | `2` | k · min(1, exp(−Δf − Δμ + 2ε)) |
| Negative drive | `negative_drive` | `3` | k · min(1, exp(−Δf − Δμ − 2ε)) |

Negative drive with βΔμ < 0 saturates to k, i.e. it is identical to `homo`.

### Existing coex runners

All in `run/coex_runs/`. All of them use βΔf = 0 and k = 1. Some campaigns (C2A, C3A, C3D, C3E, C3F, D3A–D3E at
Ly 16/20) were run before these wrappers existed; their folders are listed in
[docs/data_map.md](../docs/data_map.md).

| Script | EXP (folder) | Scheme | βΔμ | ε range | Step |
|---|---|---|---|---|---|
| `coex_ly40_c2b.sh` | C2B | homo | −1 | −2.1005 … −1.3805 | 0.02 |
| `coex_ly40_cold_c3b.sh` | C3B | negative_drive | −1 | −2.0813 … −1.7813 | 0.02 |
| `coex_ly40_cold_c3c.sh` | C3C | negative_drive | +2 | −2.088902 … −1.908902 | 0.02 |
| `coex_ly40_cold_d3a.sh` | D3A | positive_drive | +1 | −2.08321 … −1.68321 | 0.02 |
| `coex_ly40_cold_d3b.sh` | D3B | positive_drive | −1 | −2.091185 … −1.811185 | 0.02 |
| `coex_ly40_extend_d3c.sh` | D3C | positive_drive | +2 | −2.1 … −1.6 | 0.01 |
| `coex_ly40_extend_d3d.sh` | D3D | positive_drive | +3 | −2.1 … −1.6 | 0.01 |
| `coex_ly40_extend_d3e.sh` | D3E | positive_drive | +4 | −2.1 … −1.6 | 0.01 |
| `coex_ly40_d3f.sh` | D3F | positive_drive | −2 | −2.2 … −1.5 | 0.02 |
| `coex_ly40_cold_d3f.sh` | D3F (cold top-up) | positive_drive | −2 | −2.02 … −1.90 | 0.02 |
| `coex_ly40_neg_dmu_0p5.sh` | NEG_DMU_0.5 (`COEX_NEG_DMU_0.5`) | negative_drive | +0.5 | −1.95 … −1.15 | 0.02 |
| `coex_ly40_neg_dmu_1p5.sh` | NEG_DMU_1.5 (`COEX_NEG_DMU_1.5`) | negative_drive | +1.5 | −2.09 … −1.15 | 0.02 |
| `coex_ly40_neg_dmu_2p5.sh` | NEG_DMU_2.5 (`COEX_NEG_DMU_2.5`) | negative_drive | +2.5 | −2.15 … −1.29 | 0.02 |

### Starting a new coex campaign

Copy `run/coex_runs/coex_ly40_neg_dmu_0p5.sh`, then change `EXP`, `CAMPAIGN_DIR`, `SCHEME`,
`FLEX_SCHEME`, `DELTA_MU` and the ε range. Or skip the file and set everything inline,
e.g. homogeneous βΔμ = +2:

```bash
EXP=C2C SCHEME=homo FLEX_SCHEME=1 DELTA_MU=2.0 NEW_BASE=1 NEW_CAMPAIGN=1 \
EPS_MIN=-2.2 EPS_MAX=-1.5 EPS_STEP=0.02 \
WRAPPER=$PWD/run/coex_ly40_extend.sh \
bash run/coex_runs/coex_ly40_extend.sh all
```

The inline form needs the same settings again for `status` and `stop`, so a wrapper file
is easier for anything you'll check on more than once.

### What each coex folder holds

```
COEX_RUNS_<EXP>/ly40/
  manage.csv      one row per ε: FLEX μ_coex, fitted μ_coex (mu_coex_FITTED) and its error, and the status of each step
  queue.json      jobs that are pending or in flight
  samples/        job inputs (samples/done/ once a job finishes)
  results/        simulation outputs
  .extend_<min>_<max>_<step>   marker: this grid has been generated
```

Don't delete anything in these folders. `generate` only appends, and it makes backups
(`*.bak_extend_<date>`) first. To move a campaign between accounts: `stop` on the first,
`start` on the second; jobs already in Slurm finish and aren't resubmitted.

### Lower-level commands

The runner calls `python run/coex.py generate-susc`, then `run/coex.py dispatch` and
`run/coex.py analyze`. See `--help` on each for every option.

---

## 3. Susceptibility (susc) runners

A susc campaign runs L × L lattices at the coexistence μ from a Ly = 40 coex campaign, and
measures χ, U₄ and ⟨|m|⟩ at each (ε, L). Every `run/susc_runs/susc_fitted_coex_*.sh` script is a thin
wrapper around one shared runner, `run/susc_runs/susc_fitted_coex.sh`.

### Quick start

```bash
bash run/susc_runs/susc_fitted_coex_neg_dmu2.sh fit               # cubic fit of coex μ(ε) -> fitted_mu.csv; look at fit.png
DRY_RUN=1 bash run/susc_runs/susc_fitted_coex_neg_dmu2.sh launch  # print the sbatch commands, submit nothing
bash run/susc_runs/susc_fitted_coex_neg_dmu2.sh launch            # submit; top-up rounds chain on their own
bash run/susc_runs/susc_fitted_coex_neg_dmu2.sh status            # queue + latest jump report
bash run/susc_runs/susc_fitted_coex_neg_dmu2.sh analyze           # χ/U₄ plots + quick FSS
```

No tmux needed: once `launch` returns, everything runs inside Slurm.

### How a campaign runs

1. **fit**: fits a polynomial (cubic by default) to `mu_coex_FITTED(ε)` from the coex `manage.csv`,
   using only the coex points with ε in [`FIT_MIN`, `FIT_MAX`]. Outliers are rejected. The fitted μ on
   the susc ε grid goes to `<WORK>/fitted_mu.csv`, and `fit.png` / `fit.json` show the fit. The fit
   smooths over individual coex points that came out wrong.
2. **launch**: submits one Slurm job per (ε, L) (job names `susc_L16`, `susc_L32`, …), plus one
   `susc_check` job that waits for all of them (`afterany`, so a job that times out doesn't block it).
   Each job runs 16 replicas, with 1×10⁶ equilibration and 2×10⁶ production KMC time.
3. **check / top-ups**: the check job counts the magnetisation jumps J (sign flips of m) for every
   (ε, L). Points with mean J below `J_THRESHOLD` get a top-up job (`susc_top_L<L>`, +1×10⁶ production,
   continuing from the last lattice), and another check job is chained after them. This repeats until
   every point passes. If 3 rounds in a row add no data, the chain stops (STALLED in the check log).
   Each round writes `<WORK>/runs/jump_report.md`.
4. **analyze**: links every point with |⟨m⟩| ≤ `M_CUT` into `<WORK>/combined/` and plots from there.
   Points with ⟨m⟩ far from 0 sat off coexistence, so their χ is biased. They stay on disk and are
   listed in `combined/dropped_points.csv`. For the real FSS fit use §4.

### Actions (first argument)

| Action | What it does |
|---|---|
| `fit` | Cubic fit of the coex μ(ε) → `<WORK>/fitted_mu.csv`, `fit.png`, `fit.json`. |
| `launch` | Submits the sweep and the first check job, and appends the output to `<WORK>/launch.log`. It refuses if `<WORK>/runs` already has data (`FORCE=1` overrides). `DRY_RUN=1` only prints the commands. |
| `status` | Counts your `susc_*` jobs by name and state, and shows the latest jump report, including the pairs that haven't passed yet. |
| `analyze` | `combine` (drops \|⟨m⟩\| > `M_CUT`), then the χ/U₄ plots (`<WORK>/plots`) and FSS (`<WORK>/plots/fss`). It can run at any time, including while top-ups are still going. |

### Settings

| Setting | Default | Meaning |
|---|---|---|
| `WORK` | **required** | Campaign folder, e.g. `SUSC_RUNS_NEG_DMU2_FITTED_COEX`. Runs go in `<WORK>/runs`. |
| `COEX` | **required** | Coex ledger with the fitted μ, e.g. `COEX_RUNS_C3C/ly40/manage.csv`. |
| `FIT_MIN`, `FIT_MAX` | **required** | ε range of the coex points used in the fit. Keep it a bit wider than the susc grid, and only where the coex fits are good. |
| `EPS_MIN`, `EPS_MAX` | **required** | Susc ε grid (endpoints included). |
| `DELTA_MU`, `SCHEME` | **required** | βΔμ and `homo` / `positive_drive` / `negative_drive`. |
| `PHYS_CAMPAIGN` | unset | Optional older `SUSC_RUNS_*` folder with the same physics; `fit` checks the physics against it and lists its old μ next to the new one. |
| `EPS_STEP` | `0.005` | Susc ε spacing. |
| `DELTA_F`, `K` | `0.0`, `1.0` | βΔf and base rate k. |
| `DEGREE` | `3` | Polynomial degree of the coex fit. |
| `SIZES` | `16 32 48 64` | L values. L = 96 and 128 are much slower and are left out of the current campaigns. |
| `J_THRESHOLD` | `10` | Mean jumps needed before a point counts as done. |
| `M_CUT` | `0.05` | `analyze` drops points with \|⟨m⟩\| above this. |
| `DRY_RUN` | `0` | `1` = `launch` prints the sbatch commands only. |
| `FORCE` | `0` | `1` = `launch` even if `<WORK>/runs` already has data, e.g. to add sizes later: `SIZES="96 128" FORCE=1 bash <wrapper> launch`. |
| `DATA_ROOT` | `/scratch/gpfs/WJACOBS/vd7294/flex-investigation` | Where the data lives. Leave it as is. |

Fixed in the Slurm scripts (`src/flexsim/susc/slurm/`): 16 CPUs and 512 MB per CPU per job, 24 h wall
time, and the equilibration/production times above.

### Existing susc runners

All in `run/susc_runs/`. All: βΔf = 0, k = 1, ε step 0.005, L = 16–64, cubic coex fit.

| Script | WORK | Scheme | βΔμ | Coex (Ly = 40) | Fit range | ε grid |
|---|---|---|---|---|---|---|
| `susc_fitted_coex_pos_dmu_m2.sh` | `SUSC_RUNS_POS_DMU-2_FITTED_COEX` | positive | −2 | D3F | −2.05 … −1.55 | −2.0 … −1.6 |
| `susc_fitted_coex_pos_dmu_m1.sh` | `SUSC_RUNS_POS_DMU-1_FITTED_COEX` | positive | −1 | D3B | −2.05 … −1.55 | −1.95 … −1.6 |
| `susc_fitted_coex_pos_dmu1.sh` | `SUSC_RUNS_POS_DMU1_FITTED_COEX` | positive | +1 | D3A | −1.90 … −1.55 | −1.8 … −1.6 |
| `susc_fitted_coex_pos_dmu2.sh` | `SUSC_RUNS_POS_DMU2_FITTED_COEX` | positive | +2 | D3C | −1.90 … −1.55 | −1.8 … −1.6 |
| `susc_fitted_coex_pos_dmu3.sh` | `SUSC_RUNS_POS_DMU3_FITTED_COEX` | positive | +3 | D3D | −1.90 … −1.55 | −1.8 … −1.6 |
| `susc_fitted_coex_neg_dmu_m2.sh` | `SUSC_RUNS_NEG_DMU-2_FITTED_COEX` | negative | −2 | C3F | −1.95 … −1.60 | −1.8232 … −1.6232 |
| `susc_fitted_coex_neg_dmu_m1.sh` | `SUSC_RUNS_NEG_DMU-1_FITTED_COEX` | negative | −1 | C3B | −1.95 … −1.55 | −1.8232 … −1.6232 |
| `susc_fitted_coex_neg_dmu_0p5.sh` | `SUSC_RUNS_NEG_DMU_0.5_FITTED_COEX` | negative | +0.5 | `COEX_NEG_DMU_0.5` | −1.95 … −1.55 | −1.825 … −1.625 |
| `susc_fitted_coex_neg_dmu1.sh` | `SUSC_RUNS_NEG_DMU1_FITTED_COEX` | negative | +1 | C3A (`manage_recovered.csv`*) | −1.89 … −1.55 | −1.823718 … −1.623718 |
| `susc_fitted_coex_neg_dmu_1p5.sh` | `SUSC_RUNS_NEG_DMU_1.5_FITTED_COEX` | negative | +1.5 | `COEX_NEG_DMU_1.5` | −1.99 … −1.55 | −1.843 … −1.643 |
| `susc_fitted_coex_neg_dmu2.sh` | `SUSC_RUNS_NEG_DMU2_FITTED_COEX` | negative | +2 | C3C | −1.95 … −1.60 | −1.878902 … −1.678902 |
| `susc_fitted_coex_neg_dmu_2p5.sh` | `SUSC_RUNS_NEG_DMU_2.5_FITTED_COEX` | negative | +2.5 | `COEX_NEG_DMU_2.5` (`manage_zc.csv`†) | −2.15 … −1.55 | −1.962 … −1.762 |
| `susc_fitted_coex_neg_dmu3.sh` | `SUSC_RUNS_NEG_DMU3_FITTED_COEX` | negative | +3 | C3D | −2.13 … −1.78 | −2.05772 … −1.85772 |

The ε grids are ε_c ± 0.1, with ε_c from the Ly = 40 BC crossing of that coex campaign (§5).
NEG_DMU −2 has no BC curve of its own; its ε_c was assumed equal to C3B's.

\* A generator bug had wiped the C3A Ly = 40 fits for ε ≥ −1.748718. `manage_recovered.csv` puts those
121 fits back from the analyzer log (`logs/c3_auto_20260923T130922Z.log`). `manage.csv` itself is unchanged.
† `manage_zc.csv` fills the 22 "unstable" ε of NEG_DMU_2.5 from the analyzer's φ = 0 crossing. Those points
lie on the same cubic as the accepted ones (rms 3.9×10⁻⁴).

### Starting a new susc campaign

Copy the wrapper closest in physics, then change `WORK`, `COEX`, the fit range, the ε grid and
the physics. Run `fit` first and look at `fit.png` before launching:

```bash
cp run/susc_runs/susc_fitted_coex_neg_dmu_0p5.sh run/susc_runs/susc_fitted_coex_neg_dmu_3p5.sh
# edit WORK, COEX, FIT_MIN/MAX, EPS_MIN/MAX, DELTA_MU
bash run/susc_runs/susc_fitted_coex_neg_dmu_3p5.sh fit
DRY_RUN=1 bash run/susc_runs/susc_fitted_coex_neg_dmu_3p5.sh launch
bash run/susc_runs/susc_fitted_coex_neg_dmu_3p5.sh launch
```

### Stopping a susc campaign

Every campaign uses the same job names (`susc_L*`, `susc_top_L*`, `susc_check`), so **don't cancel
by name** (`scancel -n …`): it would also kill the other campaigns' jobs. Cancel by job ID. The IDs
of each submission are in `<WORK>/runs/slurm_jobs.csv` (and `<WORK>/launch.log`). Cancel the
pending `susc_check` job too, or it will submit another round of top-ups.

```bash
squeue -u $USER -o "%i %j %T %Z" | grep SUSC_RUNS_NEG_DMU_0.5     # %Z = working dir; or match IDs in slurm_jobs.csv
scancel <id> <id> ...
```

A chain stopped mid-round leaves some replicas one generation ahead of others. That is fine:
`combine`, `aggregate` and `fss_runner.py` all use each replica's newest row.

### What each susc folder holds

```
<WORK>/
  fitted_mu.csv, fit.png, fit.json   coex fit and the μ used for every ε
  launch.log                         output of launch (job IDs)
  runs/_<L>_<L>_.../_<eps>/          one folder per (ε, L): susceptibility_data.csv, m_timeseries_*.csv, lattices
  runs/jump_report.md                latest check round: J per (ε, L)
  runs/slurm_jobs.csv                every job ID submitted for this campaign
  combined/                          links to the points kept by analyze (+ dropped_points.csv)
  plots/, plots/fss/                 χ, U₄, ⟨|m|⟩ vs ε, and quick FSS
  fss/                               full FSS from run/fss_runner.py (where it has been run)
```

### Lower-level commands

The runner calls `python run/susc.py refit fit`, `run/susc.py sweep` and `run/susc.py refit combine`.

```bash
python run/susc.py sweep --help
python run/susc.py check --help        # rerun a check / top-up round by hand
python run/susc.py refit fit --help
python run/susc.py refit combine --help
```

---

## 4. Finite-size scaling (FSS)

`run/fss_runner.py` is the one file to read and run for FSS. Its docstring explains the
observables, the cuts (|⟨m⟩| > 0.05 and ⟨J⟩ < 10 dropped by default) and the collapse fit.

```bash
# one campaign (use a compute node: salloc -c 8 -t 1:00:00)
python run/fss_runner.py /scratch/gpfs/WJACOBS/vd7294/flex-investigation/SUSC_RUNS_NEG_DMU_0.5_FITTED_COEX/runs \
    --out /scratch/gpfs/WJACOBS/vd7294/flex-investigation/SUSC_RUNS_NEG_DMU_0.5_FITTED_COEX/fss --workers 8

# change only fit options: seconds, reuses the cached table
python run/fss_runner.py --table <out>/fss_table.csv --out <out> --fix-nu 1.0
python run/fss_runner.py --help        # --sizes, --xr, --max-abs-m, --min-jumps, ...

# all five positive-drive campaigns
bash run/examples/fss.sh run                    # first time
bash run/examples/fss.sh refit --fix-nu 1.0
bash run/examples/fss.sh summary                # ε_c, 1/ν, γ/ν, β/ν per campaign
```

To run `examples/fss.sh` over other campaigns, edit its `CAMPAIGNS` list.

Output: `observables_vs_eps.png`, `fss_collapse.png` (χ, ⟨|m|⟩ and U₄ collapses),
`chi_peak_scaling.png` (χ_max vs L), `fss_table.csv` and `fss_fit_results.json`.

---

## 5. ε_c from coex slabs (Binder / bimodality)

For each ε of a coex campaign, take the μ with ⟨φ⟩ closest to 0, histogram the column
order parameter φ_col over the stored snapshots, and compute Sarle's bimodality coefficient
BC. ε_c is where BC drops through 5/9. Method: `docs/bimodality.md`; error bars:
`docs/criticality_uncertainty.md`.

```bash
export FLEX_OUTPUT_ROOT=/scratch/gpfs/WJACOBS/vd7294/flex-investigation
python run/criticality.py phase-diagram --help   # BC_max vs βε for one size, one curve per Δμ
python run/criticality.py bc-fss --help          # several slab sizes
python run/criticality.py histograms --help      # P(φ_col) at chosen ε
bash run/examples/criticality.sh coex            # small worked example
```

The ε_c values used to centre the susc grids came from the Ly = 40 BC crossing.

---

## 6. Spin-spin correlations

Equilibrium and negative-drive (βΔμ = 3) spatial correlations G(r), L = 24 … 128, at
ε = −1.7627 and −1.65 (plus −1.983 / −1.870 for driven L = 128). All runs are done and
analysed. Code and commands: `experiments/2026-11-10_spin_corr_eq128/README.md`
(`submit.sh`, `run_size_scan.sh fit|launch|status|analyze`). Data: `SPIN_CORR_*` folders.

---

## 7. Troubleshooting

**`PS1: unbound variable` in a Slurm log.** Della's Modules 5.3 reads `$PS1`, which is unset in
batch shells, and our job scripts use `set -u`. Fixed in `src/flexsim/susc/slurm/*.sh` by wrapping
`module load` in `set +u … set -u`. If you write a new Slurm script that loads modules, do the same.

**A susc chain died (no `susc_check` in the queue, jump report not advancing).** Restart it by
hand from the data root:

```bash
cd /scratch/gpfs/WJACOBS/vd7294/flex-investigation
sbatch --job-name=susc_check src/flexsim/susc/slurm/smart_check.sh <WORK>/runs 10
```

**`sacct -j <id>` shows someone else's job.** Job IDs in old `slurm_jobs.csv` files get reused.
Add `-u $USER -S <launch date>`.

**`status` of a coex campaign says "not running"** but jobs keep finishing: the tmux session is
on the other login node (`ssh della8` / `ssh della9`, then `tmux ls`).

**χ looks biased / ⟨m⟩ far from 0 at small L.** The slab μ_coex is not exactly the square-lattice
coexistence for small L (strongest for large |Δμ|). `analyze` and `fss_runner.py` drop
|⟨m⟩| > 0.05; check how many points survive (`combined/dropped_points.csv`, `fss_table.csv`).

**Code change has no effect in jobs.** Jobs import `flexsim` from the checkout your `lattice`
env was installed from (§0), not necessarily the clone you're in. `git pull` there.

---

## 8. Legacy: S2A refit-and-rerun

`run/susc_runs/coex_refit_rerun.sh` (fit / select / launch / status / compare / promote) is the October
procedure for `SUSC_RUNS_S2A` (homo, βΔμ = 1): a linear fit of μ_coex(ε), rerun only the ε
whose ⟨m⟩ is off zero, then swap the reruns in. Work folder `SUSC_RUNS_S2A_refit/`. The reruns
ran in October; `promote` was never done, so `SUSC_RUNS_S2A` itself is unchanged. Run
`compare` to see the result before deciding. `promote` only moves folders (old ones go to
`SUSC_RUNS_S2A_refit/archived_runs/`) and refuses unless every rerun has J ≥ 10. For new
work, the fitted-coex runners in §3 replaced this procedure.
