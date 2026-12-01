# flex-investigation

Monte Carlo lattice-gas simulations of driven chains, compared against FLEX theory.

- **Coexistence (coex):** on an Lx × Ly slab, sweep μ at each (ε, Δμ) and fit the
  coexistence chemical potential μ_coex. Compare it to the FLEX prediction.
- **Susceptibility (susc):** on L × L lattices at coexistence, measure χ, ⟨|m|⟩, the
  heat capacity c and the Binder cumulant U₄ against ε.
- **Finite-size scaling (FSS):** collapse the susc data across L to get ε_c and the
  exponents γ/ν, β/ν, 1/ν.
- **Criticality (BC):** locate ε_c from the coex slabs, using the bimodality of the
  column order parameter.

Simulations use the [`lattice-gas`](https://github.com/moleary253/lattice-gas) Rust
engine and run on Princeton Della through Slurm.

> **Running something?** Go straight to **[run/runner.md](run/runner.md)**. It has
> copy-paste commands for every kind of campaign, every setting, the state of each
> campaign at handoff, and the known pitfalls.

## Layout

```
run/              what you run
  coex.py  susc.py  plots.py  criticality.py   Python entry points (subcommand tables)
  fss_runner.py                                 FSS analysis, self-contained, one file
  coex_runs/                                    Ly = 40 coex campaigns: coex_ly40_<exp>.sh wrappers → coex_ly40_extend.sh
  susc_runs/                                    susc campaigns: susc_fitted_coex_<dmu>.sh wrappers → susc_fitted_coex.sh,
                                                plus coex_refit_rerun.sh (older S2A procedure)
  examples/                                     small complete runs: coex, susc, fss, criticality
  runner.md                                     ← the operating manual
src/flexsim/      implementation (installed as the `flexsim` package)
  coex/  susc/  criticality/
experiments/      dated one-off investigations, each with its own README (see experiments/README.md)
docs/             Della setup, method notes, map of the data on Della
tests/            pytest suite
output/           local outputs (gitignored). On Della the data lives elsewhere, see below.
```

## Where the logic lives

The `run/` scripts are thin. The physics and the bookkeeping are in `src/flexsim/`. If
you want to know *how* something is computed, these are the files to read.

### Simulation (what actually runs on a compute node)

| What | File |
|---|---|
| One coex job: one (ε, Δμ, μ) slab, N replicas, writes `output.csv` | `src/flexsim/coex/runner.py` |
| One susc point: one (ε, L) square lattice, 16 replicas | `src/flexsim/susc/runner.py` → `susc/replica.py` (equilibrate + produce one replica) |
| Lattice setup, initial states, energy | `src/flexsim/susc/lattice.py` |
| Rate schemes (`homo`, `positive_drive`, `negative_drive`) | the `lattice-gas` engine; the scheme name is passed through by both runners |
| FLEX prediction of μ_coex (picks the first μ window) | `src/flexsim/coex/flex_theory.py` |
| Slurm resources: coex | `src/flexsim/coex/slurm_config.yml` (memory), `LY_WALLTIME` in `coex/dispatcher.py` |
| Slurm resources: susc | `#SBATCH` headers of `src/flexsim/susc/slurm/{smart_sweep,topup,smart_check}.sh` |

### Coexistence μ_coex

| What | File |
|---|---|
| Create the job grid (generic / Ly = 40 campaigns) | `coex/generate.py` / `coex/generate_for_susc.py` |
| Submit jobs, keep `MAX_CONCURRENT` in flight | `coex/dispatcher.py`, queue file helpers in `coex/queue_manifest.py` |
| Watch results, decide what to run next | `coex/analyzer.py` → `coex/analyze_combo.py` → `coex/refine_steps.py`, `coex/refine_jobs.py` |
| **φ(μ), ψ(μ) and the μ_coex fit** | `coex/phi_psi.py` (φ, ψ from output) and `coex/criteria.py` (when is it resolved, the fit itself) |
| The `manage.csv` ledger (one row per ε) | `coex/manage_csv.py` (column list `MANAGE_FIELDS`), folder layout in `coex/layout.py` |
| tmux start/stop | `coex/daemons.py` |
| Ly = 40 campaign shell runner | `run/coex_runs/coex_ly40_extend.sh` |

### Susceptibility (χ, U₄, ⟨|m|⟩)

| What | File |
|---|---|
| Fit μ_coex(ε) from a coex ledger (cubic), write `fitted_mu.csv` | `susc/coex_refit.py` (`fit`), reading via `susc/mu_map.py` |
| Submit a sweep + chained check job | `susc/smart_sweep.py` (`sweep`) |
| **Jump counting J and the top-up decision** | `susc/mag_jumps.py` (`count_jumps`) and `susc/smart_sweep.py` (`check`); report in `susc/smart_report.py` |
| Drop points with \|⟨m⟩\| > cut, link the rest into `combined/` | `susc/coex_refit.py` (`combine`) |
| **χ, c, U₄, ⟨\|m\|⟩ from m(t)** | `susc/aggregate.py` (reads series via `susc/replica_data.py`, `susc/run_files.py`) |
| Plots vs ε, χ_max vs L | `susc/plot.py` → `susc/figures.py` |
| Folder naming `_<L>_<L>_S.._DMU.._K../_<eps>/` | `susc/layout.py` |
| Susc campaign shell runner | `run/susc_runs/susc_fitted_coex.sh` |

### Finite-size scaling

| What | File |
|---|---|
| **The FSS analysis to use** (read data, cuts, collapse, plots) | `run/fss_runner.py`. Long docstring explains everything. |
| Collapse fit (Melchert autoScale port, S+1 errors) | `src/flexsim/susc/fss_fit.py` |
| χ_max(L) ∝ L^(γ/ν) fits with LOO/bootstrap errors | `susc/chi_max_fits.py`, `susc/chi_max_scaling.py` |
| Older Kumar–Dasgupta style collapse plots (`plots.py fss`) | `susc/plot_fss.py` |

### Criticality from coex slabs (Binder / bimodality)

| What | File |
|---|---|
| φ_col from snapshots, Sarle's bimodality coefficient BC | `criticality/bc.py` |
| BC across ε for one campaign | `criticality/bc_sweep.py` (μ choice in `criticality/mu_selection.py`) |
| ε_c where BC crosses 5/9, with uncertainty | `criticality/epsilon_c.py` (method: `docs/criticality_uncertainty.md`) |
| CLI for all of the above | `criticality/bimodality.py` (method: `docs/bimodality.md`) |
| P(m) first-order vs continuous from susc runs | `criticality/distributions.py` |

## Setup

You need Python ≥ 3.10 and a built `lattice-gas`. First-time Della setup (clone, conda
env, building `lattice-gas`, Slurm account): [docs/della_setup.md](docs/della_setup.md).
Short version:

```bash
module load anaconda3/2024.10
conda activate lattice          # env with lattice_gas built into it
pip install -e .                # installs flexsim (once per checkout)
source env.sh                   # optional: library path + import check
```

**Important on Della:** the `lattice` env belongs to your account, and `pip install -e .`
ties it to the checkout you ran it in. Every Slurm job you submit imports `flexsim` from
*that* checkout, whichever clone launched the job. Check which one with
`python -c 'import flexsim; print(flexsim.__file__)'`, keep it on `main`, and `git pull` there.

## Where the data is

All campaign data is in **`/scratch/gpfs/WJACOBS/vd7294/flex-investigation`** on Della
(the repo checkout and the data share that folder). The shell runners `cd` there
themselves, so they work from any clone and either account (vd7294 or mo9089). New
folders are group-writable.

[docs/data_map.md](docs/data_map.md) lists every campaign folder there, what it is,
and which ones are superseded.

For the Python entry points, outputs go under `$FLEX_OUTPUT_ROOT` (default: `output/`
in the checkout). On Della set
`export FLEX_OUTPUT_ROOT=/scratch/gpfs/WJACOBS/vd7294/flex-investigation` so relative
paths like `SUSC_RUNS_S1A` resolve to the real campaigns.

## Commands

Each `run/*.py` lists its commands (`python run/susc.py`), and every command has
`--help`.

| Entry point | Command | What it does |
|---|---|---|
| `run/coex.py` | `generate` | create the (ε, Δμ) job grid and queue it |
| | `generate-susc` | create slab μ-sweep jobs (used by the Ly = 40 runner) |
| | `start` / `stop` | start or stop the dispatcher and analyzer in tmux |
| | `dispatch`, `analyze` | run either one in the foreground |
| | `run-job` | run one job JSON (debugging) |
| `run/susc.py` | `sweep` | submit an ε × L sweep. A check job runs top-ups until every point has enough jumps |
| | `check` | run that check by hand (also: restart a dead chain) |
| | `refit` | `fit` μ_coex(ε), `combine` (drop off-coex points), `select`/`promote`/`compare` (S2A procedure) |
| | `run-one` | run one (ε, L) point (debugging) |
| `run/plots.py` | `susc` | χ, ⟨\|m\|⟩, c, U₄ vs ε; peak χ vs L |
| | `fss` | collapse plots of χ and ⟨\|m\|⟩ (for the full fit use `run/fss_runner.py`) |
| | `chi-scaling` | fit χ_max ∝ L^(γ/ν), with leave-one-out and bootstrap errors |
| | `jumps` | magnetization jump counts per (ε, L) |
| | `flex-vs-sim` | FLEX vs simulated μ_coex |
| `run/criticality.py` | `phase-diagram` | BC_max vs βε for one slab size, one curve per Δμ |
| | `bc-fss` | the same for several slab sizes |
| | `histograms` | P(φ_col) at several ε |
| | `inspect` | ε grid coverage per Δμ |
| | `replot-family`, `scheme-comparison` | replot / compare saved BC curves |
| | `L-scaling` | ε_c and BC vs L across multi-L coex runs |
| | `distributions` | pooled P(m) from susc runs: first order vs continuous |
| `run/fss_runner.py` | (one script) | full FSS analysis of one susc campaign |

## Examples

`run/examples/` has one small, complete run of each kind. Each script's header
explains the physics, cost and outputs.

```bash
bash run/examples/susc.sh launch | status | plots        # 3 ε × L = 16, 32
bash run/examples/coex.sh launch | status | plots | stop # 5 ε at βΔμ = 1, 160 × 16 slab
bash run/examples/criticality.sh coex | susc             # BC vs ε, P(m)
bash run/examples/fss.sh run | refit | summary           # FSS of the five positive-drive campaigns
```

## Tests

```bash
pip install -e '.[test]'
pytest
```

The tests do not need `lattice-gas`.

## Removed code

The Newton μ search (dropped at the 2026-11-10 meeting), the old fixed-length susc
sweep (`susc.py fixed-sweep`), `run/susc_pos_dmu2_shift.sh`,
`run/coex_refit_pos_dmu3.sh` and the workstation sync tools were removed during
the handoff cleanup. Everything is still in git at tag **`pre-handoff`**:
`git checkout pre-handoff -- <path>` brings a file back.
