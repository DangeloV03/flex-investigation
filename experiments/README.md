# Experiments

Dated one-off investigations. Each folder is self-contained (its own scripts, a README or
report with the result). They are a record, not part of the main pipeline. The code in
`src/flexsim` doesn't import anything from here.

| Folder | Question | Result / status |
|---|---|---|
| `2026-10-19_eq_coex_benchmark/` | Why is ⟨m⟩ ≠ 0 in the fitted-μ susc runs? Benchmark slab coex at βΔμ = 0 against the exact μ_coex. | `report.md`. Exact-μ campaigns are clean; every campaign using slab-fitted μ is off coexistence. This led to the cubic-fit approach. |
| `2026-10-21_s2a_m_vs_eps/` | ⟨m⟩ vs ε for S2A, and how it tracks the coex-μ error. | Plots + CSVs in the folder. No README; see the docstring of `plot_s2a_m.py`. |
| `2026-10-21_s2a_rerun_interp_mu/` | Do the 4 bad-fit S2A ε recover ⟨m⟩ ≈ 0 at interpolated μ? | `README.md`. Yes; motivated the refit-and-rerun procedure (runner.md §8). |
| `2026-11-10_flex_scheme_check/` | Mentor items 2 and 4: does FLEX use the right drive scheme; which scheme/Δμ shifts ε_c right? | `README.md`. FLEX pipeline correct; positive drive with Δμ > 0 shifts ε_c right. `run.sh` reruns on current data. |
| `2026-11-10_spin_corr_eq128/` | Mentor item 3: spin-spin correlation G(r), equilibrium and negative drive βΔμ = 3, L 24–128. | `README.md`. All runs done and analysed; data in `SPIN_CORR_*` on Della. |
