#!/usr/bin/env bash
# SUSC_RUNS_NEG_DMU_2.5_FITTED_COEX: negative_drive, beta*delta_f = 0, k = 1, beta*delta_mu = 2.5,
# at mu from a cubic fit of the COEX_NEG_DMU_2.5 Ly=40 coex mu_coex(eps). No Newton correction.
#
#   bash run/susc_fitted_coex_neg_dmu_2p5.sh fit | launch | status | analyze   (DRY_RUN=1 for launch preview)
#
# Coex: COEX_NEG_DMU_2.5/ly40/manage_zc.csv = manage.csv plus mu at 20 eps that the analyzer marked
# unstable (NaN). At dmu = 2.5 the slab often flips straight between phases, so min(psi) never gets
# small, but phi(mu) still has a sharp sign change. For those rows mu is the analyzer's own linear
# phi = 0 crossing (fit_zero_crossing_with_error), written by COEX_NEG_DMU_2.5/ly40/make_manage_zc.py.
# They lie on the same cubic as the accepted points (rms 4e-4; accepted-only fit agrees to <5e-4).
# Grid: eps_c +- 0.1 with eps_c = -1.862 (Ly=40 BC = 5/9 crossing, plots/bc_all_coex/NEG_DMU_2.5),
# i.e. -1.962 ... -1.762 step 0.005 (41 eps); L = 16 ... 64.
#
# Works from any clone or account: data lives in /scratch/gpfs/WJACOBS/vd7294/flex-investigation.
export WORK="${WORK:-SUSC_RUNS_NEG_DMU_2.5_FITTED_COEX}"
export COEX=COEX_NEG_DMU_2.5/ly40/manage_zc.csv
export FIT_MIN="${FIT_MIN:--2.15}" FIT_MAX="${FIT_MAX:--1.55}"
export EPS_MIN="${EPS_MIN:--1.962}" EPS_MAX="${EPS_MAX:--1.762}" EPS_STEP=0.005
export SIZES="${SIZES:-16 32 48 64}"
export DELTA_F=0.0 DELTA_MU=2.5 K=1.0 SCHEME=negative_drive
exec bash "$(dirname "$0")/susc_fitted_coex.sh" "$@"
