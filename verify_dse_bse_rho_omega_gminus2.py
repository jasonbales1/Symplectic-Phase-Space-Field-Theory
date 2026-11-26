r"""
Standalone Referee Verification CLI for CUFD v5.0.0 — Suite [108] / Gate 85:
Ab-Initio Quark-Gluon DSE+BSE + Step-5 rho-omega + Schwinger FSR Pion VFF & Muon g-2 Closure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.dse_bse_rho_omega_pion_ff_gminus2_closure import (
    run_dse_bse_rho_omega_gminus2_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUFD Gate 85 (DSE+BSE rho-omega Muon g-2)")
    parser.add_argument("--recompute", action="store_true", help="Recompute continuum archive from scratch")
    args = parser.parse_args()

    res = run_dse_bse_rho_omega_gminus2_benchmark(use_cache=not args.recompute, write_archive=args.recompute)
    gf = res["fine_summary"]
    pr = res["confrontation"]["gate80_vs_gate85_progression"]
    mu = res["confrontation"]["cern_muone_blind_prediction"]

    print("=" * 88)
    print("CUFD v5.0.0 — GATE 85: DSE+BSE + STEP-5 RHO-OMEGA + FSR PION VFF & MUON G-2 CLOSURE")
    print("=" * 88)
    print(f"  Dressed m_rho / Gamma_rho : {gf['m_rho_dressed_gev']*1e3:.2f} MeV / {gf['gamma_rho_ksrf_gev']*1e3:.2f} MeV | Ward Err = {gf['ward_identity_err']:.2e}")
    print(f"  Pion Charge Radius <r_pi^2>: {gf['r_pi_sq_dse_bse_fm2']:.4f} fm^2 (NA7: 0.439 +/- 0.008 fm^2, {pr['na7_pion_radius_pull_sigma']:+.2f}s)")
    print(f"  RBC/UKQCD Window a_mu^W   : Gate 80 {pr['gate80_amu_W_1e10']:.2f} -> Gate 85 {pr['gate85_dse_bse_amu_W_1e10']:.2f} x 10^-10 (WP20: {pr['wp20_window_pull_sigma']:+.2f}s, BMW21: {pr['bmw21_window_pull_sigma']:+.2f}s)")
    print(f"  Total HVP LO & Fermilab   : a_mu^HVP,LO = {gf['amu_HVP_LO_total_1e10']:.2f} x 10^-10 (FSR = +{gf['amu_fsr_gain_1e10']:.2f}) | FNAL pull = {pr['fermilab_run1_5_pull_sigma']:+.2f}s")
    print(f"  CERN MUonE Blind Target   : Delta_alpha_had(-0.142 GeV^2) = {mu['delta_alpha_had_MUonE']:.6f} | Delta_alpha_had^(5)(M_Z^2) = {mu['delta_alpha_had5_MZ']:.5f}")
    for k_c, v_c in res["gate_checks"].items():
        print(f"  [CHECK] {k_c}: {v_c}")
    print(f"  GATE 85 PASSED: {res['gate_passed']}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
