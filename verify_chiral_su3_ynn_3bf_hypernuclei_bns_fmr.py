"""
Standalone Verifier for CUFD v4.7.0 — Suite [89] / Referee Gate 66:
Microscopic Chiral SU(3) YNN + YYN/YYY 3-Baryon Forces, Ab-Initio Periodic-Table
Lambda-Hypernuclei (3_Lambda_H to 208_Lambda_Pb), Multi-Hyperon NICER TOV, and
Quarter-Kilometer (dx_3 = 0.250 km) 4-Level 3+1D GW170817 BNS Merger Closure (F230-F233).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.chiral_su3_ynn_3bf_hypernuclei_bns_fmr import (
    ARCHIVE_PATH,
    main as benchmark_main,
    run_chiral_su3_ynn_3bf_hypernuclei_bns_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUFD v4.7.0 Gate 66 Chiral SU(3) YNN 3BF, Hypernuclei & BNS FMR")
    parser.add_argument("--recompute", action="store_true", help="Recompute full 3-grid continuum solver and write JSON archive")
    args = parser.parse_args()

    if args.recompute or not ARCHIVE_PATH.exists():
        run_chiral_su3_ynn_3bf_hypernuclei_bns_benchmark(recompute=True, write_archive=True)

    res = run_chiral_su3_ynn_3bf_hypernuclei_bns_benchmark(recompute=False, write_archive=False)
    s1 = res["sector1_chiral_su3_ynn_gmatrix"]
    s2 = res["sector2_hypernuclear_spectroscopy"]
    s3 = res["sector3_hyperon_tov_and_quarter_km_bns"]
    s4 = res["sector4_provenance_and_zero_g_audit"]

    assert res["gate_passed"] is True, "Gate 66 master flag failed!"
    assert res["free_parameters"] == 0, "Non-zero free parameters!"
    assert res["g_bare_si"] == 0.0, "Non-zero bare G!"
    assert res["sigma_phenom_shift_mev"] == 0.0, "Phenomenological Sigma^- shift must be identically 0.0!"
    assert s1["gate_passed"] and s2["gate_passed"] and s3["gate_passed"] and s4["gate_passed"], "Sector gate failed!"
    assert s2["heavy_15orbital_rms_2b3b_mev"] < 0.25 * s2["heavy_15orbital_rms_2b_mev"], "YNN 3BF failed to cure heavy overbinding!"
    assert s3["eos_summary"]["m_max_hyp_2b_msun"] < 1.45 and s3["eos_summary"]["m_max_hyp_2b3b_msun"] >= 2.00, "Hyperon puzzle check failed!"
    assert not s3["fine_quarter_km_run"]["early_collapsed"] and s3["ablation_hyp2b_collapse_n32"]["early_collapsed"], "BNS FMR survival/ablation check failed!"
    assert s4["frozen_v46_archives"]["all_51_verified"] is True, "51 frozen v4.3-v4.6 archive SHA-256 check failed!"

    fg = s1["grids"]["fine"]
    eos_s = s3["eos_summary"]
    print(
        f"[PASS] Gate 66 (F230-F233) Verified | U_Lam={fg['u_lambda_snm_0p16_2b3b_mev']:.2f} MeV, "
        f"U_Sig={fg['u_sigma_snm_0p16_2b3b_mev']:+.2f} MeV (shift=0), "
        f"208LPb(s)={s2['fine_heavy_summary']['208_Lambda_Pb']['2B_plus_3B']['s']:.2f} MeV, "
        f"M_max={eos_s['m_max_hyp_2b3b_msun']:.3f} M_sun, "
        f"f2(dx3=0.25km)={s3['f2_postmerger_peak_fine_hz']:.1f} Hz, "
        f"51/51 frozen archives OK."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
