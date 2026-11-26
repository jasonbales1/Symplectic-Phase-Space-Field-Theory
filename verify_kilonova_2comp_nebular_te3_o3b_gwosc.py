"""
Standalone Verifier for CUFD v4.7.0 — Suite [90] / Referee Gate 67:
Live 3-Detector O3b GWOSC Matched-Filtering (33 Local SHA-256 Verified GWOSC Strain Files),
Carter Schutz-Will (2,2,0)+(2,2,1) Ringdown Overtone & Core-Reflection (|R_core|^2) Audit,
Two-Component 2D 64-Group Non-LTE AT2017gfo Kilonova, and Forbidden M1/E2 [Te III] 2.10 um
Nebular Line Cooling vs VLT AT2017gfo & JWST AT2023vfi (F234-F237).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.kilonova_2comp_nebular_te3_o3b_gwosc_overtones import (
    ARCHIVE_PATH,
    run_kilonova_2comp_nebular_te3_o3b_gwosc_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CUFD v4.7.0 Gate 67 O3b GWOSC Overtones, 2-Comp KN & JWST [Te III]")
    parser.add_argument("--recompute", action="store_true", help="Recompute full 3-grid continuum solver and write JSON archive")
    args = parser.parse_args()

    if args.recompute or not ARCHIVE_PATH.exists():
        run_kilonova_2comp_nebular_te3_o3b_gwosc_benchmark(recompute=True, write_archive=True)

    res = run_kilonova_2comp_nebular_te3_o3b_gwosc_benchmark(recompute=False, write_archive=False)
    s1 = res["sector1_o3b_gwosc_overtones_and_echoes"]
    s2 = res["sector2_two_component_2d_kilonova"]
    s3 = res["sector3_nebular_te3_vlt_and_jwst"]
    s4 = res["sector4_multimessenger_provenance_audit"]

    assert res["gate_passed"] is True, "Gate 67 master flag failed!"
    assert res["free_parameters"] == 0, "Non-zero free parameters!"
    assert res["g_bare_si"] == 0.0, "Non-zero bare G!"
    assert res["n_local_gwosc_files_verified"] == 33, "Expected 33 local GWOSC strain files!"
    assert s1["gate_passed"] and s2["gate_passed"] and s3["gate_passed"] and s4["gate_passed"], "Sector gate failed!"
    assert s4["all_33_gwosc_sha256_verified"] is True, "33/33 GWOSC SHA-256 verification failed!"
    assert s4["frozen_v46_archives"]["all_51_verified"] is True, "51/51 frozen v4.3-v4.6 archive SHA-256 check failed!"

    comp = s2["one_comp_vs_two_comp_comparison"]
    assert comp["villar_511pt_rms_mag_2comp_dyn_plus_wind"] < comp["villar_511pt_rms_mag_1comp_dynamical_only"], "2-comp failed to improve 1-comp!"

    ev1 = s1["live_o3b_bbh_events"]["GW200129_065458"]
    jwst = s3["jwst_at2023vfi_grb230307a_confrontation"]
    print(
        f"[PASS] Gate 67 (F234-F237) Verified | 33/33 GWOSC SHA-256 OK, "
        f"GW200129 SNR={ev1['snr_network_220_plus_221']:.2f}, "
        f"Villar 2-comp RMS={comp['villar_511pt_rms_mag_2comp_dyn_plus_wind']:.3f} mag "
        f"(vs 1-comp {comp['villar_511pt_rms_mag_1comp_dynamical_only']:.3f}), "
        f"JWST [Te III] 29d L={jwst['t_29d_l_te3_model_erg_s']:.2e} erg/s "
        f"({jwst['t_29d_abs_log10_dex_residual']:.3f} dex), 51/51 frozen archives OK."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
