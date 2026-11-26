"""Standalone Verification Runner for SPSFT Native CAMB-Free BBN + Recombination + BAO Closure."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.coupled_bbn_yp_recombination_visibility_theta_closure import (
    ARCHIVE_PATH,
    run_coupled_bbn_yp_and_theta_visibility_benchmark,
)


def main() -> int:
    res = run_coupled_bbn_yp_and_theta_visibility_benchmark(use_cache=False, write_archive=True)
    s1 = res["sector1_coupled_stiff_radau_bbn"]
    s2 = res["sector2_native_recombination_and_apples_to_apples_theta"]
    s3 = res["sector3_desi_dr2_13pt_bao"]
    fm = s2["fine_mesh_summary"]
    pulls = s2["apples_to_apples_pulls_sigma"]
    raw_json = ARCHIVE_PATH.read_text(encoding="utf-8")
    assert "omch2" not in raw_json, "Forbidden 'omch2' key present in native acoustic JSON!"
    print(
        f"[SPSFT Native Acoustic Closure] Y_p={s1['yp_nucleon_conditioned']:.5f} "
        f"(ab initio band {s1['ab_initio_hadronic_band']['yp_central']:.3f}+-{s1['ab_initio_hadronic_band']['yp_sigma_had']:.3f}), "
        f"d(100*theta_s)/dY_p={s2['d_100_theta_s_d_yp']:+.4f}, "
        f"100*theta_s(vis)={fm['100_theta_s_vis_peak']:.5f} (SPT-3G {pulls['CLASS_vis_vs_SPT3G_D1']:+.2f}s, "
        f"SPA+DESI {pulls['CLASS_vis_vs_CMB_SPA_DESI']:+.2f}s), "
        f"100*theta_*(tau=1)={fm['100_theta_star_tau1']:.5f} (Planck {pulls['CAMB_tau1_vs_Planck']:+.2f}s), "
        f"DESI_chi2={s3['desi_dr2_13pt_chi2']:.2f} (r_drag={s3['rdrag_native_mpc']:.2f} Mpc)"
    )
    assert res["gate_passed"], f"Checks failed: {res['gate_checks']}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
