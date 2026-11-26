"""Standalone Verification Runner for SPSFT Binary-Pulsar Quadrupole Radiation Derivation."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.spsft_binary_pulsar_quadrupole_derivation import (
    run_spsft_binary_pulsar_quadrupole_benchmark,
)


def main() -> int:
    res = run_spsft_binary_pulsar_quadrupole_benchmark(use_cache=False, write_archive=True)
    s1 = res["sector1_variational_tt_normalization"]["fine_summary"]
    s2 = res["sector2_symplectic_divergence_vs_scalar_ablation"]["fine_summary"]
    s3 = res["sector3_burke_thorne_binary_pulsars"]["fine_summary"]
    print(
        f"[SPSFT Binary-Pulsar GW Derivation] C_rad={s1['c_rad_5mode_mean']:.15f} "
        f"(|C_rad - 1/5|={s1['c_rad_vs_one_fifth_abs_err']:.2e}), "
        f"NonTT/TT={s2['symplectic_non_tt_power_fraction']:.2e}, "
        f"UnconstrainedScalarAblation={s2['unconstrained_ablation_j0737_sigma']:+.1f} sigma (J0737)"
    )
    for k, v in s3.items():
        print(
            f"  {k}: dP_b/dt={v['pdot_spsft_burke_thorne']:.6e} vs {v['pdot_intrinsic_obs']:.6e} "
            f"({v['obs_pull_sigma']:+.2f} sigma)"
        )
    assert res["benchmark_passed"], f"Failed checks: {res['checks']}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
