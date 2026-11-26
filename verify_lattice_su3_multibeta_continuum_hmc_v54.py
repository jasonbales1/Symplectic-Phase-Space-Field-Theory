"""Standalone Verification Runner for SPSFT Multi-Beta Pure-Gauge SU(3) & Un-Clamped HMC Audit."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.lattice_su3_multibeta_continuum_hmc_nf2p1_v54 import (
    ARCHIVE_PATH,
    run_lattice_su3_multibeta_hmc_v54_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_lattice_su3_multibeta_hmc_v54_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    s1 = res["sector1_multibeta_self_contained_pure_su3"]
    e16 = s1["ensembles"]["beta600_16_4"]
    s2 = res["sector2_unclamped_hmc_integrator_audit"]["fine_8_4_hmc_summary"]
    raw = ARCHIVE_PATH.read_text(encoding="utf-8")
    assert "3.405" not in raw and "0.9085" not in raw
    print(
        f"[SPSFT Multi-Beta SU(3) & HMC Audit] 16^4 ({e16['n_su3_links']:,} links, R_max={e16['r_max_measured']} > r_0/a={e16['r0_over_a_measured']:.2f}): "
        f"(r_0*sqrt(sigma))_cont = {s1['continuum_r0_sqrt_sigma']:.4f} +- {s1['continuum_r0_sqrt_sigma_err']:.4f} ({s1['necco_sommer_pull_sigma']:+.2f}s), "
        f"HMC 8^4 rev_err={s2['reversibility_link_err']:.2e}, CG={s2['max_cg_rel_residual']:.2e}, P_acc={s2['hmc_acceptance_rate']:.2f}"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
