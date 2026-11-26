"""Standalone Verification Runner for SPSFT FLAG 2024 QCD & Auxiliary Pure-Gauge 4D SU(3) Check."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cufd.benchmarks.lattice_su3_4d_wilson_string_tension_and_journal_suite_v53 import (
    ARCHIVE_PATH,
    run_lattice_su3_4d_and_journal_suite_v53_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_lattice_su3_4d_and_journal_suite_v53_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    s1 = res["sector1_spsft_4loop_qcd_vs_flag2024"]
    s2 = res["sector2_auxiliary_pure_gauge_4d_su3_check"]
    f14 = s2["fine_14_4_summary"]
    raw = ARCHIVE_PATH.read_text(encoding="utf-8")
    assert "9.0 / 11.0" not in raw and "sqrt(9/11)" not in raw
    print(
        f"[SPSFT FLAG 2024 & Aux SU(3)] alpha_s(M_Z)={s1['alpha_s_MZ_spsft']:.5f} ({s1['flag2024_pulls_sigma']['alpha_s_MZ']:+.2f}s), "
        f"Lambda^(3)={s1['Lambda_MSbar_Nf3_MeV']:.1f}+-{s1['sigma_Lambda_Nf3_th_MeV']:.1f} MeV ({s1['flag2024_pulls_sigma']['Lambda_MSbar_Nf3']:+.2f}s), "
        f"14^4 <P>={f14['plaquette_mean']:.5f}, own r_0/a={f14['r0_over_a_measured']:.3f}+-{f14['r0_over_a_jackknife_err']:.3f} ({s2['necco_sommer_r0_over_a_pull_sigma']:+.2f}s), "
        f"r_0*sqrt(sigma)={f14['r0_sqrt_sigma']:.3f}+-{f14['r0_sqrt_sigma_jackknife_err']:.3f} ({s2['necco_sommer_r0_sqrt_sigma_pull_sigma']:+.2f}s, dof={f14['luscher_fit_dof']})"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return 0 if res["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
