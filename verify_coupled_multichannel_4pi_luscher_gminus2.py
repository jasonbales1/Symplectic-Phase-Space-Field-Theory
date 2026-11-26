"""Standalone Referee Gate 92 Verifier (CUFD v5.1.0 — Suite [115])."""

from __future__ import annotations

import sys

from cufd.benchmarks.coupled_multichannel_4pi_luscher_box_gminus2_audit import (
    run_coupled_multichannel_4pi_luscher_gminus2_benchmark,
)


def main() -> int:
    recompute = "--recompute" in sys.argv
    res = run_coupled_multichannel_4pi_luscher_gminus2_benchmark(
        use_cache=not recompute,
        write_archive=recompute,
    )
    f = res["fine_summary"]
    cb = f["channel_breakdown_1e10"]
    win = f["euclidean_windows_infinite_volume_1e10"]
    cf = res["confrontation"]
    bmw = cf["bmw_Lref_6p272fm_FV_shift_pred_vs_bmw"]
    print("=" * 78)
    print("CUFD v5.1.0 — REFEREE GATE 92: COUPLED 4PI RCHT & LUSCHER FV BOX MUON G-2")
    print("=" * 78)
    print(
        f"  Channels [1e-10]: 2pi={cb['amu_2pi_dse_bse_fsr']:.2f}, KKbar={cb['amu_KKbar_su3']:.2f}, "
        f"3pi={cb['amu_3pi_wzw_omega_phi']:.2f}, 4pi={cb['amu_4pi_a1pi_ompi_rcht']:.2f} -> Total={cb['amu_HVP_LO_dispersive_total']:.2f}"
    )
    print(
        f"  Euclidean Windows [1e-10]: SD={win['amu_SD']:.2f} ({cf['amu_SD_vs_BMW21_pull_sigma']:+.2f}s BMW), "
        f"W={win['amu_W']:.2f} ({cf['amu_W_vs_WP20_pull_sigma']:+.2f}s WP20, {cf['amu_W_vs_BMW21_pull_sigma']:+.2f}s BMW), "
        f"LD={win['amu_LD']:.2f}"
    )
    print(
        f"  Luscher/HP FV Shift (L_ref=6.272 fm): +{bmw['cufd_luscher_hp_1e10']:.2f}e-10 vs BMW21 +{bmw['bmw21_lattice_shake_1e10']:.1f}e-10 ({bmw['pull_sigma']:+.2f}s)"
    )
    for k, ok in res["gate_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    if not res["gate_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
