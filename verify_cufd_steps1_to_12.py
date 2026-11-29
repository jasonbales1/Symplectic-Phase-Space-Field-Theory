"""
Self-contained verification & Zero-G / Zero-Fit / Zero-Anchor audit suite for CUFD Steps 1–12:
Validates Steps 1–11 via `verify_cufd_steps1_to_11.main()` plus CUFD Step 12's antisymmetrized
second-order particle-hole ring correlations (BMBPT(2) / SOE-RPA), doubly-magic heavy nuclei
(16O, 40Ca, 48Ca, 90Zr, 132Sn, 208Pb), Jefferson Lab CREX/PREX-2 neutron skins, continuum-discretized
J^pi = 1^- electric dipole polarizability alpha_D (Thouless theorem), Mayer-Jensen magic shell gaps
up to Z = 82, N = 126, and exterior B = 90, 132, 208 Weak Equivalence Principle (WEP) closure.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import verify_cufd_steps1_to_11

    verify_cufd_steps1_to_11.main()

    s12_py = ROOT / "cufd" / "benchmarks" / "cufd_step12_heavy_nuclei_prex2.py"
    assert s12_py.exists(), f"Missing {s12_py}"

    # 1. AST Zero-G, Zero-Phenomenology & Zero-Empirical-Anchor Audit on Step 12 solver
    forbidden_names = {
        "g_newton",
        "g_grav",
        "g_codata",
        "newton_g",
        "big_g",
        "skyrme_t0",
        "skyrme_t3",
        "sly4",
        "dd_me2",
        "fsu_gold",
        "m_nucleon_anchor_mev",
    }
    forbidden_step12_literals = [
        (127.619, 1.0e-2, "empirical 16O binding"),
        (342.052, 1.0e-2, "empirical 40Ca binding"),
        (415.991, 1.0e-2, "empirical 48Ca binding"),
        (783.893, 1.0e-2, "empirical 90Zr binding"),
        (1102.84, 1.0e-1, "empirical 132Sn binding"),
        (1636.43, 1.0e-1, "empirical 208Pb binding"),
        (0.121, 5.0e-4, "empirical CREX 48Ca skin"),
        (0.283, 5.0e-4, "empirical PREX-2 208Pb skin"),
        (20.1, 1.0e-3, "empirical RCNP 208Pb alpha_D"),
        (2.07, 5.0e-4, "empirical TU Darmstadt 48Ca alpha_D"),
        (5.5012, 5.0e-4, "empirical 208Pb charge radius"),
    ]
    src12 = s12_py.read_text(encoding="utf-8")
    tree12 = ast.parse(src12, filename=str(s12_py))
    for node in ast.walk(tree12):
        if isinstance(node, ast.Name):
            assert node.id.lower() not in forbidden_names, (
                f"Forbidden identifier '{node.id}' in {s12_py}:{node.lineno}"
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            lineno = getattr(node, "lineno", 0)
            if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                raise AssertionError(f"Forbidden Newtonian G literal {val} in {s12_py}:{lineno}")
            for ref_v, tol, desc in forbidden_step12_literals:
                if abs(abs(val) - ref_v) < tol:
                    raise AssertionError(f"Forbidden {desc} literal {val} in {s12_py}:{lineno}")

    # 2. Verify Step 12 continuum JSON archive and derivation document
    jp12 = ROOT / "step12_continuum_results.json"
    assert jp12.exists() and jp12.stat().st_size > 10000, f"Missing or incomplete {jp12.name}"
    doc12 = ROOT / "spsft_step1_to_step12_zero_g_uncertainty_derivation.md"
    assert doc12.exists() and doc12.stat().st_size > 15000, f"Missing or incomplete {doc12.name}"

    data11 = json.loads((ROOT / "step11_continuum_results.json").read_text(encoding="utf-8"))
    data12 = json.loads(jp12.read_text(encoding="utf-8"))
    guar12 = data12["principles_and_exactness_guarantees"]
    assert len(guar12) == 12 and all(v is True for v in guar12.values())

    fine11 = data11["continuum_fine_grid_results"]
    fine12 = data12["continuum_fine_grid_results"]
    mg12 = data12["multigrid_and_regulator_convergence_audit"]
    assert len(mg12) == 3
    assert [g["grid_n_r"] for g in mg12] == [450, 550, 750]

    # 3. Exact cross-step traceability between Step 11 and Step 12
    for key in ("kappa_unc_qcd_qed_j_inv_m", "alpha_em_inv_3loop", "m_proton_phys_mev", "m_neutron_phys_mev"):
        v11 = float(fine11[key])
        v12 = float(fine12[key])
        assert abs(v12 - v11) / max(abs(v11), 1.0e-99) < 1.0e-14, f"Drift on {key}: step11={v11}, step12={v12}"

    assert abs(float(fine12["ca40_ho_bhf_1st_mev"]) - float(fine11["ca40_binding_2n_plus_3n_mev"])) < 1.0e-10
    assert abs(float(fine12["ca48_ho_bhf_1st_mev"]) - float(fine11["ca48_binding_2n_plus_3n_mev"])) < 1.0e-10
    assert float(fine12["ca40_ho_bhf_plus_soe_rpa_mev"]) > float(fine12["ca40_ho_bhf_1st_mev"]) + 10.0
    assert float(fine12["ca48_ho_bhf_plus_soe_rpa_mev"]) > float(fine12["ca48_ho_bhf_1st_mev"]) + 8.0

    # 4. Step 12 3-grid continuum physics & mathematical identities
    ame_ref = {
        "o16": 127.6193,
        "ca40": 342.0520,
        "ca48": 415.9910,
        "zr90": 783.8930,
        "sn132": 1102.8400,
        "pb208": 1636.4300,
    }
    for idx_g, g in enumerate([fine12, *mg12]):
        assert g["racah_multipole_closure_max_rel_err"] < 1.0e-12
        assert g["max_thouless_e1_rel_err"] < 1.0e-11
        assert g["max_soe_rpa_lam0_rel_err"] < 1.0e-4
        assert g["max_rearrangement_rel_err"] < 1.0e-5
        assert g["max_heavy_wep_rel_err"] < 1.0e-9
        assert g["b90_90zr_wep_rel_err"] < 1.0e-11
        assert g["b132_132sn_wep_rel_err"] < 1.0e-11
        assert g["b208_208pb_wep_rel_err"] < 1.0e-11

        rel_tol = 0.03 if idx_g in (0, 3) else 0.10
        for tag, b_ame in ame_ref.items():
            b1 = float(g[f"{tag}_binding_1st_bhf_mev"])
            b2 = float(g[f"{tag}_binding_soe_rpa_mev"])
            assert b2 > b1, f"{tag} SOE-RPA did not add correlation binding"
            assert abs(b2 - b_ame) / b_ame < rel_tol, f"{tag} SOE-RPA binding {b2:.2f} outside {rel_tol*100:.0f}% of AME2020 {b_ame:.2f}"

        assert g["zr90_n50_gap_full_so_mev"] > g["zr90_n50_gap_2n_so_mev"] > 0.0
        assert g["sn132_n82_gap_full_so_mev"] > g["sn132_n82_gap_2n_so_mev"] > 0.0
        assert g["pb208_z82_gap_full_so_mev"] > g["pb208_z82_gap_2n_so_mev"] > 0.0
        assert 2.0 < g["pb208_n126_gap_full_so_mev"] < g["pb208_n126_gap_2n_so_mev"]

        assert 0.0 < g["zr90_neutron_skin_fm"] < g["ca48_crex_neutron_skin_fm"] < g["sn132_neutron_skin_fm"] < 0.28
        assert 0.10 < g["pb208_prex2_neutron_skin_fm"] < 0.25
        assert (
            1.5
            < g["ca48_alpha_d_fm3"]
            < g["zr90_alpha_d_fm3"]
            < g["sn132_alpha_d_fm3"]
            < g["pb208_alpha_d_fm3"]
            < 32.0
        )

    # 5. Live runtime check of Step 12 Racah multipole & Thouless/SOE-RPA identities
    from cufd.benchmarks.cufd_step12_heavy_nuclei_prex2 import _verify_step12_multipole_and_rpa_algebra

    alg12_rt = _verify_step12_multipole_and_rpa_algebra()
    assert alg12_rt["racah_multipole_closure_max_rel_err"] < 1.0e-12
    assert alg12_rt["synthetic_thouless_abs_err"] < 1.0e-14
    assert alg12_rt["synthetic_soe_rpa_to_bmbpt2_limit_rel_err"] < 1.0e-5

    print(
        f"[OK] Verified CUFD Steps 1–12 Continuum Tower, Antisymmetrized SOE-RPA/BMBPT(2), "
        f"Doubly-Magic 16O..208Pb, CREX/PREX-2 Skins, Continuum E1 Polarizability & B<=208 WEP in {ROOT}"
    )


if __name__ == "__main__":
    main()
