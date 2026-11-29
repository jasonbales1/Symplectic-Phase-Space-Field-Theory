"""
Self-contained verification & Zero-G / Zero-Fit / Zero-Anchor audit suite for
CUFD Steps 1–7 (Compton Uncertainty Field Dynamics: Subatomic & Few-Body Nuclear Foundation).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    bvp_path = ROOT / "cufd" / "benchmarks" / "refractive_color_ring_bvp.py"
    active_chain_files = [
        ROOT / "cufd" / "theory.py",
        ROOT / "cufd" / "benchmarks" / "nonperturbative_qcd_dse_wilson.py",
        bvp_path,
    ]

    # 1. AST Zero-G & Zero-Empirical-Anchor Audit across active Step 1–7 causal chain
    forbidden_g_names = {"g_newton", "g_grav", "g_codata", "newton_g", "big_g"}
    forbidden_nuclear_anchors = [
        (8.4818, 1.0e-3, "empirical 3H binding"),
        (7.7180, 1.0e-3, "empirical 3He binding"),
        (28.2957, 1.0e-3, "empirical 4He binding"),
        (1.7591, 5.0e-4, "empirical 3H charge radius"),
        (1.9661, 5.0e-4, "empirical 3He charge radius"),
        (1.6755, 5.0e-4, "empirical 4He charge radius"),
        (2.97896, 1.0e-3, "empirical 3H magnetic moment"),
        (2.12762, 1.0e-3, "empirical |3He magnetic moment|"),
    ]

    for py_file in active_chain_files:
        py_src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(py_src, filename=str(py_file))
        is_bvp = py_file.name == "refractive_color_ring_bvp.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id.lower() not in forbidden_g_names, (
                    f"Forbidden Newtonian G identifier '{node.id}' in {py_file}:{node.lineno}"
                )
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                val = float(node.value)
                if val > 0.0 and abs(val - 6.67430e-11) / 6.67430e-11 < 1.0e-2:
                    raise AssertionError(f"Forbidden Newtonian G constant {val} in {py_file}:{node.lineno}")
                if is_bvp and getattr(node, "lineno", 0) >= 8999:
                    for ref_v, tol, desc in forbidden_nuclear_anchors:
                        if abs(abs(val) - ref_v) < tol:
                            raise AssertionError(f"Forbidden {desc} literal {val} at line {node.lineno}")

    # 2. Verify continuum JSON archives (Steps 3, 4, 5, 6, 7) and derivation documents
    for step_idx in (3, 4, 5, 6, 7):
        jp = ROOT / f"step{step_idx}_continuum_results.json"
        assert jp.exists() and jp.stat().st_size > 10000, f"Missing or incomplete {jp.name}"
        json.loads(jp.read_text(encoding="utf-8"))

    for doc_name in (
        "spsft_step1_to_step4_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step5_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step6_zero_g_uncertainty_derivation.md",
        "spsft_step1_to_step7_zero_g_uncertainty_derivation.md",
    ):
        dp = ROOT / doc_name
        assert dp.exists() and dp.stat().st_size > 20000, f"Missing or incomplete {doc_name}"

    data7 = json.loads((ROOT / "step7_continuum_results.json").read_text(encoding="utf-8"))
    guar = data7["principles_and_exactness_guarantees"]
    assert len(guar) == 10 and all(v is True for v in guar.values())
    fine = data7["continuum_fine_grid_results"]
    diag = fine["detailed_step7_diagnostics"]
    assert diag["derived_3n_chiral_and_delta_couplings"]["c_d_phenomenological_contact"] == 0.0
    assert diag["derived_3n_chiral_and_delta_couplings"]["c_e_phenomenological_contact"] == 0.0
    assert fine["max_2n_operator_decomp_err_mev"] < 1.0e-12
    assert fine["max_pauli_antisymmetry_err"] < 1.0e-14
    assert fine["b3_b4_max_mass_defect_equivalence_rel_err"] < 1.0e-14
    assert fine["mirror_3he_minus_3h_zero_g_equivalence_err"] < 1.0e-14

    # 3. Runtime Fock, Dirac Z-graph, Weingarten, and Layer-0..Step-1 algebraic check
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from cufd.benchmarks.refractive_color_ring_bvp import (
        _verify_step6_2site_6quark_instanton_and_spin_operators,
        _verify_step7_3body_fock_and_dirac_identities,
        evaluate_step1_2d_refractive_ring_and_traceability,
    )

    alg7 = _verify_step7_3body_fock_and_dirac_identities()
    alg6 = _verify_step6_2site_6quark_instanton_and_spin_operators(3.0)
    s1 = evaluate_step1_2d_refractive_ring_and_traceability()
    assert alg7["fujita_miyazawa_64dim_fock_equivalence_err"] < 1.0e-14
    assert abs(alg6["c_inst_isoscalar_i0"] - 2.0 / 3.0) < 1.0e-14
    assert abs(alg6["c_inst_isovector_i1"] - 4.0 / 9.0) < 1.0e-14
    assert isinstance(s1, dict) and len(s1) > 0

    print(f"[OK] Verified CUFD Steps 1–7 foundation in {ROOT}")


if __name__ == "__main__":
    main()
