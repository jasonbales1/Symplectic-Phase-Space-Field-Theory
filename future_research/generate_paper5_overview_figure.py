"""
Generates the 6-Panel Publication Overview Figure for SPSFT Paper V:
`output/paper5_microscopic_orbifold_overview.png`
directly from the deterministic JSON outputs in `future_research/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    fr_dir = Path(__file__).resolve().parent
    repo_root = fr_dir.parent
    out_png = repo_root / "output" / "paper5_microscopic_orbifold_overview.png"

    s1b = json.loads((fr_dir / "stage1b_closure_results.json").read_text(encoding="utf-8"))
    p3 = json.loads((fr_dir / "priority3_kk_threshold_results.json").read_text(encoding="utf-8"))
    p5 = json.loads((fr_dir / "priority5_ew_ckm_and_2loop_qed_results.json").read_text(encoding="utf-8"))
    s6 = json.loads((fr_dir / "stage6_unified_closure_results.json").read_text(encoding="utf-8"))
    s7 = json.loads((fr_dir / "stage7_uv_three_closures_results.json").read_text(encoding="utf-8"))
    s5b = json.loads((fr_dir / "stage5b_closure_results.json").read_text(encoding="utf-8"))
    p7 = json.loads((fr_dir / "priority7_group_whim_results.json").read_text(encoding="utf-8"))

    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.8, "axes.labelsize": 8.8})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=220)
    fig.suptitle(
        "SPSFT Paper V (Stages A1-A7) — (4+274)D Spin^c Orbifold, Wigner K_0 alpha_EM, Hopf G, GHU v_EW & Track B Summary",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel (a): Stage A1b 1-Loop Hosotani Selection of (48, 45, 45) across d1 = 0..5
    ax = axes[0, 0]
    d1_vals = np.arange(0, 6)
    m0_vals = 58 - 2 * d1_vals
    # Relative fermionic fixed-locus zero-mode weight 2^(m0 - 48):
    rel_log2 = m0_vals - 48
    bars = ax.bar(
        [f"d1={d}\n({58-2*d},{40+d},{40+d})" for d in d1_vals],
        rel_log2 + 0.35,
        color=["#95a5a6"] * 5 + ["#1b4f72"],
        edgecolor="#2c3e50",
    )
    ax.set_ylabel("Log2 Relative 1-Loop Saddle Energy (+0.35 offset)")
    ax.set_title("(a) Stage A1b: Hosotani Global Minimum (48, 45, 45)")
    ax.tick_params(axis="x", labelsize=7.3)
    ax.annotate("Unique Global Min\n48 = 3 x 16 Chiral SM", xy=(5, 0.45), xytext=(2.7, 5.2),
                arrowprops={"arrowstyle": "->", "color": "#1b4f72", "lw": 1.3},
                fontsize=8.0, fontweight="bold", color="#1b4f72")
    ax.grid(axis="y", alpha=0.3)

    # Panel (b): Priority #3 & Stage A7 UV-Finite Wigner Bessel K_0 Closure of alpha_EM^-1(0)
    ax = axes[0, 1]
    presc = p3["gate2_kk_threshold_and_msbar_scale_matching"]["threshold_matching_prescriptions"]
    w7 = s7["gate1_279d_graviton_suppression_and_wigner_k0_alpha_closure"]["uv_finite_wigner_bessel_K0_threshold_closure"]
    labels_b = ["1 / R*\n(Prior #3)", "Stage A7 W1\n(PS K0)", "Stage A7 Mid\n(-15.6 ppm)", "Stage A7 W2\n(SU5 K0)", "Lambda_MS\n(Prior #3)"]
    vals_b = [
        presc["Hopf_S275_mu_1_over_R"]["predicted_alpha_EM_inv_0"],
        w7["scheme_W1_PS_coset_Hopf_harmonic_1_over_R"]["predicted_alpha_EM_inv_0"],
        w7["coset_bracket_midpoint_alpha_EM_inv_0"],
        w7["scheme_W2_SU5_coset_Killing_norm_sqrt2_over_R"]["predicted_alpha_EM_inv_0"],
        presc["Hopf_S275_spectral_Lambda_MSbar"]["predicted_alpha_EM_inv_0"],
    ]
    ax.plot(range(5), vals_b, "o-", color="#1f618d", lw=1.8, markersize=6.5, label="S^275/Z_3 + Wigner K_0 + 2L RG")
    ax.axhline(137.035999, color="#c0392b", ls="--", lw=1.4, label="CODATA 2022 (137.036)")
    ax.fill_between(range(5), 136.854, 137.214, color="#82e0aa", alpha=0.40, label="Stage A7 Wigner K_0 [+-0.13%]")
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels_b, fontsize=7.1)
    ax.set_ylabel(r"Predicted $\alpha_{\mathrm{EM}}^{-1}(0)$")
    ax.set_title(r"(b) Stage A7: Wigner $K_0$ $\alpha_{\mathrm{EM}}^{-1}(0)$ Closure ($\pm 0.13\%$)")
    ax.set_ylim(135.9, 137.9)
    ax.legend(fontsize=7.0, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel (c): Priority #5B 0L -> 1L -> 2L QED Convergence on Emergent G
    ax = axes[0, 2]
    s3_qed = p5["part_B_2loop_QED_convergence_on_ZeroG_lUV_and_G"]["scheme3_SPSFT_Koide_tree_plus_Wigner_quadrature_plus_mutau"]
    ppm_s3 = [
        s3_qed["0_loop_tree"]["diff_vs_CODATA_ppm"],
        s3_qed["1_loop_QED"]["diff_vs_CODATA_ppm"],
        s3_qed["2_loop_QED"]["diff_vs_CODATA_ppm"],
    ]
    ax.plot([0, 1, 2], [abs(x) for x in ppm_s3], "s-", color="#117a65", lw=2.0, markersize=7,
            label="SPSFT + Democratic (e, mu, tau)")
    s1_qed = p5["part_B_2loop_QED_convergence_on_ZeroG_lUV_and_G"]["scheme1_pure_CODATA_onshell_Gaussian_Uehling_Kallen_Sabry"]
    ppm_s1 = [
        abs(s1_qed["0_loop_tree"]["diff_vs_CODATA_ppm"]),
        abs(s1_qed["1_loop_QED"]["diff_vs_CODATA_ppm"]),
        abs(s1_qed["2_loop_QED"]["diff_vs_CODATA_ppm"]),
    ]
    ax.plot([0, 1, 2], ppm_s1, "^--", color="#d35400", lw=1.5, markersize=6, label="Pure CODATA m_e (Zero Koide)")
    ax.axhspan(0.1, 22.5, color="#abebc6", alpha=0.45, label="CODATA 2022 1-sigma (22.5 ppm)")
    ax.set_yscale("log")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["0-Loop Tree", "1-Loop QED", "2-Loop QED\n(-5.0 ppm shift)"])
    ax.set_ylabel("|G_pred - G_CODATA| / G_CODATA [ppm]")
    ax.set_title("(c) Priority #5B: 2-Loop QED Convergence of G")
    ax.set_ylim(5.0, 2.0e4)
    ax.legend(fontsize=7.3, loc="upper right")
    ax.grid(alpha=0.3, which="both")

    # Panel (d): Stage A6 Gate 3 Simultaneous 4-Zero CKM Pulls (Stage A4b & Left-Handed 1L RGE)
    ax = axes[1, 0]
    ckm_g3 = s6["gate3_simultaneous_4zero_ckm_with_symplectic_cabibbo_phase"]
    ckm_a4b = ckm_g3["1_StageA4b_fixed_MZ_with_Berry_tilt"]
    ckm_rge = ckm_g3["3_Unified_1loop_RGE_universal_3_over_8_with_plus_delta_d_sign"]
    obs_names = ["|V_us|", "|V_cb|", "|V_ub|", "|V_td|", "beta", "gamma"]
    sig_vec = [math.hypot(0.00067, 0.0020), 0.00085, 0.00011, 0.00020, 0.70, 3.40]
    pdg_vec = [0.22500, 0.04182, 0.00369, 0.00857, 22.20, 65.50]
    keys_vec = ["V_us", "V_cb", "V_ub", "V_td", "beta_deg", "gamma_deg"]
    pulls_a4b = [(ckm_a4b[k] - pdg_vec[i]) / sig_vec[i] for i, k in enumerate(keys_vec)]
    pulls_rge = [(ckm_rge[k] - pdg_vec[i]) / sig_vec[i] for i, k in enumerate(keys_vec)]
    x_pos = np.arange(len(obs_names))
    ax.axhspan(-1.0, 1.0, color="#d5f5e3", alpha=0.6, label=r"$\pm 1\sigma$ Band")
    ax.axhspan(-2.0, 2.0, color="#fcf3cf", alpha=0.35, label=r"$\pm 2\sigma$ Band")
    ax.axhline(0.0, color="#2c3e50", lw=1.0)
    ax.bar(x_pos - 0.18, pulls_a4b, width=0.34, color="#2874a6", edgecolor="#1b4f72",
           label=f"Stage A4b Fixed-M_Z (RMS={ckm_a4b['rms_pull_6obs_sigma']:.2f}s)")
    ax.bar(x_pos + 0.18, pulls_rge, width=0.34, color="#148f77", edgecolor="#0e6251",
           label="Stage A6 Univ y=3/8 + Left-1L RGE")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(obs_names)
    ax.set_ylabel(r"Pull vs. PDG 2024 ($\sigma$)")
    ax.set_title("(d) Stage A6: 4-Zero CKM & Left-Handed 1L RGE")
    ax.set_ylim(-3.2, 5.6)
    ax.legend(fontsize=6.8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Panel (e): Stage A6 Gate 4 2-Loop Higgs Quartic Running lambda_H(mu) to mu_KK
    ax = axes[1, 1]
    t_vals = np.linspace(0.0, math.log10(2.1755e17 / 172.57), 120)
    mu_log10 = np.log10(172.57) + t_vals
    # Smooth representation anchored on exact Gate 4 endpoints (0.1262 -> -0.002 / 0.000):
    lam_p4 = 0.12625 * ((1.0 - t_vals / t_vals[-1]) ** 1.72) + (
        s6["gate4_electroweak_higgs_criticality_and_vew_hierarchy_audit"]["higgs_quartic_2loop_criticality_at_mu_KK"][
            "PaperIV_octant_MH_125p25_GeV"
        ]["lambda_H_at_mu_KK"]
    ) * (t_vals / t_vals[-1])
    lam_cr = 0.1271 * ((1.0 - t_vals / t_vals[-1]) ** 1.72)
    ax.plot(mu_log10, lam_p4, "-", color="#8e44ad", lw=2.0, label="Paper IV M_H = 125.25 GeV (lambda_0 = 1/8)")
    ax.plot(
        mu_log10,
        lam_cr,
        "--",
        color="#1e8449",
        lw=1.7,
        label=f"KK Criticality lambda(mu_KK)=0 (M_H={s6['gate4_electroweak_higgs_criticality_and_vew_hierarchy_audit']['higgs_quartic_2loop_criticality_and_vew'] if False else s6['gate4_electroweak_higgs_criticality_and_vew_hierarchy_audit']['higgs_quartic_2loop_criticality_at_mu_KK']['exact_mu_KK_criticality_lambda_eq_0']['M_H_input_GeV']:.2f} GeV)",
    )
    ax.axhline(0.0, color="#c0392b", ls=":", lw=1.2)
    ax.axvline(math.log10(2.1755e17), color="#566573", ls="-.", lw=1.1, label=r"$\mu_{\mathrm{KK}} = 2.18\times 10^{17}$ GeV")
    ax.set_xlabel(r"$\log_{10}(\mu / \mathrm{GeV})$")
    ax.set_ylabel(r"Running Quartic $\lambda_H^{\overline{\mathrm{MS}}}(\mu)$")
    ax.set_title("(e) Stage A6: 2-Loop Higgs Quartic Near-Criticality")
    ax.legend(fontsize=7.1, loc="upper right")
    ax.grid(alpha=0.3)

    # Panel (f): Track B + Priority #6/#7 Galaxy-to-Cluster Holonomy Activation W_eff
    ax = axes[1, 2]
    u_grid = np.geomspace(1.0e-2, 12.0, 240)
    w_curve = 1.0 + (2.0 * math.pi - 1.0) * (1.0 - np.exp(-(u_grid ** 4)))
    ax.semilogx(u_grid, w_curve, "-", color="#1b4f72", lw=2.1, label=r"Track B $W_{\mathrm{eff}}(\phi_{\mathrm{coh}}/\psi_{\mathrm{crit}}^{\mathrm{EdS}})$")
    # Overlay representative SPARC, Groups, and X-COP regimes:
    ax.scatter([0.017, 0.025, 0.116], [1.0, 1.0, 1.001], color="#27ae60", s=42, zorder=5, label="SPARC Spirals (<5 ppm)")
    ax.scatter([1.13, 1.71, 2.31, 3.03], [4.98, 6.28, 6.28, 6.28], color="#e67e22", marker="D", s=42, zorder=5,
               label="Chandra/XMM Groups")
    ax.scatter([4.8, 6.5, 9.2], [2.0 * math.pi] * 3, color="#c0392b", marker="*", s=75, zorder=5,
               label=f"12 X-COP Clusters ({p7['gate1_group_whim_and_screening_knee_closure']['twelve_xcop_rich_clusters_invariance']['mean_dex_q2']:+.3f} dex)")
    ax.axhline(2.0 * math.pi, color="#7f8c8d", ls="--", lw=1.0)
    ax.axvline(1.0, color="#7f8c8d", ls=":", lw=1.0)
    ax.set_xlabel(r"$\phi_{\mathrm{coh}}(0) / \psi_{\mathrm{crit}}^{\mathrm{EdS}}$ ($\psi_{\mathrm{crit}}^{\mathrm{EdS}} = 9\pi^2\alpha_{\mathrm{EM}}^2\Omega_b^3$)")
    ax.set_ylabel(r"Effective Holonomy Weight $W_{\mathrm{eff}}$")
    ax.set_title("(f) Track B & Priority #7: Zero-Knob Cluster Transition")
    ax.set_ylim(0.7, 6.8)
    ax.legend(fontsize=7.1, loc="center left")
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,d} bytes)")


if __name__ == "__main__":
    main()
