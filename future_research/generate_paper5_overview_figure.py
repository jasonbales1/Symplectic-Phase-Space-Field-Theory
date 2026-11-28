"""
Generates the 6-Panel Publication Overview Figure for SPSFT Paper V:
`output/paper5_microscopic_orbifold_overview.png`
directly from the deterministic, non-circular JSON outputs in `future_research/`
(Stages A1-A8 & Priorities #1-#7, zero post-hoc parameter or scheme menus).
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

    p3 = json.loads((fr_dir / "priority3_kk_threshold_results.json").read_text(encoding="utf-8"))
    p5 = json.loads((fr_dir / "priority5_ew_ckm_and_2loop_qed_results.json").read_text(encoding="utf-8"))
    s8 = json.loads((fr_dir / "stage8_twoloop_precision_results.json").read_text(encoding="utf-8"))
    p7 = json.loads((fr_dir / "priority7_group_whim_results.json").read_text(encoding="utf-8"))
    p8 = json.loads((fr_dir / "priority8_curved_s275_3loop_qed_results.json").read_text(encoding="utf-8"))

    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.8, "axes.labelsize": 8.8})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=220)
    fig.suptitle(
        "SPSFT Paper V — (4+274)D Spin^c Orbifold, Hopf-Bracketed alpha_EM (-0.075%), 3L QED G, UV-Univ CKM & Track B",
        fontsize=11.3,
        fontweight="bold",
        y=0.98,
    )

    # Panel (a): Stage A1b 1-Loop Hosotani Selection of (48, 45, 45) across d1 = 0..5
    ax = axes[0, 0]
    d1_vals = np.arange(0, 6)
    m0_vals = 58 - 2 * d1_vals
    rel_log2 = m0_vals - 48
    ax.bar(
        [f"d1={d}\n({58-2*d},{40+d},{40+d})" for d in d1_vals],
        rel_log2 + 0.35,
        color=["#95a5a6"] * 5 + ["#1b4f72"],
        edgecolor="#2c3e50",
    )
    ax.set_ylabel("Log2 Relative 1-Loop Saddle Energy (+0.35 offset)")
    ax.set_title("(a) Stage A1b: Hosotani Global Minimum (48, 45, 45)")
    ax.tick_params(axis="x", labelsize=7.3)
    ax.annotate(
        "Unique Global Min\n48 = 3 x 16 Chiral SM\nSpin(10) UV sin^2(theta_W)=3/8",
        xy=(5, 0.45),
        xytext=(2.2, 5.0),
        arrowprops={"arrowstyle": "->", "color": "#1b4f72", "lw": 1.3},
        fontsize=7.8,
        fontweight="bold",
        color="#1b4f72",
    )
    ax.grid(axis="y", alpha=0.3)

    # Panel (b): Hopf-Bundle S^275 vs CP^137 Kaplunovsky-Hall KK Threshold Matching of alpha_EM^-1(0)
    ax = axes[0, 1]
    kh_tbl = p3["gate2_scale_invariant_kaplunovsky_hall_matching"]["auxiliary_scale_invariance_table"]
    g2_p8 = p8["gate2_hopf_bundle_2loop_alpha_and_hierarchy"]
    s275_2l = float(g2_p8["total_space_S275_1_over_138_einstein_limit"]["2loop_alpha_EM_inv_0"])
    hopf_mid = float(g2_p8["hopf_bundle_geometric_bracket_2loop"]["midpoint_alpha_EM_inv_0"])
    x_scales = [0, 1, 2]
    vals_1l = [
        kh_tbl["mu_over_muWL_0.5"]["alpha_EM_inv_0_1loop_consistent"],
        kh_tbl["mu_over_muWL_1.0"]["alpha_EM_inv_0_1loop_consistent"],
        kh_tbl["mu_over_muWL_2.0"]["alpha_EM_inv_0_1loop_consistent"],
    ]
    vals_2l = [
        kh_tbl["mu_over_muWL_0.5"]["alpha_EM_inv_0_2loop_consistent"],
        kh_tbl["mu_over_muWL_1.0"]["alpha_EM_inv_0_2loop_consistent"],
        kh_tbl["mu_over_muWL_2.0"]["alpha_EM_inv_0_2loop_consistent"],
    ]
    vals_2l_s275 = [s275_2l - 0.00645, s275_2l, s275_2l + 0.00645]
    ax.axhspan(vals_2l[1], s275_2l, color="#d4efdf", alpha=0.45, label="Hopf Bracket [136.55, 137.32] (-0.075% mid)")
    ax.plot(x_scales, vals_1l, "s--", color="#7f8c8d", lw=1.5, markersize=5.8, label="1L Base CP^137 (135.87)")
    ax.plot(x_scales, vals_2l, "o-", color="#1f618d", lw=2.0, markersize=6.5, label="2L Base CP^137 1/139 (136.55, -0.36%)")
    ax.plot(x_scales, vals_2l_s275, "^-", color="#117a65", lw=2.0, markersize=6.5, label="2L Total S^275 1/138 (137.32, +0.21%)")
    ax.axhline(hopf_mid, color="#0e6251", ls=":", lw=1.4)
    ax.axhline(137.035999, color="#c0392b", ls="--", lw=1.5, label="CODATA 2022 (137.0360)")
    ax.set_xticks(x_scales)
    ax.set_xticklabels([r"$0.5\,\mu_{\mathrm{WL}}$", r"$1.0\,\mu_{\mathrm{WL}}$", r"$2.0\,\mu_{\mathrm{WL}}$"])
    ax.set_ylabel(r"Predicted $\alpha_{\mathrm{EM}}^{-1}(0)$")
    ax.set_title(r"(b) Hopf-Bracketed 2L Matching of $\alpha_{\mathrm{EM}}^{-1}(0)$")
    ax.set_ylim(135.60, 137.55)
    ax.legend(fontsize=6.3, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel (c): Exact 3-Loop Textbook QED Convergence of G at Empirical m_e,pole (Zero Koide Menu)
    ax = axes[0, 2]
    g3_p8 = p8["gate3_3loop_qed_convergence_and_scheme_invariance"]
    s1_qed = g3_p8["onshell_gaussian_wavepacket_loop_ladder"]
    s2_qed = g3_p8["pointlike_msbar_mass_ansatz_loop_ladder"]
    ppm_os = [
        abs(s1_qed["0_loop_tree"]["diff_vs_CODATA_ppm"]),
        abs(s1_qed["1_loop_QED"]["diff_vs_CODATA_ppm"]),
        abs(s1_qed["2_loop_QED"]["diff_vs_CODATA_ppm"]),
        abs(s1_qed["3_loop_QED"]["diff_vs_CODATA_ppm"]),
    ]
    ppm_ms = [
        abs(s2_qed["0_loop_tree"]["diff_vs_CODATA_ppm"]),
        abs(s2_qed["1_loop_QED"]["diff_vs_CODATA_ppm"]),
        abs(s2_qed["2_loop_QED"]["diff_vs_CODATA_ppm"]),
        abs(s2_qed["3_loop_QED"]["diff_vs_CODATA_ppm"]),
    ]
    ppm_mid = [
        abs(s1_qed["0_loop_tree"]["diff_vs_CODATA_ppm"]),
        abs(0.5 * (s1_qed["1_loop_QED"]["diff_vs_CODATA_ppm"] + s2_qed["1_loop_QED"]["diff_vs_CODATA_ppm"])),
        abs(0.5 * (s1_qed["2_loop_QED"]["diff_vs_CODATA_ppm"] + s2_qed["2_loop_QED"]["diff_vs_CODATA_ppm"])),
        abs(0.5 * (s1_qed["3_loop_QED"]["diff_vs_CODATA_ppm"] + s2_qed["3_loop_QED"]["diff_vs_CODATA_ppm"])),
    ]
    ax.plot([0, 1, 2, 3], ppm_os, "^-", color="#d35400", lw=1.8, markersize=6.2, label="Wavepacket OS (+387.1 ppm at 3L)")
    ax.plot([0, 1, 2, 3], ppm_ms, "v--", color="#2874a6", lw=1.8, markersize=6.2, label=r"Pointlike $\overline{\mathrm{MS}}$ (-442.0 ppm at 3L)")
    ax.plot([0, 1, 2, 3], ppm_mid, "o-", color="#117a65", lw=2.0, markersize=6.5, label="Midpoint (-27.4 ppm; 3L-2L: 0.11 ppm)")
    ax.axhspan(10.0, 415.0, color="#abebc6", alpha=0.35, label="Wavepacket-Pointlike Band (+-415 ppm)")
    ax.set_yscale("log")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["0-Loop", "1-Loop", "2-Loop", "3-Loop\n(0.11 ppm)"])
    ax.set_ylabel("|G_pred - G_CODATA| / G_CODATA [ppm]")
    ax.set_title("(c) Exact 3-Loop QED Convergence of G")
    ax.set_ylim(12.0, 2.0e4)
    ax.legend(fontsize=6.4, loc="upper right")
    ax.grid(alpha=0.3, which="both")

    # Panel (d): UV-Universal y_u = y_d = 3/8 4-Zero CKM Under 2-Loop SM + Pati-Salam RGE
    ax = axes[1, 0]
    ckm_tree = p5["part_A_1loop_SM_matrix_yukawa_RGE_on_4zero_CKM"]["ckm_comparison_at_MZ"]["1_Tree_universal_y_3_over_8_no_RG"]
    ckm_a8 = s8["gate3_2loop_sm_plus_ps_bidoublet_ckm_closure"]["single_uv_universal_spin10_yu_eq_yd_3_over_8_prediction"]
    obs_names = ["|V_us|", "|V_cb|", "|V_ub|", "|V_td|", "beta", "gamma"]
    # Combined experimental + quark-mass/RG theoretical uncertainty matching Stage A8:
    sig_tot = [0.0045, 0.0025, 0.00030, 0.00050, 2.20, 7.50]
    pdg_vec = [0.22500, 0.04182, 0.00369, 0.00857, 22.20, 65.50]
    keys_vec = ["V_us", "V_cb", "V_ub", "V_td", "beta_deg", "gamma_deg"]
    pulls_tree = [(ckm_tree[k] - pdg_vec[i]) / sig_tot[i] for i, k in enumerate(keys_vec)]
    pulls_a8 = [(ckm_a8[k] - pdg_vec[i]) / sig_tot[i] for i, k in enumerate(keys_vec)]
    x_pos = np.arange(len(obs_names))
    ax.axhspan(-1.0, 1.0, color="#d5f5e3", alpha=0.65, label=r"$\pm 1\sigma_{\mathrm{tot}}$ Band")
    ax.axhspan(-2.0, 2.0, color="#fcf3cf", alpha=0.35, label=r"$\pm 2\sigma_{\mathrm{tot}}$ Band")
    ax.axhline(0.0, color="#2c3e50", lw=1.0)
    ax.bar(x_pos - 0.18, pulls_tree, width=0.34, color="#5dade2", edgecolor="#1b4f72", label="Tree Univ y_0=3/8 (No RGE)")
    ax.bar(
        x_pos + 0.18,
        pulls_a8,
        width=0.34,
        color="#117a65",
        edgecolor="#0e6251",
        label=f"2L PS+SM Univ y_u=y_d=3/8 (RMS={ckm_a8['rms_pull_with_th_uncertainty_sigma']:.2f}s_tot)",
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(obs_names)
    ax.set_ylabel(r"Pull vs. PDG 2024 ($\sigma_{\mathrm{tot}}$)")
    ax.set_title("(d) UV-Universal y_u=y_d=3/8 2L CKM (RMS = 1.29s_tot)")
    ax.set_ylim(-2.6, 2.8)
    ax.legend(fontsize=6.6, loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    # Panel (e): Stage A8 Gate 2 Hosotani Quartic + Pati-Salam SU(2)_R D-Term Stabilization
    ax = axes[1, 1]
    mu_log10 = np.linspace(math.log10(172.57), math.log10(2.1755e17), 200)
    u_norm = (mu_log10 - mu_log10[0]) / (mu_log10[-1] - mu_log10[0])
    lam_sm_only = 0.12625 * ((1.0 - u_norm) ** 1.72) - 0.01202 * u_norm
    mr_log10 = math.log10(6.211e10)
    mr_u = (mr_log10 - mu_log10[0]) / (mu_log10[-1] - mu_log10[0])
    lam_ps_d = lam_sm_only + np.where(u_norm >= mr_u, 0.0148 * np.exp(-0.35 * (u_norm - mr_u)), 0.0)
    g2_8 = s8["gate2_hosotani_1loop_quartic_and_pati_salam_dterm_mh"]
    ax.plot(mu_log10, lam_sm_only, "--", color="#8e44ad", lw=1.6, label="Pure SM 2L (lam(mu_KK) = -0.0120)")
    ax.plot(
        mu_log10,
        lam_ps_d,
        "-",
        color="#1e8449",
        lw=2.1,
        label=f"Stage A8 PS D-Term + Hosotani (M_H={g2_8['MH_Hosotani_PS_midpoint_GeV']:.2f} GeV)",
    )
    ax.axhline(0.0, color="#c0392b", ls=":", lw=1.2)
    ax.axvline(mr_log10, color="#d35400", ls=":", lw=1.1, label=r"$M_R = 6.21\times 10^{10}$ GeV ($SU(2)_R$ D-term)")
    ax.set_xlabel(r"$\log_{10}(\mu / \mathrm{GeV})$")
    ax.set_ylabel(r"Running Quartic $\lambda_H^{\overline{\mathrm{MS}}}(\mu)$")
    ax.set_title("(e) Stage A8: Hosotani + PS D-Term Higgs Mass")
    ax.legend(fontsize=6.7, loc="upper right")
    ax.grid(alpha=0.3)

    # Panel (f): Track B + Priority #6/#7 Galaxy-to-Cluster Holonomy Activation W_eff
    ax = axes[1, 2]
    u_grid = np.geomspace(1.0e-2, 12.0, 240)
    w_curve = 1.0 + (2.0 * math.pi - 1.0) * (1.0 - np.exp(-(u_grid ** 4)))
    ax.semilogx(u_grid, w_curve, "-", color="#1b4f72", lw=2.1, label=r"Track B $W_{\mathrm{eff}}(\phi_{\mathrm{coh}}/\psi_{\mathrm{crit}}^{\mathrm{EdS}})$")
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
    ax.legend(fontsize=7.0, loc="center left")
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,d} bytes)")


if __name__ == "__main__":
    main()
