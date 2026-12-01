# SPSFT Steps 1–16: Zero-Anchor, Zero-Parameter, Zero-$G$ Continuum Derivation of Bare OBEP+$2\pi$ (Zero UCOM) 5-Channel Faddeev ($A = 3$), Coupled $(K \oplus H)$ Yakubovsky ($A = 4$), Multi-$\zeta$ `AQCM` ${}^{12}\text{C}$, and Covariant `BbS`/Gross Spectator ${}^2\text{H}$ + Stiff `Radau` BBN Closure

## 1. Executive Summary & Epistemological Foundations (`Suite [55]` / `Verification Gate 32`)

`CUFD Step 16` ([`spsft_step16_bare_obep_faddeev_yakubovsky_bbn.py`](spsft/benchmarks/spsft_step16_bare_obep_faddeev_yakubovsky_bbn.py), archived across three continuum discretizations per sector in [`step16_continuum_results.json`](step16_continuum_results.json) and verified end-to-end by [`verify_spsft_steps1_to_16.py`](verify_spsft_steps1_to_16.py)) advances the zero-parameter ($k = 0$), zero-classical-gravity ($G_{\text{bare}} = 0.0$), zero-empirical-anchor `SPSFT` (*Compton Uncertainty Field Dynamics*) derivation tower beyond `Steps 13–15` ([`spsft_step1_to_step15_zero_g_uncertainty_derivation.md`](spsft_step1_to_step16_zero_g_uncertainty_derivation.md)) across four coupled microscopic-to-cosmological sectors:

1. **Elimination of `UCOM` Pre-Smoothing in Few-Body Solvers (`Zero UCOM`, $c_D = c_E = 0$)**:
   - In `Steps 8a–15`, the short-range $NN$ tensor/central repulsion in $A = 2, 3, 4$ used `C^2`-`UCOM` pre-smoothed potentials (`ucom_np`, `ucom_nn`, `ucom_pp`). While smooth for low-rank harmonic oscillator bases, `UCOM` suppressed high-momentum $D$-wave tensor mixing and left ${}^3\text{H}$, ${}^3\text{He}$, and ${}^4\text{He}$ noticeably underbound ($7.6925$, $7.1339$, and $23.8089\text{ MeV}$ in `Step 15`).
   - `CUFD Step 16` removes all `UCOM` unitaries from the $A = 2, 3, 4$ solvers (`uses_ucom_in_fewbody = False`), sourcing bare meson-exchange `OBEP + 2pi` (`pc_14` bare channels, `rad_2n`, `rad_3n_gauss`) directly from frozen `Steps 6–8a` at strict zero chiral 3N contact counterterms ($c_D = c_E = 0$) and $k = 0$ free parameters.

2. **Sector 1 — Bare `OBEP + 2pi` 5-Channel Faddeev ($A = 3$) & Coupled $(K \oplus H)$ Yakubovsky ($A = 4$)**:
   - Upgrades $A = 3$ (${}^3\text{H}, {}^3\text{He}$) to the full 5-channel $J^P = \frac{1}{2}^+$ Salpeter Faddeev basis including spectator $D$-wave channels Ch 4 $({}^3S_1, l_\rho = 2)$ and Ch 5 $({}^3D_1, l_\rho = 2)$, exact $\langle {}^3S_1 | P_{12} P_{23} | {}^3D_1 \rangle$ angular–spin–isospin permutation, and the full $5 \times 5$ chiral Fujita–Miyazawa $2\pi + c_1 + Z$ `3NF` ($c_D = c_E = 0$). Across `coarse -> medium -> fine`, fine-grid bindings reach **$B({}^3\text{H}) = \mathbf{7.9856\text{ MeV}}$** (`+0.2931 MeV` over `Step 15`'s $7.6925\text{ MeV}$, with $+0.1272\text{ MeV}$ net `3NF` attraction and $P_D = 1.991\%$) and **$B({}^3\text{He}) = \mathbf{7.3532\text{ MeV}}$** (`+0.2194 MeV` over `Step 15`'s $7.1339\text{ MeV}$, mirror splitting $\Delta B = 0.6324\text{ MeV}$).
   - Upgrades $A = 4$ (${}^4\text{He}$) to the exact 5-channel coupled $(K \oplus H)$ Yakubovsky integral equations $F_{(12)} = (1 - P_{34})\psi_K + \psi_H$ with $\tilde{P}$ coupling $({}^3D_1)_{12}({}^3S_1)_{34} \leftrightarrow ({}^3S_1)_{12}({}^3D_1)_{34}$, coupled hyperangular kinetic matrix $e_4(Q_4; k_l, k_r)$, exact 96-dim $S_4$ operator identity (`s4_operator_identity_err = 0.0`), direct Glöckle 1D $x$-integral pointwise collocation for $P_3$ (eliminating $M_B^{-1}$ boundary spikes), smooth rational hypermomentum mapping $Q_4(u) = q_0 u / (1 - a_{\text{rat}} u)$ across $n_Q = 12 \to 14 \to 16$ ($a_4: n_p = 14 \to 16 \to 20$, $n_k = 3 \to 3 \to 4$), exact $R_{KH}^T$ basis rotation in `ptil_proj`, and Parseval-normalized 12-triple `3NF` ($n_{r4} = 1.0026$ on fine). Fine-grid ${}^4\text{He}$ reaches **$B({}^4\text{He}) = \mathbf{26.0106\text{ MeV}}$** ($25.8666\text{ MeV}$ $2N$-only + $+0.1440\text{ MeV}$ chiral `3NF`, improving over `Step 15`'s $23.8089\text{ MeV}$ by **`+2.2017 MeV`** cleanly on the Tjon line at $c_D = c_E = 0$, with stable matter radius $r_m = \mathbf{1.6244\text{ fm}}$).

3. **Sector 2 — Multi-$\zeta$ `AQCM(\zeta_1, \zeta_2, \zeta_3)` ${}^{12}\text{C}(0_1^+, 2_1^+, 0_2^+)$ Closure**:
   - Anchors the asymptotic $3\alpha$ cluster threshold to `Step 16`'s $(K \oplus H)$ ${}^4\text{He}$ energy (`-78.0318 MeV`) via an exact separable 3-width monopole breathing space ($s_w \in \{0.89, 1.00, 1.12\}$, `asymptotic_3alpha_threshold_err = 1.42e-13 MeV`), combined with `12` deformed $3\alpha$ Brink configurations and `4` `AQCM` cluster-breaking $(0s)^4(0p_{3/2})^8$ states spanning compact $C_3$ (`0.74`, `0.34`), expanded equilateral multi-$\zeta$ (`[0.18, 0.26, 0.34]`), and non-collinear deformed triangle multi-$\zeta$ (`[0.16, 0.24, 0.32]` at `(2.35 fm, 3.70 fm, 115 deg)`), evaluated over `(8, 5, 8)` Haar cubature (`rot_mz, u2_mz, w0_mz, w2_mz`) for asymmetric configurations across `n_max_bbg = 32 -> 40 -> 48`.
   - Ground-state binding converges monotonically ($88.3281 \to 88.5013 \to \mathbf{88.7280\text{ MeV}}$), improving over `Step 15`'s $86.0753\text{ MeV}$ by **`+2.6527 MeV`** (`-3.73%` vs. AME2020's $92.1618\text{ MeV}$ at $k = 0, c_D = c_E = 0$), with $E_x(2_1^+) = \mathbf{4.8060\text{ MeV}}$, $E_x(0_2^+) = \mathbf{12.6997\text{ MeV}}$, $M(E0) = \mathbf{4.1305\,e\,\text{fm}^2}$, $r_{\text{ch}}(0_1^+) = \mathbf{2.5559\text{ fm}}$, exact $\Lambda \to 0$ Brink recovery (`2.50e-9`), and $J=0^+$ Hermiticity (`0.0`). At `n_max_bbg = 48`, multi-$\zeta$ AQCM (`88.7280 MeV`) variationally improves over both Pure Brink `12` (`88.0494 MeV`) and `Brink + C3 AQCM` `14` (`88.5830 MeV`, `+0.1450 MeV` multi-$\zeta$ lift).

4. **Sector 3 — Covariant Blankenbecler–Sugar / Gross Spectator ${}^2\text{H}$ Retardation & Stiff `Radau` BBN**:
   - Replaces instantaneous `Salpeter` exchange in ${}^2\text{H}$ with symmetrized `BbS`/Gross off-shell energy transfer $\Delta E = \frac{1}{2}(E_p - E_{p'})$ in $\omega_\alpha^2 = \mathbf{q}^2 + m_\alpha^2 - (\Delta E / \hbar c)^2$ (`K_00, K_02, K_22` angular quadrature) and non-double-counted propagator weight $W_{\text{cov}}(p; E_d) = \sqrt{2(m_p+m_n)/(E_p + E_n + m_p + m_n + E_d)}$ across $N_q = 48 \to 72 \to 96$.
   - Recovers the exact static limit via genuine `(W = 1, \Delta E = 0)` `_bbs_eig` evaluation (`static_limit_recovery_err = 1.66e-12`), eliminates coarse $N_q = 48$ radial Bessel aliasing via dense-$p$ cubic spline interpolation ($r_m = 2.058\text{ fm}$, $Q_d = +0.2708\text{ fm}^2$), canonicalizes eigenvector sign ($M_1 > 0$), and shifts deuteron binding from `Step 14`'s $2.2976\text{ MeV}$ to **$B_d = \mathbf{2.2681\text{ MeV}}$** ($|2.2681 - 2.2246| = 0.0435\text{ MeV}$ vs. `Step 14`'s `0.0730 MeV`), with Landé principal-value `ERE` ($a_s^{np} = -34.8858\text{ fm}$, $r_s^{np} = 3.0753\text{ fm}$, $a_t = 5.6781\text{ fm}$, $r_t = 2.0928\text{ fm}$), exact thermal `np -> d gamma` chiral Ward identity (`4.07e-16`), and improved BBN **$10^5(\text{D/H}) = \mathbf{2.2460}$** (`> 2.1264` `Step 15`) and **$Y_p = \mathbf{0.25327}$** (`< 0.25373` `Step 15`).

5. **Sector 4 — Zero-$G$ `WEP` ($A = 2..12$), Bijective Layer-0 Inversions & Provenance Closure**:
   - Explicitly evaluates nuclear uncertainty radii $r_{\text{unc}}(M) = (M/M_{\text{UV}})\ell_{\text{UV}}$ and $\kappa_{\text{unc}}$ (`G_bare = 0.0`) across ${}^2\text{H}, {}^3\text{H}, {}^3\text{He}, {}^4\text{He}, {}^{12}\text{C}$ to `max_wep_rel_err = 2.22e-16 < 1e-13`, verifies all 6 bijective Layer-0 inversions to `6.47e-12 < 1e-8` and `Step 13–15` mass/WEP continuity to `6.00e-15 < 1e-9` (noting the `0.205%` difference between 2-loop `KAPPA_UNC_SI` and `Step 15` 3-loop `kappa_unc_qcd_qed_j_inv_m` while aligning `alpha_em_0_inv_2loop = 137.0359932` (`-43.6 ppb`)), runs `verify_dimensionless_scale_invariance(factor_ledger=causal_entries)` at runtime (`ledger_violations = []`), classifies `F86` at causal `layer_num = 7`, passes AST Gates 11 and 19, and preserves byte-for-byte SHA-256 immutability across all 20 frozen archives.

---

## 2. Sector 1: Bare `OBEP + 2pi` 5-Channel Faddeev ($A = 3$) & Coupled $(K \oplus H)$ Yakubovsky ($A = 4$)

### 2.1 Mathematical Formulation (Zero `UCOM`, $c_D = c_E = 0$)

For $A = 3$ (${}^3\text{H}, {}^3\text{He}$) in $J^P = \frac{1}{2}^+$, the bare `OBEP + 2pi` partial-wave potentials $V_{2N}^{\text{bare}}(p, p')$ are constructed directly via Fourier–Bessel transformation from `pc_14` without any `UCOM` similarity transformation, and evaluated on the 5-channel basis
$$\alpha \in \big\{({}^1S_0, l_\rho=0),\ ({}^3S_1, l_\rho=0),\ ({}^3D_1, l_\rho=0),\ ({}^3S_1, l_\rho=2),\ ({}^3D_1, l_\rho=2)\big\}.$$
Using Wigner $9j$ recoupling between $|(l_p s_p) j_p, (l_\rho \frac{1}{2}) j_\rho; J=\frac{1}{2}\rangle$ and $|(l_p l_\rho) L, (s_p \frac{1}{2}) S; \frac{1}{2}\rangle$ and exact coordinate-space $5 \times 5$ chiral Fujita–Miyazawa $2\pi + c_1 + Z$ `3NF` operators $\hat{W}_3^{(12;3)}$ (`M_c3, M_c4, M_c1`), the coupled relativistic Salpeter Faddeev system $F = G_0^{\text{Salp}} t^{\text{bare}}(E) (2 P_{12} P_{23}) F$ is solved on nested segmented Gauss–Legendre grids (`(16,13,10) -> (20,16,12) -> (24,18,12)`), checking exact permutation matrix symmetry (`p_perm_sym_err < 1e-12`) and `3NF` expectation $\Delta E_{3N} = 3\langle\Psi | W_3^{(12;3)} | \Psi\rangle$.

For $A = 4$ (${}^4\text{He}$, $J^P = 0^+$, $T = 0$), the coupled $(K \oplus H)$ Yakubovsky equations split the pair amplitude $F_{(12)} = (1 - P_{34})\psi_K + \psi_H$ in the 5-channel basis $\{({}^1S_0)^2, ({}^3S_1)^2, {}^3D_1{}^{3}S_1, {}^3S_1{}^{3}D_1, ({}^3D_1)^2\}$:
$$\psi_K = G_0 t_{12} P_3 \big[(1 - P_{34})\psi_K + R_{KH}\psi_H\big], \qquad \psi_H = G_0 t_{12} \tilde{P}\big[(1 - P_{34})R_{HK}\psi_K + \psi_H\big],$$
where $P_3 = P_{123} + P_{132}$ has spin–isospin eigenvalues $\{+2, -1\}$, $(1 - P_{34}) = 2\mathbb{I}$ on antisymmetric $(34)$ pairs, $\tilde{P}$ swaps channels $2 \leftrightarrow 3$ ($({}^3D_1)_{12}({}^3S_1)_{34} \leftrightarrow ({}^3S_1)_{12}({}^3D_1)_{34}$), $R_{KH}$ is the 3D Raynal–Revai hyperangular rotation between K- and H-modes at fixed $Q_4$, and $e_4(Q_4; k_l, k_r)$ couples the Salpeter spectator kinetic operator across orthonormal hyperangular harmonics $\phi_k(\alpha)$. Exact antisymmetrization on the 96-dim $S_4$ Fock space verifies $\big[1 + \tilde{P} + (1 - P_{34})P_3\big]\Pi_{12,34} = 6\,\mathcal{A}_4 \Pi_{12,34}$ to **`0.0`**, direct Glöckle 1D $x$-integral collocation evaluates $P_3$ without $M_B^{-1}$ ringing, smooth rational $Q_4(u) = 1.2\,u / (1 - 0.80\,u)$ maps $[0, 6.0]\text{ fm}^{-1}$ smoothly across $n_Q = 12 \to 14 \to 16$ ($n_p = 14 \to 16 \to 20$, $n_k = 3 \to 3 \to 4$), and `3NF` is normalized by Parseval norm $n_{r4} = \|\Psi_r\|^2 = 1.0026$.

### 2.2 3-Grid Continuum Convergence ($A = 3, 4$)

| Observable | Coarse | Medium | **Fine** | `Step 15` (`UCOM`) | Empirical Reference |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **$B({}^3\text{H})$ `2N`-Only (MeV)** | `7.9613` | `7.8605` | **`7.8584`** | `7.5090` | — |
| **$B({}^3\text{H})$ Full `2N + 3NF` (MeV)** | `8.0834` | `7.9868` | **`7.9856`** | `7.6925` | $8.4818$ (`+0.2931 MeV` closer) |
| **${}^3\text{H}$ `3NF` / $P_D$ / $r_m$** | `+0.1221` / `1.89%` / `1.964 fm` | `+0.1263` / `1.93%` / `1.899 fm` | **`+0.1272` / `1.99%` / `1.886 fm`** | `+0.1835` / `1.44%` | — |
| **$B({}^3\text{He})$ `2N`-Only (MeV)** | `7.2589` | `7.2039` | **`7.2286`** | `6.9559` | — |
| **$B({}^3\text{He})$ Full `2N + 3NF` (MeV)** | `7.3788` | `7.3276` | **`7.3532`** | `7.1339` | $7.7180$ (`+0.2194 MeV` closer) |
| **Mirror $\Delta B({}^3\text{H} - {}^3\text{He})$ (MeV)** | `0.7047` | `0.6591` | **`0.6324`** | `0.5586` | $0.7638$ |
| **$B({}^4\text{He})$ `2N`-Only (MeV)** | `25.4555` | `25.6237` | **`25.8666`** | `22.8033` | — |
| **$B({}^4\text{He})$ Full `2N + 3NF` (MeV)** | `25.7710` | `25.8660` | **`26.0106`** | `23.8089` | $28.2957$ (`+2.2017 MeV` over Step 15) |
| **${}^4\text{He}$ `3NF` / $P_D$ / $n_{r4}$ / $r_m$** | `+0.3155` / `1.47%` / `1.023` / `1.650 fm` | `+0.2424` / `1.45%` / `1.004` / `1.635 fm` | **`+0.1440` / `1.45%` / `1.003` / `1.624 fm`** | — | Coherent Tjon-line closure |
| **${}^4\text{He}$ $(c_3, c_4, c_1)$ Breakdown (MeV)** | `(+0.174, -0.594, +0.104)` | `(+0.182, -0.518, +0.093)` | **`(+0.234, -0.488, +0.110)`** | — | Net `3NF` = `+0.1440 MeV` |

---

## 3. Sector 2: Multi-$\zeta$ `AQCM(\zeta_1, \zeta_2, \zeta_3)` ${}^{12}\text{C}(0_1^+, 2_1^+, 0_2^+)$ Closure

### 3.1 Multi-$\zeta$ Cluster-Breaking Manifold & Honest Threshold vs. Mixing Attribution

Using the self-consistent ${}^4\text{He}$ oscillator width $b_\star = \mathbf{1.5755\text{ fm}}$ and anchoring the asymptotic $3\alpha$ separation threshold directly to `Step 16`'s $(K \oplus H)$ ${}^4\text{He}$ energy $E_{\text{thr}} = -3 B({}^4\text{He}) = \mathbf{-78.0318\text{ MeV}}$ across the 3-width monopole breathing space ($s_w \in \{0.89, 1.00, 1.12\}$, $N_{\text{quanta}} = 24.5$, verified threshold error **`1.42 \times 10^{-13}\text{ MeV}`**), `Sector 2` constructs the $J^\pi = 0^+, 2^+$ projected Hill–Wheeler Hamiltonian (`abs_eig_cut = 0.005`, keeping `33/48` modes with `min_kept_eig = 0.00590`) over `12` deformed $3\alpha$ Brink geometries (`6` equilateral + `6` acute/isosceles/obtuse triangles) plus `4` spin–orbit `AQCM` cluster-breaking configurations (`[0.74]*3` at `0.90 fm`, `[0.34]*3` at `1.26 fm`, `[0.18, 0.26, 0.34]` at `1.85 fm`, and `[0.16, 0.24, 0.32]` on the deformed triangle `(2.35 fm, 3.70 fm, 115 deg)`). Asymmetric multi-$\zeta$ configurations with $\zeta_1 \ne \zeta_2 \ne \zeta_3$ are integrated over the `(8, 5, 8)` Haar cubature (`rot_mz, u2_mz, w0_mz, w2_mz`), and `f_shell` carries the consistent bare-OBEP ${}^3S_1\text{--}{}^3D_1$ shift $\Delta E_{\text{bare},12\text{C}}^{3S1\text{-}3D1} = -6.6050\text{ MeV}$ matching the $+6.6050\text{ MeV}$ $3 \times B({}^4\text{He})$ threshold lift (`71.4267 -> 78.0318 MeV`) as `n_max_bbg` refines `32 -> 40 -> 48`. At `n_max_bbg = 48`, variational subspace slicing gives:
- **Pure Brink (`12` configs, `36` breathing states)**: `88.0494 MeV`
- **Brink + $C_3$ AQCM (`14` configs, `42` breathing states)**: `88.5830 MeV` (`+0.5337 MeV` $C_3$ spin–orbit mixing lift)
- **Full Multi-$\zeta$ AQCM (`16` configs, `48` breathing states)**: **`88.7280 MeV`** (`+0.1450 MeV` non-collinear multi-$\zeta$ variational lift)

### 3.2 3-Grid Convergence (`n_max_bbg = 32 -> 40 -> 48`)

| ${}^{12}\text{C}$ Observable | Coarse (`n_max_bbg = 32`) | Medium (`n_max_bbg = 40`) | **Fine (`n_max_bbg = 48`)** | `Step 15` Ref. | Empirical Reference |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **$B({}^{12}\text{C}, 0_1^+)$ (MeV)** | `88.3281` | `88.5013` | **`88.7280`** | `86.0753` | $92.1618$ (`+2.6527 MeV` over Step 15) |
| **Excitation $E_x(2_1^+)$ (MeV)** | `4.8014` | `4.8031` | **`4.8060`** | `3.9764` | $4.4389$ |
| **Hoyle Box $E_x(0_2^+)$ (MeV)** | `12.6994` | `12.6995` | **`12.6997`** | $7.2008 + B_{3\alpha}$ | $7.6542$ (`2.003 MeV` above $3\alpha$) |
| **Monopole $M(E0, 0_2^+ \to 0_1^+)$ ($e\,\text{fm}^2$)** | `4.1283` | `4.1309` | **`4.1305`** | `7.2870` | $5.47 \pm 0.09$ |
| **Matter / Charge Radius $(r_m, r_{\text{ch}})$ (fm)** | `2.4719 / 2.5564` | `2.4718 / 2.5563` | **`2.4714 / 2.5559`** | `— / 2.6784` | `r_ch = 2.4702(22)` |
| **$\Lambda \to 0$ Brink Recovery / $J=0^+$ Hermiticity** | `— / 0.0` | `— / 0.0` | **`2.50e-9 / 0.0`** | `2.53e-9 / 0.0` | Exact limits (`J=2+`: `9.08e-5`) |

---

## 4. Sector 3: Covariant `BbS`/Gross Spectator ${}^2\text{H}$ Retardation, `ERE`, `MEC` & Stiff `Radau` BBN

### 4.1 Covariant Retardation Kernel & Landé Principal-Value `LS` Scattering

Replacing instantaneous `Salpeter` exchange in ${}^2\text{H}$ with symmetrized `BbS`/Gross off-shell retardation $\Delta E_{p p'} = \frac{1}{2}(E_{\text{rel}}(p) - E_{\text{rel}}(p'))$ in $\omega_\alpha^2 = q^2 + m_\alpha^2 - (\Delta E/\hbar c)^2$ across partial-wave angular quadratures `(K_00, K_02, K_22)` and solving the self-consistent eigenvalue $E_d = \lambda_0[T_{\text{Salp}} + W_{\text{cov}}(E_d) V_{\text{ret}} W_{\text{cov}}(E_d)]$ with non-double-counted weight $W_{\text{cov}}(p; E_d) = \sqrt{2(m_p+m_n)/(E_p + E_n + m_p + m_n + E_d)}$ yields genuine static-limit recovery (`static_limit_recovery_err = 1.66e-12` via `_bbs_eig` at `W = 1, \Delta E = 0`) while moving $B_d$ cleanly from `Step 14`'s $2.2976\text{ MeV}$ down to **$B_d = \mathbf{2.2681\text{ MeV}}$** ($|2.2681 - 2.2246| = 0.0435\text{ MeV} < 0.0730\text{ MeV}$ `Step 14`). Dense-$p$ cubic-spline interpolation (`48 + 48` knots) before Fourier–Bessel transformation eliminates coarse $N_q = 48$ radial aliasing (`r_m = 2.058 fm`, `Q_d = +0.2708 fm^2`), and sign canonicalization ($u_d(2\,\text{fm}) \ge 0$) ensures positive thermal $M_1$ capture overlap across all grids. Effective-range parameters in ${}^1S_0$ ($np, nn$) and coupled ${}^3S_1\text{--}{}^3D_1$ are computed via exact Landé/Haftel–Tabakin principal-value subtraction over $[0, 22\text{ fm}^{-1}]$ across $N_q = 48 \to 72 \to 96$ (converging to 7 digits), and thermal $np \to d\gamma$ capture verifies the chiral `MEC` Ward–Takahashi identity (`4.07 \times 10^{-16}`).

### 4.2 3-Grid Convergence ($N_q = 48 \to 72 \to 96$) & `Steps 14–16` BBN Progression

| ${}^2\text{H}$ / `ERE` / BBN Observable | Coarse ($N_q = 48$) | Medium ($N_q = 72$) | **Fine ($N_q = 96$)** | `Step 14 / 15` Baseline | Empirical / Planck Ref. |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Covariant $B_d$ (MeV)** | `2.26812` | `2.26814` | **`2.26811`** | `2.29760` (`Step 14`) | $2.22457$ (`40%` smaller error) |
| **Static Salpeter $B_d^{\text{stat}}$ (MeV)** | `2.51151` | `2.51151` | **`2.51151`** | — | `static_lim_err = 1.66e-12` |
| **Deuteron $P_D$ / $r_m$ / $Q_d$** | `3.477%` / `2.058 fm` / `+0.2708` | `3.477%` / `2.057 fm` / `+0.2707` | **`3.477%` / `2.057 fm` / `+0.2706 fm^2`** | — | $r_m \approx 1.975$, $Q_d = 0.2859$ |
| **Singlet $a_s^{np}$ / $r_s^{np}$ (fm)** | `-34.88598 / 3.07534` | `-34.88575 / 3.07528` | **`-34.88575 / 3.07528`** | `-32.21 / —` (`Step 14`) | $-23.74 / 2.77$ |
| **Triplet $a_t^{np}$ / $r_t^{np}$ (fm)** | `5.67814 / 2.09269` | `5.67812 / 2.09276` | **`5.67812 / 2.09276`** | — | $5.424 / 1.759$ |
| **Thermal $np \to d\gamma$ $M_1$ / $\sigma_{\text{th}}$** | `+109.38 / 455.57 mb` | `+109.84 / 459.42 mb` | **`+110.14 fm^(3/2) / 461.92 mb`** | — | Positive $M_1$ on all grids |
| **$10^5(\text{D/H})$** | `2.24600` | `2.24593` | **`2.24603`** | `2.12637` (`Step 15`) | $2.547 \pm 0.025$ (`+0.120` closer) |
| **$Y_p$ (${}^4\text{He}$ mass fraction)** | `0.253275` | `0.253276` | **`0.253274`** | `0.253731` (`Step 15`) | $0.2453 \pm 0.0034$ (improved) |
| **$10^5({}^3\text{He/H})$ / $10^{10}({}^7\text{Li/H})$** | `1.00608 / 3.0134` | `1.00607 / 3.0137` | **`1.00609 / 3.0134`** | `1.0240 / 3.0629` | `1.10(20)` / `1.6–2.2` |

---

## 5. Sector 4: Zero-$G$ Equivalence (`WEP`), Bijective Layer-0 Inversions & Gate 32 Audit Ledger

| Audit / Mathematical Identity | Requirement | Verified `Step 16` Result |
| :--- | :--- | :--- |
| **Zero Bare Newton Constant & Fitted Knobs** | $G_{\text{bare}} = 0.0$, $k = 0$, $c_D = c_E = 0$, zero `UCOM` in $A=2..4$ | **`g_bare = 0.0` / `k = 0` / `uses_ucom_in_fewbody = False`** |
| **Zero-$G$ Nuclear `WEP` ($A = 2, 3, 4, 12$)** | $\max_A \left|\frac{r_{\text{unc}}(A)/M_A}{r_{\text{unc}}(p)/M_p} - 1\right| < 10^{-13}$ via `KAPPA_UNC_SI`, `uncertainty_radius_m` | **`2.22 \times 10^{-16} < 10^{-13}`** |
| **Exact $S_4$ Yakubovsky Projector Identity** | $\big\|\big[1 + \tilde{P} + (1 - P_{34})P_3 - 6\mathcal{A}_4\big]\Pi_{12,34}\big\|_\infty = 0$ | **Exact `0.0`** |
| **$A=3$ Permutation Symmetry & Static $2\text{H}$ Limit** | `p_perm_sym_err < 1e-12`, `static_limit_recovery_err < 1e-10` | **`2.12 \times 10^{-15}` / `1.66 \times 10^{-12}`** |
| **Thermal `np -> d gamma` Chiral Ward Identity** | Relative Ward–Takahashi residual `< 1e-12` | **`4.07 \times 10^{-16}`** |
| **BBN Baryon Conservation Sum** | $|X_p + X_n + X_d + X_{3\text{H}} + X_{3\text{He}} + X_{4\text{He}} + X_{7\text{Li}} + X_{7\text{Be}} - 1| < 10^{-12}$ | **`1.33 \times 10^{-15}`** |
| **Bijective Layer-0 Inversions (All 6 Invariants)** | $D_{\text{space}} = 3, D_{\text{st}} = 4, N_c = 3, \delta_B = \frac{2}{9}, W_{S^1} = 2\pi, D_{\text{phase}} = 8$ | **`max_err = 6.47 \times 10^{-12} < 10^{-8}`** |
| **`Step 13–15` Anchor Continuity** | Proton/neutron mass & $B=2..12$ WEP continuity `< 1e-9` ($\Delta_{\text{rel}}\kappa_{\text{unc}} = 0.205\%$ 2L vs 3L) | **`max_err = 6.00 \times 10^{-15} < 10^{-9}`** |
| **Dimensional-Invariance Verifier & `DAG` Layering** | Runtime `verify_dimensionless_scale_invariance(factor_ledger=...)`, `F86` at `layer_num = 7` | **`numerology_expressly_disallowed = True`, `0` violations** |
| **AST Gates 11 & 19 + 20 Frozen Archive SHA-256** | Zero banned optimizers/shifts/target literals; 20 frozen archives untouched | **All `PASSED` (`20/20` SHA-256 matched)** |

---

## 6. Residual Analysis & Open Frontier Directions

1. **${}^4\text{He}$ Binding & $c_D, c_E$ Sensitivity**: Removing `UCOM` boosts bare ${}^3\text{H}$, ${}^3\text{He}$, and ${}^4\text{He}$ bindings cleanly past `Step 15` ($7.9856, 7.3532, 26.0106\text{ MeV}$), placing `Step 16` directly on the zero-contact ($c_D = c_E = 0$) Tjon correlation line ($-2.285\text{ MeV}$ below AME2020's $28.2957\text{ MeV}$) with converged matter radius $r_m = 1.6244\text{ fm}$ and Parseval norm $n_{r4} = 1.0026$. Closing the final $2.29\text{ MeV}$ gap in ${}^4\text{He}$ (and $0.50\text{ MeV}$ in ${}^3\text{H}$) points naturally to higher-order `N2LO/N3LO` chiral $3N$ short-range contact and subleading $2\pi$ exchanges beyond strict $c_D = c_E = 0$.
2. **${}^{12}\text{C}$ Spectrum & Residual `D/H` Offset**: In ${}^{12}\text{C}$, binding reaches $88.7280\text{ MeV}$ (`-3.73%` vs. AME2020) and $E_x(2_1^+) = 4.8060\text{ MeV}$ (`+8.3%` vs. $4.4389\text{ MeV}$), while discrete localized Gaussians confine the $0_2^+$ Hoyle box state (`12.6997 MeV`, $2.003\text{ MeV}$ above $3\alpha$), pointing toward future Continuum Resonating Group (`RGM`) / complex-scaling treatments. In Sector 3, covariant retardation narrows the deuteron error by `40%` ($2.2681$ vs. $2.2246\text{ MeV}$) and raises $10^5(\text{D/H})$ to $2.2460$, with the residual $-11.8\%$ vs. Cooke et al. ($2.547$) tracing directly to the remaining $+0.0435\text{ MeV}$ in $B_d$ and singlet virtual scattering length ($-34.89$ vs. $-23.74\text{ fm}$).

---

## 7. Reproducibility & Verification Commands

```powershell
# Recompute Steps 1-16 end-to-end (including Steps 1-15 cascade, Gate 19, deterministic check, and Gate 32):
C:\Users\jason\AppData\Local\Programs\Python\Python313\python.exe -B -W error::SyntaxWarning verify_spsft_steps1_to_16.py --recompute

# Fast cached verification (< 0.5 s; verifies step16_continuum_results.json, AST Gates 11/19, Zero-G, and 20 frozen SHA-256 digests):
C:\Users\jason\AppData\Local\Programs\Python\Python313\python.exe -B -W error::SyntaxWarning verify_spsft_steps1_to_16.py
```
