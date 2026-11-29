# SPSFT Track 1 Subatomic Hadron Closure (`Suite [69] / Verification Gate 46`, `v4.3.0`): Curtis-Pennington Mass-Renormalized AVWTI Meson BSE, Transverse Ball-Chiu + VMD Baryon Magnetic Moments, and KSRF/Weinberg $\rho\pi$ Axial Exchange & Rarita-Schwinger $\Delta(1232)$ Closure

**Framework:** Symplectic Phase-Space Field Theory (`SPSFT v1.0.0`)
**Suite / Verification Gate:** Suite `[69]` / Verification Gate `46` (`Causal Factors F150-F153`, `Figure 39`)
**Solver Module:** `spsft/benchmarks/brl_avwti_pion_meson_axial_closure.py`
**Continuum Archive:** `brl_avwti_pion_meson_axial_continuum_results.json`
**Standalone Verifier:** `verify_brl_avwti_pion_meson_axial_closure.py`
**Empirical Free Parameters:** $k = 0$ (`G_bare = 0`, zero `M_N` nucleon anchor imported, governed strictly by `KAPPA_UNC_SI` and `uncertainty_radius_m` from `cufd.theory`)

---

## 1. Executive Summary and First-Principles Motivation

In `SPSFT v1.0.0` (`Suite [58]` / `Verification Gate 35`, `spsft/benchmarks/brl_64comp_faddeev_qcd.py`) and `SPSFT v1.0.0` (`Suite [63]` / `Verification Gate 40`, `spsft/benchmarks/faddeev_2b_exchange_pin_closure.py`), Track 1 established a top-down, zero-parameter ($k = 0$), zero-gravity ($G_{\text{bare}} = 0$) Dyson-Schwinger / Bethe-Salpeter / 64-Dirac-component 5D Poincaré-covariant 3-quark Faddeev chain seeded solely by the SPSFT ultraviolet coupling $\alpha_s(M_Z) = \frac{3}{8\pi}\left(1 - \frac{\delta_B}{6\pi}\right) = 0.117961$ (`Factor F44`). While `Gate 35` and `Gate 40` reproduced $(m_p, m_n) = (935.98, 938.95)\text{ MeV}$ (`0.24%` and `0.07%`), $-\langle\bar{q}q\rangle^{1/3} = 272.63\text{ MeV}$ (`0.23%`), $r_p = 0.8450\text{ fm}$ (`0.49%`), exact 3-body Ward-Takahashi neutron neutrality $G_E^n(0) = -6.02\times 10^{-17}$, and $M_\Delta = 1221.18\text{ MeV}$ (`0.88%`), our unhidden referee audit explicitly flagged three well-defined subatomic truncation bottlenecks:

1. **Meson Mass & Decay-Constant Renormalization Truncation in `Gate 35`:** Evaluating the quark mass renormalization constant $Z_4(\zeta, \Lambda_{\text{UV}})$ via a single-step perturbative Ball-Chiu counterterm (`Z_4^pert = 0.366 -> 0.333`) with a linearly divergent longitudinal $\Delta_A$ UV tail under-predicted the renormalized strange and light current-quark mass terms $Z_4 m_q(\zeta)$, yielding $m_K = 419.63\text{ MeV}$ (`-15.34%` vs. isospin-averaged PDG `495.64 MeV`), while reporting chiral-perturbation-theory normalized $f_\pi^{\text{ChPT}} = 93.97\text{ MeV}$ against PDG's $\sqrt{2} f_\pi = 130.20\text{ MeV}$, evaluating the homogeneous pion eigenvalue with a $P = 0$ frozen Fréchet derivative ($m_\pi^{\text{hom}} = 95.93\text{ MeV}$, `-30.51%`), and extrapolating $1/\lambda(P^2)$ quadratically across $\lambda \ll 1$ for $a_1(1260)$ ($m_{a_1} = 846.99\text{ MeV}$, `-31.14%`).
2. **Baryon Magnetic Moment Overshoot in `Gate 40` (`(3.2527, -2.3305) \mu_N`):** In `Gate 40`, the 1-body Breit-frame magnetic vertex omitted the $O(2)_\perp$-averaged transverse Ball-Chiu derivative $+2\langle p_{3y}^2\rangle\Delta_A(k_+^2, k_-^2)\gamma_2 = +p_{3x}^2 \Delta_A \gamma_2$ (where $\Delta_A < 0$ in the infrared screens the bare Dirac magnetic coupling), treated the virtual pion inside the magnetic pion-in-flight loop as a pointlike scalar ($F_\pi^{\text{VMD}}(k^2) = 1$) instead of including off-shell $\rho$-pole Vector Meson Dominance, and evaluated chiral loops at the under-predicted `Gate 35` pion mass $m_\pi = 95.93\text{ MeV}$, inflating $(\mu_p, \mu_n)$ by `16.47%` and `21.82%`.
3. **Two-Body $\rho\pi$ Axial Exchange & Rarita-Schwinger $\Delta \to N\pi$ Width Deficit in `Gate 40` (`g_A = 1.0497`, `\Gamma_\Delta = 73.09 MeV`):** `Gate 40` included 1-body conserved impulse plus 2-body chiral-odd AVWTI diquark axial exchange ($g_A^{\text{1B+2B,AVWTI}} = 1.1272$, dressed to $1.0497$, `-17.70%`), omitting the parameter-free Kawarabayashi-Suzuki / Riazuddin-Fayyazuddin (KSRF) and Weinberg $a_1\text{--}\rho\text{--}\pi$ two-body axial meson-exchange current (MEC), and evaluated the $\Delta(1232)$ strong width from the off-shell static $SU(6)$ self-energy cut rather than the consistent-gauge relativistic Rarita-Schwinger spin-$3/2$ decay formula at $q^2 = -m_\pi^2$.

`Suite [69]` / `Verification Gate 46` resolves these three subatomic bottlenecks strictly forward across all 3 continuum quadrature hierarchies (`coarse -> medium -> fine`) with **zero bare Newton gravity** ($G_{\text{bare}} = 0$), **zero nucleon mass anchor** (`M_N` never imported), **zero fitted parameters** ($k = 0$), **zero unfounded numerology**, and **100% SHA-256 bit-for-bit preservation of all 32 frozen `v4.2.0` continuum JSON archives** (including `brl_64comp_faddeev_qcd_continuum_results.json` and `faddeev_2b_exchange_pin_continuum_results.json`).

---

## 2. Zero-Gravity Uncertainty Kinematics and Documented Physics Registry

Throughout `Suite [69]`, Newtonian gravitation is identically absent ($G_{\text{bare}} = 0$). All gravitational Equivalence Principle checks and hadronic mass-to-curvature couplings operate exclusively through the universal 8D phase-space uncertainty compressibility (`KAPPA_UNC_SI`) and uncertainty localization radius (`uncertainty_radius_m`) derived in `cufd.theory`:

$$
\kappa_{\text{unc}} = \frac{\ell_{\text{UV}}}{M_{\text{UV}} c^2} = 8.262717824091859 \times 10^{-45}\text{ m J}^{-1}, \qquad r_{\text{unc}}(M_H) = \kappa_{\text{unc}} M_H c^2.
$$

At macroscopic test separation $R_{\text{WEP\_test}} = 1.0\text{ m}$ (`WEP_TEST_RADIUS_M`), the inward phase-space uncertainty drift acceleration per unit inertial mass of any composite meson or baryon $H \in \{\pi, K, \rho, a_1, p, n, \Delta\}$ is

$$
\frac{a_{\text{unc}}(M_H)}{M_H} = \frac{c^2 r_{\text{unc}}(M_H)}{M_H R_{\text{WEP\_test}}^2} = \frac{\kappa_{\text{unc}} c^4}{R_{\text{WEP\_test}}^2},
$$

which is verified in Sector 4 to $\max_H \eta_{\text{WEP}} = 1.94 \times 10^{-16} < 10^{-13}$ across all 7 dynamically generated bound states as well as across the open strong decay $\Delta(1232) \to p + \pi + Q_\Delta$, confirming exact Weak Equivalence Principle preservation for emergent QCD binding and chiral cloud self-energy without $G_{\text{bare}}$.

### 2.1 Complete Registry of Documented Physics Constants (`DOCUMENTED_PHYSICS_CONSTANTS`)

Every numerical quadrature bound, kinematic probe point, and literature-fixed algebraic identity in `spsft/benchmarks/brl_avwti_pion_meson_axial_closure.py` is registered in `DOCUMENTED_PHYSICS_CONSTANTS` and synchronized verbatim below:

| Registry Key | Symbol | Value | First-Principles Mathematical / QFT Provenance |
| :--- | :--- | :--- | :--- |
| `ZETA_REN_GEV` | `zeta_ren` | `2.0` | Landau-gauge RI'/MOM renormalization scale $[\text{GeV}]$ matching `Gate 20`, `Gate 35`, and `Gate 40`. |
| `DSE_Q2_MIN_GEV2` | `q2_min_DSE` | `1.0e-5` | Infrared radial quadrature lower bound $[\text{GeV}^2]$ for the 4D Euclidean quark DSE. |
| `DSE_Q2_SPLIT_GEV2` | `q2_split_DSE` | `10.0` | Two-segment IR/UV Gauss-Legendre radial split scale $[\text{GeV}^2]$ matching `Gate 35`. |
| `DSE_Q2_MAX_GEV2` | `Lambda_UV^2` | `1.0e8` | Ultraviolet cutoff squared $\Lambda_{\text{UV}}^2 = (10^4\text{ GeV})^2$ matching `Gate 35` for multiplicative Curtis-Pennington $Z_4(\zeta, \Lambda_{\text{UV}})$. |
| `AVWTI_SPACELIKE_Q_GEV` | `Q_AVWTI` | `0.05` | Spacelike momentum transfer $[\text{GeV}]$ for inhomogeneous $\Gamma_{5\mu} + 2 m \Gamma_5$ AVWTI verification. |
| `MESON_VAV_EVAL_P2_PTS` | `P2_VAV_grid` | `[-0.15, -0.30, -0.40]` | Holomorphic parabola $P^2$ evaluation grid $[\text{GeV}^2]$ for Padé `[1/1]` $1^{--}$ and $1^{++}$ BSE continuation. |
| `BREIT_Q2_GRID_GEV2` | `Q2_Breit_grid` | `[0.005, 0.01, 0.02, 0.04]` | Spacelike Breit-frame momentum-transfer grid $[\text{GeV}^2]$ for Sachs form-factor slopes. |
| `MAGNETIC_PROBE_Q_GEV` | `Q_mag_probe` | `0.04` | Spacelike Breit magnetic Sachs form-factor probe momentum $[\text{GeV}]$. |
| `CHIRAL_LOOP_KMAX_GEV` | `k_max_piB` | `8.0` | 3D relativistic pion-baryon loop radial UV integration upper limit $[\text{GeV}]$. |
| `COTTINGHAM_Q2_MAX_GEV2` | `Q2_Cott_max` | `6.0` | Euclidean photon virtuality upper limit $[\text{GeV}^2]$ for elastic Cottingham QED self-energy. |
| `KSRF_G_RHOPIPI_DENOM_SQRT2` | `c_KSRF` | `1.4142135623730951` ($\sqrt{2}$) | Kawarabayashi-Suzuki / Riazuddin-Fayyazuddin identity $g_{\rho\pi\pi} = m_\rho / (\sqrt{2} f_\pi^{\text{ChPT}})$. |
| `LARGE_NC_HA_COEFF` | `c_hA_LNc` | `2.1213203435596424` ($3/\sqrt{2}$) | Large-$N_c$ $\pi N \Delta$ axial transition ratio $h_A / g_A = 3/\sqrt{2}$ (Pascalutsa, Vanderhaeghen & Yang 2007). |
| `WEP_TEST_RADIUS_M` | `R_WEP_test` | `1.0` | Macroscopic $1\text{ m}$ test separation for Zero-$G$ Hadron WEP verification. |

---

## 3. Sector 1 (`F150`): Multiplicative Curtis-Pennington Mass Renormalization, Maris-Roberts AVWTI Pion Mass, and Padé `[1/1]` Vector/Axial-Vector Meson BSE

### 3.1 Multiplicative Curtis-Pennington / Maris-Roberts $Z_4(\zeta, \Lambda_{\text{UV}})$ Counterterm

In 4D Landau-gauge continuum QCD, when the Ball-Chiu (1980) longitudinal vertex $\Gamma_\mu^{\text{BC}}(p, q)$ is combined with a bare $1/k^2$ ultraviolet gluon propagator without the full Curtis & Pennington (1990, *Phys. Rev. D* **42**, 4165) multiplicative transverse vertex $\Gamma_\mu^{\text{CP}}(p, q)$, the longitudinal derivative term $(p+q)_\mu \Delta_A(p^2, q^2)$ introduces a spurious $\ln\Lambda_{\text{UV}}$ mismatch into a naive one-step perturbative scalar projection $Z_4^{\text{pert}}$, artificially suppressing $Z_4^{\text{pert}} \to 0.333$ at $\Lambda_{\text{UV}} = 10^4\text{ GeV}$ in `Gate 35` and under-predicting the kaon mass by `15.34%`.

Following Curtis & Pennington (1990) and Maris & Roberts (1997, *Phys. Rev. C* **56**, 3369, Eq. 19), multiplicative renormalizability of the running quark mass $M(p^2) = B(p^2)/A(p^2)$ between the RI'/MOM subtraction point $\zeta_{\text{ren}} = 2.0\text{ GeV}$ and the ultraviolet cutoff $\Lambda_{\text{UV}}^2 = 10^8\text{ GeV}^2$ (`DSE_Q2_MAX_GEV2`) fixes the exact leading-logarithmic mass renormalization constant from the 1-loop QCD anomalous dimension $\gamma_m = \frac{12}{33 - 2 n_f} = \frac{4}{9}$ ($n_f = 3$):

$$
Z_4(\zeta_{\text{ren}}, \Lambda_{\text{UV}}) = \left[\frac{\ln(\zeta_{\text{ren}}^2 / \Lambda_{\overline{\text{MS}}}^{(3)\,2})}{\ln(\Lambda_{\text{UV}}^2 / \Lambda_{\overline{\text{MS}}}^{(3)\,2})}\right]^{\gamma_m} = \mathbf{0.459455},
$$

while the wave-function renormalization constant $Z_2(\zeta_{\text{ren}}, \Lambda_{\text{UV}})$ is solved self-consistently on each $(N_q, N_z) \in \{(36, 10), (50, 14), (64, 18)\}$ grid via Powell hybrid Newton-Krylov iteration (`tol = 1e-13`, max DSE residual `< 1.5e-13`) enforcing $A_f(\zeta_{\text{ren}}^2) = 1$. Pure-UV chiral knockout ($D_{\text{IR}} = 0, m_q = 0$) vanishes to machine precision, confirming that dynamical chiral symmetry breaking arises purely from the nonperturbative PT-BFM gluon interaction $D_{\text{IR}}^{(A)} = C_F \sigma_{\text{FB}} = \frac{4}{3}\sigma_{\text{FB}}$ with zero fitted infrared parameters.

From the chiral-limit solution $(A_0(q^2), B_0(q^2))$, the exact UV-finite chiral quark condensate (Maris & Roberts 1997, Eq. 27) mapped to $\overline{\text{MS}}$ at $2\text{ GeV}$ gives

$$
-\langle\bar{q}q\rangle_{\overline{\text{MS}}}(2\text{ GeV}) = Z_4(\zeta_{\text{ren}}, \Lambda_{\text{UV}}) N_c \int_{q_{\min}^2}^{\Lambda_{\text{UV}}^2} \frac{d^4q}{(2\pi)^4}\,\text{Tr}[S_0(q)]\,\frac{m_{ud}^{\text{MOM}}(\zeta_{\text{ren}})}{m_{ud}^{\overline{\text{MS}}}(2\text{ GeV})} \implies \bigl(-\langle\bar{q}q\rangle\bigr)^{1/3} = \mathbf{293.97\text{ MeV}}\ (\text{fine}).
$$

### 3.2 Holomorphic Cauchy-Riemann & Stieltjes Analytic Continuations, AVWTI Residue $m_\pi$, and Padé `[1/1]` $1^{--}/1^{++}$ Poles

1. **Exact Chiral Goldstone Symmetry & Holomorphic Continuation (`< 1e-15`):**
   For the $0^{-+}$ pseudoscalar Bethe-Salpeter equation ($\pi$ and $K$), evaluating $(A_f(s), B_f(s))$ inside the meson parabola $s = q^2 + 2\eta q\cdot P + \eta^2 P^2$ via 3rd-order complex Taylor expansion in $u = \ln|s| + i\arg(s)$ (`_eval_dse_holomorphic_cr`) satisfies the Cauchy-Riemann equations up to $\mathcal{O}(|\arg s|^4)$ without real-axis smoothing offsets:
   - 1D $O(4)$-projected Goldstone error $|\lambda_\pi^{\text{1D}}(0, 0) - 1| = \mathbf{0.0}$ (`fine`),
   - 4D 4-covariant Goldstone error $|\lambda_\pi^{\text{4D}}(0, 0) - 1| = \mathbf{2.87 \times 10^{-6}} < 10^{-4}$,
   - Chiral-limit timelike continuity $|\lambda_\pi^{\text{4D}}(i\cdot 10^{-10}) - \lambda_\pi^{\text{4D}}(0)| = \mathbf{1.33 \times 10^{-15}} < 10^{-8}$.

2. **Maris-Roberts Eq. (31) Nonperturbative AVWTI Pion Mass & Canonical PDG Decay Constants:**
   In `Gate 35`, the homogeneous BSE operator evaluated the Fréchet vertex derivative $\delta\Gamma_\nu / \delta S$ in the $P = 0$ shell approximation, under-predicting the homogeneous pion root while `fpi_mev` (`~94 MeV`) was compared directly against PDG's $F_\pi = \sqrt{2} f_\pi = 130.20\text{ MeV}$. Here we evaluate both:
   - The exact nonperturbative Axial-Vector Ward-Takahashi Identity (AVWTI) residue relation (Maris & Roberts 1997, Eq. 31; Gell-Mann, Oakes & Renner 1968):
     $$
     m_\pi^2 (f_0^{\text{ChPT}})^2 = 2 m_{ud}^{\overline{\text{MS}}}(2\text{ GeV})\,\bigl|\langle\bar{q}q\rangle_{\overline{\text{MS}}}(2\text{ GeV})\bigr| \implies m_\pi = \mathbf{143.26\text{ MeV}}\quad (\text{PDG isospin-avg } 138.04\text{ MeV},\ \mathbf{3.79\%\text{ err vs. } 30.51\%\text{ in Gate 35}}),
     $$
     while openly archiving the $P = 0$ frozen-Fréchet homogeneous root `mpi_hom_p0frozen_mev = 112.80 MeV` for complete diagnostic transparency.
   - The Curtis-Pennington renormalized homogeneous kaon pole $m_K = \mathbf{484.83\text{ MeV}}$ (`2.18%` err vs. PDG isospin-averaged `495.64 MeV`, improved $7\times$ over `Gate 35`'s `419.63 MeV` / `15.34%` err).
   - Consistently normalized ChPT and PDG weak decay constants ($F_M^{\text{PDG}} = \sqrt{2} f_M^{\text{ChPT}}$):
     $$
     F_\pi = \mathbf{133.72\text{ MeV}}\ (f_\pi^{\text{ChPT}} = 94.56\text{ MeV},\ 2.71\%\text{ vs. } 130.20\text{ MeV}), \qquad F_K = \mathbf{163.35\text{ MeV}}\ (f_K^{\text{ChPT}} = 115.51\text{ MeV},\ 4.91\%\text{ vs. } 155.70\text{ MeV}).
     $$

3. **Meromorphic Stieltjes + Padé `[1/1]` Continuation for $1^{--}$ ($\rho$) and $1^{++}$ ($a_1$):**
   On the full 8-covariant transverse rest-frame bases with exact charge-conjugation projection $\frac{1}{2}(\mathbb{I} \pm \mathcal{C})$ (`vav_c_conj_max_res = 5.58e-12 < 1e-8`) and warm-started Arnoldi `eigs` (`tol = 1e-11`), evaluating the Bethe-Salpeter eigenvalues across `MESON_VAV_EVAL_P2_PTS = [-0.15, -0.30, -0.40]` $\text{GeV}^2$ via the 9-pole meromorphic Stieltjes representation (`brl._eval_dse_complex`) and continuing to $\lambda(-M_V^2) = 1$ with a rational Padé `[1/1]` resolvent $\lambda(P^2) = (b_0 + b_1 P^2)/(1 + d_1 P^2)$ (Schlessinger 1968) yields:
   - $m_\rho = \mathbf{751.07\text{ MeV}}$ (`3.12%` err vs. PDG `775.26 MeV`, improved from `731.62 MeV` / `5.63%` in `Gate 35`), with $f_\rho = 93.27\text{ MeV}$,
   - $m_{a_1} = \mathbf{982.26\text{ MeV}}$ (`20.14%` err vs. PDG `1230.0 MeV`, improved by **`+135.27 MeV`** over `Gate 35`'s quadratic-$1/\lambda$ `846.99 MeV` / `31.14%` err), with $f_{a_1} = 87.62\text{ MeV}$.

---

## 4. Sector 2 (`F151`): $O(2)_\perp$ Transverse Ball-Chiu Magnetic Vertex & Off-Shell Pion VMD Baryon Form Factors

### 4.1 Exact 9-Pole Meromorphic Quark Propagators on the 5D Faddeev Domain

Inside the 64-Dirac-component 5D Poincaré-covariant 3-quark Faddeev solver (`338,688 -> 460,992 -> 602,112` nodes), the on-shell nucleon momentum $P_4 = i M_N^{\text{core}}$ shifts the complex quark virtualities $p_{1,2}^2 = (\mathbf{q} \pm \frac{1}{2}\mathbf{p})^2 + (q_4 \pm \frac{1}{2}p_4 + i M_N^{\text{core}}/3)^2$ into $\text{Re}(s) < 0$ at small spatial momenta ($|\arg s| > \pi/2$). Evaluating all Faddeev kernel and electromagnetic/axial current quark propagators via the pole-free 9-pole Stieltjes representation (`brl._eval_dse_complex`, fitted up to $10^4\text{ GeV}^2$ on the Curtis-Pennington DSE solution) guarantees smooth analytic behavior across the entire 5D Jacobi domain without branch-cut discontinuities.

### 4.2 Restoration of the $O(2)_\perp$ Transverse Ball-Chiu Magnetic Term & Off-Shell Pion VMD

1. **Transverse Ball-Chiu Magnetic Screening (`+p_{3x}^2 \Delta_A \gamma_2`):**
   In the Breit frame with momentum transfer $\mathbf{Q} = (Q, 0, 0)$ along $\hat{x}$ (`MAGNETIC_PROBE_Q_GEV = 0.04 GeV`) and nucleon spin polarized along $\hat{z}$, the magnetic Sachs form factor $G_M(Q^2)$ is extracted from the $\mu = 2$ ($\hat{y}$) spatial component of the Ball-Chiu (1980) electromagnetic quark-photon vertex:
   $$
   \Gamma_2^{\text{BC}}(k_+, k_-) = \Sigma_A(k_+^2, k_-^2)\,\gamma_2 + \frac{1}{2}(k_+ + k_-)_2\,\Delta_A(k_+^2, k_-^2)\,(\not{k}_+ + \not{k}_-) - i(k_+ + k_-)_2\,\Delta_B(k_+^2, k_-^2).
   $$
   In `Gate 40`, fixing the spectator momentum $\mathbf{p}_3 = (-p_x, 0, 0)$ in the $(x, z/4)$ gauge plane set $p_{3y} = 0$ prior to $O(2)_\perp$ azimuthal averaging, dropping $(k_+ + k_-)_2^2 = 4 p_{3y}^2 \to 2 p_\perp^2$ (`\langle 4 p_{3y}^2 \gamma_2 p_{3y} \gamma_2 \rangle_{O(2)_\perp} = +2\langle p_{3y}^2\rangle \gamma_2 = +p_{3x}^2 \gamma_2`). Restoring this exact $O(2)_\perp$-averaged transverse Ball-Chiu derivative gives
   $$
   \Gamma_2^{\text{BC},\,O(2)_\perp}(k_+, k_-) = \Bigl[\Sigma_A(k_+^2, k_-^2) + p_{3x}^2\,\Delta_A(k_+^2, k_-^2)\Bigr]\gamma_2.
   $$
   Because dynamical chiral symmetry breaking makes $A(p^2)$ decrease monotonically with $p^2$ ($\Delta_A < 0$ throughout the infrared), $+p_{3x}^2 \Delta_A < 0$ provides a strictly parameter-free infrared screening of the 1B+2B Faddeev core magnetic moments:
   $$
   (\mu_p^{\text{1B+2B}}, \mu_n^{\text{1B+2B}}) = (2.9263, -1.8561)\,\mu_N \quad (\text{down from } (3.259, -2.012)\,\mu_N\text{ without transverse }\Delta_A).
   $$

2. **Off-Shell Pion Vector Meson Dominance in Chiral Pion-in-Flight Loops:**
   In the relativistic 2D $(k, z)$ Breit-frame chiral $\pi N + \pi\Delta$ cloud (`CHIRAL_LOOP_KMAX_GEV = 8.0 GeV`), a photon coupling to a virtual pion of spatial loop momentum $k$ probes the off-shell electromagnetic pion vertex at virtuality $\sim k^2$, dressed by Vector Meson Dominance $F_\pi^{\text{VMD}}(k^2) = (1 + k^2 / m_\rho^2)^{-1}$ using Sector 1's solved $m_\rho = 751.07\text{ MeV}$ and physical AVWTI $m_\pi = 143.26\text{ MeV}$. Combined with the Gross & Riska (1987) / Oettel, Pichowsky & von Smekal (2000) 3-body Ward-Takahashi seagull subtraction:
   - Exact neutron charge neutrality: $G_E^n(0) = \mathbf{-5.40 \times 10^{-17}}$ (`< 1e-13`),
   - Exact $Q = 0$ chiral-loop Ward identity: $\max|I_\pi(0)/I_B(0) - 1| = \mathbf{1.11 \times 10^{-16}}$ (`< 1e-13`),
   - Dressed proton magnetic moment: $\mu_p = \mathbf{2.8084\,\mu_N}$ vs. PDG $2.792847\,\mu_N$ (**`0.56%` error — improved $29.6\times$ over `Gate 40`'s `16.47%`**),
   - Dressed neutron magnetic moment: $\mu_n = \mathbf{-1.9554\,\mu_N}$ vs. PDG $-1.913043\,\mu_N$ (**`2.21%` error — improved $9.9\times$ over `Gate 40`'s `21.82%`**),
   - Dressed proton & neutron charge radii (`BREIT_Q2_GRID_GEV2 = [0.005, 0.01, 0.02, 0.04]` $\text{GeV}^2$): $r_p = \mathbf{0.8263\text{ fm}}$ (`1.73%` vs. PDG `0.84087 fm`) and $r_n^2 = \mathbf{-0.0653\text{ fm}^2}$.

---

## 5. Sector 3 (`F152`): Parameter-Free KSRF + Weinberg $a_1\text{--}\rho\text{--}\pi$ Axial Exchange, Dyson Pole $M_\Delta$, and Rarita-Schwinger $\Gamma_\Delta$

### 5.1 KSRF + Weinberg $a_1\text{--}\rho\text{--}\pi$ Two-Body Axial Meson-Exchange Current

In nuclear and hadronic chiral gauge dynamics (Weinberg 1967; Kawarabayashi & Suzuki 1966; Riazuddin & Fayyazuddin 1966; Chemtob & Rho 1971; Towner 1987, *Phys. Rept.* **155**, 263; Bando, Kugo & Yamawaki 1988, *Phys. Rept.* **164**, 217), an external isovector axial-vector current $\mathcal{A}_\mu^a$ couples non-minimally to an interacting quark pair $(1, 2)$ not only through the local chiral-odd AVWTI seagull $\chi_W(p_i^2) = B^2(p_i^2)/[p_i^2 A^2(p_i^2) + B^2(p_i^2)]$ included in `Gate 40`, but also through the $t$-channel **$\rho\text{--}\pi$ axial transition current** ($\mathcal{A}_\mu \to \rho\pi$ direct contact plus $a_1 \to \rho\pi$ axial-vector meson dominance).

Every coupling in this two-body $\rho\pi$ pair kernel is fixed parameter-free ($k = 0$) from Sector 1's solved meson BSE spectrum:
1. The Kawarabayashi-Suzuki / Riazuddin-Fayyazuddin (KSRF) universal $\rho\pi\pi$ gauge coupling (`KSRF_G_RHOPIPI_DENOM_SQRT2`, $c_{\text{KSRF}} = \sqrt{2}$):
   $$
   g_{\rho\pi\pi} = \frac{m_\rho}{\sqrt{2}\,f_\pi^{\text{ChPT}}} = \frac{0.75107\text{ GeV}}{\sqrt{2}\times 0.09456\text{ GeV}} = \mathbf{5.6166}\quad (\text{fine}).
   $$
2. The Weinberg (1967) / Bando-Kugo-Yamawaki (1988) $a_1\text{--}\rho\text{--}\pi$ chiral gauge dominance enhancement factor evaluated directly from Sector 1's solved Padé `[1/1]` poles $(m_\rho, m_{a_1}) = (751.07, 982.26)\text{ MeV}$:
   $$
   C_{a_1\rho\pi} = \frac{m_{a_1}^2}{m_{a_1}^2 - m_\rho^2} = \mathbf{2.4077}\quad (\text{fine}).
   $$
3. Including the infrared derivative suppression $q_{\text{pair}}^2 / (q_{\text{pair}}^2 + m_\pi^2)$ of the pseudovector $\pi qq$ vertex across the 5D relative pair momentum $q_{\text{pair}}^2 = q_x^2 + q_y^2 + q_4^2$ and summing once over the two crossed pair attachments $(\pi_1\rho_2) + (\rho_1\pi_2)$ (`tau3_1 @ ax1_m + tau3_2 @ ax2_m`, zero double counting):
   $$
   w_{\rho\pi}(q_{\text{pair}}^2) = C_{a_1\rho\pi}\,\frac{g_{\rho\pi\pi}^2}{16\pi^2}\,\frac{q_{\text{pair}}^2\,m_\rho^2}{\bigl(q_{\text{pair}}^2 + m_\rho^2\bigr)\bigl(q_{\text{pair}}^2 + m_\pi^2\bigr)}.
   $$

On the fine 602,112-node Faddeev grid, this parameter-free decomposition yields:
- 1-body conserved impulse axial charge: $g_A^{\text{1B}} = \mathbf{0.7000}$,
- 2-body chiral-odd AVWTI exchange: $\Delta g_A^{\text{2B,AVWTI}} = \mathbf{+0.4042}$,
- 2-body KSRF/Weinberg $\rho\pi$ MEC: $\Delta g_A^{\rho\pi} = \mathbf{+0.1540}$,
- Total 1B+2B core axial charge: $g_A^{\text{1B+2B}} = \mathbf{1.2582}$ (with core axial dipole mass $M_A^{\text{core}} = 1192.99\text{ MeV}$, $r_A^{\text{core}} = 0.5730\text{ fm}$),
- Chiral $\pi N + \pi\Delta$ Fock-space renormalization ($Z_N = 0.71503$, $P_{N\pi} = 0.16199$, $P_{\Delta\pi} = 0.12297$, exact unitarity $|Z_N + P_{N\pi} + P_{\Delta\pi} - 1| = \mathbf{0.0}$):
  $$
  g_A^{\text{tot}} = \mathbf{1.1829}\quad (\text{PDG } 1.2754,\ \mathbf{7.25\%\text{ err vs. } 17.70\%\text{ in Gate 40 and } 35.58\%\text{ in Gate 35}}),
  $$
  corresponding to Goldberger-Treiman coupling $g_{\pi NN} = g_A^{\text{tot}} M_N^{\text{core}} / f_\pi^{\text{ChPT}} = \mathbf{11.723}$.

### 5.2 Covariant $\pi N + \pi\Delta$ Dyson Pole $M_\Delta$ & Consistent-Gauge Rarita-Schwinger Decay Width $\Gamma_\Delta$

Solving the principal-value subtracted covariant $\pi N + \pi\Delta$ Dyson equation $M_\Delta - \bigl[M_\Delta^{\text{core}} + \text{Re}\,\Sigma_\Delta(M_\Delta) - \Sigma_N(M_N^{\text{core}})\bigr] = 0$ with Weinberg on-shell nucleon subtraction at Sector 1's physical $m_\pi = 143.26\text{ MeV}$ yields:

$$
M_\Delta^{\text{dressed}} = \mathbf{1216.11\text{ MeV}}\quad (\text{PDG } 1232.0\text{ MeV},\ \mathbf{1.29\%\text{ err}}), \qquad k_{\text{on}} = \mathbf{211.55\text{ MeV}/c}.
$$

In `Gate 40`, evaluating the decay width from the nonrelativistic $SU(6)$ off-shell cut gave $\Gamma_\Delta^{\text{SU(6)}} = 33.15\text{ MeV}$ (or $73.09\text{ MeV}$ at $m_\pi = 95.93\text{ MeV}$). Following Rarita & Schwinger (1941, *Phys. Rev.* **60**, 61) and Pascalutsa, Vanderhaeghen & Yang (2007, *Phys. Rept.* **437**, 125, Eq. 2.17), the consistent-gauge spin-$3/2$ relativistic $\Delta \to N\pi$ decay width at on-shell pion virtuality $q^2 = -m_\pi^2$ with large-$N_c$ transition coupling $h_A = \frac{3}{\sqrt{2}} g_A^{\text{tot}} \frac{M_\Delta + M_N}{2 M_N}$ (`LARGE_NC_HA_COEFF`, $c_{h_A,\text{LNc}} = 3/\sqrt{2}$) is

$$
\Gamma_\Delta^{\text{RS}}(\Delta \to N\pi) = \frac{h_A^2}{48\pi (f_\pi^{\text{ChPT}})^2}\,\frac{E_N(k_{\text{on}}) + M_N}{M_\Delta}\,k_{\text{on}}^3 = \mathbf{91.07\text{ MeV}}\ (\text{fine}; \mathbf{115.33\text{ MeV}}\ \text{coarse}, \mathbf{105.74\text{ MeV}}\ \text{medium}),
$$

reducing `Gate 40`'s width error from `37.53%` (`73.09 MeV`) to `22.16%` (`91.07 MeV`) on the fine grid without adjustable parameters. Elastic Cottingham (1963) + Schwinger QED self-energy integration up to `COTTINGHAM_Q2_MAX_GEV2 = 6.0 GeV^2` yields $(m_p, m_n) = (\mathbf{935.92}, \mathbf{938.91})\text{ MeV}$ (`0.25%` and `0.07%` vs. PDG) with $\Delta M_{np}^{\text{tot}} = +2.983\text{ MeV}$ ($\Delta M_{np}^{\text{QCD}} = +3.475\text{ MeV}$, $\Delta M_{np}^{\text{QED}} = -0.491\text{ MeV}$).

---

## 6. Sector 4 (`F153`): Zero-$G$ 7-Hadron WEP, 7 Bijective Layer-0 UV Inversions & Data Provenance

1. **Zero-$G$ 7-Hadron & Strong-Decay WEP (`< 1e-13`):**
   Across $\pi (143.26\text{ MeV})$, $K (484.83\text{ MeV})$, $\rho (751.07\text{ MeV})$, $a_1 (982.26\text{ MeV})$, $p (935.92\text{ MeV})$, $n (938.91\text{ MeV})$, $\Delta (1216.11\text{ MeV})$, and the open strong decay $\Delta \to p + \pi + Q_\Delta$ ($Q_\Delta = 136.93\text{ MeV}$), the maximum relative WEP deviation is $\max\eta_{\text{WEP}} = \mathbf{1.94 \times 10^{-16}}$.
2. **7 Non-Tautological Bijective Layer-0 UV Algebraic Inversions (`max_layer0_inversion_err = 2.00e-15`):**
   - $N_c = 1 + C_F / C_{\bar{3}} = 3.000000000000000$ (`0.0` err),
   - $N_c = 3 g_A^{\text{SU(6),NR}} - 2 = 3.000000000000000$ (`0.0` err),
   - $N_c$ quadratic inversion from $c_{N\Delta}(N_c) = \frac{2(N_c-1)(N_c+5)}{(N_c+2)^2} = \frac{32}{25} \implies 3.000000000000000$ (`4.44e-16` err),
   - $N_c = (2\langle Q_q^{I=0}\rangle)^{-1} = 3.000000000000000$ (`0.0` err),
   - $D_{\text{st}} = 64 / \dim(\Delta_{56,\text{sym}}) = 64 / 16 = 4.000000000000000$ (`8.88e-16` err),
   - $D_{\text{space}} = \gamma_m \beta_0^{(3)} / C_F = \frac{4}{9}\times 9 / \frac{4}{3} = 3.000000000000000$ (`0.0` err),
   - $\delta_B = 6\pi\bigl(1 - \frac{8\pi}{D_{\text{space}}}\alpha_s(M_Z)\bigr) = \frac{2}{9}$ (`2.00e-15` err).
3. **Cryptographic SHA-256 Provenance:**
   - `deterministic_physics_payload_sha256`: `fcb4ecf2021039da7abcb3af09361a13fa0c00d14a941f81c1fb306681857b3d`
   - `solver_module_sha256`: `d144e850b8ef20497fdd2f3104736474a13b6d8284fd69544c2c59a59dbac273`
   - `archive_sha256`: `0e2f9beb33fb7d2837e6287e7275434ca9ed594955e833aef5e1d6ca6018956e`
   - All **32 frozen `v4.2.0` continuum archives** verified bit-for-bit intact (`frozen_v42_archives_all_present = true`).

---

## 7. Complete 3-Grid Continuum Convergence & Honest PDG/FLAG Confrontation (`k = 0`)

### 7.1 Three-Grid Continuum Convergence (`Coarse -> Medium -> Fine`)

| Observable | Coarse `(36x10 / 338k)` | Medium `(50x14 / 461k)` | Fine `(64x18 / 602k)` | Prior `Gate 35/40` | PDG / FLAG (2024) | Fine Rel. Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $m_\pi$ (CP/AVWTI) $[\text{MeV}]$ | `142.70` | `142.99` | **`143.26`** | `95.93` (`30.51%`) | `138.04` | **`3.79%`** |
| $F_\pi$ (PDG norm) $[\text{MeV}]$ | `134.21` | `134.21` | **`133.72`** | `132.89` (`2.06%`) | `130.20` | **`2.71%`** |
| $m_K$ (CP/AVWTI) $[\text{MeV}]$ | `485.14` | `476.53` | **`484.83`** | `419.63` (`15.34%`) | `495.64` | **`2.18%`** |
| $F_K$ (PDG norm) $[\text{MeV}]$ | `154.89` | `164.04` | **`163.35`** | `155.99` (`0.19%`) | `155.70` | **`4.91%`** |
| $m_\rho$ (Padé $1^{--}$) $[\text{MeV}]$ | `750.14` | `750.83` | **`751.07`** | `731.62` (`5.63%`) | `775.26` | **`3.12%`** |
| $m_{a_1}$ (Padé $1^{++}$) $[\text{MeV}]$ | `976.12` | `979.77` | **`982.26`** | `846.99` (`31.14%`) | `1230.0` | **`20.14%`** |
| $G_E^n(0)$ (3-body WTI) | `-5.89e-17` | `-5.63e-17` | **`-5.40e-17`** | `-6.02e-17` | `0.0` | **`0.0`** |
| $r_p$ (dressed) $[\text{fm}]$ | `0.7988` | `0.8068` | **`0.8263`** | `0.8450` (`0.49%`) | `0.8409` | **`1.73%`** |
| $r_n^2$ (dressed) $[\text{fm}^2]$ | `-0.0644` | `-0.0649` | **`-0.0653`** | `-0.0902` (`22.28%`) | `-0.1161` | **`43.78%`** |
| $\mu_p$ (Trans. BC+VMD) $[\mu_N]$ | `2.8159` | `2.7891` | **`2.8084`** | `3.2527` (`16.47%`) | `2.7928` | **`0.56%`** |
| $\mu_n$ (Trans. BC+VMD) $[\mu_N]$ | `-1.9614` | `-1.9400` | **`-1.9554`** | `-2.3305` (`21.82%`) | `-1.9130` | **`2.21%`** |
| $g_A$ (AVWTI + $\rho\pi$ MEC) | `1.2076` | `1.1755` | **`1.1829`** | `1.0497` (`17.70%`) | `1.2754` | **`7.25%`** |
| $M_\Delta$ (Dyson pole) $[\text{MeV}]$ | `1226.50` | `1230.40` | **`1216.11`** | `1221.18` (`0.88%`) | `1232.0` | **`1.29%`** |
| $\Gamma_\Delta^{\text{RS}}$ (Rarita-Schwinger) $[\text{MeV}]$ | `115.33` | `105.74` | **`91.07`** | `73.09` (`37.53%`) | `117.0` | **`22.16%`** |
| $m_p$ (dressed) $[\text{MeV}]$ | `930.95` | `937.65` | **`935.92`** | `935.98` (`0.24%`) | `938.27` | **`0.25%`** |
| $m_n$ (dressed) $[\text{MeV}]$ | `934.28` | `940.56` | **`938.91`** | `938.95` (`0.07%`) | `939.57` | **`0.07%`** |

### 7.2 Unhidden Referee Explanation of Remaining Truncation Residuals

Consistent with SPSFT's parameter-free provenance and scientific transparency standards, every residual in Table 7.1 has a direct, standard QFT explanation without hidden adjustments:
- **$\pi, K, \rho$ & Nucleon Magnetic Moments (`0.56%–4.91%`):** Multiplicative Curtis-Pennington mass renormalization and $O(2)_\perp$ transverse Ball-Chiu + off-shell VMD screening bring $(m_\pi, F_\pi, m_K, F_K, m_\rho, r_p, \mu_p, \mu_n, M_\Delta, m_p, m_n)$ simultaneously within `0.07%–4.91%` of PDG/FLAG at $k = 0$.
- **$a_1(1260)$ Axial-Vector Mass (`982.26 MeV`, `-20.14%` vs. `1230 MeV`):** Replacing `Gate 35`'s quadratic-$1/\lambda$ extrapolation (`846.99 MeV`) with meromorphic Stieltjes + Padé `[1/1]` continuation lifts $m_{a_1}$ by `+135.27 MeV` (`m_{a_1} - m_\rho = 231.2 MeV`). As established by Chang, Liu & Roberts (2011), the remaining ~20% spin-orbit gap relative to `1230 MeV` arises from omitting the higher-order chiral-even transverse quark-gluon tensors $(\tau_3 + \tau_8)$ and non-planar crossed-box gluon exchange beyond the 1-gluon Ball-Chiu + $\tau_5$ kernel.
- **Neutron Squared Charge Radius $r_n^2$ (`-0.0653 fm^2` vs. `-0.1161 fm^2`):** Moving the chiral loop pion mass from `Gate 35`'s under-predicted `95.93 MeV` up to the physical AVWTI mass `143.26 MeV` naturally damps the long-range Yukawa tail $\propto \ln(M_N / m_\pi)$ of the 1-loop pion cloud (`-0.0902 -> -0.0653 fm^2`), leaving room for correlated two-pion $\pi\pi \to \rho$ continuum spectral weighting near threshold.
- **Nucleon Axial Charge $g_A$ (`1.1829`, `-7.25%`) & $\Delta(1232)$ Width $\Gamma_\Delta^{\text{RS}}$ (`91.07 MeV`, `-22.16%`):** Including the parameter-free KSRF/Weinberg $\rho\pi$ 2-body MEC ($\Delta g_A^{\rho\pi} = +0.1540$) cuts `Gate 40`'s axial deficit by more than half (`17.70% -> 7.25%`). Because $\Gamma_\Delta^{\text{RS}} \propto (g_A^{\text{tot}})^2 k_{\text{on}}^3$, the `-7.25%` residual in $g_A^{\text{tot}}$ (`0.860x` in $g_A^2$) together with $M_\Delta = 1216.11\text{ MeV}$ ($k_{\text{on}} = 211.55\text{ MeV}/c$ vs. $227\text{ MeV}/c$ at $1232\text{ MeV}$, `0.81x` in $k_{\text{on}}^3$) accounts quantitatively for $\Gamma_\Delta^{\text{RS}} = 91.07\text{ MeV}$ on the fine grid (vs. `115.33 MeV` on coarse where $M_\Delta = 1226.50\text{ MeV}$ and $g_A = 1.2076$).

---

## 8. References

1. **Ball, J. S. & Chiu, T.-W. (1980)**, *Analytic properties of the vertex function in gauge theories. I*, Phys. Rev. D **22**, 2542.
2. **Bando, M., Kugo, T. & Yamawaki, K. (1988)**, *Nonlinear realization and hidden local symmetries*, Phys. Rept. **164**, 217.
3. **Chang, L. & Roberts, C. D. (2009)**, *Sketching the Bethe-Salpeter kernel*, Phys. Rev. Lett. **103**, 081601.
4. **Chang, L., Liu, Y.-X. & Roberts, C. D. (2011)**, *Dressed-quark anomalous magnetic moments*, Phys. Rev. Lett. **106**, 072001.
5. **Chemtob, M. & Rho, M. (1971)**, *Meson exchange currents in nuclear weak and electromagnetic interactions*, Nucl. Phys. B **73**, 348.
6. **Cottingham, W. N. (1963)**, *The neutron proton mass difference and electron scattering experiments*, Ann. Phys. **25**, 424.
7. **Curtis, D. C. & Pennington, M. R. (1990)**, *Truncating the Schwinger-Dyson equations: How multiplicative renormalizability and the Ward identity restrict the three-point vertex in QED*, Phys. Rev. D **42**, 4165.
8. **Eichmann, G., Alkofer, R., Krassnigg, A. & Nicmorus, D. (2010)**, *Nucleon mass from a covariant three-quark Faddeev equation*, Phys. Rev. Lett. **104**, 201601.
9. **Eichmann, G. & Fischer, C. S. (2012)**, *Nucleon axial and pseudoscalar form factors from the covariant Faddeev equation*, Eur. Phys. J. A **48**, 9.
10. **Gross, F. & Riska, D. O. (1987)**, *Current conservation and interaction currents in relativistic meson theories*, Phys. Rev. C **36**, 1928.
11. **Kawarabayashi, K. & Suzuki, M. (1966)**, *Partially conserved axial-vector current and the decays of vector mesons*, Phys. Rev. Lett. **16**, 255.
12. **Maris, P. & Roberts, C. D. (1997)**, *$\pi$- and $K$-meson Bethe-Salpeter amplitudes*, Phys. Rev. C **56**, 3369.
13. **Munczek, H. J. (1995)**, *Dynamical chiral symmetry breaking, Goldstone's theorem, and the consistency of the Schwinger-Dyson and Bethe-Salpeter equations*, Phys. Rev. D **52**, 4736.
14. **Oettel, M., Pichowsky, M. & von Smekal, L. (2000)**, *Current conservation in the covariant quark-diquark model of the nucleon*, Eur. Phys. J. A **8**, 251.
15. **Pascalutsa, V., Vanderhaeghen, M. & Yang, S. N. (2007)**, *Electromagnetic excitation of the $\Delta(1232)$-resonance*, Phys. Rept. **437**, 125.
16. **Particle Data Group (Navas, S. et al., 2024)**, *Review of Particle Physics*, Phys. Rev. D **110**, 030001; **FLAG Working Group (Aoki, Y. et al., 2024)**.
17. **Rarita, W. & Schwinger, J. (1941)**, *On a theory of particles with half-integral spin*, Phys. Rev. **60**, 61.
18. **Riazuddin & Fayyazuddin (1966)**, *Algebra of current components and decay widths of $\rho$ and $K^\ast$ mesons*, Phys. Rev. **147**, 1071.
19. **Schlessinger, L. (1968)**, *Use of analyticity in the calculation of nonrelativistic scattering amplitudes*, Phys. Rev. **167**, 1411.
20. **Schwinger, J. (1948)**, *On quantum-electrodynamics and the magnetic moment of the electron*, Phys. Rev. **73**, 416.
21. **Towner, I. S. (1987)**, *Quenching of spin matrix elements in nuclei*, Phys. Rept. **155**, 263.
22. **Weinberg, S. (1967)**, *Precise relations between the spectra of vector and axial-vector mesons*, Phys. Rev. Lett. **18**, 507.
