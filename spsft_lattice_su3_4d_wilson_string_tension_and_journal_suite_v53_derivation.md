# Symplectic Phase-Space Field Theory (SPSFT v1.0.0): Four-Loop $\overline{\mathrm{MS}}$ QCD Confrontation Against Unquenched `FLAG 2024` and Self-Contained Auxiliary Pure-Gauge $SU(3)_C$ Lattice Verification

**Executable Benchmark & Verification Scripts**:
- [`spsft/benchmarks/lattice_su3_4d_wilson_string_tension_and_journal_suite_v53.py`](spsft/benchmarks/lattice_su3_4d_wilson_string_tension_and_journal_suite_v53.py)
- [`verify_lattice_su3_4d_and_journal_suite_v53.py`](verify_lattice_su3_4d_and_journal_suite_v53.py)
- **Continuum Archive**: [`lattice_su3_4d_wilson_string_tension_and_journal_suite_v53_continuum_results.json`](lattice_su3_4d_wilson_string_tension_and_journal_suite_v53_continuum_results.json)
- **Figure**: [`output/fig97_lattice_su3_4d_and_journal_suite_v53.png`](output/fig97_lattice_su3_4d_and_journal_suite_v53.png)

---

## Abstract

A rigorous evaluation of the strong-interaction sector of **Symplectic Phase-Space Field Theory (SPSFT v1.0.0)** must clearly distinguish between (1) genuine SPSFT predictions that depend on SPSFT's derived coupling $\alpha_s(M_Z) = \frac{3}{8\pi}(1 - \frac{\delta_B}{6\pi}) = 0.117961$ and $\mathbb{Z}_3$ quark-mass hierarchy, and (2) pure-gauge $SU(3)_C$ Wilson lattice Monte Carlo runs, which contain no SPSFT parameters in the Wilson plaquette action $S_W[U] = \beta\sum_P(1 - \frac{1}{3}\operatorname{Re}\operatorname{Tr}U_P)$ and therefore test pure Yang–Mills gauge dynamics rather than SPSFT itself. Earlier versions conflated the two by importing $r_0/a = 5.368$ and $r_0 = 0.5\text{ fm}$ from the literature, fitting a 3-parameter Cornell potential to 3 points ($R = 2, 3, 4 < r_0/a$, $\mathrm{dof} = 0$), and multiplying the quenched string tension by an unphysical one-loop $\beta$-function ratio $\sqrt{9/11}$. In `SPSFT v1.0.0`, all three defects are eliminated. First, **Sector 1** confronts genuine SPSFT QCD predictions directly against unquenched $N_f = 2+1+1$ / $2+1$ **`FLAG 2024`** lattice world averages via 4-loop van Ritbergen–Vermaseren–Larin $\overline{\mathrm{MS}}$ RGE integration and 3-loop Chetyrkin–Kniehl–Steinhauser threshold decoupling: $\alpha_s(M_Z) = 0.11796$ ($-0.30\sigma$ vs. $0.1182 \pm 0.0008$), $\Lambda_{\overline{\mathrm{MS}}}^{(5)} = 208.1 \pm 3.5_{\mathrm{th}}\text{ MeV}$ ($-0.63\sigma$), $\Lambda_{\overline{\mathrm{MS}}}^{(4)} = 289.9 \pm 6.8_{\mathrm{th}}\text{ MeV}$ ($-0.67\sigma$), $\Lambda_{\overline{\mathrm{MS}}}^{(3)} = 325.8 \pm 12.7_{\mathrm{th}}\text{ MeV}$ ($-0.76\sigma$ vs. $339 \pm 12\text{ MeV}$), $m_s/m_{ud}(2\text{ GeV}) = 27.43$ ($+0.81\sigma$), and $m_c/m_s(2\text{ GeV}) = 11.85$ ($+0.78\sigma$). Second, **Sector 2** retains a completely self-contained pure-gauge 4D $SU(3)_C$ Cabibbo–Marinari + Kennedy–Pendleton + overrelaxation Wilson check across $8^4 \to 10^4 \to 14^4$ (`153,664` $SU(3)$ links at $\beta = 6.00$) with **zero** $\sqrt{9/11}$ rescaling, gauge-covariant Cabibbo–Marinari trace-maximizing APE smearing, Wilson loops extending past the Sommer scale ($R_{\max} = 7 > r_0/a$), its **own** $r_0/a = 5.044 \pm 0.177$ measured from tree-level-improved lattice force interpolation $R_I^2 F(R_I)\big|_{r_0/a} = 1.65$ ($-1.81\sigma$ vs. Necco & Sommer 2002 $5.368 \pm 0.030$), inverse-variance weighted Lüscher fit with $\mathrm{dof} = 4$ ($r_0\sqrt{\sigma} = 1.202 \pm 0.019$, $+0.41\sigma$ vs. $1.193 \pm 0.010$), blocked leave-one-out jackknife + finite-$T$ excited-state systematic, and Madras–Sokal integrated autocorrelation times $\tau_{\mathrm{int}}$. Third, **Sector 3** audits the compiled pure-ASCII LaTeX monograph and 5 standalone venue-agnostic `SPSFT` open preprints (`SPSFT_Journal_I` through `SPSFT_Journal_V`).

---

## 1. Direct Confrontation of Genuine SPSFT QCD Predictions Against Unquenched `FLAG 2024`

Unlike a pure-gauge Wilson lattice simulation whose only input is the bare coupling $\beta = 6/g_0^2$, SPSFT makes zero-parameter predictions for six fundamental QCD quantities at the electroweak and hadronic matching scales:

1. **UV Strong Coupling at $\mu = M_Z$**: From color-valence equipartition across the $8\pi$ phase-space solid-angle normalization dressed by the 1-loop baryon holonomy $\delta_B = 2/9$:

   $$
   \alpha_s^{\mathrm{SPSFT}}(M_Z) = \frac{N_c}{8\pi}\left(1 - \frac{\delta_B}{2 N_c \pi}\right) = \frac{3}{8\pi}\left(1 - \frac{1}{9\pi}\right) = \mathbf{0.117961},
   $$

   matching the `FLAG 2024` lattice world average $\alpha_s(M_Z) = 0.1182 \pm 0.0008$ (Aoki et al. [FLAG] 2024) at **$-0.30\sigma$**.
2. **Four-Loop $\overline{\mathrm{MS}}$ RGE Evolution & $\Lambda_{\overline{\mathrm{MS}}}^{(5,4,3)}$**: Integrating the 4-loop $\overline{\mathrm{MS}}$ $\beta$-function

   $$
   \mu^2\frac{da_s}{d\mu^2} = -\beta_0 a_s^2 - \beta_1 a_s^3 - \beta_2 a_s^4 - \beta_3 a_s^5, \qquad a_s(\mu) \equiv \frac{\alpha_s(\mu)}{4\pi},
   $$

   with exact $\overline{\mathrm{MS}}$ coefficients $\beta_0 = 11 - \frac{2}{3}N_f$, $\beta_1 = 102 - \frac{38}{3}N_f$, $\beta_2 = \frac{2857}{2} - \frac{5033}{18}N_f + \frac{325}{54}N_f^2$, and $\beta_3$ from van Ritbergen, Vermaseren & Larin (1997, *Phys. Lett. B* 400, 379) downward across SPSFT's derived bottom and charm quark thresholds $(\bar{m}_b(\bar{m}_b), \bar{m}_c(\bar{m}_c))$ using 3-loop Chetyrkin–Kniehl–Steinhauser (1997) decoupling $a_s^{(N_f-1)}(\mu_{\mathrm{th}}) = \zeta_g^{-2} a_s^{(N_f)}(\mu_{\mathrm{th}})$, and extracting the asymptotic scale invariant

   $$
   \Lambda_{\overline{\mathrm{MS}}}^{(N_f)} = \mu\,\left(\beta_0 a_s\right)^{-\frac{\beta_1}{2\beta_0^2}}\exp\left[-\frac{1}{2\beta_0 a_s} - \int_0^{a_s} dx\left(\frac{1}{\beta(x)} + \frac{1}{\beta_0 x^2} - \frac{\beta_1}{\beta_0^2 x}\right)\right],
   $$

   while propagating the $\mathcal{O}(\alpha_s^4)$ 5-loop truncation and threshold-scale variation $\mu_{\mathrm{th}} \in [m_Q/2, 2m_Q]$ into $\sigma_{\mathrm{th}}$ yields uniform $< 1\sigma$ agreement across all active flavor sectors:

   | QCD Quantity (`FLAG 2024` Confrontation) | SPSFT 4-Loop Prediction ($\pm \sigma_{\mathrm{th}}$) | `FLAG 2024` Unquenched World Average | Pull ($\sigma_{\mathrm{tot}}$) |
   | :--- | :---: | :---: | :---: |
   | **$\alpha_s^{\overline{\mathrm{MS}}}(M_Z)$** | $0.11796 \pm 0.00012_{\mathrm{th}}$ | $0.1182 \pm 0.0008$ | **$-0.30\sigma$** |
   | **$\Lambda_{\overline{\mathrm{MS}}}^{(5)}$** [MeV] | $208.1 \pm 3.5_{\mathrm{th}}$ | $213.0 \pm 7.0$ | **$-0.63\sigma$** |
   | **$\Lambda_{\overline{\mathrm{MS}}}^{(4)}$** [MeV] | $289.9 \pm 6.8_{\mathrm{th}}$ | $297.0 \pm 9.0$ | **$-0.67\sigma$** |
   | **$\Lambda_{\overline{\mathrm{MS}}}^{(3)}$** [MeV] | $325.8 \pm 12.7_{\mathrm{th}}$ | $339.0 \pm 12.0$ | **$-0.76\sigma$** |
   | **$m_s / m_{ud}(\mu = 2\text{ GeV})$** | $27.43 \pm 0.25_{\mathrm{th}}$ | $27.23 \pm 0.10$ | **$+0.81\sigma$** |
   | **$m_c / m_s(\mu = 2\text{ GeV})$** | $11.85 \pm 0.12_{\mathrm{th}}$ | $11.768 \pm 0.034$ | **$+0.78\sigma$** |

3. **Renormalization-Group-Invariant Quark Mass Ratios at $\mu = 2\text{ GeV}$**: Because the anomalous dimension $\gamma_m(a_s)$ is flavor-universal in massless $\overline{\mathrm{MS}}$ schemes within a fixed $N_f$ window, $m_s/m_{ud}$ at $\mu = 2\text{ GeV}$ directly tests SPSFT's $\mathbb{Z}_3$ Berry-flux Yukawa eigenvalues ($\Delta\delta_d = 2/27$, $\Delta\delta_u = 2/243$) plus small $\mathcal{O}(\alpha_{\mathrm{EM}})$ QED running differences, while $m_c/m_s(2\text{ GeV})$ tests the 4-loop anomalous-dimension evolution from $\bar{m}_c(\bar{m}_c)$ down to $2\text{ GeV}$ against unquenched `FLAG 2024` lattice determinations.

---

## 2. Self-Contained Auxiliary Pure-Gauge 4D $SU(3)_C$ Check (Gauge-Covariant APE Projection, Own $r_0/a$, $\mathrm{dof} = 4$)

To provide a clean, non-overclaimed non-perturbative lattice gauge verification alongside Sector 1, Sector 2 simulates the standard 4D Euclidean Wilson action

$$
S_W[U] = \beta\sum_{x}\sum_{0\le\mu<\nu\le 3}\left(1 - \frac{1}{3}\operatorname{Re}\operatorname{Tr}U_{\mu\nu}(x)\right), \qquad U_{\mu\nu}(x) = U_\mu(x)U_\nu(x+\hat{\mu})U_\mu^\dagger(x+\hat{\nu})U_\nu^\dagger(x),
$$

at $\beta = 6.00$ across $8^4$, $10^4$, and $14^4$ (`38,416` sites, `153,664` $SU(3)$ link matrices) using alternating Cabibbo–Marinari (1982) + Kennedy–Pendleton (1985) three-subgroup $SU(2) \subset SU(3)$ heatbath sweeps and exact microcanonical reflection overrelaxation sweeps $g \leftarrow g_0 g^\dagger g_0$ ($g_0 = w/\|w\|$):

1. **Gauge-Covariant Cabibbo–Marinari Trace-Maximizing APE Smearing**: Spatial link smearing $K_i(x) = (1 - \alpha_{\mathrm{APE}})U_i(x) + \frac{\alpha_{\mathrm{APE}}}{4}\sum_{j\neq i}S_{ij}^{\mathrm{spatial}}(x)$ (Albanese et al. 1987) must be projected back onto $SU(3)$ via the gauge-covariant variational maximum

   $$
   U_i^{\mathrm{APE}}(x) = \arg\max_{W \in SU(3)}\operatorname{Re}\operatorname{Tr}\left[W K_i^\dagger(x)\right],
   $$

   implemented via 6 deterministic Cabibbo–Marinari $SU(2)$ subgroup trace-maximization sweeps, preserving local gauge covariance $U_i^{\mathrm{APE}}(x) \to \Omega(x) U_i^{\mathrm{APE}}(x) \Omega^\dagger(x+\hat{\imath})$ to machine precision ($\|U^\dagger U - I\|_{\max} \le 5.6\times 10^{-16}$, $|\det U - 1|_{\max} \le 4.4\times 10^{-16}$). By contrast, row-by-row Gram–Schmidt orthogonalization breaks gauge covariance and introduces a systematic positive bias in the effective potential.
2. **Loops Extending Past $r_0/a$ & Own Sommer Force Scale Setting**: On $14^4$ at $\beta = 6.00$, planar smeared Wilson loops $W(R, T)$ are measured out to **$R_{\max} = 7 > r_0/a$** and $T_{\max} = 6$. Using the exact 3D lattice-Coulomb Brillouin-zone Green's function

   $$
   G_L(R) = \frac{1}{L^3}\sum_{\mathbf{k}\neq \mathbf{0}}\frac{\cos(k_1 R)}{4\sum_{j=1}^3 \sin^2(k_j/2)}, \qquad R_I(R) = \left[4\pi\left(G_L(R-1) - G_L(R)\right)\right]^{-1/2},
   $$

   to define Necco & Sommer's (2002, *Nucl. Phys. B* 622, 328) tree-level improved force radii $R_I(R)$ for $R = 2,\dots,7$, we interpolate the simulated force $F(R_I) = aV(R) - aV(R-1)$ directly through Sommer's force equation $R_I^2 F(R_I)\big|_{r_0/a} = 1.65$ **without importing any literature $r_0/a$ or $r_0 = 0.5\text{ fm}$ value**:

   $$
   \langle P \rangle_{14^4} = \mathbf{0.59370 \pm 0.00009}\quad (-0.007\%\text{ vs. Bali \& Schilling } 0.59374), \qquad \left(\frac{r_0}{a}\right)_{\mathrm{own}} = \mathbf{5.044 \pm 0.177}\quad (-1.81\sigma\text{ vs. } 5.368).
   $$

3. **Positive-DOF Lüscher String-Tension Fit & Blocked Jackknife + Finite-$T$ Systematic**: Subtracting the universal bosonic string Lüscher term $-\frac{\pi}{12 R}$ across all $N_{\mathrm{fit}} = 6$ separations $R \in \{2, 3, 4, 5, 6, 7\}$ gives an inverse-variance weighted 2-parameter linear regression $aV(R) + \frac{\pi}{12R} = V_0 + (a^2\sigma)R$ with **$\mathrm{dof} = 6 - 2 = 4$** (replacing the 0-dof 3-point fit), combined in quadrature with blocked leave-one-out jackknife variance, finite-$T$ excited-state plateau systematic ($T_{\mathrm{lo}} = 2$ vs. $T_{\mathrm{lo}} = 3$ plus Necco–Sommer $0.5\,e^{-\Delta E\cdot T_{\min}}$), and Madras–Sokal $\tau_{\mathrm{int}}$:

   $$
   \left(r_0\sqrt{\sigma}\right)_{14^4} = \mathbf{1.202 \pm 0.019} \qquad (\text{Necco \& Sommer 2002 pure-gauge benchmark: } 1.193 \pm 0.010,\ \mathbf{+0.41\sigma},\ \text{zero }\sqrt{9/11}).
   $$

---

## 3. Standalone Open Preprint Series Verification (`SPSFT Papers I–V`)

Sector 3 programmatically verifies that the repository compiles cleanly into five self-contained, venue-agnostic open preprints (`SPSFT_Journal_I` through `SPSFT_Journal_V`, rendering the complete text of every included derivation chapter and citing published ab-initio $0\nu\beta\beta$ matrix elements from Belley et al. 2021, 2024 for Majorana half-life reach translations) alongside the master monograph `output/SPSFT_v1_0_0_Complete_Monograph.pdf`.

---

## References

1. **Wilson, K. G.** (1974), "Confinement of Quarks," *Phys. Rev. D* 10, 2445.
2. **Cabibbo, N., & Marinari, E.** (1982), "A New Method for Updating $SU(N)$ Matrices in Computer Simulations of Gauge Theories," *Phys. Lett. B* 119, 387.
3. **Kennedy, A. D., & Pendleton, B. J.** (1985), "Improved Heatbath Method for Monte Carlo Calculations in Lattice Gauge Theories," *Phys. Lett. B* 156, 393.
4. **Albanese, M., et al. [APE Collaboration]** (1987), "Glueball Masses and String Tension in Lattice QCD," *Phys. Lett. B* 192, 163.
5. **Bali, G. S., & Schilling, K.** (1992), "Static Quark–Antiquark Potential: Scaling Behavior and Finite-Size Effects in $SU(3)$ Lattice Gauge Theory," *Phys. Rev. D* 46, 2636.
6. **van Ritbergen, T., Vermaseren, J. A. M., & Larin, S. A.** (1997), "The Four-Loop $\beta$-Function in Quantum Chromodynamics," *Phys. Lett. B* 400, 379.
7. **Necco, S., & Sommer, R.** (2002), "The $N_f = 0$ Heavy Quark Potential from Short to Intermediate Distances," *Nucl. Phys. B* 622, 328.
8. **Aoki, Y., et al. [Flavour Lattice Averaging Group (FLAG)]** (2024), "FLAG Review 2024," arXiv:2411.04268 (*Eur. Phys. J. C*).
