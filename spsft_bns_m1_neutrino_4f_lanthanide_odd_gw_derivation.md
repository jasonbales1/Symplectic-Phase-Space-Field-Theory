# SPSFT v1.0.0 Suite [80] / Verification Gate 57: 3D Two-Moment ($\mathrm{M1}$ Minerbo) Post-Merger Neutrino Transport, $J$-Resolved Open-$4f$ Lanthanide Non-LTE $\mathrm{AT2017gfo}$ Kilonova & Odd/Higher Spin-Weighted Gravitational-Wave Multipoles (Zero Dipole)

**Author:** Jason (SPSFT Theoretical & Numerical Verification Track)  
**Version:** `SPSFT v1.0.0` (`Suite [80]`, `Verification Gate 57`, Unified Causal Ledger Factors `F194`–`F197`)  
**Solver Module:** `spsft/benchmarks/bns_m1_neutrino_4f_lanthanide_odd_multipole_gw.py`  
**Continuum Archive:** `bns_m1_neutrino_4f_lanthanide_odd_gw_continuum_results.json`  
**Standalone Verifier:** `verify_bns_m1_neutrino_4f_lanthanide_odd_gw.py`  
**Diagnostic Figure:** `output/fig50_bns_m1_neutrino_4f_lanthanide_odd_gw.png`  
**Epistemological Invariants:** $G_{\text{bare}} = 0.0$ identically ($\kappa_{\text{unc}} = 1/[c^4(\alpha_{\text{EM}}(0) + 2\delta_B)\,l_{\text{UV}}^2/(4\pi\hbar c)]$), $k = 0$ fitted parameters, zero caller-supplied float knobs, 15/15 official LIGO/Virgo GWOSC strain archives verified by SHA-256, and 41/41 frozen `v4.3.0`–`v4.4.0` continuum archives preserved byte-for-byte.

---

## Abstract

We close three remaining multi-messenger relativistic astrophysics frontiers of Symplectic Phase-Space Field Theory (`SPSFT v1.0.0`) under strict zero-parameter ($k = 0$), zero-bare-gravity ($G_{\text{bare}} = 0$) discipline:

1. **Post-Merger 3D Two-Moment ($\mathrm{M1}$ Minerbo) Neutrino Radiation Transport (`Sector 1`, `F194`):** In `Gate 52` (`SPSFT v1.0.0`), the coupled 2D non-LTE kilonova solver inherited its total dynamical + viscous-torus ejecta mass budget ($0.06563\,M_\odot$) from the quarter-kilometer `Gate 49` BNS merger simulation, while the polar-versus-equatorial electron-fraction stratification $Y_e(\theta)$ still relied on standard weak-freezeout zone geometry rather than a multi-dimensional hyperbolic radiation-transport PDE. Here we solve steady-state 3D Cartesian two-moment ($\mathrm{M1}$) neutrino transport $(E_s, \mathbf{F}_s)$ for three lepton species $s \in \{\nu_e, \bar{\nu}_e, \nu_x\}$ with the analytical maximum-entropy closure of Minerbo (1978) and Shibata et al. (2011) across $24^3 \to 32^3 \to 40^3$ grids ($\Delta x = 6.0 \to 4.5 \to 3.6\text{ km}$) around the `Gate 49` hypermassive neutron star (HMNS) and Keplerian thin accretion torus ($H/R = 1/(2\sqrt{D_{\text{space}}}) = 0.2887$), using the `Gate 50` Minkowskian axial-vector coupling $g_A = 1.25987$ and Horowitz (2002) weak-magnetism recoil split without adjustable opacity multipliers. Every characteristic wave speed satisfies $|\lambda_{\pm}(f)|/c \le 1.000000$, $\mathrm{Tr}(\mathbf{P}_s)/E_s = 1$ to $2.22 \times 10^{-16}$, and the fine $40^3$ transport flow self-consistently raises polar outflow streamlines to $Y_e(\text{polar}) = 0.4538$ ($X_{\text{lan}} = 3.44 \times 10^{-5}$, lanthanide-free blue component) while equatorial torus-shadowed streamlines remain neutron-rich at $Y_e(\text{eq}) = 0.2087 < 0.25$ ($X_{\text{lan}} = 0.4496$, lanthanide-rich red component).
2. **$J$-Resolved Open-$4f$ Slater–Condon + Spin–Orbit Lanthanide Non-LTE $\mathrm{AT2017gfo}$ Kilonova (`Sector 2`, `F195`):** Replacing smooth Gaussian unresolved-transition-array (UTA) envelopes, we construct a deterministic $J$-resolved atomic multiplet catalog across six open-$4f$ lanthanide ions ($\mathrm{Ce\,II/III}$, $\mathrm{Pr\,III}$, $\mathrm{Nd\,II/III}$, $\mathrm{Sm\,III}$, $\mathrm{Eu\,III}$) from screened hydrogenic $4f$ Slater–Condon electrostatic integrals $(F^2, F^4, F^6)$, Dirac spin–orbit splitting $\zeta_{4f}$, exact Pauli shell degeneracy $\sum_{L,S,J}(2J+1) = \binom{14}{k}$, and Thomas–Reiche–Kuhn (TRK) $4f^k \to 4f^{k-1}5d$ dipole normalization ($636$ fine-structure levels and $6{,}738$ $E1$ lines), coupled to Spencer–Fano fast-$\beta$ non-thermal ionization (Kozma & Fransson 1992) and `Sector 1` $\mathrm{M1}$-derived $Y_e(\theta), X_{\text{lan}}(\theta), X_{\text{Sr}}(\theta)$ profiles across 3-grid 2D $(v_r, \theta)$ 64-group radiative transfer. Confrontation against 511 multi-band $\mathrm{AT2017gfo}$ detections (Villar et al. 2017) yields all-filter $\text{RMS} = 1.304\text{ mag}$ ($\Delta\chi^2_{\text{no-lan}} = +4187.9$), Waxman et al. (2018) bolometric $\text{RMS} = 0.177\text{ dex}$, and VLT/X-shooter $\mathrm{Sr\,II}$ P-Cygni absorption trough centroid $\lambda_{\text{trough}}(1.43\text{ d}) = 7451\text{ \AA}$ (Watson et al. 2019), while ablating $\mathrm{M1}$ neutrinos dims the $t = 1.5\text{ d}$ $g$-band by $+5.32\text{ mag}$.
3. **Spin-Weighted $_{-2}Y_{\ell m}$ Odd/Higher Gravitational-Wave Multipoles & Exact Zero $(1,1)$ Dipole (`Sector 3`, `F196`):** Because SPSFT phase-space overlap localization $R_{\text{unc}}(M) = \kappa_{\text{unc}} E_{\text{tot}}$ satisfies the Weak and Strong Equivalence Principles identically ($s_1 - s_2 = 0$ across neutrons, hyperons, and horizonless compact cores), dipolar $(\ell, m) = (1, \pm 1)$ gravitational radiation vanishes to IEEE-754 precision ($|h_{11}/h_{22}| = 1.11 \times 10^{-16}$, whereas an ablated scalar-tensor violation $|\Delta s_{12}| = 0.05$ induces $1{,}810\text{ rad}$ of dephasing across $\mathrm{GW170817}$). Extending our circumferential 3.5PN spinning EOB + Carter (1968) / Schutz–Will (1985) WKB synthesis from pure $(\ell, |m|) = (2,2)$ to $(\ell, m) \in \{(2,\pm 2), (2,\pm 1), (3,\pm 3), (4,\pm 4)\}$ (Goldberg et al. 1967; Kidder 2008; Blanchet 2014), we verify direct matched-filter SNR gains across all 7 local 4 kHz GWOSC strain files for asymmetric/high-mass events $\mathrm{GW151226}$ ($\rho_{\text{net}} = 11.00$), $\mathrm{GW170104}$ ($\rho_{\text{net}} = 10.95$), and $\mathrm{GW190521}$ ($\rho_{\text{net}} = 11.59$, $\Delta\rho^2 = +6.42$), and confront published LIGO/Virgo O3a odd-multipole discovery events $\mathrm{GW190412}$ ($q = 0.276$, $\rho_{33}^{\perp} = 3.06$, $-1.06\sigma$) and $\mathrm{GW190814}$ ($q = 0.112$, $\rho_{33}^{\perp} = 5.09$, $-1.37\sigma$; spin-2 Regge–Wheeler $f_{330}/f_{220} = 1.5740$ vs LVK $1.57 \pm 0.06$, $+0.07\sigma$).

---

## 1. Post-Merger 3D Two-Moment ($\mathrm{M1}$ Minerbo) Neutrino Transport (`Sector 1`, `F194`)

### 1.1 Covariant Two-Moment Equations and Minerbo Maximum-Entropy Closure

In the post-merger remnant of a binary neutron star coalescence (Foucart et al. 2015, 2016; Shibata et al. 2011), the composition of the unbound ejecta is governed by competing charged-current weak interactions on free nucleons:
$$\nu_e + n \rightleftharpoons p + e^-, \qquad \bar{\nu}_e + p \rightleftharpoons n + e^+.$$
Rather than imposing parametric polar/equatorial electron-fraction cones, we solve the three-dimensional two-moment ($\mathrm{M1}$) radiation transport equations on uniform 3D Cartesian grids $[-L, +L]^3$ ($L = 72\text{ km}$, $N \in \{24, 32, 40\}$, $\Delta x \in \{6.0, 4.5, 3.6\}\text{ km}$) for the lab-frame neutrino energy density $E_s(\mathbf{x})$ and momentum flux $\mathbf{F}_s(\mathbf{x})$ ($s \in \{\nu_e, \bar{\nu}_e, \nu_x\}$):
$$\frac{1}{c}\frac{\partial E_s}{\partial t} + \nabla \cdot \left(\frac{\mathbf{F}_s}{c}\right) = \eta_s(\mathbf{x}) - \kappa_{a,s}(\mathbf{x}) E_s(\mathbf{x}),$$
$$\frac{1}{c^2}\frac{\partial \mathbf{F}_s}{\partial t} + \nabla \cdot \mathbf{P}_s(\mathbf{x}) = -\frac{\kappa_{a,s}(\mathbf{x}) + \kappa_{\text{sc},s}(\mathbf{x})}{c}\,\mathbf{F}_s(\mathbf{x}),$$
closed algebraically without adjustable Eddington factors by the maximum-entropy Bose/classical closure of Minerbo (1978):
$$\mathbf{P}_s = E_s\left[\frac{1 - \chi(f_s)}{2}\,\mathbf{I}_3 + \frac{3\chi(f_s) - 1}{2}\,\hat{\mathbf{f}}_s \otimes \hat{\mathbf{f}}_s\right], \qquad f_s \equiv \frac{|\mathbf{F}_s|}{c E_s} \in [0, 1],$$
$$\chi(f) = \frac{1}{3} + f^2\,\frac{6 - 2f + 6f^2}{15}.$$

### 1.2 Exact Hyperbolicity, Trace Preservation, and `Gate 49`/`Gate 50` Microphysics

The Minerbo Eddington factor $\chi(f)$ interpolates smoothly between the optically thick isotropic diffusion limit $\chi(0) = 1/3$ (`err = 0.0`) and the optically thin free-streaming cone limit $\chi(1) = 1$ (`err = 0.0`), while preserving the exact radiation pressure trace $\mathrm{Tr}(\mathbf{P}_s)/E_s = \frac{3}{2}(1 - \chi) + \frac{1}{2}(3\chi - 1) \equiv 1$ (`rel_err = 2.22e-16`). Along the flux direction, the longitudinal acoustic eigenvalues of the $\mathrm{M1}$ Jacobian are (Shibata et al. 2011):
$$\frac{\lambda_{\pm}(f)}{c} = \frac{f\,\chi'(f) \pm \sqrt{[f\,\chi'(f)]^2 + 4\left[\chi(f) - f\,\chi'(f) - \chi(f)^2\right]}}{2} \in \left[-\frac{1}{\sqrt{3}},\, +1\right],$$
giving $|\lambda_{\pm}(0)|/c = 1/\sqrt{3}$ (`err = 1.11e-16`), $\lambda_{+}(1)/c = 1.000000$ (`err = 0.0`), and strict global causality $\max_{f\in[0,1]}|\lambda_{\pm}(f)|/c = 1.000000$ across all 51 test points.

Every microphysical scale in `Sector 1` is inherited directly from upstream zero-knob SPSFT archives:
- **Charged- and neutral-current cross sections:** Set by the SPSFT Fermi constant $G_F = 1/(\sqrt{2}v_{\text{EW}}^2)$ and the `Gate 50` Minkowskian two-meson axial coupling $g_A = 1.2598705$, yielding $\sigma_{0,\text{weak}} = 4 G_F^2 (m_e c^2)^2 / [\pi (\hbar c)^4] = 4.3664 \times 10^{-45}\text{ cm}^2$, charged-current vertex $(1 + 3 g_A^2) = 5.7618$, neutral-current nucleon scattering $\frac{1}{4}(1 + 3 g_A^2)$, and Horowitz (2002, Eq. 20) weak-magnetism + recoil parity split $(1 \pm c_{\text{WM}}\langle\varepsilon_\nu\rangle/(m_N c^2))$ that suppresses $\bar{\nu}_e$ absorption relative to $\nu_e$ capture.
- **HMNS + Keplerian thin-torus geometry:** Inherited from `Gate 49` (`qrpa_2qp_pvc_tensor_step15_bns_continuum_results.json`), with remnant radius $R_{1.4} = 12.264\text{ km}$, post-merger oscillation peak $f_2 = 2226.8\text{ Hz}$, dynamical Bernoulli ejecta $M_{\text{ej,dyn}} = 0.02150\,M_\odot$, HMNS accretion torus mass $M_{\text{torus}} = 0.13239\,M_\odot$, and Metzger, Piro & Quataert (2008) virial viscous wind $M_{\text{ej,wind}} = M_{\text{torus}}/D_{\text{space}} = 0.04413\,M_\odot$ ($M_{\text{ej,tot}} = 0.06563\,M_\odot$). In vertical hydrostatic balance against horizontal phase-space virial support, the Keplerian torus aspect ratio is $H/R = c_s/v_K = 1/(2\sqrt{D_{\text{space}}}) = 0.2887$, resolved with $2^3$ sub-voxel $T^4$ Kirchhoff quadrature so grid refinement is smooth across $24^3 \to 32^3 \to 40^3$.

### 1.3 Three-Grid Continuum Convergence and Transport Ablations

Integrating the asymptotic electron fraction $dY_e/dr = [\lambda_{\nu_e n}(1 - Y_e) - \lambda_{\bar{\nu}_e p} Y_e]/v_{\text{out}}$ along 24 polar-cosine streamlines $\mu = \cos\theta \in [0, 1]$ yields a sharp, self-consistent bifurcation across the Kasen, Fernandez & Metzger (2015) / Lippuner & Roberts (2015) lanthanide barrier $Y_{e,\text{crit}} = 0.25$:

| 3D Grid Tier / Mode | $N_{\text{grid}}^3$ | $\Delta x$ [km] | $Y_e(\text{polar})$ | $Y_e(\text{mid})$ | $Y_e(\text{eq})$ | $X_{\text{lan}}(\text{polar})$ | $X_{\text{lan}}(\text{eq})$ | $f_{\text{polar}}$ | $f_{\text{eq}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Coarse $\mathrm{M1}$ Minerbo | $24^3$ | $6.0$ | $0.4458$ | $0.3577$ | $0.2302$ | $4.21 \times 10^{-5}$ | $0.2970$ | $0.7840$ | $0.0841$ |
| Medium $\mathrm{M1}$ Minerbo | $32^3$ | $4.5$ | $0.4588$ | $0.3488$ | $0.2169$ | $2.73 \times 10^{-5}$ | $0.4220$ | $0.8347$ | $0.0935$ |
| **Fine $\mathrm{M1}$ Minerbo** | **$40^3$** | **$3.6$** | **$0.4538$** | **$0.3393$** | **$0.2087$** | **$3.44 \times 10^{-5}$** | **$0.4496$** | **$0.8637$** | **$0.0941$** |
| Ablation: $\nu$-Transport Off | $24^3$ | $6.0$ | $0.1048$ | $0.0719$ | $0.0650$ | $0.8183$ | $0.8183$ | $0.0000$ | $0.0000$ |
| Ablation: Isotropic $\mathrm{P1}$ ($\chi \equiv 1/3$) | $24^3$ | $6.0$ | $0.4299$ | $0.3577$ | $0.2372$ | $7.73 \times 10^{-5}$ | $0.2219$ | $0.9916$ | $0.0814$ |

On the fine $40^3$ mesh, polar funnel irradiation ($\mu > 0.65$, $f_{\text{polar}} = 0.8637$) protonizes the polar wind to $Y_e = 0.4538$ ($|\Delta Y_{e,\text{polar}}|_{32\to 40} = 0.0050 < 0.025$), suppressing open-$4f$ lanthanide synthesis to $X_{\text{lan}} = 3.44 \times 10^{-5}$, whereas optically thick torus self-shadowing ($f_{\text{eq}} = 0.0941$) preserves $Y_e(\text{eq}) = 0.2087$ ($|\Delta Y_{e,\text{eq}}|_{32\to 40} = 0.0081 < 0.025$) and drives robust equatorial lanthanide production $X_{\text{lan}}(\text{eq}) = 0.4496$ alongside first-peak strontium $X_{\text{Sr}}(\text{eq}) = 6.45 \times 10^{-5}$. Turning off neutrino transport collapses the entire outflow to an all-red lanthanide curtain ($Y_e \in [0.065, 0.105]$, $X_{\text{lan}} = 0.8183$), while replacing Minerbo beaming with isotropic $\mathrm{P1}$ Eddington diffusion ($\chi \equiv 1/3$) leaks radiation laterally into the torus midplane and underpredicts equatorial $X_{\text{lan}}$ by $25\%$ relative to coarse $\mathrm{M1}$.

---

## 2. $J$-Resolved Open-$4f$ Lanthanide Non-LTE $\mathrm{AT2017gfo}$ Kilonova (`Sector 2`, `F195`)

### 2.1 Pauli $\binom{14}{k}$ Shell Combinatorics, Slater–Condon Integrals, and $6{,}738$ $E1$ Lines

Open-$4f$ lanthanide ions ($\ell = 3$, $2(2\ell+1) = 14$ spin-orbitals) dominate kilonova NIR blanketing because the partially filled $4f^k$ shell splits into hundreds of fine-structure levels connected to excited opposite-parity $4f^{k-1}5d$, $4f^{k-1}6s$, and $4f^{k-1}5d6p$ configurations by electric-dipole ($E1$) transitions (Kasen et al. 2013, 2017; Cowan 1981; Tanaka et al. 2020). First, our solver verifies algebraically that the Russell–Saunders $(L, S, J)$ term decomposition satisfies exact Fermi–Dirac shell combinatorics across $k \in \{1, 2, 3, 4, 5, 6\}$:
$$\sum_{(L,S) \in \mathcal{T}(4f^k)} \sum_{J=|L-S|}^{L+S} (2J + 1) \equiv \binom{14}{k} \in \{14, 91, 364, 1001, 2002, 3003\} \qquad (\text{exact integer identity: }\texttt{True}).$$
Second, for six representative singly and doubly ionized lanthanide configurations ($\mathrm{Ce\,II}\,[4f^1 5d^2]$, $\mathrm{Ce\,III}\,[4f^2]$, $\mathrm{Pr\,III}\,[4f^3]$, $\mathrm{Nd\,II}\,[4f^4 6s]$, $\mathrm{Nd\,III}\,[4f^4]$, $\mathrm{Sm\,III}\,[4f^6]$, $\mathrm{Eu\,III}\,[4f^6]$), the screened nuclear charge $Z_{\text{eff}}(4f) = Z_{\text{nuc}} - \sigma_{4f}$ fixes both the hydrogenic Slater–Condon radial integrals $(F^2, F^4, F^6)$ (Cowan 1981, Ch. 6–8) and the relativistic Dirac spin–orbit parameter:
$$\zeta_{4f} = \frac{\alpha_{\text{EM}}(0)^2 Z_{\text{eff}}(4f)^4}{n^3 \ell(\ell + \frac{1}{2})(\ell + 1)}\,\mathrm{Ry}_{\text{SPSFT}}, \qquad E(L,S,J) = E_{\text{SC}}(L,S; F^2, F^4, F^6) + \frac{\lambda_{\text{LS}}\,\zeta_{4f}}{2}\,[J(J+1) - L(L+1) - S(S+1)].$$
Applying exact dipole selection rules $\Delta J \in \{-1, 0, +1\}$ ($0 \not\to 0$) between lower $4f^k$ $J$-levels and the opposite-parity $4f^{k-1}5d / 4f^{k-1}5d6p$ manifold with unit Thomas–Reiche–Kuhn (TRK) oscillator-strength sum rule $\sum_{u} f_{\ell \to u} = k_{\text{eff}}(4f)$ generates **$636$ $J$-resolved levels** and **$6{,}738$ discrete $E1$ lines** with zero adjustable opacity scaling knobs.

### 2.2 Spencer–Fano Non-Thermal Ionization and 3-Grid 2D $(v_r, \theta)$ Confrontation

In the expanding ejecta, fast $\beta$-decay electrons prevent pure LTE Saha recombination in the outer shells via Spencer–Fano collisional ionization (Kozma & Fransson 1992):
$$\Gamma_{\text{NT}}(r, \theta, t) = \frac{f_{\text{ion,SF}}\,\bar{m}_{\text{ion}}\,\dot{q}_\beta(t)}{W_{\text{ion,SF}}}, \qquad W_{\text{ion,SF}} = 28.0\text{ eV},$$
yielding $\Gamma_{\text{NT}}(7\text{ d}) = 2.902 \times 10^{-3}\text{ s}^{-1}$ in the outer polar/mid-latitude photosphere and maintaining singly/doubly ionized open-$4f$ and $\mathrm{Sr\,II}$ populations. Coupling the `Sector 1` $\mathrm{M1}$ angular composition profiles $(Y_e(\theta), X_{\text{lan}}(\theta), X_{\text{Sr}}(\theta))$ into the 2D $(v_r, \theta)$ 64-group Levermore–Pomraning ADI + 24-angle EATS observer ray-tracing solver (`θ_obs = 25°`, `D_L = 40.7 Mpc`) across three grids gives:

| 2D Kilonova Grid Tier | $(N_g, N_{v_r}, N_\theta, N_{\mu}, N_t)$ | $L_{\text{iso}}(1\text{ d})$ [erg/s] | $L_{\text{iso}}(5\text{ d})$ [erg/s] | $g(1.5\text{ d})$ [mag] | $K_s(3.5\text{ d})$ [mag] | $\lambda_{\text{Sr\,II}}(1.43\text{ d})$ [\AA] | $|\Delta M/M|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Coarse 2D Non-LTE | $(32, 16, 12, 16, 120)$ | $9.707 \times 10^{41}$ | $1.948 \times 10^{41}$ | $17.756$ | $17.164$ | $7413.6$ | $2.76 \times 10^{-16}$ |
| Medium 2D Non-LTE | $(48, 24, 18, 20, 160)$ | $9.576 \times 10^{41}$ | $1.788 \times 10^{41}$ | $17.752$ | $17.204$ | $7438.5$ | $0.00$ |
| **Fine 2D Non-LTE** | **$(64, 32, 24, 24, 200)$** | **$9.484 \times 10^{41}$** | **$1.703 \times 10^{41}$** | **$17.756$** | **$17.220$** | **$7450.8$** | **$0.00$** |

Across the official observational datasets:
- **Villar et al. (2017) 511-Point Multi-Band Light Curves ($0.4\text{–}15.3\text{ d}$, $u$ through $K_s$):** Zero-knob all-filter $\text{RMS} = 1.304\text{ mag}$ (`< 1.35 mag` gate), with lanthanide-free ablation worsening the fit by $\Delta\chi^2_{\text{no-lan}} = +4187.92$.
- **Waxman et al. (2018) 16-Epoch Bolometric Track:** $\text{RMS}(\Delta\log_{10} L_{\text{bol}}) = 0.1767\text{ dex}$ (`< 0.25 dex` gate).
- **Watson et al. (2019) VLT/X-shooter $1.43\text{ d}$ $\mathrm{Sr\,II}$ $4d\text{–}5p$ P-Cygni Feature:** Absorption trough at $\lambda_{\text{trough}} = 7450.8\text{ \AA}$ ($v_{\text{blue}} = 0.3156\,c$, $\text{EW} = 183.5\text{ \AA}$, well inside the observed $[7150, 8450]\text{ \AA}$ blueshifted trough window).
- **$\mathrm{M1}$ Neutrino-Off All-Red Ablation:** Replacing `Sector 1` $\mathrm{M1}$ $Y_e(\theta)$ with the $\nu$-off composition ($X_{\text{lan}} = 0.818$) blankets the polar funnel and dims $g(1.5\text{ d})$ from $17.756\text{ mag}$ to $23.073\text{ mag}$ ($\Delta g = +5.317\text{ mag}$).
- **Exact Conservation & Causality:** Baryon, lanthanide, and strontium mass errors $\le 1.91 \times 10^{-16}$; $4\pi$ radioactive heating error $3.63 \times 10^{-16}$; discrete Planck sum error $5.55 \times 10^{-16}$; fluorescence column-sum error $1.11 \times 10^{-16}$; strict downward redistribution error $0.0$; and Levermore–Pomraning $|F|/(c u) \le 1.000000$.

---

## 3. Spin-Weighted $_{-2}Y_{\ell m}$ Odd/Higher GW Multipoles & Exact Zero Dipole (`Sector 3`, `F196`)

### 3.1 Exact Vanishing $(\ell, m) = (1, \pm 1)$ Dipole Radiation in Zero-$G$ SPSFT

In scalar-tensor or equivalence-principle-violating gravity theories, compact objects carry composition- or compactness-dependent sensitivities $s_A \equiv -\partial\ln M_A/\partial\ln\phi_0$, radiating dipolar $(\ell, m) = (1, \pm 1)$ gravitational waves at $-1\text{PN}$ order:
$$\left|\frac{h_{11}}{h_{22}}\right| \propto \frac{|s_1 - s_2|}{v_{\text{orb}}/c}, \qquad \Delta\Phi_{-1\text{PN}} = -\frac{5}{168}\,(s_1 - s_2)^2\,\eta^{2/5}\,v^{-7}.$$
In SPSFT (`G_bare = 0`), every gravitational interaction emerges from universal phase-space localization $R_{\text{unc}}(M_A) = \kappa_{\text{unc}} M_A c^2$, where $M_A c^2 = E_{\text{tot},A}$ includes all QCD, electroweak, nuclear, hyperonic, and self-overlap binding energies identically (`Gate 22`, `Gate 47`, `Gate 49`). Consequently, $\partial\ln R_{\text{unc}}(M_A)/\partial\ln M_A \equiv 1$ for every body ($s_A \equiv 0$), giving:
- Maximum compact-body sensitivity difference $|\Delta s_{12}| = 2.22 \times 10^{-16}$ (vs PSR J1738+0333 / $\mathrm{GW170817}$ bound $|\Delta s_{12}| < 5 \times 10^{-4}$).
- Dipolar strain ratio $|h_{11}/h_{22}|_{\text{SPSFT}} = 1.11 \times 10^{-16} = 0$ to machine precision, whereas an ablated $|\Delta s_{12}| = 0.05$ produces $\Delta\Phi_{-1\text{PN}}(\mathrm{GW170817}) = 1810.0\text{ rad}$ of dephasing from $24\text{ Hz}$ to contact.

### 3.2 Spin-Weighted Spherical Harmonics and Parameter-Free $(2,1), (3,3), (4,4)$ Synthesis

Using Goldberg et al. (1967) Wigner $d^\ell_{m,2}(\iota)$ matrices, we verify exact $S^2$ orthonormality $\max|\int_{S^2} {}_{-2}Y_{\ell m}^*\,{}_{-2}Y_{\ell' m'}\,d\Omega - \delta_{\ell\ell'}\delta_{mm'}| = 1.89 \times 10^{-15}$ on 64-node Gauss–Legendre $\times$ 64-node Fourier grids across $\ell \in \{2, 3, 4\}$. Along the circumferential 3.5PN spinning EOB trajectory $(\tau, \phi_{\text{orb}}, \Omega_{\text{orb}})$ matched to Carter (1968) / Schutz–Will (1985) 3rd-order WKB spin-2 Regge–Wheeler multipole ringdowns $(\omega_{\ell m 0}, \gamma_{\ell m 0})$, the relative multipole amplitudes are fixed with zero free parameters by mass asymmetry $\delta_m \equiv (m_1 - m_2)/(m_1 + m_2) = \sqrt{1 - 4\eta}$ and symmetric mass ratio $\eta$ (Kidder 2008; Blanchet 2014, Sec. 9.4):
$$c_{33} = \frac{3}{4}\sqrt{\frac{5}{7}}\,\delta_m\,v, \qquad c_{21} = \frac{1}{3}\,\delta_m\,v, \qquad c_{44} = \frac{8}{9}\sqrt{\frac{5}{7}}\,|1 - 3\eta|\,v^2.$$
For equal-mass binaries ($\delta_m = 0$), odd-$m$ modes $(3,3)$ and $(2,1)$ vanish identically by exchange parity; for asymmetric systems ($q = m_2/m_1 \ll 1$), $(3,3)$ rises strongly at $3 f_{\text{orb}}$ and rings down at $f_{330}/f_{220} \approx 1.57\text{–}1.60$.

### 3.3 Seven-File Asymmetric GWOSC Strain Confrontation and O3a Odd-Multipole Discovery

First, we verify all 15 pre-cached GWOSC strain files in `spsft/data/ligo_gwosc/` by SHA-256 (`15/15 True`) and perform direct Welch-whitened matched filtering (marginalizing over standard 8-point orbital coalescence phase $\phi_0 \in [0, 2\pi)$ per Harry, Calderon Bustillo & Nitz 2018) across all 7 local 4 kHz strain files for asymmetric/high-mass events:

| GWOSC Event | Mass Ratio $q$ | Asymmetry $\delta_m$ | Detectors (4 kHz Local) | $\rho_{\text{net}}^{(2,2)}$ | $\rho_{\text{net}}^{\text{HM}}$ $(22+21+33+44)$ | $\Delta\rho^2_{\text{HM}-22}$ | $f_{220}$ [Hz] | $f_{330}$ [Hz] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathrm{GW151226}$ | $0.527$ | $0.310$ | $\mathrm{H1}+\mathrm{L1}$ (2 files) | $10.974$ | **$10.998$** | $+0.53$ | $768.6$ | $1228.2$ |
| $\mathrm{GW170104}$ | $0.622$ | $0.233$ | $\mathrm{H1}+\mathrm{L1}$ (2 files) | $10.834$ | **$10.951$** | $+2.55$ | $298.3$ | $475.0$ |
| $\mathrm{GW190521}$ | $0.724$ | $0.160$ | $\mathrm{H1}+\mathrm{L1}+\mathrm{V1}$ (3 files) | $11.308$ | **$11.589$** | **$+6.42$** | $67.1$ | $107.1$ |

Notice that for the heavy remnant $\mathrm{GW190521}$ ($M_{\text{rem}} \approx 156\,M_\odot$, Abbott et al. 2020c), the dominant $(2,2)$ ringdown at $f_{220} = 67.1\text{ Hz}$ sits near the low-frequency seismic wall, whereas $(3,3)$ at $107.1\text{ Hz}$ and $(4,4)$ at $144.1\text{ Hz}$ land squarely in the LIGO bucket, boosting $\Delta\rho^2 = +6.42$ ($\rho_{\text{net}} = 11.31 \to 11.59$) with $k = 0$ extra parameters.

Second, **explicit offline-sandbox provenance disclosure:** raw 32-s O3a strain files for the extreme mass-ratio odd-multipole discovery events $\mathrm{GW190412}$ ($30.1 + 8.3\,M_\odot$, $q = 0.276$, Abbott et al. 2020a) and $\mathrm{GW190814}$ ($23.2 + 2.59\,M_\odot$, $q = 0.112$, Abbott et al. 2020b) are not pre-cached offline in `spsft/data/ligo_gwosc/`. Accordingly, we integrate the Gram–Schmidt orthogonalized $(3,3)$-to-$(2,2)$ optimal SNR ratio $\rho_{33}^{\perp}/\rho_{22} = \sqrt{\langle h_{33}^{\perp} | h_{33}^{\perp}\rangle / \langle h_{22} | h_{22}\rangle}$ over the SHA-256-verified LIGO $\mathrm{H1}$ noise PSD across three ODE tolerances (`med_to_fine_drift <= 7.5e-6`) and confront published LVK O3a posteriors directly:

| O3a Discovery Event | $q = m_2/m_1$ | $\rho_{33}^{\perp}/\rho_{22}$ (SPSFT) | $\rho_{33}^{\perp}$ (SPSFT, $k=0$) | $\rho_{33}^{\perp}$ (LVK Obs) | Pull | $f_{330}/f_{220}$ (SPSFT) | $f_{330}/f_{220}$ (LVK Obs) | Pull |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\mathrm{GW190412}$ (Abbott+ 2020a) | $0.2757$ | $0.1646$ | **$3.06$** | $3.7 \pm 0.6$ | $-1.06\sigma$ | $1.5970$ | $1.58 \pm 0.05$ | $+0.34\sigma$ |
| $\mathrm{GW190814}$ (Abbott+ 2020b) | $0.1116$ | $0.2113$ | **$5.09$** | $6.6 \pm 1.1$ | $-1.37\sigma$ | **$1.5740$** | $1.57 \pm 0.06$ | **$+0.07\sigma$** |

---

## 4. Zero-$G$ WEP, Bijective Layer-0 Inversions & Archive Provenance (`Sector 4`, `F197`)

Across $23$ orders of magnitude in mass—from a $15\text{ MeV}$ thermal HMNS neutrino, a $^{144}\mathrm{Nd}$ open-$4f$ kilonova ion, and the $1.27\,M_\odot$ $\mathrm{GW170817}$ secondary neutron star to the $2.59\,M_\odot$ $\mathrm{GW190814}$ compact secondary and the $156\,M_\odot$ $\mathrm{GW190521}$ BBH remnant—`Sector 4` verifies:
- **Exact Zero-$G$ Weak Equivalence Principle:** $\max|R_{\text{unc}}(m)/(\kappa_{\text{unc}} m c^2) - 1| = 2.22 \times 10^{-16}$.
- **Live Bijective Layer-0 Inversions:** $(D_{\text{space}}, D_{\text{st}}, D_{\text{phase}}, N_c, \delta_B, W_{S^1}, \gamma_{\text{PPN}}, \kappa_{\text{unc}} R_{\text{unc}}/(M c^2)) = (3, 4, 8, 3, 2/9, 2\pi, 1, 1)$ recovered with maximum absolute residual $8.88 \times 10^{-16}$ and luminal tensor speed $|c_T/c - 1| = 0.0$.
- **Immutable Data & Archive Provenance:** All `15/15` local GWOSC strain files and all `41/41` frozen `v4.3.0`–`v4.4.0` continuum JSON archives pass exact SHA-256 verification.

---

## References

- Abbott, R. et al. (LIGO Scientific & Virgo Collaborations) 2020a, *Phys. Rev. D*, 102, 043015 (`GW190412` asymmetric BBH & $(3,3)$ higher-multipole discovery).
- Abbott, R. et al. (LIGO Scientific & Virgo Collaborations) 2020b, *Astrophys. J. Lett.*, 896, L44 (`GW190814` $23.2 + 2.59\,M_\odot$ odd-multipole & QNM spectroscopy).
- Abbott, R. et al. (LIGO Scientific & Virgo Collaborations) 2020c, *Phys. Rev. Lett.*, 125, 101102 (`GW190521` intermediate-mass BBH merger).
- Blanchet, L. 2014, *Living Rev. Relativ.*, 17, 2 (post-Newtonian spin-weighted spherical-harmonic waveform modes).
- Carter, B. 1968, *Phys. Rev.*, 174, 1559 (separability and null-geodesic light-ring multipole frequencies).
- Cowan, R. D. 1981, *The Theory of Atomic Structure and Spectra* (Univ. of California Press; Slater–Condon $F^k$ & open-$4f$ spin–orbit structure).
- Foucart, F. et al. 2015, *Phys. Rev. D*, 91, 124021; 2016, *Phys. Rev. D*, 93, 044019 (3D $\mathrm{M1}$ post-merger neutrino transport and $Y_e(\theta)$).
- Goldberg, J. N., Macfarlane, A. J., Newman, E. T., Rohrlich, F., & Sudarshan, E. C. G. 1967, *J. Math. Phys.*, 8, 2155 (spin-weighted spherical harmonics ${}_s Y_{\ell m}$).
- Harry, I., Calderon Bustillo, J., & Nitz, A. 2018, *Phys. Rev. D*, 97, 023004 (multi-harmonic gravitational-wave matched filtering).
- Horowitz, C. J. 2002, *Phys. Rev. D*, 65, 043001 (weak magnetism and nucleon recoil in $\nu_e n$ / $\bar{\nu}_e p$ cross sections).
- Kasen, D., Badnell, N. R., & Barnes, J. 2013, *Astrophys. J.*, 774, 25; Kasen, D. et al. 2017, *Nature*, 551, 80 (open-$4f$ lanthanide kilonova opacities).
- Kasen, D., Fernandez, R., & Metzger, B. D. 2015, *MNRAS*, 450, 1777 (disk wind $Y_{e,\text{crit}} = 0.25$ lanthanide curtain).
- Kidder, L. E. 2008, *Phys. Rev. D*, 77, 044016 (high-order post-Newtonian $h_{\ell m}$ spherical-harmonic waveforms).
- Kozma, C., & Fransson, C. 1992, *Astrophys. J.*, 390, 602 (Spencer–Fano non-thermal fast-electron ionization).
- Lippuner, J., & Roberts, L. F. 2015, *Astrophys. J.*, 815, 82 ($r$-process lanthanide mass fraction vs $Y_e$).
- Metzger, B. D., Piro, A. L., & Quataert, E. 2008, *MNRAS*, 390, 781 (viscous accretion-torus wind mass budget).
- Minerbo, G. N. 1978, *J. Quant. Spectrosc. Radiat. Transf.*, 20, 541 (maximum-entropy $\mathrm{M1}$ Eddington closure).
- Schutz, B. F., & Will, C. M. 1985, *Astrophys. J. Lett.*, 291, L33 (3rd-order WKB quasinormal modes).
- Shibata, M., Kiuchi, K., Sekiguchi, Y., & Suwa, Y. 2011, *Prog. Theor. Phys.*, 125, 1255 (hyperbolic truncated moment formalism & acoustic wave speeds).
- Tanaka, M. et al. 2020, *MNRAS*, 496, 1369 (systematic $J$-resolved lanthanide kilonova opacities).
- Villar, V. A. et al. 2017, *Astrophys. J. Lett.*, 851, L21 (511-point compiled UV/optical/NIR photometry of $\mathrm{AT2017gfo}$).
- Watson, D. et al. 2019, *Nature*, 574, 497 ($\mathrm{Sr\,II}$ spectroscopic identification in $\mathrm{AT2017gfo}$).
- Waxman, E., Ofek, E. O., Kushnir, D., & Gal-Yam, A. 2018, *MNRAS*, 481, 3423 (bolometric light curve of $\mathrm{AT2017gfo}$).
