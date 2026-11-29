# SPSFT Foundational Strong-Field Derivation: Boonserm–Visser Exponential Throat Geometry, Non-Stationary EHT Surface Freeze-Out, and Canonical `A1_ADM` 2PN Phasing & Ringdown QNMs vs. `LVK O3+O4a`

**Executable Solver:** [`spsft/benchmarks/spsft_strong_field_throat_eht_and_lvk_o4a.py`](spsft/benchmarks/spsft_strong_field_throat_eht_and_lvk_o4a.py)  
**Standalone Verifier:** [`verify_spsft_strong_field_throat_eht_and_lvk_o4a.py`](verify_spsft_strong_field_throat_eht_and_lvk_o4a.py)  
**Frozen Continuum Archive:** [`spsft_strong_field_throat_eht_and_lvk_o4a_results.json`](spsft_strong_field_throat_eht_and_lvk_o4a_results.json)  
**Diagnostic Figure:** [`output/fig103_spsft_strong_field_throat_eht_lvk_o4a.png`](output/fig103_spsft_strong_field_throat_eht_lvk_o4a.png)

---

> [!IMPORTANT]
> **Architectural Role in `SPSFT Paper I` (Global Single-Chart Exponential Limit vs. Local Darboux Covariant Gluing):**  
> This chapter analyzes the **global flat-Minkowski single-chart exponential limit** ($g_{\mu\nu} = \eta_{\mu\alpha}[\exp(2\hat{\Psi})]^\alpha{}_\nu$, $\Delta \equiv \psi_0 - \psi_s = 0$). In the weak- and intermediate-field regimes ($u = GM/(rc^2) \ll 1$), this single-chart form is exact across 1PN Solar System dynamics and 2.5PN binary-pulsar quadrupole radiation ($\mathcal{C}_{\mathrm{rad}} = 1/5$). When extrapolated into the strong-field horizon regime ($u \sim 1$), however, companion synthesis [`spsft_spinning_throat_2d_pde_and_gw250114_derivation.md`](spsft_spinning_throat_2d_pde_and_gw250114_derivation.md) (`Benchmark [134]`) proves that `LVK O4b GW250114` (`arXiv:2509.08054`) rules out the global flat-chart spinning throat (`227.08 Hz`, `4.88σ–8.22σ`), whereas promoting Williamson's exponential relation to a **local Darboux tangent-fiber principle** ($g_{\mathrm{eff}} = \bar{g}\exp(2\,\delta\hat{\Psi})$ + 4D Lovelock uniqueness + unimodular $\Lambda_{\mathrm{bare}} = 0$, $C = +2$) yields exact Kerr exterior spectroscopy (`250.54 Hz`, `0.20σ`), $a_2^{\mathrm{Darboux}} = 7/4$ at 2PN, and Planck-curvature interior regularization ($r_{\mathrm{core}} \ll r_+$) while preserving `Paper I`'s 4D Macroscopic Firewall.

## 1. Strong-Field Astrophysics & Gravitational-Wave Peer-Review Questions Addressed

Because Symplectic Phase-Space Field Theory (`SPSFT`) dresses Minkowskian phase space with opposite-sign temporal and spatial exponents via Williamson's symplectic eigenvalue theorem, static spherically symmetric sources generate the isotropic exponential line element ($r_{\mathrm{unc}} \equiv G M / c^2$ in `Empirical-G Firewall Mode`, or $\kappa_{\mathrm{unc}} M c^2$ in `Derived Mode`):

$$
ds^2 = -e^{-2 r_{\mathrm{unc}}/r}\,c^2 dt^2 + e^{+2 r_{\mathrm{unc}}/r}\left(dr^2 + r^2 d\theta^2 + r^2\sin^2\theta\,d\phi^2\right).
$$

While this static isotropic exponential line element—originally studied in scalar/tensorial gravity by **Papapetrou (1954, *Z. Phys.* 139, 518)** and **Yilmaz (1958, *Phys. Rev.* 111, 1417)**, and analyzed as a horizonless traversable-wormhole geometry by **Boonserm, Ngampitipan, Simpson & Visser (2018, *Phys. Rev. D* 98, 084048)**—matches General Relativity identically at 1PN ($\gamma_{\mathrm{PPN}} = \beta_{\mathrm{PPN}} = 1$) and, once embedded in SPSFT's unimodular cotangent-bundle tensor $\tilde{\Sigma}_{ij} \in \mathrm{SL}(3,\mathbb{R})/\mathrm{SO}(3)$, reproduces standard GR 2.5PN quadrupole radiation ($\mathcal{C}_{\mathrm{rad}} = 1/5$ via [`spsft_binary_pulsar_quadrupole_derivation.py`](spsft/benchmarks/spsft_binary_pulsar_quadrupole_derivation.py), avoiding pure-scalar Yilmaz wave-zone pathologies), a relativity and strong-field astrophysics referee will test three sharp strong-field consequences where SPSFT departs from GR:

1. **Horizonless Throat Geometry & EHT Shadows:** What is the global spatial geometry inside the photon sphere $r_{\mathrm{ph}} = 2 r_{\mathrm{unc}}$, and do the `M87*` and `Sgr A*` shadow predictions depend on subatomic `Journal IV` inputs?
2. **The Broderick–Loeb–Narayan Steady-State Thermal-Surface Bound (`Sgr A*` & `M87*`):** In a stationary ($\partial_t = 0$) spacetime, Killing energy conservation $\nabla_\mu (T^\mu{}_\nu \xi_{(t)}^\nu) = 0$ implies that gravitational redshift $e^{-2\psi}$ **alone cannot reduce steady-state bolometric luminosity at infinity** if accreting gas thermalizes on a hard stationary crust ($L_\infty^{\mathrm{steady}} = \dot{M}c^2$). How does the exponential metric satisfy the stringent Event Horizon Telescope (`EHT` 2022 Sgr A* Paper VI, *ApJL* **930**, L17: $\epsilon_{\mathrm{surf}} \lesssim 1.8\times 10^{-6}$) infrared luminosity bound without invoking steady-state Killing-flux non-conservation?
3. **Conservative 2PN Binary Phasing (`a_2 = 2` vs. `7/4`) & Ringdown QNMs vs. `LVK O3+O4a`:** Why does the $+6.67\%$ 2PN optical refraction excess ($a_2^{\mathrm{SPSFT}} = 2$ vs. $a_2^{\mathrm{GR}} = 7/4$ for null rays) remain within tight `LVK GWTC-3 + O4a` multi-event bounds ($|\delta\hat{\varphi}_4| \le 0.07$) for massive binary black holes (`GW150914`, `GW190814`, `GW230529`) under a single unambiguous covariant action (`A1_ADM`)?

![Figure 101: Boonserm-Visser Exponential Throat, Sgr A* Hubble-Time Freeze-Out, and Canonical A1_ADM Phasing vs. LVK O4a](output/fig103_spsft_strong_field_throat_eht_lvk_o4a.png)

---

## 2. Sector 1: Boonserm–Visser Minimal Spatial Throat & Empirical-$G$ Firewall EHT Audit

As established analytically for the exponential metric by Boonserm, Ngampitipan, Simpson & Visser (2018, *Phys. Rev. D* **98**, 084048), transforming from the isotropic coordinate $r$ to the physical 2-sphere areal radius $R_{\mathrm{areal}}(r) = \sqrt{g_{\theta\theta}(r)}$ yields:

$$
R_{\mathrm{areal}}(r) = r\,e^{+r_{\mathrm{unc}}/r}, \qquad \frac{d R_{\mathrm{areal}}}{dr} = e^{r_{\mathrm{unc}}/r}\left(1 - \frac{r_{\mathrm{unc}}}{r}\right), \qquad \frac{d^2 R_{\mathrm{areal}}}{dr^2}\bigg|_{r = r_{\mathrm{unc}}} = \frac{e}{r_{\mathrm{unc}}} > 0.
$$

1. **Smooth Minimal-Area Throat Inside the Photon Sphere:** Rather than terminating at a curvature singularity or hard crust outside $r_{\mathrm{unc}}$, $R_{\mathrm{areal}}(r)$ attains a smooth flare-out minimum throat at $r_{\mathrm{throat}} = r_{\mathrm{unc}}$ with physical circumference radius $R_{\mathrm{throat}} = e\,r_{\mathrm{unc}} = 2.71828\,r_{\mathrm{unc}}$, strictly inside the unstable circular photon sphere $\frac{d}{dr}(r e^{2 r_{\mathrm{unc}}/r}) = 0 \implies r_{\mathrm{ph}} = 2\,r_{\mathrm{unc}}$ ($R_{\mathrm{ph}} = 2\sqrt{e}\,r_{\mathrm{unc}} = 3.29744\,r_{\mathrm{unc}}$) and timelike ISCO $r_{\mathrm{ISCO}} = (3 + \sqrt{5})\,r_{\mathrm{unc}} = 5.23607\,r_{\mathrm{unc}}$.
2. **Critical Impact Parameter & Macroscopic Firewall Verification:** Integrating exact 2nd-order null geodesics $\frac{d^2 u}{d\phi^2} = \frac{2}{b^2}e^{4u} - u$ ($u = r_{\mathrm{unc}}/r$) via `DOP853` (`rtol = 1e-12`) confirms logarithmic whirl-orbit divergence at $b_{\mathrm{crit}} = 2e\,r_{\mathrm{unc}} = 5.43656\,r_{\mathrm{unc}}$ ($+4.627\%$ above Schwarzschild $3\sqrt{3}\,r_{\mathrm{unc}}$). Evaluating `Sgr A*` and `M87*` in **Empirical-$G$ Firewall Mode** (`CODATA 2022` $G$, zero `Part IV` inputs) yields $\theta_{\mathrm{sh}}(\mathrm{Sgr\,A^\ast}) = 52.61\,\mu\mathrm{as}$ (`+0.35σ` on the EHT Keck+GRAVITY combined prior; `54.52 μas`, `+1.18σ` on GRAVITY-only) vs. EHT $51.8 \pm 2.3\,\mu\mathrm{as}$ and $\theta_{\mathrm{sh}}(\mathrm{M87^\ast}) = 41.53\,\mu\mathrm{as}$ (`-0.16σ` vs. EHT $42.0 \pm 3.0\,\mu\mathrm{as}$), agreeing with `Derived Mode` to `61.5 ppm` (`< 0.002σ_EHT`).

---

## 3. Sector 2: Closing the Broderick–Loeb–Narayan Objection Without Violating Killing Flux Conservation

We explicitly reject naive steady-state redshift arguments ($L_\infty / L_{\mathrm{acc}} = e^{-2\psi}$): in any stationary ($\partial_t = 0$) geometry, $\nabla_\mu(T^\mu{}_t) = 0$ dictates that steady-state thermalization on a stationary hard surface would re-radiate $L_\infty^{\mathrm{bol}} = \dot{M}c^2$ to infinity. Instead, the exponential metric satisfies the Broderick, Loeb & Narayan (2009, *ApJ* **701**, 1357), Lu et al. (2017, *MNRAS* **468**, 910), and EHT Sgr A* Paper VI (2022, *ApJL* **930**, L17, §5) bounds via two exact mechanisms:

1. **Pure Vacuum Exponential Throat ($\epsilon_{\mathrm{surf}} \equiv 0$):** In the pure exponential solution $\psi(r) = r_{\mathrm{unc}}/r$, there is **no hard surface** at $r \ge r_{\mathrm{unc}}$; accreting plasma traverses the smooth throat $r = r_{\mathrm{unc}}$ advectively just as in an ADAF crossing an event horizon.
2. **UV-Regulated Core at $\psi_{\max} = r_{\mathrm{unc}}/r_{\mathrm{core}} > 1$ — Non-Stationary Hubble-Time Freeze-Out ($\Delta t_{\mathrm{echo}} > t_H$):** Suppose UV phase-space saturation places a reflective or thermalizing boundary deep inside the throat at $\psi_{\max} \gg 1$. Along a radial null ray ($ds^2 = 0 \implies c\,dt = \pm e^{2\psi(r)} dr$), the **coordinate round-trip time** from the photon sphere $r_{\mathrm{ph}} = 2 r_{\mathrm{unc}}$ down to $r_{\mathrm{core}} = r_{\mathrm{unc}}/\psi_{\max}$ and back out to $r_{\mathrm{ph}}$ is:

$$
\Delta t_{\mathrm{echo}}(\psi_{\max}) = \frac{2}{c}\int_{r_{\mathrm{unc}}/\psi_{\max}}^{2 r_{\mathrm{unc}}} e^{2 r_{\mathrm{unc}}/r}\,dr = \frac{2 r_{\mathrm{unc}}}{c}\int_{1/2}^{\psi_{\max}} \frac{e^{2u}}{u^2}\,du,
$$

while photons emitted isotropically in the local static orthonormal frame at $r_{\mathrm{core}}$ only escape over the $r_{\mathrm{ph}} = 2 r_{\mathrm{unc}}$ barrier within the narrow escape cone $\sin\chi_{\mathrm{crit}}(\psi_{\max}) = \frac{b_{\mathrm{crit}}}{r_{\mathrm{core}} e^{2\psi_{\max}}} = 2e\,\psi_{\max}\,e^{-2\psi_{\max}}$ ($f_{\mathrm{esc}} \simeq e^2\psi_{\max}^2 e^{-4\psi_{\max}}$; Carballo-Rubio et al. 2018, 2022). Solving $\Delta t_{\mathrm{echo}}(\psi_{\max}) = t_H \equiv 13.8\text{ Gyr}$ via Brent root-finding gives:

| Compact Source | Gravitational Time $\tau_{\mathrm{unc}} = G M / c^3$ | Threshold $\psi_{\max}$ for $\Delta t_{\mathrm{echo}} > t_H$ (`13.8 Gyr`) | UV Ceiling $\psi_{\mathrm{UV}} = \ln(M / M_{\mathrm{UV}})$ | Status vs. EHT / LIGO Echo Bounds |
| :--- | :---: | :---: | :---: | :--- |
| **`Sgr A*` ($4.154\times 10^6\,M_\odot$)** | `20.46 s` | **$\psi_{\max} = 21.86$** | `101.66` ($\Delta t_{\mathrm{echo}} \sim 10^{86}\text{ s}$) | **Non-stationary ($\Delta t_{\mathrm{echo}} \gg t_H$)** |
| **`M87*` ($6.5\times 10^9\,M_\odot$)** | `3.202\times 10^4 s` | **$\psi_{\max} = 18.14$** | `109.01` ($\Delta t_{\mathrm{echo}} \sim 10^{95}\text{ s}$) | **Non-stationary ($\Delta t_{\mathrm{echo}} \gg t_H$)** |
| **`GW150914` Remnant ($62\,M_\odot$)** | `3.054\times 10^{-4} s` | **$\psi_{\max} = 27.97$** | `90.54` ($\Delta t_{\mathrm{echo}} \sim 10^{72}\text{ s}$) | **Zero prompt post-merger echoes** |

Because even a single null round-trip exceeds the $13.8\text{ Gyr}$ age of the Universe for all $\psi_{\max} \ge 21.86$ on `Sgr A*` (whereas UV Planck saturation occurs at $\psi_{\mathrm{UV}} \sim 90\text{–}109$), **stationary thermal equilibrium ($\partial_t = 0$) is never reached within cosmic history**, resolving the Broderick–Narayan bound consistently with exact local energy-momentum conservation.

---

## 4. Sector 3: Canonical Unimodular `A1_ADM` 2PN Phasing vs. `LVK O3+O4a` & Ringdown QNMs

Locking onto the **single canonical unimodular action (`CUFD_A1_ADM`)** derived in [`spsft_binary_pulsar_quadrupole_derivation.py`](spsft/benchmarks/spsft_binary_pulsar_quadrupole_derivation.py) ($\tilde{\Sigma}_{ij} = [\exp(2\hat{\gamma})]_{ij} \in SL(3,\mathbb{R})/SO(3)$ with $\lambda_{\mathrm{TT}} = 2$ plus exponential trace $e^{\pm 2\psi}$), two-body Fokker reduction shows why conservative binary phasing is tightly screened compared to null light deflection:
- **Optical Null Rays ($+6.67\%$ at 2PN):** Massless photons probe the pure conformal refractive index $n_{\mathrm{opt}}(\psi) = e^{2\psi} = 1 + 2\psi + 2\psi^2 + \cdots$ ($a_2^{\mathrm{SPSFT}} = 2$ vs. isotropic Schwarzschild $a_2^{\mathrm{GR}} = 7/4$).
- **Two-Body Massive Inspiral (`|\delta\hat{\varphi}_4| \le 0.0235` Across Quasi-Equal-Mass Binaries $\eta \in [0.20, 0.25]$):** In the two-body ADM-TT Hamiltonian, gravitomagnetic vector shift ($\Sigma_{0i}$), retardation, and static transverse-traceless self-stress ($-\frac{\lambda_{\mathrm{TT}}^2}{16}\eta u^3$ with $\lambda_{\mathrm{TT}} = 2$) are **identical to GR**, leaving only the static scalar cubic difference $\Delta H_{\mathrm{scal}} = -\frac{1}{4}(1 - 3\eta) u^2 p^2 + \frac{1}{12}(1 - 2\eta) u^3$. Across the `LVK` catalog band $\eta \in [0.20, 0.25]$ (`GW150914` $+0.0082$, `GW170817` $+0.0083$, `GW230529` $-0.0224$, equal-mass $+0.0090$), $|\delta\hat{\varphi}_4^{\mathrm{full}}(\eta)| \le 0.0235$, well inside the combined `LVK GWTC-3 + O4a` 90% bound $|\delta\hat{\varphi}_4| \le 0.07$ (and $-0.116$ vs. $\pm 0.25$ on asymmetric `GW190814` at $\eta = 0.090$, providing a sharp falsifiable signature for high-mass-ratio `O5 / LISA` inspirals).
- **3rd-Order Iyer–Will WKB Spin-2 Ringdown QNM Forecast & Spinning Carter Audit:** Using the exact spin-2 ($1 - s^2 = -3$) axial Regge–Wheeler potential $V_{s=2}(u) = (6u^2 - 6u^3 + 3u^4)e^{-4u}$ ($u = r_{\mathrm{unc}}/r$, which matches isotropic Schwarzschild $6u^2 - 30u^3$ identically at 1PN $\mathcal{O}(u^3)$) and calibrating 3rd-order Iyer–Will WKB against Leaver's exact Schwarzschild value $M\omega_{\mathrm{GR}} = 0.37367 - 0.08896i$ (`0.13%` accuracy) yields a `-7.44%` zero-spin shift in $f_{220}$. Extended in companion chapter [`spsft_kerr_throat_qnm_and_ppn_preferred_frame_derivation.md`](spsft_kerr_throat_qnm_and_ppn_preferred_frame_derivation.md) across all spins $a_\ast \in [0, 0.95]$ via the exact Carter-separated $s = 2$ radial wave equation, the horizonless throat predicts $f_{220}(a_\ast = 0.68) = 226.15\text{ Hz}$ (`-9.73%` vs. Kerr `250.54 Hz`, reconciling legacy $s = 0$ / coarse-FD6 estimates and candidly documenting a `2.79-3.07σ` pull against stacked `LVK GWTC-3 + O4a` `pyRing` spectroscopy that will be quantitatively tested at $> 20\sigma$ by `LVK O5` and `Einstein Telescope`).

---

## References

1. **Boonserm, P., Ngampitipan, T., Simpson, A. & Visser, M.** (2018), *Exponential metric represents a traversable wormhole*, Phys. Rev. D **98**, 084048.
2. **Broderick, A. E., Loeb, A. & Narayan, R.** (2009), *The event horizon of Sagittarius A**, Astrophys. J. **701**, 1357.
3. **Lu, R.-S., Broderick, A. E., Baron, F., et al.** (2017), *Imaging an event horizon: mitigation of source variability of Sagittarius A* and M87 constraints*, MNRAS **468**, 910.
4. **Event Horizon Telescope Collaboration** (2022), *First Sagittarius A* Event Horizon Telescope Results. VI. Testing the Black Hole Metric*, Astrophys. J. Lett. **930**, L17.
5. **Carballo-Rubio, R., Di Filippo, F., Liberati, S. & Visser, M.** (2018), *Phenomenological aspects of black holes beyond general relativity*, Phys. Rev. D **98**, 124009; (2022), JCAP **08**, 055.
6. **LIGO Scientific, Virgo & KAGRA Collaborations** (2021), *Tests of General Relativity with GWTC-3*, arXiv:2112.06861; (2024), *Observation of Gravitational Waves from the Coalescence of a 2.5–4.5 $M_\odot$ Compact Object and a Neutron Star (`GW230529`)*, Astrophys. J. Lett. **970**, L34.
7. **Iyer, S. & Will, C. M.** (1987), *Black-hole normal modes: A WKB approach. I. Foundations and application of a higher-order WKB analysis of potential-barrier scattering*, Phys. Rev. D **35**, 3621.
