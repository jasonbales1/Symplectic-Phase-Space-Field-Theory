# All-Orders Carter Spinning Exponential-Throat Ringdown QNMs vs. Stacked LVK Spectroscopy & Background-Covariant Unimodular PPN ($\alpha_1, \alpha_2$)

**Executable Benchmark:** `spsft/benchmarks/spsft_kerr_throat_qnm_and_ppn_preferred_frame.py`  
**Deterministic Archive:** `spsft_kerr_throat_qnm_and_ppn_preferred_frame_results.json`  
**Diagnostic Figure:** `output/fig110_spsft_kerr_throat_qnm_and_ppn_preferred_frame.png`  
**Target Preprint:** `SPSFT` Open Preprint Series — Paper I (Strong-Field Spectroscopy & Prior-Geometry Audit)

---

## 1. Motivation & Specialist General Relativity Audit Targets

Two deep strong-field and post-Newtonian questions arise immediately when confronting `SPSFT` Paper I with modern gravitational-wave spectroscopy and binary-pulsar timing:

1. **Spinning Exponential-Throat Ringdown QNMs vs. Stacked LVK Spectroscopy:** On the static Boonserm–Visser exponential throat $ds^2 = -e^{-2m/r}c^2 dt^2 + e^{+2m/r}(dr^2 + r^2 d\Omega^2)$ ($m = r_{\mathrm{unc}}(M) = G_{\mathrm{SPSFT}}M/c^2$), `spsft_strong_field_throat_eht_and_lvk_o4a.py` found a fundamental $(2,2,0)$ axial ringdown shift $\delta f_{220}(a_\ast = 0) = -7.44\%$ ($\mathrm{Re}(M\omega_{220}) = 0.3454$ vs. Schwarzschild $0.3737$). Yet legacy spinning estimates (`Gate 37` 3D FMR wave-zone zero-crossings and `theory.py#L3979`) cited $f_{220} \approx 249.4\text{--}251.6\text{ Hz}$ for `GW150914` ($a_\ast = 0.68$). Does frame-dragging shift the horizonless Carter throat toward Kerr, or did legacy estimates rely on scalar/coarse-grid approximations—and how does the true continuum $s = 2$ spinning spectrum confront hierarchical LVK `GWTC-3 + O4a` `pyRing` spectroscopy?
2. **Prior-Geometry Diffeomorphism Breaking & Preferred-Frame PPN ($\alpha_1, \alpha_2$):** Writing $g_{\mu\nu}^{\mathrm{eff}} = \eta_{\mu\alpha}[\exp(2\hat{\Psi})]^\alpha_{\ \nu}$ and $\bar{\nabla}_\mu\tilde{\Sigma}^{\mu\nu} = 0$ with a fixed flat Minkowski metric $\eta_{\mu\nu}$ places `SPSFT` in the bimetric/prior-geometry lineage (Rosen 1940; Papapetrou 1954; Will 2014). While Lorentz invariance protects asymptotically flat binaries, what happens to a relativistic pulsar-white-dwarf binary embedded inside the Milky Way's external gravitational potential $\psi_{\mathrm{MW}} = |\Psi_{\mathrm{MW}}|/c^2 \approx 1.50\times 10^{-6}$ while moving at $w/c = 1.234\times 10^{-3}$ relative to the CMB frame?

---

## 2. Exact All-Orders Carter Wave Separation & Spin-2 Spinning QNM Spectrum

Applying the Newman–Janis–Azreg-Aïnou oblate spheroidal complexification to the static exponential metric yields the exact all-orders Carter-separable rotating throat (`theory.py#L3898-L3909`):
$$ds^2 = -\frac{r^2 + a^2\cos^2\theta}{\Sigma}c^2 dt^2 - \frac{2 a r^2(e^{2m/r} - 1)\sin^2\theta}{\Sigma}c\,dt\,d\phi + \frac{A(r,\theta)}{\Sigma}\sin^2\theta\,d\phi^2 + \frac{\Sigma}{r^2 + a^2} dr^2 + \Sigma\,d\theta^2,$$
where $\Sigma(r,\theta) = r^2 e^{2m/r} + a^2\cos^2\theta$, $A(r,\theta) = (r^2 e^{2m/r} + a^2)^2 - a^2(r^2 + a^2)\sin^2\theta$, and opposite-sign temporal/spatial exponents cancel identically inside the horizon function:
$$\Delta_{\mathrm{exp}}(r) = R(r)^2 f(r) + a^2 = (r^2 e^{+2m/r}) e^{-2m/r} + a^2 = r^2 + a^2 > 0.$$
Thus the rotating exponential throat is strictly horizonless ($\Delta_{\mathrm{exp}}(r) \ge a^2 > 0$) for all dimensionless spins $a_\ast = a/m \in [0, \infty)$, with exact equatorial $(t, \phi)$ metric determinant $g_{tt}g_{\phi\phi} - g_{t\phi}^2 = -(r^2 + a^2)$ verified to $< 10^{-15}$.

Introducing the tortoise coordinate $dr_\ast / dr = \Sigma_0(r)/\Delta_{\mathrm{exp}}(r)$ with $\Sigma_0(r) = r^2 e^{2m/r} + a^2$ separates the $(\ell, m_\phi) = (2, 2)$ axial spin-$2$ ($s = 2 \implies 1 - s^2 = -3$) perturbation equation into an oblate spheroidal angular eigenvalue problem $A_{22}(a\omega)$ (solved via a 14-mode associated Legendre spectral matrix) and the 1D master equation:
$$\frac{d^2 u}{dr_\ast^2} + Q(r; \omega, a_\ast)\,u = 0, \qquad Q(r; \omega, a_\ast) = \frac{(\Sigma_0 \omega - 2 a_\ast)^2 - \Delta_{\mathrm{exp}}\!\left[A_{22}(a_\ast\omega) - \frac{6m}{r} + \frac{3m^2}{r^2}\right]}{\Sigma_0^2}.$$
At $a_\ast = 0$, $Q(r; \omega, 0) = \omega^2 - e^{-4m/r}(6/r^2 - 6m/r^3 + 3m^2/r^4)$, recovering the exact Boonserm–Visser axial Regge–Wheeler potential.

| Spin $a_\ast$ | $r_{\mathrm{ph}}^+/m$ | $2m\Omega_{\mathrm{ph}}^+$ | $\mathrm{Re}(M\omega_{220}^{\mathrm{exp}})$ | $\mathrm{Re}(M\omega_{220}^{\mathrm{Kerr}})$ | Fixed-$M_f$ $\delta f_{220}$ [%] | Inspiral-ISCO $\delta f_{220}^{\mathrm{IMR}}$ [%] |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `2.00000` | `0.36788` | `0.34671` | `0.37367` | `-7.215%` | `-7.402%` |
| `0.20` | `1.80122` | `0.39262` | `0.37786` | `0.40214` | `-6.039%` | `-6.338%` |
| `0.40` | `1.61178` | `0.42015` | `0.41337` | `0.43984` | `-6.019%` | `-6.538%` |
| `0.60` | `1.44582` | `0.44944` | `0.45464` | `0.49405` | `-7.976%` | `-8.987%` |
| `0.68` | `1.38924` | `0.46116` | `0.47297` | `0.52397` | `-9.734%` | `-11.111%` |
| `0.80` | `1.31635` | `0.47813` | `0.50198` | `0.58602` | `-14.340%` | `-16.671%` |
| `0.90` | `1.26639` | `0.49127` | `0.52667` | `0.67161` | `-21.581%` | `-25.550%` |

### 2.1 Reconciliation of Legacy Spinning Estimates & Candid LVK Ringdown Tension

1. **Why Legacy Estimates Gave $\sim 249\text{--}251\text{ Hz}$:** Two distinct approximations masked the continuum $s = 2$ shift in earlier summaries: (i) `theory.py#L3979` evaluated the $s = 0$ scalar centrifugal coefficient ($1 - s^2 = +1 \implies +2u^3 - u^4$) rather than the $s = 2$ Regge–Wheeler coefficient ($1 - s^2 = -3 \implies -6u^3 + 3u^4$), raising the WKB barrier peak by $+25\%$; and (ii) `Gate 37` (`sigma_merger_multilevel_fmr_gwosc.py`) measured early post-merger zero-crossings ($t - t_{\mathrm{peak}} \in [2M, 12M]$) at $R_{\mathrm{ext}} = 13.6\,R_M$ on Level-0 ($dx = 0.75\,R_M$), where prompt plunge + overtone phase drift shifted the apparent frequency upward to $249.41\text{ Hz}$.
2. **Candid Observational Risk vs. Stacked LVK Spectroscopy:** At `GW150914` parameters ($M_f = 62.0\,M_\odot$, $z = 0.090$, $a_\ast = 0.68$), the exact continuum Carter $s = 2$ frequency is $f_{220}^{\mathrm{exp}} = 226.15\text{ Hz}$ vs. Kerr $250.54\text{ Hz}$ ($\delta f_{220} = -9.73\%$). While within $1.99\sigma$ of single-event `GW150914` late-ringdown ($t_0 \ge 10M$: $248 \pm 11\text{ Hz}$; Abbott et al. 2016; Cotesta et al. 2022), this shift stands at **$2.79\sigma$** against the hierarchical LVK `GWTC-3` `pyRing` bound ($\delta\hat{f}_{220} = +0.02 \pm 0.042$; Abbott et al. 2021) and **$3.07\sigma$** against combined `GWTC-3 + O4a` population bounds ($\pm 3.5\%$). Rather than introducing ad-hoc strong-field parameters to hide this pull, `SPSFT` highlights `LVK O5` and third-generation `Einstein Telescope` / `Cosmic Explorer` spectroscopy ($\pm 0.4\%$ precision, $> 24\sigma$ leverage) as a discriminating falsification test of whether strong-field phase-space compression retains the bare $\exp(\pm 2\psi)$ functional form down to $r \sim 1.4\,m$ or acquires higher-curvature $\mathrm{SL}(3,\mathbb{R})/\mathrm{SO}(3)$ core corrections.

---

## 3. Preferred-Frame PPN ($\alpha_1, \alpha_2$) & Why DeWitt Background Covariance Is Mandatory

In Will's PPN formalism (Will 2014, *Living Rev. Relativ.* 17, 4), any mismatch $\epsilon_c = (c_g / c_{\mathrm{EM}})^2 - 1$ between the gravitational propagation cone and the electromagnetic optical cone generates preferred-frame orbital polarization and spin-precession anomalies when boosted at $w/c = 1.2336\times 10^{-3}$ relative to the cosmic rest frame:

1. **Asymptotically Flat Vacuum ($\psi_{\mathrm{ext}} = 0$):** Because $\eta_{\mu\nu}$ and $\partial_\mu\tilde{\Sigma}^{\mu\nu} = 0$ are exact $\mathrm{SO}(1,3)$ Lorentz tensors, $c_g / c_{\mathrm{EM}} \equiv 1$ identically, giving $\alpha_1^{\mathrm{vac}} = \alpha_2^{\mathrm{vac}} = \alpha_3^{\mathrm{vac}} = 0$ to machine precision ($< 10^{-15}$).
2. **Naive Rigid $z = \infty$ Minkowski Prior Inside the Milky Way ($\psi_{\mathrm{MW}} = 1.50\times 10^{-6}$) — Excluded:** If $\bar{\nabla}_\mu$ were rigidly anchored to asymptotic Minkowski coordinates while local optical clocks/rods rescaled by $ds_{\mathrm{opt}}^2 = -e^{-2\psi_{\mathrm{MW}}}c^2 dt^2 + e^{+2\psi_{\mathrm{MW}}}d\mathbf{x}^2$, the local coordinate ratio $c_g / c_{\mathrm{EM}} = e^{+2\psi_{\mathrm{MW}}}$ would induce $\alpha_1^{\mathrm{rigid}} = -2.40\times 10^{-5}$ and $\alpha_2^{\mathrm{rigid}} = -6.00\times 10^{-6}$, violating the binary-pulsar spin-precession bound $|\alpha_2| < 1.8\times 10^{-9}$ (`PSR J1012+5307` / `PSR J1738+0333`; Shao et al. 2013) by **$3{,}333\times$**.
3. **DeWitt Coarse-Grained Background-Covariant Unimodular Connection (Adopted Axiom of Paper I):** Formulating the unimodular symplectic divergence with respect to the infrared-smoothed background metric $\bar{g}_{\mu\nu}(X) = \langle g_{\mu\nu}^{\mathrm{eff}}\rangle_{L > L_{\mathrm{coarse}}}$,
   $$\bar{\nabla}^{(\bar{g})}_\mu \tilde{\Sigma}^{\mu\nu} = 0, \qquad g_{\mu\nu}^{\mathrm{eff}} = \bar{g}_{\mu\alpha}\left[\exp(2\,\delta\hat{\Psi})\right]^\alpha_{\ \nu},$$
   restores background diffeomorphism invariance. In local Fermi normal coordinates around a binary pulsar barycenter ($r_{\mathrm{orb}} \approx 0.02\text{ AU}$, $R_{\mathrm{MW}} = 8.15\text{ kpc}$), $\bar{g}_{\mu\nu}(X) = \eta_{\mu\nu} + \mathcal{O}(\psi_{\mathrm{MW}} r_{\mathrm{orb}}^2 / R_{\mathrm{MW}}^2)$, suppressing preferred-frame residuals by $(r_{\mathrm{orb}}/R_{\mathrm{MW}})^2 = 1.42\times 10^{-22}$ to:
   $$|\alpha_1^{\mathrm{cov}}| = 1.70\times 10^{-27} \ll 4.0\times 10^{-5}, \qquad |\alpha_2^{\mathrm{cov}}| = 4.25\times 10^{-28} \ll 1.8\times 10^{-9}.$$
   As proven in companion chapter [`spsft_spinning_throat_2d_pde_and_gw250114_derivation.md`](spsft_spinning_throat_2d_pde_and_gw250114_derivation.md) (`Benchmark [134]`), carrying this exact same local Darboux background-covariant gluing principle ($g_{\mathrm{eff}} = \bar{g}\exp(2\,\delta\hat{\Psi})$) to its 4D Lovelock strong-field completion ($C = +2$, unimodular $\Lambda_{\mathrm{bare}} = 0$) simultaneously resolves the spinning ringdown tension against `LVK O4b GW250114` (`250.54 Hz`, `0.20σ` vs. global-chart `4.88σ–8.22σ` ablation) and fixes the isotropic 2PN optical coefficient to $a_2^{\mathrm{Darboux}} = 7/4$ while preserving `Paper I`'s standalone 4D Macroscopic Firewall.

![Carter Spinning Throat QNMs and Preferred-Frame PPN Audit](output/fig110_spsft_kerr_throat_qnm_and_ppn_preferred_frame.png)

---

## 4. Literature References

- Abbott, B. P. et al. [LIGO/Virgo Collaborations] (2016), *Tests of General Relativity with GW150914*, Phys. Rev. Lett. **116**, 221101.
- Abbott, R. et al. [LIGO/Virgo/KAGRA Collaborations] (2021), *Tests of General Relativity with GWTC-3*, arXiv:2112.06861.
- Berti, E., Cardoso, V. & Starinets, A. O. (2009), *Quasinormal modes of black holes and black branes*, Class. Quantum Grav. **26**, 163001.
- Boonserm, P., Ngampitipan, T., Simpson, A. & Visser, M. (2018), *Exponential metric represents a traversable wormhole*, Phys. Rev. D **98**, 084048.
- Cotesta, R., Carullo, G., Berti, E. & Cardoso, V. (2022), *Analysis of Ringdown Overtones in GW150914*, Phys. Rev. Lett. **129**, 111102.
- Freire, P. C. C. et al. (2012), *The relativistic pulsar-white dwarf binary PSR J1738+0333 — II. The most stringent test of scalar-tensor gravity*, MNRAS **423**, 3328.
- Iyer, S. & Will, C. M. (1987), *Black-hole normal modes: A WKB approach. I. Foundations and application of a higher-order WKB analysis of potential-barrier scattering*, Phys. Rev. D **35**, 3621.
- Shao, L., Caballero, R. N., Kramer, M., Wex, N., Champion, D. J. & Jessner, A. (2013), *A new limit on local Lorentz invariance violation of gravity from solitary pulsars*, Class. Quantum Grav. **30**, 165019.
- Will, C. M. (2014), *The Confrontation between General Relativity and Experiment*, Living Rev. Relativ. **17**, 4.
