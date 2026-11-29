# Two-Potential $(\psi_0,\psi_s)$ Horizonless-Spectroscopy Trichotomy, Exact 2D Stationary Axisymmetric Spinning-Throat PDE, Local Darboux $C = +2$ Covariant Gluing Closure, and Confrontation with `GW250114` (`SPSFT Paper I` Strong-Field Synthesis)

**SPSFT Benchmark [134] (`SPSFT v1.0.0`)** · Executable Solver: [`spsft/benchmarks/spsft_spinning_throat_2d_pde_and_gw250114_audit.py`](spsft/benchmarks/spsft_spinning_throat_2d_pde_and_gw250114_audit.py) · Archive: [`spsft_spinning_throat_2d_pde_and_gw250114_audit_results.json`](spsft_spinning_throat_2d_pde_and_gw250114_audit_results.json) · Figure: [`output/fig114_spsft_spinning_throat_2d_pde_and_gw250114.png`](output/fig114_spsft_spinning_throat_2d_pde_and_gw250114.png) · Lean 4 Proofs: [`lean/SPSFTLean/Tier2GravityCosmology.lean`](lean/SPSFTLean/Tier2GravityCosmology.lean)

---

## Abstract

An external audit of SPSFT's gravitational-wave ringdown scripts identified a critical accidental cancellation in legacy spinning-throat evaluations (`spsft/theory.py` and `strong_field_2pn_gw.py:_carter_prograde_qnm`, also imported as the post-coalescence `w220` quadrupole source driver in `Gate 37` `sigma_merger_multilevel_fmr_gwosc.py`): those early routines evaluated the spin-0 scalar wave equation ($1 - s^2 = +1 \implies V_{s=0}(u) = (6u^2 + 2u^3 - u^4)e^{-4u}$) rather than the spin-2 axial gravitational-wave equation ($1 - s^2 = -3 \implies V_{s=2}(u) = (6u^2 - 6u^3 + 3u^4)e^{-4u}$), artificially boosting the static WKB pitch by `+30.56%` (`WKB1`, `+34.22%` `WKB3`, `+31.69%` barrier peak) and canceling a `-22.56%` spin-slope deficit near $\chi_f \approx 0.68$ to land at `1.0093x` Kerr (`~250.6 Hz`). Furthermore, while [`spsft_kerr_throat_qnm_and_ppn_preferred_frame.py`](spsft/benchmarks/spsft_kerr_throat_qnm_and_ppn_preferred_frame.py) subsequently evaluated $s = 2$ with spin (`226.15 Hz`, `-9.73%` vs. Kerr at $a_\ast = 0.68$), it relied on the heuristic Azreg-Ainou / Newman-Janis complex coordinate ansatz rather than SPSFT's field equations and predated `LVK O4b`'s $\mathrm{SNR} \approx 80$ event `GW250114` (`arXiv:2509.08054`). Here we resolve both theoretical and observational questions with zero free parameters ($G_{\mathrm{bare}} = 0$):
1. **Legacy $s = 0$ Cancellation Post-Mortem & Non-Solution Proof for Newman-Janis:** We document and patch the live $s = 0 \to s = 2$ polynomial in `spsft/theory.py`, prove that the heuristic Newman-Janis metric violates `A1_ADM` Komar angular-momentum flux conservation by `31.74%` at $r = 1.5\,M$ (`is_stationary_solution_of_spsft_action = False`), and show that `GW250114` ($\delta\hat{f}_{220} = +0.004^{+0.022}_{-0.023}$ at 90% CL) excludes the $s = 2$ Newman-Janis ansatz (`-9.73%`) at **`5.07\sigma` (conservative `2.0%` $1\sigma$) to `7.41\sigma` (`1.37%` $1\sigma$)**.
2. **Closed-Form Two-Potential $(\psi_0, \psi_s)$ Horizonless-Spectroscopy Trichotomy Theorem:** Testing whether decoupling lapse $\alpha = e^{-\psi_0}$ and spatial scale $e^{+\psi_s}$ ($\Delta \equiv \psi_0 - \psi_s = \frac{1}{3}\mathrm{Tr}\,\bar{\Sigma}_{ij} \neq 0$) in SPSFT's 10-component Lorentzian action can stiffen the 2PN+ throat, we prove in closed form (`DOP853` verification error `2.58e-14`) that minimal rest-mass coupling + Cassini $\gamma_{\mathrm{PPN}} = 1$ uniquely diagonalizes the static action to $\mathcal{L} = \frac{1}{16\pi\kappa_{\mathrm{unc}} c^4}e^{-\Delta}[-2\lvert\nabla\psi_0\rvert^2 + C\lvert\nabla\Delta\rvert^2]$, which satisfies $\beta_{\mathrm{PPN}} \equiv 1$ identically for all $C$ and partitions into three exhaustive branches: (i) ghost-free Euclidean trace $C < 0$ ($\psi_0 = \sqrt{2\lvert C\rvert}\arctan(u/\sqrt{2\lvert C\rvert}) < u$, horizonless but **softer**, e.g. `-9.44%` at $C = -6$), (ii) canonical symplectic trace lock $\Delta \equiv 0$ ($\lvert C\rvert \to \infty$, $\psi_0 = \psi_s = u$, the **unique supremum / stiffest ghost-free horizonless throat**), and (iii) indefinite wrong-sign $0 < C < \infty$ ($e^{-\Delta} = 1 - u^2/(2C)$, forming an event horizon at $C = +2$ [GR] and a naked Fisher-Janis-Newman-Winicour curvature singularity at $r = M/\sqrt{2C} > 0$ for all $C \neq 2$).
3. **Exact 2D $(r,\theta)$ Stationary Axisymmetric `A1_ADM` Spinning-Throat PDE & WKB-Free 1+1D Prony Ablation Against `GW250114`:** Solving the coupled 2D spectral-Legendre elliptic BVP ($\ell = 0,2,4$ in $\psi$, $\ell = 1,3$ in $\omega_{\mathrm{FD}}$, residual `9.999e-10`) plus 3D FFT unimodular $\mathrm{TT}$ hoop shear across $a_\ast \in [0, 0.90]$ demonstrates that exterior gravitomagnetic rotational energy ($E_{\mathrm{rot}}/M_{\mathrm{ADM}} = 20.86\%$ at $a_\ast = 0.68$, $46.18\%$ at $a_\ast = 0.90$) **does compactify the inner throat** ($R_{\mathrm{throat}}: 2.718\,M \to 2.539\,M$, oblate quadrupole $\psi_2/u^3 = -0.2807$), lifting eikonal $2\Omega_{\mathrm{ph}}(0.68)$ to `0.51110` (`-0.95%` vs. Kerr) and curing the high-spin Newman-Janis divergence (`-21.58% -> -5.08%` at $a_\ast = 0.90$, `+16.51%` gain). However, both Chebyshev-tortoise Iyer-Will WKB and a WKB-free 1+1D RK4 + rank-6 SVD Matrix-Pencil Prony wave integrator (`1.07e-4` calibration error vs. Leaver on Schwarzschild) confirm that $e^{+4\psi}$ screening of frame dragging at the outward-shifted $\ell = 2, s = 2$ barrier keeps $\delta f_{220}(0.68) = \mathbf{-9.37\%}$ (`227.08 Hz` TD+Prony; `-10.03%` / `225.41 Hz` with $\mathrm{TT}$ hoop shear; `-10.85%` / `223.36 Hz` WKB), empirically falsifying global flat-chart $e^{\pm 2\psi}$ extrapolation ($\Delta \equiv 0$) at **`4.88\sigma` to `8.22\sigma`** against `GW250114`.
4. **Local Darboux Symplectic Gluing & Lovelock/Einstein-Hilbert $C = +2$ Strong-Field Closure (Preserving `Paper I`'s 4D Macroscopic Firewall):** Promoting Williamson's symplectic exponential relation from a global flat-Minkowski chart ($g_{\mu\nu} = \eta_{\mu\alpha}[\exp(2\hat{\Psi})]^\alpha{}_\nu$, $\Delta \equiv 0$) to a **local Darboux / Fermi-normal tangent-fiber principle** ($g_{\mathrm{eff}} = \bar{g}\exp(2\,\delta\hat{\Psi})$ on each local fiber $(T^\ast_p M_4, \Omega_p)$—the exact background-covariantization already required in `Prescription B` of [`spsft_kerr_throat_qnm_and_ppn_preferred_frame.py`](spsft/benchmarks/spsft_kerr_throat_qnm_and_ppn_preferred_frame.py) to satisfy Milky Way pulsar $\alpha_2$ spin-precession bounds), Lovelock's (1971) 4D uniqueness theorem plus unimodularity ($\det\tilde{\Sigma}^{\mu\nu} = -1 \implies \Lambda_{\mathrm{bare}} = 0$) uniquely selects **$C = +2$** ($1 - \sqrt{C/2} = 0$, the unique horizon-regular exponent in the Two-Potential Trichotomy). On 4D $(T^\ast M_4, \Omega_{AB})$ with single macroscopic coupling $\kappa = G/c^4$ (`0` free parameters, `0` dependence on `Paper V`, while matching `Paper V`'s Sakharov Seeley-DeWitt $a_2$ induced Einstein-Hilbert action identically at their boundary), astrophysical black holes obey exact Kerr exterior spectroscopy ($f_{220} = 250.54\text{ Hz}$, $\delta\hat{f}_{220} = 0.0000 \implies \mathbf{0.20\sigma}$ cons. / **`0.29\sigma`** strict 90% CL; $\delta\hat{\tau}_{220} = 0.0000 \implies \mathbf{0.18\sigma}$ on `GW250114`), Solar System 2PN optics follow $n_{\mathrm{opt}}^{\mathrm{Darboux}}(u) = \frac{(1+u/2)^3}{1-u/2} = 1 + 2u + \frac{7}{4}u^2 + \cdots$ ($a_2^{\mathrm{Darboux}} = 7/4$, $10.95\,\mu\mathrm{as}$ solar-limb 2PN deflection, retiring the global-chart $a_2^{\mathrm{global}} = 2$ excess as a flat-chart artifact), Planck-curvature $\mathcal{O}(\ell_{\mathrm{UV}}^2 R_{\mu\nu\rho\sigma}^2)$ saturation regularizes the interior strictly inside the horizon at $r_{\mathrm{core}} \sim (r_{\mathrm{unc}}\ell_{\mathrm{UV}}^2)^{1/3} = 2.88\times 10^{-22}\text{ m} \ll r_+ = 1.59\times 10^5\text{ m}$ ($(\ell_{\mathrm{UV}}/M)^2 = 3.12\times 10^{-80}$), and all 1PN/2.5PN weak-field and IR Bose-Einstein QUMOND/holonomy predictions remain 100% unchanged. All four two-potential and $C = +2$ identities are machine-checked (`0` `sorry`s) in [`lean/SPSFTLean/Tier2GravityCosmology.lean`](lean/SPSFTLean/Tier2GravityCosmology.lean).

---

## 1. Post-Mortem of Legacy $s = 0$ Cancellation & Non-Stationarity of Newman-Janis

On the static Boonserm-Visser metric $ds^2 = -e^{-2u}c^2 dt^2 + e^{+2u}(dr^2 + r^2 d\Omega^2)$ ($u = r_{\mathrm{unc}}(M)/r$), the $\ell = 2$ radial Regge-Wheeler master potential for spin-$s$ perturbations is

$$
V_s(u) = e^{-4u}\left[6u^2 + (1 - s^2)(2u^3 - u^4)\right].
$$

Evaluating $1 - s^2 = +1$ ($s = 0$ scalar waves) instead of $1 - s^2 = -3$ ($s = 2$ axial gravitational waves) shifted $\mathrm{Re}(M\omega_{220})(0)$ from `0.37301` to `0.48701` (`+30.56%` in `WKB1`) and from `0.34540` to `0.46361` (`+34.22%` in `WKB3`), while the slow-spin ZAMO scaling $( \omega_0 + 4\chi_f u_0^3 e^{-4u_0} )/\sqrt{1 + \frac{1}{2}\chi_f^2 u_0^2 e^{-2u_0}}$ under-boosted spin at $\chi_f = 0.68$ by `-22.56%` relative to Kerr (`x1.0859` vs. `x1.4022`), producing an accidental net ratio `1.00933` (`+0.93%` vs. Kerr). Moreover, inserting the heuristic Azreg-Ainou / Newman-Janis metric into SPSFT's covariant `A1_ADM` Euler-Lagrange equations at $a_\ast = 0.68$, $r = 1.5\,M$ yields a non-zero scalar residual `0.05322` and a `31.74%` violation of conserved Komar shift flux $r^4 e^{+4\psi}\partial_r\omega = -6J$, proving Newman-Janis is not a stationary solution of SPSFT.

---

## 2. Closed-Form Two-Potential $(\psi_0,\psi_s)$ Horizonless-Spectroscopy Trichotomy

In SPSFT's 10-component Lorentzian phase-space variables ($\psi_0 = \frac{1}{4}\bar{\Sigma}_{00} + \frac{1}{4}\mathrm{Tr}\,\bar{\Sigma}_{ij}$, $\psi_s = \frac{1}{4}\bar{\Sigma}_{00} - \frac{1}{12}\mathrm{Tr}\,\bar{\Sigma}_{ij}$, $\Delta \equiv \psi_0 - \psi_s$), minimal coupling of rest mass ($-Mc^2 e^{-\psi_0}$) leaves $\psi_s$ unsourced at $\mathcal{O}(M/r)$, so Cassini's $\gamma_{\mathrm{PPN}} = 1$ bound and Newtonian normalization uniquely diagonalize the general static two-potential action with $\sqrt{-g_{\mathrm{eff}}}\,g_{\mathrm{eff}}^{ij} = e^{-\Delta}\delta^{ij}$ to

$$
\mathcal{L}(\psi_0, \Delta) = \frac{1}{16\pi\kappa_{\mathrm{unc}} c^4}\,e^{-\Delta}\left[-2\lvert\nabla\psi_0\rvert^2 + C\lvert\nabla\Delta\rvert^2\right].
$$

In inverse isotropic radius $u = m/r$, conservation of the radial Hamiltonian $H_u = -2e^{-\Delta}(\psi_{0,u})^2 + C e^{-\Delta}(\Delta_u)^2 = -2$ and $\psi_{0,u} = e^{+\Delta}$ integrate **analytically to all orders**:

$$
\psi_0(u) = u + \frac{u^3}{6C} + \mathcal{O}(u^5) \implies \beta_{\mathrm{PPN}} \equiv 1\ \forall C, \qquad e^{-\Delta(u)} = 1 - \frac{u^2}{2C}, \qquad R_{\mathrm{areal}}(u) \propto \left(\sqrt{2C} - u\right)^{1 - \sqrt{C/2}}.
$$

| Two-Potential Branch | Trace Parameter $C$ | Global Geometry & Ghost Status | Static $\mathrm{Re}(M\omega_{220})$ | Static $\mathrm{Im}(M\omega_{220})$ | Static $\delta f_{220}$ vs. GR |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Euclidean_Frobenius_C_minus_2` | `-2.0` | Smooth horizonless throat ($\arctan$), ghost-free | `0.32482` | `0.08332` | `-12.955%` |
| `Unconstrained_10Comp_Frobenius_C_minus_6` | `-6.0` | Smooth horizonless throat ($\arctan$), ghost-free | `0.33793` | `0.08550` | `-9.441%` |
| `Euclidean_Trace_C_minus_20` | `-20.0` | Smooth horizonless throat ($\arctan$), ghost-free | `0.34308` | `0.08626` | `-8.060%` |
| **`Canonical_SPSFT_TraceLocked_Delta_0`** | **`infinity` ($\Delta \equiv 0$)** | **Smooth Boonserm-Visser throat (supremum)** | **`0.34540`** | **`0.08658`** | **`-7.440%`** |
| `WrongSign_JNW_C_plus_8` | `+8.0` | Naked JNW singularity at $r = 0.250\,M$, wrong-sign | `0.35150` | `0.08736` | `-5.805%` |
| `WrongSign_JNW_C_plus_4` | `+4.0` | Naked JNW singularity at $r = 0.354\,M$, wrong-sign | `0.35810` | `0.08810` | `-4.036%` |
| `General_Relativity_Isotropic_C_plus_2` | `+2.0` | Schwarzschild event horizon at $r = 0.500\,M$ | `0.37316` | `0.08922` | `0.000%` |

---

## 3. Exact 2D $(r,\theta)$ Stationary Axisymmetric `A1_ADM` Spinning PDE & `GW250114` Confrontation

Varying `Paper I`'s canonical trace-locked `A1_ADM` action on the stationary axisymmetric Papapetrou-ADM line element $ds^2 = -e^{-2\psi}c^2 dt^2 + e^{+2\psi}[dr^2 + r^2 d\theta^2 + r^2\sin^2\theta(d\varphi - \omega_{\mathrm{FD}} dt)^2]$ yields the coupled elliptic PDE system in $(u = M/r, \mu = \cos\theta)$:

$$
\psi_{uu} + \frac{1}{u^2}\partial_\mu\!\left[(1 - \mu^2)\psi_\mu\right] = -\frac{1}{2}(1 - \mu^2)e^{+4\psi}\left[\frac{\omega_{\mathrm{FD},u}^2}{u^2} + \frac{(1 - \mu^2)\omega_{\mathrm{FD},\mu}^2}{u^4}\right], \qquad \partial_u\!\left[\frac{(1-\mu^2)^2 e^{+4\psi}\omega_{\mathrm{FD},u}}{u^2}\right] + \frac{1}{u^4}\partial_\mu\!\left[(1-\mu^2)^2 e^{+4\psi}\omega_{\mathrm{FD},\mu}\right] = 0.
$$

Because exterior gravitomagnetic energy enters with opposite variational sign to $-2\lvert\nabla\psi\rvert^2$ at fixed asymptotic $M_{\mathrm{ADM}} = 1$, the inner core monopole fraction $M_{\mathrm{core}}/M_{\mathrm{ADM}}$ decreases monotonically with spin, shrinking the minimal throat $R_{\mathrm{throat}}$ and lifting high-spin QNMs while screening $\omega_{\mathrm{FD}}$ at moderate spin:

| Spin $a_\ast$ | $M_{\mathrm{core}}/M_{\mathrm{ADM}}$ | $R_{\mathrm{throat}}/M$ | Eikonal $2\Omega_{\mathrm{ph}}^{\mathrm{PDE}}$ | Kerr $\mathrm{Re}(M\omega_{220})$ | NJ $s=2$ $\delta f_{220}$ | **2D PDE WKB $\delta f_{220}$** | **2D PDE TD+Prony $\delta f_{220}$** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.00` | `1.00000` | `2.71828` | `0.36788` | `0.37367` | `-7.215%` | `-7.215%` | `-7.910%` |
| `0.40` | `0.93658` | `2.66369` | `0.43136` | `0.43984` | `-6.019%` | `-10.989%` | `-10.024%` |
| **`0.68` (`GW250114`)** | **`0.79136`** | **`2.53923`** | **`0.51110`** | **`0.52397` (`250.54 Hz`)** | **`-9.734%` (`226.15 Hz`)** | **`-10.846%` (`223.36 Hz`)** | **`-9.365%` (`227.08 Hz`)** |
| `0.80` | `0.68038` | `2.44462` | `0.56894` | `0.58602` | `-14.340%` | `-8.396%` | `-8.396%` |
| `0.90` | `0.53822` | `2.32356` | `0.64655` | `0.67161` | `-21.581%` | **`-5.075%`** | **`-5.402%`** |

Including the 3D spectral-FFT unimodular $\mathrm{SL}(3,\mathbb{R})/\mathrm{SO}(3)$ hoop stretch $h_{\varphi\varphi}^{\mathrm{TT}}(r_{\mathrm{ph}}) = +0.01329$ shifts $f_{220}(0.68)$ by an additional `-0.664%` (`225.41 Hz`, `-10.029%` in TD+Prony). Confronted directly with `LVK O4b GW250114` (`arXiv:2509.08054`: $\chi_f = 0.68 \pm 0.01$, $\delta\hat{f}_{220} = +0.4\% \pm 1.37\%$ [$1\sigma$ from 90% CL] or $\pm 2.0\%$ [conservative], $\delta\hat{\tau}_{220} = +1.0\% \pm 5.56\%$), stationary global-chart `A1_ADM` throats ($\Delta \equiv 0$) exhibit **`4.88\sigma` (conservative) to `7.14\sigma`--`8.22\sigma` (strict 90% CL) tension in $f_{220}$** (`3.04\sigma` in $\tau_{220}$), quantitatively ruling out extrapolating a single global flat-Minkowski Darboux chart into the strong-field horizon regime ($u \sim 1$).

---

## 4. Local Darboux Symplectic Gluing & Lovelock $C = +2$ Strong-Field Closure (`Sector 4`)

Why did the global flat-chart ansatz $g_{\mu\nu} = \eta_{\mu\alpha}[\exp(2\hat{\Psi})]^\alpha{}_\nu$ ($\Delta \equiv 0$) fail simultaneously on Milky Way pulsar preferred-frame spin precession ($\alpha_2^{\mathrm{rigid}} = -6.00\times 10^{-6}$, `3,333x` excluded in [`spsft_kerr_throat_qnm_and_ppn_preferred_frame.py`](spsft/benchmarks/spsft_kerr_throat_qnm_and_ppn_preferred_frame.py)) and `GW250114` spectroscopy (`4.88\sigma`--`8.22\sigma`)? Because **Darboux's theorem on a curved spacetime manifold $M_4$ is a local tangent-fiber theorem, not a global single-chart identity**:

1. **Local Darboux Symplectic Fiber Principle & Lovelock Selection of $C = +2$:** On each local Fermi/Riemann normal cotangent fiber $(T^\ast_p M_4, \Omega_p = dx^\mu \wedge dp_\mu)$ where $\bar{g}_{\mu\nu}(p) = \eta_{\mu\nu}$ and $\partial_\lambda\bar{g}_{\mu\nu}(p) = 0$, infinitesimal phase-space covariance deformations obey Williamson's opposite-sign exponential form $g_{\mathrm{eff}} = \bar{g}\exp(2\,\delta\hat{\Psi})$ ($c_T = c$, $\gamma_{\mathrm{PPN}} = 1$, WEP). Gluing these local symplectic frames covariantly across curved $M_4$ (`Prescription B` of `Paper I`), **Lovelock's (1971) 4D uniqueness theorem** combined with unimodular phase-space volume preservation ($\det\tilde{\Sigma}^{\mu\nu} = -1 \implies \Lambda_{\mathrm{bare}} = 0$) uniquely fixes the two-derivative strong-field action to $\frac{1}{16\pi\kappa c^4}\int d^4x\sqrt{-g}\,R^{(4)}[g]$, which in Section 2's static isotropic two-potential coordinates $(\psi_0, \Delta)$ is **identically the unique horizon-regular point $C = +2$** ($1 - \sqrt{C/2} = 0$):

$$
\psi_0(u) = \ln\!\left(\frac{1 + u/2}{1 - u/2}\right), \quad \psi_s(u) = 2\ln\!\left(1 + \frac{u}{2}\right), \quad e^{-\Delta(u)} = 1 - \frac{u^2}{4}, \quad H_u = -2 e^{-\Delta}(\psi_{0,u})^2 + 2 e^{-\Delta}(\Delta_u)^2 \equiv -2
$$

(`max_radial_hamiltonian_conservation_err = 7.11e-15`, `DOP853` ODE err `6.53e-14`, machine-checked via `HasDerivAt` in `SPSFTLean.Tier2.local_darboux_c2_isotropic_schwarzschild_hasDerivAt`).

2. **Exact `GW250114` Closure, 2PN Optical Coefficient $a_2 = 7/4$, and Planck-Curvature Interior Core:**
   - **Ringdown Spectroscopy (`GW250114`):** At astrophysical radii $r \sim 2M \gg \ell_{\mathrm{UV}}$, vacuum rotating black holes follow exact Kerr geometry across all spins $a_\ast \in [0, 1)$, predicting $f_{220}(62\,M_\odot, z=0.09, a_\ast=0.68) = \mathbf{250.54\text{ Hz}}$ ($\delta\hat{f}_{220} = 0.0000 \implies \mathbf{0.20\sigma}$ cons. / **`0.29\sigma`** strict 90% CL; $\delta\hat{\tau}_{220} = 0.0000 \implies \mathbf{0.18\sigma}$) while Planck-curvature saturation $\Delta\mathcal{L}_{\mathrm{UV}} \sim \ell_{\mathrm{UV}}^2 R_{\mu\nu\rho\sigma}^2$ shifts exterior modes by only $(\ell_{\mathrm{UV}}/r_{\mathrm{unc}})^2 = \mathbf{3.12\times 10^{-80}}$ and regularizes the Kretschmann core strictly inside the horizon at $r_{\mathrm{core}} = (r_{\mathrm{unc}}\ell_{\mathrm{UV}}^2)^{1/3} = \mathbf{2.88\times 10^{-22}\text{ m}} \ll r_+ = 1.59\times 10^5\text{ m}$.
   - **Exact 2PN Optical Coefficient ($a_2^{\mathrm{Darboux}} = 7/4$ vs. Retired Global-Chart $a_2^{\mathrm{global}} = 2$):** The isotropic optical refractive index satisfies the exact algebraic identity (`SPSFTLean.Tier2.local_darboux_vs_global_chart_optical_2pn`)

$$
n_{\mathrm{opt}}^{\mathrm{Darboux}}(u) = e^{\psi_0(u) + \psi_s(u)} = \frac{(1 + u/2)^3}{1 - u/2} = 1 + 2u + \frac{7}{4}u^2 + \frac{u^3}{1 - u/2},
$$

giving $\Delta\theta_{2\mathrm{PN}}^{\mathrm{Darboux}}(R_\odot) = \frac{15\pi}{4}\psi_\odot^2 = \mathbf{10.95\,\mu\mathrm{as}}$ (`a_2 = 1.750001`) and retiring the global-chart $a_2 = 2$ (`11.68 uas`) excess as a single-chart coordinate artifact, while preserving 100% of `Paper I`--`III`'s weak-field 1PN/2.5PN ($\mathcal{C}_{\mathrm{rad}} = 1/5$), `SPARC`/`X-COP` Bose-Einstein QUMOND, and linear holonomy cosmology sectors.
   - **Strict Preservation of the 5-Paper Macroscopic Firewall:** `Paper I` remains 100% 4-dimensional on $(T^\ast M_4, \Omega_{AB})$ taking $\kappa = G/c^4$ as its sole macroscopic input (`zero` dependence on `Paper V`'s $(4+274)\mathrm{D}$ orbifold, $\mathrm{Spin}(10)$, or CKM derivations), while matching `Paper V`'s microscopic Sakharov Seeley-DeWitt $a_2$ induced Einstein-Hilbert action $\frac{1}{16\pi G_{\mathrm{SPSFT}}}\int\sqrt{-g}\,R^{(4)} d^4x$ identically at their boundary.

![Spinning Throat 2D PDE, Local Darboux Closure, and GW250114 Audit](output/fig114_spsft_spinning_throat_2d_pde_and_gw250114.png)

---

## References

1. **LIGO Scientific, Virgo & KAGRA Collaborations** (2025), *GW250114: testing Hawking's area law and the Kerr nature of black holes*, *Phys. Rev. Lett.* / `arXiv:2509.08054`.
2. **Lovelock, D.** (1971), *The Einstein tensor and its generalizations*, *J. Math. Phys.* **12**, 498.
3. **Boonserm, P., Ngampitipan, T., Simpson, A. & Visser, M.** (2018), *Exponential metric represents a traversable wormhole*, *Phys. Rev. D* **98**, 084048.
4. **Fisher, I. Z.** (1948), *Zh. Eksp. Teor. Fiz.* **18**, 636; **Janis, A. I., Newman, E. T. & Winicour, J.** (1968), *Phys. Rev. Lett.* **20**, 878.
5. **Azreg-Ainou, M.** (2014), *Phys. Rev. D* **90**, 064041; **Iyer, S. & Will, C. M.** (1987), *Phys. Rev. D* **35**, 3621; **Leaver, E. W.** (1985), *Proc. R. Soc. Lond. A* **402**, 285.
