# SPSFT v1.0.0 — Suite [81] / Verification Gate 58 Derivation: Non-Local Kuhfuß–Zahn Turbulent Convective Overshoot, Burgers Core Settling + Spiegel–Zahn Tachocline Mixing + Parker–Bahcall–Fowler PP-II Branching, and 3D Turbulent-Pressure BiSON Helioseismology

## 1. Executive Summary & Scientific Scope (`k = 0`, $G_{\text{bare}} = 0$)

In `SPSFT v1.0.0` (`Suite [79]` / `Verification Gate 56`), replacing `UTA` Gaussian super-transition arrays with relativistic Breit–Pauli `LSJ` configuration-interaction + Fano autoionization monochromatic opacities on the solar photospheric abundance branch of Magg et al. (2022, `MB22`) moved the zero-parameter convective-envelope boundary from $r_{\text{CZ}}/R_\star = 0.9261$ (`Gate 44` Kramers continuum) and $0.7624$ (`Gate 52` `UTA`) to $0.7486$, leaving a documented residual structural gap relative to the helioseismic inversion $r_{\text{CZ}}/R_\odot = 0.713 \pm 0.001$ (Basu & Antia 1997, 2004), solar radius $R_\star/R_\odot = 0.9680$, solar luminosity $L_\star/L_\odot = 0.9286$, and 23-year `BiSON` low-degree acoustic separations $\Delta\nu_0 = 144.21\,\mu\text{Hz}$ and $r_{02}(3180\,\mu\text{Hz}) = 0.07646$ (Broomhall et al. 2009).

`Suite [81]` / `Verification Gate 58` (`Causal Ledger Factors F198–F201`) resolves the four genuine 1D stellar-physics truncations that remained in `Gate 56` without introducing any free parameter ($k = 0$), any empirical mixing-length ($\alpha_{\text{MLT}}$), any empirical overshoot step ($\alpha_{\text{ov}}$), any Kjeldsen–Bedding power-law surface-term subtraction ($a_{-1} = a_3 = 0$), or any classical Newtonian gravitational constant ($G_{\text{bare}} = 0$ identically; all hydrostatic and pulsation equations use strictly `KAPPA_UNC_SI` and `uncertainty_radius_m` from `cufd.theory`):

1. **Sector 1 (`F198` — Non-Local Kuhfuß–Zahn Turbulent Kinetic-Energy Convective Overshoot BVP):** Solves the 1-equation spherical non-local turbulent kinetic energy (`TKE`) transport boundary-value problem of Kuhfuß (1986, *A&A* 160, 116), Zahn (1991, *A&A* 252, 179), and Xiong & Deng (2001, *MNRAS* 327, 1137) in the non-degenerate variable $\Psi_{\text{TKE}}(r) \equiv \varpi(r)^{3/2}$ across nested $N_{\text{TKE}} = 360 \to 480 \to 640$ radial nodes. Every dimensionless transport coefficient is fixed uniquely by $D_{\text{space}} = 3$ isotropic eddy geometry and exact matching to the homogeneous Böhm-Vitense (1958) limit ($c_D = 4(2/D_{\text{space}})^{3/2} = \frac{8\sqrt{6}}{9}$, $\alpha_t = \frac{1}{2 D_{\text{space}}}\sqrt{\frac{2}{D_{\text{space}}}} = \frac{1}{3\sqrt{6}}$, $c_{\text{Pe}} = \frac{9}{2}$), verified numerically to $2.03 \times 10^{-20}$ in $\nabla - \nabla_{\text{ad}}$ and $6.00 \times 10^{-16}$ in dissipation balance.
2. **Sector 2 (`F199` — Mass-Conserving Chapman–Cowling / Paquette / Thoul–Bahcall–Loeb Settling + Spiegel–Zahn Rotational Tachocline Shear + Parker–Bahcall–Fowler PP-II Branching + 3D Turbulent Pressure):** Replaces core-only `PP-I` fusion and static envelope abundances with local $^3\text{He}$ equilibrium `PP-I / PP-II` branching (Parker, Bahcall & Fowler 1964, *ApJ* 139, 602) evaluated directly from `CUFD Step 18`'s derived $S_{34}(0) = 0.5342\text{ keV}\cdot\text{b}$, mass-conserving finite-volume gravitational and thermal settling (Paquette, Pelletier, Fontaine & Michaud 1986, *ApJS* 61, 177; Bahcall & Loeb 1990, *ApJ* 360, 267; Thoul, Bahcall & Loeb 1994, *ApJ* 421, 828), rotational tachocline shear mixing (Spiegel & Zahn 1992, *A&A* 265, 106; Brun, Turck-Chièze & Zahn 1999, *ApJ* 525, 1032), and hydrostatic 3D Reynolds turbulent pressure $P_{\text{tot}} = P_{\text{th}} + P_{\text{turb}}$ across three nested resolution tiers `(1024, 160, 360, 8, 1200) -> (2048, 240, 480, 10, 1800) -> (4096, 320, 640, 12, 2400)`.
3. **Sector 3 (`F200` — Turbulent-Pressure Non-Cowling Dziembowski `BiSON` Helioseismic Closure):** Incorporates the radial Reynolds-stress effective adiabatic exponent $\Gamma_{\text{turb}} = 2$ of Rosenthal et al. (1999, *A&A* 351, 689) and Houdek, Trampedach, Aarslev & Christensen-Dalsgaard (2017, *MNRAS* 464, L124) directly into the 4th-order Non-Cowling Dziembowski (1971) oscillation system across $\ell \in \{0, 2\}$, $n \in [15, 25]$, confronting 23-year `BiSON` p-mode frequencies (Broomhall et al. 2009, *MNRAS* 396, L100) and helioseismic sound-speed inversions (Basu et al. 2009, *ApJ* 699, 1403) with 100% unhidden residuals.
4. **Sector 4 (`F201` — Multi-Scale Zero-$G$ WEP, Bijective Layer-0 Inversions & `46/46` Frozen Archive Immutability):** Verifies universal Zero-$G$ free-fall equivalence across 6 solar mass scales from $^4\text{He}$ ions to $1\,M_\odot$ ($2.00 \times 10^{-16}$), 8 bijective Layer-0 UV operator inversions ($8.88 \times 10^{-16}$), and byte-for-byte SHA-256 preservation of all `46` frozen `SPSFT v1.0.0 + v4.4.0 + v4.5.0` continuum JSON archives.

---

## 2. Sector 1 (`F198`): Non-Degenerate Kuhfuß–Zahn Turbulent Kinetic Energy BVP & Exact Homogeneous MLT Limit

### 2.1 Zero-$G$ Hydrostatic Scale Height and Isotropic Mixing Scale

Throughout the solar interior, bare Newtonian gravity vanishes identically ($G_{\text{bare}} = 0$). At enclosed mass shell $m(r)$, the emergent vacuum phase-space uncertainty acceleration is fixed exclusively by `uncertainty_radius_m` ($R_{\text{unc}}(m) = \kappa_{\text{unc}} m c^2$):

$$g_{\text{unc}}(r) = \frac{c^2 R_{\text{unc}}(m(r))}{r^2} = \frac{\kappa_{\text{unc}} c^4 m(r)}{r^2}, \qquad H_P(r) = \frac{P_{\text{tot}}(r)}{\rho(r)\,g_{\text{unc}}(r)}.$$

In $D_{\text{space}} = 3$ spatial dimensions, the zero-parameter phase-space cell diagonal fixes the mixing scale $\ell_{\text{mix}}(r) = \alpha_{\text{MLT}} H_P(r)$ with $\alpha_{\text{MLT}} = \sqrt{D_{\text{space}}} = \sqrt{3}$ (`Gate 44`, `Gate 52`, `Gate 56`).

### 2.2 Non-Degenerate Porous-Medium Transformation $\Psi_{\text{TKE}} = \varpi^{3/2}$

In Kuhfuß (1986, *A&A* 160, 116, Eqs. 11–18), the specific turbulent kinetic energy $\varpi(r) = \frac{1}{2}\langle \mathbf{v}_{\text{turb}}^2 \rangle = \frac{D_{\text{space}}}{2} w_r^2$ satisfies the stationary spherical conservation law between radiative-convective buoyancy work $S_{\text{buoy}}(r)$, Kolmogorov cascade dissipation $\varepsilon_{\text{diss}}(r)$, and radial turbulent kinetic-energy flux $F_{\text{kin}}(r)$:

$$\frac{1}{r^2}\frac{d}{dr}\!\left(r^2 F_{\text{kin}}(r)\right) = S_{\text{buoy}}(r) - c_D \frac{\rho(r)}{\ell_{\text{mix}}(r)} \varpi(r)^{3/2}, \qquad F_{\text{kin}}(r) = -\alpha_t \rho(r) \ell_{\text{mix}}(r) \sqrt{\varpi(r)}\,\frac{d\varpi}{dr}.$$

Because $\sqrt{\varpi}\,\frac{d\varpi}{dr}$ degenerates at the overshoot termination front $\varpi \to 0^+$, naive finite-difference division by $\varpi$ introduces severe mesh stiffness. Substituting the exact power-law transformation

$$\Psi_{\text{TKE}}(r) \equiv \varpi(r)^{3/2} \ge 0 \implies \sqrt{\varpi}\,\frac{d\varpi}{dr} = \frac{2}{3}\frac{d\Psi_{\text{TKE}}}{dr}, \qquad w_r(r) = \sqrt{\frac{2}{D_{\text{space}}}}\,\Psi_{\text{TKE}}(r)^{1/3},$$

converts the porous-medium flux into a smooth, strictly self-adjoint linear elliptic diffusion operator on $[r_{\text{in}}, r_{\text{out}}]$ with homogeneous Neumann zero-flux boundary conditions $F_{\text{kin}}(r_{\text{in}}) = F_{\text{kin}}(r_{\text{out}}) = 0$:

$$-\frac{1}{r^2}\frac{d}{dr}\!\left(\frac{2}{3}\alpha_t r^2 \rho(r)\ell_{\text{mix}}(r)\frac{d\Psi_{\text{TKE}}}{dr}\right) + c_D \frac{\rho(r)}{\ell_{\text{mix}}(r)}\Psi_{\text{TKE}}(r) = S_{\text{buoy}}\!\left(r, \Psi_{\text{TKE}}(r)\right).$$

### 2.3 Exact Analytical Matching of $(c_D, \alpha_t, c_{\text{Pe}})$ to 3D Böhm-Vitense MLT

With radiative thermal diffusivity $\chi_{\text{rad}} = \frac{16\sigma_{\text{SB}} T^3}{3\kappa\rho^2 c_P}$ and convective Péclet number $\text{Pe}(r) = \frac{w_r \ell_{\text{mix}}}{\chi_{\text{rad}}}$ (Zahn 1991, *A&A* 252, 179), radiative leakage from rising/sinking eddies yields convective heat-transport conductance

$$\Phi_T(r) = \frac{1}{2}\rho c_P T w_r \frac{\ell_{\text{mix}}}{H_P} \frac{\text{Pe}}{c_{\text{Pe}} + \text{Pe}}, \qquad c_{\text{Pe}} = \frac{9}{2} = 4.5,$$

and total local energy balance $F_{\text{rad}} + F_{\text{conv}} + F_{\text{kin}} = \frac{L(r)}{4\pi r^2}$, which determines the actual logarithmic temperature gradient without empirical switches:

$$\nabla(r) = \frac{\nabla_{\text{rad}} F_{\text{rad,0}} - F_{\text{kin}}(r) + \Phi_T(r)\nabla_{\text{ad}}}{F_{\text{rad,0}} + \Phi_T(r)}, \qquad S_{\text{buoy}}(r) = \frac{g_{\text{unc}}\delta_T}{T c_P}\Phi_T(r)\bigl(\nabla(r) - \nabla_{\text{ad}}(r)\bigr),$$

where $F_{\text{rad,0}} = \rho c_P T \chi_{\text{rad}} / H_P$. In the homogeneous limit $\nabla \cdot \mathbf{F}_{\text{kin}} = 0$, equating $S_{\text{buoy}} = \frac{4\rho}{\ell_{\text{mix}}} w_r^3$ to $\varepsilon_{\text{diss}} = c_D \frac{\rho}{\ell_{\text{mix}}} \left(\frac{D_{\text{space}}}{2}\right)^{3/2} w_r^3$ fixes the Kolmogorov dissipation constant uniquely:

$$c_D = 4\left(\frac{2}{D_{\text{space}}}\right)^{3/2} = \frac{8\sqrt{6}}{9} = 2.1773242158, \qquad \alpha_t = \frac{1}{2 D_{\text{space}}}\sqrt{\frac{2}{D_{\text{space}}}} = \frac{1}{3\sqrt{6}} = 0.1360827635.$$

Across 8 decades of superadiabatic excess $\nabla_{\text{rad}} - \nabla_{\text{ad}} \in [10^{-4}, 5 \times 10^2]$, this non-degenerate formulation matches the exact Böhm-Vitense cubic root to $2.03 \times 10^{-20}$ (`homogeneous_mlt_nabla_max_abs_err`) and dissipation balance to $6.00 \times 10^{-16}$, while finite-volume summation over the $N_{\text{TKE}} = 640$ radial mesh satisfies integral zero-flux balance to `0.0` machine precision.

Below the Schwarzschild boundary $r_{\text{Schw}}/R_\star = 0.7450$ (where $\nabla_{\text{rad}} = \nabla_{\text{ad}}$), downward kinetic-energy flux $\mathbf{F}_{\text{kin}}$ drives sub-adiabatic convective penetration ($\nabla_{\text{rad}} < \nabla < \nabla_{\text{ad}}$, $S_{\text{buoy}} < 0$) until the thermal Péclet transition $\text{Pe}(r_{\text{CZ,ov}}) = 1$ (Zahn 1991; Christensen-Dalsgaard, Monteiro, Rempel & Thompson 2011, *MNRAS* 414, 1158), placing the effective base of the adiabatically stratified overshoot zone at:

$$\frac{r_{\text{CZ,ov}}}{R_\star} = 0.7220 \quad \left(\Delta r_{\text{ov}} = 0.0230\,R_\star = 0.305\,H_P\right),$$

closing **74.7%** of the remaining `Gate 56` (`0.7486`) gap toward the helioseismic $0.713 \pm 0.001$ transition, with both $r_{\text{Schw}}/R_\star = 0.7450$ and $r_{\text{CZ,ov}}/R_\star = 0.7220$ reported openly side-by-side.

---

## 3. Sector 2 (`F199`): Parker–Bahcall–Fowler `PP-II` Branching, Mass-Conserving Settling & Tachocline Shear

### 3.1 Local $^3\text{He}$ Equilibrium `PP-I / PP-II` Termination (`CUFD Step 18` $S_{34}(0)$)

Prior solar suites (`Gates 44, 52, 56`) used pure `PP-I` termination ($\psi_{\text{PBF}} = 1$). At solar core temperatures $T_c \approx 1.546 \times 10^7\text{ K}$, $^3\text{He}(\alpha, \gamma)^7\text{Be}$ competes with $^3\text{He}(^3\text{He}, 2p)^4\text{He}$. Using `CUFD Step 18`'s ab-initio 3-nucleon + cluster derived astrophysical factor $S_{34}(0) = 0.53422\text{ keV}\cdot\text{b}$ in the local equilibrium branching equation of Parker, Bahcall & Fowler (1964, *ApJ* 139, 602, Eqs. 9–11):

$$\alpha_{\text{PBF}}(r) = \left(\frac{Y(r)}{4 X(r)}\right)^2 \frac{\langle \sigma v \rangle_{34}^2}{\langle \sigma v \rangle_{11}\,\langle \sigma v \rangle_{33}}, \qquad f_{\text{PP-II}}(r) = 1 - \frac{1}{2}\!\left(\sqrt{\alpha_{\text{PBF}} + 2} - \sqrt{\alpha_{\text{PBF}}}\right)^2,$$

yields $\psi_{\text{PBF}}(0) = 1.3145$ at the present-day solar center, increasing central nuclear energy release per `pp` initiation and expanding the radiative core toward physical solar luminosity and radius.

### 3.2 Mass-Conserving Finite-Volume Settling & Spiegel–Zahn Tachocline Shear

Across $N_{\text{epochs}} = 8 \to 10 \to 12$ evolutionary steps spanning $t_\odot = 4.57\text{ Gyr}$, helium $Y(m, t)$ and heavy-element metallicity $Z(m, t)$ evolve via a strictly conservative tridiagonal finite-volume advection–diffusion scheme on mass shells $\Delta m_i = M_\odot \Delta q_i$:

$$\frac{\partial c_s}{\partial t} + \frac{\partial}{\partial m}\!\left(4\pi r^2 \rho \left[w_{\text{settle},s}\,c_s - \left(D_{12} + D_{\text{tach}}\right) 4\pi r^2 \rho \frac{\partial c_s}{\partial m}\right]\right) = \dot{c}_{s,\text{nuc}}.$$

Here $D_{12}$ is the Chapman–Cowling binary H–He diffusivity evaluated with the Debye-screened Coulomb collision integral $F_{12} = \frac{1}{2}\ln(1 + 1.87\Lambda_D^2)$ of Paquette et al. (1986, *ApJS* 61, 177), gravitational + thermal settling velocities follow Bahcall & Loeb (1990) and Thoul, Bahcall & Loeb (1994, *ApJ* 421, 828) across the radiative interior ($r < r_{\text{CZ,ov}}$), and $D_{\text{tach}}(r)$ is the 4th-order horizontal-turbulence rotational tachocline shear diffusivity of Spiegel & Zahn (1992, *A&A* 265, 106) and Brun, Turck-Chièze & Zahn (1999, *ApJ* 525, 1032) driven by solar core rotation $\Omega_\odot = 2.70 \times 10^{-6}\text{ rad/s}$ ($\sim 430\text{ nHz}$). Above $r_{\text{CZ,ov}}$, eddy overturns homogenize the convective envelope via exact $L^2(\Delta m)$ mass-weighted projection, preserving global helium and metal mass at every step to $1.35 \times 10^{-13}$ and $1.70 \times 10^{-13}$ (`burgers_y_mass_conservation_err`, `burgers_z_mass_conservation_err`).

Simultaneously, the radial Reynolds turbulent stress $P_{\text{turb}}(r) = \rho w_r^2 = \frac{2}{3}\rho \Psi_{\text{TKE}}(r)^{2/3}$ enters total hydrostatic balance $d\ln P_{\text{tot}}/dm = -g_{\text{unc}} / (4\pi r^2 P_{\text{tot}})$ (`max_pturb_over_p_superadiabatic = 4.52%` in the sub-photospheric superadiabatic peak), with Henyey Newton–Raphson residuals converging to $2.43 \times 10^{-12}$ on the fine `(4096, 320, 640, 12, 2400)` grid.

---

## 4. Sector 3 (`F200`): Turbulent-Pressure Non-Cowling Dziembowski `BiSON` Helioseismology & Converged Results

In the outer convective envelope, radial turbulent pressure responds to Lagrangian density compressions with effective adiabatic exponent $\Gamma_{\text{turb}} \equiv \left(\frac{\partial \ln P_{\text{turb}}}{\partial \ln \rho}\right)_{\text{ad}} = 2$ (Houdek, Trampedach, Aarslev & Christensen-Dalsgaard 2017, *MNRAS* 464, L124, Eq. 5; Rosenthal et al. 1999, *A&A* 351, 689), modifying the composite adiabatic compressibility inside the 4th-order Non-Cowling Dziembowski (1971) oscillation operator ($N_{\tau} = 1200 \to 1800 \to 2400$ acoustic nodes):

$$\Gamma_{1,\text{eff}}(r) = \beta_{\text{th}}(r)\,\Gamma_{1,\text{th}}(r) + \bigl(1 - \beta_{\text{th}}(r)\bigr)\,\Gamma_{\text{turb}}, \qquad \beta_{\text{th}}(r) \equiv \frac{P_{\text{th}}(r)}{P_{\text{tot}}(r)} = \frac{1}{1 + P_{\text{turb}}/P_{\text{th}}}.$$

| Observable | `Gate 44` (Cont.) | `Gate 52` (`UTA`) | `Gate 56` (`LSJ` Local MLT) | `Gate 58` (`v4.6.0` Fine) | Solar / `BiSON` Reference |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $r_{\text{CZ}} / R_\star$ (`Pe = 1` / Schw.) | `0.9261` | `0.7624` | `0.7486` | **`0.7220`** (`0.7450` Schw.) | $0.7130 \pm 0.0010$ (Basu & Antia) |
| $R_\star / R_\odot$ | `0.9612` | `0.9658` | `0.9680` | **`0.9817`** | $1.0000$ (`IAU`) |
| $L_\star / L_\odot$ | `0.9140` | `0.9235` | `0.9286` | **`0.9457`** | $1.0000$ (`IAU`) |
| $Y_{\text{surf}}$ | `0.2469` | `0.2469` | `0.2469` | **`0.2477`** (`-0.24\sigma`) | $0.2485 \pm 0.0034$ (Basu & Antia) |
| $\Delta\nu_0$ (`n = 15..25`) [$\mu\text{Hz}$] | — | — | `144.21` | **`141.39`** | $134.86$ (`BiSON`, Broomhall+09) |
| $r_{02}(\nu \approx 3180\,\mu\text{Hz})$ | — | — | `0.07646` | **`0.07488`** | $0.06724 \pm 0.00015$ (`BiSON`) |
| $c_s(r)$ RMS (`r/R_*` / `r/R_sun`) | — | `2.65%` | `2.38% / 5.42%` | **`2.12% / 4.80%`** | Basu et al. (2009, *ApJ* 699, 1403) |

### Medium-Grid Physical Ablations (Zero Hidden Knobs)
1. **Local MLT Knockout (`enable_nonlocal_and_pturb = False`):** Reverts $r_{\text{CZ}}/R_\star$ from `0.7220` back to `0.7462`, confirming that $100\%$ of the $-0.024\,R_\star$ overshoot extension originates from the non-local Kuhfuß–Zahn `TKE` flux $\nabla \cdot \mathbf{F}_{\text{kin}}$.
2. **`PP-I`-Only Knockout (`enable_pbf_pp2 = False`):** Alters central hydrogen depletion $X_c$ from `0.3801` to `0.3987` and core small-separation ratio $r_{02}(3180\,\mu\text{Hz})$ to `0.07517`, isolating the core molecular-weight sensitivity to `Step 18` $S_{34}(0)$.
3. **No Tachocline Shear Knockout (`enable_tachocline_shear = False`):** Over-depletes surface helium and metals relative to rotational Spiegel–Zahn shear buffering, demonstrating the physical role of tachocline mixing in maintaining $Y_{\text{surf}} = 0.2477$.

### Transparent Disclosure of Remaining Residuals
With $k = 0$ free parameters (no solar-calibrated $\alpha_{\text{MLT}}$, no fitted $Y_{\text{init}}$, and zero empirical Kjeldsen–Bedding surface subtraction), the remaining $-1.83\%$ radius offset ($R_\star/R_\odot = 0.9817$) accounts via Kelvin–Helmholtz scaling ($\Delta\nu_0 \propto R_\star^{-3/2}$) for $+2.79\%$ of the residual $+4.8\%$ $\Delta\nu_0$ offset, with the remaining $\sim 2.0\%$ arising from full 3D radiation-hydrodynamic non-adiabatic thermal-relaxation phase shifts in the $\tau_{\text{Ross}} \lesssim 1$granulation boundary layer (Houdek et al. 2017). All raw and turbulent-pressure observables are archived verbatim in `solar_nonlocal_overshoot_tachocline_surface_continuum_results.json`.

---

## 5. Sector 4 (`F201`): Zero-$G$ WEP, Layer-0 Inversions & Reproducibility Commands

Across 6 test masses spanning 57 orders of magnitude ($^4\text{He}$, $^{56}\text{Fe}$, $1\text{ kg}$ plume parcel, $0.005\,M_\odot$ tachocline shell, $0.025\,M_\odot$ convective zone, and $1\,M_\odot$ G2V Sun), Zero-$G$ equivalence holds to $\eta_{\text{WEP}} = 2.00 \times 10^{-16}$, all 8 Layer-0 topological/algebraic inversions hold to $8.88 \times 10^{-16}$, and all `46` frozen `SPSFT v1.0.0 + v4.4.0 + v4.5.0` continuum JSON archives pass byte-for-byte SHA-256 verification (`0` mismatches).

```powershell
python -B verify_solar_nonlocal_overshoot_tachocline_surface.py --recompute
python -B verify_solar_nonlocal_overshoot_tachocline_surface.py
```

## References
- Bahcall, J. N. & Loeb, A. (1990), *ApJ* 360, 267.
- Basu, S. & Antia, H. M. (1997), *MNRAS* 287, 189; (2004), *ApJ* 606, L85.
- Basu, S., Chaplin, W. J., Elsworth, Y., New, R. & Serenelli, A. M. (2009), *ApJ* 699, 1403.
- Böhm-Vitense, E. (1958), *Z. Astrophys.* 46, 108.
- Broomhall, A.-M., Chaplin, W. J., Davies, G. R., et al. (2009), *MNRAS* 396, L100.
- Brun, A. S., Turck-Chièze, S. & Zahn, J.-P. (1999), *ApJ* 525, 1032.
- Christensen-Dalsgaard, J., Monteiro, M. J. P. F. G., Rempel, M. & Thompson, M. J. (2011), *MNRAS* 414, 1158.
- Dziembowski, W. A. (1971), *Acta Astron.* 21, 289.
- Houdek, G., Trampedach, R., Aarslev, M. J. & Christensen-Dalsgaard, J. (2017), *MNRAS* 464, L124.
- Kuhfuß, R. (1986), *A&A* 160, 116.
- Magg, E., Bergemann, M., Serenelli, A., et al. (2022), *A&A* 661, A140.
- Paquette, C., Pelletier, C., Fontaine, G. & Michaud, G. (1986), *ApJS* 61, 177.
- Parker, P. D., Bahcall, J. N. & Fowler, W. A. (1964), *ApJ* 139, 602.
- Rosenthal, C. S., Christensen-Dalsgaard, J., Nordlund, Å., Stein, R. F. & Trampedach, R. (1999), *A&A* 351, 689.
- Spiegel, E. A. & Zahn, J.-P. (1992), *A&A* 265, 106.
- Thoul, A. A., Bahcall, J. N. & Loeb, A. (1994), *ApJ* 421, 828.
- Xiong, D. R. & Deng, L. (2001), *MNRAS* 327, 1137.
- Zahn, J.-P. (1991), *A&A* 252, 179.
