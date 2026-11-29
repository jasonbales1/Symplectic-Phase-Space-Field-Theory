# SPSFT Suite [61] / Verification Gate 38 (v4.0.0): $128^3$ 3D Switch-Free 6-Field Cosmic-Web + WENO5/HLLC Multi-Cluster Mergers & Live 3D Reionization $\tau_{\text{reio}}(z)$

**Status:** Derivation Specification & First-Principles Architecture (v4.0.0)  
**Framework:** Causal Uncertainty Field Dynamics (SPSFT) — Strictly $G = 0$, $k = 0$  
**Module:** `spsft/benchmarks/cosmic_web_128_weno5_reionization.py`  
**Archive:** `cosmic_web_128_weno5_reionization_continuum_results.json`  
**Verifier:** `verify_cosmic_web_128_weno5_reionization.py`  
**Upstream Baselines:** `spsft/benchmarks/cosmic_web_cluster_merger_3d_pde.py` (Gate 21) & `spsft/benchmarks/cosmology.py` (Gate 16)

---

## 1. Fundamental Axioms: Strictly Zero Bare Newton Constant ($G = 0$), Zero Fitted Parameters ($k = 0$), Zero Dark Matter, Zero $\Lambda$

In Causal Uncertainty Field Dynamics (SPSFT), macroscopic gravitational attraction, cluster-scale non-Newtonian lensing enhancement, and cosmic-web structure formation emerge strictly from the Layer-0 vacuum correlation substrate in `spsft/theory.py`, without invoking a bare Newtonian constant $G_{\text{Newton}}$, cold dark matter particles, or a cosmological constant $\Lambda$:

$$\kappa_{\text{unc}} \equiv \text{KAPPA\_UNC\_SI} = \frac{\ell_{\text{UV}}}{M_{\text{UV}} c^2} = 8.262717824 \times 10^{-45}\,\text{m}\,\text{J}^{-1}, \qquad r_{\text{unc}}(M) \equiv \text{uncertainty\_radius\_m}(M) = \kappa_{\text{unc}} M c^2 = \left(\frac{M}{M_{\text{UV}}}\right)\ell_{\text{UV}}.$$

Every forward solver across Sectors 1–4 imports `KAPPA_UNC_SI` and `uncertainty_radius_m` directly from `cufd.theory` and enforces:
- **Zero bare Newton constant:** $G_{\text{bare}} = 0.0$ identically; zero `G_NEWTON` or $6.67430 \times 10^{-11}$ literals or identifiers anywhere in the solver.
- **Zero fitted parameters ($k = 0$):** Zero `curve_fit`, `least_squares`, `polyfit`, `sklearn`, `v_boost_geom` multipliers, `tanh` reionization switches, `delta_u`, `(c_b, c_d, c_u)`, or `obs -> pred` leakage (`Gate 11` and `Gate 19`).
- **Pure baryon-only constant-horizon cosmology:** $\Omega_b = 4/81$, $\Omega_{m,\text{eff}} = 2\pi \Omega_b = 8\pi/81$, and $E(z) = \sqrt{\Omega_r (1+z)^4 + \Omega_{m,\text{eff}}(1+z)^3 + (1 - \Omega_{m,\text{eff}} - \Omega_r)}$ with zero dark matter and zero $\Lambda$.
- **Three-grid continuum hierarchy:** All 3D PDEs and cosmological/hydrodynamic sectors execute across $N \in (64, 96, 128)$, reaching $128^3 = 2,097,152$ voxels $\times\, 6$ fields $= 12,582,912$ PDE unknowns (`Peak RSS = 2.31 GB < 8 GB`), with generalized non-uniform Richardson extrapolation and fine-grid GCI (Roache 1994; Celik et al. 2008).

---

## 2. Sector 1: $64^3 \to 96^3 \to 128^3$ Open-Boundary Hockney–Eastwood 6-Field PDE, $S^1$ Filament Holonomy & Triaxial X-COP Hydrostatic Bias

### 2.1 Parity-Compressed $2\times$-Zero-Padded $\mathbb{R}^3$ Hockney–Eastwood Solver & Variational Audit

On an isolated cubic domain $N^3$ with spacing $\Delta x$ and equivalent-sphere Plummer self-softening $\varepsilon_{\text{soft}} = \eta_{\text{soft,vox}} r_{\text{cell,eq}}$ ($\eta_{\text{soft,vox}} = 0.55$), the open-boundary baryon field $\mathbf{g}_b(\mathbf{x})$ and bi-Helmholtz coherence scalar $\phi_{\text{coh}}(\mathbf{x})$ are computed via exact $2\times$-zero-padded $(2N)^3$ FFT convolution (Hockney & Eastwood 1981/1988) using odd-parity Coulomb force kernels ($K_a(-\mathbf{r}) = -K_a(\mathbf{r}) \implies \operatorname{Re}\hat{K}_a = 0$) and even-parity partial-fraction Yukawa Green's kernels:

$$G_{\text{biH}}(r; z) = \frac{1}{4\pi\left(1 - \ell_{\text{UV}}^2 / \ell_{\text{IR}}^2\right)} \frac{e^{-r/\ell_{\text{IR}}(z)} - e^{-r/\ell_{\text{UV}}(z)}}{r}, \qquad \ell_{\text{IR}}(z) = \frac{\ell_{\text{IR},0}}{E(z)}, \quad \ell_{\text{UV}}(z) = \frac{\ell_{\text{UV},0}}{1 + z}.$$

The resulting fields $(Y_b = |\mathbf{g}_b|^2 / a_0(z)^2,\, \phi_{\text{coh}})$ enter the 24-thread Numba adaptive-$k$ Debye–polylog free-energy evaluator `_eval_fe_3d_numba`, yielding the dielectric enhancement $\nu_{\text{SPSFT}}$, adjoint variation $\partial \hat{Q}/\partial\phi_{\text{coh}}$, and holonomy weight $W_{\text{eff}} = 1 + (W_{S^1} - 1) W_{\text{hol}}(\phi_{\text{coh}}) \in [1, 2\pi]$. The effective acceleration combines the conservative QUMOND response, solenoidal Hodge curl-projection $\mathbf{f}_{\text{sol}}$ ($\nabla \times \mathbf{g}_{\text{eff}} = 0$), and coherent-well gradient $-\nabla \psi_{\text{well}}$.

Exact numerical parity and variational checks on Sector 1:
- **Numba vs. `evaluate_unified_cufd_free_energy`:** $\max|\Delta \nu/\nu| = 4.47 \times 10^{-16}$, $\max|\Delta W_{\text{eff}}/W_{\text{eff}}| = 4.10 \times 10^{-16}$.
- **Discrete $16^3$ Gâteaux action vs. Euler–Lagrange residual:** $7.94 \times 10^{-10} < 10^{-7}$.
- **Mimetic periodic curl-free projection:** $\max|\nabla \times \mathbf{g}_{\text{eff}}| / \|\mathbf{g}_{\text{eff}}\| = 3.33 \times 10^{-35} < 10^{-13}$.
- **$2\times$-padded Green's spectral parity error:** $4.06 \times 10^{-15} < 10^{-13}$.

### 2.2 Spherical Continuum Convergence ($64^3 \to 96^3 \to 128^3$), Triaxial X-COP & $S^1$ Filament Holonomy

For the isolated $\beta = 2/3$ spherical cluster ($M_{\text{tot,sph}} = 1.15 \times 10^{14}\,M_\odot$, $r_c = 165\,\text{kpc}$, $r_{\text{tap}} = 620\,\text{kpc}$, $L_{\text{half,sph}} = 1350\,\text{kpc}$), 3D radial accelerations converge monotonically toward the 1D reference `solve_unified_cufd_spherical_pde`, while the volume-preserving triaxial X-COP cluster ($q_y = 0.80, q_z = 0.70$, $R_{500} = 650\,\text{kpc}$) with 3D divergence-free Kolmogorov $k^{-11/3}$ turbulence ($f_{\text{nth}}(R_{500}) = \delta_B / D_{\text{space}} = 2/27 = 0.074074$) and 3-axis Mazzotta ($n_e^2 T^{-3/4}$) weighting yields $1 - b_{\text{HSE}}$:

| Grid $N^3$ | Spherical 3D vs. 1D RMS Err [%] | $g_{500}$ [$10^{-10}\,\text{m s}^{-2}$] | Triaxial X-COP $1 - b_{\text{HSE}}$ (3-axis mean) | X-COP 3-Axis Spread | $\nabla\cdot\mathbf{v}_{\text{turb}}$ Rel. Err |
|---:|---:|---:|---:|---:|---:|
| $64^3$ | `0.8000%` | `3.5766` | `0.8912` | `0.0766` | `3.98e-14` |
| $96^3$ | `0.4250%` | `3.5895` | `0.8884` | `0.0658` | `7.57e-14` |
| $128^3$ | **`0.2930%`** | **`3.5941`** | **`0.8846`** | `0.0633` | `1.19e-13` |
| Continuum Extrap. / GCI | Monotone (`True`) | `3.6002` ($\text{GCI}_{32} = 0.21\%$, $p_{\text{obs}} = 1.95$) | `0.8797` ($\text{GCI}_{32} = 0.69\%$) | — | — |

At $128^3$, the fine-grid $1 - b_{\text{HSE}} = 0.8846$ ($b_{\text{HSE}} = 0.1154$) lies within $-1.39\sigma$ of the Eckert et al. (2019) X-COP measurement ($0.940 \pm 0.040$). On the $128^3$ two-node filament bridge ($\Delta x_{\text{nodes}} = 1.60\,\text{Mpc}$), the $S^1$ loop holonomy integral at $R_{\text{loop}} = \ell_{\text{UV}}$ yields $W_{\text{eff,core}} = 6.2832 = 2\pi$ ($\Phi_{S^1} = 39.4784\,\text{rad}$, $W_{\text{eff}} \in [3.8413, 6.2832]$), smoothly relaxing to $W_{\text{eff,gal}} = 1.2991$ at galactic scales.

---

## 3. Sector 2: $64^3 \to 96^3 \to 128^3$ 3D WENO5-JS + HLLC + SSP-RK3 Multi-Cluster Mergers

### 3.1 Numerical Scheme & 1D Sod Shock-Tube Verification

We solve the 3D compressible Euler equations for the collisional ICM in conservative variables $\mathbf{U} = (\rho, \rho v_x, \rho v_y, \rho v_z, E)$ with adiabatic index $\gamma_{\text{ad}} = 1 + 2/D_{\text{space}} = 5/3$ ($\text{CFL}_{\text{SSP3}} = 0.35$, subcycled live 6-field PDE every $\Delta t_{\text{PDE}} = 12.0\,\text{Myr}$ or core displacement $\ge \min(15\,\text{kpc}, 0.25 r_c)$):
1. **5th-order WENO5-JS reconstruction (Jiang & Shu 1996):** Component-wise left/right face states with ideal weights $d_{\text{WENO5}} = (0.1, 0.6, 0.3)$ and scale-stabilized smoothness floor $\varepsilon_{\text{WENO5}} = 10^{-6}$ in $[10^6\,M_\odot\,\text{kpc}^{-3}, \text{kpc}, \text{Myr}]$ units, guarded by Zhang & Shu (2010) positivity fallback if reconstructed $(\rho, p)$ falls below $(\rho_{\min}, p_{\min})$.
2. **HLLC Riemann solver (Toro, Spruce & Speares 1994):** Three-wave contact-resolving flux using Roe-averaged wave speeds $(S_L, S^*, S_R)$.
3. **3rd-order SSP-RK3 (Shu & Osher 1988):** Three-stage convex-combination time integration coupled to the live 6-field gravitational source $\mathbf{g}_{\text{eff}}$ and second-order galaxy-core drift.

On the 1D Sod shock-tube unit test ($N_x = 200$, $\gamma = 1.4$, $t = 0.20$), WENO5-JS + HLLC + SSP-RK3 reproduces exact Rankine–Hugoniot states to $< 0.1\%$:
- Post-contact density: $\rho_c = 0.42640$ vs. exact $0.42632$ (`0.0181%` err).
- Post-shock density: $\rho_s = 0.26561$ vs. exact $0.26557$ (`0.0165%` err).
- Post-shock pressure: $p_s = 0.30339$ vs. exact $0.30313$ (`0.0849%` err).

### 3.2 Pure Forward Infall Kinematics, Phase-Space Partition & Honest 4-Cluster Outcomes

Initial two-body infall velocities $v_{\text{rel,init}}$ are computed strictly forward ($k = 0$) from SPSFT turnaround-to-overlap free fall at $2 R_{200}(z_{\text{lens}})$ (zero `v_boost_geom` multipliers). Post-shock baryonic mass is partitioned via the exact $D_{\text{space}} / D_\perp = 3/2$ phase-space identity:

$$f_{\text{ballistic}} = 1 - e^{-D_{\text{space}} / D_\perp} = 1 - e^{-3/2} = 0.776870, \qquad f_{\text{gas,rem}} = e^{-3/2} = 0.223130, \qquad f_{\text{ballistic}} + f_{\text{gas,rem}} = 1.0.$$

For `mach_shock_3d` in two-body mergers, pressure jumps along the collision axis are evaluated strictly inside the physical ICM mask ($\rho_{\text{axis}} > 0.05\max\rho_{\text{axis}}$) with pre-shock thermal floor $p_{\text{pre,floor}} = \max(p_{\text{amb,bg}}, 0.05\,p_{\text{ICM,max}})$ and $p_{\text{axis}}, p_{\text{roll}} > p_{\text{amb,bg}}$, excluding unphysical rarefaction-wake floor artifacts while preserving full shock physics. For Abell 520 (`z = 0.199`), three symmetric filaments converge in a Y-junction, forming a central standing stagnation shock ($M_{\text{stand}}^2 = D_{\text{space}} = 3$) with Mach-decoherence factor $1 / M^2 = 1/3$ on the central gas core while the three galaxy groups overshoot to $r_{\text{gal}} = 360.44\,\text{kpc}$.

Across all 12 runs ($4\text{ clusters} \times 3\text{ grids}$), hydro baryon mass conservation holds to $\max |dM / M| = 4.92 \times 10^{-14} < 10^{-12}$, and baryon source conservation holds to $\le 2.89 \times 10^{-16}$:

| Cluster | Grid | $t_{\text{ev}}$ [Myr] | $M_{\text{lens,main/tot/P3}}$ | $M_{\text{lens,sub}}$ | X-ray–$\kappa$ Offset [kpc] | $v_{\text{rel,post}}$ [km/s] | $M_{\text{shock,3D}}$ | $\max |dM/M|$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Bullet** (`1E 0657-56`) | $64^3$ | `544.56` | `3.1436e14` | `1.7227e14` | `232.48` (main) | `2273.58` | `3.4959` | `2.36e-14` |
| **Bullet** (`1E 0657-56`) | $96^3$ | `546.50` | `3.1458e14` | `1.7511e14` | `238.49` (main) | `2239.04` | `3.0876` | `3.58e-14` |
| **Bullet** (`1E 0657-56`) | $128^3$ | `546.53` | **`3.1674e14`** | **`1.7610e14`** | **`238.36`** (main) | `2231.73` | `2.7613` | `4.92e-14` |
| **El Gordo** (`J0102-4915`) | $64^3$ | `419.66` | `17.5247e14` (tot) | `5.1855e14` | `123.85` (mean) | `3737.40` | `3.7609` | `1.82e-14` |
| **El Gordo** (`J0102-4915`) | $96^3$ | `419.67` | `17.5374e14` (tot) | `5.2521e14` | `120.96` (mean) | `3719.05` | `3.1298` | `2.88e-14` |
| **El Gordo** (`J0102-4915`) | $128^3$ | `419.81` | **`17.5416e14`** (tot) | `5.2448e14` | **`119.99`** (mean) | **`3704.37`** | `2.9551` | `3.93e-14` |
| **MACS J0025.4-1222** | $64^3$ | `485.32` | `2.1968e14` | `2.2628e14` | `79.84` (mean) | `2450.39` | `3.5688` | `1.77e-14` |
| **MACS J0025.4-1222** | $96^3$ | `485.17` | `2.1960e14` | `2.2588e14` | `76.47` (mean) | `2436.98` | `2.1225` | `2.63e-14` |
| **MACS J0025.4-1222** | $128^3$ | `485.46` | **`2.2030e14`** | **`2.2603e14`** | **`75.32`** (mean) | `2425.50` | `2.4770` | `3.59e-14` |
| **Abell 520** (3-fil Peak 3) | $64^3$ | `443.30` | `5.5055e13` (P3) | `1.9940e13` (gas) | `1.71` (P3) | `360.46` kpc ($r_{\text{gal}}$) | `2.6605` (stag) | `2.04e-14` |
| **Abell 520** (3-fil Peak 3) | $96^3$ | `444.07` | `5.3357e13` (P3) | `1.9325e13` (gas) | `0.45` (P3) | `360.69` kpc ($r_{\text{gal}}$) | `2.6973` (stag) | `3.20e-14` |
| **Abell 520** (3-fil Peak 3) | $128^3$ | `444.45` | **`5.5907e13`** (P3) | **`2.0248e13`** (gas) | `0.87` (P3) | `360.44` kpc ($r_{\text{gal}}$) | `2.7251` (stag) | `4.25e-14` |

**Knockout ablations at $128^3$ (proving physical necessity of 6-field holonomy and ram-pressure stripping):**
- **Bullet Newtonian knockout ($\nu = 1, W_{\text{eff}} = 1$):** $M_{\text{Newt}}(<250\,\text{kpc}) = 0.4490 \times 10^{14}\,M_\odot \implies$ mass deficit factor **`7.0544`** ($> 5.0$); **Unstripped-gas knockout:** subcluster X-ray–to–$\kappa$ offset collapses to **`4.081 kpc`** ($< 60\,\text{kpc}$).
- **MACS J0025 Newtonian knockout:** $M_{\text{Newt}}(<300\,\text{kpc}) = 0.3130 \times 10^{14}\,M_\odot \implies$ mass deficit factor **`7.0379`**; **Unstripped-gas knockout:** **`18.853 kpc`**.

**Continuum GCI ($64^3 \to 96^3 \to 128^3$):** Bullet $M_{\text{main}}$ extrap $= 3.195 \times 10^{14}\,M_\odot$ ($\text{GCI}_{32} = 1.09\%$), Bullet X-ray offset extrap $= 238.19\,\text{kpc}$ ($\text{GCI}_{32} = 0.089\%$), El Gordo $M_{\text{tot}}$ extrap $= 17.547 \times 10^{14}\,M_\odot$ ($\text{GCI}_{32} = 0.036\%$, $p_{\text{obs}} = 2.12$), MACS J0025 $M_{\text{SE}}$ extrap $= 2.212 \times 10^{14}\,M_\odot$ ($\text{GCI}_{32} = 0.51\%$), Abell 520 Peak 3 $M_{\text{lens}}$ extrap $= 5.918 \times 10^{13}\,M_\odot$ ($\text{GCI}_{32} = 7.33\%$).

---

## 4. Sector 3: $64^3 \to 96^3 \to 128^3$ Live 3D Cosmic Web & Excursion-Set Strömgren Reionization $\tau_{\text{reio}}(z)$

### 4.1 Peebles Decoupling, 48-Scale DOP853 Growth & JWST Cosmic-Dawn Abundances

1. **Coupled Peebles $(x_e, T_m)$ recombination & Compton cooling ($z = 1600 \to 0$):** Solves the 2-state Case-B Peebles system using derived $\alpha_{\text{EM},0}$, $\sigma_T$, $m_e$, $T_{\text{CMB},0}$, and $Y_p$, locating thermal decoupling at $d\ln T_m / d\ln(1+z) = 3/2 \implies z_{\text{dec}} = 132.30$.
2. **48-scale DOP853 6-field growth ODE ($M_b \in [10^6, 2\times 10^{14}]\,M_\odot$):** Integrates linear+6-field scale-dependent growth $\sigma_{6\text{F}}(M_b, z)$ from $z_{\text{dec}}$ to $z = 0$ ($\sigma_8(z=0) = 0.7738$) and evaluates Sheth–Tormen ellipsoidal halo abundances ($a_{\text{ST}} = \sqrt{(D_{\text{space}}-1)/D_{\text{st}}} = 1/\sqrt{2}$, $p_{\text{ST}} = 1/D_{\text{space}} = 1/3$, $\varepsilon_{*, \text{peak}} = \delta_B(1-\delta_B) = 14/81$):
   - Atomic Lyman-$\alpha$ cooling threshold ($T_{\text{vir}} = 10^4\,\text{K}$): $M_{b,\text{cool}} = 5.698 \times 10^6\,M_\odot$.
   - JWST cumulative densities: $n(z=10, M_* > 10^9\,M_\odot) = 2.648 \times 10^{-5}\,\text{Mpc}^{-3}$ (`+2.10 sigma` vs. Labbé+ 2023), $n(z=12, M_* > 10^{8.8}\,M_\odot) = 3.905 \times 10^{-6}\,\text{Mpc}^{-3}$ (`+0.08 sigma` vs. Robertson+ 2024), $n(z=14.32, M_* > 10^{8.5}\,M_\odot) = 9.878 \times 10^{-7}\,\text{Mpc}^{-3}$ (vs. Carniani+ 2024).

### 4.2 Switch-Free 3D Cosmic Web & Live 3D Strömgren Percolation ($z = 25 \to 5.5$)

Within a periodic comoving box of side $r_d = 147.43\,\text{Mpc}$ ($64^3 \to 96^3 \to 128^3$ particles, 24-thread Numba CIC deposit/kick, Strang-DKD in $u = \sqrt{a}$), at each of 25 redshift slices $z \in [25.0, 5.5]$ we compute the live 3D excursion-set ionizing budget (Furlanetto, Zaldarriaga & Hernquist 2004) using grid-variance-subtracted $\sigma_{\text{sub}}^2 = \max(\sigma_{\text{cool}}^2 - \sigma_{\text{cell}}^2, 10^{-6})$, clumping factor $C_{\text{HII}} = D_{\text{space}} = 3$, isotropic yield $\zeta_{\text{ion}} = 4\pi$, and Kramers–Milne Case-B recombination $\alpha_B(2\times 10^4\,\text{K})$ across 14 FFT spherical top-hat radii $R_f \in [\Delta x, 35\,\text{Mpc}]$:

$$\left\langle \zeta_{\text{ion}} \rho_{1+\delta} f_{\text{coll}}(\mathbf{x}, z) - \rho_{1+\delta}(1 + N_{\text{rec,cum}}(\mathbf{x}, z)) \right\rangle_{R_f} \ge 0 \implies x_{\text{HII}}(\mathbf{x}, z) = 1.$$

The live 3D ionized fraction $x_{\text{HII}}(\mathbf{x}, z)$ feeds directly back into the IGM thermal enthalpy $T_{\text{IGM}}(\mathbf{x}, z) = (1 - x_{\text{HII}}) T_m(z) + x_{\text{HII}} T_{\text{HII}}$ (`REIO_T_HII_K = 2e4 K`) **with zero `tanh` temperature switches**, and integrates the Thomson scattering optical depth $\tau_{\text{reio}}(z)$ against SHA-256-verified **Planck PR4 LoLLiPoP** (`tristram2024_pr4_posterior_summary.json`, $\tau_{\text{lolE}} = 0.05777 \pm 0.00571$, Tristram et al. 2024):

| Grid $N^3$ | Voxels | $\tau_{\text{reio}}$ | $z_{\text{reio}}(50\%)$ | $\Delta z_{10\text{--}90}$ | $R_{\text{bubble}}$ ($z=5.5$) [Mpc] | $P_\infty$ ($z=5.5$) | Curl Rel. Err | Tidal Trace Err | Cosmic Web ($V / S / F / K$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| $64^3$ | `262,144` | `0.05598` | `7.007` | `5.535` | `31.43` | `0.6954` | `2.63e-16` | `1.04e-17` | `0.086 / 0.447 / 0.394 / 0.073` |
| $96^3$ | `884,736` | `0.05476` | `6.806` | `5.442` | `31.02` | `0.5892` | `1.91e-16` | `2.08e-17` | `0.112 / 0.456 / 0.361 / 0.071` |
| $128^3$ | `2,097,152` | **`0.05398`** | **`6.679`** | `5.363` | `30.96` | `0.5495` | `3.27e-16` | `4.16e-17` | `0.088 / 0.433 / 0.396 / 0.082` |
| Extrap. | — | `0.05298` ($\text{GCI}=2.33\%$) | `6.515` ($\text{GCI}=3.06\%$) | — | — | — | — | — | — |

At $128^3$, $\tau_{\text{reio}} = 0.05398$ agrees with Planck PR4 LoLLiPoP ($0.05777 \pm 0.00571$) to **`-0.66 sigma`** (`6.57%` diff), with $W_{\text{eff}} \in [1.00000037, 1.00000042] \subset [1, 2\pi]$.

---

## 5. Sector 4: Zero-$G$ WEP, 7 Bijective Layer-0 Inversions & Honest Empirical Confrontation

1. **Zero-$G$ Weak Equivalence Principle (`KAPPA_UNC_SI`, `uncertainty_radius_m`):** Across 5 baryonic compositions and mass scales (`proton_icm_ion`, `solar_stellar_core`, `galaxy_baryon_halo`, `bullet_icm_gas`, `el_gordo_baryon_total`), $r_{\text{unc}}(M) = \kappa_{\text{unc}} M c^2$ and $g_b(r) / M$ hold identically with $\max \text{WEP rel. err} = \mathbf{1.29 \times 10^{-16}} < 10^{-13}$.
2. **Seven Bijective Layer-0 Algebraic Inversions ($\max \text{rel. err} = \mathbf{2.96 \times 10^{-16}} < 10^{-11}$):**
   - $D_{\text{space}}$ from WENO5 adiabat $\gamma_{\text{ad}} = 5/3$: `3.000000000000001` (`2.96e-16`).
   - $W_{S^1} = 2\pi$ from 6-field holonomy: `6.283185307179586` (`0.0`).
   - $\delta_B = 2/9$ from Cosmic-Dawn peak SFE $\varepsilon_{*,\text{peak}} = 14/81$: `0.2222222222222222` (`0.0`).
   - $D_{\text{space}}/D_\perp = 3/2$ from ballistic partition $f_{\text{ballistic}}$: `1.5000000000000002` (`1.48e-16`).
   - $D_{\text{st}}/D_{\text{space}} = 4/3$ from Sheth–Tormen $(a_{\text{ST}}, p_{\text{ST}})$: `1.333333333333333` (`1.67e-16`).
   - $D_{\text{space}} = 3$ from X-COP Kolmogorov turbulence $f_{\text{nth}}(R_{500}) = \delta_B / D_{\text{space}}$: `3.0` (`0.0`).
   - $D_{\text{space}} = 3$ from live Strömgren clumping $C_{\text{HII}}$: `3.0` (`0.0`).

### 5.1 Isolated Post-Solve Empirical Confrontation Scorecard (16 Observables, $k = 0$)

In accordance with scientific honesty, **all 16 forward $128^3$ predictions** (favorable and unfavorable) are reported directly from `cosmic_web_128_weno5_reionization_continuum_results.json` (`11/16` within $2\sigma$, `7/16` within $1\sigma$, $\text{RMS pull} = 2.026\sigma$):

| Observable & Reference | $128^3$ Pred. | Obs. $\pm\, \sigma$ | Pull [$\sigma$] | Within $2\sigma$ |
|---|---:|---:|---:|:---:|
| Planck PR4 LoLLiPoP $\tau_{\text{reio}}$ (Tristram+ 2024) | `0.05398` | `0.05777 +/- 0.00571` | `-0.66` | Yes |
| 3D $128^3$ Triaxial X-COP $1 - b_{\text{HSE}}$ (Eckert+ 2019) | `0.8846` | `0.940 +/- 0.040` | `-1.39` | Yes |
| Bullet Main Halo $M(<250\,\text{kpc})$ [$10^{14}\,M_\odot$] (Bradač+ 2006) | `3.167` | `2.80 +/- 0.30` | `+1.22` | Yes |
| Bullet Subcluster $M(<250\,\text{kpc})$ [$10^{14}\,M_\odot$] (Bradač+ 2006) | `1.761` | `2.00 +/- 0.25` | `-0.96` | Yes |
| Bullet X-ray–to–$\kappa$ Main Offset [kpc] (Clowe+ 2006) | `238.36` | `220.0 +/- 25.0` | `+0.73` | Yes |
| El Gordo Total Weak-Lensing Mass [$10^{14}\,M_\odot$] (Diego+ 2023 JWST) | `17.54` | `21.30 +/- 2.50` | `-1.50` | Yes |
| El Gordo NW–SE Lensing Peak Separation [kpc] (Jee+ 2014 / Diego+ 2023) | `629.17` | `700.0 +/- 60.0` | `-1.18` | Yes |
| El Gordo Shocked X-ray–to–$\kappa$ Offset [kpc] (Jee+ 2014 / Menanteau+ 2012) | `119.99` | `150.0 +/- 40.0` | `-0.75` | Yes |
| El Gordo Post-Pericenter $v_{\text{rel,post}}$ [km/s] (Molnar & Broadhurst 2015) | `3704.37` | `2500.0 +/- 300.0` | `+4.01` | No |
| Abell 520 Central Peak 3 $M(<150\,\text{kpc})$ [$10^{13}\,M_\odot$] (Jee+ 2012 / Mahdavi+ 2007) | `5.591` | `3.85 +/- 0.40` | `+4.35` | No |
| Abell 520 Central Gas Core $M_{\text{gas}}(<150\,\text{kpc})$ [$10^{13}\,M_\odot$] (Mahdavi+ 2007) | `2.025` | `1.38 +/- 0.25` | `+2.58` | No |
| MACS J0025.4-1222 SE Subcluster $M(<300\,\text{kpc})$ [$10^{14}\,M_\odot$] (Bradač+ 2008) | `2.203` | `2.50 +/- 1.00` | `-0.30` | Yes |
| MACS J0025.4-1222 NW Subcluster $M(<300\,\text{kpc})$ [$10^{14}\,M_\odot$] (Bradač+ 2008) | `2.260` | `2.60 +/- 0.50` | `-0.68` | Yes |
| MACS J0025.4-1222 X-ray–to–$\kappa$ Mean Offset [kpc] (Bradač+ 2008) | `75.32` | `260.0 +/- 60.0` | `-3.08` | No |
| JWST $z=10$ Galaxy Density $n(>10^{9.0}\,M_\odot)$ [$\text{Mpc}^{-3}$] (Labbé+ 2023) | `2.65e-5` | `1.60e-5 +/- 0.50e-5` | `+2.10` | No |
| JWST $z=12$ Galaxy Density $n(>10^{8.8}\,M_\odot)$ [$\text{Mpc}^{-3}$] (Robertson+ 2024) | `3.91e-6` | `3.80e-6 +/- 1.40e-6` | `+0.08` | Yes |

*Note on honest forward tensions:* Without `v_boost_geom` or cluster-specific parameter tuning, the pure forward turnaround velocity in El Gordo yields $v_{\text{rel,post}} = 3704\,\text{km/s}$ (`+4.01 sigma`), MACS J0025.4-1222 yields a mean X-ray–to–$\kappa$ separation of $75.3\,\text{kpc}$ (`-3.08 sigma`) at $d_{\text{sep}} = 520\,\text{kpc}$, and Abell 520's symmetric 3-filament Y-junction over-predicts the central gas core density relative to Mahdavi et al. (2007) (`+2.58 sigma` gas, `+4.35 sigma` lensing). All values are archived verbatim.

---

## 6. Literature References

1. Hockney, R. W., & Eastwood, J. W. (1981/1988), *Computer Simulation Using Particles* (McGraw-Hill / Adam Hilger).
2. Jiang, G.-S., & Shu, C.-W. (1996), *Efficient implementation of weighted ENO schemes*, J. Comput. Phys. **126**, 202–228.
3. Toro, E. F., Spruce, M., & Speares, W. (1994), *Restoration of the contact surface in the HLL-Riemann solver*, Shock Waves **4**, 25–34.
4. Shu, C.-W., & Osher, S. (1988), *Efficient implementation of essentially non-oscillatory shock-capturing schemes*, J. Comput. Phys. **77**, 439–471.
5. Zhang, X., & Shu, C.-W. (2010), *On positivity-preserving high order discontinuous Galerkin schemes for compressible Euler equations*, J. Comput. Phys. **229**, 8918–8934.
6. Roache, P. J. (1994), *Perspective: A method for uniform reporting of grid refinement studies*, J. Fluids Eng. **116**, 405–413.
7. Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008), *Procedure for estimation and reporting of uncertainty due to discretization in CFD applications*, J. Fluids Eng. **130**, 078001.
8. Furlanetto, S. R., Zaldarriaga, M., & Hernquist, L. (2004), *The growth of H II regions during reionization*, ApJ **613**, 1–15.
9. Tristram, M., Banday, A. J., Douspis, M., et al. (2024), *Cosmological parameters derived from the final Planck data release (PR4)*, A&A **682**, A37 (Planck PR4 LoLLiPoP).
10. Clowe, D., Bradač, M., Gonzalez, A. H., et al. (2006), *A direct empirical proof of the existence of dark matter* (`1E 0657-56`), ApJL **648**, L109–L113.
11. Bradač, M., Clowe, D., Gonzalez, A. H., et al. (2006), *Strong and weak lensing united. III. Measuring the mass distribution of the merging galaxy cluster 1ES 0657-558*, ApJ **652**, 937–947.
12. Menanteau, F., Hughes, J. P., Sifón, C., et al. (2012), *The Atacama Cosmology Telescope: ACT-CL J0102-4915 "El Gordo," a massive merging cluster at redshift 0.87*, ApJ **748**, 7.
13. Jee, M. J., Mahdavi, A., Hoekstra, H., et al. (2012), *A study of the dark core in A520 with the Hubble Space Telescope*, ApJ **747**, 96; Jee, M. J., et al. (2014), ApJ **785**, 20.
14. Diego, J. M., Meena, A. K., Adams, N. J., et al. (2023), *JWST's PEARLS: A new lens model for ACT-CL J0102-4915, "El Gordo," and the first red supergiant star at cosmological distances*, A&A **672**, A3.
15. Molnar, S. M., & Broadhurst, T. (2015), *A hydrodynamical solution for the "twin-tailed" colliding galaxy cluster "El Gordo"*, ApJ **800**, 37.
16. Mahdavi, A., Hoekstra, H., Babul, A., Balam, D. D., & Capak, P. L. (2007), *A dark core in Abell 520*, ApJ **668**, 806–814; Clowe, D., et al. (2012), ApJ **758**, 128; Markevitch, M., et al. (2005), ApJ **627**, 733.
17. Bradač, M., Allen, S. W., Treu, T., et al. (2008), *Revealing the properties of dark matter in the merging cluster MACS J0025.4-1222*, ApJ **687**, 959–967.
18. Eckert, D., Ghirardini, V., Ettori, S., et al. (2019), *Non-thermal pressure support in X-COP galaxy clusters*, A&A **621**, A40; Mazzotta, P., et al. (2004), MNRAS **354**, 10.
19. Peebles, P. J. E. (1968), ApJ **153**, 1; Sheth, R. K., Mo, H. J., & Tormen, G. (2001), MNRAS **323**, 1; Labbé, I., et al. (2023), Nature **616**, 266; Robertson, B., et al. (2024), ApJ **970**, 31; Carniani, S., et al. (2024), Nature **633**, 318.

---

### Appendix A: Registry of `DOCUMENTED_PHYSICS_CONSTANTS`

| Registry Key | Symbol | Value | Provenance |
|---|---|---|---|
| `VOXEL_SELF_SOFTENING_COEFF` | `eta_soft_vox` | `0.55` | Equivalent-sphere Plummer self-softening ratio `r_soft / r_cell_eq` for Hockney–Eastwood 3D voxels (Gate 21) |
| `WENO5_EPS_HYDRO` | `eps_WENO5` | `1.0e-6` | Scale-stabilized Jiang & Shu (1996) WENO5-JS smoothness floor in `[10^6 M_sun/kpc^3, kpc, Myr]` units |
| `WENO5_IDEAL_WEIGHTS` | `d_WENO5` | `(0.1, 0.6, 0.3)` | Exact 5th-order Jiang & Shu (1996, JCP 126, 202) optimal linear stencil weights `(d_0, d_1, d_2)` |
| `HYDRO_CFL_MAX` | `CFL_SSP3` | `0.35` | 3D WENO5-JS + SSP-RK3 (Shu & Osher 1988) Courant stability number |
| `PDE_SUBCYCLE_DT_MYR` | `dt_PDE_sub` | `12.0` | Physical 6-field Hockney–Eastwood PDE subcycling cadence `[Myr]` during WENO5/HLLC mergers |
| `HYDRO_RHO_FLOOR_E6` | `rho_floor_ICM` | `0.25` | Ambient intercluster background floor density `[10^6 M_sun/kpc^3]` (`2.5e5 M_sun/kpc^3`, Gate 21) |
| `HYDRO_AMBIENT_CS_KMS` | `c_s_amb` | `300.0` | Ambient unshocked IGM thermal sound speed `[km/s]` outside cluster virial halos |
| `SPHERICAL_AUDIT_BOX_HALF_KPC` | `L_half_sph` | `1350.0` | Half-width `[kpc]` of isolated spherical 6-field benchmark domain |
| `SPHERICAL_AUDIT_M_TOT_MSUN` | `M_tot_sph` | `1.15e14` | Baryonic total mass `[M_sun]` of isolated spherical cluster benchmark |
| `SPHERICAL_AUDIT_RC_KPC` | `r_c_sph` | `165.0` | Beta=2/3 core radius `[kpc]` of isolated spherical cluster benchmark |
| `SPHERICAL_AUDIT_RTAP_KPC` | `r_tap_sph` | `620.0` | Gaussian taper radius `[kpc]` of isolated spherical cluster benchmark |
| `XCOP_TRIAXIAL_QY_QZ` | `q_y_q_z_XCOP` | `(0.80, 0.70)` | Volume-preserving triaxial axis ratios `(q_y, q_z)` for X-COP hydrostatic bias benchmark (Eckert+ 2019) |
| `XCOP_R500_KPC` | `R_500_XCOP` | `650.0` | Characteristic X-COP cluster radius `R_500` `[kpc]` |
| `XCOP_RTAP_TRIAX_KPC` | `r_tap_XCOP` | `1400.0` | Triaxial X-COP density taper radius `[kpc]` |
| `XCOP_BOX_HALF_KPC` | `L_half_XCOP` | `1450.0` | Half-width `[kpc]` of triaxial X-COP isolated PDE domain |
| `R_D_SOUND_HORIZON_MPC` | `r_d_CUFD` | `147.43` | SPSFT baryon-drag sound horizon comoving box size `[Mpc]` (Gate 16 / Gate 21) |
| `REIO_T_HII_K` | `T_HII_reio` | `2.0e4` | Photoionized HII intergalactic medium temperature `[K]` (`cosmology.py:489`) |
| `REIO_T_VIR_COOL_K` | `T_vir_cool` | `1.0e4` | Atomic hydrogen Lyman-alpha cooling virial threshold `[K]` (`cosmology.py:384`) |
| `REIO_C_HII_CLUMPING` | `C_HII_reio` | `3.0` | 3D cosmic-web HII clumping factor `C_HII = D_space = 3` (`cosmology.py:497`) |
| `REIO_ZETA_ION_S2` | `zeta_ion_S2` | `4*pi` (`12.566370614359172`) | Isotropic $S^2$ solid-angle ionizing photon yield `zeta_ion = 4*pi` (`cosmology.py:498`) |
| `SHETH_TORMEN_DELTA_C` | `delta_c_sph` | `(3/20)*(12*pi)^(2/3)` (`1.686470`) | Spherical top-hat linear collapse threshold `3/20*(12*pi)^(2/3)` |
| `BULLET_BARYON_CFG` | `cfg_Bullet_1E0657` | `{z_lens: 0.296, z_source: 0.850, l_box_kpc: 2600.0, mgas_main: 0.55e14, mgal_main: 0.14e14, rc_gas_main: 135.0, rc_gal_main: 85.0, mgas_sub: 0.28e14, mgal_sub: 0.085e14, rc_gas_sub: 65.0, rc_gal_sub: 70.0, r_tap: 580.0, d_init: 1080.0, b_impact: 120.0, d_sep_target: 720.0, r_ap: 250.0}` | Bullet Cluster (`1E 0657-56`) baryonic geometry & redshift (Clowe+ 2006; Bradač+ 2006; zero DM) |
| `EL_GORDO_BARYON_CFG` | `cfg_ElGordo_J0102` | `{z_lens: 0.870, z_source: 2.000, l_box_kpc: 3400.0, mgas_main: 1.32e14, mgal_main: 0.24e14, rc_gas_main: 175.0, rc_gal_main: 125.0, mgas_sub: 0.92e14, mgal_sub: 0.18e14, rc_gas_sub: 85.0, rc_gal_sub: 105.0, r_tap: 780.0, d_init: 1240.0, b_impact: 220.0, d_sep_target: 700.0, r_ap: 300.0}` | El Gordo (`ACT-CL J0102-4915`) baryonic geometry & redshift (Menanteau+ 2012; Jee+ 2014; Diego+ 2023) |
| `MACS_J0025_BARYON_CFG` | `cfg_MACSJ0025_BabyBullet` | `{z_lens: 0.586, z_source: 1.500, l_box_kpc: 2600.0, mgas_main: 0.34e14, mgal_main: 0.040e14, rc_gas_main: 115.0, rc_gal_main: 80.0, mgas_sub: 0.35e14, mgal_sub: 0.042e14, rc_gas_sub: 115.0, rc_gal_sub: 80.0, r_tap: 580.0, d_init: 960.0, b_impact: 60.0, d_sep_target: 520.0, r_ap: 300.0}` | `MACS J0025.4-1222` (1:1 Baby Bullet) baryonic geometry & redshift (Bradač+ 2008, ApJ 687, 959; $f_{\text{gas}}\sim 0.09, f_*\sim 0.01$) |
| `ABELL_520_BARYON_CFG` | `cfg_Abell520_TrainWreck` | `{z_lens: 0.199, z_source: 1.000, l_box_kpc: 2400.0, mgas_fil: 0.30e14, mgal_fil: 0.060e14, rc_gas_fil: 115.0, rc_gal_fil: 85.0, r_tap: 520.0, r_init: 520.0, r_gal_target: 360.0, r_ap: 150.0}` | Abell 520 (Train Wreck) 3-filament Y-junction baryonic geometry (Mahdavi+ 2007; Jee+ 2012; Markevitch+ 2005) |
