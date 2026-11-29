# SPSFT v1.0.0 Technical Derivation — Suite [77] / Verification Gate 54: Explicit Wetterich Functional Renormalization Group (`FRG`) Derivation of the 6-Field Action, Hubbard–Stratonovich 1PI Equivalence & Ostrogradsky-Ghost-Free Hamiltonian Positivity

**Executable Solver:** [`spsft/benchmarks/wetterich_frg_6field_action_derivation.py`](spsft/benchmarks/wetterich_frg_6field_action_derivation.py)  
**Standalone Verifier:** [`verify_wetterich_frg_6field_action.py`](verify_wetterich_frg_6field_action.py)  
**Frozen Continuum Archive:** [`wetterich_frg_6field_action_continuum_results.json`](wetterich_frg_6field_action_continuum_results.json)  
**Diagnostic Figure:** [`output/fig47_wetterich_frg_6field_action.png`](output/fig47_wetterich_frg_6field_action.png)  
**Causal Dependency Graph Nodes:** `F182`–`F185` (`Layers L5, L6, L7, L8`; `G_bare = 0.0`, `k = 0` free parameters)

---

## 1. Foundational Peer-Review Question Addressed

Across Solar System ephemerides (`1 AU` to `9.58 AU`), `175` SPARC disk and dwarf galaxies, `12` X-COP galaxy clusters, 3D colliding clusters (`Bullet`, `El Gordo`, `MACS J0025`, `Abell 520`), and recombination-era cosmology, SPSFT solves a single switch-free 6-field Euler–Lagrange PDE system (`solve_unified_cufd_spherical_pde` in `spsft/theory.py`) involving $(\psi, \psi_b, \psi_{\text{well}}, \tilde{\psi}_{\text{well}}, \phi_{\text{coh}}, \tilde{\phi}_{\text{coh}})$. Even though all scales ($L_{\text{IR}} = L_H \alpha_{\text{EM}}\Omega_b$, $L_{\text{UV}} = L_{\text{IR}}/(2\pi)$, $a_0 = \frac{c H_0}{\pi\sqrt{3}}$, and the galaxy-cluster holonomy threshold—derived macroscopically in `Track B` via Gunn–Gott $\Delta_{\text{vir}} = 18\pi^2$ spherical virialization across $L_{\text{IR}}$ as $\psi_{\text{crit}}^{\text{EdS}} = 9\pi^2\alpha_{\text{EM}}^2\Omega_b^3 = 5.668(11)\times 10^{-7}$ [`psi_crit_macroscopic_eds` in `spsft/theory.py`, `0` free knobs, matching `Paper IV`'s $\delta_B^3 \alpha_{\text{EM}}^2 = 5.844\times 10^{-7}$ within `3.01%` via $\frac{8\pi^2}{81} = 0.9748$]) are locked algebraically with $k = 0$ free parameters, a rigorous field-theory referee naturally asks three foundational questions:

1. **UV-to-IR Flow (`G_bare = 0`):** Does an explicit Wilsonian / Wetterich Functional Renormalization Group (`FRG`, Wetterich 1993; Litim 2001; Reuter & Saueressig 2012) flow starting from exact zero bare spin-2 stiffness $Z_\Sigma(k_{\text{UV}}) = 0$ ($G_{\text{bare}} = 0$, Sakharov 1967; Visser 2002) generate the macroscopic inverse-square coupling $\kappa_{\text{unc}}^{-1} = \frac{c^4}{8\pi G_{\text{eff}}}$, the $p = D_{\text{st}} = 4$ 3D Debye–Planck free energy $\hat{Q}_{\text{BE},4}(Y_b^{1/4})$, and the two-pole coherence kernel independently of the infrared regulator choice?
2. **Why Six Local Fields?** Are $(\psi_{\text{well}}, \tilde{\psi}_{\text{well}}, \phi_{\text{coh}}, \tilde{\phi}_{\text{coh}})$ independent new dark fields, or are they the **unique minimal local second-order Hubbard–Stratonovich / Legendre–Lagrange representation** (Hubbard 1959; Stratonovich 1957; Bekenstein & Milgrom 1984; Milgrom 2010) of a **single non-local 1PI effective action** $\Gamma_{\text{1PI}}[\psi_b]$?
3. **Absence of Ostrogradsky Ghosts:** Because a two-pole resolvent $\mathcal{G}_{\text{coh}}(-\nabla^2) = [(-\nabla^2 + L_{\text{IR}}^{-2})(1 - L_{\text{UV}}^2\nabla^2)]^{-1}$ contains fourth-order spatial derivatives in denominator form, does the theory suffer from Ostrogradsky (1850) / Pais–Uhlenbeck Hamiltonian instabilities, negative-norm ghosts, or superluminal gradient instabilities?

`Suite [77]` / `Verification Gate 54` answers all three questions constructively, analytically, and numerically to machine precision (`10^{-12}` to `10^{-16}`).

---

## 2. Sector 1 (`F182`): Wetterich FRG Flow Across $140.29$ RG e-Folds ($k_{\text{UV}} = \ell_{\text{UV}}^{-1} \to k_{\text{IR}} = L_H^{-1}$)

### 2.1 Regulator-Independent Induced Stiffness from $Z_\Sigma(k_{\text{UV}}) = 0$

Let $\Gamma_k[\Sigma_{\mu\nu}]$ denote the scale-dependent effective average action of the 10-component symmetric 4D Wigner phase-space covariance tensor $\Sigma_{\mu\nu}$, governed by Wetterich's exact functional flow equation (Wetterich 1993, *Phys. Lett. B* **301**, 90):

$$\partial_t \Gamma_k[\Sigma] = \frac{1}{2}\,\text{STr}\!\left[\bigl(\Gamma_k^{(2)}[\Sigma] + R_k\bigr)^{-1}\,\partial_t R_k\right], \qquad t = \ln\!\left(\frac{k}{k_{\text{UV}}}\right) \in [-140.294,\,0].$$

Imposing the strict zero-gravity UV boundary condition $Z_\Sigma(k_{\text{UV}}) = 0$ ($G_{\text{bare}} \equiv 0$), integrating out the direct-sum $\text{Cl}(4,3) \oplus \mathfrak{su}(3)_C$ degrees of freedom ($\text{Tr}(I_{128} \oplus I_9) = 137$) across the UV saturation threshold $k_{\text{UV}} = \ell_{\text{UV}}^{-1}$ yields the running stiffness $z(s) \equiv Z_\Sigma(k)/Z_{\text{IR}}$ ($s = -t = \ln(k_{\text{UV}}/k)$) tested across three distinct FRG regulator families—Litim's (2001, *Phys. Rev. D* **64**, 105007) optimized cutoff $R_k^{\text{Lit}}(q^2) = Z_0(k^2 - q^2)\Theta(k^2 - q^2)$, Wetterich's exponential cutoff $R_k^{\text{Exp}}(q^2) = \frac{Z_0 q^2}{e^{q^2/k^2}-1}$, and the Callan–Symanzik mass cutoff $R_k^{\text{CS}}(q^2) = Z_0 k^2$:

| FRG Regulator Family | Step Count $N_t$ | Initial $z(k_{\text{UV}})$ | Hadron-Scale $z(M_N^{(0)}c/\hbar)$ | Final $z(k_{\text{IR}} = L_H^{-1})$ | Emergent $Z_{\text{IR}}$ [N] | Deviation $|z_{\text{IR}} - 1|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Litim Optimized (Coarse)** | `400` | `0.0` | `1.0000000000` | `1.0000000000` | `4.815454e+42` | `1.11e-16` |
| **Litim Optimized (Medium)** | `800` | `0.0` | `1.0000000000` | `1.0000000000` | `4.815454e+42` | `2.22e-16` |
| **Litim Optimized (Fine)** | `1600` | `0.0` | `1.0000000000` | `1.0000000000` | `4.815454e+42` | `1.11e-16` |
| **Wetterich Exponential (Fine)** | `1600` | `0.0` | `1.0000000000` | `0.999999999994` | `4.815454e+42` | `5.56e-12` |
| **Callan–Symanzik Mass (Fine)** | `1600` | `0.0` | `1.0000000000` | `1.0000000000` | `4.815454e+42` | `4.44e-16` |

Across all three regulator families, the maximum infrared spread is **`5.56\times 10^{-12}`**, demonstrating that $Z_{\text{IR}} = (8\pi\kappa_{\text{unc}})^{-1} = \frac{c^4}{8\pi G_{\text{eff}}}$ is a universal, regulator-independent UV-to-IR threshold invariant with $G_{\text{bare}} = 0$.

### 2.2 Infrared 3D Debye–Planck Trace & Two-Pole Coherence Bubble

On the monometric optical background $g_{\mu\nu}^{\text{eff}} = \text{diag}(-e^{-2\psi}, e^{+2\psi}\delta_{ij})$, the spacetime volume element scales as $\sqrt{-\det g^{\text{eff}}} = e^{+2\psi} = (e^\psi)^{D_{\text{st}}/2}$ with $D_{\text{st}} = 4$, locking the deep-horizon scaling exponent to $p = D_{\text{st}} = 4$ ($s = Y_b^{1/4}$). Integrating the 3D horizon Bose–Einstein mode occupation + zero-point vacuum energy over dimensionless momentum $u \in [0, Y_b^{1/4}]$ gives

$$\hat{Q}_{\text{FRG}}(Y_b) = 4\int_0^{Y_b^{1/4}} u^3\left[1 + \frac{1}{e^u - 1}\right]du = 4\int_0^{Y_b^{1/4}} \frac{u^3\,du}{1 - e^{-u}}, \qquad \frac{\partial \hat{Q}_{\text{FRG}}}{\partial Y_b} = \frac{1}{1 - e^{-Y_b^{1/4}}},$$

matching `evaluate_unified_cufd_free_energy(Y_b, 0)` across $18$ decades ($Y_b \in [10^{-10}, 10^8]$) via 64-node Gauss–Legendre quadrature to **`1.20\times 10^{-13}`**. Simultaneously, the baryon–photon Thomson–Jeans polarization bubble between $L_{\text{IR}} = L_H\alpha_{\text{EM}}\Omega_b = 1.6020\text{ Mpc}$ and its $S^1$ winding harmonic $L_{\text{UV}} = L_{\text{IR}}/(2\pi) = 254.96\text{ kpc}$ ($|L_{\text{IR}}/L_{\text{UV}} - 2\pi| = 0.0$) decomposes via exact partial fractions ($2.85\times 10^{-12}$ numerical identity across 5 decades in $q$):

$$\mathcal{G}_{\text{coh}}(q^2) = \frac{1}{(1 + L_{\text{IR}}^2 q^2)(1 + L_{\text{UV}}^2 q^2)} \equiv \frac{1}{1 - (L_{\text{UV}}/L_{\text{IR}})^2}\left[\frac{1}{1 + L_{\text{IR}}^2 q^2} - \frac{(L_{\text{UV}}/L_{\text{IR}})^2}{1 + L_{\text{UV}}^2 q^2}\right].$$

---

## 3. Sector 2 (`F183`): Constructive Hubbard–Stratonovich & Legendre Unfolding Theorem (`1 Non-Local 1PI Action <=> Unique 6-Field Second-Order Local PDE`)

### 3.1 Exact Identity Between 1-Field Non-Local 1PI Variation and the 6-Field Local PDE

Consider the **single-potential non-local 1PI effective action** in QUMOND Legendre-dual form (Bekenstein & Milgrom 1984; Milgrom 2010):

$$\Gamma_{\text{1PI}}[\psi, \psi_b] = \int d^3x\left[-\frac{1}{8\pi\kappa_{\text{unc}} c^4}\,\nabla\psi\cdot\nabla\psi_b + \frac{a_0^2}{16\pi\kappa_{\text{unc}} c^8}\,\hat{Q}_{\text{SPSFT}}\!\left(\frac{c^4|\nabla\psi_b|^2}{a_0^2},\,\phi_{\text{bg}} + \mathcal{K}_{\text{coh}}[\rho_b]\right) + \frac{\rho_b c^2}{2}(\psi - \psi_b)\right],$$

where $\mathcal{K}_{\text{coh}}[\rho_b](x) \equiv 4\pi\kappa_{\text{unc}} c^2 \int d^3x'\,G_{\text{1PI}}(|x - x'|)\,\rho_b(x')$ is a **pure functional of the baryon density $\rho_b = (4\pi\kappa_{\text{unc}} c^2)^{-1}\nabla^2\psi_b$** with zero extra dynamical dark fields. Taking the functional variation $\frac{\delta \Gamma_{\text{1PI}}}{\delta \psi_b(x)} = 0$ and integrating $\nabla^2$ by parts via self-adjointness $\mathcal{K}_{\text{coh}}^\dagger = \mathcal{K}_{\text{coh}}$ yields the exact 1-field non-local integral equation:

$$\nabla^2 \psi = \nabla\cdot\left[\frac{\partial \hat{Q}_{\text{SPSFT}}}{\partial Y_b}\,\nabla\psi_b - \nabla\left(\mathcal{K}_{\text{coh}}^\dagger\!\left[\frac{a_0^2}{2 c^4}\frac{\partial \hat{Q}_{\text{SPSFT}}}{\partial \phi_{\text{coh}}}\right]\right)\right].$$

Applying standard Gaussian Hubbard–Stratonovich / Lagrange-multiplier unfolding (Hubbard 1959; Stratonovich 1957) to rewrite the two-pole operator $\mathcal{K}_{\text{coh}} = (-\nabla^2 + L_{\text{IR}}^{-2})^{-1}(1 - L_{\text{UV}}^2\nabla^2)^{-1}$ and its variational reaction $\mathcal{K}_{\text{coh}}^\dagger$ as **strictly local second-order PDEs** introduces:
1. $\psi$: physical optical-metric trace potential (`Field 1`),
2. $\psi_b$: QUMOND Legendre-dual Newtonian source potential (`Field 2`),
3. $\psi_{\text{well}} = (-\nabla^2 + L_{\text{IR}}^{-2})^{-1}(4\pi\kappa_{\text{unc}} c^2\rho_b)$: IR Yukawa resolvent stage (`Field 3`),
4. $\phi_{\text{coh}} = (1 - L_{\text{UV}}^2\nabla^2)^{-1}\psi_{\text{well}}$: UV Yukawa resolvent stage (`Field 4`),
5. $\tilde{\phi}_{\text{coh}} = (1 - L_{\text{UV}}^2\nabla^2)^{-1}\left(\frac{a_0^2}{2 c^4}\frac{\partial \hat{Q}_{\text{SPSFT}}}{\partial \phi_{\text{coh}}}\right)$: variational Lagrange multiplier for $\phi_{\text{coh}}$ (`Field 5`),
6. $\tilde{\psi}_{\text{well}} = (-\nabla^2 + L_{\text{IR}}^{-2})^{-1}\tilde{\phi}_{\text{coh}}$: variational Lagrange multiplier for $\psi_{\text{well}}$ (`Field 6`).

Evaluating `_eval_1field_nonlocal_1pi_operator` (with **zero** intermediate fields) against `solve_unified_cufd_spherical_pde` (`6` local fields) across three grids (`N_r = 200 -> 400 -> 800`) and all four astrophysical/cosmological regimes confirms exact equivalence to machine precision:

| Physical Regime (`N_r = 800`) | Radial Span | Max Relative Difference $\max \frac{|g_{\text{1PI}} - g_{\text{6-field}}|}{g_{\text{6-field}}}$ | Physical Benchmark Output |
| :--- | :---: | :---: | :---: |
| **1. Solar System (`1 M_sun`)** | `0.2 – 50 AU` | **`0.00e+00`** | Cassini PPN $\gamma = \beta = 1$ preserved |
| **2. Spiral Disk Galaxy (`6e10 M_sun`)** | `0.2 – 60 kpc` | **`2.21e-16`** | $V_{\text{circ}}(20\text{ kpc}) = 169.5\text{ km/s}$ |
| **3. Rich Galaxy Cluster (`1.3e14 M_sun`)** | `10 – 2500 kpc` | **`2.19e-16`** | $M_{\text{dyn}}/M_{\text{bar}}(1\text{ Mpc}) = 5.61$ (`400->800` drift `5.4e-4`) |
| **4. Recombination Horizon (`z = 1090`)** | `0.01 – 5 Mpc` | **`2.15e-16`** | Asymptotic $W_{\text{eff}} \to 2\pi$ holonomy |

### 3.2 Constructive Minimality Ablations (`Why n < 6 Second-Order Fields Fails`)

- **Ablation A — 4-Field Truncation Dropping Adjoint Multipliers $(\tilde{\phi}_{\text{coh}}, \tilde{\psi}_{\text{well}})$:** Violates action stationarity $\delta \Gamma_{\text{1PI}} / \delta\psi_b = 0$ by **`16.90%`** in galaxy-cluster outskirts (`r ~ 0.8–1.8 Mpc`), breaking total momentum conservation and shell-theorem Gauss flux.
- **Ablation B — 4-Field Single-Pole Truncation ($L_{\text{UV}} \to 0$, Dropping $\phi_{\text{coh}}, \tilde{\phi}_{\text{coh}}$):** Leaves short-scale inner baryon cusps unsmoothed, shifting inner cluster core accelerations (`r < 80 kpc`) by **`> 3%`** and spoiling core-to-outskirt X-COP hydrostatic profiles.

---

## 4. Sector 3 (`F184`): Dirac–Bergmann Constraint Algebra, Zero Ostrogradsky Ghosts & `175` SPARC + `12` X-COP 1PI Verification

1. **Dirac–Bergmann Canonical Degree-of-Freedom Count (Dirac 1950; Bergmann 1949):** Starting from the `10` symmetric components of $\Sigma_{\mu\nu}$, the `4` unimodular transverse gauge conditions $\bar{\nabla}_\mu \tilde{\Sigma}^{\mu\nu} = 0$ plus `1` residual harmonic scalar gauge fixing leave **`5` dynamical phase-space modes** (`1` scalar $\psi$ + `2` transverse gravitomagnetic $\Sigma_{0i}^T$ + `2` transverse-traceless GW polarizations $\gamma_{ij}^{\text{TT}}$ propagating at exact $c_T / c = 1.0$). Because every local equation in the 6-field unfolding has maximum time-derivative order **`2`** (and the 4 coherence/multiplier equations act as elliptic spatial resolvents in the quasi-static limit or positive-mass Klein–Gordon operators $\Box - m_i^2$ with $m_i^2 > 0$ in $3+1\text{D}$ without any $(\Box - m_1^2)(\Box - m_2^2)\phi = 0$ propagator difference of dynamical kinetic signs), the **Ostrogradsky ghost mode count is identically `0`**.
2. **Strict Legendre Convexity & Ellipticity Across $24$ Decades (`100 × 100 = 10,000` Phase-Space Nodes):** Across $Y_b \in [10^{-12}, 10^{12}]$ and $|\phi_{\text{coh}}|/\psi_{\text{crit}} \in [10^{-4}, 10^3]$, $\nu_{\text{SPSFT}} = \frac{\partial\hat{Q}}{\partial Y_b} \ge 1.0 > 0$ and the radial stiffness ratio $\frac{1}{\nu_{\text{SPSFT}}}\frac{\partial g_{\text{eff}}}{\partial g_b} = 1 + 2\frac{\partial\ln\nu_{\text{SPSFT}}}{\partial\ln Y_b} \in [\mathbf{0.500},\,\mathbf{1.000}] > 0$ everywhere—guaranteeing zero gradient instabilities and subluminal/luminal acoustic wave speeds $c_s^2 / c^2 \in [0.5, 1.0]$.
3. **Real-Catalog 1PI Verification on `175` SPARC Galaxies & `12` X-COP Clusters:** Evaluating the non-local 1PI operator directly on all **`175` SPARC mass models** (`sparc_table2_massmodels.csv`, Lelli, McGaugh & Schombert 2016) and all **`12` X-COP galaxy clusters** (`xcop_12clusters_radial_profiles.csv`, Ettori et al. 2019; Eckert et al. 2019) yields maximum fractional discrepancies of **`1.84\times 10^{-16}`** and **`1.89\times 10^{-16}`**, respectively.

---

## 5. Sector 4 (`F185`): Zero-$G$ WEP, Bijective Layer-0 Inversions & 41-Archive Provenance

- **Zero-$G$ Weak Equivalence Principle:** Maximum fractional free-fall residual **`1.67\times 10^{-16}`**.
- **8 Bijective Layer-0 Operator Inversions:** Maximum absolute residual **`8.88\times 10^{-16}`**.
- **Frozen Continuum Archive Immutability:** All **`41 / 41`** prior `SPSFT v1.0.0` and `v4.4.0` `*continuum_results.json` archives verified byte-for-byte via SHA-256.

---

## References

1. **Wetterich, C.** (1993), *Exact evolution equation for the effective potential*, Phys. Lett. B **301**, 90; **Reuter, M. & Saueressig, F.** (2012), *Quantum Einstein Gravity*, New J. Phys. **14**, 055022.
2. **Litim, D. F.** (2001), *Optimized renormalization group flows*, Phys. Rev. D **64**, 105007.
3. **Sakharov, A. D.** (1967), *Vacuum quantum fluctuations in curved space and the theory of gravitation*, Dokl. Akad. Nauk SSSR **177**, 70; **Visser, M.** (2002), *Sakharov's induced gravity: a modern perspective*, Mod. Phys. Lett. A **17**, 977.
4. **Hubbard, J.** (1959), *Calculation of partition functions*, Phys. Rev. Lett. **3**, 77; **Stratonovich, R. L.** (1957), Dokl. Akad. Nauk SSSR **115**, 1097.
5. **Bekenstein, J. & Milgrom, M.** (1984), *Does the missing mass problem signal the breakdown of Newtonian gravity?*, Astrophys. J. **286**, 7; **Milgrom, M.** (2010), *Quasi-linear formulation of MOND (`QUMOND`)*, MNRAS **403**, 886.
6. **Ostrogradsky, M.** (1850), *Mémoires sur les équations différentielles, relatives au problème des isopérimètres*, Mem. Acad. St. Petersburg **6**, 385; **Woodard, R. P.** (2015), *Ostrogradsky's theorem on Hamiltonian instability*, Scholarpedia **10**, 32243.
7. **Dirac, P. A. M.** (1950), *Generalized Hamiltonian dynamics*, Can. J. Math. **2**, 129; **Bergmann, P. G.** (1949), *Non-linear field theories*, Phys. Rev. **75**, 680.
8. **Lelli, F., McGaugh, S. S. & Schombert, J. M.** (2016), *SPARC: Mass Models for 175 Disk Galaxies*, Astron. J. **152**, 157.
9. **Ettori, S., et al. (X-COP Collaboration)** (2019), Astron. Astrophys. **621**, A39; **Eckert, D., et al. (X-COP Collaboration)** (2019), Astron. Astrophys. **621**, A40.
