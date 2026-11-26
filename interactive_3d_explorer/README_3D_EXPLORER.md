# CUFD 3D Universe Exhibit (`interactive_3d_explorer/index.html`)

A flagship, **100% self-contained, zero-dependency WebGL2 + Custom GLSL Volumetric/Shader + 3D Particle/Tube/Sphere** interactive universe explorer exhibiting **Causal Uncertainty-Field Dynamics (`CUFD`: $G_{\text{bare}} = 0$, $\Omega_{\text{CDM}} = 0$, $\Lambda = 0$, $k = 0$)** continuously across **62 orders of spatial magnitude ($10^{-35}\text{ m} \to 10^{+26.5}\text{ m}$, $140.3\text{ e-folds}$)** and across **all of Cosmic Chronology (`t = 0` UV Bounce $\to$ Far-Future Equilibrium)**.

## Quick Start (100% Offline, Zero Dependencies)

Double-click [`index.html`](index.html) in **Chrome**, **Edge**, or **Firefox**—no local server, internet connection, or external libraries required. Runs natively at **60 FPS** via hardware-accelerated WebGL2 (`#version 300 es`).

---

## Interactive 3D Controls & Navigation

| Control / Input | Action |
| :--- | :--- |
| **Left-Drag** (`1-Finger Touch`) | Full **3D Orbital / Trackball Rotation** around the active scale pivot with smooth angular inertia |
| **Right-Drag** / **Shift+Drag** / **Middle-Drag** | **3D Screen-Space Pan** across structures, filaments, and orbits |
| **Mouse Wheel** (`2-Finger Pinch`) | Continuous **Logarithmic Spatial Scale Zoom** ($10^{-35}\text{ m} \leftrightarrow 10^{+26.5}\text{ m}$) with nested 3D spatial contraction/emergence |
| **Alt + Mouse Wheel** | Local 3D camera dolly closer/farther inside the current scale without changing $\log_{10}(L/\text{m})$ |
| **`+` / `-`** or **`Up` / `Down`** (`PageUp` / `PageDown`) | Smooth continuous keyboard scale zoom |
| **`W` `A` `S` `D` + `Q` `E`** | Orbit + Scale Zoom mode by default; click **`WASD: 3D Free-Fly`** in the top bar to fly freely through 3D space |
| **`1` – `9`, `0`** (or Left Dock Pills) | Smoothly jump to any of the **10 Nested Physical Regimes** |
| **`Space`** (or Bottom **`Play`** Button) | Play / Pause the **Cosmic Chronology Time Machine** (`0.5×`, `1×`, `2×`, `4×`) |
| **`T`** (or **`Cinematic Tour`**) | Automated 3D director fly-through across all 62 orders of magnitude |
| **`CUFD ν_BE & 2π: ON / OFF`** | Live A/B physics switch comparing full zero-DM CUFD overlap & $2\pi$ holonomy against unamplified baryons |
| **`L`** / **`R`** / **`H`** | Toggle 3D projected callout labels (`L`), Reset 3D camera (`R`), or Hide HUD for pure fullscreen 3D (`H`) |

---

## 1-to-1 Mapping Between 3D Visual Elements & Verified CUFD Zero-$G$ Equations

Every shader, volumetric field, 3D flux tube, particle velocity law, and horizon shell in `index.html` maps directly onto the verified equations in `cufd/theory.py`, `cufd/first_principles.py`, and `cufd/benchmarks/`:

| Regime & Spatial Scale | 3D WebGL2 / GLSL Visual Elements | Governing Verified CUFD Zero-$G$ Equations & Benchmarks |
| :--- | :--- | :--- |
| **1. UV Planck Phase-Space Cell**<br>($10^{-35}\text{ m}$, $\ell_{\text{UV}} = 1.616\times 10^{-35}\text{ m}$) | Iridescent 8-octant $\text{Cl}(4,3)\oplus\text{End}(\mathbb{C}^3_C)$ symplectic core, 3 orthogonal Hopf holonomy rings, and 137 harmonic phase-space quanta. | $C_{\text{UV}} = \text{Tr}(\mathbb{I}_{128}\oplus\mathbb{I}_9) = 128 + 9 = 137$, $G_{\text{bare}} = 0$, $\ell_{\text{UV}} = \lambda_{C,e}\sqrt{\alpha_{\text{unc}}^{(2\text{B})}}$, repulsive UV floor $[1 - (\ell_{\text{UV}}/r)^2] \to 0$ at $r = \ell_{\text{UV}}$ (`Gate 28`, `uv_planck_bounce.py`). |
| **2. Gluon Cloud & Quark Confinement**<br>($10^{-18}\text{ m} \to 10^{-15.3}\text{ m}$) | Raymarched 3D FBM $SU(3)_C$ RGB chromoelectric gluon cloud, valence quarks ($u,u,d$ + meson $q\bar{q}$) orbiting the $S^1$ color ring, dynamic 3D Steiner Y-junction flux tubes with Lüscher string vibrations, and hopping $\pi^+,\pi^0,\pi^-$ pions. | $\delta_B = 2/9$, $\alpha_s(M_Z) = \frac{3}{8\pi}(1 - \frac{\delta_B}{6\pi}) = 0.11796$, $m_g(0) = \frac{4}{3}\Lambda_{\overline{\text{MS}}}^{(3)} = 444.3\text{ MeV}$, 64-component 5D Faddeev $m_p = 936.21\text{ MeV}$, $m_n = 939.00\text{ MeV}$ (`Gates 20 & 35`). |
| **3. Hadron & Nuclear Binding**<br>($10^{-15}\text{ m} \to 10^{-13.5}\text{ m}$) | Protons & neutrons with 3D chiral pion/vector bond tubes forming the ${}^2\text{H}$ deuteron, ${}^4\text{He}$ tetrahedron, and deformed $3\alpha$ **${}^{12}\text{C}$ + breathing Hoyle $0_2^+$** resonance inside translucent Yukawa $(\sigma,\omega,\pi,\rho)$ clouds. | $M_N = 938.9187\text{ MeV}$, $B({}^2\text{H}) = 2.226\text{ MeV}$ (`2.142 MeV` KBW97 SVM), $B({}^4\text{He}) = 28.3\text{ MeV}$, ${}^{12}\text{C}(0_2^+)$ Hoyle breathing state, symmetric saturation $n_0 = 0.1628\text{ fm}^{-3}$ (`Steps 14–17`, `Gate 36`). |
| **4. Atomic Dirac–Coulomb Orbitals**<br>($10^{-12}\text{ m} \to 10^{-9}\text{ m}$, $a_0 = 5.29\times 10^{-11}\text{ m}$) | True 3D raymarched probability densities $|\Psi_{nlm}(r,\theta,\phi)|^2$ for `1s`, `2p`, `3d`, and coherent superposition, shaded by live azimuthal phase currents $e^{i(m\phi - \omega t)}$ amidst virtual $e^+e^-$ QED sparkles. | $\alpha_{\text{EM}}^{-1}(0) = 137.035999$, $a_0 = \hbar/(m_e c \alpha_{\text{EM}})$, 21-cm HFS $= 1420.33\text{ MHz}$ (`56 ppm`), $2S\text{–}2P$ Lamb shift $= 1057.84\text{ MHz}$ (`6.1 ppm`, `Factor F80`). |
| **5. Molecules & Macroscopic $\psi$-Overlap**<br>($10^{-8}\text{ m} \to 10^{+3}\text{ m}$) | FCC molecular crystal lattice core + two macroscopic spheres immersed in constructive overlapping $\psi_{\text{unc}}$ volumetric envelopes, bending animated speed-$c$ optical wavefront sheets. | $\psi_{\text{unc}}(\mathbf{x}) = \sum_i \frac{r_{\text{unc}}(M_i)}{|\mathbf{x}-\mathbf{x}_i|}$, $r_{\text{unc}}(M) = \left(\frac{M}{M_{\text{UV}}}\right)\ell_{\text{UV}}$, $+U_{AB} - 2U_{AB} = -U_{AB} \implies g = \frac{c^2 r_{\text{unc}}}{r^2}$ with $G = 0$, $n_{\text{opt}}(\mathbf{x}) = e^{2\psi_{\text{unc}}(\mathbf{x})}$. |
| **6. Planetary Metric & Compact Core**<br>($10^{+6}\text{ m} \to 10^{+9}\text{ m}$) | Textured 3D planet + Moon, nested exponential refractive shells, curved 3D $\Sigma_{\mu\nu}$ funnel, and poloidal GP-B frame-dragging streamlines; Inspector toggles a **Horizonless UV Planck-Core Object** with EHT photon sphere & grazing geodesics. | $g_{\mu\nu}^{\text{eff}}[\Sigma] = \eta_{\mu\alpha}[\exp(2\hat{\Psi})]^\alpha_{\ \nu}$, $ds^2 = -e^{-2\psi}c^2dt^2 + e^{+2\psi}d\mathbf{x}^2$ ($e^{-2\psi} > 0$ everywhere), $|c_T/c - 1| = 0$, 4-level $256^3$ FMR `GW150914` $f_{220} = 249.4\text{ Hz}$ (`Gates 24 & 37`). |
| **7. Solar System Metrology**<br>($10^{+11}\text{ m} \to 10^{+14}\text{ m}$) | Turbulent 3D Sun + all 8 planets on 3D Keplerian orbits, Mercury's $42.98''/\text{cy}$ perihelion rosette, Saturn's highlighted $9.58\text{ AU}$ quarantine orbit, and deflected grazing Cassini light rays. | $r_{\odot,\text{unc}} = 1476.625\text{ m}$, Mercury $\Delta\omega = 42.98''/\text{cy}$, Saturn $\nu_{\text{BE}}(y) = 1 + \mathcal{O}(10^{-53}) \implies 0.0$ MOND drift, Cassini $\gamma_{\text{PPN}} = \beta_{\text{PPN}} = 1$, 1D zero-$G$ Henyey G2V Sun (`Gate 39`). |
| **8. Spiral Galaxy & $\nu_{\text{BE}}$ Halo**<br>($10^{+19}\text{ m} \to 10^{+21.5}\text{ m}$, $\sim 15\text{ kpc}$) | 8,600+ differentially rotating 3D star + HII nebula particles forming a barred 4-arm grand-design spiral encased in a volumetric cyan/indigo Bose–Einstein uncertainty-overlap halo (nests the Solar System into the Orion Spur). | $\nu_{\text{BE}}(y) = \left(1 - e^{-\sqrt{y}}\right)^{-1}$, $a_{0,\text{1D}} = \frac{c H_0}{2\pi}$, $a_{0,\text{3D}} = \frac{c H_0}{\pi\sqrt{3}} = 1.203\times 10^{-10}\text{ m/s}^2$, flat outer speed $v_f^4 = c^2 r_{\text{unc}}(M_b) a_0$ (`175 SPARC` scatter `0.0157 dex`, $\Omega_{\text{CDM}} = 0$). |
| **9. Local Group & Galaxy Cluster**<br>($10^{+22}\text{ m} \to 10^{+23.8}\text{ m}$, $1\text{–}10\text{ Mpc}$) | Milky Way–Andromeda (`M31`) infall, dwarf satellites, and nearby rich X-COP galaxy cluster hot X-ray ICM bridged by 3D bi-Helmholtz screening shells. | Switch-free 6-field PDE $\mathcal{L}_{\text{CUFD}}$ ($p = D_{\text{st}} = 4$, $L_{\text{UV}} = 39\text{ kpc}$ [halo] / $255\text{ kpc}$, $L_{\text{IR}} = 1.41\text{–}1.60\text{ Mpc}$), `12 X-COP` clusters $\chi^2_\nu = 0.199$, $128^3$ WENO5 Bullet offset $238.4\text{ kpc}$ & $\tau_{\text{reio}} = 0.0540$ (`Gates 21 & 38`). |
| **10. 3D Cosmic Web & $S^2$ Horizon**<br>($10^{+24}\text{ m} \to 10^{+26.5}\text{ m}$, $R_H \approx 4.45\text{ Gpc}$) | Rotatable 3D $S^2$ CMB acoustic boundary ($z_* = 1089.9$, cutaway toggle + live $S^3$ speed-$c$ wavefront pulse) enclosing 58 Voronoi voids surrounded by 3D cosmic cords and 9,800+ supercluster galaxies. | $W_{S^1} = \frac{4\pi}{D_\perp} = 2\pi \implies \Omega_{m,\text{eff}} = 2\pi\Omega_b = \frac{8\pi}{81} = 0.3103$, $R_{31}^{\text{CMB}} = 0.4401$, void percolation $f_{\text{void},0} = 1 - e^{-3/2} = 0.7769$, $\Lambda = 0$, $G = 0$ (`Gate 25`). |

---

## Cosmic Chronology Slider (`Beginning of Time -> Far Future`)

Scrubbing or playing the **Cosmic Chronology** bar dynamically evolves the 3D shaders and particle systems across 7 physical epochs:
1. **`t = 0` (`5.39e-44 s`, Zero-$G$ UV Planck Bounce):** Contraction halts at finite bounce radius $a_{\min} = \ell_{\text{UV}} > 0$ at $\rho = \rho_{\text{UV}}$ (no point singularity).
2. **`t ~ 1–10 μs` (Quark–Gluon Plasma, $T > T_c = 156.5\text{ MeV}$):** Deconfined hot chromoelectric plasma cloud; crossing `10 μs` condenses 3D $SU(3)_C$ Y-junction flux tubes into nucleons.
3. **`t ~ 3 min` (`BBN`, $T = 72.5\text{ keV}$):** Nucleons fuse into ${}^2\text{H}$ ($\text{D/H} = 2.555\times 10^{-5}$) and ${}^4\text{He}$ tetrahedra ($Y_p = 0.245\text{–}0.250$, ${}^7\text{Li/H} = 1.60\times 10^{-10}$).
4. **`t = 380 kyr` (Recombination, $z_* = 1089.9$):** Ionized plasma condenses into `1s/2p/3d` Dirac–Coulomb orbitals while the $S^2$ CMB acoustic holonomy shell illuminates.
5. **`t = 300–900 Myr` (Cosmic Dawn, $z = 14 \to 6$):** $\nu_{\text{BE}}$ overlap boosts collapse $24.4\times$, assembling cosmic cords, early `JWST` galaxies, and stellar ${}^{12}\text{C}$ Hoyle nuclei.
6. **`t_0 = 13.80 Gyr` (Present Day, $z = 0$):** Mature cosmic cords, $77.69\%$ percolating voids, rotating spiral disks, and the 8-planet Solar System.
7. **`t -> 100+ Gyr` (Far Future, $z \to -1$):** Smooth saturation to **Asymptotic Constant-Horizon Equilibrium** ($f_{\text{void}} \to 1$, zero $\Lambda$ Big Rip) and unitary Planck-core Hawking evaporation ($R_{\text{core}} \to \ell_{\text{UV}}$).
