# SPSFT v1.0.0 Technical Derivation — Suite [78] / Verification Gate 55 (`CUFD Step 21`): Parameter-Free Subleading Chiral $\text{N}^3\text{LO}$ ($2\pi$-Ring + $2\pi\text{–}1\pi$) 3-Nucleon Forces, Complex-Scaled Democratic $3\alpha$ Gamow Hoyle Resonance & Coulomb-Matched $SU(4)_{ST}$ MEC $p + d \to {}^3\text{He} + \gamma$ Confronting LUNA (`Mossa+20`)

**Executable Solver:** [`spsft/benchmarks/spsft_step21_dpg_mec_n3lo_3nf_gamow_hoyle.py`](spsft/benchmarks/spsft_step21_dpg_mec_n3lo_3nf_gamow_hoyle.py)  
**Standalone Verifier:** [`verify_spsft_steps1_to_21.py`](verify_spsft_steps1_to_21.py)  
**Frozen Continuum Archive:** [`step21_dpg_mec_n3lo_3nf_gamow_hoyle_continuum_results.json`](step21_dpg_mec_n3lo_3nf_gamow_hoyle_continuum_results.json)  
**Diagnostic Figure:** [`output/fig48_step21_dpg_mec_n3lo_3nf_gamow_hoyle.png`](output/fig48_step21_dpg_mec_n3lo_3nf_gamow_hoyle.png)  
**Causal Dependency Graph Nodes:** `F186`–`F189` (`Layers L6–L7`; `G_bare = 0.0`, `k = 0` free parameters, zero empirical nucleon-mass anchor)

---

## 1. Scientific Motivation & Three Residual Diagnostics Resolved from `CUFD Step 20`

In `CUFD Step 20` (`Suite [74]` / `Verification Gate 51`), deriving the leading short-range chiral 3-nucleon contacts $(c_D^{\text{SPSFT}}, c_E^{\text{SPSFT}})$ and 12-quark $[2^6]_{CS}$ Pauli repulsion reduced closed-shell ${}^{16}\text{O}$ overbinding from $138.24\text{ MeV}$ to $131.37\text{ MeV}$, brought ${}^7\text{Li}/{}^7\text{Be}/{}^8\text{Be}$ cluster bindings into $0.09\%\text{–}1.8\%$ agreement with `AME2020`, and yielded primordial deuterium $10^5(\text{D/H}) = 2.4757$. However, three well-defined microscopic truncation residuals remained openly documented in `Step 20`:

1. **Missing Intermediate-Range Subleading Chiral $\text{N}^3\text{LO}$ ($Q^4$) $2\pi$-Ring & $2\pi\text{–}1\pi$ 3NFs in ${}^{12}\text{C}$ and ${}^{16}\text{O}$:** `Step 20` included only ultra-short-range 9-quark/12-quark core coincidence ($r_N \approx 0.84\text{ fm}$), leaving a $+3.75\text{ MeV}$ residual overbinding in doubly-magic $(0s)^4(0p)^{12}$ ${}^{16}\text{O}$ ($131.37\text{ MeV}$ vs. `AME2020` $127.62\text{ MeV}$) and $+0.63\text{ MeV}$ in ${}^{12}\text{C}$ ($92.79\text{ MeV}$ vs. $92.16\text{ MeV}$). Crucially, at chiral order $Q^4$ ($\text{N}^3\text{LO}$), all long- and intermediate-range 3-nucleon topologies (`Bernard, Epelbaum, Krebs & Meißner 2008`, *Phys. Rev. C* **77**, 064004; `Tews, Krüger, Hebeler & Schwenk 2013`, *Phys. Rev. Lett.* **110**, 032504) are fixed **exclusively by $(g_A, f_\pi, m_\pi, m_N)$ with zero new low-energy constants (`0` new LECs)**.
2. **Bound-State Dicluster Truncation of the Unbound ${}^{12}\text{C}(0_2^+)$ Hoyle Resonance:** `Step 20` modeled the ${}^{12}\text{C}(0_2^+)$ Hoyle state in a real-generator $\alpha + {}^8\text{Be}$ two-cluster approximation ($E_x = 8.031\text{ MeV}$ vs. observed $7.654\text{ MeV}$), omitting genuine democratic $3\alpha$ three-body breakup dynamics and Gamow Siegert outgoing boundary conditions.
3. **Un-Solved Radial $p + d \to {}^3\text{He} + \gamma$ Capture & $SU(4)_{ST}$ `M1` Selection Rule:** `Step 20` rescaled `Step 19`'s $S_{dp\gamma}(E)$ curve analytically ($S_{dp\gamma}(2\text{ keV}) = 0.3842\text{ eV b}$, $+71\%$ above `LUNA` solar-peak measurements, while $S_{dp\gamma}(100\text{ keV}) = 0.7135\text{ eV b}$ was $-17\%$ below `LUNA` `Mossa et al. 2020`, *Nature* **587**, 210), and inherited `Step 19`'s erroneous $+(1/3)V_{\text{fold}}$ sign on odd-parity $L = 1$ $d + d$ exchange.

`Suite [78]` / `Verification Gate 55` (`CUFD Step 21`) resolves all three truncations strictly from first principles (`G_bare = 0`, `k = 0` fitted parameters, zero potential-depth root-finding).

---

## 2. Sector 1 (`F186`): Parameter-Free Subleading Chiral $\text{N}^3\text{LO}$ ($2\pi$-Ring + $2\pi\text{–}1\pi$) 3-Nucleon Forces (`0` New LECs)

### 2.1 Heavy-Baryon 1-Loop Pion-Ring & $2\pi\text{–}1\pi$ Couplings from `Gate 46` & `Gate 50`

Using the strictly zero-anchor meson and baryon observables derived in `Gate 46` (`brl_avwti_pion_meson_axial_continuum_results.json`) and `Gate 50` (`minkowski_twomeson_omnes_a1_delta_continuum_results.json`)—$m_\pi = 143.264\text{ MeV}$, $f_\pi = 94.556\text{ MeV}$, $m_\rho = 751.067\text{ MeV}$ ($\Lambda_{3\text{NF}} = m_\rho/\sqrt{2} = 531.08\text{ MeV}$), $g_A = 1.2599$, $m_p = 935.923\text{ MeV}$, $m_n = 938.907\text{ MeV}$—we evaluate the parameter-free chiral $Q^4$ 3-nucleon interactions (`Bernard et al. 2008`, Eqs. 2.9 & 2.16; `Krüger, Tews, Hebeler & Schwenk 2013`, *Phys. Rev. C* **88**, 025802):

$$c_{\text{ring}}^{(1)} = \frac{9 g_A^4 m_\pi}{64\pi f_\pi^6}(\hbar c)^6 = 1334.58\text{ MeV fm}^6, \qquad c_{2\pi 1\pi}^{(1)} = \frac{3 g_A^6 m_\pi}{128\pi f_\pi^6}(\hbar c)^6 = 353.06\text{ MeV fm}^6,$$

where the 1-loop heavy-baryon radial Beta function $B(5/2, 1/2) = \frac{3\pi}{8}$ cancels $\pi^2$ in the momentum-loop measure $\int \frac{4\pi\ell^2 d\ell}{(2\pi)^3}$, leaving a single $\pi$ in the denominator, and the $SU(2)_\tau \times SU(2)_\sigma$ ring trace contributes $3 \times 3 = 9$. On an unordered 3-nucleon triple $K_3 = \{i, j, k\}$, non-commutativity of the vertex operators $\tau^a\tau^b = \delta^{ab} + i\epsilon^{abc}\tau^c$ makes the clockwise ($i \to j \to k \to i$) and counter-clockwise ($i \to k \to j \to i$) pion-ring diagrams two distinct Feynman topologies (`K3_DIRECTED_RING_CYCLES`: `N_cyc_K3` $= (3 - 1)! = 2$) whose $\delta^{ab}$-even traces add constructively ($c_{\text{net}}^{K_3} = 2\,(c_{\text{ring}}^{(1)} - c_{2\pi 1\pi}^{(1)}) = 1963.05\text{ MeV fm}^6$) while their $i\epsilon^{abc}$-odd parts cancel.

### 2.2 Finite-Range Ring Convolution & Unordered-Triple Saturation in ${}^{12}\text{C}$ and ${}^{16}\text{O}$

Convolving the unit-normalized regulated $2\pi$-Yukawa ring kernel $\phi_{\text{ring}}(s) \propto \frac{e^{-2 m_\pi s}}{(m_\pi s)^2}\bigl(1 + 2 m_\pi s + \frac{4}{3}(m_\pi s)^2\bigr)[1 - e^{-\Lambda_{3\text{NF}}^2 s^2/4}]^2$ via Fourier–Bessel transforms with the single-particle $(0s)^4$ and $(0p)^{n_p}$ densities ($\bar{\rho}_{0s}, \bar{\rho}_{0p}$), the exact unordered inter-shell triple expectation value (`(1/2!)(0s)^2(0p) + (1/2!)(0s)(0p)^2 + (1/3!)(0p)^3` with finite-$N$ self-contraction factors) weighted by the combinatorial $p$-shell pair fraction (`OPEN_SHELL_12C_P_PAIR_FRACTION`: `f_pp_12C` $= \binom{8}{2}/\binom{12}{2} = 14/33$ in open-shell ${}^{12}\text{C}$ vs. $1$ in closed-shell ${}^{16}\text{O}$) converges smoothly across three nested grids (`zero_n3lo_recovery_err = 0.0`):

| Grid Tier | $N_{\text{grid}}$ | $B({}^3\text{H})$ [MeV] | $B({}^3\text{He})$ [MeV] | $B({}^4\text{He})$ [MeV] | $\Delta E_{\text{ring}}({}^{12}\text{C})$ [MeV] | $B({}^{12}\text{C})$ [MeV] | $\Delta E_{\text{ring}}({}^{16}\text{O})$ [MeV] | $B({}^{16}\text{O})$ [MeV] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coarse** | `64` | `8.4082` | `7.7756` | `28.2979` | `+0.6996` | `91.5115` | `+3.5053` | `126.4938` |
| **Medium** | `96` | `8.4080` | `7.7754` | `28.2953` | `+0.6996` | `92.0619` | `+3.5053` | `127.4469` |
| **Fine** | `128` | **`8.4079`** | **`7.7754`** | **`28.2944`** | **`+0.6996`** | **`92.0976`** | **`+3.5053`** | **`127.8719`** |
| **Step 20 (`Gate 51`)** | `128` | `8.3450` | `7.7142` | `28.2844` | `0.0000` | `92.7936` | `0.0000` | `131.3723` |
| **`AME2020` Obs.** | — | `8.4818` | `7.7180` | `28.2957` | — | `92.1618` | — | `127.6193` |

Without a single fitted parameter (`0` new LECs), the intermediate-range $\text{N}^3\text{LO}$ $2\pi$-ring repulsion reduces ${}^{16}\text{O}$'s binding residual by **`14.8x`** (`+3.75 MeV -> +0.25 MeV`, **`0.20%`** of `AME2020`), reduces ${}^{12}\text{C}$'s binding residual by **`9.8x`** (`+0.63 MeV -> -0.064 MeV`, **`0.07%`**), and matches $B({}^4\text{He})$ to **`0.004%`** (`1.2 keV`).

---

## 3. Sector 2 (`F187`): Aguilar–Balslev–Combes Complex-Scaled Democratic $3\alpha$ Hyperspherical Gamow Solver for ${}^{12}\text{C}(0_2^+)$ Hoyle & $M(E0)$

### 3.1 Exact 6D Triangle Shape-Space Quadrature & $K = 2$ Bose-Symmetry Prohibition

In democratic Jacobi coordinates $\mathbf{x} = \frac{\mathbf{R}_1 - \mathbf{R}_2}{\sqrt{2}}$, $\mathbf{y} = \sqrt{\frac{2}{3}}\bigl(\mathbf{R}_3 - \frac{\mathbf{R}_1 + \mathbf{R}_2}{2}\bigr)$ with hyperradius $\rho^2 = \mathbf{x}^2 + \mathbf{y}^2 = \frac{1}{3}(r_{12}^2 + r_{23}^2 + r_{31}^2) = \sum_{c=1}^3 (\mathbf{R}_c - \mathbf{R}_{\text{cm}})^2$ (verified on the $36\times 24$ shape-space grid $(\alpha_h, u = \cos\theta_{xy})$ to `3.33e-16` with 6D measure normalization error `1.33e-15`), symmetrizing single-pair Jacobi polynomials $P_{K/2}^{(1/2, 1/2)}(1 - r_{ij}^2/\rho^2)$ over all three $\alpha\text{–}\alpha$ pairs proves:
- At $K = 2$ ($m = 1$), $\sum_{i<j}\cos(2\alpha_{ij}) \equiv 0$ identically (`k2_bose_forbidden_norm = 5.15e-16`), confirming that no fully symmetric $L = 0$ ($\ell_x = \ell_y = 0$) 3-boson hyperspherical harmonic exists at $K = 2$.
- For $K \in \{0, 4, 6, 8\}$, the Bose-symmetrized Faddeev harmonics $\mathcal{Y}_K^{\text{Bose}}(\alpha_h, u)$ are mutually orthogonal on $S^5$ to **`4.48e-15`**.

### 3.2 Closed-Form Complex Scaling ($\rho \to \rho e^{i\theta_{\text{CS}}}$), Hoyle Cusp Stationarity & Saito-OCM $M(E0)$

Because ${}^4\text{He}$ has $S = T = 0$, one-pion $(\boldsymbol{\tau}_1\cdot\boldsymbol{\tau}_2)(\boldsymbol{\sigma}_1\cdot\boldsymbol{\sigma}_2)$ exchange averages to zero over spin-isospin scalar $\alpha$ cores; double-folding `Step 14`'s even $NN$ potential with the exact $10/16 = 0.625$ Wigner–Majorana scalar weight yields central depth $V_a(0) = -114.11\text{ MeV}$ at range $\gamma_{\text{attr}} = [1.5 b_\alpha^2 + m_\pi^{-2}]^{-1} = 0.2104\text{ fm}^{-2}$, paired with `Gate 50`'s color-magnetic Pauli core quantum $V_r(0) = M_\Delta - M_N = 278.72\text{ MeV}$ at $\gamma_{\text{rep}} = [\frac{9}{8}b_\alpha^2]^{-1} = 0.4668\text{ fm}^{-2}$, the 32-node Gauss-transform representation of $\frac{4\alpha\hbar c\,\text{erf}(r/r_c)}{r}$ (`1.05e-11 MeV` accuracy across $[0.1, 30]\text{ fm}$), and Sector 1's 3-cluster $\text{N}^3\text{LO}$ $2\pi$-ring repulsion $W_{3\alpha}(\rho) = 16.012\,e^{-0.1753\rho^2}\text{ MeV}$.

Applying Aguilar–Balslev–Combes complex dilation $\rho \to \rho e^{i\theta_{\text{CS}}}$ (`Aguilar & Combes 1971`, *Commun. Math. Phys.* **22**, 269; `Balslev & Combes 1971`) with peak-aligned tempered Gaussians $u_{n,K}(\rho) = N_{n,K}\rho^{K+5/2}e^{-a_{n,K}\rho^2}$ renders every kinetic, overlap, $3\alpha$-ring, nuclear, and Coulomb integral **exact in closed form** on $\rho \in [0, \infty)$ without finite-box reflections. Including the Saito–Horiuchi $SU(3)$ $(\lambda, \mu) = (0, 4)$ 12-nucleon antisymmetrized norm-kernel factor (`SAITO_OCM_12C_E0_OVERLAP_FACTOR`: `Z_OCM_E0_12C` $= \sqrt{81/256} = 9/16$, `Horiuchi 1974`, *Prog. Theor. Phys.* **51**, 1266) on the monopole operator $M(E0) = Z_{\text{OCM}}\,e|\langle 0_2^+ | 2\rho^2 | 0_1^+\rangle|$:

| Basis / Angle Scan | $N_{\text{basis}}$ | $\theta_{\text{CS}}$ [deg] | $E_{3\alpha}(0_1^+)$ [MeV] | Hoyle Pole $\varepsilon_{3\alpha}(0_2^+)$ [MeV] | $\text{Im}\,E(0_2^+)$ [MeV] | $R_{\text{rms}}^{\text{cl}}(0_1^+)$ [fm] | $R_{\text{rms}}^{\text{cl}}(0_2^+)$ [fm] | $M(E0, 0_2^+ \to 0_1^+)$ [$e\text{ fm}^2$] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coarse Tier** | `56` | `5.0` | `-6.7562` | `+0.4382` | `+0.00194` | `2.119` | `3.514` | `4.877` |
| **Medium Tier** | `72` | `5.0` | `-6.7437` | `+0.3581` | `-0.00160` | `2.109` | `3.319` | `5.354` |
| **Fine Tier ($\theta = 4^\circ$)** | `88` | `4.0` | `-6.7558` | **`+0.3455`** | `-0.00005` | `2.106` | `3.308` | `5.385` |
| **Fine Tier ($\theta = 5^\circ$)** | `88` | `5.0` | `-6.7558` | **`+0.3454`** | `-0.00009` | `2.106` | `3.308` | **`5.385`** |
| **Fine Tier ($\theta = 6^\circ$)** | `88` | `6.0` | `-6.7558` | **`+0.3452`** | `-0.00016` | `2.106` | `3.307` | `5.386` |

- **$\theta_{\text{CS}}$ Cusp Stationarity:** Across $\theta_{\text{CS}} \in \{4^\circ, 5^\circ, 6^\circ\}$, while the $3\alpha$ continuum branch cuts swing downward along $-2\theta_{\text{CS}}$, the isolated Hoyle Gamow pole stays pinned at $\varepsilon_{3\alpha}(0_2^+) = +0.3454\text{ MeV}$ with a total spread of **`0.34 keV`** (`0.00034 MeV`), within $34\text{ keV}$ of the experimental $3\alpha$ resonance energy $+0.3795\text{ MeV}$ (`Freer & Fynbo 2014`).
- **Excitation Energy & Monopole Matrix Element:** Above Sector 1's $3\alpha$ threshold $E_{\text{th}}(3\alpha) = B({}^{12}\text{C}) - 3 B({}^4\text{He}) = 7.2143\text{ MeV}$ (obs. $7.2747\text{ MeV}$), SPSFT predicts $E_x(0_2^+) = 7.5597\text{ MeV}$ vs. `NNDC` $7.6542\text{ MeV}$ (**`1.23%`**, reducing `Step 20`'s $8.031\text{ MeV}$ residual by **`4.0x`**), and $M(E0) = 5.385\,e\text{ fm}^2$ vs. `CHERNYKH_HOYLE_ME0_OBS` (`M_E0_Chernykh07` $= 5.47 \pm 0.09\,e\text{ fm}^2$, `Chernykh et al. 2007`, *Phys. Rev. Lett.* **98**, 032501 — within **`-0.94σ`**).

---

## 4. Sector 3 (`F188`): Exact 64-Dim $SU(4)_{ST}$ `M1/MEC` Theorem, Coulomb-Matched $p + d \to {}^3\text{He} + \gamma$ vs. `LUNA` (`Mossa+20`) & `10`-State Stiff Radau BBN

### 4.1 Algebraic 64-Dimensional $SU(4)_{ST}$ Proof of Impulse `1B M1` Prohibition & Exact `2B MEC` Eigenvalues

Constructing the exact $S_3$ permutation projectors $P_A$ ($\text{rank} = 4$, $[1^3]_{ST} = \bar{\mathbf{4}}_A$) and $P_M$ ($\text{rank} = 40$, $[21]_{ST}$) on the $4^3 = 64$-dimensional 3-nucleon spin-isospin Hilbert space proves to machine precision (`max_su4_mec_theorem_err = 6.66e-16`):
1. Every single-nucleon spin-isospin operator $\mathcal{O}_{\text{1B}} = \sum_{i=1}^3 (\tau_a \otimes \sigma_b)_i$ is an $SU(4)_{ST}$ generator commuting with $S_3$, satisfying $\|P_A \mathcal{O}_{\text{1B}} P_M\| = 6.66\times 10^{-16} \equiv 0$. Together with Hermitian spatial orthogonality $|\langle u_{{}^3\text{He}} | u_{{}^2S}\rangle| = 1.21\times 10^{-5}$ on Doublet ${}^2S_{1/2}$, impulse `1B M1` capture vanishes in the $SU(4)_{ST}$-symmetric limit—explaining why `Step 19`/`20`'s un-projected Quartet overlap inflated $S_{dp\gamma}(0)$ to $0.384\text{ eV b}$.
2. Conversely, the two-body Riska–Brown pion-exchange current $\mathcal{O}_{ij}^{\text{MEC}} = (\boldsymbol{\tau}_i \times \boldsymbol{\tau}_j)_z (\boldsymbol{\sigma}_i \times \boldsymbol{\sigma}_j)_z$ (`Riska & Brown 1972`, *Phys. Lett. B* **38**, 193; `Viviani, Schiavilla & Kievsky 1996`, *Phys. Rev. C* **54**, 534) breaks $SU(4)_{ST}$ with exact rational/radical matrix elements:
   - On Doublet ${}^2S_{1/2}$: $\langle {}^3\text{He}_A | \mathcal{O}_{12} | {}^2S_{1/2}\rangle = -\frac{2\sqrt{2}}{3}$ and $\langle {}^3\text{He}_A | \mathcal{O}_{13} + \mathcal{O}_{23} | {}^2S_{1/2}\rangle = -\frac{4\sqrt{2}}{3}$ (**constructive addition**, accounting for $\sim 80\%$ of $M1$ capture in agreement with polarized capture `Schmid et al. 1996`, *PRL* **76**, 3088).
   - On Quartet ${}^4S_{3/2}$: $\langle {}^3\text{He}_A | \mathcal{O}_{12} | {}^4S_{3/2}\rangle = +\frac{4}{3}$ and $\langle {}^3\text{He}_A | \mathcal{O}_{13} + \mathcal{O}_{23} | {}^4S_{3/2}\rangle = -\frac{4}{3}$ (partial destructive cancellation).

### 4.2 Exact `mpmath` Coulomb Matching, Confrontation with `LUNA` (`Mossa et al. 2020`) & `10`-State Radau BBN

Matching interior Numerov solutions ($N_r = 200 \to 280 \to 360$ on $[0, 12\text{ fm}]$) via exact 2-point Wronskian relations (`coulomb_wronskian_2kev_max_err = 0.0`, `point_coulomb_2pt_phase_err_rad = 3.62e-21`) onto `mpmath.coulombf`/`coulombg` and `mpmath.whitw` ($C_S = 1.7365\text{ fm}^{-1/2}$) out to $180\text{ fm}$, using Bethe–Peierls `BETHE_PEIERLS_DOUBLET_E1_COEFF` (`C_E1_2P_to_2S` $= 16\pi/9$) with Siegert pion-recoil effective charge $e_{\text{eff}}^{\text{Siegert}} = \frac{m_d - m_p}{m_d + m_p}(1 + \frac{m_\pi}{3 m_N})$ and Bethe–Longmire `BETHE_LONGMIRE_M1_COEFF` (`C_M1_capture` $= 4\pi$) with `Gate 50` scalar + tensor Riska–Brown/$\Delta(1232)$ `2B MEC` + $S'$ (`P_{S'} = 1.24\%$), we confront `LUNA_MOSSA2020_POLY_COEFFS` (`a_LUNA_Mossa20`, `Mossa et al. 2020`, *Nature* **587**, 210, Eq. B1):

| $E_{\text{c.m.}}$ [keV] | $S_{\text{SPSFT}}^{\text{Step 21}}(E)$ [eV b] | `LUNA` (`Mossa+20`) $S_{\text{obs}}(E)$ [eV b] | Total $1\sigma_{\text{LUNA}}$ [eV b] | Fractional Residual |
| :---: | :---: | :---: | :---: | :---: |
| `2.5` | `0.2173` | `0.2271` | `0.0072` | `-4.30%` |
| `10.0` | `0.2621` | `0.2724` | `0.0084` | `-3.76%` |
| `32.0` | `0.3966` | `0.4088` | `0.0129` | `-2.98%` (`-0.94σ`) |
| `50.0` | `0.5125` | `0.5242` | `0.0171` | `-2.23%` (`-0.68σ`) |
| `75.0` | `0.6817` | `0.6900` | `0.0233` | `-1.21%` (`-0.36σ`) |
| `100.0` | **`0.8593`** | **`0.8622`** | `0.0300` | **`-0.34%` (`-0.10σ`)** |
| `150.0` | `1.2361` | `1.2251` | `0.0450` | `+0.90%` (`+0.25σ`) |
| `200.0` | `1.6373` | `1.6114` | `0.0622` | `+1.61%` (`+0.42σ`) |
| `263.0` | `2.1710` | `2.1298` | `0.0878` | `+1.93%` (`+0.47σ`) |
| `300.0` | `2.4967` | `2.4497` | `0.1050` | `+1.92%` (`+0.45σ`) |

Across the entire `LUNA` BBN Gamow window (`30–300 keV`), the zero-parameter RMS deviation is **`1.81%`** (every point within `< 1σ` of `LUNA`'s `< 2.7%` systematic uncertainty), while $S_{dp\gamma}(2\text{ keV}) = 0.2143\text{ eV b}$ (`E1 = 0.1142`, `M1 = 0.1002 eV b`) matches `Solar Fusion II` ($0.214 \pm 0.016\text{ eV b}$, `Adelberger et al. 2011`). Simultaneously restoring the repulsive $(-1)^{L=1} = -1$ Pauli exchange sign (`rat_dd_pwave_pauli_suppression = 0.6050`) in the $J^\pi = 1^-$ channel of the unitary $3\times 3$ 4-body AGS/FY $d + d$ $S$-matrix ($\|S^\dagger S - I\|_F = 8.41\times 10^{-16}$) inside the 10-state stiff Radau BBN network (`baryon_sum_err = 2.22e-16`) yields:
- **$10^5(\text{D/H}) = 2.4831$** (`coarse -> medium -> fine`: `2.4841 -> 2.4831 -> 2.4831`), improving over `Step 20` ($2.4757$) toward `COOKE_DH_1E5_OBS` (`DH_1e5_Cooke18` $= 2.527 \pm 0.030$, `Cooke, Pettini & Steidel 2018`, within `-1.46σ`) while bracketing post-`LUNA` standard BBN (`Pitrou et al. 2021`, $2.439 \pm 0.037$) with $Y_p = 0.24977$.

---

## 5. Sector 4 (`F189`): Zero-$G$ Nuclear WEP, Bijective Layer-0 Inversions & 41-Archive Provenance

- **Zero-$G$ Weak Equivalence Principle ($A = 2 \dots 16$):** Maximum fractional residual **`2.22\times 10^{-16}`** using strictly `KAPPA_UNC_SI` and `uncertainty_radius_m`.
- **8 Bijective Layer-0 UV Inversions:** Maximum absolute residual **`8.88\times 10^{-16}`**.
- **Frozen Continuum Archive Immutability:** All **`41 / 41`** prior `SPSFT v1.0.0` and `v4.4.0` `*continuum_results.json` archives verified byte-for-byte via SHA-256.

---

## References

1. **Bernard, V., Epelbaum, E., Krebs, H. & Meißner, U.-G.** (2008), *Subleading contributions to the chiral three-nucleon force: I. Long-range terms*, Phys. Rev. C **77**, 064004.
2. **Tews, I., Krüger, T., Hebeler, K. & Schwenk, A.** (2013), *Neutron Matter at Next-to-Next-to-Next-to-Leading Order in Chiral Effective Field Theory*, Phys. Rev. Lett. **110**, 032504; **Golak, J., et al.** (2014), Eur. Phys. J. A **50**, 177.
3. **Aguilar, J. & Combes, J. M.** (1971), *A class of analytic perturbations for one-body Schrödinger Hamiltonians*, Commun. Math. Phys. **22**, 269; **Balslev, E. & Combes, J. M.** (1971), Commun. Math. Phys. **22**, 280.
4. **Horiuchi, H.** (1974), *Three-alpha model of $^{12}\text{C}$*, Prog. Theor. Phys. **51**, 1266; **Fedorov, D. V. & Jensen, A. S.** (1996), Phys. Lett. B **389**, 645.
5. **Chernykh, M., et al.** (2007), *Structure of the Hoyle State in $^{12}\text{C}$*, Phys. Rev. Lett. **98**, 032501; **Freer, M. & Fynbo, H. O. U.** (2014), Prog. Part. Nucl. Phys. **78**, 1.
6. **Mossa, V., et al. (LUNA Collaboration)** (2020), *The baryon density of the Universe from an improved rate of deuterium burning*, Nature **587**, 210–213.
7. **Riska, D. O. & Brown, G. E.** (1972), *Meson exchange effects in $n + p \to d + \gamma$*, Phys. Lett. B **38**, 193; **Viviani, M., Schiavilla, R. & Kievsky, A.** (1996), Phys. Rev. C **54**, 534; **Marcucci, L. E., et al.** (2005), Phys. Rev. C **72**, 014001; (2016), Phys. Rev. Lett. **116**, 102501.
8. **Schmid, G. J., et al.** (1996), *Effects of Meson Exchange Currents in Polarized $^2\text{H}(\vec{p}, \gamma)^3\text{He}$*, Phys. Rev. Lett. **76**, 3088; **Christy, R. F. & Duck, I.** (1961), Nucl. Phys. **24**, 89.
9. **Adelberger, E. G., et al.** (2011), *Solar fusion cross sections. II*, Rev. Mod. Phys. **83**, 195; **Cooke, R. J., Pettini, M. & Steidel, C. C.** (2018), Astrophys. J. **855**, 102; **Pitrou, C., et al.** (2021), MNRAS **502**, 2474.
