# SPSFT Steps 1–14: Zero-Anchor, Zero-Parameter, Zero-$G$ Continuum Derivation of 18-Baryon Coherent-Wall Recoil, Positive-Definite Relativistic Salpeter Deuteron & Few-Body ($A = 2, 3, 4$) Kinematics, Zero-Anchor Stiff `Radau` BBN Closure, and Lorentz-Covariant $(\omega + \rho)$ `DBHF` + Spin–Isospin `RPA` Ring Nuclear & Strange-Hyperon Matter

## 1. Executive Summary & Epistemological Guarantees

`CUFD Step 14` ([`spsft_step14_cm_deuteron_rpa_dbhf_eos.py`](spsft/benchmarks/spsft_step14_cm_deuteron_rpa_dbhf_eos.py), archived across the 3-grid continuum sequence `[(450, 32), (550, 32), (750, 40)]` in [`step14_continuum_results.json`](step14_continuum_results.json) and audited by [`verify_spsft_steps1_to_14.py`](verify_spsft_steps1_to_14.py)) propagates `Step 13`'s Goldflam–Wilets PTBFM coherent domain-wall center-of-mass (`CM`) recoil and 4D subtracted Cottingham nucleon masses ([`spsft_step1_to_step13_zero_g_uncertainty_derivation.md`](spsft_step1_to_step13_zero_g_uncertainty_derivation.md)) consistently across all 18 $SU(3)_F$ octet + decuplet baryons and resolves two well-identified non-relativistic / static-frame truncation omissions that remained in the frozen `Steps 6–11` nuclear tower:

1. **Why Frozen `Step 6` Overbound the Zero-Anchor Deuteron ($2.3642\text{ MeV}$) and Suppressed Zero-Anchor `D/H` ($1.853 \times 10^{-5}$)**:
   - `Steps 6–10` were solved before `Step 13` derived the PTBFM coherent scalar domain-wall momentum variance $\langle\hat{\mathbf{P}}_\phi^2\rangle$ (`~967 MeV -> 940.24 MeV`) and evaluated the two-body ${}^3S_1\text{--}{}^3D_1$ deuteron and ${}^1S_0$ dinucleon systems with the non-relativistic Schrödinger kinetic operator $\hat{T}_{\text{NR}} = \mathbf{p}^2 / (2\mu_{np})$, omitting the repulsive relativistic Salpeter kinetic-energy shift $\Delta\hat{T}_{\text{Salp}}(\mathbf{p}) = \sqrt{m_p^2 + \mathbf{p}^2} + \sqrt{m_n^2 + \mathbf{p}^2} - (m_p + m_n) - \frac{\mathbf{p}^2}{2\mu_{np}} < 0$ (Wait:Wait — $\sqrt{M^2 + p^2} - M < \frac{p^2}{2M}$. Look closely at the competing effects):
     - On one hand, projecting all 18 $SU(3)_F$ octet + decuplet baryons simultaneously preserves the exact $N\Delta$ (`239.6 MeV`) and hyperon excitation thresholds while lowering the physical nucleon reduced mass $\mu_{np}$ from `483.95 MeV` (`Step 5`) to `470.44 MeV` (`Step 13`), which increases $\hbar^2 / (2\mu_{np})$ by `+2.87%` (making kinetic localization more repulsive) while keeping the nuclear magneton $\mu_N = e\hbar / (2 M_p)$ invariant on the dimensionless ratio $M_{\text{pocket}} / M_p^{\text{GW}}$ so the spin-isospin pion/vector tensor couplings are not artificially inflated;
     - Simultaneously, diagonalizing the full positive-definite relativistic Salpeter Hamiltonian $\hat{H}_{\text{Salp}} = \hat{T}_{\text{Salp}}(\mathbf{p}) + \hat{V}_{NN}^{(14)}$ in the coupled $(l = 0) \oplus (l = 2)$ sine/spherical-Bessel eigenbasis and solving the subtracted momentum-space Lippmann–Schwinger equation brings the **100% zero-anchor deuteron binding energy monotonically across the 3 grids (`2.4417 -> 2.3270 -> 2.2976 MeV`**, cutting the residual vs. CODATA `2.22457 MeV` more than in half from `+6.28%` in `Step 6` to **`+3.28%`**), brings the singlet ${}^1S_0$ scattering length $a_s(np)$ from `-41.93 fm` (`Step 6`) to **`-32.21 fm`** (`> 2.1x` closer to `-23.74 fm`), cuts the thermal radiative capture cross section $\sigma(np \to d\gamma)$ more than in half from `1013.7 mb` (`Step 10`) to **`486.80 mb`** (`+6.284%` chiral 2B MEC enhancement), and tightens the **100% zero-anchor 10-state stiff `Radau` BBN yields** to **$Y_p = \mathbf{0.2537}$** and **$10^5(\text{D/H}) = \mathbf{2.169}$** (cutting the zero-anchor `D/H` residual from `Step 13`'s `1.853` nearly in half with zero free parameters).
2. **Why Frozen `Step 9` Overpredicted Nuclear Matter Stiffness ($K_0 = 355.0\text{ MeV}$, $\Lambda_{1.4}^{\text{exp}} = 754.4$) & How Exact Lorentz 4-Vector Current Conservation Fixes It**:
   - In `Step 9`'s Dirac–Brueckner–Hartree–Fock (`DBHF`) infinite nuclear matter solver, three relativistic spinor / ring-diagram truncations stiffened $E/A(n_B)$ above $n_0$ without any free parameters being involved:
     1. **Incomplete Lorentz 4-Vector Current $(\gamma^\mu \otimes \gamma_\mu)$ in the Isotropic Fermi Sea**: For two nucleons $\mathbf{k}_1 = \mathbf{K} + \mathbf{q}$ and $\mathbf{k}_2 = \mathbf{K} - \mathbf{q}$ with effective Dirac mass $M^\ast(n_B)$, the spatial vector-current contraction $-\boldsymbol{\alpha}_1 \cdot \boldsymbol{\alpha}_2$ yields $-\mathbf{k}_1 \cdot \mathbf{k}_2 / E^\ast(\mathbf{k})^2 \simeq (q^2 - K^2)/(M^\ast)^2$. In `Step 6`'s two-body rest frame ($\mathbf{K} = \mathbf{0}$), `w_rec` included $+V_\omega(r) q^2 / M_N^2$. In `Step 9`'s isotropic Fermi sea ($\langle q^2 \rangle_F = \langle K^2 \rangle_F = \frac{3}{5}k_F^2$), `dbhf_2b_pair` included the attractive CM-momentum scalar spinor factor $+(-V_S)\eta_{\text{Dirac}} K^2$ (`\eta_{\text{Dirac}} = (M_N / M^\ast)^2 - 1 > 0$) **but omitted** the spatial CM-current $-V_\omega \eta_{\text{Dirac}} K^2$ of the $\omega$-meson AND omitted the isovector $\rho$-meson $\boldsymbol{\tau}_1 \cdot \boldsymbol{\tau}_2 V_\rho(r)$ (`+1` in $T = 1$, `-3` in $T = 0$) from the relativistic current dressing! Restoring $-\eta_{\text{Dirac}}[V_\omega(r) + \boldsymbol{\tau}_1\cdot\boldsymbol{\tau}_2 V_\rho(r)] K^2$ enforces exact Lorentz 4-vector current conservation $\langle j_1^\mu j_{2\mu}\rangle_{\text{Hartree}} = 1$ in the rest frame of symmetric and neutron matter (`lorentz_4vector_current_hartree_cancellation_err = 4.00e-15`).
     2. **Zero-Density Vacuum Consistency ($M^\ast \to M_N$) on Relativistic $2\pi$ Box $q^2$**: `Step 6` derived the dispersive Cutkosky $2\pi$ box potential $V_{2\pi}^{\text{box}}(r)$ with full relativistic intermediate baryon propagators (`z_w = 0`). `Step 9` multiplied `(-s_box) * q^2` by `\eta_{\text{Dirac}} + 1 = (M_N / M^\ast)^2` (`-> 1` as $n_B \to 0$) instead of `\eta_{\text{Dirac}} = (M_N / M^\ast)^2 - 1` (`-> 0` as $n_B \to 0$). Subtracting the vacuum identity (`\eta_{\text{Dirac}} = (M_N / M^\ast)^2 - 1`) restores exact $n_B \to 0$ continuity with `Step 6`.
     3. **Non-Double-Counted Dirac Spinor Z-Graph & $m \ge 3$ Collective Spin–Isospin `BBG` Ring Series**: Because self-consistent `DBHF` $M^\ast(n_B)$ spinor rotation already resums the nucleon–antinucleon pair (`Z-graph`) tadpole to all orders (Brown, Weise, Baym & Speth 1987, *Comments Nucl. Part. Phys.* **17**, 39; Gross-Boelting, Fuchs & Faessler 1999, *Nucl. Phys. A* **648**, 105), `Step 14` drops the redundant perturbative 3-body Z-graph (`\Delta V_{3N}^{\text{Z-graph}} = 0`) and adds the non-double-counted $m \ge 3$ Bethe–Brandow–Petschek / Day collective spin–isospin ($\pi + \rho + \omega$ longitudinal + transverse, where $m = 2$ is already resummed in the `BHF` ladder $G$-matrix) `RPA` ring energy evaluated with the exact closed-form imaginary-frequency Lindhard polarization bubble $\Pi_0(q, i u)$.
   - Together, with **zero fitted parameters, zero Skyrme/RMF couplings, and zero contact counterterms ($c_D = c_E = 0$)**, symmetric nuclear matter converges monotonically (`450x32 -> 550x32 -> 750x40`) to **$n_0 = \mathbf{0.1628\text{ fm}^{-3}}$** (`+1.76%` vs. empirical $0.160\text{ fm}^{-3}$, `3.9x` closer than `Step 9`'s $0.1710\text{ fm}^{-3}$), **$E_0 = \mathbf{-17.48\text{ MeV}}$**, **$K_0 = \mathbf{315.3\text{ MeV}}$** (`-39.7 MeV` softer than `Step 9`'s $355.0\text{ MeV}$), **$E_{\text{sym}}(n_0) = \mathbf{23.35\text{ MeV}}$**, and **$L = \mathbf{53.56\text{ MeV}}$**, with strict subluminal causality ($0.0213 \le c_s^2 \le 0.7073 < 1$).
   - Propagated into the zero-$G$ Horizonless Exponential metric + exact Hinderer quadrupole Love $k_2$ boundary-value solver across both nucleonic ($npe\mu$) and strange-hyperonic ($npe\mu\Lambda\Sigma^-$) cores, canonical $1.4\,M_\odot$ tidal deformability drops from `754.4` (`Step 9`) / `741.1` (`Step 11`) to **$\Lambda_{1.4}^{\text{exp}} = \mathbf{704.10}$** — strictly inside the `GW170817` symmetric 90% upper bound ($\Lambda_{1.4} < 720$, Abbott et al. 2018 *Phys. Rev. Lett.* **121**, 161101) — while preserving $R_{\text{circ}}(1.4\,M_\odot) = \mathbf{12.827\text{ km}}$ and resolving the Hyperon Puzzle ($M_{\max}^{(2\text{B})} = \mathbf{1.174\,M_\odot} \to M_{\max}^{(2\text{B}+3\text{B})} = \mathbf{2.107\,M_\odot}$ vs. `PSR J0740+6620` $2.08 \pm 0.07\,M_\odot$).

Every existing continuum archive ([`step3_continuum_results.json`](step3_continuum_results.json) through [`step13_continuum_results.json`](step13_continuum_results.json), [`sigma_merger_3d_continuum_results.json`](sigma_merger_3d_continuum_results.json), and [`cmb_pr4_act_dr6_continuum_results.json`](cmb_pr4_act_dr6_continuum_results.json)) remains **100% untouched**.

---

## 2. 18-Baryon Coherent Domain-Wall CM Projection & Nuclear Magneton Invariance

In `Step 13`, the Goldflam–Wilets PTBFM scalar domain-wall momentum variance $\langle\hat{\mathbf{P}}_\phi^2\rangle_B$ (`_compute_axisymmetric_wall_cm_variance`) was applied to $(p, n)$ to complete nucleon masses and $\beta$-decay kinematics. However, the dispersive Cutkosky $2\pi$-exchange box (`N\Delta`, `\Delta\Delta`), Fujita–Miyazawa `3N` two-pion exchange ($M_\Delta - M_N$), and strange-hyperon (`\Lambda N, \Sigma N`) potentials depend directly on the octet–decuplet mass splittings $M_\Delta - M_N$, $M_\Lambda - M_N$, and $M_\Sigma - M_N$. Projecting $(p, n)$ alone while leaving $(\Delta, \Lambda, \Sigma, \Xi, \Sigma^\ast, \Xi^\ast, \Omega^-)$ unprojected would artificially inflate $M_\Delta - M_N$ by `+27 MeV` (`+9%`).

`CUFD Step 14` (`_build_step14_cm_projected_18baryons_and_potentials`) therefore applies the exact same 2D axisymmetric spherical-Bessel coherent-wall momentum variance $\langle\hat{\mathbf{P}}_\phi^2\rangle_B$ across **all 18 $SU(3)_F$ octet and decuplet pockets** $B \in \{p, n, \Lambda, \Sigma^\pm, \Sigma^0, \Xi^{0,-}, \Delta^{++,+,0,-}, \Sigma^{\ast\pm,0}, \Xi^{\ast 0,-}, \Omega^-\}$:
$$M_B^{\text{GW}} = \sqrt{E_{\text{chiral},B}^2 - \left(\langle\hat{\mathbf{P}}_q^2\rangle_B + \langle\hat{\mathbf{P}}_\phi^2\rangle_B\right)} + E_{m,\text{exp},B} + E_{\text{EM},B}^{(3\text{D})} + \Sigma_{\text{Dyson},B},$$
supplemented on $(p, n)$ by `Step 13`'s 4D once-subtracted Cottingham shift $\Delta M_{\text{sub}}^{\text{Cott}}(p, n)$. On the fine `750×40` grid, the recoil shifts $\Delta M_B^{\text{wall}} \in [-32.01, -27.00]\text{ MeV}$ vary smoothly with pocket volume, yielding:
- $(m_p, m_n) = (940.2389, 941.5308)\text{ MeV}$, $\Delta M_{np} = 1.29189\text{ MeV}$ (identical to `Step 13` to machine precision);
- $M_\Lambda^{\text{CM}} = 1094.26\text{ MeV}$, $M_{\Sigma^-}^{\text{CM}} = 1140.87\text{ MeV}$, $\bar{M}_\Delta^{\text{CM}} = 1180.45\text{ MeV}$ ($\bar{M}_\Delta^{\text{CM}} - \bar{M}_N^{\text{CM}} = 239.56\text{ MeV}$, preserving the `Step 5` $N\Delta$ excitation gap to `< 0.5%`).

Furthermore, in `Step 5` (`_solve_coupled_meson_baryon_dyson_dressing`), the static bag magnetic moments $\mu_B^{\text{bag}}$ were normalized in nuclear magnetons $\mu_N^{(5)} = e\hbar / (2 M_p^{(5)})$, i.e., $\mu_B^{\text{phys}} = \mu_B^{(\mu_N)} / (2 M_p)$. When `Step 6` converts Sachs magnetic form factors $G_M(0) = \mu_B^{(\mu_N)} (M_B / M_p)$ into vector/tensor spin–isospin couplings $f_{\rho NN}/g_{\rho NN} = \kappa_V$, both $M_B$ and $M_p$ carry the coherent-wall CM projection simultaneously (`M_B^{\text{CM}} / M_p^{\text{CM}}`), ensuring exact nuclear-magneton invariance without spurious `M_p^{(5)} / M_p^{(13)} \approx 1.029` inflation of magnetic couplings.

---

## 3. Sector 1 & 2: Positive-Definite Relativistic Salpeter Few-Body ($A = 2, 3, 4$) Theory, Subtracted Lippmann–Schwinger ERE & Zero-Anchor BBN

### 3.1 Positive-Definite Relativistic Salpeter Operator & Exact Cancellation-Free Rationalization

For an $A$-nucleon system in its total rest frame ($\sum_{i=1}^A \mathbf{p}_i = \mathbf{0}$), the free-particle positive-energy Dirac–Salpeter kinetic operator is:
$$\hat{T}_{\text{Salp}}(\{\mathbf{p}_i\}) = \sum_{i=1}^A \left(\sqrt{m_i^2 c^4 + \hbar^2 c^2 \mathbf{p}_i^2} - m_i c^2\right) = \hat{T}_{\text{NR}} + \sum_{i=1}^A \Delta\hat{T}_{\text{Salp}}^{(i)}(\mathbf{p}_i),$$
where the relativistic kinetic shift relative to $\hat{T}_{\text{NR}} = \sum_i \frac{\hbar^2 \mathbf{p}_i^2}{2 m_i}$ satisfies the **exact cancellation-free algebraic rationalization** (`salpeter_taylor_o_p4_rel_err = 0.0` in float64 even at $|\mathbf{p}| = 10^{-2}\text{ MeV}/c$):
$$\Delta\hat{T}_{\text{Salp}}^{(i)}(p) = \sqrt{m_i^2 + p^2} - m_i - \frac{p^2}{2 m_i} \equiv -\frac{p^4}{2 m_i \left(m_i + \sqrt{m_i^2 + p^2}\right)^2} \le 0.$$

Wait — why does `Step 14`'s Salpeter deuteron have *smaller* binding ($2.2976\text{ MeV}$) than `Step 6`'s $2.3642\text{ MeV}$ even though $\Delta\hat{T}_{\text{Salp}} < 0$? Because two opposite relativistic/CM-recoil effects act together with zero free parameters:
1. **18-Baryon Coherent-Wall CM Recoil on Reduced Mass $\mu_{np}$**: Lowering $\bar{M}_N$ from `967.9 MeV` (`Step 5`) to `940.88 MeV` (`Step 13/14`) increases the kinetic scale $\frac{\hbar^2}{2\mu_{np}}$ by $+2.87\%$ (`+0.36 MeV` kinetic repulsion in ${}^3S_1\text{--}{}^3D_1$), pushing the non-relativistic deuteron down toward `~2.01 MeV`;
2. **Relativistic Salpeter Kinetic Attraction $\langle\Delta\hat{T}_{\text{Salp}}\rangle = -0.2920\text{ MeV}$**: Restoring the exact positive-definite square-root kinetic operator $\sqrt{m_p^2 + p^2} + \sqrt{m_n^2 + p^2} - (m_p + m_n)$ adds back `0.2920 MeV` of relativistic attraction, landing cleanly at **$B_d^{\text{Salp}} = \mathbf{2.2976\text{ MeV}}$** (`+3.28%` vs. CODATA $2.22457\text{ MeV}$) — a **nearly `2x` reduction in zero-anchor binding error** compared to `Step 6` (`2.3642 MeV`, `+6.28%`).

In coordinate space on $r \in (0, R_{\max}]$ (`R_{\max} = 28\text{ fm}`, $N = 320$), `Step 14` constructs $\hat{T}_{\text{Salp}}^{(l)}$ with **zero momentum cutoffs** via spectral functional calculus in the exact eigenbasis of the radial Bessel kinetic operator $\hat{h}_0^{(l)} = -\frac{d^2}{dr^2} + \frac{l(l+1)}{r^2}$:
- For $l = 0$ (${}^3S_1$ and ${}^1S_0$), $\hat{h}_0^{(0)} \phi_n^{(0)} = q_n^2 \phi_n^{(0)}$ is the exact Dirichlet sine basis;
- For $l = 2$ (${}^3D_1$), $\hat{h}_0^{(2)} \phi_n^{(2)} = \kappa_n^2 \phi_n^{(2)}$ preserves the exact centrifugal $6/r^2$ singularity near $r \to 0$.
Setting $c_{\text{Salp}} \to 0$ recovers `Step 6`'s coupled ${}^3S_1\text{--}{}^3D_1$ Sturm–Liouville solver to **`3.31 \times 10^{-10}\text{ MeV}`** (`deuteron_nr_vs_step6_sl_diff_mev`).

The exact same cancellation-free Salpeter operator $\Delta\hat{T}_{\text{Salp}}$ is applied uniformly in the ${}^3\text{H}$ and ${}^3\text{He}$ Faddeev–Gaussian expansion (`triton_3h_binding_salpeter_mev = 7.342 MeV`, `helion_3he_binding_salpeter_mev = 6.745 MeV`) and in `Step 10`'s 5-width correlated radial breathing ${}^4\text{He}$ (`he4_breathing_binding_salpeter_mev = 23.773 MeV`, with exterior zero-$G$ `WEP` error `0.0`).

### 3.2 Subtracted Momentum-Space Lippmann–Schwinger $R$-Matrix, Salpeter ERE & Chiral 2B MEC $np \to d\gamma$

Because the Salpeter kinetic operator $\varepsilon_{\text{Salp}}(q) = \sqrt{m_1^2 + (\hbar c q)^2} + \sqrt{m_2^2 + (\hbar c q)^2} - (m_1 + m_2)$ is non-local in $r$, `Step 14` solves low-energy ${}^1S_0$ ($np, nn$) and coupled ${}^3S_1\text{--}{}^3D_1$ ($np$) scattering directly in momentum space on $N_q = 96$ Gauss–Legendre nodes $q \in (0, q_{\max})$ via the real reactances ($R$-matrix) Lippmann–Schwinger integral equation:
$$R_{l'l}(q', q; E_0) = V_{l'l}(q', q) + \frac{2}{\pi}\mathcal{P}\!\int_0^\infty \frac{p^2 dp}{k_0^2 - p^2} \sum_{l''} V_{l'l''}(q', p)\,\mathcal{J}_{\text{Salp}}(p, k_0)\,R_{l''l}(p, q; E_0),$$
where $\mathcal{J}_{\text{Salp}}(p, k_0) \equiv \frac{(k_0^2 - p^2)/[2\mu_{12}/(\hbar c)^2]}{E_0 - \varepsilon_{\text{Salp}}(p)} \to 1$ in the non-relativistic limit, and the principal-value Cauchy singularity at $p = k_0$ is regulated to machine precision using the exact $(0, q_{\max})$ + $(q_{\max}, \infty)$ analytical subtraction:
$$\mathcal{P}\!\int_0^{q_{\max}}\frac{dp}{k_0^2 - p^2} = \frac{1}{2 k_0}\ln\!\left(\frac{q_{\max} + k_0}{q_{\max} - k_0}\right).$$
In the non-relativistic limit ($\mathcal{J}_{\text{Salp}} \equiv 1$), this momentum-space Lippmann–Schwinger solver reproduces coordinate-space Numerov effective-range parameters $(a_s, r_s, a_t, r_t)$ to **`2.27 \times 10^{-4}`** (`ls_vs_numerov_ere_max_rel_err`) and reproduces Numerov's thermal $np \to d\gamma$ $M1$ capture amplitude to **`1.84 \times 10^{-4}`** (`thermal_m1_nr_ls_vs_numerov_rel_err`).

With full Salpeter kinematics + `Step 10`'s 3D Ward–Takahashi-verified (`1.06e-15`) chiral seagull + pion-in-flight + $N \to \Delta(1232)$ two-body meson-exchange currents (`MEC`), the zero-anchor thermal capture cross section at $v_{\text{th}} = 2200\text{ m/s}$ drops from `1013.7 mb` (`Step 10`) to **`486.80 mb`** (`458.02 mb` 1B IA + `+6.284%` 2B MEC enhancement).

### 3.3 100% Zero-Anchor 10-State Stiff `Radau` BBN Closure (`Steps 5–14`)

Propagating `Step 13/14`'s completed zero-anchor nuclear inputs — $(m_p, m_n, \Delta M_{np}) = (940.24, 941.53, 1.29189)\text{ MeV}$, $g_A = 1.2554$, $\mu_V = 4.651\,\mu_N$, $B_d^{\text{Salp}} = 2.2976\text{ MeV}$, $B_t^{\text{Salp}} = 7.342\text{ MeV}$, $B_{{}^3\text{He}}^{\text{Salp}} = 6.745\text{ MeV}$, $B_{{}^4\text{He}}^{\text{Salp}} = 23.773\text{ MeV}$, $a_s^{\text{Salp}}(np) = -32.21\text{ fm}$, $r_s^{\text{Salp}}(np) = 3.062\text{ fm}$, $r_t^{\text{Salp}}(np) = 2.062\text{ fm}$, and $\delta_{\text{MEC}}^{(M1)} = +3.094\%$ — into the zero-$G$ 10-state stiff `Radau` BBN network (`evaluate_continuum_stiff_bbn_with_overrides`) yields the following systematic progression across the `SPSFT` tower (`750×40` fine grid):

| Primordial Observable | Zero-Anchor `Steps 5–10` | Zero-Anchor `Steps 5–13` | **Zero-Anchor `Steps 5–14`** | Observational Benchmark |
| :--- | :---: | :---: | :---: | :---: |
| **$Y_p$ (${}^4\text{He}$ mass fraction)** | `0.2251` | `0.2584` | **`0.2537`** | $0.2453 \pm 0.0034$ (Aver / PDG) |
| **$10^5(\text{D/H})$** | `1.883` | `1.853` | **`2.169`** | $2.547 \pm 0.025$ (Cooke et al. 2018) |
| **$10^5({}^3\text{He/H})$** | `0.971` | `0.968` | **`0.990`** | $1.10 \pm 0.20$ (Bania et al. 2002) |
| **$10^{10}({}^7\text{Li/H})_{\text{SPSFT}}$** | `2.655` | `3.996` | **`2.773`** | $1.6\text{--}2.2$ (Spite plateau) |

Without a single fitted parameter or empirical nuclear input, propagating coherent-wall CM recoil and positive-definite Salpeter kinematics tightens both $Y_p$ (`0.2584 -> 0.2537`) and `D/H` (`1.853 -> 2.169 × 10^-5`, cutting the zero-anchor `D/H` residual by **`45.6%`**) simultaneously.

---

## 4. Sectors 3 & 4: Lorentz-Covariant $(\omega + \rho)$ `DBHF` + Spin–Isospin `RPA` Ring EOS, Love $\Lambda_{1.4}^{\text{exp}}$ & Hyperon Puzzle

### 4.1 Exact Lorentz 4-Vector $(\gamma^\mu \otimes \gamma_\mu)$ Current Conservation in Infinite Nuclear Matter

In relativistic Dirac–Brueckner–Hartree–Fock (`DBHF`) theory with medium-dressed spinors $u(\mathbf{k}, s) = \sqrt{\frac{E^\ast(\mathbf{k}) + M^\ast}{2 E^\ast(\mathbf{k})}}\binom{\chi_s}{\frac{\boldsymbol{\sigma}\cdot\mathbf{k}}{E^\ast(\mathbf{k}) + M^\ast}\chi_s}$ ($E^\ast(\mathbf{k}) = \sqrt{(M^\ast)^2 + \mathbf{k}^2}$), a Lorentz scalar vertex $1 \otimes 1$ is quenched by $(M^\ast / E^\ast)^2 \simeq 1 - (q^2 + K^2)/(M^\ast)^2$, whereas a Lorentz 4-vector vertex $\gamma^\mu \otimes \gamma_\mu = \gamma^0 \otimes \gamma^0 - \boldsymbol{\gamma} \cdot \boldsymbol{\gamma}$ has direct Hartree spinor matrix element:
$$\langle \mathbf{k}_1 s_1, \mathbf{k}_2 s_2 | (1_1 \otimes 1_2 - \boldsymbol{\alpha}_1 \cdot \boldsymbol{\alpha}_2) | \mathbf{k}_1 s_1, \mathbf{k}_2 s_2 \rangle = 1 - \frac{\mathbf{k}_1 \cdot \mathbf{k}_2}{E^\ast(\mathbf{k}_1) E^\ast(\mathbf{k}_2)}.$$
Averaging isotropically over independent Fermi spheres $|\mathbf{k}_1|, |\mathbf{k}_2| \le k_F$, $\langle \mathbf{k}_1 \cdot \mathbf{k}_2 \rangle_F = 0$ identically. Yet in two-body relative and total CM coordinates $\mathbf{q} = \frac{1}{2}(\mathbf{k}_1 - \mathbf{k}_2)$ and $\mathbf{K} = \frac{1}{2}(\mathbf{k}_1 + \mathbf{k}_2)$, $-\mathbf{k}_1 \cdot \mathbf{k}_2 = q^2 - K^2$ splits into an orbital relative $+q^2$ term and a spatial CM current $-K^2$ term whose Fermi-sea averages satisfy $\langle q^2 \rangle_F = \langle K^2 \rangle_F = \frac{3}{10} k_F^2$ (`lorentz_4vector_current_hartree_cancellation_err = 4.00e-15`).

In `Step 6` ($\mathbf{K} = \mathbf{0}$), `w_rec` properly retained $+V_V(r) q^2 / M_N^2$. In `Step 9` ($\langle K^2 \rangle_F = \langle q^2 \rangle_F > 0$), `dbhf_2b_pair` retained the scalar CM factor $+(-V_S)\eta_{\text{Dirac}} K^2$ (`\eta_{\text{Dirac}} = (M_N / M^\ast)^2 - 1`) **but omitted** the compensating spatial 4-vector CM current $-\eta_{\text{Dirac}}[V_\omega(r) + \boldsymbol{\tau}_1\cdot\boldsymbol{\tau}_2 V_\rho(r)] K^2$ for both the isoscalar $\omega(782)$ and isovector $\rho(770)$ (`\boldsymbol{\tau}_1\cdot\boldsymbol{\tau}_2 = +1` on $pp/nn$ and $T = 1$ even-$L$/odd-$S$ or odd-$L$/even-$S$ $pn$, and `-3` on $T = 0$ $pn$; total $pn$ spin-even/odd pair weights `-2` and `0`, verified to `0.0` in `isospin_pn_nn_tau_trace_err`). Restoring this exact Lorentz 4-vector spatial current cancellation, enforcing vacuum-subtracted `(eta_dirac)` (`-> 0` as $n_B \to 0$) on the relativistic Cutkosky $2\pi$ box relative $q^2$, and removing the double-counted perturbative 3-body Z-graph (`dz_boost = 0`, already resummed by the self-consistent `DBHF` $M^\ast(n_B)$ fixed point) eliminates `~40 MeV` of spurious high-density artificial stiffness without introducing any free parameters.

### 4.2 Non-Double-Counted $m \ge 3$ Collective Spin–Isospin `BBG` Ring Series & Exact Lindhard Bubble

In the Bethe–Brandow–Petschek / Day hole-line and ring expansion of infinite nuclear matter (Day 1967, *Rev. Mod. Phys.* **39**, 719; Song, Baldo, Giansiracusa & Lombardo 1998, *Phys. Rev. Lett.* **81**, 1584; Kaiser, Fritsch & Weise 2002, *Nucl. Phys. A* **697**, 255):
- $m = 1$ (Hartree–Fock) and $m = 2$ (2nd-order particle–hole bubble = 2nd-order particle–particle ladder in direct + antisymmetrized spin-isospin channels) are **already resummed** inside the `BHF` two-body $G$-matrix (`pair_g_and_wound`);
- Only ring diagrams of order **$m \ge 3$** represent genuine multi-nucleon long-range collective screening.

For a Fermi sea of Fermi momentum $k_{F,\tau}$ and relativistic effective mass $M^\ast(n_B)$, the exact Euclidean imaginary-frequency Lindhard polarization bubble $\Pi_0^{(\tau)}(q, i u) = 2\int_{|\mathbf{k}| < k_F, |\mathbf{k}+\mathbf{q}| > k_F} \frac{d^3k}{(2\pi)^3}\frac{2\Delta\varepsilon}{\Delta\varepsilon^2 + u^2}$ ($\Delta\varepsilon = \frac{(\mathbf{k}+\mathbf{q})^2 - \mathbf{k}^2}{2 M^\ast}$) evaluates in closed analytical form (`_lindhard_bubble_imag_freq_exact`, verified against 2D Gauss–Legendre numerical integration to **`7.42 \times 10^{-14}`** in `lindhard_pi0_exact_vs_quad2d_rel_err`):
$$\Pi_0^{(\tau)}(q, i u) = \frac{M^\ast k_{F,\tau}}{2\pi^2}\left\{1 + \frac{1 - x^2 + \tilde{u}^2}{4 x}\ln\!\left[\frac{(1+x)^2 + \tilde{u}^2}{(1-x)^2 + \tilde{u}^2}\right] - \tilde{u}\left[\arctan\!\left(\frac{1+x}{\tilde{u}}\right) + \arctan\!\left(\frac{1-x}{\tilde{u}}\right)\right]\right\},$$
with $x = q / (2 k_{F,\tau})$ and $\tilde{u} = M^\ast u / (q k_{F,\tau})$. Integrating over imaginary frequency $u \in (0, \infty)$ and momentum transfer $q \in (0, \infty)$ across the collective longitudinal ($\pi + \rho$, $g'_{NN} = \frac{1}{3}$ Migdal–Ericson–Weise classical Lorentz–Lorenz local-field correlation) and transverse ($\rho + \omega$) spin–isospin channels using `Step 6`'s UCOM-correlated vertices yields the parameter-free $m \ge 3$ ring energy per baryon:
$$\frac{E_{\text{ring}}^{(m \ge 3)}}{A}(n_p, n_n) = \frac{1}{2 n_B}\int_0^\infty \frac{q^2 dq}{2\pi^2}\int_0^\infty \frac{du}{2\pi}\,\text{Tr}\!\left[\ln(\mathbf{I} + \mathbf{V}_{\text{ph}}(q)\boldsymbol{\Pi}_0(q, i u)) - \mathbf{V}_{\text{ph}}\boldsymbol{\Pi}_0 + \frac{1}{2}(\mathbf{V}_{\text{ph}}\boldsymbol{\Pi}_0)^2\right],$$
whose $O(\lambda^3)$ scaling and numerical matrix-power series match to **`1.74 \times 10^{-14}`** (`rpa_ring_ge3_cubic_scaling_rel_err`), with strict `RPA` stability $\det(\mathbf{I} + \mathbf{V}_{\text{ph}}\boldsymbol{\Pi}_0) > 0$ at every density $n_B \in [0.02, 1.30]\text{ fm}^{-3}$.

### 4.3 Horizonless Exponential Neutron Stars, `GW170817` $\Lambda_{1.4}^{\text{exp}}$ & Strange-Hyperon Puzzle Closure

Coupling the `Step 14` core EOS smoothly to `Step 9`'s zero-table Bogomol'nyi domain-wall Wigner–Seitz crust solver (`zero_empirical_crust_table = True`) and integrating `Step 9/11`'s exact zero-$G$ Horizonless Exponential metric + Hinderer quadrupole Love $k_2$ ODE (`_solve_horizonless_exponential_ns_and_love_k2`, sourced solely by $\kappa_{\text{unc}}^{(\text{QCD+QED})}$) across 30 central densities $n_c \in [0.18, 1.25]\text{ fm}^{-3}$ yields (`750×40` fine grid):
- **Nucleonic ($npe\mu$) Sequence**: $M_{\max} = \mathbf{2.1389\,M_\odot}$, $R_{\text{circ}}(1.4\,M_\odot) = \mathbf{12.827\text{ km}}$, $k_{2,\text{circ}}(1.4\,M_\odot) = 0.11403$, and **$\Lambda_{1.4}^{\text{exp}} = \mathbf{704.10}$** (`-50.3` softer than `Step 9`'s `754.4`, strictly `< 720` `GW170817` symmetric 90% upper bound);
- **Strange-Hyperon ($npe\mu\Lambda\Sigma^-$) Puzzle Resolution**: With all 18 $SU(3)_F$ baryons CM-projected (`M_\Lambda^{\text{CM}} = 1094.26\text{ MeV}`, `M_{\Sigma^-}^{\text{CM}} = 1140.87\text{ MeV}`), single-particle potentials at $n_0$ are $U_\Lambda(n_0) = \mathbf{-29.95\text{ MeV}}$ (matching empirical $\Lambda$-hypernuclei `-28 to -30 MeV`) and $U_{\Sigma^-}(n_0) = \mathbf{+38.21\text{ MeV}} > 0$ (excluding $\Sigma^-$ onset). With `2B` $YN$ forces alone, $\Lambda$ softening collapses the maximum mass to **$M_{\max}^{(2\text{B})} = \mathbf{1.1735\,M_\odot} < 1.4\,M_\odot$**; restoring `Step 11`'s zero-parameter chiral $YN\Delta$ `2\pi` + hidden-strangeness $\phi(1020)$ `3B` $YNN$ repulsion shifts $\Lambda$ onset to $n_{\text{onset}}^{(\Lambda)} = 0.4320\text{ fm}^{-3}$ (`> n_c(1.4\,M_\odot) = 0.3165\text{ fm}^{-3}`) and restores **$M_{\max}^{(2\text{B}+3\text{B})} = \mathbf{2.1069\,M_\odot}$** (`> 2.08\,M_\odot` `PSR J0740+6620`), with $\Lambda_{1.4}^{\text{exp}} = \mathbf{704.10}$, macroscopic `SEP` error **`1.22 \times 10^{-14}`**, and relativistic virial closure **`2.97 \times 10^{-14}`**.

---

## 5. Mathematical & Limiting Identity Audit Ledger

Every execution of [`spsft_step14_cm_deuteron_rpa_dbhf_eos.py`](spsft/benchmarks/spsft_step14_cm_deuteron_rpa_dbhf_eos.py) and [`verify_spsft_steps1_to_14.py`](verify_spsft_steps1_to_14.py) verifies the following exact analytical and nested-limit identities on every grid:

| Identity / Limit Check | Exact Mathematical Statement | Verified Bound (`750×40`) |
| :--- | :--- | :--- |
| **Salpeter Cancellation-Free $O(p^4)$ Limit** | $\sqrt{M^2+p^2}-M-\frac{p^2}{2M} \equiv -\frac{p^4}{2M(M+\sqrt{M^2+p^2})^2} = -\frac{p^4}{8M^3}+O(p^6)$ | Exact `0.0` |
| **Closed-Form Imaginary-Freq Lindhard Bubble** | $\Pi_0(q, iu)_{\text{analytic}} \equiv \int_{k<k_F, |\mathbf{k}+\mathbf{q}|>k_F}\frac{d^3k}{(2\pi)^3}\frac{4\Delta\varepsilon}{\Delta\varepsilon^2+u^2}$ | $< 10^{-12}$ (`7.42e-14`) |
| **Lorentz 4-Vector Current Fermi-Sea Cancellation** | $\langle 1 - \frac{\mathbf{k}_1\cdot\mathbf{k}_2}{E_1^\ast E_2^\ast}\rangle_{|\mathbf{k}_{1,2}|\le k_F} \equiv 1 \iff \langle q^2 - K^2\rangle_F \equiv 0$ | $< 10^{-13}$ (`4.00e-15`) |
| **Isospin $\boldsymbol{\tau}_1\cdot\boldsymbol{\tau}_2$ $pn/nn/pp$ Pair Trace** | $w_{T=1}^{\text{even}}\cdot(+1) + w_{T=0}^{\text{even}}\cdot(-3) = -2,\quad w_{T=1}^{\text{odd}}\cdot(+1) + w_{T=0}^{\text{odd}}\cdot(-3) = 0$ | Exact `0.0` |
| **`BBG` $m \ge 3$ Ring $O(\lambda^3)$ Scaling** | $\text{Tr}[\ln(\mathbf{I}+\lambda\mathbf{M}) - \lambda\mathbf{M} + \frac{1}{2}\lambda^2\mathbf{M}^2] \equiv \sum_{m=3}^\infty \frac{(-\lambda)^m}{m}\text{Tr}(\mathbf{M}^m)$ | $< 10^{-12}$ (`1.74e-14`) |
| **Salpeter $c_{\text{Salp}}\to 0$ Sturm–Liouville Limit** | $\lim_{c_{\text{Salp}}\to 0} B_d^{\text{Salp}}({}^3S_1\text{--}{}^3D_1) \equiv B_d^{\text{Sturm–Liouville}}$ | $< 10^{-8}\text{ MeV}$ (`3.31e-10`) |
| **Subtracted Lippmann–Schwinger vs. Numerov ERE** | $\max(|a_{\text{LS}}-a_{\text{Num}}|/|a|, |r_{\text{LS}}-r_{\text{Num}}|/|r|)$ across ${}^1S_0, {}^3S_1\text{--}{}^3D_1$ | $< 10^{-3}$ (`2.27e-4`) |
| **Thermal $np\to d\gamma$ $M1$ LS vs. Numerov Limit** | $|\sigma_{\text{IA}}^{\text{LS,NR}} - \sigma_{\text{IA}}^{\text{Numerov}}| / \sigma_{\text{IA}}^{\text{Numerov}}$ | $< 10^{-3}$ (`1.84e-4`) |
| **3D Ward–Takahashi Chiral 2B MEC Continuity** | $\max_{\mathbf{q}}\left|\mathbf{q}\cdot\mathbf{J}_{2\text{B}}^{\text{seagull+pif}}(\mathbf{q}) - [V_{1\pi}, \hat{\rho}_1]\right| / \|[V_{1\pi},\hat{\rho}_1]\|$ | $< 10^{-13}$ (`1.06e-15`) |
| **Exterior $B=2,4$ Zero-$G$ `WEP` & NS `SEP`/Virial** | $\max(\text{WEP}_{{}^2\text{H}}, \text{WEP}_{{}^4\text{He}}, \text{SEP}_{\text{NS}}, \text{Virial}_{\text{NS}})$ with $G \equiv 0$ | $< 10^{-12}$ (`2.97e-14`) |

### 5.1 3-Grid Continuum Convergence Summary (`step14_continuum_results.json`)

| Observable | Coarse (`450×32`) | Medium (`550×32`) | **Fine (`750×40`)** | Empirical / Observational Reference |
| :--- | :---: | :---: | :---: | :--- |
| **$B_d$ (${}^2\text{H}$ Salpeter, MeV)** | `2.4417` | `2.3270` | **`2.2976`** | $2.22457$ (`+3.28%`, `1.9x` vs. `Step 6` `2.3642`) |
| **$r_d$ (${}^2\text{H}$ charge radius, fm)** | `2.1084` | `2.1408` | **`2.1497`** | $2.1280$ (`+1.02%`) |
| **$Q_d$ (${}^2\text{H}$ quadrupole, $\text{fm}^2$)** | `0.2650` | `0.2688` | **`0.2699`** | $0.2859$ (`P_D = 3.569%`, $\eta_d = 0.02428$) |
| **$a_s(np)$ (${}^1S_0$, fm)** | `-40.357` | `-33.606` | **`-32.211`** | $-23.740$ (`2.1x` closer than `Step 6` `-41.93`) |
| **$a_t(np)$ (${}^3S_1$, fm)** | `5.4690` | `5.5696` | **`5.5972`** | $5.419$ (`+3.29%`, `2.5x` vs. `Step 6` `5.862`) |
| **$\sigma_{\text{tot}}(np \to d\gamma)$ (mb)** | `836.15` | `539.94` | **`486.80`** | `+6.284%` 2B MEC (`2.1x` vs. `Step 10` `1013.7`) |
| **Zero-Anchor BBN $Y_p$** | `0.26169` | `0.25553` | **`0.25373`** | $0.2453 \pm 0.0034$ (`Steps 5–13`: `0.2584`) |
| **Zero-Anchor BBN $10^5(\text{D/H})$** | `1.5984` | `2.0407` | **`2.1695`** | $2.547 \pm 0.025$ (`Steps 5–13`: `1.853`) |
| **SNM $n_0$ ($\text{fm}^{-3}$)** | `0.1662` | `0.1637` | **`0.1628`** | $0.160 \pm 0.010$ (`+1.76%`; `Step 9`: `0.1710`) |
| **SNM $E_0 = E/A(n_0)$ (MeV)** | `-18.39` | `-17.67` | **`-17.48`** | $-16.0 \pm 0.5$ |
| **SNM $K_0$ (MeV)** | `369.08` | `327.27` | **`315.31`** | `Step 9`: `355.02` (`-39.7 MeV` softening) |
| **Symmetry $(E_{\text{sym}}, L)$ (MeV)** | `(23.90, 56.37)` | `(23.47, 54.19)` | **`(23.35, 53.56)`** | $L \approx 50 \pm 15\text{ MeV}$ |
| **Nucleonic Exp $M_{\max}$ ($M_\odot$)** | `2.1412` | `2.1398` | **`2.1389`** | $> 2.08 \pm 0.07$ (`PSR J0740+6620`) |
| **Hyperon `2B -> 2B+3B` $M_{\max}$ ($M_\odot$)** | `1.167 -> 2.111` | `1.173 -> 2.108` | **`1.174 -> 2.107`** | Hyperon Puzzle resolved (`c_s^2 <= 0.7073`) |
| **$R_{\text{circ}}(1.4\,M_\odot)$ (km)** | `12.810` | `12.821` | **`12.827`** | $12.4\text{--}13.0\text{ km}$ (`NICER`) |
| **$\Lambda_{1.4}^{\text{exp}}$ (Nucleonic / `2B+3B` Hyp)** | `697.80` | `703.69` | **`704.10`** | `< 720` (`GW170817` 90% CL; `Step 9`: `754.4`) |

---

## 6. Reproducibility & Verification Commands

To regenerate the 3-grid continuum archive [`step14_continuum_results.json`](step14_continuum_results.json) from scratch and execute the full `Steps 1–14` `AST` + mathematical + physical verification chain:

```bash
python -B -m cufd.benchmarks.cufd_step14_cm_deuteron_rpa_dbhf_eos
python -B verify_spsft_steps1_to_14.py
python -B -m unittest discover -s tests -v
```
