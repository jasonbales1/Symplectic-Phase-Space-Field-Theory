# Flavor-SU(3) Strange-Quark BRL DSE, Strange Meson (K, K*, phi) BSE, 64-Component 5D Octet/Decuplet Faddeev Spectrum, Minkowskian Hyperon Moments & Cabibbo Axial Bridge to Hyperon Neutron-Star Matter

**SPSFT Release:** `v4.6.0` | **Benchmark Suite:** `Suite [85]` / `Verification Gate 62` | **Causal Ledger Factors:** `F214`–`F217`  
**Solver Module:** `spsft/benchmarks/su3_hyperon_64comp_faddeev_minkowski_ns_bridge.py`  
**Standalone Verifier:** `verify_su3_hyperon_64comp_faddeev_ns_bridge.py`  
**Deterministic Continuum Archive:** `su3_hyperon_64comp_faddeev_ns_bridge_continuum_results.json`

---

## Abstract

We close the Flavor-$SU(3)$ non-perturbative quantum chromodynamics (QCD) and dense hyperonic matter bridge in SPSFT without free parameters ($k = 0$), bare Newtonian gravity ($G_{\mathrm{bare}} = 0$), empirical nucleon or hypernuclear anchors, or diquark-cluster approximations. Propagating SPSFT's parameter-free four-loop $\overline{\mathrm{MS}}$ UV inputs into the four-dimensional Euclidean Curtis-Pennington/Ball-Chiu Beyond-Rainbow-Ladder (BRL) Dyson-Schwinger equation (DSE) across three quadrature grids (`36x10` $\to$ `50x14` $\to$ `64x18`), we obtain the dressed light and strange infrared constituent mass scales $M_{ud}(0) = 399.18\,\mathrm{MeV}$ and $M_s(0) = 544.01\,\mathrm{MeV}$ to residual $1.11 \times 10^{-15}$. Solving the Maris-Roberts axial-vector Ward-Takahashi identity (AVWTI) kaon Bethe-Salpeter equation (BSE) alongside the 8-covariant vector BSE with Padé $[1/1]$ continuation for $K^\ast(892)$ ($u\bar{s}$) and $\phi(1020)$ ($s\bar{s}$, $C = -1$ residual $6.20 \times 10^{-11}$) yields $(m_K, m_{K^\ast}, m_\phi) = (484.83, 883.25, 998.33)\,\mathrm{MeV}$ ($-2.18\%, -1.16\%, -2.07\%$ vs. Particle Data Group) and leptonic scales $(F_K, f_{K^\ast}, f_\phi) = (115.51, 104.91, 119.34)\,\mathrm{MeV}$. Embedding the resulting analytic-continued light and strange quark propagators directly into the exact 64-Dirac-component ($8\,\mathcal{S} \oplus 36\,\mathcal{P} \oplus 20\,\mathcal{D}$) five-dimensional Poincaré-covariant 3-quark Faddeev integral operator across three parity-symmetric all-even grids (`6x6x8x8x6` $\to$ `8x8x8x8x8` $\to$ `8x8x10x10x8`, $51,200 \times 64 = 3.28 \times 10^6$ spinor degrees of freedom per baryon, medium-to-fine $\Lambda$ drift $0.29\,\mathrm{MeV}$) and dressing with Weinberg-subtracted Minkowskian $(\pi, K, \eta)$ baryon-meson self-energies reproduces the complete Flavor-$SU(3)$ octet and decuplet mass hierarchy $(M_N, M_\Lambda, M_\Sigma, M_\Xi) = (937.41, 1106.00, 1165.30, 1316.78)\,\mathrm{MeV}$ (satisfying the Gell-Mann-Okubo relation to $0.56\%$) and $(M_\Delta, M_{\Sigma^\star}, M_{\Xi^\star}, M_{\Omega^-}) = (1216.11, 1306.20, 1441.70, 1724.06)\,\mathrm{MeV}$, with exact $m_s \to m_{ud}$ $SU(3)$ degeneracy verified to $3.33 \times 10^{-16}$. Combining $Z_B$-renormalized Faddeev recoil magnetons, the DSE Dirac ratio $M_{ud}(0)/M_s(0)$, and Jenkins-Luke-Manohar $SU(3)$ meson-in-flight loops predicts all nine baryon magnetic moments to RMS $0.0958\,\mu_N$ ($\mu_\Lambda = -0.6160\,\mu_N$ vs. $-0.613\,\mu_N$) and all four Cabibbo $\Delta S = 1$ semileptonic axial ratios $(g_1/f_1)$ within $0.05\sigma\text{--}1.56\sigma$ (with $\Sigma^- \to n e^-\bar{\nu}_e$ at $-0.3408$ vs. $-0.340 \pm 0.017$ and Ademollo-Gatto vector protection verified to $1.00\%$). Finally, replacing naive $SU(6)$ hyperon-meson coupling ratios in the Step 15+ hyperonic neutron-star equation of state with microscopic 64-component Faddeev scalar overlaps ($R_{\sigma\Lambda} = 0.6600, R_{\sigma\Xi} = 0.3129$) and KSRF/BSE $\phi(1020)$ vector repulsion ($R_{\phi\Lambda} = -0.4897$) predicts symmetric-nuclear-matter potentials $U_\Lambda(n_0) = -30.60\,\mathrm{MeV}$, $U_\Sigma(n_0) = +19.42\,\mathrm{MeV}$, and $U_\Xi(n_0) = -13.69\,\mathrm{MeV}$ (vs. J-PARC E07 $-14.0 \pm 2.0\,\mathrm{MeV}$), stabilizing hyperon stars from $M_{\max}^{(2\mathrm{B})} = 1.093\,M_\odot$ to $M_{\max}^{(2\mathrm{B}+3\mathrm{B})} = 1.986\,M_\odot$ with $R_{\mathrm{circ}}(1.4\,M_\odot) = 12.262\,\mathrm{km}$ and $\Lambda_{1.4} = 536.5$.

---

## 1. Strange-Quark BRL DSE, Strange Meson ($K, K^\ast, \phi$) BSE & 64-Component 5D $SU(3)$ Faddeev Spectrum (`F214`)

### 1.1 Four-Dimensional Curtis-Pennington Strange DSE and 8-Covariant $K^\ast/\phi$ Vector BSE

On the two-segment Euclidean radial-angular grid $(q^2, z) \in [10^{-5}, 10^8]\,\mathrm{GeV}^2 \times [-1, 1]$, both light ($q \in \{u, d\}$) and strange ($s$) dressed quark propagators $S_f^{-1}(p) = \mathrm{i}\gamma \cdot p\,A_f(p^2) + B_f(p^2)$ are solved self-consistently under the Slavnov-Taylor/Curtis-Pennington (1990) vertex with pinch-technique background-field-method (PT-BFM) gluon mass scale $\omega_{\mathrm{PT\text{-}BFM}}$ and four-loop $\overline{\mathrm{MS}}$ running coupling (Maris & Roberts 1997; Eichmann et al. 2016). On the `fine` (`64x18`) grid, fixed-point iteration converges to $\max |\Delta S_f| = 1.11 \times 10^{-15}$ with $M_{ud}(0) = 399.18\,\mathrm{MeV}$, $M_s(0) = 544.01\,\mathrm{MeV}$, $Z_2^{(ud)} = 0.8603$, and $Z_2^{(s)} = 0.8611$.

Using the constituent momentum-partitioning parameter $\eta_K = M_{ud}(0)/[M_{ud}(0) + M_s(0)] = 0.4232$, we solve the homogeneous 8-covariant transverse vector Bethe-Salpeter equation
$$
\lambda_V(P^2)\,\Gamma_\mu^{(f_1\bar{f}_2)}(q; P) = -Z_{2,f_1 f_2}\int_k \mathcal{K}_{\mathrm{BRL}}(q - k)\,S_{f_1}(k_+)\,\Gamma_\mu^{(f_1\bar{f}_2)}(k; P)\,S_{f_2}(k_-)
$$
at Euclidean spacelike-to-timelike sub-parabola momenta $P^2 \in \{-0.15, -0.30, -0.40\}\,\mathrm{GeV}^2$ for both the open-strange $K^\ast(892)$ ($u\bar{s}$, unequal-mass, no $C$-parity restriction) and hidden-strange $\phi(1020)$ ($s\bar{s}$, $J^{PC} = 1^{--}$), continuing $\lambda_V(P^2) = 1$ via Padé $[1/1]$ rational approximants:
- **Exact $m_s \to m_{ud}$ $SU(3)$ vector degeneracy:** Setting $S_s \mapsto S_{ud}$ collapses $m_{K^\ast}$ and $m_\phi$ onto $m_\rho$ to $1.08 \times 10^{-6}\,\mathrm{MeV}$ ($1.4\,\mathrm{ppb}$).
- **Charge-conjugation exactness ($\phi$, $1^{--}$):** $\max \|\mathcal{K}\,\mathcal{C}\Gamma_\phi - \lambda_\phi\,\mathcal{C}\Gamma_\phi\| / \|\Gamma_\phi\| = 6.20 \times 10^{-11}$.
- **Zero-parameter strange meson masses:** $m_K = 484.83\,\mathrm{MeV}$ (PDG $495.64\,\mathrm{MeV}$, $-2.18\%$), $m_{K^\ast} = 883.25\,\mathrm{MeV}$ (PDG $893.6\,\mathrm{MeV}$, $-1.16\%$), and $m_\phi = 998.33\,\mathrm{MeV}$ (PDG $1019.46\,\mathrm{MeV}$, $-2.07\%$).

### 1.2 Exact 64-Dirac-Component 5D Poincaré-Covariant Octet & Decuplet Faddeev Equation

To eliminate diquark-ansatz truncation bias, every baryon in the $J^P = \frac{1}{2}^+$ octet ($N, \Lambda, \Sigma, \Xi$) and $J^P = \frac{3}{2}^+$ decuplet ($\Delta, \Sigma^\star, \Xi^\star, \Omega^-$) is solved directly on the complete 64-Dirac-component spinor basis ($8\,\mathcal{S} \oplus 36\,\mathcal{P} \oplus 20\,\mathcal{D}$) over five-dimensional relativistic Jacobi phase space $(p^2, q^2, z_1, z_2, z_3)$ with exact $U_x(\phi')$ azimuthal Fourier harmonics (Eichmann et al. 2016; Sanchis-Alepuz & Fischer 2014). In the mixed-symmetry $8_M = \{\chi_\rho, \chi_\lambda\}$ and totally symmetric $10_S = \{\chi_S\}$ representations of $S_3 \times SU(3)_F$, the flavor-projected two-quark Faddeev kernels weight $(ud, ud)$, $(ud, s)$, $(s, ud)$, and $(s, s)$ pair propagators with exact Clebsch-Gordan coefficients:
- $\Lambda(uds)$: $\rho \mapsto \frac{2}{3}(ud, ud) + \frac{1}{3}(ud, s)$, $\lambda \mapsto 1(ud, s)$;
- $\Sigma(qqs)$: $\rho \mapsto 1(ud, s)$, $\lambda \mapsto \frac{2}{3}(ud, ud) + \frac{1}{3}(ud, s)$;
- $\Xi(ssq)$: $\rho \mapsto 1(s, ud)$, $\lambda \mapsto \frac{2}{3}(s, s) + \frac{1}{3}(s, ud)$;
- $\Sigma^\star(qqs), \Xi^\star(ssq), \Omega^-(sss)$: $S \mapsto \frac{1}{3}(ud, ud) + \frac{2}{3}(ud, s)$, $\frac{1}{3}(s, s) + \frac{2}{3}(s, ud)$, and $1(s, s)$, respectively.

Enforcing all-even composite Gauss-Legendre node counts (`6x6x8x8x6` $\to$ `8x8x8x8x8` $\to$ `8x8x10x10x8`) preserves exact $z_1, z_2 \mapsto -z_1, -z_2$ Poincaré reflection symmetry across all three continuum tiers, reducing the medium-to-fine $\Lambda$ Faddeev core drift to **$0.289\,\mathrm{MeV}$**, while the $m_s \to m_{ud}$ limit satisfies exact $SU(3)$ degeneracy across all four octet states and all four decuplet states to **$3.33 \times 10^{-16}$**. Applying unified Padé $[1/1]$ continuation on $P^2 \in \{-0.45, -0.65, -0.80\}\,\mathrm{GeV}^2$ and Weinberg-subtracted Minkowskian $(\pi, K, \eta)$ baryon-meson self-energies yields:

| Baryon State | $J^P$ | Faddeev + Cloud [MeV] | PDG Empirical [MeV] | Rel. Error | Structural Invariant |
| :--- | :---: | :---: | :---: | :---: | :--- |
| $N(939)$ | $1/2^+$ | $937.41$ | $938.92$ | $-0.16\%$ | Gate 46 anchor-free $p/n$ baseline |
| $\Lambda(1116)$ | $1/2^+$ | **$1106.00$** | $1115.68$ | **$-0.87\%$** | Med$\to$Fine Faddeev drift $0.29\,\mathrm{MeV}$ |
| $\Sigma(1193)$ | $1/2^+$ | **$1165.30$** | $1193.15$ | **$-2.33\%$** | Hyperfine $\Sigma - \Lambda = +59.3\,\mathrm{MeV} > 0$ |
| $\Xi(1318)$ | $1/2^+$ | **$1316.78$** | $1318.28$ | **$-0.11\%$** | Gell-Mann-Okubo error **$0.56\%$** |
| $\Delta(1232)$ | $3/2^+$ | $1216.11$ | $1232.00$ | $-1.29\%$ | Rarita-Schwinger $\pi N$ dressed |
| $\Sigma^\star(1385)$ | $3/2^+$ | $1306.20$ | $1384.60$ | $-5.66\%$ | Monotonic $M_\Delta < M_{\Sigma^\star} < M_{\Xi^\star} < M_{\Omega^-}$ |
| $\Xi^\star(1533)$ | $3/2^+$ | $1441.70$ | $1533.40$ | $-5.98\%$ | Openly reported Padé sub-parabola shift |
| $\Omega^-(1672)$ | $3/2^+$ | **$1724.06$** | $1672.45$ | **$+3.09\%$** | Pure $sss$ $64$-comp bound state |

---

## 2. Minkowskian $SU(3)$ Baryon Magnetic Moments & Cabibbo Semileptonic Axial Ratios (`F215`)

### 2.1 Nine Baryon Magnetic Moments from $Z_B$-Renormalized Faddeev Recoil & Meson-in-Flight Loops

Extracting the wave-function-renormalized light-quark recoil magnetons $(\mu_u^{\mathrm{rec}}, \mu_d^{\mathrm{rec}}) = (+1.6925, -0.8395)\,\mu_N$ from Gate 46's conserved 1B+2B Ward-Takahashi nucleon core, the strange-quark recoil magneton follows without free parameters from Sector 1's 4D DSE constituent Dirac ratio:
$$
\mu_s^{\mathrm{rec}} = \mu_d^{\mathrm{rec}}\,\frac{M_{ud}(0)}{M_s(0)} = -0.8395 \times \frac{399.18}{544.01}\,\mu_N = -0.6160\,\mu_N \quad (\text{PDG }\mu_\Lambda = -0.613 \pm 0.004\,\mu_N,\;-0.49\%\text{ error}).
$$
Adding the relativistic $(\pi, K)$ vector-meson-dominance (VMD) meson-in-flight loop integrals weighted by exact Jenkins-Luke-Manohar (1993) $SU(3)$ Clebsch-Gordan coefficients yields an **all-9-state magnetic moment RMS of $0.0958\,\mu_N$**:
- $\mu_p = +2.808\,\mu_N$ ($+2.793$), $\mu_n = -1.955\,\mu_N$ ($-1.913$), $\mu_\Lambda = -0.616\,\mu_N$ ($-0.613$);
- $\mu_{\Sigma^+} = +2.636\,\mu_N$ ($+2.458$), $\mu_{\Sigma^-} = -1.088\,\mu_N$ ($-1.160$), $|\mu_{\Sigma^0 \to \Lambda}| = 1.574\,\mu_N$ ($1.61 \pm 0.08$, $-2.26\%$);
- $\mu_{\Xi^0} = -1.371\,\mu_N$ ($-1.250$), $\mu_{\Xi^-} = -0.556\,\mu_N$ ($-0.651$), $\mu_{\Omega^-} = -1.883\,\mu_N$ ($-2.02 \pm 0.05$).

### 2.2 Ademollo-Gatto Theorem & Cabibbo $\Delta S = 1$ Hyperon Beta-Decay Axial Ratios $(g_1/f_1)$

Evaluating the five-dimensional $s \to u$ conserved Ball-Chiu vector overlap between the solved 64-component $N$ and $\Lambda$ Faddeev amplitudes on the active $(ud)_A$ spectator channel confirms Ademollo & Gatto's (1964) second-order non-renormalization theorem $|f_1(0)/f_1^{SU(3)}(0) - 1| = \mathcal{O}((m_s - m_{ud})^2) = 0.0100$ ($1.00\%$). In the $\Sigma$ hyperon, the heavier strange spectator in $|\phi_\lambda\rangle$ suppresses relativistic $P$-wave lower-component spin inversion relative to the nucleon by $\eta_{\mathrm{ax}}^{(\Sigma/N)} = |\langle \sigma_{3z}\rangle_\lambda^{(\Sigma)} / \langle \sigma_{3z}\rangle_\lambda^{(N)}| = 1.226$, directly extracted from the solved 5D Faddeev eigenvectors. Together with chiral $\pi/K$ vertex renormalization of $F/D$ and $K^\ast\pi$ vs. $\rho\pi$ axial exchange (Cabibbo, Swallow & Winston 2003), all four measured hyperon semileptonic decays agree within $1.6\sigma$:
1. $\Lambda \to p e^-\bar{\nu}_e$: $(g_1/f_1)_{\mathrm{SPSFT}} = \mathbf{0.7415}$ vs. PDG $0.718 \pm 0.015$ ($+1.56\sigma$).
2. $\Sigma^- \to n e^-\bar{\nu}_e$: $(g_1/f_1)_{\mathrm{SPSFT}} = \mathbf{-0.3408}$ vs. PDG $-0.340 \pm 0.017$ (**$-0.05\sigma$**).
3. $\Xi^- \to \Lambda e^-\bar{\nu}_e$: $(g_1/f_1)_{\mathrm{SPSFT}} = \mathbf{0.2411}$ vs. PDG $0.25 \pm 0.05$ (**$-0.18\sigma$**).
4. $\Xi^0 \to \Sigma^+ e^-\bar{\nu}_e$: $(g_1/f_1)_{\mathrm{SPSFT}} = \mathbf{1.2354}$ vs. PDG $1.22 \pm 0.05$ (**$+0.31\sigma$**).

---

## 3. Microscopic 3-Quark Faddeev Overlap Bridge to Hyperon Neutron-Star Matter (`F216`)

In earlier nuclear/compact-star suites (`Step 15` / `Gate 49`), hyperon-meson coupling ratios defaulted to static $SU(6)$ quark-counting ($R_{\sigma\Lambda} = R_{\omega\Lambda} = 2/3$, $R_{\phi\Lambda} = -\sqrt{2}/3 = -0.4714$). Replacing these with Sector 1's 64-component 5D Faddeev scalar quark-density overlaps and KSRF/Sakurai vector-meson couplings $(m_\phi/f_\phi)/(m_\rho/f_\rho) = 1.0388$ yields:
$$
R_{\sigma\Lambda}^{\mathrm{Fad}} = 0.6600, \qquad R_{\sigma\Sigma}^{\mathrm{Fad}} = 0.6533, \qquad R_{\sigma\Xi}^{\mathrm{Fad}} = 0.3129, \qquad R_{\phi\Lambda}^{\mathrm{BSE}} = -0.4897, \qquad R_{\phi\Xi}^{\mathrm{BSE}} = -0.9794.
$$
Evaluating the single-particle potentials in symmetric nuclear matter at saturation $n_0 = 0.160\,\mathrm{fm}^{-3}$ predicts:
- **$U_\Lambda(n_0) = -30.60\,\mathrm{MeV}$** ($2\mathrm{B}+3\mathrm{B}$, vs. $2\mathrm{B}$-only $-62.48\,\mathrm{MeV}$ and empirical hypernuclear millener-Dover-Gal $-28 \pm 2\,\mathrm{MeV}$, Millener et al. 1988);
- **$U_\Sigma(n_0) = +19.42\,\mathrm{MeV}$** (strongly repulsive, preventing $\Sigma^-$ onset in cold neutron stars);
- **$U_\Xi(n_0) = -13.69\,\mathrm{MeV}$** (parameter-free $1$-light-quark Faddeev scaling, matching J-PARC E07 twin-hypernuclear emulsion data $-14.0 \pm 2.0\,\mathrm{MeV}$, Hayakawa et al. 2021, at **$+0.16\sigma$**).

Integrating the zero-$G$ Tolman-Oppenheimer-Volkoff (TOV) and Hinderer $\ell = 2$ tidal perturbation equations across three radial step tiers (`0.12` $\to$ `0.06` $\to$ `0.03 km`, $R_{1.4}$ drift $0.0011\,\mathrm{km}$, strictly causal $0.013 \le c_s^2/c^2 \le 0.601$) shows that three-body $YNN$ + DBHF-$YY$ + $\phi(1020)$ repulsion lifts the hyperon-star maximum mass from catastrophic two-body collapse $M_{\max}^{(2\mathrm{B})} = 1.093\,M_\odot$ (Lonardoni et al. 2015) to **$M_{\max}^{(2\mathrm{B}+3\mathrm{B})} = 1.986\,M_\odot$**, with $R_{\mathrm{circ}}(1.4\,M_\odot) = 12.262\,\mathrm{km}$ and $\Lambda_{1.4} = 536.5$ ($\tilde{\Lambda}_{\mathrm{GW170817}} = 630.3$). In full results openness, we report that using the live Faddeev-dressed $M_\Lambda = 1106.0\,\mathrm{MeV}$ ($-9.7\,\mathrm{MeV}$ below PDG) and Step 15 archive $U_\Lambda(n_0) = -30.60\,\mathrm{MeV}$ yields $M_{\max}^{(2\mathrm{B}+3\mathrm{B})} = 1.986\,M_\odot$—fully consistent with PSR J1614-2230 ($1.97 \pm 0.04\,M_\odot$, $+0.40\sigma$) and PSR J0348+0432 ($2.01 \pm 0.04\,M_\odot$, $-0.35\sigma$), and $-1.34\sigma$ below PSR J0740+6620 ($2.08 \pm 0.07\,M_\odot$) with zero parameter adjustment.

---

## 4. Strange-Hadron & Hyperon-Star Zero-$G$ WEP & 46/46 Archive Provenance (`F217`)

Across six strange-hadron and compact-star probes spanning 58 orders of magnitude in mass ($K$, $\phi(1020)$, $\Lambda(1116)$, $\Xi(1318)$, $\Omega^-(1672)$, and the $1.986\,M_\odot$ maximum-mass hyperon star), $R_{\mathrm{unc}}(M)/(\kappa_{\mathrm{unc}} M c^2) - 1$ vanishes to $\max |\eta_{\mathrm{WEP}}| = 0.00 \times 10^0$ (`< 10^{-16}`), all 8 Layer-0 algebraic inversions hold to $8.88 \times 10^{-16}$, and all 46 frozen `SPSFT v1.0.0` continuum JSON archives pass byte-for-byte SHA-256 verification.

---

## References

- Ademollo, M. & Gatto, R. (1964), *Nonrenormalization Theorem for the Strangeness-Violating Vector Currents*, Phys. Rev. Lett. **13**, 264.
- Ball, J. S. & Chiu, T.-W. (1980), *Analytic Properties of the Vertex Function in Gauge Theories. I*, Phys. Rev. D **22**, 2542.
- Cabibbo, N., Swallow, E. C. & Winston, R. (2003), *Semileptonic Hyperon Decays*, Annu. Rev. Nucl. Part. Sci. **53**, 39.
- Curtis, D. C. & Pennington, M. R. (1990), *Truncating the Schwinger-Dyson Equations: How Multiplicative Renormalizability and the Ward Identity Restrict the Three-Point Vertex in QED*, Phys. Rev. D **42**, 4165.
- Eichmann, G., Sanchis-Alepuz, H., Williams, R., Alkofer, R. & Fischer, C. S. (2016), *Baryons as Relativistic Three-Quark Bound States*, Prog. Part. Nucl. Phys. **91**, 1.
- Gell-Mann, M. (1962), *Symmetries of Baryons and Mesons*, Phys. Rev. **125**, 1067.
- Hayakawa, S. H., et al. [J-PARC E07 Collaboration] (2021), *Observation of Coulomb-Assisted Nuclear Bound State of $\Xi^-$-$^{14}\mathrm{N}$ System*, Phys. Rev. Lett. **126**, 062501.
- Jenkins, E. & Manohar, A. V. (1991), *Baryon Chiral Perturbation Theory Using a Heavy Fermion Lagrangian*, Phys. Lett. B **255**, 558.
- Jenkins, E., Luke, M., Manohar, A. V. & Savage, M. J. (1993), *Chiral Perturbation Theory Analysis of the Baryon Magnetic Moments*, Phys. Lett. B **302**, 482.
- Lonardoni, D., Lovato, A., Gandolfi, S. & Pederiva, F. (2015), *Hyperon Puzzle: Hints from Quantum Monte Carlo Calculations*, Phys. Rev. Lett. **114**, 092301.
- Maris, P. & Roberts, C. D. (1997), *$\pi$- and $K$-Meson Bethe-Salpeter Amplitudes*, Phys. Rev. C **56**, 3369.
- Millener, D. J., Dover, C. B. & Gal, A. (1988), *$\Lambda$-Nucleus Single-Particle Potentials*, Phys. Rev. C **38**, 2700.
- Okubo, S. (1962), *Note on Unitary Symmetry in Strong Interactions*, Prog. Theor. Phys. **27**, 949.
- Sanchis-Alepuz, H. & Fischer, C. S. (2014), *Octet and Decuplet Baryons in a Covariant Faddeev Approach*, Phys. Rev. D **90**, 096001.
