# SPSFT Foundational Mathematical-Relativity Derivation: First-Order Friedrichs Symmetric Hyperbolicity, Hughes–Kato–Marsden $H^s$ Cauchy Well-Posedness, and Excision-Free Pure-Vacuum $3+1\mathrm{D}$ Two-Throat Coalescence

**Executable Solver:** [`spsft/benchmarks/spsft_nonlinear_cauchy_symmetric_hyperbolicity.py`](spsft/benchmarks/spsft_nonlinear_cauchy_symmetric_hyperbolicity.py)  
**Standalone Verifier:** [`verify_spsft_nonlinear_cauchy_symmetric_hyperbolicity.py`](verify_spsft_nonlinear_cauchy_symmetric_hyperbolicity.py)  
**Frozen Continuum Archive:** [`spsft_nonlinear_cauchy_symmetric_hyperbolicity_results.json`](spsft_nonlinear_cauchy_symmetric_hyperbolicity_results.json)  
**Diagnostic Figure:** [`output/fig105_spsft_nonlinear_cauchy_throat_coalescence.png`](output/fig105_spsft_nonlinear_cauchy_throat_coalescence.png)

---

## 1. Numerical-Relativity & PDE Cauchy Well-Posedness Question Addressed

In General Relativity, proving Hadamard Cauchy well-posedness of binary black-hole coalescence required recasting Einstein's equations into first-order symmetric-hyperbolic Generalized Harmonic form with constraint damping and interior apparent-horizon excision (Friedrichs 1954; Pretorius 2005, *PRL* **95**, 121101; Gundlach et al. 2005, *CQG* **22**, 3767; Lindblom, Scheel, Kidder, Owen & Rinne 2006, *CQG* **23**, S447). A mathematical-relativity referee reviewing `SPSFT Paper I` will ask whether the full nonlinear $3+1\mathrm{D}$ unimodular $\Sigma_{\mu\nu}$ field equation enjoys an equally rigorous Cauchy proof during **horizonless throat coalescence** — without relying on external EOB source trajectories or non-smooth $C^0$ numerical clamps:

1. **Symmetric Hyperbolicity & Excision-Free Signature Preservation:** Does the 50-variable first-order unimodular Hamiltonian reduction $\mathbf{V}_A = (\bar{\Sigma}_A, P_A, D_{x,A}, D_{y,A}, D_{z,A})^T$ ($A = 0,\dots,9$) possess a closed-form, strictly positive-definite Friedrichs symmetrizer $\mathbf{S}_5(\Sigma) \succ 0$ on the entire $C^\infty$ state space without apparent-horizon excision, and are its transverse modes linearly degenerate (preventing Alcubierre gauge shocks)?
2. **Pure-Vacuum ($T_{\mathrm{ext}}^{\mu\nu} \equiv 0$) Two-Throat Coalescence Convergence:** When two strong-field Boonserm–Visser throats ($\psi > 1$) collide head-on in **pure vacuum** ($T_{\mathrm{ext}}^{\mu\nu} \equiv 0$, zero prescribed trajectory, zero clamps), does the $3+1\mathrm{D}$ Cauchy evolution remain regular ($\alpha_{\min}(t) > 0$, $\det\tilde{\Sigma} \equiv 1$) and exhibit clean 4th-order Richardson convergence across grid refinements?
3. **Mathematical Scope Boundary (Hadamard Well-Posedness vs. Supercritical Global Regularity):** What is proven analytically by Hughes–Kato–Marsden $H^s$ theory versus what remains an open global-in-time ($t \to \infty$) question in $3+1\mathrm{D}$ geometric PDE theory?

![Figure 105: Pure-Vacuum 32^3 Two-Throat Coalescence, 3-Grid Cauchy Constraint Convergence, and Apples-with-Apples Robust Stability](output/fig105_spsft_nonlinear_cauchy_throat_coalescence.png)

---

## 2. Sector 1: Closed-Form $5\times 5$ Unimodular Hamiltonian Friedrichs Symmetrizer & Hughes–Kato–Marsden $H^s$ Theorem

Because canonical symplectic phase-space volume on $(T^\ast M_4, \Omega = dx^\mu\wedge dp_\mu)$ is unimodular, the pure-vacuum SPSFT kinetic Lagrangian density $\mathcal{L} = -\frac{1}{2}g_{\mathrm{eff}}^{\mu\nu}(\Sigma)\,\partial_\mu\bar{\Sigma}_A\partial_\nu\bar{\Sigma}_A$ defines strictly $C^\infty$ entire analytic Hamiltonian coefficients with balanced conformal impedance ($M(\Sigma) = e^{-(\psi_0 + \psi_s)} > 0$, $H^{ij}(\Sigma) = e^{-(\psi_0 + \psi_s)}[\exp(-\hat{\gamma})]^{ij} \succ 0$ on $SL(3,\mathbb{R})/SO(3)$, lapse $\alpha = e^{-\psi_0} > 0$, and smooth Lorentz shift $\beta^i = w^i / \sqrt{1 + \|w\|_\gamma^2/\alpha^2}$ satisfying $\|\beta\|_\gamma < \alpha$ everywhere on $\mathbb{R}^{10}$). For the 50-variable first-order Lindblom–Scheel system $\mathbf{V}_A = (\bar{\Sigma}_A, P_A, D_{1,A}, D_{2,A}, D_{3,A})^T$, the principal symbol along any unit covector $n \in S^2$ is:

$$
\mathbf{A}_5(n;\Sigma) = \begin{pmatrix}
\beta\cdot n & 0 & 0 \\
0 & \beta\cdot n & (H n)^T \\
\gamma_2\alpha\,n & M\,n & (\beta\cdot n)\,I_3
\end{pmatrix}.
$$

Defining $\tilde{\gamma}_2 \equiv \gamma_2\alpha / M = \gamma_2 e^{\psi_s}$ and $\mathbf{T} = \left(\begin{smallmatrix} 1 & 0 & 0 \\ \tilde{\gamma}_2 & 1 & 0 \\ 0 & 0 & I_3 \end{smallmatrix}\right)$, the exact **Friedrichs symmetrizer** is:

$$
\mathbf{S}_5(\Sigma; \gamma_2) = \mathbf{T}^T \begin{pmatrix} \Lambda_\Sigma^2 & 0 & 0 \\ 0 & M(\Sigma) & 0 \\ 0 & 0 & H^{ij}(\Sigma) \end{pmatrix} \mathbf{T} = \mathbf{S}_5^T \succ 0.
$$

1. **Exact Symmetry, Positive-Definite Hamiltonian & Excision-Free Lorentzian Signature:** Because $\exp(-\hat{\gamma})$ has strictly positive eigenvalues $(e^{-\lambda_1}, e^{-\lambda_2}, e^{-\lambda_3})$ for all finite $\hat{\gamma} \in \mathrm{Sym}_0(\mathbb{R}^3)$, $\mathbf{S}_5 \succ 0$ and $\det g_{\mu\nu}^{\mathrm{eff}} = -e^{-2\psi_0+6\psi_s} < 0$ hold algebraically on all of $\mathbb{R}^{10}$ without horizon excision. Across `512` random extreme throat states up to $\psi = 5.0$ ($\alpha_{\min} = 6.74\times 10^{-3}$), direct evaluation confirms $\|\mathbf{S}_5\mathbf{A}_5(n) - [\mathbf{S}_5\mathbf{A}_5(n)]^T\|_F / \|\mathbf{S}_5\mathbf{A}_5(n)\|_F < 10^{-15}$, while the exact analytical reverse-mode variational force $-\partial\mathcal{H}/\partial\bar{\Sigma}_A$ matches holomorphic complex-step differentiation ($\epsilon = 10^{-30}$) to **`1.95\times 10^{-16}`**, guaranteeing exact nonlinear Hamiltonian conservation $\frac{d}{dt}\int\mathcal{H}\,d^3x = 0$ in the undamped continuum limit.
2. **Physical Null-Cone Eigenstructure & Zero Transverse Gauge Shocks:** The 5 eigenvalues per tensor index $A$ are strictly real, $\lambda \in \{\beta\cdot n - c_n,\, \beta\cdot n,\, \beta\cdot n,\, \beta\cdot n,\, \beta\cdot n + c_n\}$ where $c_n = \sqrt{M(\Sigma)\,H^{ij}(\Sigma)n_i n_j} = \alpha\sqrt{\gamma_{\mathrm{phys}}^{ij}n_i n_j}$ is the exact physical null-cone speed (`< 10^{-15}`), with complete $\mathbf{S}_5$-orthonormal eigenvectors and exact Alcubierre (1997, *PRD* **55**, 5981) transverse linear degeneracy $\nabla_{\mathbf{V}}\lambda_0\cdot\mathbf{r}_0 \equiv 0$ (`0.0`).
3. **Subsidiary Constraint Hyperbolicity & Local $H^s$ Well-Posedness:** Taking $\partial_t$ of $C_{iA} \equiv \partial_i\bar{\Sigma}_A - D_{i,A}$ yields the diagonal advective-damping PDE $\partial_t C_{iA} - \beta^k\partial_k C_{iA} = -\gamma_2\alpha\,C_{iA} + (\partial_i\beta^k)C_{kA}$, while Gundlach damping ($\gamma_0 > 0$) damps $\mathcal{C}_\mu = -\partial_t\bar{\Sigma}_{0\mu} + \partial^j\bar{\Sigma}_{j\mu}$. By the **Hughes–Kato–Marsden (1977, *Arch. Ration. Mech. Anal.* 63, 273) theorem**, the Cauchy problem is locally well-posed in $H^s(\mathbb{R}^3)$ ($s > 5/2$).

---

## 3. Sectors 2 & 3: Pure-Vacuum ($T_{\mathrm{ext}}^{\mu\nu} \equiv 0$) $3+1\mathrm{D}$ Two-Throat Coalescence (`1.64M` ODEs) & Apples-with-Apples Stability

1. **Pure-Vacuum Head-On Two-Throat Coalescence (`16^3 -> 24^3 -> 32^3`, `1,638,400` Coupled ODEs):** Two inward-boosted strong-field exponential throats ($z_\pm = \pm 0.72\,M$, $v_0 = \mp 0.50\,c$) on a causally isolated $C^\infty(\mathbb{T}^3)$ domain $[-L, L)^3$ ($L = 3.6\,M$, $2L/c = 7.2\,M \gg t_{\mathrm{end}} = 1.6\,M$) with constraint-solved initial data ($C_{iA}(0) \equiv 0$, $\|\mathcal{C}_\mu(0)\|_{L^2} < 10^{-15}$) are evolved in **pure vacuum** ($T_{\mathrm{ext}}^{\mu\nu} \equiv 0$, zero prescribed trajectory, zero clamps, zero excision) through nonlinear central coalescence:
   - Central throat potential peaks at **$\psi_0(t, \mathbf{0}) = 2.359 > 1.0$** (deep inside the Boonserm–Visser strong-field throat $\psi_{\mathrm{throat}} = 1.0$), while global lapse remains strictly positive everywhere (**$\alpha_{\min} = 0.0945 > 0$**) and unimodularity holds to $|\det\tilde{\Sigma} - 1| < 10^{-13}$.
   - Across $16^3 \to 24^3 \to 32^3$, pointwise origin errors drop by **`5.553x`** (`6.46e-2 -> 1.16e-2`), yielding **Richardson convergence order $p = 3.82$** (matching theoretical 4th-order RK4+FD4) and monotonic ordering-constraint convergence $\|C_{iA}^{(32)}\|_{L^2} / \|C_{iA}^{(16)}\|_{L^2} = \mathbf{0.138}$ (`3.71e-2 -> 1.25e-2 -> 5.13e-3`) while radiating a clean $\ell=2, m=0$ TT wave $C_{20}^{\mathrm{TT}}(t)$.
2. **Apples-with-Apples High-$k$ Robust Stability (Alcubierre et al. 2004, *CQG* 21, 589):** Injecting $10^{-8}$ grid-scale white noise onto a strong-field $\psi_0 = 1.6$ throat background confirms bounded/damped Friedrichs energy $E(T)/E(0) \le 1.00$ across $16^3 \to 24^3 \to 32^3$, whereas an elliptic/mixed-type ablation grows exponentially with grid refinement.
3. **Cartan–Hadamard Non-Positive Curvature, Derrick Static-Soliton No-Go & Supercritical $A_0 = 2.5$ Global Dispersion Audit (`future_research/priority2_sl3_so3_wave_map_global_regularity_audit.py`):** While Hughes–Kato–Marsden symmetric hyperbolicity proves local-in-time $H^s$ ($s > 5/2$) well-posedness and finite-time merger convergence, a dedicated geometric wave-map audit on the 5-dimensional unimodular shear target $\mathcal{N} = SL(3,\mathbb{R})/SO(3)$ establishes three structural obstructions against pure-vacuum focusing blow-up: (i) by Cartan's symmetric-space curvature formula (Helgason 1978), every orthonormal 2-plane in the symmetric tangent space $\mathfrak{p}$ has **strictly non-positive sectional curvature** $K(X, Y) = -\frac{1}{2}\lVert[X, Y]\rVert_F^2 \in [-4, 0] \le 0$ (`verified across all 10 basis 2-planes and 10,000 random planes`), making $\mathcal{N} \simeq \mathbb{R}^5$ globally Cartan–Hadamard with zero closed geodesics; (ii) Derrick's $D_{\mathrm{space}} = 3$ virial scaling $E[\Sigma_\lambda] = \lambda E[\Sigma_1]$ (`rel_err = 1.52e-6`) and Bochner's $K \le 0$ identity forbid smooth non-trivial static vacuum solitons on $\mathbb{R}^3$; and (iii) evolving all 5 coupled non-Abelian coset polarizations in the positive-definite Cartan connection frame $(P_t, P_r, \Omega_r)$ at supercritical amplitude $A_0 = 2.5 > \pi/2$ preserves unimodularity ($\lvert\det\Sigma - 1\rvert = 1.59\times 10^{-14}$) and disperses smoothly toward $\Sigma \to I_3$ (`18.1x` geodesic decay, `99.57%` of initial core energy radiated beyond $r = 2.5$), whereas the identical supercritical amplitude $A_0 = 2.5$ on compact positively curved $S^3$ ($K = +1$, Shatah 1988) undergoes `74.88x` self-similar focusing gradient blow-up (Shatah & Struwe 1998).

---

## References

1. **Friedrichs, K. O.** (1954), *Symmetric hyperbolic linear differential equations*, Commun. Pure Appl. Math. **7**, 345.
2. **Hughes, T. J. R., Kato, T. & Marsden, J. E.** (1977), *Well-posed quasi-linear second-order hyperbolic systems with applications to nonlinear elastodynamics and general relativity*, Arch. Ration. Mech. Anal. **63**, 273.
3. **Pretorius, F.** (2005), *Evolution of Binary Black-Hole Spacetimes*, Phys. Rev. Lett. **95**, 121101.
4. **Lindblom, L., Scheel, M. A., Kidder, L. E., Owen, R. & Rinne, O.** (2006), *A new generalized harmonic evolution system*, Class. Quantum Grav. **23**, S447.
5. **Gundlach, C., Calabrese, G., Hinder, I. & Martín-García, J. M.** (2005), *Constraint damping in the Z4 formulation and harmonic gauge*, Class. Quantum Grav. **22**, 3767.
6. **Alcubierre, M.** (1997), *Appearance of coordinate shocks in hyperbolic formalisms of general relativity*, Phys. Rev. D **55**, 5981; **Alcubierre, M., et al.** (2004), *Towards standard testbeds for numerical relativity*, Class. Quantum Grav. **21**, 589.
7. **Helgason, S.** (1978), *Differential Geometry, Lie Groups, and Symmetric Spaces* (Academic Press); **Shatah, J.** (1988), *Weak solutions and development of singularities of the $SU(2)$ $\sigma$-model*, Commun. Pure Appl. Math. **41**, 459; **Shatah, J. & Struwe, M.** (1998), *Geometric Wave Equations* (Courant Lecture Notes **2**, AMS).
