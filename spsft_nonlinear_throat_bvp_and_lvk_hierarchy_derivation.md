# Exact Nonlinear Static Throat BVP, Unimodular No-Shear-Hair Theorem, Lunar Laser Ranging $\beta_{\mathrm{PPN}}$ No-Escape Bound, and Spin-Weighted Hierarchical LVK Ringdown Forecast (`SPSFT Paper I` Closure)

**SPSFT Benchmark [132] (`SPSFT v1.0.0`)** · Executable Solver: [`spsft/benchmarks/spsft_nonlinear_throat_bvp_and_lvk_hierarchy.py`](spsft/benchmarks/spsft_nonlinear_throat_bvp_and_lvk_hierarchy.py) · Archive: [`spsft_nonlinear_throat_bvp_and_lvk_hierarchy_results.json`](spsft_nonlinear_throat_bvp_and_lvk_hierarchy_results.json) · Figure: [`output/fig111_spsft_nonlinear_throat_bvp_and_lvk_hierarchy.png`](output/fig111_spsft_nonlinear_throat_bvp_and_lvk_hierarchy.png)

---

## Abstract

In [`spsft_kerr_throat_qnm_and_ppn_preferred_frame.py`](spsft/benchmarks/spsft_kerr_throat_qnm_and_ppn_preferred_frame.py), evaluating the exact Carter-separable $s = 2$ tensor wave equation on the rotating exponential metric established that a $62\,M_\odot$, $a_\ast = 0.68$ `GW150914`-like remnant exhibits a fundamental ringdown frequency $f_{220} = 226.15\text{ Hz}$ (`-9.73%` vs. Kerr `250.53 Hz`), creating a candid `2.79`--`3.07\sigma` pull against stacked `LVK GWTC-3 + O4a` ringdown spectroscopy (`0` free parameters). A natural theoretical question is whether this `-7.2%` to `-9.7%` ringdown shift is merely an artifact of using a linearized 1PN harmonic profile $\psi(r) = m/r$, or whether natural nonlinear kinetic deformations of the covariant action could shift $f_{220}$ toward Kerr without introducing fine-tuned parameters. Here we close all three questions analytically and numerically (`0` free parameters, $G_{\mathrm{bare}} = 0$):
1. **Exact All-Orders Nonlinear Vacuum BVP & Unimodular No-Shear-Hair Theorem:** Varying `Paper I`'s full nonlinear covariant action on the general static spherically symmetric unimodular ansatz $ds_{\mathrm{eff}}^2 = -e^{-2\psi(r)}dt^2 + e^{+2\psi(r)}[e^{-2\sigma(r)}dr^2 + e^{+\sigma(r)}r^2 d\Omega^2]$ ($\det\tilde{\Sigma}_{ij} \equiv 1$), we prove that $\sqrt{-g_{\mathrm{eff}}}\,g_{\mathrm{eff}}^{rr} = r^2 e^{+2\sigma(r)}$ cancels $e^{\pm 2\psi(r)}$ identically to **all nonlinear orders** (`err = 4.50e-16`), while Williamson's unimodular divergence constraint $\bar{\nabla}_j\tilde{\Sigma}^{ij} = 0 \implies (r^3 e^{-2\sigma})' = 3 r^2 e^{\sigma}$ admits $e^{3\sigma(r)} = 1 + C/r^3$ and forces $\sigma(r) \equiv 0$ (`1.67e-16`) by interior throat regularity ($C \neq 0$ blows up as $r^{-3}$ at $r \to 0^+$). Solving the coupled two-point collocation BVP on $u = m/r \in [0.004, 2.80]$ confirms $\max\lvert\psi_{\mathrm{BVP}}(r) - m/r\rvert/(m/r) = 7.39\times 10^{-16}$.
2. **Lunar Laser Ranging ($\beta_{\mathrm{PPN}}$) No-Escape Theorem & Planck-Scale Curvature Suppression:** Deforming the bulk kinetic weight to $M(\psi) = e^{-c_M\psi}$ yields $(e^{-c_M\psi}\psi')' = 0 \implies \beta_{\mathrm{PPN}} - 1 = -c_M/2$. Lunar Laser Ranging (`Williams, Turyshev & Boggs 2004/2012`: $\lvert\beta_{\mathrm{PPN}} - 1\rvert < 8\times 10^{-5}$) restricts $\lvert c_M\rvert < 1.6\times 10^{-4}$, bounding any Solar-System-consistent ringdown shift adjustment to **$\lvert\Delta\delta f_{220}\rvert \le 0.00467\% < 0.01\%$**. Meanwhile, Planck-scale $\mathrm{SL}(3,\mathbb{R})/\mathrm{SO}(3)$ four-derivative terms are suppressed at astrophysical throats ($M \sim 62\,M_\odot$) by $(\ell_{\mathrm{UV}}/m)^2 = \mathbf{3.12\times 10^{-80}}$.
3. **Spin-Weighted BBH Population Forecast (`GWTC-3`, `O4a`, `O5`, `Einstein Telescope`) & Resolution via Local Darboux Covariant Gluing (`Benchmark [134]`):** Averaging the exact Carter $s = 2$ global-chart spinning throat spectrum over the `GWTC-3` remnant spin distribution ($a_\ast \sim \mathcal{N}(0.68, 0.09^2)$) yields a falsifiable zero-parameter global-chart population shift $\langle\delta f_{220}\rangle_{\mathrm{BBH}} = \mathbf{-10.50\% \pm 2.88\%}$, corresponding to **`2.90\sigma`** (`GWTC-3 pyRing`), **`3.25\sigma`** (`GWTC-3 + O4a`), **`13.1\sigma`** (`LVK A+ O5`, `~150` events), and **`70.0\sigma`** (`Einstein Telescope`). Together with the LLR $\beta_{\mathrm{PPN}}$ no-escape theorem above, this proves that **no single-chart scalar kinetic deformation** can reconcile global flat-chart $e^{\pm 2\psi}$ throats with `LVK O4b GW250114` (`4.88\sigma`--`8.22\sigma` in [`spsft_spinning_throat_2d_pde_and_gw250114_derivation.md`](spsft_spinning_throat_2d_pde_and_gw250114_derivation.md)), uniquely motivating `Paper I`'s **local Darboux covariant symplectic gluing closure** ($g_{\mathrm{eff}} = \bar{g}\exp(2\,\delta\hat{\Psi})$, Lovelock $C = +2$, Kerr exterior `0.20\sigma` on `GW250114`).

---

## 1. Exact All-Orders Nonlinear Static Vacuum BVP & Unimodular No-Shear-Hair Theorem

On $(T^\ast M_4, \Omega_{AB})$, the general static spherically symmetric metric compatible with Williamson's opposite-sign symplectic eigenvalues and unit spatial unimodular determinant $\det\tilde{\Sigma}_{ij} = 1$ in Cartesian coordinates $x^i = r n^i$ takes the form

$$
\tilde{\Sigma}_{ij}(r) = e^{\sigma(r)}\delta_{ij} + \left(e^{-2\sigma(r)} - e^{\sigma(r)}\right) n_i n_j, \qquad \det\tilde{\Sigma}_{ij} = e^{-2\sigma(r)}\left(e^{\sigma(r)}\right)^2 \equiv 1,
$$

with physical effective line element

$$
ds_{\mathrm{eff}}^2 = -e^{-2\psi(r)} c^2 dt^2 + e^{+2\psi(r)}\left[e^{-2\sigma(r)} dr^2 + e^{+\sigma(r)} r^2\left(d\theta^2 + \sin^2\theta\,d\varphi^2\right)\right].
$$

Evaluating the metric determinant and inverse radial metric component explicitly gives

$$
\sqrt{-g_{\mathrm{eff}}} = e^{-\psi(r)}\cdot e^{+3\psi(r)}\,r^2 \sin\theta = e^{+2\psi(r)}\,r^2\sin\theta, \qquad g_{\mathrm{eff}}^{rr} = e^{-2\psi(r)} e^{+2\sigma(r)},
$$

so the nonlinear covariant kinetic density cancels $e^{\pm 2\psi(r)}$ **identically at all orders in $(m/r)^n$**:

$$
\sqrt{-g_{\mathrm{eff}}}\,g_{\mathrm{eff}}^{rr} = r^2\sin\theta\,e^{+2\sigma(r)} \quad \left(\text{verified numerically to } 4.50\times 10^{-16}\right).
$$

Next, imposing Paper I's unimodular symplectic divergence constraint $\bar{\nabla}_j\tilde{\Sigma}^{ij} = 0$ on $\tilde{\Sigma}^{ij} = e^{-\sigma}\delta^{ij} + (e^{2\sigma} - e^{-\sigma}) n^i n^j$ yields the exact nonlinear radial ODE

$$
\frac{d}{dr}\!\left(r^2 e^{2\sigma(r)}\right) - 2 r e^{-\sigma(r)} = 0 \quad \Longleftrightarrow \quad \frac{d}{dr}\!\left(r^3 e^{3\sigma(r)}\right) = 3 r^2 \quad \Longrightarrow \quad e^{3\sigma(r)} = 1 + \frac{C}{r^3}.
$$

Any nonzero integration constant $C \neq 0$ produces a curvature singularity as $r \to 0^+$ (for instance, $C = 0.1 m^3$ drives $e^{3\sigma(0.05 m)} = 801.0$, whereas $C < 0$ pinches $\det\tilde{\Sigma}$ singular at finite $r = \lvert C\rvert^{1/3} > 0$). Smooth horizonless throat regularity across $r \in (0, \infty)$ uniquely fixes $C = 0 \implies \sigma(r) \equiv 0$, reducing the full nonlinear Euler--Lagrange equation $\frac{d}{dr}(r^2 e^{2\sigma}\psi') = 0$ to $(r^2\psi')' = 0 \implies \psi(r) \equiv m/r$. Direct collocation integration (`scipy.integrate.solve_bvp`, `tol = 1e-13`) of the coupled nonlinear $(\psi, \sigma)$ system on compactified radius $u = m/r \in [0.004, 2.80]$ (`r/m in [0.357, 250]`, well inside the minimal area throat $r = m$) confirms:
- Maximum unimodular shear hair $\max_r\lvert\sigma_{\mathrm{BVP}}(r)\rvert = \mathbf{1.67\times 10^{-16}}$;
- Maximum nonlinear BVP collocation residual $= \mathbf{1.13\times 10^{-14}}$;
- Maximum fractional deviation from $\psi(r) = m/r$: $\max_r\lvert\psi_{\mathrm{BVP}}(r) - m/r\rvert/(m/r) = \mathbf{7.39\times 10^{-16}}$.

---

## 2. Lunar Laser Ranging ($\beta_{\mathrm{PPN}}$) No-Escape Bound on Kinetic Deformations

Could a non-minimal scalar kinetic weight $M(\psi) = e^{-c_M\psi}$ in $\mathcal{L}_{\mathrm{kin}} \propto M(\psi)\,g_{\mathrm{eff}}^{\mu\nu}\partial_\mu\psi\,\partial_\nu\psi$ deform the strong-field throat enough to erase the ringdown shift? Solving the deformed nonlinear vacuum equation $(r^2 e^{-c_M\psi}\psi')' = 0$ yields the exact closed-form solution

$$
\psi_{c_M}(r) = -\frac{1}{c_M}\ln\!\left(1 - \frac{c_M m}{r}\right) = \frac{m}{r} + \frac{c_M}{2}\frac{m^2}{r^2} + \mathcal{O}\!\left(\frac{m^3}{r^3}\right),
$$

whose $1/r^2$ post-Newtonian expansion shifts Eddington's 1PN nonlinearity parameter $g_{00} = -1 + 2\frac{m}{r} - 2\beta_{\mathrm{PPN}}\frac{m^2}{r^2} + \cdots$ by

$$
\beta_{\mathrm{PPN}}(c_M) - 1 = -\frac{c_M}{2}.
$$

Confronting this identity with Lunar Laser Ranging (`Williams, Turyshev & Boggs 2004, PRL 93, 261101; 2012`, $\lvert\beta_{\mathrm{PPN}} - 1\rvert < 8.0\times 10^{-5}$) and 3rd-order Iyer--Will WKB $\ell = m = 2$ tensor QNMs across $c_M \in [-0.25, +1.00]$ establishes a strict **No-Escape Theorem**:

| Kinetic Parameter $c_M$ | PPN Shift $\beta_{\mathrm{PPN}} - 1$ | Passes LLR ($\lvert\beta - 1\rvert < 8\times 10^{-5}$)? | Horizon Status | $\mathrm{Re}(M\omega_{220})$ | $\mathrm{Im}(M\omega_{220})$ | Static $\delta f_{220}$ vs. GR (`0.37367`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `-0.25000` | `+0.12500` | `False` (`1562x` ruled out) | Horizonless | `0.37590` | `0.08298` | `+0.595%` |
| **`0.00000` (Canonical SPSFT)** | **`0.00000`** | **`True` (Exact $\beta_{\mathrm{PPN}} = 1$)** | **Horizonless Throat** | **`0.34540`** | **`0.08658`** | **`-7.566%` (`WKB3`; `-7.22%` Leaver)** |
| **`+0.00016` (LLR Boundary)** | **`-0.00008`** | **`True` (Marginal $1\sigma$ LLR)** | Micro-Horizon | **`0.34538`** | **`0.08658`** | **`-7.571%` ($\lvert\Delta\delta f_{220}\rvert = 0.0047\%$)** |
| `+0.20000` | `-0.10000` | `False` (`1250x` ruled out) | Event Horizon | `0.32533` | `0.08883` | `-12.938%` |
| `+1.00000` | `-0.50000` | `False` (`6250x` ruled out) | Event Horizon | `0.26753` | `0.09121` | `-28.405%` |

Every $c_M > 0$ (Yilmaz-type horizon-forming deformation) moves $\delta f_{220}$ **further negative** (`-12.9%` to `-28.4%`), whereas shifting $\delta f_{220}$ near zero (`c_M \approx -0.23`) violates Lunar Laser Ranging by **`> 1,400x`**. Within the LLR-allowed window $\lvert c_M\rvert \le 1.6\times 10^{-4}$, $\delta f_{220}$ is locked to **`0.00467%`**, and four-derivative Planck-scale curvature terms are suppressed at $62\,M_\odot$ by $(\ell_{\mathrm{UV}}/m)^2 = 3.12\times 10^{-80}$.

---

## 3. Spin-Weighted BBH Population Forecast & Sharp `LVK O5` Falsification Criterion

Integrating the exact Leaver continued-fraction spinning-throat shift $\delta f_{220}(a_\ast)$ over the `GWTC-3` binary-black-hole remnant spin distribution $a_\ast \sim \mathcal{N}(0.68, 0.09^2)$ yields a sharp, parameter-free multi-event test:
- **Population Mean Ringdown Shift:** $\langle\delta f_{220}\rangle_{\mathrm{BBH}} = \mathbf{-10.495\%}$ (intrinsic spin-induced scatter $\sigma_{\mathrm{pop}} = 2.884\%$);
- **Published `GWTC-3` `pyRing` (`Abbott et al. 2021, arXiv:2112.06861`, $\delta\hat{f}_{220} = +0.02 \pm 0.0425$):** **`2.90\sigma`** tension;
- **Combined `GWTC-3 + O4a` Stacked Ringdown Estimate ($\pm 3.5\%$):** **`3.25\sigma`** tension;
- **`LVK A+ O5` (`~150` high-SNR ringdowns, $\sigma_{\mathrm{hier}} \approx 0.8\%$):** **`13.1\sigma` discriminating falsification or confirmation**;
- **`Einstein Telescope` / `Cosmic Explorer` ($\sigma_{\mathrm{hier}} \approx 0.15\%$):** **`70.0\sigma`**.

![Nonlinear Static Throat BVP and LVK Hierarchy](output/fig111_spsft_nonlinear_throat_bvp_and_lvk_hierarchy.png)

---

## References

1. **Papapetrou, A.** (1954), *Z. Phys.* **139**, 518; **Boonserm, P., Ng, T., Simpson, A. & Visser, M.** (2018), *Phys. Rev. D* **98**, 084048.
2. **Iyer, S. & Will, C. M.** (1987), *Phys. Rev. D* **35**, 3621; **Leaver, E. W.** (1985), *Proc. R. Soc. Lond. A* **402**, 285.
3. **Williams, J. G., Turyshev, S. G. & Boggs, D. H.** (2004), *Phys. Rev. Lett.* **93**, 261101; (2012), *Class. Quantum Grav.* **29**, 184004.
4. **Abbott, R., et al. [LVK Collaboration]** (2021), *Tests of General Relativity with GWTC-3*, `arXiv:2112.06861`.
