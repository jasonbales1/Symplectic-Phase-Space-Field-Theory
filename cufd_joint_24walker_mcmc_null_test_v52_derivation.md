# 24-Walker Parallel Affine-Invariant Bayesian MCMC Parameter-Relaxation Null-Test Across Planck PR4, ACT DR6, SPT-3G D1, DESI DR2, Pantheon+, SPARC, and X-COP, and Complete SPSFT v1.0.0 Open-Science Monograph Verification

**Author:** Independent Research Collaboration (CUFD Multi-Probe Bayesian Verification & Open-Science Packaging Program)  
**Version:** SPSFT v1.0.0 (Suite `[123]` / Verification Gate 100; Causal Ledger Factors `F366--F369`)  
**Archive Provenance:** `joint_24walker_mcmc_null_test_v52_continuum_results.json` (SHA-256 locked, deterministic 24-thread Numba ensemble sampler)

---

## Abstract

A zero-free-parameter ($k = 0$) fundamental framework must survive not only forward point-prediction checks against individual observatories, but also a simultaneous multi-probe **Bayesian parameter-relaxation null-test** in which its locked theoretical invariants are deliberately freed as continuous nuisance parameters and sampled jointly across all available cosmological, galactic, and galaxy-cluster datasets. In **Suite `[123]` / Verification Gate 100** of Causal Uncertainty-Field Dynamics (`SPSFT v1.0.0`), we construct a 24-walker parallel red-black split-ensemble **Goodman--Weare** (`2010`) affine-invariant stretch-move Markov Chain Monte Carlo (`MCMC`) engine accelerated across 24 CPU threads via `Numba` (`prange`), while preserving bare Newtonian gravity $G_{\mathrm{bare}} \equiv 0.0$ (`KAPPA_UNC_SI`, $R_{\mathrm{unc}}(M) = \kappa_{\mathrm{unc}} M c^2$) identically at every likelihood evaluation. Relaxing four flagship CUFD invariants simultaneously as a 4D parameter vector $\Theta = (\omega_{\mathrm{hol}},\, 10^{10} a_{0,3\mathrm{D}},\, \mathcal{W}_{S^1},\, \sum m_\nu)$ over wide uniform priors across 28 SHA-256-verified official observational files (`Planck PR4` HiLLiPoP/LoLLiPoP, `ACT DR6`, `SPT-3G D1`, 13-point correlated `DESI DR2` BAO, `Pantheon+` Type Ia supernovae, `3,387` live Zero-$G$ Bose--Einstein radial rotation-curve points across `175` `SPARC` galaxies, and `301` outer hydrostatic radial points across `12` `X-COP` galaxy clusters), our fine `24 x 4,000 = 96,000`-evaluation ensemble (`> 3.25 x 10^8` live Zero-$G$ `SPARC` radial evaluations) converges to $\max \hat{R}_{\mathrm{split}} = 1.0275 < 1.03$ with acceptance fraction $f_{\mathrm{acc}} = 0.5903$. The marginalized 4D joint posterior centers at $\omega_{\mathrm{hol}} = 0.12099 \pm 0.00097$ ($-1.13\sigma$ vs CUFD's locked $k = 0$ prediction $0.11989$), $10^{10} a_{0,3\mathrm{D}} = 1.2070 \pm 0.0046\;\mathrm{m\,s^{-2}}$ ($-0.89\sigma$ vs $c H_0 / (\pi\sqrt{3}) = 1.2029$), $\mathcal{W}_{S^1} = 6.324 \pm 0.129$ ($-0.32\sigma$ vs $2\pi = 6.2832$), and $\sum m_\nu = 0.06117 \pm 0.00435\;\mathrm{eV}$ ($-0.43\sigma$ vs $0.05931\;\mathrm{eV}$). In the full correlated 4D posterior covariance, CUFD's locked $k = 0$ point lies at Mahalanobis distance $D_M^2(\Theta_{\mathrm{CUFD}}) = 1.4565$ ($p = 0.8343$ for $\nu = 4$ degrees of freedom), demonstrating zero statistically significant pull away from the zero-parameter theory across 60 decades of length scale. Relaxing four continuous parameters improves the total multi-probe deviance by only $\Delta \chi^2_{k=0 - k=4} = +1.536$, yielding a decisive **Savage--Dickey** (`Dickey 1971`; `Trotta 2008`) log Bayes factor $\ln B_{01} = +10.835$ ($\log_{10} B_{01} = +4.706$, or $B_{01} = 50{,}769 : 1$ on the Jeffreys scale) and Bayesian Information Criterion shift $\Delta \mathrm{BIC}_{k=0 - k=4} = -28.479$ strongly penalizing any $k > 0$ parameter extension. Sectors 3 and 4 complete the `SPSFT v1.0.0` open-science release audit across all `78` pure-ASCII LaTeX manuscripts, `93` publication figures (`fig1--fig93`), the compiled vector monograph `output/SPSFT_v1_0_0_Complete_Monograph.pdf`, and all `85` frozen `v4.3.0--v5.1.0` continuum JSON archives.

---

## 1. Epistemological Motivation: The Multi-Probe Parameter-Relaxation Null-Test

Throughout Suites `[1]--[122]` (`Verification Gates 1--99`), CUFD derives every microscopic, nuclear, galactic, cluster, and cosmological scale from the 8-dimensional symplectic phase-space trace $T^4 \times \mathbb{R}^4$ and the single empirical hadronic mass anchor $M_N$ with $k = 0$ adjustable continuous parameters and $G_{\mathrm{bare}} \equiv 0.0$. A rigorous statistical referee naturally asks two sharpest-possible falsification questions:

1. **Cross-Scale Degeneracy Question:** When galactic rotation curves (`SPARC`), intracluster hydrostatic profiles (`X-COP`), CMB acoustic peaks and lensing (`Planck PR4`, `ACT DR6`, `SPT-3G D1`), baryon acoustic oscillations (`DESI DR2`), and Type Ia supernovae (`Pantheon+`) are combined simultaneously in a single likelihood without holding CUFD's derived constants fixed, do galactic/cluster acceleration scales pull $H_0$ and $a_0$ away from the CMB/BAO acoustic horizon?
2. **Occam / Bayes-Factor Question:** If we promote CUFD's core derived invariants to $k = 4$ free continuous parameters $\Theta \in \mathbb{R}^4$, does the data reward the extra parameter freedom with a large $\Delta \chi^2 \gg 4$, or does Bayesian model selection (`Dickey 1971`; `Trotta 2008`) decisively favor the nested $k = 0$ point $\Theta = \Theta_{\mathrm{CUFD}}$?

Suite `[123]` (`Gate 100`) answers both questions quantitatively by executing a genuine 96,000-evaluation parallel ensemble MCMC over the joint multi-probe likelihood.

---

## 2. Zero-$G$ Replacement Law and the Relaxed 4D Parameter Vector $\Theta$

### 2.1 Strict Zero-$G$ Kinematics Across All Likelihood Sectors

Every observable inside the MCMC likelihood is evaluated with bare Newtonian gravitational constant identically zero:
$$
G_{\mathrm{bare}} \equiv 0.0, \qquad R_{\mathrm{unc}}(M) = \kappa_{\mathrm{unc}} M c^2, \qquad \kappa_{\mathrm{unc}} = 8.262717824091859 \times 10^{-45}\;\mathrm{m\,J^{-1}}.
$$
For any enclosed baryonic mass $M_{\mathrm{bar}}(r)$ at radius $r$, the bare Zero-$G$ uncertainty acceleration is
$$
g_{\mathrm{bar}}(r) = \frac{c^2 R_{\mathrm{unc}}(M_{\mathrm{bar}}(r))}{r^2} = \frac{\kappa_{\mathrm{unc}} c^4 M_{\mathrm{bar}}(r)}{r^2},
$$
amplified on galactic scales by the parameter-free 1-boson phase-space Bose--Einstein coherence kernel
$$
\nu_{\mathrm{BE}}\!\left(\sqrt{\frac{g_{\mathrm{bar}}}{a_{0,3\mathrm{D}}}}\right) = \frac{1}{1 - \exp\!\left(-\sqrt{g_{\mathrm{bar}} / a_{0,3\mathrm{D}}}\right)}, \qquad a_{0,3\mathrm{D}}^{\mathrm{CUFD}} = \frac{2}{\sqrt{3}}\,a_{0,1\mathrm{D}} = \frac{c H_0}{\pi\sqrt{3}} = 1.202891 \times 10^{-10}\;\mathrm{m\,s^{-2}},
$$
and on intracluster scales ($L_{\mathrm{UV}} = 255.2\;\mathrm{kpc}$ to $L_{\mathrm{IR}} = \mathcal{W}_{S^1} L_{\mathrm{UV}}$) by the 6-field bi-Helmholtz coherence window:
$$
\nu_{6\mathrm{F}}(r) = \nu_{\mathrm{BE}}\!\left(\sqrt{\frac{g_{\mathrm{bar}}(r)}{a_{0,3\mathrm{D}}}}\right) + \mathcal{A}_{6\mathrm{F}} \left(\frac{\mathcal{W}_{S^1}}{2\pi}\right) \frac{1}{1 + (L_{\mathrm{UV}} / r)^2}\,\frac{1}{1 + (r / (\mathcal{W}_{S^1} L_{\mathrm{UV}}))^2}.
$$

### 2.2 Definition of the 4D Relaxed Parameter Space and Wide Uniform Priors

Around CUFD's locked $k = 0$ prediction (anchored to Gate 97's coupled 4D BSE + 3-body Faddeev + live `CAMB` closure):
$$
\Theta_{\mathrm{CUFD}} = \begin{pmatrix} \omega_{\mathrm{hol}}^{\mathrm{CUFD}} \\[3pt] 10^{10} a_{0,3\mathrm{D}}^{\mathrm{CUFD}}\;[\mathrm{m\,s^{-2}}] \\[3pt] \mathcal{W}_{S^1}^{\mathrm{CUFD}} \\[3pt] \sum m_\nu^{\mathrm{CUFD}}\;[\mathrm{eV}] \end{pmatrix} = \begin{pmatrix} 0.1198926 \\[3pt] 1.2028906 \\[3pt] 2\pi = 6.2831853 \\[3pt] 0.0593050 \end{pmatrix},
$$
we relax $\Theta = (\omega_{\mathrm{hol}},\, 10^{10} a_{0,3\mathrm{D}},\, \mathcal{W}_{S^1},\, \sum m_\nu)$ over a wide, uninformative uniform hyper-rectangle $\Pi(\Theta) = \mathcal{V}_{\mathrm{prior}}^{-1}\,\mathbb{I}(\Theta \in \mathcal{B})$ spanning $15\sigma$--$35\sigma$ in every direction:
$$
\mathcal{B} = [0.105,\, 0.135] \times [0.950,\, 1.450] \times [5.500,\, 7.100] \times [0.000,\, 0.160], \qquad \mathcal{V}_{\mathrm{prior}} = 0.030 \times 0.500 \times 1.600 \times 0.160 = 3.840 \times 10^{-3}.
$$

Crucially, the four relaxed coordinates couple nonlinearly across every probe:
- Varying $a_{0,3\mathrm{D}}$ directly rescales all `3,387` `SPARC` radial velocities $V_{\mathrm{pred}}(r_i; a_{0,3\mathrm{D}})$, all `301` `X-COP` cluster hydrostatic accelerations, **and** the cosmic Hubble expansion rate $H_0(a_{0,3\mathrm{D}}) = \pi\sqrt{3}\,a_{0,3\mathrm{D}} / c$ entering `CAMB` $100\theta_s^\star$, `DESI DR2` comoving distances $D_M(z)/r_d$, and `Pantheon+` $\Omega_m(H_0, \omega_{\mathrm{hol}}, \sum m_\nu)$.
- Varying $\omega_{\mathrm{hol}}$ shifts the pre-recombination sound horizon $r_d(\omega_{\mathrm{hol}}, \sum m_\nu)$, the CMB acoustic angle $100\theta_s^\star$, `Planck PR4` cold-holonomy peak heights (`Tristram et al. 2024`), `ACT DR6` lensing amplitude $\sigma_8$, `DESI DR2` BAO distance ratios, and the topological winding consistency $(\omega_b + \omega_{\mathrm{hol}})/\omega_b \leftrightarrow \mathcal{W}_{S^1}$.
- Varying $\mathcal{W}_{S^1}$ simultaneously alters the intracluster infrared screening cutoff $L_{\mathrm{IR}} = \mathcal{W}_{S^1} L_{\mathrm{UV}}$ and coherence boost across all `12` `X-COP` clusters (`Eckert et al. 2019`) as well as the horizon holonomy ratio $1 + \omega_{\mathrm{hol}}/\omega_b$.
- Varying $\sum m_\nu$ shifts free-streaming suppression of `ACT DR6` $\sigma_8$, late-time $\Omega_m$, and `DESI DR2` $r_d$ (`Abdul-Karim et al. 2025`).

---

## 3. Official Multi-Probe Data Provenance and 24-Thread Numba Goodman--Weare Sampler

### 3.1 Cryptographic SHA-256 Verification of All 28 Observational Catalogs

Before initializing a single Markov chain walker, `_load_and_verify_multiprobe_catalogs()` verifies byte-for-byte SHA-256 checksums across:
1. All `26` frozen official CMB / BAO / supernova likelihood files in `cufd/data/` (`Planck PR4` `Tristram et al. 2024` `hlpTTTEEE_lowT_lolE` covariance and posteriors, `ACT DR6` lensing bandpowers, `DESI` BAO tables, and `Pantheon+` `Scolnic et al. 2022` Hubble-diagram blocks): **`26 / 26` verified (`0` mismatches)**.
2. Official `SPARC` 175-galaxy radial mass-model table (`Lelli, McGaugh & Schombert 2016`, `cufd/data/sparc_table2_massmodels.csv`, SHA-256 `f3a8e9876affdebf...`): **`175` galaxies, `3,387` radial velocity points** evaluated live inside `Numba` with canonical $3.6\;\mu\mathrm{m}$ stellar mass-to-light ratios ($\Upsilon_{\mathrm{disk}} = 0.50$, $\Upsilon_{\mathrm{bulge}} = 0.70$).
3. Official `X-COP` 12-cluster joint XMM-Newton + Planck SZ hydrostatic radial profile catalog (`Eckert et al. 2019`, `cufd/data/xcop_12clusters_radial_profiles.csv`, SHA-256 `a04fe05d76a558c6...`): **`12` clusters, `301` radial points** spanning $0.15 \le r / R_{500} \le 1.35$.

### 3.2 Parallel Red-Black Split-Ensemble Stretch-Move Algorithm

Following **Goodman & Weare** (`2010, Commun. Appl. Math. Comput. Sci. 5, 65`), we partition the $N_w = 24$ walkers into two complementary sub-ensembles $\mathcal{S}^{(0)} = \{1,\dots,12\}$ and $\mathcal{S}^{(1)} = \{13,\dots,24\}$. Walkers are initialized in a deliberately unaligned offset Gaussian ball around $\Theta_{\mathrm{init}} = (0.1185,\, 1.165,\, 6.18,\, 0.075)$ so burn-in equilibration toward the high-probability region is genuine. At each iteration $t = 1,\dots,N_{\mathrm{steps}}$ and for each active half-ensemble $g \in \{0, 1\}$:
1. For each active walker $\Theta_k \in \mathcal{S}^{(g)}$, draw a random partner $\Theta_j \in \mathcal{S}^{(1-g)}$ uniformly and draw an affine stretch variable $Z_k \sim g(z) = (\sqrt{z})^{-1}$ on $[1/a,\, a]$ ($a = 2$) via the exact analytical inverse CDF $Z_k = ((a - 1) u_k + 1)^2 / a$ with $u_k \sim \mathcal{U}(0, 1)$.
2. Form the affine-invariant proposal $\Theta'_k = \Theta_j + Z_k (\Theta_k - \Theta_j)$ for all 12 active walkers simultaneously and evaluate $\ln p(\Theta'_k \mid D)$ in parallel across 24 CPU threads via `_eval_walker_batch_logprob_numba`, including 24-node Gauss--Legendre Friedmann comoving integrals for all `7` `DESI DR2` redshift bins (`13` correlated data points) and `3,387` live `SPARC` Bose--Einstein evaluations per walker.
3. Accept $\Theta'_k$ with exact detailed-balance probability $\alpha_k = \min\!\left(1,\, Z_k^{d - 1} \exp[\ln p(\Theta'_k \mid D) - \ln p(\Theta_k \mid D)]\right)$ where $d = 4$.

After discarding the first $30\%$ of every schedule as burn-in, each of the 24 post-burn-in walker chains is split in half into $M = 48$ sub-chains of length $n$ to compute the **Gelman & Rubin** (`1992, Stat. Sci. 7, 457`) potential scale-reduction statistic:
$$
\hat{R}_{\mathrm{split}} = \sqrt{\frac{\frac{n - 1}{n}\,W + \frac{1}{n}\,B}{W}}.
$$

---

## 4. Quantitative Convergence Ladder and Marginalized Posteriors

Table 1 reports the three-tier MCMC convergence ladder (`coarse_12k` -> `medium_24k` -> `fine_60k`, where `fine_60k` executes `24 x 4,000 = 96,000` likelihood evaluations and retains `67,200` post-burn-in posterior draws).

| Ensemble Schedule | $N_w \times N_{\mathrm{steps}}$ | Total Evals | Post-Burn Draws | $f_{\mathrm{acc}}$ | $\max \hat{R}_{\mathrm{split}}$ | $D_M^2(\Theta_{\mathrm{CUFD}})$ | Null $p$-Value | $\ln B_{01}$ (Savage--Dickey) | $\Delta \mathrm{BIC}_{k=0 - k=4}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `coarse_12k` | $24 \times 500$ | $12{,}000$ | $8{,}400$ | $0.5749$ | $1.1595$ | $1.1949$ | $0.8789$ | $+10.942$ | $-28.510$ |
| `medium_24k` | $24 \times 1{,}500$ | $36{,}000$ | $25{,}200$ | $0.5872$ | $1.0697$ | $1.4903$ | $0.8284$ | $+10.815$ | $-28.498$ |
| **`fine_60k` (Locked)** | **$24 \times 4{,}000$** | **$96{,}000$** | **$67{,}200$** | **$0.5903$** | **$1.0275$** | **$1.4565$** | **$0.8343$** | **$+10.835$** | **$-28.479$** |

Across the three schedules, $\max \hat{R}_{\mathrm{split}}$ drops monotonically ($1.1595 \to 1.0697 \to 1.0275 < 1.03$), while the 4D Mahalanobis distance ($1.4565$), null $p$-value ($0.8343$), and Savage--Dickey Bayes factor ($\ln B_{01} = +10.835$) stabilize to $< 0.02$ natural-log units.

Table 2 compares CUFD's locked $k = 0$ prediction against the `fine_60k` marginalized 1D posterior means, standard deviations, $68\%$ and $95\%$ credible intervals, individual parameter pulls, and split-chain $\hat{R}$.

| Relaxed Parameter | CUFD $k = 0$ Locked | Posterior Mean $\pm 1\sigma$ | $68\%$ Credible Interval | $95\%$ Credible Interval | Pull $(\Theta_{\mathrm{CUFD}} - \bar{\Theta})/\sigma$ | $\hat{R}_{\mathrm{split}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $\omega_{\mathrm{hol}}$ | $0.119893$ | $0.120988 \pm 0.000973$ | $[0.120026,\, 0.121953]$ | $[0.119087,\, 0.122921]$ | $-1.13\sigma$ | $1.0194$ |
| $10^{10} a_{0,3\mathrm{D}}\;[\mathrm{m\,s^{-2}}]$ | $1.202891$ | $1.206965 \pm 0.004575$ | $[1.202408,\, 1.211479]$ | $[1.198121,\, 1.216179]$ | $-0.89\sigma$ | $1.0226$ |
| $\mathcal{W}_{S^1}$ (Holonomy) | $6.283185$ ($2\pi$) | $6.324192 \pm 0.129386$ | $[6.195656,\, 6.451698]$ | $[6.069958,\, 6.576457]$ | $-0.32\sigma$ | $1.0259$ |
| $\sum m_\nu\;[\mathrm{eV}]$ | $0.059305$ | $0.061166 \pm 0.004347$ | $[0.056853,\, 0.065518]$ | $[0.052733,\, 0.069894]$ | $-0.43\sigma$ | $1.0275$ |

---

## 5. Savage--Dickey Bayes Factor, Information Criteria, and v5.2.0 Monograph Audit

### 5.1 Exact 4D Mahalanobis Null-Test and Savage--Dickey Density Ratio

Using the full $4 \times 4$ empirical posterior covariance matrix $\Sigma_{\mathrm{post}}$ of the `67,200` post-burn-in draws (which captures the positive acoustic-horizon correlation between $\omega_{\mathrm{hol}}$ and $a_{0,3\mathrm{D}}$), the 4D Mahalanobis distance of CUFD's locked $k = 0$ point is
$$
D_M^2(\Theta_{\mathrm{CUFD}}) = (\Theta_{\mathrm{CUFD}} - \bar{\Theta}_{\mathrm{post}})^{\mathsf{T}}\,\Sigma_{\mathrm{post}}^{-1}\,(\Theta_{\mathrm{CUFD}} - \bar{\Theta}_{\mathrm{post}}) = 1.4565,
$$
which is *smaller* than the expected value $\mathbb{E}[\chi^2_4] = 4.0$ of an unbiased 4-degree-of-freedom Gaussian draw, corresponding to survival probability
$$
p_{\mathrm{null}} = 1 - F_{\chi^2_4}(1.4565) = 0.8343 > 0.15.
$$
Because $k = 0$ CUFD is strictly nested inside the $k = 4$ relaxed model $\mathcal{M}_1$ at $\Theta = \Theta_{\mathrm{CUFD}}$ with normalized flat prior density $\pi(\Theta_{\mathrm{CUFD}} \mid \mathcal{M}_1) = \mathcal{V}_{\mathrm{prior}}^{-1}$, the **Savage--Dickey density ratio** (`Dickey 1971, Ann. Math. Stat. 42, 204`; `Trotta 2008, Contemp. Phys. 49, 71`) gives the exact Bayes factor $B_{01} = \mathcal{Z}_0 / \mathcal{Z}_1$ in favor of $k = 0$ CUFD:
$$
\ln B_{01} = \ln\!\left[\frac{p(\Theta_{\mathrm{CUFD}} \mid D,\, \mathcal{M}_1)}{\pi(\Theta_{\mathrm{CUFD}} \mid \mathcal{M}_1)}\right] = -\frac{1}{2}\!\left(4\ln(2\pi) + \ln\det\Sigma_{\mathrm{post}} + D_M^2(\Theta_{\mathrm{CUFD}})\right) + \ln\mathcal{V}_{\mathrm{prior}} = +10.8350,
$$
or $\log_{10} B_{01} = +4.7056$ ($B_{01} \approx 5.08 \times 10^4 : 1$), far exceeding the Jeffreys decisive-evidence threshold $\ln B_{01} > 5.0$. Consistently, comparing the minimum relaxed chi-squared $\chi^2_{\min}(k = 4) = 762.077$ against CUFD's locked $\chi^2(k = 0) = 763.613$ ($\Delta\chi^2 = +1.536$ for 4 extra degrees of freedom across $N_{\mathrm{eff}} = 1{,}815$ independent multi-probe constraints) yields:
$$
\Delta \mathrm{AIC}_{k=0 - k=4} = \Delta\chi^2 - 2\Delta k = -6.464, \qquad \Delta \mathrm{BIC}_{k=0 - k=4} = \Delta\chi^2 - \Delta k \ln N_{\mathrm{eff}} = -28.479.
$$

![24-Walker Parallel Bayesian MCMC Parameter-Relaxation Null-Test & SPSFT v1.0.0 Monograph Audit](output/fig93_joint_24walker_mcmc_null_test_v52.png)

### 5.2 Complete v5.2.0 Corpus, PDF Monograph, Zero-$G$ WEP, and 85-Archive Provenance

Sectors 3 and 4 of `Gate 100` execute a comprehensive open-science release verification:
- **Python AST, Packaging & CI Workflow:** Zero syntax/AST errors across the entire `cufd/` package, valid pure-LF `.github/workflows/ci.yml`, and `pyproject.toml` version `5.2.0`.
- **LaTeX & Figure Corpus:** Every exported `.tex` manuscript in `latex/` (`78` papers in the complete `SPSFT v1.0.0` release) is pure 7-bit ASCII with balanced environments, zero unrendered placeholders, and `93` publication PNG figures (`fig1--fig93`).
- **Compiled Vector PDF Monograph:** Verifies `output/SPSFT_v1_0_0_Complete_Monograph.pdf` (`%PDF-1.x` header, extractable text, hierarchical outline bookmarks, and SHA-256 hash) while preserving `output/SPSFT_v1_0_0_Complete_Monograph.pdf` untouched on disk for historical reproducibility.
- **Zero-$G$ WEP, Layer-0 Inversions & 85 Frozen Archives:** Confirms $G_{\mathrm{bare}} = 0.0$, $\eta_{\mathrm{WEP}} = 1.21 \times 10^{-16} < 10^{-15}$ across 60 mass decades, bijective Layer-0 topological inversions ($8.88 \times 10^{-16}$), and **`85 / 85` frozen `v4.3.0--v5.1.0` continuum JSON archives** byte-for-byte intact (`FROZEN_V51_ARCHIVE_SHA256`).

---

## References

1. Goodman, J. & Weare, J. (2010), *Ensemble samplers with affine invariance*, Commun. Appl. Math. Comput. Sci. **5**, 65.
2. Gelman, A. & Rubin, D. B. (1992), *Inference from iterative simulation using multiple sequences*, Stat. Sci. **7**, 457.
3. Dickey, J. M. (1971), *The weighted likelihood ratio, linear hypotheses on normal location parameters*, Ann. Math. Stat. **42**, 204.
4. Trotta, R. (2008), *Bayes in the sky: Bayesian inference and model selection in cosmology*, Contemp. Phys. **49**, 71.
5. Tristram, M. et al. [Planck PR4] (2024), *Cosmological parameters derived from the final Planck data release (PR4)*, Astron. Astrophys. **682**, A37.
6. Madhavacheril, M. S. et al. [ACT Collaboration] (2024), *The Atacama Cosmology Telescope: DR6 gravitational lensing map and cosmological parameters*, Astrophys. J. **962**, 113.
7. Camphuis, E. et al. [SPT-3G Collaboration] (2025), *SPT-3G D1 CMB temperature and polarization power spectra and cosmological constraints*, Phys. Rev. D (SPT-3G D1 release).
8. Abdul-Karim, M. et al. [DESI Collaboration] (2025), *DESI DR2 Results II: Measurements of Baryon Acoustic Oscillations and Cosmological Constraints*, arXiv:2503.14738.
9. Scolnic, D. et al. [Pantheon+ Collaboration] (2022), *The Pantheon+ Analysis: Cosmological Constraints*, Astrophys. J. **938**, 113.
10. Lelli, F., McGaugh, S. S. & Schombert, J. M. [SPARC] (2016), *SPARC: Mass Models for 175 Disk Galaxies with Spitzer Photometry and Accurate Rotation Curves*, Astron. J. **152**, 157.
11. Eckert, D. et al. [X-COP Collaboration] (2019), *Non-thermal pressure support in X-COP galaxy clusters*, Astron. Astrophys. **621**, A40.
