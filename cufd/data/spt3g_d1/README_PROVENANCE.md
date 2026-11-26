# Official South Pole Telescope SPT-3G D1 Likelihood Bundle Provenance

- **Upstream Repository:** https://github.com/SouthPoleTelescope/spt_candl_data (`spt_candl_data`)
- **Differentiable Likelihood Engine Reference:** `candl` (Balkenhol et al. 2024, *A&A* 686, A10, `arXiv:2401.13433`)
- **Primary Scientific References:**
  1. E. Camphuis, W. Quan, L. Balkenhol, A. R. Khalife, F. Ge, F. Guidi, N. Huang, G. P. Lynch, Y. Omori, C. Trendafilova et al. (SPT-3G Collaboration 2025), *"SPT-3G D1: CMB temperature and polarization power spectra and cosmology from 2019 and 2020 observations of the SPT-3G Main field"*, `arXiv:2506.20707`.
  2. W. Quan et al. (SPT-3G Collaboration 2025/2026), foreground-marginalized `SPTlite` (`SPT3G_D1_TnE_lite`) compression (`196` bandpowers: `52 TT + 72 TE + 72 EE`, $400 < \ell \le 4000$).
- **Deterministic Archive:** `spt3g_d1_tne_lite.tar.gz` (`8,822,945` bytes, SHA-256 `40236d261670bb5bf6e454ac1b2463270d4dfaeefc92627fa485528e731399cb`)

## Inner File SHA-256 Checksums

| Archive Member | Upstream Path in `spt_candl_data` | SHA-256 Checksum |
| :--- | :--- | :--- |
| `cobaya/spalitetteete.yaml` | `cobaya/SPT3G_D1_KK/configs/likelihoods/cmb/spalitetteete.yaml` | `ca718e957d8d2aaeaee3a9949284cdb9fde070fbcc5fa02ec6c37a6065f27508` |
| `lite/SPT3G_D1_TnE_lite.yaml` | `spt_candl_data/SPT3G_D1_TnE_v0/lite/SPT3G_D1_TnE_lite.yaml` | `d7adb417f04db23cb78b43b8f1226d0a5b5266d1f8b451439d0e9a7929b5dca4` |
| `lite/SPT3G_D1_TnE_lite_bdp.txt` | `spt_candl_data/SPT3G_D1_TnE_v0/lite/SPT3G_D1_TnE_lite_bdp.txt` | `714994640332040bf724ca52e500e8498b0ee7940717a2fc22b866a15ec2adc8` |
| `lite/SPT3G_D1_TnE_lite_cov.txt` | `spt_candl_data/SPT3G_D1_TnE_v0/lite/SPT3G_D1_TnE_lite_cov.txt` | `125899512ba94c51eaad11ee338e62a231dfa6d413bb49b067d0d04662274535` |
| `lite/windows/EE_lxl_window_functions.txt` | `spt_candl_data/SPT3G_D1_TnE_v0/lite/windows/EE_lxl_window_functions.txt` | `d2e502f9ea784c77947a268b5c46dba662aa136e5440b0ad0103fcdeabf4c846` |
| `lite/windows/TE_lxl_window_functions.txt` | `spt_candl_data/SPT3G_D1_TnE_v0/lite/windows/TE_lxl_window_functions.txt` | `6725a6cb16a1756ed8485f0e0ed0768ccc3b9aa07d167f4a4c43832ade9554de` |
| `lite/windows/TT_lxl_window_functions.txt` | `spt_candl_data/SPT3G_D1_TnE_v0/lite/windows/TT_lxl_window_functions.txt` | `1e5a20e0429ce91546f987e4f408c61f4f69190899e325ed3bd1a75c816ee264` |
| `tests/SPT3G_D1_TnE_lite_test.yaml` | `spt_candl_data/tests/SPT3G_D1_TnE_lite_test.yaml` | `ef77133cd57624dffc36e325452beb5f10d921a99445692c829eaac51fa2e86a` |
| `tests/SPT3G_D1_TnE_test_spec.txt` | `spt_candl_data/tests/SPT3G_D1_TnE_test_spec.txt` | `f43dd0115661dad73090365065091cbee005f8e0cadd53353499bcea5eb4fa3f` |

## Upstream Note on `SPT3G_D1_KK` (CMB Lensing)

In upstream `spt_candl_data` (`README.rst` footnote `[#kkbug]` and `spt_candl_data/transformations/KK_transformations.py` lines 6–10), the SPT Collaboration explicitly disabled `SPT3G_D1_KK` (`sys.exit`) with the notice:
> *"Do not use the SPT-3G D1 kk likelihood in this release. We found a bug in the SPT-3G D1 kk likelihood, and it will be updated shortly. Please use the next version, 3.1.0, once it is released."*

Accordingly, `CUFD v4.4.0` (`Suite [71]` / `Referee Gate 48`) evaluates only the official, active, unit-test-verified `SPT3G_D1_TnE_lite` primary temperature and polarization likelihood (`test_logl = -83.20924274` reproduced to `6.14e-9` in pure NumPy/SciPy), with `clear_internal_priors = True` (removing the internal `Planck` $\tau = 0.051 \pm 0.006$ Gaussian prior while retaining the external temperature calibration prior $T_{\mathrm{cal}} \sim \mathcal{N}(1.0, 0.0036^2)$ and $E_{\mathrm{cal}} \sim \mathcal{U}[0.8, 1.2]$ identically to `cobaya/spalitetteete.yaml`).
