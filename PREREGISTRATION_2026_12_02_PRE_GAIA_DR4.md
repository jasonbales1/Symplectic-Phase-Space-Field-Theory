# Cryptographic Pre-Registration Seal Prior to ESA `Gaia DR4` Release (`20261202084235Z`, Revision 2)

> [!IMPORTANT]
> **Two-Sided Cryptographic Time-Lock (`137.4 Minutes` Prior to `Gaia DR4` Archive Reopening):**  
> ESA's **Gaia Data Release 4 (`Gaia DR4`)** archive reopening is scheduled for **`2 December 2026 at 12:00 CET (11:00 UTC / 05:00 CST)`**. Following the second-pass external audit (`Claude Fable 5.2`), all **`976` files** of `SPSFT v1.0.0 + Paper VI (HiggsSPSFT, Revision 2)` were locked at **`20261202084235Z`** while `https://gea.esac.esa.int/archive/` remained offline in deployment staging (*"Preparing for Gaia DR4 — The Gaia Science Archive is temporarily unavailable due to preparations for DR4"*), chained directly to the untouched Revision 1 snapshot (`2026-12-02T06:38:16Z`, Manifest SHA-256 `c9295c7783e244d1cb61f77d083fccf90db9d78db69d32a371aa7b66954d9004`).

---

## 1. Master Cryptographic Digests (Revision 2)

| Artifact | SHA-256 Digest / Identifier | Timestamp (`UTC`) |
| :--- | :--- | :--- |
| **`976`-File Core Repository Merkle Root** | `e5999344a3ae86ea7a65d34b2da4d2982d05802ac177f9c63eb087bcd4537d61` | `2026-12-02T08:42:35Z` |
| **Signed Manifest ([`pre_gaia_dr4_manifest_2026_12_02.json`](preregistration_2026_12_02/pre_gaia_dr4_manifest_2026_12_02.json))** | `6f625dc9298591ba5844f2438b3c8185647bd82f41fc2f43529f82906534f673` | `2026-12-02T08:42:35Z` |
| **Lower Bound #1 — Bitcoin Mainnet Block `#978446`** | `0000000000000000000049676702384f7f428a1f6f26c83b9c1667d8cf0120dc` | `2026-12-02T08:32:18+00:00` |
| **Lower Bound #2 — NIST Beacon v2.0 Pulse `#2046087`** | `743071B53FBBD72E1C771FD7D606C38295B49857232FF72FAA3E94C41E6203D5...` | `2026-12-02T08:41:00.000Z` |
| **Lower Bound #3 — Live ESA `gea.esac.esa.int` Staging HTML** | `6e16967f5ed07ee38d48b8bf5ea763a7e38b56c4aeedc3d86cf0582db0306dba` | `2026-12-02T08:42:35Z` |
| **Upper Bound #1 — DigiCert RFC 3161 X.509 Token ([`.digicert.tsr`](preregistration_2026_12_02/pre_gaia_dr4_manifest_2026_12_02.digicert.tsr))** | PKI-signed X.509 `TSTInfo` (`6008` bytes, `PKIStatus = 0`) | **`20261202084235Z`** |
| **Upper Bound #2 — Sectigo RFC 3161 X.509 Token ([`.sectigo.tsr`](preregistration_2026_12_02/pre_gaia_dr4_manifest_2026_12_02.sectigo.tsr))** | PKI-signed X.509 `TSTInfo` (`6636` bytes, `PKIStatus = 0`) | **`20261202084235Z`** |
| **Upper Bound #3 — OpenTimestamps Receipt ([`.ots`](preregistration_2026_12_02/pre_gaia_dr4_manifest_2026_12_02.ots))** | Dual Bitcoin Calendar (`alice` + `bob`, `478` bytes) | **`20261202084235Z`** |

**Single-Line Public Pre-Registration Anchor String (`v2`):**
```text
SPSFT-v1.0.0+PaperVI-v2 Pre-Gaia-DR4 Seal (20261202084235Z, 137m before 11:00Z release) | Manifest-SHA256: 6f625dc9298591ba5844f2438b3c8185647bd82f41fc2f43529f82906534f673 | Merkle-976: e5999344a3ae86ea7a65d34b2da4d2982d05802ac177f9c63eb087bcd4537d61 | BTC#978446: 0000000000000000000049676702384f7f428a1f6f26c83b9c1667d8cf0120dc
```

---

## 2. Locked Quantitative Pre-Release Predictions

- **`Gaia DR4` (`66`-Month Astrometry & RV) and Milky Way Dynamics:** Triple-cleaned wide-binary boost **$\tilde{v}_{\mathrm{DR4}}(13\text{ kAU}) = 1.127$** (`1.1110` at `12 kAU`, `+8.8%` to `+11.1%` across `10–20 kAU`, `8.00σ` vs. Newtonian `1.015` and unscreened `1.462`); zero-DM galactic fast bars $\mathcal{R}_{\mathrm{bar}}(2\text{–}5\text{ Gyr}) \in [1.27, 1.39] < 1.40$ (`TW 1.001`, MW $\Omega_p = 37.58\text{ km/s/kpc}$); outer satellites `Crater II` $2.24\text{ km/s}$, `Antlia II` $4.49\text{ km/s}$, `NGC 2419` $6.51\text{ km/s}$; local Darboux $a_2 = 7/4$ ($10.95\,\mu\text{as}$).
- **`SPSFT Paper VI` (`HiggsSPSFT` Minimal `48`-Spinor $\mathrm{Spin}(10)$ Seesaw & LLP Falsifiers):** Two-condensate cutoff ansatz $m_\sigma(2v_{\mathrm{EW}}) = 64.5377\text{ GeV} \in [62.65, 69.13]\text{ GeV}$ ($E_{\mathrm{sph}}/T_n = 61.91 > 48$); $c_5(m_\sigma) = 0.22406$ ($\tau_\sigma = 20.1\,\mu\mathrm{s}$, $\Omega_\sigma h^2 = 0$), **`39.58` HL-LHC 1-vtx MS events**, **`68.02` MATHUSLA decays**, **`FCC-ee` $-0.3562\%$**; minimal $6\times 6$ $\mathrm{Spin}(10)$ seesaw **$\sum m_\nu \in [0.05900, 0.06007]\text{ eV}$**, $m_\beta = 9.20\text{ meV}$, and Normal-Ordering **$|m_{\beta\beta}| \in [1.22, 4.01]\text{ meV}$** (null at both `nEXO` `4.7 meV` & `LEGEND-1000` `9.0 meV`).
- **Cosmology & Low-Energy Precision (`Gates 84, 85, 91, 92`):** $100\theta_s^\star = 1.042379 \pm 0.000215_{\mathrm{th}}$ (`1.040597` single-$M_N$ anchor), $r_{0.05} = 0.002727$, `MOLLER` $-21.25\text{ ppb}$, `MUonE` $0.001011\text{–}0.001032$, `MESA P2` `(-18.04, 298.6, 552.7, 355.3) ppb`.

---

## 3. Independent Verification Command

```powershell
python preregistration_2026_12_02/verify_preregistration_2026_12_02.py
```
