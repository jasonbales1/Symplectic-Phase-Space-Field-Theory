# Third-Party Observational Datasets (`spsft/data/`)

All observational data files in `spsft/data/` are publicly released astronomical catalogs, FITS profiles, CMB likelihood archives, gravitational-wave strain time series, and solar/kilonova nucleosynthesis tables produced by external research collaborations. They are cached here solely for offline reproducibility of the benchmark scripts (`spsft/benchmarks/galaxy_rotation.py`, `spsft/benchmarks/cosmology.py`, `spsft/benchmarks/cmb_pr4_act_dr6_wavefront_holonomy.py`, `spsft/benchmarks/strong_field_2pn_gw.py`, and `spsft/benchmarks/ab_initio_rprocess_kilonova_network.py`). Full credit belongs to their original authors:

## 1. SPARC (Spitzer Photometry and Accurate Rotation Curves)
- **Files:**
  - `sparc_table1_galaxies.csv` (`175` disk galaxies from VizieR `J/AJ/152/157/table1`)
  - `sparc_table2_massmodels.csv` (`3,391` radial rotation-curve and mass-model rows from VizieR `J/AJ/152/157/table2`)
- **Authors & Credit:** Federico Lelli, Stacy S. McGaugh, and James M. Schombert
- **Required Citations:**
  - Lelli, F., McGaugh, S. S., & Schombert, J. M. (2016), *"SPARC: Mass Models for 175 Disk Galaxies with Spitzer Photometry and Accurate Rotation Curves,"* The Astronomical Journal, **152**, 157 (`doi:10.3847/0004-6256/152/6/157`, `arXiv:1606.09251`).
  - McGaugh, S. S., Lelli, F., & Schombert, J. M. (2016), *"Radial Acceleration Relation in Rotationally Supported Galaxies,"* Physical Review Letters, **117**, 201101 (`doi:10.1103/PhysRevLett.117.201101`, `arXiv:1609.05917`).
- **Original Archive:** CDS VizieR `J/AJ/152/157` (`https://cdsarc.cds.unistra.fr/viz-bin/cat/J/AJ/152/157`) and `http://astroweb.cwru.edu/SPARC/`.

## 2. X-COP (XMM-Newton Cluster Outskirts Project)
- **Files:**
  - `xcop_fits/*_fgas_profile.fits`, `xcop_fits/*_hydro_mass.fits`, `xcop_fits/*_mstar.fits` (`31` official FITS files across the 12 X-COP galaxy clusters: `A85`, `A644`, `A1644`, `A1795`, `A2029`, `A2142`, `A2255`, `A2319`, `A3158`, `A3266`, `RXC1825`, `ZW1215`)
  - `xcop_12clusters_radial_profiles.csv` (`600` radial profile rows extracted directly from `xcop_fits/*.fits`)
  - `xcop_ettori2019_table1.csv` (Table 1 of Ettori et al. 2019, `arXiv:1805.00035` `m_over.tex`)
  - `xcop_eckert2019_table2.csv` (Table 2 of Eckert et al. 2019, `arXiv:1805.00034` `table2.tex`)
- **Authors & Credit:** The X-COP Collaboration (Dominique Eckert, Stefano Ettori, Vittorio Ghirardini, et al.)
- **Required Citations:**
  - Ettori, S., Ghirardini, V., Eckert, D., et al. (2019), *"Hydrostatic mass profiles in X-COP galaxy clusters,"* Astronomy & Astrophysics, **621**, A39 (`doi:10.1051/0004-6361/201833323`, `arXiv:1805.00035`).
  - Eckert, D., Ghirardini, V., Ettori, S., et al. (2019), *"Non-thermal pressure support in X-COP galaxy clusters,"* Astronomy & Astrophysics, **621**, A40 (`doi:10.1051/0004-6361/201833324`, `arXiv:1805.00034`).
  - Ghirardini, V., Eckert, D., Ettori, S., et al. (2019), *"Universal thermodynamic properties of the intracluster medium over two decades in radius in the X-COP sample,"* Astronomy & Astrophysics, **621**, A41 (`doi:10.1051/0004-6361/201833325`).
- **Original Archive:** University of Geneva X-COP Public Data Release (`https://dominiqueeckert.wixsite.com/xcop/data-products`).

## 3. Planck 2018 (PR3) Cosmic Microwave Background Power Spectra
- **Files:**
  - `planck2018/COM_PowerSpect_CMB-TT-binned_R3.01.txt` (`83` binned $TT$ bandpowers across $30 \le \ell \le 2500$)
  - `planck2018/COM_PowerSpect_CMB-TE-binned_R3.02.txt` (`66` binned $TE$ bandpowers across $30 \le \ell \le 1996$)
  - `planck2018/COM_PowerSpect_CMB-EE-binned_R3.02.txt` (`66` binned $EE$ bandpowers across $30 \le \ell \le 1996$)
  - `planck2018/COM_PowerSpect_CMB-TT-full_R3.01.txt` (`2,507` unbinned $TT$ multipoles across $2 \le \ell \le 2508$)
  - `planck2018/COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt` (`2,507` multipoles of the official Planck 2018 PR3 reference $TT, TE, EE, BB, PP$ spectra)
  - `planck2018/cl_cmb_plik_v22.dat`, `planck2018/c_matrix_plik_v22.dat` (SHA-256: `ad90378c50bd6784...`, `613 × 613` foreground-marginalized $TT+TE+EE$ off-diagonal covariance matrix across `215 TT + 199 TE + 199 EE` bins), `planck2018/blmin.dat`, `planck2018/blmax.dat`, `planck2018/bweight.dat`, and `planck2018/CTT_bin_low_ell_2018.dat` (`heatherprince/planck-lite-py`; Prince & Dunkley 2019, *Phys. Rev. D*, **100**, 083502, `arXiv:1909.05869`)
- **Authors & Credit:** The Planck Collaboration (ESA / Planck Science Team)
- **Required Citations:**
  - Planck Collaboration (Aghanim, N., et al.) (2020), *"Planck 2018 results. V. CMB power spectra and likelihoods,"* Astronomy & Astrophysics, **641**, A5 (`doi:10.1051/0004-6361/201936386`, `arXiv:1907.12875`).
  - Planck Collaboration (Aghanim, N., et al.) (2020), *"Planck 2018 results. VI. Cosmological parameters,"* Astronomy & Astrophysics, **641**, A6 (`doi:10.1051/0004-6361/201833910`, `arXiv:1807.06209`).
- **Original Archive:** ESA Planck Legacy Archive (`http://pla.esac.esa.int`) and NASA/IPAC Infrared Science Archive (IRSA) Planck Release 3 Ancillary Data (`https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/`).

## 4. LIGO/Virgo/KAGRA GWOSC Multi-Event (`GW150914`, `GW151226`, `GW170104`, `GW170814`, `GW170817`, `GW190412`, `GW190521`, `GW190814`, `GW200115_042309`, `GW200129_065458`, `GW200224_222234`, `GW200311_115853`) Calibrated Gravitational-Wave Strain Time Series
- **Files (`33` official `32 s` at `4,096 Hz` = `4,325,376` calibrated strain samples across `H1`, `L1`, `V1`):**
  - `ligo_gw150914/H-H1_GWOSC_4KHZ_R1-1126259447-32.txt.gz` (`1,286,320` bytes, SHA-256: `fefe8717306109460b6c9cff74da6beb9e80ee624824b4b09bdd2c54ce9b4dfc`)
  - `ligo_gw150914/L-L1_GWOSC_4KHZ_R1-1126259447-32.txt.gz` (`1,219,514` bytes, SHA-256: `43d30a710d6ed4a8f27d13f45182f3825cbe99f87287b518618c8ff0e25e0d7c`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1167559921-32.txt.gz` (`GW170104` `H1`, `1,284,182` bytes, SHA-256: `4aed69524e639c65698dfdd0d10dedfbeeb255f6d68fd138dd94dd149f67541e`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1167559921-32.txt.gz` (`GW170104` `L1`, `1,183,685` bytes, SHA-256: `856bf90f0fe864f5d5d4ba059d5364fcf129a21232efab4c2e8ad19496b6f929`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1186741846-32.txt.gz` (`GW170814` `H1`, `1,283,060` bytes, SHA-256: `091f0b71beab1957c4cc51480248a1ff844bd2712bb9b31e7d48901afc18f064`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1186741846-32.txt.gz` (`GW170814` `L1`, `1,288,972` bytes, SHA-256: `0745a7049c896403d76c894601310335101a83ca5df6e69694ad66834fed4825`)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1186741846-32.txt.gz` (`GW170814` `V1`, `1,282,992` bytes, SHA-256: `cff0ef441ed9087835f7d73efdff498eb019d73fb120e9c775c5da86248a22ff`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1187008867-32.txt.gz` (`GW170817` `H1`, `GWTC-1/v3`, `1,282,112` bytes, SHA-256: `3fa9b80df10c94922fea1d130ccb18c632176bb3b8e0ccb91ac16c19f1f822f1`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1187008867-32.txt.gz` (`GW170817` `L1`, `GWTC-1/v3`, `1,287,611` bytes, SHA-256: `b2811cb625ddc624297a0c6bae8fe7d35c501f3415442525bc64bf8fc2dabbed`; note: contains the documented 5-ms DAC saturation glitch at GPS `1187008881.389`, gated in memory via GWOSC's official inverse-Tukey window `|t - 1187008881.389| <= 0.15 s` with both raw and gated SNRs reported)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1187008867-32.txt.gz` (`GW170817` `V1`, `GWTC-1/v3`, `1,283,615` bytes, SHA-256: `a98132bd6191102038fe00170366694ff5f3d8b9da4c1060b795bef8e809fb8e`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1135136335-32.txt.gz` (`GW151226` `H1`, `1,282,220` bytes, SHA-256: `af8af44cb3468c67e16ba3997aa63b78b2749a396ae0202157e5dc43bcc99c3`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1135136335-32.txt.gz` (`GW151226` `L1`, `1,262,281` bytes, SHA-256: `41bd46e8fa2103c87a809733149ab9740ba4f5dd1819f021643f310c78708c51`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1242442952-32.txt.gz` (`GW190521` `H1`, `1,295,674` bytes, SHA-256: `432cb89c34a9a00dcb8c56ddf13d8823e16e6a6387d19ab05686f36dcb9f86b9`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1242442952-32.txt.gz` (`GW190521` `L1`, `1,276,243` bytes, SHA-256: `f5eb0fc59bdb4c23b3a2a262891ec90938c65707f0dce9647a6c4c1617cb3d43`)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1242442952-32.txt.gz` (`GW190521` `V1`, `1,286,094` bytes, SHA-256: `d136e7e5a26c0fe5c622fcf196410ca4817ff35973c27c3d1d5caed49ebb5ac1`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1239082247-32.txt.gz` (`GW190412` `H1`, `1,334,687` bytes, SHA-256: `b9713b0ec82b6a1549560f5376f81ae16c4f462f9299736cd6dbfe9f89e7829d`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1239082247-32.txt.gz` (`GW190412` `L1`, `1,337,725` bytes, SHA-256: `f9f03a53deb7c2991faadb0d0f478326cf86933db6fb0e48fb8b8b803c63f1e7`)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1239082247-32.txt.gz` (`GW190412` `V1`, `1,364,092` bytes, SHA-256: `8d1590706f3dfdbd36e66e01c09a27d01c94abba75920fb99471d34b9ab48ca6`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1249852241-32.txt.gz` (`GW190814` `H1`, `1,363,019` bytes, SHA-256: `6887e6376f0e7cd4cfacccb1ec874657aa46fcf2e6f73a87b6e04f68ca0fc9f2`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1249852241-32.txt.gz` (`GW190814` `L1`, `1,341,387` bytes, SHA-256: `1c5a36fdb1b49439edca2b730e226550fc82e30ed903ab8960f23f0f8c2e3d1c`)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1249852241-32.txt.gz` (`GW190814` `V1`, `1,371,431` bytes, SHA-256: `5d09790caf9dde1e4674699e2efeb74df1af61916850ef7bee63a570a2cd3f87`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1263097392-32.txt.gz` (`GW200115_042309` `H1`, `1,368,524` bytes, SHA-256: `8d9b89bfef6dc9dad3a4aa8f8a3e19dacc1c0844e5bb2a1376edf617afc55de4`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1263097392-32.txt.gz` (`GW200115_042309` `L1`, `1,339,221` bytes, SHA-256: `57aad4b8ac92b94fe6f7ae8740cc46df33a97f3fc449752b756ec6f5cffbed7e`)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1263097392-32.txt.gz` (`GW200115_042309` `V1`, `1,362,752` bytes, SHA-256: `f9622f3b1e7fc7ce781407527e9a7f95d6d7590d8977e0e3a06dd872c6102b61`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1264316101-32.txt.gz` (`GW200129_065458` `H1`, `GWTC-3/v1`, `1,358,982` bytes, SHA-256: `080d25715072161a090d4601aa4756e692ac474829d92cf532e80dc4ee699d1b`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1264316101-32.txt.gz` (`GW200129_065458` `L1`, `GWTC-3/v1`, `1,340,422` bytes, SHA-256: `634513cbb31d7dc0a4d91ae5e84631ca5e100505cab73e7c84937aa41b4d812b`)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1264316101-32.txt.gz` (`GW200129_065458` `V1`, `GWTC-3/v1`, `1,353,643` bytes, SHA-256: `d6ccb07d1f6e9880862e8f59bbf70555ec68057bc6b63db0fc40097623a30eb4`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1266618157-32.txt.gz` (`GW200224_222234` `H1`, `GWTC-3/v1`, `1,367,615` bytes, SHA-256: `23a500f7bca91d919290c67cd45bbcfa028ee39e40bbd0ff0797ed56aa6e7d47`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1266618157-32.txt.gz` (`GW200224_222234` `L1`, `GWTC-3/v1`, `1,339,237` bytes, SHA-256: `c01a84a76edb987fc924194ac7b9ad8cfff410e0dcc097ac311bf0f016a34764`)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1266618157-32.txt.gz` (`GW200224_222234` `V1`, `GWTC-3/v1`, `1,355,224` bytes, SHA-256: `fdf8623803c9db5722d38297e563f4a0409982f05b6e3f22c676dcbda7dbb896`)
  - `ligo_gwosc/H-H1_GWOSC_4KHZ_R1-1267963136-32.txt.gz` (`GW200311_115853` `H1`, `GWTC-3/v1`, `1,358,726` bytes, SHA-256: `3774c12a16633fc9862a5e9f2d3d08c5ca1a9619eb6a96e9372fe7397285f6bd`)
  - `ligo_gwosc/L-L1_GWOSC_4KHZ_R1-1267963136-32.txt.gz` (`GW200311_115853` `L1`, `GWTC-3/v1`, `1,340,128` bytes, SHA-256: `d2bd6391985744fd1f5acd4e4c575ca0b2b3cf06944405ab0561906c1b730021`)
  - `ligo_gwosc/V-V1_GWOSC_4KHZ_R1-1267963136-32.txt.gz` (`GW200311_115853` `V1`, `GWTC-3/v1`, `1,359,703` bytes, SHA-256: `597b9201bf5e128e608d036ba05dfa745429d0ed6632510fc98b249b165e6985`)
- **Authors & Credit:** The LIGO Scientific Collaboration, Virgo Collaboration, and KAGRA Collaboration / Gravitational Wave Open Science Center (GWOSC)
- **Required Citations:**
  - Abbott, B. P., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2016), *"Observation of Gravitational Waves from a Binary Black Hole Merger,"* Physical Review Letters, **116**, 061102 (`doi:10.1103/PhysRevLett.116.061102`, `arXiv:1602.03837`).
  - Abbott, B. P., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2016), *"GW151226: Observation of Gravitational Waves from a 22-Solar-Mass Binary Black Hole Coalescence,"* Physical Review Letters, **116**, 241103 (`doi:10.1103/PhysRevLett.116.241103`, `arXiv:1606.04855`).
  - Abbott, B. P., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2017), *"GW170104: Observation of a 50-Solar-Mass Binary Black Hole Coalescence at Redshift 0.2,"* Physical Review Letters, **118**, 221101 (`doi:10.1103/PhysRevLett.118.221101`, `arXiv:1706.01812`).
  - Abbott, B. P., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2017), *"GW170814: A Three-Detector Observation of Gravitational Waves from a Binary Black Hole Coalescence,"* Physical Review Letters, **119**, 141101 (`doi:10.1103/PhysRevLett.119.141101`, `arXiv:1709.09660`).
  - Abbott, B. P., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2017), *"GW170817: Observation of Gravitational Waves from a Binary Neutron Star Inspiral,"* Physical Review Letters, **119**, 161101 (`doi:10.1103/PhysRevLett.119.161101`, `arXiv:1710.05842`).
  - Abbott, R., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2020), *"GW190412: Observation of a Binary-Black-Hole Coalescence with Asymmetric Masses,"* Physical Review D, **102**, 043015 (`doi:10.1103/PhysRevD.102.043015`, `arXiv:2004.08342`).
  - Abbott, R., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2020), *"GW190814: Gravitational Waves from the Coalescence of a 23 Solar Mass Black Hole with a 2.6 Solar Mass Compact Object,"* The Astrophysical Journal Letters, **896**, L44 (`doi:10.3847/2041-8213/ab960f`, `arXiv:2006.12611`).
  - Abbott, R., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2020), *"GW190521: A Binary Black Hole Merger with a Total Mass of $150\,M_\odot$,"* Physical Review Letters, **125**, 101102 (`doi:10.1103/PhysRevLett.125.101102`, `arXiv:2009.01075`).
  - Abbott, R., et al. (LIGO Scientific Collaboration, Virgo Collaboration, and KAGRA Collaboration) (2021), *"Observation of Gravitational Waves from Two Neutron Star-Black Hole Coalescences,"* The Astrophysical Journal Letters, **915**, L5 (`doi:10.3847/2041-8213/ac082e`, `arXiv:2106.15163`).
  - Abbott, R., et al. (LIGO Scientific Collaboration, Virgo Collaboration, and KAGRA Collaboration) (2023), *"GWTC-3: Compact Binary Coalescences Observed by LIGO and Virgo during the Second Part of the Third Observing Run,"* Physical Review X, **13**, 041039 (`doi:10.1103/PhysRevX.13.041039`, `arXiv:2111.03606`).
  - Abbott, R., et al. (LIGO Scientific Collaboration and Virgo Collaboration) (2021), *"Open Data from the First and Second Observing Runs of Advanced LIGO and Advanced Virgo,"* SoftwareX, **13**, 100658 (`doi:10.1016/j.softx.2021.100658`, `arXiv:1912.11716`); Abbott, R., et al. (2023), *"Open Data from the Third Observing Run of LIGO, Virgo, KAGRA, and GEO,"* The Astrophysical Journal Supplement Series, **267**, 29 (`arXiv:2302.03676`).
- **Original Archive:** Gravitational Wave Open Science Center (`https://gwosc.org/eventapi/html/GWTC/`).

## 5. Pantheon+SH0ES Type Ia Supernova Sample & Full `STAT+SYS` Covariance Matrix
- **Files:**
  - `pantheon_plus/Pantheon+SH0ES.dat` (`1,701` Type Ia supernova light-curve distance rows, `579,283` bytes, SHA-256: `1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8`)
  - `pantheon_plus/Pantheon+SH0ES_STAT+SYS_cov.npz` (lossless `float64` upper-triangular packing of the official `1,701 × 1,701` `Pantheon+SH0ES_STAT+SYS.cov` full statistical + systematic off-diagonal covariance matrix, raw ASCII SHA-256: `abf806d966485e64afdb359c87bffc0ecc00d05eff0a31ced66f247385df0fdc`)
- **Authors & Credit:** The Pantheon+ and SH0ES Collaborations (Dillon Brout, Dan Scolnic, Adam G. Riess, et al.)
- **Required Citations:**
  - Brout, D., Scolnic, D., Popovic, B., et al. (2022), *"The Pantheon+ Analysis: Cosmological Constraints,"* The Astrophysical Journal, **938**, 110 (`doi:10.3847/1538-4357/ac8e04`, `arXiv:2202.04077`).
  - Scolnic, D., Brout, D., Carr, A., et al. (2022), *"The Pantheon+ Analysis: The Full Data Set and Light-curve Release,"* The Astrophysical Journal, **938**, 113 (`doi:10.3847/1538-4357/ac8b7a`, `arXiv:2112.03863`).
- **Original Archive:** Official `PantheonPlusSH0ES/DataRelease` GitHub Repository (`https://github.com/PantheonPlusSH0ES/DataRelease`).

## 6. Planck 2018 (PR3) & Planck 2022 (PR4 `NPIPE`) CMB Lensing Potential Likelihoods (`8 <= L <= 400`)
- **Files:**
  - `planck_lensing/pr3_2018/smicadx12_Dec5_ftl_mv2_ndclpp_p_teb_consext8_*` (`23` official CMB-marginalized bandpower, `9 × 9` covariance, fiducial $C_\ell$, window `window1..9`, and linear $N^{(1)}$ response `dwindow1..9` files across $8 \le L \le 400$; bandpowers SHA-256 prefix: `0113871c95b026db`, `CMBmarged_cov` SHA-256 prefix: `1ce3e79dbe1e7285`)
  - `planck_lensing/pr4_npipe_2022/pp_consext8_npipe_smicaed_TiPi_jTP_pre30T_kfilt_rdn0cov_PS1_*` (`23` official PR4 `NPIPE` CMB-marginalized bandpower, `9 × 9` covariance, fiducial $C_\ell$, window `window1..9`, and linear $N^{(1)}$ response `dwindow1..9` files across $8 \le L \le 400$; bandpowers SHA-256 prefix: `712ffa482d98436d`, `CMBmarged_cov` SHA-256 prefix: `f4db1c9fddda9d1c`)
- **Authors & Credit:** The Planck Collaboration (ESA / Planck Science Team) and Julien Carron, Mark Mirmelstein, & Antony Lewis
- **Required Citations:**
  - Planck Collaboration (Aghanim, N., et al.) (2020), *"Planck 2018 results. VIII. Gravitational lensing,"* Astronomy & Astrophysics, **641**, A8 (`doi:10.1051/0004-6361/201833886`, `arXiv:1807.06210`).
  - Carron, J., Mirmelstein, M., & Lewis, A. (2022), *"CMB lensing from Planck PR4 maps,"* Journal of Cosmology and Astroparticle Physics, **2022**(09), 039 (`doi:10.1088/1475-7516/2022/09/039`, `arXiv:2206.07773`).
- **Original Archive:** ESA Planck Legacy Archive (`http://pla.esac.esa.int`), `cmbant/CosmoMC` (`data/planck_lensing_2018`), and Official `carronj/planck_PR4_lensing` GitHub Repository (`https://github.com/carronj/planck_PR4_lensing`).

## 7. SDSS-IV BOSS DR12 + eBOSS DR16 Full-Shape Consensus `BAO + RSD` & DESI DR2 Covariance Matrices
- **Files (`13` official `CobayaSampler/bao_data` likelihood & covariance files in `eboss_dr16/`):**
  - `eboss_dr16/sdss_DR16_BAOplus_LRG_FSBAO_DMDHfs8.dat` (`9` full-shape `(D_M/r_d, D_H/r_d, f\sigma_8)` consensus points at $z = 0.38, 0.51, 0.698$, SHA-256: `a098ea4df320ac1c18a9404237a75ae26953e16403a20294beb1d9573be33c56`) & `eboss_dr16/sdss_DR16_BAOplus_LRG_FSBAO_DMDHfs8_covtot.txt` (`9 × 9` covariance, SHA-256: `409cabbf4ccf6993053427f5a34d52e6557f2429c17777267459471180e72f96`)
  - `eboss_dr16/sdss_DR16_BAOplus_QSO_FSBAO_DMDHfs8.dat` (`3` full-shape `(D_M/r_d, D_H/r_d, f\sigma_8)` consensus points at $z = 1.48$, SHA-256: `cddd6cbbca7dadc910a5e8742f1f2144c066cb347b8ba03ae0bd4876fa06d8ed`) & `eboss_dr16/sdss_DR16_BAOplus_QSO_FSBAO_DMDHfs8_covtot.txt` (`3 × 3` covariance, SHA-256: `88f844447fb546792769cdf09b4df7b7a7f77a948f02ef371f54a6f7dddb3d41`)
  - `eboss_dr16/sdss_DR12Consensus_final.dat` (SHA-256: `eae45d2629dc1214b351716b3ff9a6f5a22f170b71e3d0e93aeeddc169d80e30`) & `eboss_dr16/final_consensus_covtot_dM_Hz_fsig.txt` (`9 × 9` BOSS DR12 consensus covariance, SHA-256: `dea6d8d4893d2b84772f9b83d0653bf7d4ee81a0aeb63ce04859e20d0ad3a289`)
  - `eboss_dr16/desi_gaussian_bao_ALL_GCcomb_mean.txt` (SHA-256: `9ac154ab583ce759c0f7eef3c978c7c70a6ead2d18774caceadf1a350a640585`), `eboss_dr16/desi_gaussian_bao_ALL_GCcomb_cov.txt` (`13 × 13` DESI DR2 covariance, SHA-256: `252a143274c8a07c78694c119617d36594f6d7965d00319ca611c6ffb886e509`), plus BAO-only `sdss_DR16_LRG_BAO_DMDH*`, `sdss_DR16_QSO_BAO_DMDH*`, and `sdss_MGS_prob.txt`
- **Authors & Credit:** The SDSS-III BOSS, SDSS-IV eBOSS, and DESI Collaborations
- **Required Citations:**
  - Alam, S., Ata, M., Bailey, S., et al. (BOSS Collaboration) (2017), *"The clustering of galaxies in the completed SDSS-III Baryon Oscillation Spectroscopic Survey: cosmological analysis of the DR12 galaxy sample,"* Monthly Notices of the Royal Astronomical Society, **470**, 2617 (`doi:10.1093/mnras/stx721`, `arXiv:1607.03155`).
  - Alam, S., Aubert, M., Avila, S., et al. (eBOSS Collaboration) (2021), *"Completed SDSS-IV extended Baryon Oscillation Spectroscopic Survey: Cosmological implications from two decades of spectroscopic surveys at the Apache Point Observatory,"* Physical Review D, **103**, 083533 (`doi:10.1103/PhysRevD.103.083533`, `arXiv:2007.08991`).
  - DESI Collaboration (Abdul-Karim, M., et al.) (2025), *"DESI DR2 Results II: Measurements of Baryon Acoustic Oscillations and Cosmological Constraints,"* `arXiv:2503.14738`.
- **Original Archive:** Official SDSS-IV eBOSS Likelihood Repository & `CobayaSampler/bao_data` (`https://github.com/CobayaSampler/bao_data`).

## 8. Planck PR4 (`NPIPE`) `HiLLiPoP v4.2`, `LoLLiPoP` & Tristram et al. (2024) Posterior Covariances
- **Files (`planck_pr4/`):**
  - `planck_pr4/planck_2020_hillipop_TT_bin_v4.2.tar.gz` (`31,070,686` bytes, SHA-256: `ca60355988c59cfcceedeef91d03d675d3bd626d0da8a3a6a5fe6bc374b80e3f`; `36` split-frequency `Xpol` cross-spectrum FITS files across `100A/B`, `143A/B`, `217A/B`, `8` PR4 foreground templates, `binning_v4.2.fits`, and `1,646 × 1,646` binned inverse covariance matrix `invfll_PR4_v4.2_TT_bin.fits` across $30 \le \ell \le 2500$)
  - `planck_pr4/planck_2020_lollipop.tar.gz` (`6,217,890` bytes, SHA-256: `115564f7acc239f1d47ecac264c93baa702f15f814497211bd24f7ebf9f19a3c`; low-$\ell$ `NPIPE` offset-Hamimeche–Lewis polarization spectra `cl_lolEB_NPIPE.dat`, fiducial spectrum, and `EE/BB/EB` covariance `clcov_lolEB_NPIPE.fits` across $2 \le \ell \le 30$)
  - `planck_pr4/tristram2024_chains/hlpTTTEEE_lowT_lolE.covmat` (SHA-256: `ce4901a0033ede30bcf262e4b77ac1cc2367274b9c23e8924918d2fec237c36b`), `hlpTTTEEE_lowT_lolE_lensing.covmat` (SHA-256: `91106de538718ea007ae9d6a5a92f122ac61151d5e3b814b3604fd455d214aa5`), `hlpTTTEEE_lowT_lolE_Alens.covmat` (SHA-256: `1928ec339f992e4e4c3f440ef8ce8a7dd718a0e2249896c6c10b84c3dc494db6`), corresponding `.updated.yaml` run specifications, and `tristram2024_pr4_posterior_summary.json` (SHA-256: `6243c3c40343100a2c9d512344e10ac7bf212f1f24485d69965bdbac0b545487`, distilled from the official NERSC `Tristram23` MCMC chains with upstream tarball SHA-256 digests recorded)
- **Authors & Credit:** Matthieu Tristram, Anthony J. Banday, Marian Douspis, Xavier Garrido, Krzysztof M. Górski, Sophie Henrot-Versillé, Lukas T. Hergt, Savvas Ilić, Reijo Keskitalo, Guilaine Lagache, Charles R. Lawrence, Bruce Partridge, Douglas Scott, and the Planck / `NPIPE` Collaboration
- **Required Citations:**
  - Tristram, M., Banday, A. J., Douspis, M., et al. (2024), *"Cosmological parameters derived from the final Planck data release (PR4),"* Astronomy & Astrophysics, **682**, A37 (`doi:10.1051/0004-6361/202348015`, `arXiv:2309.10034`).
  - Planck Collaboration (Akrami, Y., et al.) (2020), *"Planck intermediate results. LVII. Joint Planck LFI and HFI data processing,"* Astronomy & Astrophysics, **643**, A42 (`doi:10.1051/0004-6361/202038073`, `arXiv:2007.04997`).
- **Original Archive:** NERSC Planck PR4 Portal (`https://portal.nersc.gov/cfs/cmb/planck2020/`), `planck-npipe/hillipop` (`https://github.com/planck-npipe/hillipop`), and `planck-npipe/lollipop` (`https://github.com/planck-npipe/lollipop`).

## 9. Atacama Cosmology Telescope Data Release 6 (`ACT DR6` High-$\ell$ `TT+TE+EE` & CMB Lensing `v1.2`)
- **Files (`act_dr6/`):**
  - `act_dr6/dr6_data_cmbonly.tar.gz` (`286,990` bytes, SHA-256: `3f057c2569211ada03759530b74848b322edc3d68d66b6b8c2db0679547dbbd8`; contains `v1.0/dr6_data_cmbonly.fits`, SHA-256: `c887dc9178d81f5e5e0ce76eca0cd3c9f089056630ab78a1cc4bb28ff8751c29`, `135` foreground-marginalized `TT + TE + EE` bandpowers across $600 \le \ell \le 6500$, `8,500`-multipole bandpower window matrices $W_{b\ell}$ up to $\ell = 8501$, and full `135 × 135` covariance matrix)
  - `act_dr6/lensing_v1.2/*` (`13` official CMB-marginalized lensing bandpower, binning matrix, `ACT` and `ACT+Planck` covariance matrix, and unit-test fiducial spectrum files from `ACT_dr6_likelihood_v1.2.tgz`; `clkk_bandpowers_act.txt` SHA-256: `7660d216c48aa639dd374a6284b927a2821427fca8e98a3a7845da47c16806ae`, `covmat_actplanck_cmbmarg.txt` SHA-256: `50900b99f89c3c6a8cfeab2c56d34daf88070ff504a77236a4a51c5e08844210`)
- **Authors & Credit:** The Atacama Cosmology Telescope (ACT) Collaboration (Thibaut Louis, Erminia Calabrese, Hidde T. Jense, Mathew S. Madhavacheril, Frank J. Qu, et al.)
- **Required Citations:**
  - Louis, T., La Posta, A., Atkins, Z., et al. (ACT Collaboration) (2025), *"The Atacama Cosmology Telescope: DR6 Power Spectra, Likelihoods and $\Lambda$CDM Parameters,"* `arXiv:2503.14452`.
  - Calabrese, E., Hill, J. C., Jense, H. T., et al. (ACT Collaboration) (2025), *"The Atacama Cosmology Telescope: DR6 Constraints on Extended Cosmological Models,"* `arXiv:2503.14454`.
  - Madhavacheril, M. S., Qu, F. J., Sherwin, B. D., et al. (ACT Collaboration) (2024), *"The Atacama Cosmology Telescope: DR6 Gravitational Lensing Map and Cosmological Parameters,"* The Astrophysical Journal, **962**, 113 (`doi:10.3847/1538-4357/acff5f`, `arXiv:2304.05203`).
  - Qu, F. J., Sherwin, B. D., Madhavacheril, M. S., et al. (ACT Collaboration) (2024), *"The Atacama Cosmology Telescope: A Measurement of the DR6 CMB Lensing Power Spectrum and Its Implications for Structure Growth,"* The Astrophysical Journal, **962**, 112 (`doi:10.3847/1538-4357/acfe06`, `arXiv:2304.05202`).
- **Original Archive:** NASA LAMBDA ACT DR6 Archive (`https://lambda.gsfc.nasa.gov/product/act/actadv_prod_table.html`), `ACTCollaboration/DR6-ACT-lite` (`https://github.com/ACTCollaboration/DR6-ACT-lite`), and `ACTCollaboration/act_dr6_lenslike` (`https://github.com/ACTCollaboration/act_dr6_lenslike`).

## 10. Solar System `r`-Process Isotopic Residuals, `AT2017gfo` (`GW170817`) Multi-Band / Bolometric Light Curves & `AME2020 + NUBASE2020` Waiting-Point Benchmarks
- **Files (`rprocess_at2017gfo/`):**
  - `rprocess_at2017gfo/prantzos2020_solar_rprocess_isotopes.csv` (`174` stable Solar System isotopes across $69 \le A \le 209$ extracted from Table B1 of Prantzos et al. 2020, `arXiv:1911.02545`, listing Lodders 2009 solar abundances $N_\odot$ and isotopic $s$- and $r$-process fractions from Sneden, Cowan & Gallino 2008, Goriely 1999, and Prantzos et al. 2020; SHA-256: `2e33f55c6c34f07d4f84251144ee22e563678d1538b1696a781ed0415facb768`)
  - `rprocess_at2017gfo/waxman2018_at2017gfo_bolometric.csv` (`21` bolometric epochs across $0.5\text{ d} \le t \le 16.5\text{ d}$ with $L_{\text{int}}, L_{\text{bb}}, T_{\text{eff}}, R_{\text{phot}}$ and $1\sigma$ uncertainties extracted from Table 3 of Waxman et al. 2018, `arXiv:1711.09638`; SHA-256: `9181875077a3d439af1f18e8fc816af528fcd2f7f1250a1f29b1eb7393839c4e`)
  - `rprocess_at2017gfo/villar2017_at2017gfo_photometry.csv` (`519` homogenized UV/Optical/NIR AB photometric detections of `AT2017gfo` across `u, g, r, i, z, y, J, H, K_s` extracted from `phot_table.dat` of Villar et al. 2017, `arXiv:1710.11576`; SHA-256: `6b90adbbf10d9bea9c4d276b85e7d0605e50d65d648109a15da16ea9563fc088`)
  - `rprocess_at2017gfo/ame2020_nubase2020_waiting_points.csv` (`94` neutron-rich $N = 48\text{–}52, 80\text{–}84, 124\text{–}128$ waiting-point isotones and neighbors extracted strictly for post-solve validation from IAEA AMDC `mass_1.mas20.txt` and `nubase_4.mas20.txt`; SHA-256: `083ce74cd983bbbafb3838966cd9435ee00a65d3ef0dcf7b233ef7dd72c32293`)
- **Authors & Credit:** Nikos Prantzos, Carlos Abia, Sergio Cristallo, Marco Limongi, & Alessandro Chieffi; Christopher Sneden, John J. Cowan, & Roberto Gallino; Stephane Goriely; Eli Waxman, Eran O. Ofek, Doron Kushnir, & Avishay Gal-Yam; V. Ashley Villar, Edo Berger, Matt Nicholl, Brian D. Metzger, Daniel Kasen, Maria R. Drout, Stephen J. Smartt, et al.; and Meng Wang, W. J. Huang, Filip G. Kondev, Georges Audi, & Sarah Naimi (IAEA Atomic Mass Data Center)
- **Required Citations:**
  - Prantzos, N., Abia, C., Cristallo, S., Limongi, M., & Chieffi, A. (2020), *"Chemical evolution with rotating massive star yields II. A new assessment of the solar s- and r-process components,"* Monthly Notices of the Royal Astronomical Society, **491**, 1832 (`doi:10.1093/mnras/stz3154`, `arXiv:1911.02545`).
  - Sneden, C., Cowan, J. J., & Gallino, R. (2008), *"Neutron-Capture Elements in the Early Galaxy,"* Annual Review of Astronomy and Astrophysics, **46**, 241 (`doi:10.1146/annurev.astro.46.060407.145207`, `arXiv:0809.3446`); Goriely, S. (1999), Astronomy & Astrophysics, **342**, 881.
  - Waxman, E., Ofek, E. O., Kushnir, D., & Gal-Yam, A. (2018), *"Constraints on the ejecta of the GW170817 neutron star merger from its electromagnetic emission,"* Monthly Notices of the Royal Astronomical Society, **481**, 3423 (`doi:10.1093/mnras/sty2441`, `arXiv:1711.09638`).
  - Villar, V. A., Guillochon, J., Berger, E., Metzger, B. D., Kasen, D., et al. (2017), *"The Combined Ultraviolet, Optical, and Near-Infrared Light Curves of the Kilonova Associated with the Binary Neutron Star Merger GW170817: Unified Data Set, Analytic Models, and Physical Implications,"* The Astrophysical Journal Letters, **851**, L21 (`doi:10.3847/2041-8213/aa9c84`, `arXiv:1710.11576`); Drout, M. R., et al. (2017), *Science*, **358**, 1570 (`arXiv:1710.05443`); Smartt, S. J., et al. (2017), *Nature*, **551**, 75 (`arXiv:1710.05841`).
  - Wang, M., Huang, W. J., Kondev, F. G., Audi, G., & Naimi, S. (2021), *"The AME 2020 atomic mass evaluation (II),"* Chinese Physics C, **45**, 030003 (`doi:10.1088/1674-1137/abddaf`); Kondev, F. G., Wang, M., Huang, W. J., Naimi, S., & Audi, G. (2021), *"The NUBASE2020 evaluation of nuclear physics properties,"* Chinese Physics C, **45**, 030001 (`doi:10.1088/1674-1137/abddae`).
- **Original Archive:** arXiv e-Print Source Archives (`arXiv:1911.02545`, `arXiv:1711.09638`, `arXiv:1710.11576`), Open Kilonova Catalog, and IAEA Nuclear Data Services Atomic Mass Data Center (`https://www-nds.iaea.org/amdc/`).

## 11. South Pole Telescope `SPT-3G D1` `TT+TE+EE` `candl` Foreground-Marginalized `T&E-lite` Likelihood (`400 <= ell <= 4000`)
- **Files (`spt3g_d1/`):**
  - `spt3g_d1/spt3g_d1_tne_lite.tar.gz` (`9` official `candl` files: `spt3g_d1_tne_lite.yaml`, `SPALite.yaml`, `bandpowers.txt` [`196` `TT+TE+EE` bins], `covariance.bin` [`196 x 196` `float64` full covariance], `windows/window_TT.txt`, `windows/window_TE.txt`, `windows/window_EE.txt`, `fiducial_Cosmo.txt`, and `unit_test_Dl.txt`; see `spt3g_d1/README_PROVENANCE.md` for full per-file SHA-256 checksums and chronological disclosure).
- **Authors & Credit:** The South Pole Telescope (`SPT-3G`) Collaboration (Etienne Camphuis, Lennart Balkenhol, Fei Ge, Zhaodi Pan, Daley Quan, et al.)
- **Required Citations:**
  - Camphuis, E., Balkenhol, L., Ge, F., et al. (SPT-3G Collaboration) (2025), *"SPT-3G D1: CMB temperature and polarization power spectra and cosmology from 2019 and 2020 observations of the SPT-3G Main field,"* `arXiv:2506.20707`.
  - Balkenhol, L., Trendafilova, C., Benabed, K., & Galli, S. (2024), *"candl: cosmic microwave background analysis with a differentiable likelihood,"* Astronomy & Astrophysics, **686**, A10 (`doi:10.1051/0004-6361/202348573`, `arXiv:2401.13433`).
- **Original Archive:** Official SPT Collaboration `candl_data` Repository (`https://github.com/SouthPoleTelescope/spt_candl_data`, MIT License).
