"""
Symplectic Phase-Space Field Theory (SPSFT) Public Package Namespace
====================================================================
Provides the canonical `spsft` public API over the core theoretical and
benchmark modules.
"""

from cufd import __acronym__, __theory_name__, __version__
from cufd.theory import (
    A0_THEORETICAL,
    ALPHA_EM_0_DERIVED,
    ALPHA_EM_0_INV_DERIVED,
    C_LIGHT,
    CUFDParameters as SPSFTParameters,
    HBAR,
    KAPPA_UNC_SI,
    L_UV_PLANCK_M,
    M_UV_PLANCK_KG,
    uncertainty_radius_m,
)

__all__ = [
    "__version__",
    "__theory_name__",
    "__acronym__",
    "SPSFTParameters",
    "C_LIGHT",
    "HBAR",
    "ALPHA_EM_0_DERIVED",
    "ALPHA_EM_0_INV_DERIVED",
    "L_UV_PLANCK_M",
    "M_UV_PLANCK_KG",
    "KAPPA_UNC_SI",
    "A0_THEORETICAL",
    "uncertainty_radius_m",
]
