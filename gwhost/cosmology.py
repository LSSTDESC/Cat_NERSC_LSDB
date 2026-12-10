"""Cosmology helpers.

Everything defaults to a flat LambdaCDM cosmology with ``h = 0.7``
(``H0 = 70 km/s/Mpc``, ``Om0 = 0.3``), which is the convention used by the
GW galaxy-targeting literature and by the distance columns of the galaxy
catalogues we query.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM

DEFAULT_H = 0.7
DEFAULT_OM0 = 0.3

#: Absolute magnitude of the Sun, from Willmer (2018), ApJS 236, 47.
#: Vega system for the Johnson/2MASS/WISE bands, AB for SDSS/Gaia.
SOLAR_ABSMAG = {
    "U": 5.61,
    "B": 5.44,
    "V": 4.81,
    "R": 4.43,
    "I": 4.10,
    "J": 3.67,
    "H": 3.32,
    "K": 3.27,
    "Ks": 3.27,
    "W1": 3.24,
    "W2": 3.27,
    "u": 6.39,
    "g": 5.11,
    "r": 4.65,
    "i": 4.53,
    "z": 4.50,
    "G": 4.67,
    "BP": 5.03,
    "RP": 4.10,
}


def get_cosmology(h: float = DEFAULT_H, om0: float = DEFAULT_OM0) -> FlatLambdaCDM:
    """Return the flat LambdaCDM cosmology used throughout the tool."""
    return FlatLambdaCDM(H0=100.0 * h * u.km / u.s / u.Mpc, Om0=om0)


@dataclass(frozen=True)
class DistanceConverter:
    """Fast, vectorised conversion between redshift and luminosity distance.

    ``astropy.cosmology.z_at_value`` is a root finder and is far too slow to
    call once per galaxy, so we tabulate ``D_L(z)`` on a log grid and
    interpolate.  Accuracy is better than 0.01 per cent over the tabulated
    range, which is well inside the distance errors of any galaxy catalogue.
    """

    cosmology: FlatLambdaCDM
    z_min: float = 1e-6
    z_max: float = 3.0
    n_grid: int = 4096

    def _grid(self):
        z = np.geomspace(self.z_min, self.z_max, self.n_grid)
        d = self.cosmology.luminosity_distance(z).to_value(u.Mpc)
        return z, d

    def z_to_distance(self, z):
        """Luminosity distance in Mpc for redshift ``z``."""
        zg, dg = self._grid()
        return np.interp(np.asarray(z, dtype=float), zg, dg, left=np.nan, right=np.nan)

    def distance_to_z(self, dist_mpc):
        """Redshift for luminosity distance ``dist_mpc`` (Mpc)."""
        zg, dg = self._grid()
        return np.interp(np.asarray(dist_mpc, dtype=float), dg, zg, left=np.nan, right=np.nan)


def distance_modulus(dist_mpc):
    """Distance modulus ``5 log10(D / 10 pc)`` for a luminosity distance in Mpc."""
    dist = np.asarray(dist_mpc, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dist > 0, 5.0 * np.log10(dist * 1e6 / 10.0), np.nan)


def absolute_magnitude(app_mag, dist_mpc, extinction=None, k_correction=None):
    """Absolute magnitude from an apparent magnitude and a distance.

    ``extinction`` and ``k_correction`` are optional per-object magnitude
    corrections that are *subtracted* from the apparent magnitude.
    """
    m = np.asarray(app_mag, dtype=float)
    if extinction is not None:
        m = m - np.nan_to_num(np.asarray(extinction, dtype=float))
    if k_correction is not None:
        m = m - np.nan_to_num(np.asarray(k_correction, dtype=float))
    return m - distance_modulus(dist_mpc)


def luminosity_lsun(abs_mag, band):
    """Band luminosity in solar units from an absolute magnitude.

    ``L / L_sun = 10 ** (-0.4 * (M - M_sun))`` using the solar absolute
    magnitudes in :data:`SOLAR_ABSMAG`.
    """
    if band not in SOLAR_ABSMAG:
        raise KeyError(
            f"No solar absolute magnitude known for band {band!r}. "
            f"Known bands: {sorted(SOLAR_ABSMAG)}"
        )
    m = np.asarray(abs_mag, dtype=float)
    return 10.0 ** (-0.4 * (m - SOLAR_ABSMAG[band]))
