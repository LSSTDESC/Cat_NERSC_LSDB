"""GW localization handling: fetch from GraceDB, credible regions, 3D dP/dV."""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import astropy_healpix as ah
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from ligo.skymap import distance as ligo_distance
from ligo.skymap.io import read_sky_map
from mocpy import MOC

log = logging.getLogger(__name__)

GRACEDB_BASE = "https://gracedb.ligo.org/api"

#: Catalogue of confirmed detections, which maps a "GW" name to its GraceDB id.
GWOSC_BASE = "https://gwosc.org/eventapi/json"

#: GWTC-1 (O1/O2) sky maps.  Those detections predate superevents -- GWOSC
#: maps them to a GraceDB *event* id, and /api/events/ refuses anonymous
#: requests -- so the LVC data release on the DCC is the public source.
GWTC1_SKYMAP_BASE = "https://dcc.ligo.org/public/0157/P1800381/007"

#: Skymap files we prefer, best first, as :mod:`fnmatch` patterns matched
#: case-insensitively.  Parameter-estimation maps supersede the low-latency
#: BAYESTAR map, and the ``PublicationSamples`` map accompanying a GWTC paper
#: supersedes both -- for several confirmed events it is the *only* map
#: GraceDB carries.  ``.multiorder.fits`` beats the flattened ``.fits.gz``
#: because it keeps full resolution where the posterior is sharp.  The two
#: catch-alls at the end keep an unusually named map usable; the chosen file
#: is always logged.
SKYMAP_PREFERENCE = (
    "*PublicationSamples.multiorder.fits",
    "Bilby.multiorder.fits",
    "*Bilby*.multiorder.fits",
    "LALInference.multiorder.fits",
    "*LALInference*.multiorder.fits",
    "*PublicationSamples*.fits.gz",
    "Bilby.fits.gz",
    "*Bilby*.fits.gz",
    "LALInference.fits.gz",
    "*LALInference*.fits.gz",
    "bayestar.multiorder.fits",
    "bayestar.fits.gz",
    "*.multiorder.fits",
    "*.fits.gz",
)

SUPEREVENT_RE = re.compile(r"^[SMTG]\d{6}[a-z]+$")

#: A confirmed detection: "GW" plus the date, optionally with the UTC time
#: that distinguishes two detections on the same day (GW190521 vs
#: GW190521_074359).
GW_NAME_RE = re.compile(r"^GW\d{6}(?:_\d{6})?$", re.IGNORECASE)


def select_skymap(available, preference=SKYMAP_PREFERENCE) -> str | None:
    """The best-ranked file name in ``available``, or None if nothing fits."""
    lowered = {name.lower(): name for name in available}
    for pattern in preference:
        hits = sorted(
            original
            for low, original in lowered.items()
            if fnmatch.fnmatchcase(low, pattern.lower())
        )
        if hits:
            return hits[0]
    return None


def default_cache_dir() -> Path:
    return Path(os.environ.get("GWHOST_CACHE", Path.home() / ".cache" / "gwhost"))


def _http_get(url: str, timeout: float = 120.0) -> bytes:
    import requests

    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def list_gracedb_files(superevent_id: str, timeout: float = 120.0) -> dict[str, str]:
    """Return the ``{filename: url}`` map GraceDB publishes for a superevent."""
    url = f"{GRACEDB_BASE}/superevents/{superevent_id}/files/"
    payload = json.loads(_http_get(url, timeout=timeout))
    # GraceDB lists both "name" and versioned "name,N" keys; keep the
    # unversioned aliases, which always point at the latest revision.
    return {k: v for k, v in payload.items() if k and "," not in k}


def fetch_gracedb_skymap(
    superevent_id: str,
    filename: str | None = None,
    cache_dir: Path | None = None,
    refresh: bool = False,
    timeout: float = 300.0,
) -> Path:
    """Download a localization file for ``superevent_id`` and return its path.

    With no ``filename``, the highest-ranked entry of
    :data:`SKYMAP_PREFERENCE` that GraceDB actually offers is used.
    """
    cache_dir = Path(cache_dir or default_cache_dir()) / "skymaps"
    cache_dir.mkdir(parents=True, exist_ok=True)

    available = list_gracedb_files(superevent_id, timeout=timeout)
    if filename is None:
        filename = select_skymap(available)
        if filename is None:
            fits_files = sorted(k for k in available if k.endswith((".fits", ".fits.gz")))
            raise RuntimeError(
                f"No recognised skymap for {superevent_id}. "
                f"FITS files present: {fits_files or 'none'}"
            )
    elif filename not in available:
        raise RuntimeError(
            f"{filename!r} is not published for {superevent_id}. "
            f"Available: {sorted(available)}"
        )

    dest = cache_dir / f"{superevent_id}_{filename}"
    if dest.exists() and not refresh:
        log.info("Using cached skymap %s", dest)
        return dest

    log.info("Downloading %s for %s", filename, superevent_id)
    dest.write_bytes(_http_get(available[filename], timeout=timeout))
    return dest


@dataclass(frozen=True)
class GWEvent:
    """A confirmed detection as the GWOSC event catalogue describes it."""

    name: str  # GWOSC common name, e.g. "GW190814"
    gracedb_id: str  # "S190814bv" from O3 on; a GraceDB event id for GWTC-1
    catalog: str  # e.g. "GWTC-2.1-confident"
    version: int

    @property
    def has_superevent(self) -> bool:
        """Whether GraceDB will serve this event's files anonymously."""
        return bool(SUPEREVENT_RE.match(self.gracedb_id))


def _gwosc_name_candidates(name: str):
    """Names to try against GWOSC, which indexes on the common name.

    That name carries the UTC time only where it has to tell two detections
    on one day apart: GW230529_181500 keeps it, GW190814_211039 is published
    as plain GW190814.  Accept either spelling from the user.
    """
    yield name
    stem, _, suffix = name.partition("_")
    if suffix:
        yield stem


def _preferred_catalog_entry(records):
    """The catalogue release to believe when a detection appears in several.

    GWOSC indexes independent reanalyses (IAS-O3a and the like) alongside the
    LVK catalogues, and their version numbers share a sequence, so ranking on
    version alone can hand a third-party entry the final say.  Prefer an
    official GWTC release, then the most recent version within it.
    """
    records = list(records)
    official = [r for r in records if str(r.get("catalog.shortName", "")).startswith("GWTC")]
    return max(official or records, key=lambda rec: rec.get("version") or 0)


def resolve_gw_event(name: str, timeout: float = 60.0) -> GWEvent:
    """Look a confirmed detection up in the GWOSC event catalogue."""
    import requests

    tried = []
    for candidate in _gwosc_name_candidates(name):
        tried.append(candidate)
        resp = requests.get(f"{GWOSC_BASE}/event/{candidate}/", timeout=timeout)
        if resp.status_code == 404:
            continue
        resp.raise_for_status()
        events = resp.json().get("events") or {}
        if not events:
            continue
        record = _preferred_catalog_entry(events.values())
        return GWEvent(
            name=str(record.get("commonName") or candidate),
            gracedb_id=str(record["gracedb_id"]),
            catalog=str(record.get("catalog.shortName") or "?"),
            version=int(record.get("version") or 0),
        )
    raise RuntimeError(
        f"{name!r} is not in the GWOSC event catalogue (tried {', '.join(tried)}). "
        "Confirmed detections are named like GW190814 or GW230529_181500; "
        "for a candidate still under review, pass its superevent id instead."
    )


def fetch_gwtc1_skymap(
    name: str,
    filename: str | None = None,
    cache_dir: Path | None = None,
    refresh: bool = False,
    timeout: float = 300.0,
) -> Path:
    """Download an O1/O2 localization from the public GWTC-1 data release."""
    cache_dir = Path(cache_dir or default_cache_dir()) / "skymaps"
    cache_dir.mkdir(parents=True, exist_ok=True)

    filename = filename or f"{name}_skymap.fits.gz"
    dest = cache_dir / filename
    if dest.exists() and not refresh:
        log.info("Using cached skymap %s", dest)
        return dest

    log.info("Downloading %s from the GWTC-1 data release", filename)
    dest.write_bytes(_http_get(f"{GWTC1_SKYMAP_BASE}/{filename}", timeout=timeout))
    return dest


@dataclass
class PixelLookup:
    """Per-coordinate skymap quantities, all arrays of the same length."""

    prob_density: np.ndarray  # posterior probability per steradian
    distmu: np.ndarray  # Mpc
    distsigma: np.ndarray  # Mpc
    distnorm: np.ndarray  # Mpc^-2
    credible_level_2d: np.ndarray  # smallest sky credible region containing the point
    index: np.ndarray  # row index into the multi-order skymap table
    inside: np.ndarray  # False where the point falls outside the map's coverage


@dataclass
class GWSkymap:
    """A LIGO/Virgo/KAGRA 3D localization, held in multi-order (MOC) form."""

    table: Table
    event_id: str
    source: str = ""

    level: np.ndarray = field(init=False, repr=False)
    ipix: np.ndarray = field(init=False, repr=False)
    area_sr: np.ndarray = field(init=False, repr=False)
    prob: np.ndarray = field(init=False, repr=False)
    prob_density: np.ndarray = field(init=False, repr=False)

    # Level 29 is the deepest HEALPix level representable in a 64-bit UNIQ
    # index; multi-order maps are looked up by nesting into this common grid.
    MAX_LEVEL = 29

    def __post_init__(self):
        uniq = np.asarray(self.table["UNIQ"]).astype(np.int64)
        self.level, self.ipix = ah.uniq_to_level_ipix(uniq)
        self.area_sr = ah.nside_to_pixel_area(ah.level_to_nside(self.level)).to_value(u.sr)
        self.prob_density = np.asarray(self.table["PROBDENSITY"], dtype=float)
        self.prob = self.prob_density * self.area_sr

        total = self.prob.sum()
        if not np.isclose(total, 1.0, rtol=1e-3):
            log.warning("Skymap probability sums to %.6f, renormalising", total)
            self.prob = self.prob / total
            self.prob_density = self.prob_density / total

        # Sorted level-29 start index of each multi-order cell, for point lookup.
        self._nest29 = self.ipix.astype(np.int64) * (
            1 << (2 * (self.MAX_LEVEL - self.level.astype(np.int64)))
        )
        self._sorter = np.argsort(self._nest29)

        self._density_order = np.argsort(-self.prob_density)
        self._cum_prob = np.cumsum(self.prob[self._density_order])

    # ---------------------------------------------------------------- loading

    @classmethod
    def from_file(cls, path: str | Path, event_id: str | None = None) -> GWSkymap:
        path = Path(path)
        table = read_sky_map(str(path), moc=True, distances=True)
        if not {"DISTMU", "DISTSIGMA", "DISTNORM"} <= set(table.colnames):
            raise ValueError(
                f"{path} has no 3D distance information (columns: {table.colnames}). "
                "A DISTMU/DISTSIGMA/DISTNORM skymap is required for 3D ranking."
            )
        return cls(
            table=table,
            event_id=event_id or str(table.meta.get("objid") or path.stem),
            source=str(path),
        )

    @classmethod
    def from_gracedb(
        cls,
        superevent_id: str,
        filename: str | None = None,
        cache_dir: Path | None = None,
        refresh: bool = False,
    ) -> GWSkymap:
        path = fetch_gracedb_skymap(
            superevent_id, filename=filename, cache_dir=cache_dir, refresh=refresh
        )
        return cls.from_file(path, event_id=superevent_id)

    @classmethod
    def from_gw_name(
        cls,
        name: str,
        filename: str | None = None,
        cache_dir: Path | None = None,
        refresh: bool = False,
    ) -> GWSkymap:
        """Load a confirmed detection by its ``GW`` name, e.g. ``GW190814``."""
        event = resolve_gw_event(name)
        log.info(
            "%s resolves to GraceDB %s (GWOSC %s v%d)",
            event.name,
            event.gracedb_id,
            event.catalog,
            event.version,
        )
        if event.has_superevent:
            path = fetch_gracedb_skymap(
                event.gracedb_id, filename=filename, cache_dir=cache_dir, refresh=refresh
            )
        else:
            path = fetch_gwtc1_skymap(
                event.name, filename=filename, cache_dir=cache_dir, refresh=refresh
            )
        return cls.from_file(path, event_id=event.name)

    @classmethod
    def load(cls, target: str, **kwargs) -> GWSkymap:
        """Load a local file, a confirmed ``GW`` detection, or a superevent id."""
        if Path(target).expanduser().exists():
            return cls.from_file(Path(target).expanduser())
        if GW_NAME_RE.match(target):
            return cls.from_gw_name(target, **kwargs)
        if not SUPEREVENT_RE.match(target):
            log.warning(
                "%r is neither a GW name nor a superevent id; trying GraceDB anyway", target
            )
        return cls.from_gracedb(target, **kwargs)

    # ------------------------------------------------------------- properties

    @property
    def distmu(self) -> np.ndarray:
        return np.asarray(self.table["DISTMU"], dtype=float)

    @property
    def distsigma(self) -> np.ndarray:
        return np.asarray(self.table["DISTSIGMA"], dtype=float)

    @property
    def distnorm(self) -> np.ndarray:
        return np.asarray(self.table["DISTNORM"], dtype=float)

    @property
    def dist_mean(self) -> float:
        mean, _ = ligo_distance.parameters_to_marginal_moments(
            self.prob, self.distmu, self.distsigma
        )
        return float(mean)

    @property
    def dist_std(self) -> float:
        _, std = ligo_distance.parameters_to_marginal_moments(
            self.prob, self.distmu, self.distsigma
        )
        return float(std)

    @property
    def instruments(self) -> str:
        inst = self.table.meta.get("instruments") or []
        return ",".join(sorted(inst)) if not isinstance(inst, str) else inst

    # --------------------------------------------------------- sky localization

    def credible_area_deg2(self, prob: float) -> float:
        n = self._n_cells_for(prob)
        return float(self.area_sr[self._density_order][:n].sum() * (180.0 / np.pi) ** 2)

    def _n_cells_for(self, prob: float) -> int:
        if not 0.0 < prob <= 1.0:
            raise ValueError(f"credible level must be in (0, 1], got {prob}")
        return int(np.searchsorted(self._cum_prob, prob)) + 1

    def credible_moc(self, prob: float) -> MOC:
        """Greedy credible region at level ``prob``, as a MOC.

        Cells are added in order of decreasing posterior density until the
        enclosed probability first reaches ``prob``.
        """
        sel = self._density_order[: self._n_cells_for(prob)]
        return MOC.from_healpix_cells(
            self.ipix[sel].astype(np.int64),
            self.level[sel].astype(np.int64),
            int(self.level.max()),
        )

    def distance_quantiles(self, quantiles) -> np.ndarray:
        """Quantiles of the distance posterior marginalised over the whole sky."""
        q = np.atleast_1d(np.asarray(quantiles, dtype=float))
        return np.asarray(
            ligo_distance.marginal_ppf(q, self.prob, self.distmu, self.distsigma, self.distnorm),
            dtype=float,
        )

    def distance_range(self, prob: float = 0.9973, pad: float = 0.1) -> tuple[float, float]:
        """A generous distance shell to pre-filter the galaxy catalogue on.

        Wider than the requested credible level: the shell only has to be a
        superset of the region that can carry non-negligible 3D probability,
        and galaxies have their own distance errors on top of it.
        """
        tail = 0.5 * (1.0 - prob)
        lo, hi = self.distance_quantiles([tail, 1.0 - tail])
        span = hi - lo
        return max(0.0, float(lo - pad * span)), float(hi + pad * span)

    # ------------------------------------------------------------ point lookup

    def lookup(self, ra, dec) -> PixelLookup:
        """Look up the multi-order cell containing each ``(ra, dec)`` in degrees."""
        ra = np.atleast_1d(np.asarray(ra, dtype=float))
        dec = np.atleast_1d(np.asarray(dec, dtype=float))
        match = ah.lonlat_to_healpix(
            ra * u.deg, dec * u.deg, ah.level_to_nside(self.MAX_LEVEL), order="nested"
        ).astype(np.int64)
        pos = np.searchsorted(self._nest29, match, side="right", sorter=self._sorter) - 1
        idx = self._sorter[np.clip(pos, 0, len(self._sorter) - 1)]

        # searchsorted only finds the cell with the largest start index at or
        # below the point; for a full-sky LVK map that cell always contains it,
        # but check the cell's extent anyway so a partial map cannot silently
        # attribute a point to a neighbouring cell.
        cell_span = 1 << (2 * (self.MAX_LEVEL - self.level[idx].astype(np.int64)))
        inside = (pos >= 0) & (match >= self._nest29[idx]) & (match < self._nest29[idx] + cell_span)
        if not inside.all():
            log.warning(
                "%d of %d positions fall outside the skymap's coverage",
                int((~inside).sum()),
                len(inside),
            )

        # Rank of each cell in the greedy density ordering -> 2D credible level.
        rank = np.empty(len(self.prob_density), dtype=np.int64)
        rank[self._density_order] = np.arange(len(self.prob_density))
        credible_2d = np.where(inside, self._cum_prob[rank[idx]], np.nan)

        return PixelLookup(
            prob_density=np.where(inside, self.prob_density[idx], 0.0),
            distmu=np.where(inside, self.distmu[idx], np.nan),
            distsigma=np.where(inside, self.distsigma[idx], np.nan),
            distnorm=np.where(inside, self.distnorm[idx], 0.0),
            credible_level_2d=credible_2d,
            index=idx,
            inside=inside,
        )

    def dp_dv(self, ra, dec, dist, dist_err=None, lookup: PixelLookup | None = None):
        """Posterior probability per unit volume, in Mpc^-3.

        The LVK 3D localization is the ansatz of Singer et al. (2016): along
        each line of sight ``n``,

            p(r | n) = DISTNORM(n) * r^2 * N(r; DISTMU(n), DISTSIGMA(n)),

        normalised over ``r > 0``.  The volumetric density
        ``dP/dV = rho(n) * p(r|n) / r^2`` therefore reduces to

            dP/dV = PROBDENSITY(n) * DISTNORM(n) * N(r; DISTMU, DISTSIGMA)

        with the ``r^2`` cancelling exactly.

        With ``dist_err`` given, the galaxy's own distance is treated as a
        Gaussian likelihood truncated to ``r > 0`` and marginalised over.  The
        product of two Gaussians is a third, so the integral is closed form:

            <dP/dV> = PROBDENSITY * DISTNORM * N(D; DISTMU, sqrt(s_l^2 + s_g^2))
                      * Phi(m / s) / Phi(D / s_g)

        where ``s^-2 = s_l^-2 + s_g^-2`` and ``m = s^2 (DISTMU/s_l^2 + D/s_g^2)``.
        The two ``Phi`` factors are the ``r > 0`` truncation, and matter: for
        sightlines where the ansatz is broad compared with its mean they reach
        the ten-per-cent level, so they are not dropped.
        """
        from scipy.special import ndtr

        lk = lookup if lookup is not None else self.lookup(ra, dec)
        d = np.atleast_1d(np.asarray(dist, dtype=float))
        sigma_los = lk.distsigma

        if dist_err is None:
            sigma_gal = np.zeros_like(d)
        else:
            sigma_gal = np.clip(
                np.nan_to_num(np.atleast_1d(np.asarray(dist_err, dtype=float)), nan=0.0),
                0.0,
                None,
            )

        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            sigma_tot = np.sqrt(sigma_los**2 + sigma_gal**2)
            gauss = np.exp(-0.5 * ((d - lk.distmu) / sigma_tot) ** 2) / (
                sigma_tot * np.sqrt(2.0 * np.pi)
            )
            out = lk.prob_density * lk.distnorm * gauss

            spread = sigma_gal > 0
            if np.any(spread):
                s2 = np.where(spread, (sigma_los**2 * sigma_gal**2) / sigma_tot**2, 0.0)
                s = np.sqrt(s2)
                m = s2 * (
                    lk.distmu / sigma_los**2
                    + np.divide(d, sigma_gal**2, out=np.zeros_like(d), where=spread)
                )
                correction = np.where(
                    spread,
                    ndtr(np.divide(m, s, out=np.zeros_like(d), where=spread))
                    / ndtr(np.divide(d, sigma_gal, out=np.ones_like(d), where=spread)),
                    1.0,
                )
                out = out * correction

        # Cells with no distance constraint carry DISTMU = inf by convention.
        bad = ~np.isfinite(out) | ~np.isfinite(lk.distmu) | ~np.isfinite(d) | (d <= 0)
        return np.where(bad, 0.0, out)

    def volume_credible_level(self, ra, dec, dist) -> np.ndarray:
        """Smallest 3D credible volume containing each galaxy.

        Delegates to :func:`ligo.skymap.postprocess.crossmatch`, which does the
        full volume rendering, so the numbers are directly comparable to the
        "searched volume" figures quoted in LVK papers.

        Note that crossmatch reads the volume density off a radial grid it
        builds from the distances it is given, so a galaxy's level shifts
        slightly with the span of the rest of the set -- measured at ~0.005
        between a 134-339 Mpc query and an unrestricted one.  That is immaterial
        except for galaxies sitting right on a threshold, where it moves a
        handful either side.
        """
        from ligo.skymap.postprocess import crossmatch

        coords = SkyCoord(
            np.atleast_1d(ra) * u.deg,
            np.atleast_1d(dec) * u.deg,
            distance=np.atleast_1d(dist) * u.Mpc,
        )
        result = crossmatch(self.table, coords)
        return np.asarray(result.searched_prob_vol, dtype=float)

    def summary(self) -> dict:
        return {
            "event_id": self.event_id,
            "source": self.source,
            "instruments": self.instruments,
            "n_moc_cells": len(self.prob),
            "max_level": int(self.level.max()),
            "dist_mean_mpc": self.dist_mean,
            "dist_std_mpc": self.dist_std,
            "area_50_deg2": self.credible_area_deg2(0.5),
            "area_90_deg2": self.credible_area_deg2(0.9),
        }
