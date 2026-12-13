"""Galaxy catalogue access.

Every query returns an LSDB :class:`~lsdb.Catalog`, whichever route the data
came in by:

* **HATS** -- an already-partitioned catalogue, read straight off disk, a
  NERSC path, or an https endpoint (the CDS VizieR HATS service included).
  This is the scalable route and the one to use at NERSC.
* **VizieR** -- for catalogues with no HATS copy anywhere (REGALADE is one),
  the localization region is tiled and pulled through VizieR's indexed cone
  search, then handed to ``lsdb.from_dataframe`` so that everything
  downstream is identical between the two routes.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import astropy_healpix as ah
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from mocpy import MOC

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CatalogSpec:
    """Where a galaxy catalogue lives and what its columns mean."""

    name: str
    description: str
    ra_col: str
    dec_col: str
    vizier_table: str | None = None
    hats_url: str | None = None
    id_col: str | None = None
    dist_col: str | None = None
    dist_err_col: str | None = None
    z_col: str | None = None
    #: column holding log10(M* / Msun)
    log_mass_col: str | None = None
    #: column holding a linear stellar mass, in units of ``mass_scale`` Msun
    mass_col: str | None = None
    mass_scale: float = 1.0
    #: band -> apparent magnitude column
    mag_cols: dict[str, str] = field(default_factory=dict)
    #: E(B-V) column, if the catalogue provides one
    ebv_col: str | None = None
    #: extra columns worth carrying into the output table
    extra_cols: tuple[str, ...] = ()
    #: VizieR filter syntax for the distance column, e.g. "20..200"
    vizier_dist_filter_col: str | None = None
    #: Star/galaxy class column from DES's XGBoost classifier, if the
    #: catalogue carries one.  Integer 0-4 on the same scale as EXT_MASH:
    #: 0 is a high-confidence star and 4 a high-confidence galaxy.  (Note the
    #: companion XGB_PRED runs the other way -- it is the probability of being
    #: a *star*, ~0.98 at EXT_XGB=0 and ~0.002 at EXT_XGB=4.)
    xgb_col: str | None = None
    #: Cones per VizieR request, when this catalogue needs fewer than the
    #: default.  A column filter is only applied when every column is
    #: requested, so a wide table moves a lot of data per row: DES carries 173
    #: columns, and a request for two dozen cones of it is refused outright.
    vizier_batch_size: int | None = None
    #: Set for a catalogue that carries neither distance nor redshift.  Such a
    #: catalogue cannot be ranked in 3D; it falls back to the sky posterior.
    #: Opt in explicitly so a mistyped column name still raises.
    distance_free: bool = False

    def __post_init__(self):
        if self.dist_col is None and self.z_col is None and not self.distance_free:
            raise ValueError(
                f"{self.name}: needs a distance or a redshift column, "
                "or distance_free=True to be ranked on sky position alone"
            )

    @property
    def has_distance(self) -> bool:
        return bool(self.dist_col or self.z_col)

    @property
    def dist_filter_col(self) -> str | None:
        return self.vizier_dist_filter_col or self.dist_col

    def mag_column(self, band: str) -> str:
        """The apparent-magnitude column for ``band``, however it is spelled."""
        for known, column in self.mag_cols.items():
            if known.lower() == band.lower():
                return column
        raise KeyError(
            f"{self.name} has no {band!r} magnitude. "
            f"Available: {', '.join(sorted(self.mag_cols)) or 'none'}"
        )


REGALADE = CatalogSpec(
    name="regalade",
    description=(
        "REGALADE -- Revised Galaxy List for the Advanced Detector Era "
        "(Tranin et al. 2026, A&A 706, A284); ~79.9M galaxies out to 2 Gpc, "
        "stellar masses for 88%"
    ),
    vizier_table="J/A+A/706/A284/regalade",
    ra_col="RAJ2000",
    dec_col="DEJ2000",
    id_col="Name",
    dist_col="Dist",
    dist_err_col="e_Dist",
    z_col="z",
    log_mass_col="logM",
    # REGALADE carries no K magnitude; W1 is its near-IR stellar-mass tracer.
    mag_cols={
        "G": "Gmag",
        "BP": "BPmag",
        "g": "gmag",
        "r": "rmag",
        "i": "imag",
        "z": "zmag",
        "W1": "W1mag",
        "W2": "W2mag",
    },
    ebv_col="E(B-V)",
    extra_cols=("R1", "R2", "PA", "Ndist", "fRel", "fracNearby", "DistMin", "DistMax"),
)

GLADE_PLUS = CatalogSpec(
    name="glade+",
    description=(
        "GLADE+ (Dalya et al. 2022, MNRAS 514, 1403); ~22.5M galaxies, "
        "2MASS K magnitudes and stellar masses"
    ),
    vizier_table="VII/291/gladep",
    ra_col="RAJ2000",
    dec_col="DEJ2000",
    id_col="GLADE+",
    dist_col="dL",
    dist_err_col="e_dL",
    z_col="zcmb",
    mass_col="M*",
    mass_scale=1e10,
    mag_cols={"B": "Bmag", "J": "Jmag", "H": "Hmag", "K": "Kmag", "W1": "W1mag", "W2": "W2mag"},
    extra_cols=("Type", "PGC", "HyperLEDA", "2MASS", "logRate", "f_dL"),
)

DES_DR2 = CatalogSpec(
    name="des",
    description=(
        "DES DR2 (Abbott et al. 2021, ApJS 255, 20); ~691M sources over "
        "5000 deg2 of the southern sky, grizY to i~24.  Photometry only: no "
        "redshifts, and stars are not separated out -- see ClCoad"
    ),
    vizier_table="II/371/des_dr2",
    ra_col="RA_ICRS",
    dec_col="DE_ICRS",
    id_col="DES",
    # DES measures no distance or redshift, so it is ranked on the sky
    # posterior alone.  A magnitude limit is effectively required: the
    # catalogue runs at ~120k sources per deg2 without one.
    distance_free=True,
    mag_cols={
        "g": "gmag",
        "r": "rmag",
        "i": "imag",
        "z": "zmag",
        "Y": "Ymag",
    },
    ebv_col="EBV",
    vizier_batch_size=4,
    # ClCoad is EXTENDED_CLASS_COADD: 0/1 star-like, 2/3 galaxy-like.
    extra_cols=("ClCoad", "ClWavg", "Tile", "gmag0", "rmag0", "imag0", "zmag0", "Ymag0"),
)

#: The same survey as :data:`DES_DR2`, but the LSDB-hosted HATS copy, which
#: keeps DES's own column names rather than VizieR's abbreviations.  Use this
#: one: the cone route has to move all 173 VizieR columns for a column filter
#: to apply at all, which over a 19 deg2 region takes tens of minutes and
#: tends to lose the connection, while this is a moc_search over a partitioned
#: catalogue with a margin cache.
DES_DR2_HATS = CatalogSpec(
    name="des-hats",
    description=(
        "DES DR2 as HATS, hosted at data.lsdb.io; the same 691M sources as "
        "'des' but partitioned, so a region query is seconds rather than "
        "tens of minutes.  Photometry only: no redshifts, and stars are not "
        "separated out -- see EXTENDED_CLASS_COADD"
    ),
    hats_url="https://data.lsdb.io/hats/des/des_dr2",
    ra_col="RA",
    dec_col="DEC",
    id_col="COADD_OBJECT_ID",
    distance_free=True,
    # The dereddened MAG_AUTO magnitudes, matching what 'des' exposes as
    # gmag0..Ymag0; EBV_SFD98 is carried so the extinction is visible.
    mag_cols={
        "g": "MAG_AUTO_G_DERED",
        "r": "MAG_AUTO_R_DERED",
        "i": "MAG_AUTO_I_DERED",
        "z": "MAG_AUTO_Z_DERED",
        "Y": "MAG_AUTO_Y_DERED",
    },
    ebv_col="EBV_SFD98",
    extra_cols=(
        "EXTENDED_CLASS_COADD",
        "EXTENDED_CLASS_WAVG",
        "MAG_AUTO_G",
        "MAG_AUTO_R",
        "MAG_AUTO_I",
    ),
)

DES_Y6_GOLD = CatalogSpec(
    name="des-y6",
    description=(
        "DES Y6 Gold as HATS, hosted at data.lsdb.io.  The DES release that "
        "carries the XGBoost star/galaxy classifier (EXT_XGB), so unlike DR2 "
        "it can be cut down to galaxies.  Still photometry only: no redshifts"
    ),
    hats_url="https://data.lsdb.io/hats/des/des_y6_gold",
    ra_col="RA",
    dec_col="DEC",
    id_col="COADD_OBJECT_ID",
    distance_free=True,
    xgb_col="EXT_XGB",
    # BDF_MAG_*_CORRECTED are the dereddened bulge+disk fit magnitudes, the
    # Y6 Gold equivalent of DR2's MAG_AUTO_*_DERED.
    mag_cols={
        "g": "BDF_MAG_G_CORRECTED",
        "r": "BDF_MAG_R_CORRECTED",
        "i": "BDF_MAG_I_CORRECTED",
        "z": "BDF_MAG_Z_CORRECTED",
        "Y": "BDF_MAG_Y_CORRECTED",
    },
    ebv_col="EBV_SFD98",
    extra_cols=(
        "EXT_XGB",
        "XGB_PRED",
        "EXT_MASH",
        "MAG_AUTO_R",
        "MAG_AUTO_I",
        "FLAGS_GOLD",
        "FLAGS_FOREGROUND",
    ),
)

REGISTRY: dict[str, CatalogSpec] = {
    "regalade": REGALADE,
    "des-y6": DES_Y6_GOLD,
    "des_y6": DES_Y6_GOLD,
    "des-y6-gold": DES_Y6_GOLD,
    "des": DES_DR2,
    "des_dr2": DES_DR2,
    "des-vizier": DES_DR2,
    "des-hats": DES_DR2_HATS,
    "des_hats": DES_DR2_HATS,
    "glade+": GLADE_PLUS,
    "gladep": GLADE_PLUS,
    "glade": GLADE_PLUS,
}


def get_spec(name: str) -> CatalogSpec:
    key = name.strip().lower()
    if key not in REGISTRY:
        raise KeyError(f"Unknown catalogue {name!r}. Known: {sorted(set(REGISTRY))}")
    return REGISTRY[key]


# --------------------------------------------------------------------- tiling


def moc_cone_tiles(
    moc: MOC, max_tiles: int = 96, min_order: int = 0, max_order: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cover ``moc`` with cones, returning ``(ra_deg, dec_deg, radius_deg)``.

    HEALPix cells at the finest order that still fits in ``max_tiles`` are each
    wrapped in their circumscribed cone.  Finer orders track a ragged MOC more
    tightly -- for a typical few-hundred-deg2 region, going from order 1 to
    order 3 roughly halves the sky area fetched -- at the cost of more cones.
    The cover is deliberately a superset; the exact MOC cut is applied to the
    returned rows afterwards.
    """
    best = None
    for order in range(min_order, max_order + 1):
        cells = moc.degrade_to_order(order).flatten().astype(np.int64)
        if len(cells) == 0:
            continue
        if len(cells) <= max_tiles or best is None:
            best = (order, cells)
        if len(cells) > max_tiles:
            break
    if best is None:
        raise ValueError("empty MOC: nothing to query")

    order, cells = best
    nside = ah.level_to_nside(order)
    lon, lat = ah.healpix_to_lonlat(cells, nside, order="nested")
    centres = SkyCoord(lon, lat)
    # step=2 samples the mid-edge points as well as the corners, so the radius
    # bounds the whole (non-geodesic) cell boundary rather than just its corners.
    bnd_lon, bnd_lat = ah.boundaries_lonlat(cells, 2, nside, order="nested")
    radius = np.array(
        [
            centres[i].separation(SkyCoord(bnd_lon[i], bnd_lat[i])).max().to_value(u.deg)
            for i in range(len(cells))
        ]
    )
    # A single radius for all cones lets many positions share one VizieR
    # request; the spread of HEALPix circumradii within an order is small
    # enough that using the largest costs little extra area.
    radius_deg = float(radius.max()) * 1.001
    region_area = moc.sky_fraction * 41252.96
    cone_area = len(cells) * 2 * np.pi * (1 - np.cos(np.radians(radius_deg))) * (180 / np.pi) ** 2
    log.info(
        "Covering the %.0f deg2 region with %d order-%d cones of r=%.2f deg "
        "(%.0f deg2 fetched, %.1fx over-coverage)",
        region_area,
        len(cells),
        order,
        radius_deg,
        cone_area,
        cone_area / max(region_area, 1e-9),
    )
    return centres.ra.deg, centres.dec.deg, radius_deg


# --------------------------------------------------------------- VizieR route

#: Minimum XGBoost class kept by default for a catalogue that has one.  4 is
#: high-confidence galaxy, which is what a host-galaxy search wants: DES is a
#: source catalogue, and most of what it sees at bright magnitudes is stars.
DEFAULT_XGB_CLASS = 4

#: VizieR cone-search mirror.  Strasbourg is the primary, but it is also the
#: one that goes down; the CfA mirror carries the same catalogues and has been
#: the more reliable of the two.  Override per-run with ``--vizier-server`` or
#: for good with ``GWHOST_VIZIER_SERVER``.
DEFAULT_VIZIER_SERVER = "vizier.cfa.harvard.edu"

#: Every known mirror, in the order they are tried after the chosen one: the
#: three that have been dependable first, then the rest of astroquery's list.
VIZIER_MIRRORS = (
    "vizier.cfa.harvard.edu",
    "vizier.cds.unistra.fr",
    "vizier.idia.ac.za",
    "vizier.nao.ac.jp",
    "vizier.iucaa.in",
    "vizier.china-vo.org",
)

#: Seconds a mirror gets to answer the reachability probe.
VIZIER_PROBE_TIMEOUT = 20.0


def vizier_server() -> str:
    """The VizieR host to query, honouring ``GWHOST_VIZIER_SERVER``.

    The variable may name several hosts, comma-separated, in order of
    preference; this returns the first.
    """
    return vizier_servers()[0]


def vizier_servers(server: str | None = None) -> list[str]:
    """Every mirror to try, in order.

    ``server`` (or else ``GWHOST_VIZIER_SERVER``, which may list several
    hosts comma-separated, or else `DEFAULT_VIZIER_SERVER`) comes first, then
    the rest of `VIZIER_MIRRORS`, without repeats.
    """
    preferred = server or os.environ.get("GWHOST_VIZIER_SERVER") or DEFAULT_VIZIER_SERVER
    hosts = [h.strip() for h in preferred.split(",") if h.strip()] or [DEFAULT_VIZIER_SERVER]
    for host in (DEFAULT_VIZIER_SERVER, *VIZIER_MIRRORS):
        if host not in hosts:
            hosts.append(host)
    return hosts


def probe_vizier(server: str, table: str, timeout: float = VIZIER_PROBE_TIMEOUT) -> str | None:
    """Whether a mirror serves ``table``: None if it does, else why not.

    Asks for one row of a tiny cone. A mirror counts as up only if it
    answers with a VOTable: a mirror that is down often still answers, with
    an HTML "page unavailable" and status 200 or 404, which astroquery would
    otherwise report as a parse error or an empty result.
    """
    import requests

    try:
        response = requests.get(
            f"https://{server}/viz-bin/votable",
            params={"-source": table, "-out.max": 1, "-c": "0 +0", "-c.rd": 0.01},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return f"{type(exc).__name__}: {exc}"
    if response.status_code != 200:
        return f"HTTP {response.status_code}"
    if "<VOTABLE" not in response.text[:2000]:
        return "answered, but not with a VOTable (likely a maintenance page)"
    return None


def reachable_vizier(
    table: str, candidates: list[str], timeout: float = VIZIER_PROBE_TIMEOUT
) -> str:
    """The first of ``candidates`` that serves ``table``.

    Raises
    ------
    ConnectionError
        When none does, naming every mirror tried and why it failed.
    """
    failures = []
    for host in candidates:
        why = probe_vizier(host, table, timeout=timeout)
        if why is None:
            if failures:
                log.warning(
                    "VizieR mirror%s %s unavailable; using %s",
                    "s" if len(failures) > 1 else "",
                    ", ".join(h for h, _ in failures),
                    host,
                )
            return host
        log.warning("VizieR mirror %s is unavailable: %s", host, why)
        failures.append((host, why))
    raise ConnectionError(
        "No VizieR mirror is reachable: "
        + "; ".join(f"{h} ({why})" for h, why in failures)
        + ". Try again later, or use a HATS copy of the catalogue (--hats-path)."
    )




def spec_columns(spec: CatalogSpec, extra: list[str] | None = None) -> list[str]:
    """Every column the pipeline needs from ``spec``, plus ``extra``.

    HATS is columnar, so narrowing the read is most of what makes that route
    quick: DES DR2 carries 215 columns and the ranking uses about fifteen.
    (The VizieR route cannot do this -- it only applies a column filter when
    all columns are requested -- which is why it stays on ``**``.)
    """
    cols = [spec.ra_col, spec.dec_col, *spec.mag_cols.values(), *spec.extra_cols]
    cols += [
        c
        for c in (
            spec.id_col,
            spec.dist_col,
            spec.dist_err_col,
            spec.z_col,
            spec.log_mass_col,
            spec.mass_col,
            spec.ebv_col,
        )
        if c
    ]
    cols += list(extra or [])
    seen, out = set(), []
    for c in cols:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


#: DES writes this in the class column for a source it could not classify
#: (alongside XGB_PRED = -1).  It is below every real class, so any cut drops
#: it, but it is counted separately because it is missing data, not a star.
XGB_UNCLASSIFIED = 0.0


def apply_xgb_class(df: pd.DataFrame, spec: CatalogSpec, minimum) -> pd.DataFrame:
    """Keep rows whose XGBoost class is at least ``minimum``.

    Applied after retrieval as well as in the query so the routes agree, and
    so a row with no classification is dropped rather than quietly kept.
    """
    if minimum is None or not spec.xgb_col:
        return df
    if spec.xgb_col not in df.columns:
        raise KeyError(f"{spec.name}: {spec.xgb_col!r} is not in the retrieved table")
    cls = pd.to_numeric(df[spec.xgb_col], errors="coerce").to_numpy(dtype=float)
    unclassified = ~np.isfinite(cls) | (cls < XGB_UNCLASSIFIED)
    keep = ~unclassified & (cls >= minimum)
    if (~keep).any():
        log.info(
            "%s >= %g: %d of %d rows kept (%d a lower class, %d unclassified)",
            spec.xgb_col,
            minimum,
            int(keep.sum()),
            len(df),
            int((~unclassified & ~keep).sum()),
            int(unclassified.sum()),
        )
    return df[keep].reset_index(drop=True)


def _mag_key(mag_limits: dict[str, float] | None) -> str:
    """Stable string for the cache key -- a different cut is a different query."""
    if not mag_limits:
        return ""
    return ";".join(f"{band}<{limit:.6g}" for band, limit in sorted(mag_limits.items()))


def apply_mag_limits(df: pd.DataFrame, spec: CatalogSpec, mag_limits) -> pd.DataFrame:
    """Keep rows brighter than every limit, dropping those with no measurement.

    Applied after retrieval as well as in the query, so the HATS route and the
    VizieR route agree and so a row whose magnitude is missing is not quietly
    kept -- an unmeasured source is not a source known to be bright.
    """
    if not mag_limits:
        return df
    keep = np.ones(len(df), dtype=bool)
    for band, limit in mag_limits.items():
        column = spec.mag_column(band)
        if column not in df.columns:
            raise KeyError(f"{spec.name}: {column!r} is not in the retrieved table")
        mag = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        bright = np.isfinite(mag) & (mag <= limit)
        if (~bright).any():
            log.info(
                "%s < %.6g: %d of %d rows kept (%d too faint, %d unmeasured)",
                column,
                limit,
                int(bright.sum()),
                len(df),
                int((np.isfinite(mag) & ~bright).sum()),
                int((~np.isfinite(mag)).sum()),
            )
        keep &= bright
    return df[keep].reset_index(drop=True)


def _cache_key(spec: CatalogSpec, moc: MOC, dist_range, extra: str = "") -> str:
    h = hashlib.sha1()
    h.update(spec.name.encode())
    h.update(np.asarray(moc.to_depth29_ranges).tobytes())
    h.update(np.asarray(dist_range, dtype=float).tobytes())
    h.update(extra.encode())
    return h.hexdigest()[:16]


def query_vizier_region(
    spec: CatalogSpec,
    moc: MOC,
    dist_range: tuple[float, float] | None = None,
    max_tiles: int = 96,
    batch_size: int = 24,
    row_limit: int = -1,
    timeout: float = 1800.0,
    cache_dir: Path | None = None,
    refresh: bool = False,
    server: str | None = None,
    mag_limits: dict[str, float] | None = None,
    xgb_min: float | None = None,
    failover: bool = True,
) -> pd.DataFrame:
    """Pull every ``spec`` row inside ``moc`` (and ``dist_range``) from VizieR.

    ``server`` is the mirror to try first (default: `vizier_server`). With
    ``failover``, every other mirror in `VIZIER_MIRRORS` is tried in turn
    when it is unreachable, whether before the run or part-way through it.

    ``mag_limits`` maps band to a faint limit, keeping sources brighter than
    it.  The cut is pushed into the VizieR query rather than applied on the
    way out, which is what makes a deep catalogue usable at all: DES runs at
    ~120k sources per deg2 unfiltered, and ~1.3k at r < 19.
    """
    import astroquery
    from astroquery.vizier import Vizier

    if not log.isEnabledFor(logging.DEBUG):
        astroquery.log.setLevel("WARNING")

    if spec.vizier_table is None:
        raise ValueError(f"{spec.name} has no VizieR table registered")

    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir) / "vizier"
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = _cache_key(
            spec,
            moc,
            dist_range or (0, 0),
            extra=f"{_mag_key(mag_limits)}|xgb>={xgb_min}" if xgb_min is not None
            else _mag_key(mag_limits),
        )
        cache_path = cache_dir / f"{spec.name}_{key}.parquet"
        if cache_path.exists() and not refresh:
            log.info("Using cached VizieR result %s", cache_path)
            return pd.read_parquet(cache_path)

    ra, dec, radius_deg = moc_cone_tiles(moc, max_tiles=max_tiles)

    column_filters = {}
    if dist_range is not None and spec.dist_filter_col:
        lo, hi = dist_range
        column_filters[spec.dist_filter_col] = f"{lo:.6g}..{hi:.6g}"
        log.info(
            "VizieR filter %s = %s", spec.dist_filter_col, column_filters[spec.dist_filter_col]
        )
    for band, limit in (mag_limits or {}).items():
        column = spec.mag_column(band)
        column_filters[column] = f"<{limit:.6g}"
        log.info("VizieR filter %s < %.6g (%s band)", column, limit, band)
    if xgb_min is not None and spec.xgb_col:
        column_filters[spec.xgb_col] = f">={xgb_min:g}"
        log.info("VizieR filter %s >= %g (XGBoost class)", spec.xgb_col, xgb_min)

    # astroquery freezes ``vizier_server=conf.server`` as a default argument
    # when it is imported, so the mirror has to be passed per instance --
    # setting astroquery's own conf afterwards has no effect.
    #
    # The chosen mirror is tried first, then every other one: each is probed
    # before use, and one that fails part-way through a run is swapped for
    # the next that answers, the failed batch re-asked there.
    candidates = vizier_servers(server)
    if not failover:
        candidates = candidates[:1]
    active = [reachable_vizier(spec.vizier_table, candidates)]
    log.info("Querying VizieR at %s", active[0])

    def make_vizier():
        return Vizier(
            columns=["**"],
            catalog=spec.vizier_table,
            timeout=timeout,
            row_limit=row_limit,
            column_filters=dict(column_filters),
            vizier_server=active[0],
        )

    def ask(coords):
        """One cone-search request, moving to another mirror if this one
        fails (which re-raises when there is no other)."""
        while True:
            try:
                return list(make_vizier().query_region(coords, radius=radius_deg * u.deg))
            except _MIRROR_ERRORS as exc:
                failed = active[0]
                i = candidates.index(failed)
                remaining = candidates[i + 1 :] + candidates[:i]
                log.warning("VizieR mirror %s failed mid-run (%s: %s)", failed, type(exc).__name__, exc)
                if not remaining:
                    raise
                active[0] = reachable_vizier(spec.vizier_table, remaining)
                candidates.remove(failed)
                log.info("Continuing at %s", active[0])

    # Shrunk in place the first time VizieR refuses a batch, so the rest of
    # the run goes straight to a size that works instead of rediscovering the
    # limit on every batch.  A wide catalogue hits it much sooner: DES carries
    # 173 columns, and they all have to be fetched for a column filter to be
    # applied at all.
    workable = [min(batch_size, spec.vizier_batch_size or batch_size)]

    def query_cones(batch_ra, batch_dec):
        """Tables for a batch of cones, halving it if VizieR gives up on it.

        A batch whose response would be too large comes back empty rather than
        as an error -- 12 of these cones return 61k rows and 24 return nothing
        at all -- so left alone it contributes no rows instead of failing, and
        a partly-oversized run would silently undercount.  Treat an empty
        multi-cone response as "too big" and split it; a lone cone is allowed
        to be genuinely empty.
        """
        coords = SkyCoord(batch_ra * u.deg, batch_dec * u.deg)
        tables = ask(coords)
        if tables or len(batch_ra) == 1:
            return tables
        mid = len(batch_ra) // 2
        if mid < workable[0]:
            workable[0] = mid
            log.warning(
                "VizieR returned nothing for %d cones at once (its response limit); "
                "retrying in halves and dropping to %d cones per request",
                len(batch_ra),
                mid,
            )
        return query_cones(batch_ra[:mid], batch_dec[:mid]) + query_cones(
            batch_ra[mid:], batch_dec[mid:]
        )

    frames = []
    start = 0
    bi = 0
    while start < len(ra):
        size = max(workable[0], 1)
        sl = slice(start, start + size)
        bi += 1
        n = 0
        for table in query_cones(ra[sl], dec[sl]):
            if len(table) == 0:
                continue
            table = table.copy()
            for col in list(table.colnames):
                # bytes/unicode columns confuse the parquet writer downstream
                if table[col].dtype.kind in "SU":
                    table[col] = table[col].astype(str)
            frames.append(table.to_pandas())
            n += len(table)
        log.info(
            "  batch %d: cones %d-%d of %d -> %d rows",
            bi,
            start + 1,
            min(start + size, len(ra)),
            len(ra),
            n,
        )
        start += size

    if not frames:
        raise RuntimeError(
            f"VizieR returned no {spec.name} rows for this region "
            f"(distance filter {column_filters or 'none'})"
        )

    df = pd.concat(frames, ignore_index=True)
    # _r is the separation from whichever cone centre found the row, so it
    # differs between overlapping tiles and has to go before de-duplicating.
    df = df.drop(columns=[c for c in ("_r", "_q", "recno") if c in df.columns], errors="ignore")
    df = df.dropna(subset=[spec.ra_col, spec.dec_col])
    # De-duplicate on the whole row, not on coordinates: the tiles overlap so
    # the same row comes back several times, but real catalogues also contain
    # distinct entries at identical coordinates (REGALADE has ~200 such pairs
    # per 20-200 Mpc shell, with different distance estimates), and those must
    # survive.
    n_raw = len(df)
    df = df.drop_duplicates()
    log.info(
        "VizieR returned %d rows across %d tiles, %d unique", n_raw, len(ra), len(df)
    )

    inside = moc.contains_skycoords(
        SkyCoord(df[spec.ra_col].to_numpy() * u.deg, df[spec.dec_col].to_numpy() * u.deg)
    )
    df = df.loc[inside].reset_index(drop=True)
    log.info("%d rows inside the localization MOC", len(df))
    # VizieR has already applied these server-side; re-applying settles how a
    # row with no measurement in the band is treated, which its filter syntax
    # leaves open.
    df = apply_mag_limits(df, spec, mag_limits)
    df = apply_xgb_class(df, spec, xgb_min)

    if cache_path is not None:
        df.to_parquet(cache_path, index=False)
    return df


def _mirror_errors() -> tuple[type[BaseException], ...]:
    """Exceptions that mean "this mirror is failing", not "bad query"."""
    import requests

    errors: list[type[BaseException]] = [requests.RequestException, ConnectionError, TimeoutError]
    try:
        from astroquery.exceptions import RemoteServiceError, TableParseError

        errors += [RemoteServiceError, TableParseError]
    except ImportError:  # pragma: no cover - astroquery always has them
        pass
    return tuple(errors)


_MIRROR_ERRORS = _mirror_errors()


# ----------------------------------------------------------------- LSDB entry


def open_region_catalog(
    spec: CatalogSpec,
    moc: MOC,
    dist_range: tuple[float, float] | None = None,
    hats_path: str | None = None,
    margin_cache: str | None = None,
    columns: list[str] | str | None = None,
    max_tiles: int = 96,
    batch_size: int = 24,
    cache_dir: Path | None = None,
    refresh: bool = False,
    server: str | None = None,
    mag_limits: dict[str, float] | None = None,
    extra_columns: list[str] | None = None,
    xgb_min: float | None = None,
):
    """Return an LSDB catalogue restricted to ``moc`` and ``dist_range``.

    ``hats_path`` (or ``spec.hats_url``) takes precedence; otherwise the
    VizieR cone-search route is used.
    """
    import lsdb

    path = hats_path or spec.hats_url
    if path:
        if columns is None:
            columns = spec_columns(spec, extra_columns)
            log.info("Reading %d of the catalogue's columns", len(columns))
        log.info("Opening HATS catalogue %s", path)
        cat = lsdb.open_catalog(path, columns=columns, margin_cache=margin_cache)
        cat = cat.moc_search(moc)
        if dist_range is not None and spec.dist_col:
            lo, hi = dist_range
            cat = cat.query(f"`{spec.dist_col}` >= {lo!r} and `{spec.dist_col}` <= {hi!r}")
        for band, limit in (mag_limits or {}).items():
            column = spec.mag_column(band)
            log.info("HATS filter %s <= %.6g (%s band)", column, limit, band)
            cat = cat.query(f"`{column}` <= {float(limit)!r}")
        if xgb_min is not None and spec.xgb_col:
            log.info(
                "HATS filter %s >= %g (XGBoost class; 4 = high-confidence galaxy)",
                spec.xgb_col,
                xgb_min,
            )
            cat = cat.query(f"`{spec.xgb_col}` >= {float(xgb_min)!r}")
        return cat

    df = query_vizier_region(
        spec,
        moc,
        dist_range=dist_range,
        max_tiles=max_tiles,
        batch_size=batch_size,
        cache_dir=cache_dir,
        refresh=refresh,
        server=server,
        mag_limits=mag_limits,
        xgb_min=xgb_min,
    )
    log.info("Loading %d rows into LSDB", len(df))
    return lsdb.from_dataframe(
        df,
        ra_column=spec.ra_col,
        dec_column=spec.dec_col,
        margin_threshold=None,
        catalog_name=f"{spec.name}_region",
    )


# ------------------------------------------------------- bulk VizieR -> HATS

#: VizieR's TAP endpoint.  Used only by :func:`import_to_hats`; the per-event
#: path goes through the (indexed, much faster) cone search instead.
#: Only Strasbourg runs the TAP service, so ``import-catalog`` cannot be
#: pointed at a mirror the way the cone-search route above can.
VIZIER_TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"


def query_vizier_tap_shell(
    spec: CatalogSpec,
    dist_min: float = 0.0,
    dist_max: float | None = None,
    columns: list[str] | None = None,
    max_rows: int = 20_000_000,
    poll_timeout: float = 7200.0,
) -> pd.DataFrame:
    """Fetch a whole all-sky distance shell of ``spec`` through VizieR TAP.

    An asynchronous TAP job, because this is a full-table scan: the 20-200 Mpc
    shell of REGALADE is 614k rows and takes ~13 minutes.  Meant to be run
    once, then written to HATS with :func:`import_to_hats`.
    """
    import pyvo

    if spec.vizier_table is None:
        raise ValueError(f"{spec.name} has no VizieR table registered")
    if not spec.dist_col:
        raise ValueError(f"{spec.name} has no distance column to select a shell on")

    if columns is None:
        wanted = [
            spec.id_col,
            spec.ra_col,
            spec.dec_col,
            spec.dist_col,
            spec.dist_err_col,
            spec.z_col,
            spec.log_mass_col,
            spec.mass_col,
            spec.ebv_col,
            *spec.mag_cols.values(),
            *spec.extra_cols,
        ]
        columns = list(dict.fromkeys(c for c in wanted if c))

    select = ", ".join(f'"{c}"' for c in columns)
    where = f'"{spec.dist_col}" >= {dist_min:.6g}'
    if dist_max is not None:
        where += f' AND "{spec.dist_col}" <= {dist_max:.6g}'
    adql = f'SELECT {select} FROM "{spec.vizier_table}" WHERE {where}'
    log.info("VizieR TAP: %s", adql)

    service = pyvo.dal.TAPService(VIZIER_TAP_URL)
    job = service.submit_job(adql, maxrec=max_rows)
    job.run()
    log.info("TAP job %s submitted; this is a full-table scan, expect minutes", job.url)
    job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=poll_timeout)
    if job.phase != "COMPLETED":
        job.raise_if_error()
        raise RuntimeError(f"TAP job ended in phase {job.phase}")

    table = job.fetch_result().to_table()
    log.info("TAP returned %d rows", len(table))
    for col in list(table.colnames):
        if table[col].dtype.kind in "SU":
            table[col] = table[col].astype(str)
    return table.to_pandas()


def import_to_hats(
    spec: CatalogSpec,
    output_path: str | Path,
    dist_min: float = 0.0,
    dist_max: float | None = None,
    overwrite: bool = False,
    **kwargs,
):
    """Write an all-sky distance shell of ``spec`` out as a HATS collection.

    The resulting directory is what ``--catalog-path`` expects, so a single
    import turns every later ranking run into a local ``moc_search``.
    """
    import lsdb

    df = query_vizier_tap_shell(
        spec, dist_min=dist_min, dist_max=dist_max, **kwargs
    )
    df = df.dropna(subset=[spec.ra_col, spec.dec_col]).reset_index(drop=True)
    log.info("Partitioning %d rows into HATS", len(df))
    catalog = lsdb.from_dataframe(
        df,
        ra_column=spec.ra_col,
        dec_column=spec.dec_col,
        catalog_name=spec.name,
        margin_threshold=10.0,
    )
    catalog.write_catalog(
        Path(output_path),
        catalog_name=spec.name,
        as_collection=True,
        overwrite=overwrite,
    )
    log.info("Wrote HATS collection to %s", output_path)
    return catalog
