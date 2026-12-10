"""Turn a catalogue slice plus a 3D localization into a ranked host list."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .catalogs import CatalogSpec
from .cosmology import (
    SOLAR_ABSMAG,
    DistanceConverter,
    absolute_magnitude,
    get_cosmology,
    luminosity_lsun,
)
from .skymap import GWSkymap

log = logging.getLogger(__name__)

#: km/s -- typical galaxy peculiar velocity, converted to a distance error
#: floor via H0.  Regularises catalogues that quote no distance uncertainty.
DEFAULT_PECULIAR_VELOCITY = 500.0

#: log10(M*/Msun) above which a catalogue entry is not a galaxy.  The most
#: massive brightest-cluster galaxies reach ~12.3; REGALADE's 99.9th percentile
#: is 11.75.  Anything above this is a blend, a cluster, or a bad distance --
#: and with a linear mass weight a single 10^15 entry would otherwise take the
#: whole ranking.  Treated as a missing mass, not dropped from the list.
MAX_PHYSICAL_LOGMASS = 12.5

#: Ranking weights that can be named instead of written out as expressions.
WEIGHT_PRESETS = {
    "uniform": "1",
    "mass": "mass",
    "stellar_mass": "mass",
    "logmass": "logmass",
    "sqrt_mass": "sqrt(mass)",
    "lum_k": "lum_K",
    "lum_w1": "lum_W1",
    "lum_b": "lum_B",
    "bns_rate": "logRate",
}

_EXPR_NAMESPACE = {
    "np": np,
    "log": np.log,
    "log10": np.log10,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "where": np.where,
    "clip": np.clip,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "nan_to_num": np.nan_to_num,
    "isfinite": np.isfinite,
    "pi": math.pi,
}


@dataclass
class RankingConfig:
    credible_level: float = 0.90
    #: cut on the 3D credible volume as well as the sky region
    volume_credible_level: float | None = None
    weights: tuple[str, ...] = ()
    peculiar_velocity: float = DEFAULT_PECULIAR_VELOCITY
    dist_err_frac: float = 0.0
    max_logmass: float | None = MAX_PHYSICAL_LOGMASS
    h: float = 0.7
    om0: float = 0.3
    top: int | None = None
    compute_volume_level: bool = True
    #: Rank on the sky posterior alone, ignoring any distances the catalogue
    #: carries.  Answers "which galaxies are coincident with the credible
    #: *area*", which is a different set from those inside the credible
    #: *volume*: a galaxy on the right patch of sky but at the wrong distance
    #: is in the first and not the second.
    sky_only: bool = False
    #: percentile at which to cap each weight term; None leaves weights as-is
    weight_clip_percentile: float | None = None


def _resolve_weights(weights) -> list[str]:
    out = []
    for w in weights:
        key = w.strip()
        out.append(WEIGHT_PRESETS.get(key.lower(), key))
    return out


def derive_columns(
    df: pd.DataFrame, spec: CatalogSpec, config: RankingConfig
) -> pd.DataFrame:
    """Add the physical columns the ranking and the weight expressions use.

    Adds ``dist``/``dist_err``/``z``, a linear ``mass`` and ``logmass``, and
    ``absmag_<band>``/``lum_<band>`` for every magnitude the catalogue carries.
    """
    cosmo = get_cosmology(h=config.h, om0=config.om0)
    conv = DistanceConverter(cosmo)
    out = df.copy()

    # --- distance -------------------------------------------------------
    dist = np.full(len(out), np.nan)
    if spec.dist_col and spec.dist_col in out:
        dist = pd.to_numeric(out[spec.dist_col], errors="coerce").to_numpy(dtype=float)
    if spec.z_col and spec.z_col in out:
        z = pd.to_numeric(out[spec.z_col], errors="coerce").to_numpy(dtype=float)
        missing = ~np.isfinite(dist) & np.isfinite(z) & (z > 0)
        if missing.any():
            dist = np.where(missing, conv.z_to_distance(z), dist)
            log.info("Filled %d missing distances from redshift", int(missing.sum()))
    else:
        z = np.full(len(out), np.nan)
    out["dist"] = dist
    out["z"] = np.where(np.isfinite(z), z, conv.distance_to_z(dist))

    # --- distance uncertainty -------------------------------------------
    cat_err = np.zeros(len(out))
    if spec.dist_err_col and spec.dist_err_col in out:
        cat_err = np.nan_to_num(
            pd.to_numeric(out[spec.dist_err_col], errors="coerce").to_numpy(dtype=float),
            nan=0.0,
        )
    h0 = 100.0 * config.h
    pec_err = config.peculiar_velocity / h0 if config.peculiar_velocity else 0.0
    frac_err = config.dist_err_frac * np.nan_to_num(dist, nan=0.0)
    out["dist_err_cat"] = cat_err
    out["dist_err"] = np.sqrt(
        np.clip(cat_err, 0.0, None) ** 2 + pec_err**2 + np.clip(frac_err, 0.0, None) ** 2
    )

    # --- stellar mass ---------------------------------------------------
    logmass = np.full(len(out), np.nan)
    if spec.log_mass_col and spec.log_mass_col in out:
        logmass = pd.to_numeric(out[spec.log_mass_col], errors="coerce").to_numpy(dtype=float)
    elif spec.mass_col and spec.mass_col in out:
        linear = pd.to_numeric(out[spec.mass_col], errors="coerce").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            logmass = np.log10(linear * spec.mass_scale)
    if config.max_logmass is not None:
        unphysical = np.isfinite(logmass) & (logmass > config.max_logmass)
        if unphysical.any():
            log.warning(
                "%d entries have log10(M*/Msun) > %.2f (max %.2f) -- not galaxy masses; "
                "treating them as having no stellar mass",
                int(unphysical.sum()),
                config.max_logmass,
                float(np.nanmax(logmass)),
            )
            logmass = np.where(unphysical, np.nan, logmass)
    out["logmass"] = logmass
    out["mass"] = 10.0**logmass

    # --- absolute magnitudes and band luminosities ----------------------
    ebv = None
    if spec.ebv_col and spec.ebv_col in out:
        ebv = pd.to_numeric(out[spec.ebv_col], errors="coerce").to_numpy(dtype=float)
    for band, col in spec.mag_cols.items():
        if col not in out:
            continue
        mag = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        # Galactic extinction, A_band = R_band * E(B-V); only the ratio matters
        # for the relative ranking, so a single-band R is enough.
        extinction = None if ebv is None else _EXTINCTION_R.get(band, 0.0) * ebv
        absmag = absolute_magnitude(mag, dist, extinction=extinction)
        out[f"absmag_{band}"] = absmag
        if band in SOLAR_ABSMAG:
            out[f"lum_{band}"] = luminosity_lsun(absmag, band)
    return out


#: A_band / E(B-V), Schlafly & Finkbeiner (2011) for the optical/NIR bands.
_EXTINCTION_R = {
    "B": 3.626,
    "V": 2.742,
    "R": 2.169,
    "I": 1.505,
    "J": 0.709,
    "H": 0.449,
    "K": 0.302,
    "Ks": 0.302,
    "W1": 0.19,
    "W2": 0.16,
    "u": 4.239,
    "g": 3.303,
    "r": 2.285,
    "i": 1.698,
    "z": 1.263,
    "G": 2.66,
    "BP": 3.28,
    "RP": 2.03,
}


def evaluate_weight(df: pd.DataFrame, expr: str) -> np.ndarray:
    """Evaluate one weight expression against the derived columns.

    Non-finite and negative results are clamped to zero: a weight is a
    relative prior on the host, so it can never be negative, and a galaxy
    with a missing input simply gets no boost from that term.
    """
    namespace = dict(_EXPR_NAMESPACE)
    namespace.update({c: df[c].to_numpy() for c in df.columns if _is_identifier(c)})
    try:
        value = eval(expr, {"__builtins__": {}}, namespace)  # noqa: S307
    except Exception as exc:  # pragma: no cover - user input
        available = sorted(c for c in df.columns if _is_identifier(c))
        raise ValueError(
            f"Could not evaluate weight {expr!r}: {exc}\nAvailable columns: {available}"
        ) from exc
    value = np.broadcast_to(np.asarray(value, dtype=float), (len(df),)).astype(float)
    return np.where(np.isfinite(value) & (value > 0), value, 0.0)


def _is_identifier(name: str) -> bool:
    return name.isidentifier()


def rank_galaxies(
    df: pd.DataFrame,
    skymap: GWSkymap,
    spec: CatalogSpec,
    config: RankingConfig,
) -> pd.DataFrame:
    """Rank ``df`` by localization probability times the requested weights.

    The primary quantity is the posterior probability per unit volume at the
    galaxy's position, ``dp_dv`` (Mpc^-3), marginalised over the galaxy's own
    distance uncertainty.  Where there is no distance to marginalise over --
    a catalogue without one, or ``config.sky_only`` -- it is instead the
    posterior per unit solid angle, which ranks coincidence with the credible
    *area* rather than the credible *volume*.  Weights multiply it as a relative host prior, and
    the result is normalised so ``prob_host`` sums to one over the returned
    galaxies -- i.e. it is the probability that a given galaxy hosts the
    source, *conditional* on the host being one of them.
    """
    out = derive_columns(df, spec, config)
    ranked_in_3d = spec.has_distance and not config.sky_only
    # Distances are still worth having in sky-only mode: they are what makes
    # the area-versus-volume comparison possible at the end.
    has_distances = spec.has_distance

    if has_distances:
        n0 = len(out)
        out = out[np.isfinite(out["dist"]) & (out["dist"] > 0)].reset_index(drop=True)
        if len(out) < n0:
            log.info("Dropped %d rows with no usable distance", n0 - len(out))
        if out.empty:
            raise RuntimeError("No galaxies with a usable distance in the localization region")
    else:
        log.warning(
            "%s carries no distance or redshift, so these are ranked on sky position "
            "alone: prob_host is the 2D posterior times the weights, and says nothing "
            "about whether a source lies at the event's distance",
            spec.name,
        )
    if config.sky_only and has_distances:
        log.info(
            "Sky-only ranking: %s has distances, but prob_host uses the 2D posterior "
            "so the result is coincidence with the credible area, not the volume",
            spec.name,
        )

    ra = out[spec.ra_col].to_numpy(dtype=float)
    dec = out[spec.dec_col].to_numpy(dtype=float)

    lookup = skymap.lookup(ra, dec)
    out["prob_density_2d"] = lookup.prob_density
    out["credible_level_2d"] = lookup.credible_level_2d
    out["distmu"] = lookup.distmu
    out["distsigma"] = lookup.distsigma

    if has_distances:
        dist = out["dist"].to_numpy(dtype=float)
        dist_err = out["dist_err"].to_numpy(dtype=float)
        out["dp_dv"] = skymap.dp_dv(ra, dec, dist, dist_err=dist_err, lookup=lookup)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["dist_offset_sigma"] = (dist - lookup.distmu) / np.sqrt(
                lookup.distsigma**2 + dist_err**2
            )
    # The quantity the ranking multiplies the weights into: probability per
    # unit volume where there are distances, per unit solid angle where there
    # are not.
    localization = LOCALIZATION_COLUMN[ranked_in_3d]

    if has_distances and config.compute_volume_level:
        log.info("Volume-rendering the 3D credible levels for %d galaxies", len(out))
        out["credible_level_3d"] = skymap.volume_credible_level(ra, dec, dist)
    elif has_distances:
        out["credible_level_3d"] = np.nan

    if config.volume_credible_level is not None and not has_distances:
        raise ValueError(
            f"--volume-contour needs distances, and {spec.name} has none. "
            "Use --contour to cut on the sky region instead."
        )
    if config.volume_credible_level is not None and config.compute_volume_level:
        keep = out["credible_level_3d"].to_numpy() <= config.volume_credible_level
        log.info(
            "3D volume cut at %.1f%%: %d of %d galaxies kept",
            100 * config.volume_credible_level,
            int(keep.sum()),
            len(out),
        )
        out = out[keep].reset_index(drop=True)
        if out.empty:
            raise RuntimeError("No galaxies inside the requested 3D credible volume")

    # --- weights --------------------------------------------------------
    exprs = _resolve_weights(config.weights)
    weight = np.ones(len(out))
    for expr in exprs:
        term = evaluate_weight(out, expr)
        if not np.any(term > 0):
            raise ValueError(
                f"Weight {expr!r} is zero or undefined for every galaxy in the region, "
                "so it carries no ranking information. Check that the catalogue actually "
                "provides the column it needs."
            )
        if config.weight_clip_percentile is not None:
            positive = term[term > 0]
            if positive.size:
                cap = np.percentile(positive, config.weight_clip_percentile)
                term = np.minimum(term, cap)
        # Galaxies missing this property fall back to the sample median rather
        # than being zeroed out of the ranking entirely.
        positive = term[term > 0]
        if positive.size and (term <= 0).any():
            fill = float(np.median(positive))
            log.info(
                "Weight %r: %d galaxies missing the input, filled with the median (%.3g)",
                expr,
                int((term <= 0).sum()),
                fill,
            )
            term = np.where(term > 0, term, fill)
        term = term / np.mean(term[term > 0]) if np.any(term > 0) else term
        out[f"w_{_slug(expr)}"] = term
        weight = weight * term
    out["weight"] = weight

    base = out[localization].to_numpy(dtype=float)
    score = base * weight
    total = score.sum()
    out["score"] = score
    out["prob_host"] = score / total if total > 0 else 0.0

    base_total = base.sum()
    alone, rank_alone = LOCALIZATION_ONLY_COLUMNS[ranked_in_3d]
    out[alone] = base / base_total if base_total > 0 else 0.0

    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["cum_prob_host"] = np.cumsum(out["prob_host"].to_numpy())
    out[rank_alone] = out[alone].rank(ascending=False, method="first").astype(int)

    if config.top:
        out = out.head(config.top).copy()
    return out


def _slug(expr: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in expr).strip("_")[:32] or "term"


#: Columns shown by default, in order.  Catalogue-specific names are appended
#: by :func:`output_columns`.
#: Ranking quantity, keyed on whether the catalogue has distances: posterior
#: probability per unit volume, or per unit solid angle when it does not.
LOCALIZATION_COLUMN = {True: "dp_dv", False: "prob_density_2d"}

#: ...and the matching "localization alone, no weights" output columns.
LOCALIZATION_ONLY_COLUMNS = {
    True: ("prob_host_3d_only", "rank_3d_only"),
    False: ("prob_host_2d_only", "rank_2d_only"),
}

CORE_OUTPUT_COLUMNS = (
    "rank",
    "name",
    "ra",
    "dec",
    "dist",
    "dist_err",
    "z",
    "logmass",
    "dp_dv",
    "weight",
    "prob_host",
    "cum_prob_host",
    "credible_level_2d",
    "credible_level_3d",
    "dist_offset_sigma",
    "prob_density_2d",
    "prob_host_3d_only",
    "rank_3d_only",
    "prob_host_2d_only",
    "rank_2d_only",
)

#: Columns that only mean something for a catalogue with distances, dropped
#: rather than written out as a column of NaN.
DISTANCE_ONLY_COLUMNS = (
    "dist",
    "dist_err",
    "z",
    "dp_dv",
    "credible_level_3d",
    "dist_offset_sigma",
    "prob_host_3d_only",
    "rank_3d_only",
)

#: ...and the one that is redundant when there are distances, since dp_dv is
#: then the ranking quantity.
SKY_ONLY_COLUMNS = ("prob_density_2d", "prob_host_2d_only", "rank_2d_only")

#: Dropped for a catalogue with no stellar mass at all, rather than written
#: out as a column of NaN.
MASS_ONLY_COLUMNS = ("logmass",)


def area_vs_volume_counts(table: pd.DataFrame, level: float) -> dict:
    """How many ranked galaxies fall in the credible area and in the volume.

    Every row is already inside the credible *area* -- that is the sky cut the
    region query applied.  The volume is a subset of those: a galaxy can sit
    on the right patch of sky and still be at the wrong distance.
    """
    counts = {"level": level, "area": len(table), "volume": None, "no_volume_level": 0}
    if "credible_level_3d" not in table.columns:
        return counts
    cl = pd.to_numeric(table["credible_level_3d"], errors="coerce").to_numpy(dtype=float)
    counts["no_volume_level"] = int((~np.isfinite(cl)).sum())
    if np.isfinite(cl).any():
        counts["volume"] = int((np.isfinite(cl) & (cl <= level)).sum())
    return counts


def output_columns(df: pd.DataFrame, spec: CatalogSpec, extra: list[str] | None = None):
    """Rename catalogue columns to stable names and pick the output columns."""
    renames = {spec.ra_col: "ra", spec.dec_col: "dec"}
    if spec.id_col and spec.id_col in df.columns:
        renames[spec.id_col] = "name"
    table = df.rename(columns=renames)

    # In a sky-only run of a catalogue that does have distances, both sets are
    # meaningful -- the distance columns and credible_level_3d are exactly what
    # separates coincidence with the area from coincidence with the volume.
    hide = set()
    if "prob_host_3d_only" in table.columns:
        hide |= set(SKY_ONLY_COLUMNS)
    if not spec.has_distance:
        hide |= set(DISTANCE_ONLY_COLUMNS)
    if not (spec.log_mass_col or spec.mass_col):
        hide |= set(MASS_ONLY_COLUMNS)
    cols = [c for c in CORE_OUTPUT_COLUMNS if c in table.columns and c not in hide]
    cols += [c for c in table.columns if c.startswith("w_") and c not in cols]
    # The star/galaxy class is filtered on by default, so it belongs in the
    # output: otherwise there is no way to see why a source survived.
    if spec.xgb_col and spec.xgb_col in table.columns and spec.xgb_col not in cols:
        cols.append(spec.xgb_col)
    for c in (extra or []):
        if c in table.columns and c not in cols:
            cols.append(c)
        elif c not in table.columns:
            log.warning("Requested output column %r is not present", c)
    return table[cols]
