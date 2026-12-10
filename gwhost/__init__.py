"""Rank galaxies as candidate hosts of a gravitational-wave source.

The ranking is driven by the event's 3D localization -- the posterior
probability per unit volume at each galaxy's position, marginalised over the
galaxy's own distance uncertainty -- optionally multiplied by catalogue-derived
host priors such as stellar mass or near-infrared luminosity.
"""

__version__ = "0.1.0"

from .catalogs import (
    CatalogSpec,
    apply_mag_limits,
    get_spec,
    open_region_catalog,
    query_vizier_region,
)
from .cosmology import get_cosmology
from .ranking import RankingConfig, rank_galaxies
from .skymap import GWEvent, GWSkymap, resolve_gw_event

__all__ = [
    "CatalogSpec",
    "GWEvent",
    "GWSkymap",
    "RankingConfig",
    "apply_mag_limits",
    "get_cosmology",
    "get_spec",
    "open_region_catalog",
    "query_vizier_region",
    "rank_galaxies",
    "resolve_gw_event",
]
