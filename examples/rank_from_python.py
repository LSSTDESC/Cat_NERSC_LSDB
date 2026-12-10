#!/usr/bin/env python
"""Same ranking as `gwhost rank`, driven from Python.

Useful when you want to plug the ranked table into something else -- a
scheduler, a plot, a cut on observability -- rather than write it to a file.

    python examples/rank_from_python.py S251112cm
"""

import logging
import sys

import numpy as np

from gwhost import GWSkymap, RankingConfig, get_spec, open_region_catalog, rank_galaxies
from gwhost.ranking import output_columns

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

event = sys.argv[1] if len(sys.argv) > 1 else "S251112cm"
CONTOUR = 0.90

skymap = GWSkymap.load(event)
print(f"{skymap.event_id}: D = {skymap.dist_mean:.1f} +/- {skymap.dist_std:.1f} Mpc, "
      f"{skymap.credible_area_deg2(CONTOUR):.0f} deg^2 at {CONTOUR:.0%}")

spec = get_spec("regalade")
moc = skymap.credible_moc(CONTOUR)
dist_range = skymap.distance_range()

catalog = open_region_catalog(spec, moc, dist_range=dist_range)
galaxies = catalog.compute()
print(f"{len(galaxies)} REGALADE galaxies in the region")

# Rank on 3D localization alone, then on localization x stellar mass, and see
# how much the mass prior moves things.
plain = rank_galaxies(galaxies, skymap, spec, RankingConfig(credible_level=CONTOUR))
weighted = rank_galaxies(
    galaxies, skymap, spec, RankingConfig(credible_level=CONTOUR, weights=("mass",))
)

for label, table in (("3D only", plain), ("3D x mass", weighted)):
    top = output_columns(table, spec).head(10)
    print(f"\n=== {label} ===")
    print(top[["rank", "name", "ra", "dec", "dist", "logmass", "prob_host"]].to_string(index=False))

# How many galaxies do you have to observe to cover 50% of the ranking?
for label, table in (("3D only", plain), ("3D x mass", weighted)):
    n = int(np.searchsorted(table["cum_prob_host"].to_numpy(), 0.5)) + 1
    print(f"{label}: {n} galaxies cover 50% of the ranking")

# And a sky plot of the contours with the galaxies coloured by probability.
from gwhost.plotting import plot_ranking  # noqa: E402

plot_ranking(
    skymap,
    output_columns(weighted, spec),
    f"{skymap.event_id}_sky.png",
    contour_levels=(0.5, CONTOUR),
    subtitle=f"{spec.name}, weights: mass",
)
