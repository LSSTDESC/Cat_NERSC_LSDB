"""Cross-check our 3D localization maths against ligo.skymap's own routines."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from ligo.skymap.postprocess import crossmatch

from gwhost.skymap import GWSkymap

SKYMAP = "tests/data/S251112cm_Bilby.multiorder.fits"


@pytest.fixture(scope="module")
def skymap():
    return GWSkymap.from_file(SKYMAP, event_id="S251112cm")


@pytest.fixture(scope="module")
def sample(skymap):
    """Test points at the centres of cells inside the 90% region."""
    import astropy_healpix as ah

    rng = np.random.default_rng(20251112)
    n_cells = skymap._n_cells_for(0.9)
    idx = rng.choice(skymap._density_order[:n_cells], size=1000, replace=False)
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[idx].astype(np.int64),
        ah.level_to_nside(skymap.level[idx]),
        order="nested",
    )
    dist = rng.uniform(30.0, 200.0, size=len(idx))
    return lon.to_value(u.deg), lat.to_value(u.deg), dist


def test_probability_normalised(skymap):
    assert skymap.prob.sum() == pytest.approx(1.0, rel=1e-9)


def test_credible_areas_monotonic(skymap):
    areas = [skymap.credible_area_deg2(p) for p in (0.1, 0.5, 0.9, 0.99)]
    assert areas == sorted(areas)


def test_moc_area_matches_credible_area(skymap):
    for level in (0.5, 0.9):
        moc_area = skymap.credible_moc(level).sky_fraction * 41252.96
        assert moc_area == pytest.approx(skymap.credible_area_deg2(level), rel=1e-6)


def test_dp_dv_equals_conditional_pdf_over_r_squared(skymap, sample):
    """The closed form in ``GWSkymap.dp_dv`` must reproduce the definition.

    ``dP/dV = rho(n) * p(r|n) / r**2`` with ``p(r|n)`` evaluated by
    ligo.skymap's own ``conditional_pdf``.  This is the check that the
    ``r**2`` cancellation and the DISTNORM convention are right.
    """
    from ligo.skymap import distance as ligo_distance

    ra, dec, dist = sample
    lookup = skymap.lookup(ra, dec)
    ours = skymap.dp_dv(ra, dec, dist, lookup=lookup)
    reference = (
        lookup.prob_density
        * ligo_distance.conditional_pdf(
            dist, lookup.distmu, lookup.distsigma, lookup.distnorm
        )
        / dist**2
    )
    good = np.isfinite(reference) & (reference > 0)
    assert good.sum() > 0.95 * len(ra)
    np.testing.assert_allclose(ours[good], reference[good], rtol=1e-12)


def test_dp_dv_consistent_with_crossmatch(skymap, sample):
    """Loose agreement with crossmatch's ``probdensity_vol``.

    Only loose: crossmatch reads the density off a discretised radial grid
    (``dP_dV[i_radec, i_dist]``), so its value is a nearby bin's, not the
    density at the exact distance.  This pins down the overall normalisation
    and rules out unit or per-steradian mistakes.
    """
    ra, dec, dist = sample
    ours = skymap.dp_dv(ra, dec, dist)
    theirs = np.asarray(
        crossmatch(
            skymap.table, SkyCoord(ra * u.deg, dec * u.deg, distance=dist * u.Mpc)
        ).probdensity_vol
    )
    good = np.isfinite(theirs) & (theirs > 0) & (ours > 0)
    assert good.sum() > 0.9 * len(ra)
    ratio = ours[good] / theirs[good]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.02)
    np.testing.assert_allclose(ratio, 1.0, atol=0.3)


def test_credible_level_2d_matches_ligo_skymap(skymap, sample):
    ra, dec, dist = sample
    ours = skymap.lookup(ra, dec).credible_level_2d
    theirs = np.asarray(
        crossmatch(
            skymap.table, SkyCoord(ra * u.deg, dec * u.deg, distance=dist * u.Mpc)
        ).searched_prob
    )
    # Both are greedy cumulative sums over the same cells; the only difference
    # is whether the containing cell itself is counted, one cell out of ~20000.
    np.testing.assert_allclose(ours, theirs, atol=2e-3)


def test_volume_credible_level_in_range(skymap, sample):
    ra, dec, dist = sample
    levels = skymap.volume_credible_level(ra, dec, dist)
    assert np.all((levels >= 0.0) & (levels <= 1.0))


def test_dist_err_marginalisation_matches_quadrature(skymap, sample):
    """The closed-form galaxy-distance marginalisation must reproduce a
    brute-force numerical integral of the same truncated distributions."""
    ra, dec, dist = sample
    ra, dec, dist = ra[:60], dec[:60], dist[:60]
    lookup = skymap.lookup(ra, dec)
    err = 25.0

    ours = skymap.dp_dv(ra, dec, dist, dist_err=np.full(len(dist), err), lookup=lookup)

    grid = np.linspace(1e-6, 4000.0, 400001)
    brute = np.empty(len(dist))
    for i in range(len(dist)):
        # dP/dV along the line of sight, truncated at r > 0 by construction.
        los = skymap.dp_dv(
            np.full_like(grid, ra[i]), np.full_like(grid, dec[i]), grid
        )
        gal = np.exp(-0.5 * ((grid - dist[i]) / err) ** 2) / (err * np.sqrt(2 * np.pi))
        gal = gal / np.trapezoid(gal, grid)  # renormalise over r > 0
        brute[i] = np.trapezoid(los * gal, grid)

    good = np.isfinite(lookup.distmu) & (brute > 0)
    assert good.sum() > 40
    np.testing.assert_allclose(ours[good], brute[good], rtol=2e-4)


def test_marginalisation_reduces_to_point_estimate(skymap, sample):
    """A vanishing galaxy distance error must reproduce the unmarginalised
    density."""
    ra, dec, dist = sample
    point = skymap.dp_dv(ra, dec, dist)
    tiny = skymap.dp_dv(ra, dec, dist, dist_err=np.full(len(dist), 1e-6))
    good = point > 0
    np.testing.assert_allclose(tiny[good], point[good], rtol=1e-9)


def test_dist_err_marginalisation_broadens_the_peak(skymap, sample):
    """A galaxy with a large distance error gets a lower peak density."""
    ra, dec, _ = sample
    lookup = skymap.lookup(ra[:200], dec[:200])
    at_peak = lookup.distmu
    narrow = skymap.dp_dv(ra[:200], dec[:200], at_peak)
    broad = skymap.dp_dv(ra[:200], dec[:200], at_peak, dist_err=np.full(200, 40.0))
    # Cells with no distance constraint have DISTMU = inf and zero density in
    # both cases; they carry no information either way.
    constrained = np.isfinite(at_peak) & (narrow > 0)
    assert constrained.sum() > 150
    assert np.all(broad[constrained] < narrow[constrained])


def test_distance_quantiles_ordered(skymap):
    q = skymap.distance_quantiles([0.05, 0.5, 0.95])
    assert q[0] < q[1] < q[2]
    assert q[1] == pytest.approx(skymap.dist_mean, rel=0.15)


def test_missing_distance_yields_zero_density(skymap):
    out = skymap.dp_dv([180.0], [0.0], [np.nan])
    assert out[0] == 0.0
