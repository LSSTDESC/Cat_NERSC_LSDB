"""Ranking, weighting and derived-column tests."""

import numpy as np
import pandas as pd
import pytest

from gwhost.catalogs import REGALADE, CatalogSpec
from gwhost.cosmology import DistanceConverter, get_cosmology, luminosity_lsun
from gwhost.ranking import (
    RankingConfig,
    derive_columns,
    evaluate_weight,
    output_columns,
    rank_galaxies,
)
from gwhost.skymap import GWSkymap

SKYMAP = "tests/data/S251112cm_Bilby.multiorder.fits"


@pytest.fixture(scope="module")
def skymap():
    return GWSkymap.from_file(SKYMAP, event_id="S251112cm")


@pytest.fixture
def catalog(skymap):
    """A small synthetic REGALADE-shaped table inside the 90% region."""
    import astropy_healpix as ah
    from astropy import units as u

    rng = np.random.default_rng(7)
    n_cells = skymap._n_cells_for(0.9)
    idx = rng.choice(skymap._density_order[:n_cells], size=300, replace=False)
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[idx].astype(np.int64),
        ah.level_to_nside(skymap.level[idx]),
        order="nested",
    )
    n = len(idx)
    logm = rng.normal(10.0, 0.8, n)
    logm[::10] = np.nan  # a realistic fraction with no stellar mass
    return pd.DataFrame(
        {
            "Name": [f"TEST{i:04d}" for i in range(n)],
            "RAJ2000": lon.to_value(u.deg),
            "DEJ2000": lat.to_value(u.deg),
            "Dist": rng.uniform(40.0, 160.0, n),
            "e_Dist": rng.uniform(1.0, 20.0, n),
            "z": np.nan,
            "logM": logm,
            "W1mag": rng.uniform(10.0, 16.0, n),
            "E(B-V)": rng.uniform(0.0, 0.2, n),
        }
    )


def test_derive_columns_adds_physical_quantities(catalog):
    config = RankingConfig()
    out = derive_columns(catalog, REGALADE, config)
    for col in ("dist", "dist_err", "z", "mass", "logmass", "absmag_W1", "lum_W1"):
        assert col in out.columns
    assert np.all(out["dist"] == catalog["Dist"])
    # dist_err must always be at least the peculiar-velocity floor
    floor = config.peculiar_velocity / (100.0 * config.h)
    assert np.all(out["dist_err"] >= floor - 1e-9)
    good = np.isfinite(out["logmass"])
    np.testing.assert_allclose(out.loc[good, "mass"], 10.0 ** out.loc[good, "logmass"])


def test_absolute_magnitude_and_luminosity_are_consistent(catalog):
    out = derive_columns(catalog, REGALADE, RankingConfig())
    np.testing.assert_allclose(
        out["lum_W1"], luminosity_lsun(out["absmag_W1"].to_numpy(), "W1"), rtol=1e-12
    )
    # A galaxy twice as far with the same apparent magnitude is 4x as luminous.
    near = catalog.iloc[:1].copy()
    far = near.copy()
    far["Dist"] = near["Dist"].to_numpy() * 2
    far["E(B-V)"] = near["E(B-V)"].to_numpy()
    l_near = derive_columns(near, REGALADE, RankingConfig())["lum_W1"].iloc[0]
    l_far = derive_columns(far, REGALADE, RankingConfig())["lum_W1"].iloc[0]
    assert l_far / l_near == pytest.approx(4.0, rel=1e-9)


def test_distance_redshift_roundtrip():
    conv = DistanceConverter(get_cosmology(h=0.7))
    d = np.array([10.0, 100.0, 500.0, 2000.0])
    np.testing.assert_allclose(conv.z_to_distance(conv.distance_to_z(d)), d, rtol=1e-4)


def test_hubble_constant_scales_distance():
    d70 = get_cosmology(h=0.7).luminosity_distance(0.01).value
    d100 = get_cosmology(h=1.0).luminosity_distance(0.01).value
    assert d100 == pytest.approx(d70 * 0.7, rel=1e-3)


def test_evaluate_weight_expressions(catalog):
    out = derive_columns(catalog, REGALADE, RankingConfig())
    np.testing.assert_allclose(evaluate_weight(out, "1"), 1.0)
    mass = evaluate_weight(out, "mass")
    good = np.isfinite(out["logmass"])
    np.testing.assert_allclose(mass[good.to_numpy()], out.loc[good, "mass"])
    # Missing inputs and negatives are zeroed, not propagated as NaN.
    assert np.all(np.isfinite(mass))
    assert np.all(mass[~good.to_numpy()] == 0.0)
    assert np.all(evaluate_weight(out, "-mass") == 0.0)


def test_evaluate_weight_rejects_unknown_column(catalog):
    out = derive_columns(catalog, REGALADE, RankingConfig())
    with pytest.raises(ValueError, match="Available columns"):
        evaluate_weight(out, "not_a_column * 2")


def test_uniform_ranking_is_pure_3d(catalog, skymap):
    ranked = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(weights=()))
    assert ranked["weight"].to_numpy() == pytest.approx(1.0)
    np.testing.assert_allclose(ranked["prob_host"], ranked["prob_host_3d_only"])
    # ranking must be monotonically decreasing in dP/dV
    dp = ranked["dp_dv"].to_numpy()
    assert np.all(np.diff(dp) <= 1e-30)
    assert ranked["prob_host"].sum() == pytest.approx(1.0)
    assert ranked["rank"].tolist() == list(range(1, len(ranked) + 1))


def test_mass_weighting_changes_the_order(catalog, skymap):
    plain = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(weights=()))
    weighted = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(weights=("mass",)))
    assert weighted["prob_host"].sum() == pytest.approx(1.0)
    assert plain["Name"].tolist() != weighted["Name"].tolist()
    # the pure-3D column must survive unchanged, so the two are comparable
    common = weighted.set_index("Name")["prob_host_3d_only"]
    reference = plain.set_index("Name")["prob_host_3d_only"]
    np.testing.assert_allclose(common.sort_index(), reference.sort_index(), rtol=1e-12)


def test_missing_weight_input_gets_median_not_zero(catalog, skymap):
    ranked = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(weights=("mass",)))
    no_mass = ~np.isfinite(ranked["logmass"].to_numpy())
    assert no_mass.sum() > 0
    # they are still in the ranking, with a finite non-zero weight
    assert np.all(ranked.loc[no_mass, "weight"] > 0)
    assert np.all(np.isfinite(ranked.loc[no_mass, "weight"]))


def test_weight_clipping_limits_dynamic_range(catalog, skymap):
    clipped = rank_galaxies(
        catalog, skymap, REGALADE, RankingConfig(weights=("mass",), weight_clip_percentile=90.0)
    )
    unclipped = rank_galaxies(
        catalog, skymap, REGALADE, RankingConfig(weights=("mass",), weight_clip_percentile=None)
    )
    assert clipped["weight"].max() < unclipped["weight"].max()


def test_multiple_weights_multiply(catalog, skymap):
    config = RankingConfig(weights=("mass", "lum_W1"), weight_clip_percentile=None)
    ranked = rank_galaxies(catalog, skymap, REGALADE, config)
    terms = [c for c in ranked.columns if c.startswith("w_")]
    assert len(terms) == 2
    product = np.prod([ranked[c].to_numpy() for c in terms], axis=0)
    np.testing.assert_allclose(ranked["weight"], product, rtol=1e-12)


def test_volume_contour_cut_reduces_sample(catalog, skymap):
    loose = rank_galaxies(catalog, skymap, REGALADE, RankingConfig())
    tight = rank_galaxies(
        catalog, skymap, REGALADE, RankingConfig(volume_credible_level=0.5)
    )
    assert len(tight) < len(loose)
    assert np.all(tight["credible_level_3d"] <= 0.5)
    assert tight["prob_host"].sum() == pytest.approx(1.0)


def test_galaxies_without_distance_are_dropped(catalog, skymap):
    broken = catalog.copy()
    broken.loc[:9, "Dist"] = np.nan
    ranked = rank_galaxies(broken, skymap, REGALADE, RankingConfig())
    assert len(ranked) == len(catalog) - 10


def test_output_columns_renames_and_orders(catalog, skymap):
    ranked = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(weights=("mass",)))
    table = output_columns(ranked, REGALADE, extra=["lum_W1"])
    assert list(table.columns)[:5] == ["rank", "name", "ra", "dec", "dist"]
    assert "lum_W1" in table.columns
    assert table["name"].iloc[0].startswith("TEST")


def test_cosmology_only_enters_through_derived_quantities(catalog, skymap):
    """The 3D density uses catalogue distances directly, so with the
    peculiar-velocity floor switched off it must not depend on H0 at all --
    only the derived redshifts and luminosities do."""
    a = rank_galaxies(
        catalog, skymap, REGALADE, RankingConfig(h=0.7, peculiar_velocity=0.0)
    )
    b = rank_galaxies(
        catalog, skymap, REGALADE, RankingConfig(h=0.674, peculiar_velocity=0.0)
    )
    np.testing.assert_allclose(a["dp_dv"], b["dp_dv"], rtol=1e-12)
    assert not np.allclose(a["z"], b["z"])


def test_peculiar_velocity_floor_scales_with_hubble(catalog, skymap):
    """The peculiar-velocity distance floor is v_pec / H0, so a lower H0 gives
    a larger floor -- and it must show up in dist_err."""
    high = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(h=1.0))
    low = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(h=0.5))
    assert low["dist_err"].min() > high["dist_err"].min()
    np.testing.assert_allclose(
        low["dist_err"].min() ** 2 - high["dist_err"].min() ** 2,
        (500.0 / 50.0) ** 2 - (500.0 / 100.0) ** 2,
        rtol=1e-6,
    )


def test_unphysical_stellar_mass_is_rejected(catalog, skymap):
    """A 10^15 Msun catalogue entry must not be allowed to take over the list."""
    broken = catalog.copy()
    broken.loc[5, "logM"] = 15.1  # cluster-scale: not a galaxy mass
    ranked = rank_galaxies(broken, skymap, REGALADE, RankingConfig(weights=("mass",)))
    assert ranked["logmass"].max() <= RankingConfig().max_logmass
    bad = ranked[ranked["Name"] == broken.loc[5, "Name"]]
    assert len(bad) == 1
    # it keeps a place in the ranking, at the median weight, not the top
    assert bad["weight"].iloc[0] == pytest.approx(np.median(ranked["weight"]), rel=1e-6)
    assert bad["prob_host"].iloc[0] < 0.1


def test_max_logmass_can_be_disabled(catalog, skymap):
    broken = catalog.copy()
    broken.loc[5, "logM"] = 15.1
    ranked = rank_galaxies(
        broken, skymap, REGALADE, RankingConfig(weights=("mass",), max_logmass=None)
    )
    assert ranked["logmass"].max() == pytest.approx(15.1)
    assert ranked["Name"].iloc[0] == broken.loc[5, "Name"]


@pytest.mark.parametrize(
    "column", ["prob_host", "prob_host_3d_only", "dp_dv", "credible_level_3d"]
)
def test_plottable_columns_reach_the_output_table(catalog, skymap, column):
    """Anything --plot-color offers must actually be in the default output."""
    ranked = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(weights=("mass",)))
    assert column in output_columns(ranked, REGALADE).columns


# --- distance-free catalogues and magnitude limits -------------------------

DES_LIKE = CatalogSpec(
    name="des-like",
    description="photometry only, no redshift",
    vizier_table="II/371/des_dr2",
    ra_col="RA_ICRS",
    dec_col="DE_ICRS",
    id_col="DES",
    distance_free=True,
    mag_cols={"g": "gmag", "r": "rmag", "i": "imag"},
)


def test_a_spec_without_distance_must_say_so():
    """So a mistyped distance column still raises instead of silently
    dropping the ranking to two dimensions."""
    with pytest.raises(ValueError, match="distance or a redshift"):
        CatalogSpec(name="oops", description="", ra_col="RA", dec_col="DE")
    assert DES_LIKE.has_distance is False
    assert REGALADE.has_distance is True


def test_mag_column_lookup_is_case_insensitive_and_explicit():
    assert DES_LIKE.mag_column("r") == "rmag"
    assert DES_LIKE.mag_column("R") == "rmag"
    with pytest.raises(KeyError, match="no 'K' magnitude"):
        DES_LIKE.mag_column("K")


def _sky_frame(skymap, n=60, seed=5):
    import astropy_healpix as ah
    from astropy import units as u

    rng = np.random.default_rng(seed)
    idx = rng.choice(skymap._density_order[: skymap._n_cells_for(0.9)], n, replace=False)
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[idx].astype(np.int64), ah.level_to_nside(skymap.level[idx]), order="nested"
    )
    return pd.DataFrame(
        {
            "DES": [f"DES J{i:04d}" for i in range(n)],
            "RA_ICRS": lon.to_value(u.deg),
            "DE_ICRS": lat.to_value(u.deg),
            "gmag": rng.uniform(16, 23, n),
            "rmag": rng.uniform(15, 22, n),
            "imag": rng.uniform(15, 22, n),
        }
    )


def test_distance_free_catalogue_ranks_on_the_sky_posterior(skymap):
    df = _sky_frame(skymap)
    out = rank_galaxies(df, skymap, DES_LIKE, RankingConfig())

    # The ranking quantity is the 2D posterior, and dp_dv is not invented.
    assert "dp_dv" not in out.columns
    assert "prob_host_2d_only" in out.columns
    assert out["prob_host"].sum() == pytest.approx(1.0)
    expected = out["prob_density_2d"] / out["prob_density_2d"].sum()
    assert out["prob_host"].to_numpy() == pytest.approx(expected.to_numpy())
    assert out["rank"].is_monotonic_increasing


def test_distance_free_output_drops_the_distance_columns(skymap):
    out = output_columns(rank_galaxies(_sky_frame(skymap), skymap, DES_LIKE, RankingConfig()),
                         DES_LIKE)
    for hidden in ("dist", "dist_err", "dp_dv", "credible_level_3d", "prob_host_3d_only"):
        assert hidden not in out.columns
    assert "prob_density_2d" in out.columns
    assert "prob_host_2d_only" in out.columns


def test_3d_output_is_unchanged_by_the_2d_support(skymap, catalog):
    out = output_columns(rank_galaxies(catalog, skymap, REGALADE, RankingConfig()), REGALADE)
    assert "dp_dv" in out.columns and "prob_host_3d_only" in out.columns
    for hidden in ("prob_density_2d", "prob_host_2d_only", "rank_2d_only"):
        assert hidden not in out.columns


def test_volume_contour_is_refused_without_distances(skymap):
    config = RankingConfig(volume_credible_level=0.5)
    with pytest.raises(ValueError, match="needs distances"):
        rank_galaxies(_sky_frame(skymap), skymap, DES_LIKE, config)


def test_mag_limit_keeps_only_the_bright_and_measured():
    from gwhost.catalogs import apply_mag_limits

    df = pd.DataFrame({"rmag": [17.0, 19.0, 19.5, np.nan], "imag": [17.0, 18.0, 18.0, 18.0]})
    kept = apply_mag_limits(df, DES_LIKE, {"r": 19.0})
    # <= the limit is in; fainter is out; unmeasured is out, because an
    # unmeasured source is not a source known to be bright.
    assert kept["rmag"].tolist() == [17.0, 19.0]

    # Several bands have to be satisfied together.
    both = apply_mag_limits(df, DES_LIKE, {"r": 19.0, "i": 17.5})
    assert both["rmag"].tolist() == [17.0]

    assert len(apply_mag_limits(df, DES_LIKE, {})) == len(df)
    assert len(apply_mag_limits(df, DES_LIKE, None)) == len(df)


def test_mag_limit_cache_key_tracks_the_cut():
    from gwhost.catalogs import _mag_key

    assert _mag_key(None) == _mag_key({}) == ""
    assert _mag_key({"r": 19.0}) != _mag_key({"r": 20.0})
    # Order must not matter, or the same cut would cache twice.
    assert _mag_key({"r": 19.0, "i": 20.0}) == _mag_key({"i": 20.0, "r": 19.0})


# --- credible area vs credible volume --------------------------------------


def test_sky_only_ranks_on_the_area_even_with_distances(skymap, catalog):
    """REGALADE has distances; --sky-only must ignore them for the ranking
    while still reporting them, since that is the comparison being asked for."""
    out = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(sky_only=True))

    expected = out["prob_density_2d"] / out["prob_density_2d"].sum()
    assert out["prob_host"].to_numpy() == pytest.approx(expected.to_numpy())
    assert "prob_host_2d_only" in out.columns
    assert "prob_host_3d_only" not in out.columns
    # The distance-derived columns survive: they are what the area/volume
    # comparison is made of.
    for kept in ("dist", "dp_dv", "credible_level_3d"):
        assert kept in out.columns


def test_sky_only_and_3d_rank_the_same_galaxies_differently(skymap, catalog):
    in_3d = rank_galaxies(catalog, skymap, REGALADE, RankingConfig())
    on_sky = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(sky_only=True))
    assert len(in_3d) == len(on_sky)
    assert set(in_3d["Name"]) == set(on_sky["Name"])
    # Same galaxies, different order: distance is doing work in the 3D ranking.
    assert in_3d["Name"].tolist() != on_sky["Name"].tolist()


def test_sky_only_output_keeps_both_column_families(skymap, catalog):
    out = output_columns(
        rank_galaxies(catalog, skymap, REGALADE, RankingConfig(sky_only=True)), REGALADE
    )
    assert "prob_host_2d_only" in out.columns
    assert "dist" in out.columns and "credible_level_3d" in out.columns
    assert "prob_host_3d_only" not in out.columns


def test_area_vs_volume_counts_the_volume_as_a_subset(skymap, catalog):
    from gwhost.ranking import area_vs_volume_counts

    out = rank_galaxies(catalog, skymap, REGALADE, RankingConfig(sky_only=True))
    counts = area_vs_volume_counts(out, 0.9)
    assert counts["area"] == len(out)
    # Every galaxy is in the area by construction; the volume is a subset,
    # because sky coincidence does not imply the right distance.
    assert counts["volume"] is not None
    assert 0 <= counts["volume"] <= counts["area"]
    assert counts["volume"] == int((out["credible_level_3d"] <= 0.9).sum())


def test_area_vs_volume_counts_without_a_volume_level(skymap, catalog):
    from gwhost.ranking import area_vs_volume_counts

    out = rank_galaxies(
        catalog, skymap, REGALADE, RankingConfig(compute_volume_level=False)
    )
    counts = area_vs_volume_counts(out, 0.9)
    assert counts["area"] == len(out)
    assert counts["volume"] is None


def test_area_vs_volume_counts_for_a_distance_free_catalogue(skymap):
    from gwhost.ranking import area_vs_volume_counts

    out = rank_galaxies(_sky_frame(skymap), skymap, DES_LIKE, RankingConfig())
    counts = area_vs_volume_counts(out, 0.9)
    assert counts["area"] == len(out)
    assert counts["volume"] is None


def test_spec_batch_size_caps_the_default_but_never_raises_it():
    from gwhost.catalogs import DES_DR2

    assert DES_DR2.vizier_batch_size == 4
    assert REGALADE.vizier_batch_size is None
    # The effective size is the smaller of the two, so --max-tiles style
    # tuning can still make it smaller but not larger than the spec allows.
    for default, spec_hint, expected in [(24, 4, 4), (2, 4, 2), (24, None, 24)]:
        assert min(default, spec_hint or default) == expected


def test_spec_columns_covers_everything_the_pipeline_reads():
    from gwhost.catalogs import DES_DR2_HATS, spec_columns

    cols = spec_columns(REGALADE)
    for needed in (REGALADE.ra_col, REGALADE.dec_col, REGALADE.id_col,
                   REGALADE.dist_col, REGALADE.dist_err_col, REGALADE.z_col,
                   REGALADE.log_mass_col, REGALADE.ebv_col):
        assert needed in cols
    assert all(c in cols for c in REGALADE.mag_cols.values())
    assert all(c in cols for c in REGALADE.extra_cols)
    assert len(cols) == len(set(cols)), "no duplicates, lsdb rejects them"

    # A weight written against a raw catalogue column has to be pulled in too.
    extra = spec_columns(DES_DR2_HATS, ["EXTENDED_CLASS_COADD", "SOMETHING_ELSE"])
    assert "SOMETHING_ELSE" in extra
    assert extra.count("EXTENDED_CLASS_COADD") == 1


def test_hats_des_spec_is_the_same_survey_with_its_own_column_names():
    from gwhost.catalogs import DES_DR2, DES_DR2_HATS

    assert DES_DR2_HATS.hats_url and DES_DR2.vizier_table
    assert DES_DR2_HATS.has_distance is False
    # Same bands, different spellings -- VizieR abbreviates, HATS keeps DES's.
    assert set(DES_DR2_HATS.mag_cols) == set(DES_DR2.mag_cols)
    assert DES_DR2_HATS.mag_cols["r"] == "MAG_AUTO_R_DERED"
    assert DES_DR2.mag_cols["r"] == "rmag"


def test_massless_catalogue_drops_the_logmass_column(skymap):
    out = output_columns(
        rank_galaxies(_sky_frame(skymap), skymap, DES_LIKE, RankingConfig()), DES_LIKE
    )
    assert "logmass" not in out.columns


# --- DES XGBoost star/galaxy constraint ------------------------------------

XGB_LIKE = CatalogSpec(
    name="xgb-like",
    description="",
    ra_col="RA",
    dec_col="DEC",
    distance_free=True,
    xgb_col="EXT_XGB",
    mag_cols={"r": "MAG_R"},
)


def test_xgb_class_keeps_only_the_galaxy_end():
    from gwhost.catalogs import apply_xgb_class

    # 0 = high-confidence star ... 4 = high-confidence galaxy, and -9 is DES's
    # "could not classify" sentinel.
    df = pd.DataFrame({"EXT_XGB": [-9, 0, 1, 2, 3, 4], "MAG_R": np.arange(6.0)})
    assert apply_xgb_class(df, XGB_LIKE, 4)["EXT_XGB"].tolist() == [4]
    assert apply_xgb_class(df, XGB_LIKE, 3)["EXT_XGB"].tolist() == [3, 4]
    # Any cut drops the unclassified sentinel, including a cut at 0.
    assert apply_xgb_class(df, XGB_LIKE, 0)["EXT_XGB"].tolist() == [0, 1, 2, 3, 4]
    # ...and None means no cut at all, sentinel included.
    assert len(apply_xgb_class(df, XGB_LIKE, None)) == 6


def test_xgb_class_ignores_a_catalogue_without_the_classifier():
    from gwhost.catalogs import apply_xgb_class

    df = pd.DataFrame({"a": [1, 2, 3]})
    assert len(apply_xgb_class(df, DES_LIKE, 4)) == 3


def test_xgb_class_needs_the_column_to_be_present():
    from gwhost.catalogs import apply_xgb_class

    with pytest.raises(KeyError, match="EXT_XGB"):
        apply_xgb_class(pd.DataFrame({"a": [1]}), XGB_LIKE, 4)


def test_des_y6_declares_the_classifier_and_dr2_does_not():
    from gwhost.catalogs import DEFAULT_XGB_CLASS, DES_DR2, DES_DR2_HATS, DES_Y6_GOLD

    assert DES_Y6_GOLD.xgb_col == "EXT_XGB"
    assert DES_DR2.xgb_col is None and DES_DR2_HATS.xgb_col is None
    assert DEFAULT_XGB_CLASS == 4
    # The classifier column has to be fetched for the default cut to apply.
    from gwhost.catalogs import spec_columns

    assert "EXT_XGB" in spec_columns(DES_Y6_GOLD)


def test_class_column_reaches_the_output(skymap):
    """The default cut is on this column, so it has to be visible."""
    rng = np.random.default_rng(3)
    frame = _sky_frame(skymap, n=40).rename(
        columns={"RA_ICRS": "RA", "DE_ICRS": "DEC", "rmag": "MAG_R"}
    )
    frame["EXT_XGB"] = rng.integers(0, 5, len(frame))
    out = output_columns(
        rank_galaxies(frame, skymap, XGB_LIKE, RankingConfig()), XGB_LIKE
    )
    assert "EXT_XGB" in out.columns
