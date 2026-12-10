"""Plot tests.  Offline: checked-in skymap plus a synthetic catalogue."""

import numpy as np
import pandas as pd
import pytest

from gwhost.catalogs import REGALADE
from gwhost.plotting import (
    RA_UNITS,
    _enclosing_centre,
    choose_projection,
    crop_to_region,
    freest_offset,
    orient_axes,
    plot_ranking,
    region_geometry,
)
from gwhost.ranking import RankingConfig, output_columns, rank_galaxies
from gwhost.skymap import GWSkymap

SKYMAP = "tests/data/S251112cm_Bilby.multiorder.fits"


@pytest.fixture(scope="module")
def skymap():
    return GWSkymap.from_file(SKYMAP, event_id="S251112cm")


@pytest.fixture(scope="module")
def ranked(skymap):
    """A ranked table spread over the whole 90% region, which for this event is
    three well-separated lobes -- the case that breaks naive plotting."""
    import astropy_healpix as ah
    from astropy import units as u

    rng = np.random.default_rng(11)
    idx = rng.choice(skymap._density_order[: skymap._n_cells_for(0.9)], 800, replace=False)
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[idx].astype(np.int64),
        ah.level_to_nside(skymap.level[idx]),
        order="nested",
    )
    df = pd.DataFrame(
        {
            "Name": [f"TESTGAL {i:04d}" for i in range(len(idx))],
            "RAJ2000": lon.to_value(u.deg),
            "DEJ2000": lat.to_value(u.deg),
            "Dist": rng.uniform(40, 160, len(idx)),
            "e_Dist": rng.uniform(1, 15, len(idx)),
            "z": np.nan,
            "logM": rng.normal(10, 0.7, len(idx)),
            "W1mag": rng.uniform(11, 15, len(idx)),
            "E(B-V)": np.zeros(len(idx)),
        }
    )
    table = rank_galaxies(df, skymap, REGALADE, RankingConfig(weights=("mass",)))
    return output_columns(table, REGALADE)


def _image_shape(path):
    from matplotlib.image import imread

    return imread(str(path)).shape


def test_region_geometry_uses_the_posterior_peak(skymap):
    geom = region_geometry(skymap, 0.9)
    # The peak must be the highest-density cell, not the barycentre: this
    # event's lobes straddle the sky and their barycentre is empty sky.
    peak_density = skymap.lookup(
        [geom["peak"].ra.deg], [geom["peak"].dec.deg]
    ).prob_density[0]
    assert peak_density == pytest.approx(skymap.prob_density.max())
    assert 0 < geom["r90_deg"] <= geom["extent_deg"]


def test_auto_projection_picks_all_sky_for_a_spread_region(skymap):
    args = choose_projection(skymap, 0.9, "auto")
    assert "mollweide" in args["projection"]
    assert "radius" not in args


def test_auto_projection_zooms_on_a_compact_region(skymap):
    # The 0.5% region is a single small blob around the peak.
    args = choose_projection(skymap, 0.005, "auto")
    assert args["projection"].endswith(("zoom", "globe"))
    assert "center" in args


def test_explicit_zoom_is_bounded(skymap):
    args = choose_projection(skymap, 0.9, "zoom")
    assert args["projection"].endswith("zoom")
    # A zoom must never be asked to span a region it cannot project.
    assert 0 < args["radius"].to_value("deg") <= 30.0


def test_plot_writes_a_readable_figure(tmp_path, skymap, ranked):
    out = plot_ranking(skymap, ranked, tmp_path / "sky.png", dpi=100)
    assert out.exists()
    height, width = _image_shape(out)[:2]
    assert 400 < width < 4000
    assert 300 < height < 4000


@pytest.mark.parametrize("projection", ["mollweide", "aitoff", "globe", "zoom"])
def test_every_projection_stays_a_sane_size(tmp_path, skymap, ranked, projection):
    """Regression: AutoScaledWCSAxes autoscales to the data, and unclipped
    labels for galaxies outside a zoom or globe frame used to grow the saved
    figure to hundreds of megapixels."""
    out = plot_ranking(
        skymap, ranked, tmp_path / f"{projection}.png", projection=projection, dpi=100
    )
    height, width = _image_shape(out)[:2]
    assert width * height < 12_000_000, f"{projection} produced a {width}x{height} image"
    assert width > 300 and height > 300


def test_plot_top_and_label_top(tmp_path, skymap, ranked):
    out = plot_ranking(
        skymap, ranked, tmp_path / "top.png", plot_top=25, label_top=0, dpi=100
    )
    assert out.exists()


def test_plot_color_by_pure_3d(tmp_path, skymap, ranked):
    out = plot_ranking(
        skymap,
        ranked,
        tmp_path / "3d.png",
        prob_column="prob_host_3d_only",
        dpi=100,
    )
    assert out.exists()


def test_plot_rejects_missing_column(tmp_path, skymap, ranked):
    with pytest.raises(ValueError, match="not in the ranked table"):
        plot_ranking(skymap, ranked, tmp_path / "x.png", prob_column="nope")


def test_plot_rejects_all_zero_probability(tmp_path, skymap, ranked):
    dead = ranked.copy()
    dead["prob_host"] = 0.0
    with pytest.raises(ValueError, match="No galaxies with a positive"):
        plot_ranking(skymap, dead, tmp_path / "x.png")


def test_plot_survives_a_single_galaxy(tmp_path, skymap, ranked):
    out = plot_ranking(skymap, ranked.head(1), tmp_path / "one.png", dpi=100)
    assert out.exists()


def test_pdf_output(tmp_path, skymap, ranked):
    out = plot_ranking(skymap, ranked, tmp_path / "sky.pdf", dpi=100)
    assert out.exists() and out.stat().st_size > 5000


def _axes(projection, **kw):
    import ligo.skymap.plot  # noqa: F401  registers the projections
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6, 6))
    return fig, fig.add_subplot(projection=projection, **kw)


def test_zoom_axes_put_right_ascension_along_the_bottom():
    """Left to WCSAxes, a zoom frame labels RA on top, over the title."""
    fig, ax = _axes("astro zoom", center="7.5d 45.8d", radius="1.8 deg")
    try:
        assert orient_axes(ax) is True
        lon, lat = ax.coords[0], ax.coords[1]
        assert lon.get_ticklabel_position() == ["b"]
        assert lon.get_axislabel_position() == ["b"]
        assert lat.get_ticklabel_position() == ["l"]
        assert lon.get_axislabel() == "Right ascension"
        assert lat.get_axislabel() == "Declination"
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)


def test_globe_axes_keep_their_own_labels():
    """A globe's frame is elliptical: pinning to a bottom spine that does not
    exist blanks its tick labels, and an axis label lands over the data."""
    fig, ax = _axes("astro globe", center="7.5d 45.8d")
    try:
        assert "b" not in ax.coords.frame
        assert orient_axes(ax) is False
        for coord in (ax.coords[0], ax.coords[1]):
            assert coord.get_axislabel() == ""
            # ...and its tick labels stay on a spine the frame actually has
            assert set(coord.get_ticklabel_position()) <= set(ax.coords.frame)
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)


OFFSETS = [(12.0, 5.0), (12.0, -13.0), (-19.0, 5.0), (-19.0, -13.0)]


def test_label_offsets_move_apart_for_coincident_candidates():
    """The top candidates of a well-localized event sit on top of each other,
    so a fixed offset stacks their rank numbers into an illegible blob."""
    first = freest_offset(0.5, 0.5, [], OFFSETS, 540.0, 540.0)
    assert first == OFFSETS[0]

    placed = [(0.5 + first[0] / 540.0, 0.5 + first[1] / 540.0)]
    second = freest_offset(0.5, 0.5, placed, OFFSETS, 540.0, 540.0)
    assert second != first

    # ...and the one it picked really is the furthest available.
    clearances = {
        off: np.hypot(0.5 + off[0] / 540.0 - placed[0][0], 0.5 + off[1] / 540.0 - placed[0][1])
        for off in OFFSETS
    }
    assert clearances[second] == max(clearances.values())


def test_label_offsets_leave_an_isolated_candidate_at_the_default():
    """A label on the far side of the frame must not move this one."""
    assert freest_offset(0.1, 0.1, [(0.9, 0.9)], OFFSETS, 540.0, 540.0) == OFFSETS[0]


@pytest.mark.parametrize("projection", ["mollweide", "aitoff", "globe", "zoom"])
def test_axes_default_to_degrees(skymap, projection):
    """Without the units ligo.skymap falls back to hourangle, so every
    projection has to be asked for degrees explicitly."""
    args = choose_projection(skymap, 0.9, projection)
    assert args["projection"] == f"astro degrees {projection}"


@pytest.mark.parametrize("units", RA_UNITS)
def test_ra_units_reach_the_axes(tmp_path, skymap, ranked, units):
    import ligo.skymap.plot  # noqa: F401  registers the projections
    import matplotlib.pyplot as plt

    args = choose_projection(skymap, 0.9, "zoom", ra_units=units)
    fig = plt.figure(figsize=(4, 4))
    try:
        ax = fig.add_subplot(**args)
        expected = "deg" if units == "degrees" else "hourangle"
        assert str(ax.coords[0].get_format_unit()) == expected
    finally:
        plt.close(fig)

    # ...and the whole plot still renders with either
    out = plot_ranking(
        skymap, ranked, tmp_path / f"{units}.png", ra_units=units, dpi=80
    )
    assert out.stat().st_size > 10_000


def test_unknown_ra_units_are_rejected(skymap):
    with pytest.raises(ValueError, match="ra_units"):
        choose_projection(skymap, 0.9, "zoom", ra_units="radians")


def test_enclosing_centre_sits_between_two_lobes():
    """A plain centroid follows cell counts; the enclosing centre follows
    geometry, which is what a frame has to contain."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    # One finely tiled lobe and one sparse lobe 12 deg away, like GW190814.
    main = SkyCoord([0.0] * 200 * u.deg, [0.0] * 200 * u.deg)
    far = SkyCoord([12.0] * 10 * u.deg, [0.0] * 10 * u.deg)
    both = SkyCoord([*main.ra.deg, *far.ra.deg] * u.deg, [*main.dec.deg, *far.dec.deg] * u.deg)
    vectors = np.asarray(both.cartesian.xyz.value, dtype=float).reshape(3, -1)

    x, y, z = _enclosing_centre(vectors)
    centre = SkyCoord(
        ra=np.rad2deg(np.arctan2(y, x)) * u.deg,
        dec=np.rad2deg(np.arcsin(np.clip(z, -1.0, 1.0))) * u.deg,
    )
    # Halfway, not pulled into the 20x more numerous lobe.
    assert centre.ra.deg == pytest.approx(6.0, abs=0.3)
    assert centre.separation(both).to_value(u.deg).max() == pytest.approx(6.0, abs=0.3)

    # ...and that beats centring on either lobe.
    for anchor in (main[0], far[0]):
        assert centre.separation(both).to_value(u.deg).max() < anchor.separation(
            both
        ).to_value(u.deg).max()


def _geometry(skymap, **overrides):
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    geom = {
        "peak": SkyCoord(10.0 * u.deg, -20.0 * u.deg),
        "centre": SkyCoord(10.0 * u.deg, -20.0 * u.deg),
        "core": SkyCoord([10.0] * u.deg, [-20.0] * u.deg),
        "peak_index": 0,
        "r50_deg": 1.0,
        "r90_deg": 2.0,
        "r_frame_deg": 3.0,
        "extent_deg": 4.0,
    }
    geom.update(overrides)
    return geom


@pytest.mark.parametrize(
    ("r_frame", "extent", "expected"),
    [
        # A compact region with one far outlier is still a zoom: GW190814 has
        # a faint lobe 12 deg out and used to land on a whole hemisphere.
        (7.6, 12.5, "zoom"),
        (2.0, 60.0, "zoom"),
        (25.0, 30.0, "zoom"),
        (45.0, 60.0, "globe"),
        (80.0, 170.0, "mollweide"),
    ],
)
def test_projection_follows_the_covered_radius_not_the_extent(
    monkeypatch, skymap, r_frame, extent, expected
):
    import gwhost.plotting as plotting

    monkeypatch.setattr(
        plotting,
        "region_geometry",
        lambda s, lv: _geometry(s, r_frame_deg=r_frame, extent_deg=extent),
    )
    args = choose_projection(skymap, 0.9)
    assert args["projection"].endswith(expected)


def test_zoom_radius_covers_the_region(monkeypatch, skymap):
    import gwhost.plotting as plotting

    monkeypatch.setattr(
        plotting, "region_geometry", lambda s, lv: _geometry(s, r_frame_deg=7.6, extent_deg=12.5)
    )
    args = choose_projection(skymap, 0.9)
    assert args["radius"].to_value("deg") >= 7.6


def test_region_geometry_centre_encloses_the_core(skymap):
    import astropy.units as u

    geom = region_geometry(skymap, 0.5)
    worst = geom["centre"].separation(geom["core"]).to_value(u.deg).max()
    assert worst == pytest.approx(geom["r_frame_deg"], rel=1e-9)
    assert geom["r_frame_deg"] <= geom["extent_deg"] + 1e-9
    assert geom["r50_deg"] <= geom["r90_deg"]


def test_crop_tightens_the_frame_without_escaping_it(skymap):
    import matplotlib.pyplot as plt

    args = choose_projection(skymap, 0.005)
    if not args["projection"].endswith("zoom"):
        pytest.skip("this level does not produce a zoom")
    fig = plt.figure(figsize=(5, 5))
    try:
        ax = fig.add_subplot(**args)
        before_x, before_y = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        assert crop_to_region(ax, region_geometry(skymap, 0.005)["core"]) is True
        after_x, after_y = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        # Never wider than the frame it started from, and smaller in at least
        # one direction -- a square frame rarely fits the region exactly.
        assert after_x[0] >= before_x[0] - 1e-6 and after_x[1] <= before_x[1] + 1e-6
        assert after_y[0] >= before_y[0] - 1e-6 and after_y[1] <= before_y[1] + 1e-6
        shrunk_x = (after_x[1] - after_x[0]) < (before_x[1] - before_x[0])
        shrunk_y = (after_y[1] - after_y[0]) < (before_y[1] - before_y[0])
        assert shrunk_x or shrunk_y
    finally:
        plt.close(fig)


def test_marker_floor_grows_for_a_sparse_field(tmp_path, skymap, ranked):
    """A sparse field rendered with a crowded field's marker floor is specks."""
    from gwhost.plotting import _MARKER_FLOOR_SCALE, _MARKER_REFERENCE_COUNT

    lo, hi = _MARKER_FLOOR_SCALE
    scale = lambda n: float(np.clip(np.sqrt(_MARKER_REFERENCE_COUNT / n), lo, hi))  # noqa: E731
    assert scale(200) > scale(2000) > scale(_MARKER_REFERENCE_COUNT)
    assert scale(_MARKER_REFERENCE_COUNT) == pytest.approx(1.0)
    # A crowded field must never be pushed below the tuned floor.
    assert scale(10 * _MARKER_REFERENCE_COUNT) == pytest.approx(lo)
    assert scale(1) == pytest.approx(hi)
