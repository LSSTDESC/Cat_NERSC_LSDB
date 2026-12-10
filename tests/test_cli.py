"""CLI wiring tests.  Offline: no GraceDB or VizieR access."""

import numpy as np
import pandas as pd
import pytest

from gwhost import cli

SKYMAP = "tests/data/S251112cm_Bilby.multiorder.fits"


def test_credible_accepts_fraction_and_percent():
    assert cli._credible("0.9") == pytest.approx(0.9)
    assert cli._credible("90") == pytest.approx(0.9)
    assert cli._credible("1") == pytest.approx(1.0)
    assert cli._credible("50") == pytest.approx(0.5)
    import argparse

    for bad in ("0", "-5"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._credible(bad)


def test_info_on_local_skymap(capsys):
    assert cli.main(["info", SKYMAP]) == 0
    out = capsys.readouterr().out
    assert "S251112cm" in out
    assert "90% sky area" in out
    assert "deg^2" in out


def test_catalogs_lists_registry(capsys):
    assert cli.main(["catalogs"]) == 0
    out = capsys.readouterr().out
    assert "regalade" in out
    assert "J/A+A/706/A284/regalade" in out
    assert "glade+" in out


def test_rank_uses_local_skymap_and_stubbed_catalog(monkeypatch, tmp_path, capsys):
    """Full `rank` path with the catalogue query stubbed out."""
    import astropy_healpix as ah
    from astropy import units as u

    from gwhost.skymap import GWSkymap

    skymap = GWSkymap.from_file(SKYMAP)
    rng = np.random.default_rng(3)
    idx = rng.choice(skymap._density_order[: skymap._n_cells_for(0.9)], 400, replace=False)
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[idx].astype(np.int64),
        ah.level_to_nside(skymap.level[idx]),
        order="nested",
    )
    stub = pd.DataFrame(
        {
            "Name": [f"G{i}" for i in range(len(idx))],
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

    called = {}

    def fake_open(spec, moc, dist_range=None, **kwargs):
        called["region_area"] = moc.sky_fraction * 41252.96
        called["dist_range"] = dist_range

        class Stub:
            def compute(self):
                return stub

        return Stub()

    monkeypatch.setattr(cli, "open_region_catalog", fake_open)

    out_csv = tmp_path / "ranked.csv"
    rc = cli.main(
        [
            "rank",
            SKYMAP,
            "--contour",
            "90",
            "--weight",
            "mass",
            "--top",
            "25",
            "-o",
            str(out_csv),
            "--print-rows",
            "3",
        ]
    )
    assert rc == 0
    assert called["region_area"] == pytest.approx(1681.3, rel=1e-3)
    assert called["dist_range"][0] < 20 and called["dist_range"][1] > 180

    printed = capsys.readouterr().out
    assert "top 3 of 25" in printed
    assert "weights: mass" in printed

    table = pd.read_csv(out_csv)
    assert len(table) == 25
    assert table["rank"].tolist() == list(range(1, 26))
    assert list(table.columns)[:4] == ["rank", "name", "ra", "dec"]
    assert "w_mass" in table.columns
    # top-25 slice of a normalised distribution, so it must not sum past 1
    assert 0 < table["prob_host"].sum() <= 1.0
    assert table["cum_prob_host"].is_monotonic_increasing


@pytest.mark.parametrize("suffix", [".csv", ".parquet", ".ecsv", ".fits"])
def test_write_table_formats(tmp_path, suffix):
    df = pd.DataFrame({"rank": [1, 2], "name": ["a", "b"], "prob_host": [0.6, 0.4]})
    path = tmp_path / f"out{suffix}"
    cli.write_table(df, path)
    assert path.exists() and path.stat().st_size > 0


def test_write_table_rejects_unknown_format(tmp_path):
    with pytest.raises(SystemExit):
        cli.write_table(pd.DataFrame({"a": [1]}), tmp_path / "out.xyz")


def test_volume_contour_conflicts_with_no_volume_level():
    with pytest.raises(SystemExit, match="Pick one"):
        cli.main(
            [
                "rank",
                SKYMAP,
                "--volume-contour",
                "50",
                "--no-volume-level",
            ]
        )


def test_rank_writes_a_plot(monkeypatch, tmp_path):
    """--plot must run end to end and pull its colour column into the table."""
    import astropy_healpix as ah
    from astropy import units as u

    from gwhost.skymap import GWSkymap

    skymap = GWSkymap.from_file(SKYMAP)
    rng = np.random.default_rng(5)
    idx = rng.choice(skymap._density_order[: skymap._n_cells_for(0.9)], 250, replace=False)
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[idx].astype(np.int64),
        ah.level_to_nside(skymap.level[idx]),
        order="nested",
    )
    stub = pd.DataFrame(
        {
            "Name": [f"G{i}" for i in range(len(idx))],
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

    class Stub:
        def compute(self):
            return stub

    monkeypatch.setattr(cli, "open_region_catalog", lambda *a, **k: Stub())

    png = tmp_path / "sky.png"
    out_csv = tmp_path / "ranked.csv"
    rc = cli.main(
        [
            "rank",
            SKYMAP,
            "--weight",
            "mass",
            "--plot",
            str(png),
            "--plot-color",
            "prob_host_3d_only",
            "--plot-contours",
            "50,90",
            "--plot-dpi",
            "80",
            "-o",
            str(out_csv),
            "--print-rows",
            "0",
        ]
    )
    assert rc == 0
    assert png.exists() and png.stat().st_size > 10_000
    # the plotted column has to be in the written table too
    assert "prob_host_3d_only" in pd.read_csv(out_csv).columns


def test_plot_contour_levels_accept_percent_or_fraction():
    assert cli._parse_levels("50,90") == (0.5, 0.9)
    assert cli._parse_levels("0.5, 0.9") == (0.5, 0.9)
    assert cli._parse_levels("90") == (0.9,)


def test_parse_quantiles_accepts_percent_and_fraction():
    assert cli._parse_quantiles("1,50,99") == pytest.approx((0.01, 0.5, 0.99))
    assert cli._parse_quantiles("0.01,0.5,0.99") == pytest.approx((0.01, 0.5, 0.99))
    # A quantile of 1 is not a finite distance, so a list containing it is
    # percentages -- otherwise "--dist-quantiles 1,50,99" could not be written.
    assert cli._parse_quantiles("1") == pytest.approx((0.01,))
    assert cli._parse_quantiles("0.5") == pytest.approx((0.5,))
    assert cli._parse_quantiles(" 90 , 10 ,90") == pytest.approx((0.1, 0.9))


@pytest.mark.parametrize("bad", ["0,50", "100", "50,abc", "", "-5,50"])
def test_parse_quantiles_rejects_bad_input(bad):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        cli._parse_quantiles(bad)


def _quantile_lines(out):
    """The "distance <q>% : <d> Mpc" rows, not the "distance : mean +/- std" one."""
    return [ln for ln in out.splitlines() if ln.startswith("distance ") and "%" in ln]


def test_info_reports_user_defined_distance_quantiles(capsys):
    assert cli.main(["info", SKYMAP, "--dist-quantiles", "1,50,99"]) == 0
    lines = _quantile_lines(capsys.readouterr().out)
    labels = [ln.split("%")[0].strip() for ln in lines]
    assert labels == ["distance 1", "distance 50", "distance 99"]
    # Quantiles of a distance posterior increase with the quantile.
    mpc = [float(ln.split(":")[1].split()[0]) for ln in lines]
    assert mpc[0] < mpc[1] < mpc[2]

    # ...and 1/99 brackets the 5/95 default more widely on both sides.
    assert cli.main(["info", SKYMAP]) == 0
    default_lines = _quantile_lines(capsys.readouterr().out)
    default = [float(ln.split(":")[1].split()[0]) for ln in default_lines]
    assert len(default) == 3
    assert mpc[0] < default[0] and mpc[2] > default[2]


def test_info_rejects_an_out_of_range_quantile_before_loading_the_skymap(capsys):
    with pytest.raises(SystemExit):
        cli.main(["info", "no/such/skymap.fits", "--dist-quantiles", "0,50"])
    assert "quantile outside" in capsys.readouterr().err


def test_vizier_server_default_and_overrides(monkeypatch):
    from gwhost.catalogs import DEFAULT_VIZIER_SERVER, vizier_server

    monkeypatch.delenv("GWHOST_VIZIER_SERVER", raising=False)
    assert vizier_server() == DEFAULT_VIZIER_SERVER
    monkeypatch.setenv("GWHOST_VIZIER_SERVER", "vizier.idia.ac.za")
    assert vizier_server() == "vizier.idia.ac.za"
    # An empty value must not win over the default.
    monkeypatch.setenv("GWHOST_VIZIER_SERVER", "")
    assert vizier_server() == DEFAULT_VIZIER_SERVER


def test_rank_passes_the_vizier_server_through(monkeypatch, tmp_path):
    """--vizier-server has to reach the catalogue query, not just parse."""
    seen = {}

    def fake_open(spec, moc, **kwargs):
        seen.update(kwargs)

        class Stub:
            def compute(self):
                return pd.DataFrame(
                    {
                        "Name": ["g"],
                        "RAJ2000": [0.0],
                        "DEJ2000": [0.0],
                        "Dist": [100.0],
                        "e_Dist": [5.0],
                        "z": [np.nan],
                        "logM": [10.0],
                        "W1mag": [12.0],
                        "E(B-V)": [0.0],
                    }
                )

        return Stub()

    monkeypatch.setattr(cli, "open_region_catalog", fake_open)
    cli.main(
        [
            "rank",
            SKYMAP,
            "--vizier-server",
            "vizier.example.org",
            "-o",
            str(tmp_path / "out.csv"),
            "--print-rows",
            "0",
        ]
    )
    assert seen["server"] == "vizier.example.org"


def test_rank_leaves_the_server_unset_by_default(monkeypatch, tmp_path):
    """So that GWHOST_VIZIER_SERVER is still consulted further down."""
    seen = {}

    def fake_open(spec, moc, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "open_region_catalog", fake_open)
    with pytest.raises(SystemExit):
        cli.main(["rank", SKYMAP, "-o", str(tmp_path / "out.csv")])
    assert seen["server"] is None


def test_mag_limit_parsing():
    from gwhost.catalogs import DES_DR2, REGALADE

    assert cli._parse_mag_limits(["r:19"], DES_DR2) == {"r": 19.0}
    assert cli._parse_mag_limits(["r:19", "i:20.5"], DES_DR2) == {"r": 19.0, "i": 20.5}
    assert cli._parse_mag_limits(None, DES_DR2) == {}
    # Bands are per catalogue: REGALADE has W1, DES does not.
    assert cli._parse_mag_limits(["W1:14"], REGALADE) == {"W1": 14.0}


@pytest.mark.parametrize("bad", ["19", "r:", "r:bright", ":19", "K:19"])
def test_mag_limit_rejects_bad_input(bad):
    from gwhost.catalogs import DES_DR2

    with pytest.raises(SystemExit):
        cli._parse_mag_limits([bad], DES_DR2)


def test_mag_limit_reaches_the_catalogue_query(monkeypatch, tmp_path):
    seen = {}

    def fake_open(spec, moc, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "open_region_catalog", fake_open)
    with pytest.raises(SystemExit):
        cli.main(["rank", SKYMAP, "--mag-limit", "W1:14", "-o", str(tmp_path / "o.csv")])
    assert seen["mag_limits"] == {"W1": 14.0}


def test_distance_options_are_refused_for_a_distance_free_catalogue(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "open_region_catalog", lambda *a, **k: pytest.fail("too far"))
    with pytest.raises(SystemExit, match="--dist-range needs a catalogue with distances"):
        cli.main(["rank", SKYMAP, "--catalog", "des", "--dist-range", "10", "20"])


def test_plot_color_rejects_a_3d_column_for_a_distance_free_catalogue(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "open_region_catalog", lambda *a, **k: pytest.fail("too far"))
    with pytest.raises(SystemExit, match="needs distances"):
        cli.main(
            [
                "rank",
                SKYMAP,
                "--catalog",
                "des",
                "--mag-limit",
                "r:19",
                "--plot",
                str(tmp_path / "p.png"),
                "--plot-color",
                "prob_host_3d_only",
            ]
        )


def test_sky_only_reaches_the_ranking_and_drops_the_distance_filter(monkeypatch, tmp_path):
    seen = {}

    def fake_open(spec, moc, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "open_region_catalog", fake_open)
    with pytest.raises(SystemExit):
        cli.main(["rank", SKYMAP, "--sky-only", "-o", str(tmp_path / "o.csv")])
    # Coincidence with the area means no distance shell has been applied.
    assert seen["dist_range"] is None


def test_sky_only_conflicts_with_an_explicit_distance_range():
    with pytest.raises(SystemExit, match="contradict"):
        cli.main(["rank", SKYMAP, "--sky-only", "--dist-range", "10", "200"])


def test_area_vs_volume_summary_text():
    import pandas as pd

    from gwhost.catalogs import DES_DR2, REGALADE

    ranked = pd.DataFrame({"credible_level_3d": [0.1, 0.5, 0.95, np.nan]})
    lines = cli._area_vs_volume_lines(ranked, 0.9, REGALADE)
    assert "4 regalade sources in the 90% credible area" in lines[0]
    assert "2 of them (50.0%) are also inside the 90% credible volume" in lines[1]
    assert "1 could not be placed in the volume" in lines[2]

    # The headline is only the credible area when nothing cut on distance first.
    with_filter = cli._area_vs_volume_lines(ranked, 0.9, REGALADE, (134.0, 339.0))
    assert "within the 134-339 Mpc pre-filter" in with_filter[0]

    # A catalogue with no distances cannot say anything about the volume.
    no_dist = cli._area_vs_volume_lines(pd.DataFrame({"a": [1, 2]}), 0.9, DES_DR2)
    assert "no distances" in no_dist[1]


def test_area_vs_volume_summary_survives_print_rows_zero(monkeypatch, tmp_path, capsys):
    """It summarises the whole ranked set, not the printed rows."""
    import astropy_healpix as ah
    from astropy import units as u

    from gwhost.skymap import GWSkymap

    skymap = GWSkymap.from_file(SKYMAP)
    rng = np.random.default_rng(13)
    idx = rng.choice(skymap._density_order[: skymap._n_cells_for(0.9)], 120, replace=False)
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[idx].astype(np.int64), ah.level_to_nside(skymap.level[idx]), order="nested"
    )
    stub = pd.DataFrame(
        {
            "Name": [f"G{i}" for i in range(len(idx))],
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

    class Stub:
        def compute(self):
            return stub

    monkeypatch.setattr(cli, "open_region_catalog", lambda *a, **k: Stub())
    assert cli.main(["rank", SKYMAP, "--print-rows", "0", "-o", str(tmp_path / "o.csv")]) == 0
    out = capsys.readouterr().out
    assert "credible area" in out and "credible volume" in out


def test_oversized_batches_are_split_not_silently_dropped(monkeypatch):
    """VizieR answers an over-large batch with an empty response rather than
    an error, so a batch that is merely too big must not contribute no rows."""
    import sys
    import types

    from astropy.table import Table

    from gwhost import catalogs
    from gwhost.catalogs import REGALADE
    from gwhost.skymap import GWSkymap

    LIMIT = 4
    sizes = []
    served = []

    class FakeVizier:
        def __init__(self, **kwargs):
            pass

        def query_region(self, coords, radius):
            sizes.append(len(coords))
            if len(coords) > LIMIT:
                return []  # the server's way of saying "too big"
            served.extend(np.round(coords.ra.deg, 6).tolist())
            return [Table({"RAJ2000": coords.ra.deg, "DEJ2000": coords.dec.deg})]

    cone_ra = np.linspace(100.0, 109.0, 10)
    cone_dec = np.full(10, 20.0)
    monkeypatch.setattr(
        catalogs, "moc_cone_tiles", lambda moc, max_tiles: (cone_ra, cone_dec, 0.5)
    )
    fake_vizier = types.ModuleType("astroquery.vizier")
    fake_vizier.Vizier = FakeVizier
    fake_astroquery = types.ModuleType("astroquery")
    fake_astroquery.log = types.SimpleNamespace(setLevel=lambda level: None)
    monkeypatch.setitem(sys.modules, "astroquery", fake_astroquery)
    monkeypatch.setitem(sys.modules, "astroquery.vizier", fake_vizier)
    # Keep every cone: this test is about batching, not the spatial cut.
    monkeypatch.setattr(
        catalogs.MOC, "contains_skycoords", lambda self, coords: np.ones(len(coords), bool)
    )

    moc = GWSkymap.from_file(SKYMAP).credible_moc(0.9)
    df = catalogs.query_vizier_region(REGALADE, moc, dist_range=None, batch_size=8)

    assert max(sizes) > LIMIT, "the test never exercised an over-large batch"
    # Every cone was actually served, none quietly lost with its batch.
    assert sorted(served) == pytest.approx(sorted(cone_ra))
    assert len(df) == len(cone_ra)
    # Once the limit is known, later requests do not keep rediscovering it.
    assert sizes[-1] <= LIMIT


def test_sky_only_conflicts_with_volume_contour():
    with pytest.raises(SystemExit, match="Pick one"):
        cli.main(["rank", SKYMAP, "--sky-only", "--volume-contour", "50"])


def test_unweighted_label_matches_the_ranking_dimension(monkeypatch, tmp_path, capsys):
    """A sky-only run must not be captioned "3D localization only"."""
    import astropy_healpix as ah
    from astropy import units as u

    from gwhost.skymap import GWSkymap

    skymap = GWSkymap.from_file(SKYMAP)
    rng = np.random.default_rng(21)
    idx = rng.choice(skymap._density_order[: skymap._n_cells_for(0.9)], 80, replace=False)
    lon, lat = ah.healpix_to_lonlat(
        skymap.ipix[idx].astype(np.int64), ah.level_to_nside(skymap.level[idx]), order="nested"
    )
    stub = pd.DataFrame(
        {
            "Name": [f"G{i}" for i in range(len(idx))],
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

    class Stub:
        def compute(self):
            return stub

    monkeypatch.setattr(cli, "open_region_catalog", lambda *a, **k: Stub())

    cli.main(["rank", SKYMAP, "--print-rows", "1", "-o", str(tmp_path / "a.csv")])
    assert "uniform (3D localization only)" in capsys.readouterr().out

    cli.main(["rank", SKYMAP, "--sky-only", "--print-rows", "1", "-o", str(tmp_path / "b.csv")])
    assert "uniform (sky position only)" in capsys.readouterr().out


def test_xgboost_defaults_to_four_and_accepts_none():
    from gwhost.catalogs import DES_DR2_HATS, DES_Y6_GOLD, REGALADE

    assert cli._parse_xgb(None, DES_Y6_GOLD) == 4
    assert cli._parse_xgb("3", DES_Y6_GOLD) == 3
    assert cli._parse_xgb("none", DES_Y6_GOLD) is None
    assert cli._parse_xgb("off", DES_Y6_GOLD) is None
    # Catalogues without the classifier simply have no cut...
    assert cli._parse_xgb(None, REGALADE) is None
    assert cli._parse_xgb(None, DES_DR2_HATS) is None
    # ...but asking for one there is an error, not a silent no-op.
    with pytest.raises(SystemExit, match="des-y6"):
        cli._parse_xgb("4", REGALADE)


@pytest.mark.parametrize("bad", ["5", "-1", "galaxy", ""])
def test_xgboost_rejects_out_of_range(bad):
    from gwhost.catalogs import DES_Y6_GOLD

    with pytest.raises(SystemExit):
        cli._parse_xgb(bad, DES_Y6_GOLD)


def test_xgboost_reaches_the_catalogue_query(monkeypatch, tmp_path):
    seen = {}

    def fake_open(spec, moc, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "open_region_catalog", fake_open)
    with pytest.raises(SystemExit):
        cli.main(["rank", SKYMAP, "--catalog", "des-y6", "-o", str(tmp_path / "a.csv")])
    assert seen["xgb_min"] == 4  # the default really is applied

    seen.clear()
    with pytest.raises(SystemExit):
        cli.main(
            [
                "rank", SKYMAP, "--catalog", "des-y6",
                "--xgboost", "none", "-o", str(tmp_path / "b.csv"),
            ]
        )
    assert seen["xgb_min"] is None
