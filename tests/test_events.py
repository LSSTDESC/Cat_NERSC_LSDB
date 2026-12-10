"""Event-name resolution and skymap file selection.  Offline: no network."""

import pytest

from gwhost.skymap import (
    GW_NAME_RE,
    SUPEREVENT_RE,
    GWEvent,
    GWSkymap,
    _gwosc_name_candidates,
    _preferred_catalog_entry,
    select_skymap,
)

SKYMAP = "tests/data/S251112cm_Bilby.multiorder.fits"


@pytest.mark.parametrize(
    "name", ["GW170817", "GW190814", "GW230529_181500", "GW190521_074359", "gw150914"]
)
def test_gw_names_are_recognised(name):
    assert GW_NAME_RE.match(name)


@pytest.mark.parametrize(
    "name", ["S251112cm", "S190814bv", "G298048", "GW1708", "GW170817x", "regalade", ""]
)
def test_non_gw_names_are_not_recognised(name):
    assert not GW_NAME_RE.match(name)


def test_superevent_ids_are_still_recognised():
    assert SUPEREVENT_RE.match("S251112cm")
    # GWTC-1 lives on GraceDB *event* ids, which have no trailing letters and
    # so must not be mistaken for superevents.
    assert not SUPEREVENT_RE.match("G298048")
    assert not GWEvent("GW170817", "G298048", "GWTC-1-confident", 3).has_superevent
    assert GWEvent("GW190814", "S190814bv", "GWTC-2.1-confident", 3).has_superevent


def test_name_candidates_fall_back_to_the_bare_date():
    # GWOSC indexes on the common name, which keeps the UTC time only when it
    # has to separate two detections on one day.
    assert list(_gwosc_name_candidates("GW190814_211039")) == ["GW190814_211039", "GW190814"]
    assert list(_gwosc_name_candidates("GW170817")) == ["GW170817"]


def test_official_catalog_wins_over_a_third_party_reanalysis():
    records = [
        {"catalog.shortName": "IAS-O3a", "version": 5, "gracedb_id": "S190412m"},
        {"catalog.shortName": "GWTC-2.1-confident", "version": 4, "gracedb_id": "S190412m"},
    ]
    assert _preferred_catalog_entry(records)["catalog.shortName"] == "GWTC-2.1-confident"
    # ...but a lone third-party entry is still better than nothing
    assert _preferred_catalog_entry(records[:1])["catalog.shortName"] == "IAS-O3a"


def test_highest_version_wins_within_a_catalog():
    records = [
        {"catalog.shortName": "GWTC-3-confident", "version": 2},
        {"catalog.shortName": "GWTC-3-confident", "version": 4},
    ]
    assert _preferred_catalog_entry(records)["version"] == 4


# Real GraceDB file listings, which is where the exact-match preference list
# used to come apart.
@pytest.mark.parametrize(
    ("available", "expected"),
    [
        # S190814bv: the GWTC publication map must beat both a versioned
        # LALInference map and the low-latency one.
        (
            [
                "GW190814_PublicationSamples.multiorder.fits",
                "GW190814_PublicationSamples_flattened.fits.gz",
                "LALInference.v1.multiorder.fits",
                "bayestar.multiorder.fits",
                "bayestar.fits.gz",
            ],
            "GW190814_PublicationSamples.multiorder.fits",
        ),
        # S190412m carries only the publication map.
        (
            ["GW190412_PublicationSamples.multiorder.fits"],
            "GW190412_PublicationSamples.multiorder.fits",
        ),
        # S240615dg has an offline Bilby run but no plain Bilby map.
        (
            [
                "Bilby.offline0.fits.gz",
                "Bilby.offline0.multiorder.fits",
                "bayestar.fits.gz",
                "bayestar.multiorder.fits",
            ],
            "Bilby.offline0.multiorder.fits",
        ),
        # ...and where both exist the plain one is the final result.
        (
            [
                "Bilby.multiorder.fits",
                "Bilby.offline0.multiorder.fits",
                "bayestar.multiorder.fits",
            ],
            "Bilby.multiorder.fits",
        ),
        # Multi-order beats flattened within the same analysis.
        (
            ["LALInference.fits.gz", "LALInference.multiorder.fits"],
            "LALInference.multiorder.fits",
        ),
        # A parameter-estimation map beats BAYESTAR even when flattened.
        (["LALInference.fits.gz", "bayestar.multiorder.fits"], "LALInference.fits.gz"),
        # Case does not matter.
        (["bilby.multiorder.fits", "BAYESTAR.multiorder.fits"], "bilby.multiorder.fits"),
        # Last resort: an unrecognised name is better than refusing to plot.
        (["something_odd.multiorder.fits"], "something_odd.multiorder.fits"),
    ],
)
def test_skymap_preference(available, expected):
    assert select_skymap(available) == expected


def test_select_skymap_gives_up_on_non_skymaps():
    assert select_skymap(["coinc.xml", "p_astro.json", "log.txt"]) is None


def test_load_routes_a_gw_name_to_the_catalogue(monkeypatch):
    """A GW name must not be sent to the superevent endpoint, which 404s."""
    seen = {}

    def fake_from_gw_name(cls, name, **kwargs):
        seen["name"] = name
        return "gwtc"

    def fake_from_gracedb(cls, superevent_id, **kwargs):
        seen["superevent"] = superevent_id
        return "gracedb"

    monkeypatch.setattr(GWSkymap, "from_gw_name", classmethod(fake_from_gw_name))
    monkeypatch.setattr(GWSkymap, "from_gracedb", classmethod(fake_from_gracedb))

    assert GWSkymap.load("GW190814") == "gwtc"
    assert seen == {"name": "GW190814"}

    seen.clear()
    assert GWSkymap.load("S251112cm") == "gracedb"
    assert seen == {"superevent": "S251112cm"}


def test_load_still_prefers_a_local_file(tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("should not have gone to the network")

    monkeypatch.setattr(GWSkymap, "from_gw_name", classmethod(explode))
    monkeypatch.setattr(GWSkymap, "from_gracedb", classmethod(explode))
    assert GWSkymap.load(SKYMAP).event_id == "S251112cm"
