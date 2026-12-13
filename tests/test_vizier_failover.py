"""VizieR mirror failover, offline: HTTP and astroquery are faked."""

from __future__ import annotations

import pytest
import requests

from gwhost import catalogs
from gwhost.catalogs import (
    DEFAULT_VIZIER_SERVER,
    VIZIER_MIRRORS,
    probe_vizier,
    reachable_vizier,
    vizier_server,
    vizier_servers,
)

VOTABLE = '<?xml version="1.0"?>\n<VOTABLE version="1.4"></VOTABLE>'
DOWN_PAGE = "<!doctype html><title>Page unavailable</title>"


class Response:
    def __init__(self, status=200, text=VOTABLE):
        self.status_code = status
        self.text = text


@pytest.fixture
def mirrors(monkeypatch):
    """Map host -> Response, or an exception to raise; record the order."""
    state = {}
    asked = []

    def fake_get(url, params=None, timeout=None):
        host = url.split("/")[2]
        asked.append(host)
        outcome = state.get(host, requests.ConnectionError("unreachable"))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.delenv("GWHOST_VIZIER_SERVER", raising=False)
    return state, asked


def test_servers_put_the_chosen_one_first_without_repeats(monkeypatch):
    monkeypatch.delenv("GWHOST_VIZIER_SERVER", raising=False)
    hosts = vizier_servers()
    assert hosts[0] == DEFAULT_VIZIER_SERVER
    assert sorted(hosts) == sorted(set(VIZIER_MIRRORS) | {DEFAULT_VIZIER_SERVER})
    assert vizier_servers("vizier.idia.ac.za")[:2] == ["vizier.idia.ac.za", DEFAULT_VIZIER_SERVER]
    monkeypatch.setenv("GWHOST_VIZIER_SERVER", "a.example, b.example")
    assert vizier_servers()[:3] == ["a.example", "b.example", DEFAULT_VIZIER_SERVER]
    assert vizier_server() == "a.example"


def test_probe_tells_a_maintenance_page_from_a_votable(mirrors):
    state, _ = mirrors
    state["up"] = Response()
    state["html200"] = Response(200, DOWN_PAGE)
    state["html404"] = Response(404, DOWN_PAGE)
    state["slow"] = requests.Timeout("timed out")
    assert probe_vizier("up", "T") is None
    assert "VOTable" in probe_vizier("html200", "T")
    assert probe_vizier("html404", "T") == "HTTP 404"
    assert "Timeout" in probe_vizier("slow", "T")


def test_the_first_reachable_mirror_is_used(mirrors):
    state, asked = mirrors
    state["b"] = Response(404, DOWN_PAGE)
    state["c"] = Response()
    state["d"] = Response()
    assert reachable_vizier("T", ["a", "b", "c", "d"]) == "c"
    assert asked == ["a", "b", "c"], "stops at the first that answers"


def test_no_reachable_mirror_names_every_one_tried(mirrors):
    with pytest.raises(ConnectionError) as info:
        reachable_vizier("T", ["a", "b"])
    assert "a (" in str(info.value) and "b (" in str(info.value)


def _region():
    from mocpy import MOC
    from astropy import units as u
    from astropy.coordinates import Latitude, Longitude

    return MOC.from_cone(Longitude(10 * u.deg), Latitude(-20 * u.deg), radius=0.5 * u.deg, max_depth=10)


def test_a_mirror_failing_mid_run_is_replaced(mirrors, monkeypatch):
    """The batch that failed is asked again at the next mirror that answers."""
    from astropy.table import Table

    state, _ = mirrors
    for host in VIZIER_MIRRORS:
        state[host] = Response()
    spec = catalogs.get_spec("regalade")
    used = []

    class FakeVizier:
        def __init__(self, vizier_server=None, **kwargs):
            self.server = vizier_server

        def query_region(self, coords, radius=None):
            used.append(self.server)
            if self.server == DEFAULT_VIZIER_SERVER:
                raise requests.ConnectionError("connection reset")
            n = len(coords)
            return [
                Table(
                    {
                        spec.ra_col: [10.0] * n,
                        spec.dec_col: [-20.0] * n,
                        spec.id_col: [f"G{i}" for i in range(n)],
                    }
                )
            ]

    import astroquery.vizier

    monkeypatch.setattr(astroquery.vizier, "Vizier", FakeVizier)
    df = catalogs.query_vizier_region(spec, _region(), max_tiles=4, batch_size=24)
    assert len(df) >= 1
    assert used[0] == DEFAULT_VIZIER_SERVER
    assert set(used[1:]) == {"vizier.cds.unistra.fr"}, "moved on once, then stayed"


def test_without_failover_only_the_chosen_mirror_is_tried(mirrors):
    spec = catalogs.get_spec("regalade")
    with pytest.raises(ConnectionError) as info:
        catalogs.query_vizier_region(spec, _region(), server="a.example", failover=False)
    assert "a.example" in str(info.value) and DEFAULT_VIZIER_SERVER not in str(info.value)
