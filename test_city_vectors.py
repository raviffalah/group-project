"""Unit tests for the 39-city Java road network, Dijkstra routing, and Folium map."""

import math
import folium
import numpy as np
import pytest

from src.city_vectors import (
    JAVA_CITIES,
    ROAD_CONNECTIONS,
    build_city_route_map,
    fetch_osrm_route_geometry,
    find_shortest_route,
)


def test_network_counts_and_connectivity():
    assert len(JAVA_CITIES) == 39
    assert len(ROAD_CONNECTIONS) == 55

    # Verify every edge references valid cities and positive distance
    for a, b, dist in ROAD_CONNECTIONS:
        assert a in JAVA_CITIES
        assert b in JAVA_CITIES
        assert dist > 0

    # Verify all 39 cities are reachable from Jakarta
    for city in JAVA_CITIES:
        if city != "Jakarta":
            res = find_shortest_route("Jakarta", city)
            assert res.total_distance_km > 0
            assert res.path[0] == "Jakarta"
            assert res.path[-1] == city


def test_jakarta_to_semarang_shortest_route_matches_expected():
    res = find_shortest_route("Jakarta", "Semarang")
    assert res.path == [
        "Jakarta",
        "Bekasi",
        "Karawang",
        "Cirebon",
        "Tegal",
        "Pekalongan",
        "Semarang",
    ]
    assert math.isclose(res.total_distance_km, 460.6, abs_tol=1e-6)
    assert len(res.segments) == 6
    assert [round(s.distance_km, 1) for s in res.segments] == [19.9, 44.7, 160.5, 74.3, 63.5, 97.7]

    # Sum of segment displacement vectors must equal net displacement
    sum_disp = np.sum([s.displacement_km for s in res.segments], axis=0)
    assert np.allclose(sum_disp, res.net_displacement_km, atol=1e-9)


def test_same_city_raises_value_error():
    with pytest.raises(ValueError, match="different"):
        find_shortest_route("Semarang", "Semarang")


def test_folium_map_renders_cleanly():
    res = find_shortest_route("Jakarta", "Semarang")
    waypoints = tuple(JAVA_CITIES[c] for c in res.path)
    geom, _ = fetch_osrm_route_geometry(waypoints)
    assert len(geom) >= 2

    m = build_city_route_map(route=res, show_network=True, road_geometry=geom)
    assert isinstance(m, folium.Map)
    html = m.get_root().render()
    assert "Jakarta" in html
    assert "Semarang" in html
    assert "openstreetmap" in html.lower()
