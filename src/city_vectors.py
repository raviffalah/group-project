"""Java 39-city road network, Dijkstra shortest-path routing, vector displacement, and Folium map."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Sequence
import folium
import numpy as np
import requests
import streamlit as st

# 39 major cities in Java with geographic (latitude, longitude) coordinates
JAVA_CITIES: dict[str, tuple[float, float]] = {
    "Serang": (-6.1104, 106.1640),
    "Tangerang": (-6.1783, 106.6319),
    "Jakarta": (-6.2088, 106.8456),
    "Bekasi": (-6.2383, 106.9756),
    "Depok": (-6.4025, 106.7942),
    "Bogor": (-6.5971, 106.8060),
    "Karawang": (-6.3227, 107.3376),
    "Purwakarta": (-6.5569, 107.4433),
    "Subang": (-6.5716, 107.7587),
    "Indramayu": (-6.3276, 108.3249),
    "Cirebon": (-6.7320, 108.5523),
    "Kuningan": (-6.9759, 108.4831),
    "Sumedang": (-6.8381, 107.9263),
    "Bandung": (-6.9175, 107.6191),
    "Sukabumi": (-6.9277, 106.9300),
    "Cianjur": (-6.8208, 107.1425),
    "Garut": (-7.2279, 107.9087),
    "Tasikmalaya": (-7.3506, 108.2172),
    "Banjar": (-7.3690, 108.5320),
    "Tegal": (-6.8694, 109.1402),
    "Pekalongan": (-6.8898, 109.6746),
    "Semarang": (-6.9667, 110.4167),
    "Demak": (-6.8949, 110.6376),
    "Pati": (-6.7559, 111.0380),
    "Purwokerto": (-7.4243, 109.2302),
    "Cilacap": (-7.7279, 109.0059),
    "Kebumen": (-7.6691, 109.6524),
    "Wonosobo": (-7.3632, 109.9002),
    "Magelang": (-7.4797, 110.2177),
    "Yogyakarta": (-7.7956, 110.3695),
    "Salatiga": (-7.3305, 110.5084),
    "Surakarta": (-7.5755, 110.8243),
    "Sragen": (-7.4265, 111.0221),
    "Ngawi": (-7.4038, 111.4461),
    "Madiun": (-7.6298, 111.5239),
    "Kediri": (-7.8480, 112.0178),
    "Blitar": (-8.0955, 112.1609),
    "Malang": (-7.9666, 112.6326),
    "Surabaya": (-7.2575, 112.7521),
}

# 55 undirected road connections (city_a, city_b, road_distance_km)
ROAD_CONNECTIONS: list[tuple[str, str, float]] = [
    ("Serang", "Tangerang", 62.4),
    ("Tangerang", "Jakarta", 28.5),
    ("Jakarta", "Bekasi", 19.9),
    ("Jakarta", "Depok", 26.0),
    ("Depok", "Bogor", 24.5),
    ("Jakarta", "Bogor", 52.0),
    ("Bogor", "Sukabumi", 61.5),
    ("Bogor", "Cianjur", 64.0),
    ("Sukabumi", "Cianjur", 32.8),
    ("Cianjur", "Bandung", 65.2),
    ("Bekasi", "Karawang", 44.7),
    ("Karawang", "Purwakarta", 41.2),
    ("Purwakarta", "Bandung", 62.0),
    ("Purwakarta", "Subang", 42.5),
    ("Subang", "Bandung", 54.0),
    ("Subang", "Indramayu", 72.0),
    ("Subang", "Sumedang", 48.0),
    ("Bandung", "Sumedang", 46.5),
    ("Sumedang", "Cirebon", 85.0),
    ("Karawang", "Cirebon", 160.5),
    ("Indramayu", "Cirebon", 54.2),
    ("Bandung", "Garut", 63.0),
    ("Garut", "Tasikmalaya", 54.5),
    ("Tasikmalaya", "Banjar", 45.8),
    ("Cirebon", "Kuningan", 35.4),
    ("Kuningan", "Banjar", 62.0),
    ("Cirebon", "Tegal", 74.3),
    ("Kuningan", "Purwokerto", 108.0),
    ("Banjar", "Cilacap", 76.5),
    ("Tegal", "Purwokerto", 94.0),
    ("Tegal", "Pekalongan", 63.5),
    ("Pekalongan", "Semarang", 97.7),
    ("Pekalongan", "Wonosobo", 88.0),
    ("Purwokerto", "Cilacap", 48.2),
    ("Purwokerto", "Kebumen", 72.4),
    ("Purwokerto", "Wonosobo", 86.0),
    ("Cilacap", "Kebumen", 79.0),
    ("Kebumen", "Yogyakarta", 96.5),
    ("Wonosobo", "Magelang", 56.8),
    ("Wonosobo", "Semarang", 95.0),
    ("Magelang", "Yogyakarta", 42.6),
    ("Magelang", "Salatiga", 45.0),
    ("Semarang", "Salatiga", 48.5),
    ("Semarang", "Demak", 27.0),
    ("Demak", "Pati", 54.5),
    ("Salatiga", "Surakarta", 53.2),
    ("Yogyakarta", "Surakarta", 65.4),
    ("Surakarta", "Sragen", 31.8),
    ("Sragen", "Ngawi", 52.0),
    ("Pati", "Ngawi", 104.0),
    ("Ngawi", "Madiun", 32.5),
    ("Madiun", "Kediri", 74.0),
    ("Kediri", "Blitar", 41.5),
    ("Blitar", "Malang", 73.8),
    ("Malang", "Surabaya", 91.0),
]

# Approximate km-per-degree conversion around Java's mean latitude (-7.1 deg)
_MEAN_LAT_RAD = math.radians(-7.1)
_KM_PER_DEG_LAT = 110.574
_KM_PER_DEG_LON = 111.320 * math.cos(_MEAN_LAT_RAD)


@dataclass(frozen=True)
class RouteSegment:
    """Single road segment between two adjacent cities."""

    from_city: str
    to_city: str
    distance_km: float
    displacement_km: np.ndarray  # (dx_east_km, dy_north_km)


@dataclass(frozen=True)
class CityRouteResult:
    """Shortest path result and vector displacement breakdown."""

    origin_city: str
    destination_city: str
    path: list[str]
    segments: list[RouteSegment]
    total_distance_km: float
    net_displacement_km: np.ndarray
    straight_line_km: float
    direction_angle_deg: float


def _build_adjacency() -> dict[str, list[tuple[str, float]]]:
    adj: dict[str, list[tuple[str, float]]] = {city: [] for city in JAVA_CITIES}
    for a, b, dist in ROAD_CONNECTIONS:
        adj[a].append((b, dist))
        adj[b].append((a, dist))
    return adj


def _city_displacement_km(city_a: str, city_b: str) -> np.ndarray:
    lat1, lon1 = JAVA_CITIES[city_a]
    lat2, lon2 = JAVA_CITIES[city_b]
    dx = (lon2 - lon1) * _KM_PER_DEG_LON
    dy = (lat2 - lat1) * _KM_PER_DEG_LAT
    return np.array([dx, dy], dtype=np.float64)


def find_shortest_route(origin_city: str, destination_city: str) -> CityRouteResult:
    """Find shortest road path between two Java cities using Dijkstra's algorithm."""
    if origin_city not in JAVA_CITIES:
        raise ValueError(f"Unknown starting city: {origin_city}")
    if destination_city not in JAVA_CITIES:
        raise ValueError(f"Unknown destination city: {destination_city}")
    if origin_city == destination_city:
        raise ValueError("Please select two different cities.")

    adj = _build_adjacency()
    distances: dict[str, float] = {city: math.inf for city in JAVA_CITIES}
    previous: dict[str, str | None] = {city: None for city in JAVA_CITIES}
    distances[origin_city] = 0.0
    heap: list[tuple[float, str]] = [(0.0, origin_city)]

    while heap:
        cur_dist, cur_city = heapq.heappop(heap)
        if cur_city == destination_city:
            break
        if cur_dist > distances[cur_city]:
            continue
        for neighbor, weight in adj[cur_city]:
            cand = cur_dist + weight
            if cand < distances[neighbor]:
                distances[neighbor] = cand
                previous[neighbor] = cur_city
                heapq.heappush(heap, (cand, neighbor))

    if not math.isfinite(distances[destination_city]):
        raise ValueError(f"No road route found between {origin_city} and {destination_city}.")

    path: list[str] = []
    node: str | None = destination_city
    while node is not None:
        path.append(node)
        node = previous[node]
    path.reverse()

    edge_lookup: dict[tuple[str, str], float] = {}
    for a, b, dist in ROAD_CONNECTIONS:
        edge_lookup[(a, b)] = dist
        edge_lookup[(b, a)] = dist

    segments: list[RouteSegment] = []
    for u, v in zip(path[:-1], path[1:]):
        seg_dist = edge_lookup[(u, v)]
        disp_vec = _city_displacement_km(u, v)
        segments.append(
            RouteSegment(
                from_city=u,
                to_city=v,
                distance_km=seg_dist,
                displacement_km=disp_vec,
            )
        )

    net_disp = _city_displacement_km(origin_city, destination_city)
    straight_km = float(np.linalg.norm(net_disp))
    angle_deg = math.degrees(math.atan2(float(net_disp[1]), float(net_disp[0])))

    return CityRouteResult(
        origin_city=origin_city,
        destination_city=destination_city,
        path=path,
        segments=segments,
        total_distance_km=round(distances[destination_city], 1),
        net_displacement_km=net_disp,
        straight_line_km=straight_km,
        direction_angle_deg=angle_deg,
    )


@st.cache_data(show_spinner=False, ttl=86400)
def fetch_osrm_route_geometry(waypoints: tuple[tuple[float, float], ...]) -> tuple[list[tuple[float, float]], bool]:
    """Fetch driving route geometry from OSRM API; returns ([(lat, lon), ...], used_osrm)."""
    if len(waypoints) < 2:
        return list(waypoints), False

    coords_str = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in waypoints)
    url = (
        f"http://router.project-osrm.org/route/v1/driving/{coords_str}"
        "?overview=full&geometries=geojson"
    )
    try:
        resp = requests.get(url, timeout=4.5)
        resp.raise_for_status()
        payload = resp.json()
        routes = payload.get("routes") or []
        if routes and routes[0].get("geometry", {}).get("coordinates"):
            coords = routes[0]["geometry"]["coordinates"]
            return [(float(lat), float(lon)) for lon, lat in coords], True
    except (requests.RequestException, ValueError, KeyError, IndexError):
        pass

    return list(waypoints), False


def build_city_route_map(
    route: CityRouteResult | None = None,
    show_network: bool = False,
    road_geometry: Sequence[tuple[float, float]] | None = None,
) -> folium.Map:
    """Create a light-mode Folium map with dual-layer highway polyline and net displacement vector."""
    m = folium.Map(
        location=[-7.05, 109.6],
        zoom_start=7,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    if show_network:
        for city_a, city_b, dist in ROAD_CONNECTIONS:
            folium.PolyLine(
                locations=[JAVA_CITIES[city_a], JAVA_CITIES[city_b]],
                color="#94A3B8",
                weight=1.5,
                opacity=0.5,
                tooltip=f"{city_a} ↔ {city_b}: {dist:.1f} km",
            ).add_to(m)

        route_set = set(route.path) if route else set()
        for city, coords in JAVA_CITIES.items():
            if city not in route_set:
                folium.CircleMarker(
                    location=coords,
                    radius=3.5,
                    color="#64748B",
                    fill=True,
                    fill_color="#FFFFFF",
                    fill_opacity=0.9,
                    tooltip=city,
                ).add_to(m)

    if route is not None:
        city_coords = [JAVA_CITIES[c] for c in route.path]
        path_coords = list(road_geometry) if road_geometry and len(road_geometry) >= 2 else city_coords

        # Dashed straight 2D net displacement vector (Δx, Δy)
        folium.PolyLine(
            locations=[city_coords[0], city_coords[-1]],
            color="#EA580C",
            weight=2.8,
            opacity=0.85,
            dash_array="7, 7",
            tooltip=(
                f"Net 2D Displacement: ({route.net_displacement_km[0]:.1f}, "
                f"{route.net_displacement_km[1]:.1f}) km | ||d|| = {route.straight_line_km:.1f} km"
            ),
        ).add_to(m)

        # Dual-layer blue highway polyline
        folium.PolyLine(
            locations=path_coords,
            color="#1D4ED8",
            weight=8,
            opacity=0.85,
        ).add_to(m)
        folium.PolyLine(
            locations=path_coords,
            color="#60A5FA",
            weight=4,
            opacity=0.95,
            tooltip=f"Shortest Route: {route.total_distance_km:.1f} km",
        ).add_to(m)

        for idx, city in enumerate(route.path):
            coords = JAVA_CITIES[city]
            if idx == 0:
                folium.Marker(
                    location=coords,
                    tooltip=f"Start: {city}",
                    icon=folium.Icon(color="green", icon="play", prefix="fa"),
                ).add_to(m)
            elif idx == len(route.path) - 1:
                folium.Marker(
                    location=coords,
                    tooltip=f"Destination: {city}",
                    icon=folium.Icon(color="red", icon="flag", prefix="fa"),
                ).add_to(m)
            else:
                folium.CircleMarker(
                    location=coords,
                    radius=5.5,
                    color="#1E3A8A",
                    weight=2.5,
                    fill=True,
                    fill_color="#FFFFFF",
                    fill_opacity=1.0,
                    tooltip=f"Transit #{idx}: {city}",
                ).add_to(m)

        lats = [c[0] for c in path_coords]
        lons = [c[1] for c in path_coords]
        m.fit_bounds([[min(lats) - 0.25, min(lons) - 0.35], [max(lats) + 0.25, max(lons) + 0.35]])

    return m
