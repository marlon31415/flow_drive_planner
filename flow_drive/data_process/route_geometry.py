"""Route inputs derived from a raw OSRM response, shared by training and simulation.

Training reads the OSRM response stored in the routing dataset
(``routing_data["route_directions"]``), simulation the one ``select_route`` returns live. Both
go through these functions so that a model sees the same inputs in both settings.
"""

import math
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
from pyproj import Transformer

from route_description_generation.geometry import decode_polyline
from route_description_generation.osrm_client import extract_maneuver_headings


@lru_cache(maxsize=None)
def _wgs84_to_map(epsg: int) -> Transformer:
    # Building a Transformer is far more expensive than using one; dataloader workers hit this
    # once per sample, so cache one per map projection (per process).
    return Transformer.from_crs("EPSG:4326", f"EPSG:{int(epsg)}", always_xy=True)


def route_polyline_from_osrm(
    osrm_response: Optional[dict],
    epsg: int,
    center_xy,
    radius_m: float,
    max_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map-frame vertices of the OSRM route polyline (``routes[0].geometry``) near the ego.

    The vertices are used as OSRM returns them (OSM shape points, no resampling). Only those
    within ``radius_m`` of ``center_xy`` -- the ego, i.e. the planner's field of view -- are
    kept, in route order; at most ``max_points`` of them.

    Returns:
        points: [max_points, 2] float64, zero-padded.
        valid:  [max_points] bool, True for real points.
    An unusable response (no route, no geometry) yields all-invalid padding.
    """
    points = np.zeros((max_points, 2), dtype=np.float64)
    valid = np.zeros((max_points,), dtype=bool)
    routes = (osrm_response or {}).get("routes") or []
    geometry = routes[0].get("geometry") if routes else None
    if not geometry or not isinstance(geometry, str):
        return points, valid
    lonlat = np.asarray(decode_polyline(geometry), dtype=np.float64).reshape(-1, 2)
    x, y = _wgs84_to_map(epsg).transform(lonlat[:, 0], lonlat[:, 1])
    xy = np.stack([x, y], axis=-1)
    center = np.asarray(center_xy, dtype=np.float64)[:2]
    xy = xy[np.linalg.norm(xy - center, axis=-1) <= radius_m][:max_points]
    points[: len(xy)] = xy
    valid[: len(xy)] = True
    return points, valid


def route_maneuver_headings(
    osrm_response: Optional[dict], max_maneuvers: int, arrive_heading_fix: bool
) -> np.ndarray:
    """Heading after each maneuver (map frame, radians), index-aligned with the positions.

    OSRM reports ``bearing_after = 0`` for every ``arrive`` step, so the plain extraction gives
    the destination a constant "north" heading. With ``arrive_heading_fix`` the arrive step
    uses ``bearing_before`` instead -- the direction in which the route reaches the goal.
    Without it the inputs match models trained before the fix (e.g. FD-LG).
    """
    headings = np.asarray(
        extract_maneuver_headings(osrm_response, max_maneuvers=max_maneuvers),
        dtype=np.float32,
    )
    if not arrive_heading_fix:
        return headings
    routes = (osrm_response or {}).get("routes") or []
    if not routes:
        return headings
    # Same iteration and gating as extract_maneuver_headings, so indices line up.
    i = 0
    for step in routes[0]["legs"][0]["steps"]:
        maneuver = step.get("maneuver", {})
        if not maneuver.get("location", None):
            continue
        if i >= max_maneuvers:
            break
        bearing_before = maneuver.get("bearing_before", None)
        if maneuver.get("type") == "arrive" and bearing_before is not None:
            headings[i] = math.radians(90.0 - float(bearing_before))
        i += 1
    return headings
