"""Spatial index of NOAA ENC S-57 and Natural Earth 10m coral reef-crest and foul-shoal polygons."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from shapely.geometry import LineString, Point, shape
from shapely.strtree import STRtree

from src.modules.data_loaders import resolve_data_path

DEFAULT_REEF_CRESTS_PATH = "data/raw/environmental/caribbean_reef_crests.geojson"
_REEF_CACHE: Dict[str, "ReefCrestMask"] = {}


class ReefCrestMask:
    """Fast `shapely.STRtree` index of shallow coral reef crests and foul shoals with least depths."""

    def __init__(self, polygons: List[Any], least_depths_m: List[float]) -> None:
        self.polygons = polygons
        self.least_depths_m = least_depths_m
        self.tree: Optional[STRtree] = STRtree(polygons) if polygons else None
        # O(1) 0.05-degree (~5.5 km) coarse occupancy set to skip Shapely Point() allocation in open water
        occupied = set()
        for poly in polygons:
            minx, miny, maxx, maxy = poly.bounds
            for gy in range(int(miny * 20.0) - 1, int(maxy * 20.0) + 2):
                for gx in range(int(minx * 20.0) - 1, int(maxx * 20.0) + 2):
                    occupied.add((gy, gx))
        self._occupied_cells = occupied

    @property
    def count(self) -> int:
        return len(self.polygons)

    def least_depth_at_point(self, lat: float, lon: float) -> Optional[float]:
        """Return minimum charted coral/shoal crest depth (m) containing (lat, lon), or None."""
        if self.tree is None or (int(lat * 20.0), int(lon * 20.0)) not in self._occupied_cells:
            return None
        pt = Point(float(lon), float(lat))
        cand_idx = self.tree.query(pt)
        best: Optional[float] = None
        for idx in cand_idx:
            i = int(idx)
            if self.polygons[i].contains(pt) or self.polygons[i].touches(pt):
                d = self.least_depths_m[i]
                if best is None or d < best:
                    best = d
        return best

    @staticmethod
    def _first_intersection_point(inter: Any, start_pt: Point) -> Tuple[float, float]:
        """Extract the earliest entry coordinate along `inter` closest to `start_pt` (lon0, lat0)."""
        best_dist = float("inf")
        best_xy = (float(start_pt.x), float(start_pt.y))
        geoms = getattr(inter, "geoms", [inter])
        for g in geoms:
            if g.is_empty:
                continue
            coords = list(g.coords) if hasattr(g, "coords") else list(g.exterior.coords)
            for x_c, y_c in coords:
                dist2 = (x_c - start_pt.x) ** 2 + (y_c - start_pt.y) ** 2
                if dist2 < best_dist:
                    best_dist = dist2
                    best_xy = (float(x_c), float(y_c))
        return best_xy[1], best_xy[0]

    def segment_least_depth(
        self,
        lat0: float,
        lon0: float,
        lat1: float,
        lon1: float,
        draft_threshold_m: Optional[float] = None,
    ) -> Optional[Tuple[float, Tuple[float, float]]]:
        """If segment crosses a shallow reef crest, return earliest grounding `(least_depth_m, (hit_lat, hit_lon))`."""
        if self.tree is None:
            return None
        if abs(lat1 - lat0) < 1e-9 and abs(lon1 - lon0) < 1e-9:
            d0 = self.least_depth_at_point(lat0, lon0)
            return (d0, (lat0, lon0)) if d0 is not None else None
        start_pt = Point(float(lon0), float(lat0))
        seg = LineString([(float(lon0), float(lat0)), (float(lon1), float(lat1))])
        cand_idx = self.tree.query(seg)

        earliest_grounding_dist2 = float("inf")
        earliest_grounding: Optional[Tuple[float, Tuple[float, float]]] = None
        shallowest_any: Optional[Tuple[float, float, Tuple[float, float]]] = None

        for idx in cand_idx:
            i = int(idx)
            poly = self.polygons[i]
            if poly.intersects(seg):
                d = self.least_depths_m[i]
                inter = poly.intersection(seg)
                hit_lat, hit_lon = self._first_intersection_point(inter, start_pt)
                dist2 = (hit_lon - lon0) ** 2 + (hit_lat - lat0) ** 2
                if draft_threshold_m is not None and d <= draft_threshold_m:
                    if dist2 < earliest_grounding_dist2 or (
                        abs(dist2 - earliest_grounding_dist2) <= 1e-16
                        and earliest_grounding is not None
                        and d < earliest_grounding[0]
                    ):
                        earliest_grounding_dist2 = dist2
                        earliest_grounding = (d, (hit_lat, hit_lon))
                if shallowest_any is None or (dist2, d) < (shallowest_any[0], shallowest_any[1]) and (
                    draft_threshold_m is None and d <= shallowest_any[1]
                ):
                    pass
                if shallowest_any is None or d < shallowest_any[1] or (
                    abs(d - shallowest_any[1]) <= 1e-9 and dist2 < shallowest_any[0]
                ):
                    shallowest_any = (dist2, d, (hit_lat, hit_lon))

        if earliest_grounding is not None:
            return earliest_grounding
        if shallowest_any is None:
            return None
        return shallowest_any[1], shallowest_any[2]


def load_reef_crest_mask(geojson_path: str | Path = DEFAULT_REEF_CRESTS_PATH) -> Optional[ReefCrestMask]:
    """Load and cache the regional coral reef-crest GeoJSON polygon collection if present on disk."""
    resolved = resolve_data_path(geojson_path)
    key = str(resolved.resolve())
    if key in _REEF_CACHE:
        return _REEF_CACHE[key]
    if not resolved.exists():
        return None
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    polys: List[Any] = []
    depths: List[float] = []
    for feat in raw.get("features", []):
        geom_raw = feat.get("geometry")
        if not geom_raw:
            continue
        try:
            geom = shape(geom_raw)
        except Exception:
            continue
        if geom.is_empty:
            continue
        if geom.geom_type in ("LineString", "MultiLineString"):
            # Buffer linear barrier-reef crest traces by ~140 m (~0.0013 deg)
            geom = geom.buffer(0.0013)
        props = feat.get("properties", {})
        least_d = float(props.get("least_depth_m", 1.8))
        polys.append(geom)
        depths.append(max(0.2, least_d))
    mask = ReefCrestMask(polygons=polys, least_depths_m=depths)
    _REEF_CACHE[key] = mask
    return mask
