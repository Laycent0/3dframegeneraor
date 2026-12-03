"""Geographic projection, OpenFreeMap vector extraction, and 2D printability cleanup."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.ops import transform as shapely_transform
from shapely.ops import unary_union
from shapely.validation import make_valid

from .models import GenerateRequest, MapMode
from .mvt_decoder import (
    build_tile_shapely_geoms,
    decode_mvt,
    fetch_tile_bytes,
    lonlat_to_tile,
    tile_xy_to_lonlat,
)

MVT_ZOOM = 14
TARGET_LAYERS = {
    "building",
    "transportation",
    "water",
    "waterway",
    "park",
    "landcover",
    "landuse",
}

_LANDCOVER_GREEN_CLASSES = {"grass", "wood", "forest"}
_LANDCOVER_GREEN_SUBCLASSES = {
    "park",
    "garden",
    "grass",
    "wood",
    "flowerbed",
    "shrubbery",
    "meadow",
    "scrub",
    "orchard",
}
_LANDUSE_GREEN_CLASSES = {
    "park",
    "theme_park",
    "garden",
    "recreation_ground",
    "cemetery",
    "forest",
    "meadow",
    "village_green",
    "pitch",
}
_PARK_DIRECT_CLASSES = {"park", "nature_reserve", "garden"}


@dataclass
class ProcessedMap2D:
    window_mm: float
    water: Any  # Polygon | MultiPolygon | None
    parks: Any  # Polygon | MultiPolygon | None
    woods: Any  # Polygon | MultiPolygon | None
    roads: Any  # Polygon | MultiPolygon | None
    bridges: Any  # Polygon | MultiPolygon | None
    buildings: List[Tuple[Any, float]]  # list of (Polygon/MultiPolygon, height_mm_above_base)
    heart_xy_mm: Optional[Tuple[float, float]]
    buildings_count: int
    roads_count: int
    has_water: bool
    has_parks: bool
    parks_area_pct: float
    warnings: List[str]


class LocalProjection:
    """Projects WGS84 (lon, lat) into rotated print-frame coordinates (x_mm, y_mm)."""

    def __init__(
        self,
        center_lat: float,
        center_lon: float,
        capture_size_m: float,
        map_window_mm: float,
        rotation_deg: float,
    ) -> None:
        self.center_lat = center_lat
        self.center_lon = center_lon
        self.capture_size_m = capture_size_m
        self.map_window_mm = map_window_mm
        self.rotation_deg = rotation_deg

        phi = math.radians(center_lat)
        self.m_per_deg_lat = (
            111132.92 - 559.82 * math.cos(2.0 * phi) + 1.175 * math.cos(4.0 * phi)
        )
        self.m_per_deg_lon = (
            111412.84 * math.cos(phi) - 93.5 * math.cos(3.0 * phi)
        )
        self.scale_mm_per_m = map_window_mm / capture_size_m

        theta = math.radians(rotation_deg)
        self.cos_t = math.cos(theta)
        self.sin_t = math.sin(theta)

    def lonlat_to_mm(self, lon: float, lat: float) -> Tuple[float, float]:
        east_m = (lon - self.center_lon) * self.m_per_deg_lon
        north_m = (lat - self.center_lat) * self.m_per_deg_lat
        x_m = east_m * self.cos_t - north_m * self.sin_t
        y_m = east_m * self.sin_t + north_m * self.cos_t
        return x_m * self.scale_mm_per_m, y_m * self.scale_mm_per_m

    def mm_to_lonlat(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        x_m = x_mm / self.scale_mm_per_m
        y_m = y_mm / self.scale_mm_per_m
        east_m = x_m * self.cos_t + y_m * self.sin_t
        north_m = -x_m * self.sin_t + y_m * self.cos_t
        lon = self.center_lon + east_m / self.m_per_deg_lon
        lat = self.center_lat + north_m / self.m_per_deg_lat
        return lon, lat

    def capture_lonlat_bbox(self, pad_factor: float = 1.15) -> Tuple[float, float, float, float]:
        half = (self.map_window_mm / 2.0) * pad_factor
        corners = [
            self.mm_to_lonlat(-half, -half),
            self.mm_to_lonlat(half, -half),
            self.mm_to_lonlat(half, half),
            self.mm_to_lonlat(-half, half),
        ]
        lons = [c[0] for c in corners]
        lats = [c[1] for c in corners]
        return min(lons), min(lats), max(lons), max(lats)


def _extract_polygonal(geom: Any) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-6 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if g.area > 1e-6]
    if isinstance(geom, GeometryCollection):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygonal(g))
        return out
    return []


def _clean_polygonal(geom: Any, min_area: float = 0.0) -> Optional[Any]:
    polys = [p for p in _extract_polygonal(geom) if p.area >= min_area]
    if not polys:
        return None
    merged = polys[0] if len(polys) == 1 else unary_union(polys)
    if not merged.is_valid:
        merged = make_valid(merged)
    polys2 = [p for p in _extract_polygonal(merged) if p.area >= min_area]
    if not polys2:
        return None
    return polys2[0] if len(polys2) == 1 else MultiPolygon(polys2)


def _deterministic_jitter(x: float, y: float) -> float:
    key = f"{x:.1f}:{y:.1f}".encode("ascii")
    h = int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "little")
    return ((h % 1000) / 1000.0) - 0.5  # [-0.5, +0.5)


def _road_width_mm(
    road_class: str,
    scale_mm_per_m: float,
    min_road_mm: float,
    capture_size_m: float,
    include_minor: bool,
    map_mode: MapMode = MapMode.CLASSIC_BW,
) -> Optional[float]:
    rc = (road_class or "").lower()
    if rc in {"ferry", "aerialway", "raceway", "busway"}:
        return None
    if rc in {"motorway", "trunk", "primary"}:
        w = max(min_road_mm * 1.85, 11.0 * scale_mm_per_m)
        return min(w, 2.8)
    if rc in {"secondary", "tertiary"}:
        w = max(min_road_mm * 1.38, 7.5 * scale_mm_per_m)
        return min(w, 2.1)
    if rc in {"minor", "residential", "living_street", "unclassified", "bus_guideway"}:
        w = max(min_road_mm, 5.0 * scale_mm_per_m)
        return min(w, 1.5)

    keep_park_paths = include_minor or (map_mode == MapMode.EMERALD_PARKS)
    if rc == "pedestrian":
        if keep_park_paths and capture_size_m <= 1200.0:
            w = max(min_road_mm * 0.90, 0.80, 4.5 * scale_mm_per_m)
            return min(w, 1.5)
        w = max(min_road_mm, 5.0 * scale_mm_per_m)
        return min(w, 1.5)
    if rc in {"service", "track"}:
        if not keep_park_paths or capture_size_m > 1000.0:
            return None
        return max(min_road_mm * 0.92, 0.80)
    if rc in {"path", "footway", "cycleway", "steps", "pier"}:
        if not keep_park_paths or capture_size_m > 1200.0:
            return None
        return max(min_road_mm * 0.90, 0.80)
    return max(min_road_mm, 0.85)


def _quantize_step(val: float, step: float = 0.20) -> float:
    return round(round(val / step) * step, 2)


def process_map_region(req: GenerateRequest) -> ProcessedMap2D:
    """Fetch OpenFreeMap tiles covering the requested frame and output printable 2D layers in mm."""
    proj = LocalProjection(
        center_lat=req.center_lat,
        center_lon=req.center_lon,
        capture_size_m=req.capture_size_m,
        map_window_mm=req.map_window_mm,
        rotation_deg=req.rotation_deg,
    )

    min_lon, min_lat, max_lon, max_lat = proj.capture_lonlat_bbox(pad_factor=1.12)
    x_min, y_max = lonlat_to_tile(min_lon, min_lat, MVT_ZOOM)
    x_max, y_min = lonlat_to_tile(max_lon, max_lat, MVT_ZOOM)

    half_w = req.map_window_mm / 2.0
    # Slightly oversized pre-clip box so simplifications/buffers near edges don't pull inside frame
    pre_clip = box(-half_w - 2.0, -half_w - 2.0, half_w + 2.0, half_w + 2.0)
    visible_box = box(-half_w, -half_w, half_w, half_w)
    visible_area = req.map_window_mm ** 2

    water_polys: List[Any] = []
    landcover_green_polys: List[Any] = []
    landuse_green_polys: List[Any] = []
    park_direct_polys: List[Any] = []
    park_fallback_polys: List[Any] = []
    woods_polys: List[Any] = []
    road_polys: List[Any] = []
    bridge_polys: List[Any] = []
    buildings_raw: List[Tuple[Any, float]] = []
    roads_count = 0
    warnings: List[str] = []

    tile_count = (x_max - x_min + 1) * (y_max - y_min + 1)
    if tile_count > 16:
        warnings.append(
            f"Большая область захвата ({tile_count} тайлов), загрузка может занять пару секунд."
        )

    for tx in range(x_min, x_max + 1):
        for ty in range(y_min, y_max + 1):
            raw_bytes = fetch_tile_bytes(MVT_ZOOM, tx, ty)
            if not raw_bytes:
                continue
            layers = decode_mvt(raw_bytes, target_layers=TARGET_LAYERS)

            def make_project_fn(tile_x: int, tile_y: int, extent: int):
                def _proj_coords(xs, ys, zs=None):
                    out_x = []
                    out_y = []
                    for vx, vy in zip(xs, ys):
                        lon, lat = tile_xy_to_lonlat(vx, vy, MVT_ZOOM, tile_x, tile_y, extent)
                        mx, my = proj.lonlat_to_mm(lon, lat)
                        out_x.append(mx)
                        out_y.append(my)
                    return (out_x, out_y)

                return _proj_coords

            # 1. Water polygons
            if "water" in layers:
                extent = layers["water"]["extent"]
                pfn = make_project_fn(tx, ty, extent)
                for feat in build_tile_shapely_geoms(layers["water"], clip_to_tile_rect=True):
                    props = feat["properties"]
                    if props.get("class") == "swimming_pool":
                        continue
                    g = shapely_transform(pfn, feat["geom"]).intersection(pre_clip)
                    if not g.is_empty:
                        water_polys.extend(_extract_polygonal(g))

            # 2. Waterways (rivers, canals)
            if "waterway" in layers:
                extent = layers["waterway"]["extent"]
                pfn = make_project_fn(tx, ty, extent)
                for feat in build_tile_shapely_geoms(layers["waterway"], clip_to_tile_rect=False):
                    props = feat["properties"]
                    wclass = str(props.get("class", "")).lower()
                    if wclass in {"river", "canal"}:
                        half_river_mm = max(0.7, 5.5 * proj.scale_mm_per_m)
                    elif wclass == "stream" and req.capture_size_m <= 750.0:
                        half_river_mm = max(0.45, 2.0 * proj.scale_mm_per_m)
                    else:
                        continue
                    g = shapely_transform(pfn, feat["geom"]).intersection(pre_clip)
                    if not g.is_empty:
                        buf = g.buffer(half_river_mm, cap_style="round", join_style="round")
                        water_polys.extend(_extract_polygonal(buf))

            # 3. Landcover (grass, wood, forest, gardens, etc.)
            if "landcover" in layers:
                extent = layers["landcover"]["extent"]
                pfn = make_project_fn(tx, ty, extent)
                for feat in build_tile_shapely_geoms(layers["landcover"], clip_to_tile_rect=True):
                    props = feat["properties"]
                    lcls = str(props.get("class", "")).lower()
                    lsub = str(props.get("subclass", "")).lower()
                    if lcls in _LANDCOVER_GREEN_CLASSES or lsub in _LANDCOVER_GREEN_SUBCLASSES:
                        g = shapely_transform(pfn, feat["geom"]).intersection(pre_clip)
                        if not g.is_empty:
                            polys_g = _extract_polygonal(g)
                            landcover_green_polys.extend(polys_g)
                            if lcls in {"wood", "forest"} or lsub == "wood":
                                woods_polys.extend(polys_g)

            # 4. Landuse (parks, gardens, recreation grounds, forests, meadows)
            if "landuse" in layers:
                extent = layers["landuse"]["extent"]
                pfn = make_project_fn(tx, ty, extent)
                for feat in build_tile_shapely_geoms(layers["landuse"], clip_to_tile_rect=True):
                    props = feat["properties"]
                    lcls = str(props.get("class", "")).lower()
                    if lcls in _LANDUSE_GREEN_CLASSES:
                        g = shapely_transform(pfn, feat["geom"]).intersection(pre_clip)
                        if not g.is_empty:
                            polys_g = _extract_polygonal(g)
                            landuse_green_polys.extend(polys_g)
                            if lcls == "forest":
                                woods_polys.extend(polys_g)

            # 5. Park layer (prefer direct park/nature_reserve/garden; avoid giant historic wrappers)
            if "park" in layers:
                extent = layers["park"]["extent"]
                pfn = make_project_fn(tx, ty, extent)
                for feat in build_tile_shapely_geoms(layers["park"], clip_to_tile_rect=True):
                    props = feat["properties"]
                    pcls = str(props.get("class", "")).lower()
                    g = shapely_transform(pfn, feat["geom"]).intersection(pre_clip)
                    if not g.is_empty:
                        polys_g = _extract_polygonal(g)
                        if pcls in _PARK_DIRECT_CLASSES:
                            park_direct_polys.extend(polys_g)
                        else:
                            park_fallback_polys.extend(polys_g)

            # 6. Roads & bridges
            if "transportation" in layers:
                extent = layers["transportation"]["extent"]
                pfn = make_project_fn(tx, ty, extent)
                for feat in build_tile_shapely_geoms(layers["transportation"], clip_to_tile_rect=False):
                    props = feat["properties"]
                    brunnel = str(props.get("brunnel", "")).lower()
                    if brunnel == "tunnel":
                        continue
                    rclass = str(props.get("class", ""))
                    width_mm = _road_width_mm(
                        rclass,
                        proj.scale_mm_per_m,
                        req.min_road_mm,
                        req.capture_size_m,
                        req.include_minor_paths,
                        req.map_mode,
                    )
                    if width_mm is None:
                        continue
                    g = shapely_transform(pfn, feat["geom"]).intersection(pre_clip)
                    if g.is_empty:
                        continue
                    roads_count += 1
                    buf = g.buffer(width_mm * 0.5, cap_style="round", join_style="round")
                    if brunnel == "bridge":
                        bridge_polys.extend(_extract_polygonal(buf))
                    else:
                        road_polys.extend(_extract_polygonal(buf))

            # 7. Buildings
            if "building" in layers:
                extent = layers["building"]["extent"]
                pfn = make_project_fn(tx, ty, extent)
                for feat in build_tile_shapely_geoms(layers["building"], clip_to_tile_rect=True):
                    props = feat["properties"]
                    if props.get("hide_3d"):
                        continue
                    g = shapely_transform(pfn, feat["geom"]).intersection(visible_box)
                    if g.is_empty:
                        continue
                    # Compute architectural height in mm above map relief base
                    rh = props.get("render_height")
                    if rh is None:
                        rh = props.get("height")
                    try:
                        height_m = float(rh) if rh is not None else 9.0
                    except (TypeError, ValueError):
                        height_m = 9.0
                    height_m = max(3.0, min(160.0, height_m))

                    c = g.centroid
                    jitter = _deterministic_jitter(c.x, c.y)
                    # Scale real meters into tactile 2.0..7.2 mm building relief above road level
                    # Fits cleanly inside sleek 18.0 mm gallery frame depth
                    relief_mm = (
                        1.8
                        + (height_m * proj.scale_mm_per_m * 1.35 * req.building_height_mult)
                        + (jitter * 0.65 * req.building_height_mult)
                    )
                    relief_mm = max(2.0, min(7.2, relief_mm))
                    relief_mm = _quantize_step(relief_mm, 0.20)

                    for poly in _extract_polygonal(g):
                        if poly.area >= 0.85:
                            buildings_raw.append((poly, relief_mm))

    # Clean and clip water strictly to visible_box
    water_geom = None
    if water_polys:
        w_merged = unary_union(water_polys).intersection(visible_box)
        w_merged = w_merged.simplify(0.06, preserve_topology=True)
        water_geom = _clean_polygonal(w_merged, min_area=2.0)

    # Combine & clean parks / woods clipped to visible_box minus water
    land_clip = visible_box.difference(water_geom) if water_geom is not None else visible_box

    combined_parks_polys: List[Any] = []
    combined_parks_polys.extend(landcover_green_polys)
    combined_parks_polys.extend(landuse_green_polys)
    has_detailed_greens = bool(combined_parks_polys)

    # Include direct park/nature_reserve/garden polygons (skip giant >98% city wrappers if detailed greens exist)
    for p in park_direct_polys:
        if has_detailed_greens:
            clipped_area = p.intersection(visible_box).area
            if clipped_area > visible_area * 0.98:
                continue
        combined_parks_polys.append(p)

    # Only fall back to non-standard park classes (e.g. historic/protected_area) if landcover greens are empty
    if not landcover_green_polys and not combined_parks_polys and park_fallback_polys:
        for p in park_fallback_polys:
            clipped_area = p.intersection(visible_box).area
            if clipped_area <= visible_area * 0.98:
                combined_parks_polys.append(p)

    parks_geom = None
    if combined_parks_polys:
        p_merged = unary_union(combined_parks_polys).intersection(land_clip)
        p_merged = p_merged.simplify(0.06, preserve_topology=True)
        parks_geom = _clean_polygonal(p_merged, min_area=2.5)

    woods_geom = None
    if woods_polys:
        w_clip = parks_geom if parks_geom is not None else land_clip
        wd_merged = unary_union(woods_polys).intersection(w_clip)
        wd_merged = wd_merged.simplify(0.06, preserve_topology=True)
        woods_geom = _clean_polygonal(wd_merged, min_area=2.5)

    has_parks = parks_geom is not None
    parks_area_pct = (
        round((parks_geom.area / visible_area) * 100.0, 1)
        if parks_geom is not None and visible_area > 0
        else 0.0
    )

    # Clean roads (clip non-bridge roads outside water)
    roads_geom = None
    if road_polys:
        r_merged = unary_union(road_polys).intersection(visible_box)
        if water_geom is not None:
            r_merged = r_merged.difference(water_geom)
        r_merged = r_merged.simplify(0.04, preserve_topology=True)
        roads_geom = _clean_polygonal(r_merged, min_area=0.35)

    bridges_geom = None
    if bridge_polys:
        b_merged = unary_union(bridge_polys).intersection(visible_box)
        b_merged = b_merged.simplify(0.04, preserve_topology=True)
        bridges_geom = _clean_polygonal(b_merged, min_area=0.35)

    # Clean buildings for 0.4mm nozzle printability
    cleaned_buildings: List[Tuple[Any, float]] = []
    for poly, h_mm in buildings_raw:
        p = poly
        if water_geom is not None and p.intersects(water_geom):
            p = p.difference(water_geom)
        p = p.simplify(0.05, preserve_topology=True)
        for sub in _extract_polygonal(p):
            if sub.area < 0.9:
                continue
            # Check minimum wall thickness for 0.4 mm nozzle (buffer -0.26 -> >=0.52mm thick)
            core = sub.buffer(-0.26)
            if core.is_empty:
                # If footprint is sizable enough (>1.5 mm2) but thin, plump slightly so nozzle prints it
                if sub.area >= 1.5:
                    sub = sub.buffer(0.16, join_style="mitre").intersection(visible_box)
                else:
                    continue
            for final_p in _extract_polygonal(sub):
                if final_p.area >= 0.9:
                    cleaned_buildings.append((final_p, h_mm))

    if not cleaned_buildings and roads_geom is None and water_geom is None and parks_geom is None:
        warnings.append(
            "В выбранном квадрате не найдены объекты OSM (попробуйте сдвинуть карту или увеличить масштаб)."
        )

    if req.map_mode == MapMode.EMERALD_PARKS and not has_parks:
        warnings.append(
            "В выбранной области не найдены парки и зелёные зоны — режим «Изумрудные парки» покажет в основном чёрную подложку. Сместите карту на парк или выберите другой режим."
        )
    if req.map_mode == MapMode.EMERALD_RIVERS and water_geom is None:
        warnings.append(
            "В выбранной области не найдены водоёмы — режим «Изумрудные реки» не проявит изумрудную подложку. Выберите участок с рекой/озером или режим «Классика Ч/Б»."
        )

    # Marker coordinates in local mm
    heart_xy_mm: Optional[Tuple[float, float]] = None
    if req.show_heart and req.marker_style.value != "none":
        h_lat = req.heart_lat if req.heart_lat is not None else req.center_lat
        h_lon = req.heart_lon if req.heart_lon is not None else req.center_lon
        hx, hy = proj.lonlat_to_mm(h_lon, h_lat)
        margin = max(8.0, req.heart_size_mm * 0.55)
        limit = half_w - margin
        if abs(hx) > limit or abs(hy) > limit:
            hx = max(-limit, min(limit, hx))
            hy = max(-limit, min(limit, hy))
            warnings.append(
                "Метка сердечка находилась близко к краю рамки и была сдвинута чуть ближе к центру."
            )
        heart_xy_mm = (round(hx, 3), round(hy, 3))

    return ProcessedMap2D(
        window_mm=req.map_window_mm,
        water=water_geom,
        parks=parks_geom,
        woods=woods_geom,
        roads=roads_geom,
        bridges=bridges_geom,
        buildings=cleaned_buildings,
        heart_xy_mm=heart_xy_mm,
        buildings_count=len(cleaned_buildings),
        roads_count=roads_count,
        has_water=water_geom is not None,
        has_parks=has_parks,
        parks_area_pct=parks_area_pct,
        warnings=warnings,
    )
