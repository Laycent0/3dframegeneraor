"""Pure-Python Mapbox Vector Tile (MVT v2.1) decoder & OpenFreeMap tile client."""

from __future__ import annotations

import gzip
import math
import os
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid

TILEJSON_URL = "https://tiles.openfreemap.org/planet"
DEFAULT_TILE_TEMPLATE = "https://tiles.openfreemap.org/planet/20261122_124456_pt/{z}/{x}/{y}.pbf"
USER_AGENT = "MapFrame3DStudio/3.0 (web-app)"

BASE_DIR = Path(__file__).resolve().parent.parent
TILE_CACHE_DIR = (
    Path("/tmp/map3d_cache/tiles")
    if os.environ.get("VERCEL")
    else (BASE_DIR / "cache" / "tiles")
)

_cached_template: Optional[str] = None
_cached_template_ts: float = 0.0
_TEMPLATE_TTL_SEC = 3600.0


def create_ipv4_client(timeout: float = 12.0) -> httpx.Client:
    """Create httpx client (pinned to IPv4 on Windows to avoid IPv6 stalls)."""
    kwargs: Dict[str, Any] = {
        "timeout": timeout,
        "headers": {"User-Agent": USER_AGENT},
        "follow_redirects": True,
    }
    if os.name == "nt":
        kwargs["transport"] = httpx.HTTPTransport(local_address="0.0.0.0")
    return httpx.Client(**kwargs)


def get_tile_template(force_refresh: bool = False) -> str:
    """Fetch and cache the current OpenFreeMap MVT URL template."""
    global _cached_template, _cached_template_ts
    now = time.time()
    if (
        not force_refresh
        and _cached_template is not None
        and (now - _cached_template_ts) < _TEMPLATE_TTL_SEC
    ):
        return _cached_template

    try:
        with create_ipv4_client(timeout=10.0) as client:
            resp = client.get(TILEJSON_URL)
            resp.raise_for_status()
            data = resp.json()
            tiles = data.get("tiles") or []
            if tiles:
                _cached_template = str(tiles[0])
                _cached_template_ts = now
                return _cached_template
    except Exception:
        if _cached_template:
            return _cached_template

    _cached_template = DEFAULT_TILE_TEMPLATE
    _cached_template_ts = now
    return _cached_template


def lonlat_to_tile(lon: float, lat: float, z: int) -> Tuple[int, int]:
    """Convert WGS84 lon/lat to integer XYZ slippy tile indices at zoom z."""
    lat_clamped = max(-85.0511, min(85.0511, lat))
    n = 1 << z
    xtile = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat_clamped)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    xtile = max(0, min(n - 1, xtile))
    ytile = max(0, min(n - 1, ytile))
    return xtile, ytile


def tile_xy_to_lonlat(tx: float, ty: float, z: int, xtile: int, ytile: int, extent: int) -> Tuple[float, float]:
    """Convert MVT local tile coordinates (tx, ty) to WGS84 (lon, lat)."""
    n = 1 << z
    lon = (xtile + tx / extent) / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ytile + ty / extent) / n)))
    lat = math.degrees(lat_rad)
    return lon, lat


def fetch_tile_bytes(z: int, x: int, y: int) -> bytes:
    """Download a zoom-14 PBF tile with disk caching (safe on read-only serverless FS)."""
    cache_path = TILE_CACHE_DIR / f"{z}_{x}_{y}.pbf"
    try:
        if cache_path.exists() and cache_path.stat().st_size > 0:
            return cache_path.read_bytes()
    except OSError:
        pass

    template = get_tile_template()
    url = template.format(z=z, x=x, y=y)
    with create_ipv4_client(timeout=15.0) as client:
        resp = client.get(url)
        if resp.status_code == 404:
            # Refresh TileJSON in case snapshot timestamp rotated
            template = get_tile_template(force_refresh=True)
            url = template.format(z=z, x=x, y=y)
            resp = client.get(url)
        if resp.status_code in (204, 404):
            # Empty ocean/unmapped tile
            return b""
        resp.raise_for_status()
        raw = resp.content

    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)

    if raw:
        try:
            TILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(raw)
        except OSError:
            pass
    return raw


# ---------------------------------------------------------------------------
# Pure-Python Protobuf / MVT v2.1 Decoder
# ---------------------------------------------------------------------------

def _read_varint(buf: memoryview, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _zigzag(v: int) -> int:
    return (v >> 1) ^ -(v & 1)


def _skip_field(buf: memoryview, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _read_packed_varints(buf: memoryview, start: int, end: int) -> List[int]:
    out: List[int] = []
    pos = start
    while pos < end:
        v, pos = _read_varint(buf, pos)
        out.append(v)
    return out


def _decode_value(buf: memoryview) -> Any:
    pos = 0
    end = len(buf)
    val: Any = None
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = bytes(buf[pos : pos + length]).decode("utf-8", errors="replace")
            pos += length
        elif field_num == 2 and wire_type == 5:
            val = struct.unpack("<f", buf[pos : pos + 4])[0]
            pos += 4
        elif field_num == 3 and wire_type == 1:
            val = struct.unpack("<d", buf[pos : pos + 8])[0]
            pos += 8
        elif field_num == 4 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            if v >= (1 << 63):
                v -= 1 << 64
            val = v
        elif field_num == 5 and wire_type == 0:
            val, pos = _read_varint(buf, pos)
        elif field_num == 6 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            val = _zigzag(v)
        elif field_num == 7 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            val = bool(v)
        else:
            pos = _skip_field(buf, pos, wire_type)
    return val


def _decode_feature(buf: memoryview) -> Tuple[int, List[int], int, List[int]]:
    pos = 0
    end = len(buf)
    fid = 0
    tags: List[int] = []
    geom_type = 0
    geom: List[int] = []

    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 1 and wire_type == 0:
            fid, pos = _read_varint(buf, pos)
        elif field_num == 2:
            if wire_type == 2:
                length, pos = _read_varint(buf, pos)
                tags.extend(_read_packed_varints(buf, pos, pos + length))
                pos += length
            elif wire_type == 0:
                v, pos = _read_varint(buf, pos)
                tags.append(v)
            else:
                pos = _skip_field(buf, pos, wire_type)
        elif field_num == 3 and wire_type == 0:
            geom_type, pos = _read_varint(buf, pos)
        elif field_num == 4:
            if wire_type == 2:
                length, pos = _read_varint(buf, pos)
                geom.extend(_read_packed_varints(buf, pos, pos + length))
                pos += length
            elif wire_type == 0:
                v, pos = _read_varint(buf, pos)
                geom.append(v)
            else:
                pos = _skip_field(buf, pos, wire_type)
        else:
            pos = _skip_field(buf, pos, wire_type)

    return fid, tags, geom_type, geom


def _signed_area(ring: List[Tuple[int, int]]) -> float:
    """Shoelace sum: sum(x_i * y_{i+1} - x_{i+1} * y_i).
    In tile coords (Y down): >0 is clockwise (exterior in MVT), <0 is counter-clockwise (hole in MVT).
    """
    n = len(ring)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _decode_geometry(geom_type: int, cmds: List[int]) -> List[Any]:
    """Decode MVT geometry command stream into raw coordinate sequences.
    Returns:
      - geom_type == 1 (POINT): list of (x, y)
      - geom_type == 2 (LINESTRING): list of [(x, y), ...]
      - geom_type == 3 (POLYGON): list of rings [(x, y), ...]
    """
    cx, cy = 0, 0
    i = 0
    n = len(cmds)
    sequences: List[List[Tuple[int, int]]] = []
    current: Optional[List[Tuple[int, int]]] = None

    while i < n:
        cmd_int = cmds[i]
        i += 1
        cmd_id = cmd_int & 0x7
        cmd_count = cmd_int >> 3

        if cmd_id == 1:  # MoveTo
            for _ in range(cmd_count):
                if i + 1 >= n:
                    break
                dx = _zigzag(cmds[i])
                dy = _zigzag(cmds[i + 1])
                i += 2
                cx += dx
                cy += dy
                if geom_type == 1:
                    sequences.append([(cx, cy)])
                else:
                    if current:
                        sequences.append(current)
                    current = [(cx, cy)]
        elif cmd_id == 2:  # LineTo
            for _ in range(cmd_count):
                if i + 1 >= n:
                    break
                dx = _zigzag(cmds[i])
                dy = _zigzag(cmds[i + 1])
                i += 2
                cx += dx
                cy += dy
                if current is not None:
                    current.append((cx, cy))
        elif cmd_id == 7:  # ClosePath
            if current is not None and len(current) >= 3:
                if current[0] != current[-1]:
                    current.append(current[0])
                sequences.append(current)
                current = None
        else:
            break

    if current and len(current) >= 2:
        sequences.append(current)

    if geom_type == 1:
        return [seq[0] for seq in sequences if seq]
    return sequences


def _rings_to_polygons(rings: List[List[Tuple[int, int]]]) -> Optional[Any]:
    """Group MVT rings (using MVT winding: exterior area > 0 in Y-down, hole area < 0) into Shapely Polygon/MultiPolygon."""
    if not rings:
        return None

    polygons: List[Polygon] = []
    cur_ext: Optional[List[Tuple[int, int]]] = None
    cur_holes: List[List[Tuple[int, int]]] = []

    # Check if winding follows standard MVT (positive area = exterior in Y-down)
    # Fallback: if first ring has negative area and no positive ring exists, treat largest abs(area) as exterior.
    areas = [_signed_area(r) for r in rings]
    has_pos = any(a > 0 for a in areas)

    if has_pos:
        for ring, area in zip(rings, areas):
            if len(ring) < 4 or abs(area) < 1e-6:
                continue
            if area > 0:
                if cur_ext is not None:
                    poly = Polygon(cur_ext, cur_holes)
                    if not poly.is_valid:
                        poly = make_valid(poly)
                    if not poly.is_empty:
                        polygons.append(poly)
                cur_ext = ring
                cur_holes = []
            else:
                if cur_ext is not None:
                    cur_holes.append(ring)
        if cur_ext is not None:
            poly = Polygon(cur_ext, cur_holes)
            if not poly.is_valid:
                poly = make_valid(poly)
            if not poly.is_empty:
                polygons.append(poly)
    else:
        # Non-standard winding fallback: sort by abs(area) descending
        sorted_rings = sorted(
            [(r, abs(a)) for r, a in zip(rings, areas) if len(r) >= 4 and abs(a) > 1e-6],
            key=lambda item: item[1],
            reverse=True,
        )
        if not sorted_rings:
            return None
        shell = Polygon(sorted_rings[0][0])
        if not shell.is_valid:
            shell = make_valid(shell)
        holes = []
        for r, _ in sorted_rings[1:]:
            hr = Polygon(r)
            if shell.contains(hr):
                holes.append(r)
            else:
                p = Polygon(r)
                if not p.is_valid:
                    p = make_valid(p)
                if not p.is_empty:
                    polygons.append(p)
        if holes:
            shell = Polygon(sorted_rings[0][0], holes)
            if not shell.is_valid:
                shell = make_valid(shell)
        if not shell.is_empty:
            polygons.append(shell)

    if not polygons:
        return None
    if len(polygons) == 1:
        return polygons[0]
    try:
        return unary_union(polygons)
    except Exception:
        valid_polys = [p for p in polygons if isinstance(p, (Polygon, MultiPolygon)) and not p.is_empty]
        return unary_union(valid_polys) if valid_polys else None


def decode_mvt(raw_bytes: bytes, target_layers: Optional[set[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Decode MVT protobuf bytes into {layer_name: {'extent': int, 'features': [...]}}."""
    if not raw_bytes:
        return {}

    mv = memoryview(raw_bytes)
    pos = 0
    end = len(mv)
    layers_out: Dict[str, Dict[str, Any]] = {}

    while pos < end:
        tag, pos = _read_varint(mv, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 3 and wire_type == 2:
            length, pos = _read_varint(mv, pos)
            layer_buf = mv[pos : pos + length]
            pos += length
            layer = _decode_layer(layer_buf, target_layers)
            if layer is not None:
                layers_out[layer["name"]] = layer
        else:
            pos = _skip_field(mv, pos, wire_type)

    return layers_out


def _decode_layer(buf: memoryview, target_layers: Optional[set[str]]) -> Optional[Dict[str, Any]]:
    pos = 0
    end = len(buf)
    name = ""
    extent = 4096
    keys: List[str] = []
    values: List[Any] = []
    raw_features: List[memoryview] = []

    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            name = bytes(buf[pos : pos + length]).decode("utf-8", errors="replace")
            pos += length
        elif field_num == 2 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            raw_features.append(buf[pos : pos + length])
            pos += length
        elif field_num == 3 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            keys.append(bytes(buf[pos : pos + length]).decode("utf-8", errors="replace"))
            pos += length
        elif field_num == 4 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            values.append(_decode_value(buf[pos : pos + length]))
            pos += length
        elif field_num == 5 and wire_type == 0:
            extent, pos = _read_varint(buf, pos)
        else:
            pos = _skip_field(buf, pos, wire_type)

    if target_layers is not None and name not in target_layers:
        return None

    features = []
    num_keys = len(keys)
    num_vals = len(values)
    for fbuf in raw_features:
        fid, tags, geom_type, cmds = _decode_geometry_and_props(fbuf)
        props: Dict[str, Any] = {}
        for idx in range(0, len(tags) - 1, 2):
            ki = tags[idx]
            vi = tags[idx + 1]
            if ki < num_keys and vi < num_vals:
                props[keys[ki]] = values[vi]
        seq = _decode_geometry(geom_type, cmds)
        features.append({
            "id": fid,
            "geom_type": geom_type,
            "properties": props,
            "raw_geom": seq,
        })

    return {"name": name, "extent": extent, "features": features}


def _decode_geometry_and_props(buf: memoryview) -> Tuple[int, List[int], int, List[int]]:
    return _decode_feature(buf)


def build_tile_shapely_geoms(
    layer_data: Dict[str, Any],
    clip_to_tile_rect: bool = True,
) -> List[Dict[str, Any]]:
    """Convert decoded MVT features in a layer into tile-space Shapely geometries clipped to [0, extent]."""
    extent = layer_data["extent"]
    tile_box = box(0.0, 0.0, float(extent), float(extent))
    out = []
    for feat in layer_data["features"]:
        gt = feat["geom_type"]
        raw = feat["raw_geom"]
        geom = None
        if gt == 3:  # Polygon
            geom = _rings_to_polygons(raw)
        elif gt == 2:  # LineString
            lines = [LineString(seq) for seq in raw if len(seq) >= 2]
            if len(lines) == 1:
                geom = lines[0]
            elif len(lines) > 1:
                geom = unary_union(lines)
        elif gt == 1:  # Point
            pts = [Point(p) for p in raw]
            if pts:
                geom = pts[0] if len(pts) == 1 else unary_union(pts)

        if geom is None or geom.is_empty:
            continue

        if clip_to_tile_rect:
            minx, miny, maxx, maxy = geom.bounds
            if minx < 0 or miny < 0 or maxx > extent or maxy > extent:
                try:
                    geom = geom.intersection(tile_box)
                except Exception:
                    geom = make_valid(geom).intersection(tile_box)
                if geom.is_empty:
                    continue

        out.append({
            "id": feat["id"],
            "properties": feat["properties"],
            "geom": geom,
        })
    return out
