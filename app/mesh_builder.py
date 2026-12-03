"""Parametric watertight 3D mesh builder for Variant 1 Deep Shadowbox Map (v3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import trimesh
from shapely import remove_repeated_points, set_precision
from shapely.affinity import rotate as shapely_rotate
from shapely.affinity import scale as shapely_scale
from shapely.affinity import translate as shapely_translate
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid

from .geo_processor import ProcessedMap2D
from .models import (
    FilamentColor,
    FrameStyle,
    GenerateRequest,
    MapMode,
    MarkerStyle,
    PartSummary,
)
from .text_3d import render_text_polygons, resolve_subtitle_font

LAYER_H = 0.20
FRAME_DEPTH_MM = 18.0
TEXT_HEIGHT_MM = 0.80
POCKET_CLEARANCE_MM = 0.42  # per side -> +0.84 mm total opening over flange (drop-in fit)
FLANGE_WIDTH_MM = 2.0  # per side -> +4.0 mm total over map_window_mm
POCKET_STOP_Z_MM = 6.6
CHAMFER_TOP_Z_MM = 9.0
BACK_RABBET_EXTRA_MM = 2.4  # +1.2 mm per side wider than pocket_w for flush backplate
BACKPLATE_CLEARANCE_TOTAL_MM = 0.50  # 0.25 mm per side clearance inside rabbet

FILAMENT_META: Dict[FilamentColor, Tuple[str, str]] = {
    FilamentColor.BLACK: ("Чёрный PLA", "#18181b"),
    FilamentColor.WHITE: ("Белый PLA", "#f4f4f5"),
    FilamentColor.BROWN: ("Коричневый PLA (Орех)", "#4a2c18"),
    FilamentColor.EMERALD: ("Изумрудный PLA", "#0c6e58"),
    FilamentColor.RED: ("Красный PLA", "#d92027"),
}

_BASE_PREFERRED_SLOT: Dict[FilamentColor, int] = {
    FilamentColor.BLACK: 1,
    FilamentColor.WHITE: 2,
    FilamentColor.RED: 3,
    FilamentColor.EMERALD: 4,
    FilamentColor.BROWN: 4,
}


def _frame_dims(
    map_window_mm: float, frame_style: FrameStyle
) -> Tuple[float, float, float, float, float, float]:
    """Return (side_bezel, top_bezel, bottom_bezel, w_out, h_out, cy_frame)."""
    if frame_style == FrameStyle.SYMMETRIC_MINIMAL:
        side, top, bottom = 8.5, 14.0, 14.0
    else:
        # GALLERY_MINIMAL: sleek top/side borders + architectural bottom plinth
        # top = 10.0 mm guarantees strong wall outside backplate rabbet + nail slot
        side, top, bottom = 8.0, 10.0, 24.0
    w_out = map_window_mm + side * 2.0
    h_out = map_window_mm + top + bottom
    cy_frame = (top - bottom) * 0.5
    return side, top, bottom, w_out, h_out, cy_frame


def _backplate_width_mm(map_window_mm: float) -> float:
    pocket_w = map_window_mm + (FLANGE_WIDTH_MM + POCKET_CLEARANCE_MM) * 2.0
    back_rabbet_w = pocket_w + BACK_RABBET_EXTRA_MM
    return round(back_rabbet_w - BACKPLATE_CLEARANCE_TOTAL_MM, 2)


@dataclass
class BuiltPart:
    name: str
    display_name: str
    mesh: trimesh.Trimesh
    color_hex: str
    filament_name: str
    filament_color: FilamentColor
    extruder_slot: int  # 1..4 for AMS Lite
    assembly: str  # "frame" | "backplate" | "map" | "heart"
    infill_density_factor: float  # effective volume->print mass multiplier vs solid PLA
    # Assembled offset relative to Frame origin (0,0,0) for Three.js 3D preview
    preview_offset: Tuple[float, float, float]


@dataclass
class BuildBundle:
    parts: List[BuiltPart]
    frame_outer_width_mm: float
    frame_outer_height_mm: float
    frame_depth_mm: float
    frame_cy_mm: float
    map_tile_mm: float
    backplate_mm: float
    ams_swaps: int
    unique_spools_count: int
    ams_note: str
    estimated_weight_g: float
    estimated_cost_rub: float
    estimated_time_min: int
    part_summaries: List[PartSummary]


def _extract_polys(geom: Any) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-5 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if g.area > 1e-5]
    if isinstance(geom, GeometryCollection):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polys(g))
        return out
    return []


def _clean_poly_geom(
    geom: Any, min_area: float = 0.02, simplify_tol: float = 0.0
) -> Optional[Any]:
    polys = [p for p in _extract_polys(geom) if p.area >= min_area]
    if not polys:
        return None
    merged = polys[0] if len(polys) == 1 else unary_union(polys)
    if simplify_tol > 0.0:
        merged = merged.simplify(simplify_tol, preserve_topology=True)
    if not merged.is_valid:
        merged = make_valid(merged)
    polys2 = [p for p in _extract_polys(merged) if p.area >= min_area]
    if not polys2:
        return None
    return polys2[0] if len(polys2) == 1 else MultiPolygon(polys2)


def extrude_shapely(geom: Any, z0: float, z1: float) -> Optional[trimesh.Trimesh]:
    """Extrude any valid Shapely Polygon/MultiPolygon from z0 to z1 as a watertight Trimesh."""
    height = round(z1 - z0, 4)
    if height <= 1e-4 or geom is None or geom.is_empty:
        return None
    polys = _extract_polys(geom)
    if not polys:
        return None

    meshes: List[trimesh.Trimesh] = []
    for p in polys:
        if not p.is_valid:
            p = make_valid(p)
        for sub in _extract_polys(p):
            try:
                clean_sub = remove_repeated_points(set_precision(sub, 1e-4), 1e-4)
                if not clean_sub.is_valid:
                    clean_sub = clean_sub.buffer(0)
                for cp in _extract_polys(clean_sub):
                    m = trimesh.creation.extrude_polygon(cp, height=height, engine="earcut")
                    if not m.is_watertight:
                        # Retry with micro morphological clean at 2e-3 mm or triangle engine
                        repaired = False
                        for eps in (1e-3, 5e-3):
                            cp2 = remove_repeated_points(
                                set_precision(cp.buffer(eps).buffer(-eps), 1e-3), 1e-3
                            )
                            sub_meshes: List[trimesh.Trimesh] = []
                            all_ok = True
                            for cp_sub in _extract_polys(cp2):
                                m2 = trimesh.creation.extrude_polygon(
                                    cp_sub, height=height, engine="earcut"
                                )
                                if len(m2.faces) > 0 and m2.is_watertight:
                                    if abs(z0) > 1e-6:
                                        m2.apply_translation([0.0, 0.0, z0])
                                    if not m2.is_winding_consistent:
                                        m2.fix_normals()
                                    sub_meshes.append(m2)
                                else:
                                    all_ok = False
                                    break
                            if all_ok and sub_meshes:
                                meshes.extend(sub_meshes)
                                repaired = True
                                break
                        if not repaired:
                            try:
                                m_tri = trimesh.creation.extrude_polygon(
                                    cp, height=height, engine="triangle"
                                )
                                if len(m_tri.faces) > 0 and m_tri.is_watertight:
                                    if abs(z0) > 1e-6:
                                        m_tri.apply_translation([0.0, 0.0, z0])
                                    if not m_tri.is_winding_consistent:
                                        m_tri.fix_normals()
                                    meshes.append(m_tri)
                            except Exception:
                                pass
                        continue
                    if len(m.faces) > 0:
                        if abs(z0) > 1e-6:
                            m.apply_translation([0.0, 0.0, z0])
                        if not m.is_winding_consistent:
                            m.fix_normals()
                        meshes.append(m)
            except Exception:
                try:
                    cleaned = remove_repeated_points(set_precision(sub.buffer(0), 1e-3), 1e-3)
                    for cp in _extract_polys(cleaned):
                        m = trimesh.creation.extrude_polygon(cp, height=height, engine="earcut")
                        if len(m.faces) > 0 and m.is_watertight:
                            if abs(z0) > 1e-6:
                                m.apply_translation([0.0, 0.0, z0])
                            if not m.is_winding_consistent:
                                m.fix_normals()
                            meshes.append(m)
                except Exception:
                    continue

    if not meshes:
        return None
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


def _rounded_rect(w: float, h: float, r: float, cx: float = 0.0, cy: float = 0.0) -> Polygon:
    r = max(0.05, min(r, w * 0.45, h * 0.45))
    rect = box(-w * 0.5 + r, -h * 0.5 + r, w * 0.5 - r, h * 0.5 - r).buffer(r, quad_segs=8)
    if abs(cx) > 1e-6 or abs(cy) > 1e-6:
        rect = shapely_translate(rect, xoff=cx, yoff=cy)
    return rect


def _extrude_beveled_plate(tile_poly: Polygon, z_top: float) -> List[trimesh.Trimesh]:
    """Extrude base plate with 0.40 mm bottom elephant's-foot chamfer across first two 0.20 mm layers."""
    slabs: List[trimesh.Trimesh] = []
    for z0, z1, inset in ((0.0, 0.2, 0.40), (0.2, 0.4, 0.20), (0.4, z_top, 0.0)):
        if z1 <= z0 + 1e-4:
            continue
        p = tile_poly.buffer(-inset, join_style="round") if inset > 0.0 else tile_poly
        m = extrude_shapely(p, z0, z1)
        if m is not None:
            slabs.append(m)
    return slabs


def _build_frame_body(map_window_mm: float, frame_style: FrameStyle) -> trimesh.Trimesh:
    """Build sleek 18 mm minimalist gallery frame with 2-stepped labyrinth rabbet, glue wells & nail slot."""
    w_win = map_window_mm
    _, _, _, w_out, h_out, cy_frame = _frame_dims(w_win, frame_style)
    pocket_w = w_win + (FLANGE_WIDTH_MM + POCKET_CLEARANCE_MM) * 2.0
    back_rabbet_w = pocket_w + BACK_RABBET_EXTRA_MM
    half_p = pocket_w * 0.5
    half_rb = back_rabbet_w * 0.5

    outer = _rounded_rect(w_out, h_out, 0.8, cx=0.0, cy=cy_frame)
    rabbet = _rounded_rect(back_rabbet_w, back_rabbet_w, 0.7, cx=0.0, cy=0.0)
    pocket = _rounded_rect(pocket_w, pocket_w, 0.6, cx=0.0, cy=0.0)
    front_opening = _rounded_rect(w_win, w_win, 0.3, cx=0.0, cy=0.0)

    # Rear horizontal nail slot in top bezel safely above backplate rabbet (+half_rb)
    y_slot_c = half_rb + 3.15
    slot_entry = box(-8.0, y_slot_c - 1.1, 8.0, y_slot_c + 1.1)
    slot_wide = box(-8.0, y_slot_c - 1.5, 8.0, y_slot_c + 1.7)

    # 4 corner glue micro-wells inside rear pocket for B-7000 / hot glue points
    glue_wells = unary_union(
        [
            Point(sx * half_p, sy * half_p).buffer(2.2, quad_segs=10)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        ]
    ).intersection(outer.buffer(-2.0))
    pocket_with_wells = unary_union([pocket, glue_wells])

    slabs: List[trimesh.Trimesh] = []

    def add_slab(poly: Any, z0: float, z1: float) -> None:
        m = extrude_shapely(poly, z0, z1)
        if m is not None:
            slabs.append(m)

    # 1. Z = 0.0 .. 1.4: flush backplate rabbet + nail slot entry
    add_slab(outer.difference(unary_union([rabbet, slot_entry])), 0.0, 1.4)

    # 2. Z = 1.4 .. 2.6 (6 layers x 0.20): 45-deg inward transition from back_rabbet_w to pocket_w + slot_wide
    n_rabbet_steps = 6
    z_rb = 1.4
    for i in range(n_rabbet_steps):
        t = (i + 1) / n_rabbet_steps
        cur_w = back_rabbet_w - t * (back_rabbet_w - pocket_w)
        cur_r = 0.7 - t * 0.1
        hole = _rounded_rect(cur_w, cur_w, cur_r, cx=0.0, cy=0.0)
        add_slab(outer.difference(unary_union([hole, slot_wide])), z_rb, round(z_rb + LAYER_H, 2))
        z_rb = round(z_rb + LAYER_H, 2)

    # 3. Z = 2.6 .. 2.8: pocket + nail-head undercut slot_wide
    add_slab(outer.difference(unary_union([pocket, slot_wide])), 2.6, 2.8)

    # 4. Z = 2.8 .. 3.8 (5 layers x 0.20): support-free stepped 45-deg closure of slot_wide over pocket
    z_kh = 2.8
    slot_wide_mid = y_slot_c + 0.1
    for step_idx in range(5):
        half_y = 1.6 - (step_idx + 1) * 0.32
        if half_y > 0.25:
            slot_step = box(-8.0, slot_wide_mid - half_y, 8.0, slot_wide_mid + half_y)
            cut = unary_union([pocket, slot_step])
        else:
            cut = pocket
        add_slab(outer.difference(cut), z_kh, round(z_kh + LAYER_H, 2))
        z_kh = round(z_kh + LAYER_H, 2)

    # 5. Z = 3.8 .. 5.2: corner glue micro-well band
    add_slab(outer.difference(pocket_with_wells), 3.8, 5.2)

    # 6. Z = 5.2 .. 6.6: clean drop-in pocket walls
    add_slab(outer.difference(pocket), 5.2, POCKET_STOP_Z_MM)

    # 7. Z = 6.6 .. 9.0 (12 layers x 0.20): support-free 45-deg transition from pocket_w to w_win
    n_chamfer = int(round((CHAMFER_TOP_Z_MM - POCKET_STOP_Z_MM) / LAYER_H))
    z_c = POCKET_STOP_Z_MM
    for i in range(n_chamfer):
        t = (i + 1) / n_chamfer
        cur_w = pocket_w - t * (pocket_w - w_win)
        cur_r = 0.6 - t * 0.3
        hole = _rounded_rect(cur_w, cur_w, cur_r, cx=0.0, cy=0.0)
        add_slab(outer.difference(hole), z_c, round(z_c + LAYER_H, 2))
        z_c = round(z_c + LAYER_H, 2)

    # 8. Z = 9.0 .. 18.0: front shadowbox walls
    add_slab(outer.difference(front_opening), CHAMFER_TOP_Z_MM, FRAME_DEPTH_MM)

    return trimesh.util.concatenate(slabs)


def _build_frame_backplate(map_window_mm: float, flange_thickness_mm: float) -> trimesh.Trimesh:
    """Build flush rear backplate with 0.40 mm elephant-foot chamfer and 4 internal tile spacer pads."""
    bp_w = _backplate_width_mm(map_window_mm)
    bp_poly = _rounded_rect(bp_w, bp_w, 0.6, cx=0.0, cy=0.0)

    slabs: List[trimesh.Trimesh] = _extrude_beveled_plate(bp_poly, 1.4)

    pad_top = round(POCKET_STOP_Z_MM - flange_thickness_mm - 0.2, 2)
    if pad_top > 1.4 + 1e-4:
        offset = map_window_mm * 0.42
        pads = unary_union(
            [
                Point(sx * offset, sy * offset).buffer(3.0, quad_segs=20)
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ]
        )
        m_pads = extrude_shapely(pads, 1.4, pad_top)
        if m_pads is not None:
            slabs.append(m_pads)

    return trimesh.util.concatenate(slabs)


def _build_frame_text(req: GenerateRequest, map_window_mm: float) -> Optional[trimesh.Trimesh]:
    """Build crisp embossed bezel text + architectural rule at Z = 18.0 .. 18.8 mm."""
    _, top_b, bottom_b, w_out, _, _ = _frame_dims(map_window_mm, req.frame_style)
    max_w = w_out - 14.0
    sub_font = resolve_subtitle_font(req.font_key, req.subtitle_font_key)
    text_polys: List[Any] = []

    if req.frame_style == FrameStyle.GALLERY_MINIMAL:
        top_poly = render_text_polygons(
            req.top_text,
            req.font_key,
            max_width_mm=max_w,
            target_height_mm=6.4,
            stroke_boost_mm=0.05,
            max_height_mm=8.4,
        )
        if top_poly is not None:
            y_top = -(map_window_mm * 0.5) - 8.6
            text_polys.append(shapely_translate(top_poly, xoff=0.0, yoff=y_top))

        bot_poly = render_text_polygons(
            req.bottom_text,
            sub_font,
            max_width_mm=max_w,
            target_height_mm=4.5,
            stroke_boost_mm=0.06,
            max_height_mm=6.2,
        )
        if bot_poly is not None:
            y_bot = -(map_window_mm * 0.5) - 17.6
            text_polys.append(shapely_translate(bot_poly, xoff=0.0, yoff=y_bot))

        if top_poly is not None and bot_poly is not None:
            y_div = -(map_window_mm * 0.5) - 13.5
            rule = box(-14.0, y_div - 0.42, 14.0, y_div + 0.42)
            text_polys.append(rule)
    else:
        top_poly = render_text_polygons(
            req.top_text,
            req.font_key,
            max_width_mm=max_w,
            target_height_mm=6.6,
            stroke_boost_mm=0.05,
            max_height_mm=9.4,
        )
        if top_poly is not None:
            y_top = (map_window_mm * 0.5) + (top_b * 0.5)
            text_polys.append(shapely_translate(top_poly, xoff=0.0, yoff=y_top))

        bot_poly = render_text_polygons(
            req.bottom_text,
            sub_font,
            max_width_mm=max_w,
            target_height_mm=5.2,
            stroke_boost_mm=0.06,
            max_height_mm=8.2,
        )
        if bot_poly is not None:
            y_bot = -(map_window_mm * 0.5) - (bottom_b * 0.5)
            text_polys.append(shapely_translate(bot_poly, xoff=0.0, yoff=y_bot))

    if not text_polys:
        return None
    merged = unary_union(text_polys)
    return extrude_shapely(merged, FRAME_DEPTH_MM, FRAME_DEPTH_MM + TEXT_HEIGHT_MM)


def _water_wave_pattern(water_geom: Any, half_span: float) -> Optional[Any]:
    """Generate clean +45-deg diagonal ripple ribs inside water areas."""
    if water_geom is None or water_geom.is_empty:
        return None
    inner_water = water_geom.buffer(-0.25)
    if inner_water.is_empty:
        return None
    diag = half_span * 1.6
    spacing = 2.6
    rib_half_w = 0.38
    lines = []
    x = -diag
    while x <= diag:
        lines.append(LineString([(x, -diag), (x, diag)]))
        x += spacing
    grid = unary_union(lines).buffer(rib_half_w, cap_style="flat")
    grid_rot = shapely_rotate(grid, 45.0, origin=(0.0, 0.0))
    ribs = grid_rot.intersection(inner_water)
    return _clean_poly_geom(ribs, min_area=0.08)


def _park_texture_pattern(
    parks_geom: Any, woods_geom: Any, half_span: float
) -> Optional[Any]:
    """Generate crisp -45-deg architectural botanical hatch ribs inside woods (or parks if no woods)."""
    if woods_geom is not None and not woods_geom.is_empty:
        target = woods_geom.buffer(-0.20)
        spacing = 3.4
        rib_half_w = 0.325  # 0.65 mm wide for 0.4 mm nozzle
    elif parks_geom is not None and not parks_geom.is_empty:
        target = parks_geom.buffer(-0.20)
        spacing = 4.5
        rib_half_w = 0.275  # 0.55 mm wide
    else:
        return None

    if target.is_empty:
        return None

    diag = half_span * 1.6
    lines = []
    x = -diag
    while x <= diag:
        lines.append(LineString([(x, -diag), (x, diag)]))
        x += spacing
    grid = unary_union(lines).buffer(rib_half_w, cap_style="flat")
    grid_rot = shapely_rotate(grid, -45.0, origin=(0.0, 0.0))
    ribs = grid_rot.intersection(target)
    return _clean_poly_geom(ribs, min_area=0.08)


def _heart_polygon_2d(width_mm: float) -> Polygon:
    """Parametric smooth heart curve normalized to width_mm and centered around (0, 0)."""
    ts = np.linspace(0.0, 2.0 * math.pi, 160, endpoint=False)
    xs = 16.0 * np.power(np.sin(ts), 3)
    ys = (
        13.0 * np.cos(ts)
        - 5.0 * np.cos(2.0 * ts)
        - 2.0 * np.cos(3.0 * ts)
        - np.cos(4.0 * ts)
    )
    poly = Polygon(zip(xs.tolist(), ys.tolist()))
    minx, miny, maxx, maxy = poly.bounds
    cur_w = maxx - minx
    scale_f = width_mm / cur_w
    poly = shapely_scale(poly, xfact=scale_f, yfact=scale_f, origin=(0.0, 0.0))
    c = poly.centroid
    poly = shapely_translate(poly, xoff=-c.x, yoff=-c.y)
    return poly


def _crush_rib_cross_section(hx: float, hy: float) -> Polygon:
    """3-crush-rib peg profile: Dia 2.96 mm core + 3 radial ribs reaching r=1.61 mm (Dia 3.22 mm)."""
    core = Point(hx, hy).buffer(1.48, quad_segs=24)
    ribs = []
    for deg in (0.0, 120.0, 240.0):
        rad = math.radians(deg)
        tx = hx + 1.23 * math.cos(rad)
        ty = hy + 1.23 * math.sin(rad)
        ribs.append(LineString([(hx, hy), (tx, ty)]).buffer(0.38, quad_segs=8))
    return unary_union([core, *ribs])


def _build_marker_pin(marker_size_mm: float, marker_style: MarkerStyle) -> trimesh.Trimesh:
    """Build minimalist marker pin (Z = 0..4.0 mm) with elephant-foot entry chamfer & Dia 3.08 mm bore."""
    if marker_style == MarkerStyle.PIN_MINIMAL:
        base_shape = Point(0.0, 0.0).buffer(marker_size_mm * 0.44, quad_segs=36)
    else:
        base_shape = _heart_polygon_2d(marker_size_mm)

    slabs: List[trimesh.Trimesh] = []

    def add_slab(poly: Any, z0: float, z1: float) -> None:
        m = extrude_shapely(poly, z0, z1)
        if m is not None:
            slabs.append(m)

    # Z = 0.0 .. 0.2: bottom entry chamfer (Dia 3.50 mm) against first-layer squish
    add_slab(base_shape.difference(Point(0.0, 0.0).buffer(1.75, quad_segs=24)), 0.0, 0.2)

    # Z = 0.2 .. 2.6: precision Dia 3.08 mm press-fit bore
    add_slab(base_shape.difference(Point(0.0, 0.0).buffer(1.54, quad_segs=24)), 0.2, 2.6)

    # Z = 2.6 .. 3.4: 4 stepped 45-deg layers closing socket ceiling cleanly without supports
    z_cur = 2.6
    for r_hole in (1.22, 0.90, 0.58, 0.26):
        hole_p = Point(0.0, 0.0).buffer(r_hole, quad_segs=18)
        add_slab(base_shape.difference(hole_p), z_cur, round(z_cur + LAYER_H, 2))
        z_cur = round(z_cur + LAYER_H, 2)

    # Z = 3.4 .. 4.0: crisp 3-layer 45-deg edge bevel leaving a flat modern ironable top face
    for idx, ins in enumerate((0.20, 0.40, 0.60)):
        top_p = base_shape.buffer(-ins, join_style="round")
        if top_p.is_empty or top_p.area < 0.8:
            break
        if marker_style == MarkerStyle.PIN_MINIMAL and idx >= 1:
            r_outer_g = max(2.4, marker_size_mm * 0.22)
            r_inner_g = max(1.5, marker_size_mm * 0.14)
            ring = Point(0.0, 0.0).buffer(r_outer_g, quad_segs=28).difference(
                Point(0.0, 0.0).buffer(r_inner_g, quad_segs=24)
            )
            top_p = top_p.difference(ring)
        add_slab(top_p, z_cur, round(z_cur + LAYER_H, 2))
        z_cur = round(z_cur + LAYER_H, 2)

    return trimesh.util.concatenate(slabs)


def _assign_ams_slots(
    parts: List[BuiltPart],
    exclude_marker_from_3mf: bool,
    has_marker: bool,
) -> Tuple[int, str]:
    """Assign AMS Lite slots strictly in 1..4 per plate and compute spool count & Russian guidance."""
    printable_parts = [
        p for p in parts if not (exclude_marker_from_3mf and p.assembly == "heart")
    ]
    active_colors: Set[FilamentColor] = {p.filament_color for p in printable_parts}
    unique_spools = len(active_colors)

    if unique_spools <= 4:
        color_to_slot: Dict[FilamentColor, int] = {}
        used_slots: Set[int] = set()
        # First pass: honor base preferred slots in deterministic priority order
        priority_order = [
            FilamentColor.BLACK,
            FilamentColor.WHITE,
            FilamentColor.RED,
            FilamentColor.EMERALD,
            FilamentColor.BROWN,
        ]
        for col in priority_order:
            if col in active_colors:
                pref = _BASE_PREFERRED_SLOT[col]
                if pref not in used_slots:
                    color_to_slot[col] = pref
                    used_slots.add(pref)
        # Second pass: assign remaining active colors to free slots in 1..4
        free_slots = [s for s in (1, 2, 3, 4) if s not in used_slots]
        for col in priority_order:
            if col in active_colors and col not in color_to_slot:
                slot = free_slots.pop(0)
                color_to_slot[col] = slot
                used_slots.add(slot)

        for p in parts:
            if p.filament_color in color_to_slot:
                p.extruder_slot = color_to_slot[p.filament_color]
            else:
                # Excluded marker keeps its preferred slot in 1..4 for STL/preview reference
                p.extruder_slot = _BASE_PREFERRED_SLOT[p.filament_color]

        if exclude_marker_from_3mf and has_marker:
            ams_note = (
                f"AMS Lite ({unique_spools} цв.): помещается в 4 слота без перестановки катушек "
                "(метка исключена из .3MF)"
            )
        else:
            ams_note = (
                f"AMS Lite ({unique_spools} цв.): помещается в 4 слота без перестановки катушек"
            )
        return unique_spools, ams_note

    # 5 colors: Frame plate uses slot 4 for Brown (or frame's 4th color), Map plate uses slot 4 for Emerald
    for p in parts:
        p.extruder_slot = _BASE_PREFERRED_SLOT[p.filament_color]

    # Guard against same-plate collision if user chose both BROWN and EMERALD on the Frame plate
    frame_plate_parts = [p for p in printable_parts if p.assembly in ("frame", "backplate")]
    frame_colors_on_4 = {
        p.filament_color for p in frame_plate_parts if p.extruder_slot == 4
    }
    if len(frame_colors_on_4) > 1:
        used_on_frame = {p.extruder_slot for p in frame_plate_parts}
        free_frame = [s for s in (3, 1, 2) if s not in used_on_frame]
        if free_frame:
            alt_slot = free_frame[0]
            # Keep Frame_Body on slot 4, move second color (Frame_Text) to alt_slot
            body_col = frame_plate_parts[0].filament_color
            for p in frame_plate_parts:
                if p.filament_color != body_col and p.extruder_slot == 4:
                    p.extruder_slot = alt_slot

    ams_note = (
        "AMS Lite (5 цветов): Пластина 1 (Рамка) — слот 4 Коричневый; "
        "перед Пластиной 2 (Карта) переставьте в слот 4 Изумрудный (или скройте метку из .3MF)"
    )
    return unique_spools, ams_note


def build_all_meshes(req: GenerateRequest, map_2d: ProcessedMap2D) -> BuildBundle:
    """Construct all printable watertight meshes, preview offsets, AMS slots, and print estimates."""
    is_emerald_mode = req.map_mode in (MapMode.EMERALD_RIVERS, MapMode.EMERALD_PARKS)
    flange_thickness = 2.2 if is_emerald_mode else 2.0
    relief_base_z = 2.2 if is_emerald_mode else 2.0
    map_tile_mm = req.map_window_mm + FLANGE_WIDTH_MM * 2.0
    backplate_mm = _backplate_width_mm(req.map_window_mm)
    _, _, _, w_out, h_out, cy_frame = _frame_dims(req.map_window_mm, req.frame_style)

    parts: List[BuiltPart] = []

    def add_part(
        name: str,
        display_name: str,
        mesh: trimesh.Trimesh,
        fcolor: FilamentColor,
        assembly: str,
        infill_factor: float,
        preview_offset: Tuple[float, float, float],
    ) -> None:
        fname, fhex = FILAMENT_META[fcolor]
        parts.append(
            BuiltPart(
                name=name,
                display_name=display_name,
                mesh=mesh,
                color_hex=fhex,
                filament_name=fname,
                filament_color=fcolor,
                extruder_slot=_BASE_PREFERRED_SLOT[fcolor],
                assembly=assembly,
                infill_density_factor=infill_factor,
                preview_offset=preview_offset,
            )
        )

    # 1. Shadowbox Frame Body
    frame_mesh = _build_frame_body(req.map_window_mm, req.frame_style)
    add_part(
        name="Frame_Body",
        display_name="Рамка-короб",
        mesh=frame_mesh,
        fcolor=req.frame_color,
        assembly="frame",
        infill_factor=0.34,
        preview_offset=(0.0, 0.0, 0.0),
    )

    # 2. Frame Text
    text_mesh = _build_frame_text(req, req.map_window_mm)
    if text_mesh is not None:
        add_part(
            name="Frame_Text",
            display_name="Надпись на рамке",
            mesh=text_mesh,
            fcolor=req.text_color,
            assembly="frame",
            infill_factor=0.95,
            preview_offset=(0.0, 0.0, 0.0),
        )

    # 3. Flush Rear Frame Backplate
    if req.include_backplate:
        bp_mesh = _build_frame_backplate(req.map_window_mm, flange_thickness)
        add_part(
            name="Frame_Backplate",
            display_name="Задняя крышка",
            mesh=bp_mesh,
            fcolor=req.frame_color,
            assembly="backplate",
            infill_factor=0.85,
            preview_offset=(0.0, 0.0, 0.0),
        )

    # 4. Precompute Relief Footprints BEFORE building Map_Land_Mask / Map_Base
    ped_poly = None
    if map_2d.heart_xy_mm is not None:
        hx, hy = map_2d.heart_xy_mm
        ped_poly = Point(hx, hy).buffer(2.7, quad_segs=20)

    buildings_union = (
        unary_union([poly for poly, _ in map_2d.buildings])
        if map_2d.buildings
        else None
    )
    road_parts = [g for g in (map_2d.roads, map_2d.bridges) if g is not None]
    roads_all_raw = unary_union(road_parts) if road_parts else None

    relief_footprints = [
        g for g in (roads_all_raw, buildings_union, ped_poly) if g is not None and not g.is_empty
    ]

    # Hidden dark supports under white alleys/buildings/pedestal sitting inside emerald/recessed parks
    park_supports = None
    if map_2d.parks is not None and relief_footprints:
        ps_raw = unary_union(relief_footprints).buffer(-0.04).intersection(map_2d.parks)
        park_supports = _clean_poly_geom(ps_raw, min_area=0.05, simplify_tol=0.05)

    # Bridge decks & marker pedestal support over water so nothing prints floating in air
    water_supports_list: List[Any] = []
    if map_2d.bridges is not None and map_2d.water is not None:
        bd = _clean_poly_geom(
            map_2d.bridges.buffer(0.22).intersection(map_2d.water), min_area=0.05, simplify_tol=0.05
        )
        if bd is not None:
            water_supports_list.append(bd)
    if ped_poly is not None and map_2d.water is not None:
        pw = _clean_poly_geom(
            ped_poly.buffer(-0.04).intersection(map_2d.water), min_area=0.05, simplify_tol=0.05
        )
        if pw is not None:
            water_supports_list.append(pw)
    bridge_deck = unary_union(water_supports_list) if water_supports_list else None

    tile_poly = _rounded_rect(map_tile_mm, map_tile_mm, 0.6)
    half_win = req.map_window_mm * 0.5
    water_ribs = _water_wave_pattern(map_2d.water, half_win)
    if water_ribs is not None and bridge_deck is not None:
        water_ribs = _clean_poly_geom(
            water_ribs.difference(bridge_deck), min_area=0.06, simplify_tol=0.04
        )

    park_ribs = _park_texture_pattern(map_2d.parks, map_2d.woods, half_win)
    if park_ribs is not None and park_supports is not None:
        park_ribs = _clean_poly_geom(
            park_ribs.difference(park_supports), min_area=0.06, simplify_tol=0.04
        )

    map_preview_z = round(POCKET_STOP_Z_MM - flange_thickness, 2)  # seats flush at Z=6.6

    # 5. Map Tile Base / Land Mask per MapMode
    if req.map_mode == MapMode.EMERALD_RIVERS:
        land_outer = (
            _clean_poly_geom(tile_poly.difference(map_2d.water), min_area=0.05, simplify_tol=0.04)
            if map_2d.water is not None
            else tile_poly
        )

        # Emerald Water Base: 0.0..1.0 beveled plate + 1.0..1.4 (land backing + bridge backing + water ribs)
        # Disjoint pieces extruded cleanly avoid 2D pinch vertices and eliminate any air gap under Z=1.4!
        wb_slabs: List[trimesh.Trimesh] = _extrude_beveled_plate(tile_poly, 1.0)
        for geom_part in (land_outer, bridge_deck, water_ribs):
            if geom_part is not None:
                m_part = extrude_shapely(geom_part, 1.0, 1.4)
                if m_part is not None:
                    wb_slabs.append(m_part)
        wb_mesh = trimesh.util.concatenate(wb_slabs)
        add_part(
            name="Map_Water_Base",
            display_name="Подложка воды (Изумруд)",
            mesh=wb_mesh,
            fcolor=FilamentColor.EMERALD,
            assembly="map",
            infill_factor=0.88,
            preview_offset=(0.0, 0.0, map_preview_z),
        )

        # Black Land Mask: 1.4..2.2
        lm_slabs: List[trimesh.Trimesh] = []
        for geom_part in (land_outer, bridge_deck):
            if geom_part is not None:
                m_part = extrude_shapely(geom_part, 1.4, 2.2)
                if m_part is not None:
                    lm_slabs.append(m_part)
        if lm_slabs:
            lm_mesh = trimesh.util.concatenate(lm_slabs)
            add_part(
                name="Map_Land_Mask",
                display_name="Суша и мосты (Чёрный)",
                mesh=lm_mesh,
                fcolor=FilamentColor.BLACK,
                assembly="map",
                infill_factor=0.92,
                preview_offset=(0.0, 0.0, map_preview_z),
            )

    elif req.map_mode == MapMode.EMERALD_PARKS:
        # Disjoint urban area (outside parks) + park_supports (inside parks)
        urban_outer = (
            _clean_poly_geom(tile_poly.difference(map_2d.parks), min_area=0.05, simplify_tol=0.04)
            if map_2d.parks is not None
            else tile_poly
        )

        # Emerald Park Base: 0.0..1.0 beveled plate + 1.0..1.4 (urban backing + park_supports backing + botanical ribs)
        pb_slabs: List[trimesh.Trimesh] = _extrude_beveled_plate(tile_poly, 1.0)
        for geom_part in (urban_outer, park_supports, park_ribs):
            if geom_part is not None:
                m_part = extrude_shapely(geom_part, 1.0, 1.4)
                if m_part is not None:
                    pb_slabs.append(m_part)
        pb_mesh = trimesh.util.concatenate(pb_slabs)
        add_part(
            name="Map_Park_Base",
            display_name="Подложка парков (Изумруд)",
            mesh=pb_mesh,
            fcolor=FilamentColor.EMERALD,
            assembly="map",
            infill_factor=0.88,
            preview_offset=(0.0, 0.0, map_preview_z),
        )

        # Black Land Mask: urban ground + park_supports 1.4..2.2 + dark mirror water 1.4..1.8 & waves 1.8..2.0
        lm_slabs: List[trimesh.Trimesh] = []
        if map_2d.water is not None:
            urban_dry_clean = (
                _clean_poly_geom(
                    urban_outer.difference(map_2d.water), min_area=0.05, simplify_tol=0.04
                )
                if urban_outer is not None
                else None
            )
            for geom_part in (urban_dry_clean, park_supports, bridge_deck):
                if geom_part is not None:
                    m_part = extrude_shapely(geom_part, 1.4, 2.2)
                    if m_part is not None:
                        lm_slabs.append(m_part)

            water_net = (
                map_2d.water.difference(bridge_deck) if bridge_deck is not None else map_2d.water
            )
            water_net_clean = _clean_poly_geom(water_net, min_area=0.05, simplify_tol=0.04)
            if water_net_clean is not None:
                m_wn = extrude_shapely(water_net_clean, 1.4, 1.8)
                if m_wn is not None:
                    lm_slabs.append(m_wn)
            if water_ribs is not None:
                m_wr = extrude_shapely(water_ribs, 1.8, 2.0)
                if m_wr is not None:
                    lm_slabs.append(m_wr)
        else:
            for geom_part in (urban_outer, park_supports):
                if geom_part is not None:
                    m_part = extrude_shapely(geom_part, 1.4, 2.2)
                    if m_part is not None:
                        lm_slabs.append(m_part)

        if lm_slabs:
            lm_mesh = trimesh.util.concatenate(lm_slabs)
            add_part(
                name="Map_Land_Mask",
                display_name="Город и водоёмы (Чёрный)",
                mesh=lm_mesh,
                fcolor=FilamentColor.BLACK,
                assembly="map",
                infill_factor=0.92,
                preview_offset=(0.0, 0.0, map_preview_z),
            )

    else:
        # CLASSIC_BW: 2-color Map Base (Black) with recessed water waves + recessed textured parks
        base_slabs: List[trimesh.Trimesh] = []
        if map_2d.water is not None or map_2d.parks is not None:
            base_slabs.extend(_extrude_beveled_plate(tile_poly, 1.2))
            urban_land = tile_poly
            if map_2d.water is not None:
                urban_land = urban_land.difference(map_2d.water)
            if map_2d.parks is not None:
                urban_land = urban_land.difference(map_2d.parks)
            urban_clean = _clean_poly_geom(urban_land, min_area=0.05, simplify_tol=0.04)
            for geom_part in (urban_clean, bridge_deck, park_supports):
                if geom_part is not None:
                    m_part = extrude_shapely(geom_part, 1.2, 2.0)
                    if m_part is not None:
                        base_slabs.append(m_part)

            if water_ribs is not None:
                m_ribs = extrude_shapely(water_ribs, 1.2, 1.6)
                if m_ribs is not None:
                    base_slabs.append(m_ribs)

            if map_2d.parks is not None:
                parks_net = (
                    map_2d.parks.difference(park_supports)
                    if park_supports is not None
                    else map_2d.parks
                )
                parks_net_clean = _clean_poly_geom(parks_net, min_area=0.05, simplify_tol=0.04)
                if parks_net_clean is not None:
                    m_pk = extrude_shapely(parks_net_clean, 1.2, 1.5)
                    if m_pk is not None:
                        base_slabs.append(m_pk)
                if park_ribs is not None:
                    m_pr = extrude_shapely(park_ribs, 1.5, 1.7)
                    if m_pr is not None:
                        base_slabs.append(m_pr)
        else:
            base_slabs.extend(_extrude_beveled_plate(tile_poly, 2.0))

        base_mesh = trimesh.util.concatenate(base_slabs)
        add_part(
            name="Map_Base",
            display_name="Подложка карты",
            mesh=base_mesh,
            fcolor=FilamentColor.BLACK,
            assembly="map",
            infill_factor=0.88,
            preview_offset=(0.0, 0.0, map_preview_z),
        )

    # 6. Map Relief (White: Buildings + Roads/Alleys + Marker Pedestal & Crush-Rib Peg)
    relief_meshes: List[trimesh.Trimesh] = []
    occupied_union = None
    pedestal_top_z = relief_base_z + 3.2
    peg_mesh: Optional[trimesh.Trimesh] = None

    if map_2d.heart_xy_mm is not None and ped_poly is not None:
        hx, hy = map_2d.heart_xy_mm
        max_under_h = 3.2
        for b_poly, b_h in map_2d.buildings:
            if b_poly.intersects(ped_poly):
                max_under_h = max(max_under_h, b_h + 0.6)
        max_under_h = min(max_under_h, 7.2)
        pedestal_top_z = round(relief_base_z + max_under_h, 2)
        m_ped = extrude_shapely(ped_poly, relief_base_z, pedestal_top_z)
        if m_ped is not None:
            relief_meshes.append(m_ped)
            occupied_union = ped_poly

        # Crush-rib peg rising 2.8 mm above pedestal_top_z
        peg_slabs = []
        rib_prof = _crush_rib_cross_section(hx, hy)
        p1 = extrude_shapely(rib_prof, pedestal_top_z, pedestal_top_z + 2.2)
        p2 = extrude_shapely(
            Point(hx, hy).buffer(1.42, quad_segs=18), pedestal_top_z + 2.2, pedestal_top_z + 2.4
        )
        p3 = extrude_shapely(
            Point(hx, hy).buffer(1.26, quad_segs=16), pedestal_top_z + 2.4, pedestal_top_z + 2.6
        )
        p4 = extrude_shapely(
            Point(hx, hy).buffer(1.08, quad_segs=16), pedestal_top_z + 2.6, pedestal_top_z + 2.8
        )
        for p in (p1, p2, p3, p4):
            if p is not None:
                peg_slabs.append(p)
        if peg_slabs:
            peg_mesh = trimesh.util.concatenate(peg_slabs)

    # Group buildings by quantized relief height (descending)
    buckets: Dict[float, List[Any]] = {}
    for poly, h_mm in map_2d.buildings:
        top_z = round(relief_base_z + h_mm, 2)
        buckets.setdefault(top_z, []).append(poly)

    for top_z in sorted(buckets.keys(), reverse=True):
        grp = unary_union(buckets[top_z])
        if occupied_union is not None:
            grp = grp.difference(occupied_union)
        if grp.is_empty:
            continue
        m_b = extrude_shapely(grp, relief_base_z, top_z)
        if m_b is not None:
            relief_meshes.append(m_b)
            occupied_union = grp if occupied_union is None else unary_union([occupied_union, grp])

    # Roads, Alleys & Bridges at relief_base_z .. relief_base_z + 0.80 mm (4 crisp white layers)
    if roads_all_raw is not None:
        roads_net = (
            roads_all_raw.difference(occupied_union) if occupied_union is not None else roads_all_raw
        )
        if not roads_net.is_empty:
            m_r = extrude_shapely(roads_net, relief_base_z, round(relief_base_z + 0.80, 2))
            if m_r is not None:
                relief_meshes.append(m_r)

    if peg_mesh is not None:
        relief_meshes.append(peg_mesh)

    if relief_meshes:
        relief_mesh = trimesh.util.concatenate(relief_meshes)
        add_part(
            name="Map_Relief",
            display_name="Улицы и здания (Белый)",
            mesh=relief_mesh,
            fcolor=FilamentColor.WHITE,
            assembly="map",
            infill_factor=0.68,
            preview_offset=(0.0, 0.0, map_preview_z),
        )

    # 7. Marker Pin (Heart or Minimal Pin)
    has_marker = map_2d.heart_xy_mm is not None
    if has_marker and map_2d.heart_xy_mm is not None:
        hx, hy = map_2d.heart_xy_mm
        heart_mesh = _build_marker_pin(req.heart_size_mm, req.marker_style)
        marker_label = (
            "Метка-пин" if req.marker_style == MarkerStyle.PIN_MINIMAL else "Сердечко-пин"
        )
        add_part(
            name="Heart_Pin",
            display_name=marker_label,
            mesh=heart_mesh,
            fcolor=req.marker_color,
            assembly="heart",
            infill_factor=0.85,
            preview_offset=(hx, hy, round(map_preview_z + pedestal_top_z, 2)),
        )

    # 8. Smart AMS Lite 4-slot assignment (strictly 1..4)
    unique_spools_count, ams_note = _assign_ams_slots(
        parts,
        exclude_marker_from_3mf=req.exclude_marker_from_3mf,
        has_marker=has_marker,
    )

    # 9. Realistic filament usage & cost estimates (PLA density 1.24 g/cm3, 1300 RUB/kg)
    total_weight_g = 0.0
    summaries: List[PartSummary] = []
    for part in parts:
        vol_cm3 = abs(float(part.mesh.volume)) / 1000.0
        w_g = round(vol_cm3 * 1.24 * part.infill_density_factor, 1)
        total_weight_g += w_g
        summaries.append(
            PartSummary(
                name=part.name,
                display_name=part.display_name,
                color_hex=part.color_hex,
                filament_name=part.filament_name,
                extruder_slot=part.extruder_slot,
                weight_g=w_g,
                faces=int(len(part.mesh.faces)),
            )
        )

    frame_swaps = 1 if (text_mesh is not None and req.text_color != req.frame_color) else 0
    map_swaps = 2 if is_emerald_mode else 1
    ams_swaps = frame_swaps + map_swaps
    purge_g = round(ams_swaps * 0.55, 1)
    total_weight_g = round(total_weight_g + purge_g, 1)
    estimated_cost_rub = round(total_weight_g * 1.30, 0)
    estimated_time_min = int(round(total_weight_g * 1.15 + 15 + ams_swaps * 2))

    return BuildBundle(
        parts=parts,
        frame_outer_width_mm=round(w_out, 2),
        frame_outer_height_mm=round(h_out, 2),
        frame_depth_mm=FRAME_DEPTH_MM,
        frame_cy_mm=round(cy_frame, 2),
        map_tile_mm=round(map_tile_mm, 2),
        backplate_mm=backplate_mm,
        ams_swaps=ams_swaps,
        unique_spools_count=unique_spools_count,
        ams_note=ams_note,
        estimated_weight_g=total_weight_g,
        estimated_cost_rub=estimated_cost_rub,
        estimated_time_min=estimated_time_min,
        part_summaries=summaries,
    )
