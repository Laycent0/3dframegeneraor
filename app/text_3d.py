"""3D text polygon generator using Pillow (BytesIO font loading) and ContourPy."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import contourpy
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.affinity import scale as shapely_scale
from shapely.affinity import translate as shapely_translate
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from .models import FontKey

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_FONTS_DIR = BASE_DIR / "assets" / "fonts"
WIN_FONTS_DIR = Path(r"C:\Windows\Fonts")

SCRIPT_FONTS: Set[FontKey] = {
    FontKey.PACIFICO,
    FontKey.CAVEAT,
    FontKey.ROMANTIC,
}

_MONO_PAIR_TRIGGERS: Set[FontKey] = {
    FontKey.PACIFICO,
    FontKey.CAVEAT,
    FontKey.ROMANTIC,
    FontKey.RUSSO,
    FontKey.OSWALD,
}

FONT_CANDIDATES: Dict[FontKey, List[Path]] = {
    FontKey.MODERN: [
        ASSETS_FONTS_DIR / "Montserrat-Bold.ttf",
        WIN_FONTS_DIR / "bahnschrift.ttf",
        WIN_FONTS_DIR / "segoeuib.ttf",
        WIN_FONTS_DIR / "arialbd.ttf",
    ],
    FontKey.OSWALD: [
        ASSETS_FONTS_DIR / "Oswald-Bold.ttf",
        ASSETS_FONTS_DIR / "Montserrat-Bold.ttf",
        WIN_FONTS_DIR / "arialbd.ttf",
    ],
    FontKey.CLASSIC: [
        ASSETS_FONTS_DIR / "PTSerif-Bold.ttf",
        WIN_FONTS_DIR / "georgiab.ttf",
        WIN_FONTS_DIR / "timesbd.ttf",
        ASSETS_FONTS_DIR / "Montserrat-Bold.ttf",
        WIN_FONTS_DIR / "arialbd.ttf",
    ],
    FontKey.COMFORTAA: [
        ASSETS_FONTS_DIR / "Comfortaa-Bold.ttf",
        ASSETS_FONTS_DIR / "Montserrat-Bold.ttf",
        WIN_FONTS_DIR / "segoeuib.ttf",
        WIN_FONTS_DIR / "arialbd.ttf",
    ],
    FontKey.RUSSO: [
        ASSETS_FONTS_DIR / "RussoOne-Regular.ttf",
        ASSETS_FONTS_DIR / "Montserrat-Bold.ttf",
        WIN_FONTS_DIR / "arialbd.ttf",
    ],
    FontKey.MONO: [
        ASSETS_FONTS_DIR / "JetBrainsMono-Bold.ttf",
        WIN_FONTS_DIR / "consolab.ttf",
        WIN_FONTS_DIR / "courbd.ttf",
        WIN_FONTS_DIR / "arialbd.ttf",
    ],
    FontKey.PACIFICO: [
        ASSETS_FONTS_DIR / "Pacifico-Regular.ttf",
        ASSETS_FONTS_DIR / "Lobster-Regular.ttf",
        WIN_FONTS_DIR / "segoesc.ttf",
        WIN_FONTS_DIR / "georgiab.ttf",
    ],
    FontKey.CAVEAT: [
        ASSETS_FONTS_DIR / "Caveat-Bold.ttf",
        ASSETS_FONTS_DIR / "Pacifico-Regular.ttf",
        WIN_FONTS_DIR / "segoesc.ttf",
        WIN_FONTS_DIR / "georgiab.ttf",
    ],
    FontKey.ROMANTIC: [
        ASSETS_FONTS_DIR / "Lobster-Regular.ttf",
        WIN_FONTS_DIR / "segoesc.ttf",
        WIN_FONTS_DIR / "segoeprb.ttf",
        WIN_FONTS_DIR / "georgiab.ttf",
    ],
}

_FONT_BYTES_CACHE: Dict[str, bytes] = {}


def resolve_font_path(font_key: FontKey) -> Optional[Path]:
    """Return the resolved TTF font Path for the given FontKey with Windows fallbacks."""
    candidates = FONT_CANDIDATES.get(font_key, FONT_CANDIDATES[FontKey.MODERN])
    for p in candidates:
        if p.exists():
            return p
    fallback = WIN_FONTS_DIR / "arialbd.ttf"
    if fallback.exists():
        return fallback
    return None


def resolve_subtitle_font(font_key: FontKey, subtitle_font_key: Optional[FontKey]) -> FontKey:
    """Resolve paired subtitle font: expressive/script titles pair with crisp monospace coordinates."""
    if subtitle_font_key is not None:
        return subtitle_font_key
    if font_key in _MONO_PAIR_TRIGGERS:
        return FontKey.MONO
    return font_key


def _load_font(font_key: FontKey, size_px: int) -> ImageFont.FreeTypeFont:
    font_path = resolve_font_path(font_key)
    if font_path is not None:
        key = str(font_path)
        data = _FONT_BYTES_CACHE.get(key)
        if data is None:
            # Always read bytes via Path.read_bytes() -> io.BytesIO to avoid Cyrillic path issues in C libs
            data = font_path.read_bytes()
            _FONT_BYTES_CACHE[key] = data
        return ImageFont.truetype(io.BytesIO(data), size=size_px)
    return ImageFont.load_default()


def _extract_polys(geom: Any) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-4 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if g.area > 1e-4]
    if isinstance(geom, GeometryCollection):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polys(g))
        return out
    return []


def render_text_polygons(
    text: str,
    font_key: FontKey,
    max_width_mm: float,
    target_height_mm: float,
    stroke_boost_mm: float = 0.06,
    px_per_mm: float = 42.0,
    max_height_mm: Optional[float] = None,
) -> Optional[Any]:
    """Render a UTF-8 (Cyrillic/Latin) text string into clean 2D Shapely polygons centered at (0, 0).

    Returns a Polygon/MultiPolygon sized in millimeters, preserving inner glyph holes.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return None

    eff_target_h = target_height_mm
    eff_stroke = stroke_boost_mm
    if font_key in SCRIPT_FONTS:
        eff_target_h = target_height_mm * 1.22
        if max_height_mm is not None:
            eff_target_h = min(eff_target_h, max_height_mm)
        eff_stroke = max(eff_stroke, 0.08)
    elif max_height_mm is not None:
        eff_target_h = min(eff_target_h, max_height_mm)

    # Render slightly larger than eff_target_h to capture crisp ascenders/descenders
    font_px = max(48, int(round(eff_target_h * px_per_mm * 1.15)))
    font = _load_font(font_key, font_px)

    # Measure text ink bounds safely
    probe = Image.new("L", (16, 16), 0)
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox((0, 0), cleaned, font=font)
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])

    pad = 24
    canvas_w = text_w + pad * 2
    canvas_h = text_h + pad * 2
    img = Image.new("L", (canvas_w, canvas_h), 0)
    draw = ImageDraw.Draw(img)
    draw.text((pad - bbox[0], pad - bbox[1]), cleaned, fill=255, font=font)

    # Flip Y so image row 0 is bottom (Y-up in CAD/3D print space)
    arr = np.flipud(np.asarray(img, dtype=np.float32) / 255.0)
    # Pad with zero border so contours close cleanly inside image domain
    arr = np.pad(arr, pad_width=2, mode="constant", constant_values=0.0)

    cg = contourpy.contour_generator(z=arr, fill_type=contourpy.FillType.OuterOffset)
    points_list, offsets_list = cg.filled(0.48, 2.0)

    inv_scale = 1.0 / px_per_mm
    polys: List[Polygon] = []
    for pts, offs in zip(points_list, offsets_list):
        if len(offs) < 2:
            continue
        ext_pts = pts[offs[0] : offs[1]] * inv_scale
        if len(ext_pts) < 4:
            continue
        holes = []
        for k in range(1, len(offs) - 1):
            h_pts = pts[offs[k] : offs[k + 1]] * inv_scale
            if len(h_pts) >= 4:
                holes.append(h_pts)
        p = Polygon(ext_pts, holes)
        if not p.is_valid:
            p = make_valid(p)
        polys.extend(_extract_polys(p))

    if not polys:
        return None

    merged = unary_union(polys)
    if not merged.is_valid:
        merged = make_valid(merged)

    minx, miny, maxx, maxy = merged.bounds
    cur_w = maxx - minx
    cur_h = maxy - miny
    if cur_w <= 1e-4 or cur_h <= 1e-4:
        return None

    # Center at origin (0, 0)
    cx = (minx + maxx) * 0.5
    cy = (miny + maxy) * 0.5
    merged = shapely_translate(merged, xoff=-cx, yoff=-cy)

    # Fit within eff_target_h AND max_width_mm while keeping aspect ratio
    scale_h = eff_target_h / cur_h
    scale_w = max_width_mm / cur_w
    fit_scale = min(scale_h, scale_w)
    if abs(fit_scale - 1.0) > 1e-3:
        merged = shapely_scale(merged, xfact=fit_scale, yfact=fit_scale, origin=(0.0, 0.0))

    # Light stroke thickening so thin strokes survive 0.4 mm FDM nozzle slicing
    if eff_stroke > 0:
        thickened = merged.buffer(eff_stroke, join_style="round", cap_style="round")
        # Re-clamp width/height if stroke boost pushed slightly past bezel limits
        b2 = thickened.bounds
        w2 = b2[2] - b2[0]
        h2 = b2[3] - b2[1]
        clamp_scale = 1.0
        if w2 > max_width_mm:
            clamp_scale = min(clamp_scale, max_width_mm / w2)
        if max_height_mm is not None and h2 > max_height_mm:
            clamp_scale = min(clamp_scale, max_height_mm / h2)
        if clamp_scale < 1.0:
            thickened = shapely_scale(thickened, xfact=clamp_scale, yfact=clamp_scale, origin=(0.0, 0.0))
        merged = thickened

    merged = merged.simplify(0.025, preserve_topology=True)
    if not merged.is_valid:
        merged = make_valid(merged)

    final_polys = _extract_polys(merged)
    if not final_polys:
        return None
    return final_polys[0] if len(final_polys) == 1 else MultiPolygon(final_polys)
