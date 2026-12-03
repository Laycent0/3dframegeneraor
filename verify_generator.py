"""Comprehensive automated QA & 3D-printing verification suite for MapFrame 3D Studio v3."""

from __future__ import annotations

import io
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Iterable, List, Set

import numpy as np
import trimesh
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.export_3mf import build_3mf_bytes, build_preview_glb_bytes, build_stl_zip_bytes
from app.geo_processor import process_map_region
from app.main import app
from app.mesh_builder import _build_frame_text, build_all_meshes
from app.models import (
    FilamentColor,
    FontKey,
    FrameStyle,
    GenerateRequest,
    MapMode,
    MarkerStyle,
)

ALL_9_FONTS: List[FontKey] = [
    FontKey.MODERN,
    FontKey.OSWALD,
    FontKey.CLASSIC,
    FontKey.COMFORTAA,
    FontKey.RUSSO,
    FontKey.MONO,
    FontKey.PACIFICO,
    FontKey.CAVEAT,
    FontKey.ROMANTIC,
]

ALL_5_COLORS: List[FilamentColor] = [
    FilamentColor.BLACK,
    FilamentColor.WHITE,
    FilamentColor.BROWN,
    FilamentColor.EMERALD,
    FilamentColor.RED,
]

VALID_AMS_SLOTS: Set[str] = {"1", "2", "3", "4"}


def check_mesh_validity(label: str, mesh: trimesh.Trimesh) -> None:
    assert mesh is not None, f"{label}: mesh is None"
    assert len(mesh.faces) > 0, f"{label}: empty faces"
    assert len(mesh.vertices) > 0, f"{label}: empty vertices"
    assert np.all(np.isfinite(mesh.vertices)), f"{label}: non-finite vertices"
    assert mesh.is_winding_consistent, f"{label}: winding inconsistent"
    assert mesh.is_watertight, f"{label}: NOT watertight"


def inspect_3mf_bytes(
    label: str,
    data: bytes,
    expected_present_names: Iterable[str] = (),
    expected_absent_names: Iterable[str] = (),
) -> List[str]:
    """Validate .3mf ZIP archive, XML integrity, extruder slots strictly in {'1','2','3','4'}, and part presence."""
    assert data[:2] == b"PK", f"{label}: invalid ZIP/3MF magic header {data[:4]!r}"
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        names = set(zf.namelist())
        required_files = {
            "[Content_Types].xml",
            "_rels/.rels",
            "3D/3dmodel.model",
            "Metadata/model_settings.config",
        }
        missing = required_files - names
        assert not missing, f"{label}: missing 3MF entries: {missing}"

        model_xml = zf.read("3D/3dmodel.model")
        config_xml = zf.read("Metadata/model_settings.config")

    model_root = ET.fromstring(model_xml)
    config_root = ET.fromstring(config_xml)

    # Collect object/part names from both model & config
    model_names = {
        elem.attrib.get("name", "")
        for elem in model_root.iter()
        if elem.attrib.get("name")
    }
    config_names = {
        elem.attrib.get("value", "")
        for elem in config_root.iter("metadata")
        if elem.attrib.get("key") == "name"
    }
    all_names = model_names | config_names

    for req_name in expected_present_names:
        assert req_name in all_names, f"{label}: expected '{req_name}' in 3MF, got {sorted(all_names)}"
    for abs_name in expected_absent_names:
        assert abs_name not in all_names, f"{label}: '{abs_name}' must NOT be in 3MF, found in {sorted(all_names)}"

    # Strict AMS Lite 4-slot validation: EVERY <metadata key="extruder"> must be in {"1","2","3","4"}
    extruder_values: List[str] = []
    for meta in config_root.iter("metadata"):
        if meta.attrib.get("key") == "extruder":
            val = meta.attrib.get("value", "")
            extruder_values.append(val)
            assert val in VALID_AMS_SLOTS, (
                f"{label}: ILLEGAL AMS Lite extruder slot {val!r} (must be in {sorted(VALID_AMS_SLOTS)})"
            )
    assert len(extruder_values) > 0, f"{label}: no <metadata key='extruder'> tags found in model_settings.config"
    return extruder_values


def test_1_backup_preservation() -> None:
    print("\n=== [1/6] Backup preservation check ===")
    parent_dir = ROOT.parent
    v1_mesh_builder = parent_dir / "map3d_generator_v1" / "app" / "mesh_builder.py"
    v1_launcher = parent_dir / "Запустить_Старый_Генератор_v1.bat"

    assert v1_mesh_builder.exists(), f"Missing v1 backup file: {v1_mesh_builder}"
    assert v1_mesh_builder.stat().st_size > 1000, f"v1 mesh_builder.py looks truncated: {v1_mesh_builder}"
    assert v1_launcher.exists(), f"Missing v1 launcher: {v1_launcher}"
    assert v1_launcher.stat().st_size > 20, f"v1 launcher looks empty: {v1_launcher}"
    print(f"  OK: {v1_mesh_builder} ({v1_mesh_builder.stat().st_size} bytes)")
    print(f"  OK: {v1_launcher} ({v1_launcher.stat().st_size} bytes)")


def test_2_gorky_park_emerald_parks():
    print("\n=== [2/6] Gorky Park (Moscow) emerald_parks + Frame & Backplate geometry ===")
    t0 = time.time()
    req_gallery = GenerateRequest(
        center_lat=55.7298,
        center_lon=37.6012,
        capture_size_m=800.0,
        rotation_deg=0.0,
        frame_style=FrameStyle.GALLERY_MINIMAL,
        marker_style=MarkerStyle.HEART_MODERN,
        map_window_mm=110.0,
        top_text="ПАРК ГОРЬКОГО",
        bottom_text='55°43\'47" N • 37°36\'04" E',
        font_key=FontKey.MODERN,
        map_mode=MapMode.EMERALD_PARKS,
        frame_color=FilamentColor.BLACK,
        text_color=FilamentColor.WHITE,
        marker_color=FilamentColor.RED,
        include_backplate=True,
    )
    map_2d = process_map_region(req_gallery)
    geo_dt = time.time() - t0
    print(
        f"  [GEO Gorky Park] {geo_dt:.2f}s | has_parks={map_2d.has_parks} | "
        f"parks_area_pct={map_2d.parks_area_pct}% | roads_count={map_2d.roads_count} | "
        f"buildings={map_2d.buildings_count} | has_water={map_2d.has_water}"
    )

    assert map_2d.has_parks is True, "Gorky Park: expected has_parks == True"
    assert map_2d.parks_area_pct > 20.0, (
        f"Gorky Park: expected parks_area_pct > 20.0, got {map_2d.parks_area_pct}"
    )
    assert map_2d.roads_count >= 25, (
        f"Gorky Park: expected roads_count >= 25 (park alleys retained), got {map_2d.roads_count}"
    )

    # Build GALLERY_MINIMAL bundle
    bundle_gal = build_all_meshes(req_gallery, map_2d)
    by_name = {p.name: p for p in bundle_gal.parts}

    expected_parts = {
        "Frame_Body",
        "Frame_Text",
        "Frame_Backplate",
        "Map_Park_Base",
        "Map_Land_Mask",
        "Map_Relief",
        "Heart_Pin",
    }
    missing_parts = expected_parts - set(by_name.keys())
    assert not missing_parts, f"Gorky Park missing expected parts: {missing_parts}"

    for part in bundle_gal.parts:
        check_mesh_validity(f"GorkyPark/GALLERY/{part.name}", part.mesh)

    # Verify Frame_Body dimensions: GALLERY_MINIMAL = 126.0 x 144.0 x 18.0 mm (±0.05 mm)
    fb = by_name["Frame_Body"]
    fb_size = fb.mesh.bounds[1] - fb.mesh.bounds[0]
    assert np.allclose(fb_size, [126.0, 144.0, 18.0], atol=0.05), (
        f"GALLERY_MINIMAL Frame_Body size mismatch: got {fb_size.tolist()}, expected [126.0, 144.0, 18.0]"
    )
    assert abs(float(fb.mesh.bounds[0][2]) - 0.0) < 0.01, f"Frame_Body Zmin != 0: {fb.mesh.bounds[0][2]}"
    assert abs(float(fb.mesh.bounds[1][2]) - 18.0) < 0.01, f"Frame_Body Zmax != 18: {fb.mesh.bounds[1][2]}"

    # Verify Frame_Backplate dimensions, rabbet overlap, Z=0 elephant's-foot chamfer, and color match
    bp = by_name["Frame_Backplate"]
    bp_bounds = bp.mesh.bounds
    bp_size = bp_bounds[1] - bp_bounds[0]
    assert np.allclose(bp_size[:2], [116.74, 116.74], atol=0.05), (
        f"Frame_Backplate XY span mismatch: got {bp_size[:2].tolist()}, expected [116.74, 116.74]"
    )
    # Wider than 114.84 mm inner pocket (zero emerald / light-leak gap from behind)
    assert bp_size[0] > 114.84 + 1.5 and bp_size[1] > 114.84 + 1.5, (
        f"Frame_Backplate not sufficiently wider than 114.84 mm pocket: {bp_size[:2].tolist()}"
    )
    # Smaller than 117.24 mm rear rabbet (clean drop-in clearance)
    assert bp_size[0] < 117.24 - 0.3 and bp_size[1] < 117.24 - 0.3, (
        f"Frame_Backplate does not have clearance inside 117.24 mm rabbet: {bp_size[:2].tolist()}"
    )
    assert abs(float(bp_bounds[0][2]) - 0.0) < 0.01, f"Frame_Backplate Zmin != 0: {bp_bounds[0][2]}"

    # Verify Z=0.0 elephant's-foot chamfer (~115.94 mm)
    z0_verts = bp.mesh.vertices[np.abs(bp.mesh.vertices[:, 2]) < 0.01]
    assert len(z0_verts) > 0, "Frame_Backplate has no vertices at Z=0"
    z0_span_x = float(z0_verts[:, 0].max() - z0_verts[:, 0].min())
    z0_span_y = float(z0_verts[:, 1].max() - z0_verts[:, 1].min())
    assert np.allclose([z0_span_x, z0_span_y], [115.94, 115.94], atol=0.10), (
        f"Frame_Backplate Z=0 elephant's-foot chamfer span mismatch: got ({z0_span_x:.3f}, {z0_span_y:.3f}), expected ~115.94"
    )
    # Even at chamfered Z=0, backplate still spans > 114.84 mm inner pocket (zero light-leak from rear!)
    assert z0_span_x > 114.84 and z0_span_y > 114.84, (
        f"Frame_Backplate Z=0 span ({z0_span_x:.2f}, {z0_span_y:.2f}) does not cover 114.84 mm pocket!"
    )

    # Color matches Frame_Body
    assert bp.filament_color == fb.filament_color, (
        f"Frame_Backplate color {bp.filament_color} != Frame_Body color {fb.filament_color}"
    )
    assert bp.color_hex == fb.color_hex, (
        f"Frame_Backplate hex {bp.color_hex} != Frame_Body hex {fb.color_hex}"
    )

    # Also check Map_Park_Base XY span (114.0 x 114.0) and Z=0 chamfer (~113.2)
    mpb = by_name["Map_Park_Base"]
    mpb_size = mpb.mesh.bounds[1] - mpb.mesh.bounds[0]
    assert np.allclose(mpb_size[:2], [114.0, 114.0], atol=0.05), f"Map_Park_Base XY mismatch: {mpb_size[:2]}"
    mpb_z0 = mpb.mesh.vertices[np.abs(mpb.mesh.vertices[:, 2]) < 0.01]
    mpb_z0_x = float(mpb_z0[:, 0].max() - mpb_z0[:, 0].min())
    assert np.allclose(mpb_z0_x, 113.2, atol=0.10), f"Map_Park_Base Z=0 chamfer mismatch: {mpb_z0_x}"

    # Verify SYMMETRIC_MINIMAL dimensions: 127.0 x 138.0 x 18.0 mm (±0.05 mm)
    req_sym = req_gallery.model_copy(update={"frame_style": FrameStyle.SYMMETRIC_MINIMAL})
    bundle_sym = build_all_meshes(req_sym, map_2d)
    sym_by_name = {p.name: p for p in bundle_sym.parts}
    for part in bundle_sym.parts:
        check_mesh_validity(f"GorkyPark/SYMMETRIC/{part.name}", part.mesh)
    fb_sym_size = sym_by_name["Frame_Body"].mesh.bounds[1] - sym_by_name["Frame_Body"].mesh.bounds[0]
    assert np.allclose(fb_sym_size, [127.0, 138.0, 18.0], atol=0.05), (
        f"SYMMETRIC_MINIMAL Frame_Body size mismatch: got {fb_sym_size.tolist()}, expected [127.0, 138.0, 18.0]"
    )

    print(f"  OK: GALLERY_MINIMAL Frame_Body = {[round(float(x), 2) for x in fb_size]}")
    print(f"  OK: SYMMETRIC_MINIMAL Frame_Body = {[round(float(x), 2) for x in fb_sym_size]}")
    print(
        f"  OK: Frame_Backplate XY = {[round(float(x), 2) for x in bp_size[:2]]}, "
        f"Z=0 chamfer = ({z0_span_x:.2f}, {z0_span_y:.2f}) mm, color={bp.filament_color.value} ({bp.color_hex})"
    )
    print(f"  OK: All {len(bundle_gal.parts)} GALLERY parts & {len(bundle_sym.parts)} SYMMETRIC parts watertight & winding-consistent")
    return req_gallery, map_2d


def test_3_spb_rivers_and_classic_bw() -> None:
    print("\n=== [3/6] St. Petersburg in emerald_rivers & classic_bw ===")
    base_req = GenerateRequest(
        center_lat=59.9398,
        center_lon=30.3146,
        capture_size_m=650.0,
        rotation_deg=0.0,
        frame_style=FrameStyle.GALLERY_MINIMAL,
        marker_style=MarkerStyle.HEART_MODERN,
        map_window_mm=110.0,
        top_text="САНКТ-ПЕТЕРБУРГ",
        bottom_text='59°56\'23" N • 30°18\'52" E',
        font_key=FontKey.MODERN,
        frame_color=FilamentColor.BLACK,
        text_color=FilamentColor.WHITE,
        marker_color=FilamentColor.RED,
        include_backplate=True,
    )

    for mode, expected_base in (
        (MapMode.EMERALD_RIVERS, "Map_Water_Base"),
        (MapMode.CLASSIC_BW, "Map_Base"),
    ):
        t0 = time.time()
        req_m = base_req.model_copy(update={"map_mode": mode})
        m2d = process_map_region(req_m)
        assert m2d.has_water is True, f"SPb {mode.value}: expected has_water == True"
        bundle = build_all_meshes(req_m, m2d)
        by_name = {p.name: p for p in bundle.parts}
        assert expected_base in by_name, f"SPb {mode.value}: missing {expected_base}"
        assert "Map_Relief" in by_name, f"SPb {mode.value}: missing Map_Relief"
        assert "Frame_Body" in by_name and "Frame_Backplate" in by_name and "Heart_Pin" in by_name
        if mode == MapMode.EMERALD_RIVERS:
            assert "Map_Land_Mask" in by_name, "SPb emerald_rivers: missing Map_Land_Mask"

        for part in bundle.parts:
            check_mesh_validity(f"SPb/{mode.value}/{part.name}", part.mesh)
        print(
            f"  OK: SPb {mode.value} ({time.time() - t0:.2f}s) | water={m2d.has_water} | "
            f"buildings={m2d.buildings_count} | roads={m2d.roads_count} | "
            f"parts={[p.name for p in bundle.parts]}"
        )


def test_4_all_9_cyrillic_fonts(client: TestClient) -> None:
    print("\n=== [4/6] All 9 Cyrillic Fonts (3D Frame_Text + /api/fonts/{key}.ttf) ===")
    assert len(ALL_9_FONTS) == 9
    assert set(ALL_9_FONTS) == set(FontKey), "ALL_9_FONTS does not cover FontKey enum"

    for fk in ALL_9_FONTS:
        # 4a. 3D extrusion check for "Парк Горького" + coordinates
        req_f = GenerateRequest(
            frame_style=FrameStyle.GALLERY_MINIMAL,
            map_window_mm=110.0,
            top_text="Парк Горького",
            bottom_text='55°43\'47" N • 37°36\'04" E',
            font_key=fk,
        )
        t0 = time.time()
        text_mesh = _build_frame_text(req_f, 110.0)
        check_mesh_validity(f"Font/{fk.value}/Frame_Text", text_mesh)
        faces_n = len(text_mesh.faces)
        assert faces_n > 100, f"Font {fk.value}: expected len(faces) > 100, got {faces_n}"

        z_min = float(text_mesh.bounds[0][2])
        z_max = float(text_mesh.bounds[1][2])
        assert np.allclose([z_min, z_max], [18.0, 18.8], atol=0.02), (
            f"Font {fk.value}: Z bounds [{z_min:.4f}, {z_max:.4f}] not in [18.0, 18.8]"
        )

        # Ensure text fits strictly inside the 126x144 GALLERY_MINIMAL bezel bounds (X in [-63, 63], Y in [-79, 65])
        x_min, y_min = float(text_mesh.bounds[0][0]), float(text_mesh.bounds[0][1])
        x_max, y_max = float(text_mesh.bounds[1][0]), float(text_mesh.bounds[1][1])
        assert x_min >= -62.5 and x_max <= 62.5, f"Font {fk.value}: text overhangs frame X [{x_min:.2f}, {x_max:.2f}]"
        assert y_min >= -78.5 and y_max <= -55.0, f"Font {fk.value}: text outside bottom plinth Y [{y_min:.2f}, {y_max:.2f}]"

        # 4b. FastAPI font endpoint check
        r_font = client.get(f"/api/fonts/{fk.value}.ttf")
        assert r_font.status_code == 200, f"GET /api/fonts/{fk.value}.ttf failed: {r_font.status_code}"
        ctype = r_font.headers.get("content-type", "")
        assert ctype.startswith("font/ttf"), f"GET /api/fonts/{fk.value}.ttf wrong content-type: {ctype!r}"
        assert len(r_font.content) > 1024, f"GET /api/fonts/{fk.value}.ttf too small: {len(r_font.content)} bytes"

        print(
            f"  OK: font={fk.value:<10} | faces={faces_n:<5} | Z=[{z_min:.2f}, {z_max:.2f}] | "
            f"ttf={len(r_font.content)//1024}KB ({time.time() - t0:.2f}s)"
        )

    # Confirm unknown font cleanly returns 404
    r_bad = client.get("/api/fonts/nonexistent_font.ttf")
    assert r_bad.status_code == 404, f"Expected 404 for unknown font, got {r_bad.status_code}"


def test_5_frame_colors_and_ams_lite_5spool_safety(
    req_gorky: GenerateRequest, map_2d_gorky
) -> None:
    print("\n=== [5/6] All 5 Frame Colors + 5-Spool AMS Lite 4-Slot Safety ===")
    assert len(ALL_5_COLORS) == 5
    assert set(ALL_5_COLORS) == set(FilamentColor), "ALL_5_COLORS does not cover FilamentColor enum"

    # 5a. All 5 frame colors with matching Frame_Backplate color
    for fcol in ALL_5_COLORS:
        tcol = FilamentColor.BLACK if fcol == FilamentColor.WHITE else FilamentColor.WHITE
        req_c = req_gorky.model_copy(
            update={"frame_color": fcol, "text_color": tcol, "include_backplate": True}
        )
        bundle_c = build_all_meshes(req_c, map_2d_gorky)
        by_name = {p.name: p for p in bundle_c.parts}
        fb = by_name["Frame_Body"]
        bp = by_name["Frame_Backplate"]
        assert fb.filament_color == fcol, f"Frame_Body color mismatch: {fb.filament_color} != {fcol}"
        assert bp.filament_color == fcol, f"Frame_Backplate color mismatch: {bp.filament_color} != {fcol}"
        assert bp.color_hex == fb.color_hex, f"Frame_Backplate hex mismatch: {bp.color_hex} != {fb.color_hex}"
        assert bp.filament_name == fb.filament_name
        for p in bundle_c.parts:
            assert p.extruder_slot in (1, 2, 3, 4), f"{fcol.value}/{p.name}: illegal slot {p.extruder_slot}"
        print(
            f"  OK: frame_color={fcol.value:<8} -> Frame_Body & Frame_Backplate match "
            f"({bp.color_hex}, slot={bp.extruder_slot}, unique_spools={bundle_c.unique_spools_count})"
        )

    # 5b. 5-Spool Stress Test: brown frame + white text + emerald_parks (emerald + black + white) + red marker = 5 spools!
    req_5 = req_gorky.model_copy(
        update={
            "frame_color": FilamentColor.BROWN,
            "text_color": FilamentColor.WHITE,
            "map_mode": MapMode.EMERALD_PARKS,
            "marker_color": FilamentColor.RED,
            "include_backplate": True,
            "exclude_marker_from_3mf": False,
        }
    )
    bundle_5 = build_all_meshes(req_5, map_2d_gorky)
    assert bundle_5.unique_spools_count == 5, (
        f"5-spool stress test: expected unique_spools_count == 5, got {bundle_5.unique_spools_count}"
    )

    # Check combined .3mf
    combined_3mf = build_3mf_bytes(bundle_5, exclude_marker=False)
    slots_combined = inspect_3mf_bytes(
        "5Spool/combined.3mf",
        combined_3mf,
        expected_present_names=(
            "Frame_Body",
            "Frame_Text",
            "Frame_Backplate",
            "Map_Park_Base",
            "Map_Land_Mask",
            "Map_Relief",
            "Heart_Pin",
        ),
    )
    print(f"  OK: 5-spool combined .3mf slots={slots_combined} (strictly 1..4)")

    # Check _PACK.zip per-plate .3mf files
    pack_zip = build_stl_zip_bytes(bundle_5, req_5)
    assert pack_zip[:2] == b"PK", "5-spool _PACK.zip invalid ZIP header"
    with zipfile.ZipFile(io.BytesIO(pack_zip), "r") as zf:
        znames = set(zf.namelist())
        expected_plates = {
            "01_Рамка_и_Крышка.3mf": ("Frame_Body", "Frame_Text", "Frame_Backplate"),
            "02_Карта.3mf": ("Map_Park_Base", "Map_Land_Mask", "Map_Relief"),
            "03_Метка.3mf": ("Heart_Pin",),
        }
        assert "ИНСТРУКЦИЯ_ПЕЧАТИ_BAMBU_A1.txt" in znames, "Missing Bambu A1 guide in _PACK.zip"
        for plate_fname, expected_parts in expected_plates.items():
            assert plate_fname in znames, f"Missing {plate_fname} in _PACK.zip (got {sorted(znames)})"
            plate_slots = inspect_3mf_bytes(
                f"5Spool/_PACK.zip/{plate_fname}",
                zf.read(plate_fname),
                expected_present_names=expected_parts,
            )
            print(f"  OK: 5-spool _PACK.zip/{plate_fname} slots={plate_slots} (strictly 1..4)")

    # 5c. exclude_marker_from_3mf=True with the exact same 5-spool colors -> drops to 4 spools!
    req_excl = req_5.model_copy(update={"exclude_marker_from_3mf": True})
    bundle_excl = build_all_meshes(req_excl, map_2d_gorky)
    assert bundle_excl.unique_spools_count <= 4, (
        f"exclude_marker_from_3mf=True: expected unique_spools_count <= 4, got {bundle_excl.unique_spools_count}"
    )

    # GLB preview MUST still contain Heart_Pin
    glb_excl = build_preview_glb_bytes(bundle_excl)
    assert glb_excl[:4] == b"glTF", "GLB preview invalid magic header"
    glb_scene = trimesh.load(io.BytesIO(glb_excl), file_type="glb")
    glb_nodes = set(glb_scene.geometry.keys()) | set(glb_scene.graph.nodes)
    assert "Heart_Pin" in glb_nodes, (
        f"exclude_marker_from_3mf=True: Heart_Pin MUST be present in GLB preview, got {sorted(glb_nodes)}"
    )

    # .3mf MUST omit Heart_Pin and keep all extruder slots in 1..4
    threemf_excl = build_3mf_bytes(bundle_excl, exclude_marker=True)
    slots_excl = inspect_3mf_bytes(
        "ExcludeMarker/combined.3mf",
        threemf_excl,
        expected_present_names=(
            "Frame_Body",
            "Frame_Text",
            "Frame_Backplate",
            "Map_Park_Base",
            "Map_Land_Mask",
            "Map_Relief",
        ),
        expected_absent_names=("Heart_Pin",),
    )

    # _PACK.zip MUST omit 03_Метка.3mf when exclude_marker_from_3mf=True (while still including Heart_Pin.stl)
    pack_excl = build_stl_zip_bytes(bundle_excl, req_excl)
    with zipfile.ZipFile(io.BytesIO(pack_excl), "r") as zf:
        znames_excl = set(zf.namelist())
        assert "03_Метка.3mf" not in znames_excl, "03_Метка.3mf should be omitted when exclude_marker_from_3mf=True"
        assert "Heart_Pin.stl" in znames_excl, "Heart_Pin.stl should still be in _PACK.zip"
        for pf in ("01_Рамка_и_Крышка.3mf", "02_Карта.3mf"):
            assert pf in znames_excl
            inspect_3mf_bytes(f"ExcludeMarker/_PACK.zip/{pf}", zf.read(pf), expected_absent_names=("Heart_Pin",))

    print(
        f"  OK: exclude_marker_from_3mf=True -> unique_spools={bundle_excl.unique_spools_count}, "
        f"Heart_Pin in GLB=True, Heart_Pin in .3mf=False, slots={slots_excl}"
    )


def test_6_fastapi_and_static_sanity(client: TestClient, req_gorky: GenerateRequest) -> None:
    print("\n=== [6/6] FastAPI & Frontend Static Sanity via TestClient ===")

    # Health check
    r_health = client.get("/api/health")
    assert r_health.status_code == 200 and r_health.json() == {"status": "ok"}

    # Index HTML
    r_idx = client.get("/")
    assert r_idx.status_code == 200, f"GET / returned {r_idx.status_code}"
    html = r_idx.text
    assert "v3 Minimal" in html, "GET / missing 'v3 Minimal'"
    assert "/static/style.css?v=3.1" in html, "GET / missing '/static/style.css?v=3.1'"
    assert "/static/app.js?v=3.0" in html, "GET / missing '/static/app.js?v=3.0'"
    print("  OK: GET / -> 200 OK (v3 Minimal, style.css?v=3.1, app.js?v=3.0)")

    # Static JS
    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200, f"GET /static/app.js returned {r_js.status_code}"
    js_text = r_js.text
    assert "tile.openstreetmap.org" in js_text, "app.js missing 'tile.openstreetmap.org'"
    assert "cartocdn" not in js_text.lower(), "app.js MUST NOT contain 'cartocdn'"
    print("  OK: GET /static/app.js -> 200 OK (tile.openstreetmap.org present, ZERO cartocdn)")

    # Static CSS sanity
    r_css = client.get("/static/style.css")
    assert r_css.status_code == 200 and len(r_css.content) > 500

    # End-to-end POST /api/preview + downloads (.glb, .3mf, _PACK.zip)
    payload = req_gorky.model_dump(mode="json")
    r_prev = client.post("/api/preview", json=payload)
    assert r_prev.status_code == 200, f"POST /api/preview failed: {r_prev.status_code} {r_prev.text}"
    pdata = r_prev.json()
    stats = pdata["stats"]
    assert stats["has_parks"] is True
    assert stats["parks_area_pct"] > 20.0
    assert stats["roads_count"] >= 25
    assert stats["frame_outer_width_mm"] == 126.0
    assert stats["frame_outer_height_mm"] == 144.0
    assert stats["frame_depth_mm"] == 18.0

    # .glb
    r_glb = client.get(pdata["glb_url"])
    assert r_glb.status_code == 200, f"GET {pdata['glb_url']} returned {r_glb.status_code}"
    assert r_glb.content[:4] == b"glTF", f"GLB magic header mismatch: {r_glb.content[:8]!r}"

    # .3mf
    r_3mf = client.get(pdata["export_3mf_url"])
    assert r_3mf.status_code == 200, f"GET {pdata['export_3mf_url']} returned {r_3mf.status_code}"
    assert r_3mf.content[:2] == b"PK", f"3MF magic header mismatch: {r_3mf.content[:8]!r}"
    inspect_3mf_bytes("API/export/3mf", r_3mf.content)

    # _PACK.zip
    r_zip = client.get(pdata["export_stl_zip_url"])
    assert r_zip.status_code == 200, f"GET {pdata['export_stl_zip_url']} returned {r_zip.status_code}"
    assert r_zip.content[:2] == b"PK", f"ZIP magic header mismatch: {r_zip.content[:8]!r}"
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        znames = set(zf.namelist())
        assert "01_Рамка_и_Крышка.3mf" in znames
        assert "02_Карта.3mf" in znames
        assert "03_Метка.3mf" in znames
        assert "ИНСТРУКЦИЯ_ПЕЧАТИ_BAMBU_A1.txt" in znames

    print(
        f"  OK: POST /api/preview -> job={pdata['job_id']} | "
        f"GLB={len(r_glb.content)//1024}KB | 3MF={len(r_3mf.content)//1024}KB | "
        f"PACK.zip={len(r_zip.content)//1024}KB"
    )

    # Also verify exclude_marker_from_3mf=True via API endpoint
    payload_excl = req_gorky.model_copy(
        update={
            "frame_color": FilamentColor.BROWN,
            "text_color": FilamentColor.WHITE,
            "map_mode": MapMode.EMERALD_PARKS,
            "marker_color": FilamentColor.RED,
            "exclude_marker_from_3mf": True,
        }
    ).model_dump(mode="json")
    r_prev2 = client.post("/api/preview", json=payload_excl)
    assert r_prev2.status_code == 200, r_prev2.text
    p2 = r_prev2.json()
    assert p2["stats"]["unique_spools_count"] <= 4
    r_3mf2 = client.get(p2["export_3mf_url"])
    assert r_3mf2.status_code == 200
    inspect_3mf_bytes("API/exclude_marker/3mf", r_3mf2.content, expected_absent_names=("Heart_Pin",))
    print(f"  OK: API exclude_marker_from_3mf=True -> unique_spools={p2['stats']['unique_spools_count']}, Heart_Pin omitted from .3mf")


def main() -> None:
    t_start = time.time()
    client = TestClient(app)

    test_1_backup_preservation()
    req_gorky, map_2d_gorky = test_2_gorky_park_emerald_parks()
    test_3_spb_rivers_and_classic_bw()
    test_4_all_9_cyrillic_fonts(client)
    test_5_frame_colors_and_ams_lite_5spool_safety(req_gorky, map_2d_gorky)
    test_6_fastapi_and_static_sanity(client, req_gorky)

    elapsed = time.time() - t_start
    print(f"\nALL V3 QA & 3D-PRINTING VERIFICATION CHECKS PASSED SUCCESSFULLY in {elapsed:.2f}s!")


if __name__ == "__main__":
    main()
