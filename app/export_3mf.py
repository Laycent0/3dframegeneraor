"""Exporters for Bambu Studio .3mf (multi-color component assemblies), .zip STL/plate pack, and .glb preview."""

from __future__ import annotations

import io
import zipfile
from typing import Dict, List, Optional, Set, Tuple
from xml.sax.saxutils import escape

import trimesh

from .mesh_builder import BuildBundle, BuiltPart
from .models import GenerateRequest, MapMode

_MAP_MODE_LABELS = {
    MapMode.CLASSIC_BW: "Классика Ч/Б",
    MapMode.EMERALD_RIVERS: "Изумрудные реки",
    MapMode.EMERALD_PARKS: "Изумрудные парки",
}


def _hex_to_rgba_list(hex_str: str) -> List[int]:
    h = hex_str.lstrip("#")
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255]


def _hex_to_3mf_color(hex_str: str) -> str:
    h = hex_str.lstrip("#").upper()
    return f"#{h}FF"


def build_preview_glb_bytes(bundle: BuildBundle) -> bytes:
    """Build binary GLB with realistic filament PBR colors in assembled Shadowbox pose for Three.js."""
    scene = trimesh.Scene()
    for part in bundle.parts:
        m = part.mesh.copy()
        ox, oy, oz = part.preview_offset
        if abs(ox) > 1e-6 or abs(oy) > 1e-6 or abs(oz) > 1e-6:
            m.apply_translation([ox, oy, oz])
        rgba = _hex_to_rgba_list(part.color_hex)
        rough = 0.62 if part.color_hex.lower() in ("#18181b", "#1e1f22") else 0.42
        mat = trimesh.visual.material.PBRMaterial(
            name=part.name,
            baseColorFactor=rgba,
            roughnessFactor=rough,
            metallicFactor=0.04,
        )
        m.visual = trimesh.visual.TextureVisuals(material=mat)
        scene.add_geometry(m, node_name=part.name, geom_name=part.name)

    data = scene.export(file_type="glb")
    return data if isinstance(data, bytes) else bytes(data)


def _compute_plate_transforms(
    bundle: BuildBundle,
    include_assemblies: Optional[Set[str]] = None,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute non-overlapping Bambu A1 (256x256 mm) build-plate XYZ centers for all assemblies."""
    w_frame = bundle.frame_outer_width_mm
    w_map = bundle.map_tile_mm
    bp_w = bundle.backplate_mm
    cy_frame = bundle.frame_cy_mm

    # Dedicated per-plate centering when exporting a specific plate subset
    if include_assemblies is not None:
        if include_assemblies == {"map"}:
            return {"map": (128.0, 128.0, 0.0)}
        if include_assemblies == {"heart"}:
            return {"heart": (128.0, 128.0, 0.0)}
        if include_assemblies == {"backplate"}:
            return {"backplate": (128.0, 128.0, 0.0)}
        if include_assemblies == {"frame"}:
            return {"frame": (128.0, round(128.0 - cy_frame, 2), 0.0)}
        if include_assemblies == {"frame", "backplate"}:
            if w_frame <= 132.0 and bp_w <= 122.0:
                return {
                    "frame": (67.0, round(78.0 - cy_frame, 2), 0.0),
                    "backplate": (194.0, 194.0, 0.0),
                }
            bp_x = round(128.0 + w_frame * 0.5 + bp_w * 0.5 + 12.0, 2)
            return {
                "frame": (128.0, round(128.0 - cy_frame, 2), 0.0),
                "backplate": (bp_x, 128.0, 0.0),
            }

    # Combined multi-assembly plate layout (zero overlap across all 4 assemblies)
    if w_frame <= 130.0 and w_map <= 116.0 and bp_w <= 119.0:
        frame_pos = (67.0, round(78.0 - cy_frame, 2), 0.0)
        map_pos = (195.0, 195.0, 0.0)
        backplate_pos = (195.0, 66.0, 0.0)
        heart_pos = (67.0, 205.0, 0.0)
    else:
        # Larger windows: center Frame on Plate 1 and arrange Map/Backplate/Heart neatly to the right
        frame_pos = (128.0, round(128.0 - cy_frame, 2), 0.0)
        map_x = round(128.0 + w_frame * 0.5 + w_map * 0.5 + 14.0, 2)
        bp_x = round(map_x + w_map * 0.5 + bp_w * 0.5 + 14.0, 2)
        map_pos = (map_x, 128.0, 0.0)
        backplate_pos = (bp_x, 128.0, 0.0)
        heart_pos = (map_x, round(128.0 + w_map * 0.5 + 22.0, 2), 0.0)

    return {
        "frame": frame_pos,
        "backplate": backplate_pos,
        "map": map_pos,
        "heart": heart_pos,
    }


def _mesh_to_3mf_xml_lines(
    mesh: trimesh.Trimesh, obj_id: int, name: str, mat_idx: int
) -> List[str]:
    verts = mesh.vertices
    faces = mesh.faces
    lines: List[str] = [
        f'    <object id="{obj_id}" name="{escape(name)}" type="model" pid="1" pindex="{mat_idx}">',
        "      <mesh>",
        "        <vertices>",
    ]
    v_lines = [
        f'          <vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}"/>' for v in verts
    ]
    lines.extend(v_lines)
    lines.append("        </vertices>")
    lines.append("        <triangles>")
    f_lines = [
        f'          <triangle v1="{int(f[0])}" v2="{int(f[1])}" v3="{int(f[2])}"/>'
        for f in faces
    ]
    lines.extend(f_lines)
    lines.extend(
        [
            "        </triangles>",
            "      </mesh>",
            "    </object>",
        ]
    )
    return lines


def build_3mf_bytes(
    bundle: BuildBundle,
    include_assemblies: Optional[Set[str]] = None,
    exclude_marker: bool = False,
) -> bytes:
    """Create a Bambu-Studio-ready .3mf ZIP with grouped assemblies and AMS extruder slot config."""
    selected_parts = [
        p
        for p in bundle.parts
        if (not (exclude_marker and p.assembly == "heart"))
        and (include_assemblies is None or p.assembly in include_assemblies)
    ]

    active_asm_keys = {p.assembly for p in selected_parts}
    eff_subset = (
        active_asm_keys
        if include_assemblies is not None
        else None
    )
    plate_pos = _compute_plate_transforms(bundle, include_assemblies=eff_subset)

    # Unique filament materials for <basematerials id="1">
    materials: List[Tuple[str, str]] = []
    mat_index_by_key: Dict[Tuple[str, str], int] = {}
    for p in selected_parts:
        key = (p.filament_name, p.color_hex)
        if key not in mat_index_by_key:
            mat_index_by_key[key] = len(materials)
            materials.append(key)

    model_lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021">',
        '  <metadata name="Application">MapFrame3DStudio</metadata>',
        '  <metadata name="Designer">MapFrame3DStudio</metadata>',
        "  <resources>",
        '    <basematerials id="1">',
    ]
    for m_name, m_hex in materials:
        model_lines.append(
            f'      <base name="{escape(m_name)}" displaycolor="{_hex_to_3mf_color(m_hex)}"/>'
        )
    model_lines.append("    </basematerials>")

    # Group parts by assembly ("frame", "backplate", "map", "heart")
    assemblies: Dict[str, List[Tuple[int, BuiltPart]]] = {
        "frame": [],
        "backplate": [],
        "map": [],
        "heart": [],
    }
    next_id = 2
    for p in selected_parts:
        pid = next_id
        next_id += 1
        mat_idx = mat_index_by_key[(p.filament_name, p.color_hex)]
        model_lines.extend(_mesh_to_3mf_xml_lines(p.mesh, pid, p.name, mat_idx))
        assemblies.setdefault(p.assembly, []).append((pid, p))

    assembly_titles = {
        "frame": "Shadowbox_Frame",
        "backplate": "Frame_Backplate",
        "map": "Map_Tile",
        "heart": "Heart_Pin",
    }
    build_items: List[Tuple[int, str]] = []
    config_lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<config>",
    ]

    for asm_key in ("frame", "backplate", "map", "heart"):
        items = assemblies.get(asm_key, [])
        if not items:
            continue
        asm_id = next_id
        next_id += 1
        asm_title = assembly_titles[asm_key]
        primary_slot = items[0][1].extruder_slot

        model_lines.append(f'    <object id="{asm_id}" name="{asm_title}" type="model">')
        model_lines.append("      <components>")
        for child_id, _ in items:
            model_lines.append(f'        <component objectid="{child_id}"/>')
        model_lines.append("      </components>")
        model_lines.append("    </object>")

        px, py, pz = plate_pos.get(asm_key, (128.0, 128.0, 0.0))
        transform = f"1 0 0 0 1 0 0 0 1 {px:.3f} {py:.3f} {pz:.3f}"
        build_items.append((asm_id, transform))

        config_lines.append(f'  <object id="{asm_id}">')
        config_lines.append(f'    <metadata key="name" value="{asm_title}"/>')
        config_lines.append(f'    <metadata key="extruder" value="{primary_slot}"/>')
        for child_id, part in items:
            config_lines.append(f'    <part id="{child_id}" subtype="normal_part">')
            config_lines.append(f'      <metadata key="name" value="{escape(part.name)}"/>')
            config_lines.append(f'      <metadata key="extruder" value="{part.extruder_slot}"/>')
            config_lines.append("    </part>")
        config_lines.append("  </object>")

    config_lines.append("</config>")

    model_lines.append("  </resources>")
    model_lines.append("  <build>")
    for oid, tf in build_items:
        model_lines.append(f'    <item objectid="{oid}" transform="{tf}"/>')
    model_lines.append("  </build>")
    model_lines.append("</model>")

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-printing.3dmodel.xml"/>\n'
        '  <Default Extension="config" ContentType="application/vnd.ms-printing.3dmodel.config"/>\n'
        "</Types>\n"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel-1" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        "</Relationships>\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", rels_xml.encode("utf-8"))
        zf.writestr("3D/3dmodel.model", "\n".join(model_lines).encode("utf-8"))
        zf.writestr("Metadata/model_settings.config", "\n".join(config_lines).encode("utf-8"))
    return buf.getvalue()


def _format_plate_slots(parts: List[BuiltPart]) -> List[str]:
    lines: List[str] = []
    for p in parts:
        lines.append(f"   - {p.name} ({p.display_name}): Слот {p.extruder_slot} — {p.filament_name}")
    return lines


def build_stl_zip_bytes(bundle: BuildBundle, req: GenerateRequest) -> bytes:
    """Create a production ZIP with individual watertight STLs, per-plate .3mf files, and Bambu A1 guide."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1. Individual watertight STL files
        for part in bundle.parts:
            stl_bytes = part.mesh.export(file_type="stl")
            if isinstance(stl_bytes, str):
                stl_bytes = stl_bytes.encode("utf-8")
            zf.writestr(f"{part.name}.stl", stl_bytes)

        # 2. Ready-to-print separate Bambu Studio plate .3mf files
        plate1_parts = [p for p in bundle.parts if p.assembly in ("frame", "backplate")]
        if plate1_parts:
            p1_bytes = build_3mf_bytes(bundle, include_assemblies={"frame", "backplate"})
            zf.writestr("01_Рамка_и_Крышка.3mf", p1_bytes)

        plate2_parts = [p for p in bundle.parts if p.assembly == "map"]
        if plate2_parts:
            p2_bytes = build_3mf_bytes(bundle, include_assemblies={"map"})
            zf.writestr("02_Карта.3mf", p2_bytes)

        plate3_parts = [p for p in bundle.parts if p.assembly == "heart"]
        has_plate3 = bool(plate3_parts) and not req.exclude_marker_from_3mf
        if has_plate3:
            p3_bytes = build_3mf_bytes(bundle, include_assemblies={"heart"})
            zf.writestr("03_Метка.3mf", p3_bytes)

        # 3. Updated Russian Bambu A1 + AMS Lite guide
        mode_label = _MAP_MODE_LABELS.get(req.map_mode, req.map_mode.value)
        guide_lines = [
            "=== ИНСТРУКЦИЯ ДЛЯ ПЕЧАТИ НА BAMBU LAB A1 + AMS LITE (v3) ===",
            "",
            f"Режим карты: {mode_label}",
            f"Координаты центра: {req.center_lat:.5f}, {req.center_lon:.5f}",
            f"Габариты рамки: {bundle.frame_outer_width_mm} x {bundle.frame_outer_height_mm} x {bundle.frame_depth_mm} мм",
            f"Плитка карты: {bundle.map_tile_mm} x {bundle.map_tile_mm} мм",
            f"Задняя крышка: {'Да (' + str(bundle.backplate_mm) + ' x ' + str(bundle.backplate_mm) + ' мм)' if req.include_backplate else 'Нет'}",
            f"Оценочный вес пластика: ~{bundle.estimated_weight_g} г (~{bundle.estimated_cost_rub:.0f} руб.)",
            f"Смен цвета AMS (всего): {bundle.ams_swaps}",
            f"Уникальных катушек: {bundle.unique_spools_count}",
            f"Статус AMS Lite: {bundle.ams_note}",
            "",
            "--- ГОТОВЫЕ ПЛАСТИНЫ .3MF (ОТКРЫВАЙТЕ ПО ОЧЕРЕДИ В BAMBU STUDIO) ---",
        ]

        if plate1_parts:
            guide_lines.append("Пластина 1 — 01_Рамка_и_Крышка.3mf:")
            guide_lines.extend(_format_plate_slots(plate1_parts))
        if plate2_parts:
            guide_lines.append("Пластина 2 — 02_Карта.3mf:")
            guide_lines.extend(_format_plate_slots(plate2_parts))
        if has_plate3:
            guide_lines.append("Пластина 3 — 03_Метка.3mf:")
            guide_lines.extend(_format_plate_slots(plate3_parts))
        elif plate3_parts and req.exclude_marker_from_3mf:
            guide_lines.append(
                "Пластина 3 — Метка исключена из .3MF (отдельный файл Heart_Pin.stl приложен в архиве)."
            )

        guide_lines.extend(
            [
                "",
                "--- РЕКОМЕНДУЕМЫЕ НАСТРОЙКИ СЛАЙСЕРА (BAMBU STUDIO) ---",
                "1. Сопло: 0.4 мм, Высота слоя: 0.20 мм (Standard @BBL A1).",
                "2. Поддержки (Supports): ОТКЛЮЧИТЬ (все нависания 45 градусов и ступенька крышки уже заложены в модель).",
                "3. Чтобы не было тонких белых нитей между домами: включите 'Avoid crossing wall'",
                "   (Избегать пересечения стенок) и снизьте температуру белого PLA до 205–210°C.",
                "4. Заполнение (Sparse Infill): 12% Gyroid для рамки, 15% для карты.",
                "5. Стенки (Wall loops): 3 стенки для рамки, 2–3 для карты.",
                "6. Ориентация: НЕ ПОВОРАЧИВАТЬ! Все детали уже лежат лицом вверх на Z=0.",
                "",
                "--- СПИСОК ВСЕХ ДЕТАЛЕЙ И ВЕС ---",
            ]
        )
        for ps in bundle.part_summaries:
            guide_lines.append(
                f"   - {ps.name}: Слот {ps.extruder_slot} ({ps.filament_name}) ~{ps.weight_g} г"
            )

        guide_lines.extend(
            [
                "",
                "--- СБОРКА ПОСЛЕ ПЕЧАТИ ---",
                "1. Вложите плитку карты с ЗАДНЕЙ стороны рамки до упора (снизу карты уже снята",
                "   фаска 0.4 мм от слоновьей ноги, зазор 0.42 мм на сторону).",
                "2. При желании капните немного клея B-7000 или термоклея в 4 угловых кармана.",
                "3. Закройте заднюю сторону крышкой Frame_Backplate заподлицо (внутренние упоры",
                "   бережно прижмут карту внутри, а зазор 0.25 мм на сторону даст аккуратную посадку).",
                "4. Плотно насадите метку-пин на штырёк с рёбрами-фиксаторами (при необходимости — капля гель-клея).",
                "5. Повесьте рамку за встроенный задний паз под гвоздик.",
            ]
        )
        zf.writestr("ИНСТРУКЦИЯ_ПЕЧАТИ_BAMBU_A1.txt", "\n".join(guide_lines).encode("utf-8"))

    return buf.getvalue()
