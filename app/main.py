"""FastAPI server for MapFrame 3D Studio (v3)."""

from __future__ import annotations

import base64
import os
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from .export_3mf import build_3mf_bytes, build_preview_glb_bytes, build_stl_zip_bytes
from .geo_processor import process_map_region
from .mesh_builder import BuildBundle, build_all_meshes
from .models import FontKey, GenerateRequest, PreviewResponse, PreviewStats
from .text_3d import resolve_font_path

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
USER_AGENT = "MapFrame3DStudio/3.0 (local-desktop)"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"


@dataclass
class CachedJob:
    req: GenerateRequest
    bundle: BuildBundle
    glb_bytes: bytes
    threemf_bytes: Optional[bytes] = None
    stl_zip_bytes: Optional[bytes] = None


_JOB_CACHE: "OrderedDict[str, CachedJob]" = OrderedDict()
_MAX_CACHED_JOBS = 8

app = FastAPI(title="MapFrame 3D Studio", version="3.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _store_job(job: CachedJob) -> str:
    job_id = uuid.uuid4().hex[:12]
    _JOB_CACHE[job_id] = job
    _JOB_CACHE.move_to_end(job_id)
    while len(_JOB_CACHE) > _MAX_CACHED_JOBS:
        _JOB_CACHE.popitem(last=False)
    return job_id


def _semantic_filename(req: GenerateRequest, suffix: str) -> str:
    return (
        f"MapFrame3D_{req.map_mode.value}_{req.frame_color.value}"
        f"_{int(round(req.map_window_mm))}mm{suffix}"
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_bytes = (STATIC_DIR / "index.html").read_bytes()
    return HTMLResponse(
        content=html_bytes.decode("utf-8"),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/fonts/{font_key}.ttf")
def get_font_ttf(font_key: str) -> Response:
    """Serve bundled or Windows fallback TTF font bytes for live UI font previews."""
    try:
        fk = FontKey(font_key)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"Неизвестный шрифт: {font_key}")

    font_path = resolve_font_path(fk)
    if font_path is None or not font_path.exists():
        raise HTTPException(status_code=404, detail=f"Файл шрифта не найден: {font_key}")

    return Response(
        content=font_path.read_bytes(),
        media_type="font/ttf",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/search")
async def search_location(q: str = Query(..., min_length=2, max_length=160)) -> List[Dict[str, Any]]:
    """Search city, address, or landmark via Nominatim."""
    params = {
        "q": q.strip(),
        "format": "jsonv2",
        "limit": 6,
        "accept-language": "ru,en",
    }
    client_kwargs: Dict[str, Any] = {
        "timeout": 10.0,
        "headers": {"User-Agent": USER_AGENT},
        "follow_redirects": True,
    }
    if os.name == "nt":
        client_kwargs["transport"] = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.get(NOMINATIM_URL, params=params)
            resp.raise_for_status()
            items = resp.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка поиска адреса: {exc}")

    return [
        {
            "display_name": it.get("display_name", ""),
            "lat": float(it["lat"]),
            "lon": float(it["lon"]),
        }
        for it in items
        if "lat" in it and "lon" in it
    ]


@app.post("/api/preview", response_model=PreviewResponse)
def generate_preview(req: GenerateRequest) -> PreviewResponse:
    """Fetch OpenFreeMap vector geometry, construct watertight 3D meshes, and cache export bundle."""
    try:
        map_2d = process_map_region(req)
        bundle = build_all_meshes(req, map_2d)
        glb_bytes = build_preview_glb_bytes(bundle)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации 3D: {exc}")

    job_id = _store_job(CachedJob(req=req, bundle=bundle, glb_bytes=glb_bytes))
    stats = PreviewStats(
        buildings_count=map_2d.buildings_count,
        roads_count=map_2d.roads_count,
        has_water=map_2d.has_water,
        has_parks=map_2d.has_parks,
        parks_area_pct=map_2d.parks_area_pct,
        frame_outer_width_mm=bundle.frame_outer_width_mm,
        frame_outer_height_mm=bundle.frame_outer_height_mm,
        frame_depth_mm=bundle.frame_depth_mm,
        map_tile_mm=bundle.map_tile_mm,
        estimated_weight_g=bundle.estimated_weight_g,
        estimated_cost_rub=bundle.estimated_cost_rub,
        estimated_time_min=bundle.estimated_time_min,
        ams_swaps=bundle.ams_swaps,
        unique_spools_count=bundle.unique_spools_count,
        ams_note=bundle.ams_note,
        parts=bundle.part_summaries,
        warnings=map_2d.warnings,
    )
    return PreviewResponse(
        job_id=job_id,
        stats=stats,
        glb_url=f"/api/preview/{job_id}.glb",
        glb_base64=base64.b64encode(glb_bytes).decode("ascii"),
        export_3mf_url=f"/api/export/3mf/{job_id}",
        export_stl_zip_url=f"/api/export/stl-zip/{job_id}",
    )


@app.get("/api/preview/{job_id}.glb")
def get_preview_glb(job_id: str) -> Response:
    job = _JOB_CACHE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Превью устарело, нажмите 'Обновить 3D'.")
    return Response(content=job.glb_bytes, media_type="model/gltf-binary")


@app.get("/api/export/3mf/{job_id}")
def export_3mf_by_id(job_id: str) -> Response:
    job = _JOB_CACHE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена, обновите 3D-превью.")
    if job.threemf_bytes is None:
        job.threemf_bytes = build_3mf_bytes(
            job.bundle, exclude_marker=job.req.exclude_marker_from_3mf
        )
    fname = _semantic_filename(job.req, ".3mf")
    return Response(
        content=job.threemf_bytes,
        media_type="application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/export/stl-zip/{job_id}")
def export_stl_zip_by_id(job_id: str) -> Response:
    job = _JOB_CACHE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена, обновите 3D-превью.")
    if job.stl_zip_bytes is None:
        job.stl_zip_bytes = build_stl_zip_bytes(job.bundle, job.req)
    fname = _semantic_filename(job.req, "_PACK.zip")
    return Response(
        content=job.stl_zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/export/3mf")
def export_3mf_direct(req: GenerateRequest) -> Response:
    map_2d = process_map_region(req)
    bundle = build_all_meshes(req, map_2d)
    data = build_3mf_bytes(bundle, exclude_marker=req.exclude_marker_from_3mf)
    fname = _semantic_filename(req, ".3mf")
    return Response(
        content=data,
        media_type="application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/export/stl-zip")
def export_stl_zip_direct(req: GenerateRequest) -> Response:
    map_2d = process_map_region(req)
    bundle = build_all_meshes(req, map_2d)
    data = build_stl_zip_bytes(bundle, req)
    fname = _semantic_filename(req, "_PACK.zip")
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
