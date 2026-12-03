import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';
import { GLTFLoader } from '/static/vendor/GLTFLoader.js';

// ---------------------------------------------------------------------------
// Palette & State
// ---------------------------------------------------------------------------
const SPOOL_COLORS = {
  black:   { hex: '#18181b', label: 'Чёрный',     dark: true  },
  white:   { hex: '#f4f4f5', label: 'Белый',      dark: false },
  brown:   { hex: '#4a2c18', label: 'Орех',       dark: true  },
  emerald: { hex: '#0c6e58', label: 'Изумрудный', dark: true  },
  red:     { hex: '#d92027', label: 'Красный',    dark: true  },
};

const state = {
  centerLat: 59.9440,
  centerLon: 30.3065,
  heartLat: 59.9440,
  heartLon: 30.3065,
  heartPinnedManually: false,
  captureSizeM: 650,
  rotationDeg: 0,
  fontKey: 'modern',
  frameColor: 'black',
  textColor: 'white',
  markerColor: 'red',
  lastJobId: null,
  exploded: false,
};

// ---------------------------------------------------------------------------
// DOM Refs
// ---------------------------------------------------------------------------
const el = {
  searchInput: document.getElementById('search-input'),
  btnSearch: document.getElementById('btn-search'),
  searchResults: document.getElementById('search-results'),
  inpCapture: document.getElementById('inp-capture'),
  valCapture: document.getElementById('val-capture'),
  inpRotation: document.getElementById('inp-rotation'),
  valRotation: document.getElementById('val-rotation'),
  markerControls: document.getElementById('marker-controls'),
  btnHeartCenter: document.getElementById('btn-heart-center'),
  inpHeartSize: document.getElementById('inp-heart-size'),
  valHeartSize: document.getElementById('val-heart-size'),
  inpTopText: document.getElementById('inp-top-text'),
  inpBottomText: document.getElementById('inp-bottom-text'),
  btnFillCoords: document.getElementById('btn-fill-coords'),
  btnFillDateCoords: document.getElementById('btn-fill-date-coords'),
  fontGrid: document.getElementById('font-grid'),
  inpSubtitleFont: document.getElementById('inp-subtitle-font'),
  presetChips: document.getElementById('preset-chips'),
  swatchesFrame: document.getElementById('swatches-frame'),
  swatchesText: document.getElementById('swatches-text'),
  swatchesMarker: document.getElementById('swatches-marker'),
  contrastHint: document.getElementById('contrast-hint'),
  inpBackplate: document.getElementById('inp-backplate'),
  inpExcludeMarker: document.getElementById('inp-exclude-marker'),
  amsNoteBox: document.getElementById('ams-note-box'),
  inpWindowMm: document.getElementById('inp-window-mm'),
  inpBldgMult: document.getElementById('inp-bldg-mult'),
  valBldgMult: document.getElementById('val-bldg-mult'),
  inpRoadMm: document.getElementById('inp-road-mm'),
  valRoadMm: document.getElementById('val-road-mm'),
  inpMinorPaths: document.getElementById('inp-minor-paths'),
  btnGenerate: document.getElementById('btn-generate'),
  genSpinner: document.getElementById('gen-spinner'),
  btnDl3mf: document.getElementById('btn-dl-3mf'),
  btnDlZip: document.getElementById('btn-dl-zip'),
  viewerOverlay: document.getElementById('viewer-overlay'),
  stDims: document.getElementById('st-dims'),
  stObjects: document.getElementById('st-objects'),
  stWeight: document.getElementById('st-weight'),
  stCost: document.getElementById('st-cost'),
  stTime: document.getElementById('st-time'),
  stSwaps: document.getElementById('st-swaps'),
  partsLegend: document.getElementById('parts-legend'),
  warningsBox: document.getElementById('warnings-box'),
  btnCamIso: document.getElementById('btn-cam-iso'),
  btnCamFront: document.getElementById('btn-cam-front'),
  btnCamBack: document.getElementById('btn-cam-back'),
  btnCamExplode: document.getElementById('btn-cam-explode'),
  btnSnapshot: document.getElementById('btn-snapshot'),
};

function getSelectedValue(name, fallback) {
  const checked = document.querySelector(`input[name="${name}"]:checked`);
  return checked ? checked.value : fallback;
}

function setRadioValue(containerId, name, value) {
  const grp = document.getElementById(containerId);
  if (!grp) return;
  grp.querySelectorAll('.seg-btn').forEach((btn) => {
    const radio = btn.querySelector(`input[name="${name}"]`);
    const match = radio && radio.value === value;
    btn.classList.toggle('active', Boolean(match));
    if (radio) radio.checked = Boolean(match);
  });
}

// ---------------------------------------------------------------------------
// Leaflet 2D Map Setup (OpenStreetMap tiles — zero API keys required)
// ---------------------------------------------------------------------------
const map = L.map('map', {
  center: [state.centerLat, state.centerLon],
  zoom: 16,
  zoomControl: true,
});

const minimalOsmLayer = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 19,
  className: 'minimal-osm-tiles',
  attribution: '&copy; OpenStreetMap',
});
const osmLayer = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 19,
  attribution: '&copy; OpenStreetMap',
});
minimalOsmLayer.addTo(map);
L.control.layers(
  { 'Минимализм (Светлая OSM)': minimalOsmLayer, 'Цветная OSM': osmLayer },
  null,
  { position: 'topright' }
).addTo(map);

function computeCaptureCorners(lat, lon, sizeM, rotDeg) {
  const phi = (lat * Math.PI) / 180.0;
  const mPerDegLat = 111132.92 - 559.82 * Math.cos(2 * phi) + 1.175 * Math.cos(4 * phi);
  const mPerDegLon = 111412.84 * Math.cos(phi) - 93.5 * Math.cos(3 * phi);
  const half = sizeM * 0.5;
  const theta = (rotDeg * Math.PI) / 180.0;
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  const pts = [
    [-half, -half],
    [half, -half],
    [half, half],
    [-half, half],
  ];
  return pts.map(([x, y]) => {
    const east = x * cosT + y * sinT;
    const north = -x * sinT + y * cosT;
    return [lat + north / mPerDegLat, lon + east / mPerDegLon];
  });
}

const capturePoly = L.polygon(
  computeCaptureCorners(state.centerLat, state.centerLon, state.captureSizeM, state.rotationDeg),
  {
    color: '#18181b',
    weight: 2,
    fillColor: '#18181b',
    fillOpacity: 0.06,
    interactive: false,
  }
).addTo(map);

const topEdgeLine = L.polyline([], {
  color: '#d97706',
  weight: 3.5,
  interactive: false,
}).addTo(map);

function buildMarkerIcon(mStyle, colorKey) {
  const info = SPOOL_COLORS[colorKey] || SPOOL_COLORS.red;
  const fill = info.hex;
  const stroke = colorKey === 'white' ? '#18181b' : '#ffffff';

  if (mStyle === 'pin_minimal') {
    return L.divIcon({
      className: 'heart-div-icon',
      html: `<svg width="26" height="26" viewBox="0 0 24 24">
        <circle cx="12" cy="12" r="9" fill="${fill}" stroke="${stroke}" stroke-width="2"/>
        <circle cx="12" cy="12" r="3" fill="${stroke}"/>
      </svg>`,
      iconSize: [26, 26],
      iconAnchor: [13, 13],
    });
  }

  return L.divIcon({
    className: 'heart-div-icon',
    html: `<svg width="28" height="28" viewBox="0 0 24 24" fill="${fill}" stroke="${stroke}" stroke-width="1.6">
      <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
    </svg>`,
    iconSize: [28, 28],
    iconAnchor: [14, 14],
  });
}

const heartMarker = L.marker([state.heartLat, state.heartLon], {
  icon: buildMarkerIcon('heart_modern', state.markerColor),
  draggable: true,
  zIndexOffset: 500,
}).addTo(map);

function refreshCaptureOverlay() {
  const corners = computeCaptureCorners(
    state.centerLat,
    state.centerLon,
    state.captureSizeM,
    state.rotationDeg
  );
  capturePoly.setLatLngs(corners);
  topEdgeLine.setLatLngs([corners[3], corners[2]]);

  const mStyle = getSelectedValue('marker_style', 'heart_modern');
  const active = mStyle !== 'none';
  el.markerControls.classList.toggle('hidden', !active);

  if (!state.heartPinnedManually) {
    state.heartLat = state.centerLat;
    state.heartLon = state.centerLon;
    heartMarker.setLatLng([state.heartLat, state.heartLon]);
  }
  if (active) {
    heartMarker.setIcon(buildMarkerIcon(mStyle, state.markerColor));
    if (!map.hasLayer(heartMarker)) heartMarker.addTo(map);
  } else {
    if (map.hasLayer(heartMarker)) map.removeLayer(heartMarker);
  }
}

refreshCaptureOverlay();

map.on('move', () => {
  const c = map.getCenter();
  state.centerLat = c.lat;
  state.centerLon = c.lng;
  refreshCaptureOverlay();
});

map.on('click', (e) => {
  if (getSelectedValue('marker_style', 'heart_modern') === 'none') return;
  state.heartPinnedManually = true;
  state.heartLat = e.latlng.lat;
  state.heartLon = e.latlng.lng;
  heartMarker.setLatLng(e.latlng);
});

heartMarker.on('dragend', () => {
  const pos = heartMarker.getLatLng();
  state.heartPinnedManually = true;
  state.heartLat = pos.lat;
  state.heartLon = pos.lng;
});

// ---------------------------------------------------------------------------
// Three.js Gallery Lightbox 3D Preview Setup
// ---------------------------------------------------------------------------
const viewerContainer = document.getElementById('viewer-3d');
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(34, 1, 1, 2000);
camera.position.set(110, -85, 230);

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  alpha: true,
  preserveDrawingBuffer: true,
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
viewerContainer.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, -6, 8);
controls.update();

// Soft studio lightbox illumination
const hemiLight = new THREE.HemisphereLight(0xffffff, 0xc7c3b8, 1.15);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfffaf0, 2.0);
keyLight.position.set(105, 135, 220);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 20;
keyLight.shadow.camera.far = 500;
const shadowBounds = 110;
keyLight.shadow.camera.left = -shadowBounds;
keyLight.shadow.camera.right = shadowBounds;
keyLight.shadow.camera.top = shadowBounds;
keyLight.shadow.camera.bottom = -shadowBounds;
keyLight.shadow.bias = -0.0005;
keyLight.shadow.normalBias = 0.025;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xe2e8f0, 0.85);
fillLight.position.set(-140, -50, 150);
scene.add(fillLight);

// Subtle rear rim light so back view evenly illuminates flush backplate & nail slot
const backRimLight = new THREE.DirectionalLight(0xfffaf0, 1.1);
backRimLight.position.set(-60, 80, -200);
scene.add(backRimLight);

// Subtle gallery wall plane behind frame for crisp silhouette shadow
const wallPlane = new THREE.Mesh(
  new THREE.PlaneGeometry(520, 520),
  new THREE.ShadowMaterial({ opacity: 0.14 })
);
wallPlane.position.z = -0.35;
wallPlane.receiveShadow = true;
scene.add(wallPlane);

// Studio lightbox gradient texture used exclusively when capturing PNG snapshot
function createLightboxBgTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(256, 215, 20, 256, 256, 360);
  grad.addColorStop(0, '#f4f2ed');
  grad.addColorStop(1, '#e1ded6');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 512);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
const snapshotBgTexture = createLightboxBgTexture();

let modelRoot = new THREE.Group();
scene.add(modelRoot);

const gltfLoader = new GLTFLoader();

function resizeViewer() {
  const w = viewerContainer.clientWidth || 600;
  const h = viewerContainer.clientHeight || 400;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
window.addEventListener('resize', resizeViewer);
resizeViewer();

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  // Hide shadow-catcher wall when camera orbits behind the frame
  wallPlane.visible = camera.position.z >= 0;
  renderer.render(scene, camera);
}
animate();

function applyExplodedState() {
  modelRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    if (obj.userData.origZ === undefined) {
      obj.userData.origZ = obj.position.z;
    }
    const name = obj.name || (obj.parent && obj.parent.name) || '';
    if (!state.exploded) {
      obj.position.z = obj.userData.origZ;
    } else if (name === 'Frame_Backplate' || name.startsWith('Frame_Backplate')) {
      obj.position.z = obj.userData.origZ - 52;
    } else if (name.startsWith('Map_')) {
      obj.position.z = obj.userData.origZ - 26;
    } else if (name === 'Heart_Pin' || name.startsWith('Heart_Pin')) {
      obj.position.z = obj.userData.origZ + 28;
    } else {
      obj.position.z = obj.userData.origZ;
    }
  });
}

function loadGlbPreview(url) {
  gltfLoader.load(
    url,
    (gltf) => {
      scene.remove(modelRoot);
      modelRoot = gltf.scene;
      modelRoot.traverse((child) => {
        if (child.isMesh) {
          child.castShadow = true;
          child.receiveShadow = true;
          if (child.material) {
            child.material.needsUpdate = true;
          }
        }
      });
      scene.add(modelRoot);
      applyExplodedState();
    },
    undefined,
    (err) => {
      console.error('GLB load failed:', err);
    }
  );
}

// ---------------------------------------------------------------------------
// Live Font Preview Grid & 5-Spool Swatch UI Sync
// ---------------------------------------------------------------------------
function syncFontGridPreview() {
  if (!el.fontGrid) return;
  const rawText = (el.inpTopText.value || '').trim();
  const displayText = rawText || 'Парк Горького';
  const bgHex = (SPOOL_COLORS[state.frameColor] || SPOOL_COLORS.black).hex;
  const inkHex = (SPOOL_COLORS[state.textColor] || SPOOL_COLORS.white).hex;

  el.fontGrid.querySelectorAll('.font-card').forEach((card) => {
    const isSelected = card.dataset.font === state.fontKey;
    card.classList.toggle('active', isSelected);
    card.setAttribute('aria-checked', isSelected ? 'true' : 'false');
    const sample = card.querySelector('.font-sample');
    if (sample) {
      sample.textContent = displayText;
      sample.style.backgroundColor = bgHex;
      sample.style.color = inkHex;
    }
  });
}

function renderAmsNote(text, uniqueSpoolsCount) {
  if (!el.amsNoteBox) return;
  el.amsNoteBox.textContent = text;
  const isOverLimit = Number(uniqueSpoolsCount) >= 5;
  el.amsNoteBox.classList.toggle('ams-ok', !isOverLimit);
  el.amsNoteBox.classList.toggle('ams-warn', isOverLimit);
}

function updateLocalAmsPreview() {
  const mode = getSelectedValue('map_mode', 'classic_bw');
  const mStyle = getSelectedValue('marker_style', 'heart_modern');
  const spools = new Set(['black', 'white', state.frameColor, state.textColor]);
  if (mode === 'emerald_rivers' || mode === 'emerald_parks') {
    spools.add('emerald');
  }
  if (mStyle !== 'none' && !el.inpExcludeMarker.checked) {
    spools.add(state.markerColor);
  }
  const n = spools.size;
  if (n <= 4) {
    renderAmsNote(`AMS Lite: ${n} катушки • печать за 1 запуск без ручной замены`, n);
  } else {
    renderAmsNote(
      `5 цветов (${n} катушек) — отметьте «Без метки в .3MF» или сблизьте цвета для печати за 1 запуск на AMS Lite`,
      n
    );
  }
}

function syncPresetActiveState() {
  if (!el.presetChips) return;
  const currentMode = getSelectedValue('map_mode', 'classic_bw');
  el.presetChips.querySelectorAll('.preset-chip').forEach((chip) => {
    const match =
      chip.dataset.frame === state.frameColor &&
      chip.dataset.text === state.textColor &&
      chip.dataset.marker === state.markerColor &&
      chip.dataset.mode === currentMode;
    chip.classList.toggle('active', match);
  });
}

function syncSwatchUI() {
  const pairs = [
    [el.swatchesFrame, state.frameColor],
    [el.swatchesText, state.textColor],
    [el.swatchesMarker, state.markerColor],
  ];
  for (const [group, activeColor] of pairs) {
    if (!group) continue;
    group.querySelectorAll('.swatch-btn').forEach((btn) => {
      const c = btn.dataset.color;
      btn.classList.toggle('active', c === activeColor);
      if (group === el.swatchesText) {
        const isConflict = c === state.frameColor;
        btn.classList.toggle('swatch-conflict', isConflict);
        const baseLabel = (SPOOL_COLORS[c] && SPOOL_COLORS[c].label) || c;
        btn.title = isConflict ? `${baseLabel} (совпадает с цветом рамки)` : baseLabel;
      }
    });
  }
  syncPresetActiveState();
  syncFontGridPreview();
  refreshCaptureOverlay();
  updateLocalAmsPreview();
}

function showContrastHint(msg) {
  if (!el.contrastHint) return;
  if (!msg) {
    el.contrastHint.classList.add('hidden');
    el.contrastHint.textContent = '';
    return;
  }
  el.contrastHint.textContent = msg;
  el.contrastHint.classList.remove('hidden');
}

// ---------------------------------------------------------------------------
// Formatting & API Integration
// ---------------------------------------------------------------------------
function formatDMS(deg, posHem, negHem) {
  const hem = deg >= 0 ? posHem : negHem;
  const abs = Math.abs(deg);
  const d = Math.floor(abs);
  const mFloat = (abs - d) * 60;
  const m = Math.floor(mFloat);
  const s = Math.round((mFloat - m) * 60);
  const sClamped = s === 60 ? 59 : s;
  return `${d}°${String(m).padStart(2, '0')}'${String(sClamped).padStart(2, '0')}" ${hem}`;
}

function formatTodayDate() {
  const now = new Date();
  const dd = String(now.getDate()).padStart(2, '0');
  const mm = String(now.getMonth() + 1).padStart(2, '0');
  const yyyy = now.getFullYear();
  return `${dd}.${mm}.${yyyy}`;
}

function buildPayload() {
  const mStyle = getSelectedValue('marker_style', 'heart_modern');
  return {
    center_lat: Number(state.centerLat.toFixed(6)),
    center_lon: Number(state.centerLon.toFixed(6)),
    capture_size_m: Number(el.inpCapture.value),
    rotation_deg: Number(el.inpRotation.value),
    frame_style: getSelectedValue('frame_style', 'gallery_minimal'),
    marker_style: mStyle,
    map_mode: getSelectedValue('map_mode', 'classic_bw'),
    frame_color: state.frameColor,
    text_color: state.textColor,
    marker_color: state.markerColor,
    include_backplate: el.inpBackplate.checked,
    exclude_marker_from_3mf: el.inpExcludeMarker.checked,
    font_key: state.fontKey,
    subtitle_font_key: el.inpSubtitleFont.value || null,
    map_window_mm: Number(el.inpWindowMm.value),
    building_height_mult: Number(el.inpBldgMult.value),
    min_road_mm: Number(el.inpRoadMm.value),
    include_minor_paths: el.inpMinorPaths.checked,
    show_heart: mStyle !== 'none',
    heart_lat: Number(state.heartLat.toFixed(6)),
    heart_lon: Number(state.heartLon.toFixed(6)),
    heart_size_mm: Number(el.inpHeartSize.value),
    top_text: el.inpTopText.value,
    bottom_text: el.inpBottomText.value,
  };
}

function setGenerating(busy) {
  el.btnGenerate.disabled = busy;
  el.genSpinner.classList.toggle('hidden', !busy);
  el.viewerOverlay.classList.toggle('hidden', !busy);
}

async function generatePreview() {
  setGenerating(true);
  try {
    const resp = await fetch('/api/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildPayload()),
    });
    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(errText || `HTTP ${resp.status}`);
    }
    const data = await resp.json();
    state.lastJobId = data.job_id;
    const st = data.stats;

    el.stDims.textContent = `${st.frame_outer_width_mm}×${st.frame_outer_height_mm}×${st.frame_depth_mm} мм`;

    let objectsStr = `${st.buildings_count} д. / ${st.roads_count} ул.`;
    if (st.has_water) {
      objectsStr += ' + вода';
    }
    if (st.has_parks) {
      const pct =
        typeof st.parks_area_pct === 'number' && st.parks_area_pct > 0
          ? ` ${Math.round(st.parks_area_pct)}%`
          : '';
      objectsStr += ` + парки${pct}`;
    }
    el.stObjects.textContent = objectsStr;

    el.stWeight.textContent = `~${st.estimated_weight_g} г`;
    el.stCost.textContent = `~${Math.round(st.estimated_cost_rub)} ₽`;
    const hrs = Math.floor(st.estimated_time_min / 60);
    const mins = st.estimated_time_min % 60;
    el.stTime.textContent = hrs > 0 ? `~${hrs}ч ${mins}м` : `~${mins}м`;
    el.stSwaps.textContent = `${st.ams_swaps}`;

    if (st.ams_note) {
      renderAmsNote(st.ams_note, st.unique_spools_count ?? 4);
    }

    el.partsLegend.innerHTML = (st.parts || [])
      .map(
        (p) => `<span class="legend-item">
          <span class="legend-dot" style="background:${p.color_hex}"></span>
          <span>Слот ${p.extruder_slot}: ${p.display_name} (${p.weight_g} г)</span>
        </span>`
      )
      .join('');

    if (st.warnings && st.warnings.length > 0) {
      el.warningsBox.textContent = st.warnings.join(' • ');
      el.warningsBox.classList.remove('hidden');
    } else {
      el.warningsBox.classList.add('hidden');
    }

    el.btnDl3mf.disabled = false;
    el.btnDlZip.disabled = false;
    if (data.glb_base64) {
      if (state.lastGlbBlobUrl) {
        URL.revokeObjectURL(state.lastGlbBlobUrl);
      }
      const bin = atob(data.glb_base64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) {
        bytes[i] = bin.charCodeAt(i);
      }
      const blob = new Blob([bytes], { type: 'model/gltf-binary' });
      state.lastGlbBlobUrl = URL.createObjectURL(blob);
      loadGlbPreview(state.lastGlbBlobUrl);
    } else {
      loadGlbPreview(data.glb_url + '?t=' + Date.now());
    }
  } catch (err) {
    alert('Ошибка генерации 3D: ' + err.message);
  } finally {
    setGenerating(false);
  }
}

async function runSearch() {
  const q = el.searchInput.value.trim();
  if (q.length < 2) return;
  el.btnSearch.disabled = true;
  el.searchResults.innerHTML = '<div class="search-item">Поиск...</div>';
  el.searchResults.classList.remove('hidden');
  try {
    const resp = await fetch(`/api/search?q=${encodeURIComponent(q)}`);
    const list = await resp.json();
    if (!Array.isArray(list) || list.length === 0) {
      el.searchResults.innerHTML = '<div class="search-item">Ничего не найдено</div>';
      return;
    }
    el.searchResults.innerHTML = '';
    for (const item of list) {
      const div = document.createElement('div');
      div.className = 'search-item';
      div.textContent = item.display_name;
      div.addEventListener('click', () => {
        el.searchResults.classList.add('hidden');
        state.heartPinnedManually = false;
        map.setView([item.lat, item.lon], 16);
        generatePreview();
      });
      el.searchResults.appendChild(div);
    }
  } catch (err) {
    el.searchResults.innerHTML = `<div class="search-item">Ошибка: ${err.message}</div>`;
  } finally {
    el.btnSearch.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Wire Events
// ---------------------------------------------------------------------------
el.inpCapture.addEventListener('input', () => {
  state.captureSizeM = Number(el.inpCapture.value);
  el.valCapture.textContent = `${state.captureSizeM} м`;
  refreshCaptureOverlay();
});

el.inpRotation.addEventListener('input', () => {
  state.rotationDeg = Number(el.inpRotation.value);
  el.valRotation.textContent = `${state.rotationDeg}°`;
  refreshCaptureOverlay();
});

el.inpHeartSize.addEventListener('input', () => {
  el.valHeartSize.textContent = `${el.inpHeartSize.value} мм`;
});

el.btnHeartCenter.addEventListener('click', () => {
  state.heartPinnedManually = false;
  refreshCaptureOverlay();
});

el.inpBldgMult.addEventListener('input', () => {
  el.valBldgMult.textContent = `${Number(el.inpBldgMult.value).toFixed(1)}×`;
});

el.inpRoadMm.addEventListener('input', () => {
  el.valRoadMm.textContent = `${Number(el.inpRoadMm.value).toFixed(2)} мм`;
});

el.inpTopText.addEventListener('input', () => {
  syncFontGridPreview();
});

function getActiveCoordsStr() {
  const mStyle = getSelectedValue('marker_style', 'heart_modern');
  const latRef = mStyle !== 'none' ? state.heartLat : state.centerLat;
  const lonRef = mStyle !== 'none' ? state.heartLon : state.centerLon;
  return `${formatDMS(latRef, 'N', 'S')} • ${formatDMS(lonRef, 'E', 'W')}`;
}

el.btnFillCoords.addEventListener('click', () => {
  el.inpBottomText.value = getActiveCoordsStr();
});

el.btnFillDateCoords.addEventListener('click', () => {
  el.inpBottomText.value = `${formatTodayDate()} • ${getActiveCoordsStr()}`;
});

// Live 3x3 Font Picker
if (el.fontGrid) {
  el.fontGrid.querySelectorAll('.font-card').forEach((card) => {
    card.addEventListener('click', () => {
      const key = card.dataset.font;
      if (!key || key === state.fontKey) return;
      state.fontKey = key;
      syncFontGridPreview();
      generatePreview();
    });
  });
}

el.inpSubtitleFont.addEventListener('change', () => {
  generatePreview();
});

function wireSegmentedGroup(containerId, onSelect) {
  const grp = document.getElementById(containerId);
  if (!grp) return;
  grp.querySelectorAll('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      grp.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const radio = btn.querySelector('input[type="radio"]');
      if (radio) radio.checked = true;
      if (onSelect) onSelect(radio ? radio.value : null);
    });
  });
}

wireSegmentedGroup('frame-style-group', () => generatePreview());
wireSegmentedGroup('marker-style-group', () => {
  refreshCaptureOverlay();
  updateLocalAmsPreview();
  generatePreview();
});
wireSegmentedGroup('map-mode-group', () => {
  syncPresetActiveState();
  updateLocalAmsPreview();
  generatePreview();
});

// Designer Presets
if (el.presetChips) {
  el.presetChips.querySelectorAll('.preset-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      state.frameColor = chip.dataset.frame || 'black';
      state.textColor = chip.dataset.text || 'white';
      state.markerColor = chip.dataset.marker || 'red';
      if (chip.dataset.mode) {
        setRadioValue('map-mode-group', 'map_mode', chip.dataset.mode);
      }
      showContrastHint('');
      syncSwatchUI();
      generatePreview();
    });
  });
}

// 5-Spool Swatch Pickers with Smart Auto-Contrast
if (el.swatchesFrame) {
  el.swatchesFrame.querySelectorAll('.swatch-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const color = btn.dataset.color;
      if (!color) return;
      state.frameColor = color;
      // Auto-contrast ink against light vs dark frame
      state.textColor = color === 'white' ? 'black' : 'white';
      showContrastHint('');
      syncSwatchUI();
      generatePreview();
    });
  });
}

if (el.swatchesText) {
  el.swatchesText.querySelectorAll('.swatch-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const color = btn.dataset.color;
      if (!color) return;
      if (color === state.frameColor) {
        showContrastHint('Надпись совпадёт с цветом рамки — выберите контрастный цвет');
        return;
      }
      state.textColor = color;
      showContrastHint('');
      syncSwatchUI();
      generatePreview();
    });
  });
}

if (el.swatchesMarker) {
  el.swatchesMarker.querySelectorAll('.swatch-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const color = btn.dataset.color;
      if (!color) return;
      state.markerColor = color;
      syncSwatchUI();
      generatePreview();
    });
  });
}

el.inpBackplate.addEventListener('change', () => {
  generatePreview();
});

el.inpExcludeMarker.addEventListener('change', () => {
  updateLocalAmsPreview();
  generatePreview();
});

// Showcase Location Chips
document.querySelectorAll('.city-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    const lat = Number(btn.dataset.lat);
    const lon = Number(btn.dataset.lon);
    el.inpTopText.value = btn.dataset.top || el.inpTopText.value;
    el.inpBottomText.value = btn.dataset.bot || el.inpBottomText.value;
    if (btn.dataset.mode) {
      setRadioValue('map-mode-group', 'map_mode', btn.dataset.mode);
    }
    state.heartPinnedManually = false;
    syncSwatchUI();
    map.setView([lat, lon], 16);
    generatePreview();
  });
});

el.btnSearch.addEventListener('click', runSearch);
el.searchInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runSearch();
});

el.btnGenerate.addEventListener('click', generatePreview);

async function downloadExportPost(url, btn, fallbackName) {
  const prevText = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Подготовка файла...';
  try {
    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildPayload()),
    });
    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(errText || `HTTP ${resp.status}`);
    }
    const cd = resp.headers.get('content-disposition') || '';
    const match = cd.match(/filename="([^"]+)"/i);
    const filename = match ? match[1] : fallbackName;
    const blob = await resp.blob();
    const blobUrl = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = blobUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(() => URL.revokeObjectURL(blobUrl), 2000);
  } catch (err) {
    alert('Ошибка скачивания: ' + err.message);
  } finally {
    btn.textContent = prevText;
    btn.disabled = false;
  }
}

el.btnDl3mf.addEventListener('click', () => {
  downloadExportPost('/api/export/3mf', el.btnDl3mf, 'MapFrame3D.3mf');
});

el.btnDlZip.addEventListener('click', () => {
  downloadExportPost('/api/export/stl-zip', el.btnDlZip, 'MapFrame3D_PACK.zip');
});

// Camera & Toolbar Controls
function getFrameYCenter() {
  return getSelectedValue('frame_style', 'gallery_minimal') === 'gallery_minimal' ? -6 : 0;
}

el.btnCamIso.addEventListener('click', () => {
  const yCenter = getFrameYCenter();
  camera.position.set(110, -85, 230);
  controls.target.set(0, yCenter, 8);
  controls.update();
});

el.btnCamFront.addEventListener('click', () => {
  const yCenter = getFrameYCenter();
  camera.position.set(0, yCenter, 265);
  controls.target.set(0, yCenter, 8);
  controls.update();
});

el.btnCamBack.addEventListener('click', () => {
  const yCenter = getFrameYCenter();
  camera.position.set(70, -20, -235);
  controls.target.set(0, yCenter, 8);
  controls.update();
});

el.btnCamExplode.addEventListener('click', () => {
  state.exploded = !state.exploded;
  el.btnCamExplode.classList.toggle('active', state.exploded);
  applyExplodedState();
});

el.btnSnapshot.addEventListener('click', () => {
  const prevBg = scene.background;
  scene.background = snapshotBgTexture;
  wallPlane.visible = camera.position.z >= 0;
  renderer.render(scene, camera);

  const dataUrl = renderer.domElement.toDataURL('image/png');

  scene.background = prevBg;
  renderer.render(scene, camera);

  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = 'MapFrame3D_Preview.png';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
});

// Initial UI Sync & Auto-generate preview on open
syncSwatchUI();
setTimeout(generatePreview, 350);
