/**
 * Three.js 3D WebGL PBR Вьюпорт уровня СПРУТКАМ 20 / Siemens NX:
 * - Сатинированный PBR-металл (сталь / алюминий / титан) с процедурной шлифовкой и чёткими B-Rep рёбрами
 * - Полупрозрачная заготовка IPW с каркасом рёбер + Rust WASM / Volumetric SDF
 * - Контрастная 3D-оснастка (патрон, противошпиндель, тиски, 5-осевой поворотный стол)
 * - Цветовая кодировка траекторий СПРУТКАМ 20 (G00 пунктир, подвод/врезание, рабочий ход, отвод, активный кадр УП)
 * - Интерактивный выбор граней и кромок OpenCASCADE B-Rep
 */

import * as THREE from "three";
import { addInsert, addRotaryTool } from "./cutter.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { getLang, t, translateOpName, translateSurfaceType } from "./i18n.js";
import { OP_LABELS, apiJson, state } from "./state.js";

let scene, camera, renderer, controls, container;
let workpiecePivot, workpiecePlatter, workpieceLocalOffset;
let grpPart, grpEdges, grpHighlight, grpStock, grpVise, grpChuck, grpSubSpindle, grpMachineTree, grpRobotics, grpCadPreview, grpPaths, grpHelpers;
let grpPathRapid, grpPathLeadIn, grpPathCut, grpPathRetract, grpActiveSegment;
let grpTool, grpToolCh2, grpCollisionMarker;
let _machineTreeNodes = new Map();
let _machineTreeSpec = null;
let trunnionCradlePivot = null;
let trunnionPlatterGroup = null;
let trunnionKinematics = "NONE";
let trunnionPivotZ = -38;
let raycaster, pointerNdc, pointerDownPos = null;
let onFrameChangedCallback = null;
let onOperationAddedCallback = null;
let onBeforeMutateCallback = null;
let onRollbackMutateCallback = null;
let onCollisionMarkerClickCallback = null;
let _suppressGanttSync = false;
let _vcCubeEl = null;
let _triadEls = null;
let _brushedMetalTex = null;
let ground, datum;
const datumPixels = 33;
const isDark = () => document.documentElement.dataset.theme === "dark";
const pathColors = {
  light: [0xc85642, 0x25805a, 0xba7317, 0x1859bc, 0x177d9a, 0xc92952],
  dark: [0xd97152, 0x389164, 0xd68c36, 0x376bc2, 0x2691a7, 0xe04267],
};
const pathColor = (index) => pathColors[isDark() ? "dark" : "light"][index];
let _stockMat = null;
let _stockWireMat = null;
let _stockMeshObj = null;
let _stockWireObj = null;
let _stockWireTimer = null;
let _sceneCenter = new THREE.Vector3(0, 0, -24);
let _sceneRadius = 70;
const _cubeRotation = new THREE.Matrix4();
const _millCubeBasis = new THREE.Matrix4().makeRotationX(Math.PI / 2);
const _invCamQuat = new THREE.Quaternion();
const _viewAxisX = new THREE.Vector3(1, 0, 0);
const _viewAxisY = new THREE.Vector3(0, 1, 0);
const _viewAxisZ = new THREE.Vector3(0, 0, 1);
const _tmpAxisVec = new THREE.Vector3();
const labelAnchor = new THREE.Vector3();

function _updateViewCubeAndTriad() {
  if (!camera) return;
  _invCamQuat.copy(camera.quaternion).invert();

  if (_vcCubeEl) {
    const view = _cubeRotation.makeRotationFromQuaternion(_invCamQuat);
    // На фрезерном станке вид сверху соответствует +Z, спереди соответствует -Y.
    if (camera.up.z === 1) view.multiply(_millCubeBasis);
    const m = view.elements;
    _vcCubeEl.style.transform =
      `matrix3d(${m[0].toFixed(4)},${(-m[1]).toFixed(4)},${m[2].toFixed(4)},0,` +
      `${(-m[4]).toFixed(4)},${m[5].toFixed(4)},${(-m[6]).toFixed(4)},0,` +
      `${m[8].toFixed(4)},${(-m[9]).toFixed(4)},${m[10].toFixed(4)},0,0,0,0,1)`;
  }

  if (_triadEls) {
    const len = 20;
    const lblLen = 26;
    const axes = [
      [_viewAxisX, _triadEls.lx, _triadEls.tx],
      [_viewAxisY, _triadEls.ly, _triadEls.ty],
      [_viewAxisZ, _triadEls.lz, _triadEls.tz],
    ];
    for (const [axis, lineEl, textEl] of axes) {
      if (!lineEl || !textEl) continue;
      _tmpAxisVec.copy(axis).applyQuaternion(_invCamQuat);
      const sx = _tmpAxisVec.x;
      const sy = -_tmpAxisVec.y;
      lineEl.setAttribute("x2", (sx * len).toFixed(1));
      lineEl.setAttribute("y2", (sy * len).toFixed(1));
      textEl.setAttribute("x", (sx * lblLen).toFixed(1));
      textEl.setAttribute("y", (sy * lblLen).toFixed(1));
    }
  }
}

function _escHtml3d(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function clearGroup(g) {
  while (g && g.children.length) {
    const obj = g.children[0];
    if (obj.children && obj.children.length) clearGroup(obj);
    if (obj.isInstancedMesh) obj.dispose();
    if (obj.isSprite) obj.material.map?.dispose();
    else if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m?.dispose());
      else obj.material.dispose();
    }
    g.remove(obj);
  }
}

function addCrispEdges(mesh, parent, color = 0x182230, opacity = 0.68, threshold = 24) {
  const edges = new THREE.EdgesGeometry(mesh.geometry, threshold);
  const mat = new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
  const lines = new THREE.LineSegments(edges, mat);
  lines.position.copy(mesh.position);
  lines.rotation.copy(mesh.rotation);
  lines.scale.copy(mesh.scale);
  parent.add(lines);
  return lines;
}

function buildIndexedMesh(vertices, indices, material) {
  const geom = new THREE.BufferGeometry();
  const posAttr =
    vertices instanceof Float32Array
      ? new THREE.Float32BufferAttribute(vertices, 3)
      : new THREE.Float32BufferAttribute(Float32Array.from(vertices), 3);
  geom.setAttribute("position", posAttr);
  if (indices instanceof Uint32Array) {
    geom.setIndex(new THREE.Uint32BufferAttribute(indices, 1));
  } else if (indices instanceof Uint16Array) {
    geom.setIndex(new THREE.Uint16BufferAttribute(indices, 1));
  } else if (Array.isArray(indices)) {
    geom.setIndex(indices);
  }
  geom.computeVertexNormals();
  if (material.roughnessMap) {
    // Вдоль оси шпинделя на обечайке, по плоскости подачи на фрезерованных гранях.
    const uv = new Float32Array(posAttr.count * 2);
    const normals = geom.attributes.normal;
    for (let i = 0; i < posAttr.count; i++) {
      const x = posAttr.getX(i), y = posAttr.getY(i), z = posAttr.getZ(i);
      const top = Math.abs(normals.getZ(i)) > .72;
      const mill = state.simPayload.is_mill_3axis;
      uv[i * 2] = (top ? x : Math.abs(normals.getX(i)) > .7 ? y : x) / 55;
      uv[i * 2 + 1] = (top ? (mill ? y : Math.hypot(x,y)) : z) / (mill ? 72 : 34);
    }
    geom.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  }
  return new THREE.Mesh(geom, material);
}

function applyPartSetupTransform(obj, sim) {
  if (!sim || sim.is_mill_3axis) return;
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  const len = setup?.wcs?.part_z_length || 60;
  if (setup?.wcs?.flipped) {
    obj.position.z = -len;
  } else {
    obj.rotation.y = Math.PI;
  }
}

export function trunnionWorldTransform(x, y, z, aDeg = 0, bDeg = 0, cDeg = 0, pivotZ = -38, kinematics = "AC_TABLE") {
  // Exact 1-to-1 JS counterpart of opencam.simulation.kinematics.trunnion_world_transform:
  // rel = (x, y, z - pivotZ) -> Rz(-C) -> Rx(-A) [AC_TABLE] or Ry(-B) [BC_TABLE] -> + (0, 0, pivotZ)
  const relX = Number(x || 0);
  const relY = Number(y || 0);
  const relZ = Number(z || 0) - Number(pivotZ || 0);

  const cRad = (-Number(cDeg || 0) * Math.PI) / 180;
  const cc = Math.cos(cRad);
  const sc = Math.sin(cRad);
  const cx = cc * relX - sc * relY;
  const cy = sc * relX + cc * relY;
  const cz = relZ;

  let tx = cx;
  let ty = cy;
  let tz = cz;
  if (kinematics === "AC_TABLE") {
    const aRad = (-Number(aDeg || 0) * Math.PI) / 180;
    const ca = Math.cos(aRad);
    const sa = Math.sin(aRad);
    ty = ca * cy - sa * cz;
    tz = sa * cy + ca * cz;
  } else if (kinematics === "BC_TABLE") {
    const bRad = (-Number(bDeg || 0) * Math.PI) / 180;
    const cb = Math.cos(bRad);
    const sb = Math.sin(bRad);
    tx = cb * cx + sb * cz;
    tz = -sb * cx + cb * cz;
  }
  return { x: tx, y: ty, z: tz + Number(pivotZ || 0) };
}

function _isMachineWorldSupported() {
  return Boolean(
    trunnionCradlePivot &&
    state.simPayload?.is_5axis &&
    (trunnionKinematics === "AC_TABLE" || trunnionKinematics === "BC_TABLE" || trunnionKinematics === "BC_HEAD_TABLE")
  );
}

function _resetWorkpieceTransform() {
  if (!workpiecePivot || !workpiecePlatter || !workpieceLocalOffset) return;
  workpiecePivot.position.set(0, 0, 0);
  workpiecePivot.rotation.set(0, 0, 0);
  workpiecePlatter.rotation.set(0, 0, 0);
  workpieceLocalOffset.position.set(0, 0, 0);
}

function _safeToolAxisVector(f, aRad = 0, bRad = 0, cRad = 0, kinematics = "NONE") {
  if (f && (f.ax != null || f.ay != null || f.az != null)) {
    const v = new THREE.Vector3(Number(f.ax || 0), Number(f.ay || 0), f.az != null ? Number(f.az) : 1);
    if (v.lengthSq() > 1e-12) {
      return v.normalize();
    }
  }
  if (kinematics === "AC_TABLE") {
    const sa = Math.sin(aRad);
    return new THREE.Vector3(sa * Math.sin(cRad), -sa * Math.cos(cRad), Math.cos(aRad)).normalize();
  }
  if (kinematics === "BC_TABLE" || kinematics === "BC_HEAD_TABLE" || kinematics === "B_HEAD_TURNMILL") {
    const sb = Math.sin(bRad);
    return new THREE.Vector3(sb * Math.cos(cRad), sb * Math.sin(cRad), Math.cos(bRad)).normalize();
  }
  return new THREE.Vector3(0, 0, 1);
}

function _syncMachineWorldControl() {
  const chk = document.getElementById("chkMachineWorld");
  const lbl = document.getElementById("lblMachineWorld");
  const supported = _isMachineWorldSupported();
  if (!supported) {
    state.machineWorldMode = false;
    _resetWorkpieceTransform();
  }
  if (chk) {
    chk.disabled = !supported;
    chk.checked = supported && Boolean(state.machineWorldMode);
  }
  if (lbl) {
    lbl.style.opacity = supported ? "1" : "0.45";
  }
}

export function setMachineWorldMode(enabled) {
  const supported = _isMachineWorldSupported();
  state.machineWorldMode = supported ? Boolean(enabled) : false;
  _syncMachineWorldControl();
  if (state.simPayload?.frames?.length) {
    updatePlaybackFrame(state.frameIdx || 0);
  } else {
    _resetWorkpieceTransform();
  }
}

function createCadSkyTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = 4;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  // Светлый инженерный CAD-фон в стиле СПРУТКАМ 20 / ENCY / Siemens NX 24
  const g = ctx.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0, isDark() ? "#202935" : "#cedae7");
  g.addColorStop(0.57, isDark() ? "#394655" : "#eaf0f6");
  g.addColorStop(1, isDark() ? "#28313c" : "#f8fafc");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 4, 256);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createBrushedMetalTexture() {
  if (_brushedMetalTex) return _brushedMetalTex;
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#c8c8c8";
  ctx.fillRect(0, 0, 256, 256);
  // Тонкие направленные штрихи сатинированной токарно-фрезерной обработки
  let seed = 1337;
  const nextRand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  for (let y = 0; y < 256; y++) {
    const v = Math.round(184 + (nextRand() - 0.5) * 46);
    ctx.fillStyle = `rgb(${v},${v},${v})`;
    ctx.fillRect(0, y, 256, 1);
  }
  for (let i = 0; i < 420; i++) {
    const x = Math.floor(nextRand() * 256);
    const y = Math.floor(nextRand() * 256);
    const w = 18 + Math.floor(nextRand() * 74);
    const v = Math.round(168 + nextRand() * 68);
    ctx.fillStyle = `rgba(${v},${v},${v},0.35)`;
    ctx.fillRect(x, y, w, 1);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  // Красный канал дает микрорельеф, зеленый управляет шириной блика.
  const pixels = ctx.getImageData(0, 0, 256, 256);
  const data = pixels.data;
  for (let i = 0; i < data.length; i += 4) {
    const grain = data[i] - 184 + (nextRand() - .5) * 20;
    data[i] = 128 + grain * 3.6;
    data[i + 1] = 196 + grain * 1.65;
  }
  ctx.putImageData(pixels, 0, 0);
  tex.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());
  _brushedMetalTex = tex;
  return tex;
}

function satinMetal(color, roughness) {
  const grain = createBrushedMetalTexture();
  return new THREE.MeshPhysicalMaterial({
    color, metalness: .8, roughness, roughnessMap: grain, bumpMap: grain,
    bumpScale: .034, anisotropy: .43, envMapIntensity: 1.12,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
  });
}

// Радиальная координата на торце сохраняет концентрический рисунок проточек.
function faceGrain(geometry, radius) {
  const { position, normal, uv } = geometry.attributes;
  const flat = geometry.type === "RingGeometry";
  for (let i = 0; i < position.count; i++) {
    if (!flat && Math.abs(normal.getY(i)) < .9) continue;
    const x = position.getX(i), y = flat ? position.getY(i) : position.getZ(i);
    uv.setXY(i, Math.atan2(y,x) / (2 * Math.PI), Math.hypot(x,y) / radius * 1.08);
  }
}

function getPartMetalPreset(materialKey) {
  const k = String(materialKey || "steel_45").toLowerCase();
  if (k.includes("alum") || k.includes("d16")) {
    return { color: 0xd9e1ea, metalness: 0.84, roughness: 0.25, envMapIntensity: 1.15 };
  }
  if (k.includes("brass") || k.includes("bronze")) {
    return { color: 0xd1bd88, metalness: 0.82, roughness: 0.27, envMapIntensity: 1.12 };
  }
  if (k.includes("titan") || k.includes("inconel")) {
    return { color: 0xb7bfc9, metalness: 0.80, roughness: 0.30, envMapIntensity: 1.08 };
  }
  if (k.includes("cast_iron")) {
    return { color: 0x9aa4b0, metalness: 0.65, roughness: 0.42, envMapIntensity: 0.92 };
  }
  // Сатинированная конструкционная / нержавеющая сталь по умолчанию
  return { color: 0xc4cbd4, metalness: 0.89, roughness: 0.39, envMapIntensity: 0.94 };
}

function buildStudioEnvMap(glRenderer) {
  const pmrem = new THREE.PMREMGenerator(glRenderer);
  const envScene = new THREE.Scene();
  // Полусферы в линейном HDR. Три рассеивателя и узкий контровой источник.
  const dome = new THREE.Mesh(new THREE.SphereGeometry(12, 32, 16), new THREE.ShaderMaterial({
    side: THREE.BackSide,
    vertexShader: `
      varying vec3 ray;
      void main() {
        ray = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      varying vec3 ray;
      float softbox(vec3 v, vec3 dir, vec2 halfSize) {
        vec3 n = normalize(dir);
        float z = dot(v, n);
        vec3 x = normalize(cross(vec3(0., 1., 0.), n));
        vec2 uv = vec2(dot(v, x), dot(v, cross(n, x))) / max(z, .001);
        vec2 d = abs(uv) / halfSize;
        return step(0., z) * (1. - smoothstep(.73, 1., max(d.x,d.y)));
      }
      void main() {
        vec3 v = normalize(ray);
        vec3 base = mix(vec3(.30,.275,.25), vec3(.32,.40,.52), smoothstep(-.4,.5,v.y));
        base += vec3(.48,.51,.56) * exp(-32. * pow(abs(v.y + .12), 2.));
        base += vec3(4.7,4.5,4.1) * softbox(v, vec3(.6,.78,.5), vec2(.88,.23));
        base += vec3(2.7,3.1,3.6) * softbox(v, vec3(-.8,.35,.4), vec2(.29,.85));
        base += vec3(2.6,2.65,2.75) * softbox(v, vec3(.3,-.68,.6), vec2(.84,.25));
        base += vec3(5.5,6.1,6.8) * softbox(v, vec3(-.18,.6,-1.), vec2(1.25,.105));
        gl_FragColor = vec4(base, 1.);
      }`,
  }));
  envScene.add(dome);
  const rt = pmrem.fromScene(envScene, 0.015);
  clearGroup(envScene);
  pmrem.dispose();
  return rt.texture;
}

export function initViewport({ onFrameChanged, onOperationAdded, onBeforeMutate, onRollbackMutate, onCollisionMarkerClick }) {
  onFrameChangedCallback = onFrameChanged;
  onOperationAddedCallback = onOperationAdded;
  onBeforeMutateCallback = onBeforeMutate || null;
  onRollbackMutateCallback = onRollbackMutate || null;
  onCollisionMarkerClickCallback = onCollisionMarkerClick || null;

  container = document.getElementById("viewport3d");
  scene = new THREE.Scene();
  scene.background = createCadSkyTexture();
  camera = new THREE.PerspectiveCamera(35, 1, 0.2, 2400);
  camera.position.set(162, 108, 166);

  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.91;
  container.appendChild(renderer.domElement);
  scene.environment = buildStudioEnvMap(renderer);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, 0, -28);

  // Сбалансированный 3-точечный студийный свет без провалов теней
  scene.add(new THREE.HemisphereLight(0xf8fafc, 0xbecbda, 1.06));
  const keyLight = new THREE.DirectionalLight(0xfffbf4, 1.48);
  keyLight.position.set(140, 175, 130);
  scene.add(keyLight);
  const fillLight = new THREE.DirectionalLight(0xd6e4f7, 1.02);
  fillLight.position.set(-145, 55, 110);
  scene.add(fillLight);
  const rimLight = new THREE.DirectionalLight(0xffffff, 1.1);
  rimLight.position.set(-40, 100, -160);
  scene.add(rimLight);

  _vcCubeEl = document.getElementById("viewCubeInner");
  _triadEls = {
    lx: document.getElementById("triadLineX"),
    ly: document.getElementById("triadLineY"),
    lz: document.getElementById("triadLineZ"),
    tx: document.getElementById("triadLblX"),
    ty: document.getElementById("triadLblY"),
    tz: document.getElementById("triadLblZ"),
  };

  workpiecePivot = new THREE.Group();
  workpiecePivot.name = "workpiecePivot";
  workpiecePlatter = new THREE.Group();
  workpiecePlatter.name = "workpiecePlatter";
  workpieceLocalOffset = new THREE.Group();
  workpieceLocalOffset.name = "workpieceLocalOffset";
  workpiecePivot.add(workpiecePlatter);
  workpiecePlatter.add(workpieceLocalOffset);

  grpPart = new THREE.Group();
  grpEdges = new THREE.Group();
  grpHighlight = new THREE.Group();
  grpStock = new THREE.Group();
  grpVise = new THREE.Group();
  grpChuck = new THREE.Group();
  grpSubSpindle = new THREE.Group();
  grpPaths = new THREE.Group();
  grpPathRapid = new THREE.Group();
  grpPathLeadIn = new THREE.Group();
  grpPathCut = new THREE.Group();
  grpPathRetract = new THREE.Group();
  grpActiveSegment = new THREE.Group();
  grpPaths.add(grpPathRapid, grpPathLeadIn, grpPathCut, grpPathRetract, grpActiveSegment);
  ground = new THREE.Group();
  scene.add(ground);
  grpHelpers = new THREE.Group();
  grpTool = new THREE.Group();
  grpToolCh2 = new THREE.Group();
  grpTool.name = "CH1";
  grpToolCh2.name = "CH2";
  grpCollisionMarker = new THREE.Group();
  grpMachineTree = new THREE.Group();
  grpMachineTree.name = "MachineDigitalTwinTree";
  grpRobotics = new THREE.Group();
  grpRobotics.name = "RoboticsCell3D";
  grpCadPreview = new THREE.Group();
  grpCadPreview.name = "CadPreview3D";

  workpieceLocalOffset.add(
    grpHelpers,
    grpPart,
    grpEdges,
    grpHighlight,
    grpStock,
    grpVise,
    grpPaths,
    grpCollisionMarker
  );

  scene.add(
    workpiecePivot,
    grpChuck,
    grpSubSpindle,
    grpMachineTree,
    grpRobotics,
    grpCadPreview,
    grpTool,
    grpToolCh2
  );

  raycaster = new THREE.Raycaster();
  raycaster.params.Line.threshold = 1.6;
  pointerNdc = new THREE.Vector2();

  new ResizeObserver(resizeViewport).observe(container);
  window.addEventListener("resize", resizeViewport);
  resizeViewport();
  bindPickingEvents();
  requestAnimationFrame(animate);
}

function resizeViewport() {
  const w = container.clientWidth || 640;
  const h = container.clientHeight || 480;
  if (camera.aspect === w / h && renderer.domElement.clientWidth === w && renderer.domElement.clientHeight === h) return;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}

function animate(ts) {
  requestAnimationFrame(animate);
  if (state.playing && state.simPayload?.frames?.length) {
    const speed = Number(document.getElementById("simSpeed")?.value || 4);
    if (ts - state.lastTick > 35) {
      state.lastTick = ts;
      const gantt = state.ganttPayload || state.simPayload?.multichannel_gantt;
      const hasDualTimeline = Boolean(gantt?.is_multichannel && gantt?.timeline_frames?.length);
      if (hasDualTimeline) {
        const totalT = Math.max(Number(gantt.parallel_cycle_time_sec || 0), 1e-6);
        const dtSec = 0.04 * speed;
        let nextT = Number(state.ganttTimeSec || 0) + dtSec;
        if (nextT >= totalT) {
          nextT = totalT;
          state.playing = false;
          const btn = document.getElementById("btnPlay");
          if (btn) {
            btn.textContent = t("btn_play");
            btn.classList.remove("is-playing");
          }
        }
        jumpToGanttTime(nextT, null, true);
      } else {
        let next = state.frameIdx + speed;
        if (next >= state.simPayload.frames.length) {
          next = 0;
          state.playing = false;
          const btn = document.getElementById("btnPlay");
          if (btn) {
            btn.textContent = t("btn_play");
            btn.classList.remove("is-playing");
          }
        }
        updatePlaybackFrame(next);
      }
    }
  }
  controls.update();
  camera.updateMatrixWorld();
  _updateViewCubeAndTriad();
  updateDatumScale();
  renderer.render(scene, camera);
}

function _recomputeSceneBounds() {
  const isMill = Boolean(state.simPayload?.is_mill_3axis || state.simPayload?.is_5axis);
  const groups = isMill ? [grpPart, grpStock, grpPaths, grpVise] : [grpPart, grpStock, grpPaths];
  const box = new THREE.Box3();
  for (const g of groups) {
    if (g && g.visible !== false && g.children.length) {
      box.expandByObject(g);
    }
  }
  if (!isMill && grpChuck && grpChuck.visible !== false && grpChuck.children.length && !box.isEmpty()) {
    const partSphere = new THREE.Sphere();
    box.getBoundingSphere(partSphere);
    if (partSphere.radius > 160) {
      box.expandByObject(grpChuck);
    }
  }
  if (!box.isEmpty()) {
    const center = new THREE.Vector3();
    const sphere = new THREE.Sphere();
    box.getCenter(center);
    box.getBoundingSphere(sphere);
    _sceneCenter.copy(center);
    _sceneRadius = Math.max(28, sphere.radius);
  }
}

export function fitCameraToScene(preset = "iso") {
  _recomputeSceneBounds();
  const isMill = Boolean(state.simPayload?.is_mill_3axis || state.simPayload?.is_5axis);
  if (isMill) {
    // На фрезерных станках ось шпинделя +Z направлена вертикально вверх (как в СПРУТКАМ 20)
    camera.up.set(0, 0, 1);
  } else {
    // На токарных станках ось шпинделя Z горизонтальна, +Y вверх
    camera.up.set(0, 1, 0);
  }
  // Учитываем высоту шпинделя и вынос револьверной головки в изометрии.
  const c = _sceneCenter.clone();
  if (preset === "iso" && state.simPayload?.kinematic_assembly) {
    if (isMill) {
      c.z += _sceneRadius * (state.simPayload?.is_5axis ? -0.06 : 0.24);
    } else {
      c.x += _sceneRadius * 0.80;
      c.y -= _sceneRadius * 0.10;
      c.z -= _sceneRadius * 0.4;
    }
  }
  const aspectScale = Math.max(1, (isMill ? 1.1 : 1.19) / camera.aspect);
  const millDistance = state.simPayload?.is_5axis ? 3.36 : 3.48;
  const scale = preset === "iso" ? (isMill ? millDistance : 5.12) : 3.5;
  const dist = aspectScale * Math.max(125, _sceneRadius * scale);
  camera.far = Math.max(2400, dist + 4 * _sceneRadius);
  camera.updateProjectionMatrix();
  if (isMill) {
    if (preset === "iso") {
      camera.position.set(c.x + dist * 0.72, c.y - dist * 0.78, c.z + dist * 0.62);
    } else if (preset === "side" || preset === "right") {
      camera.position.set(c.x + dist, c.y, c.z);
    } else if (preset === "left") {
      camera.position.set(c.x - dist, c.y, c.z);
    } else if (preset === "front") {
      camera.position.set(c.x, c.y - dist, c.z);
    } else if (preset === "back") {
      camera.position.set(c.x, c.y + dist, c.z);
    } else if (preset === "top") {
      camera.position.set(c.x, c.y - 0.01, c.z + dist);
    } else if (preset === "bottom") {
      camera.position.set(c.x, c.y - 0.01, c.z - dist);
    }
  } else {
    if (preset === "iso") {
      camera.position.set(c.x + dist * 0.48, c.y + dist * 0.56, c.z + dist * 0.87);
    } else if (preset === "side" || preset === "right") {
      camera.position.set(c.x + dist, c.y, c.z);
    } else if (preset === "left") {
      camera.position.set(c.x - dist, c.y, c.z);
    } else if (preset === "front") {
      camera.position.set(c.x, c.y, c.z + dist);
    } else if (preset === "back") {
      camera.position.set(c.x, c.y, c.z - dist);
    } else if (preset === "top") {
      camera.position.set(c.x, c.y + dist, c.z + 0.01);
    } else if (preset === "bottom") {
      camera.position.set(c.x, c.y - dist, c.z + 0.01);
    }
  }
  controls.target.copy(c);
  controls.update();
  _updateViewCubeAndTriad();
}

export function setCameraPreset(mode) {
  if (mode === "iso") { fitCameraToScene("iso"); return; }
  if (mode === "side" || mode === "right") { fitCameraToScene("right"); return; }
  if (mode === "left") { fitCameraToScene("left"); return; }
  if (mode === "front") { fitCameraToScene("front"); return; }
  if (mode === "back") { fitCameraToScene("back"); return; }
  if (mode === "top") { fitCameraToScene("top"); return; }
  if (mode === "bottom") { fitCameraToScene("bottom"); return; }
  controls.update();
  _updateViewCubeAndTriad();
}

export function setLayerVisibility(layer, visible) {
  if (layer === "chuck") {
    if (grpChuck) grpChuck.visible = visible;
    if (ground) ground.visible = visible;
    if (grpVise) grpVise.visible = visible;
    if (grpSubSpindle) grpSubSpindle.visible = visible;
    if (grpMachineTree) grpMachineTree.visible = visible;
    return;
  }
  if (layer === "tool") {
    const gantt = state.ganttPayload || state.simPayload?.multichannel_gantt;
    if (gantt?.is_multichannel && gantt?.timeline_frames?.length) {
      updateDualTurretAtTime(state.ganttTimeSec || 0);
    } else {
      if (grpTool) grpTool.visible = visible;
      if (grpToolCh2) grpToolCh2.visible = false;
    }
    return;
  }
  const map = { part: grpPart, edges: grpEdges, stock: grpStock, paths: grpPaths };
  if (layer === "stock") visible = visible && !document.getElementById("chkGougeMap").checked;
  if (map[layer]) map[layer].visible = visible;
  if (layer === "stock") updateIpwStatus();
}

export function setPathSubLayerVisibility(kind, visible) {
  state.pathVisibility[kind] = Boolean(visible);
  const map = {
    rapid: grpPathRapid,
    leadIn: grpPathLeadIn,
    cut: grpPathCut,
    retract: grpPathRetract,
    active: grpActiveSegment,
  };
  if (map[kind]) map[kind].visible = Boolean(visible);
}

// Сетка неподвижна в системе станка даже при повороте стола в режиме Machine World.
function buildGround(sim) {
  clearGroup(ground);
  const mill = sim.is_mill_3axis;
  const asm = sim.kinematic_assembly;
  const box = new THREE.Box3();
  if (mill) {
    if (asm?.has_trunnion) box.expandByObject(grpChuck);
    else box.expandByObject(grpVise);
  } else if (grpChuck.children.length) box.expandByObject(grpChuck.children[0]);
  if (box.isEmpty()) return;
  const size = box.getSize(new THREE.Vector3());
  const span = Math.max(size.x, size.y, size.z) * 3.3;
  const step = 10 * Math.max(1, Math.ceil(span / 1200));
  const footprint = new THREE.Vector2(size.x, mill ? size.y : size.z).multiplyScalar(.5);
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: {
      cells: { value: span / step }, dark: { value: Number(isDark()) },
      contact: { value: footprint.divideScalar(span) },
      kind: { value: !mill ? 0 : asm?.has_trunnion ? 2 : 1 },
    },
    vertexShader: `
      varying vec2 plane;
      void main() {
        plane = uv - 0.5;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec2 plane;
      uniform float cells, dark;
      uniform vec2 contact;
      uniform int kind;
      float footprintAO(vec2 p, vec2 halfSize, float blur) {
        vec2 d = max(abs(p) - halfSize, 0.);
        return exp(-dot(d, d) / (blur * blur));
      }
      void main() {
        vec2 pos = plane * cells;
        vec2 pixel = max(fwidth(pos), vec2(.0001));
        vec2 dist = abs(fract(pos + .5) - .5) / pixel;
        vec2 lines = (1. - smoothstep(vec2(.0), vec2(.9), dist))
                   * (1. - smoothstep(vec2(.18), vec2(.5), pixel));
        float fade = 1. - smoothstep(.12, .49, length(plane));
        float grid = .21 * fade * max(lines.x, lines.y);
        float ao = .23 * footprintAO(plane - vec2(.008,.005), contact * .88, .045);
        if (kind == 2) {
          vec2 feet = contact.x > contact.y ? vec2(contact.x - .011, 0.) : vec2(0., contact.y - .011);
          ao = .19 * exp(-dot(plane, plane) / .017)
             + .48 * footprintAO(abs(plane) - feet, vec2(.009,.016), .012);
        } else if (kind == 1) {
          ao += .34 * footprintAO(plane, contact * .985, .012);
        } else {
          ao += .42 * footprintAO(plane, contact * vec2(.22,1.), .024);
        }
        vec3 ink = mix(vec3(.22,.30,.4), vec3(.26,.35,.46), dark);
        float alpha = ao + grid * (1. - ao);
        vec3 shadow = mix(vec3(.046,.066,.10),vec3(.008,.012,.02),dark);
        gl_FragColor = vec4(mix(ink, shadow, ao / max(alpha, .001)), alpha);
        #include <colorspace_fragment>
      }`,
  });
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(span, span), mat);
  box.getCenter(plane.position);
  if (mill) plane.position.z = box.min.z - .15;
  else {
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = box.min.y - .15;
  }
  plane.renderOrder = -1;
  ground.add(plane);
  ground.visible = grpChuck.visible;
}

function buildCadHelpers(sim, setup) {
  clearGroup(grpHelpers);
  datum = null;
  if (!sim) return;
  if (!sim.is_mill_3axis) {
    // Осевая линия шпинделя Z (штрих-пунктир) для токарных деталей
    const zLen = (setup?.wcs?.part_z_length || 60) + 32;
    const axisPts = [new THREE.Vector3(0, 0, -zLen), new THREE.Vector3(0, 0, 26)];
    const axisGeom = new THREE.BufferGeometry().setFromPoints(axisPts);
    const axisMat = new THREE.LineDashedMaterial({
      color: 0x526478,
      dashSize: 5,
      gapSize: 2.5,
      transparent: true,
      opacity: 0.6,
    });
    const axisLine = new THREE.Line(axisGeom, axisMat);
    axisLine.computeLineDistances();
    grpHelpers.add(axisLine);
  }

  // 3D-триада рабочей системы координат (G54..G59) в точке нуля детали
  _buildWcsDatumTriad(sim, setup);
}

function _makeWcsLabelSprite(text) {
  const canvas = document.createElement("canvas");
  canvas.width = 184;
  canvas.height = 80;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = isDark() ? "#26394e" : "#f1f6fb";
  ctx.strokeStyle = isDark() ? "#88accf" : "#436687";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(4, 4);
  ctx.lineTo(160, 4);
  ctx.lineTo(180, 40);
  ctx.lineTo(160, 76);
  ctx.lineTo(4, 76);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = isDark() ? "#e1edfa" : "#193b5c";
  ctx.font = "600 46px Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 82, 38, 146);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.generateMipmaps = false;
  tex.minFilter = THREE.LinearFilter;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, toneMapped: false, depthTest: false, depthWrite: false });
  const sp = new THREE.Sprite(mat);
  sp.renderOrder = 26;
  return sp;
}

function _buildWcsDatumTriad(sim, setup) {
  const wcs = setup?.wcs || {};
  const dx = Number(wcs.datum_x || 0);
  const dy = Number(wcs.datum_y || 0);
  const dz = Number(wcs.datum_z || 0);
  const code = String(wcs.code || "G54");

  const span = sim?.is_mill_3axis
    ? Math.max(setup?.stock?.width || 80, setup?.stock?.depth || 80, setup?.stock?.height || 24)
    : Math.max(setup?.stock?.diameter || 40, setup?.wcs?.part_z_length || 60);
  const axisLen = Math.max(14, Math.min(44, span * 0.28));
  const headLen = axisLen * .26;
  const headWid = axisLen * .18;

  const triadGrp = new THREE.Group();
  triadGrp.name = "wcs_datum_triad";
  triadGrp.position.set(dx, dy, dz);

  const mkArrow = (dir, color) => {
    const arr = new THREE.Group();
    const material = new THREE.MeshBasicMaterial({ color, transparent: true, toneMapped: false, depthTest: false, depthWrite: false });
    const radius = axisLen * .026;
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, axisLen-headLen, 10), material);
    shaft.position.y = (axisLen-headLen) / 2;
    const cone = new THREE.Mesh(new THREE.ConeGeometry(headWid / 2, headLen, 18), material);
    cone.position.y = axisLen - headLen / 2;
    shaft.renderOrder = cone.renderOrder = 24;
    arr.add(shaft, cone);
    arr.quaternion.setFromUnitVectors(_viewAxisY, dir);
    return arr;
  };

  triadGrp.add(mkArrow(new THREE.Vector3(1, 0, 0), 0xdc2626));
  triadGrp.add(mkArrow(new THREE.Vector3(0, 1, 0), 0x16a34a));
  triadGrp.add(mkArrow(new THREE.Vector3(0, 0, 1), 0x2563eb));

  const dot = new THREE.Mesh(
    new THREE.SphereGeometry(Math.max(1.1, axisLen * 0.065), 12, 12),
    new THREE.MeshBasicMaterial({ color: 0x1b5e9f, transparent: true, depthTest: false, depthWrite: false })
  );
  dot.renderOrder = 25;
  triadGrp.add(dot);

  const label = _makeWcsLabelSprite(code);
  label.scale.set(axisLen * 1.38, axisLen * .60, 1);
  const leader = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(1, 0, 0)]),
    new THREE.LineBasicMaterial({ color: isDark() ? 0x87aaca : 0x59799a, transparent: true, depthTest: false, depthWrite: false })
  );
  leader.renderOrder = 23;
  leader.frustumCulled = false;
  triadGrp.add(leader);
  datum = { triadGrp, label, axisLen, leader, code, offset: new THREE.Vector3(), rotation: new THREE.Quaternion() };
  triadGrp.add(label);

  grpHelpers.add(triadGrp);
  window.__opencamWcsTriad = { code, x: dx, y: dy, z: dz, axisLen };
}

// Постоянный размер в пикселях и выноска в экранной плоскости, вне стрелок и зоны резания.
function updateDatumScale() {
  if (!datum) return;
  const { triadGrp, label, axisLen, leader, offset, rotation } = datum;
  triadGrp.getWorldPosition(offset).applyMatrix4(camera.matrixWorldInverse);
  const mmPerPixel = -2 * offset.z / (camera.projectionMatrix.elements[5] * (container.clientHeight || 1));
  triadGrp.visible = mmPerPixel > 0;
  if (!triadGrp.visible) return;
  triadGrp.scale.setScalar(datumPixels * mmPerPixel / axisLen);
  triadGrp.getWorldQuaternion(rotation).invert().multiply(camera.quaternion);
  if (state.simPayload?.is_mill_3axis) offset.set(-2.2, -2.35, 0);
  else offset.set(-2.35, -1.55, 0);
  // У крайних положений базы выноска остается в пределах поля чертежа.
  const frame = container.getBoundingClientRect();
  const anchor = triadGrp.getWorldPosition(labelAnchor).project(camera);
  const x = (anchor.x+1)*frame.width/2, y = (1-anchor.y)*frame.height/2;
  if (x >= 0 && x <= frame.width && y >= 0 && y <= frame.height) {
    if (x + offset.x * datumPixels < 28) offset.x *= -1;
    if (y - offset.y * datumPixels > frame.height - 14) offset.y *= -1;
  }
  offset.multiplyScalar(axisLen).applyQuaternion(rotation);
  label.position.copy(offset);
  const attr = leader.geometry.attributes.position;
  attr.setXYZ(1, offset.x, offset.y, offset.z);
  attr.needsUpdate = true;
}

export function refreshViewportTheme() {
  if (!scene) return;
  scene.background.dispose();
  scene.background = createCadSkyTexture();
  if (ground.children.length) ground.children[0].material.uniforms.dark.value = Number(isDark());
  if (datum) {
    const { label, code, leader } = datum;
    label.material.map.dispose();
    label.material.dispose();
    label.material = _makeWcsLabelSprite(code).material;
    leader.material.color.set(isDark() ? 0x87aaca : 0x59799a);
  }
  grpPaths.traverse((obj) => {
    const index = obj.material?.userData.pathIndex;
    if (index !== undefined) obj.material.color.set(pathColor(index));
  });
}

// Фаски только на визуальной модели оснастки. Наружные габариты остаются расчетными.
function fixtureBlock(w, d, h) {
  const b = Math.min(0.8, Math.min(w, d, h) * 0.08);
  const x = w / 2 - b;
  const y = d / 2 - b;
  const outline = new THREE.Shape();
  outline.moveTo(-x, -y);
  outline.lineTo(x, -y);
  outline.lineTo(x, y);
  outline.lineTo(-x, y);
  outline.closePath();
  const geometry = new THREE.ExtrudeGeometry(outline, {
    depth: h - 2 * b, bevelSegments: 1, bevelSize: b, bevelThickness: b,
  });
  geometry.center();
  const { uv, position, normal } = geometry.attributes;
  for (let i = 0; i < uv.count; i++) {
    const x = position.getX(i), y = position.getY(i), z = position.getZ(i);
    uv.setXY(i, (Math.abs(normal.getX(i)) > .7 ? y : x) / 80, (Math.abs(normal.getZ(i)) > .7 ? y : z) / 62);
  }
  return geometry;
}

function buildMachineFixtures(zFace = -58, outerDiam = 110, asm = null) {
  clearGroup(grpChuck);
  clearGroup(grpVise);
  clearGroup(grpSubSpindle);
  trunnionCradlePivot = null;
  trunnionPlatterGroup = null;
  trunnionKinematics = asm?.five_axis_kinematics || "NONE";
  trunnionPivotZ = asm?.trunnion_pivot_z ?? -38;

  const bodyMat = satinMetal(0x53606e, .46);
  const jawMat = satinMetal(0x96a2ad, .43);
  const accentMat = satinMetal(0x424d5b, .48);
  const slotMat = new THREE.MeshStandardMaterial({ color: 0x1b5e9f, metalness: 0.25, roughness: 0.42 });

  if (asm && asm.has_vise) {
    for (const bx of asm.fixture_boxes || []) {
      const sx = bx.bmax[0] - bx.bmin[0];
      const sy = bx.bmax[1] - bx.bmin[1];
      const sz = bx.bmax[2] - bx.bmin[2];
      const m = new THREE.Mesh(fixtureBlock(sx, sy, sz), bx.name.includes("jaw") ? jawMat : bodyMat);
      m.position.set(
        0.5 * (bx.bmin[0] + bx.bmax[0]),
        0.5 * (bx.bmin[1] + bx.bmax[1]),
        0.5 * (bx.bmin[2] + bx.bmax[2])
      );
      grpVise.add(m);
      addCrispEdges(m, grpVise, 0x141b24, 0.33, 25);
    }
    if (asm.has_trunnion) {
      const platterR = (asm.trunnion_diameter || 200) / 2;
      const platterH = asm.trunnion_platter_thickness_mm || 14;
      const pivotZ = asm.trunnion_pivot_z ?? -38;
      const yokeW = asm.trunnion_yoke_width_mm || 18;
      const yokeD = asm.trunnion_yoke_depth_mm || 36;
      const yokeH = asm.trunnion_yoke_height_mm || 62;
      const yokeZOff = asm.trunnion_yoke_z_offset_mm ?? 8;
      const isBC = trunnionKinematics === "BC_TABLE";
      const isTiltingTable = trunnionKinematics === "AC_TABLE" || trunnionKinematics === "BC_TABLE";

      if (isTiltingTable) {
        for (const side of [-1, 1]) {
          const pedestal = new THREE.Mesh(
            fixtureBlock(isBC ? 42 : 20, isBC ? 20 : 42, 48),
            accentMat
          );
          if (isBC) {
            pedestal.position.set(0, side * (platterR + 30), pivotZ - 14);
          } else {
            pedestal.position.set(side * (platterR + 30), 0, pivotZ - 14);
          }
          grpChuck.add(pedestal);
          addCrispEdges(pedestal, grpChuck, 0x141b24, 0.65, 20);
        }
      }

      trunnionCradlePivot = new THREE.Group();
      trunnionCradlePivot.name = "trunnionCradlePivot";
      trunnionCradlePivot.position.set(0, 0, pivotZ);

      if (isTiltingTable) {
        const bridge = new THREE.Mesh(
          fixtureBlock(isBC ? 32 : (platterR + 14) * 2, isBC ? (platterR + 14) * 2 : 32, 12),
          bodyMat
        );
        bridge.position.set(0, 0, -(platterH + 6));
        trunnionCradlePivot.add(bridge);

        for (const side of [-1, 1]) {
          const yoke = new THREE.Mesh(
            fixtureBlock(isBC ? yokeD : yokeW, isBC ? yokeW : yokeD, yokeH),
            bodyMat
          );
          if (isBC) {
            yoke.position.set(0, side * (platterR + 14), yokeZOff);
          } else {
            yoke.position.set(side * (platterR + 14), 0, yokeZOff);
          }
          trunnionCradlePivot.add(yoke);
        }
      }

      trunnionPlatterGroup = new THREE.Group();
      trunnionPlatterGroup.name = "trunnionPlatterGroup";
      const platter = new THREE.Mesh(new THREE.CylinderGeometry(platterR, platterR, platterH, 128), accentMat);
      faceGrain(platter.geometry, platterR);
      platter.rotation.x = Math.PI / 2;
      platter.position.z = -platterH * 0.5;
      trunnionPlatterGroup.add(platter);
      addCrispEdges(platter, trunnionPlatterGroup, 0x141b24, 0.6, 25);

      const slotX = new THREE.Mesh(new THREE.BoxGeometry(platterR * 1.85, 3.2, 1.4), jawMat);
      slotX.position.set(0, 0, 0.3);
      const slotY = new THREE.Mesh(new THREE.BoxGeometry(3.2, platterR * 1.85, 1.4), jawMat);
      slotY.position.set(0, 0, 0.3);
      const indexMark = new THREE.Mesh(new THREE.BoxGeometry(platterR * 0.35, 6.0, 2.2), slotMat);
      indexMark.position.set(platterR * 0.72, 0, 0.6);
      trunnionPlatterGroup.add(slotX, slotY, indexMark);

      trunnionCradlePivot.add(trunnionPlatterGroup);
      grpChuck.add(trunnionCradlePivot);
    }
    buildMachineTreeVisual(asm?.kinematic_tree || null);
    return;
  }

  const body = new THREE.Mesh(new THREE.CylinderGeometry(outerDiam / 2, outerDiam / 2, 34, 128), bodyMat);
  faceGrain(body.geometry, outerDiam / 2);
  body.rotation.x = Math.PI / 2;
  body.position.z = zFace - 17;
  grpChuck.add(body);
  addCrispEdges(body, grpChuck, 0x141b24, 0.68, 28);

  // Кольцо-бурт на торце токарного патрона для чёткой читаемости
  const collar = new THREE.Mesh(new THREE.CylinderGeometry(outerDiam * 0.44, outerDiam * 0.46, 3, 128), accentMat);
  faceGrain(collar.geometry, outerDiam / 2);
  collar.rotation.x = Math.PI / 2;
  collar.position.z = zFace - 1.2;
  grpChuck.add(collar);
  // Концентрические проточки и радиальные направляющие кулачков.
  const groove = new THREE.MeshStandardMaterial({ color: 0x151c24, metalness: 0.76, roughness: 0.37 });
  for (const fraction of [0.25, 0.38, 0.42]) {
    const radius = outerDiam * fraction;
    const ring = new THREE.Mesh(new THREE.RingGeometry(radius - 0.3, radius, 128), groove);
    ring.position.z = zFace + 0.32;
    grpChuck.add(ring);
  }

  for (let i = 0; i < 3; i++) {
    const ang = (i * 2 * Math.PI) / 3;
    const guide = new THREE.Mesh(fixtureBlock(16, outerDiam * 0.31, 1.4), groove);
    guide.rotation.z = ang + Math.PI / 2;
    guide.position.set(Math.cos(ang) * outerDiam * 0.29, Math.sin(ang) * outerDiam * 0.29, zFace);
    grpChuck.add(guide);
    const jaw = new THREE.Mesh(fixtureBlock(14, 24, 22), jawMat);
    const r = outerDiam * 0.28;
    jaw.position.set(Math.cos(ang) * r, Math.sin(ang) * r, zFace + 4);
    jaw.rotation.z = ang + Math.PI / 2;
    grpChuck.add(jaw);
    addCrispEdges(jaw, grpChuck, 0x141b24, 0.36, 25);
  }

  if (asm && asm.has_sub_spindle) {
    const subR = outerDiam * 0.42;
    const subBody = new THREE.Mesh(new THREE.CylinderGeometry(subR, subR, 52, 36), accentMat);
    subBody.rotation.x = Math.PI / 2;
    subBody.position.z = 26;
    grpSubSpindle.add(subBody);
    addCrispEdges(subBody, grpSubSpindle, 0x141b24, 0.65, 28);

    for (let i = 0; i < 3; i++) {
      const ang = (i * 2 * Math.PI) / 3;
      const jaw = new THREE.Mesh(fixtureBlock(12, 20, 14), jawMat);
      const jr = subR * 0.62;
      jaw.position.set(Math.cos(ang) * jr, Math.sin(ang) * jr, -7);
      jaw.rotation.z = ang + Math.PI / 2;
      grpSubSpindle.add(jaw);
      addCrispEdges(jaw, grpSubSpindle, 0x141b24, 0.33, 25);
    }
    const initW = state.ganttPayload?.subspindle_home_w ?? 125;
    grpSubSpindle.position.set(0, 0, initW);
  } else if (asm && asm.has_tailstock) {
    const quill = new THREE.Mesh(new THREE.ConeGeometry(11, 28, 24), jawMat);
    quill.rotation.x = -Math.PI / 2;
    quill.position.z = (asm.tailstock_z || 125) - 18;
    const tailBody = new THREE.Mesh(new THREE.CylinderGeometry(20, 22, 42, 24), bodyMat);
    tailBody.rotation.x = Math.PI / 2;
    tailBody.position.z = (asm.tailstock_z || 125) + 12;
    grpChuck.add(quill, tailBody);
  }
  buildMachineTreeVisual(asm?.kinematic_tree || null);
}

export function buildMachineTreeVisual(treeSpec) {
  if (!grpMachineTree) return;
  clearGroup(grpMachineTree);
  _machineTreeNodes = new Map();
  _machineTreeSpec = treeSpec || null;
  if (!treeSpec || !Array.isArray(treeSpec.nodes) || !treeSpec.nodes.length) {
    window.__opencamMachineTreeState = { active: false, nodeCount: 0, machineKey: "" };
    return;
  }

  const deg2rad = Math.PI / 180;
  // Standard procedural machines already render rich PBR chuck/vise/turret/trunnion meshes;
  // draw procedural fallback boxes only for explicit extra attachments (steady rest), while always
  // rendering full user-imported STEP/STL machine assembly meshes (`hasCustomMesh`).
  const skipBoxesRoles = new Set([
    "bed",
    "enclosure",
    "table",
    "workpiece",
    "fixture",
    "spindle_head",
    "turret",
    "turret_neighbor_tool",
    "subspindle",
    "sub_spindle",
    "tailstock",
    "cradle_a",
    "cradle_b",
    "rotary_c",
  ]);

  for (const spec of treeSpec.nodes) {
    const staticGrp = new THREE.Group();
    staticGrp.name = `mt_static_${spec.id}`;
    const org = spec.origin_mm || [0, 0, 0];
    const rot = spec.rotation_deg || [0, 0, 0];
    staticGrp.position.set(Number(org[0] || 0), Number(org[1] || 0), Number(org[2] || 0));
    staticGrp.rotation.set(
      Number(rot[0] || 0) * deg2rad,
      Number(rot[1] || 0) * deg2rad,
      Number(rot[2] || 0) * deg2rad,
      "XYZ"
    );

    const jointGrp = new THREE.Group();
    jointGrp.name = `mt_joint_${spec.id}`;
    staticGrp.add(jointGrp);

    const role = String(spec.role || "custom");
    const hasCustomMesh = Array.isArray(spec.mesh_vertices) && spec.mesh_vertices.length >= 9 && Array.isArray(spec.mesh_indices) && spec.mesh_indices.length >= 3;
    const baseHex = typeof spec.color_hex === "string" && spec.color_hex.startsWith("#")
      ? parseInt(spec.color_hex.slice(1), 16)
      : 0x4b5563;

    if (hasCustomMesh) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(spec.mesh_vertices, 3));
      geo.setIndex(spec.mesh_indices);
      geo.computeVertexNormals();
      const mat = role === "enclosure"
        ? new THREE.MeshStandardMaterial({ color: baseHex, transparent: true, opacity: 0.14, depthWrite: false, roughness: 0.6, metalness: 0.2 })
        : satinMetal(role === "bed" ? 0x6b7a8c : baseHex, 0.42);
      const mesh = new THREE.Mesh(geo, mat);
      jointGrp.add(mesh);
      addCrispEdges(mesh, jointGrp, 0x1b2430, role === "enclosure" ? 0.22 : 0.45, 28);
    } else if (!skipBoxesRoles.has(role) && Array.isArray(spec.boxes) && spec.boxes.length) {
      const isEnclosure = role === "enclosure";
      const isBed = role === "bed";
      const mat = isEnclosure
        ? new THREE.MeshBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.04, depthWrite: false })
        : isBed
          ? new THREE.MeshStandardMaterial({ color: 0x3b4654, transparent: true, opacity: 0.28, roughness: 0.65, metalness: 0.45 })
          : satinMetal(baseHex, 0.44);

      for (const bx of spec.boxes) {
        const bmin = bx.min || [0, 0, 0];
        const bmax = bx.max || [0, 0, 0];
        const sx = Math.max(0.5, Math.abs(bmax[0] - bmin[0]));
        const sy = Math.max(0.5, Math.abs(bmax[1] - bmin[1]));
        const sz = Math.max(0.5, Math.abs(bmax[2] - bmin[2]));
        const geo = new THREE.BoxGeometry(sx, sy, sz);
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(
          0.5 * (bmin[0] + bmax[0]),
          0.5 * (bmin[1] + bmax[1]),
          0.5 * (bmin[2] + bmax[2])
        );
        if (!isEnclosure) {
          jointGrp.add(mesh);
        }
        const edgeOp = isEnclosure ? 0.14 : (isBed ? 0.22 : 0.42);
        const edgeLines = new THREE.LineSegments(
          new THREE.EdgesGeometry(geo, 25),
          new THREE.LineBasicMaterial({ color: isEnclosure ? 0x64748b : 0x1b2430, transparent: true, opacity: edgeOp })
        );
        edgeLines.position.copy(mesh.position);
        jointGrp.add(edgeLines);
      }
    }

    _machineTreeNodes.set(spec.id, { spec, staticGrp, jointGrp });
  }

  for (const spec of treeSpec.nodes) {
    const entry = _machineTreeNodes.get(spec.id);
    if (!entry) continue;
    const parentEntry = spec.parent_id ? _machineTreeNodes.get(spec.parent_id) : null;
    if (parentEntry) {
      parentEntry.jointGrp.add(entry.staticGrp);
    } else {
      grpMachineTree.add(entry.staticGrp);
    }
  }

  window.__opencamMachineTreeState = {
    active: true,
    nodeCount: treeSpec.nodes.length,
    pairCount: Array.isArray(treeSpec.collision_pairs) ? treeSpec.collision_pairs.length : 0,
    machineKey: treeSpec.machine_key || "",
    frameIdx: 0,
  };
}

function updateMachineTreePose(frame, dualKf = null) {
  if (!_machineTreeSpec || !_machineTreeNodes.size || !frame) return;
  const asm = state.simPayload?.kinematic_assembly;
  const isTurret = Boolean(asm?.has_turret);
  const isTrunnion = Boolean(asm?.has_trunnion && (trunnionKinematics === "AC_TABLE" || trunnionKinematics === "BC_TABLE"));
  let fx = Number(frame.x || 0);
  let fy = Number(frame.y || 0);
  let fz = Number(frame.z || 0);
  const fw = Number(dualKf?.subspindle_w ?? frame.w ?? 0);
  const fa = Number(frame.a || 0);
  const fb = Number(frame.b || 0);
  const fc = Number(frame.c || 0);
  const activeStation = Number(frame.tool_number || 1);

  if (isTurret) {
    fx = Math.hypot(fx, fy);
    fy = 0;
  } else if (isTrunnion && (Math.abs(fa) > 1e-3 || Math.abs(fb) > 1e-3 || Math.abs(fc) > 1e-3)) {
    const pm = trunnionWorldTransform(fx, fy, fz, fa, fb, fc, trunnionPivotZ, trunnionKinematics);
    fx = pm.x;
    fy = pm.y;
    fz = pm.z;
  }

  const deg2rad = Math.PI / 180;
  for (const { spec, jointGrp } of _machineTreeNodes.values()) {
    const s = Number(spec.joint_scale ?? 1.0);
    jointGrp.position.set(0, 0, 0);
    jointGrp.rotation.set(0, 0, 0);
    switch (spec.joint) {
      case "linear_x":
        jointGrp.position.x = fx * s;
        break;
      case "linear_y":
        jointGrp.position.y = fy * s;
        break;
      case "linear_z":
        jointGrp.position.z = fz * s;
        break;
      case "linear_w":
        jointGrp.position.z = fw * s;
        break;
      case "rotary_a":
        jointGrp.rotation.x = fa * s * deg2rad;
        break;
      case "rotary_b":
        jointGrp.rotation.y = fb * s * deg2rad;
        break;
      case "rotary_c":
        jointGrp.rotation.z = fc * s * deg2rad;
        break;
      case "turret_index": {
        const st = Math.max(1, Number(spec.turret_stations || 12));
        jointGrp.rotation.z = -(activeStation * (360 / st) * s) * deg2rad;
        break;
      }
      default:
        break;
    }
    if (spec.role === "turret_neighbor_tool" && spec.station_index != null) {
      jointGrp.visible = Number(spec.station_index) !== activeStation;
    }
  }
  if (window.__opencamMachineTreeState) {
    window.__opencamMachineTreeState.frameIdx = state.frameIdx;
  }
}

function buildToolVisual(group, frame) {
  if (!frame || group.userData.toolNumber === frame.tool_number) return;
  const asm = state.simPayload.kinematic_assembly;
  const tool = state.project?.tools?.find(t => t.number === frame.tool_number) || {
    live_tool: frame.live_tool, diameter: (frame.tool_radius || 3) * 2,
    category: frame.is_ball ? "ballmill" : frame.motion === "drill" ? "drill" : "endmill",
    flute_length: asm?.flute_length_mm, tip_angle_deg: frame.tip_angle_deg,
  };
  const isLive = state.simPayload.is_mill_3axis || frame.live_tool || tool.live_tool || tool.category === "drill";
  clearGroup(group);
  group.userData.toolNumber = frame.tool_number;
  const shankMat = satinMetal(0x626f7e, .38);
  const headMat = satinMetal(0x354150, .42);
  if (isLive) {
    addRotaryTool(group, tool, shankMat, headMat);
  } else {
    addInsert(group, tool, headMat, shankMat);
    const shank = new THREE.Mesh(fixtureBlock(30, 10, 10), headMat);
    shank.position.set(26, -1.6, 0);
    const turretR = (asm?.turret_disk_radius || 90) * .36 * (group === grpToolCh2 ? .85 : 1);
    const turret = new THREE.Mesh(new THREE.CylinderGeometry(turretR, turretR, 22, 12), headMat);
    faceGrain(turret.geometry, turretR);
    turret.rotation.x = Math.PI / 2;
    turret.position.set(40 + turretR, 0, -4);
    group.add(shank, turret);
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(turretR * 0.69, turretR * 0.73, 1, 96), shankMat);
    faceGrain(hub.geometry, turretR);
    hub.rotation.x = Math.PI / 2;
    hub.position.copy(turret.position);
    hub.position.z += 11.5;
    group.add(hub);
    // Обработанные посадочные поверхности и концентрические канавки револьверной головки.
    const rimMat = satinMetal(0xb0bec9, .3);
    for (const [inner, outer, z, material] of [
      [.715, .74, 11.15, rimMat], [.61, .62, 12.04, headMat],
      [.30, .315, 12.05, headMat], [.21, .29, 12.06, rimMat], [0, .21, 12.08, headMat],
    ]) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(turretR * inner, turretR * outer, 96), material);
      faceGrain(ring.geometry, turretR);
      ring.position.copy(turret.position);
      ring.position.z += z;
      group.add(ring);
    }
    addCrispEdges(hub, group, 0x141b24, 0.5);
    const socketMat = new THREE.MeshStandardMaterial({ color: 0x1d2530, roughness: 0.48, metalness: 0.55 });
    for (let i = 0; i < 12; i++) {
      const a = i * Math.PI / 6;
      const socket = new THREE.Mesh(new THREE.CylinderGeometry(2.3, 2.65, .7, 6), socketMat);
      socket.rotation.x = Math.PI / 2;
      socket.position.set(turret.position.x + Math.cos(a) * turretR * 0.84, Math.sin(a) * turretR * 0.84, 7.25);
      const washer = new THREE.Mesh(new THREE.RingGeometry(2.2, 3.1, 32), rimMat);
      washer.position.copy(socket.position);
      washer.position.z -= .2;
      group.add(washer, socket);
    }
    addCrispEdges(shank, group, 0x141b24, 0.33, 25);
    addCrispEdges(turret, group, 0x141b24, 0.65, 22);
  }
}

function updateIpwStatus() {
  const tag = document.getElementById("ipwState");
  tag.hidden = !(grpStock.visible && window.__opencamLiveIpwState?.active);
}

function _ensureStockMaterials() {
  if (!_stockMat) {
    _stockMat = new THREE.MeshStandardMaterial({
      color: 0x78a5c1,
      metalness: 0.22,
      roughness: 0.36,
      transparent: true,
      opacity: 0.19,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
  }
  if (!_stockWireMat) {
    _stockWireMat = new THREE.LineBasicMaterial({ color: 0x436c89, transparent: true, opacity: 0.18 });
  }
}

function _rebuildStockWireframe() {
  if (!_stockMeshObj || !_stockMeshObj.geometry || !grpStock) return;
  if (_stockWireObj) {
    _stockWireObj.geometry?.dispose();
    grpStock.remove(_stockWireObj);
    _stockWireObj = null;
  }
  _ensureStockMaterials();
  const stockEdges = new THREE.EdgesGeometry(_stockMeshObj.geometry, 50);
  _stockWireObj = new THREE.LineSegments(stockEdges, _stockWireMat);
  _stockWireObj.renderOrder = 1;
  grpStock.add(_stockWireObj);
}

function updateStockMesh(vertices, indices, { deferWireframe = false } = {}) {
  clearTimeout(_stockWireTimer);
  if (!vertices || !vertices.length) {
    if (_stockMeshObj) {
      _stockMeshObj.geometry?.dispose();
      grpStock.remove(_stockMeshObj);
      _stockMeshObj = null;
    }
    if (_stockWireObj) {
      _stockWireObj.geometry?.dispose();
      grpStock.remove(_stockWireObj);
      _stockWireObj = null;
    }
    return;
  }

  _ensureStockMaterials();
  const geom = new THREE.BufferGeometry();
  const posAttr =
    vertices instanceof Float32Array
      ? new THREE.Float32BufferAttribute(vertices, 3)
      : new THREE.Float32BufferAttribute(Float32Array.from(vertices), 3);
  geom.setAttribute("position", posAttr);
  if (indices instanceof Uint32Array) {
    geom.setIndex(new THREE.Uint32BufferAttribute(indices, 1));
  } else if (indices instanceof Uint16Array) {
    geom.setIndex(new THREE.Uint16BufferAttribute(indices, 1));
  } else if (Array.isArray(indices)) {
    geom.setIndex(indices);
  }
  geom.computeVertexNormals();

  if (_stockMeshObj) {
    _stockMeshObj.geometry?.dispose();
    _stockMeshObj.geometry = geom;
  } else {
    _stockMeshObj = new THREE.Mesh(geom, _stockMat);
    _stockMeshObj.renderOrder = 1;
    grpStock.add(_stockMeshObj);
  }

  // Силуэтный каркас перестраиваем мгновенно на паузе/остановке и отложенно при быстром проигрывании
  if (deferWireframe) {
    if (_stockWireObj) {
      _stockWireObj.geometry?.dispose();
      grpStock.remove(_stockWireObj);
      _stockWireObj = null;
    }
    _stockWireTimer = setTimeout(() => {
      if (!state.playing) _rebuildStockWireframe();
    }, 170);
  } else {
    _rebuildStockWireframe();
  }
}

function _computeMarkerScale() {
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  let extent = 80;
  if (setup?.stock) {
    extent = Math.max(
      Number(setup.stock.width || 0),
      Number(setup.stock.depth || 0),
      Number(setup.stock.height || 0),
      Number(setup.stock.diameter || 0),
      Number(setup.wcs?.part_z_length || 0),
      10
    );
  } else if (state.partMeshPayload?.bbox_min && state.partMeshPayload?.bbox_max) {
    const mn = state.partMeshPayload.bbox_min;
    const mx = state.partMeshPayload.bbox_max;
    extent = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 10);
  }
  return Math.max(0.8, Math.min(10.0, extent * 0.03));
}

let activePath = null;
const cutDirections = new Map();
const frameByOperation = new Map();

// Редкая выборка кадров с разносом соседних стрелок на частых проходах.
function showCutDirections(opId) {
  if (!activePath || activePath.opId === opId) return;
  const { arrows } = activePath;
  activePath.opId = opId;
  arrows.count = 0;
  const candidates = cutDirections.get(opId) || [];
  const frames = state.simPayload.frames;
  const stride = Math.max(1, Math.floor(candidates.length / 96));
  const spacing = _computeMarkerScale() * 6;
  const placed = [];
  const transform = new THREE.Object3D();
  for (let i = 0; i < candidates.length && placed.length < 12; i += stride) {
    const index = candidates[i];
    const p = new THREE.Vector3().copy(frames[index-1]);
    const q = new THREE.Vector3().copy(frames[index]);
    const center = p.clone().lerp(q, .6);
    if (placed.some(other => center.distanceToSquared(other) < spacing * spacing)) continue;
    placed.push(center);
    transform.position.copy(center);
    transform.quaternion.setFromUnitVectors(_viewAxisY, q.clone().sub(p).normalize());
    transform.updateMatrix();
    arrows.setMatrixAt(arrows.count++, transform.matrix);
  }
  arrows.instanceMatrix.needsUpdate = true;
  arrows.computeBoundingSphere();
}

function _updateActiveFrameHighlight(frames, idx) {
  if (!activePath || !frames.length || idx < 0 || idx >= frames.length) return;
  const cur = frames[idx];
  showCutDirections(cur.op_id);
  const prev = frames[Math.max(0, idx-1)];
  const { dot, segment } = activePath;
  const p0 = new THREE.Vector3(prev.x, prev.y, prev.z);
  dot.position.set(cur.x, cur.y, cur.z);
  const direction = dot.position.clone().sub(p0);
  segment.visible = direction.lengthSq() > 1e-6;
  if (segment.visible) {
    segment.position.copy(p0).lerp(dot.position, .5);
    segment.scale.y = direction.length();
    segment.quaternion.setFromUnitVectors(_viewAxisY, direction.normalize());
  }
  grpActiveSegment.visible = Boolean(state.pathVisibility.active);
}

export function highlightCollisionPoint(collision, focusCamera = true) {
  clearGroup(grpCollisionMarker);
  if (!collision) return;
  const isLimit = collision.code === "ROTARY_LIMIT_EXCEEDED";
  const color = isLimit ? 0xf59e0b : 0xdc2626;
  const isLatheDiam =
    state.simPayload &&
    !state.simPayload.is_mill_3axis &&
    (collision.code === "CHUCK_COLLISION" || collision.code === "RAPID_IN_STOCK");
  const cx = isLatheDiam ? Number(collision.x || 0) * 0.5 : Number(collision.x || 0);
  const cy = Number(collision.y || 0);
  const cz = Number(collision.z || 0);
  const r = _computeMarkerScale();

  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(r, 20, 20),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.78, depthTest: false })
  );
  sphere.position.set(cx, cy, cz);

  const ring = new THREE.Mesh(
    new THREE.RingGeometry(r * 1.4, r * 1.85, 28),
    new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity: 0.9, depthTest: false })
  );
  ring.position.set(cx, cy, cz);

  const arm = r * 2.3;
  const crossPts = [
    new THREE.Vector3(cx - arm, cy, cz), new THREE.Vector3(cx + arm, cy, cz),
    new THREE.Vector3(cx, cy - arm, cz), new THREE.Vector3(cx, cy + arm, cz),
    new THREE.Vector3(cx, cy, cz - arm), new THREE.Vector3(cx, cy, cz + arm),
  ];
  const cross = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(crossPts),
    new THREE.LineBasicMaterial({ color, depthTest: false })
  );
  grpCollisionMarker.add(sphere, ring, cross);

  if (focusCamera && controls) {
    if (state.machineWorldMode && _isMachineWorldSupported() && state.simPayload?.frames?.length) {
      const cf = state.simPayload.frames[state.frameIdx || 0] || {};
      const wm = trunnionWorldTransform(
        cx,
        cy,
        cz,
        Number(cf.a || 0),
        Number(cf.b || 0),
        Number(cf.c || 0),
        trunnionPivotZ,
        trunnionKinematics
      );
      controls.target.set(wm.x, wm.y, wm.z);
    } else {
      controls.target.set(cx, cy, cz);
    }
    controls.update();
  }
}

export function renderSliderCollisionMarkers() {
  const track = document.getElementById("simCollisionTrack");
  const prevBtn = document.getElementById("btnPrevIssue");
  const nextBtn = document.getElementById("btnNextIssue");
  if (!track) return;
  track.innerHTML = "";
  const sim = state.simPayload;
  const frames = sim?.frames || [];
  const collisions = sim?.collisions || [];
  const hasIssues = collisions.length > 0 && frames.length > 0;
  if (prevBtn) prevBtn.style.display = hasIssues ? "inline-block" : "none";
  if (nextBtn) nextBtn.style.display = hasIssues ? "inline-block" : "none";
  if (!hasIssues) return;

  const isRu = getLang() !== "en";
  const denom = Math.max(frames.length - 1, 1);
  collisions.forEach((c, idx) => {
    const startIdx = Math.max(0, Math.min(denom, Number(c.frame_index ?? c.block_index ?? 0)));
    const endIdx = Math.max(startIdx, Math.min(denom, Number(c.frame_end_index ?? startIdx)));
    const leftPct = (100 * startIdx) / denom;
    const widthPct = Math.max(1.2, (100 * (endIdx - startIdx + 1)) / frames.length);
    const el = document.createElement("div");
    const isLimit = c.code === "ROTARY_LIMIT_EXCEEDED";
    el.className = `sim-collision-marker ${isLimit ? "marker-limit" : "marker-collision"}`;
    el.style.left = `${Math.min(98.8, leftPct)}%`;
    el.style.width = `${Math.min(100 - leftPct, widthPct)}%`;
    el.dataset.issueIdx = String(idx);
    el.title = `${c.code} (${isRu ? "кадр" : "frame"} ${startIdx + 1}${endIdx > startIdx ? `–${endIdx + 1}` : ""}): ${c.message}`;
    el.addEventListener("click", () => {
      if (onCollisionMarkerClickCallback) {
        onCollisionMarkerClickCallback(c, idx);
      } else {
        updatePlaybackFrame(startIdx);
        highlightCollisionPoint(c, true);
      }
    });
    track.appendChild(el);
  });
}

export function clearSelectionUI() {
  state.selectedFaceId = null;
  state.selectedEdgeId = null;
  state.selectedFaceIds = [];
  state.selectedEdgeIds = [];
  state.selectedChainResult = null;
  clearGroup(grpHighlight);
  const box = document.getElementById("faceInspector");
  if (!box) return;
  box.classList.remove("picked");
  document.getElementById("faceTitle").textContent = t("face_picker_title");
  document.getElementById("faceDetails").textContent = t("face_picker_hint");
  document.getElementById("faceActions").innerHTML = "";
}

function _formatNormalSummary(faceInfo, isRu) {
  const cls = String(faceInfo.normal_class || "");
  const tilt = Number(faceInfo.tilt_angle_deg ?? 0);
  if (cls === "z_planar" || (!cls && Math.abs(faceInfo.normal?.[2] ?? 0) > 0.99)) {
    return isRu ? "Нормаль Z (торцевая)" : "Normal Z (planar)";
  }
  if (cls === "axial") {
    return isRu ? "Ось Z (осевая)" : "Axis Z (axial)";
  }
  if (cls === "vertical") {
    return isRu ? "Вертикальная (90°)" : "Vertical (90°)";
  }
  return isRu ? `Наклонная 3+2 (${tilt.toFixed(1)}°)` : `Tilted 3+2 (${tilt.toFixed(1)}°)`;
}

function _getSelectedOperation() {
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  if (!setup?.operations?.length) return null;
  return setup.operations.find((o) => o.id === state.selectedOpId) || null;
}

function _filterSuggestedOpsForMachine(rawOps, faceInfo, isMill) {
  const uniq = [];
  const push = (k) => {
    if (k && !uniq.includes(k)) uniq.push(k);
  };
  if (isMill) {
    const allowedMill = new Set([
      "lathe_face",
      "mill_2d_pocket",
      "mill_2d_contour",
      "mill_hsm_adaptive",
      "mill_rest_machining",
      "mill_chamfer",
      "lathe_drill",
      "mill_3plus2_indexed",
      "mill_3d_constant_scallop",
      "mill_3d_dropcutter",
      "mill_5axis_surface",
      "mill_5axis_swarf",
      "mill_curved_engrave",
    ]);
    for (const opKey of rawOps || []) {
      if (allowedMill.has(opKey)) push(opKey);
    }
    if (faceInfo.surface_type === "plane" && faceInfo.normal_class === "z_planar") {
      push("lathe_face");
      push("mill_2d_pocket");
      push("mill_2d_contour");
      push("mill_chamfer");
    } else if (faceInfo.normal_class === "tilted") {
      push("mill_3plus2_indexed");
    }
  } else {
    for (const opKey of rawOps || []) push(opKey);
  }
  return uniq.slice(0, 6);
}

function _opButtonLabel(opKey, isMill, isRu) {
  if (opKey === "lathe_face") return isRu ? (isMill ? "+ Торцевание" : "+ Торец") : "+ Facing";
  if (opKey === "lathe_drill") return isRu ? "+ Отверстие" : "+ Drill Hole";
  if (opKey === "mill_3plus2_indexed") return isRu ? "+ 3+2 Грань" : "+ 3+2 Face";
  if (opKey === "mill_chamfer") return isRu ? "+ Фаска" : "+ Chamfer";
  if (opKey === "mill_2d_pocket") return isRu ? "+ Карман" : "+ Pocket";
  if (opKey === "mill_2d_contour") return isRu ? "+ Контур" : "+ Contour";
  return OP_LABELS[opKey] || `+ ${opKey}`;
}

async function _bindPickedGeometryToSelectedOp({
  faceId = null,
  edgeId = null,
  faceIds = null,
  edgeChainIds = null,
}) {
  const isRu = getLang() !== "en";
  const op = _getSelectedOperation();
  if (!state.projectId || !state.activeSetupId || !op) {
    window.dispatchEvent(
      new CustomEvent("opencam:error", {
        detail: isRu ? "Сначала выберите операцию в дереве техпроцесса" : "Select an operation in the tree first",
      })
    );
    return;
  }
  const fIds = Array.isArray(faceIds) && faceIds.length ? faceIds : (faceId != null ? [faceId] : []);
  const eIds = Array.isArray(edgeChainIds) && edgeChainIds.length ? edgeChainIds : (edgeId != null ? [edgeId] : []);
  let pushed = false;
  try {
    const geomLbl = fIds.length > 1
      ? (isRu ? `грани [${fIds.join(", ")}]` : `faces [${fIds.join(", ")}]`)
      : fIds.length === 1
        ? (isRu ? `грань №${fIds[0]}` : `face #${fIds[0]}`)
        : eIds.length > 1
          ? (isRu ? `цепочку из ${eIds.length} кромок` : `edge chain (${eIds.length})`)
          : (isRu ? `кромку №${eIds[0]}` : `edge #${eIds[0]}`);
    onBeforeMutateCallback?.(
      `${isRu ? "Ограничить операцию" : "Bind operation"} ${translateOpName(op.name)} (${geomLbl})`
    );
    pushed = true;
    const payload = {};
    if (fIds.length === 1) payload.face_id = fIds[0];
    if (fIds.length >= 1) payload.face_ids = fIds;
    if (eIds.length === 1) payload.edge_id = eIds[0];
    if (eIds.length >= 1) payload.edge_chain_ids = eIds;
    const res = await apiJson(
      `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(op.id)}/bind-geometry`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    );
    state.project = res.project;
    state.selectedOpId = op.id;
    if (onOperationAddedCallback) await onOperationAddedCallback();
    window.dispatchEvent(
      new CustomEvent("opencam:toast", {
        detail: isRu
          ? `Операция «${translateOpName(op.name)}» ограничена по геометрии (${geomLbl}) и пересчитана`
          : `Operation "${op.name}" bound to ${geomLbl} and recalculated`,
      })
    );
  } catch (err) {
    if (pushed) onRollbackMutateCallback?.(false);
    window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
  }
}

function _drawHighlightedEdges(edgeInfos, colorHex = 0xd97706) {
  const tubeR = Math.max(0.28, Math.min(0.9, _sceneRadius * 0.0058));
  const tubeMat = new THREE.MeshBasicMaterial({ color: colorHex, depthTest: false, transparent: true, opacity: 0.96 });
  const endMat = new THREE.MeshBasicMaterial({ color: 0xb45309, depthTest: false });
  const endGeom = new THREE.SphereGeometry(tubeR * 1.4, 10, 10);

  for (const edgeInfo of edgeInfos) {
    const pts = (edgeInfo.points || []).map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    if (pts.length < 2) continue;
    const curve = new THREE.CatmullRomCurve3(pts, false, "centripetal", 0.1);
    const tubeGeom = new THREE.TubeGeometry(curve, Math.max(6, pts.length * 2), tubeR, 8, false);
    const tubeMesh = new THREE.Mesh(tubeGeom, tubeMat);
    tubeMesh.renderOrder = 12;
    applyPartSetupTransform(tubeMesh, state.simPayload);
    grpHighlight.add(tubeMesh);

    for (const ep of [pts[0], pts[pts.length - 1]]) {
      const m = new THREE.Mesh(endGeom, endMat);
      m.position.copy(ep);
      m.renderOrder = 13;
      applyPartSetupTransform(m, state.simPayload);
      grpHighlight.add(m);
    }
  }
}

function _drawHighlightedFaces(faceIds) {
  const pm = state.partMeshPayload;
  if (!pm || !pm.triangle_face_ids?.length || !state.partMeshRef || !faceIds.length) return;
  const fset = new Set(faceIds);
  const hiVerts = [];
  const hiIdxs = [];
  const verts = pm.vertices;
  const idxs = pm.indices;
  const tfids = pm.triangle_face_ids;
  let vCount = 0;

  for (let ti = 0; ti < tfids.length; ti++) {
    if (!fset.has(tfids[ti])) continue;
    const i0 = idxs[ti * 3] * 3;
    const i1 = idxs[ti * 3 + 1] * 3;
    const i2 = idxs[ti * 3 + 2] * 3;
    hiVerts.push(
      verts[i0], verts[i0 + 1], verts[i0 + 2],
      verts[i1], verts[i1 + 1], verts[i1 + 2],
      verts[i2], verts[i2 + 1], verts[i2 + 2]
    );
    hiIdxs.push(vCount, vCount + 1, vCount + 2);
    vCount += 3;
  }

  if (hiVerts.length) {
    const hiMat = new THREE.MeshStandardMaterial({
      color: 0xd97706,
      emissive: 0x92400e,
      emissiveIntensity: 0.30,
      roughness: 0.28,
      metalness: 0.24,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const hiMesh = buildIndexedMesh(hiVerts, hiIdxs, hiMat);
    hiMesh.position.copy(state.partMeshRef.position);
    hiMesh.rotation.copy(state.partMeshRef.rotation);
    grpHighlight.add(hiMesh);
  }
}

async function _selectEdgeChainFromServer(seedEdgeId, mode = "tangent") {
  const isRu = getLang() !== "en";
  if (!state.partId) return null;
  try {
    const res = await apiJson(`/api/parts/${encodeURIComponent(state.partId)}/topology/select-chain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        seed_edge_id: Number(seedEdgeId),
        mode,
        max_angle_deg: 25.0,
        preferred_face_id: state.selectedFaceId != null ? Number(state.selectedFaceId) : null,
      }),
    });
    state.selectedChainResult = res;
    const chainIds = Array.isArray(res.edge_ids) && res.edge_ids.length ? res.edge_ids : [Number(seedEdgeId)];
    const allEdges = state.partMeshPayload?.edges || [];
    const matched = chainIds.map((id) => allEdges.find((e) => e.edge_id === id)).filter(Boolean);
    if (matched.length) {
      state.selectedFaceId = null;
      state.selectedFaceIds = [];
      state.selectedEdgeIds = chainIds.slice();
      state.selectedEdgeId = chainIds[0];
      highlightBRepEdge(matched[0], { keepMulti: true, chainSummary: res });
    }
    window.dispatchEvent(
      new CustomEvent("opencam:toast", {
        detail: isRu
          ? `${mode === "loop" ? "Собрана замкнутая петля" : "Собрана касательная цепочка"}: ${chainIds.length} кром., L=${Number(res.total_length_mm || 0).toFixed(1)} мм`
          : `${mode === "loop" ? "Loop selected" : "Tangent chain selected"}: ${chainIds.length} edges, L=${Number(res.total_length_mm || 0).toFixed(1)} mm`,
      })
    );
    return res;
  } catch (err) {
    window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    return null;
  }
}

function highlightBRepEdge(edgeInfo, opts = {}) {
  const { additive = false, keepMulti = false, chainSummary = null } = opts;
  clearGroup(grpHighlight);
  state.selectedFaceId = null;
  state.selectedFaceIds = [];
  if (!keepMulti) {
    state.selectedChainResult = null;
    if (additive) {
      const idx = state.selectedEdgeIds.indexOf(edgeInfo.edge_id);
      if (idx >= 0 && state.selectedEdgeIds.length > 1) {
        state.selectedEdgeIds.splice(idx, 1);
      } else if (idx < 0) {
        state.selectedEdgeIds.push(edgeInfo.edge_id);
      }
    } else {
      state.selectedEdgeIds = [edgeInfo.edge_id];
    }
  }
  state.selectedEdgeId = state.selectedEdgeIds[state.selectedEdgeIds.length - 1] ?? edgeInfo.edge_id;
  const isRu = getLang() !== "en";

  const allEdges = state.partMeshPayload?.edges || [];
  const selectedEdges = state.selectedEdgeIds
    .map((id) => allEdges.find((e) => e.edge_id === id))
    .filter(Boolean);
  _drawHighlightedEdges(selectedEdges.length ? selectedEdges : [edgeInfo], chainSummary ? 0x0ea5e9 : 0xd97706);

  const box = document.getElementById("faceInspector");
  box.classList.add("picked");
  const isMulti = selectedEdges.length > 1;
  if (chainSummary) {
    const modeLbl = chainSummary.mode === "loop" ? (isRu ? "Контурная петля" : "Edge Loop") : (isRu ? "Касательная цепочка" : "Tangent Chain");
    document.getElementById("faceTitle").textContent = `${modeLbl} (${selectedEdges.length} ${isRu ? "кром." : "edges"})`;
  } else if (isMulti) {
    document.getElementById("faceTitle").textContent =
      `${isRu ? "Выбрано кромок" : "Edges selected"}: ${selectedEdges.length} (№${state.selectedEdgeIds.slice(0, 4).join(", ")}${selectedEdges.length > 4 ? "…" : ""})`;
  } else {
    document.getElementById("faceTitle").textContent =
      `${isRu ? "Кромка" : "Edge"} №${edgeInfo.edge_id} — ${translateSurfaceType(edgeInfo.curve_type)}`;
  }

  const totalLen = selectedEdges.reduce((acc, e) => acc + Number(e.length_mm || 0), 0);
  const dim = !isMulti && edgeInfo.diameter != null
    ? `Ø${edgeInfo.diameter} ${t("unit_mm")} (R${edgeInfo.radius})`
    : `L = ${totalLen.toFixed(2)} ${t("unit_mm")}`;
  const zMin = Math.min(...selectedEdges.map((e) => Number(e.z_min ?? e.center?.[2] ?? 0)));
  const zMax = Math.max(...selectedEdges.map((e) => Number(e.z_max ?? e.center?.[2] ?? 0)));
  const isClosedChain = Boolean(chainSummary?.is_closed || (!isMulti && edgeInfo.is_closed));
  const closedTag = isClosedChain
    ? (isRu ? "Замкнутая" : "Closed")
    : (isRu ? "Разомкнутая" : "Open");
  const adjFaces = (edgeInfo.adjacent_face_ids || []).length
    ? `${isRu ? "Грани" : "Faces"}: ${edgeInfo.adjacent_face_ids.join(", ")}`
    : `(${edgeInfo.center.join(", ")})`;
  document.getElementById("faceDetails").innerHTML = `
    <div class="face-grid mono">
      <span>${dim}</span>
      <span>${closedTag} · ${selectedEdges.length} ${isRu ? "шт." : "pcs"}</span>
      <span>Z [${zMin.toFixed(2)} .. ${zMax.toFixed(2)}]</span>
      <span>${adjFaces}</span>
    </div>
  `;
  const selOp = _getSelectedOperation();
  const bindBtnHtml = selOp
    ? `<button class="face-op-btn face-bind-btn" id="btnBindGeomToOp" title="${isRu ? "Ограничить выбранную операцию цепочкой/кромкой и пересчитать УП" : "Restrict selected op to edge/chain"}">${isRu ? "Привязать к операции" : "Bind to operation"} ${String(selOp.name).match(/^\d+/)?.[0] || ""}</button>`
    : "";
  const circleDrillBtn = !isMulti && edgeInfo.diameter != null && edgeInfo.diameter <= 40
    ? `<button class="face-op-btn" data-edge-action="lathe_drill">${isRu ? "+ Отверстие" : "+ Drill"}</button>`
    : "";
  const edgeActionsEl = document.getElementById("faceActions");
  edgeActionsEl.innerHTML = `
    <button class="face-op-btn" id="btnSelectTangentChain" title="${isRu ? "Автосборка касательной цепочки смежных кромок" : "Collect tangent edge chain"}">${isRu ? "Собрать цепочку" : "Tangent Chain"}</button>
    <button class="face-op-btn" id="btnSelectEdgeLoop" title="${isRu ? "Автосборка замкнутой контурной петли грани" : "Collect closed edge loop"}">${isRu ? "Замкнутая петля" : "Closed Loop"}</button>
    <button class="face-op-btn" data-edge-action="mill_2d_contour">${isRu ? "+ Контур" : "+ Contour"}</button>
    <button class="face-op-btn" data-edge-action="mill_chamfer">${isRu ? "+ Фаска" : "+ Chamfer"}</button>
    ${circleDrillBtn}
    <button class="face-op-btn" data-edge-action="mill_curved_engrave">${isRu ? "+ Гравировка" : "+ Engrave"}</button>
    <button class="face-op-btn" id="btnSetEntryFromEdge">${isRu ? "Точка врезания" : "Set Entry"}</button>
    ${bindBtnHtml}
  `;
  window.dispatchEvent(new Event("opencam:inspect-geometry"));
  document.getElementById("btnSelectTangentChain")?.addEventListener("click", () => {
    _selectEdgeChainFromServer(edgeInfo.edge_id, "tangent");
  });
  document.getElementById("btnSelectEdgeLoop")?.addEventListener("click", () => {
    _selectEdgeChainFromServer(edgeInfo.edge_id, "loop");
  });
  edgeActionsEl.querySelectorAll("[data-edge-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.projectId) return;
      let pushed = false;
      try {
        onBeforeMutateCallback?.(`${isRu ? "Добавить операцию по кромке" : "Add from edge"} №${edgeInfo.edge_id}`);
        pushed = true;
        const res = await apiJson(`/api/projects/${state.projectId}/operations/from-edge`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            setup_id: state.activeSetupId,
            edge_id: edgeInfo.edge_id,
            action: btn.dataset.edgeAction,
          }),
        });
        state.project = res.project;
        state.selectedOpId = res.added_operation.id;
        // If a multi-edge chain was collected, immediately bind full chain to the newly added operation
        if (state.selectedEdgeIds.length > 1) {
          const bindRes = await apiJson(
            `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(res.added_operation.id)}/bind-geometry`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ edge_chain_ids: state.selectedEdgeIds }),
            }
          );
          state.project = bindRes.project;
        }
        if (onOperationAddedCallback) await onOperationAddedCallback();
      } catch (err) {
        if (pushed) onRollbackMutateCallback?.(false);
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      }
    });
  });
  document.getElementById("btnBindGeomToOp")?.addEventListener("click", () => {
    _bindPickedGeometryToSelectedOp({ edgeId: edgeInfo.edge_id, edgeChainIds: state.selectedEdgeIds });
  });
  document.getElementById("btnSetEntryFromEdge")?.addEventListener("click", () => {
    const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
    const op = setup?.operations?.find((o) => o.id === state.selectedOpId);
    if (!op) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: isRu ? "Сначала выберите операцию в дереве" : "Select an operation first" }));
      return;
    }
    op.params = {
      ...(op.params || {}),
      entry_x: Number(edgeInfo.center[0]),
      entry_y: Number(edgeInfo.center[1]),
    };
    const ex = document.getElementById("edEntryX");
    const ey = document.getElementById("edEntryY");
    if (ex) ex.value = op.params.entry_x;
    if (ey) ey.value = op.params.entry_y;
    window.dispatchEvent(
      new CustomEvent("opencam:toast", {
        detail: `${isRu ? "Задана точка врезания" : "Entry point set to"} (${op.params.entry_x}, ${op.params.entry_y}) ${t("unit_mm")}`,
      })
    );
    window.dispatchEvent(new CustomEvent("opencam:open-tab", { detail: "opedit" }));
  });
}

function highlightBRepFace(faceId, opts = {}) {
  const { additive = false } = opts;
  clearGroup(grpHighlight);
  const pm = state.partMeshPayload;
  if (!pm || !pm.triangle_face_ids?.length || !state.partMeshRef) return;

  const faceInfo = (pm.faces || []).find((f) => f.face_id === faceId);
  if (!faceInfo) return;
  state.selectedEdgeId = null;
  state.selectedEdgeIds = [];
  state.selectedChainResult = null;
  if (additive) {
    const idx = state.selectedFaceIds.indexOf(faceId);
    if (idx >= 0 && state.selectedFaceIds.length > 1) {
      state.selectedFaceIds.splice(idx, 1);
    } else if (idx < 0) {
      state.selectedFaceIds.push(faceId);
    }
  } else {
    state.selectedFaceIds = [faceId];
  }
  state.selectedFaceId = state.selectedFaceIds[state.selectedFaceIds.length - 1] ?? faceId;
  const isRu = getLang() !== "en";
  const isMill = Boolean(state.simPayload?.is_mill_3axis || state.simPayload?.is_5axis);

  _drawHighlightedFaces(state.selectedFaceIds);

  const selectedFaces = state.selectedFaceIds
    .map((id) => (pm.faces || []).find((f) => f.face_id === id))
    .filter(Boolean);
  const isMulti = selectedFaces.length > 1;
  const box = document.getElementById("faceInspector");
  box.classList.add("picked");
  if (isMulti) {
    document.getElementById("faceTitle").textContent =
      `${isRu ? "Выбрано граней" : "Faces selected"}: ${selectedFaces.length} (№${state.selectedFaceIds.slice(0, 4).join(", ")}${selectedFaces.length > 4 ? "…" : ""})`;
  } else {
    const sideTag = faceInfo.surface_type === "cylinder"
      ? (faceInfo.is_internal ? (isRu ? "(отв.)" : "Internal") : (isRu ? "(наруж.)" : "External"))
      : "";
    document.getElementById("faceTitle").textContent =
      `${isRu ? "Грань" : "Face"} №${faceInfo.face_id} — ${translateSurfaceType(faceInfo.surface_type)} ${sideTag}`.trim();
  }
  const totalArea = selectedFaces.reduce((acc, f) => acc + Number(f.area || 0), 0);
  const zMin = Math.min(...selectedFaces.map((f) => Number(f.z_min ?? 0)));
  const zMax = Math.max(...selectedFaces.map((f) => Number(f.z_max ?? 0)));
  const dimLine = !isMulti && faceInfo.diameter != null
    ? `Ø${faceInfo.diameter} ${t("unit_mm")} (R${faceInfo.radius})`
    : `S = ${totalArea.toFixed(1)} мм²`;
  const depthVal = Math.abs(zMax - zMin).toFixed(2);
  const orientLbl = isMulti
    ? `${selectedFaces.length} ${isRu ? "граней (Shift+клик)" : "faces (Shift+Click)"}`
    : _formatNormalSummary(faceInfo, isRu);
  document.getElementById("faceDetails").innerHTML = `
    <div class="face-grid mono">
      <span>${dimLine}</span>
      <span>H = ${depthVal} ${t("unit_mm")}</span>
      <span>${orientLbl}</span>
      <span>Z [${zMin.toFixed(2)} .. ${zMax.toFixed(2)}]</span>
    </div>
  `;
  const ops = _filterSuggestedOpsForMachine(faceInfo.suggested_ops, faceInfo, isMill);
  const selOp = _getSelectedOperation();
  const bindBtnHtml = selOp
    ? `<button class="face-op-btn face-bind-btn" id="btnBindGeomToOp" title="${isRu ? "Ограничить выбранную операцию гранью/гранями и пересчитать УП" : "Restrict selected op to face(s)"}">${isRu ? "Привязать к операции" : "Bind to operation"} ${String(selOp.name).match(/^\d+/)?.[0] || ""}</button>`
    : "";
  const faceEdgesBtnHtml = (faceInfo.adjacent_edge_ids || []).length
    ? `<button class="face-op-btn" id="btnSelectFaceEdges" title="${isRu ? "Собрать контур кромок выбранной грани" : "Select face contour edges"}">${isRu ? "Собрать цепочку" : "Select Loop"}</button>`
    : "";
  const wcsCode = _escHtml3d(state.project?.setups?.find((s) => s.id === state.activeSetupId)?.wcs?.code || "G54");
  const g54BtnHtml = `<button class="face-op-btn" id="btnFaceSetG54" title="${isRu ? `Перенести ноль рабочей СК ${wcsCode} в центр выбранной грани` : `Relocate ${wcsCode} zero to this face`}">${isRu ? `Ноль ${wcsCode} сюда` : `Set ${wcsCode} here`}</button>`;
  const actionsEl = document.getElementById("faceActions");
  actionsEl.innerHTML =
    faceEdgesBtnHtml +
    ops
      .map((opKey) => `<button class="face-op-btn" data-action="${opKey}">${_opButtonLabel(opKey, isMill, isRu)}</button>`)
      .join("") + bindBtnHtml + g54BtnHtml;

  window.dispatchEvent(new Event("opencam:inspect-geometry"));
  document.getElementById("btnSelectFaceEdges")?.addEventListener("click", () => {
    const eIds = faceInfo.adjacent_edge_ids || [];
    if (!eIds.length) return;
    _selectEdgeChainFromServer(eIds[0], "loop");
  });
  actionsEl.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.projectId) return;
      let pushed = false;
      try {
        onBeforeMutateCallback?.(`${isRu ? "Добавить операцию по грани" : "Add from face"} №${faceInfo.face_id}`);
        pushed = true;
        const res = await apiJson(`/api/projects/${state.projectId}/operations/from-face`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            setup_id: state.activeSetupId,
            face_id: faceInfo.face_id,
            action: btn.dataset.action,
          }),
        });
        state.project = res.project;
        state.selectedOpId = res.added_operation.id;
        if (state.selectedFaceIds.length > 1) {
          const bindRes = await apiJson(
            `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(res.added_operation.id)}/bind-geometry`,
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ face_ids: state.selectedFaceIds }),
            }
          );
          state.project = bindRes.project;
        }
        if (onOperationAddedCallback) await onOperationAddedCallback();
      } catch (err) {
        if (pushed) onRollbackMutateCallback?.(false);
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      }
    });
  });
  document.getElementById("btnBindGeomToOp")?.addEventListener("click", () => {
    _bindPickedGeometryToSelectedOp({ faceId: faceInfo.face_id, faceIds: state.selectedFaceIds });
  });
  document.getElementById("btnFaceSetG54")?.addEventListener("click", async () => {
    if (!state.projectId) return;
    let pushed = false;
    try {
      onBeforeMutateCallback?.(`${isRu ? `Перенос ${wcsCode} на грань` : `Set ${wcsCode} on face`} №${faceInfo.face_id}`);
      pushed = true;
      const res = await apiJson(`/api/projects/${state.projectId}/setups/${state.activeSetupId}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ datum_preset: "picked_face", datum_face_id: faceInfo.face_id }),
      });
      state.project = res.project;
      if (onOperationAddedCallback) await onOperationAddedCallback();
      const s = state.project?.setups?.find((x) => x.id === state.activeSetupId);
      const w = s?.wcs || {};
      window.dispatchEvent(
        new CustomEvent("opencam:toast", {
          detail: isRu
            ? `Ноль ${w.code || "G54"} перенесён на грань №${faceInfo.face_id} (X${Number(w.datum_x || 0).toFixed(2)} Y${Number(w.datum_y || 0).toFixed(2)} Z${Number(w.datum_z || 0).toFixed(2)})`
            : `${w.code || "G54"} moved to face #${faceInfo.face_id}`,
        })
      );
    } catch (err) {
      if (pushed) onRollbackMutateCallback?.(false);
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });
}

window.__opencamPickFace = (faceId, additive = false) => {
  highlightBRepFace(Number(faceId), { additive: Boolean(additive) });
  return state.selectedFaceIds.slice();
};
window.__opencamPickEdge = (edgeId, additive = false) => {
  const eInfo = (state.partMeshPayload?.edges || []).find((e) => e.edge_id === Number(edgeId));
  if (!eInfo) return null;
  highlightBRepEdge(eInfo, { additive: Boolean(additive) });
  return state.selectedEdgeIds.slice();
};
window.__opencamSelectEdgeChain = (seedEdgeId, mode = "tangent") => _selectEdgeChainFromServer(seedEdgeId, mode);
window.__opencamGetSelectionState = () => ({
  mode: state.selectionMode,
  selectedFaceId: state.selectedFaceId,
  selectedFaceIds: state.selectedFaceIds.slice(),
  selectedEdgeId: state.selectedEdgeId,
  selectedEdgeIds: state.selectedEdgeIds.slice(),
  chain: state.selectedChainResult,
});

function _syncPickModeButtons() {
  const bf = document.getElementById("btnPickModeFace");
  const be = document.getElementById("btnPickModeEdge");
  if (bf) bf.classList.toggle("active", state.selectionMode !== "edge");
  if (be) be.classList.toggle("active", state.selectionMode === "edge");
}

function bindPickingEvents() {
  document.getElementById("btnPickModeFace")?.addEventListener("click", () => {
    state.selectionMode = "face";
    _syncPickModeButtons();
  });
  document.getElementById("btnPickModeEdge")?.addEventListener("click", () => {
    state.selectionMode = "edge";
    _syncPickModeButtons();
  });
  _syncPickModeButtons();

  renderer.domElement.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || _fixtureGizmoDragging) return;
    pointerDownPos = { x: e.clientX, y: e.clientY };
  });

  renderer.domElement.addEventListener("pointerup", (e) => {
    if (!pointerDownPos || e.button !== 0 || _fixtureGizmoDragging) return;
    const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
    pointerDownPos = null;
    if (dist > 5) return;

    const rect = renderer.domElement.getBoundingClientRect();
    pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.params.Line.threshold = Math.max(1.4, Math.min(6.0, _sceneRadius * 0.03));
    raycaster.setFromCamera(pointerNdc, camera);

    // 1) Check interactive 3D Fixture Assembly node selection first
    if (_grpFixtureAssembly && _grpFixtureAssembly.visible && _grpFixtureAssembly.children.length) {
      const fHits = raycaster.intersectObjects(_grpFixtureAssembly.children, true);
      const fixHit = fHits.find((h) => h.object.userData?.fixtureComponentId);
      if (fixHit) {
        const cid = fixHit.object.userData.fixtureComponentId;
        state.selectedFixtureId = cid;
        window.dispatchEvent(new CustomEvent("opencam:fixture-selected", { detail: cid }));
        return;
      }
    }

    const wantEdge = Boolean(e.altKey || state.selectionMode === "edge" || (e.shiftKey && state.selectedEdgeIds.length > 0));
    if (grpEdges.visible && wantEdge && grpEdges.children.length) {
      const edgeHits = raycaster.intersectObjects(grpEdges.children, false);
      const hitWithInfo = edgeHits.find((h) => h.object.userData?.edgeInfo);
      if (hitWithInfo) {
        highlightBRepEdge(hitWithInfo.object.userData.edgeInfo, { additive: Boolean(e.shiftKey) });
        return;
      }
    }

    if (grpPart.visible && state.partMeshPayload?.triangle_face_ids?.length) {
      const hits = raycaster.intersectObjects(grpPart.children, false);
      if (hits.length && hits[0].faceIndex != null) {
        const fid = state.partMeshPayload.triangle_face_ids[hits[0].faceIndex];
        if (fid != null) {
          highlightBRepFace(fid, { additive: Boolean(e.shiftKey) });
          return;
        }
      }
    }
    clearSelectionUI();
  });
}

function _buildSprutToolpathGeometry(sim) {
  clearGroup(grpPathRapid);
  clearGroup(grpPathLeadIn);
  clearGroup(grpPathCut);
  clearGroup(grpPathRetract);
  clearGroup(grpActiveSegment);

  const frames = sim.frames || [];
  activePath = null;
  cutDirections.clear();
  frameByOperation.clear();
  if (!frames.length) return;
  const size = _computeMarkerScale();
  const r = Math.max(.38, Math.min(1.05, size * .27));
  const mat = new THREE.MeshBasicMaterial({
    color: pathColor(5), userData: { pathIndex: 5 }, toneMapped: false,
    transparent: true, depthTest: false, depthWrite: false,
  });
  const segment = new THREE.Mesh(new THREE.CylinderGeometry(r * .36, r * .36, 1, 10), mat);
  const dot = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), mat);
  segment.renderOrder = 10;
  dot.renderOrder = 11;
  grpActiveSegment.add(segment, dot);
  const arrows = new THREE.InstancedMesh(new THREE.ConeGeometry(size * .32, size * .98, 12),
    new THREE.MeshBasicMaterial({ color: pathColor(3), userData: { pathIndex: 3 }, toneMapped: false }), 12);
  arrows.count = 0;
  grpPathCut.add(arrows);
  activePath = { segment, dot, arrows, opId: null };

  const rapidPts = [];
  const approachPts = [];
  const plungePts = [];
  const cutPts = [];
  const retractPts = [];
  const isMill = Boolean(sim.is_mill_3axis);
  frameByOperation.set(frames[0].op_id, frames[0]);

  for (let i = 1; i < frames.length; i++) {
    if (frames[i].op_id !== frames[i-1].op_id) frameByOperation.set(frames[i].op_id, frames[i]);
    const prev = frames[i - 1];
    const cur = frames[i];
    const next = i + 1 < frames.length ? frames[i + 1] : null;
    const p0 = new THREE.Vector3(prev.x, prev.y, prev.z);
    const p1 = new THREE.Vector3(cur.x, cur.y, cur.z);
    if (p0.distanceToSquared(p1) < 1e-8) continue;

    const isRapid = cur.motion === "rapid";
    if (isRapid) {
      rapidPts.push(p0, p1);
      continue;
    }

    const prevWasRapidOrOtherOp = prev.motion === "rapid" || prev.op_id !== cur.op_id;
    const nextIsRapidOrOtherOp = !next || next.motion === "rapid" || next.op_id !== cur.op_id;
    const dx = cur.x - prev.x;
    const dy = cur.y - prev.y;
    const dz = cur.z - prev.z;
    const xyDist = Math.hypot(dx, dy);

    // Классификация переходов СПРУТКАМ 20:
    // 1) Врезание (жёлтый): вертикальное погружение по Z на фрезерке или сверление внутрь
    const isPlunge =
      (isMill && dz < -0.15 && xyDist < Math.abs(dz) * 0.45) ||
      (cur.motion === "drill" && dz < -0.15);
    // 2) Отвод (бирюзовый): последний рабочий ход перед G00 / подъём из зоны резания
    const isRetract =
      nextIsRapidOrOtherOp ||
      (isMill && dz > 0.25 && xyDist < Math.abs(dz) * 0.6) ||
      (!isMill && cur.motion === "drill" && dz > 0.15) ||
      (!isMill && dx > 0.35 && Math.abs(dz) < 0.25 && next && next.motion === "rapid");

    if (isPlunge) {
      plungePts.push(p0, p1);
    } else if (prevWasRapidOrOtherOp) {
      approachPts.push(p0, p1);
    } else if (isRetract) {
      retractPts.push(p0, p1);
    } else {
      cutPts.push(p0, p1);
      if (prev.op_id === cur.op_id) {
        if (!cutDirections.has(cur.op_id)) cutDirections.set(cur.op_id, []);
        cutDirections.get(cur.op_id).push(i);
      }
    }
  }

  // 1. G00 Ускоренный ход — контрастный красно-оранжевый пунктир
  if (rapidPts.length) {
    const g = new THREE.BufferGeometry().setFromPoints(rapidPts);
    const mat = new THREE.LineDashedMaterial({
      color: pathColor(0), userData: { pathIndex: 0 },
      dashSize: 2.2,
      gapSize: 1.4,
      transparent: true,
      opacity: 0.88,
    });
    const seg = new THREE.LineSegments(g, mat);
    seg.computeLineDistances();
    seg.renderOrder = 4;
    grpPathRapid.add(seg);
  }

  // 2. Подвод (зелёный) и врезание (янтарно-жёлтый)
  if (approachPts.length) {
    const seg = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(approachPts),
      new THREE.LineBasicMaterial({ color: pathColor(1), userData: { pathIndex: 1 } })
    );
    seg.renderOrder = 5;
    grpPathLeadIn.add(seg);
  }
  if (plungePts.length) {
    const seg = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(plungePts),
      new THREE.LineBasicMaterial({ color: pathColor(2), userData: { pathIndex: 2 } })
    );
    seg.renderOrder = 5;
    grpPathLeadIn.add(seg);
  }

  // 3. Рабочий ход G01 / G02 / G03 — насыщенный синий СПРУТКАМ 20
  if (cutPts.length) {
    const seg = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(cutPts),
      new THREE.LineBasicMaterial({ color: pathColor(3), toneMapped: false, userData: { pathIndex: 3 } })
    );
    seg.renderOrder = 6;
    grpPathCut.add(seg);
  }

  // 4. Отвод — строгий бирюзовый
  if (retractPts.length) {
    const seg = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(retractPts),
      new THREE.LineBasicMaterial({ color: pathColor(4), userData: { pathIndex: 4 } })
    );
    seg.renderOrder = 5;
    grpPathRetract.add(seg);
  }

  grpPathRapid.visible = Boolean(state.pathVisibility.rapid);
  grpPathLeadIn.visible = Boolean(state.pathVisibility.leadIn);
  grpPathCut.visible = Boolean(state.pathVisibility.cut);
  grpPathRetract.visible = Boolean(state.pathVisibility.retract);
  grpActiveSegment.visible = Boolean(state.pathVisibility.active);
}

export function renderSceneGeometry() {
  clearGroup(grpPart);
  clearGroup(grpEdges);
  clearGroup(grpHighlight);
  clearTimeout(_stockWireTimer);
  if (_stockMeshObj) {
    _stockMeshObj.geometry?.dispose();
    grpStock.remove(_stockMeshObj);
    _stockMeshObj = null;
  }
  if (_stockWireObj) {
    _stockWireObj.geometry?.dispose();
    grpStock.remove(_stockWireObj);
    _stockWireObj = null;
  }
  clearGroup(grpStock);
  clearGroup(grpHelpers);
  clearGroup(grpPathRapid);
  clearGroup(grpPathLeadIn);
  clearGroup(grpPathCut);
  clearGroup(grpPathRetract);
  clearGroup(grpActiveSegment);
  clearGroup(grpCollisionMarker);
  state.partMeshRef = null;
  clearSelectionUI();

  const sim = state.simPayload;
  if (!sim) return;
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  const isRu = getLang() !== "en";

  const showGouge = Boolean(document.getElementById("chkGougeMap")?.checked);
  const devMap = sim.deviation_map;
  const legendEl = document.getElementById("deviationLegend");
  if (legendEl) {
    legendEl.style.display = showGouge && devMap ? "block" : "none";
    if (showGouge && devMap) {
      const collTxt = sim.collision_free
        ? (isRu ? "Коллизий: 0 (OK)" : "Collisions: 0 (OK)")
        : (isRu ? `Коллизий: ${sim.collisions?.length || 0}` : `Collisions: ${sim.collisions?.length || 0}`);
      document.getElementById("devStats").innerHTML = isRu
        ? `Допуск: <b>±${Number(devMap.tolerance_mm).toFixed(2)} мм</b> · В доп.: <b>${devMap.in_tolerance_percent}%</b><br/>` +
          `Макс. зарез: <b style="color:var(--red)">${devMap.max_gouge_mm} мм</b> (${devMap.gouge_count} верш.)<br/>` +
          `Макс. припуск: <b style="color:var(--accent)">${devMap.max_rest_mm} мм</b> (${devMap.rest_count} верш.)<br/>` +
          `${collTxt}`
        : `Tol ±${Number(devMap.tolerance_mm).toFixed(2)}mm · In-Tol: <b>${devMap.in_tolerance_percent}%</b><br/>` +
          `Max Gouge: <b>${devMap.max_gouge_mm}mm</b> (${devMap.gouge_count})<br/>` +
          `Max Rest: <b>${devMap.max_rest_mm}mm</b> (${devMap.rest_count})<br/>${collTxt}`;
    }
  }

  // 0. Опорная CAD-ось / сетка
  buildCadHelpers(sim, setup);

  // 1. Деталь с сатинированным PBR-металлом и чёткими B-Rep рёбрами (или тепловой картой отклонений)
  if (state.partMeshPayload && state.partMeshPayload.vertices.length) {
    const pm = state.partMeshPayload;
    const useDevColors = showGouge && devMap && devMap.vertex_colors && devMap.vertex_colors.length === pm.vertices.length;
    const preset = getPartMetalPreset(setup?.stock?.material);
    const brushedTex = createBrushedMetalTexture();
    const partMat = useDevColors
      ? new THREE.MeshStandardMaterial({
          color: 0xffffff,
          vertexColors: true,
          metalness: 0.04,
          roughness: 0.62,
          envMapIntensity: 0.42,
          polygonOffset: true,
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
          side: THREE.DoubleSide,
        })
      : new THREE.MeshPhysicalMaterial({
          anisotropy: .61,
          color: preset.color,
          metalness: preset.metalness,
          roughness: preset.roughness,
          roughnessMap: brushedTex,
          bumpMap: brushedTex,
          bumpScale: .105,
          envMapIntensity: preset.envMapIntensity,
          polygonOffset: true,
          polygonOffsetFactor: 1,
          polygonOffsetUnits: 1,
          side: THREE.DoubleSide,
        });
    const mesh = buildIndexedMesh(pm.vertices, pm.indices, partMat);
    if (useDevColors) {
      mesh.geometry.setAttribute("color", new THREE.Float32BufferAttribute(devMap.vertex_colors, 3));
    }
    applyPartSetupTransform(mesh, sim);
    state.partMeshRef = mesh;
    grpPart.add(mesh);

    // Чёткие тёмно-графитовые B-Rep рёбра (без z-fighting)
    const edgeMat = new THREE.LineBasicMaterial({ color: 0x172939, transparent: true, opacity: 0.84, depthWrite: false });
    const creEdges = new THREE.EdgesGeometry(mesh.geometry, 30);
    const creLines = new THREE.LineSegments(creEdges, pm.edges?.length ? new THREE.LineBasicMaterial({ color: 0x35475c, transparent: true, opacity: .33 }) : edgeMat);
    creLines.renderOrder = 2;
    applyPartSetupTransform(creLines, sim);
    grpEdges.add(creLines);
    if (pm.edges && pm.edges.length) {
      for (const eInfo of pm.edges) {
        if (!eInfo.points || eInfo.points.length < 2) continue;
        const g = new THREE.BufferGeometry().setFromPoints(eInfo.points.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
        const ln = new THREE.Line(g, edgeMat);
        ln.userData = { edgeInfo: eInfo };
        ln.renderOrder = 3;
        applyPartSetupTransform(ln, sim);
        grpEdges.add(ln);
      }
    }
  }

  // 2. Живая полупрозрачная IPW-заготовка (Rust WASM: Lathe Dexel / Mill Heightfield / 3+2 & 5-Axis Voxel SDF)
  const liveCut = Boolean(document.getElementById("chkLiveCut")?.checked);
  window.__opencamLiveIpwState = null;
  if (state.wasmSim && liveCut && setup) {
    const asm = sim.kinematic_assembly || null;
    if (sim.is_volumetric_ipw && state.wasmSim.hasVoxelSupport?.()) {
      const stkKind = String(setup.stock?.kind || (sim.is_mill_3axis ? "box" : "cylinder")).toLowerCase();
      const zb = Number(setup.wcs?.origin_z || 0);
      if (sim.is_mill_3axis) {
        const w = (setup.stock?.width || 100) / 2;
        const d = (setup.stock?.depth || 80) / 2;
        const h = setup.stock?.height || 24;
        const zHi = stkKind === "box" ? zb + h : zb + Math.max(setup.stock?.length || 0, h);
        state.wasmSim.initVoxel({
          stockKind: stkKind,
          isMill: true,
          xMin: -w,
          xMax: w,
          yMin: -d,
          yMax: d,
          zMin: zb,
          zMax: zHi,
          stockRadius: (setup.stock?.diameter || 40) / 2,
          hexPhaseDeg: setup.stock?.hex_phase_deg || 0,
          fluteLength: asm?.flute_length_mm || 28,
          nx: 38,
          ny: 38,
          nz: 28,
        });
      } else {
        state.wasmSim.initVoxel({
          stockKind: stkKind,
          isMill: false,
          zMin: -(setup.wcs?.part_z_length || 60),
          zMax: setup.stock?.face_allowance ?? 1.0,
          stockRadius: (setup.stock?.diameter || 40) / 2,
          hexPhaseDeg: setup.stock?.hex_phase_deg || 0,
          chuckZLimit: setup.wcs?.chuck_z_limit ?? -55,
          fluteLength: asm?.flute_length_mm || 24,
          nx: 38,
          ny: 38,
          nz: 32,
        });
      }
    } else if (sim.is_mill_3axis) {
      const w = (setup.stock?.width || 100) / 2;
      const d = (setup.stock?.depth || 80) / 2;
      const h = setup.stock?.height || 22;
      const zb = setup.wcs?.origin_z || 0;
      state.wasmSim.initMill({ xMin: -w, xMax: w, yMin: -d, yMax: d, zMin: zb, zMax: zb + h, nx: 84, ny: 68 });
    } else {
      state.wasmSim.initLathe({
        zMin: -(setup.wcs?.part_z_length || 60),
        zMax: setup.stock?.face_allowance ?? 1.0,
        stockRadius: (setup.stock?.diameter || 40) / 2,
        innerRadius: (setup.stock?.inner_diameter || 0) / 2,
        isHexBar: setup.stock?.kind === "hex_bar",
        chuckZLimit: setup.wcs?.chuck_z_limit ?? -55,
        nZ: 170,
        nTheta: 54,
      });
    }
    const initMesh = state.wasmSim.extractMesh();
    if (initMesh) {
      updateStockMesh(initMesh.vertices, initMesh.indices, { deferWireframe: false });
      window.__opencamLiveIpwState = {
        active: true,
        mode: state.wasmSim.mode,
        frameIdx: 0,
        totalFrames: (sim.frames || []).length,
        removedPercent: Number((initMesh.removedPercent || 0).toFixed(2)),
        vertexCount: Math.floor((initMesh.vertices?.length || 0) / 3),
        triangleCount: Math.floor((initMesh.indices?.length || 0) / 3),
      };
    }
  } else if (sim.mesh_vertices && sim.mesh_vertices.length) {
    updateStockMesh(sim.mesh_vertices, sim.mesh_indices, { deferWireframe: false });
    window.__opencamLiveIpwState = {
      active: false,
      mode: "static",
      frameIdx: 0,
      totalFrames: (sim.frames || []).length,
      removedPercent: Number(sim.removal_percent || 0),
      vertexCount: Math.floor((sim.mesh_vertices?.length || 0) / 3),
      triangleCount: Math.floor((sim.mesh_indices?.length || 0) / 3),
    };
  }

  // При активной карте отклонений временно приглушаем заготовку IPW, чтобы не искажать цвета
  const visStockChk = document.getElementById("visStock");
  grpStock.visible = showGouge ? false : Boolean(visStockChk?.checked ?? true);
  updateIpwStatus();

  // 3. Контрастная 3D-оснастка
  const asm = sim.kinematic_assembly || null;
  if (!sim.is_mill_3axis) {
    const stickZ = setup?.stock?.stickout_mm != null
      ? -Math.abs(Number(setup.stock.stickout_mm))
      : (asm?.chuck_z_face ?? (setup?.wcs?.part_z_length || 60) * -1 - 2);
    buildMachineFixtures(stickZ, asm?.chuck_outer_diameter ?? 108, asm);
  } else {
    buildMachineFixtures(0, 100, asm);
    if (setup?.stock?.stickout_mm != null && grpVise) {
      const stockH = Number(setup?.stock?.height || 24);
      const defaultStick = Math.max(5, stockH * 0.65);
      const dzVise = defaultStick - Number(setup.stock.stickout_mm);
      grpVise.position.z = Math.max(-stockH * 0.6, Math.min(stockH * 0.4, dzVise));
    } else if (grpVise) {
      grpVise.position.z = 0;
    }
  }

  // 4. Контрастная цветовая кодировка траекторий СПРУТКАМ 20
  buildGround(sim);
  _buildSprutToolpathGeometry(sim);

  for (const group of [grpTool, grpToolCh2]) {
    clearGroup(group);
    group.userData.toolNumber = null;
  }
  grpTool.visible = Boolean(document.getElementById("visTool")?.checked ?? true);
  _syncMachineWorldControl();
  renderSliderCollisionMarkers();
  fitCameraToScene("iso");
  state.frameIdx = 0;
  updatePlaybackFrame(0);
}

function _sampleMultichannelTimeline(gantt, tSec) {
  const tl = gantt?.timeline_frames;
  if (!Array.isArray(tl) || !tl.length) return null;
  const tClamped = Math.max(0, Math.min(Number(gantt.parallel_cycle_time_sec || tl[tl.length - 1].t || 0), Number(tSec || 0)));
  if (tClamped <= tl[0].t || tl.length === 1) return tl[0];
  if (tClamped >= tl[tl.length - 1].t) return tl[tl.length - 1];

  let lo = 0;
  let hi = tl.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (tl[mid].t <= tClamped) lo = mid;
    else hi = mid;
  }
  const a = tl[lo];
  const b = tl[hi];
  const span = Math.max(b.t - a.t, 1e-6);
  const f = Math.max(0, Math.min(1, (tClamped - a.t) / span));
  return {
    t: tClamped,
    ch1_x: a.ch1_x + f * (b.ch1_x - a.ch1_x),
    ch1_z: a.ch1_z + f * (b.ch1_z - a.ch1_z),
    ch1_op_id: a.ch1_op_id,
    ch1_kind: a.ch1_kind,
    ch1_parked: a.ch1_parked && b.ch1_parked,
    ch1_is_axial: a.ch1_is_axial,
    ch2_x: a.ch2_x + f * (b.ch2_x - a.ch2_x),
    ch2_z: a.ch2_z + f * (b.ch2_z - a.ch2_z),
    ch2_op_id: a.ch2_op_id,
    ch2_kind: a.ch2_kind,
    ch2_parked: a.ch2_parked && b.ch2_parked,
    ch2_is_axial: a.ch2_is_axial,
    ch2_is_subspindle: a.ch2_is_subspindle,
    subspindle_w: a.subspindle_w + f * (b.subspindle_w - a.subspindle_w),
  };
}

export function updateDualTurretAtTime(tSec) {
  const gantt = state.ganttPayload || state.simPayload?.multichannel_gantt;
  if (!gantt || !gantt.is_multichannel || !gantt.timeline_frames?.length) return null;

  const kf = _sampleMultichannelTimeline(gantt, tSec);
  if (!kf) return null;
  state.ganttTimeSec = kf.t;

  const toolLayerVis = document.getElementById("visTool")?.checked ?? true;
  const chuckLayerVis = document.getElementById("visChuck")?.checked ?? true;
  const azRad = (Number(gantt.ch2_azimuth_deg ?? 180) * Math.PI) / 180;

  // Каждый канал меняет свою сборку независимо, в том числе при перемотке.
  if (grpTool && !kf.ch1_parked) buildToolVisual(grpTool, frameByOperation.get(kf.ch1_op_id));
  if (grpToolCh2 && !kf.ch2_parked && !kf.ch2_is_subspindle) {
    buildToolVisual(grpToolCh2, frameByOperation.get(kf.ch2_op_id));
  }
  if (grpTool) {
    grpTool.position.set(kf.ch1_x, 0, kf.ch1_z);
    grpTool.quaternion.identity();
    grpTool.visible = toolLayerVis && !kf.ch1_parked;
  }

  if (grpToolCh2 && grpToolCh2.children.length) {
    grpToolCh2.position.set(kf.ch2_x * Math.cos(azRad), kf.ch2_x * Math.sin(azRad), kf.ch2_z);
    grpToolCh2.rotation.set(0, 0, azRad);
    grpToolCh2.visible = toolLayerVis && !kf.ch2_parked && !kf.ch2_is_subspindle;
  }

  if (grpSubSpindle && grpSubSpindle.children.length) {
    grpSubSpindle.position.set(0, 0, kf.subspindle_w);
    grpSubSpindle.visible = chuckLayerVis;
  }

  const totalT = Math.max(Number(gantt.parallel_cycle_time_sec || 0), 1e-6);
  const pct = Math.max(0, Math.min(100, (kf.t / totalT) * 100));
  document.querySelectorAll(".gantt-playhead").forEach((el) => {
    el.style.left = `${pct.toFixed(2)}%`;
  });
  const rdEl = document.getElementById("ganttTimeReadout");
  if (rdEl) {
    rdEl.textContent =
      `t=${kf.t.toFixed(2)}${t("unit_sec")} | CH1: X${(kf.ch1_x * 2).toFixed(1)} Z${kf.ch1_z.toFixed(1)} | ` +
      `CH2: ${kf.ch2_is_subspindle ? `W${kf.subspindle_w.toFixed(1)}` : `X${(kf.ch2_x * 2).toFixed(1)} Z${kf.ch2_z.toFixed(1)}`}`;
  }
  return kf;
}

export function buildDualTurretFrameTimings(frames, gantt) {
  if (!Array.isArray(frames) || !frames.length) return [];
  const hasNativeTimes = frames.some((f) => f && f.t_sec != null);
  if (hasNativeTimes) {
    let lastT = 0;
    return frames.map((f) => {
      const tEnd = f.t_sec != null ? Number(f.t_sec) : lastT;
      const tStart = f.t_start_sec != null ? Number(f.t_start_sec) : tEnd;
      lastT = Math.max(lastT, tEnd);
      return { tStart, tEnd, channel: Number(f.channel || 1), opId: f.op_id };
    });
  }

  const motionByKey = new Map();
  for (const seg of gantt?.segments || []) {
    if (seg.kind === "cut" || seg.kind === "rapid" || seg.kind === "subspindle") {
      const key = `${Number(seg.channel || 1)}::${seg.op_id}`;
      if (!motionByKey.has(key)) motionByKey.set(key, []);
      motionByKey.get(key).push(seg);
    }
  }
  const framesByKey = new Map();
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const key = `${Number(f.channel || 1)}::${f.op_id}`;
    if (!framesByKey.has(key)) framesByKey.set(key, []);
    framesByKey.get(key).push(i);
  }
  const out = new Array(frames.length);
  for (const [key, idxs] of framesByKey.entries()) {
    const segs = motionByKey.get(key);
    if (!segs || !segs.length) continue;
    const nf = idxs.length;
    const ns = segs.length;
    for (let k = 0; k < nf; k++) {
      const si = nf === ns ? k : Math.min(ns - 1, Math.round((k / Math.max(nf - 1, 1)) * (ns - 1)));
      const seg = segs[si];
      out[idxs[k]] = {
        tStart: Number(seg.t_start || 0),
        tEnd: Number(seg.t_end || seg.t_start || 0),
        channel: Number(seg.channel || 1),
        opId: seg.op_id,
      };
    }
  }
  let lastT = 0;
  for (let i = 0; i < frames.length; i++) {
    if (!out[i]) {
      out[i] = { tStart: lastT, tEnd: lastT, channel: Number(frames[i].channel || 1), opId: frames[i].op_id };
    } else {
      lastT = Math.max(lastT, out[i].tEnd);
    }
  }
  return out;
}

function _findFrameIndexForTime(timings, tSec, opId = null) {
  if (!timings.length) return 0;
  let bestIdx = 0;
  let bestScore = Infinity;
  for (let i = 0; i < timings.length; i++) {
    const tm = timings[i];
    if (opId && tm.opId !== opId) continue;
    if (tSec >= tm.tStart - 1e-4 && tSec <= tm.tEnd + 1e-4) {
      return i;
    }
    const dist = tSec < tm.tStart ? tm.tStart - tSec + 0.001 : tSec - tm.tEnd;
    if (dist < bestScore) {
      bestScore = dist;
      bestIdx = i;
    }
  }
  return bestIdx;
}

export function jumpToGanttTime(tSec, segMeta = null, keepPlaying = false) {
  const gantt = state.ganttPayload || state.simPayload?.multichannel_gantt;
  if (!gantt || !gantt.is_multichannel) return null;

  if (!keepPlaying) {
    state.playing = false;
    const playBtn = document.getElementById("btnPlay");
    if (playBtn) {
      playBtn.textContent = t("btn_play");
      playBtn.classList.remove("is-playing");
    }
  }

  const frames = state.simPayload?.frames || [];
  const totalT = Math.max(Number(gantt.parallel_cycle_time_sec || 0), 1e-6);
  const tClamped = Math.max(0, Math.min(totalT, Number(tSec || 0)));
  const timings = buildDualTurretFrameTimings(frames, gantt);
  state.ganttTimeSec = tClamped;

  if (frames.length) {
    const targetIdx = _findFrameIndexForTime(timings, tClamped, segMeta?.opId || null);
    _suppressGanttSync = true;
    try {
      updatePlaybackFrame(targetIdx);
    } finally {
      _suppressGanttSync = false;
    }
  }

  const kf = updateDualTurretAtTime(tClamped);
  if (kf) {
    document.getElementById("droX").textContent = (kf.ch1_x * 2).toFixed(3);
    document.getElementById("droZ").textContent = kf.ch1_z.toFixed(3);
    const droY = document.getElementById("droY");
    if (droY) droY.textContent = kf.ch2_is_subspindle ? `W${kf.subspindle_w.toFixed(1)}` : (kf.ch2_x * 2).toFixed(3);
  }
  return kf;
}

export function updatePlaybackFrame(idx) {
  const frames = state.simPayload?.frames || [];
  const slider = document.getElementById("simSlider");
  const lbl = document.getElementById("simStepLabel");
  if (!frames.length) {
    if (lbl) lbl.textContent = "0 / 0";
    slider.value = "0";
    slider.parentElement.style.setProperty("--progress", "0%");
    clearGroup(grpActiveSegment);
    _resetWorkpieceTransform();
    if (trunnionCradlePivot) {
      trunnionCradlePivot.rotation.set(0, 0, 0);
      if (trunnionPlatterGroup) trunnionPlatterGroup.rotation.set(0, 0, 0);
      window.__opencamTrunnionState = {
        active: true,
        machineWorld: Boolean(state.machineWorldMode && _isMachineWorldSupported()),
        kinematics: trunnionKinematics,
        pivotZ: Number(trunnionPivotZ),
        frameIdx: 0,
        aDeg: 0,
        bDeg: 0,
        cDeg: 0,
        cradleRotX: 0,
        cradleRotY: 0,
        platterRotZ: 0,
        workpiecePivotRotX: 0,
        workpiecePivotRotY: 0,
        workpiecePlatterRotZ: 0,
        toolWorldPos: [0, 0, 0],
        toolAxisWorld: [0, 0, 1],
      };
    } else {
      window.__opencamTrunnionState = {
        active: false,
        machineWorld: false,
        kinematics: trunnionKinematics,
        frameIdx: 0,
      };
    }
    return;
  }
  const clamped = Math.max(0, Math.min(frames.length - 1, Math.floor(idx)));
  state.frameIdx = clamped;
  slider.max = String(frames.length - 1);
  slider.value = String(clamped);
  slider.parentElement.style.setProperty("--progress", `${100 * clamped / Math.max(1, frames.length - 1)}%`);
  lbl.textContent = `${clamped + 1} / ${frames.length}`;

  const f = frames[clamped];
  _updateActiveFrameHighlight(frames, clamped);

  const gantt = state.ganttPayload || state.simPayload?.multichannel_gantt;
  const hasDualTimeline = Boolean(gantt?.is_multichannel && gantt?.timeline_frames?.length);
  const dualTimings = hasDualTimeline ? buildDualTurretFrameTimings(frames, gantt) : null;

  let dualKf = null;
  let activeDualTimeSec = 0;
  if (hasDualTimeline && !_suppressGanttSync) {
    _resetWorkpieceTransform();
    activeDualTimeSec = Number(dualTimings?.[clamped]?.tEnd ?? 0);
    dualKf = updateDualTurretAtTime(activeDualTimeSec);
  } else if (hasDualTimeline && _suppressGanttSync) {
    _resetWorkpieceTransform();
    activeDualTimeSec = Number(state.ganttTimeSec ?? dualTimings?.[clamped]?.tEnd ?? 0);
  } else if (!hasDualTimeline) {
    buildToolVisual(grpTool, f);
    const aDeg = Number(f.a || 0);
    const bDeg = Number(f.b || 0);
    const cDeg = Number(f.c || 0);
    const aRad = (aDeg * Math.PI) / 180;
    const bRad = (bDeg * Math.PI) / 180;
    const cRad = (cDeg * Math.PI) / 180;

    if (trunnionCradlePivot) {
      if (trunnionKinematics === "BC_TABLE") {
        trunnionCradlePivot.rotation.set(0, -bRad, 0);
      } else if (trunnionKinematics === "AC_TABLE") {
        trunnionCradlePivot.rotation.set(-aRad, 0, 0);
      } else {
        trunnionCradlePivot.rotation.set(0, 0, 0);
      }
      if (trunnionPlatterGroup) {
        trunnionPlatterGroup.rotation.set(0, 0, -cRad);
      }
    }

    const isMachineWorld = Boolean(state.machineWorldMode && _isMachineWorldSupported());
    if (isMachineWorld) {
      workpiecePivot.position.set(0, 0, trunnionPivotZ);
      workpieceLocalOffset.position.set(0, 0, -trunnionPivotZ);
      if (trunnionKinematics === "BC_TABLE") {
        workpiecePivot.rotation.set(0, -bRad, 0);
      } else if (trunnionKinematics === "AC_TABLE") {
        workpiecePivot.rotation.set(-aRad, 0, 0);
      } else {
        workpiecePivot.rotation.set(0, 0, 0);
      }
      workpiecePlatter.rotation.set(0, 0, -cRad);

      const pm = trunnionWorldTransform(f.x, f.y, f.z, aDeg, bDeg, cDeg, trunnionPivotZ, trunnionKinematics);
      grpTool.position.set(pm.x, pm.y, pm.z);
      if (trunnionKinematics === "AC_TABLE" || trunnionKinematics === "BC_TABLE") {
        grpTool.quaternion.identity();
      } else {
        const tAxis = _safeToolAxisVector(f, aRad, bRad, cRad, trunnionKinematics);
        tAxis.applyAxisAngle(new THREE.Vector3(0, 0, 1), -cRad).normalize();
        grpTool.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tAxis);
      }
    } else {
      _resetWorkpieceTransform();
      grpTool.position.set(f.x, f.y, f.z);
      if (state.simPayload.is_5axis) {
        const tAxis = _safeToolAxisVector(f, aRad, bRad, cRad, trunnionKinematics);
        grpTool.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tAxis);
      } else {
        grpTool.quaternion.identity();
      }
    }

    if (trunnionCradlePivot) {
      const toolAxisW = new THREE.Vector3(0, 0, 1).applyQuaternion(grpTool.quaternion);
      window.__opencamTrunnionState = {
        active: true,
        machineWorld: isMachineWorld,
        kinematics: trunnionKinematics,
        pivotZ: Number(trunnionPivotZ),
        frameIdx: clamped,
        aDeg,
        bDeg,
        cDeg,
        cradleRotX: Number(trunnionCradlePivot.rotation.x.toFixed(6)),
        cradleRotY: Number(trunnionCradlePivot.rotation.y.toFixed(6)),
        platterRotZ: trunnionPlatterGroup ? Number(trunnionPlatterGroup.rotation.z.toFixed(6)) : 0,
        workpiecePivotRotX: Number(workpiecePivot.rotation.x.toFixed(6)),
        workpiecePivotRotY: Number(workpiecePivot.rotation.y.toFixed(6)),
        workpiecePlatterRotZ: Number(workpiecePlatter.rotation.z.toFixed(6)),
        toolWorldPos: [
          Number(grpTool.position.x.toFixed(3)),
          Number(grpTool.position.y.toFixed(3)),
          Number(grpTool.position.z.toFixed(3)),
        ],
        toolAxisWorld: [
          Number(toolAxisW.x.toFixed(5)),
          Number(toolAxisW.y.toFixed(5)),
          Number(toolAxisW.z.toFixed(5)),
        ],
      };
    } else {
      window.__opencamTrunnionState = {
        active: false,
        machineWorld: false,
        kinematics: trunnionKinematics,
        frameIdx: clamped,
      };
    }
  }

  updateMachineTreePose(f, dualKf);

  if (state.wasmSim && document.getElementById("chkLiveCut")?.checked) {
    const stepMesh = hasDualTimeline
      ? state.wasmSim.stepToTime(frames, activeDualTimeSec, dualTimings)
      : state.wasmSim.stepToFrame(frames, clamped);
    if (stepMesh) {
      if (!stepMesh.unchanged) {
        updateStockMesh(stepMesh.vertices, stepMesh.indices, { deferWireframe: Boolean(state.playing) });
      }
      const remPct = Number((stepMesh.removedPercent || 0).toFixed(1));
      if (lbl) lbl.textContent = `${clamped + 1} / ${frames.length} · ${remPct}%`;
      window.__opencamLiveIpwState = {
        active: true,
        mode: state.wasmSim.mode,
        frameIdx: clamped,
        totalFrames: frames.length,
        removedPercent: Number((stepMesh.removedPercent || 0).toFixed(2)),
        vertexCount: Math.floor((stepMesh.vertices?.length || 0) / 3),
        triangleCount: Math.floor((stepMesh.indices?.length || 0) / 3),
      };
    }
  }

  if (dualKf) {
    document.getElementById("droX").textContent = (dualKf.ch1_x * 2).toFixed(3);
    document.getElementById("droY").textContent = dualKf.ch2_is_subspindle
      ? `W${dualKf.subspindle_w.toFixed(1)}`
      : (dualKf.ch2_x * 2).toFixed(3);
    document.getElementById("droZ").textContent = dualKf.ch1_z.toFixed(3);
  } else {
    document.getElementById("droX").textContent = (state.simPayload.is_mill_3axis ? f.x : f.x * 2).toFixed(3);
    document.getElementById("droY").textContent = (f.is_polar || Math.abs(f.c || 0) > 1e-4 ? f.c : f.y).toFixed(3);
    document.getElementById("droZ").textContent = f.z.toFixed(3);
  }
  const aVal = Number(f.a || 0);
  const bVal = Number(f.b || 0);
  const cVal = Number(f.c || 0);
  const abEl = document.getElementById("droAB");
  if (abEl) {
    if (Math.abs(aVal) > 1e-4 && Math.abs(bVal) > 1e-4) {
      abEl.textContent = `${aVal.toFixed(1)}/${bVal.toFixed(1)}`;
    } else {
      const abVal = Math.abs(aVal) > 1e-4 ? aVal : bVal;
      abEl.textContent = abVal.toFixed(2);
    }
    const lim = state.simPayload.axis_limits;
    let limErr = false;
    let limWarn = false;
    if (lim) {
      if (Math.abs(aVal) > 1e-4) {
        if (aVal < lim.a_min - 1e-3 || aVal > lim.a_max + 1e-3) limErr = true;
        else if (aVal < lim.a_min + 5 || aVal > lim.a_max - 5) limWarn = true;
      }
      if (Math.abs(bVal) > 1e-4) {
        if (bVal < lim.b_min - 1e-3 || bVal > lim.b_max + 1e-3) limErr = true;
        else if (bVal < lim.b_min + 5 || bVal > lim.b_max - 5) limWarn = true;
      }
      if (lim.c_continuous === false && !f.is_polar && Math.abs(cVal) > 360.0) limErr = true;
    }
    abEl.classList.toggle("dro-limit-err", limErr);
    abEl.classList.toggle("dro-limit-warn", !limErr && limWarn);
  }

  const activeIssue = (state.simPayload.collisions || []).find((c) => {
    const s = Number(c.frame_index ?? c.block_index ?? -1);
    const e = Number(c.frame_end_index ?? s);
    return clamped >= s && clamped <= e;
  });
  if (activeIssue) {
    highlightCollisionPoint(activeIssue, false);
  } else {
    clearGroup(grpCollisionMarker);
  }
  document.getElementById("droT").textContent = `T${String(f.tool_number).padStart(2, "0")}`;
  document.getElementById("droS").textContent = String(Math.round(f.spindle_rpm || 0));
  document.getElementById("droF").textContent = Number(f.feed || 0).toFixed(2);

  document.querySelectorAll(".op-card").forEach((el) => {
    el.classList.toggle("active-op", el.dataset.opId === f.op_id);
  });

  if (onFrameChangedCallback) onFrameChangedCallback(f, clamped);
}

// =============================================================================
// Industrial Robotics CAM 3D Cell (6-8X Robot Arm + E1/E2 + Reachability Map)
// =============================================================================

function _setCncSceneVisible(visible) {
  if (workpiecePivot) workpiecePivot.visible = visible;
  if (grpChuck) grpChuck.visible = visible;
  if (grpSubSpindle) grpSubSpindle.visible = visible;
  if (grpMachineTree) grpMachineTree.visible = visible;
  if (grpTool) grpTool.visible = visible;
  if (grpToolCh2) grpToolCh2.visible = visible;
}

function _addRobotCylinderBetween(group, p0, p1, r0, r1, mat) {
  const v0 = new THREE.Vector3(p0[0], p0[1], p0[2]);
  const v1 = new THREE.Vector3(p1[0], p1[1], p1[2]);
  const dir = new THREE.Vector3().subVectors(v1, v0);
  const len = dir.length();
  if (len < 1e-3) return;
  const geo = new THREE.CylinderGeometry(r1, r0, len, 18);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(v0).add(v1).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  group.add(mesh);
}

export function clearRoboticsCell3D() {
  if (grpRobotics) clearGroup(grpRobotics);
  if (grpCadPreview) clearGroup(grpCadPreview);
  _setCncSceneVisible(true);
  window.__opencamRobotics3DState = { active: false, robotKey: "", frameIdx: 0, waypointCount: 0, reachCells: 0 };
  window.__opencamCadPreviewState = { active: false, faces: 0, volumeMm3: 0 };
  fitCameraToScene("iso");
}

export function renderRoboticsCell3D(payload, frameIdx = 0, options = {}) {
  if (!grpRobotics || !payload || !payload.trajectory || !payload.trajectory.waypoints?.length) return;
  const { showReachability = true, focusCamera = false } = options;
  clearGroup(grpRobotics);
  if (grpCadPreview) clearGroup(grpCadPreview);
  window.__opencamCadPreviewState = { active: false, faces: 0, volumeMm3: 0 };
  _setCncSceneVisible(false);

  const wps = payload.trajectory.waypoints;
  const clamped = Math.max(0, Math.min(wps.length - 1, Math.floor(frameIdx)));
  const wp = wps[clamped];
  const pts = wp.joint_positions_mm || [];
  const ext = payload.trajectory.external_axes || {};
  const scale = 0.085; // Scale mm robot cell (~2000 mm) cleanly into Studio CAD viewport coordinates

  const cellRoot = new THREE.Group();
  cellRoot.scale.set(scale, scale, scale);
  grpRobotics.add(cellRoot);

  const brandHex = typeof payload.brand_color_hex === "string" && payload.brand_color_hex.startsWith("#")
    ? parseInt(payload.brand_color_hex.slice(1), 16)
    : 0xf97316;
  const matBrand = satinMetal(brandHex, 0.36);
  const matDark = satinMetal(0x334155, 0.45);
  const matSteel = satinMetal(0x94a3b8, 0.32);
  const matRail = satinMetal(0x475569, 0.5);

  // 1. 7th axis linear rail (E1) if enabled
  if (ext.track_enabled) {
    const lo = Number((ext.track_limits_mm || [-1500, 1500])[0]);
    const hi = Number((ext.track_limits_mm || [-1500, 1500])[1]);
    const span = Math.max(800, hi - lo);
    const mid = 0.5 * (lo + hi);
    const railGeo = new THREE.BoxGeometry(ext.track_axis === "y" ? 360 : span, ext.track_axis === "y" ? span : 360, 95);
    const railMesh = new THREE.Mesh(railGeo, matRail);
    railMesh.position.set(ext.track_axis === "y" ? 0 : mid, ext.track_axis === "y" ? mid : 0, -48);
    cellRoot.add(railMesh);
  }

  // 2. Pedestal base at robot E1 position
  const basePt = pts[0] || [0, 0, 0];
  const ped = new THREE.Mesh(new THREE.CylinderGeometry(235, 275, 160, 28), matDark);
  ped.rotation.x = Math.PI / 2;
  ped.position.set(basePt[0], basePt[1], basePt[2] + 80);
  cellRoot.add(ped);

  // 3. Articulated 6-axis robot links & joint housings
  const linkRadii = [145, 118, 98, 78, 62, 48, 28];
  for (let i = 0; i < pts.length - 1; i++) {
    const isTool = i === pts.length - 2 && pts.length >= 8;
    const mat = isTool ? matSteel : (i === 0 ? matDark : matBrand);
    const r0 = linkRadii[Math.min(i, linkRadii.length - 1)];
    const r1 = linkRadii[Math.min(i + 1, linkRadii.length - 1)];
    _addRobotCylinderBetween(cellRoot, pts[i], pts[i + 1], r0, isTool ? r1 * 0.45 : r1, mat);

    const jSphere = new THREE.Mesh(new THREE.SphereGeometry(r0 * 1.06, 18, 14), i % 2 === 0 ? matDark : matBrand);
    jSphere.position.set(pts[i][0], pts[i][1], pts[i][2]);
    cellRoot.add(jSphere);
  }

  // 4. 8th axis rotary positioner table (E2) or workpiece fixture stand
  const ttCenter = ext.turntable_center_mm || [1050, 0, 480];
  const tablePos = ext.turntable_enabled
    ? ttCenter
    : [wp.pose_world[0], wp.pose_world[1], Math.max(80, wp.pose_world[2] - 110)];
  const tableCyl = new THREE.Mesh(new THREE.CylinderGeometry(240, 260, 60, 32), matDark);
  tableCyl.rotation.x = Math.PI / 2;
  tableCyl.position.set(tablePos[0], tablePos[1], tablePos[2] - 30);
  cellRoot.add(tableCyl);

  const plate = new THREE.Mesh(new THREE.CylinderGeometry(210, 210, 18, 32), matSteel);
  plate.rotation.x = Math.PI / 2;
  plate.position.set(tablePos[0], tablePos[1], tablePos[2] + 9);
  plate.rotation.z = ((wp.e2_deg || 0) * Math.PI) / 180;
  cellRoot.add(plate);

  // 5. Full 3D TCP trajectory polyline
  const pathCoords = [];
  for (const w of wps) {
    const wpPts = w.joint_positions_mm || [];
    const tip = wpPts.length ? wpPts[wpPts.length - 1] : w.pose_world;
    if (tip) pathCoords.push(new THREE.Vector3(tip[0], tip[1], tip[2]));
  }
  if (pathCoords.length >= 2) {
    const pGeo = new THREE.BufferGeometry().setFromPoints(pathCoords);
    const pMat = new THREE.LineBasicMaterial({ color: 0x0284c7, linewidth: 2 });
    cellRoot.add(new THREE.Line(pGeo, pMat));
  }

  // Highlight active TCP marker
  if (pts.length) {
    const tip = pts[pts.length - 1];
    const tipMarker = new THREE.Mesh(
      new THREE.SphereGeometry(28, 16, 12),
      new THREE.MeshBasicMaterial({ color: wp.singularity_risk > 0.35 ? 0xdc2626 : 0x16a34a })
    );
    tipMarker.position.set(tip[0], tip[1], tip[2]);
    cellRoot.add(tipMarker);
  }

  // 6. Optional 3D Reachability Map voxel cloud (green = sweet spot, amber = near singularity, red = unreachable)
  const reachCells = payload.reachability?.cells || [];
  if (showReachability && reachCells.length) {
    const sphereGeo = new THREE.SphereGeometry(32, 10, 8);
    const matGood = new THREE.MeshBasicMaterial({ color: 0x16a34a, transparent: true, opacity: 0.42 });
    const matWarn = new THREE.MeshBasicMaterial({ color: 0xd97706, transparent: true, opacity: 0.48 });
    const matBad = new THREE.MeshBasicMaterial({ color: 0xdc2626, transparent: true, opacity: 0.52 });
    for (const c of reachCells) {
      const mat = !c.reachable ? matBad : (c.score >= 0.65 ? matGood : matWarn);
      const m = new THREE.Mesh(sphereGeo, mat);
      m.position.set(c.x, c.y, c.z);
      cellRoot.add(m);
    }
  }

  window.__opencamRobotics3DState = {
    active: true,
    robotKey: payload.robot_key,
    process: payload.process,
    dialect: payload.dialect,
    frameIdx: clamped,
    waypointCount: wps.length,
    reachCells: showReachability ? reachCells.length : 0,
    e1: Number(wp.e1_mm || 0),
    e2: Number(wp.e2_deg || 0),
  };

  if (focusCamera && camera && controls) {
    camera.up.set(0, 0, 1);
    const cx = (basePt[0] + tablePos[0]) * 0.5 * scale;
    const cy = (basePt[1] + tablePos[1]) * 0.5 * scale;
    const cz = 740 * scale;
    controls.target.set(cx, cy, cz);
    camera.position.set(cx + 185, cy - 315, cz + 135);
    camera.updateProjectionMatrix();
    controls.update();
  }
}

// =============================================================================
// Built-in Parametric 2D/3D CAD Modeler 3D B-Rep Preview
// =============================================================================

export function clearCadPreview3D() {
  if (grpCadPreview) clearGroup(grpCadPreview);
  _setCncSceneVisible(true);
  window.__opencamCadPreviewState = { active: false, faces: 0, volumeMm3: 0 };
  fitCameraToScene("iso");
}

export function renderCadPreview3D(buildRes, focusCamera = true) {
  if (!grpCadPreview || !buildRes || !Array.isArray(buildRes.mesh_vertices) || buildRes.mesh_vertices.length < 9) return;
  clearGroup(grpCadPreview);
  if (grpRobotics) clearGroup(grpRobotics);
  _setCncSceneVisible(false);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(buildRes.mesh_vertices, 3));
  geo.setIndex(buildRes.mesh_indices || []);
  geo.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    color: 0xc5d2df,
    metalness: 0.28,
    roughness: 0.42,
    envMapIntensity: 1.05,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  grpCadPreview.add(mesh);

  const edgeGeo = new THREE.EdgesGeometry(geo, 22);
  const edgeMat = new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.78 });
  grpCadPreview.add(new THREE.LineSegments(edgeGeo, edgeMat));

  const bmin = buildRes.bbox_min_mm || [0, 0, 0];
  const bmax = buildRes.bbox_max_mm || [100, 100, 30];
  const cx = 0.5 * (Number(bmin[0]) + Number(bmax[0]));
  const cy = 0.5 * (Number(bmin[1]) + Number(bmax[1]));
  const cz = 0.5 * (Number(bmin[2]) + Number(bmax[2]));
  const diag = Math.max(
    45,
    Math.hypot(Number(bmax[0]) - Number(bmin[0]), Number(bmax[1]) - Number(bmin[1]), Number(bmax[2]) - Number(bmin[2]))
  );

  // Subtle datum axes triad at CAD origin
  const axes = new THREE.AxesHelper(Math.max(18, diag * 0.25));
  grpCadPreview.add(axes);

  window.__opencamCadPreviewState = {
    active: true,
    name: buildRes.name || "",
    faces: Number(buildRes.face_count || 0),
    edges: Number(buildRes.edge_count || 0),
    volumeMm3: Number(buildRes.volume_mm3 || 0),
  };

  if (focusCamera && camera && controls) {
    camera.up.set(0, 0, 1);
    controls.target.set(cx, cy, cz);
    camera.position.set(cx + diag * 1.15, cy - diag * 1.25, cz + diag * 0.92);
    camera.updateProjectionMatrix();
    controls.update();
  }
}

// =============================================================================
// CIMCO Edit / VERICUT Light 3D Backplot + Bidirectional Segment Picking
// =============================================================================

let _cimcoPickHandler = null;
let _cimcoPickListenerBound = false;
let _cimcoSceneDiag = 80;
let _cimcoPtrDown = null;

export function clearCimcoToolpath3D() {
  _cimcoPickHandler = null;
  if (grpCadPreview) clearGroup(grpCadPreview);
  _setCncSceneVisible(true);
  window.__opencamCimco3DState = { active: false, segments: 0, activeIndex: -1, lineNo: 0 };
  fitCameraToScene("iso");
}

export function renderCimcoToolpath3D(result, activeSegmentIdx = 0, focusCamera = true, onPickSegment = null) {
  if (!grpCadPreview || !result || !Array.isArray(result.segments) || result.segments.length === 0) return;
  clearGroup(grpCadPreview);
  if (grpRobotics) clearGroup(grpRobotics);
  _setCncSceneVisible(false);
  _cimcoPickHandler = typeof onPickSegment === "function" ? onPickSegment : null;

  const segs = result.segments;
  const clamped = Math.max(0, Math.min(segs.length - 1, Math.floor(activeSegmentIdx)));

  const matRapid = new THREE.LineDashedMaterial({ color: 0xdc2626, dashSize: 2.2, gapSize: 1.4, opacity: 0.72, transparent: true });
  const matCut = new THREE.LineBasicMaterial({ color: 0x1d4ed8 });
  const matComp3D = new THREE.LineBasicMaterial({ color: 0x059669 });
  const matArc = new THREE.LineBasicMaterial({ color: 0x0369a1 });
  const matDrill = new THREE.LineBasicMaterial({ color: 0x15803d });
  const matActive = new THREE.MeshBasicMaterial({ color: 0xe11d48 });

  // Draw individual pickable segments (capped for responsiveness on huge programs)
  const stride = segs.length > 2000 ? Math.ceil(segs.length / 2000) : 1;
  for (let i = 0; i < segs.length; i += stride) {
    const s = segs[i];
    const p0 = new THREE.Vector3(s.p0[0], s.p0[1], s.p0[2]);
    const p1 = new THREE.Vector3(s.p1[0], s.p1[1], s.p1[2]);
    const g = new THREE.BufferGeometry().setFromPoints([p0, p1]);
    const m =
      s.motion === "rapid"
        ? matRapid
        : s.comp_3d_active
        ? matComp3D
        : s.motion === "cycle_drill"
        ? matDrill
        : s.motion.startsWith("arc")
        ? matArc
        : matCut;
    const line = new THREE.Line(g, m);
    if (s.motion === "rapid") line.computeLineDistances();
    line.userData = { cimcoSegmentIndex: s.index, lineNo: s.line_no ?? s.source_line };
    grpCadPreview.add(line);
  }

  // Highlight active segment as crisp 3D cylinder + tilted tool-axis arrow
  const act = segs[clamped];
  const a0 = new THREE.Vector3(act.p0[0], act.p0[1], act.p0[2]);
  const a1 = new THREE.Vector3(act.p1[0], act.p1[1], act.p1[2]);
  const segVec = new THREE.Vector3().subVectors(a1, a0);
  const segLen = segVec.length();
  const b = result.bounds || { x_min: -20, x_max: 20, y_min: -20, y_max: 20, z_min: -10, z_max: 15 };
  const diag = Math.max(30, Math.hypot((b.x_max - b.x_min) || 40, (b.y_max - b.y_min) || 40, (b.z_max - b.z_min) || 20));
  _cimcoSceneDiag = diag;
  const rTube = Math.max(0.45, Math.min(2.2, diag * 0.008));

  if (segLen > 1e-4) {
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(rTube, rTube, segLen, 10), matActive);
    cyl.position.copy(a0).add(a1).multiplyScalar(0.5);
    cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), segVec.clone().normalize());
    cyl.userData = { cimcoSegmentIndex: act.index, lineNo: act.line_no ?? act.source_line };
    grpCadPreview.add(cyl);
  }

  // Tool tip & tool-axis marker at active endpoint
  const tipSphere = new THREE.Mesh(new THREE.SphereGeometry(rTube * 1.9, 14, 10), matActive);
  tipSphere.position.copy(a1);
  grpCadPreview.add(tipSphere);

  const ax = act.tool_axis || [0, 0, 1];
  const axDir = new THREE.Vector3(ax[0], ax[1], ax[2]).normalize();
  const holderLen = Math.max(12, diag * 0.18);
  const holder = new THREE.Mesh(
    new THREE.CylinderGeometry(rTube * 1.5, rTube * 1.1, holderLen, 12),
    new THREE.MeshStandardMaterial({ color: 0xf59e0b, metalness: 0.45, roughness: 0.32 })
  );
  holder.position.copy(a1).addScaledVector(axDir, holderLen * 0.5);
  holder.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), axDir);
  grpCadPreview.add(holder);

  // Render 3D surface normal vector arrow when 3D compensation (G41.2/G42.2/CUT3DF/LN) is active
  if (act.comp_3d_active && Array.isArray(act.surface_normal) && act.surface_normal.length === 3) {
    const nDir = new THREE.Vector3(act.surface_normal[0], act.surface_normal[1], act.surface_normal[2]);
    if (nDir.lengthSq() > 1e-8) {
      const arrowLen = Math.max(8, diag * 0.14);
      const arrow = new THREE.ArrowHelper(nDir.normalize(), a1, arrowLen, 0x10b981, arrowLen * 0.25, arrowLen * 0.14);
      grpCadPreview.add(arrow);
    }
  }

  const axes = new THREE.AxesHelper(Math.max(14, diag * 0.22));
  grpCadPreview.add(axes);

  // Bind one-time click raycaster on renderer DOM element for 3D segment -> G-code line jump
  if (!_cimcoPickListenerBound && renderer && renderer.domElement) {
    _cimcoPickListenerBound = true;
    renderer.domElement.addEventListener("pointerdown", (ev) => {
      _cimcoPtrDown = { x: ev.clientX, y: ev.clientY };
    });
    renderer.domElement.addEventListener("click", (ev) => {
      if (!_cimcoPickHandler || !camera || !grpCadPreview || !grpCadPreview.children.length) return;
      if (_cimcoPtrDown && Math.hypot(ev.clientX - _cimcoPtrDown.x, ev.clientY - _cimcoPtrDown.y) > 5) return;
      const rect = renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((ev.clientX - rect.left) / rect.width) * 2 - 1,
        -((ev.clientY - rect.top) / rect.height) * 2 + 1
      );
      const rc = new THREE.Raycaster();
      rc.params.Line.threshold = Math.max(1.5, _cimcoSceneDiag * 0.025);
      rc.setFromCamera(ndc, camera);
      const hits = rc.intersectObjects(grpCadPreview.children, false);
      for (const h of hits) {
        const idx = h.object?.userData?.cimcoSegmentIndex;
        if (typeof idx === "number") {
          _cimcoPickHandler(idx);
          break;
        }
      }
    });
  }

  window.__opencamCimco3DState = {
    active: true,
    filename: result.filename || "",
    dialect: result.dialect || "",
    segments: segs.length,
    activeIndex: clamped,
    sourceLine: act.source_line,
    lineNo: act.line_no ?? act.source_line,
    gModes: act.g_modes || [],
    comp3dActive: Boolean(act.comp_3d_active),
  };

  if (focusCamera && camera && controls) {
    const cx = 0.5 * ((b.x_min ?? 0) + (b.x_max ?? 0));
    const cy = 0.5 * ((b.y_min ?? 0) + (b.y_max ?? 0));
    const cz = 0.5 * ((b.z_min ?? 0) + (b.z_max ?? 0));
    camera.up.set(0, 0, 1);
    controls.target.set(cx, cy, cz);
    camera.position.set(cx + diag * 1.15, cy - diag * 1.25, cz + diag * 0.92);
    camera.updateProjectionMatrix();
    controls.update();
  }
}

// =============================================================================
// 4-Axis Wire EDM (XYUV) 3D Ruled-Surface Cut & Slug Drop Visualization
// =============================================================================

export function clearWireEdm3DSimulation() {
  if (grpCadPreview) clearGroup(grpCadPreview);
  _setCncSceneVisible(true);
  window.__opencamWireEdm3DState = { active: false };
  fitCameraToScene("iso");
}

function _buildBufferGeomFromMesh(meshPayload) {
  const verts = meshPayload?.vertices || [];
  const inds = meshPayload?.indices || [];
  if (!verts.length || !inds.length) return null;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
  g.setIndex(inds);
  g.computeVertexNormals();
  return g;
}

export function renderWireEdm3DSimulation(simResult, wireIdx = 0, focusCamera = true) {
  if (!grpCadPreview || !simResult) return;
  clearGroup(grpCadPreview);
  if (grpRobotics) clearGroup(grpRobotics);
  _setCncSceneVisible(false);

  // 1) Cut workpiece block (steel PBR with crisp edge wireframe)
  const wpGeom = _buildBufferGeomFromMesh(simResult.workpiece_mesh);
  if (wpGeom) {
    const wpMesh = new THREE.Mesh(
      wpGeom,
      new THREE.MeshStandardMaterial({
        color: 0x64748b,
        metalness: 0.55,
        roughness: 0.35,
        transparent: true,
        opacity: 0.84,
        side: THREE.DoubleSide,
      })
    );
    grpCadPreview.add(wpMesh);
    const wpEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(wpGeom, 20),
      new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.5 })
    );
    grpCadPreview.add(wpEdges);
  }

  // 2) Ruled 4-axis cut surface between lower XY and upper UV contours
  const ruledGeom = _buildBufferGeomFromMesh(simResult.ruled_cut_mesh);
  if (ruledGeom) {
    const ruledMesh = new THREE.Mesh(
      ruledGeom,
      new THREE.MeshStandardMaterial({
        color: 0x06b6d4,
        metalness: 0.2,
        roughness: 0.4,
        transparent: true,
        opacity: 0.32,
        side: THREE.DoubleSide,
      })
    );
    grpCadPreview.add(ruledMesh);
  }

  // 3) Cut slug solid (amber/copper PBR, displaced downward if slug_detached)
  const slugGeom = _buildBufferGeomFromMesh(simResult.slug_mesh);
  const slugInfo = simResult.slug || {};
  const dropVec = Array.isArray(slugInfo.drop_vector_mm) ? slugInfo.drop_vector_mm : [0, 0, 0];
  if (slugGeom) {
    const slugColor = slugInfo.slug_detached ? 0xf97316 : 0xd97706;
    const slugMesh = new THREE.Mesh(
      slugGeom,
      new THREE.MeshStandardMaterial({
        color: slugColor,
        metalness: 0.5,
        roughness: 0.32,
        side: THREE.DoubleSide,
      })
    );
    slugMesh.position.set(dropVec[0] || 0, dropVec[1] || 0, dropVec[2] || 0);
    grpCadPreview.add(slugMesh);
    const slugEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(slugGeom, 22),
      new THREE.LineBasicMaterial({ color: 0x7c2d12, transparent: true, opacity: 0.65 })
    );
    slugEdges.position.copy(slugMesh.position);
    grpCadPreview.add(slugEdges);
  }

  // 4) Glue tabs (intact green connectors between workpiece and slug)
  const tabs = Array.isArray(slugInfo.glue_tabs) ? slugInfo.glue_tabs : [];
  for (const tab of tabs) {
    if (!tab.intact) continue;
    const pLo = new THREE.Vector3(...(tab.center_lower || [0, 0, 0]));
    const pHi = new THREE.Vector3(...(tab.center_upper || [0, 0, simResult.workpiece_height_mm || 30]));
    const tv = new THREE.Vector3().subVectors(pHi, pLo);
    const tLen = Math.max(0.5, tv.length());
    const tabMesh = new THREE.Mesh(
      new THREE.CylinderGeometry(Math.max(0.6, (tab.width_mm || 1.2) * 0.45), Math.max(0.6, (tab.width_mm || 1.2) * 0.45), tLen, 10),
      new THREE.MeshStandardMaterial({ color: 0x16a34a, metalness: 0.25, roughness: 0.4 })
    );
    tabMesh.position.copy(pLo).add(pHi).multiplyScalar(0.5);
    tabMesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tv.clone().normalize());
    grpCadPreview.add(tabMesh);
  }

  // 5) Lower XY & Upper UV contour guide lines + brass wire at current wireIdx
  const guides = Array.isArray(simResult.wire_guides) ? simResult.wire_guides : [];
  const clampedIdx = guides.length ? Math.max(0, Math.min(guides.length - 1, Math.floor(wireIdx))) : 0;
  if (guides.length >= 2) {
    const lowPts = guides.map((g) => new THREE.Vector3(g.x, g.y, g.z_lower));
    const upPts = guides.map((g) => new THREE.Vector3(g.x_upper, g.y_upper, g.z_upper));
    grpCadPreview.add(
      new THREE.Line(new THREE.BufferGeometry().setFromPoints(lowPts), new THREE.LineBasicMaterial({ color: 0x2563eb }))
    );
    grpCadPreview.add(
      new THREE.Line(new THREE.BufferGeometry().setFromPoints(upPts), new THREE.LineBasicMaterial({ color: 0x7c3aed }))
    );

    const cur = guides[clampedIdx];
    const wLo = new THREE.Vector3(cur.x, cur.y, cur.z_lower - 8.0);
    const wHi = new THREE.Vector3(cur.x_upper, cur.y_upper, cur.z_upper + 8.0);
    const wVec = new THREE.Vector3().subVectors(wHi, wLo);
    const wireCyl = new THREE.Mesh(
      new THREE.CylinderGeometry(0.45, 0.45, Math.max(1.0, wVec.length()), 10),
      new THREE.MeshStandardMaterial({ color: 0xeab308, metalness: 0.85, roughness: 0.2, emissive: 0x713f12, emissiveIntensity: 0.25 })
    );
    wireCyl.position.copy(wLo).add(wHi).multiplyScalar(0.5);
    wireCyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), wVec.clone().normalize());
    grpCadPreview.add(wireCyl);

    // Upper & lower diamond wire-guide nozzles
    const nozzleMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.65, roughness: 0.3 });
    const loNozzle = new THREE.Mesh(new THREE.ConeGeometry(2.6, 5.5, 14), nozzleMat);
    loNozzle.position.set(cur.x, cur.y, cur.z_lower - 6.0);
    loNozzle.rotation.x = Math.PI * 0.5;
    grpCadPreview.add(loNozzle);

    const hiNozzle = new THREE.Mesh(new THREE.ConeGeometry(2.6, 5.5, 14), nozzleMat);
    hiNozzle.position.set(cur.x_upper, cur.y_upper, cur.z_upper + 6.0);
    hiNozzle.rotation.x = -Math.PI * 0.5;
    grpCadPreview.add(hiNozzle);
  }

  const sb = Array.isArray(simResult.stock_box_mm) ? simResult.stock_box_mm : [-30, 30, -30, 30, 0, 30];
  const diag = Math.max(40, Math.hypot(sb[1] - sb[0], sb[3] - sb[2], sb[5] - sb[4]));
  grpCadPreview.add(new THREE.AxesHelper(Math.max(16, diag * 0.24)));

  window.__opencamWireEdm3DState = {
    active: true,
    wireIdx: clampedIdx,
    guideCount: guides.length,
    slugDetached: Boolean(slugInfo.slug_detached),
    slugStatus: slugInfo.status || "held_by_tabs",
    slugVolumeMm3: Number(slugInfo.volume_mm3 || 0),
    maxTaperDeg: Number(simResult.max_taper_deg || 0),
    uvWithinLimits: Boolean(simResult.uv_within_limits),
  };

  if (focusCamera && camera && controls) {
    const cx = 0.5 * (sb[0] + sb[1]);
    const cy = 0.5 * (sb[2] + sb[3]);
    const cz = 0.5 * (sb[4] + sb[5]);
    camera.up.set(0, 0, 1);
    controls.target.set(cx, cy, cz);
    camera.position.set(cx + diag * 1.15, cy - diag * 1.25, cz + diag * 0.95);
    camera.updateProjectionMatrix();
    controls.update();
  }
}

// =============================================================================
// Manual Shop-Floor 3D Editing: Draggable Entry Point & Keep-Out Clamp Volumes
// =============================================================================

let _grpShopfloorEdit = null;
let _entryMarkerMesh = null;
let _entryDragEnabled = false;
let _entryDragging = false;
let _entryDragPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
let _entryDragCallback = null;
let _entryDragListenersBound = false;

function _ensureShopfloorEditGroup() {
  if (!_grpShopfloorEdit && scene) {
    _grpShopfloorEdit = new THREE.Group();
    _grpShopfloorEdit.name = "shopfloorEditOverlay";
    scene.add(_grpShopfloorEdit);
  }
  return _grpShopfloorEdit;
}

export function renderShopfloorEditOverlay3D({
  entryPoint = null,
  keepOutZones = [],
  holeCaps = [],
  dragEnabled = false,
  onEntryDragged = null,
} = {}) {
  const grp = _ensureShopfloorEditGroup();
  if (!grp) return;
  clearGroup(grp);
  _entryMarkerMesh = null;
  _entryDragEnabled = Boolean(dragEnabled);
  _entryDragCallback = typeof onEntryDragged === "function" ? onEntryDragged : null;

  // 1) Semi-transparent red/amber keep-out clamp boxes with crisp wireframe edges
  const matFill = new THREE.MeshStandardMaterial({
    color: 0xdc2626,
    transparent: true,
    opacity: 0.28,
    roughness: 0.45,
    metalness: 0.1,
    depthWrite: false,
  });
  for (const z of keepOutZones || []) {
    if (z.enabled === false || !Array.isArray(z.bmin) || !Array.isArray(z.bmax)) continue;
    const sx = Math.max(2, Math.abs(z.bmax[0] - z.bmin[0]));
    const sy = Math.max(2, Math.abs(z.bmax[1] - z.bmin[1]));
    const sz = Math.max(2, Math.abs(z.bmax[2] - z.bmin[2]));
    const cx = 0.5 * (Number(z.bmin[0]) + Number(z.bmax[0]));
    const cy = 0.5 * (Number(z.bmin[1]) + Number(z.bmax[1]));
    const cz = 0.5 * (Number(z.bmin[2]) + Number(z.bmax[2]));
    const box = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), matFill);
    box.position.set(cx, cy, cz);
    box.userData = { keepOutId: z.id };
    grp.add(box);
    addCrispEdges(box, grp, 0xb91c1c, 0.92, 15);
  }

  // 2) Draggable 3D entry point cone + glowing ring
  if (Array.isArray(entryPoint) && entryPoint.length >= 2) {
    const ex = Number(entryPoint[0]) || 0;
    const ey = Number(entryPoint[1]) || 0;
    const ez = Number(entryPoint[2] ?? 4) || 0;
    const marker = new THREE.Group();
    marker.position.set(ex, ey, ez);

    const tip = new THREE.Mesh(
      new THREE.ConeGeometry(2.6, 8.5, 16),
      new THREE.MeshStandardMaterial({
        color: _entryDragEnabled ? 0x16a34a : 0x059669,
        emissive: _entryDragEnabled ? 0x14532d : 0x000000,
        roughness: 0.3,
        metalness: 0.25,
      })
    );
    tip.rotation.x = -Math.PI / 2;
    tip.position.set(0, 0, 4.25);
    tip.userData = { isEntryHandle: true };
    marker.add(tip);

    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(4.2, 0.48, 10, 24),
      new THREE.MeshBasicMaterial({ color: 0x15803d })
    );
    ring.userData = { isEntryHandle: true };
    marker.add(ring);

    grp.add(marker);
    _entryMarkerMesh = marker;
    _entryDragPlane.set(new THREE.Vector3(0, 0, 1), -ez);
  }

  if (!_entryDragListenersBound && renderer && renderer.domElement) {
    _entryDragListenersBound = true;
    const dom = renderer.domElement;
    const getNdc = (ev) => {
      const rect = dom.getBoundingClientRect();
      return new THREE.Vector2(
        ((ev.clientX - rect.left) / rect.width) * 2 - 1,
        -((ev.clientY - rect.top) / rect.height) * 2 + 1
      );
    };

    dom.addEventListener("pointerdown", (ev) => {
      if (!_entryDragEnabled || !_entryMarkerMesh || !camera || ev.button !== 0) return;
      const rc = new THREE.Raycaster();
      rc.setFromCamera(getNdc(ev), camera);
      const hits = rc.intersectObjects(_entryMarkerMesh.children, true);
      if (hits.length > 0) {
        _entryDragging = true;
        if (controls) controls.enabled = false;
        dom.style.cursor = "grabbing";
        ev.stopPropagation();
      }
    });

    dom.addEventListener("pointermove", (ev) => {
      if (!_entryDragging || !_entryMarkerMesh || !camera) return;
      const rc = new THREE.Raycaster();
      rc.setFromCamera(getNdc(ev), camera);
      const target = new THREE.Vector3();
      if (rc.ray.intersectPlane(_entryDragPlane, target)) {
        _entryMarkerMesh.position.set(
          Math.round(target.x * 10) / 10,
          Math.round(target.y * 10) / 10,
          _entryMarkerMesh.position.z
        );
        window.__opencamShopfloor3DState = {
          ...(window.__opencamShopfloor3DState || {}),
          entryPoint: [
            _entryMarkerMesh.position.x,
            _entryMarkerMesh.position.y,
            _entryMarkerMesh.position.z,
          ],
        };
      }
    });

    window.addEventListener("pointerup", () => {
      if (!_entryDragging) return;
      _entryDragging = false;
      if (controls) controls.enabled = true;
      dom.style.cursor = "";
      if (_entryMarkerMesh && _entryDragCallback) {
        _entryDragCallback([
          Math.round(_entryMarkerMesh.position.x * 100) / 100,
          Math.round(_entryMarkerMesh.position.y * 100) / 100,
          Math.round(_entryMarkerMesh.position.z * 100) / 100,
        ]);
      }
    });
  }

  // 3) Semi-transparent technological hole caps for 3D milling preview
  if (Array.isArray(holeCaps) && holeCaps.length > 0) {
    for (const cap of holeCaps) {
      const r = Math.max(0.5, Number(cap.diameter_mm || 6) * 0.5);
      const h = Math.max(0.25, Number(cap.cap_thickness_mm || 0.5));
      const geo = new THREE.CylinderGeometry(r, r, h, 24);
      const mat = new THREE.MeshStandardMaterial({
        color: 0x0ea5e9,
        transparent: true,
        opacity: 0.55,
        roughness: 0.35,
        metalness: 0.15,
      });
      const mesh = new THREE.Mesh(geo, mat);
      const cx = Number(cap.center?.[0] || 0);
      const cy = Number(cap.center?.[1] || 0);
      const cz = Number(cap.center?.[2] || 0);
      const ax = new THREE.Vector3(
        Number(cap.axis?.[0] ?? 0),
        Number(cap.axis?.[1] ?? 0),
        Number(cap.axis?.[2] ?? 1)
      ).normalize();
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), ax);
      mesh.position.set(cx - ax.x * h * 0.5, cy - ax.y * h * 0.5, cz - ax.z * h * 0.5);
      mesh.userData = { holeCapId: cap.hole_id || "" };
      _grpShopfloorEdit.add(mesh);
    }
  }

  window.__opencamShopfloor3DState = {
    dragEnabled: _entryDragEnabled,
    entryPoint: entryPoint ? entryPoint.map(Number) : null,
    keepOutCount: (keepOutZones || []).filter((z) => z.enabled !== false).length,
    holeCapCount: Array.isArray(holeCaps) ? holeCaps.length : 0,
  };
}

export function clearShopfloorEditOverlay3D() {
  _entryDragEnabled = false;
  _entryDragging = false;
  _entryMarkerMesh = null;
  if (_grpShopfloorEdit) clearGroup(_grpShopfloorEdit);
  window.__opencamShopfloor3DState = { dragEnabled: false, entryPoint: null, keepOutCount: 0, holeCapCount: 0 };
}

// =============================================================================
// Interactive Multi-STEP 3D Fixture Assembly & Axis-Constrained Drag Gizmo
// =============================================================================

let _grpFixtureAssembly = null;
let _grpFixtureGizmo = null;
let _fixtureNodeGroups = new Map();
let _fixtureGizmoDragging = false;
let _fixtureGizmoAxis = null; // "x" | "y" | "z"
let _fixtureGizmoAxisVec = new THREE.Vector3(1, 0, 0);
let _fixtureGizmoPlane = new THREE.Plane();
let _fixtureGizmoStartHit = new THREE.Vector3();
let _fixtureGizmoStartPos = new THREE.Vector3();
let _fixtureGizmoMovedCb = null;
let _fixtureGizmoListenersBound = false;

function _ensureFixtureAssemblyGroups() {
  if (!scene) return false;
  if (!_grpFixtureAssembly) {
    _grpFixtureAssembly = new THREE.Group();
    _grpFixtureAssembly.name = "fixtureAssembly3D";
    scene.add(_grpFixtureAssembly);
  }
  if (!_grpFixtureGizmo) {
    _grpFixtureGizmo = new THREE.Group();
    _grpFixtureGizmo.name = "fixtureGizmo3D";
    scene.add(_grpFixtureGizmo);
  }
  return true;
}

function _buildAxisGizmoArrow(axisKey, dirVec, colorHex, len) {
  const grp = new THREE.Group();
  const shaftR = Math.max(0.55, len * 0.032);
  const headR = shaftR * 2.6;
  const headL = len * 0.24;
  const shaftL = len - headL;

  const mat = new THREE.MeshBasicMaterial({ color: colorHex, depthTest: false, transparent: true, opacity: 0.94 });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(shaftR, shaftR, shaftL, 12), mat);
  shaft.position.y = shaftL * 0.5;
  shaft.renderOrder = 25;
  shaft.userData = { gizmoAxis: axisKey };

  const head = new THREE.Mesh(new THREE.ConeGeometry(headR, headL, 14), mat);
  head.position.y = shaftL + headL * 0.5;
  head.renderOrder = 26;
  head.userData = { gizmoAxis: axisKey };

  // Generous invisible pointer hit cylinder around the axis handle
  const hitCyl = new THREE.Mesh(
    new THREE.CylinderGeometry(headR * 1.4, headR * 1.4, len, 8),
    new THREE.MeshBasicMaterial({ visible: false })
  );
  hitCyl.position.y = len * 0.5;
  hitCyl.userData = { gizmoAxis: axisKey };

  grp.add(shaft, head, hitCyl);
  grp.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dirVec.clone().normalize());
  return grp;
}

function _bindFixtureGizmoListeners() {
  if (_fixtureGizmoListenersBound || !renderer || !renderer.domElement) return;
  _fixtureGizmoListenersBound = true;
  const dom = renderer.domElement;

  const getNdc = (ev) => {
    const rect = dom.getBoundingClientRect();
    return new THREE.Vector2(
      ((ev.clientX - rect.left) / rect.width) * 2 - 1,
      -((ev.clientY - rect.top) / rect.height) * 2 + 1
    );
  };

  const finishDrag = (ev) => {
    if (!_fixtureGizmoDragging) return;
    _fixtureGizmoDragging = false;
    if (ev?.pointerId != null && dom.hasPointerCapture?.(ev.pointerId)) {
      try {
        dom.releasePointerCapture(ev.pointerId);
      } catch (_) {}
    }
    if (controls) controls.enabled = true;
    dom.style.cursor = "";
    const cid = state.selectedFixtureId;
    const nodeGrp = cid ? _fixtureNodeGroups.get(cid) : null;
    if (cid && nodeGrp && typeof _fixtureGizmoMovedCb === "function") {
      const p = [
        Math.round(nodeGrp.position.x * 10) / 10,
        Math.round(nodeGrp.position.y * 10) / 10,
        Math.round(nodeGrp.position.z * 10) / 10,
      ];
      _fixtureGizmoMovedCb(cid, p);
    }
  };

  dom.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || !state.fixtureGizmoEnabled || !_grpFixtureGizmo || !_grpFixtureGizmo.visible || !camera) return;
    const cid = state.selectedFixtureId;
    const nodeGrp = cid ? _fixtureNodeGroups.get(cid) : null;
    if (!nodeGrp) return;
    const rc = new THREE.Raycaster();
    rc.setFromCamera(getNdc(ev), camera);
    const hits = rc.intersectObjects(_grpFixtureGizmo.children, true);
    const axisHit = hits.find((h) => h.object.userData?.gizmoAxis);
    if (!axisHit) return;

    const ax = axisHit.object.userData.gizmoAxis;
    _fixtureGizmoAxis = ax;
    _fixtureGizmoAxisVec.set(ax === "x" ? 1 : 0, ax === "y" ? 1 : 0, ax === "z" ? 1 : 0);
    // Build drag plane containing the selected axis and facing the camera
    const camDir = new THREE.Vector3();
    camera.getWorldDirection(camDir);
    const planeSide = new THREE.Vector3().crossVectors(_fixtureGizmoAxisVec, camDir);
    const planeNormal = new THREE.Vector3().crossVectors(planeSide, _fixtureGizmoAxisVec);
    if (planeNormal.lengthSq() < 1e-6) planeNormal.copy(camDir);
    planeNormal.normalize();
    _fixtureGizmoPlane.setFromNormalAndCoplanarPoint(planeNormal, _grpFixtureGizmo.position);

    if (rc.ray.intersectPlane(_fixtureGizmoPlane, _fixtureGizmoStartHit)) {
      _fixtureGizmoStartPos.copy(nodeGrp.position);
      _fixtureGizmoDragging = true;
      if (controls) controls.enabled = false;
      dom.style.cursor = "grabbing";
      try {
        dom.setPointerCapture?.(ev.pointerId);
      } catch (_) {}
      ev.stopPropagation();
    }
  });

  dom.addEventListener("pointermove", (ev) => {
    if (!_fixtureGizmoDragging || !camera) return;
    const cid = state.selectedFixtureId;
    const nodeGrp = cid ? _fixtureNodeGroups.get(cid) : null;
    if (!nodeGrp) return;
    const rc = new THREE.Raycaster();
    rc.setFromCamera(getNdc(ev), camera);
    const curHit = new THREE.Vector3();
    if (rc.ray.intersectPlane(_fixtureGizmoPlane, curHit)) {
      const delta = curHit.sub(_fixtureGizmoStartHit);
      const proj = Math.round(delta.dot(_fixtureGizmoAxisVec) * 2) / 2;
      const newPos = _fixtureGizmoStartPos.clone().addScaledVector(_fixtureGizmoAxisVec, proj);
      nodeGrp.position.copy(newPos);
      if (_grpFixtureGizmo) {
        const gOff = nodeGrp.userData?.gizmoOffset || new THREE.Vector3();
        _grpFixtureGizmo.position.copy(newPos).add(gOff);
      }
      window.__opencamFixtureAssembly3DState = {
        ...(window.__opencamFixtureAssembly3DState || {}),
        draggingAxis: _fixtureGizmoAxis,
        activePosMm: [
          Math.round(newPos.x * 10) / 10,
          Math.round(newPos.y * 10) / 10,
          Math.round(newPos.z * 10) / 10,
        ],
      };
    }
  });

  dom.addEventListener("pointerup", finishDrag);
  dom.addEventListener("lostpointercapture", finishDrag);
}

export function renderFixtureAssembly3D(
  assembly,
  { selectedId = null, gizmoEnabled = true, collisionHits = [], onFixtureMoved = null } = {}
) {
  if (!_ensureFixtureAssemblyGroups()) return;
  clearGroup(_grpFixtureAssembly);
  clearGroup(_grpFixtureGizmo);
  _fixtureNodeGroups.clear();
  _fixtureGizmoMovedCb = typeof onFixtureMoved === "function" ? onFixtureMoved : null;
  _bindFixtureGizmoListeners();

  const comps = Array.isArray(assembly?.components) ? assembly.components : [];
  const activeId = selectedId || state.selectedFixtureId || comps[0]?.id || null;
  const hitIds = new Set((collisionHits || []).map((h) => h.component_id));
  let activeGizmoWorld = null;

  for (const comp of comps) {
    if (comp.enabled === false) continue;
    const verts = comp.mesh_vertices || [];
    const idxs = comp.mesh_indices || [];
    if (!verts.length || !idxs.length) continue;

    const isSel = comp.id === activeId;
    const isHit = hitIds.has(comp.id);
    const baseColor = isHit ? 0xdc2626 : new THREE.Color(comp.color_hex || "#475569").getHex();
    const mat = new THREE.MeshStandardMaterial({
      color: baseColor,
      emissive: isHit ? 0x7f1d1d : (isSel ? 0x92400e : 0x000000),
      emissiveIntensity: isHit ? 0.35 : (isSel ? 0.22 : 0.0),
      roughness: 0.42,
      metalness: 0.48,
      transparent: true,
      opacity: isSel ? 0.92 : 0.84,
    });
    const mesh = buildIndexedMesh(verts, idxs, mat);
    mesh.userData = { fixtureComponentId: comp.id, fixtureName: comp.name };

    const nodeGrp = new THREE.Group();
    const pos = comp.pos_mm || [0, 0, 0];
    const rot = comp.rot_deg || [0, 0, 0];
    nodeGrp.position.set(Number(pos[0]) || 0, Number(pos[1]) || 0, Number(pos[2]) || 0);
    nodeGrp.rotation.set(
      THREE.MathUtils.degToRad(Number(rot[0]) || 0),
      THREE.MathUtils.degToRad(Number(rot[1]) || 0),
      THREE.MathUtils.degToRad(Number(rot[2]) || 0),
      "XYZ"
    );
    nodeGrp.add(mesh);
    addCrispEdges(mesh, nodeGrp, isHit ? 0xfef2f2 : (isSel ? 0xf59e0b : 0x1e293b), isSel ? 0.92 : 0.55, 16);

    const dims = comp.dimensions_mm || [60, 60, 40];
    const gOff = new THREE.Vector3(0, 0, Math.max(12, Number(dims[2] || 30) * 0.6));
    nodeGrp.userData = { fixtureComponentId: comp.id, gizmoOffset: gOff };
    _grpFixtureAssembly.add(nodeGrp);
    _fixtureNodeGroups.set(comp.id, nodeGrp);

    if (isSel) {
      activeGizmoWorld = nodeGrp.position.clone().add(gOff);
    }
  }

  // Render collision markers on fixture contacts
  for (const h of (collisionHits || []).slice(0, 12)) {
    const cp = h.contact_point_mm || [0, 0, 0];
    const mk = new THREE.Mesh(
      new THREE.SphereGeometry(Math.max(1.8, _sceneRadius * 0.025), 14, 14),
      new THREE.MeshBasicMaterial({ color: 0xef4444, depthTest: false })
    );
    mk.position.set(Number(cp[0]) || 0, Number(cp[1]) || 0, Number(cp[2]) || 0);
    mk.renderOrder = 22;
    _grpFixtureAssembly.add(mk);
  }

  // Render 3-axis interactive gizmo on active fixture node
  if (gizmoEnabled && activeGizmoWorld) {
    const len = Math.max(24, Math.min(68, _sceneRadius * 0.42));
    _grpFixtureGizmo.position.copy(activeGizmoWorld);
    _grpFixtureGizmo.add(
      _buildAxisGizmoArrow("x", new THREE.Vector3(1, 0, 0), 0xef4444, len),
      _buildAxisGizmoArrow("y", new THREE.Vector3(0, 1, 0), 0x22c55e, len),
      _buildAxisGizmoArrow("z", new THREE.Vector3(0, 0, 1), 0x3b82f6, len)
    );
    _grpFixtureGizmo.visible = true;
  } else {
    _grpFixtureGizmo.visible = false;
  }

  window.__opencamFixtureAssembly3DState = {
    componentCount: _fixtureNodeGroups.size,
    selectedId: activeId,
    gizmoVisible: Boolean(_grpFixtureGizmo.visible),
    collisionHitCount: (collisionHits || []).length,
  };
}

export function clearFixtureAssembly3D() {
  _fixtureGizmoDragging = false;
  _fixtureNodeGroups.clear();
  if (_grpFixtureAssembly) clearGroup(_grpFixtureAssembly);
  if (_grpFixtureGizmo) {
    clearGroup(_grpFixtureGizmo);
    _grpFixtureGizmo.visible = false;
  }
  window.__opencamFixtureAssembly3DState = { componentCount: 0, selectedId: null, gizmoVisible: false, collisionHitCount: 0 };
}
