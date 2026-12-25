import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { WasmStockSimulator } from "/static/wasm_sim.js";

const state = {
  partId: null,
  projectId: null,
  project: null,
  analysis: null,
  activeSetupId: "setup_1",
  selectedOpId: null,
  selectedFaceId: null,
  partMeshRef: null,
  simPayload: null,
  partMeshPayload: null,
  wasmSim: null,
  playing: false,
  frameIdx: 0,
  lastTick: 0,
};

// ---- Three.js Scene Setup ----
const container = document.getElementById("viewport3d");
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.2, 2000);
camera.position.set(85, 65, 85);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

// Industrial 3-point lighting
scene.add(new THREE.AmbientLight(0xdbeafe, 0.75));
const dir1 = new THREE.DirectionalLight(0xffffff, 1.35);
dir1.position.set(120, 140, 100);
scene.add(dir1);
const dir2 = new THREE.DirectionalLight(0x38bdf8, 0.55);
dir2.position.set(-110, -60, -90);
scene.add(dir2);

const gridHelper = new THREE.GridHelper(220, 22, 0x2a3b4e, 0x1b2633);
gridHelper.rotation.x = Math.PI / 2;
gridHelper.position.z = -70;
scene.add(gridHelper);
scene.add(new THREE.AxesHelper(35));

const grpPart = new THREE.Group();
const grpHighlight = new THREE.Group();
const grpStock = new THREE.Group();
const grpChuck = new THREE.Group();
const grpPaths = new THREE.Group();
const grpTool = new THREE.Group();
scene.add(grpPart, grpHighlight, grpStock, grpChuck, grpPaths, grpTool);

const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();
let pointerDownPos = null;

function clearGroup(g) {
  while (g.children.length) {
    const obj = g.children[0];
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
    g.remove(obj);
  }
}

function buildIndexedMesh(vertices, indices, material) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return new THREE.Mesh(geom, material);
}

function buildChuck(zFace = -58, outerDiam = 110, asm = null) {
  clearGroup(grpChuck);
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.75, roughness: 0.35 });
  const jawMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.85, roughness: 0.25 });
  const accentMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.4 });

  // Milling / 5-Axis Vise + Optional Rotary Trunnion Cradle
  if (asm && asm.has_vise) {
    for (const bx of asm.fixture_boxes || []) {
      const sx = bx.bmax[0] - bx.bmin[0];
      const sy = bx.bmax[1] - bx.bmin[1];
      const sz = bx.bmax[2] - bx.bmin[2];
      const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), bx.name.includes("jaw") ? jawMat : bodyMat);
      m.position.set(
        0.5 * (bx.bmin[0] + bx.bmax[0]),
        0.5 * (bx.bmin[1] + bx.bmax[1]),
        0.5 * (bx.bmin[2] + bx.bmax[2])
      );
      grpChuck.add(m);
    }
    if (asm.has_trunnion) {
      const platterR = (asm.trunnion_diameter || 200) / 2;
      const platter = new THREE.Mesh(new THREE.CylinderGeometry(platterR, platterR, 14, 48), accentMat);
      platter.rotation.x = Math.PI / 2;
      platter.position.z = (asm.trunnion_pivot_z || -38) - 7;
      grpChuck.add(platter);
      // Trunnion side yokes
      for (const side of [-1, 1]) {
        const yoke = new THREE.Mesh(new THREE.BoxGeometry(18, 36, 62), bodyMat);
        yoke.position.set(side * (platterR + 14), 0, (asm.trunnion_pivot_z || -38) + 8);
        grpChuck.add(yoke);
      }
    }
    return;
  }

  // Turning / Mill-Turn Chuck + Sub-spindle / Tailstock + Turret Disk
  const body = new THREE.Mesh(new THREE.CylinderGeometry(outerDiam / 2, outerDiam / 2, 34, 36), bodyMat);
  body.rotation.x = Math.PI / 2;
  body.position.z = zFace - 17;
  grpChuck.add(body);

  for (let i = 0; i < 3; i++) {
    const ang = (i * 2 * Math.PI) / 3;
    const jaw = new THREE.Mesh(new THREE.BoxGeometry(14, 24, 22), jawMat);
    const r = outerDiam * 0.28;
    jaw.position.set(Math.cos(ang) * r, Math.sin(ang) * r, zFace + 4);
    jaw.rotation.z = ang + Math.PI / 2;
    grpChuck.add(jaw);
  }

  if (asm && asm.has_sub_spindle) {
    const sub = new THREE.Mesh(new THREE.CylinderGeometry(outerDiam * 0.42, outerDiam * 0.42, 32, 32), accentMat);
    sub.rotation.x = Math.PI / 2;
    sub.position.z = 115;
    grpChuck.add(sub);
  } else if (asm && asm.has_tailstock) {
    const quill = new THREE.Mesh(new THREE.ConeGeometry(11, 28, 24), jawMat);
    quill.rotation.x = -Math.PI / 2;
    quill.position.z = (asm.tailstock_z || 125) - 18;
    const tailBody = new THREE.Mesh(new THREE.CylinderGeometry(20, 22, 42, 24), bodyMat);
    tailBody.rotation.x = Math.PI / 2;
    tailBody.position.z = (asm.tailstock_z || 125) + 12;
    grpChuck.add(quill, tailBody);
  }
}

function buildToolVisual(isLive = false, asm = null) {
  clearGroup(grpTool);
  const shankMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.8, roughness: 0.25 });
  const headMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.75, roughness: 0.35 });
  const tipMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, metalness: 0.6, roughness: 0.2 });

  if (isLive) {
    const flute = asm?.flute_length_mm || 24;
    const hLen = asm?.holder_length_mm || 44;
    const hRad = (asm?.holder_radius_mm || 15) * 0.8;
    const cutter = new THREE.Mesh(new THREE.CylinderGeometry(3.2, 3.2, flute, 20), tipMat);
    cutter.rotation.x = Math.PI / 2;
    cutter.position.z = flute / 2;
    const holder = new THREE.Mesh(new THREE.CylinderGeometry(hRad * 1.15, hRad * 0.75, hLen, 20), shankMat);
    holder.rotation.x = Math.PI / 2;
    holder.position.z = flute + hLen / 2;
    const spindleNose = new THREE.Mesh(new THREE.CylinderGeometry(28, 24, 34, 24), headMat);
    spindleNose.rotation.x = Math.PI / 2;
    spindleNose.position.z = flute + hLen + 17;
    grpTool.add(cutter, holder, spindleNose);
  } else {
    const tip = new THREE.Mesh(new THREE.ConeGeometry(2.6, 8, 4), tipMat);
    tip.rotation.z = Math.PI / 2;
    tip.position.x = 4;
    const shank = new THREE.Mesh(new THREE.BoxGeometry(28, 8, 8), shankMat);
    shank.position.x = 20;
    // 12-station turret disk attached behind lathe shank
    const turretR = (asm?.turret_disk_radius || 90) * 0.45;
    const turret = new THREE.Mesh(new THREE.CylinderGeometry(turretR, turretR, 22, 12), headMat);
    turret.rotation.x = Math.PI / 2;
    turret.position.set(34 + turretR, 0, -4);
    grpTool.add(tip, shank, turret);
  }
}

function renderSceneGeometry() {
  clearGroup(grpPart);
  clearGroup(grpHighlight);
  clearGroup(grpStock);
  clearGroup(grpPaths);
  state.partMeshRef = null;
  clearFaceSelectionUI();

  const sim = state.simPayload;
  if (!sim) return;

  // 1. Target CAD Part (semi-transparent steel overlay, or vertex-colored Gouge/Rest Deviation Map!)
  const showGouge = Boolean(document.getElementById("chkGougeMap")?.checked);
  const devMap = sim.deviation_map;
  const legendEl = document.getElementById("deviationLegend");
  if (legendEl) {
    legendEl.style.display = showGouge && devMap ? "block" : "none";
    if (showGouge && devMap) {
      document.getElementById("devStats").innerHTML =
        `Tol ±${devMap.tolerance_mm}mm | In-Tol: <b>${devMap.in_tolerance_percent}%</b><br/>Max Gouge: ${devMap.max_gouge_mm}mm | Max Rest: ${devMap.max_rest_mm}mm`;
    }
  }

  if (state.partMeshPayload && state.partMeshPayload.vertices.length) {
    const pm = state.partMeshPayload;
    const useDevColors = showGouge && devMap && devMap.vertex_colors && devMap.vertex_colors.length === pm.vertices.length;
    const partMat = new THREE.MeshStandardMaterial({
      color: useDevColors ? 0xffffff : 0x94a3b8,
      vertexColors: useDevColors,
      metalness: useDevColors ? 0.25 : 0.72,
      roughness: useDevColors ? 0.55 : 0.28,
      transparent: !useDevColors,
      opacity: useDevColors ? 1.0 : 0.48,
      side: THREE.DoubleSide,
    });
    const mesh = buildIndexedMesh(pm.vertices, pm.indices, partMat);
    if (useDevColors) {
      mesh.geometry.setAttribute("color", new THREE.Float32BufferAttribute(devMap.vertex_colors, 3));
    }
    if (!sim.is_mill_3axis) {
      const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
      const len = setup?.wcs?.part_z_length || 60;
      if (setup?.wcs?.flipped) {
        mesh.position.z = -len;
      } else {
        mesh.rotation.y = Math.PI;
      }
    }
    state.partMeshRef = mesh;
    grpPart.add(mesh);
  }

  // 2. Machined Stock Mesh (Volumetric SDF Surface Nets for 5-axis, or Rust WASM Live Dexel for 3-axis/Turn-Mill)
  const liveCut = document.getElementById("chkLiveCut")?.checked && !sim.is_volumetric_ipw;
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  if (state.wasmSim && liveCut && setup) {
    if (sim.is_mill_3axis) {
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
      updateStockMesh(initMesh.vertices, initMesh.indices);
    }
  } else if (sim.mesh_vertices && sim.mesh_vertices.length) {
    updateStockMesh(sim.mesh_vertices, sim.mesh_indices);
  }

  // 3. Machine Kinematic Assembly (Chuck/Tailstock/Sub-spindle or Vise/5-Axis Trunnion)
  const asm = sim.kinematic_assembly || null;
  if (!sim.is_mill_3axis) {
    buildChuck(asm?.chuck_z_face ?? (setup?.wcs?.part_z_length || 60) * -1 - 2, asm?.chuck_outer_diameter ?? 108, asm);
  } else {
    buildChuck(0, 100, asm);
  }

  // 4. Toolpath polylines (color-coded by motion type)
  const rapidPts = [];
  const feedPts = [];
  const polarPts = [];
  let prev = null;
  for (const f of sim.frames || []) {
    const p = new THREE.Vector3(f.x, f.y, f.z);
    if (prev) {
      if (f.motion === "rapid") {
        rapidPts.push(prev, p);
      } else if (f.is_polar) {
        polarPts.push(prev, p);
      } else {
        feedPts.push(prev, p);
      }
    }
    prev = p;
  }

  if (rapidPts.length) {
    const g = new THREE.BufferGeometry().setFromPoints(rapidPts);
    grpPaths.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.35 })));
  }
  if (feedPts.length) {
    const g = new THREE.BufferGeometry().setFromPoints(feedPts);
    grpPaths.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x22d3ee })));
  }
  if (polarPts.length) {
    const g = new THREE.BufferGeometry().setFromPoints(polarPts);
    grpPaths.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xc084fc })));
  }

  buildToolVisual(sim.is_mill_3axis, asm);
  state.frameIdx = 0;
  updatePlaybackFrame(0);
}

function updateStockMesh(vertices, indices) {
  clearGroup(grpStock);
  if (!vertices || !vertices.length) return;
  const stockMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    metalness: 0.65,
    roughness: 0.3,
    side: THREE.DoubleSide,
  });
  grpStock.add(buildIndexedMesh(vertices, indices, stockMat));
}

function updatePlaybackFrame(idx) {
  const frames = state.simPayload?.frames || [];
  const slider = document.getElementById("simSlider");
  const lbl = document.getElementById("simStepLabel");
  if (!frames.length) {
    lbl.textContent = "0 / 0";
    return;
  }
  const clamped = Math.max(0, Math.min(frames.length - 1, Math.floor(idx)));
  state.frameIdx = clamped;
  slider.max = String(frames.length - 1);
  slider.value = String(clamped);
  lbl.textContent = `${clamped + 1} / ${frames.length}`;

  const f = frames[clamped];
  grpTool.position.set(f.x, f.y, f.z);
  // Orient 5-axis tool/holder along live 3D tool-axis vector (ax, ay, az)
  if (state.simPayload.is_5axis && (f.ax != null || f.ay != null || f.az != null)) {
    const tAxis = new THREE.Vector3(f.ax || 0, f.ay || 0, f.az != null ? f.az : 1).normalize();
    grpTool.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tAxis);
  } else {
    grpTool.quaternion.identity();
  }

  // Real-time Rust WebAssembly progressive material removal (for 3-axis/Turn-Mill)
  if (state.wasmSim && !state.simPayload.is_volumetric_ipw && document.getElementById("chkLiveCut")?.checked) {
    const stepMesh = state.wasmSim.stepToFrame(frames, clamped);
    if (stepMesh) {
      updateStockMesh(stepMesh.vertices, stepMesh.indices);
    }
  }

  document.getElementById("droX").textContent = (state.simPayload.is_mill_3axis ? f.x : f.x * 2).toFixed(3);
  document.getElementById("droY").textContent = (f.is_polar || Math.abs(f.c || 0) > 1e-4 ? f.c : f.y).toFixed(3);
  document.getElementById("droZ").textContent = f.z.toFixed(3);
  const abVal = Math.abs(f.a || 0) > 1e-4 ? f.a : (f.b || 0);
  const abEl = document.getElementById("droAB");
  if (abEl) abEl.textContent = Number(abVal || 0).toFixed(2);
  document.getElementById("droT").textContent = `T${String(f.tool_number).padStart(2, "0")}`;
  document.getElementById("droS").textContent = String(Math.round(f.spindle_rpm || 0));
  document.getElementById("droF").textContent = Number(f.feed || 0).toFixed(2);

  // Highlight active operation card
  document.querySelectorAll(".op-card").forEach((el) => {
    el.classList.toggle("active-op", el.dataset.opId === f.op_id);
  });
}

function setCameraPreset(mode) {
  if (mode === "iso") { camera.position.set(85, 65, 85); controls.target.set(0, 0, -25); }
  if (mode === "side") { camera.position.set(0, 120, -25); controls.target.set(0, 0, -25); }
  if (mode === "front") { camera.position.set(0, 0, 120); controls.target.set(0, 0, -20); }
  if (mode === "top") { camera.position.set(0, 130, 0); controls.target.set(0, 0, 0); }
  controls.update();
}

function resizeViewport() {
  const w = container.clientWidth || 640;
  const h = container.clientHeight || 480;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
window.addEventListener("resize", resizeViewport);
resizeViewport();

function animate(ts) {
  requestAnimationFrame(animate);
  if (state.playing && state.simPayload?.frames?.length) {
    const speed = Number(document.getElementById("simSpeed").value || 4);
    if (ts - state.lastTick > 35) {
      state.lastTick = ts;
      let next = state.frameIdx + speed;
      if (next >= state.simPayload.frames.length) {
        next = 0;
        state.playing = false;
        document.getElementById("btnPlay").textContent = "Play";
      }
      updatePlaybackFrame(next);
    }
  }
  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

// ---- API Calls & UI Sync ----
async function apiJson(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    const err = await r.text();
    throw new Error(`${r.status}: ${err}`);
  }
  return r.json();
}

function renderAFR() {
  const a = state.analysis;
  const box = document.getElementById("afrBox");
  if (!a) return;
  const rows = [
    ["Part", a.part_name],
    ["Class", a.is_rotational ? "Rotational (Mill-Turn)" : "Prismatic (3-Axis)"],
    ["Length / Max OD", `${a.total_length} mm / D${a.max_outer_diameter}`],
    ["Rec. Stock", `${a.recommended_stock_kind} D${a.recommended_stock_diameter}x${a.recommended_stock_length}`],
    ["Steel Mass", `${a.estimated_mass_kg_steel} kg`],
    ["Threads", a.threads.map((t) => t.designation).join(", ") || "None"],
    ["Hex Flats", a.hex_features.map((h) => `S${h.across_flats} (W=${h.width})`).join(", ") || "None"],
    ["Grooves", a.grooves.map((g) => `D${g.bottom_diameter}x${g.width}`).join(", ") || "None"],
    ["Holes", a.holes.map((h) => `D${h.diameter}`).join(", ") || "None"],
  ];
  box.innerHTML = rows.map(([k, v]) => `<div class="afr-row"><span>${k}</span><span>${v}</span></div>`).join("");
}

function renderProjectTree(tpSummary) {
  const tabsEl = document.getElementById("setupTabs");
  const setups = state.project?.setups || [];
  tabsEl.innerHTML = setups
    .map(
      (s) =>
        `<button class="setup-tab ${s.id === state.activeSetupId ? "active" : ""}" data-sid="${s.id}">${s.name.split("(")[0].trim()}</button>`
    )
    .join("");
  tabsEl.querySelectorAll(".setup-tab").forEach((btn) => {
    btn.addEventListener("click", () => selectSetup(btn.dataset.sid));
  });

  const activeTp = tpSummary?.setups?.find((s) => s.setup_id === state.activeSetupId);
  document.getElementById("cycleTimeBadge").textContent = activeTp ? `${activeTp.total_time_sec} s` : "-- s";

  const setup = setups.find((s) => s.id === state.activeSetupId);
  const specOps = setup?.operations || [];
  const tpById = new Map((activeTp?.operations || []).map((o) => [o.id, o]));

  const list = document.getElementById("opList");
  list.innerHTML = specOps
    .map((op) => {
      const m = tpById.get(op.id);
      const tool = (state.project?.tools || []).find((t) => t.id === op.tool_id);
      const tnum = m ? m.tool_number : (tool ? tool.number : 1);
      const isLive = m ? m.live_tool : Boolean(tool?.live_tool);
      const isPolar = m ? m.is_polar : false;
      return `
      <div class="op-card ${op.enabled ? "" : "disabled-op"} ${state.selectedOpId === op.id ? "active-op" : ""}" data-op-id="${op.id}">
        <div class="op-top">
          <span class="op-name">${op.name}</span>
          <span class="badge ${isLive ? "badge-live" : ""}">T${String(tnum).padStart(2, "0")}${isPolar ? " C" : ""}</span>
        </div>
        <div class="op-meta mono">
          <span>${m ? `${m.cutting_length_mm} mm` : "disabled"}</span>
          <span>${m ? `${m.estimated_time_sec} s` : "--"}</span>
          <span>${m ? `${m.block_count} blk` : ""}</span>
        </div>
      </div>`;
    })
    .join("");

  list.querySelectorAll(".op-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedOpId = card.dataset.opId;
      renderOperationEditor();
      document.querySelector('.rtab[data-tab="opedit"]')?.click();
    });
  });

  if (!state.selectedOpId && specOps.length) {
    state.selectedOpId = specOps[0].id;
  }
  renderOperationEditor();
  renderToolTable();
}

function renderOperationEditor() {
  const box = document.getElementById("opEditorBox");
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  const op = setup?.operations?.find((o) => o.id === state.selectedOpId);
  if (!op || !box) return;

  const toolOpts = (state.project.tools || [])
    .map((t) => `<option value="${t.id}" ${t.id === op.tool_id ? "selected" : ""}>T${String(t.number).padStart(2, "0")} — ${t.name}</option>`)
    .join("");

  const editableKeys = Object.entries(op.params || {}).filter(
    ([, v]) => typeof v === "number" || typeof v === "string" || typeof v === "boolean"
  );

  const paramRows = editableKeys
    .map(([k, v]) => {
      if (typeof v === "boolean") {
        return `<div class="form-row"><label>${k}</label><input type="checkbox" data-param="${k}" data-type="bool" ${v ? "checked" : ""} /></div>`;
      }
      const itype = typeof v === "number" ? "number" : "text";
      return `<div class="form-row"><label>${k}</label><input type="${itype}" step="any" data-param="${k}" data-type="${itype}" value="${v}" /></div>`;
    })
    .join("");

  box.innerHTML = `
    <div class="stat-card">
      <div class="form-row"><label>Name</label><input id="edOpName" type="text" value="${op.name}" /></div>
      <div class="form-row"><label>Kind</label><span class="mono">${op.kind}</span></div>
      <div class="form-row"><label>Enabled</label><input id="edOpEnabled" type="checkbox" ${op.enabled ? "checked" : ""} /></div>
      <div class="form-row"><label>Tool</label><select id="edOpTool">${toolOpts}</select></div>
    </div>
    <div class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">Operation Parameters</div>
      ${paramRows || '<div style="color:#8fa1b5">Geometry-driven parameters</div>'}
    </div>
    <button id="btnApplyOp" class="btn btn-accent" style="width:100%">Apply &amp; Recalculate</button>
  `;

  document.getElementById("btnApplyOp").addEventListener("click", async () => {
    op.name = document.getElementById("edOpName").value;
    op.enabled = document.getElementById("edOpEnabled").checked;
    op.tool_id = document.getElementById("edOpTool").value;
    box.querySelectorAll("[data-param]").forEach((inp) => {
      const k = inp.dataset.param;
      const t = inp.dataset.type;
      if (t === "bool") op.params[k] = inp.checked;
      else if (t === "number") op.params[k] = Number(inp.value);
      else op.params[k] = inp.value;
    });
    await saveProjectEditsAndRecalc();
  });
}

function renderToolTable() {
  const box = document.getElementById("toolTableBox");
  const tools = state.project?.tools || [];
  if (!box || !tools.length) return;
  box.innerHTML = `
    ${tools
      .map(
        (t, idx) => `
      <div class="tool-row" data-tidx="${idx}">
        <div class="tool-row-head">
          <span>T${String(t.number).padStart(2, "0")} — ${t.name}</span>
          <span class="badge">${t.category}</span>
        </div>
        <div class="tool-fields mono">
          <label>D (mm)<input type="number" step="0.1" data-tf="diameter" value="${t.diameter}" /></label>
          <label>Re (mm)<input type="number" step="0.05" data-tf="nose_radius" value="${t.nose_radius}" /></label>
          <label>Vc (m/min)<input type="number" step="5" data-tf="default_vc" value="${t.default_vc}" /></label>
          <label>Feed<input type="number" step="0.01" data-tf="default_feed" value="${t.default_feed}" /></label>
        </div>
      </div>`
      )
      .join("")}
    <button id="btnApplyTools" class="btn btn-accent" style="width:100%;margin-top:6px">Apply Tool Library &amp; Recalculate</button>
  `;

  document.getElementById("btnApplyTools").addEventListener("click", async () => {
    box.querySelectorAll(".tool-row").forEach((row) => {
      const idx = Number(row.dataset.tidx);
      const t = state.project.tools[idx];
      row.querySelectorAll("[data-tf]").forEach((inp) => {
        t[inp.dataset.tf] = Number(inp.value);
      });
    });
    await saveProjectEditsAndRecalc();
  });
}

async function saveProjectEditsAndRecalc() {
  if (!state.projectId || !state.project) return;
  const updated = await apiJson(`/api/projects/${state.projectId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(state.project),
  });
  state.project = updated.project;
  await selectSetup(state.activeSetupId);
}

function buildGCodeQueryParams() {
  const post = document.getElementById("postSelect").value;
  const arcFmt = document.getElementById("cfgArcFmt")?.value || "R";
  const retract = document.getElementById("cfgRetract")?.value || "G28";
  const lineNums = document.getElementById("cfgLineNums")?.checked ? "true" : "false";
  const hsmSmooth = document.getElementById("cfgHsmSmooth")?.checked ? "true" : "false";
  return `postprocessor=${post}&arc_format=${arcFmt}&retract_mode=${retract}&use_line_numbers=${lineNums}&hsm_smoothing_enabled=${hsmSmooth}`;
}

async function refreshGCode() {
  if (!state.projectId) return;
  const qs = buildGCodeQueryParams();
  const res = await apiJson(`/api/projects/${state.projectId}/gcode?setup_id=${state.activeSetupId}&${qs}`);
  const s = res.setups[0];
  if (!s) return;
  const v = s.verification;
  document.getElementById("gcodeMeta").innerHTML = `
    <span class="${v.valid ? "ok-tag" : "err-tag"}">${v.valid ? "VERIFIED PASS" : "ERRORS"}</span>
    <span class="pill">${s.dialect.toUpperCase()}</span>
    <span class="pill">${v.line_count} lines</span>
    ${v.arcs_count ? `<span class="pill">${v.arcs_count} arcs</span>` : ""}
    <span class="pill">${v.cycles_detected.join(", ") || "Linear"}</span>
  `;
  document.getElementById("gcodeView").textContent = s.gcode;
}

function renderSimReport() {
  const sim = state.simPayload;
  if (!sim) return;
  const dro = document.getElementById("droCollision");
  dro.textContent = sim.collision_free ? "COLLISION-FREE" : `${sim.collisions.length} COLLISIONS`;
  dro.classList.toggle("error", !sim.collision_free);

  const collHtml = sim.collisions.length
    ? sim.collisions
        .map((c) => `<div class="stat-card"><span class="err-tag">${c.code}</span> (${c.operation_id}): ${c.message}</div>`)
        .join("")
    : `<div class="stat-card"><span class="ok-tag">PASS — 0 collisions detected</span> (Rapid-in-Stock &amp; Chuck clearance verified)</div>`;

  const dev = sim.deviation_map;
  const devHtml = dev
    ? `<div class="stat-card">
        <div><strong>Deviation Map (±${dev.tolerance_mm} mm):</strong></div>
        <div><strong>In-Tolerance:</strong> <span class="ok-tag">${dev.in_tolerance_percent}%</span> (${dev.in_tolerance_count} / ${dev.vertex_count})</div>
        <div><strong>Max Gouge:</strong> <span class="${dev.max_gouge_mm > dev.tolerance_mm ? "err-tag" : "ok-tag"}">${dev.max_gouge_mm} mm</span> (${dev.gouge_count} verts)</div>
        <div><strong>Max Rest Stock:</strong> ${dev.max_rest_mm} mm (${dev.rest_count} verts)</div>
      </div>`
    : "";

  document.getElementById("simReportBox").innerHTML = `
    <div class="stat-card">
      <div><strong>Engine:</strong> ${sim.engine}</div>
      <div><strong>Initial Stock:</strong> ${(sim.initial_volume_mm3 / 1000).toFixed(2)} cm³</div>
      <div><strong>Material Removed:</strong> ${(sim.removed_volume_mm3 / 1000).toFixed(2)} cm³ (${sim.removal_percent}%)</div>
      <div><strong>Final Part Volume:</strong> ${(sim.final_volume_mm3 / 1000).toFixed(2)} cm³</div>
      <div><strong>Simulation Frames:</strong> ${sim.frames.length}</div>
    </div>
    ${devHtml}
    ${collHtml}
  `;
}

async function selectSetup(setupId) {
  state.activeSetupId = setupId;
  const tpSummary = await apiJson(`/api/projects/${state.projectId}/calculate`, { method: "POST" });
  renderProjectTree(tpSummary);
  state.simPayload = await apiJson(`/api/projects/${state.projectId}/simulation/${setupId}`);
  renderSceneGeometry();
  renderSimReport();
  await refreshGCode();
}

async function planAndCalculate() {
  if (!state.partId) return;
  const machineKey = document.getElementById("machineSelect").value;
  const postKey = document.getElementById("postSelect").value;
  const plan = await apiJson("/api/projects/plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      part_id: state.partId,
      machine_key: machineKey,
      postprocessor: postKey,
      hex_bar_stock: document.getElementById("chkHexBar").checked,
      engraving_text: document.getElementById("engraveInput").value || "OC-2026",
      use_g71: document.getElementById("chkG71").checked,
      use_g76: document.getElementById("chkG76").checked,
      use_tnrc: document.getElementById("chkTnrc").checked,
    }),
  });
  state.projectId = plan.project_id;
  state.project = plan.project;
  state.selectedOpId = null;
  state.activeSetupId = plan.project.setups[0]?.id || "setup_1";
  await selectSetup(state.activeSetupId);
}

async function loadPresetPart() {
  const family = document.getElementById("partPreset").value;
  if (family === "pocket_plate") {
    document.getElementById("machineSelect").value = "haas_vf2_mill";
    document.getElementById("postSelect").value = "fanuc";
  } else if (document.getElementById("machineSelect").value === "haas_vf2_mill") {
    document.getElementById("machineSelect").value = "haas_sl30";
    document.getElementById("postSelect").value = "haas";
  }
  const res = await apiJson("/api/parts/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ family }),
  });
  state.partId = res.part_id;
  state.analysis = res.analysis;
  state.partMeshPayload = await apiJson(`/api/parts/${res.part_id}/mesh`);
  renderAFR();
  await planAndCalculate();
}

// ---- Interactive 3D B-Rep Face Picking ----
const OP_LABELS = {
  lathe_od_finish: "+ OD Finish",
  lathe_od_groove: "+ Groove",
  lathe_od_thread: "+ Thread",
  lathe_id_bore: "+ ID Bore",
  lathe_drill: "+ Drill",
  lathe_tap: "+ Tap",
  lathe_face: "+ Facing",
  lathe_parting: "+ Parting",
  mill_2d_pocket: "+ 2.5D Pocket",
  mill_2d_contour: "+ 2.5D Contour",
  mill_hsm_adaptive: "+ HSM Adaptive",
  mill_rest_machining: "+ Rest Corner",
  millturn_hex_c_axis: "+ C-Axis Flat",
  millturn_engrave_c_axis: "+ Engrave",
  mill_3plus2_indexed: "+ 3+2 Indexed",
  mill_5axis_surface: "+ 5-Axis RTCP",
  mill_5axis_swarf: "+ 5-Axis Swarf",
  mill_3d_dropcutter: "+ 3D Surface",
};

function clearFaceSelectionUI() {
  state.selectedFaceId = null;
  clearGroup(grpHighlight);
  const box = document.getElementById("faceInspector");
  if (!box) return;
  box.classList.remove("picked");
  document.getElementById("faceTitle").textContent = "B-Rep Face Picker";
  document.getElementById("faceDetails").innerHTML =
    "Click any CAD face in 3D to inspect geometry &amp; add CAM operation";
  document.getElementById("faceActions").innerHTML = "";
}

function highlightBRepFace(faceId) {
  clearGroup(grpHighlight);
  const pm = state.partMeshPayload;
  if (!pm || !pm.triangle_face_ids?.length || !state.partMeshRef) return;

  const faceInfo = (pm.faces || []).find((f) => f.face_id === faceId);
  if (!faceInfo) return;
  state.selectedFaceId = faceId;

  const hiVerts = [];
  const hiIdxs = [];
  const verts = pm.vertices;
  const idxs = pm.indices;
  const tfids = pm.triangle_face_ids;
  let vCount = 0;

  for (let t = 0; t < tfids.length; t++) {
    if (tfids[t] !== faceId) continue;
    const i0 = idxs[t * 3] * 3;
    const i1 = idxs[t * 3 + 1] * 3;
    const i2 = idxs[t * 3 + 2] * 3;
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
      color: 0xfacc15,
      emissive: 0xca8a04,
      emissiveIntensity: 0.45,
      roughness: 0.25,
      metalness: 0.35,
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

  const box = document.getElementById("faceInspector");
  box.classList.add("picked");
  const sideTag = faceInfo.surface_type === "cylinder" ? (faceInfo.is_internal ? "Internal" : "External") : "";
  document.getElementById("faceTitle").textContent =
    `Face #${faceInfo.face_id} — ${faceInfo.surface_type.toUpperCase()} ${sideTag}`.trim();
  const dimLine = faceInfo.diameter != null ? `D${faceInfo.diameter} mm (R${faceInfo.radius})` : `Area ${faceInfo.area} mm²`;
  document.getElementById("faceDetails").innerHTML = `
    <div class="face-grid mono">
      <span>${dimLine}</span>
      <span>Z [${faceInfo.z_min} .. ${faceInfo.z_max}]</span>
      <span>N (${faceInfo.normal.map((n) => n.toFixed(2)).join(", ")})</span>
      <span>${faceInfo.triangle_count} tris</span>
    </div>
  `;
  const actionsEl = document.getElementById("faceActions");
  actionsEl.innerHTML = (faceInfo.suggested_ops || [])
    .map(
      (opKey) =>
        `<button class="face-op-btn" data-action="${opKey}">${OP_LABELS[opKey] || `+ ${opKey}`}</button>`
    )
    .join("");

  actionsEl.querySelectorAll(".face-op-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.projectId) return;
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
      await selectSetup(state.activeSetupId);
    });
  });
}

renderer.domElement.addEventListener("pointerdown", (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
});

renderer.domElement.addEventListener("pointerup", (e) => {
  if (!pointerDownPos) return;
  const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  pointerDownPos = null;
  if (dist > 5 || !grpPart.visible || !state.partMeshPayload?.triangle_face_ids?.length) return;

  const rect = renderer.domElement.getBoundingClientRect();
  pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNdc, camera);
  const hits = raycaster.intersectObjects(grpPart.children, false);
  if (!hits.length || hits[0].faceIndex == null) {
    clearFaceSelectionUI();
    return;
  }
  const fid = state.partMeshPayload.triangle_face_ids[hits[0].faceIndex];
  if (fid != null) {
    highlightBRepFace(fid);
  }
});

document.getElementById("btnClearFace")?.addEventListener("click", clearFaceSelectionUI);

document.getElementById("machineSelect").addEventListener("change", (e) => {
  const mk = e.target.value;
  const postSel = document.getElementById("postSelect");
  if (mk === "dmu50_5axis" || mk === "sinumerik_840d_turnmill" || mk === "dual_turret_subspindle") {
    postSel.value = "sinumerik";
  } else if (mk === "fanuc_0itf_turnmill") {
    postSel.value = "fanuc";
  } else {
    postSel.value = "haas";
  }
});

// ---- Wire Controls ----
document.getElementById("btnGenerate").addEventListener("click", loadPresetPart);
document.getElementById("btnRecalc").addEventListener("click", planAndCalculate);
document.getElementById("postSelect").addEventListener("change", refreshGCode);
document.getElementById("cfgArcFmt")?.addEventListener("change", refreshGCode);
document.getElementById("cfgRetract")?.addEventListener("change", refreshGCode);
document.getElementById("cfgLineNums")?.addEventListener("change", refreshGCode);
document.getElementById("cfgHsmSmooth")?.addEventListener("change", refreshGCode);
document.getElementById("btnDownload").addEventListener("click", () => {
  if (!state.projectId) return;
  window.open(`/api/projects/${state.projectId}/gcode/${state.activeSetupId}/download?${buildGCodeQueryParams()}`, "_blank");
});

document.getElementById("btnSaveProj").addEventListener("click", () => {
  if (!state.project) return;
  const blob = new Blob([JSON.stringify(state.project, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${(state.project.name || "project").replace(/[^a-zA-Z0-9_-]/g, "_")}.ocam.json`;
  a.click();
});

document.getElementById("projUpload").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const parsed = JSON.parse(await file.text());
  const imported = await apiJson("/api/projects/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(parsed),
  });
  state.projectId = imported.project_id;
  state.project = imported.project;
  state.selectedOpId = null;
  state.activeSetupId = imported.project.setups[0]?.id || "setup_1";
  await selectSetup(state.activeSetupId);
});

document.getElementById("fileUpload").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const res = await apiJson("/api/parts/upload", { method: "POST", body: fd });
  if (res.kind === "stcp") {
    alert(`Inspected .stcp: Machine=${res.inspection.detected_machine}, Ops=${res.inspection.operations.length}`);
    return;
  }
  state.partId = res.part_id;
  state.analysis = res.analysis;
  if (res.format !== "dxf") {
    state.partMeshPayload = await apiJson(`/api/parts/${res.part_id}/mesh`);
  }
  renderAFR();
  await planAndCalculate();
});

document.getElementById("btnPlay").addEventListener("click", () => {
  state.playing = !state.playing;
  document.getElementById("btnPlay").textContent = state.playing ? "Pause" : "Play";
});
document.getElementById("btnResetSim").addEventListener("click", () => {
  state.playing = false;
  document.getElementById("btnPlay").textContent = "Play";
  updatePlaybackFrame(0);
});
document.getElementById("simSlider").addEventListener("input", (e) => {
  state.playing = false;
  document.getElementById("btnPlay").textContent = "Play";
  updatePlaybackFrame(Number(e.target.value));
});

document.querySelectorAll(".mini-btn").forEach((b) => b.addEventListener("click", () => setCameraPreset(b.dataset.view)));
document.getElementById("visPart").addEventListener("change", (e) => { grpPart.visible = e.target.checked; });
document.getElementById("visStock").addEventListener("change", (e) => { grpStock.visible = e.target.checked; });
document.getElementById("visChuck").addEventListener("change", (e) => { grpChuck.visible = e.target.checked; });
document.getElementById("visPaths").addEventListener("change", (e) => { grpPaths.visible = e.target.checked; });
document.getElementById("visTool").addEventListener("change", (e) => { grpTool.visible = e.target.checked; });
document.getElementById("chkGougeMap")?.addEventListener("change", () => {
  if (state.simPayload) renderSceneGeometry();
});

document.querySelectorAll(".rtab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".rtab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Boot
(async function init() {
  try {
    state.wasmSim = await WasmStockSimulator.load("/static/wasm/opencam_sim.wasm");
  } catch (err) {
    console.warn("WASM simulator unavailable, using static mesh:", err);
  }
  const health = await apiJson("/api/health");
  document.getElementById("engineStatus").textContent =
    `v${health.version} | ${health.rust_sim_enabled ? "Rust Dexel" : "Python"}${state.wasmSim ? " + Live WASM" : ""} | OpenCASCADE + OpenCAMLib`;
  await loadPresetPart();
})();
