/**
 * Central application state, API helper, and Production 1.0 vs Experimental capability metadata.
 */

export const state = {
  partId: null,
  projectId: null,
  project: null,
  analysis: null,
  activeSetupId: "setup_1",
  selectedOpId: null,
  selectedToolIdx: 0,
  selectedFaceId: null,
  selectedEdgeId: null,
  partMeshRef: null,
  simPayload: null,
  ganttPayload: null,
  ganttTimeSec: 0,
  feedOptStats: null,
  economicsPayload: null,
  econBatchSize: 100,
  econMachineRate: 65,
  econCurrency: "USD",
  templates: [],
  tplAdaptGeometry: true,
  machineWorldMode: false,
  nestingResult: null,
  nestCfg: {
    part_count: 4,
    clearance_mm: 12,
    sheet_width_mm: 400,
    sheet_depth_mm: 300,
    layout_mode: "grid",
    output_mode: "multi_wcs",
    consolidate_tools: true,
  },
  partMeshPayload: null,
  materials: [],
  holders: [],
  postprocessors: [],
  wasmSim: null,
  playing: false,
  frameIdx: 0,
  lastTick: 0,
  gcodeText: "",
  lineToFrame: new Map(),
  undoStack: [],
  redoStack: [],
  maxHistory: 50,
};

export function cloneProjectSnapshot(project) {
  if (!project) return null;
  return JSON.parse(JSON.stringify(project));
}

export function pushUndoSnapshot(label = "Edit") {
  if (!state.project) return;
  const snap = {
    label,
    activeSetupId: state.activeSetupId,
    selectedOpId: state.selectedOpId,
    project: cloneProjectSnapshot(state.project),
  };
  state.undoStack.push(snap);
  if (state.undoStack.length > state.maxHistory) {
    state.undoStack.shift();
  }
  state.redoStack = [];
}

export function clearHistory() {
  state.undoStack = [];
  state.redoStack = [];
}

export function popUndoSnapshot(restoreProject = false) {
  if (!state.undoStack.length) return null;
  const snap = state.undoStack.pop();
  if (restoreProject && snap?.project) {
    state.project = cloneProjectSnapshot(snap.project);
  }
  return snap;
}

export const EXPERIMENTAL_MACHINES = new Set([
  "dmu50_5axis",
  "haas_umc750_5axis",
  "heidenhain_tnc640_5axis",
  "okuma_mu5000v_5axis",
  "dual_turret_subspindle",
]);

export const OP_LABELS = {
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
  mill_plunge_rough: "+ Plunge Rough",
  mill_trochoidal_slot: "+ Trochoidal Slot",
  mill_3d_pencil: "+ 3D Pencil Corner",
  millturn_hex_c_axis: "+ C-Axis Flat",
  millturn_engrave_c_axis: "+ Engrave",
  mill_curved_engrave: "+ Curved Engrave",
  millturn_baxis_feature: "+ Live B-Axis Feature",
  mill_3plus2_indexed: "+ 3+2 Indexed",
  mill_5axis_surface: "+ 5-Axis RTCP [EXP]",
  mill_5axis_swarf: "+ 5-Axis Swarf [EXP]",
  mill_3d_dropcutter: "+ 3D Surface",
  mill_3d_constant_scallop: "+ 3D Constant-Scallop",
};

export async function apiJson(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    const err = await r.text();
    throw new Error(`${r.status}: ${err}`);
  }
  return r.json();
}
