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
  selectedFaceIds: [],
  selectedEdgeIds: [],
  selectedChainResult: null,
  selectionMode: "face",
  fixtureAssembly: { setup_id: "setup_1", table_z_mm: 0, components: [] },
  selectedFixtureId: null,
  fixtureGizmoEnabled: true,
  fixtureCollisionReport: null,
  opCategoryFilter: null,
  partMeshRef: null,
  simPayload: null,
  ganttPayload: null,
  ganttTimeSec: 0,
  feedOptStats: null,
  economicsPayload: null,
  econBatchSize: 100,
  econMachineRate: 65,
  econCurrency: "RUB",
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
  pathVisibility: {
    rapid: true,
    leadIn: true,
    cut: true,
    retract: true,
    active: true,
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

export function pushUndoSnapshot(label = "Правка") {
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
  lathe_od_finish: "+ Точение чист.",
  lathe_od_groove: "+ Канавка",
  lathe_od_thread: "+ Резьба",
  lathe_id_bore: "+ Растачивание",
  lathe_drill: "+ Сверление",
  lathe_tap: "+ Метчик",
  lathe_face: "+ Торец",
  lathe_parting: "+ Отрезка",
  mill_2d_pocket: "+ Карман 2.5D",
  mill_2d_contour: "+ Контур 2.5D",
  mill_chamfer: "+ Фаска",
  mill_hsm_adaptive: "+ HSM Адаптивная",
  mill_rest_machining: "+ Доработка углов",
  mill_plunge_rough: "+ Плунжерная",
  mill_trochoidal_slot: "+ Паз трохоидный",
  mill_3d_pencil: "+ 3D Карандашная",
  millturn_hex_c_axis: "+ Грани (ось C)",
  millturn_engrave_c_axis: "+ Гравировка (ось C)",
  mill_curved_engrave: "+ 3D Гравировка",
  millturn_baxis_feature: "+ Обработка (ось B)",
  mill_3plus2_indexed: "+ 3+2 Индексная",
  mill_5axis_surface: "+ 5-ось RTCP [ЭКСП]",
  mill_5axis_swarf: "+ 5-ось Swarf [ЭКСП]",
  mill_3d_dropcutter: "+ 3D Поверхность",
  mill_3d_constant_scallop: "+ 3D Гребешок",
};

export async function apiJson(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    const err = await r.text();
    throw new Error(`${r.status}: ${err}`);
  }
  return r.json();
}
