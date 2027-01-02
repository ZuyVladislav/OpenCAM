/**
 * Промышленные панели технолога (СПРУТКАМ 20 / Siemens NX):
 * - Дерево техпроцесса и распознанные элементы (AFR)
 * - Конфигуратор установа, заготовки, материала, оснастки, СК (G54–G59) и раскроя
 * - Редактор операции с расчётом режимов резания и мощности шпинделя (Кинцле)
 * - Библиотека инструмента и оправок с 2D-эскизом сборки и контролем вылета L/D
 * - Отчёт объёмной симуляции, диаграмма Гантта (CH1/CH2) и экономика (Тейлор)
 */

import {
  getLang,
  t,
  translateMaterial,
  translateOpKind,
  translateOpName,
  translateParamKey,
  translatePartName,
  translateSetupFullTitle,
  translateSetupName,
  translateStockKind,
  translateToolCategory,
  translateToolName,
} from "./i18n.js";
import { toolAssembly } from "./tool_assembly.js";
import { TREE_ICONS_16, getOperationIcon16 } from "./icons.js";
import { apiJson, state } from "./state.js";
import {
  buildMachineTreeVisual,
  clearCadPreview3D,
  clearCimcoToolpath3D,
  clearFixtureAssembly3D,
  clearRoboticsCell3D,
  clearShopfloorEditOverlay3D,
  clearWireEdm3DSimulation,
  renderCadPreview3D,
  renderCimcoToolpath3D,
  renderFixtureAssembly3D,
  renderRoboticsCell3D,
  renderShopfloorEditOverlay3D,
  renderWireEdm3DSimulation,
} from "./viewport3d.js";

let onSelectSetupFn = null;
let onSaveProjectFn = null;
let onRecalcOperationFn = null;
let onJumpToCollisionFn = null;
let onJumpToGanttTimeFn = null;
let onBeforeMutateFn = null;
let onRollbackMutateFn = null;
let onRefreshEconomicsFn = null;
let onLoadNestedGCodeFn = null;

function escAttr(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function getOperationIconSvg(kind) {
  return getOperationIcon16(kind);
}

const _TREE_ICON_PART = TREE_ICONS_16.part;
const _TREE_ICON_STOCK = TREE_ICONS_16.stock;
const _TREE_ICON_FIX = TREE_ICONS_16.fixture;
const _TREE_ICON_WCS = TREE_ICONS_16.wcs;
const _TREE_ICON_TOOL = TREE_ICONS_16.tool;
const _RECALC_SVG = '<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9"/><path d="M13.5 2.5v3h-3"/></svg>';
const _CLONE_SVG = '<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" aria-hidden="true"><rect x="5.5" y="5.5" width="8" height="8" rx="1"/><path d="M10.5 5.5V3.5a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2"/></svg>';
const _PLUS_SVG = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M8 3v10M3 8h10"/></svg>';
const _REST_SVG = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 13V4.5A1.5 1.5 0 0 1 4.5 3H13"/><path d="M7.5 13V8.5a1 1 0 0 1 1-1H13"/><circle cx="11" cy="11" r="1.8"/></svg>';
const _SUPPRESS_SVG = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" aria-hidden="true"><circle cx="8" cy="8" r="5.5"/><path d="M4.2 11.8l7.6-7.6"/></svg>';
const _DEL_SVG = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 4.5h10M6 4.5V3h4v1.5M5 4.5l.6 8.5h4.8l.6-8.5"/></svg>';
const _MOVE_UP_SVG = '<svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 10L8 5.5l4.5 4.5"/></svg>';
const _MOVE_DOWN_SVG = '<svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 6L8 10.5 12.5 6"/></svg>';

// Локализованные подписи для панелей (RU по умолчанию + EN для переключения языка)
const _PANEL_TEXT = {
  ru: {
    adaptGeom: "Адаптировать к геометрии детали (AFR)",
    applyOp: "Применить и пересчитать операцию",
    ganttTitle: "Диаграмма Гантта (CH1 / CH2)",
    wcsMatTitle: "Система координат (СК) и материал",
    workOffset: "Рабочая СК (WCS)",
    materialLabel: "Материал (ГОСТ / ISO)",
    stockFixTitle: "Заготовка и габариты оснастки",
    stockKind: "Тип заготовки",
    widthX: "Ширина X (мм)",
    depthY: "Глубина Y (мм)",
    heightZ: "Высота Z (мм)",
    stockDiam: "Диаметр / S заготовки (мм)",
    faceAllow: "Припуск на торец (мм)",
    chuckZ: "Вылет до кулачков Z (мм)",
    applySetup: "Применить установ и пересчитать",
    templatesTitle: "Шаблоны техпроцессов (База знаний)",
    noTemplates: "Нет сохранённых шаблонов",
    applyTemplate: "Применить шаблон",
    deleteTemplate: "Удалить",
    newTplPlaceholder: "Название нового шаблона...",
    saveTemplate: "Сохранить",
    nestingTitle: "Групповой раскрой и мульти-СК",
    nestParts: "Деталей",
    nestClearance: "Зазор (мм)",
    nestSheetW: "Плита X (мм)",
    nestSheetD: "Плита Y (мм)",
    nestLayout: "Компоновка",
    nestGrid: "Сетка",
    nestCompact: "Компактная 2D (0/90°)",
    nestWcsMode: "Режим СК",
    nestMultiWcs: "Мульти-СК (G54..)",
    nestSingleWcs: "Единая СК (G54)",
    nestConsolidate: "Объединять смены инструмента",
    runNesting: "Выполнить раскрой",
    nestingBusy: "Раскрой...",
    nestHint: "Задайте габариты плиты и нажмите «Выполнить раскрой» для генерации объединённой УП.",
    loadNestedNc: "Загрузить УП раскроя во вкладку УП",
    opName: "Название",
    opKind: "Тип операции",
    opEnabled: "Включена",
    opTool: "Инструмент",
    calcPower: "Расчёт режимов резания и мощности шпинделя (Кинцле)...",
    leadTitle: "Врезание, подвод и отвод",
    entryMode: "Способ врезания",
    entryPlunge: "Вертикальное врезание",
    entryRamp: "Наклонное (зигзаг)",
    entryHelix: "Спиральное (винтовое)",
    entryArc: "Тангенциальная дуга",
    leadIn: "Подвод",
    leadOut: "Отвод",
    leadNone: "Нет",
    leadArc: "Тангенциальная дуга",
    leadLinear: "Линейный",
    leadHelical: "Винтовой",
    leadInR: "Радиус подвода R (мм)",
    leadOutR: "Радиус отвода R (мм)",
    rampAngle: "Угол врезания (°)",
    helixRP: "Спираль R / Шаг (мм)",
    entryXY: "Точка врезания X / Y (мм)",
    opParams: "Технологические параметры",
    geomDriven: "Параметры задаются геометрией модели",
    recalcBusy: "Пересчёт операции...",
    powerUnavail: "Расчёт мощности шпинделя недоступен.",
    applyTools: "Применить и пересчитать",
    saveLib: "В библиотеку",
    savedOk: "Сохранено",
    appliedOk: "Применено",
    importTools: "Импорт инстр.",
    importHolders: "Импорт оправок",
    holderLabel: "Оправка",
    holderDefault: "— стандартная —",
    previewTitle: "Эскиз сборки",
    slenderWarn: "Вылет L/D =",
    slenderWarnEnd: "> 5. Риск вибраций и отжима инструмента",
    rigidOk: "Жёсткая сборка: L/D =",
    engineLabel: "Движок симуляции",
    initStock: "Объём заготовки",
    removedMat: "Снято материала",
    finalPart: "Объём детали",
    simFrames: "Кадров симуляции",
    passZeroColl: "ПРОВЕРЕНО — 0 столкновений",
    passDetail: "(проверены IPW-съём, лимиты осей и Rust BVH державки/оснастки)",
    devMapTitle: "Карта отклонений",
    inTol: "В допуске",
    maxGouge: "Макс. зарез",
    maxRest: "Макс. припуск",
    verts: "верш.",
    rotaryTitle: "Диапазон поворотных осей и лимиты",
    feedOptTitle: "Оптимизация подач (HSM)",
    activePill: "АКТИВНА",
    econTitle: "Стойкость (Тейлор) и себестоимость",
    econBatch: "Партия",
    econRate: "Ставка/ч",
    econCurr: "Вал.",
    econRecalc: "Пересчёт",
  },
  en: {
    adaptGeom: "Adapt to Part Geometry",
    applyOp: "Apply &amp; Recalc Op",
    ganttTitle: "Dual-Turret Gantt (CH1 / CH2)",
    wcsMatTitle: "WCS &amp; Material",
    workOffset: "Work Offset (WCS)",
    materialLabel: "Material (GOST/ISO)",
    stockFixTitle: "Stock &amp; Fixture Envelope",
    stockKind: "Stock Kind",
    widthX: "Width X (mm)",
    depthY: "Depth Y (mm)",
    heightZ: "Height Z (mm)",
    stockDiam: "Stock D / S (mm)",
    faceAllow: "Face Allow (mm)",
    chuckZ: "Chuck Z Limit",
    applySetup: "Apply Setup &amp; Recalculate",
    templatesTitle: "Process Templates (Knowledge Base)",
    noTemplates: "No templates",
    applyTemplate: "Apply Template",
    deleteTemplate: "Delete",
    newTplPlaceholder: "New template name...",
    saveTemplate: "Save Template",
    nestingTitle: "Multi-Part Nesting &amp; Multi-WCS",
    nestParts: "Parts",
    nestClearance: "Clearance (mm)",
    nestSheetW: "Sheet X (mm)",
    nestSheetD: "Sheet Y (mm)",
    nestLayout: "Layout",
    nestGrid: "Grid",
    nestCompact: "Compact 2D (0/90°)",
    nestWcsMode: "WCS Mode",
    nestMultiWcs: "Multi-WCS (G54..)",
    nestSingleWcs: "Single WCS (G54)",
    nestConsolidate: "Consolidate Tool Changes",
    runNesting: "Run Nesting",
    nestingBusy: "Nesting...",
    nestHint: "Configure sheet &amp; click Run Nesting to generate consolidated multi-part NC.",
    loadNestedNc: "Load Nested NC into G-Code Tab",
    opName: "Name",
    opKind: "Kind",
    opEnabled: "Enabled",
    opTool: "Tool",
    calcPower: "Calculating Kienzle spindle load...",
    leadTitle: "Entry / Lead-In &amp; Lead-Out",
    entryMode: "Entry Mode",
    entryPlunge: "Plunge",
    entryRamp: "Ramp (zig-zag)",
    entryHelix: "Helix (spiral)",
    entryArc: "Tangent Arc",
    leadIn: "Lead-In",
    leadOut: "Lead-Out",
    leadNone: "None",
    leadArc: "Tangent Arc",
    leadLinear: "Linear",
    leadHelical: "Helical",
    leadInR: "Lead-In R (mm)",
    leadOutR: "Lead-Out R (mm)",
    rampAngle: "Ramp Angle (deg)",
    helixRP: "Helix R / Pitch",
    entryXY: "Entry X / Y (mm)",
    opParams: "Operation Parameters",
    geomDriven: "Geometry-driven parameters",
    recalcBusy: "Recalculating Op...",
    powerUnavail: "Spindle power estimator unavailable.",
    applyTools: "Apply &amp; Recalc",
    saveLib: "Save to Library",
    savedOk: "Saved!",
    appliedOk: "Applied!",
    importTools: "Import Tools",
    importHolders: "Import Holders",
    holderLabel: "Holder",
    holderDefault: "-- default --",
    previewTitle: "Assembly Preview",
    slenderWarn: "WARNING: Slender stickout L/D =",
    slenderWarnEnd: "> 5.0 — high chatter &amp; deflection risk!",
    rigidOk: "Rigid assembly: L/D =",
    engineLabel: "Engine",
    initStock: "Initial Stock",
    removedMat: "Material Removed",
    finalPart: "Final Part Volume",
    simFrames: "Simulation Frames",
    passZeroColl: "PASS — 0 collisions detected",
    passDetail: "(Dexel/Voxel IPW, Rotary Limits &amp; Rust BVH Fixture/Holder clearance verified)",
    devMapTitle: "Deviation Map",
    inTol: "In-Tolerance",
    maxGouge: "Max Gouge",
    maxRest: "Max Rest Stock",
    verts: "verts",
    rotaryTitle: "Rotary Envelope &amp; Axis Limits",
    feedOptTitle: "Intelligent Feedrate Optimization",
    activePill: "ACTIVE",
    econTitle: "Taylor Tool Life &amp; Cost Estimator",
    econBatch: "Batch",
    econRate: "Rate/h",
    econCurr: "Curr",
    econRecalc: "Recalc",
  },
};

function pt(key) {
  const lang = getLang();
  return _PANEL_TEXT[lang]?.[key] ?? _PANEL_TEXT.ru[key] ?? key;
}

export function matchesOpCategory(kind, cat) {
  if (!cat) return true;
  const k = String(kind || "").toLowerCase();
  if (cat === "turning") {
    return k.startsWith("lathe_") && !k.includes("drill") && !k.includes("tap") && !k.includes("bore");
  }
  if (cat === "drilling") {
    return k.includes("drill") || k.includes("tap") || k.includes("bore");
  }
  if (cat === "edm") {
    return k.includes("edm") || k.includes("wire");
  }
  if (cat === "milling") {
    return k.startsWith("mill") || k.includes("5axis") || k.includes("3plus2") || k.includes("3d");
  }
  return true;
}

export function initPanels({
  onSelectSetup,
  onSaveProject,
  onRecalcOperation,
  onJumpToCollision,
  onJumpToGanttTime,
  onBeforeMutate,
  onRollbackMutate,
  onRefreshEconomics,
  onLoadNestedGCode,
}) {
  onSelectSetupFn = onSelectSetup;
  onSaveProjectFn = onSaveProject;
  onRecalcOperationFn = onRecalcOperation;
  onJumpToCollisionFn = onJumpToCollision || null;
  onJumpToGanttTimeFn = onJumpToGanttTime || null;
  onBeforeMutateFn = onBeforeMutate || null;
  onRollbackMutateFn = onRollbackMutate || null;
  onRefreshEconomicsFn = onRefreshEconomics || null;
  onLoadNestedGCodeFn = onLoadNestedGCode || null;
}

export function renderAFR() {
  const a = state.analysis;
  const box = document.getElementById("afrBox");
  if (!a || !box) return;
  const isRu = getLang() !== "en";
  const none = t("none_lbl");
  const mm = t("unit_mm");
  const kg = t("unit_kg");

  const chamfers = (a.chamfers || []).length
    ? `${a.chamfers.length} шт.`
    : ((a.cones || []).filter((c) => Math.abs((c.half_angle_deg || 0) - 45) < 5).length
      ? `${(a.cones || []).filter((c) => Math.abs((c.half_angle_deg || 0) - 45) < 5).length} шт. (45°)`
      : none);
  const bosses = (a.cylinders || []).filter((c) => !c.is_internal && !a.is_rotational);
  const bossesTotal = Number(a.bosses_count || 0) || bosses.length;
  const pocketsCount = Number(a.pockets_count || 0) || (!a.is_rotational ? Math.max(0, (a.holes || []).length ? 1 : 0) : 0);
  const filletsCount = (a.fillets || []).length;
  const tiltedCount = (a.tilted_planes || []).length + (a.tilted_holes || []).length;
  const allHoles = [...(a.holes || []), ...(a.tilted_holes || [])];

  const rows = isRu
    ? [
        ["Деталь", translatePartName(a.part_name)],
        ["Класс детали", a.is_rotational ? "Тело вращения (Ток.-фрез.)" : "Корпусная (Фрезерная)"],
        ["Длина / Макс. Ø", `${a.total_length} ${mm} / Ø${a.max_outer_diameter}`],
        ["Рек. заготовка", `${translateStockKind(a.recommended_stock_kind)} Ø${a.recommended_stock_diameter}×${a.recommended_stock_length}`],
        ["Масса (сталь)", `${a.estimated_mass_kg_steel} ${kg}`],
        ["Резьба", a.threads?.length ? a.threads.map((th) => th.designation).join(", ") : none],
        ["Шестигранник", a.hex_features?.length ? a.hex_features.map((h) => `S${h.across_flats} (L=${h.width})`).join(", ") : none],
        ["Канавки", a.grooves?.length ? a.grooves.map((g) => `Ø${g.bottom_diameter}×${g.width}`).join(", ") : none],
        ["Отверстия", allHoles.length ? allHoles.slice(0, 5).map((h) => `Ø${h.diameter}`).join(", ") + (allHoles.length > 5 ? ` (+${allHoles.length - 5})` : "") : none],
        ["Фаски", chamfers],
        ...(filletsCount ? [["Скругления", `${filletsCount} шт.`]] : []),
        ...(bossesTotal ? [["Бобышки", bosses.length ? bosses.slice(0, 4).map((b) => `Ø${b.diameter}`).join(", ") : `${bossesTotal} эл.`]] : []),
        ...(pocketsCount ? [["Карманы / Пазы", `${pocketsCount} эл.`]] : []),
        ...(tiltedCount ? [["Элементы 3+2", `${tiltedCount} накл.`]] : []),
      ]
    : [
        ["Part", a.part_name],
        ["Class", a.is_rotational ? "Rotational (Mill-Turn)" : "Prismatic (Milling)"],
        ["Length / Max OD", `${a.total_length} mm / D${a.max_outer_diameter}`],
        ["Rec. Stock", `${translateStockKind(a.recommended_stock_kind)} D${a.recommended_stock_diameter}x${a.recommended_stock_length}`],
        ["Steel Mass", `${a.estimated_mass_kg_steel} kg`],
        ["Threads", a.threads.map((th) => th.designation).join(", ") || "None"],
        ["Hex Flats", a.hex_features.map((h) => `S${h.across_flats} (W=${h.width})`).join(", ") || "None"],
        ["Grooves", a.grooves.map((g) => `D${g.bottom_diameter}x${g.width}`).join(", ") || "None"],
        ["Holes", a.holes.map((h) => `D${h.diameter}`).join(", ") || "None"],
      ];

  if (a.pmi && a.pmi.has_pmi) {
    const pmiParts = [];
    if (a.pmi.tightest_tolerance_mm != null) pmiParts.push(`${isRu ? "Допуск" : "Tol"} ${a.pmi.tightest_tolerance_mm}${mm}`);
    if (a.pmi.finest_ra_um != null) pmiParts.push(`Ra ${a.pmi.finest_ra_um} мкм`);
    if (a.pmi.datums?.length) pmiParts.push(`${isRu ? "База" : "Datum"} ${a.pmi.datums.map((d) => d.label).join(",")}`);
    rows.push(["PMI (AP242)", pmiParts.join(" | ") || a.pmi.schema_protocol || (isRu ? "Обнаружено" : "Detected")]);
  }
  box.innerHTML = rows.map(([k, v]) => `<div class="afr-row"><span>${escAttr(k)}</span><span title="${escAttr(v)}">${escAttr(v)}</span></div>`).join("");
}

export function renderProjectTree(tpSummary) {
  const tabsEl = document.getElementById("setupTabs");
  const setups = state.project?.setups || [];
  tabsEl.innerHTML = setups
    .map(
      (s, idx) =>
        `<button class="setup-tab ${s.id === state.activeSetupId ? "active" : ""}" data-sid="${s.id}" title="${escAttr(translateSetupFullTitle(s.name, idx))}">${escAttr(translateSetupName(s.name, idx))} (${escAttr(s.wcs?.code || "G54")})</button>`
    )
    .join("");
  tabsEl.querySelectorAll(".setup-tab").forEach((btn) => {
    btn.addEventListener("click", () => onSelectSetupFn?.(btn.dataset.sid));
  });

  const activeTp = tpSummary?.setups?.find((s) => s.setup_id === state.activeSetupId);
  document.getElementById("cycleTimeBadge").textContent = activeTp
    ? `${activeTp.total_time_sec} ${t("unit_sec")}`
    : `-- ${t("unit_sec")}`;

  const setup = setups.find((s) => s.id === state.activeSetupId);
  const setupIdx = setups.findIndex((s) => s.id === state.activeSetupId);
  const specOps = setup?.operations || [];
  const tpById = new Map((activeTp?.operations || []).map((o) => [o.id, o]));

  const summaryEl = document.getElementById("treeSummaryNodes");
  const isRu = getLang() !== "en";
  if (summaryEl && setup) {
    const partLabel = translatePartName(state.analysis?.part_name || state.project?.name || t("tree_part"));
    const stk = setup.stock || {};
    const matLabel = translateMaterial(stk.material, state.materials);
    const kindLabel = translateStockKind(stk.kind);
    const stockLabel = stk.kind === "box"
      ? `${kindLabel} ${stk.width || 0}×${stk.depth || 0}×${stk.height || 0} · ${matLabel}`
      : `${kindLabel} Ø${stk.diameter || 0} · ${matLabel}`;
    const shortStock = stockLabel.replace(/\s*\(ГОСТ [^)]+\)\s*(?:\/.*)?$/, "");
    const isMill = stk.kind === "box" || (state.analysis ? !state.analysis.is_rotational : Boolean(state.simPayload?.is_mill_3axis));
    const is5Ax = String(state.project?.machine_key || "").includes("5axis");
    const fixLabel = is5Ax ? t("fix_trunnion") : (isMill ? t("fix_vise") : t("fix_chuck"));
    const wcsLabel = `${translateSetupName(setup.name, Math.max(0, setupIdx))} · ${setup.wcs?.code || "G54"}`;
    const toolCount = (state.project?.tools || []).length;
    const toolSummary = getLang() === "en" ? `${toolCount} tools` : `${toolCount} поз. в магазине`;
    const addKinds = isMill
      ? [
          ["mill_2d_pocket", isRu ? "Карман 2.5D" : "2.5D Pocket"],
          ["mill_2d_contour", isRu ? "Контур 2.5D" : "2.5D Contour"],
          ["mill_hsm_adaptive", isRu ? "HSM Адаптивная" : "HSM Adaptive"],
          ["mill_rest_machining", isRu ? "Доработка (Rest)" : "Rest Machining"],
          ["mill_chamfer", isRu ? "Фаска по кромке" : "Edge Chamfer"],
          ["lathe_drill", isRu ? "Сверление" : "Drilling"],
          ["mill_3plus2_indexed", isRu ? "3+2 Наклонная" : "3+2 Indexed"],
        ]
      : [
          ["lathe_face", isRu ? "Торцевание" : "Facing"],
          ["lathe_od_finish", isRu ? "Точение чист." : "OD Finish"],
          ["lathe_drill", isRu ? "Сверление" : "Drilling"],
          ["mill_2d_contour", isRu ? "Контур 2.5D" : "2.5D Contour"],
          ["mill_rest_machining", isRu ? "Доработка (Rest)" : "Rest Machining"],
          ["mill_chamfer", isRu ? "Фаска" : "Chamfer"],
        ];
    const addOptsHtml = addKinds
      .map(([k, lbl]) => `<option value="${k}">${escAttr(lbl)}</option>`)
      .join("");

    summaryEl.innerHTML = `
      <div class="tree-node" title="${escAttr(partLabel)}">${_TREE_ICON_PART}<span class="tree-node-label">${escAttr(t("tree_part"))}</span><span class="tree-node-val">${escAttr(partLabel)}</span></div>
      <div class="tree-node" title="${escAttr(stockLabel)}">${_TREE_ICON_STOCK}<span class="tree-node-label">${escAttr(t("tree_stock"))}</span><span class="tree-node-val mono">${escAttr(shortStock)}</span></div>
      <div class="tree-node" title="${escAttr(fixLabel)}">${_TREE_ICON_FIX}<span class="tree-node-label">${escAttr(t("tree_fix"))}</span><span class="tree-node-val">${escAttr(fixLabel)}</span></div>
      <div class="tree-node" title="${escAttr(translateSetupFullTitle(setup.name, Math.max(0, setupIdx)))}">${_TREE_ICON_WCS}<span class="tree-node-label">${escAttr(t("tree_wcs"))}</span><span class="tree-node-val mono">${escAttr(wcsLabel)}</span></div>
      <div class="tree-node" title="${escAttr(toolSummary)}">${_TREE_ICON_TOOL}<span class="tree-node-label">${escAttr(t("tree_tool_count"))}</span><span class="tree-node-val">${escAttr(toolSummary)}</span></div>
      <div class="tree-ops-bar" role="toolbar" aria-label="${isRu ? "Управление техпроцессом" : "Process operations"}">
        <select id="treeAddOpSelect" class="tree-add-sel" title="${isRu ? "Тип новой операции" : "New operation type"}">${addOptsHtml}</select>
        <button id="btnTreeAddOp" type="button" class="tree-act-btn" title="${isRu ? "Добавить операцию в техпроцесс" : "Add operation"}">${_PLUS_SVG}</button>
        <button id="btnTreeAddRest" type="button" class="tree-act-btn" title="${isRu ? "Добавить доработку остаточного материала (Rest) от предыдущего инструмента" : "Add Rest Machining from previous tool"}">${_REST_SVG}</button>
        <button id="btnTreeCloneOp" type="button" class="tree-act-btn" title="${isRu ? "Клонировать выбранную операцию" : "Clone selected operation"}">${_CLONE_SVG}</button>
        <button id="btnTreeSuppressOp" type="button" class="tree-act-btn" title="${isRu ? "Подавить / активировать выбранную операцию" : "Suppress / enable selected operation"}">${_SUPPRESS_SVG}</button>
        <button id="btnTreeDeleteOp" type="button" class="tree-act-btn" title="${isRu ? "Удалить выбранную операцию" : "Delete selected operation"}">${_DEL_SVG}</button>
      </div>
    `;
  }

  const list = document.getElementById("opList");
  list.innerHTML = specOps
    .map((op, opIdx) => {
      const m = tpById.get(op.id);
      const tool = (state.project?.tools || []).find((tl) => tl.id === op.tool_id);
      const tnum = m ? m.tool_number : (tool ? tool.number : 1);
      const isLive = m ? m.live_tool : Boolean(tool?.live_tool);
      const isPolar = m ? m.is_polar : false;
      const isExp = op.kind.includes("5axis") || op.kind.includes("multichannel") || op.kind.includes("subspindle");
      const displayName = translateOpName(op.name).replace("(copy)", isRu ? "(копия)" : "(copy)");
      const rowName = displayName
        .replace("3+2 Наклонная грань", "3+2 Грань")
        .replace("5-ось чистовая поверхность RTCP", "5 осей, чистовая RTCP")
        .replace("3+2 Indexed Face", "3+2 Face")
        .replace("5-Axis Simultaneous RTCP Surface Finish", "5-axis RTCP finish");
      const dimCls = state.opCategoryFilter && !matchesOpCategory(op.kind, state.opCategoryFilter) ? "filtered-dim" : "";
      const tipToggle = isRu ? "Подавить / активировать операцию" : "Suppress / enable operation";
      const tipUp = isRu ? "Переместить операцию выше" : "Move operation up";
      const tipDown = isRu ? "Переместить операцию ниже" : "Move operation down";
      const tipClone = isRu ? "Клонировать операцию" : "Clone operation";
      const tipRecalc = isRu ? "Пересчитать только эту операцию" : "Recalculate this operation only";
      const tipDelete = isRu ? "Удалить операцию" : "Delete operation";
      const restMeta = op.kind === "mill_rest_machining" && op.params?.prev_tool_diameter
        ? `<span class="rest-mark mono">Rest Ø${Number(op.params.prev_tool_diameter)}</span>`
        : "";
      return `
      <div role="listitem" draggable="true" class="op-card ${op.enabled ? "" : "disabled-op"} ${state.selectedOpId === op.id ? "selected-op" : ""} ${dimCls}" data-op-id="${escAttr(op.id)}" data-op-idx="${opIdx}">
        <div class="op-top">
          <div class="op-top-left">
            <input type="checkbox" class="op-toggle" data-op-id="${escAttr(op.id)}" title="${tipToggle}" ${op.enabled ? "checked" : ""} />
            <span class="op-icon">${getOperationIconSvg(op.kind)}</span>
            <button type="button" class="op-name" title="${escAttr(displayName)} (${escAttr(translateOpKind(op.kind))})">${escAttr(rowName)}</button>
          </div>
          ${restMeta}
          ${isExp ? `<span class="op-exp">${escAttr(t("exp_badge"))}</span>` : ""}
          <span class="op-tool mono" title="${isLive ? (isRu ? "Приводной инструмент" : "Live tool") : t("tree_tool_count")}">T${String(tnum).padStart(2, "0")}${isPolar ? " C" : ""}</span>
          <span class="op-controls">
            <button type="button" class="op-move-btn" data-op-id="${escAttr(op.id)}" data-dir="up" title="${tipUp}" aria-label="${tipUp}" ${opIdx === 0 ? "disabled" : ""}>${_MOVE_UP_SVG}</button>
            <button type="button" class="op-move-btn" data-op-id="${escAttr(op.id)}" data-dir="down" title="${tipDown}" aria-label="${tipDown}" ${opIdx === specOps.length - 1 ? "disabled" : ""}>${_MOVE_DOWN_SVG}</button>
            <button type="button" class="op-clone-btn" data-op-id="${escAttr(op.id)}" title="${tipClone}" aria-label="${tipClone}">${_CLONE_SVG}</button>
            <button type="button" class="op-recalc-btn" data-op-id="${escAttr(op.id)}" title="${tipRecalc}" aria-label="${tipRecalc}">${_RECALC_SVG}</button>
            <button type="button" class="op-delete-btn" data-op-id="${escAttr(op.id)}" title="${tipDelete}" aria-label="${tipDelete}">${_DEL_SVG}</button>
          </span>
        </div>
        <div class="op-meta mono">
          <span>${m ? `${m.cutting_length_mm} ${t("unit_mm")}` : (isRu ? "подавлена" : t("disabled_lbl"))}</span>
          <span>${m ? `${m.estimated_time_sec} ${t("unit_sec")}` : "--"}</span>
          <span>${m ? `${m.block_count} ${t("unit_blk")}` : ""}</span>
        </div>
      </div>`;
    })
    .join("");

  list.querySelectorAll(".op-meta").forEach((meta) => {
    const row = meta.closest(".op-card");
    row.title = [...meta.children].map((cell) => cell.textContent).filter(Boolean).join(" · ");
    row.querySelector(".op-name").title += "  ·  " + row.title;
  });

  const _runOpAction = async (undoLabel, url, method, bodyObj, nextSelectedFn, toastMsg) => {
    if (!state.projectId || !state.activeSetupId) return;
    let pushed = false;
    try {
      onBeforeMutateFn?.(undoLabel);
      pushed = true;
      const opts = { method };
      if (bodyObj !== undefined) {
        opts.headers = { "Content-Type": "application/json" };
        opts.body = JSON.stringify(bodyObj);
      }
      const res = await apiJson(url, opts);
      state.project = res.project;
      if (nextSelectedFn) {
        state.selectedOpId = nextSelectedFn(res);
      }
      renderProjectTree(res.toolpath);
      window.dispatchEvent(new CustomEvent("opencam:project-updated", { detail: res }));
      if (toastMsg) window.dispatchEvent(new CustomEvent("opencam:toast", { detail: toastMsg }));
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(false);
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  };

  document.getElementById("btnTreeAddOp")?.addEventListener("click", () => {
    const kind = document.getElementById("treeAddOpSelect")?.value || "mill_2d_pocket";
    const afterOpId = state.selectedOpId || undefined;
    _runOpAction(
      `${isRu ? "Добавить операцию" : "Add op"} ${translateOpKind(kind)}`,
      `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations`,
      "POST",
      { kind, after_op_id: afterOpId, source_op_id: kind === "mill_rest_machining" ? afterOpId : undefined },
      (res) => res.added_operation?.id || state.selectedOpId,
      isRu ? `Добавлена операция: ${translateOpKind(kind)}` : `Added operation: ${kind}`
    );
  });

  document.getElementById("btnTreeAddRest")?.addEventListener("click", () => {
    const srcId = state.selectedOpId || undefined;
    _runOpAction(
      isRu ? "Добавить доработку (Rest)" : "Add Rest Machining",
      `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations`,
      "POST",
      { kind: "mill_rest_machining", after_op_id: srcId, source_op_id: srcId },
      (res) => res.added_operation?.id || state.selectedOpId,
      isRu ? "Добавлена доработка остаточного материала от предыдущего инструмента" : "Rest machining added from previous tool"
    );
  });

  document.getElementById("btnTreeCloneOp")?.addEventListener("click", () => {
    if (!state.selectedOpId) return;
    _runOpAction(
      isRu ? "Клонирование операции" : "Clone operation",
      `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(state.selectedOpId)}/clone`,
      "POST",
      undefined,
      (res) => res.cloned_operation?.id || state.selectedOpId,
      isRu ? "Операция клонирована" : "Operation cloned"
    );
  });

  document.getElementById("btnTreeSuppressOp")?.addEventListener("click", () => {
    const target = specOps.find((o) => o.id === state.selectedOpId);
    if (!target) return;
    const nextEnabled = !target.enabled;
    _runOpAction(
      `${nextEnabled ? (isRu ? "Активировать" : "Enable") : (isRu ? "Подавить" : "Suppress")} ${translateOpName(target.name)}`,
      `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(target.id)}/suppress`,
      "POST",
      { enabled: nextEnabled },
      () => target.id,
      nextEnabled
        ? (isRu ? "Операция активирована" : "Operation enabled")
        : (isRu ? "Операция подавлена" : "Operation suppressed")
    );
  });

  function deleteOperation(opId) {
    const target = specOps.find((o) => o.id === opId);
    if (!target) return;
    _runOpAction(
      `${isRu ? "Удалить операцию" : "Delete op"} ${translateOpName(target.name)}`,
      `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(target.id)}`,
      "DELETE",
      undefined,
      (res) => res.project?.setups?.find((s) => s.id === state.activeSetupId)?.operations?.[0]?.id || null,
      isRu ? "Операция удалена" : "Operation deleted"
    );
  }
  document.getElementById("btnTreeDeleteOp")?.addEventListener("click", () => deleteOperation(state.selectedOpId));
  list.querySelectorAll(".op-delete-btn").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      deleteOperation(btn.dataset.opId);
    });
  });

  list.querySelectorAll(".op-clone-btn").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const opId = btn.dataset.opId;
      _runOpAction(
        isRu ? "Клонирование операции" : "Clone operation",
        `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(opId)}/clone`,
        "POST",
        undefined,
        (res) => res.cloned_operation?.id || opId,
        isRu ? "Операция клонирована" : "Operation cloned"
      );
    });
  });

  // Нативный Drag-and-Drop переупорядочивания операций в дереве
  let draggedOpId = null;
  list.querySelectorAll(".op-card").forEach((card) => {
    card.addEventListener("dragstart", (ev) => {
      draggedOpId = card.dataset.opId;
      card.classList.add("dragging-op");
      if (ev.dataTransfer) {
        ev.dataTransfer.effectAllowed = "move";
        ev.dataTransfer.setData("text/plain", draggedOpId);
      }
    });
    card.addEventListener("dragend", () => {
      draggedOpId = null;
      list.querySelectorAll(".op-card").forEach((el) => el.classList.remove("dragging-op", "drag-over-op"));
    });
    card.addEventListener("dragover", (ev) => {
      if (!draggedOpId || draggedOpId === card.dataset.opId) return;
      ev.preventDefault();
      card.classList.add("drag-over-op");
    });
    card.addEventListener("dragleave", () => {
      card.classList.remove("drag-over-op");
    });
    card.addEventListener("drop", (ev) => {
      ev.preventDefault();
      card.classList.remove("drag-over-op");
      const srcId = draggedOpId || ev.dataTransfer?.getData("text/plain");
      const targetIdx = Number(card.dataset.opIdx);
      if (!srcId || srcId === card.dataset.opId || !Number.isFinite(targetIdx)) return;
      _runOpAction(
        `${isRu ? "Перестановка операции" : "Reorder operation"} ${srcId}`,
        `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(srcId)}/move`,
        "POST",
        { target_index: targetIdx },
        () => srcId,
        isRu ? "Порядок операций обновлён" : "Operation order updated"
      );
    });
  });

  list.querySelectorAll(".op-move-btn").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      if (!state.projectId || !state.activeSetupId) return;
      const opId = btn.dataset.opId;
      const dir = btn.dataset.dir;
      btn.disabled = true;
      let pushed = false;
      try {
        onBeforeMutateFn?.(`${isRu ? "Перестановка операции" : "Move operation"} ${opId}`);
        pushed = true;
        const res = await apiJson(
          `/api/projects/${state.projectId}/setups/${state.activeSetupId}/operations/${encodeURIComponent(opId)}/move`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ direction: dir }),
          }
        );
        state.project = res.project;
        renderProjectTree(res.toolpath);
        window.dispatchEvent(new CustomEvent("opencam:project-updated", { detail: res }));
      } catch (err) {
        if (pushed) onRollbackMutateFn?.(false);
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      } finally {
        btn.disabled = false;
      }
    });
  });

  list.querySelectorAll(".op-toggle").forEach((chk) => {
    chk.addEventListener("click", (ev) => ev.stopPropagation());
    chk.addEventListener("change", async (ev) => {
      ev.stopPropagation();
      const opId = chk.dataset.opId;
      const target = specOps.find((o) => o.id === opId);
      if (!target) return;
      const updated = { ...target, enabled: chk.checked, params: { ...(target.params || {}) } };
      chk.disabled = true;
      let pushed = false;
      try {
        const actLbl = chk.checked ? (isRu ? "Включить" : "Enable") : (isRu ? "Отключить" : "Disable");
        onBeforeMutateFn?.(`${actLbl} ${translateOpName(target.name)}`);
        pushed = true;
        if (onRecalcOperationFn) {
          await onRecalcOperationFn(opId, updated);
        } else {
          target.enabled = chk.checked;
          await onSaveProjectFn?.();
        }
      } catch (err) {
        if (pushed) onRollbackMutateFn?.(false);
        chk.checked = !chk.checked;
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      } finally {
        chk.disabled = false;
      }
    });
  });

  list.querySelectorAll(".op-recalc-btn").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const opId = btn.dataset.opId;
      btn.disabled = true;
      try {
        if (onRecalcOperationFn) {
          await onRecalcOperationFn(opId, null);
        } else {
          await onSaveProjectFn?.();
        }
      } catch (err) {
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      } finally {
        btn.disabled = false;
      }
    });
  });

  list.querySelectorAll(".op-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedOpId = card.dataset.opId;
      list.querySelectorAll(".op-card").forEach((el) => {
        el.classList.toggle("selected-op", el.dataset.opId === state.selectedOpId);
      });
      card.scrollIntoView({ block: "nearest" });
      updateOperationStatus();
      renderOperationEditor();
      window.dispatchEvent(new CustomEvent("opencam:open-tab", { detail: "opedit" }));
    });
  });

  if (specOps.length && !specOps.some((op) => op.id === state.selectedOpId)) {
    state.selectedOpId = specOps[0].id;
    list.querySelector(`.op-card[data-op-id="${state.selectedOpId}"]`)?.classList.add("selected-op");
  }

  // Обновление нижней строки состояния
  const stPart = document.getElementById("statusPartInfo");
  const stOp = document.getElementById("statusOpInfo");
  const stMetrics = document.getElementById("statusMetrics");
  if (stPart) {
    const pName = translatePartName(state.analysis?.part_name || state.project?.name || "--");
    stPart.textContent = `${t("tree_part")}: ${pName}`;
  }
  function updateOperationStatus() {
    if (!stOp || !setup) return;
    const selOp = specOps.find((o) => o.id === state.selectedOpId) || specOps[0];
    stOp.textContent = `${isRu ? "Операций" : "Ops"}: ${specOps.filter((o) => o.enabled).length}/${specOps.length}${selOp ? ` · ${translateOpName(selOp.name)}` : ""}`;
  }
  updateOperationStatus();
  if (stMetrics && setup) {
    const wcs = setup.wcs?.code || "G54";
    const cyc = activeTp ? `${activeTp.total_time_sec} ${t("unit_sec")}` : "--";
    stMetrics.textContent = `${t("tree_wcs")}: ${wcs} · ${isRu ? "Цикл" : "Cycle"}: ${cyc}`;
  }

  renderSetupConfigPanel();
  renderOperationEditor();
  renderToolTable();
}

export function renderSetupConfigPanel() {
  const box = document.getElementById("setupConfigBox");
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  if (!box || !setup) return;
  const isRu = getLang() !== "en";

  const wcsOpts = ["G54", "G55", "G56", "G57", "G58", "G59"]
    .map((c) => `<option value="${c}" ${setup.wcs.code === c ? "selected" : ""}>${c}</option>`)
    .join("");

  const matOpts = (state.materials || [])
    .map((m) => `<option value="${m.key}" ${setup.stock.material === m.key ? "selected" : ""}>[${m.iso_group}] ${m.gost_grade}</option>`)
    .join("");

  const kindOpts = ["cylinder", "hex_bar", "box"]
    .map((k) => `<option value="${k}" ${setup.stock.kind === k ? "selected" : ""}>${translateStockKind(k)}</option>`)
    .join("");

  const renderStockFields = (kindVal) => {
    const dimsEl = document.getElementById("stockDimsFields");
    if (!dimsEl) return;
    if (kindVal === "box") {
      const stickoutVal = setup.stock.stickout_mm ?? Math.max(5, Math.round((setup.stock.height || 22) * 0.65));
      dimsEl.innerHTML = `
        <div class="form-row"><label>${pt("widthX")}</label><input id="cfgStockW" type="number" step="1" min="1" value="${setup.stock.width || 100}" /></div>
        <div class="form-row"><label>${pt("depthY")}</label><input id="cfgStockD" type="number" step="1" min="1" value="${setup.stock.depth || 80}" /></div>
        <div class="form-row"><label>${pt("heightZ")}</label><input id="cfgStockH" type="number" step="1" min="1" value="${setup.stock.height || 22}" /></div>
        <div class="allow-section-lbl">${isRu ? "Припуски по сторонам (мм)" : "Side allowances (mm)"}</div>
        <div class="allow-grid-3 mono">
          <label>+X<input id="cfgAllowXp" type="number" step="0.5" min="0" value="${setup.stock.allow_x_pos ?? 0}" /></label>
          <label>-X<input id="cfgAllowXn" type="number" step="0.5" min="0" value="${setup.stock.allow_x_neg ?? 0}" /></label>
          <label>+Y<input id="cfgAllowYp" type="number" step="0.5" min="0" value="${setup.stock.allow_y_pos ?? 0}" /></label>
          <label>-Y<input id="cfgAllowYn" type="number" step="0.5" min="0" value="${setup.stock.allow_y_neg ?? 0}" /></label>
          <label>+Z<input id="cfgAllowZp" type="number" step="0.5" min="0" value="${setup.stock.allow_z_top ?? 0}" /></label>
          <label>-Z<input id="cfgAllowZn" type="number" step="0.5" min="0" value="${setup.stock.allow_z_bottom ?? 0}" /></label>
        </div>
        <div class="form-row" style="margin-top:5px"><label>${isRu ? "Вылет над тисками (мм)" : "Vise stickout (mm)"}</label><input id="cfgStickout" type="number" step="1" min="1" value="${stickoutVal}" /></div>
      `;
    } else {
      const stickoutVal = setup.stock.stickout_mm ?? Math.max(10, Math.round(Math.abs(setup.wcs.chuck_z_limit || 45)));
      dimsEl.innerHTML = `
        <div class="form-row"><label>${pt("stockDiam")}</label><input id="cfgStockDiam" type="number" step="0.5" min="1" value="${setup.stock.diameter || 40}" /></div>
        <div class="form-row"><label>${isRu ? "Припуск на радиус (мм)" : "Radial allowance (mm)"}</label><input id="cfgRadialAllow" type="number" step="0.5" min="0" value="${setup.stock.radial_allowance ?? 0}" /></div>
        <div class="form-row"><label>${pt("faceAllow")}</label><input id="cfgFaceAllow" type="number" step="0.2" min="0" value="${setup.stock.face_allowance ?? 1.0}" /></div>
        <div class="form-row"><label>${isRu ? "Вылет из патрона (мм)" : "Chuck stickout (mm)"}</label><input id="cfgStickout" type="number" step="1" min="5" value="${stickoutVal}" /></div>
        <div class="form-row"><label>${pt("chuckZ")}</label><input id="cfgChuckZ" type="number" step="1" value="${setup.wcs.chuck_z_limit}" /></div>
      `;
    }
  };

  const templateNames = {
    turning_threaded_fitting: "Штуцер с резьбой и шестигранником",
    mill_deep_pocket_hsm: "Глубокий карман с чистовым контуром",
    millturn_baxis_port: "Наклонное отверстие по оси B",
  };
  const tplOpts = (state.templates || [])
    .map(
      (tpl) =>
        `<option value="${escAttr(tpl.id)}">${escAttr(isRu ? templateNames[tpl.id] || tpl.name : tpl.name)} (${(tpl.operations || []).length} ${isRu ? "оп." : "ops"})</option>`
    )
    .join("");

  const renderNestSvg = (nr) => {
    if (!nr || !nr.placements?.length) return "";
    const sw = Math.max(10, Number(nr.sheet_width_mm || 400));
    const sd = Math.max(10, Number(nr.sheet_depth_mm || 300));
    const pad = 12;
    const vbW = 300;
    const vbH = 140;
    const sc = Math.min((vbW - 2 * pad) / sw, (vbH - 2 * pad) / sd);
    const ox = (vbW - sw * sc) * 0.5;
    const oy = (vbH - sd * sc) * 0.5;
    const rects = nr.placements
      .map((p) => {
        const rx = ox + Number(p.origin_x_mm) * sc;
        const ry = oy + (sd - Number(p.origin_y_mm) - Number(p.depth_mm)) * sc;
        const rw = Math.max(4, Number(p.width_mm) * sc);
        const rh = Math.max(4, Number(p.depth_mm) * sc);
        const lbl = `${p.index}:${p.wcs_code}`;
        return `
          <rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}"
            fill="#e2ecf6" stroke="#1b5e9f" stroke-width="1.2" rx="1" />
          <text x="${(rx + rw * 0.5).toFixed(1)}" y="${(ry + rh * 0.5 + 3).toFixed(1)}"
            text-anchor="middle" fill="var(--text)" font-size="8.5" font-family="monospace">${escAttr(lbl)}</text>`;
      })
      .join("");
    return `
      <svg class="nest-svg" viewBox="0 0 ${vbW} ${vbH}" role="img" aria-label="Схема раскроя на плите">
        <rect x="${ox.toFixed(1)}" y="${oy.toFixed(1)}" width="${(sw * sc).toFixed(1)}" height="${(sd * sc).toFixed(1)}"
          fill="#f8fafc" stroke="var(--muted)" stroke-dasharray="3 2" stroke-width="1" />
        ${rects}
      </svg>`;
  };

  const renderNestSummaryHtml = (nr) => {
    if (!nr) return `<div style="color:var(--muted);font-size:10.5px;margin-top:4px">${pt("nestHint")}</div>`;
    const vOk = Boolean(nr.verification?.valid);
    const bpOk = nr.backplot_valid !== false;
    return `
      ${renderNestSvg(nr)}
      <div class="mono" style="font-size:11px">
        <div>${isRu ? "Размещено" : "Placed"}: <strong>${nr.placed_parts}/${nr.requested_parts}</strong> | ${isRu ? "КИМ" : "Sheet util"}: <strong>${Number(nr.utilization_pct).toFixed(1)}%</strong></div>
        <div>${isRu ? "Смен инстр." : "Tool changes"}: <strong>${nr.tool_changes_actual}</strong> (${isRu ? "экономия" : "saved"} <span class="ok-tag">${nr.tool_changes_saved}</span>, ${Number(nr.estimated_time_saved_sec).toFixed(0)}${t("unit_sec")})</div>
        <div>${isRu ? "Проверка" : "Verify"}: <span class="${vOk ? "ok-tag" : "err-tag"}">${vOk ? "OK" : "ОШИБКА"}</span> | ${isRu ? "Контроль УП" : "Backplot"}: <span class="${bpOk ? "ok-tag" : "err-tag"}">${bpOk ? "OK" : "ОШИБКА"}</span></div>
      </div>
      <button id="btnLoadNestedGCode" type="button" class="mini-btn" style="width:100%;margin-top:6px">${pt("loadNestedNc")}</button>
    `;
  };

  const activeMach = (state.machines || []).find((m) => m.key === state.project?.machine_key);
  const machTitle = activeMach
    ? (isRu ? document.getElementById("machineSelect")?.selectedOptions?.[0]?.textContent || activeMach.name : activeMach.name || activeMach.key)
    : (state.project?.machine_key || "—");
  const machCardHtml = `<div class="stat-card" id="machineInfoCard">
        <div style="font-weight:700;margin-bottom:3px">${escAttr(isRu ? "Станок ЧПУ" : "CNC Machine")}: ${escAttr(machTitle)}</div>
        ${activeMach ? `<div class="mono" style="font-size:10px;color:var(--muted);margin-bottom:6px">
          ${isRu ? "Шпиндель" : "Spindle"}: ${activeMach.spindle_max_rpm || "--"} ${isRu ? "об/мин" : "RPM"} · ${activeMach.spindle_power_kw || "--"} ${isRu ? "кВт" : "kW"}
          · ${isRu ? "Каналов" : "Ch"}: ${activeMach.channels || 1}
        </div>` : ""}
        <div class="mach-twin-actions">
          <button id="btnToggleMachineCatalog" type="button" class="mini-btn" aria-expanded="false">${isRu ? "Каталог 500+ станков" : "500+ Machine Catalog"}</button>
          <button id="btnToggleStepMachineImport" type="button" class="mini-btn" aria-expanded="false">${isRu ? "Импорт STEP станка" : "Import STEP Machine"}</button>
        </div>
        <div id="machineCatalogPanel" class="mach-subpanel" style="display:none">
          <div class="mach-cat-filters">
            <input id="machCatQuery" type="text" placeholder="${isRu ? "Поиск: Haas, DMU, СТАН, 16А20, Citizen..." : "Search: Haas, DMU, Mazak, Citizen..."}" />
            <div class="mach-cat-selects">
              <select id="machCatBrand"><option value="">${isRu ? "Все бренды" : "All brands"}</option></select>
              <select id="machCatKind">
                <option value="">${isRu ? "Все типы" : "All kinds"}</option>
                <option value="mill_3axis">${isRu ? "3-осевой фрезерный" : "3-Axis Mill"}</option>
                <option value="mill_5axis">${isRu ? "5-осевой центр" : "5-Axis Mill"}</option>
                <option value="mill_turn">${isRu ? "Токарно-фрезерный" : "Mill-Turn"}</option>
                <option value="lathe">${isRu ? "Токарный 2 оси" : "2-Axis Lathe"}</option>
                <option value="mill_turn_multichannel">${isRu ? "2-канальный / автомат" : "Multi-Channel / Swiss"}</option>
              </select>
            </div>
          </div>
          <div id="machCatCount" class="mach-cat-meta mono">${isRu ? "Загрузка каталога..." : "Loading catalog..."}</div>
          <div id="machCatList" class="mach-cat-list"></div>
        </div>
        <div id="stepMachineImportPanel" class="mach-subpanel" style="display:none">
          <div class="mach-step-grid">
            <label class="mach-step-lbl">${isRu ? "Файл STEP-сборки станка" : "Machine STEP assembly"}
              <input id="stepMachineFile" type="file" accept=".step,.stp" />
            </label>
            <label class="mach-step-lbl">${isRu ? "Название цифрового двойника" : "Digital twin name"}
              <input id="stepMachineName" type="text" placeholder="${isRu ? "Мой станок ЧПУ (STEP)" : "Custom STEP Machine"}" />
            </label>
            <div class="mach-cat-selects">
              <select id="stepMachineKind">
                <option value="mill_3axis">${isRu ? "3-осевой фрезерный" : "3-Axis Mill"}</option>
                <option value="mill_5axis">${isRu ? "5-осевой центр" : "5-Axis Mill"}</option>
                <option value="mill_turn">${isRu ? "Токарно-фрезерный" : "Mill-Turn"}</option>
                <option value="lathe">${isRu ? "Токарный" : "Lathe"}</option>
              </select>
              <select id="stepMachinePost">
                <option value="fanuc">Fanuc</option>
                <option value="baltsystem">${isRu ? "Балт-Систем" : "BaltSystem"}</option>
                <option value="sinumerik">Sinumerik</option>
                <option value="haas">HAAS</option>
                <option value="heidenhain">Heidenhain</option>
                <option value="mazak">Mazak</option>
                <option value="okuma">Okuma</option>
              </select>
            </div>
            <button id="btnUploadStepMachine" type="button" class="btn btn-primary" style="width:100%">${isRu ? "Импортировать 3D STEP-сборку" : "Import 3D STEP Assembly"}</button>
            <div id="stepMachineStatus" class="mach-cat-meta mono"></div>
          </div>
        </div>
      </div>`;

  box.innerHTML = `
    ${machCardHtml}
    <div class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">${pt("wcsMatTitle")}</div>
      <div class="form-row"><label>${pt("workOffset")}</label><select id="cfgWcs">${wcsOpts}</select></div>
      <div class="form-row"><label>${pt("materialLabel")}</label><select id="cfgMat">${matOpts}</select></div>
    </div>
    <div class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">${pt("stockFixTitle")}</div>
      <div class="form-row"><label>${pt("stockKind")}</label><select id="cfgStockKind">${kindOpts}</select></div>
      <div id="stockDimsFields"></div>
    </div>
    <div id="wcsDatumCard" class="stat-card">
      <div style="font-weight:700;margin-bottom:5px">${isRu ? `Ноль детали (${setup.wcs.code || "G54"}) в 3D` : `Work Zero (${setup.wcs.code || "G54"}) in 3D`}</div>
      <div class="datum-xyz-row mono">
        <label>X<input id="cfgDatumX" type="number" step="0.5" value="${setup.wcs.datum_x ?? 0}" /></label>
        <label>Y<input id="cfgDatumY" type="number" step="0.5" value="${setup.wcs.datum_y ?? 0}" /></label>
        <label>Z<input id="cfgDatumZ" type="number" step="0.5" value="${setup.wcs.datum_z ?? 0}" /></label>
      </div>
      <div class="datum-presets">
        <button id="btnDatumTopCenter" type="button" class="mini-btn" data-datum-preset="part_top_center">${isRu ? "Центр верха" : "Top center"}</button>
        <button id="btnDatumBotCenter" type="button" class="mini-btn" data-datum-preset="part_bottom_center">${isRu ? "Центр низа" : "Bottom center"}</button>
        <button id="btnDatumCorner" type="button" class="mini-btn" data-datum-preset="stock_corner">${isRu ? "Угол заготовки" : "Stock corner"}</button>
        <button id="btnDatumPickedFace" type="button" class="mini-btn" data-datum-preset="picked_face">${isRu ? "По выбранной грани" : "From picked face"}</button>
      </div>
    </div>
    <button id="btnApplySetup" class="btn btn-accent" style="width:100%;margin-bottom:8px">${pt("applySetup")}</button>

    <div id="templatesCard" class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">${pt("templatesTitle")}</div>
      <div class="form-row">
        <select id="tplSelect" style="width:100%">${tplOpts || `<option value="">${pt("noTemplates")}</option>`}</select>
      </div>
      <div class="form-row" style="margin-bottom:6px">
        <label title="${isRu ? "Адаптировать уровни Z, контуры карманов, отверстия и диаметры точения под распознанную геометрию детали" : "Adapt template Z-levels, pocket boundaries, hole patterns, and turning diameters to loaded part AFR"}"><input id="chkTplAdaptGeom" type="checkbox" ${state.tplAdaptGeometry !== false ? "checked" : ""} style="margin-right:4px" />${pt("adaptGeom")}</label>
      </div>
      <div class="tpl-actions">
        <button id="btnApplyTemplate" type="button" class="btn btn-primary">${pt("applyTemplate")}</button>
        <button id="btnDeleteTemplate" type="button" class="mini-btn" title="${pt("deleteTemplate")}">${pt("deleteTemplate")}</button>
      </div>
      <div class="form-row" style="margin-top:8px;margin-bottom:0">
        <input id="tplNameInput" type="text" placeholder="${pt("newTplPlaceholder")}" style="width:100%" />
        <button id="btnSaveTemplate" type="button" class="mini-btn" style="white-space:nowrap">${pt("saveTemplate")}</button>
      </div>
    </div>

    <div id="nestingCard" class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">${pt("nestingTitle")}</div>
      <div class="nest-grid-2">
        <label class="mono">${pt("nestParts")}<input id="nestCount" type="number" min="1" max="64" value="${Number(state.nestCfg?.part_count || 4)}" /></label>
        <label class="mono">${pt("nestClearance")}<input id="nestClearance" type="number" min="0" max="200" step="1" value="${Number(state.nestCfg?.clearance_mm ?? 12)}" /></label>
        <label class="mono">${pt("nestSheetW")}<input id="nestSheetW" type="number" min="20" max="5000" step="10" value="${Number(state.nestCfg?.sheet_width_mm || 400)}" /></label>
        <label class="mono">${pt("nestSheetD")}<input id="nestSheetD" type="number" min="20" max="5000" step="10" value="${Number(state.nestCfg?.sheet_depth_mm || 300)}" /></label>
        <label class="mono">${pt("nestLayout")}
          <select id="nestLayout">
            <option value="grid" ${state.nestCfg?.layout_mode === "grid" ? "selected" : ""}>${pt("nestGrid")}</option>
            <option value="compact_2d" ${state.nestCfg?.layout_mode === "compact_2d" ? "selected" : ""}>${pt("nestCompact")}</option>
          </select>
        </label>
        <label class="mono">${pt("nestWcsMode")}
          <select id="nestOutputMode">
            <option value="multi_wcs" ${state.nestCfg?.output_mode !== "single_wcs" ? "selected" : ""}>${pt("nestMultiWcs")}</option>
            <option value="single_wcs" ${state.nestCfg?.output_mode === "single_wcs" ? "selected" : ""}>${pt("nestSingleWcs")}</option>
          </select>
        </label>
      </div>
      <div class="form-row" style="margin-bottom:6px">
        <label><input id="nestConsolidate" type="checkbox" ${state.nestCfg?.consolidate_tools !== false ? "checked" : ""} style="margin-right:4px" />${pt("nestConsolidate")}</label>
        <button id="btnRunNesting" type="button" class="btn btn-primary">${pt("runNesting")}</button>
      </div>
      <div id="nestResultBox">${renderNestSummaryHtml(state.nestingResult)}</div>
    </div>
  `;

  renderStockFields(setup.stock.kind);
  document.getElementById("cfgStockKind").addEventListener("change", (e) => {
    renderStockFields(e.target.value);
  });

  document.getElementById("btnApplySetup").addEventListener("click", async () => {
    let pushed = false;
    try {
      onBeforeMutateFn?.(isRu ? "Изменение параметров установа" : "Update setup configuration");
      pushed = true;
      const selectedKind = document.getElementById("cfgStockKind").value;
      const body = {
        wcs_code: document.getElementById("cfgWcs").value,
        material: document.getElementById("cfgMat").value,
        stock_kind: selectedKind,
        datum_x: Number(document.getElementById("cfgDatumX")?.value ?? 0),
        datum_y: Number(document.getElementById("cfgDatumY")?.value ?? 0),
        datum_z: Number(document.getElementById("cfgDatumZ")?.value ?? 0),
        datum_preset: "custom",
      };
      const stickEl = document.getElementById("cfgStickout");
      const stickVal = stickEl ? Number(stickEl.value) : NaN;
      if (Number.isFinite(stickVal) && stickVal > 0) {
        body.stickout_mm = stickVal;
      }
      if (selectedKind === "box") {
        const axp = Number(document.getElementById("cfgAllowXp")?.value ?? 0);
        const axn = Number(document.getElementById("cfgAllowXn")?.value ?? 0);
        const ayp = Number(document.getElementById("cfgAllowYp")?.value ?? 0);
        const ayn = Number(document.getElementById("cfgAllowYn")?.value ?? 0);
        const azp = Number(document.getElementById("cfgAllowZp")?.value ?? 0);
        const azn = Number(document.getElementById("cfgAllowZn")?.value ?? 0);
        const allowChanged =
          axp !== (setup.stock.allow_x_pos ?? 0) ||
          axn !== (setup.stock.allow_x_neg ?? 0) ||
          ayp !== (setup.stock.allow_y_pos ?? 0) ||
          ayn !== (setup.stock.allow_y_neg ?? 0) ||
          azp !== (setup.stock.allow_z_top ?? 0) ||
          azn !== (setup.stock.allow_z_bottom ?? 0);
        body.allow_x_pos = axp;
        body.allow_x_neg = axn;
        body.allow_y_pos = ayp;
        body.allow_y_neg = ayn;
        body.allow_z_top = azp;
        body.allow_z_bottom = azn;
        if (!allowChanged) {
          body.stock_width = Number(document.getElementById("cfgStockW").value);
          body.stock_depth = Number(document.getElementById("cfgStockD").value);
          body.stock_height = Number(document.getElementById("cfgStockH").value);
        }
      } else {
        const radAllow = Number(document.getElementById("cfgRadialAllow")?.value ?? 0);
        const radChanged = radAllow !== (setup.stock.radial_allowance ?? 0);
        body.radial_allowance = radAllow;
        if (!radChanged) {
          body.stock_diameter = Number(document.getElementById("cfgStockDiam").value);
        }
        body.face_allowance = Number(document.getElementById("cfgFaceAllow").value);
        const chuckEl = document.getElementById("cfgChuckZ");
        const chuckVal = chuckEl ? Number(chuckEl.value) : NaN;
        const stickChanged = Number.isFinite(stickVal) && stickVal !== (setup.stock.stickout_mm ?? Math.round(Math.abs(setup.wcs.chuck_z_limit || 45)));
        if (!stickChanged && Number.isFinite(chuckVal)) {
          body.chuck_z_limit = chuckVal;
        }
      }
      const res = await apiJson(`/api/projects/${state.projectId}/setups/${state.activeSetupId}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      state.project = res.project;
      state.nestingResult = null;
      await onSelectSetupFn?.(state.activeSetupId);
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: isRu ? "Параметры заготовки и нуля G54 обновлены" : "Stock & G54 datum updated" }));
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(false);
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  box.querySelectorAll("[data-datum-preset]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const preset = btn.dataset.datumPreset;
      if (preset === "picked_face" && state.selectedFaceId == null) {
        window.dispatchEvent(
          new CustomEvent("opencam:toast", {
            detail: isRu ? "Сначала кликните грань B-Rep в 3D-вьюпорте" : "Pick a B-Rep face in the 3D viewport first",
          })
        );
        return;
      }
      let pushed = false;
      try {
        onBeforeMutateFn?.(isRu ? `Перенос нуля ${setup.wcs.code || "G54"}` : "Relocate WCS datum");
        pushed = true;
        const payload = { datum_preset: preset };
        if (preset === "picked_face") payload.datum_face_id = Number(state.selectedFaceId);
        const res = await apiJson(`/api/projects/${state.projectId}/setups/${state.activeSetupId}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        state.project = res.project;
        state.nestingResult = null;
        await onSelectSetupFn?.(state.activeSetupId);
        const updatedSetup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
        const w = updatedSetup?.wcs || {};
        window.dispatchEvent(
          new CustomEvent("opencam:toast", {
            detail: isRu
              ? `Ноль ${w.code || "G54"} перенесён: X${Number(w.datum_x || 0).toFixed(2)} Y${Number(w.datum_y || 0).toFixed(2)} Z${Number(w.datum_z || 0).toFixed(2)}`
              : `WCS ${w.code || "G54"} moved to X${w.datum_x || 0} Y${w.datum_y || 0} Z${w.datum_z || 0}`,
          })
        );
      } catch (err) {
        if (pushed) onRollbackMutateFn?.(false);
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      }
    });
  });

  const _ensureMachineSelectOption = (prof) => {
    const sel = document.getElementById("machineSelect");
    if (!sel || !prof?.key) return;
    let opt = Array.from(sel.options).find((o) => o.value === prof.key);
    if (!opt) {
      let grp = sel.querySelector('optgroup[data-catalog-group="1"]');
      if (!grp) {
        grp = document.createElement("optgroup");
        grp.label = isRu ? "Каталог / STEP-двойники" : "Catalog / STEP Twins";
        grp.setAttribute("data-catalog-group", "1");
        sel.appendChild(grp);
      }
      opt = document.createElement("option");
      opt.value = prof.key;
      opt.textContent = prof.name || prof.key;
      grp.appendChild(opt);
    }
    if (!state.machines.some((m) => m.key === prof.key)) {
      state.machines.push(prof);
    }
    sel.value = prof.key;
  };

  const loadMachineCatalog = async () => {
    const q = (document.getElementById("machCatQuery")?.value || "").trim();
    const brand = document.getElementById("machCatBrand")?.value || "";
    const kind = document.getElementById("machCatKind")?.value || "";
    const countEl = document.getElementById("machCatCount");
    const listEl = document.getElementById("machCatList");
    const brandEl = document.getElementById("machCatBrand");
    if (!listEl) return;
    try {
      const qs = new URLSearchParams({ limit: "30", offset: "0" });
      if (q) qs.set("query", q);
      if (brand) qs.set("brand", brand);
      if (kind) qs.set("kind", kind);
      const data = await apiJson(`/api/machines/catalog?${qs.toString()}`);
      if (brandEl && brandEl.options.length <= 1 && Array.isArray(data.brands)) {
        for (const b of data.brands) {
          const o = document.createElement("option");
          o.value = b;
          o.textContent = b;
          brandEl.appendChild(o);
        }
        brandEl.value = brand;
      }
      if (countEl) {
        countEl.textContent = isRu
          ? `Найдено ${data.filtered} из ${data.total} цифровых двойников (показано ${data.items.length})`
          : `Matched ${data.filtered} of ${data.total} digital twins (showing ${data.items.length})`;
      }
      const kindLabels = {
        mill_3axis: isRu ? "3-ось" : "3-Ax",
        mill_5axis: isRu ? "5-ось" : "5-Ax",
        mill_turn: isRu ? "Ток.-фрез." : "Mill-Turn",
        lathe: isRu ? "Ток. 2о" : "Lathe",
        mill_turn_multichannel: isRu ? "2-кан." : "Multi-Ch",
      };
      listEl.innerHTML = (data.items || [])
        .map(
          (item) => `
          <div class="mach-cat-item">
            <div class="mach-cat-item-info">
              <div class="mach-cat-item-name">${escAttr(item.name)}</div>
              <div class="mach-cat-item-sub mono">${escAttr(kindLabels[item.kind] || item.kind)} · X${Math.round(item.x_travel_mm)}×Z${Math.round(item.z_travel_mm)} · ${item.spindle_max_rpm} об/мин · ${escAttr(item.default_postprocessor)}</div>
            </div>
            <button type="button" class="mini-btn" data-activate-catalog="${escAttr(item.key)}">${isRu ? "Выбрать" : "Select"}</button>
          </div>`
        )
        .join("") || `<div class="mach-cat-meta">${isRu ? "Ничего не найдено" : "No machines found"}</div>`;

      listEl.querySelectorAll("[data-activate-catalog]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const mkey = btn.getAttribute("data-activate-catalog");
          if (!mkey) return;
          try {
            const act = await apiJson(`/api/machines/catalog/${encodeURIComponent(mkey)}/activate`, { method: "POST" });
            _ensureMachineSelectOption(act.profile);
            if (act.kinematic_tree) buildMachineTreeVisual(act.kinematic_tree);
            const postSel = document.getElementById("postSelect");
            if (postSel && act.profile?.default_postprocessor) {
              const hasPost = Array.from(postSel.options).some((o) => o.value === act.profile.default_postprocessor);
              if (hasPost) postSel.value = act.profile.default_postprocessor;
            }
            document.getElementById("machineSelect")?.dispatchEvent(new Event("change"));
            window.dispatchEvent(
              new CustomEvent("opencam:toast", {
                detail: `${isRu ? "Активирован цифровой двойник" : "Activated digital twin"}: ${act.profile?.name || mkey}`,
              })
            );
          } catch (err) {
            window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
          }
        });
      });
    } catch (err) {
      if (countEl) countEl.textContent = err?.message || String(err);
    }
  };

  document.getElementById("btnToggleMachineCatalog")?.addEventListener("click", (e) => {
    const panel = document.getElementById("machineCatalogPanel");
    const stepPanel = document.getElementById("stepMachineImportPanel");
    if (!panel) return;
    const open = panel.style.display === "none";
    panel.style.display = open ? "block" : "none";
    if (stepPanel && open) stepPanel.style.display = "none";
    e.currentTarget.setAttribute("aria-expanded", String(open));
    if (open) loadMachineCatalog();
  });

  document.getElementById("btnToggleStepMachineImport")?.addEventListener("click", (e) => {
    const panel = document.getElementById("stepMachineImportPanel");
    const catPanel = document.getElementById("machineCatalogPanel");
    if (!panel) return;
    const open = panel.style.display === "none";
    panel.style.display = open ? "block" : "none";
    if (catPanel && open) catPanel.style.display = "none";
    e.currentTarget.setAttribute("aria-expanded", String(open));
  });

  let _machCatDebounce = null;
  document.getElementById("machCatQuery")?.addEventListener("input", () => {
    clearTimeout(_machCatDebounce);
    _machCatDebounce = setTimeout(loadMachineCatalog, 160);
  });
  document.getElementById("machCatBrand")?.addEventListener("change", loadMachineCatalog);
  document.getElementById("machCatKind")?.addEventListener("change", loadMachineCatalog);

  document.getElementById("btnUploadStepMachine")?.addEventListener("click", async () => {
    const fileInput = document.getElementById("stepMachineFile");
    const statusEl = document.getElementById("stepMachineStatus");
    const file = fileInput?.files?.[0];
    if (!file) {
      if (statusEl) statusEl.textContent = isRu ? "Выберите .step/.stp файл сборки станка" : "Select a .step/.stp file first";
      return;
    }
    try {
      if (statusEl) statusEl.textContent = isRu ? "Импорт STEP-сборки и построение BVH..." : "Importing STEP assembly & building BVH...";
      const fd = new FormData();
      fd.append("file", file);
      const customName = (document.getElementById("stepMachineName")?.value || "").trim();
      if (customName) fd.append("machine_name", customName);
      fd.append("kind", document.getElementById("stepMachineKind")?.value || "mill_3axis");
      fd.append("default_postprocessor", document.getElementById("stepMachinePost")?.value || "fanuc");
      const resp = await fetch("/api/machines/builder/import-step", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      _ensureMachineSelectOption(data.profile);
      if (data.kinematic_tree) buildMachineTreeVisual(data.kinematic_tree);
      const rolesTxt = (data.nodes_summary || []).map((n) => `${n.name}(${n.role})`).join(", ");
      if (statusEl) {
        statusEl.textContent = isRu
          ? `Загружено тел: ${data.solid_count} [${rolesTxt}]`
          : `Imported ${data.solid_count} solids [${rolesTxt}]`;
      }
      window.dispatchEvent(
        new CustomEvent("opencam:toast", {
          detail: `${isRu ? "STEP-сборка станка загружена" : "STEP machine imported"}: ${data.profile?.name} (${isRu ? "узлов" : "nodes"}: ${data.solid_count})`,
        })
      );
    } catch (err) {
      if (statusEl) statusEl.textContent = err?.message || String(err);
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("btnSaveTemplate")?.addEventListener("click", async () => {
    if (!state.projectId) return;
    const nameEl = document.getElementById("tplNameInput");
    const name = (nameEl?.value || "").trim() || `${translatePartName(state.project?.name || "Цеховой")} — шаблон`;
    try {
      const res = await apiJson("/api/libraries/templates", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_id: state.projectId,
          setup_id: state.activeSetupId,
          name,
        }),
      });
      state.templates = res.templates || state.templates;
      renderSetupConfigPanel();
      const sel = document.getElementById("tplSelect");
      if (sel && res.template?.id) sel.value = res.template.id;
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: `${isRu ? "Сохранён шаблон" : "Saved template"} «${res.template?.name || name}»` }));
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("chkTplAdaptGeom")?.addEventListener("change", (e) => {
    state.tplAdaptGeometry = Boolean(e.target.checked);
  });

  document.getElementById("btnApplyTemplate")?.addEventListener("click", async () => {
    if (!state.projectId) return;
    const tplId = document.getElementById("tplSelect")?.value;
    if (!tplId) return;
    const adaptGeometry = Boolean(document.getElementById("chkTplAdaptGeom")?.checked ?? true);
    state.tplAdaptGeometry = adaptGeometry;
    let pushed = false;
    try {
      onBeforeMutateFn?.(`${isRu ? "Применение шаблона" : "Apply template"} ${tplId}`);
      pushed = true;
      const res = await apiJson(`/api/projects/${state.projectId}/apply-template/${encodeURIComponent(tplId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          setup_id: state.activeSetupId,
          replace_operations: true,
          adapt_geometry: adaptGeometry,
        }),
      });
      state.project = res.project;
      state.selectedOpId = null;
      state.nestingResult = null;
      await onSelectSetupFn?.(state.activeSetupId);
      const warnSuffix =
        Array.isArray(res.warnings) && res.warnings.length > 0
          ? ` | ${isRu ? "Предупреждений" : "Warnings"} (${res.warnings.length}): ${res.warnings[0]}`
          : "";
      window.dispatchEvent(
        new CustomEvent("opencam:toast", {
          detail: `${isRu ? "Применён шаблон" : "Applied"} «${res.template_name}» (${res.operations_applied} ${isRu ? "оп." : "ops"})${warnSuffix}`,
        })
      );
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(false);
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("btnDeleteTemplate")?.addEventListener("click", async () => {
    const tplId = document.getElementById("tplSelect")?.value;
    if (!tplId) return;
    try {
      const updated = await apiJson(`/api/libraries/templates/${encodeURIComponent(tplId)}`, {
        method: "DELETE",
      });
      state.templates = updated || [];
      renderSetupConfigPanel();
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: `${isRu ? "Удалён шаблон" : "Deleted template"} «${tplId}»` }));
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  const bindLoadNested = () => {
    document.getElementById("btnLoadNestedGCode")?.addEventListener("click", () => {
      if (state.nestingResult && onLoadNestedGCodeFn) {
        onLoadNestedGCodeFn(state.nestingResult);
      }
    });
  };
  bindLoadNested();

  document.getElementById("btnRunNesting")?.addEventListener("click", async () => {
    if (!state.projectId) return;
    const btn = document.getElementById("btnRunNesting");
    btn.disabled = true;
    btn.textContent = pt("nestingBusy");
    try {
      const cfg = {
        setup_id: state.activeSetupId,
        base_wcs: setup.wcs_code || "G54",
        part_count: Math.max(1, Math.round(Number(document.getElementById("nestCount")?.value || 4))),
        sheet_width_mm: Math.max(20, Number(document.getElementById("nestSheetW")?.value || 400)),
        sheet_depth_mm: Math.max(20, Number(document.getElementById("nestSheetD")?.value || 300)),
        clearance_mm: Math.max(0, Number(document.getElementById("nestClearance")?.value || 12)),
        layout_mode: document.getElementById("nestLayout")?.value || "grid",
        output_mode: document.getElementById("nestOutputMode")?.value || "multi_wcs",
        consolidate_tools: Boolean(document.getElementById("nestConsolidate")?.checked),
        postprocessor: document.getElementById("postSelect")?.value || undefined,
      };
      state.nestCfg = { ...cfg };
      const nr = await apiJson(`/api/projects/${state.projectId}/nest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg),
      });
      state.nestingResult = nr;
      const resEl = document.getElementById("nestResultBox");
      if (resEl) {
        resEl.innerHTML = renderNestSummaryHtml(nr);
        bindLoadNested();
      }
      window.dispatchEvent(
        new CustomEvent("opencam:toast", {
          detail: `${isRu ? "Раскроено деталей" : "Nested"}: ${nr.placed_parts} (${isRu ? "КИМ" : "util"} ${nr.utilization_pct}%, ${isRu ? "экономия смен" : "saved TC"}: ${nr.tool_changes_saved})`,
        })
      );
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    } finally {
      btn.disabled = false;
      btn.textContent = pt("runNesting");
    }
  });
}

export async function renderOperationEditor() {
  const box = document.getElementById("opEditorBox");
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  const op = setup?.operations?.find((o) => o.id === state.selectedOpId);
  if (!op || !box) return;
  const isRu = getLang() !== "en";

  const toolOpts = (state.project.tools || [])
    .map((tl) => `<option value="${tl.id}" ${tl.id === op.tool_id ? "selected" : ""}>T${String(tl.number).padStart(2, "0")} · ${escAttr(translateToolName(tl.name))}</option>`)
    .join("");

  const leadKeys = new Set([
    "entry_mode",
    "lead_in_type",
    "lead_out_type",
    "lead_in_radius_mm",
    "lead_out_radius_mm",
    "ramp_angle_deg",
    "helix_radius_mm",
    "helix_pitch_mm",
    "entry_x",
    "entry_y",
  ]);
  const editableKeys = Object.entries(op.params || {}).filter(
    ([k, v]) => !leadKeys.has(k) && (typeof v === "number" || typeof v === "string" || typeof v === "boolean")
  );
  const p = op.params || {};
  const entryMode = p.entry_mode || "plunge";
  const leadInType = p.lead_in_type || "none";
  const leadOutType = p.lead_out_type || "none";

  const paramRows = editableKeys
    .map(([k, v]) => {
      const lbl = escAttr(translateParamKey(k));
      if (typeof v === "boolean") {
        return `<div class="form-row"><label title="${escAttr(k)}">${lbl}</label><input type="checkbox" data-param="${escAttr(k)}" data-type="bool" ${v ? "checked" : ""} /></div>`;
      }
      const itype = typeof v === "number" ? "number" : "text";
      return `<div class="form-row"><label title="${escAttr(k)}">${lbl}</label><input type="${itype}" step="any" data-param="${escAttr(k)}" data-type="${itype}" value="${escAttr(v)}" /></div>`;
    })
    .join("");

  const restSourceRow = op.kind === "mill_rest_machining"
    ? (() => {
        const priorOps = (setup.operations || []).filter((o) => o.id !== op.id && o.kind.startsWith("mill_") && o.kind !== "mill_rest_machining");
        const srcOpts = `<option value="">${isRu ? "— по диаметру ниже —" : "— manual diameter —"}</option>` +
          priorOps.map((po) => {
            const ptObj = (state.project.tools || []).find((tl) => tl.id === po.tool_id);
            const dStr = ptObj ? `Ø${ptObj.diameter}` : "";
            return `<option value="${escAttr(po.id)}" ${p.source_op_id === po.id ? "selected" : ""}>${escAttr(translateOpName(po.name))} (${dStr})</option>`;
          }).join("");
        return `<div class="form-row"><label>${isRu ? "Источник (Rest)" : "Rest Source Op"}</label><select id="edRestSourceOp">${srcOpts}</select></div>`;
      })()
    : "";

  box.innerHTML = `
    <div class="stat-card">
      <div class="form-row"><label>${pt("opName")}</label><input id="edOpName" type="text" value="${escAttr(translateOpName(op.name))}" /></div>
      <div class="form-row"><label>${pt("opKind")}</label><span class="mono">${escAttr(translateOpKind(op.kind))}</span></div>
      <div class="form-row"><label for="edOpEnabled">${pt("opEnabled")}</label><input id="edOpEnabled" type="checkbox" ${op.enabled ? "checked" : ""} /></div>
      <div class="form-row"><label>${pt("opTool")}</label><select id="edOpTool">${toolOpts}</select></div>
      ${restSourceRow}
      <div class="op-quick-actions">
        <button id="btnOpClone" type="button" class="mini-btn">${isRu ? "Клонировать" : "Clone"}</button>
        <button id="btnOpAddRest" type="button" class="mini-btn" title="${isRu ? "Добавить доработку остаточного материала (Rest Machining)" : "Add Rest Machining"}">${isRu ? "+ Доработка" : "+ Rest"}</button>
        <button id="btnOpDelete" type="button" class="mini-btn">${isRu ? "Удалить" : "Delete"}</button>
      </div>
    </div>
    <div id="powerMeterCard" class="stat-card mono" style="font-size:11px">${pt("calcPower")}</div>
    <div class="stat-card" id="leadInOutCard">
      <div style="font-weight:700;margin-bottom:6px">${pt("leadTitle")}</div>
      <div class="form-row"><label>${pt("entryMode")}</label>
        <select id="edEntryMode">
          <option value="plunge" ${entryMode === "plunge" ? "selected" : ""}>${pt("entryPlunge")}</option>
          <option value="ramp" ${entryMode === "ramp" ? "selected" : ""}>${pt("entryRamp")}</option>
          <option value="helix" ${entryMode === "helix" ? "selected" : ""}>${pt("entryHelix")}</option>
          <option value="tangent_arc" ${entryMode === "tangent_arc" ? "selected" : ""}>${pt("entryArc")}</option>
        </select>
      </div>
      <div class="form-row"><label>${pt("leadIn")}</label>
        <select id="edLeadIn">
          <option value="none" ${leadInType === "none" ? "selected" : ""}>${pt("leadNone")}</option>
          <option value="tangent_arc" ${leadInType === "tangent_arc" ? "selected" : ""}>${pt("leadArc")}</option>
          <option value="linear" ${leadInType === "linear" ? "selected" : ""}>${pt("leadLinear")}</option>
          <option value="helical" ${leadInType === "helical" ? "selected" : ""}>${pt("leadHelical")}</option>
        </select>
      </div>
      <div class="form-row"><label>${pt("leadInR")}</label><input id="edLeadInR" type="number" step="0.2" min="0.2" value="${p.lead_in_radius_mm ?? 3.0}" /></div>
      <div class="form-row"><label>${pt("leadOut")}</label>
        <select id="edLeadOut">
          <option value="none" ${leadOutType === "none" ? "selected" : ""}>${pt("leadNone")}</option>
          <option value="tangent_arc" ${leadOutType === "tangent_arc" ? "selected" : ""}>${pt("leadArc")}</option>
          <option value="linear" ${leadOutType === "linear" ? "selected" : ""}>${pt("leadLinear")}</option>
        </select>
      </div>
      <div class="form-row"><label>${pt("leadOutR")}</label><input id="edLeadOutR" type="number" step="0.2" min="0.2" value="${p.lead_out_radius_mm ?? 3.0}" /></div>
      <div class="form-row"><label>${pt("rampAngle")}</label><input id="edRampDeg" type="number" step="0.5" min="0.5" max="30" value="${p.ramp_angle_deg ?? 3.0}" /></div>
      <div class="form-row"><label>${pt("helixRP")}</label>
        <span class="mono" style="display:flex;gap:4px">
          <input id="edHelixR" type="number" step="0.2" min="0.2" value="${p.helix_radius_mm ?? 2.0}" style="width:58px" />
          <input id="edHelixPitch" type="number" step="0.2" min="0.1" value="${p.helix_pitch_mm ?? 1.5}" style="width:58px" />
        </span>
      </div>
      <div class="form-row"><label>${pt("entryXY")}</label>
        <span class="mono" style="display:flex;gap:4px">
          <input id="edEntryX" type="number" step="0.5" placeholder="${isRu ? "авто" : "auto"}" value="${p.entry_x ?? ""}" style="width:58px" />
          <input id="edEntryY" type="number" step="0.5" placeholder="${isRu ? "авто" : "auto"}" value="${p.entry_y ?? ""}" style="width:58px" />
        </span>
      </div>
    </div>
    <div class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">${pt("opParams")}</div>
      ${paramRows || `<div style="color:var(--muted)">${pt("geomDriven")}</div>`}
    </div>
    <button id="btnApplyOp" class="btn btn-accent" style="width:100%">${pt("applyOp")}</button>
  `;

  document.getElementById("btnApplyOp").addEventListener("click", async () => {
    const btn = document.getElementById("btnApplyOp");
    let pushed = false;
    try {
      const nextParams = { ...(op.params || {}) };
      box.querySelectorAll("[data-param]").forEach((inp) => {
        const k = inp.dataset.param;
        const tp = inp.dataset.type;
        if (tp === "bool") nextParams[k] = inp.checked;
        else if (tp === "number") nextParams[k] = Number(inp.value);
        else nextParams[k] = inp.value;
      });
      nextParams.entry_mode = document.getElementById("edEntryMode")?.value || "plunge";
      nextParams.lead_in_type = document.getElementById("edLeadIn")?.value || "none";
      nextParams.lead_in_radius_mm = Number(document.getElementById("edLeadInR")?.value || 3.0);
      nextParams.lead_out_type = document.getElementById("edLeadOut")?.value || "none";
      nextParams.lead_out_radius_mm = Number(document.getElementById("edLeadOutR")?.value || 3.0);
      nextParams.ramp_angle_deg = Number(document.getElementById("edRampDeg")?.value || 3.0);
      nextParams.helix_radius_mm = Number(document.getElementById("edHelixR")?.value || 2.0);
      nextParams.helix_pitch_mm = Number(document.getElementById("edHelixPitch")?.value || 1.5);
      const exRaw = document.getElementById("edEntryX")?.value;
      const eyRaw = document.getElementById("edEntryY")?.value;
      if (exRaw !== "" && exRaw != null) nextParams.entry_x = Number(exRaw);
      else delete nextParams.entry_x;
      if (eyRaw !== "" && eyRaw != null) nextParams.entry_y = Number(eyRaw);
      else delete nextParams.entry_y;
      const restSrcSel = document.getElementById("edRestSourceOp");
      if (restSrcSel) {
        if (restSrcSel.value) {
          nextParams.source_op_id = restSrcSel.value;
          const refOp = (setup.operations || []).find((o) => o.id === restSrcSel.value);
          const refTool = refOp ? (state.project.tools || []).find((tl) => tl.id === refOp.tool_id) : null;
          if (refTool && refTool.diameter > 0) {
            nextParams.prev_tool_diameter = Number(refTool.diameter);
          }
        } else {
          delete nextParams.source_op_id;
        }
      }
      const updatedOp = {
        ...op,
        name: document.getElementById("edOpName").value,
        enabled: document.getElementById("edOpEnabled").checked,
        tool_id: document.getElementById("edOpTool").value,
        params: nextParams,
      };
      onBeforeMutateFn?.(`${isRu ? "Правка операции" : "Edit op"} ${translateOpName(op.name)}`);
      pushed = true;
      btn.disabled = true;
      btn.textContent = pt("recalcBusy");
      if (onRecalcOperationFn) {
        await onRecalcOperationFn(op.id, updatedOp);
      } else {
        Object.assign(op, updatedOp);
        await onSaveProjectFn?.();
      }
      btn.innerHTML = pt("applyOp");
      btn.disabled = false;
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(false);
      btn.innerHTML = pt("applyOp");
      btn.disabled = false;
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("btnOpClone")?.addEventListener("click", () => {
    document.getElementById("btnTreeCloneOp")?.click();
  });
  document.getElementById("btnOpAddRest")?.addEventListener("click", () => {
    document.getElementById("btnTreeAddRest")?.click();
  });
  document.getElementById("btnOpDelete")?.addEventListener("click", () => {
    document.getElementById("btnTreeDeleteOp")?.click();
  });

  // Расчёт режимов резания и нагрузки на шпиндель (Кинцле)
  const tool = (state.project.tools || []).find((tl) => tl.id === op.tool_id);
  const meterEl = document.getElementById("powerMeterCard");
  if (tool && meterEl) {
    try {
      const calc = await apiJson("/api/cutting-calc", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tool,
          material: setup.stock?.material || "steel_45",
          machine_key: state.project.machine_key || "haas_sl30",
          diameter_mm: setup.stock?.diameter || 35.0,
          ap_mm: Number(op.params?.depth_of_cut || op.params?.z_step || 2.0),
        }),
      });
      const pct = Math.min(100, calc.power_utilization_pct || 0);
      const cls = calc.spindle_overload ? "err-tag" : (pct > 80 ? "warn-tag" : "ok-tag");
      const matDisp = translateMaterial(calc.material_key, state.materials);
      const recLine = calc.recommended_ap_mm != null
        ? `<div style="margin-top:2px;color:var(--muted)">Рек. ap=${calc.recommended_ap_mm} мм${calc.recommended_ae_mm != null ? ` · ae=${calc.recommended_ae_mm} мм` : ""}${calc.recommended_fz_mm != null ? ` · fz=${calc.recommended_fz_mm} мм` : ""}</div>`
        : "";
      const warnLine = calc.spindle_overload || calc.torque_overload
        ? `<div class="err-tag" style="margin-top:2px">Перегрузка шпинделя — уменьшите ap/fz</div>`
        : "";
      meterEl.innerHTML = isRu
        ? `
        <div style="font-weight:700;margin-bottom:4px">Режимы резания и мощность шпинделя (${escAttr(matDisp)})</div>
        <div>Vc=${calc.surface_speed_m_min} м/мин | S=${calc.rpm} об/мин | F=${calc.feed_per_min} мм/мин</div>
        <div>Fc=${calc.cutting_force_n} Н | Q=${calc.mrr_cm3_min} см³/мин | Mкр=${calc.torque_nm} Н·м</div>
        <div class="${cls}">Мощность: ${calc.cutting_power_kw} / ${calc.spindle_power_limit_kw} кВт (${calc.power_utilization_pct}%)</div>
        <div class="power-bar"><div class="power-fill ${calc.spindle_overload ? "over" : ""}" style="width:${pct}%"></div></div>
        ${recLine}${warnLine}
      `
        : `
        <div style="font-weight:700;margin-bottom:4px">Cutting Regime &amp; Spindle Power (${escAttr(calc.material_key)})</div>
        <div>Vc=${calc.surface_speed_m_min} m/min | S=${calc.rpm} RPM | F=${calc.feed_per_min} mm/min</div>
        <div>Fc=${calc.cutting_force_n} N | Q=${calc.mrr_cm3_min} cm³/min | Mt=${calc.torque_nm} Nm</div>
        <div class="${cls}">Power: ${calc.cutting_power_kw} / ${calc.spindle_power_limit_kw} kW (${calc.power_utilization_pct}%)</div>
        <div class="power-bar"><div class="power-fill ${calc.spindle_overload ? "over" : ""}" style="width:${pct}%"></div></div>
      `;
    } catch {
      meterEl.textContent = pt("powerUnavail");
    }
  }
}

function _buildToolAssemblyPreviewHtml(tool) {
  if (!tool) return "";
  const isRu = getLang() !== "en";
  const { holder, cat, isTurning, d, fluteL, gaugeL, bodyD, colletD, stickout, totalReach, effD } = toolAssembly(tool);
  const ldRatio = stickout / Math.max(effD, 0.3);
  const isSlender = !isTurning && ldRatio > 5.0;

  const svgW = 338;
  const svgH = 170;
  const cx = 135;
  const taperH = 18;
  const topPad = 10;
  const botPad = 14;
  const availH = svgH - topPad - botPad - taperH;
  const availW = 116;
  const scale = Math.min(availH / Math.max(totalReach, 20), availW / Math.max(bodyD, d, 20));

  const yTaperTop = topPad;
  const yGaugeTop = yTaperTop + taperH;
  const colletH = Math.min(gaugeL * 0.32, 18);
  const bodyH = Math.max(6, gaugeL - colletH);
  const yBodyBot = yGaugeTop + bodyH * scale;
  const yColletBot = yGaugeTop + gaugeL * scale;
  const yTip = yColletBot + stickout * scale;
  const yFluteTop = Math.max(yColletBot, yTip - fluteL * scale);

  const rBody = Math.max(10, (bodyD * 0.5) * scale);
  const rCollet = Math.max(7, (colletD * 0.5) * scale);
  const rTool = Math.max(2.5, (effD * 0.5) * scale);
  const rTaperTop = Math.max(8, rBody * 0.52);
  const rTaperBot = Math.max(11, rBody * 0.88);

  const dimX1 = cx + Math.max(rBody, rTool) + 19;
  const dimX2 = dimX1 + 67;
  const span = (r, top, bottom, fill) =>
    `<rect x="${cx-r}" y="${top}" width="${r*2}" height="${bottom-top}" fill="${fill}"/>`;
  const lengthDim = (x, top, bottom, label) => `
    <path class="dim-arrows" d="M${x} ${top} V${bottom}"/>
    <text x="${x+6}" y="${(top+bottom)/2+4}">${label}</text>`;
  const diameterDim = (r, y, value) => {
    const left = cx-r, right = cx+r;
    return `
      <text x="16" y="${y-4}">Ø${value}</text>
      <path d="M16 ${y} H${right+14}"/>
      <path marker-end="url(#toolArrow)" d="M${left-10} ${y} H${left}"/>
      <path marker-end="url(#toolArrow)" d="M${right+10} ${y} H${right}"/>`;
  };
  const cone = cat === "drill" || cat === "engraver";
  const angle = Math.max(30, Math.min(160, Number(tool.tip_angle_deg || 118))) * Math.PI / 360;
  const tipH = Math.min(yTip - yFluteTop, cone ? rTool / Math.tan(angle) : rTool);
  const end = cat === "ballmill" || cone ? yTip-tipH : yTip;
  const point = cat === "ballmill" ? `a${rTool} ${tipH} 0 0 1 ${-2*rTool} 0`
    : cone ? `l${-rTool} ${tipH} l${-rTool} ${-tipH}` : `H${cx-rTool}`;
  const toolShapeSvg = isTurning
    ? `${span(rTool, yColletBot, yTip-7, "var(--bg-1)")}
       <path d="M${cx-rTool} ${yTip-9} l${2*rTool} 3 L${cx} ${yTip} Z" fill="var(--tool-gold)"/>`
    : `${span(rTool, yColletBot, yFluteTop, "var(--bg-1)")}
       <path d="M${cx-rTool} ${yFluteTop} H${cx+rTool} V${end} ${point} Z" fill="var(--tool-gold)"/>
       <path stroke-width=".75" d="${Array.from({length: 4}, (_,i) =>
         `M${cx-rTool} ${yFluteTop+(end-yFluteTop)*(i+1)/4} l${2*rTool} ${-(end-yFluteTop)/4}`).join(" ")}"/>`;
  const warnBanner = isSlender
    ? `<div id="toolLdWarning" class="tool-ld-warning">${pt("slenderWarn")} ${ldRatio.toFixed(1)} ${pt("slenderWarnEnd")}</div>`
    : `<div id="toolLdWarning" class="tool-ld-ok">${pt("rigidOk")} ${ldRatio.toFixed(1)} (&le; 5.0)</div>`;

  return `
    <div id="toolAssemblyPreview" class="tool-preview-card">
      <div class="tool-preview-head">
        <span>T${String(tool.number).padStart(2, "0")} · ${pt("previewTitle")}</span>
        <span class="badge">${escAttr(holder.taper)}</span>
      </div>
      <svg class="tool-preview-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="Эскиз сборки инструмента и оправки">
        <defs>
          <pattern id="toolHatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
            <path d="M0 0 V5" stroke="var(--muted)" stroke-width="1" />
          </pattern>
          <marker id="toolArrow" markerWidth="7" markerHeight="5" refX="7" refY="2.5" orient="auto-start-reverse" markerUnits="userSpaceOnUse">
            <path d="M0 0 L7 2.5 L0 5 Z" fill="var(--ink)" />
          </marker>
        </defs>
        <g stroke="var(--ink)" stroke-width="1.2" fill="var(--bg-subtle)">
          <path d="M${cx-rTaperTop} ${yTaperTop} h${rTaperTop*2} L${cx+rTaperBot} ${yGaugeTop} H${cx-rTaperBot} Z" fill="url(#toolHatch)"/>
          ${span(rBody, yGaugeTop, yBodyBot, "var(--bg-1)")}
          ${span(rBody, yGaugeTop+4, yGaugeTop+9, "var(--bg-subtle)")}
          ${span(rCollet, yBodyBot, yColletBot, "url(#toolHatch)")}
          ${span(Math.min(rTool, rCollet*.75), yBodyBot-6, yColletBot, "var(--bg-2)")}
          ${toolShapeSvg}
        </g>
        <path d="M${cx} 2 V${yTip+11}" fill="none" stroke="var(--ink)" stroke-dasharray="13 3 2 3" stroke-width=".85"/>
        <g class="tool-dim">
          <path d="M${cx+rBody+2} ${yGaugeTop} H${dimX2+5}
                   M${cx+rCollet+2} ${yColletBot} H${dimX1+5}
                   M${cx+rTool+2} ${yTip} H${dimX2+5}"/>
          ${lengthDim(dimX1, yGaugeTop, yColletBot, "G="+gaugeL.toFixed(0))}
          ${lengthDim(dimX1, yColletBot, yTip, "L="+stickout.toFixed(1))}
          ${lengthDim(dimX2, yGaugeTop, yTip, "Σ "+totalReach.toFixed(0))}
          ${diameterDim(rBody, yGaugeTop+(yBodyBot-yGaugeTop)*.65, bodyD.toFixed(0))}
          ${diameterDim(rTool, (yColletBot+yTip)/2, effD.toFixed(1))}
        </g>
      </svg>
      <div class="tool-preview-metrics mono">
        <span>${pt("holderLabel")}: <strong>${escAttr(holder.name)}</strong></span>
        <span>${isRu ? "Реж. часть" : "Flute"}: ${fluteL.toFixed(1)} ${t("unit_mm")}</span>
        <span>${isRu ? "Вылет" : "Stickout"}: ${stickout.toFixed(1)} ${t("unit_mm")}</span>
        <span>L/D: <strong>${ldRatio.toFixed(2)}</strong></span>
      </div>
      ${warnBanner}
    </div>
  `;
}

export function renderToolTable() {
  const box = document.getElementById("toolTableBox");
  const tools = state.project?.tools || [];
  if (!box || !tools.length) return;
  const isRu = getLang() !== "en";
  const selIdx = Math.max(0, Math.min(tools.length - 1, Number(state.selectedToolIdx || 0)));
  state.selectedToolIdx = selIdx;

  const holderOpts = (hid) =>
    `<option value="">${pt("holderDefault")}</option>` +
    (state.holders || [])
      .map((h) => `<option value="${escAttr(h.id)}" ${hid === h.id ? "selected" : ""}>${escAttr(h.taper)}: ${escAttr(h.name)}</option>`)
      .join("");

  box.innerHTML = `
    <div class="form-row" style="margin-bottom:5px">
      <input id="toolFilterInput" type="text" placeholder="${isRu ? "Поиск инструмента (T, диаметр, тип)..." : "Filter tools..."}" style="width:100%" />
    </div>
    <div id="toolPreviewSlot">${_buildToolAssemblyPreviewHtml(tools[selIdx])}</div>
    ${tools
      .map(
        (tl, idx) => `
      <div class="tool-row ${idx === selIdx ? "selected-tool" : ""}" data-tidx="${idx}">
        <button type="button" class="tool-row-head" aria-expanded="${idx === selIdx}">
          <span>T${String(tl.number).padStart(2, "0")} · ${escAttr(translateToolName(tl.name))}</span>
          <span class="badge">${escAttr(translateToolCategory(tl.category))}</span>
        </button>
        <div class="tool-fields mono">
          <label>Ø (${t("unit_mm")})<input type="number" step="0.1" data-tf="diameter" value="${tl.diameter}" /></label>
          <label>R (${t("unit_mm")})<input type="number" step="0.05" data-tf="nose_radius" value="${tl.nose_radius}" /></label>
          <label>${isRu ? "L реж." : "Flute L"}<input type="number" step="1" data-tf="flute_length" value="${tl.flute_length ?? 30}" /></label>
          <label>${isRu ? "L общ." : "OAL (mm)"}<input type="number" step="1" data-tf="overall_length" value="${tl.overall_length ?? 65}" /></label>
          <label>Vc (${isRu ? "м/мин" : "m/min"})<input type="number" step="5" data-tf="default_vc" value="${tl.default_vc}" /></label>
          <label>${isRu ? "Подача F" : "Feed"}<input type="number" step="0.01" data-tf="default_feed" value="${tl.default_feed}" /></label>
        </div>
        <div class="form-row" style="margin-top:5px;margin-bottom:0">
          <label>${pt("holderLabel")}</label>
          <select data-th="${idx}" style="width:185px">${holderOpts(tl.holder_id)}</select>
        </div>
      </div>`
      )
      .join("")}
    <div class="tool-commands">
      <button id="btnApplyTools" class="btn btn-accent">${pt("applyTools")}</button>
      <button id="btnSaveUserLib" class="btn btn-ghost" title="${isRu ? "Сохранить инструмент в пользовательскую библиотеку" : "Persist tools to User Library"}">${pt("saveLib")}</button>
      <label class="btn btn-ghost file-btn" title="${isRu ? "Импорт каталога инструмента (CSV, JSON, ISO 13399 XML)" : "Import CSV, JSON, or ISO 13399 XML tool catalog"}">
        ${pt("importTools")}
        <input id="toolCatalogUpload" type="file" accept=".csv,.json,.xml" hidden />
      </label>
      <button id="btnExportToolsCsv" type="button" class="btn btn-ghost" title="${isRu ? "Экспорт таблицы инструмента проекта в CSV" : "Export project tool table as CSV"}">${isRu ? "Экспорт CSV" : "Export CSV"}</button>
      <button id="btnExportToolsJson" type="button" class="btn btn-ghost" title="${isRu ? "Экспорт таблицы инструмента проекта в JSON" : "Export project tool table as JSON"}">${isRu ? "Экспорт JSON" : "Export JSON"}</button>
      <label class="btn btn-ghost file-btn" title="${isRu ? "Импорт каталога оправок (CSV, JSON, ISO 13399 XML)" : "Import CSV, JSON, or ISO 13399 XML tool holder catalog"}">
        ${pt("importHolders")}
        <input id="holderCatalogUpload" type="file" accept=".csv,.json,.xml" hidden />
      </label>
    </div>
  `;

  const refreshPreview = (idx) => {
    state.selectedToolIdx = idx;
    box.querySelectorAll(".tool-row").forEach((r) => {
      const selected = Number(r.dataset.tidx) === idx;
      r.classList.toggle("selected-tool", selected);
      r.querySelector(".tool-row-head").setAttribute("aria-expanded", String(selected));
    });
    const row = box.querySelector(`.tool-row[data-tidx="${idx}"]`);
    const baseTool = tools[idx];
    if (!row || !baseTool) return;
    const draft = { ...baseTool };
    row.querySelectorAll("[data-tf]").forEach((inp) => {
      const v = Number(inp.value);
      if (Number.isFinite(v) && v > 0) draft[inp.dataset.tf] = v;
    });
    const hSel = row.querySelector(`[data-th="${idx}"]`);
    if (hSel) draft.holder_id = hSel.value || null;
    const slot = document.getElementById("toolPreviewSlot");
    if (slot) slot.innerHTML = _buildToolAssemblyPreviewHtml(draft);
  };

  box.querySelectorAll(".tool-row").forEach((row) => {
    const idx = Number(row.dataset.tidx);
    row.addEventListener("click", () => refreshPreview(idx));
    row.querySelectorAll("input, select").forEach((el) => {
      el.addEventListener("input", () => refreshPreview(idx));
      el.addEventListener("change", () => refreshPreview(idx));
    });
  });
  document.getElementById("toolFilterInput")?.addEventListener("input", (ev) => {
    const q = String(ev.target.value || "").trim().toLowerCase();
    box.querySelectorAll(".tool-row").forEach((r) => {
      const txt = `${r.querySelector(".tool-row-head").textContent} ${r.querySelector('[data-tf="diameter"]').value}`.toLowerCase();
      r.style.display = !q || txt.includes(q) ? "" : "none";
    });
  });

  document.getElementById("btnApplyTools").addEventListener("click", async () => {
    const btn = document.getElementById("btnApplyTools");
    let pushed = false;
    try {
      const updates = collectValidatedToolUpdates(box);
      onBeforeMutateFn?.(isRu ? "Обновление инструмента и оправок" : "Update tools & holders");
      pushed = true;
      applyValidatedToolUpdates(updates);
      btn.textContent = pt("recalcBusy");
      await onSaveProjectFn?.();
      btn.textContent = pt("appliedOk");
      setTimeout(() => { btn.innerHTML = pt("applyTools"); }, 1200);
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(true);
      btn.innerHTML = pt("applyTools");
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("btnSaveUserLib").addEventListener("click", async () => {
    const btn = document.getElementById("btnSaveUserLib");
    try {
      syncToolInputs(box);
      btn.disabled = true;
      await apiJson("/api/libraries/tools/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.project.tools),
      });
      btn.textContent = pt("savedOk");
      setTimeout(() => {
        btn.textContent = pt("saveLib");
        btn.disabled = false;
      }, 1400);
    } catch (err) {
      btn.disabled = false;
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("btnExportToolsCsv")?.addEventListener("click", () => {
    if (!state.projectId) return;
    window.open(`/api/projects/${encodeURIComponent(state.projectId)}/tools/export?format=csv`, "_blank");
    window.dispatchEvent(new CustomEvent("opencam:toast", { detail: isRu ? "Таблица инструмента экспортирована в CSV" : "Tool table exported to CSV" }));
  });

  document.getElementById("btnExportToolsJson")?.addEventListener("click", () => {
    if (!state.projectId) return;
    window.open(`/api/projects/${encodeURIComponent(state.projectId)}/tools/export?format=json`, "_blank");
    window.dispatchEvent(new CustomEvent("opencam:toast", { detail: isRu ? "Таблица инструмента экспортирована в JSON" : "Tool table exported to JSON" }));
  });

  document.getElementById("toolCatalogUpload")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const content = await file.text();
      const res = await apiJson("/api/libraries/tools/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content, format: "auto", merge: true, strict: false }),
      });
      if (state.project && Array.isArray(res.tools) && res.tools.length) {
        onBeforeMutateFn?.(isRu ? "Импорт каталога инструмента" : "Import tool catalog");
        const byId = new Map((state.project.tools || []).map((tl) => [tl.id, tl]));
        for (const tl of res.tools) byId.set(tl.id, tl);
        state.project.tools = Array.from(byId.values());
        renderToolTable();
        renderOperationEditor();
      }
      const msg = isRu
        ? `Импортировано инструментов: ${res.imported_count} (${res.detected_format})${res.skipped_count ? `, пропущено: ${res.skipped_count}` : ""}`
        : `Imported ${res.imported_count} tool(s) (${res.detected_format})${res.skipped_count ? `, skipped ${res.skipped_count}` : ""}`;
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: msg }));
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    } finally {
      e.target.value = "";
    }
  });

  document.getElementById("holderCatalogUpload")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const content = await file.text();
      const res = await apiJson("/api/libraries/holders/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content, format: "auto", merge: true, strict: false }),
      });
      if (Array.isArray(res.library_holders)) {
        state.holders = res.library_holders;
        renderToolTable();
      }
      const msg = isRu
        ? `Импортировано оправок: ${res.imported_count} (${res.detected_format})${res.skipped_count ? `, пропущено: ${res.skipped_count}` : ""}`
        : `Imported ${res.imported_count} holder(s) (${res.detected_format})${res.skipped_count ? `, skipped ${res.skipped_count}` : ""}`;
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: msg }));
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    } finally {
      e.target.value = "";
    }
  });
}

function collectValidatedToolUpdates(box) {
  const updates = [];
  const allowZeroFields = new Set(["nose_radius"]);
  const isRu = getLang() !== "en";
  box.querySelectorAll(".tool-row").forEach((row) => {
    const idx = Number(row.dataset.tidx);
    const tl = state.project.tools[idx];
    if (!tl) return;
    const fields = {};
    row.querySelectorAll("[data-tf]").forEach((inp) => {
      const key = inp.dataset.tf;
      const raw = String(inp.value ?? "").trim();
      const v = Number(raw);
      const minOk = allowZeroFields.has(key) ? v >= 0 : v > 0;
      if (raw === "" || !Number.isFinite(v) || !minOk) {
        throw new Error(
          isRu
            ? `Некорректное значение T${String(tl.number).padStart(2, "0")} (${key}): должно быть ${allowZeroFields.has(key) ? ">= 0" : "> 0"}`
            : `Invalid value for T${String(tl.number).padStart(2, "0")} ${key}: must be ${allowZeroFields.has(key) ? ">= 0" : "> 0"}`
        );
      }
      fields[key] = v;
    });
    const hSel = row.querySelector(`[data-th="${idx}"]`);
    updates.push({ idx, fields, holder_id: hSel ? (hSel.value || null) : tl.holder_id });
  });
  return updates;
}

function applyValidatedToolUpdates(updates) {
  for (const u of updates) {
    const tl = state.project.tools[u.idx];
    if (!tl) continue;
    Object.assign(tl, u.fields);
    tl.holder_id = u.holder_id;
  }
}

function syncToolInputs(box) {
  applyValidatedToolUpdates(collectValidatedToolUpdates(box));
}

function _renderRotaryAxisBar(label, minVal, maxVal, limMin, limMax) {
  const isRu = getLang() !== "en";
  const span = Math.max(limMax - limMin, 1e-3);
  const exceeded = minVal < limMin - 1e-3 || maxVal > limMax + 1e-3;
  const leftPct = Math.max(0, Math.min(100, ((minVal - limMin) / span) * 100));
  const rightPct = Math.max(leftPct + 1.5, Math.min(100, ((maxVal - limMin) / span) * 100));
  const cls = exceeded ? "err-tag" : "ok-tag";
  return `
    <div class="axis-bar-row mono">
      <div class="axis-bar-head">
        <span><strong>${label}</strong> [${minVal.toFixed(1)}° .. ${maxVal.toFixed(1)}°]</span>
        <span class="${cls}">${isRu ? "Лимит" : "Limit"} [${limMin}°, ${limMax}°]</span>
      </div>
      <div class="axis-bar-track">
        <div class="axis-bar-fill ${exceeded ? "over" : ""}" style="left:${leftPct}%;width:${Math.min(100 - leftPct, rightPct - leftPct)}%"></div>
      </div>
    </div>
  `;
}

function _renderMultichannelGantt(gantt) {
  if (!gantt || !gantt.is_multichannel) return "";
  const isRu = getLang() !== "en";
  const totalT = Math.max(Number(gantt.parallel_cycle_time_sec || 0), 0.1);
  const segs = gantt.segments || [];
  const barriers = gantt.sync_barriers || [];
  const hits = gantt.interferences || [];

  const renderLane = (chNum, title) => {
    const chSegs = segs.filter((s) => Number(s.channel) === chNum);
    const bars = chSegs
      .map((s, sIdx) => {
        const tStart = Number(s.t_start || 0);
        const tEnd = Number(s.t_end || tStart);
        const tMid = 0.5 * (tStart + tEnd);
        const leftPct = Math.max(0, Math.min(100, (tStart / totalT) * 100));
        const widthPct = Math.max(0.8, Math.min(100 - leftPct, (Number(s.duration_sec) / totalT) * 100));
        const tip = `${title} ${s.kind}: ${translateOpName(s.label || s.op_name)} (${tStart.toFixed(2)}с – ${tEnd.toFixed(2)}с)`;
        return `<div class="gantt-seg gantt-${escAttr(s.kind)}" data-ch="${chNum}" data-seg-idx="${sIdx}" data-op-id="${escAttr(s.op_id)}" data-t-start="${tStart.toFixed(4)}" data-t-end="${tEnd.toFixed(4)}" data-t-mid="${tMid.toFixed(4)}" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%" title="${escAttr(tip)}"></div>`;
      })
      .join("");
    const bLines = barriers
      .map((b) => {
        const xPct = Math.max(0, Math.min(100, (Number(b.t_release) / totalT) * 100));
        return `<div class="gantt-barrier ${b.matched ? "" : "unmatched"}" style="left:${xPct.toFixed(2)}%" title="Синхр. ${escAttr(b.sync_code)} @ ${Number(b.t_release).toFixed(2)}с"></div>`;
      })
      .join("");
    const hitMarks = hits
      .map((h, hIdx) => {
        const tStart = Number(h.t_sec || 0);
        const tEnd = Number(h.t_end_sec || tStart);
        const tMid = 0.5 * (tStart + tEnd);
        const lPct = Math.max(0, Math.min(100, (tStart / totalT) * 100));
        const wPct = Math.max(1.5, Math.min(100 - lPct, ((tEnd - tStart) / totalT) * 100));
        return `<div class="gantt-hit" data-hit-idx="${hIdx}" data-t-mid="${tMid.toFixed(4)}" style="left:${lPct.toFixed(2)}%;width:${wPct.toFixed(2)}%" title="${escAttr(h.message)}"></div>`;
      })
      .join("");
    return `
      <div class="gantt-lane">
        <div class="gantt-lane-lbl mono">${escAttr(title)}</div>
        <div class="gantt-track">${bars}${bLines}${hitMarks}<div class="gantt-playhead" style="left:0%"></div></div>
      </div>
    `;
  };

  const statusCls = gantt.interference_free ? "ok-tag" : "err-tag";
  const statusTxt = gantt.interference_free
    ? (isRu ? "0 столкновений револьверов" : "0 turret interferences")
    : `${hits.length} ${isRu ? "СТОЛКНОВЕНИЙ РЕВОЛЬВЕРОВ" : "TURRET_TO_TURRET_COLLISION"}`;

  return `
    <div id="multichannelGanttCard" class="stat-card gantt-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <strong>${pt("ganttTitle")}</strong>
        <span class="pill mono">${Number(gantt.speedup_ratio || 1).toFixed(2)}×</span>
      </div>
      <div class="mono" style="font-size:11px;margin-bottom:6px">
        <div>${isRu ? "Параллельно" : "Parallel"}: <strong>${Number(gantt.parallel_cycle_time_sec).toFixed(2)} ${t("unit_sec")}</strong> | ${isRu ? "Последоват." : "Serial"}: ${Number(gantt.serial_cycle_time_sec).toFixed(2)} ${t("unit_sec")}</div>
        <div>CH1: ${Number(gantt.ch1_utilization_pct).toFixed(0)}% (${isRu ? "ожид." : "wait"} ${Number(gantt.ch1_wait_sec).toFixed(2)}${t("unit_sec")}) | CH2: ${Number(gantt.ch2_utilization_pct).toFixed(0)}% (${isRu ? "ожид." : "wait"} ${Number(gantt.ch2_wait_sec).toFixed(2)}${t("unit_sec")})</div>
        <div>${isRu ? "Барьеры" : "Barriers"}: ${barriers.length} | <span class="${statusCls}">${escAttr(statusTxt)}</span></div>
      </div>
      <div id="ganttTimeReadout" class="gantt-time-readout mono">${isRu ? "Кликните сегмент Гантта для перехода в 3D" : "Click any Gantt segment to jump 3D"}</div>
      ${renderLane(1, "CH1")}
      ${renderLane(2, "CH2")}
      <div class="gantt-axis mono">
        <span>0.0${t("unit_sec")}</span>
        <span>${(totalT * 0.5).toFixed(1)}${t("unit_sec")}</span>
        <span>${totalT.toFixed(1)}${t("unit_sec")}</span>
      </div>
      <div class="gantt-legend mono">
        <span><i class="gantt-dot gantt-cut"></i>${isRu ? "Резание" : "Cut"}</span>
        <span><i class="gantt-dot gantt-rapid"></i>G00</span>
        <span><i class="gantt-dot gantt-wait"></i>WAITM</span>
        <span><i class="gantt-dot gantt-subspindle"></i>${isRu ? "Противошп." : "Sub-Spindle"}</span>
        <span><i class="gantt-dot gantt-hit"></i>${isRu ? "Коллизия" : "Collision"}</span>
      </div>
    </div>
  `;
}

function _renderFeedOptCard(fo) {
  if (!fo || !fo.enabled) return "";
  const isRu = getLang() !== "en";
  const delta = Number(fo.estimated_time_delta_sec || 0);
  const deltaSign = delta > 0 ? "+" : "";
  return `
    <div id="feedOptCard" class="stat-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
        <strong>${pt("feedOptTitle")}</strong>
        <span class="pill mono ok-tag">${pt("activePill")}</span>
      </div>
      <div class="mono" style="font-size:11px">
        <div>${isRu ? "Торможений в углах" : "Corners decelerated"}: <strong>${Number(fo.corners_decelerated || 0)}</strong> | ${isRu ? "Компенс. дуг" : "Small arcs comp."}: <strong>${Number(fo.arcs_compensated || 0)}</strong></div>
        <div>${isRu ? "Ускорение по воздуху" : "Air-cuts accelerated"}: <strong>${Number(fo.air_cuts_accelerated || 0)}</strong> | ${isRu ? "Подводы/отводы" : "Lead-in/out"}: <strong>${Number(fo.lead_moves_modulated || 0)}</strong></div>
        <div>${isRu ? "Изменение цикла" : "Cycle delta"}: <strong>${deltaSign}${delta.toFixed(2)} ${t("unit_sec")}</strong> (${Number(fo.original_time_sec || 0).toFixed(1)} &rarr; ${Number(fo.optimized_time_sec || 0).toFixed(1)}${t("unit_sec")})</div>
        <div>${isRu ? "Снижение пик. нагрузки" : "Peak engagement reduction"}: <span class="ok-tag">-${Number(fo.peak_engagement_reduction_pct || 0).toFixed(1)}%</span></div>
      </div>
    </div>
  `;
}

function _renderEconomicsCard(econ) {
  if (!econ) return "";
  const isRu = getLang() !== "en";
  const curRaw = String(econ.currency || state.econCurrency || "RUB").toUpperCase();
  const cur = escAttr(curRaw);
  const curOpts = ["RUB", "USD", "EUR"]
    .map((c) => `<option value="${c}" ${curRaw === c ? "selected" : ""}>${c}</option>`)
    .join("");
  const bd = econ.cost_breakdown_pct || {};
  const toolsRows = (econ.tools || [])
    .slice(0, 8)
    .map((tl) => {
      const ppe = Number(tl.parts_per_edge || 0);
      const ppeStr = ppe >= 9999 ? "&gt;9999" : String(ppe);
      const cls = tl.warning ? "warn-tag" : "";
      return `
        <tr>
          <td class="mono">${escAttr(tl.tool_code)}</td>
          <td class="${cls}">${Number(tl.effective_tool_life_min || 0).toFixed(1)}${isRu ? "м" : "m"}</td>
          <td><strong>${ppeStr}</strong></td>
          <td>${Number(tl.tool_cost_per_part || 0).toFixed(2)} ${cur}</td>
        </tr>`;
    })
    .join("");
  return `
    <div id="economicsCard" class="stat-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <strong>${pt("econTitle")}</strong>
        <span class="pill mono">${cur}</span>
      </div>
      <div class="econ-inputs">
        <label class="mono">${pt("econBatch")} <input id="econBatchInput" type="number" min="1" max="1000000" step="10" value="${Number(econ.batch_size || state.econBatchSize || 100)}" /></label>
        <label class="mono">${pt("econRate")} <input id="econRateInput" type="number" min="1" step="5" value="${Number(state.econMachineRate || 65)}" /></label>
        <label class="mono">${pt("econCurr")} <select id="econCurrencySelect" title="${isRu ? "Валюта расчёта" : "Cost Currency"}">${curOpts}</select></label>
        <button id="btnRefreshEcon" type="button" class="mini-btn">${pt("econRecalc")}</button>
      </div>
      <div class="mono" style="font-size:11px;margin-top:6px">
        <div><strong>${isRu ? "1 деталь" : "1 Part"}:</strong> <span class="ok-tag">${Number(econ.total_cost_per_part || 0).toFixed(2)} ${cur}</span> | <strong>${isRu ? "Партия" : "Batch"} (${Number(econ.batch_size || 1)}):</strong> ${Number(econ.total_batch_cost || 0).toFixed(2)} ${cur}</div>
        <div>${isRu ? "Заготовка" : "Stock"}: ${escAttr(translateMaterial(econ.material_key, state.materials))} (${Number(econ.stock_mass_kg || 0).toFixed(3)} ${t("unit_kg")})</div>
        <div>${isRu ? "Цикл" : "Cycle"}: ${Number(econ.total_cycle_time_sec_per_part || 0).toFixed(1)}${t("unit_sec")}/${isRu ? "шт" : "part"} | ${isRu ? "Время партии" : "Batch time"}: ${Number(econ.total_batch_time_hours || 0).toFixed(2)} ${isRu ? "ч" : "h"}</div>
        <div>${isRu ? "Структура" : "Breakdown"}: ${isRu ? "Станок" : "Mach"} ${Number(bd.machine || 0)}% | ${isRu ? "Мат." : "Mat"} ${Number(bd.material || 0)}% | ${isRu ? "Инстр." : "Tool"} ${Number(bd.tooling || 0)}% | ${isRu ? "Наладка" : "Setup"} ${Number(bd.setup || 0)}%</div>
      </div>
      ${
        toolsRows
          ? `<table class="econ-table mono"><thead><tr><th>${isRu ? "Инстр." : "Tool"}</th><th>T (${isRu ? "мин" : "min"})</th><th>${isRu ? "Шт/кромку" : "Pcs/Edge"}</th><th>${isRu ? "Цена/шт" : "Cost/Pc"}</th></tr></thead><tbody>${toolsRows}</tbody></table>`
          : ""
      }
    </div>
  `;
}

export function renderSimReport() {
  const sim = state.simPayload;
  if (!sim) return;
  const isRu = getLang() !== "en";
  const dro = document.getElementById("droCollision");
  if (sim.collision_free) {
    dro.textContent = t("dro_ok");
  } else if (getLang() !== "en") {
    const n = sim.collisions.length;
    const mod10 = n % 10;
    const mod100 = n % 100;
    const word = mod10 === 1 && mod100 !== 11 ? "коллизия" : (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14) ? "коллизии" : "коллизий");
    dro.textContent = `${n} ${word}`;
  } else {
    dro.textContent = `${sim.collisions.length} ${t("dro_issues")}`;
  }
  dro.classList.remove("stale");
  dro.classList.toggle("error", !sim.collision_free);

  const frames = sim.frames || [];
  let rotaryHtml = "";
  if (frames.length) {
    let aMin = Infinity, aMax = -Infinity, bMin = Infinity, bMax = -Infinity, cMin = Infinity, cMax = -Infinity;
    for (const f of frames) {
      const a = Number(f.a || 0);
      const b = Number(f.b || 0);
      const c = f.is_polar ? 0 : Number(f.c || 0);
      if (a < aMin) aMin = a;
      if (a > aMax) aMax = a;
      if (b < bMin) bMin = b;
      if (b > bMax) bMax = b;
      if (c < cMin) cMin = c;
      if (c > cMax) cMax = c;
    }
    const hasRotaryMotion =
      sim.is_5axis ||
      Math.abs(aMin) > 1e-3 || Math.abs(aMax) > 1e-3 ||
      Math.abs(bMin) > 1e-3 || Math.abs(bMax) > 1e-3 ||
      Math.abs(cMin) > 1e-3 || Math.abs(cMax) > 1e-3;
    const lim = sim.axis_limits;
    if (hasRotaryMotion && lim) {
      rotaryHtml = `
        <div class="stat-card">
          <div><strong>${pt("rotaryTitle")} (${sim.is_5axis ? (isRu ? "5 осей" : "5-Axis") : (isRu ? "Ось C" : "C-Axis")}):</strong></div>
          ${_renderRotaryAxisBar("A", aMin, aMax, lim.a_min, lim.a_max)}
          ${_renderRotaryAxisBar("B", bMin, bMax, lim.b_min, lim.b_max)}
          <div class="axis-bar-row mono">
            <div class="axis-bar-head">
              <span><strong>C</strong> [${cMin.toFixed(1)}° .. ${cMax.toFixed(1)}°]</span>
              <span class="ok-tag">${lim.c_continuous ? (isRu ? "Непрерывная 360°" : "Continuous 360°") : (isRu ? "Индексная [-360°, 360°]" : "Indexed [-360°, 360°]")}</span>
            </div>
          </div>
        </div>
      `;
    }
  }

  const collHtml = sim.collisions.length
    ? sim.collisions
        .map((c, idx) => {
          const isLimit = c.code === "ROTARY_LIMIT_EXCEEDED";
          const fStart = Number(c.frame_index ?? c.block_index ?? 0);
          const fEnd = Number(c.frame_end_index ?? fStart);
          const rangeLabel = fEnd > fStart
            ? `${isRu ? "Кадры" : "Frames"} ${fStart + 1}–${fEnd + 1}`
            : `${isRu ? "Кадр" : "Frame"} ${fStart + 1}`;
          return `
            <div class="stat-card issue-card ${isLimit ? "issue-limit" : ""}" data-issue-idx="${idx}" title="${isRu ? "Кликните для перехода к точке столкновения в 3D" : "Click to jump 3D viewport to this issue"}">
              <div class="issue-card-head">
                <span class="${isLimit ? "warn-tag" : "err-tag"}">${escAttr(c.code)}</span>
                <span class="pill mono">${rangeLabel}</span>
              </div>
              <div>(${escAttr(c.operation_id)}) ${escAttr(c.message)}</div>
              <div class="mono" style="font-size:10px;color:var(--muted);margin-top:3px">
                XYZ (${Number(c.x || 0).toFixed(2)}, ${Number(c.y || 0).toFixed(2)}, ${Number(c.z || 0).toFixed(2)}) — ${isRu ? "клик для обзора в 3D" : "click to inspect 3D"}
              </div>
            </div>
          `;
        })
        .join("")
    : `<div class="stat-card"><span class="ok-tag">${pt("passZeroColl")}</span> ${pt("passDetail")}</div>`;

  const dev = sim.deviation_map;
  const devHtml = dev
    ? `<div class="stat-card">
        <div><strong>${pt("devMapTitle")} (±${dev.tolerance_mm} ${t("unit_mm")}):</strong></div>
        <div><strong>${pt("inTol")}:</strong> <span class="ok-tag">${dev.in_tolerance_percent}%</span> (${dev.in_tolerance_count} / ${dev.vertex_count})</div>
        <div><strong>${pt("maxGouge")}:</strong> <span class="${dev.max_gouge_mm > dev.tolerance_mm ? "err-tag" : "ok-tag"}">${dev.max_gouge_mm} ${t("unit_mm")}</span> (${dev.gouge_count} ${pt("verts")})</div>
        <div><strong>${pt("maxRest")}:</strong> ${dev.max_rest_mm} ${t("unit_mm")} (${dev.rest_count} ${pt("verts")})</div>
      </div>`
    : "";

  const ganttHtml = _renderMultichannelGantt(state.ganttPayload || sim.multichannel_gantt);
  const fixtureAsmHtml = _renderFixtureAssemblyCard(state);
  const shopfloor3dHtml = _renderShopfloor3dEditCard(state);
  const cimcoLightHtml = _renderCimcoLightCard(state);
  const iso1832Html = _renderIso1832ToolingCard(state);
  const tutorialsHtml = _renderTutorialsGalleryCard(state);
  const gcodeKinSimHtml = _renderGcodeKinSimCard(state);
  const adaptiveRestHtml = _renderAdaptiveRestCard(state);
  const stepDoctor2dHtml = _renderStepDoctor2dCard(state);
  const physicsHtml = _renderCuttingPhysicsCard(state);
  const probingHtml = _renderProbingCard(state);
  const trueShapeHtml = _renderTrueShapeNestingCard(state);
  const cadHtml = _renderCadModelerCard(state);
  const swissHtml = _renderSwissTypeCard(state);
  const specialHtml = _renderSpecialStrategiesCard(state);
  const roboticsHtml = _renderRoboticsCamCard(state);
  const feedOptHtml = _renderFeedOptCard(state.feedOptStats);
  const econHtml = _renderEconomicsCard(state.economicsPayload);
  const box = document.getElementById("simReportBox");
  box.innerHTML = `
    <div class="stat-card">
      <div><strong>${pt("engineLabel")}:</strong> ${escAttr(sim.engine)}</div>
      <div><strong>${pt("initStock")}:</strong> ${(sim.initial_volume_mm3 / 1000).toFixed(2)} см³</div>
      <div><strong>${pt("removedMat")}:</strong> ${(sim.removed_volume_mm3 / 1000).toFixed(2)} см³ (${sim.removal_percent}%)</div>
      <div><strong>${pt("finalPart")}:</strong> ${(sim.final_volume_mm3 / 1000).toFixed(2)} см³</div>
      <div><strong>${pt("simFrames")}:</strong> ${frames.length}</div>
    </div>
    ${fixtureAsmHtml}
    ${shopfloor3dHtml}
    ${cimcoLightHtml}
    ${iso1832Html}
    ${tutorialsHtml}
    ${gcodeKinSimHtml}
    ${adaptiveRestHtml}
    ${stepDoctor2dHtml}
    ${physicsHtml}
    ${probingHtml}
    ${trueShapeHtml}
    ${feedOptHtml}
    ${econHtml}
    ${ganttHtml}
    ${cadHtml}
    ${swissHtml}
    ${specialHtml}
    ${roboticsHtml}
    ${rotaryHtml}
    ${devHtml}
    ${collHtml}
  `;

  const triggerEconRefresh = async () => {
    const bVal = Math.max(1, Math.round(Number(box.querySelector("#econBatchInput")?.value || 100)));
    const rVal = Math.max(1, Number(box.querySelector("#econRateInput")?.value || 65));
    const cVal = String(box.querySelector("#econCurrencySelect")?.value || state.econCurrency || "RUB").toUpperCase();
    state.econBatchSize = bVal;
    state.econMachineRate = rVal;
    state.econCurrency = cVal;
    if (onRefreshEconomicsFn) {
      await onRefreshEconomicsFn(bVal, rVal, cVal);
    }
  };

  box.querySelector("#btnRefreshEcon")?.addEventListener("click", triggerEconRefresh);
  box.querySelector("#econCurrencySelect")?.addEventListener("change", triggerEconRefresh);
  box.querySelector("#econBatchInput")?.addEventListener("change", triggerEconRefresh);
  box.querySelector("#econRateInput")?.addEventListener("change", triggerEconRefresh);

  box.querySelectorAll(".issue-card").forEach((card) => {
    card.addEventListener("click", () => {
      const idx = Number(card.dataset.issueIdx);
      const issue = sim.collisions[idx];
      if (issue && onJumpToCollisionFn) onJumpToCollisionFn(issue, idx);
    });
  });

  box.querySelectorAll(".gantt-seg").forEach((segEl) => {
    segEl.addEventListener("click", () => {
      box.querySelectorAll(".gantt-seg").forEach((el) => el.classList.remove("active-gantt-seg"));
      segEl.classList.add("active-gantt-seg");
      const tMid = Number(segEl.dataset.tMid || 0);
      if (onJumpToGanttTimeFn) {
        onJumpToGanttTimeFn(tMid, {
          opId: segEl.dataset.opId || "",
          channel: Number(segEl.dataset.ch || 1),
          tStart: Number(segEl.dataset.tStart || 0),
          tEnd: Number(segEl.dataset.tEnd || 0),
        });
      }
    });
  });

  box.querySelectorAll(".gantt-hit").forEach((hitEl) => {
    hitEl.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const tMid = Number(hitEl.dataset.tMid || 0);
      if (onJumpToGanttTimeFn) onJumpToGanttTimeFn(tMid, null);
    });
  });

  _wireFixtureAssemblyCardEvents(box, state);
  _wireShopfloor3dEditCardEvents(box, state);
  _wireCimcoLightCardEvents(box, state);
  _wireIso1832ToolingCardEvents(box, state);
  _wireTutorialsGalleryCardEvents(box, state);
  _wireGcodeKinSimCardEvents(box, state);
  _wireAdaptiveRestCardEvents(box, state);
  _wireStepDoctor2dCardEvents(box, state);
  _wireCuttingPhysicsCardEvents(box, state);
  _wireProbingCardEvents(box, state);
  _wireTrueShapeNestingCardEvents(box, state);
  _wireCadModelerCardEvents(box, state);
  _wireSwissTypeCardEvents(box, state);
  _wireSpecialStrategiesCardEvents(box, state);
  _wireRoboticsCamCardEvents(box, state);
}

function _renderSwissTypeCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.swissConfig || {
    machine_key: "citizen_l20_xii",
    bar_diameter_mm: 16,
    part_length_mm: 62,
    guide_bushing_enabled: true,
    channels_override: 3,
    active_channel: "$1",
  };
  state.swissConfig = cfg;
  const res = state.swissPayload || null;

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "Нажмите «Рассчитать цикл», чтобы построить 2/3-канальный Гантт синхронизации (!L / M200 / WAITM) и УП $1/$2/$3."
      : "Click Calculate to generate 2/3-channel synchronization Gantt (!L / M200 / WAITM) and $1/$2/$3 NC programs."
  }</div>`;

  if (res) {
    const totalT = Math.max(Number(res.parallel_cycle_time_sec || 0), 0.1);
    const chList = res.channels || [1, 2];
    const segs = res.segments || [];
    const barriers = res.sync_barriers || [];

    const lanesHtml = chList.map((chNum) => {
      const chSegs = segs.filter((s) => Number(s.channel) === Number(chNum));
      const bars = chSegs.map((s) => {
        const leftPct = Math.min(100, (Number(s.t_start) / totalT) * 100);
        const widthPct = Math.max(1.2, ((Number(s.t_end) - Number(s.t_start)) / totalT) * 100);
        const kindCls = s.kind === "parting" ? "gantt-sync" : s.kind === "bar_feed" ? "gantt-tool_change" : (s.kind === "pickoff" || s.kind === "back_work") ? "gantt-subspindle" : s.kind === "wait" ? "gantt-wait" : "gantt-cut";
        const tip = `$${chNum} ${s.op_name} [${s.tool_station || ""}] ${Number(s.t_start).toFixed(1)}-${Number(s.t_end).toFixed(1)}с`;
        return `<div class="gantt-seg ${kindCls}" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%" title="${escAttr(tip)}"></div>`;
      }).join("");
      const bLines = barriers
        .filter((b) => (b.channels || []).includes(chNum))
        .map((b) => {
          const xPct = Math.min(99.5, (Number(b.t_release) / totalT) * 100);
          return `<div class="gantt-barrier" style="left:${xPct.toFixed(2)}%" title="${escAttr(b.code)}: ${escAttr(b.label)} @ ${Number(b.t_release).toFixed(1)}с"></div>`;
        })
        .join("");
      return `
        <div class="gantt-lane">
          <div class="gantt-lane-lbl mono">$${chNum}</div>
          <div class="gantt-track">${bars}${bLines}</div>
        </div>`;
    }).join("");

    const utilLine = chList
      .map((c) => `$${c}: ${Number((res.utilization_by_channel || {})[c] || 0).toFixed(0)}%`)
      .join(" | ");
    const activeCh = (res.channel_programs && res.channel_programs[cfg.active_channel]) ? cfg.active_channel : "$1";
    const chTabs = chList
      .map((c) => {
        const key = `$${c}`;
        const cls = key === activeCh ? "swiss-ch-tab active" : "swiss-ch-tab";
        return `<button type="button" class="${cls}" data-swiss-ch="${key}">${key}</button>`;
      })
      .join("");
    const previewCode = String((res.channel_programs || {})[activeCh] || "");
    const verOk = res.verification && res.verification.valid;

    bodyHtml = `
      <div class="swiss-metrics mono">
        <div>${isRu ? "Цикл" : "Cycle"}: <strong>${Number(res.parallel_cycle_time_sec).toFixed(1)} с</strong> (${isRu ? "послед." : "serial"} ${Number(res.serial_cycle_time_sec).toFixed(1)} с, <strong>${Number(res.speedup_ratio).toFixed(2)}×</strong>)</div>
        <div>${utilLine} | ${isRu ? "Перехваты" : "Rechucks"}: <strong>${res.rechuck_count}</strong></div>
        <div>${isRu ? "Синхронизация" : "Sync"}: <span class="${verOk ? "ok-tag" : "err-tag"}">${verOk ? (isRu ? "Баланс ОК" : "Balanced OK") : (isRu ? "Ошибка" : "Mismatch")}</span> (${barriers.length} ${isRu ? "барьеров" : "barriers"})</div>
      </div>
      <div class="swiss-lanes">${lanesHtml}</div>
      <div class="gantt-axis mono">
        <span>0 с</span>
        <span>${(totalT * 0.5).toFixed(1)} с</span>
        <span>${totalT.toFixed(1)} с</span>
      </div>
      <div class="gantt-legend mono">
        <span><i class="gantt-dot gantt-cut"></i>${isRu ? "Резание" : "Cut"}</span>
        <span><i class="gantt-dot gantt-subspindle"></i>${isRu ? "Противошп." : "Sub-Sp."}</span>
        <span><i class="gantt-dot gantt-tool_change"></i>${isRu ? "Перехват" : "Rechuck"}</span>
        <span><i class="gantt-dot gantt-sync"></i>${isRu ? "Отрезка" : "Parting"}</span>
        <span><i class="gantt-dot gantt-wait"></i>${isRu ? "Ожидание" : "Wait"}</span>
      </div>
      <div class="swiss-code-bar">
        <div class="swiss-ch-tabs">${chTabs}</div>
        <span class="mono muted-note">${escAttr(res.dialect).toUpperCase()}</span>
      </div>
      <pre class="swiss-gcode-preview mono">${escAttr(previewCode.split("\n").slice(0, 26).join("\n"))}</pre>
    `;
  }

  return `
    <div id="swissTypeCard" class="stat-card gantt-card swiss-card">
      <div class="gantt-hdr">
        <strong>${isRu ? "Автомат продольного точения (Swiss-Type)" : "Swiss-Type Multi-Channel Lathe"}</strong>
        <span class="pill mono">${res ? `${res.channels.length} ${isRu ? "кан." : "ch"}` : "2/3 кан."}</span>
      </div>
      <div class="swiss-controls">
        <select id="swissPresetSelect" class="swiss-select" title="${isRu ? "Станок Swiss-Type" : "Swiss Machine"}">
          <option value="citizen_l20_xii"${cfg.machine_key === "citizen_l20_xii" ? " selected" : ""}>Citizen Cincom L20-XII (3 кан., !L)</option>
          <option value="citizen_l32_xii"${cfg.machine_key === "citizen_l32_xii" ? " selected" : ""}>Citizen Cincom L32-XII (3 кан., Ø32)</option>
          <option value="star_sr20r_iv"${cfg.machine_key === "star_sr20r_iv" ? " selected" : ""}>Star SR-20R IV (2 кан., M200/!L)</option>
          <option value="star_sr32j_iii"${cfg.machine_key === "star_sr32j_iii" ? " selected" : ""}>Star SR-32J III (2 кан., Ø32)</option>
          <option value="tsugami_b0205"${cfg.machine_key === "tsugami_b0205" ? " selected" : ""}>Tsugami B0205-III (2 кан., M500)</option>
          <option value="tsugami_ss327"${cfg.machine_key === "tsugami_ss327" ? " selected" : ""}>Tsugami SS327-5AX (3 кан., Ø32)</option>
          <option value="sinumerik_swiss_3ch"${cfg.machine_key === "sinumerik_swiss_3ch" ? " selected" : ""}>Sinumerik 840D sl (3 кан., WAITM)</option>
        </select>
        <div class="swiss-row">
          <label class="swiss-lbl">${isRu ? "Ø прутка" : "Bar Ø"} <input id="swissBarInput" type="number" min="3" max="42" step="1" value="${Number(cfg.bar_diameter_mm || 16)}" /></label>
          <label class="swiss-lbl">${isRu ? "Длина" : "Length"} <input id="swissLenInput" type="number" min="8" max="240" step="2" value="${Number(cfg.part_length_mm || 62)}" /></label>
          <label class="swiss-chk"><input id="swissGbCheck" type="checkbox"${cfg.guide_bushing_enabled !== false ? " checked" : ""} /> ${isRu ? "Втулка" : "Guide B."}</label>
        </div>
        <button id="btnRunSwissPlan" type="button" class="swiss-run-btn">${isRu ? "Рассчитать цикл и синхронизацию" : "Calculate Swiss Cycle & Sync"}</button>
      </div>
      ${bodyHtml}
    </div>
  `;
}

function _wireSwissTypeCardEvents(box, state) {
  const runBtn = box.querySelector("#btnRunSwissPlan");
  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      const mKey = String(box.querySelector("#swissPresetSelect")?.value || "citizen_l20_xii");
      const barD = Math.max(3, Number(box.querySelector("#swissBarInput")?.value || 16));
      const partL = Math.max(8, Number(box.querySelector("#swissLenInput")?.value || 62));
      const gbOn = Boolean(box.querySelector("#swissGbCheck")?.checked);
      state.swissConfig = {
        ...(state.swissConfig || {}),
        machine_key: mKey,
        bar_diameter_mm: barD,
        part_length_mm: partL,
        guide_bushing_enabled: gbOn,
      };
      runBtn.disabled = true;
      try {
        const resp = await fetch("/api/swiss/plan-and-post", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            machine_key: mKey,
            part_spec: {
              bar_diameter_mm: barD,
              part_length_mm: partL,
              guide_bushing_enabled: gbOn,
              turned_steps: [
                [Number((barD * 0.72).toFixed(1)), Number((partL * 0.38).toFixed(1))],
                [Number((barD * 0.88).toFixed(1)), Number((partL * 0.42).toFixed(1))],
              ],
            },
          }),
        });
        if (resp.ok) {
          state.swissPayload = await resp.json();
          renderSimReport(state);
        }
      } finally {
        runBtn.disabled = false;
      }
    });
  }
  box.querySelectorAll(".swiss-ch-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.swissConfig) state.swissConfig = {};
      state.swissConfig.active_channel = btn.dataset.swissCh || "$1";
      renderSimReport(state);
    });
  });
}

function _renderSpecialStrategiesCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.specialStrategyConfig || { mode: "wire_edm_4axis", dialect: "fanuc" };
  state.specialStrategyConfig = cfg;
  const res = state.specialStrategyPayload || null;

  let summaryHtml = `<div class="muted-note">${
    isRu
      ? "Расчёт 5X импеллеров/портов (Rust BVH), 4X Wire EDM XYUV, 5X лазера/плазмы и зуботочения ГОСТ 13755-81."
      : "Run 5X Impeller/Port (Rust BVH), 4X Wire EDM XYUV, 5X Laser/Plasma, or GOST 13755 Gear Skiving."
  }</div>`;

  if (res) {
    const mode = res._mode || cfg.mode;
    let metrics = "";
    if (mode === "wire_edm_4axis") {
      const edmSim = state.wireEdm3DSim || null;
      const slugHtml = edmSim
        ? `<div>${isRu ? "Вырезка (Slug)" : "Slug"}: <strong>${Number(edmSim.slug?.volume_mm3 || 0).toFixed(0)} мм³ (${Number(edmSim.slug?.mass_g || 0).toFixed(1)} г)</strong> · <span class="${edmSim.slug?.slug_detached ? "warn-tag" : "ok-tag"}">${
            edmSim.slug?.slug_detached
              ? (isRu ? "Выпадение (отрезан)" : "Detached (drop)")
              : (isRu ? "Удержан перемычкой" : "Held by glue tabs")
          }</span></div>
           <div>${isRu ? "Линейч. рез" : "Ruled cut"}: <strong>${Number(edmSim.ruled_surface_area_mm2 || 0).toFixed(0)} мм²</strong> | |U|/|V|: <strong>${Number(edmSim.max_abs_u_mm || 0).toFixed(2)}/${Number(edmSim.max_abs_v_mm || 0).toFixed(2)} мм</strong> <span class="${edmSim.uv_within_limits ? "ok-tag" : "err-tag"}">${edmSim.uv_within_limits ? "OK" : "LIM"}</span></div>`
        : "";
      const wireMax = Math.max(0, (edmSim?.wire_guides?.length || 1) - 1);
      const wirePos = Math.max(0, Math.min(wireMax, Number(state.wireEdmGuideIdx || 0)));
      const edmCtrlHtml = `
        <div class="v46-btn-row" style="margin-top:5px">
          <button id="btnWireEdmSim3D" type="button" class="mini-btn pb-btn-primary">${isRu ? "3D-симуляция XYUV + Slug" : "3D XYUV + Slug Sim"}</button>
          <label style="display:inline-flex;align-items:center;gap:4px;font-size:11px;cursor:pointer">
            <input id="chkWireEdmCutTabs" type="checkbox"${state.wireEdmCutTabs ? " checked" : ""}/>
            <span>${isRu ? "Отрезать перемычку" : "Cut glue tabs"}</span>
          </label>
          ${edmSim ? `<button id="btnWireEdmExit3D" type="button" class="mini-btn">${isRu ? "В CAD-сцену" : "Exit 3D"}</button>` : ""}
        </div>
        ${
          edmSim
            ? `<label style="display:flex;align-items:center;gap:6px;margin-top:4px;font-size:11px"><span>${isRu ? "Проволока" : "Wire"}:</span><input id="wireEdmGuideRange" type="range" min="0" max="${wireMax}" value="${wirePos}" style="flex:1"/><strong id="wireEdmGuideLbl">${wirePos}/${wireMax}</strong></label>`
            : ""
        }
      `;
      metrics = `<div>${isRu ? "Конус макс." : "Max taper"}: <strong>${res.max_achieved_taper_deg}°</strong> | ${isRu ? "Проходов" : "Passes"}: <strong>${res.total_passes}</strong> | ${isRu ? "Перемычка" : "Tab"}: <strong>${res.tab_width_mm} мм</strong></div>
                 <div>${isRu ? "Контроль" : "Audit"}: <span class="${res.verification_valid ? "ok-tag" : "err-tag"}">${res.verification_valid ? "OK" : "ERR"}</span> | ${isRu ? "Цикл" : "Cycle"}: ${res.estimated_cycle_time_sec} с</div>${slugHtml}${edmCtrlHtml}`;
    } else if (mode === "laser_plasma_5axis") {
      metrics = `<div>${isRu ? "Пробивка" : "Pierce"}: <strong>${res.pierce_height_mm} мм / ${res.pierce_delay_sec} с</strong> | ${isRu ? "Зазор" : "Standoff"}: <strong>${res.standoff_mm} мм</strong></div>
                 <div>${isRu ? "Мощность" : "Power"}: <strong>${res.min_corner_power_w}..${res.nominal_power_w} Вт</strong> | ${isRu ? "Газ" : "Gas"}: ${escAttr(res.assist_gas)}</div>`;
    } else if (mode === "gear_skiving") {
      const g = res.geometry || {};
      metrics = `<div><strong>${escAttr(g.standard || "ГОСТ 13755-81")}</strong>: m=${g.module_normal_mm}, z=${g.teeth_work}/${g.teeth_tool}, d=${g.pitch_diameter_mm} мм, Σ=${g.crossed_axis_angle_sigma_deg}°</div>
                 <div>${isRu ? "Синхронизация" : "Sync"}: <span class="${res.sync_verified ? "ok-tag" : "err-tag"}">${res.sync_verified ? "OK" : "ERR"}</span> | ${isRu ? "Проходов" : "Passes"}: ${(res.passes || []).length} | ${res.work_rpm}/${res.tool_rpm} об/мин</div>`;
    } else if (mode === "impeller_5axis") {
      metrics = `<div>Rust BVH: <strong>${res.bvh_triangle_count}</strong> треуг. | ${isRu ? "Коллизии" : "Collisions"}: <span class="${res.bvh_collisions === 0 ? "ok-tag" : "err-tag"}">${res.bvh_collisions}</span></div>
                 <div>${isRu ? "Точек" : "Pts"}: ${res.total_points} | ${isRu ? "Гребешок" : "Scallop"}: ${res.achieved_scallop_mm} мм | ${res.estimated_cycle_time_sec} с</div>`;
    } else if (mode === "port_5axis") {
      metrics = `<div>Rust BVH: <strong>${res.bvh_triangle_count}</strong> треуг. | ${isRu ? "Коллизии шейки" : "Shank hits"}: <span class="${res.shank_collisions === 0 ? "ok-tag" : "err-tag"}">${res.shank_collisions}</span></div>
                 <div>${isRu ? "Нахлёст" : "Overlap"}: <strong>${res.overlap_mm} мм</strong> (${res.inlet_points}+${res.outlet_points} ${isRu ? "т." : "pts"})</div>`;
    }
    const gcodeHead = String(res.gcode || "").split("\n").slice(0, 18).join("\n");
    summaryHtml = `
      <div class="swiss-metrics mono">${metrics}</div>
      <pre class="swiss-gcode-preview mono">${escAttr(gcodeHead)}</pre>
    `;
  }

  return `
    <div id="specialStrategiesCard" class="stat-card gantt-card swiss-card">
      <div class="gantt-hdr">
        <strong>${isRu ? "Спец-стратегии цеха (5X / Эрозия / Зубья)" : "Special Shop Strategies (5X / EDM / Gear)"}</strong>
        <span class="pill mono">v0.9.8</span>
      </div>
      <div class="swiss-controls">
        <select id="specialStrategySelect" class="swiss-select">
          <option value="wire_edm_4axis"${cfg.mode === "wire_edm_4axis" ? " selected" : ""}>4X Wire EDM XYUV (Fanuc / Agie / Mitsubishi / Sodick)</option>
          <option value="laser_plasma_5axis"${cfg.mode === "laser_plasma_5axis" ? " selected" : ""}>5X Лазер / Плазма по нормали (вырез трубы)</option>
          <option value="gear_skiving"${cfg.mode === "gear_skiving" ? " selected" : ""}>Зубофрезерование Gear Skiving (ГОСТ 13755-81)</option>
          <option value="impeller_5axis"${cfg.mode === "impeller_5axis" ? " selected" : ""}>5X Импеллер / Блиск / Лопатки (Rust BVH)</option>
          <option value="port_5axis"${cfg.mode === "port_5axis" ? " selected" : ""}>5X Порты ГБЦ / Внутренние каналы (Rust BVH)</option>
        </select>
        <button id="btnRunSpecialStrategy" type="button" class="swiss-run-btn">${isRu ? "Рассчитать спец-стратегию и УП" : "Calculate Special Strategy & NC"}</button>
      </div>
      ${summaryHtml}
    </div>
  `;
}

function _wireSpecialStrategiesCardEvents(box, state) {
  const btn = box.querySelector("#btnRunSpecialStrategy");
  if (!btn) return;
  btn.addEventListener("click", async () => {
    const mode = String(box.querySelector("#specialStrategySelect")?.value || "wire_edm_4axis");
    state.specialStrategyConfig = { ...(state.specialStrategyConfig || {}), mode };
    const endpointMap = {
      wire_edm_4axis: ["/api/cam/wire-edm-4axis", { taper_deg: 4.5, skim_passes: 2, tab_width_mm: 1.2, dialect: "fanuc" }],
      laser_plasma_5axis: ["/api/cam/laser-plasma-5axis", { process: "fiber_laser", surface_kind: "tube_cutout", dialect: "sinumerik" }],
      gear_skiving: ["/api/cam/gear-skiving", { module_mm: 2.5, teeth_work: 32, teeth_tool: 20, helix_angle_tool_deg: 20.0, dialect: "sinumerik" }],
      impeller_5axis: ["/api/cam/impeller-5axis", { blade_count: 7, tool_diameter_mm: 6.0, dialect: "sinumerik" }],
      port_5axis: ["/api/cam/port-5axis", { port_length_mm: 95.0, bend_angle_deg: 48.0, dialect: "sinumerik" }],
    };
    const [url, payload] = endpointMap[mode] || endpointMap.wire_edm_4axis;
    btn.disabled = true;
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (resp.ok) {
        const data = await resp.json();
        data._mode = mode;
        state.specialStrategyPayload = data;
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  const runWireEdmSim3D = async (focusCam = true) => {
    const cutTabs = Boolean(box.querySelector("#chkWireEdmCutTabs")?.checked ?? state.wireEdmCutTabs);
    state.wireEdmCutTabs = cutTabs;
    const resp = await fetch("/api/cam/wire-edm-4axis/simulate-3d", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        taper_deg: 6.0,
        z_upper_mm: 32.0,
        skim_passes: 2,
        tab_width_mm: 1.4,
        dialect: "fanuc",
        cut_tabs: cutTabs,
      }),
    });
    if (resp.ok) {
      const simData = await resp.json();
      state.wireEdm3DSim = simData;
      state.wireEdmGuideIdx = Number(state.wireEdmGuideIdx || 0);
      renderWireEdm3DSimulation(simData, state.wireEdmGuideIdx, focusCam);
      renderSimReport(state);
    }
  };

  box.querySelector("#btnWireEdmSim3D")?.addEventListener("click", async (ev) => {
    const b = ev.currentTarget;
    b.disabled = true;
    try {
      await runWireEdmSim3D(true);
    } finally {
      b.disabled = false;
    }
  });
  box.querySelector("#chkWireEdmCutTabs")?.addEventListener("change", async () => {
    state.wireEdmCutTabs = Boolean(box.querySelector("#chkWireEdmCutTabs")?.checked);
    if (state.wireEdm3DSim) {
      await runWireEdmSim3D(false);
    }
  });
  box.querySelector("#wireEdmGuideRange")?.addEventListener("input", (ev) => {
    const idx = Number(ev.target?.value || 0);
    state.wireEdmGuideIdx = idx;
    const lbl = box.querySelector("#wireEdmGuideLbl");
    if (lbl && state.wireEdm3DSim?.wire_guides) {
      lbl.textContent = `${idx}/${Math.max(0, state.wireEdm3DSim.wire_guides.length - 1)}`;
    }
    if (state.wireEdm3DSim) {
      renderWireEdm3DSimulation(state.wireEdm3DSim, idx, false);
    }
  });
  box.querySelector("#btnWireEdmExit3D")?.addEventListener("click", () => {
    clearWireEdm3DSimulation();
  });
}

function _buildRoboticsJointsSvg(traj, frameIdx) {
  const wps = traj?.waypoints || [];
  if (wps.length < 2) return "";
  const W = 286;
  const H = 96;
  const padL = 22;
  const padR = 6;
  const padT = 8;
  const padB = 14;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const colors = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2"];
  let polylines = "";
  for (let j = 0; j < 6; j++) {
    const pts = wps.map((w, i) => {
      const x = padL + (i / (wps.length - 1)) * plotW;
      const deg = Math.max(-180, Math.min(180, Number((w.joints_deg || [])[j] || 0)));
      const y = padT + (1 - (deg + 180) / 360) * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    polylines += `<polyline fill="none" stroke="${colors[j]}" stroke-width="1.25" points="${pts}" />`;
  }

  // Singularity risk curve (0..1 -> bottom..top, dashed crimson)
  const riskPts = wps.map((w, i) => {
    const x = padL + (i / (wps.length - 1)) * plotW;
    const r = Math.max(0, Math.min(1, Number(w.singularity_risk || 0)));
    const y = padT + (1 - r) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");

  const curX = padL + (Math.max(0, Math.min(wps.length - 1, frameIdx)) / (wps.length - 1)) * plotW;
  const midY = padT + plotH * 0.5;
  return `
    <svg class="robotics-chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="#cbd5e1" stroke-width="0.6" />
      <line x1="${padL}" y1="${midY}" x2="${W - padR}" y2="${midY}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="0.7" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="#cbd5e1" stroke-width="0.6" />
      <text x="2" y="${padT + 4}" font-size="7" fill="#64748b">+180°</text>
      <text x="6" y="${midY + 2}" font-size="7" fill="#64748b">0°</text>
      <text x="2" y="${padT + plotH}" font-size="7" fill="#64748b">-180°</text>
      ${polylines}
      <polyline fill="none" stroke="#b91c1c" stroke-width="1.4" stroke-dasharray="3,2" points="${riskPts}" />
      <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${padT + plotH}" stroke="#0f172a" stroke-width="1.2" />
    </svg>
  `;
}

function _renderRoboticsCamCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.roboticsConfig || {
    robot_key: "kuka_kr60_3",
    process: "milling_6_8x",
    dialect: "",
    track_enabled: true,
    turntable_enabled: true,
    include_reachability_map: true,
    frameIdx: 0,
    activeFile: "",
  };
  state.roboticsConfig = cfg;
  const res = state.roboticsPayload || null;

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "6-осевая DH-кинематика + E1/E2, обход сингулярностей, карта достижимости 3D, Rust BVH и посты KRL / RAPID / Fanuc LS / INFORM / URScript."
      : "6-axis DH kinematics + E1/E2, singularity avoidance, 3D reachability map, Rust BVH, and KRL/RAPID/Fanuc LS/INFORM/URScript posts."
  }</div>`;

  if (res) {
    const tr = res.trajectory || {};
    const col = res.collisions || {};
    const post = res.post || {};
    const ver = post.verification || {};
    const wps = tr.waypoints || [];
    const fIdx = Math.max(0, Math.min(Math.max(0, wps.length - 1), Number(cfg.frameIdx || 0)));
    const wp = wps[fIdx] || {};
    const q = wp.joints_deg || [0, 0, 0, 0, 0, 0];
    const fileKeys = Object.keys(post.files || {});
    const activeFn = (post.files && post.files[cfg.activeFile]) ? cfg.activeFile : (post.primary_filename || fileKeys[0] || "");
    const codeText = String((post.files || {})[activeFn] || post.primary_code || "");
    const fileTabs = fileKeys
      .map((fn) => `<button type="button" class="swiss-ch-tab${fn === activeFn ? " active" : ""}" data-robot-file="${escAttr(fn)}">${escAttr(fn)}</button>`)
      .join("");
    const chartSvg = _buildRoboticsJointsSvg(tr, fIdx);
    const reachTxt = res.reachability
      ? `${res.reachability.reachable_percent}% (${res.reachability.sweet_spot_cells}/${res.reachability.total_cells})`
      : "—";

    bodyHtml = `
      <div class="swiss-metrics mono">
        <div>${isRu ? "Достижимость" : "Reach"}: <span class="${tr.all_reachable ? "ok-tag" : "err-tag"}">${tr.reachable_count}/${tr.waypoint_count}</span> | ${isRu ? "Карта 3D" : "3D Map"}: <strong>${reachTxt}</strong></div>
        <div>${isRu ? "Коллизии BVH" : "BVH Collisions"}: <span class="${col.collision_free ? "ok-tag" : "err-tag"}">${col.collision_count ?? 0}</span> | ${isRu ? "Сингулярн." : "Sing."}: <strong>${tr.singularity_warnings_initial}→${tr.singularity_warnings_final}</strong></div>
        <div>${isRu ? "Код" : "Post"} (${escAttr(res.dialect).toUpperCase()}): <span class="${ver.valid ? "ok-tag" : "err-tag"}">${ver.valid ? "OK" : "ERR"}</span> | ${isRu ? "Цикл" : "Cycle"}: <strong>${tr.estimated_cycle_time_sec} с</strong></div>
      </div>
      <div class="robotics-anim-row">
        <button id="btnRobotPlayToggle" type="button" class="swiss-ch-tab">${state._robotPlaying ? (isRu ? "Пауза" : "Pause") : (isRu ? "Пуск 3D" : "Play 3D")}</button>
        <input id="robotFrameSlider" type="range" min="0" max="${Math.max(0, wps.length - 1)}" value="${fIdx}" class="robotics-slider" />
        <span class="mono" style="font-size:10px">${fIdx + 1}/${wps.length}</span>
      </div>
      <div class="robotics-joints-readout mono">
        J1:${Number(q[0]).toFixed(1)}° J2:${Number(q[1]).toFixed(1)}° J3:${Number(q[2]).toFixed(1)}° J4:${Number(q[3]).toFixed(1)}° J5:${Number(q[4]).toFixed(1)}° J6:${Number(q[5]).toFixed(1)}° | E1:${Number(wp.e1_mm || 0).toFixed(0)}мм E2:${Number(wp.e2_deg || 0).toFixed(1)}°
      </div>
      <div class="robotics-chart-wrap">
        <div class="robotics-chart-hdr mono">
          <span>${isRu ? "График осей J1..J6 и риск сингулярности" : "Joints J1..J6 & Singularity Risk"}</span>
          <span style="color:#b91c1c">- - ${isRu ? "сингулярн." : "singularity"}</span>
        </div>
        ${chartSvg}
        <div class="gantt-legend mono">
          <span><i class="gantt-dot" style="background:#2563eb"></i>J1</span>
          <span><i class="gantt-dot" style="background:#059669"></i>J2</span>
          <span><i class="gantt-dot" style="background:#d97706"></i>J3</span>
          <span><i class="gantt-dot" style="background:#7c3aed"></i>J4</span>
          <span><i class="gantt-dot" style="background:#dc2626"></i>J5</span>
          <span><i class="gantt-dot" style="background:#0891b2"></i>J6</span>
        </div>
      </div>
      <div class="swiss-code-bar">
        <div class="swiss-ch-tabs">${fileTabs}</div>
        <button id="btnRobotExit3D" type="button" class="swiss-ch-tab">${isRu ? "К детали" : "Back to CNC"}</button>
      </div>
      <pre class="swiss-gcode-preview mono">${escAttr(codeText.split("\n").slice(0, 22).join("\n"))}</pre>
    `;
  }

  return `
    <div id="roboticsCamCard" class="stat-card gantt-card swiss-card">
      <div class="gantt-hdr">
        <strong>${isRu ? "Промышленная робототехника (Robotics 6–8X)" : "Industrial Robotics CAM (6–8X)"}</strong>
        <span class="pill mono">6–8X</span>
      </div>
      <div class="swiss-controls">
        <select id="robotModelSelect" class="swiss-select" title="${isRu ? "Промышленный робот" : "Industrial Robot"}">
          <option value="kuka_kr60_3"${cfg.robot_key === "kuka_kr60_3" ? " selected" : ""}>KUKA KR 60-3 (60 кг, 2033 мм, KRL)</option>
          <option value="kuka_kr210_r2700"${cfg.robot_key === "kuka_kr210_r2700" ? " selected" : ""}>KUKA KR 210 R2700-2 (210 кг, 2701 мм, KRL)</option>
          <option value="abb_irb6700_200"${cfg.robot_key === "abb_irb6700_200" ? " selected" : ""}>ABB IRB 6700-200/2.60 (200 кг, RAPID)</option>
          <option value="abb_irb2600_20"${cfg.robot_key === "abb_irb2600_20" ? " selected" : ""}>ABB IRB 2600-20/1.65 (20 кг, RAPID)</option>
          <option value="fanuc_m20id_25"${cfg.robot_key === "fanuc_m20id_25" ? " selected" : ""}>Fanuc M-20iD/25 (25 кг, Fanuc LS)</option>
          <option value="fanuc_r2000ic_210f"${cfg.robot_key === "fanuc_r2000ic_210f" ? " selected" : ""}>Fanuc R-2000iC/210F (210 кг, Fanuc LS)</option>
          <option value="yaskawa_gp50"${cfg.robot_key === "yaskawa_gp50" ? " selected" : ""}>Yaskawa Motoman GP50 (50 кг, INFORM)</option>
          <option value="ur10e"${cfg.robot_key === "ur10e" ? " selected" : ""}>Universal Robots UR10e (12.5 кг, URScript)</option>
        </select>
        <div class="swiss-row">
          <select id="robotProcessSelect" class="swiss-select" style="flex:1">
            <option value="milling_6_8x"${cfg.process === "milling_6_8x" ? " selected" : ""}>${isRu ? "6–8X Фрезеровка" : "6-8X Milling"}</option>
            <option value="welding"${cfg.process === "welding" ? " selected" : ""}>${isRu ? "Сварка (weave + углы)" : "Welding (weave)"}</option>
            <option value="waam_ded"${cfg.process === "waam_ded" ? " selected" : ""}>${isRu ? "WAAM / DED наплавка" : "WAAM / DED Additive"}</option>
            <option value="grinding_polishing"${cfg.process === "grinding_polishing" ? " selected" : ""}>${isRu ? "Шлифовка / полировка" : "Grinding / Polishing"}</option>
            <option value="painting"${cfg.process === "painting" ? " selected" : ""}>${isRu ? "Покраска / напыление" : "Spray Painting"}</option>
          </select>
          <select id="robotDialectSelect" class="swiss-select" style="width:105px">
            <option value=""${!cfg.dialect ? " selected" : ""}>${isRu ? "Авто-пост" : "Auto post"}</option>
            <option value="krl"${cfg.dialect === "krl" ? " selected" : ""}>KUKA KRL</option>
            <option value="rapid"${cfg.dialect === "rapid" ? " selected" : ""}>ABB RAPID</option>
            <option value="fanuc_ls"${cfg.dialect === "fanuc_ls" ? " selected" : ""}>Fanuc LS</option>
            <option value="inform"${cfg.dialect === "inform" ? " selected" : ""}>INFORM</option>
            <option value="urscript"${cfg.dialect === "urscript" ? " selected" : ""}>URScript</option>
          </select>
        </div>
        <div class="swiss-row">
          <label class="swiss-chk"><input id="robotTrackCheck" type="checkbox"${cfg.track_enabled ? " checked" : ""} /> ${isRu ? "Трек E1" : "Track E1"}</label>
          <label class="swiss-chk"><input id="robotTurntableCheck" type="checkbox"${cfg.turntable_enabled ? " checked" : ""} /> ${isRu ? "Стол E2" : "Table E2"}</label>
          <label class="swiss-chk"><input id="robotReachCheck" type="checkbox"${cfg.include_reachability_map !== false ? " checked" : ""} /> ${isRu ? "Карта достиж." : "Reach Map"}</label>
        </div>
        <button id="btnRunRoboticsPlan" type="button" class="swiss-run-btn">${isRu ? "Рассчитать 6–8X, карту и 3D-робота" : "Calculate 6-8X, Reach Map & 3D Robot"}</button>
      </div>
      ${bodyHtml}
    </div>
  `;
}

function _wireRoboticsCamCardEvents(box, state) {
  const runBtn = box.querySelector("#btnRunRoboticsPlan");
  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      const robot_key = String(box.querySelector("#robotModelSelect")?.value || "kuka_kr60_3");
      const process = String(box.querySelector("#robotProcessSelect")?.value || "milling_6_8x");
      const dialect = String(box.querySelector("#robotDialectSelect")?.value || "");
      const track_enabled = Boolean(box.querySelector("#robotTrackCheck")?.checked);
      const turntable_enabled = Boolean(box.querySelector("#robotTurntableCheck")?.checked);
      const include_reachability_map = Boolean(box.querySelector("#robotReachCheck")?.checked);
      state.roboticsConfig = {
        robot_key,
        process,
        dialect,
        track_enabled,
        turntable_enabled,
        include_reachability_map,
        frameIdx: 0,
        activeFile: "",
      };
      if (state._robotTimer) {
        clearInterval(state._robotTimer);
        state._robotTimer = null;
        state._robotPlaying = false;
      }
      runBtn.disabled = true;
      try {
        const body = {
          robot_key,
          process,
          include_reachability_map,
          external_axes: {
            track_enabled,
            turntable_enabled,
            turntable_center_mm: [1050.0, 0.0, 500.0],
          },
        };
        if (dialect) body.dialect = dialect;
        const resp = await fetch("/api/robotics/plan-and-post", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        if (resp.ok) {
          state.roboticsPayload = await resp.json();
          const midIdx = Math.min(Math.floor((state.roboticsPayload.trajectory?.waypoints?.length || 1) * 0.35), Math.max(0, (state.roboticsPayload.trajectory?.waypoints?.length || 1) - 1));
          state.roboticsConfig.frameIdx = midIdx;
          renderRoboticsCell3D(state.roboticsPayload, midIdx, {
            showReachability: include_reachability_map,
            focusCamera: true,
          });
          renderSimReport(state);
        }
      } finally {
        runBtn.disabled = false;
      }
    });
  }

  const slider = box.querySelector("#robotFrameSlider");
  if (slider && state.roboticsPayload) {
    slider.addEventListener("input", () => {
      const idx = Number(slider.value || 0);
      state.roboticsConfig.frameIdx = idx;
      renderRoboticsCell3D(state.roboticsPayload, idx, {
        showReachability: state.roboticsConfig.include_reachability_map !== false,
        focusCamera: false,
      });
      renderSimReport(state);
    });
  }

  const playBtn = box.querySelector("#btnRobotPlayToggle");
  if (playBtn && state.roboticsPayload) {
    playBtn.addEventListener("click", () => {
      if (state._robotTimer) {
        clearInterval(state._robotTimer);
        state._robotTimer = null;
        state._robotPlaying = false;
        renderSimReport(state);
        return;
      }
      state._robotPlaying = true;
      const wps = state.roboticsPayload.trajectory?.waypoints || [];
      state._robotTimer = setInterval(() => {
        if (!state.roboticsPayload || !wps.length) return;
        state.roboticsConfig.frameIdx = ((state.roboticsConfig.frameIdx || 0) + 1) % wps.length;
        renderRoboticsCell3D(state.roboticsPayload, state.roboticsConfig.frameIdx, {
          showReachability: state.roboticsConfig.include_reachability_map !== false,
          focusCamera: false,
        });
        const sl = document.getElementById("robotFrameSlider");
        if (sl) sl.value = String(state.roboticsConfig.frameIdx);
      }, 140);
      renderSimReport(state);
    });
  }

  const exitBtn = box.querySelector("#btnRobotExit3D");
  if (exitBtn) {
    exitBtn.addEventListener("click", () => {
      if (state._robotTimer) {
        clearInterval(state._robotTimer);
        state._robotTimer = null;
        state._robotPlaying = false;
      }
      clearRoboticsCell3D();
    });
  }

  box.querySelectorAll("[data-robot-file]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.roboticsConfig.activeFile = btn.dataset.robotFile || "";
      renderSimReport(state);
    });
  });
}

// =============================================================================
// Built-in Parametric 2D/3D CAD Modeler Card (OpenCASCADE)
// =============================================================================

function _buildCadSketchSvg(solvedSketches) {
  const sk = (solvedSketches || [])[0];
  if (!sk || !Array.isArray(sk.entities) || !sk.entities.length) return "";
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const e of sk.entities) {
    for (const pt of (e.preview_polyline || [])) {
      minX = Math.min(minX, pt[0]);
      maxX = Math.max(maxX, pt[0]);
      minY = Math.min(minY, pt[1]);
      maxY = Math.max(maxY, pt[1]);
    }
  }
  if (!Number.isFinite(minX)) return "";
  const pad = Math.max(8, Math.max(maxX - minX, maxY - minY) * 0.14);
  const vx = minX - pad;
  const vy = minY - pad;
  const vw = Math.max(10, (maxX - minX) + 2 * pad);
  const vh = Math.max(10, (maxY - minY) + 2 * pad);

  const paths = sk.entities.map((e) => {
    const pts = (e.preview_polyline || []).map((p) => `${p[0].toFixed(2)},${(-p[1]).toFixed(2)}`).join(" ");
    const stroke = e.construction ? "#94a3b8" : "#0f4c81";
    const dash = e.construction ? ' stroke-dasharray="3,2"' : "";
    return `<polyline fill="${e.construction ? "none" : "rgba(15,76,129,0.08)"}" stroke="${stroke}" stroke-width="${(vw * 0.012).toFixed(2)}"${dash} points="${pts}" />`;
  }).join("");

  return `
    <svg class="cad-sketch-svg" viewBox="${vx.toFixed(1)} ${(-maxY - pad).toFixed(1)} ${vw.toFixed(1)} ${vh.toFixed(1)}" preserveAspectRatio="xMidYMid meet">
      <line x1="${vx.toFixed(1)}" y1="0" x2="${(vx + vw).toFixed(1)}" y2="0" stroke="#cbd5e1" stroke-width="${(vw * 0.006).toFixed(2)}" />
      <line x1="0" y1="${(-maxY - pad).toFixed(1)}" x2="0" y2="${(-minY + pad).toFixed(1)}" stroke="#cbd5e1" stroke-width="${(vw * 0.006).toFixed(2)}" />
      ${paths}
    </svg>
  `;
}

function _renderCadModelerCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.cadConfig || { preset_key: "flange_bracket", document: null };
  state.cadConfig = cfg;
  const res = state.cadBuildPayload || null;

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "Постройте 2D/3D-деталь на OpenCASCADE (Extrude, Cut, Revolve, Fillet, Chamfer, Hole, массивы) и передайте в CAM одним кликом."
      : "Build a parametric 2D/3D OpenCASCADE model and send it to CAM in one click."
  }</div>`;

  if (res && cfg.document) {
    const doc = cfg.document;
    const paramsEntries = Object.entries(doc.parameters || {});
    const paramsHtml = paramsEntries
      .map(
        ([k, v]) => `
        <label class="cad-param-chip mono">
          <span>${escAttr(k)}</span>
          <input type="number" step="1" class="cad-param-input" data-cad-param="${escAttr(k)}" value="${Number(v)}" />
        </label>`
      )
      .join("");

    const treeHtml = (doc.features || [])
      .map((f, idx) => {
        const st = (res.feature_statuses || [])[idx] || {};
        return `
          <div class="cad-tree-row">
            <label class="cad-tree-chk">
              <input type="checkbox" class="cad-feat-toggle" data-cad-fidx="${idx}"${f.enabled !== false ? " checked" : ""} />
              <span>${escAttr(f.name)}</span>
            </label>
            <span class="mono muted-note">${escAttr(st.message || f.kind)}</span>
          </div>`;
      })
      .join("");

    const skSvg = _buildCadSketchSvg(res.solved_sketches);
    const sz = res.size_mm || [0, 0, 0];

    bodyHtml = `
      <div class="swiss-metrics mono">
        <div>${isRu ? "Габариты" : "Size"}: <strong>${sz[0]}×${sz[1]}×${sz[2]} мм</strong> | V=<strong>${(Number(res.volume_mm3 || 0) / 1000).toFixed(1)} см³</strong></div>
        <div>B-Rep: <strong>${res.face_count}</strong> ${isRu ? "гр." : "faces"} / <strong>${res.edge_count}</strong> ${isRu ? "рёб." : "edges"} | <span class="${res.valid ? "ok-tag" : "err-tag"}">${res.valid ? "OK" : "ERR"}</span></div>
      </div>
      <div class="cad-section-lbl">${isRu ? "Параметры модели (мм)" : "Parameters (mm)"}</div>
      <div class="cad-params-grid">${paramsHtml}</div>
      ${skSvg ? `<div class="cad-sketch-wrap"><div class="robotics-chart-hdr mono"><span>${isRu ? "2D-эскиз" : "2D Sketch"}: ${escAttr((res.solved_sketches[0] || {}).name || "")}</span><span>${escAttr((res.solved_sketches[0] || {}).plane || "XY")}</span></div>${skSvg}</div>` : ""}
      <div class="cad-section-lbl">${isRu ? "Дерево построений 3D" : "3D Feature Tree"}</div>
      <div class="cad-tree-list">${treeHtml}</div>
      <div class="swiss-row" style="margin-top:5px">
        <button id="btnCadAddHole" type="button" class="swiss-ch-tab">+ ${isRu ? "Отверстие" : "Hole"}</button>
        <button id="btnCadRebuild" type="button" class="swiss-ch-tab">${isRu ? "Перестроить" : "Rebuild"}</button>
        <button id="btnCadExit3D" type="button" class="swiss-ch-tab">${isRu ? "К детали" : "Back"}</button>
      </div>
      <div class="swiss-row" style="margin-top:5px">
        <button id="btnCadSendToCam" type="button" class="swiss-run-btn" style="flex:1">${isRu ? "В CAM (1 клик → AFR + УП)" : "Send to CAM (1-Click)"}</button>
      </div>
      <div class="swiss-row" style="margin-top:4px">
        <button type="button" class="swiss-ch-tab cad-export-btn" data-cad-fmt="step">STEP</button>
        <button type="button" class="swiss-ch-tab cad-export-btn" data-cad-fmt="iges">IGES</button>
        <button type="button" class="swiss-ch-tab cad-export-btn" data-cad-fmt="stl">STL</button>
        <span id="cadStatusNote" class="mono muted-note">${escAttr(state.cadStatusNote || "")}</span>
      </div>
    `;
  }

  return `
    <div id="cadModelerCard" class="stat-card gantt-card swiss-card">
      <div class="gantt-hdr">
        <strong>${isRu ? "Встроенный 2D/3D CAD-моделлер (OpenCASCADE)" : "Built-in 2D/3D CAD Modeler"}</strong>
        <span class="pill mono">CAD</span>
      </div>
      <div class="swiss-controls">
        <select id="cadPresetSelect" class="swiss-select">
          <option value="flange_bracket"${cfg.preset_key === "flange_bracket" ? " selected" : ""}>Фланец-кронштейн (Extrude + Cut + Массив 6× + Фаска)</option>
          <option value="stepped_shaft_revolve"${cfg.preset_key === "stepped_shaft_revolve" ? " selected" : ""}>Ступенчатый вал (Revolve 360° + Сверление + Фаска)</option>
          <option value="housing_pocket_pattern"${cfg.preset_key === "housing_pocket_pattern" ? " selected" : ""}>Корпус с карманом (Extrude + Cut + Массив 2×2 + Fillet)</option>
          <option value="clamp_fixture"${cfg.preset_key === "clamp_fixture" ? " selected" : ""}>Прихват-оснастка (Паз Slot + Цековка Counterbore)</option>
        </select>
        <button id="btnCadLoadPreset" type="button" class="swiss-run-btn">${isRu ? "Построить 3D-модель в CAD" : "Build 3D CAD Model"}</button>
      </div>
      ${bodyHtml}
    </div>
  `;
}

function _wireCadModelerCardEvents(box, state) {
  const buildAndShow = async (doc, focus = true) => {
    const resp = await fetch("/api/cad/build", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ document: doc }),
    });
    if (resp.ok) {
      state.cadBuildPayload = await resp.json();
      state.cadConfig.document = doc;
      renderCadPreview3D(state.cadBuildPayload, focus);
      renderSimReport(state);
    }
  };

  const loadBtn = box.querySelector("#btnCadLoadPreset");
  if (loadBtn) {
    loadBtn.addEventListener("click", async () => {
      const pKey = String(box.querySelector("#cadPresetSelect")?.value || "flange_bracket");
      state.cadConfig.preset_key = pKey;
      state.cadStatusNote = "";
      loadBtn.disabled = true;
      try {
        const preResp = await fetch("/api/cad/presets");
        if (preResp.ok) {
          const list = await preResp.json();
          const hit = list.find((item) => item.key === pKey) || list[0];
          if (hit?.document) {
            await buildAndShow(hit.document, true);
          }
        }
      } finally {
        loadBtn.disabled = false;
      }
    });
  }

  const collectDocFromUi = () => {
    const doc = structuredClone(state.cadConfig.document);
    box.querySelectorAll(".cad-param-input").forEach((inp) => {
      const k = inp.dataset.cadParam;
      const v = Number(inp.value);
      if (k && Number.isFinite(v)) doc.parameters[k] = v;
    });
    box.querySelectorAll(".cad-feat-toggle").forEach((chk) => {
      const idx = Number(chk.dataset.cadFidx);
      if (doc.features && doc.features[idx]) doc.features[idx].enabled = Boolean(chk.checked);
    });
    return doc;
  };

  box.querySelector("#btnCadRebuild")?.addEventListener("click", async () => {
    if (!state.cadConfig.document) return;
    await buildAndShow(collectDocFromUi(), false);
  });

  box.querySelectorAll(".cad-feat-toggle").forEach((chk) => {
    chk.addEventListener("change", async () => {
      if (!state.cadConfig.document) return;
      await buildAndShow(collectDocFromUi(), false);
    });
  });

  box.querySelector("#btnCadAddHole")?.addEventListener("click", async () => {
    if (!state.cadConfig.document) return;
    const doc = collectDocFromUi();
    const n = (doc.features || []).length + 1;
    doc.features.push({
      id: `f_hole_${n}`,
      name: `Отверстие Ø8 #${n}`,
      kind: "hole",
      enabled: true,
      x_mm: 24.0,
      y_mm: 0.0,
      z_mm: 0.0,
      diameter_mm: 8.0,
      depth_mm: 30.0,
      through_all: true,
    });
    await buildAndShow(doc, false);
  });

  box.querySelector("#btnCadExit3D")?.addEventListener("click", () => {
    clearCadPreview3D();
  });

  box.querySelector("#btnCadSendToCam")?.addEventListener("click", async (ev) => {
    if (!state.cadConfig.document) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const doc = collectDocFromUi();
      const resp = await fetch("/api/cad/to-cam", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document: doc, machine_key: "auto", auto_calculate: true }),
      });
      if (resp.ok) {
        const camRes = await resp.json();
        state.cadStatusNote = `CAM OK: ${camRes.project_id}`;
        clearCadPreview3D();
        if (typeof window.__opencamLoadCadPartIntoCam === "function") {
          await window.__opencamLoadCadPartIntoCam(camRes);
        }
      }
    } finally {
      btn.disabled = false;
    }
  });

  box.querySelectorAll(".cad-export-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.cadConfig.document) return;
      const fmt = btn.dataset.cadFmt || "step";
      const doc = collectDocFromUi();
      const resp = await fetch("/api/cad/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document: doc, format: fmt }),
      });
      if (resp.ok) {
        const exp = await resp.json();
        const blob = new Blob([exp.content || ""], { type: "text/plain;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = exp.filename || `opencam_cad.${fmt}`;
        a.click();
        URL.revokeObjectURL(url);
        state.cadStatusNote = `${fmt.toUpperCase()} (${exp.bytes} Б)`;
        renderSimReport(state);
      }
    });
  });
}

// -----------------------------------------------------------------------------
// Cutting Physics (Kienzle / Deflection / Altintas SLD / Constant-Load Feed)
// -----------------------------------------------------------------------------
function _renderCuttingPhysicsCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.physicsConfig || {
    material_key: "steel_45",
    tool_diameter_mm: 12,
    flutes: 4,
    overhang_mm: 40,
    ap_mm: 3.5,
    ae_mm: 4.8,
    fz_mm: 0.06,
    rpm: 4200,
  };
  state.physicsConfig = cfg;
  const rep = state.physicsReport || null;
  const loadOpt = state.physicsLoadOpt || null;

  const gostMaterials = [
    ["steel_45", "Сталь 45 (ГОСТ 1050)"],
    ["steel_40x", "40Х (ГОСТ 4543)"],
    ["stainless_12x18h10t", "12Х18Н10Т (ГОСТ 5632)"],
    ["steel_30xgsa", "30ХГСА (ГОСТ 4543)"],
    ["aluminum_d16t", "Д16Т (ГОСТ 4784)"],
    ["aluminum_amg6", "АМг6 (ГОСТ 4784)"],
    ["titanium_vt6", "ВТ6 Титан (ГОСТ 19807)"],
    ["cast_iron_sch20", "СЧ20 Чугун (ГОСТ 1412)"],
    ["bronze_braj9", "БрАЖ9-4 Бронза"],
    ["brass_ls59", "ЛС59-1 Латунь"],
  ];
  const matOptions = gostMaterials
    .map(([k, lbl]) => `<option value="${k}" ${cfg.material_key === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  let resultHtml = `<div class="muted-note">${
    isRu
      ? "Нажмите «Рассчитать физику и SLD» для расчёта сил Kienzle, мощности шпинделя, отжима фрезы и диаграммы устойчивости Altintas."
      : "Click Analyze Physics & SLD for Kienzle forces, spindle power, tool deflection, and Altintas stability lobes."
  }</div>`;

  if (rep && rep.kienzle && rep.deflection && rep.sld) {
    const k = rep.kienzle;
    const d = rep.deflection;
    const s = rep.sld;
    const statusMap = {
      stable: ["ok-tag", isRu ? "Устойчиво" : "Stable"],
      borderline: ["warn-tag", isRu ? "Погранично" : "Borderline"],
      chatter_risk: ["err-tag", isRu ? "Риск вибрации" : "Chatter Risk"],
    };
    const [stCls, stLbl] = statusMap[s.status] || ["ok-tag", s.status];

    // Build Altintas SLD SVG curve
    const curve = s.lobe_curve || [];
    let sldSvg = "";
    if (curve.length >= 2) {
      const W = 310;
      const H = 122;
      const padL = 34;
      const padR = 10;
      const padT = 10;
      const padB = 22;
      const minRpm = curve[0].rpm;
      const maxRpm = curve[curve.length - 1].rpm;
      const maxAp = Math.max(s.current_ap_mm * 1.35, ...curve.map((p) => p.a_lim_mm), 1.0);
      const sx = (rpm) => padL + ((rpm - minRpm) / Math.max(1, maxRpm - minRpm)) * (W - padL - padR);
      const sy = (ap) => H - padB - (Math.min(ap, maxAp) / maxAp) * (H - padT - padB);
      const linePts = curve.map((p) => `${sx(p.rpm).toFixed(1)},${sy(p.a_lim_mm).toFixed(1)}`).join(" ");
      const chatterPoly = `${sx(minRpm).toFixed(1)},${padT} ${linePts} ${sx(maxRpm).toFixed(1)},${padT}`;
      const curX = sx(s.current_rpm).toFixed(1);
      const curY = sy(s.current_ap_mm).toFixed(1);
      const swX = sx(s.sweet_spot_rpm).toFixed(1);
      const swY = sy(s.sweet_spot_ap_mm).toFixed(1);

      sldSvg = `
        <div class="v46-chart-wrap">
          <div class="v46-chart-title">${isRu ? "Диаграмма устойчивости Altintas SLD (ap от n, об/мин)" : "Altintas SLD Stability Lobes (ap vs RPM)"}</div>
          <svg class="v46-svg" viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Altintas SLD">
            <rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
            <polygon points="${chatterPoly}" fill="rgba(220,38,38,0.12)"/>
            <polyline points="${linePts}" fill="none" stroke="#1d4ed8" stroke-width="1.8"/>
            <line x1="${padL}" y1="${sy(s.a_lim_min_mm).toFixed(1)}" x2="${W - padR}" y2="${sy(s.a_lim_min_mm).toFixed(1)}" stroke="#059669" stroke-dasharray="3,3" stroke-width="1"/>
            <circle cx="${swX}" cy="${swY}" r="4" fill="#059669" stroke="#ffffff" stroke-width="1.2"/>
            <circle cx="${curX}" cy="${curY}" r="4.5" fill="${s.status === "chatter_risk" ? "#dc2626" : "#0f172a"}" stroke="#ffffff" stroke-width="1.2"/>
            <text x="${padL + 3}" y="${padT + 10}" font-size="8.2" fill="#b91c1c">${isRu ? "Зона вибраций" : "Chatter"}</text>
            <text x="${W - padR - 4}" y="${padT + 10}" font-size="8.2" text-anchor="end" fill="#047857">a_min=${s.a_lim_min_mm.toFixed(2)} мм</text>
            <text x="${padL}" y="${H - 6}" font-size="8.5" fill="#475569">${Math.round(minRpm)}</text>
            <text x="${W - padR - 28}" y="${H - 6}" font-size="8.5" fill="#475569">${Math.round(maxRpm)} об/м</text>
            <text x="3" y="${padT + 8}" font-size="8.5" fill="#475569">${maxAp.toFixed(1)}</text>
            <text x="3" y="${H - padB}" font-size="8.5" fill="#475569">0 мм</text>
          </svg>
        </div>
      `;
    }

    resultHtml = `
      <div class="v46-kpi-grid">
        <div class="v46-kpi"><span>${isRu ? "Сила F_res" : "Force F_res"}</span><strong>${k.f_resultant_peak_n.toFixed(0)} Н</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Мощность" : "Spindle Power"}</span><strong>${k.spindle_power_kw.toFixed(2)} кВт (${k.spindle_power_load_pct.toFixed(0)}%)</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Момент M" : "Torque"}</span><strong>${k.torque_nm.toFixed(1)} Н·м</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Отжим δ" : "Deflection"}</span><strong class="${d.within_tolerance ? "ok-tag" : "err-tag"}">${d.deflection_mm.toFixed(4)} мм</strong></div>
      </div>
      <div class="v46-meta-row">
        <span><strong>SLD:</strong> <span class="${stCls}">${stLbl}</span> (${s.chatter_margin.toFixed(2)}x)</span>
        <span><strong>Sweet-Spot:</strong> ${Math.round(s.sweet_spot_rpm)} об/мин (ap ≤ ${s.sweet_spot_ap_mm.toFixed(2)} мм)</span>
      </div>
      ${sldSvg}
      ${
        rep.warnings && rep.warnings.length
          ? `<div class="v46-warn-box">${rep.warnings.map((w) => `<div>• ${escAttr(w)}</div>`).join("")}</div>`
          : `<div class="v46-ok-box">${escAttr((rep.recommendations || [])[0] || "")}</div>`
      }
    `;
  }

  let optHtml = "";
  if (loadOpt && loadOpt.segments && loadOpt.segments.length) {
    const segs = loadOpt.segments;
    const W = 310;
    const H = 92;
    const padL = 28;
    const padR = 8;
    const padT = 10;
    const padB = 18;
    const maxF = Math.max(loadOpt.base_peak_force_n, loadOpt.opt_peak_force_n, 100);
    const barW = Math.max(6, (W - padL - padR) / segs.length - 3);
    const sy = (f) => H - padB - (f / maxF) * (H - padT - padB);
    const bars = segs
      .map((sg, idx) => {
        const x = padL + idx * ((W - padL - padR) / segs.length) + 1;
        const yB = sy(sg.base_force_n);
        const yO = sy(sg.opt_force_n);
        const hB = Math.max(1, H - padB - yB);
        const hO = Math.max(1, H - padB - yO);
        return `<rect x="${x.toFixed(1)}" y="${yB.toFixed(1)}" width="${(barW * 0.48).toFixed(1)}" height="${hB.toFixed(1)}" fill="#94a3b8"/>` +
          `<rect x="${(x + barW * 0.5).toFixed(1)}" y="${yO.toFixed(1)}" width="${(barW * 0.48).toFixed(1)}" height="${hO.toFixed(1)}" fill="#2563eb"/>`;
      })
      .join("");
    optHtml = `
      <div class="v46-chart-wrap">
        <div class="v46-chart-title">${isRu ? "iMachining / Постоянная нагрузка (До / После)" : "Constant-Load Feed Optimization (Before / After)"}</div>
        <div class="v46-meta-row">
          <span>${isRu ? "Пик силы" : "Peak F"}: <strong>${loadOpt.base_peak_force_n.toFixed(0)} → ${loadOpt.opt_peak_force_n.toFixed(0)} Н</strong> (${loadOpt.peak_force_reduction_pct >= 0 ? "-" : "+"}${Math.abs(loadOpt.peak_force_reduction_pct).toFixed(1)}%)</span>
          <span>${isRu ? "Цикл" : "Cycle"}: <strong>${loadOpt.cycle_time_saved_pct >= 0 ? "-" : "+"}${Math.abs(loadOpt.cycle_time_saved_pct).toFixed(1)}%</strong></span>
        </div>
        <svg class="v46-svg" viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Load optimization">
          <rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
          ${bars}
          <text x="2" y="${padT + 8}" font-size="8" fill="#475569">${Math.round(maxF)}</text>
          <text x="2" y="${H - padB}" font-size="8" fill="#475569">0 Н</text>
          <text x="${padL}" y="${H - 4}" font-size="8" fill="#64748b">Серый: базовая подача | Синий: оптимизированная</text>
        </svg>
      </div>
    `;
  }

  return `
    <div id="cuttingPhysicsCard" class="stat-card v46-card">
      <div class="v46-card-head">
        <strong>${isRu ? "Физика резания (Kienzle / Altintas SLD)" : "Cutting Physics (Kienzle / Altintas SLD)"}</strong>
        <span class="v46-badge">ГОСТ + SLD</span>
      </div>
      <div class="v46-form-grid">
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Материал (ГОСТ)" : "Material"}</span>
          <select id="physMaterialSelect">${matOptions}</select>
        </label>
        <label class="v46-fld"><span>Ø, мм</span><input id="physToolD" type="number" step="0.5" min="1" max="125" value="${cfg.tool_diameter_mm}"/></label>
        <label class="v46-fld"><span>Вылет L, мм</span><input id="physOverhang" type="number" step="1" min="10" max="250" value="${cfg.overhang_mm}"/></label>
        <label class="v46-fld"><span>Глубина ap</span><input id="physAp" type="number" step="0.5" min="0.2" max="50" value="${cfg.ap_mm}"/></label>
        <label class="v46-fld"><span>Ширина ae</span><input id="physAe" type="number" step="0.5" min="0.2" max="100" value="${cfg.ae_mm}"/></label>
        <label class="v46-fld"><span>Подача fz</span><input id="physFz" type="number" step="0.01" min="0.01" max="0.5" value="${cfg.fz_mm}"/></label>
        <label class="v46-fld"><span>Обороты n</span><input id="physRpm" type="number" step="100" min="200" max="30000" value="${cfg.rpm}"/></label>
      </div>
      <div class="v46-btn-row">
        <button id="btnPhysAnalyze" type="button" class="mini-btn pb-btn-primary">${isRu ? "Рассчитать Kienzle и SLD" : "Analyze Kienzle & SLD"}</button>
        <button id="btnPhysOptimize" type="button" class="mini-btn">${isRu ? "Оптимизация нагрузки" : "Optimize Load"}</button>
      </div>
      <div id="physResultBox">${resultHtml}${optHtml}</div>
    </div>
  `;
}

function _wireCuttingPhysicsCardEvents(box, state) {
  const readCfg = () => ({
    material_key: String(box.querySelector("#physMaterialSelect")?.value || "steel_45"),
    tool_diameter_mm: Number(box.querySelector("#physToolD")?.value || 12),
    flutes: 4,
    overhang_mm: Number(box.querySelector("#physOverhang")?.value || 40),
    ap_mm: Number(box.querySelector("#physAp")?.value || 3.5),
    ae_mm: Number(box.querySelector("#physAe")?.value || 4.8),
    fz_mm: Number(box.querySelector("#physFz")?.value || 0.06),
    rpm: Number(box.querySelector("#physRpm")?.value || 4200),
  });

  box.querySelector("#btnPhysAnalyze")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const cfg = readCfg();
      state.physicsConfig = cfg;
      const resp = await fetch("/api/physics/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg),
      });
      if (resp.ok) {
        state.physicsReport = await resp.json();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  box.querySelector("#btnPhysOptimize")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const cfg = readCfg();
      state.physicsConfig = cfg;
      const [r1, r2] = await Promise.all([
        fetch("/api/physics/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(cfg),
        }),
        fetch("/api/physics/optimize-load", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ physics: cfg }),
        }),
      ]);
      if (r1.ok) state.physicsReport = await r1.json();
      if (r2.ok) state.physicsLoadOpt = await r2.json();
      renderSimReport(state);
    } finally {
      btn.disabled = false;
    }
  });
}

// -----------------------------------------------------------------------------
// CNC Touch Probing (Renishaw / Sinumerik / Heidenhain / Blum / Balt-System)
// -----------------------------------------------------------------------------
function _renderProbingCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.probingConfig || {
    system: "renishaw",
    target_wcs: "G54",
    cycle_preset: "z_and_bore",
    feature_diameter_mm: 30,
  };
  state.probingConfig = cfg;
  const res = state.probingResult || null;

  const sysOpts = [
    ["renishaw", "Renishaw (G65 P9810..P9833)"],
    ["sinumerik", "Sinumerik (CYCLE977/978/998)"],
    ["heidenhain", "Heidenhain (TCH PROBE)"],
    ["blum", "Blum (G65 P9700..P9725)"],
    ["baltsystem", "Балт-Систем NC-210/310 (G31)"],
  ]
    .map(([k, lbl]) => `<option value="${k}" ${cfg.system === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  const wcsOpts = ["G54", "G55", "G56", "G57", "G58", "G59"]
    .map((w) => `<option value="${w}" ${cfg.target_wcs === w ? "selected" : ""}>${w}</option>`)
    .join("");

  const cycOpts = [
    ["z_and_bore", "Торец Z0 + Центр отверстия"],
    ["z_and_pocket", "Торец Z0 + Карман XY"],
    ["boss", "Наружная бобышка"],
    ["corner_xy", "Угол заготовки XY"],
    ["angle_align", "Выравнивание угла детали"],
  ]
    .map(([k, lbl]) => `<option value="${k}" ${cfg.cycle_preset === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "Генерация циклов измерительного щупа с автоматической записью привязки G54–G59 и проверкой безопасности M05."
      : "Generate touch-probe WCS G54-G59 alignment cycles with spindle-stop safety verification."
  }</div>`;

  if (res && res.verification) {
    const v = res.verification;
    const previewLines = String(res.gcode || "").split("\n").slice(0, 14).join("\n");
    bodyHtml = `
      <div class="v46-meta-row">
        <span><strong>${isRu ? "Верификация" : "Verify"}:</strong> <span class="${v.valid ? "ok-tag" : "err-tag"}">${v.valid ? "PASS (M05 OK)" : "FAIL"}</span></span>
        <span><strong>${res.target_wcs}</strong> | ${v.cycles_detected} ${isRu ? "цикл." : "cyc."} | ~${res.estimated_time_sec} с</span>
      </div>
      <pre class="v46-code mono">${escAttr(previewLines)}</pre>
    `;
  }

  return `
    <div id="probingCard" class="stat-card v46-card">
      <div class="v46-card-head">
        <strong>${isRu ? "Щупы ЧПУ (Автопривязка G54–G59)" : "CNC Touch Probing (G54-G59)"}</strong>
        <span class="v46-badge">5 систем</span>
      </div>
      <div class="v46-form-grid">
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Система щупа / стойка" : "Probe System"}</span>
          <select id="probeSystemSelect">${sysOpts}</select>
        </label>
        <label class="v46-fld">
          <span>${isRu ? "Ноль WCS" : "Target WCS"}</span>
          <select id="probeWcsSelect">${wcsOpts}</select>
        </label>
        <label class="v46-fld">
          <span>${isRu ? "Ø элемента, мм" : "Feature Ø"}</span>
          <input id="probeDiamInput" type="number" min="4" max="400" step="1" value="${cfg.feature_diameter_mm}"/>
        </label>
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Набор циклов обмера" : "Probing Cycles"}</span>
          <select id="probeCycleSelect">${cycOpts}</select>
        </label>
      </div>
      <div class="v46-btn-row">
        <button id="btnProbeGenerate" type="button" class="mini-btn pb-btn-primary">${isRu ? "Сгенерировать УП щупа" : "Generate Probe NC"}</button>
      </div>
      <div id="probeResultBox">${bodyHtml}</div>
    </div>
  `;
}

function _wireProbingCardEvents(box, state) {
  box.querySelector("#btnProbeGenerate")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const system = String(box.querySelector("#probeSystemSelect")?.value || "renishaw");
      const target_wcs = String(box.querySelector("#probeWcsSelect")?.value || "G54");
      const cycle_preset = String(box.querySelector("#probeCycleSelect")?.value || "z_and_bore");
      const diam = Number(box.querySelector("#probeDiamInput")?.value || 30);
      state.probingConfig = { system, target_wcs, cycle_preset, feature_diameter_mm: diam };

      let operations = [
        { cycle: "z_surface", label: "Торец Z0", nominal_z_mm: 0.0 },
        { cycle: "bore", label: "Отверстие", feature_diameter_mm: diam, measure_depth_z_mm: -6.0 },
      ];
      if (cycle_preset === "z_and_pocket") {
        operations = [
          { cycle: "z_surface", label: "Торец Z0", nominal_z_mm: 0.0 },
          { cycle: "pocket", label: "Карман XY", feature_width_x_mm: Math.max(20, diam * 1.5), feature_width_y_mm: diam },
        ];
      } else if (cycle_preset === "boss") {
        operations = [{ cycle: "boss", label: "Бобышка", feature_diameter_mm: diam, measure_depth_z_mm: -5.0 }];
      } else if (cycle_preset === "corner_xy") {
        operations = [
          { cycle: "z_surface", label: "Торец Z0", nominal_z_mm: 0.0 },
          { cycle: "corner_xy", label: "Угол XY", nominal_x_mm: 0.0, nominal_y_mm: 0.0 },
        ];
      } else if (cycle_preset === "angle_align") {
        operations = [{ cycle: "angle_align", label: "Разворот", angle_span_mm: 70.0, nominal_angle_deg: 0.0 }];
      }

      const resp = await fetch("/api/probing/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ system, target_wcs, operations }),
      });
      if (resp.ok) {
        state.probingResult = await resp.json();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
}

// -----------------------------------------------------------------------------
// 2D True-Shape Polygonal Nesting (NFP / Clipper2)
// -----------------------------------------------------------------------------
function _renderTrueShapeNestingCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.trueShapeConfig || {
    preset_key: "l_brackets",
    process_kind: "laser",
    sheet_width_mm: 360,
    sheet_height_mm: 220,
    part_gap_mm: 4,
    tabs_per_part: 2,
  };
  state.trueShapeConfig = cfg;
  const res = state.trueShapeResult || null;

  const presetOpts = [
    ["l_brackets", "L-кронштейны (8 шт., 0°/180°)"],
    ["gussets_mix", "Микс: L-кронштейны + косынки + Т-пластины"],
    ["flanges_plate", "Фланцы + косынки (10 шт.)"],
  ]
    .map(([k, lbl]) => `<option value="${k}" ${cfg.preset_key === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  const procOpts = [
    ["laser", "Лазерная резка (kerf + pierce)"],
    ["plasma", "Плазменная резка"],
    ["milling", "Фрезерный раскрой (Z-перемычки)"],
  ]
    .map(([k, lbl]) => `<option value="${k}" ${cfg.process_kind === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "Многоугольный 2D раскрой (NFP / Clipper2) с поворотами, микроперемычками, расчётом КИМ % и пакетной УП."
      : "2D True-Shape polygonal nesting (NFP/Clipper2) with rotations, micro-tabs, utilization %, and batch NC."
  }</div>`;

  if (res && res.placements) {
    const sw = res.sheet_width_mm;
    const sh = res.sheet_height_mm;
    const svgW = 310;
    const svgH = Math.max(120, Math.min(185, Math.round((svgW * sh) / Math.max(1, sw))));
    const pad = 8;
    const scale = Math.min((svgW - 2 * pad) / sw, (svgH - 2 * pad) / sh);
    const ox = (svgW - sw * scale) * 0.5;
    const oy = (svgH - sh * scale) * 0.5;
    const tx = (x) => ox + x * scale;
    const ty = (y) => svgH - oy - y * scale;

    const palette = ["#dbeafe", "#dcfce7", "#fef3c7", "#e0e7ff", "#fae8ff", "#cffafe"];
    const strokes = ["#1d4ed8", "#15803d", "#b45309", "#4338ca", "#a21caf", "#0e7490"];

    const polysSvg = res.placements
      .map((pl, idx) => {
        const fill = palette[idx % palette.length];
        const stroke = strokes[idx % strokes.length];
        const ptsArr = pl.polygon || [];
        const pts = ptsArr.map(([x, y]) => `${tx(x).toFixed(1)},${ty(y).toFixed(1)}`).join(" ");
        // Place label near the vertex-average centroid (inside L-bracket corner rather than empty cutout)
        const nPts = Math.max(1, ptsArr.length);
        const avgX = ptsArr.reduce((acc, p) => acc + p[0], 0) / nPts;
        const avgY = ptsArr.reduce((acc, p) => acc + p[1], 0) / nPts;
        const cx = tx(avgX);
        const cy = ty(avgY);
        const tabsSvg = (pl.tabs || [])
          .map((tb) => `<circle cx="${tx(tb.x_mm).toFixed(1)}" cy="${ty(tb.y_mm).toFixed(1)}" r="2.2" fill="#ea580c" stroke="#fff" stroke-width="0.6"/>`)
          .join("");
        return `<polygon points="${pts}" fill="${fill}" stroke="${stroke}" stroke-width="1.1"/>` +
          tabsSvg +
          `<text x="${cx.toFixed(1)}" y="${cy.toFixed(1)}" font-size="6.8" text-anchor="middle" fill="#0f172a">${escAttr(pl.part_id)} ${Math.round(pl.rotation_deg)}°</text>`;
      })
      .join("");

    const ncPreview = String(res.gcode || "").split("\n").slice(0, 10).join("\n");
    bodyHtml = `
      <div class="v46-kpi-grid">
        <div class="v46-kpi"><span>${isRu ? "КИМ (габарит)" : "BBox KIM"}</span><strong class="ok-tag">${res.bounding_utilization_pct.toFixed(1)}%</strong></div>
        <div class="v46-kpi"><span>${isRu ? "КИМ (лист)" : "Sheet KIM"}</span><strong>${res.utilization_pct.toFixed(1)}%</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Уложено" : "Placed"}</span><strong>${res.placed_parts} / ${res.requested_parts}</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Пересечения" : "Overlaps"}</span><strong class="${res.overlap_count === 0 ? "ok-tag" : "err-tag"}">${res.overlap_count}</strong></div>
      </div>
      <div class="v46-meta-row">
        <span><strong>Перемычек:</strong> ${res.total_tabs} | <strong>ISO-6983:</strong> <span class="${res.iso_verification?.valid ? "ok-tag" : "err-tag"}">${res.iso_verification?.valid ? "PASS" : "FAIL"}</span></span>
        <span>${res.gcode_lines} стр. | ~${res.estimated_cycle_time_sec.toFixed(0)} с</span>
      </div>
      <div class="v46-chart-wrap">
        <svg class="v46-svg" viewBox="0 0 ${svgW} ${svgH}" width="100%" height="${svgH}" role="img" aria-label="2D True-Shape Nesting Sheet">
          <rect x="${ox.toFixed(1)}" y="${oy.toFixed(1)}" width="${(sw * scale).toFixed(1)}" height="${(sh * scale).toFixed(1)}" fill="#f8fafc" stroke="#475569" stroke-width="1.3"/>
          ${polysSvg}
        </svg>
      </div>
      <pre class="v46-code mono">${escAttr(ncPreview)}</pre>
    `;
  }

  return `
    <div id="trueShapeNestingCard" class="stat-card v46-card">
      <div class="v46-card-head">
        <strong>${isRu ? "2D True-Shape Раскрой (NFP / Clipper2)" : "2D True-Shape Nesting (NFP / Clipper2)"}</strong>
        <span class="v46-badge">КИМ + Tabs</span>
      </div>
      <div class="v46-form-grid">
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Набор 2D-контуров" : "Part Set"}</span>
          <select id="tsNestPreset">${presetOpts}</select>
        </label>
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Технология раскроя" : "Process"}</span>
          <select id="tsNestProcess">${procOpts}</select>
        </label>
        <label class="v46-fld"><span>Лист X, мм</span><input id="tsNestW" type="number" min="100" max="3000" step="10" value="${cfg.sheet_width_mm}"/></label>
        <label class="v46-fld"><span>Лист Y, мм</span><input id="tsNestH" type="number" min="100" max="2000" step="10" value="${cfg.sheet_height_mm}"/></label>
        <label class="v46-fld"><span>Зазор, мм</span><input id="tsNestGap" type="number" min="1" max="50" step="0.5" value="${cfg.part_gap_mm}"/></label>
        <label class="v46-fld"><span>Перемычки</span><input id="tsNestTabs" type="number" min="0" max="6" step="1" value="${cfg.tabs_per_part}"/></label>
      </div>
      <div class="v46-btn-row">
        <button id="btnTsNestRun" type="button" class="mini-btn pb-btn-primary">${isRu ? "Выполнить 2D раскрой" : "Run True-Shape Nesting"}</button>
      </div>
      <div id="tsNestResultBox">${bodyHtml}</div>
    </div>
  `;
}

function _wireTrueShapeNestingCardEvents(box, state) {
  box.querySelector("#btnTsNestRun")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const cfg = {
        preset_key: String(box.querySelector("#tsNestPreset")?.value || "l_brackets"),
        process_kind: String(box.querySelector("#tsNestProcess")?.value || "laser"),
        sheet_width_mm: Number(box.querySelector("#tsNestW")?.value || 360),
        sheet_height_mm: Number(box.querySelector("#tsNestH")?.value || 220),
        part_gap_mm: Number(box.querySelector("#tsNestGap")?.value || 4),
        tabs_per_part: Number(box.querySelector("#tsNestTabs")?.value || 2),
      };
      state.trueShapeConfig = cfg;
      const resp = await fetch("/api/nesting/true-shape", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg),
      });
      if (resp.ok) {
        state.trueShapeResult = await resp.json();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
}

// -----------------------------------------------------------------------------
// G-Code-Driven 9-Controller Kinematic Simulator + Fanuc Macro B + 5X Tri-Dexel
// -----------------------------------------------------------------------------
const _DEFAULT_MACRO_B_SAMPLE = `O4801 (MACRO B + 5X RTCP)
#100 = 0
#101 = 16.0
#102 = 4
G90 G17 G54 G40 G49 G80
G43.4 H1
WHILE [#100 LT #102] DO1
  #110 = [#101 * COS[#100 * 90.0]]
  #111 = [#101 * SIN[#100 * 90.0]]
  G00 X#110 Y#111 Z12.0 A15.0 C[#100 * 90.0]
  G01 Z-3.5 F380.0
  G01 Z2.0 F900.0
  G00 Z12.0
  #100 = [#100 + 1]
END1
G49
M30`;

function _renderGcodeKinSimCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.gcodeKinSimConfig || {
    dialect: "fanuc",
    tool_diameter_mm: 10,
    gcode: _DEFAULT_MACRO_B_SAMPLE,
  };
  state.gcodeKinSimConfig = cfg;
  const res = state.gcodeKinSimResult || null;
  const exp = state.gcodeMacroExpandResult || null;

  const dialects = [
    ["fanuc", "Fanuc 0i/31i (Macro B / G43.4)"],
    ["haas", "Haas NGC (G234 TCPC)"],
    ["sinumerik", "Siemens Sinumerik (TRAORI / CYCLE800)"],
    ["heidenhain", "Heidenhain TNC 640 (M128 / PLANE SPATIAL)"],
    ["baltsystem", "Балт-Систем NC-210/310"],
    ["mazak", "Mazak SmoothX"],
    ["okuma", "Okuma OSP-P300 (G169)"],
    ["brother", "Brother Speedio"],
    ["syntec", "Syntec 6MB"],
  ];
  const dialOpts = dialects
    .map(([k, lbl]) => `<option value="${k}" ${cfg.dialect === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "Прямая кинематическая симуляция УП (.nc) для 9 стоек: Macro B (#100..#531, WHILE/IF/G65), G41/G42, RTCP, CYCLE800, PLANE SPATIAL и 5X Rust Tri-Dexel IPW (±0.005 мм)."
      : "Direct NC-driven simulation across 9 controllers: Macro B (#100..#531, WHILE/IF/G65), G41/G42, RTCP, CYCLE800, PLANE SPATIAL & 5X Rust Tri-Dexel IPW (±0.005 mm)."
  }</div>`;

  if (res) {
    const td = res.tri_dexel_summary || {};
    const varsEntries = Object.entries(res.final_variables || {}).slice(0, 6);
    const varsLine = varsEntries.length
      ? varsEntries.map(([k, v]) => `${k}=${Number(v).toFixed(2)}`).join(" | ")
      : "—";
    bodyHtml = `
      <div class="v46-kpi-grid">
        <div class="v46-kpi"><span>${isRu ? "Статус УП" : "NC Status"}</span><strong class="${res.valid ? "ok-tag" : "err-tag"}">${res.valid ? "PASS" : "CHECK"}</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Кадры / Цикл" : "Frames / Time"}</span><strong>${res.frame_count} / ${Number(res.estimated_time_sec || 0).toFixed(1)} с</strong></div>
        <div class="v46-kpi"><span>${isRu ? "5X Tri-Dexel съём" : "5X Tri-Dexel"}</span><strong>${Number(td.removal_percent || 0).toFixed(1)}%</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Поднутрения / Коллиз." : "Undercut / Coll."}</span><strong class="${(res.collisions || []).length === 0 ? "ok-tag" : "err-tag"}">${Number(td.undercut_rays_count || 0)} / ${(res.collisions || []).length}</strong></div>
      </div>
      <div class="v46-meta-row">
        <span><strong>RTCP:</strong> ${escAttr((res.rtcp_modes_detected || []).join(", ") || "—")} | <strong>Macro циклы:</strong> ${Number(res.loop_iterations || 0)}</span>
      </div>
      <div class="v46-meta-row mono" style="font-size:10px">
        <span><strong>${isRu ? "Переменные" : "Vars"}:</strong> ${escAttr(varsLine)}</span>
      </div>
    `;
  } else if (exp) {
    const preview = String(exp.expanded_gcode || "").split("\n").slice(0, 10).join("\n");
    bodyHtml = `
      <div class="v46-meta-row">
        <span><strong>Macro B:</strong> <span class="${exp.valid ? "ok-tag" : "err-tag"}">${exp.valid ? "PASS" : "ERR"}</span> | ${isRu ? "Итераций" : "Loops"}: ${exp.loop_iterations} | ${isRu ? "Блоков" : "Blocks"}: ${(exp.expanded_lines || []).length}</span>
      </div>
      <pre class="v46-code mono">${escAttr(preview)}</pre>
    `;
  }

  return `
    <div id="gcodeKinSimCard" class="stat-card v46-card">
      <div class="v46-card-head">
        <strong>${isRu ? "G-code Симулятор (9 стоек) + Macro B + 5X Tri-Dexel" : "G-Code Simulator (9 Controls) + Macro B + 5X Tri-Dexel"}</strong>
        <span class="v46-badge">Rust 5X IPW</span>
      </div>
      <div class="v46-form-grid">
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Стойка ЧПУ" : "CNC Controller"}</span>
          <select id="gksDialect">${dialOpts}</select>
        </label>
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Диаметр фрезы, мм" : "Tool Diameter, mm"}</span>
          <input id="gksToolDiam" type="number" min="1" max="100" step="1" value="${cfg.tool_diameter_mm}"/>
        </label>
      </div>
      <textarea id="gksCode" class="v46-code mono" rows="5" style="width:100%;box-sizing:border-box;resize:vertical;margin-top:6px" spellcheck="false">${escAttr(cfg.gcode)}</textarea>
      <div class="v46-btn-row">
        <button id="btnGksSimRun" type="button" class="mini-btn pb-btn-primary">${isRu ? "Симулировать .nc (Tri-Dexel)" : "Simulate NC (Tri-Dexel)"}</button>
        <button id="btnGksMacroExpand" type="button" class="mini-btn">${isRu ? "Развернуть Macro B" : "Expand Macro B"}</button>
      </div>
      <div id="gksResultBox">${bodyHtml}</div>
    </div>
  `;
}

function _wireGcodeKinSimCardEvents(box, state) {
  const readCfg = () => ({
    dialect: String(box.querySelector("#gksDialect")?.value || "fanuc"),
    tool_diameter_mm: Number(box.querySelector("#gksToolDiam")?.value || 10),
    gcode: String(box.querySelector("#gksCode")?.value || _DEFAULT_MACRO_B_SAMPLE),
  });
  box.querySelector("#btnGksSimRun")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const cfg = readCfg();
      state.gcodeKinSimConfig = cfg;
      const resp = await fetch("/api/gcode/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...cfg, run_tri_dexel: true, tri_dexel_resolution: [28, 28, 18] }),
      });
      if (resp.ok) {
        state.gcodeKinSimResult = await resp.json();
        state.gcodeMacroExpandResult = null;
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
  box.querySelector("#btnGksMacroExpand")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const cfg = readCfg();
      state.gcodeKinSimConfig = cfg;
      const resp = await fetch("/api/gcode/macro-expand", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gcode: cfg.gcode }),
      });
      if (resp.ok) {
        state.gcodeMacroExpandResult = await resp.json();
        state.gcodeKinSimResult = null;
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
}

// -----------------------------------------------------------------------------
// HSM Adaptive Clearing (<=45° + Kienzle) & Multistage 3D IPW Rest (D20->D10->D4)
// -----------------------------------------------------------------------------
function _renderAdaptiveRestCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.adaptiveRestConfig || {
    material_key: "steel_45",
    max_engagement_deg: 45,
    tool_diameter_mm: 12,
    rest_tools: "20, 10, 4",
  };
  state.adaptiveRestConfig = cfg;
  const adRes = state.adaptiveResult || null;
  const restRes = state.ipwRestResult || null;

  const mats = [
    ["steel_45", "Сталь 45 (ГОСТ 1050)"],
    ["steel_40x", "40Х (ГОСТ 4543)"],
    ["al_d16t", "Д16Т (ГОСТ 4784)"],
    ["ti_vt6", "ВТ6 Титан (ГОСТ 19807)"],
  ];
  const matOpts = mats
    .map(([k, lbl]) => `<option value="${k}" ${cfg.material_key === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "Трохоидальная выборка с жёстким контролем угла охвата (≤45–60°) и связкой с Kienzle + многоступенчатая IPW-доработка D20→D10→D4 без резания воздуха."
      : "Constant-engagement trochoidal Adaptive Clearing (<=45-60 deg) coupled with Kienzle + multistage 3D IPW Rest Machining (D20->D10->D4)."
  }</div>`;

  if (restRes && restRes.stages) {
    const outline = restRes.pocket_outline || [];
    const allPts = outline.length ? outline : [[0, 0], [90, 0], [90, 68], [0, 68]];
    const minX = Math.min(...allPts.map((p) => p[0]));
    const maxX = Math.max(...allPts.map((p) => p[0]));
    const minY = Math.min(...allPts.map((p) => p[1]));
    const maxY = Math.max(...allPts.map((p) => p[1]));
    const svgW = 310;
    const svgH = 148;
    const pad = 10;
    const sc = Math.min((svgW - 2 * pad) / Math.max(1, maxX - minX), (svgH - 2 * pad) / Math.max(1, maxY - minY));
    const ox = (svgW - (maxX - minX) * sc) * 0.5;
    const oy = (svgH - (maxY - minY) * sc) * 0.5;
    const tx = (x) => ox + (x - minX) * sc;
    const ty = (y) => svgH - oy - (y - minY) * sc;

    const stageColors = ["#2563eb", "#059669", "#ea580c", "#7c3aed"];
    const outlineStr = allPts.map(([x, y]) => `${tx(x).toFixed(1)},${ty(y).toFixed(1)}`).join(" ");
    const pathsSvg = restRes.stages
      .map((st, sIdx) => {
        const col = stageColors[sIdx % stageColors.length];
        return (st.toolpath_polylines || [])
          .slice(0, 20)
          .map((pl) => {
            const pts = pl.map(([x, y]) => `${tx(x).toFixed(1)},${ty(y).toFixed(1)}`).join(" ");
            return `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${sIdx === 0 ? 1.1 : 1.5}" opacity="0.88"/>`;
          })
          .join("");
      })
      .join("");

    const stageRows = restRes.stages
      .map(
        (st) =>
          `<div><strong>T${st.tool_number} Ø${st.tool_diameter_mm}:</strong> ${
            st.is_rest_stage ? `экономия воздуха <span class="ok-tag">${st.air_cut_eliminated_pct.toFixed(1)}%</span>` : "черновая"
          } | путь ${st.cutting_length_mm.toFixed(0)} мм | IPW ${st.tridexel_removed_pct.toFixed(1)}%</div>`
      )
      .join("");

    bodyHtml = `
      <div class="v46-kpi-grid">
        <div class="v46-kpi"><span>${isRu ? "Экономия воздуха" : "Air-Cut Saved"}</span><strong class="ok-tag">${restRes.total_air_cut_eliminated_pct.toFixed(1)}%</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Остаток матер." : "Unmachined"}</span><strong>${restRes.final_unmachined_pct.toFixed(2)}%</strong></div>
        <div class="v46-kpi"><span>${isRu ? "3D Tri-Dexel" : "Tri-Dexel"}</span><strong>${restRes.tridexel_final_removed_pct.toFixed(1)}%</strong></div>
        <div class="v46-kpi"><span>ISO-6983</span><strong class="${restRes.iso_valid ? "ok-tag" : "err-tag"}">${restRes.iso_valid ? "PASS" : "FAIL"}</strong></div>
      </div>
      <div class="v46-chart-wrap">
        <svg class="v46-svg" viewBox="0 0 ${svgW} ${svgH}" width="100%" height="${svgH}" role="img" aria-label="Multistage IPW Rest">
          <polygon points="${outlineStr}" fill="#f8fafc" stroke="#334155" stroke-width="1.3"/>
          ${pathsSvg}
        </svg>
      </div>
      <div class="v46-meta-row mono" style="display:block;font-size:10px">${stageRows}</div>
    `;
  } else if (adRes) {
    bodyHtml = `
      <div class="v46-kpi-grid">
        <div class="v46-kpi"><span>${isRu ? "Макс. охват" : "Max Engage"}</span><strong class="ok-tag">${adRes.max_engagement_deg_actual.toFixed(1)}° / ${adRes.target_engagement_deg}°</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Пик Kienzle" : "Peak Force"}</span><strong>${adRes.peak_force_n.toFixed(0)} Н (${adRes.peak_power_kw.toFixed(2)} кВт)</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Отжим δ" : "Deflection"}</span><strong class="${adRes.deflection_ok ? "ok-tag" : "err-tag"}">${adRes.peak_deflection_mm.toFixed(4)} мм</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Трох. петель" : "Troch. Loops"}</span><strong>${adRes.trochoidal_loops_count} | ISO ${adRes.iso_valid ? "PASS" : "FAIL"}</strong></div>
      </div>
      <div class="v46-meta-row">
        <span><strong>ae:</strong> ${adRes.nominal_ae_mm} мм | <strong>F:</strong> ${adRes.min_feed_mm_min.toFixed(0)}–${adRes.max_feed_mm_min.toFixed(0)} мм/мин | <strong>MRR:</strong> ${adRes.mrr_cm3_min} см³/мин</span>
      </div>
    `;
  }

  return `
    <div id="adaptiveRestCard" class="stat-card v46-card">
      <div class="v46-card-head">
        <strong>${isRu ? "Adaptive Clearing (Kienzle) & 3D IPW Доработка" : "Adaptive Clearing (Kienzle) & 3D IPW Rest"}</strong>
        <span class="v46-badge">≤45° / D20→D4</span>
      </div>
      <div class="v46-form-grid">
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Материал (ГОСТ)" : "Material"}</span>
          <select id="arMaterial">${matOpts}</select>
        </label>
        <label class="v46-fld"><span>Угол охвата, °</span><input id="arMaxEng" type="number" min="15" max="60" step="5" value="${cfg.max_engagement_deg}"/></label>
        <label class="v46-fld"><span>Фреза Ø, мм</span><input id="arToolDiam" type="number" min="2" max="40" step="1" value="${cfg.tool_diameter_mm}"/></label>
        <label class="v46-fld v46-span2"><span>Цепочка IPW-фрез (мм)</span><input id="arRestTools" type="text" value="${escAttr(cfg.rest_tools)}"/></label>
      </div>
      <div class="v46-btn-row">
        <button id="btnArRunAdaptive" type="button" class="mini-btn pb-btn-primary">${isRu ? "Адаптивная выборка" : "Adaptive Clearing"}</button>
        <button id="btnArRunRest" type="button" class="mini-btn">${isRu ? "IPW Доработка (D20→D10→D4)" : "IPW Rest (D20->D10->D4)"}</button>
      </div>
      <div id="arResultBox">${bodyHtml}</div>
    </div>
  `;
}

function _wireAdaptiveRestCardEvents(box, state) {
  const readCfg = () => ({
    material_key: String(box.querySelector("#arMaterial")?.value || "steel_45"),
    max_engagement_deg: Number(box.querySelector("#arMaxEng")?.value || 45),
    tool_diameter_mm: Number(box.querySelector("#arToolDiam")?.value || 12),
    rest_tools: String(box.querySelector("#arRestTools")?.value || "20, 10, 4"),
  });
  box.querySelector("#btnArRunAdaptive")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const cfg = readCfg();
      state.adaptiveRestConfig = cfg;
      const resp = await fetch("/api/cam/adaptive-clearing", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          material_key: cfg.material_key,
          max_engagement_deg: cfg.max_engagement_deg,
          tool_diameter_mm: cfg.tool_diameter_mm,
        }),
      });
      if (resp.ok) {
        state.adaptiveResult = await resp.json();
        state.ipwRestResult = null;
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
  box.querySelector("#btnArRunRest")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const cfg = readCfg();
      state.adaptiveRestConfig = cfg;
      const diams = cfg.rest_tools
        .split(/[,\s;]+/)
        .map((x) => Number(x))
        .filter((x) => Number.isFinite(x) && x > 0.5);
      const resp = await fetch("/api/cam/ipw-rest-machining", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          material_key: cfg.material_key,
          tool_diameters_mm: diams.length >= 2 ? diams : [20, 10, 4],
          use_rust_tridexel: true,
          tridexel_resolution: [36, 36, 12],
        }),
      });
      if (resp.ok) {
        state.ipwRestResult = await resp.json();
        state.adaptiveResult = null;
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
}

// -----------------------------------------------------------------------------
// STEP Doctor (OpenCASCADE Healing) & ESKD 2D Projections Exporter (DXF / SVG)
// -----------------------------------------------------------------------------
function _renderStepDoctor2dCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.stepDoctorConfig || { preset_key: "flange_bracket" };
  state.stepDoctorConfig = cfg;
  const docRes = state.stepDoctorResult || null;
  const projRes = state.projections2dResult || null;

  const presets = [
    ["flange_bracket", "Фланец-кронштейн (отверстия + бобышка)"],
    ["revolved_shaft", "Ступенчатый вал вращения"],
    ["pocketed_housing", "Корпус с карманом и фасками"],
    ["clamp_fixture", "Прижим оснастки"],
  ];
  const presetOpts = presets
    .map(([k, lbl]) => `<option value="${k}" ${cfg.preset_key === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "Диагностика и лечение B-Rep (ShapeFix_Shape, Sewing, Wireframe→Solid) и автоматическая генерация 3-х ортогональных проекций ЕСКД с размерами в SVG и DXF."
      : "OpenCASCADE B-Rep healing (ShapeFix_Shape, Sewing, Wireframe->Solid) and ESKD 3-view 2D engineering projections with dimensions in SVG & DXF."
  }</div>`;

  if (docRes) {
    const b = docRes.before || {};
    const a = docRes.after || {};
    const stCls = docRes.status === "healthy" || docRes.status === "healed" ? "ok-tag" : "warn-tag";
    bodyHtml = `
      <div class="v46-kpi-grid">
        <div class="v46-kpi"><span>${isRu ? "Статус B-Rep" : "B-Rep Status"}</span><strong class="${stCls}">${escAttr(String(docRes.status).toUpperCase())}</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Тела / Грани" : "Solids / Faces"}</span><strong>${a.solids || 0} / ${a.faces || 0}</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Своб. рёбра" : "Free Edges"}</span><strong class="${(a.free_edges || 0) === 0 ? "ok-tag" : "err-tag"}">${b.free_edges || 0} → ${a.free_edges || 0}</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Объём" : "Volume"}</span><strong>${(Number(a.volume_mm3 || 0) / 1000).toFixed(2)} см³</strong></div>
      </div>
      <div class="v46-meta-row mono" style="font-size:10px">
        <span><strong>Операции:</strong> ${escAttr((docRes.actions_applied || []).join(", ") || "—")}</span>
      </div>
    `;
  }

  if (projRes && projRes.svg_content) {
    const diams = (projRes.detected_diameters_mm || []).slice(0, 4).map((d) => `Ø${d}`).join(", ") || "—";
    const fitSvg = String(projRes.svg_content).replace(
      "<svg ",
      '<svg style="width:100%;height:auto;display:block" '
    );
    bodyHtml += `
      <div class="v46-kpi-grid" style="margin-top:6px">
        <div class="v46-kpi"><span>${isRu ? "Видимые / Скрытые" : "Vis / Hid"}</span><strong>${projRes.total_visible_curves} / ${projRes.total_hidden_curves}</strong></div>
        <div class="v46-kpi"><span>${isRu ? "Размеры / Ø" : "Dims / Ø"}</span><strong>${projRes.dimensions_count} (${escAttr(diams)})</strong></div>
      </div>
      <div class="v46-chart-wrap" style="background:#fff;padding:4px;overflow:hidden">${fitSvg}</div>
      <div class="v46-btn-row" style="margin-top:4px">
        <button id="btnSdDlSvg" type="button" class="mini-btn">${isRu ? "Скачать SVG" : "Download SVG"}</button>
        <button id="btnSdDlDxf" type="button" class="mini-btn">${isRu ? "Скачать DXF (ЕСКД)" : "Download DXF"}</button>
      </div>
    `;
  }

  return `
    <div id="stepDoctor2dCard" class="stat-card v46-card">
      <div class="v46-card-head">
        <strong>${isRu ? "STEP Doctor & 2D-чертёж (DXF / SVG)" : "STEP Doctor & 2D Drawing (DXF / SVG)"}</strong>
        <span class="v46-badge">OCP HLR + DXF</span>
      </div>
      <div class="v46-form-grid">
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Деталь / CAD-модель" : "Part / CAD Model"}</span>
          <select id="sdPreset">${presetOpts}</select>
        </label>
      </div>
      <div class="v46-btn-row">
        <button id="btnSdHeal" type="button" class="mini-btn pb-btn-primary">${isRu ? "Диагностика и лечение STEP" : "STEP Doctor Heal"}</button>
        <button id="btnSdProj2d" type="button" class="mini-btn">${isRu ? "2D-проекции (DXF/SVG)" : "2D Projections (DXF/SVG)"}</button>
      </div>
      <div id="sdResultBox">${bodyHtml}</div>
    </div>
  `;
}

function _wireStepDoctor2dCardEvents(box, state) {
  const _payload = () => {
    const preset_key = String(box.querySelector("#sdPreset")?.value || "flange_bracket");
    state.stepDoctorConfig = { preset_key };
    if (state.partId && preset_key === "__current__") {
      return { part_id: state.partId };
    }
    return { preset_key };
  };
  box.querySelector("#btnSdHeal")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const resp = await fetch("/api/cad/step-doctor", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(_payload()),
      });
      if (resp.ok) {
        state.stepDoctorResult = await resp.json();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
  box.querySelector("#btnSdProj2d")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const resp = await fetch("/api/cad/projections-2d", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(_payload()),
      });
      if (resp.ok) {
        state.projections2dResult = await resp.json();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
  const _dlText = (text, fname, mime) => {
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fname;
    a.click();
    URL.revokeObjectURL(url);
  };
  box.querySelector("#btnSdDlSvg")?.addEventListener("click", () => {
    const p = state.projections2dResult;
    if (p?.svg_content) _dlText(p.svg_content, `${p.part_name || "drawing"}_2d.svg`, "image/svg+xml");
  });
  box.querySelector("#btnSdDlDxf")?.addEventListener("click", () => {
    const p = state.projections2dResult;
    if (p?.dxf_content) _dlText(p.dxf_content, `${p.part_name || "drawing"}_2d.dxf`, "application/dxf");
  });
}

// -----------------------------------------------------------------------------
// CIMCO Edit / VERICUT Light Mode (9-Controller Import, Step, Telemetry & Diff)
// -----------------------------------------------------------------------------
const _DEFAULT_CIMCO_NC_A = `%
O5001 (CIMCO LIGHT - REV A)
#100 = 0
#101 = 22.0
G90 G17 G54 G40 G49 G80
T01 M06
S3800 M03
G00 X0.0 Y0.0 Z15.0
G01 Z-3.0 F260.0
G01 X55.0 Y0.0 F480.0
G01 X55.0 Y35.0 F480.0
G02 X35.0 Y55.0 I-20.0 J0.0 F420.0
G01 X0.0 Y55.0 F480.0
G01 X0.0 Y0.0 F480.0
G00 Z15.0
M30
%`;

const _DEFAULT_CIMCO_NC_B = `%
O5001 (CIMCO LIGHT - REV B OPTIMIZED)
#100 = 1
#101 = 22.0
G90 G17 G54 G40 G49 G80
T01 M06
S4200 M03
G00 X0.0 Y0.0 Z15.0
G01 Z-3.0 F320.0
G01 X55.0 Y0.0 F760.0
G01 X55.0 Y38.0 F760.0
G02 X35.0 Y58.0 I-20.0 J0.0 F620.0
G01 X0.0 Y58.0 F760.0
G01 X0.0 Y0.0 F760.0
G00 Z15.0
M30
%`;

function _renderCimcoLightCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.cimcoConfig || {
    dialect: "auto",
    material_key: "steel_45",
    filename: "external_part.nc",
    gcode: _DEFAULT_CIMCO_NC_A,
    gcode_b: _DEFAULT_CIMCO_NC_B,
    liveAuto: true,
  };
  if (typeof cfg.liveAuto !== "boolean") cfg.liveAuto = true;
  state.cimcoConfig = cfg;

  const dialects = [
    ["auto", "Авто (9 стоек)"],
    ["fanuc", "Fanuc 0i/31i (.nc/.tap)"],
    ["sinumerik", "Sinumerik 840D (.mpf)"],
    ["heidenhain", "Heidenhain TNC 640 (.h)"],
    ["baltsystem", "Балт-Систем NC-210/310"],
    ["haas", "Haas NGC"],
    ["mazak", "Mazak SmoothX (.eia)"],
    ["okuma", "Okuma OSP-P300 (.min)"],
    ["brother", "Brother Speedio"],
    ["syntec", "Syntec 6MB"],
  ];
  const dialOpts = dialects
    .map(([k, lbl]) => `<option value="${k}" ${cfg.dialect === k ? "selected" : ""}>${escAttr(lbl)}</option>`)
    .join("");

  return `
    <div id="cimcoLightCard" class="stat-card v46-card">
      <div class="v46-card-head">
        <strong>${isRu ? "Интерактивный G-код ↔ 3D Отладчик (CIMCO Light)" : "Interactive G-Code ↔ 3D Debugger (CIMCO Light)"}</strong>
        <span class="v46-badge">9 стоек · 3D · Live</span>
      </div>
      <div class="v46-form-grid">
        <label class="v46-fld v46-span2">
          <span>${isRu ? "Стойка ЧПУ" : "CNC Dialect"}</span>
          <select id="cimcoDialect">${dialOpts}</select>
        </label>
      </div>
      <input id="cimcoFileInput" type="file" accept=".nc,.tap,.mpf,.h,.eia,.min,.cnc,.txt" style="display:none"/>
      <textarea id="cimcoCodeInput" class="v46-code mono" rows="5" style="width:100%;box-sizing:border-box;resize:vertical;margin-top:4px" spellcheck="false">${escAttr(cfg.gcode)}</textarea>
      <div class="v46-btn-row" style="align-items:center">
        <button id="btnCimcoUpload" type="button" class="mini-btn">${isRu ? "Открыть .nc/.mpf/.h" : "Open NC File"}</button>
        <button id="btnCimcoInspect" type="button" class="mini-btn pb-btn-primary">${isRu ? "3D Бэкплот" : "3D Backplot"}</button>
        <button id="btnCimcoLiveApply" type="button" class="mini-btn">${isRu ? "Применить правку" : "Live Edit"}</button>
        <button id="btnCimcoDiff" type="button" class="mini-btn">${isRu ? "G-code Diff" : "G-code Diff"}</button>
      </div>
      <label style="display:flex;align-items:center;gap:6px;margin-top:4px;font-size:11px;cursor:pointer">
        <input id="cimcoLiveToggle" type="checkbox"${cfg.liveAuto ? " checked" : ""}/>
        <span>${isRu ? "Авто-пересчёт 3D / ISO / TriDexel при вводе G-кода" : "Live 3D / ISO / TriDexel recalc on edit"}</span>
      </label>
      <div id="cimcoResultBox"></div>
    </div>
  `;
}

function _buildCimcoResultBoxDom(resultBox, state, onSelectSegment, scrollActiveLine = false) {
  if (!resultBox) return;
  const isRu = getLang() !== "en";
  resultBox.textContent = "";
  const res = state.cimcoResult || null;
  const liveMeta = state.cimcoLiveMeta || null;
  const diffRes = state.cimcoDiffResult || null;
  const activeIdx = Number(state.cimcoActiveSeg ?? 0);

  if (!res || !Array.isArray(res.segments) || res.segments.length === 0) {
    const note = document.createElement("div");
    note.className = "muted-note";
    note.textContent = isRu
      ? "Двусторонняя синхронизация строка G-кода ↔ 3D-сегмент, живое редактирование с пересчётом ISO-6983/TriDexel, телеметрия (X/Y/Z/A/B/C, F, S, T, G-моды, кВт, G41.2/G42.2) и G-code Diff."
      : "Bidirectional G-code line ↔ 3D segment sync, live edit with instant ISO-6983/TriDexel recalc, telemetry (X/Y/Z/A/B/C, F, S, T, G-modes, kW, G41.2/G42.2) & G-code Diff.";
    resultBox.appendChild(note);
  } else {
    const segIdx = Math.max(0, Math.min(res.segments.length - 1, activeIdx));
    const seg = res.segments[segIdx];
    const lineNo = seg.line_no ?? seg.source_line;
    const colCnt = Array.isArray(res.collisions) ? res.collisions.length : 0;

    // 1) KPI grid (pure DOM + textContent -> 100% XSS-safe)
    const kpiGrid = document.createElement("div");
    kpiGrid.className = "v46-kpi-grid";
    const addKpi = (label, value, cls = "") => {
      const card = document.createElement("div");
      card.className = "v46-kpi";
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      if (cls) st.className = cls;
      st.textContent = value;
      card.appendChild(sp);
      card.appendChild(st);
      kpiGrid.appendChild(card);
    };
    addKpi(
      isRu ? "Стойка / ISO" : "Ctrl / ISO",
      `${String(res.dialect || "").toUpperCase()} · ${res.iso_valid ? "ISO OK" : "ISO ERR"}`,
      res.valid && res.iso_valid ? "ok-tag" : "err-tag"
    );
    const dtTxt =
      liveMeta && Math.abs(Number(liveMeta.cycle_time_delta_sec || 0)) > 1e-4
        ? ` (${liveMeta.cycle_time_delta_sec > 0 ? "+" : ""}${Number(liveMeta.cycle_time_delta_sec).toFixed(2)} с)`
        : "";
    addKpi(
      isRu ? "Цикл / Коллизии" : "Cycle / Collisions",
      `${Number(res.estimated_time_sec).toFixed(1)} с${dtTxt} · ${colCnt}`,
      colCnt === 0 ? "ok-tag" : "err-tag"
    );
    addKpi(
      isRu ? "Сегмент / Строка" : "Seg / Line",
      `${segIdx + 1}/${res.segment_count} (L${lineNo})`
    );
    addKpi(
      isRu ? "Мощность / Инстр." : "Power / Tool",
      `${Number(seg.power_kw).toFixed(2)} кВт · T${String(seg.tool_number).padStart(2, "0")}`
    );
    resultBox.appendChild(kpiGrid);

    // 2) Live telemetry block: X/Y/Z/A/B/C, F, S, T, G-modes, 3D normal, Macro B
    const tel = document.createElement("div");
    tel.id = "cimcoTelemetryBox";
    tel.className = "v46-meta-row mono";
    tel.style.cssText = "font-size:10px;display:block;line-height:1.45";

    const row1 = document.createElement("div");
    row1.textContent = `XYZ: ${seg.p1[0].toFixed(2)} / ${seg.p1[1].toFixed(2)} / ${seg.p1[2].toFixed(2)} | ABC: ${seg.a_deg.toFixed(1)}° / ${seg.b_deg.toFixed(1)}° / ${seg.c_deg.toFixed(1)}°`;
    tel.appendChild(row1);

    const row2 = document.createElement("div");
    const varsStr = Object.entries(seg.variables_snapshot || {})
      .slice(0, 4)
      .map(([k, v]) => `${k}=${Number(v).toFixed(1)}`)
      .join(" ");
    const isG93 = Array.isArray(seg.g_modes) && seg.g_modes.includes("G93");
    const feedUnit = isG93 ? (isRu ? "1/мин" : "1/min") : (isRu ? "мм/мин" : "mm/min");
    row2.textContent = `F: ${seg.feed_mm_min.toFixed(isG93 ? 1 : 0)} ${feedUnit} | S: ${seg.rpm.toFixed(0)} ${isRu ? "об/мин" : "rpm"} | T${String(seg.tool_number).padStart(2, "0")} | t: ${seg.cumulative_time_sec.toFixed(2)} с${varsStr ? ` | ${varsStr}` : ""}`;
    tel.appendChild(row2);

    const row3 = document.createElement("div");
    const gModesStr = Array.isArray(seg.g_modes) && seg.g_modes.length ? seg.g_modes.join(" ") : seg.comp_mode || "G40";
    let modeLine = `${isRu ? "G-моды" : "G-modes"}: ${gModesStr}`;
    if (seg.comp_3d_active && Array.isArray(seg.surface_normal)) {
      modeLine += ` | N3D(${seg.surface_normal.map((v) => Number(v).toFixed(3)).join(",")})`;
    }
    row3.textContent = modeLine;
    tel.appendChild(row3);
    resultBox.appendChild(tel);

    // 3) ISO / collision diagnostics (pure textContent -> XSS-safe)
    const allErrors = [...(res.iso_errors || []), ...(res.issues || [])];
    if (allErrors.length > 0) {
      const errBox = document.createElement("div");
      errBox.className = "v46-meta-row mono err-tag";
      errBox.style.cssText = "font-size:10px;display:block;margin-top:4px;white-space:pre-wrap";
      errBox.textContent = allErrors.slice(0, 4).join("\n");
      resultBox.appendChild(errBox);
    }

    // 4) Step Back / Step Forward / Exit 3D buttons
    const btnRow = document.createElement("div");
    btnRow.className = "v46-btn-row";
    btnRow.style.marginTop = "4px";
    const mkBtn = (id, label, cls, onClick) => {
      const b = document.createElement("button");
      b.id = id;
      b.type = "button";
      b.className = cls;
      b.textContent = label;
      b.addEventListener("click", onClick);
      return b;
    };
    btnRow.appendChild(
      mkBtn("btnCimcoStepBack", `◀ ${isRu ? "Шаг" : "Back"}`, "mini-btn", () =>
        onSelectSegment(Number(state.cimcoActiveSeg || 0) - 1, false, true)
      )
    );
    btnRow.appendChild(
      mkBtn("btnCimcoStepFwd", `${isRu ? "Шаг" : "Next"} ▶`, "mini-btn pb-btn-primary", () =>
        onSelectSegment(Number(state.cimcoActiveSeg || 0) + 1, false, true)
      )
    );
    btnRow.appendChild(
      mkBtn("btnCimcoExit3D", isRu ? "В CAD-сцену" : "Exit 3D", "mini-btn", () => clearCimcoToolpath3D())
    );
    resultBox.appendChild(btnRow);

    // 5) Interactive scrollable G-code line listing (all lines up to 1500, built with textContent)
    const linesBox = document.createElement("div");
    linesBox.id = "cimcoLinesBox";
    linesBox.className = "v46-code mono";
    linesBox.style.cssText = "max-height:132px;overflow-y:auto;margin-top:5px;padding:3px";

    const errLineSet = new Set();
    for (const msg of allErrors) {
      const m = /^L(\d+):/i.exec(String(msg));
      if (m) errLineSet.add(Number(m[1]));
    }

    const srcLines = Array.isArray(res.source_lines) ? res.source_lines.slice(0, 1500) : [];
    let activeRowEl = null;
    srcLines.forEach((lnTxt, idx) => {
      const lnNo = idx + 1;
      const isAct = lnNo === lineNo;
      const segList = res.line_to_segments?.[String(lnNo)];
      const hasSeg = Array.isArray(segList) && segList.length > 0;
      const hasErr = errLineSet.has(lnNo);

      const row = document.createElement("div");
      row.className = `cimco-ln${isAct ? " is-active" : ""}${hasErr ? " gc-error" : ""}`;
      row.dataset.cimcoLine = String(lnNo);
      row.style.cssText = `cursor:${hasSeg ? "pointer" : "default"};padding:1px 4px;border-radius:3px;background:${
        isAct ? "#dbeafe" : hasErr ? "#fee2e2" : "transparent"
      };font-weight:${isAct ? "600" : "400"};white-space:nowrap;overflow:hidden;text-overflow:ellipsis`;

      const numSpan = document.createElement("span");
      numSpan.style.cssText = "color:#64748b;margin-right:6px;user-select:none";
      numSpan.textContent = String(lnNo).padStart(3, " ");
      const txtSpan = document.createElement("span");
      txtSpan.textContent = String(lnTxt ?? "");
      row.appendChild(numSpan);
      row.appendChild(txtSpan);

      if (hasSeg) {
        row.addEventListener("click", () => {
          onSelectSegment(segList[0], false, false);
        });
      }
      if (isAct) activeRowEl = row;
      linesBox.appendChild(row);
    });
    resultBox.appendChild(linesBox);
    if (scrollActiveLine && activeRowEl) {
      activeRowEl.scrollIntoView({ block: "nearest" });
    }
  }

  // 6) Optional G-code Diff summary (pure textContent -> XSS-safe)
  if (diffRes) {
    const dt = Number(diffRes.time_delta_sec || 0);
    const dtSign = dt > 0 ? "+" : "";
    const diffGrid = document.createElement("div");
    diffGrid.className = "v46-kpi-grid";
    diffGrid.style.marginTop = "6px";
    const addDKpi = (label, value, cls = "") => {
      const card = document.createElement("div");
      card.className = "v46-kpi";
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      if (cls) st.className = cls;
      st.textContent = value;
      card.appendChild(sp);
      card.appendChild(st);
      diffGrid.appendChild(card);
    };
    addDKpi(
      isRu ? "Дельта времени" : "Time Delta",
      `${dtSign}${dt.toFixed(2)} с (${dtSign}${Number(diffRes.time_delta_pct).toFixed(1)}%)`,
      dt <= 0 ? "ok-tag" : "warn-tag"
    );
    addDKpi(isRu ? "Макс. откл. 3D" : "Max 3D Dev", `${Number(diffRes.max_trajectory_deviation_mm).toFixed(2)} мм`);
    addDKpi(isRu ? "Дельта резания" : "Cut Delta", `${Number(diffRes.cutting_length_delta_mm).toFixed(1)} мм`);
    addDKpi(
      isRu ? "Строки (+/-/Δ)" : "Lines",
      `+${diffRes.lines_added}/-${diffRes.lines_removed}/Δ${diffRes.lines_changed}`
    );
    resultBox.appendChild(diffGrid);

    const pre = document.createElement("pre");
    pre.className = "v46-code mono";
    pre.style.cssText = "max-height:84px;overflow:auto;margin-top:4px";
    pre.textContent = String(diffRes.unified_diff || "Файлы идентичны").split("\n").slice(0, 12).join("\n");
    resultBox.appendChild(pre);
  }
}

function _wireCimcoLightCardEvents(box, state) {
  const resultBox = box.querySelector("#cimcoResultBox");
  const codeInput = box.querySelector("#cimcoCodeInput");
  const liveToggle = box.querySelector("#cimcoLiveToggle");
  let liveDebounceTimer = null;
  let liveReqSeq = 0;

  const getCursorLine = () => {
    if (!codeInput) return 1;
    const pos = Math.max(0, Number(codeInput.selectionStart || 0));
    return String(codeInput.value || "").slice(0, pos).split("\n").length;
  };

  const selectSegment = (idx, focusCam = false, scrollLine = false) => {
    const res = state.cimcoResult;
    if (!res || !Array.isArray(res.segments) || !res.segments.length) return;
    state.cimcoActiveSeg = Math.max(0, Math.min(res.segments.length - 1, idx));
    renderCimcoToolpath3D(res, state.cimcoActiveSeg, focusCam, (pickedIdx) => selectSegment(pickedIdx, false, true));
    _buildCimcoResultBoxDom(resultBox, state, selectSegment, scrollLine);
  };

  // Initial safe DOM population inside #cimcoResultBox
  _buildCimcoResultBoxDom(resultBox, state, selectSegment, false);

  const runLiveEdit = async (focusCam = false) => {
    const seq = ++liveReqSeq;
    const dialect = String(box.querySelector("#cimcoDialect")?.value || "auto");
    const gcode = String(codeInput?.value || _DEFAULT_CIMCO_NC_A);
    if (!gcode.trim()) return;
    const prevGcode = state.cimcoLastValidGcode ?? state.cimcoConfig.gcode;
    state.cimcoConfig.dialect = dialect;
    state.cimcoConfig.gcode = gcode;
    const resp = await fetch("/api/cimco/live-edit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        gcode,
        previous_gcode: prevGcode,
        cursor_line: getCursorLine(),
        filename: state.cimcoConfig.filename || "live_edit.nc",
        dialect,
        material_key: state.cimcoConfig.material_key || "steel_45",
        run_tri_dexel: true,
        tri_dexel_resolution: [24, 24, 16],
      }),
    });
    if (seq !== liveReqSeq || !resp.ok) return;
    const data = await resp.json();
    state.cimcoResult = data.inspect;
    state.cimcoLiveMeta = data;
    state.cimcoActiveSeg = Number(data.active_segment_index || 0);
    state.cimcoLastValidGcode = gcode;
    renderCimcoToolpath3D(data.inspect, state.cimcoActiveSeg, focusCam, (pickedIdx) =>
      selectSegment(pickedIdx, false, true)
    );
    _buildCimcoResultBoxDom(resultBox, state, selectSegment, true);
  };

  liveToggle?.addEventListener("change", () => {
    state.cimcoConfig.liveAuto = Boolean(liveToggle.checked);
  });

  codeInput?.addEventListener("input", () => {
    state.cimcoConfig.gcode = String(codeInput.value || "");
    if (!state.cimcoConfig.liveAuto) return;
    clearTimeout(liveDebounceTimer);
    liveDebounceTimer = setTimeout(() => {
      runLiveEdit(false);
    }, 280);
  });

  box.querySelector("#btnCimcoLiveApply")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      await runLiveEdit(false);
    } finally {
      btn.disabled = false;
    }
  });

  box.querySelector("#btnCimcoUpload")?.addEventListener("click", () => {
    box.querySelector("#cimcoFileInput")?.click();
  });
  box.querySelector("#cimcoFileInput")?.addEventListener("change", async (ev) => {
    const file = ev.target?.files?.[0];
    if (!file) return;
    const dialect = String(box.querySelector("#cimcoDialect")?.value || "auto");
    const fd = new FormData();
    fd.append("file", file);
    const resp = await fetch(`/api/cimco/import-file?dialect=${encodeURIComponent(dialect)}&run_tri_dexel=true`, {
      method: "POST",
      body: fd,
    });
    if (resp.ok) {
      const data = await resp.json();
      state.cimcoConfig.filename = data.filename;
      state.cimcoConfig.gcode = (data.source_lines || []).join("\n");
      state.cimcoLastValidGcode = state.cimcoConfig.gcode;
      if (codeInput) codeInput.value = state.cimcoConfig.gcode;
      state.cimcoResult = data;
      state.cimcoLiveMeta = null;
      state.cimcoActiveSeg = 0;
      renderCimcoToolpath3D(data, 0, true, (pickedIdx) => selectSegment(pickedIdx, false, true));
      _buildCimcoResultBoxDom(resultBox, state, selectSegment, true);
    }
  });

  box.querySelector("#btnCimcoInspect")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const dialect = String(box.querySelector("#cimcoDialect")?.value || "auto");
      const gcode = String(codeInput?.value || _DEFAULT_CIMCO_NC_A);
      state.cimcoConfig.dialect = dialect;
      state.cimcoConfig.gcode = gcode;
      state.cimcoLastValidGcode = gcode;
      const resp = await fetch("/api/cimco/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gcode,
          filename: state.cimcoConfig.filename || "external_part.nc",
          dialect,
          material_key: state.cimcoConfig.material_key || "steel_45",
          run_tri_dexel: true,
          tri_dexel_resolution: [24, 24, 16],
        }),
      });
      if (resp.ok) {
        const data = await resp.json();
        state.cimcoResult = data;
        state.cimcoLiveMeta = null;
        state.cimcoActiveSeg = 0;
        renderCimcoToolpath3D(data, 0, true, (pickedIdx) => selectSegment(pickedIdx, false, true));
        _buildCimcoResultBoxDom(resultBox, state, selectSegment, true);
      }
    } finally {
      btn.disabled = false;
    }
  });

  box.querySelector("#btnCimcoDiff")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const gcodeA = String(codeInput?.value || _DEFAULT_CIMCO_NC_A);
      const gcodeB = state.cimcoConfig.gcode_b || _DEFAULT_CIMCO_NC_B;
      state.cimcoConfig.gcode = gcodeA;
      const resp = await fetch("/api/cimco/diff", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          gcode_a: gcodeA,
          gcode_b: gcodeB,
          label_a: "Текущая УП",
          label_b: "Оптимизированная УП",
        }),
      });
      if (resp.ok) {
        state.cimcoDiffResult = await resp.json();
        _buildCimcoResultBoxDom(resultBox, state, selectSegment, false);
      }
    } finally {
      btn.disabled = false;
    }
  });
}

// =============================================================================
// ISO-1832 Indexable Inserts & 3D Holders (BT40 / HSK-A63 / VDI40 / CAPTO C6)
// =============================================================================

function _renderIso1832ToolingCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.iso1832Config || {
    material_key: "steel_45",
    operation_kind: "turning_rough",
    interface_type: "CAPTO C6",
    tool_diameter_mm: 32,
    overhang_mm: 45,
  };
  state.iso1832Config = cfg;
  const rec = state.iso1832Recommendation || null;
  const col = state.iso1832Collision || null;

  let bodyHtml = `<div class="muted-note">${
    isRu
      ? "Подберите пластину ISO-1832 (CNMG/WNMG/DCMT/VNMG/APMT/SPMT/CCMT) и 3D-державку (BT40/HSK-A63/VDI40/CAPTO C6) под ГОСТ-материал с проверкой в Rust MachineCollisionTree."
      : "Auto-select ISO-1832 insert and 3D holder with GOST Kienzle regimes and Rust MachineCollisionTree verification."
  }</div>`;

  if (rec) {
    const ins = rec.insert || {};
    const hld = rec.holder || {};
    const stepsHtml = (hld.steps || [])
      .map((s) => `${escAttr(s.name)}: Ø${s.diameter_mm}×${(Number(s.z_end_mm) - Number(s.z_start_mm)).toFixed(0)}`)
      .join(" | ");
    const colHtml = col
      ? `<div class="swiss-metrics mono" style="margin-top:4px">
           <div>Rust 3D-проверка (${escAttr(col.engine)}): <strong class="${col.collision_free ? "ok-tag" : "err-tag"}">${
             col.collision_free ? "0 КОЛЛИЗИЙ" : `${col.collision_count} КОЛЛИЗ.`
           }</strong> (${col.checked_poses} поз, узлов: ${(col.kinematic_tree?.nodes || []).length})</div>
         </div>`
      : "";
    const expNote = state.iso1832ExportNote
      ? `<div class="mono muted-note" style="margin-top:4px">${escAttr(state.iso1832ExportNote)}</div>`
      : "";

    bodyHtml = `
      <div class="swiss-metrics mono">
        <div><strong>${escAttr(ins.code)}</strong> (${escAttr(ins.shape_name)}) · ${escAttr(ins.grade)} / ${escAttr(ins.coating)}</div>
        <div>3D-державка: <strong>${escAttr(hld.name)}</strong> (${escAttr(hld.interface_type)}, L=${hld.gauge_length_mm} мм, до ${hld.max_rpm} об/мин)</div>
        <div class="muted-note">Ступени 3D: ${stepsHtml}</div>
        <div>${escAttr(rec.gost_grade)} (ISO ${escAttr(rec.iso_group)}): Vc=<strong>${rec.vc_m_min}</strong> м/мин | S=<strong>${rec.rpm}</strong> об/мин | F=<strong>${rec.feed_per_unit_mm}</strong> ${escAttr(rec.feed_unit)} (${rec.feed_mm_min} мм/мин)</div>
        <div>ap=<strong>${rec.ap_mm}</strong> мм | Fc=<strong>${rec.fc_peak_n}</strong> Н | P=<strong>${rec.spindle_power_kw}</strong> кВт | Отжим: <strong>${rec.deflection_mm}</strong> мм · <span class="${rec.overall_safe ? "ok-tag" : "warn-tag"}">${rec.overall_safe ? "БЕЗОПАСНО" : "ВНИМАНИЕ"}</span></div>
      </div>
      <div class="swiss-row" style="margin-top:5px">
        <button id="btnIso1832Check3d" type="button" class="swiss-ch-tab">${isRu ? "3D Коллизии (Rust)" : "3D Collision"}</button>
        <button id="btnIso1832ExportJson" type="button" class="swiss-ch-tab">.tools.json</button>
        <button id="btnIso1832ExportCsv" type="button" class="swiss-ch-tab">.csv</button>
      </div>
      ${colHtml}
      ${expNote}
    `;
  }

  return `
    <div id="iso1832ToolingCard" class="stat-card gantt-card swiss-card">
      <div class="gantt-hdr">
        <strong>${isRu ? "Каталог ISO-1832 и 3D-державки (BT40 / HSK / VDI / CAPTO)" : "ISO-1832 Inserts & 3D Holders"}</strong>
        <span class="pill mono">ISO-1832</span>
      </div>
      <div class="swiss-controls">
        <div class="swiss-row">
          <select id="iso1832Material" class="swiss-select" style="flex:1">
            <option value="steel_45"${cfg.material_key === "steel_45" ? " selected" : ""}>Сталь 45 (P)</option>
            <option value="steel_40x"${cfg.material_key === "steel_40x" ? " selected" : ""}>40Х (P)</option>
            <option value="stainless_12x18h10t"${cfg.material_key === "stainless_12x18h10t" ? " selected" : ""}>12Х18Н10Т (M)</option>
            <option value="aluminum_d16t"${cfg.material_key === "aluminum_d16t" ? " selected" : ""}>Д16Т (N)</option>
            <option value="titanium_vt6"${cfg.material_key === "titanium_vt6" ? " selected" : ""}>ВТ6 Титан (S)</option>
            <option value="cast_iron_sch20"${cfg.material_key === "cast_iron_sch20" ? " selected" : ""}>СЧ20 Чугун (K)</option>
          </select>
          <select id="iso1832Op" class="swiss-select" style="flex:1">
            <option value="turning_rough"${cfg.operation_kind === "turning_rough" ? " selected" : ""}>Точение черновое</option>
            <option value="turning_finish"${cfg.operation_kind === "turning_finish" ? " selected" : ""}>Точение чистовое</option>
            <option value="boring"${cfg.operation_kind === "boring" ? " selected" : ""}>Расточка</option>
            <option value="milling_rough"${cfg.operation_kind === "milling_rough" ? " selected" : ""}>Фрезерование 90°</option>
            <option value="pocket"${cfg.operation_kind === "pocket" ? " selected" : ""}>Карман / Контур</option>
            <option value="drilling"${cfg.operation_kind === "drilling" ? " selected" : ""}>Сверление корпус.</option>
          </select>
        </div>
        <div class="swiss-row">
          <select id="iso1832Interface" class="swiss-select" style="flex:1">
            <option value="CAPTO C6"${cfg.interface_type === "CAPTO C6" ? " selected" : ""}>CAPTO C6</option>
            <option value="VDI40"${cfg.interface_type === "VDI40" ? " selected" : ""}>VDI40</option>
            <option value="HSK-A63"${cfg.interface_type === "HSK-A63" ? " selected" : ""}>HSK-A63</option>
            <option value="BT40"${cfg.interface_type === "BT40" ? " selected" : ""}>BT40</option>
          </select>
          <button id="btnIso1832Recommend" type="button" class="swiss-run-btn" style="flex:1">${isRu ? "Подобрать ISO-1832" : "Auto-Select"}</button>
        </div>
      </div>
      ${bodyHtml}
    </div>
  `;
}

function _wireIso1832ToolingCardEvents(box, state) {
  const recBtn = box.querySelector("#btnIso1832Recommend");
  if (!recBtn) return;

  recBtn.addEventListener("click", async () => {
    recBtn.disabled = true;
    try {
      const material_key = String(box.querySelector("#iso1832Material")?.value || "steel_45");
      const operation_kind = String(box.querySelector("#iso1832Op")?.value || "turning_rough");
      const interface_type = String(box.querySelector("#iso1832Interface")?.value || "CAPTO C6");
      state.iso1832Config = { ...state.iso1832Config, material_key, operation_kind, interface_type };
      const resp = await fetch("/api/tooling/iso1832/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          material_key,
          operation_kind,
          interface_type,
          tool_diameter_mm: operation_kind.startsWith("milling") || operation_kind === "pocket" ? 16 : 32,
          overhang_mm: 45,
        }),
      });
      if (resp.ok) {
        state.iso1832Recommendation = await resp.json();
        state.iso1832Collision = null;
        state.iso1832ExportNote = "";
        renderSimReport(state);
      }
    } finally {
      recBtn.disabled = false;
    }
  });

  box.querySelector("#btnIso1832Check3d")?.addEventListener("click", async (ev) => {
    const rec = state.iso1832Recommendation;
    if (!rec?.holder?.key) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const resp = await fetch("/api/tooling/iso1832/collision-check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          holder_key: rec.holder.key,
          tool_diameter_mm: rec.tool_spec?.diameter || 16,
          tool_overhang_mm: 45,
          obstacles: [{ name: "vise_jaw", bmin: [-60, 52, -20], bmax: [60, 72, 12] }],
          poses: [
            { x: 0, y: 0, z: 18 },
            { x: 20, y: 10, z: 8 },
          ],
        }),
      });
      if (resp.ok) {
        state.iso1832Collision = await resp.json();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  const runExport = async (fmt) => {
    const rec = state.iso1832Recommendation;
    if (!rec) return;
    const item = {
      tool_number: 1,
      name: rec.tool_spec?.name || rec.insert?.code || "ISO Tool",
      insert_code: rec.insert?.code || "CNMG 120408-PM",
      holder_key: rec.holder?.key || "bt40_er32_70",
      interface_type: rec.holder?.interface_type || "BT40",
      material_key: rec.material_key || "steel_45",
      operation_kind: rec.operation_kind || "turning_rough",
      diameter_mm: rec.tool_spec?.diameter || 16,
      nose_radius_mm: rec.insert?.nose_radius_mm || 0.8,
      overhang_mm: 45,
      gauge_length_mm: rec.holder?.gauge_length_mm || 70,
      vc_m_min: rec.vc_m_min || 180,
      rpm: rec.rpm || 2400,
      feed_mm: rec.feed_per_unit_mm || 0.15,
      ap_mm: rec.ap_mm || 2.0,
    };
    const resp = await fetch("/api/tooling/iso1832/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format: fmt, items: [item] }),
    });
    if (resp.ok) {
      const data = await resp.json();
      state.iso1832ExportNote = `Экспортировано: ${data.filename} (${data.content.length} байт)`;
      renderSimReport(state);
    }
  };

  box.querySelector("#btnIso1832ExportJson")?.addEventListener("click", () => runExport("tools_json"));
  box.querySelector("#btnIso1832ExportCsv")?.addEventListener("click", () => runExport("csv"));
}

// =============================================================================
// 10 Built-in End-to-End Tutorial Projects Gallery (UI v6)
// =============================================================================

const _TUTORIAL_GALLERY_LIST = [
  { id: "t01_turning_shaft", num: 1, title: "Токарный вал (G71/G76)", tag: "Токарка" },
  { id: "t02_millturn_c_axis", num: 2, title: "Штуцер C-ось (G112)", tag: "C-ось" },
  { id: "t03_mill_3plus2_indexed", num: 3, title: "3+2 Корпус (DMU 50)", tag: "3+2" },
  { id: "t04_five_axis_rtcp_impeller", num: 4, title: "5X Импеллер (RTCP)", tag: "5-ось" },
  { id: "t05_swiss_type_3ch", num: 5, title: "Swiss-Type 3 канала", tag: "Swiss" },
  { id: "t06_wire_edm_4axis", num: 6, title: "4X Wire EDM XYUV", tag: "Эрозия" },
  { id: "t07_robotics_6x_kuka", num: 7, title: "Робот KUKA KR 60-3", tag: "Робот" },
  { id: "t08_cad_to_cam_1click", num: 8, title: "CAD → CAM + 2D DXF", tag: "CAD" },
  { id: "t09_adaptive_kienzle_ipw_rest", num: 9, title: "Adaptive + IPW Rest", tag: "HSM" },
  { id: "t10_true_shape_nesting", num: 10, title: "2D True-Shape Раскрой", tag: "Раскрой" },
];

function _renderTutorialsGalleryCard(state) {
  const isRu = getLang() !== "en";
  const activeId = state.activeTutorialId || "t01_turning_shaft";
  const runRes = state.tutorialRunResult || null;

  const gridHtml = _TUTORIAL_GALLERY_LIST.map((item) => {
    const isAct = item.id === activeId;
    const pillStyle = isAct
      ? "font-size:9px;background:rgba(255,255,255,0.22);color:#fff;border-color:rgba(255,255,255,0.35)"
      : "font-size:9px";
    return `
      <button type="button" class="swiss-ch-tab${isAct ? " active" : ""}" data-tutorial-id="${escAttr(item.id)}" style="text-align:left;padding:4px 6px;font-size:11px;display:flex;justify-content:space-between;gap:4px">
        <span><strong>${item.num}.</strong> ${escAttr(item.title)}</span>
        <span class="pill mono" style="${pillStyle}">${escAttr(item.tag)}</span>
      </button>`;
  }).join("");

  let resHtml = `<div class="muted-note" style="margin-top:4px">${
    isRu
      ? "Выберите любой из 10 сквозных проектов-туториалов и нажмите «Запустить проект», чтобы пройти путь от STEP/CAD до готовой УП."
      : "Pick any of the 10 end-to-end tutorial projects and click Run to execute STEP/CAD -> verified NC."
  }</div>`;

  if (runRes && runRes.tutorial) {
    resHtml = `
      <div id="tutorialRunOutput" class="swiss-metrics mono" style="margin-top:5px">
        <div><strong>#${runRes.tutorial.number} ${escAttr(runRes.tutorial.title_ru)}</strong> · <span class="ok-tag">${escAttr(runRes.status.toUpperCase())}</span> (${runRes.elapsed_sec} с)</div>
        <div>${escAttr(runRes.summary_ru)}</div>
        <div>Операций: <strong>${runRes.operation_count}</strong> | Коллизий: <strong class="${runRes.collision_count === 0 ? "ok-tag" : "err-tag"}">${runRes.collision_count}</strong> | Строк УП: <strong>${runRes.gcode_lines}</strong></div>
        <pre class="mono" style="max-height:84px;overflow:auto;margin:4px 0 0;padding:4px;background:rgba(15,23,42,0.04);border-radius:4px;font-size:10px">${escAttr(runRes.gcode_preview || "")}</pre>
      </div>
    `;
  }

  return `
    <div id="tutorialsGalleryCard" class="stat-card gantt-card swiss-card">
      <div class="gantt-hdr">
        <strong>${isRu ? "Галерея 10 сквозных проектов-туториалов (от STEP/CAD до УП)" : "10 End-to-End Tutorial Projects"}</strong>
        <span class="pill mono">10 E2E</span>
      </div>
      <div id="tutorialsGrid" style="display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-top:5px">
        ${gridHtml}
      </div>
      <div class="swiss-row" style="margin-top:5px">
        <button id="btnRunTutorial" type="button" class="swiss-run-btn" style="flex:1">${isRu ? "Запустить выбранный туториал" : "Run Selected Tutorial"}</button>
      </div>
      ${resHtml}
    </div>
  `;
}

function _wireTutorialsGalleryCardEvents(box, state) {
  const runBtn = box.querySelector("#btnRunTutorial");
  if (!runBtn) return;

  box.querySelectorAll("[data-tutorial-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeTutorialId = btn.dataset.tutorialId || "t01_turning_shaft";
      renderSimReport(state);
    });
  });

  runBtn.addEventListener("click", async () => {
    const tid = state.activeTutorialId || "t01_turning_shaft";
    runBtn.disabled = true;
    try {
      const resp = await fetch(`/api/tutorials/${encodeURIComponent(tid)}/run`, {
        method: "POST",
      });
      if (resp.ok) {
        state.tutorialRunResult = await resp.json();
        renderSimReport(state);
      }
    } finally {
      runBtn.disabled = false;
    }
  });
}

// =============================================================================
// Manual Shop-Floor 3D Editing Card (Entry Drag, Keep-Out Clamps, G54->G55 IPW)
// =============================================================================

function _renderShopfloor3dEditCard(state) {
  const isRu = getLang() !== "en";
  const cfg = state.shopfloorEditCfg || {
    entry_x: 18,
    entry_y: 12,
    entry_z: 2,
    lead_mode: "helical",
    drag_enabled: false,
    clamp_name: "Прижим левый",
    clamp_x0: -25,
    clamp_x1: -5,
    clamp_y0: 14,
    clamp_y1: 32,
    clamp_z1: 18,
    avoid_mode: "lift_over",
    flip_axis: "X",
  };
  state.shopfloorEditCfg = cfg;
  const zones = state.shopfloorKeepOutZones || [];
  const ipwRes = state.shopfloorIpwTransfer || null;
  const epNote = state.shopfloorEntryNote || "";
  const koRep = state.shopfloorKeepOutReport || null;

  const zonesListHtml = zones.length
    ? zones
        .map(
          (z) => `
      <div class="cad-tree-row mono" style="font-size:10px">
        <span><strong>${escAttr(z.name)}</strong> [${z.bmin.join(",")} → ${z.bmax.join(",")}] (${escAttr(z.avoid_mode)})</span>
        <button type="button" class="swiss-ch-tab" data-del-keepout="${escAttr(z.id)}" style="padding:1px 6px">&times;</button>
      </div>`
        )
        .join("")
    : `<div class="muted-note">${isRu ? "Запретные зоны прижимов не заданы." : "No keep-out clamp zones."}</div>`;

  const koHtml = koRep
    ? `<div id="shopfloorKeepOutStatus" class="swiss-metrics mono" style="margin-top:4px">
         <div>Автообход прижимов: зон <strong>${koRep.zone_count || 0}</strong> | перестроено сегм.: <strong>${koRep.rerouted_segments || 0}</strong> | нарушений: <strong class="${(koRep.remaining_violations || 0) === 0 ? "ok-tag" : "err-tag"}">${koRep.remaining_violations || 0}</strong></div>
       </div>`
    : "";

  const ipwHtml = ipwRes
    ? `<div id="shopfloorIpwStatus" class="swiss-metrics mono" style="margin-top:4px">
         <div><strong>${escAttr(ipwRes.source_wcs)} → ${escAttr(ipwRes.target_wcs)}</strong> (${escAttr(ipwRes.engine)}, ось ${escAttr(ipwRes.flip_axis)} 180°)</div>
         <div>${escAttr(ipwRes.summary_ru || "")}</div>
       </div>`
    : "";

  return `
    <div id="shopfloor3dEditCard" class="stat-card gantt-card swiss-card">
      <div class="gantt-hdr">
        <strong>${isRu ? "Ручное 3D-редактирование цеха (врезание, прижимы, G54→G55)" : "Manual Shop-Floor 3D Editing"}</strong>
        <span class="pill mono">3D Edit</span>
      </div>
      <div class="swiss-controls">
        <div class="cad-section-lbl">${isRu ? "1. Точка врезания (перетаскивание в 3D)" : "1. Entry Point (3D Drag)"}</div>
        <div class="swiss-row">
          <input id="sfEntryX" type="number" step="1" class="swiss-select mono" style="width:64px" value="${cfg.entry_x}" title="X (мм)" />
          <input id="sfEntryY" type="number" step="1" class="swiss-select mono" style="width:64px" value="${cfg.entry_y}" title="Y (мм)" />
          <input id="sfEntryZ" type="number" step="1" class="swiss-select mono" style="width:58px" value="${cfg.entry_z}" title="Z (мм)" />
          <select id="sfLeadMode" class="swiss-select" style="flex:1">
            <option value="helical"${cfg.lead_mode === "helical" ? " selected" : ""}>Спираль</option>
            <option value="ramp"${cfg.lead_mode === "ramp" ? " selected" : ""}>Наклон</option>
            <option value="arc"${cfg.lead_mode === "arc" ? " selected" : ""}>Дуга</option>
            <option value="direct"${cfg.lead_mode === "direct" ? " selected" : ""}>Прямое</option>
          </select>
        </div>
        <div class="swiss-row">
          <button id="btnSfToggleDrag" type="button" class="swiss-ch-tab${cfg.drag_enabled ? " active" : ""}" style="flex:1">${
            cfg.drag_enabled ? "3D-перетаскивание: ВКЛ" : "Перетаскивать в 3D"
          }</button>
          <button id="btnSfApplyEntry" type="button" class="swiss-run-btn" style="flex:1">${isRu ? "Применить врезание" : "Apply Entry"}</button>
        </div>
        ${epNote ? `<div id="shopfloorEntryStatus" class="mono ok-tag" style="font-size:10px;margin-top:2px">${escAttr(epNote)}</div>` : ""}

        <div class="cad-section-lbl" style="margin-top:6px">${isRu ? "2. Запретные зоны прижимов / тисков (Keep-Out)" : "2. Keep-Out Clamp Zones"}</div>
        <div class="swiss-row">
          <select id="sfAvoidMode" class="swiss-select" style="flex:1">
            <option value="lift_over"${cfg.avoid_mode === "lift_over" ? " selected" : ""}>Облёт по Z (Lift-Over)</option>
            <option value="detour_xy"${cfg.avoid_mode === "detour_xy" ? " selected" : ""}>Обход в XY (Detour)</option>
          </select>
          <button id="btnSfAddClamp" type="button" class="swiss-run-btn" style="flex:1">+ ${isRu ? "Прижим + Автообход" : "Add Clamp"}</button>
        </div>
        ${zonesListHtml}
        ${koHtml}

        <div class="cad-section-lbl" style="margin-top:6px">${isRu ? "3. Перенос 3D IPW между установами (G54 → G55)" : "3. Setup 3D IPW Transfer"}</div>
        <div class="swiss-row">
          <select id="sfFlipAxis" class="swiss-select" style="width:96px">
            <option value="X"${cfg.flip_axis === "X" ? " selected" : ""}>Переворот X</option>
            <option value="Y"${cfg.flip_axis === "Y" ? " selected" : ""}>Переворот Y</option>
          </select>
          <button id="btnSfTransferIpw" type="button" class="swiss-run-btn" style="flex:1">${isRu ? "Перенести 3D IPW (G54→G55)" : "Transfer IPW"}</button>
        </div>
        ${ipwHtml}

        <div class="cad-section-lbl" style="margin-top:6px">${isRu ? "4. Обрезка траектории и заглушки отверстий" : "4. Path Trim & Hole Caps"}</div>
        <div class="swiss-row">
          <input id="sfTrimIndices" type="text" class="swiss-select mono" style="flex:1" value="${escAttr(cfg.trim_indices || "")}" placeholder="${isRu ? "Кадры: 2-6, 12" : "Blocks: 2-6, 12"}" />
          <button id="btnSfTrimPath" type="button" class="swiss-run-btn">${isRu ? "Обрезать участок" : "Trim"}</button>
        </div>
        <div class="swiss-row">
          <button id="btnSfCapHoles" type="button" class="swiss-ch-tab" style="flex:1">${isRu ? "Заглушки отверстий (3D)" : "Cap Holes (3D)"}</button>
        </div>
        ${state.shopfloorTrimStatus ? `<div id="shopfloorTrimStatus" class="mono ok-tag" style="font-size:10px;margin-top:2px">${escAttr(state.shopfloorTrimStatus)}</div>` : ""}
        ${state.shopfloorHoleCapStatus ? `<div id="shopfloorHoleCapStatus" class="mono ok-tag" style="font-size:10px;margin-top:2px">${escAttr(state.shopfloorHoleCapStatus)}</div>` : ""}
      </div>
    </div>
  `;
}

function _wireShopfloor3dEditCardEvents(box, state) {
  const card = box.querySelector("#shopfloor3dEditCard");
  if (!card) return;

  const getContextIds = () => {
    const pid = state.projectId;
    const setup = state.project?.setups?.[0];
    const sid = state.activeSetupId || setup?.id || "setup_1";
    const activeSetup = state.project?.setups?.find((s) => s.id === sid) || setup;
    const opId = state.selectedOpId || activeSetup?.operations?.[0]?.id || "";
    return { pid, sid, opId };
  };

  const syncOverlay = () => {
    const cfg = state.shopfloorEditCfg;
    renderShopfloorEditOverlay3D({
      entryPoint: [Number(cfg.entry_x), Number(cfg.entry_y), Number(cfg.entry_z)],
      keepOutZones: state.shopfloorKeepOutZones || [],
      holeCaps: state.shopfloorHoleCaps || [],
      dragEnabled: Boolean(cfg.drag_enabled),
      onEntryDragged: async ([nx, ny, nz]) => {
        cfg.entry_x = nx;
        cfg.entry_y = ny;
        cfg.entry_z = nz;
        await applyEntry(nx, ny, nz);
      },
    });
  };

  const applyEntry = async (ex, ey, ez) => {
    const { pid, sid, opId } = getContextIds();
    if (!pid || !opId) return;
    const lead_mode = String(card.querySelector("#sfLeadMode")?.value || state.shopfloorEditCfg.lead_mode || "helical");
    state.shopfloorEditCfg = { ...state.shopfloorEditCfg, entry_x: ex, entry_y: ey, entry_z: ez, lead_mode };
    const resp = await fetch(
      `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/operations/${encodeURIComponent(opId)}/entry-point`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ entry_x: ex, entry_y: ey, entry_z: ez, lead_mode }),
      }
    );
    if (resp.ok) {
      const data = await resp.json();
      state.shopfloorEntryNote = `Врезание обновлено: X=${ex} Y=${ey} Z=${ez} (${lead_mode}), УП пересчитана (${(data.gcode || "").split("\n").length} стр.)`;
      syncOverlay();
      renderSimReport(state);
    }
  };

  card.querySelector("#btnSfToggleDrag")?.addEventListener("click", () => {
    state.shopfloorEditCfg.drag_enabled = !state.shopfloorEditCfg.drag_enabled;
    syncOverlay();
    renderSimReport(state);
  });

  card.querySelector("#btnSfApplyEntry")?.addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const ex = Number(card.querySelector("#sfEntryX")?.value || 0);
      const ey = Number(card.querySelector("#sfEntryY")?.value || 0);
      const ez = Number(card.querySelector("#sfEntryZ")?.value || 0);
      await applyEntry(ex, ey, ez);
    } finally {
      btn.disabled = false;
    }
  });

  card.querySelector("#btnSfAddClamp")?.addEventListener("click", async (ev) => {
    const { pid, sid } = getContextIds();
    if (!pid) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const avoid_mode = String(card.querySelector("#sfAvoidMode")?.value || "lift_over");
      state.shopfloorEditCfg.avoid_mode = avoid_mode;
      const idx = (state.shopfloorKeepOutZones || []).length + 1;
      const payload = {
        id: `clamp_${idx}`,
        name: `Прижим #${idx}`,
        bmin: [-22 + (idx - 1) * 14, 12, -10],
        bmax: [-4 + (idx - 1) * 14, 30, 18],
        clearance_mm: 3.0,
        avoid_mode,
        enabled: true,
      };
      const resp = await fetch(`/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/keep-out-zones`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (resp.ok) {
        const data = await resp.json();
        state.shopfloorKeepOutZones = data.zones || [];
        state.shopfloorKeepOutReport = data.avoidance_report || null;
        syncOverlay();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  card.querySelectorAll("[data-del-keepout]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const { pid, sid } = getContextIds();
      const zid = btn.dataset.delKeepout;
      if (!pid || !zid) return;
      const resp = await fetch(
        `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/keep-out-zones/${encodeURIComponent(zid)}`,
        { method: "DELETE" }
      );
      if (resp.ok) {
        const data = await resp.json();
        state.shopfloorKeepOutZones = data.zones || [];
        if (!state.shopfloorKeepOutZones.length && !state.shopfloorEditCfg.drag_enabled) {
          clearShopfloorEditOverlay3D();
        } else {
          syncOverlay();
        }
        renderSimReport(state);
      }
    });
  });

  card.querySelector("#btnSfTransferIpw")?.addEventListener("click", async (ev) => {
    const { pid, sid } = getContextIds();
    if (!pid) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const flip_axis = String(card.querySelector("#sfFlipAxis")?.value || "X");
      state.shopfloorEditCfg.flip_axis = flip_axis;
      const resp = await fetch(`/api/projects/${encodeURIComponent(pid)}/ipw-transfer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_setup_id: sid,
          target_setup_id: "setup_2",
          flip_axis,
          source_wcs: "G54",
          target_wcs: "G55",
        }),
      });
      if (resp.ok) {
        state.shopfloorIpwTransfer = await resp.json();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  card.querySelector("#btnSfTrimPath")?.addEventListener("click", async (ev) => {
    const { pid, sid, opId } = getContextIds();
    if (!pid || !opId) return;
    const raw = String(card.querySelector("#sfTrimIndices")?.value || "").trim();
    state.shopfloorEditCfg.trim_indices = raw;
    const indices = [];
    for (const part of raw.split(",")) {
      const tok = part.trim();
      if (!tok) continue;
      if (tok.includes("-")) {
        const [aStr, bStr] = tok.split("-");
        const a = parseInt(aStr, 10);
        const b = parseInt(bStr, 10);
        if (Number.isFinite(a) && Number.isFinite(b) && b >= a) {
          for (let i = a; i <= Math.min(b, a + 5000); i++) indices.push(i);
        }
      } else {
        const n = parseInt(tok, 10);
        if (Number.isFinite(n)) indices.push(n);
      }
    }
    const picked = state.pickedGeometry || {};
    const face_indices = picked.kind === "face" && Number.isFinite(picked.index) ? [Number(picked.index)] : [];
    const edge_indices = picked.kind === "edge" && Number.isFinite(picked.index) ? [Number(picked.index)] : [];
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const resp = await fetch(
        `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/operations/${encodeURIComponent(opId)}/trim-segments`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mode: "indices",
            block_indices: indices,
            face_indices,
            edge_indices,
            reconnect_rapid: true,
          }),
        }
      );
      if (resp.ok) {
        const data = await resp.json();
        state.shopfloorTrimStatus = `Удалено кадров: ${data.removed_blocks}, мостиков: ${data.retract_bridges_inserted}, длина: ${Number(data.cutting_length_after_mm).toFixed(1)} мм`;
        renderSimReport(state);
      } else {
        state.shopfloorTrimStatus = "Ошибка обрезки траектории";
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  card.querySelector("#btnSfCapHoles")?.addEventListener("click", async (ev) => {
    const { pid } = getContextIds();
    if (!pid) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const resp = await fetch("/api/cad/hole-cap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project_id: pid, cap_thickness_mm: 0.5, export_capped_step: true }),
      });
      if (resp.ok) {
        const data = await resp.json();
        state.shopfloorHoleCaps = data.caps || [];
        state.shopfloorHoleCapStatus = `Отверстий: ${data.holes_detected}, заглушек: ${data.holes_capped}`;
        syncOverlay();
        renderSimReport(state);
      } else {
        state.shopfloorHoleCapStatus = "Добавьте STEP-модель для постановки заглушек";
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
}

// =============================================================================
// 3D Multi-STEP Fixture Assembly Card (Presets + STEP Import + Gizmo + Snaps + Rust Collision)
// =============================================================================

let _fixtureSelectListenerBound = false;

function _renderFixtureAssemblyCard(state) {
  const isRu = getLang() !== "en";
  const activeSetup = state.project?.setups?.find((s) => s.id === (state.activeSetupId || "setup_1"));
  if (
    activeSetup?.fixture_assembly?.components?.length &&
    (!state.fixtureAssembly?.components?.length || state.fixtureAssembly.setup_id !== activeSetup.id)
  ) {
    state.fixtureAssembly = activeSetup.fixture_assembly;
  }
  const asm = state.fixtureAssembly || { setup_id: state.activeSetupId || "setup_1", table_z_mm: 0, components: [] };
  const comps = Array.isArray(asm.components) ? asm.components : [];
  if (comps.length && !comps.some((c) => c.id === state.selectedFixtureId)) {
    state.selectedFixtureId = comps[0].id;
  }
  const active = comps.find((c) => c.id === state.selectedFixtureId) || null;
  const col = state.fixtureCollisionReport;

  const listHtml = comps.length
    ? comps
        .map((c) => {
          const isSel = active && c.id === active.id;
          const pos = c.pos_mm || [0, 0, 0];
          const srcTag = c.source === "preset" ? (isRu ? "пресет" : "preset") : "STEP";
          return `
            <div class="swiss-row" data-fix-select="${escAttr(c.id)}" style="justify-content:space-between;align-items:center;padding:3px 5px;border-radius:3px;cursor:pointer;border:1px solid ${isSel ? "#d97706" : "var(--border)"};background:${isSel ? "rgba(217,119,6,0.10)" : "transparent"}">
              <span class="mono" style="font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1" title="${escAttr(c.name)}">${escAttr(c.name)} [${srcTag}] (${Number(pos[0]).toFixed(0)}, ${Number(pos[1]).toFixed(0)}, ${Number(pos[2]).toFixed(0)})</span>
              <button type="button" class="mini-btn" data-fix-del="${escAttr(c.id)}" title="${isRu ? "Удалить узел оснастки" : "Delete component"}">×</button>
            </div>
          `;
        })
        .join("")
    : `<div class="muted-note">${isRu ? "Узлы оснастки не добавлены. Выберите пресет или загрузите .step." : "No fixture components yet. Add a preset or import STEP files."}</div>`;

  const pos = active?.pos_mm || [0, 0, 0];
  const rot = active?.rot_deg || [0, 0, 0];
  const gizmoOn = Boolean(state.fixtureGizmoEnabled);

  const transformHtml = active
    ? `
      <div class="cad-section-lbl" style="margin-top:6px">${isRu ? `Положение узла «${escAttr(active.name)}» (мм / °)` : `Transform "${escAttr(active.name)}" (mm / deg)`}</div>
      <div class="swiss-row" style="gap:3px">
        <label class="mono" style="font-size:10px;flex:1">X <input id="fixPosX" type="number" step="1" class="swiss-select mono" style="width:100%" value="${Number(pos[0]).toFixed(1)}" /></label>
        <label class="mono" style="font-size:10px;flex:1">Y <input id="fixPosY" type="number" step="1" class="swiss-select mono" style="width:100%" value="${Number(pos[1]).toFixed(1)}" /></label>
        <label class="mono" style="font-size:10px;flex:1">Z <input id="fixPosZ" type="number" step="1" class="swiss-select mono" style="width:100%" value="${Number(pos[2]).toFixed(1)}" /></label>
      </div>
      <div class="swiss-row" style="gap:3px">
        <label class="mono" style="font-size:10px;flex:1">RX <input id="fixRotX" type="number" step="5" class="swiss-select mono" style="width:100%" value="${Number(rot[0]).toFixed(0)}" /></label>
        <label class="mono" style="font-size:10px;flex:1">RY <input id="fixRotY" type="number" step="5" class="swiss-select mono" style="width:100%" value="${Number(rot[1]).toFixed(0)}" /></label>
        <label class="mono" style="font-size:10px;flex:1">RZ <input id="fixRotZ" type="number" step="5" class="swiss-select mono" style="width:100%" value="${Number(rot[2]).toFixed(0)}" /></label>
      </div>
      <div class="swiss-row">
        <button id="btnFixApplyTransform" type="button" class="swiss-run-btn" style="flex:1">${isRu ? "Применить XYZ/R" : "Apply XYZ/R"}</button>
        <button id="btnFixToggleGizmo" type="button" class="swiss-ch-tab${gizmoOn ? " active" : ""}">${gizmoOn ? (isRu ? "Гизмо 3D: ВКЛ" : "Gizmo: ON") : (isRu ? "Гизмо 3D: ВЫКЛ" : "Gizmo: OFF")}</button>
      </div>
      <div class="cad-section-lbl" style="margin-top:6px">${isRu ? "Привязки (Snap / Mate)" : "Geometric Snaps"}</div>
      <div class="swiss-row">
        <button id="btnFixMateTable" type="button" class="swiss-ch-tab" style="flex:1">${isRu ? "На стол" : "Mate Table"}</button>
        <select id="fixClampSide" class="swiss-select" style="width:70px" title="${isRu ? "Сторона зажима заготовки" : "Stock clamping side"}">
          <option value="auto">${isRu ? "Авто" : "Auto"}</option>
          <option value="-z">-Z</option>
          <option value="-x">-X</option>
          <option value="+x">+X</option>
          <option value="-y">-Y</option>
          <option value="+y">+Y</option>
        </select>
        <button id="btnFixClampStock" type="button" class="swiss-ch-tab" style="flex:1">${isRu ? "К заготовке" : "Clamp Stock"}</button>
      </div>
      <div class="swiss-row">
        <button id="btnFixSnapFace" type="button" class="swiss-ch-tab" style="flex:1">${isRu ? `К выбранной грани B-Rep${state.selectedFaceId != null ? ` (№${state.selectedFaceId})` : ""}` : `Snap to B-Rep Face${state.selectedFaceId != null ? ` (#${state.selectedFaceId})` : ""}`}</button>
      </div>
    `
    : "";

  const colHtml = col
    ? `<div id="fixCollisionStatus" class="mono ${col.collision_free ? "ok-tag" : "err-tag"}" style="font-size:10px;margin-top:4px">${
        col.collision_free
          ? (isRu
              ? `0 коллизий · ${Number(col.compiled_triangle_count) || 0} треуг. · ${escAttr(col.engine)} (${Number(col.checked_frames) || 0} кадров)`
              : `0 collisions · ${Number(col.compiled_triangle_count) || 0} tris · ${escAttr(col.engine)}`)
          : (isRu
              ? `Коллизий с оснасткой: ${Number(col.collision_count) || 0} (${escAttr(col.hits?.[0]?.component_name || "оснастка")})`
              : `Fixture collisions: ${Number(col.collision_count) || 0}`)
      }</div>`
    : "";

  return `
    <div id="fixtureAssemblyCard" class="stat-card gantt-card swiss-card">
      <div class="gantt-head">
        <strong>${isRu ? "3D-Сборка оснастки (STEP / Привязки)" : "3D Fixture Assembly (Multi-STEP)"}</strong>
        <span class="mono" style="font-size:10px">${comps.length} ${isRu ? "узл." : "nodes"}</span>
      </div>
      <div class="swiss-form">
        <div class="swiss-row">
          <select id="fixPresetSelect" class="swiss-select" style="flex:1">
            <option value="machine_vise_125">${isRu ? "Тиски станочные 125 мм" : "Machine Vise 125 mm"}</option>
            <option value="vise_jaw_fixed">${isRu ? "Губка неподвижная" : "Fixed Vise Jaw"}</option>
            <option value="vise_jaw_movable">${isRu ? "Губка подвижная" : "Movable Vise Jaw"}</option>
            <option value="chuck_3jaw_160">${isRu ? "Патрон 3-кулачковый Ø160" : "3-Jaw Chuck D160"}</option>
            <option value="strap_clamp_m12">${isRu ? "Прихват ступенчатый M12" : "Strap Clamp M12"}</option>
            <option value="jig_base_plate">${isRu ? "Плита кондукторная УСП" : "Jig Base Plate"}</option>
            <option value="step_block_support">${isRu ? "Опора ступенчатая" : "Step Block"}</option>
          </select>
          <button id="btnFixAddPreset" type="button" class="swiss-run-btn">${isRu ? "+ Узел" : "+ Add"}</button>
        </div>
        <div class="swiss-row">
          <input id="fixStepFiles" type="file" accept=".step,.stp" multiple class="swiss-select" style="flex:1;font-size:10px" />
          <button id="btnFixImportSteps" type="button" class="swiss-ch-tab">${isRu ? "+ STEP" : "+ STEP"}</button>
        </div>
        <div style="display:flex;flex-direction:column;gap:3px;margin-top:4px">${listHtml}</div>
        ${transformHtml}
        <div class="swiss-row" style="margin-top:6px">
          <button id="btnFixCheckCollisions" type="button" class="swiss-run-btn" style="flex:1">${isRu ? "Проверить коллизии (Rust MachineTree)" : "Check Collisions (Rust)"}</button>
        </div>
        ${colHtml}
      </div>
    </div>
  `;
}

function _wireFixtureAssemblyCardEvents(box, state) {
  const card = box.querySelector("#fixtureAssemblyCard");
  if (!card) return;

  const getCtx = () => {
    const pid = state.projectId;
    const sid = state.activeSetupId || state.project?.setups?.[0]?.id || "setup_1";
    return { pid, sid };
  };

  const syncFixture3D = () => {
    const asm = state.fixtureAssembly;
    if (!asm?.components?.length) {
      clearFixtureAssembly3D();
      return;
    }
    renderFixtureAssembly3D(asm, {
      selectedId: state.selectedFixtureId,
      gizmoEnabled: Boolean(state.fixtureGizmoEnabled),
      collisionHits: state.fixtureCollisionReport?.hits || [],
      onFixtureMoved: async (compId, newPos) => {
        const { pid, sid } = getCtx();
        if (!pid) return;
        const resp = await fetch(
          `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/fixture-assembly/components`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: compId, pos_mm: newPos }),
          }
        );
        if (resp.ok) {
          state.fixtureAssembly = await resp.json();
          state.selectedFixtureId = compId;
          syncFixture3D();
          renderSimReport(state);
        }
      },
    });
  };

  if (!_fixtureSelectListenerBound) {
    _fixtureSelectListenerBound = true;
    window.addEventListener("opencam:fixture-selected", (ev) => {
      if (ev?.detail) {
        state.selectedFixtureId = String(ev.detail);
        renderSimReport(state);
      }
    });
  }

  syncFixture3D();

  card.querySelector("#btnFixAddPreset")?.addEventListener("click", async (ev) => {
    const { pid, sid } = getCtx();
    if (!pid) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const preset_key = String(card.querySelector("#fixPresetSelect")?.value || "machine_vise_125");
      const resp = await fetch(
        `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/fixture-assembly/components`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ preset_key }),
        }
      );
      if (resp.ok) {
        const data = await resp.json();
        state.fixtureAssembly = data;
        state.selectedFixtureId = data.active_component_id || data.components?.[data.components.length - 1]?.id || null;
        state.fixtureCollisionReport = null;
        syncFixture3D();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  card.querySelector("#btnFixImportSteps")?.addEventListener("click", async (ev) => {
    const { pid, sid } = getCtx();
    const input = card.querySelector("#fixStepFiles");
    const files = Array.from(input?.files || []);
    if (!pid || !files.length) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      let lastData = null;
      for (const file of files) {
        const step_content = await file.text();
        const resp = await fetch(
          `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/fixture-assembly/components`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: file.name.replace(/\.(step|stp)$/i, ""),
              step_filename: file.name,
              step_content,
            }),
          }
        );
        if (resp.ok) lastData = await resp.json();
      }
      if (lastData) {
        state.fixtureAssembly = lastData;
        state.selectedFixtureId = lastData.active_component_id || lastData.components?.[lastData.components.length - 1]?.id || null;
        state.fixtureCollisionReport = null;
        syncFixture3D();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  card.querySelectorAll("[data-fix-select]").forEach((row) => {
    row.addEventListener("click", (ev) => {
      if (ev.target.closest("[data-fix-del]")) return;
      state.selectedFixtureId = row.dataset.fixSelect;
      syncFixture3D();
      renderSimReport(state);
    });
  });

  card.querySelectorAll("[data-fix-del]").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const { pid, sid } = getCtx();
      const cid = btn.dataset.fixDel;
      if (!pid || !cid) return;
      const resp = await fetch(
        `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/fixture-assembly/components/${encodeURIComponent(cid)}`,
        { method: "DELETE" }
      );
      if (resp.ok) {
        state.fixtureAssembly = await resp.json();
        if (state.selectedFixtureId === cid) {
          state.selectedFixtureId = state.fixtureAssembly.components?.[0]?.id || null;
        }
        state.fixtureCollisionReport = null;
        syncFixture3D();
        renderSimReport(state);
      }
    });
  });

  card.querySelector("#btnFixApplyTransform")?.addEventListener("click", async (ev) => {
    const { pid, sid } = getCtx();
    const cid = state.selectedFixtureId;
    if (!pid || !cid) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const pos_mm = [
        Number(card.querySelector("#fixPosX")?.value || 0),
        Number(card.querySelector("#fixPosY")?.value || 0),
        Number(card.querySelector("#fixPosZ")?.value || 0),
      ];
      const rot_deg = [
        Number(card.querySelector("#fixRotX")?.value || 0),
        Number(card.querySelector("#fixRotY")?.value || 0),
        Number(card.querySelector("#fixRotZ")?.value || 0),
      ];
      const resp = await fetch(
        `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/fixture-assembly/components`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: cid, pos_mm, rot_deg }),
        }
      );
      if (resp.ok) {
        state.fixtureAssembly = await resp.json();
        state.fixtureCollisionReport = null;
        syncFixture3D();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });

  card.querySelector("#btnFixToggleGizmo")?.addEventListener("click", () => {
    state.fixtureGizmoEnabled = !state.fixtureGizmoEnabled;
    syncFixture3D();
    renderSimReport(state);
  });

  const runSnap = async (mode, extra = {}) => {
    const { pid, sid } = getCtx();
    const cid = state.selectedFixtureId;
    if (!pid || !cid) return;
    const resp = await fetch(
      `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/fixture-assembly/snap`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ component_id: cid, mode, ...extra }),
      }
    );
    if (resp.ok) {
      state.fixtureAssembly = await resp.json();
      state.fixtureCollisionReport = null;
      syncFixture3D();
      renderSimReport(state);
    }
  };

  card.querySelector("#btnFixMateTable")?.addEventListener("click", () => runSnap("mate_to_table"));
  card.querySelector("#btnFixClampStock")?.addEventListener("click", () => {
    const side = String(card.querySelector("#fixClampSide")?.value || "auto");
    runSnap("clamp_to_stock", { side });
  });
  card.querySelector("#btnFixSnapFace")?.addEventListener("click", () => {
    if (state.selectedFaceId == null) {
      window.dispatchEvent(
        new CustomEvent("opencam:error", { detail: "Сначала кликните грань B-Rep в 3D-вьюпорте" })
      );
      return;
    }
    runSnap("snap_to_part_face", { face_id: Number(state.selectedFaceId) });
  });

  card.querySelector("#btnFixCheckCollisions")?.addEventListener("click", async (ev) => {
    const { pid, sid } = getCtx();
    if (!pid) return;
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      const resp = await fetch(
        `/api/projects/${encodeURIComponent(pid)}/setups/${encodeURIComponent(sid)}/fixture-assembly/check-collisions`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ safety_margin_mm: 0.5 }),
        }
      );
      if (resp.ok) {
        state.fixtureCollisionReport = await resp.json();
        syncFixture3D();
        renderSimReport(state);
      }
    } finally {
      btn.disabled = false;
    }
  });
}
