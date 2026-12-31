/**
 * Локализация интерфейса OpenCAM Studio (терминология СПРУТКАМ 20 / ГОСТ, RU по умолчанию + EN).
 */

export const UI_STRINGS = {
  ru: {
    mode_model: "Модель",
    mode_tech: "Технология",
    mode_sim: "Моделирование",
    mode_post: "Постпроцессор",
    post_advanced: "Шапка и подвал УП",
    btn_load: "Загрузить",
    btn_open_cad: "Открыть CAD/УП",
    btn_calc: "Рассчитать",
    btn_sheet: "Карта наладки",
    btn_nc: "Скачать УП",
    btn_save: "Сохранить",
    btn_open: "Открыть",
    rib_turn: "Точение",
    rib_mill: "2.5D / 3D / 5-ось",
    rib_drill: "Сверление",
    rib_edm: "Эрозия",
    rib_sim: "Симуляция",
    rib_coll: "Коллизии",
    rib_post: "Постпроцессор",
    rib_setup: "Установ",
    rib_tool: "Инструмент",
    grp_model: "Модель",
    grp_ops: "Операции",
    grp_verify: "Расчёт и проверка",
    grp_output: "Выпуск УП",
    hdr_tree: "Дерево техпроцесса",
    hdr_props: "Инспектор свойств",
    hdr_afr: "Распознанные элементы (AFR)",
    rail_tree: "Дерево",
    col_param: "Параметр",
    col_val: "Значение",
    lbl_machine: "Станок ЧПУ",
    lbl_post: "Постпроцессор",
    lbl_wcs: "Рабочая СК (WCS)",
    lbl_maturity: "Статус профиля",
    lbl_engrave: "Гравировка (ось C)",
    lbl_hex: "Шестигр. пруток",
    lbl_g71: "Циклы G71 / G76",
    lbl_tnrc: "G42 / Оптим.",
    btn_play: "Пуск",
    btn_pause: "Пауза",
    btn_step: "Шаг",
    btn_reset: "Сброс",
    btn_max3d: "Макс. 3D",
    btn_fit3d: "По размеру",
    view_iso: "Изо",
    view_top: "Сверху",
    vis_part: "Деталь",
    vis_edges: "Ребра",
    vis_stock: "Заготовка",
    vis_fix: "Оснастка",
    vis_paths: "Траектории",
    vis_tool: "Инструмент",
    vis_gouge: "Отклонения",
    vis_live: "Съем IPW",
    vis_mw: "Станок",
    vis_legend: "Легенда",
    rtab_gcode: "УП (G-код)",
    rtab_setup: "Установ",
    rtab_opedit: "Операция",
    rtab_tools: "Инструмент",
    rtab_sim: "Симуляция",
    rtab_api: "API / MCP",
    tab_title_gcode: "Управляющая программа (G-код)",
    tab_title_setup: "Установ, заготовка и раскрой",
    tab_title_opedit: "Параметры операции",
    tab_title_tools: "Инструмент и оправки",
    tab_title_sim: "Симуляция, Гантт и экономика",
    tab_title_api: "Программный интерфейс REST API и MCP",
    tree_part: "Деталь",
    tree_stock: "Заготовка",
    tree_fix: "Оснастка",
    tree_wcs: "Установ",
    tree_tool_count: "Инструмент",
    fix_vise: "Тиски станочные / Стол",
    fix_chuck: "3-кулачковый патрон",
    fix_trunnion: "5-осевой поворотный стол",
    prod_badge: "Серийный",
    exp_badge: "Эксп.",
    dro_ready: "ГОТОВ",
    dro_ok: "Без коллизий",
    dro_stale: "Пересчет",
    dro_issues: "Коллизии",
    unit_mm: "мм",
    unit_sec: "с",
    unit_kg: "кг",
    unit_blk: "кадр.",
    unit_fr: "кадров",
    unit_lines: "строк",
    unit_arcs: "дуг",
    disabled_lbl: "откл.",
    none_lbl: "Нет",
    face_picker_title: "Выбор граней и кромок B-Rep",
    face_picker_hint: "ЛКМ — грань, Shift+ЛКМ — кромка для создания операции",
    hud_layers: "Слои",
    legend_title: "Траектории",
    legend_rapid: "Ускоренный ход G00",
    legend_leadin: "Подвод / врезание",
    legend_cut: "Резание G01/02/03",
    legend_retract: "Отвод",
    legend_active: "Активный кадр",
    gcode_hint: "Строка -- | Кликните кадр для синхронизации в 3D",
    gcode_verified: "ПРОВЕРЕНО",
    gcode_errors: "ОШИБКИ УП",
    gcode_linear: "Линейная",
    status_nav_hint: "ЛКМ: грань · Shift+ЛКМ: мультивыбор · Alt+ЛКМ: кромка · ПКМ: панорама · Колесо: масштаб",
    undo_label: "Отменить",
    redo_label: "Повторить",
    undone_toast: "Отменено",
    redone_toast: "Повторено",
    copied_toast: "Управляющая программа скопирована в буфер обмена",
    copy_err_toast: "Буфер обмена недоступен в текущем контексте",
    recalc_op_toast: "Операция пересчитана",
    reused_ops: "переиспользовано оп.",
  },
  en: {
    mode_model: "Model",
    mode_tech: "Technology",
    mode_sim: "Simulation",
    mode_post: "Postprocessor",
    post_advanced: "Program header and footer",
    btn_load: "Load",
    btn_open_cad: "Open CAD/NC",
    btn_calc: "Calculate",
    btn_sheet: "Setup Sheet",
    btn_nc: "Download NC",
    btn_save: "Save",
    btn_open: "Open",
    rib_turn: "Turning",
    rib_mill: "2.5D / 3D / 5-Ax",
    rib_drill: "Drilling",
    rib_edm: "Wire EDM",
    rib_sim: "Simulation",
    rib_coll: "Collisions",
    rib_post: "Postproc.",
    rib_setup: "Setup",
    rib_tool: "Tooling",
    grp_model: "Model",
    grp_ops: "Operations",
    grp_verify: "Verify",
    grp_output: "NC Output",
    hdr_tree: "Technology Tree",
    hdr_props: "Property Grid",
    hdr_afr: "AFR Features",
    rail_tree: "Tree",
    col_param: "Parameter",
    col_val: "Value",
    lbl_machine: "CNC Machine",
    lbl_post: "Postprocessor",
    lbl_wcs: "Work Offset (WCS)",
    lbl_maturity: "Profile Status",
    lbl_engrave: "C-Axis Engrave",
    lbl_hex: "Hex Bar Stock",
    lbl_g71: "G71 / G76 Cycles",
    lbl_tnrc: "G42 / Feed Opt",
    btn_play: "Play",
    btn_pause: "Pause",
    btn_step: "Step",
    btn_reset: "Reset",
    btn_max3d: "Max 3D",
    btn_fit3d: "Fit View",
    view_iso: "ISO",
    view_top: "TOP",
    vis_part: "Part",
    vis_edges: "Edges",
    vis_stock: "Stock",
    vis_fix: "Fixtures",
    vis_paths: "Toolpaths",
    vis_tool: "Tool",
    vis_gouge: "Deviation",
    vis_live: "IPW Cut",
    vis_mw: "Machine World",
    vis_legend: "Legend",
    rtab_gcode: "NC Code",
    rtab_setup: "Setup",
    rtab_opedit: "Operation",
    rtab_tools: "Tools",
    rtab_sim: "Simulation",
    rtab_api: "API / MCP",
    tab_title_gcode: "G-Code Program",
    tab_title_setup: "Setup & Nesting",
    tab_title_opedit: "Operation Parameters",
    tab_title_tools: "Tool & Holder Library",
    tab_title_sim: "Simulation & Economics",
    tab_title_api: "REST API & MCP",
    tree_part: "Part",
    tree_stock: "Stock",
    tree_fix: "Fixtures",
    tree_wcs: "Setup",
    tree_tool_count: "Tooling",
    fix_vise: "Vise / Table",
    fix_chuck: "3-Jaw Chuck",
    fix_trunnion: "5-Axis Trunnion",
    prod_badge: "VERIFIED",
    exp_badge: "EXP",
    dro_ready: "READY",
    dro_ok: "Collision-free",
    dro_stale: "SIM STALE",
    dro_issues: "ISSUES",
    unit_mm: "mm",
    unit_sec: "s",
    unit_kg: "kg",
    unit_blk: "blk",
    unit_fr: "frames",
    unit_lines: "lines",
    unit_arcs: "arcs",
    disabled_lbl: "disabled",
    none_lbl: "None",
    face_picker_title: "B-Rep Face / Edge Picker",
    face_picker_hint: "Click face or Shift+Click edge in 3D to add CAM operation",
    hud_layers: "Layers",
    legend_title: "Toolpath Colors",
    legend_rapid: "Rapid G00",
    legend_leadin: "Approach / Plunge",
    legend_cut: "Cut G01/02/03",
    legend_retract: "Retract",
    legend_active: "Active G-Code Block",
    gcode_hint: "Line -- | Click any block to sync 3D view",
    gcode_verified: "VERIFIED PASS",
    gcode_errors: "ERRORS",
    gcode_linear: "Linear",
    status_nav_hint: "LMB: pick face · Shift+LMB: multi-select · Alt+LMB: pick edge · RMB: pan · Wheel: zoom",
    undo_label: "Undo",
    redo_label: "Redo",
    undone_toast: "Undone",
    redone_toast: "Redone",
    copied_toast: "NC program copied to clipboard",
    copy_err_toast: "Clipboard copy unavailable in this context",
    recalc_op_toast: "Op recalculated",
    reused_ops: "reused ops",
  },
};

export function getLang() {
  const sel = document.getElementById("sheetLangSelect");
  return sel?.value === "en" ? "en" : "ru";
}

export function t(key) {
  const lang = getLang();
  return UI_STRINGS[lang]?.[key] ?? UI_STRINGS.ru[key] ?? key;
}

export function translateSetupName(rawName, setupIndex = 0) {
  const s = String(rawName || `Setup ${setupIndex + 1}`);
  if (getLang() === "en") return s.split("(")[0].trim();
  const numMatch = s.match(/setup\s*(\d+)/i);
  const num = numMatch ? numMatch[1] : String(setupIndex + 1);
  return `Установ ${num}`;
}

export function translateSetupFullTitle(rawName, setupIndex = 0) {
  const s = String(rawName || `Setup ${setupIndex + 1}`);
  if (getLang() === "en") return s;
  let out = s
    .replace(/Setup\s*(\d+)/i, "Установ $1")
    .replace(/Threaded\s*&\s*Bore\s*Side/i, "Резьба и отверстие")
    .replace(/Tail,\s*Hex\s*&\s*Engraving/i, "Хвостовик, грани и гравировка")
    .replace(/3-Axis\s*Vertical\s*Mill/i, "3-осевое фрезерование")
    .replace(/5-Axis\s*Indexed/i, "5-осевой индексный")
    .replace(/Sub-?Spindle/i, "Противошпиндель")
    .replace(/Side\s*A/i, "Сторона А")
    .replace(/Side\s*B/i, "Сторона Б");
  return out;
}

const _OP_NAME_RULES = [
  [/\bFacing to Total Length\b/gi, "Торцевание в размер"],
  [/\bFacing\b/gi, "Торцевание"],
  [/\bOD Rough Turning Tail\b/gi, "Точение черн. хвостовика"],
  [/\bOD Finish Turning Tail\b/gi, "Точение чист. хвостовика"],
  [/\bOD Finish Turning\s*&\s*Chamfers\b/gi, "Точение чист. и фаски"],
  [/\bOD Rough Turning\b/gi, "Точение черн. наруж."],
  [/\bOD Finish Turning\b/gi, "Точение чист. наруж."],
  [/\bID Rough Boring\b/gi, "Растачивание черн."],
  [/\bID Finish Boring\b/gi, "Растачивание чист."],
  [/\bID Bore\b/gi, "Растачивание"],
  [/\bThread Relief Groove\b/gi, "Канавка под резьбу"],
  [/\bTail Groove\b/gi, "Канавка хвостовика"],
  [/\bOD Groove\b/gi, "Канавка наружная"],
  [/\bID Groove\b/gi, "Канавка внутренняя"],
  [/\bGroove\b/gi, "Канавка"],
  [/\bExternal Thread\b/gi, "Резьба наружная"],
  [/\bInternal Thread\b/gi, "Резьба внутренняя"],
  [/\bThread Milling\b/gi, "Резьбофрезерование"],
  [/\bAxial Drilling\b/gi, "Сверление осевое"],
  [/\bCenter Drilling\b/gi, "Центрование"],
  [/\bDrilling\b/gi, "Сверление"],
  [/\bTapping\b/gi, "Нарезание резьбы"],
  [/\bParting(?:-Off)?\b/gi, "Отрезка"],
  [/\bC-Axis Hex Milling\b/gi, "Фрезерование шестигр. (ось C)"],
  [/\bC-Axis Face Engraving\b/gi, "Гравировка торца (ось C)"],
  [/\bCurved Engraving\b/gi, "3D Гравировка"],
  [/\b2\.5D Outer Profile Contour\b/gi, "Контур 2.5D наружный"],
  [/\b2\.5D Pocket Clearing\b/gi, "Карман 2.5D выборка"],
  [/\b2\.5D Contour\b/gi, "Контур 2.5D"],
  [/\b2\.5D Pocket\b/gi, "Карман 2.5D"],
  [/\bHSM Adaptive(?: Clearing)?\b/gi, "HSM Адаптивная выборка"],
  [/\bRest Machining\b/gi, "Доработка углов"],
  [/\bPlunge Rough(?:ing)?\b/gi, "Плунжерная выборка"],
  [/\bTrochoidal Slot\b/gi, "Трохоидный паз"],
  [/\b3D Surface DropCutter\s*\(OpenCAMLib\)/gi, "3D Поверхность (чистовая)"],
  [/\b3D Surface DropCutter\b/gi, "3D Поверхность (чистовая)"],
  [/\b3D Constant-Scallop\b/gi, "3D Постоянный гребешок"],
  [/\b3D Pencil Corner\b/gi, "3D Карандашная доработка"],
  [/\b3D Deburr\s*\/?\s*Chamfer\b/gi, "Фаска 3D по кромке"],
  [/\bFace#(\d+)\b/gi, "Грань №$1"],
  [/\bEdge#(\d+)\b/gi, "Кромка №$1"],
  [/\bmill_2d_pocket\b/gi, "Карман 2.5D"],
  [/\bmill_2d_contour\b/gi, "Контур 2.5D"],
  [/\bmill_chamfer\b/gi, "Фаска"],
  [/\bmill_hsm_adaptive\b/gi, "HSM Адаптивная"],
  [/\bmill_rest_machining\b/gi, "Доработка углов"],
  [/\bChamfer\b/gi, "Фаска"],
  [/\bBoss\b/gi, "Бобышка"],
  [/\bSlot\b/gi, "Паз"],
  [/\b5-Axis Swarf Flank Milling\b/gi, "5-ось по боковой кромке"],
  [/\b5-Axis Swarf\b/gi, "5-ось по боковой кромке"],
  [/\b5-Axis Flowline\b/gi, "5-ось по направляющим"],
  [/\b5-Axis Simultaneous RTCP Surface Finish\b/gi, "5-ось чистовая поверхность RTCP"],
  [/\b5-Axis Surface\b/gi, "5-ось по поверхности"],
  [/\b3\+2 Indexed Tilted Plane Pocket\b/gi, "3+2 Наклонный карман"],
  [/\b3\+2 Indexed Angled Hole\b/gi, "3+2 Наклонное отв."],
  [/\b3\+2 Indexed Face\b/gi, "3+2 Наклонная грань"],
  [/\b3\+2 Indexed\b/gi, "3+2 Индексная"],
  [/\bB-Axis Angled Hole\b/gi, "Ось B: наклонное отв."],
  [/\bB-Axis Tilted Pocket\b/gi, "Ось B: наклонный карман"],
  [/\bB-Axis Tilted Flat\b/gi, "Ось B: наклонная лыска"],
  [/\bWire EDM\b/gi, "Проволочная электроэрозия"],
  [/\bSub-?Spindle Transfer\b/gi, "Перехват в противошпиндель"],
  [/\bContour from Edge\b/gi, "Контур по кромке"],
  [/\bEngrave Edge\b/gi, "Гравировка по кромке"],
  [/\bContour\b/gi, "Контур"],
  [/\bDrill\b/gi, "Сверление"],
  [/\bEngrave\b/gi, "Гравировка"],
  [/\(line\)/gi, "(отрезок)"],
  [/\(circle\)/gi, "(окружность)"],
  [/\(arc\)/gi, "(дуга)"],
  [/\(bspline\)/gi, "(сплайн)"],
  [/\(ellipse\)/gi, "(эллипс)"],
  [/\(copy\)/gi, "(копия)"],
  [/\(after D(\d+(?:\.\d+)?)\)/gi, "(после Ø$1)"],
  [/(\d+(?:\.\d+)?)\s*deg\b/gi, "$1°"],
  [/\bD(\d+(?:\.\d+)?)\b/g, "Ø$1"],
  [/#(\d+)/g, "№$1"],
];

export function translateOpName(rawName) {
  const s = String(rawName || "");
  if (getLang() === "en") return s;
  let out = s;
  for (const [re, rep] of _OP_NAME_RULES) {
    out = out.replace(re, rep);
  }
  return out;
}

const _OP_KIND_RU = {
  lathe_face: "Торец",
  lathe_od_rough: "Точение черн.",
  lathe_od_finish: "Точение чист.",
  lathe_od_groove: "Канавка",
  lathe_od_thread: "Резьба",
  lathe_id_bore: "Растачивание",
  lathe_drill: "Сверление",
  lathe_tap: "Метчик",
  lathe_parting: "Отрезка",
  mill_2d_pocket: "Карман 2.5D",
  mill_2d_contour: "Контур 2.5D",
  mill_chamfer: "Фаска по кромке",
  mill_hsm_adaptive: "HSM Адаптивная",
  mill_rest_machining: "Доработка углов",
  mill_plunge_rough: "Плунжерная",
  mill_trochoidal_slot: "Паз трохоидный",
  mill_3d_pencil: "3D Карандашная",
  mill_3d_dropcutter: "3D Поверхность",
  mill_3d_constant_scallop: "3D Гребешок",
  mill_3d_deburr: "Фаска 3D",
  mill_thread_mill: "Резьбофрезерование",
  millturn_hex_c_axis: "Фрезерование (ось C)",
  millturn_engrave_c_axis: "Гравировка (ось C)",
  mill_curved_engrave: "3D Гравировка",
  millturn_baxis_feature: "Обработка (ось B)",
  mill_3plus2_indexed: "3+2 Индексная",
  mill_5axis_surface: "5-ось Поверхность",
  mill_5axis_swarf: "5-ось по кромке",
  mill_5axis_flowline: "5-ось по направл.",
  wire_edm_2axis: "Электроэрозия 2-ось",
  wire_edm_4axis: "Электроэрозия 4-ось",
};

export function translateOpKind(kind) {
  const k = String(kind || "");
  if (getLang() === "en") return k;
  return _OP_KIND_RU[k] || k;
}

export function translateStockKind(kind) {
  const k = String(kind || "cylinder").toLowerCase();
  if (getLang() === "en") {
    if (k === "box") return "Box";
    if (k === "hex_bar") return "Hex Bar";
    return "Cylinder";
  }
  if (k === "box") return "Плита";
  if (k === "hex_bar") return "Шестигранник";
  return "Пруток";
}

export function translateMaterial(matKey, materials = []) {
  const k = String(matKey || "");
  const found = (materials || []).find((m) => m.key === k);
  if (found?.gost_grade) return found.gost_grade;
  const fallback = {
    steel_45: "Сталь 45",
    steel_40x: "Сталь 40Х",
    stainless_12x18h10t: "12Х18Н10Т",
    aluminum_d16t: "Д16Т (Алюминий)",
    aluminum_6061: "Алюминий 6061",
    titanium_vt6: "Титан ВТ6",
    brass_ls59: "Латунь ЛС59-1",
    cast_iron_sch20: "Чугун СЧ20",
    inconel_718: "Инконель 718",
  };
  return fallback[k] || k;
}

export function translatePartName(rawName) {
  let s = String(rawName || "").replace(/^upload_[0-9a-f]{6,12}_/i, "");
  if (getLang() === "en") return s;
  if (/^ref_fitting_/i.test(s)) return "Штуцер M27×1.5 S32";
  if (/^ref_shaft_/i.test(s)) return "Ступенчатый вал L90";
  if (/^ref_flange_/i.test(s)) return "Фланец Ø90";
  if (/^ref_pocket_plate_/i.test(s)) return "Плита с карманом 2.5D/3D";
  if (/^ref_sculpted_mold_/i.test(s)) return "Пресс-форма 3D";
  if (/^ref_multi_face_prism_/i.test(s)) return "Многогранная призма 3+2";
  if (/^ref_impeller_cone_/i.test(s)) return "Конический ротор 5-ось";
  return s;
}

const _TOOL_CAT_RU = {
  turning_rough: "Проходной черн.",
  turning_finish: "Проходной чист.",
  grooving: "Канавочный",
  parting: "Отрезной",
  threading: "Резьбовой",
  drill: "Сверло",
  tap: "Метчик",
  boring_bar: "Расточной",
  endmill: "Концевая фреза",
  ballmill: "Сферическая фреза",
  facemill: "Торцовая фреза",
  chamfer: "Фасочная фреза",
  engraver: "Гравер",
  wire_edm: "Проволока ЭЭО",
};

export function translateToolCategory(cat) {
  const c = String(cat || "");
  if (getLang() === "en") return c;
  return _TOOL_CAT_RU[c] || c;
}

export function translateToolName(name) {
  const s = String(name || "");
  if (getLang() === "en") return s;
  return s
    .replace(/\bCNMG\b/g, "Проходной CNMG")
    .replace(/\bVNMG\b/g, "Чистовой VNMG")
    .replace(/\bOD Rough(?:ing)?\b/gi, "Проходной черн.")
    .replace(/\bOD Finish(?:ing)?\b/gi, "Проходной чист.")
    .replace(/\bGrooving\b/gi, "Канавочный")
    .replace(/\bParting\b/gi, "Отрезной")
    .replace(/\bThreading\b/gi, "Резьбовой")
    .replace(/\bTwist Drill\b/gi, "Сверло спир.")
    .replace(/\bCore Drill\b/gi, "Зенкер")
    .replace(/\bCarbide Drill\b/gi, "Сверло тв.-спл.")
    .replace(/\bBall Endmill\b/gi, "Фреза сфер.")
    .replace(/\bLong\b/gi, "удл.")
    .replace(/\bV-Engraver\b/gi, "Гравер V")
    .replace(/(\d+)deg\b/gi, "$1°")
    .replace(/\bEnd ?Mill\b/gi, "Фреза конц.")
    .replace(/\bBall ?Mill\b/gi, "Фреза сфер.")
    .replace(/\bBallnose\b/gi, "Фреза сфер.")
    .replace(/\bFace ?Mill\b/gi, "Фреза торц.")
    .replace(/\bGrooving Insert\b/gi, "Резец канав.")
    .replace(/\bMetric 60deg Threading\b/gi, "Резец резьб. 60°")
    .replace(/\bEngraver\b/gi, "Гравер")
    .replace(/\bBoring Bar\b/gi, "Расточной резец");
}

const _PARAM_KEY_RU = {
  depth_of_cut: "Глубина резания ap (мм)",
  z_step: "Шаг по Z (мм)",
  stepover: "Шаг по XY ae (мм)",
  stepover_ratio: "Перекрытие (%)",
  finish_allowance: "Припуск чистовой (мм)",
  stock_allowance: "Припуск (мм)",
  wall_allowance: "Припуск на стенки (мм)",
  floor_allowance: "Припуск на дно (мм)",
  pitch: "Шаг резьбы P (мм)",
  passes: "Число проходов",
  spring_passes: "Выхаживающих проходов",
  peck_depth: "Шаг сверления Q (мм)",
  diameter: "Диаметр (мм)",
  depth: "Глубина (мм)",
  width: "Ширина (мм)",
  z_start: "Начало Z (мм)",
  z_end: "Конец Z (мм)",
  z_top: "Верх Z (мм)",
  z_bottom: "Дно Z (мм)",
  retract_z: "Отвод Z (мм)",
  safe_z: "Безопасная Z (мм)",
  z_safe: "Безопасная Z (мм)",
  clearance: "Отход (мм)",
  across_flats: "Размер под ключ S (мм)",
  engraving_text: "Текст гравировки",
  text: "Текст",
  use_g71: "Цикл G71",
  use_g76: "Цикл G76",
  use_tnrc: "Коррекция G41/G42",
  climb_milling: "Попутное фрезерование",
  scallop_height: "Высота гребешка (мм)",
  chamfer_width: "Ширина фаски (мм)",
  chamfer_size_mm: "Размер фаски (мм)",
  tool_tip_angle_deg: "Угол конуса (°)",
  prev_tool_diameter: "Ø пред. инструмента (мм)",
  source_face_id: "Привязка к грани №",
  source_edge_id: "Привязка к кромке №",
  source_op_id: "Предыдущая операция",
  bound_geometry_kind: "Тип привязки",
  stock_to_leave: "Припуск (мм)",
  overlap_mm: "Перекрытие (мм)",
  angle_deg: "Угол (°)",
  spindle_rpm: "Обороты S (об/мин)",
  feed_rate: "Подача F",
  cutting_speed: "Скорость резания Vc",
  coolant: "СОЖ",
};

export function translateParamKey(key) {
  const k = String(key || "");
  if (getLang() === "en") return k;
  return _PARAM_KEY_RU[k] || k.replace(/_/g, " ");
}

const _SURF_TYPE_RU = {
  cylinder: "Цилиндр",
  plane: "Плоскость",
  cone: "Конус",
  torus: "Тор",
  sphere: "Сфера",
  bspline: "Сплайн",
  circle: "Окружность",
  line: "Отрезок",
  ellipse: "Эллипс",
};

export function translateSurfaceType(st) {
  const k = String(st || "").toLowerCase();
  if (getLang() === "en") return k.toUpperCase();
  return _SURF_TYPE_RU[k] || st;
}
