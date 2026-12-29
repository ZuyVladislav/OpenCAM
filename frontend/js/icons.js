/**
 * Единый набор векторных CAD/CAM SVG-иконок (СПРУТКАМ 20 / Siemens NX):
 * - 24px в командной ленте (stroke-width="1.5")
 * - 16px в дереве техпроцесса и элементах управления (stroke-width="1.5")
 * - Строгая инженерная геометрия с отраслевыми цветовыми акцентами (0% эмодзи, 0% неона)
 */

const _BASE_24 =
  'width="24" height="24" viewBox="0 0 24 24" fill="none" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';
const _BASE_16 =
  'width="16" height="16" viewBox="0 0 16 16" fill="none" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';

// Палитра строгих инженерных акцентов (без неоновых оттенков)
export const ICON_ACCENTS = {
  ink: "var(--ink)",
  cad: "var(--accent)",
  turning: "var(--accent)",
  milling: "var(--accent)",
  drilling: "var(--accent)",
  edm: "var(--accent)",
  sim: "var(--accent)",
  collision: "var(--red)",
  neutral: "var(--muted)",
};

// Одна проекция куба для всех видов. Подсветка показывает выбранную плоскость.
const viewCube = (face) => `<svg ${_BASE_16} stroke="currentColor">
  <path d="M8 1 14.5 4.5 8 8 1.5 4.5Z" fill="${face === "top" ? ICON_ACCENTS.cad : "#ffffff"}"/>
  <path d="M1.5 4.5 8 8v7l-6.5-3.5Z" fill="${face === "front" ? ICON_ACCENTS.cad : "#e4eaf1"}"/>
  <path d="M14.5 4.5 8 8v7l6.5-3.5Z" fill="${face === "side" ? ICON_ACCENTS.cad : "#c2cfdd"}"/>
</svg>`;

const hudPath = (d) => `<svg ${_BASE_16} stroke="currentColor"><path d="${d}"/></svg>`;

export const HUD_ICONS = {
  iso: viewCube("iso"),
  side: viewCube("side"),
  front: viewCube("front"),
  top: viewCube("top"),
  fit: hudPath("M2 5V2h3m6 0h3v3m0 6v3h-3m-6 0H2v-3m3-6h6v6H5z"),
  maximize: hudPath("M9.5 2H14v4.5M14 2 9.5 6.5M2 9.5V14h4.5M2 14l4.5-4.5"),
  restore: hudPath("M14 6.5H9.5V2M14 2 9.5 6.5M2 9.5h4.5V14M2 14l4.5-4.5"),
  layers: hudPath("M8 1.5 15 5 8 8.5 1 5zM1 8l7 3.5L15 8M1 11l7 3.5 7-3.5"),
  legend: hudPath("M2 3h2m3 0h7M2 8h2m3 0h7M2 13h2m3 0h7"),
};

export const RIBBON_ICONS_24 = {
  // Загрузить эталонную модель (изометрический CAD-блок)
  load_model: `<svg ${_BASE_24}>
    <path d="M12 3.2L20 7.6v8.8L12 20.8 4 16.4V7.6z" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M4 7.6L12 12l8-4.4" stroke="${ICON_ACCENTS.cad}"/>
    <path d="M12 12v8.8" stroke="${ICON_ACCENTS.cad}"/>
    <path d="M12 3.2v4.3" stroke="${ICON_ACCENTS.cad}" stroke-dasharray="2 2"/>
  </svg>`,

  // Открыть CAD / STEP / NC файл
  open_cad: `<svg ${_BASE_24}>
    <path d="M3.5 7.5a1.5 1.5 0 0 1 1.5-1.5h4.3l1.7 2h8a1.5 1.5 0 0 1 1.5 1.5v8.5a1.5 1.5 0 0 1-1.5 1.5H5a1.5 1.5 0 0 1-1.5-1.5z" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M9.5 13.5L12 11l2.5 2.5" stroke="${ICON_ACCENTS.cad}"/>
    <path d="M12 11v5.5" stroke="${ICON_ACCENTS.cad}"/>
  </svg>`,

  // Токарная обработка (ступенчатый вал + ось + резец)
  turning: `<svg ${_BASE_24}>
    <path d="M3 12h18" stroke="${ICON_ACCENTS.neutral}" stroke-dasharray="2.5 2"/>
    <path d="M4 7.5h6v-2h5.5v3h3.5v7h-3.5v3H10v-2H4z" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M19.5 4.5l-4.5 3.8 2.2 1.1" stroke="${ICON_ACCENTS.turning}"/>
    <circle cx="15" cy="8.3" r="1.2" fill="${ICON_ACCENTS.turning}" stroke="none"/>
  </svg>`,

  // Фрезерование 2.5D / 3D / 5-ось (концевая фреза + траектория кармана)
  milling: `<svg ${_BASE_24}>
    <rect x="3.5" y="12.5" width="17" height="7.5" rx="1" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M6.5 16.2h11" stroke="${ICON_ACCENTS.milling}"/>
    <path d="M9.2 3.5h5.6v6.2l-1.2 2.8h-3.2l-1.2-2.8z" stroke="${ICON_ACCENTS.milling}"/>
    <path d="M9.5 6.8l5-1.6M9.5 9.6l5-1.6" stroke="${ICON_ACCENTS.milling}"/>
  </svg>`,

  // Сверление / резьбонарезание (сверло + зенкованное отверстие)
  drilling: `<svg ${_BASE_24}>
    <path d="M3.5 14h5l1.5 5.5h4L15.5 14h5" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M9.5 3.5h5v8.2L12 15.2l-2.5-3.5z" stroke="${ICON_ACCENTS.drilling}"/>
    <path d="M9.8 6.5l4.4-1.5M9.8 9.5l4.4-1.5" stroke="${ICON_ACCENTS.drilling}"/>
    <path d="M12 16.5v4" stroke="${ICON_ACCENTS.drilling}" stroke-dasharray="1.8 1.8"/>
  </svg>`,

  // Проволочная электроэрозия Wire EDM (контур + натянутая проволока + разряд)
  wire_edm: `<svg ${_BASE_24}>
    <path d="M4 7.5h16v9H4z" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M8.5 7.5v9M15.5 7.5v9" stroke="${ICON_ACCENTS.neutral}" stroke-dasharray="2 2"/>
    <path d="M12 3v18" stroke="${ICON_ACCENTS.edm}"/>
    <path d="M9.5 11.2l2.5 1.3 2.5-1.3" stroke="${ICON_ACCENTS.edm}"/>
    <circle cx="12" cy="12" r="1.6" fill="${ICON_ACCENTS.edm}" stroke="none"/>
  </svg>`,

  // Рассчитать траектории (замкнутая змейка траектории со стрелкой)
  calculate: `<svg ${_BASE_24}>
    <path d="M4.5 7h12a2.5 2.5 0 0 1 0 5H7.5a2.5 2.5 0 0 0 0 5h11.5" stroke="${ICON_ACCENTS.cad}"/>
    <path d="M16.2 14.3L19.5 17l-3.3 2.7" stroke="${ICON_ACCENTS.cad}"/>
    <circle cx="4.5" cy="7" r="1.6" fill="${ICON_ACCENTS.ink}" stroke="none"/>
  </svg>`,

  // Симуляция / съём материала (3D-заготовка + знак пуска)
  simulate: `<svg ${_BASE_24}>
    <path d="M4 8l7-4 7 4v3.5" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M4 8v8l7 4v-8L4 8z" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M11 12l7-4" stroke="${ICON_ACCENTS.neutral}"/>
    <polygon points="14.5,12.5 20.5,16 14.5,19.5" stroke="${ICON_ACCENTS.sim}" fill="#e6f4ec"/>
  </svg>`,

  // Проверка коллизий (щит + прицел)
  collisions: `<svg ${_BASE_24}>
    <path d="M12 3.5l7 2.8v5.5c0 4.4-3 7.5-7 8.8-4-1.3-7-4.4-7-8.8V6.3z" stroke="${ICON_ACCENTS.ink}"/>
    <circle cx="12" cy="11.5" r="3.2" stroke="${ICON_ACCENTS.collision}"/>
    <path d="M12 7v2M12 14v2M7.5 11.5h2M14.5 11.5h2" stroke="${ICON_ACCENTS.collision}"/>
  </svg>`,

  // Постпроцессор / Управляющая программа
  postproc: `<svg ${_BASE_24}>
    <path d="M5 4h9.5L19 8.5V20H5z" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M14.5 4v4.5H19" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M8 12h8M8 15.2h6M8 8.8h3.5" stroke="${ICON_ACCENTS.cad}"/>
  </svg>`,

  // Карта наладки ГОСТ (чертёж + основная надпись в правом нижнем углу)
  setup_sheet: `<svg ${_BASE_24}>
    <rect x="3.5" y="4.5" width="17" height="15" rx="1" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M12.5 14.5h8v5h-8z" stroke="${ICON_ACCENTS.cad}"/>
    <path d="M6.5 8.5h5.5M6.5 11.5h4M15 8.5h2.5v3H15z" stroke="${ICON_ACCENTS.neutral}"/>
  </svg>`,

  // Установ и заготовка
  setup_wcs: `<svg ${_BASE_24}>
    <path d="M5 18h14" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M6.5 18V12.5h3.5V18M14 18V12.5h3.5V18" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M12 13V5.5" stroke="${ICON_ACCENTS.turning}"/>
    <path d="M12 13l5.5 0" stroke="${ICON_ACCENTS.collision}"/>
    <path d="M12 13l-3.8 2.6" stroke="${ICON_ACCENTS.sim}"/>
  </svg>`,

  // Инструмент и оправка
  tooling: `<svg ${_BASE_24}>
    <path d="M8.5 3.5h7l1 3.5h-9z" stroke="${ICON_ACCENTS.ink}"/>
    <rect x="8.5" y="7" width="7" height="4.5" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M10 11.5h4v6.5L12 20.5 10 18z" stroke="${ICON_ACCENTS.drilling}"/>
    <path d="M10.2 14.2l3.6-1.2M10.2 16.8l3.6-1.2" stroke="${ICON_ACCENTS.drilling}"/>
  </svg>`,

  // Сохранить проект
  save_proj: `<svg ${_BASE_24}>
    <path d="M5 4.5h11.5L19.5 7.5V19.5H5z" stroke="${ICON_ACCENTS.ink}"/>
    <rect x="8" y="4.5" width="6.5" height="4.5" stroke="${ICON_ACCENTS.cad}"/>
    <rect x="7.5" y="13" width="9" height="6.5" stroke="${ICON_ACCENTS.neutral}"/>
  </svg>`,

  // Скачать УП
  download_nc: `<svg ${_BASE_24}>
    <path d="M12 4.5v10.5" stroke="${ICON_ACCENTS.cad}"/>
    <path d="M8 11.5L12 15.5l4-4" stroke="${ICON_ACCENTS.cad}"/>
    <path d="M4.5 16.5v3h15v-3" stroke="${ICON_ACCENTS.ink}"/>
  </svg>`,
};

export const TREE_ICONS_16 = {
  part: `<svg ${_BASE_16}>
    <path d="M8 1.8L13.6 5v6L8 14.2 2.4 11V5z" stroke="${ICON_ACCENTS.cad}"/>
    <path d="M2.4 5L8 8.1 13.6 5M8 8.1v6.1" stroke="${ICON_ACCENTS.ink}"/>
  </svg>`,

  stock: `<svg ${_BASE_16}>
    <rect x="2.2" y="2.8" width="11.6" height="10.4" rx="1" stroke="${ICON_ACCENTS.milling}" stroke-dasharray="2.2 1.6"/>
    <path d="M4.8 8h6.4" stroke="${ICON_ACCENTS.neutral}"/>
  </svg>`,

  fixture: `<svg ${_BASE_16}>
    <path d="M1.8 13h12.4" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M3 13V7.2h3.2V13M9.8 13V7.2H13V13" stroke="${ICON_ACCENTS.neutral}"/>
    <path d="M6.2 9.5h3.6" stroke="${ICON_ACCENTS.cad}"/>
  </svg>`,

  wcs: `<svg ${_BASE_16}>
    <path d="M4.5 11.5V3.5" stroke="${ICON_ACCENTS.turning}"/>
    <path d="M4.5 11.5H13" stroke="${ICON_ACCENTS.collision}"/>
    <path d="M4.5 11.5L2 13.8" stroke="${ICON_ACCENTS.sim}"/>
    <circle cx="4.5" cy="11.5" r="1.2" fill="${ICON_ACCENTS.ink}" stroke="none"/>
  </svg>`,

  tool: `<svg ${_BASE_16}>
    <path d="M5.5 2h5v3.5h-5z" stroke="${ICON_ACCENTS.ink}"/>
    <path d="M6.5 5.5h3v6.2L8 14l-1.5-2.3z" stroke="${ICON_ACCENTS.drilling}"/>
  </svg>`,
};

export function getOperationIcon16(kind) {
  const k = String(kind || "").toLowerCase();
  if (k.includes("edm") || k.includes("wire")) {
    return `<svg ${_BASE_16}><rect x="2.2" y="4.5" width="11.6" height="7" stroke="${ICON_ACCENTS.ink}"/><path d="M8 1.5v13" stroke="${ICON_ACCENTS.edm}"/><circle cx="8" cy="8" r="1.3" fill="${ICON_ACCENTS.edm}" stroke="none"/></svg>`;
  }
  if (k.includes("face")) {
    return `<svg ${_BASE_16}><path d="M2 12.5h12" stroke="${ICON_ACCENTS.ink}"/><path d="M3 5.5h9v4H3z" stroke="${ICON_ACCENTS.ink}"/><path d="M12.5 2.5v10" stroke="${ICON_ACCENTS.turning}"/></svg>`;
  }
  if (k.includes("groove") || k.includes("parting")) {
    return `<svg ${_BASE_16}><path d="M1.8 12.5h4V7.5h4.4v5h4" stroke="${ICON_ACCENTS.ink}"/><path d="M8 2v4.8" stroke="${ICON_ACCENTS.turning}"/><path d="M6.2 5L8 6.8 9.8 5" stroke="${ICON_ACCENTS.turning}"/></svg>`;
  }
  if (k.includes("thread")) {
    return `<svg ${_BASE_16}><path d="M1.8 10.5l2.1-4.5 2.1 4.5 2-4.5 2 4.5 2.1-4.5 2.1 4.5" stroke="${ICON_ACCENTS.turning}"/><path d="M1.8 13.2h12.4" stroke="${ICON_ACCENTS.ink}"/></svg>`;
  }
  if (k.includes("drill") || k.includes("tap") || k.includes("bore")) {
    return `<svg ${_BASE_16}><path d="M5.8 2h4.4v6.8L8 12 5.8 8.8z" stroke="${ICON_ACCENTS.drilling}"/><path d="M6 5.2l4-1.2M6 8l4-1.2" stroke="${ICON_ACCENTS.drilling}"/><path d="M2 13.5h12" stroke="${ICON_ACCENTS.ink}"/></svg>`;
  }
  if (k.includes("od_") || k.includes("lathe")) {
    return `<svg ${_BASE_16}><path d="M2 12.2h12V7.4H7.2V5H2z" stroke="${ICON_ACCENTS.ink}"/><path d="M13.2 2.4l-4.4 3.4" stroke="${ICON_ACCENTS.turning}"/><circle cx="8.8" cy="5.8" r="1.1" fill="${ICON_ACCENTS.turning}" stroke="none"/></svg>`;
  }
  if (k.includes("chamfer") || k.includes("deburr")) {
    return `<svg ${_BASE_16}><path d="M2.2 13V6.5L6.5 2.2H13.8V13z" stroke="${ICON_ACCENTS.ink}"/><path d="M2.2 6.5L6.5 2.2" stroke="${ICON_ACCENTS.milling}" stroke-width="2"/></svg>`;
  }
  if (k.includes("5axis") || k.includes("3plus2") || k.includes("baxis") || k.includes("swarf") || k.includes("flowline")) {
    return `<svg ${_BASE_16}><path d="M3.5 13.2h9" stroke="${ICON_ACCENTS.ink}"/><path d="M8 13.2V9.2" stroke="${ICON_ACCENTS.ink}"/><path d="M8 9.2l4.5-5.2" stroke="${ICON_ACCENTS.edm}"/><circle cx="12.5" cy="4" r="1.4" stroke="${ICON_ACCENTS.edm}"/></svg>`;
  }
  if (k.includes("3d") || k.includes("dropcutter") || k.includes("scallop") || k.includes("pencil")) {
    return `<svg ${_BASE_16}><path d="M1.8 11c2.6-5.2 5.4 1.8 8-4.2 1.4-2.4 2.6-2 4.4-0.8" stroke="${ICON_ACCENTS.milling}"/><path d="M1.8 13.5h12.4" stroke="${ICON_ACCENTS.ink}"/></svg>`;
  }
  if (k.includes("pocket") || k.includes("rest") || k.includes("hsm") || k.includes("trochoidal")) {
    return `<svg ${_BASE_16}><rect x="2" y="2.8" width="12" height="10.4" rx="1" stroke="${ICON_ACCENTS.ink}"/><rect x="5" y="5.6" width="6" height="4.8" stroke="${ICON_ACCENTS.milling}"/></svg>`;
  }
  if (k.includes("contour") || k.includes("engrave") || k.includes("hex")) {
    return `<svg ${_BASE_16}><polygon points="8,1.8 13.6,5 13.6,11 8,14.2 2.4,11 2.4,5" stroke="${ICON_ACCENTS.milling}"/><circle cx="8" cy="8" r="1.6" stroke="${ICON_ACCENTS.ink}"/></svg>`;
  }
  return `<svg ${_BASE_16}><rect x="2.8" y="2.8" width="10.4" height="10.4" stroke="${ICON_ACCENTS.ink}"/><path d="M2.8 8h10.4" stroke="${ICON_ACCENTS.cad}"/></svg>`;
}
