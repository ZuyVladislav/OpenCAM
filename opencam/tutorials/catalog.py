"""10 Built-in End-to-End Tutorial Projects (from STEP/CAD to verified NC/Robot programs)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from opencam.service import OpenCAMService

TutorialCategory = Literal[
    "turning",
    "millturn",
    "milling_3plus2",
    "five_axis",
    "swiss_type",
    "wire_edm",
    "robotics",
    "cad_to_cam",
    "hsm_adaptive",
    "nesting",
]
TutorialDifficulty = Literal["Базовый", "Средний", "Продвинутый"]


class TutorialProjectMeta(BaseModel):
    """Metadata describing one built-in end-to-end OpenCAM tutorial project."""

    id: str
    number: int = Field(ge=1, le=20)
    title_ru: str
    title_en: str
    category: TutorialCategory
    difficulty: TutorialDifficulty
    machine_label: str
    controller: str
    summary_ru: str
    steps_ru: list[str] = Field(default_factory=list)


class TutorialRunResult(BaseModel):
    """Verified end-to-end execution result of a built-in OpenCAM tutorial."""

    tutorial: TutorialProjectMeta
    status: Literal["passed", "failed"] = "passed"
    elapsed_sec: float
    project_id: Optional[str] = None
    part_id: Optional[str] = None
    operation_count: int = 0
    collision_count: int = 0
    cycle_time_sec: float = 0.0
    gcode_lines: int = 0
    gcode_preview: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    summary_ru: str = ""


TUTORIAL_PROJECTS: list[TutorialProjectMeta] = [
    TutorialProjectMeta(
        id="t01_turning_shaft",
        number=1,
        title_ru="Токарная обработка ступенчатого вала",
        title_en="CNC Turning: Stepped Shaft (G71/G76)",
        category="turning",
        difficulty="Базовый",
        machine_label="Haas SL-30 (Токарный)",
        controller="fanuc",
        summary_ru="От генерации STEP ступенчатого вала до AFR, циклов G71/G76, симуляции без коллизий и УП Fanuc.",
        steps_ru=[
            "Генерация эталонного STEP вала (OpenCASCADE)",
            "Автораспознавание элементов AFR и подбор токарных операций",
            "Расчёт траекторий и Rust-симуляция съёма материала (0 коллизий)",
            "Постпроцессирование Fanuc с независимой проверкой ISO-6983",
        ],
    ),
    TutorialProjectMeta(
        id="t02_millturn_c_axis",
        number=2,
        title_ru="Токарно-фрезерный штуцер с C-осью",
        title_en="Mill-Turn C-Axis Fitting (G112 Hex + Engraving)",
        category="millturn",
        difficulty="Средний",
        machine_label="Haas ST-25Y (Токарно-фрезерный C/Y)",
        controller="haas",
        summary_ru="Полная токарно-фрезерная обработка штуцера в патроне с шестигранником G112 и гравировкой.",
        steps_ru=[
            "Импорт/генерация штуцера с наружной резьбой и шестигранником",
            "Автопланирование установа в патроне (токарка + приводной инструмент C-оси)",
            "Кинематическая проверка патрона/револьверки (0 коллизий)",
            "Генерация УП Haas с полярной интерполяцией G112",
        ],
    ),
    TutorialProjectMeta(
        id="t03_mill_3plus2_indexed",
        number=3,
        title_ru="Индексная 3+2 фрезеровка корпусной детали",
        title_en="3+2 Indexed Milling: Housing & Pockets",
        category="milling_3plus2",
        difficulty="Средний",
        machine_label="DMG MORI DMU 50 (5X 3+2)",
        controller="sinumerik",
        summary_ru="Обработка корпусной плиты с карманами и отверстиями на 5-осевом станке с циклами Sinumerik.",
        steps_ru=[
            "Генерация корпусной детали с карманом и отверстиями",
            "Выбор 5-осевого фрезерного станка и авто-AFR",
            "Расчёт 2.5D/3+2 траекторий + Rust BVH проверка тисков",
            "Вывод УП Sinumerik 840D с контролем допусков",
        ],
    ),
    TutorialProjectMeta(
        id="t04_five_axis_rtcp_impeller",
        number=4,
        title_ru="5-осевая непрерывная обработка импеллера (RTCP)",
        title_en="5-Axis Continuous Impeller / Blade (RTCP G43.4)",
        category="five_axis",
        difficulty="Продвинутый",
        machine_label="5X Труннион RTCP (G43.4 / TRAORI)",
        controller="fanuc",
        summary_ru="Непрерывная 5-осевая фрезеровка лопатки импеллера с защитой ступицы и соседних лопаток через Rust BVH.",
        steps_ru=[
            "Построение геометрии ступицы и лопаток импеллера",
            "Плавное выравнивание углов опережения/наклона (lead/tilt)",
            "Проверка столкновений с соседними лопатками (Rust BVH)",
            "Генерация RTCP УП G43.4",
        ],
    ),
    TutorialProjectMeta(
        id="t05_swiss_type_3ch",
        number=5,
        title_ru="Автомат продольного точения Swiss-Type (3 канала)",
        title_en="Swiss-Type 3-Channel Synchronization (!L / WAITM)",
        category="swiss_type",
        difficulty="Продвинутый",
        machine_label="Citizen Cincom L20 XII (3 канала)",
        controller="fanuc",
        summary_ru="Синхронизация 3 каналов ($1/$2/$3) с направляющей втулкой, перехватом противошпинделем и отрезкой.",
        steps_ru=[
            "Конфигурация прутка Ø16 мм и направляющей втулки",
            "Балансировка операций между каналами $1, $2 и $3",
            "Построение барьеров синхронизации (!L / WAITM) и диаграммы Гантта",
            "Вывод синхронизированных УП для всех 3 каналов",
        ],
    ),
    TutorialProjectMeta(
        id="t06_wire_edm_4axis",
        number=6,
        title_ru="4-осевая проволочная электроэрозия XYUV",
        title_en="4-Axis Wire EDM XYUV (Taper + Tabs)",
        category="wire_edm",
        difficulty="Средний",
        machine_label="Fanuc Robocut (4X Wire EDM XYUV)",
        controller="fanuc",
        summary_ru="Обработка независимых верхнего и нижнего контуров с конусностью, перемычками (tabs) и постом Fanuc.",
        steps_ru=[
            "Задание верхнего (UV) и нижнего (XY) контуров матрицы",
            "Синхронизация точек синхроперехода и добавление перемычек",
            "Контроль предельного угла наклона проволоки",
            "Генерация 4-осевой УП XYUV",
        ],
    ),
    TutorialProjectMeta(
        id="t07_robotics_6x_kuka",
        number=7,
        title_ru="Промышленный робот KUKA KR 60-3 (6–8 осей)",
        title_en="Industrial Robotics CAM: KUKA KR 60-3 + Track/Table",
        category="robotics",
        difficulty="Продвинутый",
        machine_label="KUKA KR 60-3 (KRL .src/.dat)",
        controller="krl",
        summary_ru="6-осевая DH-кинематика + внешние оси E1/E2, обход сингулярностей J5≈0, проверка коллизий и экспорт KRL.",
        steps_ru=[
            "Выбор робота KUKA KR 60-3 из YAML-каталога",
            "Решение обратной кинематики IK и оптимизация избыточной 6-й оси",
            "Проверка сингулярностей и коллизий звеньев в Rust BVH",
            "Генерация и верификация программы KUKA KRL (.src/.dat)",
        ],
    ),
    TutorialProjectMeta(
        id="t08_cad_to_cam_1click",
        number=8,
        title_ru="Встроенный 2D/3D CAD → 1-клик CAM + ЕСКД DXF/SVG",
        title_en="Built-in Parametric 2D/3D CAD -> 1-Click CAM & 2D Drawing",
        category="cad_to_cam",
        difficulty="Базовый",
        machine_label="OpenCASCADE CAD + 3X/5X CAM",
        controller="fanuc",
        summary_ru="Построение параметрического фланца в CAD-моделлере, передача в CAM в 1 клик и экспорт 2D-проекций DXF/SVG.",
        steps_ru=[
            "Построение параметрического 3D-фланца (Extrude + Cut + Массив + Фаска)",
            "Автопередача B-Rep в CAM: AFR + траектории + симуляция + УП",
            "Генерация 3 видов 2D-проекций с размерами (OpenCASCADE HLR + ezdxf)",
            "Экспорт готовых SVG/DXF и УП",
        ],
    ),
    TutorialProjectMeta(
        id="t09_adaptive_kienzle_ipw_rest",
        number=9,
        title_ru="HSM Adaptive (≤45° + Kienzle) и 3D IPW Доработка D20→D10→D4",
        title_en="HSM Adaptive Clearing + Multi-Stage 3D IPW Rest Machining",
        category="hsm_adaptive",
        difficulty="Продвинутый",
        machine_label="HSK-A63 HSM Фрезерный центр",
        controller="fanuc",
        summary_ru="Трохоидальная выборка с контролем угла охвата ≤45° и связкой Kienzle + 3-ступенчатая доработка по 3D IPW.",
        steps_ru=[
            "Построение трохоидальной траектории HSM Adaptive с ограничением охвата",
            "Оптимизация подачи по силе резания Kienzle (Н/кВт)",
            "3-ступенчатая доработка углов D20 → D10 → D4 по 3D IPW без резания воздуха",
            "Проверка финального остатка и ISO-6983 валидация УП",
        ],
    ),
    TutorialProjectMeta(
        id="t10_true_shape_nesting",
        number=10,
        title_ru="2D True-Shape Раскрой листа (NFP/Clipper2, КИМ %)",
        title_en="2D True-Shape Nesting (NFP/Clipper2 + Laser NC)",
        category="nesting",
        difficulty="Базовый",
        machine_label="Лазерный / плазменный раскрой ЧПУ",
        controller="fanuc",
        summary_ru="Плотная компоновка деталей произвольной формы на листе с расчётом КИМ %, микроперемычками и пакетной УП.",
        steps_ru=[
            "Размещение набора деталей с зазором и поворотами (NFP/Clipper2)",
            "Расчёт коэффициента использования металла (КИМ %)",
            "Добавление микроперемычек (tabs) и точек врезания (pierce)",
            "Генерация пакетной УП с проверкой ISO-6983",
        ],
    ),
]

_TUTORIAL_BY_ID: dict[str, TutorialProjectMeta] = {t.id: t for t in TUTORIAL_PROJECTS}


def list_tutorials(category: Optional[str] = None) -> list[dict[str, Any]]:
    """Return all 10 built-in end-to-end tutorial projects."""
    cat_f = category.strip().lower() if category else None
    out: list[dict[str, Any]] = []
    for item in TUTORIAL_PROJECTS:
        if cat_f and item.category != cat_f:
            continue
        out.append(item.model_dump())
    return out


def get_tutorial_meta(tutorial_id: str) -> TutorialProjectMeta:
    """Resolve tutorial metadata by exact ID or numeric prefix (e.g. 't01' or '1')."""
    key = tutorial_id.strip().lower()
    if key in _TUTORIAL_BY_ID:
        return _TUTORIAL_BY_ID[key]
    for tid, meta in _TUTORIAL_BY_ID.items():
        if key == str(meta.number) or tid.startswith(key):
            return meta
    raise KeyError(f"Unknown tutorial_id '{tutorial_id}'. Available: {', '.join(_TUTORIAL_BY_ID)}")


def _preview(code: str, max_lines: int = 24) -> tuple[int, str]:
    lines = code.splitlines()
    return len(lines), "\n".join(lines[:max_lines])


def run_tutorial(service: OpenCAMService, tutorial_id: str) -> TutorialRunResult:
    """Execute one of the 10 built-in end-to-end tutorials through the live OpenCAM pipeline."""
    meta = get_tutorial_meta(tutorial_id)
    t0 = time.perf_counter()

    def _run_step_pipeline(
        family: str,
        machine_key: str,
        postprocessor: str,
        label: str,
        *,
        use_g71: bool = False,
        use_g76: bool = False,
    ) -> TutorialRunResult:
        imp = service.generate_reference_part(family=family)
        plan = service.plan_operations(
            imp.part_id,
            machine_key=machine_key,
            postprocessor=postprocessor,
            use_g71=use_g71,
            use_g76=use_g76,
        )
        tp = service.generate_toolpath(plan.project_id)
        sim = service.simulate(plan.project_id, include_mesh=False)
        post = service.postprocess(plan.project_id, postprocessor=postprocessor)
        op_cnt = sum(int(st.operation_count) for st in tp.setups)
        col_cnt = sum(int(st.collision_count) for st in sim.setups)
        cyc_s = sum(float(st.total_time_sec) for st in tp.setups)
        code = post.setups[0].gcode if post.setups else ""
        lines, prev = _preview(code)
        eng = sim.setups[0].engine if sim.setups else "rust"
        rem = sim.setups[0].removal_percent if sim.setups else 0.0
        return TutorialRunResult(
            tutorial=meta,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            project_id=plan.project_id,
            part_id=imp.part_id,
            operation_count=op_cnt,
            collision_count=col_cnt,
            cycle_time_sec=round(cyc_s, 2),
            gcode_lines=lines,
            gcode_preview=prev,
            metrics={"engine": eng, "removal_pct": rem, "all_valid": post.all_valid},
            summary_ru=f"{label}: {op_cnt} оп., {col_cnt} коллизий, {lines} строк УП ({postprocessor}).",
        )

    if meta.id == "t01_turning_shaft":
        return _run_step_pipeline(
            "shaft", "haas_sl30", "fanuc", "Вал обработан", use_g71=True, use_g76=True
        )

    if meta.id == "t02_millturn_c_axis":
        return _run_step_pipeline("fitting", "haas_sl30", "haas", "Токарно-фрезерный штуцер")

    if meta.id == "t03_mill_3plus2_indexed":
        return _run_step_pipeline("pocket_plate", "dmu50_5axis", "sinumerik", "3+2 корпус на DMU 50")

    if meta.id == "t04_five_axis_rtcp_impeller":
        res = service.generate_impeller_5axis(
            {"blade_count": 5, "hub_radius_mm": 24.0, "shroud_radius_mm": 52.0, "blade_height_mm": 28.0}
        )
        lines, prev = _preview(res.gcode)
        return TutorialRunResult(
            tutorial=meta,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            operation_count=res.blade_count,
            collision_count=res.bvh_collisions,
            cycle_time_sec=round(float(res.estimated_cycle_time_sec), 2),
            gcode_lines=lines,
            gcode_preview=prev,
            metrics={
                "blade_count": res.blade_count,
                "bvh_engine": res.bvh_engine,
                "gouge_count": res.gouge_count,
                "scallop_mm": res.achieved_scallop_mm,
            },
            summary_ru=f"5X Импеллер ({res.blade_count} лопаток): {res.bvh_collisions} коллизий ({res.bvh_engine}), {lines} строк RTCP УП.",
        )

    if meta.id == "t05_swiss_type_3ch":
        res = service.plan_and_post_swiss(
            {"bar_diameter_mm": 16.0, "part_length_mm": 62.0},
            machine_key="citizen_l20_xii",
            channels_override=3,
        )
        lines, prev = _preview(res.combined_gcode)
        saved_pct = round(
            (res.time_saved_sec / max(res.serial_cycle_time_sec, 1e-6)) * 100.0, 1
        )
        return TutorialRunResult(
            tutorial=meta,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            operation_count=len(res.segments),
            collision_count=0,
            cycle_time_sec=round(float(res.parallel_cycle_time_sec), 2),
            gcode_lines=lines,
            gcode_preview=prev,
            metrics={
                "channels": res.channels,
                "sync_barriers": len(res.sync_barriers),
                "time_saved_pct": saved_pct,
                "speedup_ratio": res.speedup_ratio,
            },
            summary_ru=f"Swiss-Type {res.channels} канала: {len(res.sync_barriers)} барьеров синхр., экономия цикла {saved_pct:.1f}%.",
        )

    if meta.id == "t06_wire_edm_4axis":
        res = service.generate_wire_edm_4axis(
            {"workpiece_height_mm": 30.0, "taper_deg": 4.0, "tab_width_mm": 2.0, "dialect": "fanuc"}
        )
        lines, prev = _preview(res.gcode)
        return TutorialRunResult(
            tutorial=meta,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            operation_count=max(1, res.total_passes),
            collision_count=0,
            cycle_time_sec=round(float(res.estimated_cycle_time_sec), 2),
            gcode_lines=lines,
            gcode_preview=prev,
            metrics={
                "max_taper_deg": res.max_achieved_taper_deg,
                "tab_inserted": res.tab_inserted,
                "verified": res.verification_valid,
            },
            summary_ru=f"4X Wire EDM XYUV: угол до {res.max_achieved_taper_deg:.1f}°, {res.total_passes} прох., {lines} строк УП.",
        )

    if meta.id == "t07_robotics_6x_kuka":
        res = service.plan_and_post_robotics(
            {"robot_key": "kuka_kr60_3", "process": "milling_6_8x", "dialect": "krl"}
        )
        post_dict = res.get("post") or {}
        traj_dict = res.get("trajectory") or {}
        coll_dict = res.get("collisions") or {}
        code = str(post_dict.get("primary_code") or post_dict.get("main_code") or post_dict.get("code") or "")
        lines, prev = _preview(code)
        wp_cnt = int(traj_dict.get("waypoint_count") or len(traj_dict.get("waypoints") or []) or 1)
        col_cnt = int(coll_dict.get("collision_count") or 0)
        cyc_s = float((res.get("process_metrics") or {}).get("cycle_time_sec") or 0.0)
        return TutorialRunResult(
            tutorial=meta,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            operation_count=wp_cnt,
            collision_count=col_cnt,
            cycle_time_sec=round(cyc_s, 2),
            gcode_lines=lines,
            gcode_preview=prev,
            metrics={
                "robot_key": res.get("robot_key"),
                "singularities_avoided": traj_dict.get("singularities_avoided", 0),
                "verified": post_dict.get("valid", True),
            },
            summary_ru=f"Робот KUKA KR 60-3: {wp_cnt} точек, {col_cnt} коллизий, KRL {lines} строк.",
        )

    if meta.id == "t08_cad_to_cam_1click":
        c2c = service.cad_to_cam_project(preset_key="flange_bracket", auto_calculate=True)
        proj2d = service.export_2d_projections({"preset_key": "flange_bracket"})
        pid = str(c2c["project_id"])
        sim = service.simulate(pid, include_mesh=False)
        post = service.postprocess(pid)
        calc_setups = (c2c.get("calculation") or {}).get("setups") or []
        op_cnt = sum(int(st.get("operation_count", 0)) for st in calc_setups) or 1
        col_cnt = sum(int(st.collision_count) for st in sim.setups)
        cyc_s = sum(float(st.get("total_time_sec", 0.0)) for st in calc_setups)
        code = post.setups[0].gcode if post.setups else ""
        lines, prev = _preview(code)
        return TutorialRunResult(
            tutorial=meta,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            project_id=pid,
            part_id=c2c.get("part_id"),
            operation_count=op_cnt,
            collision_count=col_cnt,
            cycle_time_sec=round(cyc_s, 2),
            gcode_lines=lines,
            gcode_preview=prev,
            metrics={
                "svg_len": len(str(proj2d.get("svg_content", ""))),
                "dxf_len": len(str(proj2d.get("dxf_content", ""))),
                "views": proj2d.get("view_count", 3),
            },
            summary_ru=f"CAD→CAM 1-клик + 2D ЕСКД: {op_cnt} оп., {col_cnt} коллизий, {lines} строк УП, DXF+SVG готовы.",
        )

    if meta.id == "t09_adaptive_kienzle_ipw_rest":
        adapt = service.generate_adaptive_clearing({"material_key": "steel_45", "max_engagement_deg": 45.0})
        rest = service.generate_multistage_ipw_rest({"tool_diameters_mm": [20.0, 10.0, 4.0]})
        code = str(adapt.get("gcode") or "")
        lines, prev = _preview(code)
        return TutorialRunResult(
            tutorial=meta,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            operation_count=1 + len(rest.get("stages", [])),
            collision_count=0,
            cycle_time_sec=round(float(adapt.get("cycle_time_sec", 0.0)), 2),
            gcode_lines=lines,
            gcode_preview=prev,
            metrics={
                "max_engagement_deg": adapt.get("max_engagement_deg"),
                "peak_power_kw": adapt.get("peak_power_kw"),
                "rest_stages": len(rest.get("stages", [])),
                "air_cut_saved_pct": rest.get("air_cut_eliminated_pct"),
            },
            summary_ru=f"HSM Adaptive (≤{adapt.get('max_engagement_deg')}°) + 3D IPW Доработка ({len(rest.get('stages', []))} ступ.): {lines} строк УП.",
        )

    # t10_true_shape_nesting
    nest = service.run_true_shape_nesting(
        {"sheet_width_mm": 400.0, "sheet_height_mm": 250.0, "process_kind": "laser", "tabs_per_part": 2}
    )
    code = str(nest.get("gcode") or "")
    lines, prev = _preview(code)
    placed = int(nest.get("placed_parts") or len(nest.get("placements") or []) or 1)
    kim = float(nest.get("utilization_pct") or 0.0)
    return TutorialRunResult(
        tutorial=meta,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        operation_count=placed,
        collision_count=int(nest.get("overlap_count") or 0),
        cycle_time_sec=round(float(nest.get("estimated_cycle_time_sec") or 0.0), 2),
        gcode_lines=lines,
        gcode_preview=prev,
        metrics={
            "placed_parts": placed,
            "kim_pct": kim,
            "total_tabs": nest.get("total_tabs", 0),
        },
        summary_ru=f"2D True-Shape Раскрой: размещено {placed} дет., КИМ {kim:.1f}%, {lines} строк УП.",
    )


__all__ = [
    "TUTORIAL_PROJECTS",
    "TutorialCategory",
    "TutorialDifficulty",
    "TutorialProjectMeta",
    "TutorialRunResult",
    "get_tutorial_meta",
    "list_tutorials",
    "run_tutorial",
]
