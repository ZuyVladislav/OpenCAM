"""20-Part Industrial Safety Gate Benchmark Suite.

Validates OpenCAM end-to-end across 20 diverse OpenCASCADE STEP parts covering:
- Turning with grooves, threads (G71/G76/G32), TNRC (G41/G42/G40), parting, boring & G53/G28 retracts
- C-Axis Mill-Turn (G112 / G12.1 / TRANSMIT polar flats, radial cross-drilling, engraving)
- Peck drilling & rigid tapping (G81 / G83 / G84 / CYCLE83 / CYCLE84)
- 2.5D/3D HSM Adaptive Clearing + Geometric Rest Machining + G02/G03 (R & I/J) + G187/G05.1/CYCLE832
- 3+2 Indexed 5-Axis (G68.2/G53.1 & CYCLE800) verified with Rust Volumetric Voxel IPW & TriangleBvh
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.cam import FeedOptimizerConfig, build_auto_project, calculate_project
from opencam.geometry import (
    BushingParams,
    FittingParams,
    FlangeParams,
    PocketPlateParams,
    ShaftParams,
    TiltedBlockParams,
    analyze_part,
    generate_bushing_step,
    generate_fitting_step,
    generate_flange_step,
    generate_pocket_plate_step,
    generate_shaft_step,
    generate_tilted_block_step,
    load_part,
)
from opencam.models.machines import get_machine_profile
from opencam.models.project import OperationKind, OperationSpec
from opencam.postprocessors import PostProcessorConfig, get_postprocessor, verify_gcode
from opencam.simulation import backplot_gcode, compare_backplot_to_toolpath, simulate_setup


class SafetyGateCaseSpec(BaseModel):
    case_id: str
    category: str  # turning | c_axis | drilling_tapping | hsm_rest | indexed_3plus2 | b_axis | hsm_v21 | turnmill_v21
    family: str  # fitting | shaft | bushing | flange | pocket_plate | tilted_block
    machine_key: str
    postprocessor: str
    part_params: dict[str, Any] = Field(default_factory=dict)
    use_g71: bool = False
    use_g76: bool = False
    use_tnrc: bool = False
    hex_bar_stock: bool = False
    add_hsm_rest: bool = False
    add_tap_and_radial: bool = False
    extra_op_mode: Optional[str] = None
    post_config: dict[str, Any] = Field(default_factory=dict)
    expected_cycles: list[str] = Field(default_factory=list)


class SafetyGateCaseResult(BaseModel):
    case_id: str
    category: str
    machine_key: str
    postprocessor: str
    passed: bool
    setups_checked: int
    gcode_valid: bool
    backplot_valid: bool = True
    backplot_matched: bool = True
    backplot_arc_errors: int = 0
    backplot_max_delta_mm: float = 0.0
    tnrc_balanced: bool
    polar_balanced: bool
    hsm_balanced: bool
    tilted_plane_balanced: bool
    coolant_balanced: bool
    has_safe_retract: bool
    collision_free: bool
    collision_count: int
    cycles_detected: list[str] = Field(default_factory=list)
    missing_cycles: list[str] = Field(default_factory=list)
    elapsed_sec: float = 0.0
    failure_reasons: list[str] = Field(default_factory=list)


class SafetyGateReport(BaseModel):
    total_cases: int
    passed_cases: int
    all_passed: bool
    total_elapsed_sec: float
    cases: list[SafetyGateCaseResult] = Field(default_factory=list)


def default_20_safety_gate_cases() -> list[SafetyGateCaseSpec]:
    """Return the canonical 20 diverse industrial STEP benchmark cases for the Production 1.0 Safety Gate."""
    return [
        # ---- A. Turning with grooves, threads (G71/G76/G32), TNRC (G41/G42) & G53/G28 (6 parts) ----
        SafetyGateCaseSpec(
            case_id="SG01_fitting_m27_haas_g71_g76_g42_g53",
            category="turning",
            family="fitting",
            machine_key="haas_sl30",
            postprocessor="haas",
            part_params={"thread_diameter": 27.0, "thread_pitch": 1.5, "hex_across_flats": 32.0},
            use_g71=True,
            use_g76=True,
            use_tnrc=True,
            post_config={"retract_mode": "G53", "arc_format": "R"},
            expected_cycles=["G71", "G76", "G42"],
        ),
        SafetyGateCaseSpec(
            case_id="SG02_fitting_m24_fanuc_g71_g76_g42",
            category="turning",
            family="fitting",
            machine_key="fanuc_0itf_turnmill",
            postprocessor="fanuc",
            part_params={"thread_diameter": 24.0, "thread_pitch": 1.5, "groove_diameter": 21.8, "hex_across_flats": 30.0},
            use_g71=True,
            use_g76=True,
            use_tnrc=True,
            post_config={"retract_mode": "G28", "use_line_numbers": True},
            expected_cycles=["G71", "G76", "G42"],
        ),
        SafetyGateCaseSpec(
            case_id="SG03_fitting_m30_sinumerik_g33_g42",
            category="turning",
            family="fitting",
            machine_key="sinumerik_840d_turnmill",
            postprocessor="sinumerik",
            part_params={"thread_diameter": 30.0, "thread_pitch": 2.0, "groove_diameter": 27.2, "hex_across_flats": 36.0},
            use_tnrc=True,
            post_config={"retract_mode": "SUPA"},
            expected_cycles=["G33", "G42"],
        ),
        SafetyGateCaseSpec(
            case_id="SG04_shaft_d36_haas_g71_g42",
            category="turning",
            family="shaft",
            machine_key="haas_sl30",
            postprocessor="haas",
            part_params={"total_length": 88.0, "d_base": 36.0, "d_mid": 28.0, "d_tip": 20.0},
            use_g71=True,
            use_tnrc=True,
            post_config={"retract_mode": "G53"},
            expected_cycles=["G71", "G42"],
        ),
        SafetyGateCaseSpec(
            case_id="SG05_shaft_d44_fanuc_explicit_grooves",
            category="turning",
            family="shaft",
            machine_key="fanuc_0itf_turnmill",
            postprocessor="fanuc",
            part_params={"total_length": 96.0, "d_base": 44.0, "d_mid": 34.0, "d_tip": 24.0, "bore_diameter": 10.0},
            use_tnrc=True,
            post_config={"retract_mode": "G53"},
            expected_cycles=["G42", "G83"],
        ),
        SafetyGateCaseSpec(
            case_id="SG06_bushing_d42_id18_sinumerik_bore",
            category="turning",
            family="bushing",
            machine_key="sinumerik_840d_turnmill",
            postprocessor="sinumerik",
            part_params={"outer_diameter": 42.0, "step_diameter": 32.0, "bore_diameter": 18.0, "total_length": 48.0},
            use_tnrc=True,
            expected_cycles=["G42"],
        ),
        # ---- B. C-Axis Mill-Turn (G112 / G12.1 / TRANSMIT + radial drilling + engraving) (4 parts) ----
        SafetyGateCaseSpec(
            case_id="SG07_millturn_hex32_haas_g112_engrave",
            category="c_axis",
            family="fitting",
            machine_key="haas_sl30",
            postprocessor="haas",
            part_params={"thread_diameter": 27.0, "hex_across_flats": 32.0},
            expected_cycles=["G112", "G32", "G83"],
        ),
        SafetyGateCaseSpec(
            case_id="SG08_millturn_hex30_fanuc_g12_1",
            category="c_axis",
            family="fitting",
            machine_key="fanuc_0itf_turnmill",
            postprocessor="fanuc",
            part_params={"thread_diameter": 24.0, "groove_diameter": 21.8, "hex_across_flats": 30.0},
            expected_cycles=["G12.1", "G32", "G83"],
        ),
        SafetyGateCaseSpec(
            case_id="SG09_millturn_hex36_sinumerik_transmit",
            category="c_axis",
            family="fitting",
            machine_key="sinumerik_840d_turnmill",
            postprocessor="sinumerik",
            part_params={"thread_diameter": 30.0, "groove_diameter": 27.2, "hex_across_flats": 36.0},
            expected_cycles=["TRANSMIT", "CYCLE83"],
        ),
        SafetyGateCaseSpec(
            case_id="SG10_millturn_hexbar_radial_drill_haas",
            category="c_axis",
            family="fitting",
            machine_key="haas_sl30",
            postprocessor="haas",
            part_params={"thread_diameter": 27.0, "hex_across_flats": 32.0},
            hex_bar_stock=True,
            add_tap_and_radial=True,
            expected_cycles=["G84", "G83"],
        ),
        # ---- C. Drilling & Rigid Tapping (G81/G83/G84 / CYCLE83/CYCLE84) (3 parts) ----
        SafetyGateCaseSpec(
            case_id="SG11_flange_d90_haas_drill_tap",
            category="drilling_tapping",
            family="flange",
            machine_key="haas_sl30",
            postprocessor="haas",
            part_params={"outer_diameter": 90.0, "boss_diameter": 48.0, "center_bore": 22.0, "bolt_count": 6},
            add_tap_and_radial=True,
            expected_cycles=["G84"],
        ),
        SafetyGateCaseSpec(
            case_id="SG12_flange_d105_fanuc_drill_tap",
            category="drilling_tapping",
            family="flange",
            machine_key="fanuc_0itf_turnmill",
            postprocessor="fanuc",
            part_params={"outer_diameter": 105.0, "boss_diameter": 54.0, "center_bore": 24.0, "bolt_count": 8},
            add_tap_and_radial=True,
            expected_cycles=["G84"],
        ),
        SafetyGateCaseSpec(
            case_id="SG13_bushing_d50_sinumerik_cycle83_cycle84",
            category="drilling_tapping",
            family="bushing",
            machine_key="sinumerik_840d_turnmill",
            postprocessor="sinumerik",
            part_params={"outer_diameter": 50.0, "step_diameter": 38.0, "bore_diameter": 14.0, "total_length": 44.0},
            add_tap_and_radial=True,
            expected_cycles=["CYCLE84"],
        ),
        # ---- D. 2.5D/3D HSM Adaptive + Rest Machining + G02/G03 I/J + Smoothing (4 parts) ----
        SafetyGateCaseSpec(
            case_id="SG14_plate_100x80_hsm_rest_haas_g187_ij_g53",
            category="hsm_rest",
            family="pocket_plate",
            machine_key="haas_vf2_mill",
            postprocessor="haas",
            part_params={"width": 100.0, "depth": 80.0, "height": 22.0},
            add_hsm_rest=True,
            post_config={"arc_format": "IJ", "retract_mode": "G53", "hsm_smoothing_enabled": True},
            expected_cycles=["G187"],
        ),
        SafetyGateCaseSpec(
            case_id="SG15_plate_120x90_hsm_rest_fanuc_g05_1_ij",
            category="hsm_rest",
            family="pocket_plate",
            machine_key="haas_vf2_mill",
            postprocessor="fanuc",
            part_params={"width": 120.0, "depth": 90.0, "height": 26.0, "pocket_width": 76.0, "pocket_depth": 54.0},
            add_hsm_rest=True,
            post_config={"arc_format": "IJ", "retract_mode": "G53", "use_line_numbers": True, "hsm_smoothing_enabled": True},
            expected_cycles=["G05.1"],
        ),
        SafetyGateCaseSpec(
            case_id="SG16_plate_90x70_hsm_rest_sinumerik_cycle832_ij",
            category="hsm_rest",
            family="pocket_plate",
            machine_key="haas_vf2_mill",
            postprocessor="sinumerik",
            part_params={"width": 90.0, "depth": 70.0, "height": 20.0, "pocket_width": 54.0, "pocket_depth": 40.0},
            add_hsm_rest=True,
            post_config={"arc_format": "IJ", "retract_mode": "SUPA", "hsm_smoothing_enabled": True},
            expected_cycles=["CYCLE832"],
        ),
        SafetyGateCaseSpec(
            case_id="SG17_plate_110x85_25d_3d_dropcutter_haas",
            category="hsm_rest",
            family="pocket_plate",
            machine_key="haas_vf2_mill",
            postprocessor="haas",
            part_params={"width": 110.0, "depth": 85.0, "height": 24.0},
            post_config={"retract_mode": "G28"},
            expected_cycles=[],
        ),
        # ---- E. 3+2 Indexed 5-Axis + Volumetric Voxel SDF IPW + BVH (3 parts) ----
        SafetyGateCaseSpec(
            case_id="SG18_tilted30_dmu50_sinumerik_cycle800_voxel",
            category="indexed_3plus2",
            family="tilted_block",
            machine_key="dmu50_5axis",
            postprocessor="sinumerik",
            part_params={"width": 80.0, "depth": 70.0, "height": 36.0, "tilt_angle_deg": 30.0},
            expected_cycles=["CYCLE800", "TRAORI"],
        ),
        SafetyGateCaseSpec(
            case_id="SG19_tilted45_umc750_haas_g68_2_g234_voxel",
            category="indexed_3plus2",
            family="tilted_block",
            machine_key="haas_umc750_5axis",
            postprocessor="haas",
            part_params={"width": 84.0, "depth": 72.0, "height": 38.0, "tilt_angle_deg": 45.0},
            post_config={"retract_mode": "G53"},
            expected_cycles=["G68.2", "G53.1", "G234"],
        ),
        SafetyGateCaseSpec(
            case_id="SG20_plate_3plus2_fanuc30i_g68_2_g43_4_voxel",
            category="indexed_3plus2",
            family="pocket_plate",
            machine_key="haas_umc750_5axis",
            postprocessor="fanuc",
            part_params={"width": 96.0, "depth": 76.0, "height": 28.0},
            post_config={"retract_mode": "G53"},
            expected_cycles=["G68.2", "G53.1", "G43.4"],
        ),
    ]


def default_30_safety_gate_cases() -> list[SafetyGateCaseSpec]:
    """Return the expanded 30-part Industrial Safety Gate suite (20 canonical + 10 v2.1/v2.2 industrial cases)."""
    return [
        *default_20_safety_gate_cases(),
        # ---- F. B-Axis Turn-Mill, HSM v2.1, Curved Engraving, Constant-Scallop & 8-Dialect Coverage (10 parts) ----
        SafetyGateCaseSpec(
            case_id="SG21_baxis_tilted_pocket_mazak_integrex",
            category="b_axis",
            family="shaft",
            machine_key="mazak_integrex_i200",
            postprocessor="mazak",
            part_params={"total_length": 84.0, "d_base": 44.0, "d_mid": 36.0, "d_tip": 26.0},
            extra_op_mode="baxis_pocket",
            post_config={"retract_mode": "G53"},
            expected_cycles=["G68.2", "G53.1"],
        ),
        SafetyGateCaseSpec(
            case_id="SG22_baxis_angled_hole_okuma_multus",
            category="b_axis",
            family="shaft",
            machine_key="okuma_multus_u3000",
            postprocessor="okuma",
            part_params={"total_length": 86.0, "d_base": 46.0, "d_mid": 36.0, "d_tip": 24.0},
            extra_op_mode="baxis_hole",
            post_config={"retract_mode": "G53"},
            expected_cycles=["G68.2", "G53.1", "G83"],
        ),
        SafetyGateCaseSpec(
            case_id="SG23_hsm_plunge_rough_haas_vf2",
            category="hsm_v21",
            family="pocket_plate",
            machine_key="haas_vf2_mill",
            postprocessor="haas",
            part_params={"width": 100.0, "depth": 80.0, "height": 26.0},
            extra_op_mode="plunge_rough",
            post_config={"retract_mode": "G53", "hsm_smoothing_enabled": True},
            expected_cycles=[],
        ),
        SafetyGateCaseSpec(
            case_id="SG24_hsm_trochoidal_slot_brother_speedio",
            category="hsm_v21",
            family="pocket_plate",
            machine_key="brother_speedio_s700",
            postprocessor="brother",
            part_params={"width": 110.0, "depth": 80.0, "height": 22.0},
            extra_op_mode="trochoidal_slot",
            post_config={"arc_format": "R", "retract_mode": "G53", "hsm_smoothing_enabled": True},
            expected_cycles=["G05.1"],
        ),
        SafetyGateCaseSpec(
            case_id="SG25_hsm_3d_pencil_fanuc",
            category="hsm_v21",
            family="pocket_plate",
            machine_key="haas_vf2_mill",
            postprocessor="fanuc",
            part_params={"width": 100.0, "depth": 80.0, "height": 24.0},
            extra_op_mode="pencil_3d",
            post_config={"retract_mode": "G53", "hsm_smoothing_enabled": True},
            expected_cycles=["G05.1"],
        ),
        SafetyGateCaseSpec(
            case_id="SG26_curved_engrave_c_axis_wrap_haas",
            category="c_axis",
            family="shaft",
            machine_key="haas_sl30",
            postprocessor="haas",
            part_params={"total_length": 88.0, "d_base": 42.0, "d_mid": 36.0, "d_tip": 26.0},
            extra_op_mode="curved_engrave",
            post_config={"retract_mode": "G53"},
            expected_cycles=[],
        ),
        SafetyGateCaseSpec(
            case_id="SG27_3d_constant_scallop_sinumerik",
            category="hsm_v21",
            family="pocket_plate",
            machine_key="haas_vf2_mill",
            postprocessor="sinumerik",
            part_params={"width": 96.0, "depth": 76.0, "height": 22.0},
            extra_op_mode="constant_scallop",
            post_config={"retract_mode": "SUPA", "hsm_smoothing_enabled": True},
            expected_cycles=["CYCLE832"],
        ),
        SafetyGateCaseSpec(
            case_id="SG28_brother_speedio_s700_hsm_rest_ij",
            category="hsm_rest",
            family="pocket_plate",
            machine_key="brother_speedio_s700",
            postprocessor="brother",
            part_params={"width": 100.0, "depth": 80.0, "height": 22.0, "pocket_width": 62.0, "pocket_depth": 44.0},
            add_hsm_rest=True,
            post_config={"arc_format": "IJ", "retract_mode": "G53", "hsm_smoothing_enabled": True},
            expected_cycles=["G05.1"],
        ),
        SafetyGateCaseSpec(
            case_id="SG29_syntec_22ta_turnmill_g71_g76_g12_1",
            category="turnmill_v21",
            family="fitting",
            machine_key="syntec_22ta_turnmill",
            postprocessor="syntec",
            part_params={"thread_diameter": 27.0, "thread_pitch": 1.5, "hex_across_flats": 32.0},
            use_g71=True,
            use_g76=True,
            use_tnrc=True,
            post_config={"retract_mode": "G53"},
            expected_cycles=["G71", "G76", "G12.1", "G42"],
        ),
        SafetyGateCaseSpec(
            case_id="SG30_heidenhain_tnc640_5axis_tilted",
            category="indexed_3plus2",
            family="tilted_block",
            machine_key="heidenhain_tnc640_5axis",
            postprocessor="heidenhain",
            part_params={"width": 84.0, "depth": 72.0, "height": 36.0, "tilt_angle_deg": 30.0},
            expected_cycles=["PLANE", "TCPM"],
        ),
    ]


def _generate_case_step(spec: SafetyGateCaseSpec, step_path: Path) -> Path:
    if spec.family == "fitting":
        return generate_fitting_step(step_path, FittingParams(**spec.part_params))
    if spec.family == "shaft":
        return generate_shaft_step(step_path, ShaftParams(**spec.part_params))
    if spec.family == "bushing":
        return generate_bushing_step(step_path, BushingParams(**spec.part_params))
    if spec.family == "flange":
        return generate_flange_step(step_path, FlangeParams(**spec.part_params))
    if spec.family == "pocket_plate":
        return generate_pocket_plate_step(step_path, PocketPlateParams(**spec.part_params))
    if spec.family == "tilted_block":
        return generate_tilted_block_step(step_path, TiltedBlockParams(**spec.part_params))
    raise ValueError(f"Unsupported benchmark part family '{spec.family}'")


def run_safety_gate(
    out_dir: str | Path,
    cases: Optional[list[SafetyGateCaseSpec]] = None,
    optimize_feedrates: bool = False,
) -> SafetyGateReport:
    """Execute the full Industrial Safety Gate across all STEP benchmark parts."""
    t0_all = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = cases or default_20_safety_gate_cases()

    results: list[SafetyGateCaseResult] = []
    for idx, spec in enumerate(specs, start=1):
        t0 = time.perf_counter()
        cdir = out / spec.case_id
        cdir.mkdir(parents=True, exist_ok=True)
        step_path = _generate_case_step(spec, cdir / f"{spec.case_id}.step")
        loaded = load_part(step_path)
        afr = analyze_part(loaded)

        proj = build_auto_project(
            afr,
            part_file=str(step_path),
            machine_key=spec.machine_key,
            postprocessor=spec.postprocessor,
            hex_bar_stock=spec.hex_bar_stock,
            use_g71=spec.use_g71,
            use_g76=spec.use_g76,
            use_tnrc=spec.use_tnrc,
            program_base=3000 + idx * 10,
        )

        # Augment project for dedicated HSM + Rest Machining or Tapping + Radial Drill gates
        if spec.add_hsm_rest and proj.setups:
            s0 = proj.setups[0]
            pw = float(spec.part_params.get("pocket_width", 60.0)) / 2.0
            pd = float(spec.part_params.get("pocket_depth", 44.0)) / 2.0
            zt = round(afr.max_z, 3)
            s0.operations = [
                OperationSpec(
                    id="sg_hsm_adaptive",
                    name="01 HSM Constant-Engagement Pocket",
                    kind=OperationKind.MILL_HSM_ADAPTIVE,
                    tool_id="M02_ENDMILL_12",
                    params={
                        "boundary": [(-pw, -pd), (pw, -pd), (pw, pd), (-pw, pd)],
                        "z_top": zt,
                        "z_bottom": round(zt - 6.0, 3),
                        "z_step": 3.0,
                        "z_safe": round(zt + 14.0, 3),
                        "fit_arcs": True,
                    },
                ),
                OperationSpec(
                    id="sg_rest_corners",
                    name="02 Geometric Rest Machining (D6 after D12)",
                    kind=OperationKind.MILL_REST_MACHINING,
                    tool_id="M03_BALL_6",
                    params={
                        "boundary": [(-pw, -pd), (pw, -pd), (pw, pd), (-pw, pd)],
                        "prev_tool_diameter": 12.0,
                        "z_top": zt,
                        "z_bottom": round(zt - 6.0, 3),
                        "z_step": 3.0,
                        "z_safe": round(zt + 14.0, 3),
                        "fit_arcs": True,
                    },
                ),
            ]

        if spec.add_tap_and_radial and proj.setups:
            s0 = proj.setups[0]
            drill_id = next((t.id for t in proj.tools if t.category.value == "drill"), proj.tools[0].id)
            em_id = next((t.id for t in proj.tools if t.category.value == "endmill"), proj.tools[0].id)
            s0.operations.append(
                OperationSpec(
                    id="sg_rigid_tap",
                    name="Rigid Tapping M8x1.25",
                    kind=OperationKind.LATHE_TAP,
                    tool_id=drill_id,
                    params={"diameter": 8.0, "pitch": 1.25, "z_start": 2.0, "z_bottom": -14.0, "rpm": 450},
                )
            )
            if get_machine_profile(spec.machine_key).supports_c_axis:
                s0.operations.append(
                    OperationSpec(
                        id="sg_radial_drill",
                        name="Radial C-Index Cross-Drilling",
                        kind=OperationKind.MILLTURN_RADIAL_DRILL,
                        tool_id=em_id,
                        params={
                            "c_angles": [0.0, 180.0],
                            "z_pos": -10.0,
                            "outer_radius": afr.max_outer_diameter / 2.0,
                            "depth": 4.0,
                        },
                    )
                )

        if spec.extra_op_mode and proj.setups:
            s0 = proj.setups[0]
            zt = round(afr.max_z, 3)
            em_id = next((t.id for t in proj.tools if t.category.value == "endmill"), proj.tools[0].id)
            ball_id = next((t.id for t in proj.tools if t.category.value == "ballmill"), em_id)
            drill_id = next((t.id for t in proj.tools if t.category.value == "drill"), em_id)
            if spec.extra_op_mode == "baxis_pocket":
                s0.operations.append(
                    OperationSpec(
                        id="sg_baxis_pocket",
                        name="B-Axis Tilted Pocket (B35)",
                        kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                        tool_id=em_id,
                        params={
                            "feature_type": "pocket",
                            "b_angle": 35.0,
                            "c_angle": 0.0,
                            "plane_origin": [round(afr.max_outer_diameter / 2.0, 2), 0.0, -24.0],
                            "width": 16.0,
                            "length": 14.0,
                            "depth": 3.0,
                            "z_step": 1.5,
                        },
                    )
                )
            elif spec.extra_op_mode == "baxis_hole":
                s0.operations.append(
                    OperationSpec(
                        id="sg_baxis_hole",
                        name="B-Axis Angled Peck Hole (B45)",
                        kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                        tool_id=drill_id,
                        params={
                            "feature_type": "drill",
                            "b_angle": 45.0,
                            "c_angle": 0.0,
                            "plane_origin": [round(afr.max_outer_diameter / 2.0, 2), 0.0, -26.0],
                            "depth": 10.0,
                            "peck_q": 3.0,
                            "retract_mode": "chip_breaking",
                        },
                    )
                )
            elif spec.extra_op_mode == "plunge_rough":
                s0.operations = [
                    OperationSpec(
                        id="sg_plunge_rough",
                        name="01 Adaptive Plunge Roughing",
                        kind=OperationKind.MILL_PLUNGE_ROUGH,
                        tool_id=em_id,
                        params={
                            "boundary": [(-26.0, -18.0), (26.0, -18.0), (26.0, 18.0), (-26.0, 18.0)],
                            "z_top": zt,
                            "z_bottom": round(zt - 10.0, 3),
                            "z_safe": round(zt + 14.0, 3),
                        },
                    )
                ]
            elif spec.extra_op_mode == "trochoidal_slot":
                s0.operations = [
                    OperationSpec(
                        id="sg_trochoidal_slot",
                        name="01 Trochoidal Slot Milling",
                        kind=OperationKind.MILL_TROCHOIDAL_SLOT,
                        tool_id=em_id,
                        params={
                            "path": [(-28.0, 0.0), (28.0, 0.0)],
                            "slot_width": 18.0,
                            "z_top": zt,
                            "z_bottom": round(zt - 6.0, 3),
                            "z_step": 6.0,
                            "z_safe": round(zt + 14.0, 3),
                        },
                    )
                ]
            elif spec.extra_op_mode == "pencil_3d":
                s0.operations = [
                    OperationSpec(
                        id="sg_3d_pencil",
                        name="01 3D Pencil Corner Finishing",
                        kind=OperationKind.MILL_3D_PENCIL,
                        tool_id=ball_id,
                        params={
                            "prev_tool_diameter": 12.0,
                            "z_safe": round(zt + 14.0, 3),
                            "sampling": 1.5,
                        },
                    )
                ]
            elif spec.extra_op_mode == "curved_engrave":
                s0.operations.append(
                    OperationSpec(
                        id="sg_curved_engrave",
                        name="Curved Cylinder C-Axis Wrap Engraving",
                        kind=OperationKind.MILL_CURVED_ENGRAVE,
                        tool_id=em_id,
                        params={
                            "mode": "c_axis_wrap",
                            "surface_type": "cylinder",
                            "text": "OC22",
                            "radius_start": round(afr.max_outer_diameter / 2.0, 3),
                            "z_start": -16.0,
                            "char_height_mm": 5.0,
                            "engrave_depth_mm": 0.25,
                        },
                    )
                )
            elif spec.extra_op_mode == "constant_scallop":
                s0.operations = [
                    OperationSpec(
                        id="sg_const_scallop",
                        name="01 3D Constant-Scallop Finishing",
                        kind=OperationKind.MILL_3D_CONSTANT_SCALLOP,
                        tool_id=ball_id,
                        params={
                            "scallop_height_mm": 0.12,
                            "pattern": "adaptive_raster",
                            "z_safe": round(zt + 14.0, 3),
                        },
                    )
                ]

        machine = get_machine_profile(spec.machine_key)
        post = get_postprocessor(spec.postprocessor)
        p_cfg = PostProcessorConfig(**spec.post_config) if spec.post_config else PostProcessorConfig()
        if optimize_feedrates:
            proj.feed_optimization = FeedOptimizerConfig(enabled=True)
        tps = calculate_project(proj, mesh=loaded.mesh)

        all_gcode_valid = True
        all_backplot_valid = True
        all_backplot_matched = True
        total_bp_arc_errors = 0
        max_bp_delta = 0.0
        all_tnrc_ok = True
        all_polar_ok = True
        all_hsm_ok = True
        all_tilted_ok = True
        all_coolant_ok = True
        all_retract_ok = True
        all_coll_free = True
        total_colls = 0
        detected_cycles: set[str] = set()
        reasons: list[str] = []

        for s in proj.setups:
            stp = tps[s.id]
            gcode = post.post_process(stp, machine, wcs_code=s.wcs.code, config=p_cfg)
            (cdir / f"{s.id}{post.file_extension}").write_text(gcode, encoding="utf-8")
            rep = verify_gcode(gcode, dialect=spec.postprocessor, machine=machine)
            detected_cycles.update(rep.cycles_detected)

            bp = backplot_gcode(gcode, dialect=spec.postprocessor, machine=machine, include_mesh=False)
            cmp_rep = compare_backplot_to_toolpath(bp, stp, machine)
            total_bp_arc_errors += cmp_rep.arc_errors
            max_bp_delta = max(
                max_bp_delta,
                cmp_rep.x_bounds_delta_mm,
                cmp_rep.y_bounds_delta_mm,
                cmp_rep.z_bounds_delta_mm,
                cmp_rep.trajectory_max_dev_mm,
            )
            if not bp.valid:
                all_backplot_valid = False
                reasons.append(f"{s.id}: Backplot invalid ({[i.code for i in bp.issues if i.severity == 'error']})")
            if not cmp_rep.passed:
                all_backplot_matched = False
                reasons.append(f"{s.id}: Backplot/CLData mismatch ({[i.code for i in cmp_rep.issues]})")

            if not rep.valid:
                all_gcode_valid = False
                reasons.append(f"{s.id}: G-code invalid ({[i.code for i in rep.issues if i.severity == 'error']})")
            if not rep.tnrc_balanced:
                all_tnrc_ok = False
                reasons.append(f"{s.id}: TNRC G41/G42 unbalanced")
            if not rep.polar_balanced:
                all_polar_ok = False
                reasons.append(f"{s.id}: Polar mode unbalanced")
            if not rep.hsm_balanced:
                all_hsm_ok = False
                reasons.append(f"{s.id}: HSM smoothing unbalanced")
            if not rep.tilted_plane_balanced:
                all_tilted_ok = False
                reasons.append(f"{s.id}: Tilted plane unbalanced")
            if not rep.coolant_balanced:
                all_coolant_ok = False
                reasons.append(f"{s.id}: Coolant M08 left open")
            if not rep.has_safe_retract:
                all_retract_ok = False
                reasons.append(f"{s.id}: Missing G28/G53/SUPA safe retract")

            sim = simulate_setup(
                s,
                stp,
                proj,
                machine,
                include_mesh=False,
                n_z=140,
                n_theta=48,
            )
            if not sim.collision_free:
                all_coll_free = False
                total_colls += len(sim.collisions)
                reasons.append(f"{s.id}: {len(sim.collisions)} sim/BVH collisions ({sim.collisions[0].code})")

        missing_cycles = [c for c in spec.expected_cycles if c not in detected_cycles]
        if missing_cycles:
            reasons.append(f"Missing expected cycles: {missing_cycles}")

        passed = (
            all_gcode_valid
            and all_backplot_valid
            and all_backplot_matched
            and all_tnrc_ok
            and all_polar_ok
            and all_hsm_ok
            and all_tilted_ok
            and all_coolant_ok
            and all_retract_ok
            and all_coll_free
            and not missing_cycles
        )
        results.append(
            SafetyGateCaseResult(
                case_id=spec.case_id,
                category=spec.category,
                machine_key=spec.machine_key,
                postprocessor=spec.postprocessor,
                passed=passed,
                setups_checked=len(proj.setups),
                gcode_valid=all_gcode_valid,
                backplot_valid=all_backplot_valid,
                backplot_matched=all_backplot_matched,
                backplot_arc_errors=total_bp_arc_errors,
                backplot_max_delta_mm=round(max_bp_delta, 4),
                tnrc_balanced=all_tnrc_ok,
                polar_balanced=all_polar_ok,
                hsm_balanced=all_hsm_ok,
                tilted_plane_balanced=all_tilted_ok,
                coolant_balanced=all_coolant_ok,
                has_safe_retract=all_retract_ok,
                collision_free=all_coll_free,
                collision_count=total_colls,
                cycles_detected=sorted(detected_cycles),
                missing_cycles=missing_cycles,
                elapsed_sec=round(time.perf_counter() - t0, 2),
                failure_reasons=reasons,
            )
        )

    passed_cnt = sum(1 for r in results if r.passed)
    report = SafetyGateReport(
        total_cases=len(results),
        passed_cases=passed_cnt,
        all_passed=(passed_cnt == len(results)),
        total_elapsed_sec=round(time.perf_counter() - t0_all, 2),
        cases=results,
    )

    (out / "safety_gate_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_lines = [
        f"# OpenCAM {report.total_cases}-Part Industrial Safety Gate Report",
        "",
        f"- **Result:** `{'PASS' if report.all_passed else 'FAIL'}` ({report.passed_cases}/{report.total_cases} parts)",
        f"- **Elapsed:** `{report.total_elapsed_sec:.2f} s`",
        "",
        "| # | Case ID | Category | Machine | Post | G-Code | Backplot | TNRC/HSM/Polar | Collisions | Cycles | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(results, start=1):
        bal = "OK" if (r.tnrc_balanced and r.hsm_balanced and r.polar_balanced and r.tilted_plane_balanced) else "FAIL"
        bp_str = f"PASS ({r.backplot_max_delta_mm:.2f}mm)" if (r.backplot_valid and r.backplot_matched) else "FAIL"
        md_lines.append(
            f"| {idx} | `{r.case_id}` | {r.category} | `{r.machine_key}` | `{r.postprocessor}` | "
            f"{'PASS' if r.gcode_valid else 'FAIL'} | {bp_str} | {bal} | {r.collision_count} | "
            f"{', '.join(r.cycles_detected[:5])} | **{'PASS' if r.passed else 'FAIL'}** |"
        )
    (out / "safety_gate_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report
