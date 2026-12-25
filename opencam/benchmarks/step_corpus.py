"""20-Part Parametric OpenCASCADE STEP Benchmark Corpus.

Covers turning, C/Y-axis mill-turn, 3-axis 2.5D/3D HSM/Rest milling, 3+2 / 5-axis indexed
machining, and drilling/tapping/grooving across HAAS, Fanuc, and Sinumerik postprocessors.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.cam import build_auto_project, calculate_project
from opencam.geometry import (
    BushingParams,
    CrossDrilledHubParams,
    DeepPocketHousingParams,
    EccentricCamParams,
    FittingParams,
    FlangeParams,
    GroovedPulleyParams,
    ImpellerConeParams,
    MultiFacePrismParams,
    PartAnalysis,
    PocketPlateParams,
    SculptedMoldParams,
    ShaftParams,
    SlottedManifoldParams,
    TaperSpindleParams,
    ThreadedNutParams,
    TiltedBlockParams,
    analyze_part,
    generate_bushing_step,
    generate_cross_drilled_hub_step,
    generate_deep_pocket_housing_step,
    generate_eccentric_cam_step,
    generate_fitting_step,
    generate_flange_step,
    generate_grooved_pulley_step,
    generate_impeller_cone_step,
    generate_multi_face_prism_step,
    generate_pocket_plate_step,
    generate_sculpted_mold_step,
    generate_shaft_step,
    generate_slotted_manifold_step,
    generate_taper_spindle_step,
    generate_threaded_nut_step,
    generate_tilted_block_step,
    load_part,
)
from opencam.models.machines import get_machine_profile
from opencam.models.project import OperationKind, OperationSpec
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import simulate_setup


class StepCorpusCaseSpec(BaseModel):
    case_id: str
    category: str  # turning | millturn | mill_3axis | mill_5axis | drill_tap_groove
    family: str
    machine_key: str
    postprocessor: str
    part_params: dict[str, Any] = Field(default_factory=dict)
    hex_bar_stock: bool = False
    use_g71: bool = False
    use_g76: bool = False
    use_tnrc: bool = False
    add_hsm_rest: bool = False
    add_tap: bool = False
    expected_features: list[str] = Field(default_factory=list)


class StepCorpusCaseResult(BaseModel):
    case_id: str
    category: str
    family: str
    machine_key: str
    postprocessor: str
    passed: bool
    volume_mm3: float
    bbox_size: tuple[float, float, float]
    features_found: list[str] = Field(default_factory=list)
    missing_features: list[str] = Field(default_factory=list)
    gcode_valid: bool
    collision_free: bool
    collision_count: int
    cycles_detected: list[str] = Field(default_factory=list)
    elapsed_sec: float = 0.0
    failure_reasons: list[str] = Field(default_factory=list)


class StepCorpusReport(BaseModel):
    total_cases: int
    passed_cases: int
    all_passed: bool
    total_elapsed_sec: float
    cases: list[StepCorpusCaseResult] = Field(default_factory=list)


def default_20_step_corpus() -> list[StepCorpusCaseSpec]:
    """Return 20 diverse parametric OpenCASCADE STEP benchmark cases across all CAM categories."""
    return [
        # ---- Turning (4 cases) ----
        StepCorpusCaseSpec(
            case_id="SC01_shaft_stepped_d36",
            category="turning",
            family="shaft",
            machine_key="haas_sl30",
            postprocessor="haas",
            expected_features=["rotational", "cylinders", "grooves"],
        ),
        StepCorpusCaseSpec(
            case_id="SC02_bushing_stepped_d42",
            category="turning",
            family="bushing",
            machine_key="fanuc_0itf_turnmill",
            postprocessor="fanuc",
            expected_features=["rotational", "cylinders", "holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC03_grooved_pulley_d72",
            category="turning",
            family="grooved_pulley",
            machine_key="haas_sl30",
            postprocessor="haas",
            expected_features=["rotational", "cylinders", "holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC04_taper_spindle_fillets",
            category="turning",
            family="taper_spindle",
            machine_key="sinumerik_840d_turnmill",
            postprocessor="sinumerik",
            expected_features=["rotational", "cylinders", "cones", "fillets", "profile_arcs"],
        ),
        # ---- C/Y-Axis Mill-Turn (5 cases) ----
        StepCorpusCaseSpec(
            case_id="SC05_fitting_m27_round_bar",
            category="millturn",
            family="fitting",
            machine_key="haas_sl30",
            postprocessor="haas",
            expected_features=["rotational", "hex", "threads", "grooves", "holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC06_fitting_m24_hex_bar",
            category="millturn",
            family="fitting",
            machine_key="fanuc_0itf_turnmill",
            postprocessor="fanuc",
            part_params={"thread_diameter": 24.0, "groove_diameter": 21.8, "hex_across_flats": 30.0},
            hex_bar_stock=True,
            expected_features=["rotational", "hex", "threads", "grooves", "holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC07_cross_drilled_hub",
            category="millturn",
            family="cross_drilled_hub",
            machine_key="haas_sl30",
            postprocessor="haas",
            expected_features=["rotational", "cylinders", "holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC08_threaded_nut_hex",
            category="millturn",
            family="threaded_nut",
            machine_key="sinumerik_840d_turnmill",
            postprocessor="sinumerik",
            expected_features=["rotational", "hex", "holes", "internal_chamfers"],
        ),
        StepCorpusCaseSpec(
            case_id="SC09_eccentric_cam_engraved",
            category="millturn",
            family="eccentric_cam",
            machine_key="haas_sl30",
            postprocessor="haas",
            expected_features=["cylinders", "holes", "engravings"],
        ),
        # ---- 3-Axis 2.5D/3D + HSM/Rest (6 cases) ----
        StepCorpusCaseSpec(
            case_id="SC10_pocket_plate_island",
            category="mill_3axis",
            family="pocket_plate",
            machine_key="haas_vf2_mill",
            postprocessor="haas",
            expected_features=["holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC11_deep_pocket_housing",
            category="mill_3axis",
            family="deep_pocket_housing",
            machine_key="haas_vf2_mill",
            postprocessor="haas",
            add_hsm_rest=True,
            expected_features=["holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC12_sculpted_mold_cavity",
            category="mill_3axis",
            family="sculpted_mold",
            machine_key="haas_vf2_mill",
            postprocessor="fanuc",
            expected_features=[],
        ),
        StepCorpusCaseSpec(
            case_id="SC13_slotted_manifold",
            category="mill_3axis",
            family="slotted_manifold",
            machine_key="haas_vf2_mill",
            postprocessor="sinumerik",
            expected_features=["holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC14_flange_6bolt_d90",
            category="mill_3axis",
            family="flange",
            machine_key="haas_vf2_mill",
            postprocessor="haas",
            expected_features=["cylinders", "holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC15_flange_8bolt_d110",
            category="mill_3axis",
            family="flange",
            machine_key="haas_vf2_mill",
            postprocessor="fanuc",
            part_params={"outer_diameter": 110.0, "boss_diameter": 56.0, "bolt_circle_d": 86.0, "bolt_count": 8},
            expected_features=["cylinders", "holes"],
        ),
        # ---- 3+2 Indexed / 5-Axis (3 cases) ----
        StepCorpusCaseSpec(
            case_id="SC16_tilted_block_30deg",
            category="mill_5axis",
            family="tilted_block",
            machine_key="dmu50_5axis",
            postprocessor="sinumerik",
            expected_features=["holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC17_multi_face_prism_3plus2",
            category="mill_5axis",
            family="multi_face_prism",
            machine_key="haas_umc750_5axis",
            postprocessor="haas",
            expected_features=["holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC18_impeller_cone_swarf",
            category="mill_5axis",
            family="impeller_cone",
            machine_key="haas_umc750_5axis",
            postprocessor="fanuc",
            expected_features=["cones", "holes"],
        ),
        # ---- Drilling / Tapping / Grooving (2 cases) ----
        StepCorpusCaseSpec(
            case_id="SC19_fitting_g71_g76_tnrc",
            category="drill_tap_groove",
            family="fitting",
            machine_key="haas_sl30",
            postprocessor="haas",
            use_g71=True,
            use_g76=True,
            use_tnrc=True,
            expected_features=["rotational", "hex", "threads", "grooves", "holes"],
        ),
        StepCorpusCaseSpec(
            case_id="SC20_bushing_tap_cycle83_cycle84",
            category="drill_tap_groove",
            family="bushing",
            machine_key="sinumerik_840d_turnmill",
            postprocessor="sinumerik",
            add_tap=True,
            expected_features=["rotational", "cylinders", "holes"],
        ),
    ]


def _generate_corpus_step(spec: StepCorpusCaseSpec, out_path: Path) -> Path:
    fam = spec.family
    kw = spec.part_params
    if fam == "shaft":
        return generate_shaft_step(out_path, ShaftParams(**kw))
    if fam == "bushing":
        return generate_bushing_step(out_path, BushingParams(**kw))
    if fam == "grooved_pulley":
        return generate_grooved_pulley_step(out_path, GroovedPulleyParams(**kw))
    if fam == "taper_spindle":
        return generate_taper_spindle_step(out_path, TaperSpindleParams(**kw))
    if fam == "fitting":
        return generate_fitting_step(out_path, FittingParams(**kw))
    if fam == "cross_drilled_hub":
        return generate_cross_drilled_hub_step(out_path, CrossDrilledHubParams(**kw))
    if fam == "threaded_nut":
        return generate_threaded_nut_step(out_path, ThreadedNutParams(**kw))
    if fam == "eccentric_cam":
        return generate_eccentric_cam_step(out_path, EccentricCamParams(**kw))
    if fam == "pocket_plate":
        return generate_pocket_plate_step(out_path, PocketPlateParams(**kw))
    if fam == "deep_pocket_housing":
        return generate_deep_pocket_housing_step(out_path, DeepPocketHousingParams(**kw))
    if fam == "sculpted_mold":
        return generate_sculpted_mold_step(out_path, SculptedMoldParams(**kw))
    if fam == "slotted_manifold":
        return generate_slotted_manifold_step(out_path, SlottedManifoldParams(**kw))
    if fam == "flange":
        return generate_flange_step(out_path, FlangeParams(**kw))
    if fam == "tilted_block":
        return generate_tilted_block_step(out_path, TiltedBlockParams(**kw))
    if fam == "multi_face_prism":
        return generate_multi_face_prism_step(out_path, MultiFacePrismParams(**kw))
    if fam == "impeller_cone":
        return generate_impeller_cone_step(out_path, ImpellerConeParams(**kw))
    raise ValueError(f"Unsupported STEP corpus family '{fam}'")


def _collect_features(afr: PartAnalysis) -> list[str]:
    found: list[str] = []
    if afr.is_rotational:
        found.append("rotational")
    if afr.cylinders:
        found.append("cylinders")
    if afr.cones:
        found.append("cones")
    if afr.fillets:
        found.append("fillets")
    if afr.grooves:
        found.append("grooves")
    if afr.threads:
        found.append("threads")
    if afr.hex_features:
        found.append("hex")
    if afr.holes:
        found.append("holes")
    if any(c.is_internal for c in afr.chamfers):
        found.append("internal_chamfers")
    if afr.engravings:
        found.append("engravings")
    if any(p.arc in {"cw", "ccw"} and p.arc_r for p in afr.outer_profile):
        found.append("profile_arcs")
    return found


def run_step_corpus_benchmark(
    out_dir: str | Path,
    cases: Optional[list[StepCorpusCaseSpec]] = None,
) -> StepCorpusReport:
    """Generate and execute end-to-end AFR -> CAM -> Sim -> Post -> Verify across the 20-part STEP corpus."""
    t0_all = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = cases or default_20_step_corpus()

    results: list[StepCorpusCaseResult] = []
    for idx, spec in enumerate(specs, start=1):
        t0 = time.perf_counter()
        cdir = out / spec.case_id
        cdir.mkdir(parents=True, exist_ok=True)
        step_path = _generate_corpus_step(spec, cdir / f"{spec.case_id}.step")
        loaded = load_part(step_path)
        afr = analyze_part(loaded)
        features_found = _collect_features(afr)
        missing_features = [f for f in spec.expected_features if f not in features_found]

        proj = build_auto_project(
            afr,
            part_file=str(step_path),
            machine_key=spec.machine_key,
            postprocessor=spec.postprocessor,
            hex_bar_stock=spec.hex_bar_stock,
            use_g71=spec.use_g71,
            use_g76=spec.use_g76,
            use_tnrc=spec.use_tnrc,
            program_base=5000 + idx * 10,
        )

        if spec.add_hsm_rest and proj.setups:
            s0 = proj.setups[0]
            zt = round(afr.max_z, 3)
            s0.operations = [
                OperationSpec(
                    id="sc_hsm_pocket",
                    name="01 HSM Adaptive Pocket",
                    kind=OperationKind.MILL_HSM_ADAPTIVE,
                    tool_id="M02_ENDMILL_12",
                    params={
                        "boundary": [(-36.0, -27.0), (36.0, -27.0), (36.0, 27.0), (-36.0, 27.0)],
                        "z_top": zt,
                        "z_bottom": round(zt - 8.0, 3),
                        "z_step": 4.0,
                        "z_safe": round(zt + 14.0, 3),
                        "fit_arcs": True,
                    },
                ),
                OperationSpec(
                    id="sc_rest_pocket",
                    name="02 Geometric Rest Machining",
                    kind=OperationKind.MILL_REST_MACHINING,
                    tool_id="M03_BALL_6",
                    params={
                        "boundary": [(-36.0, -27.0), (36.0, -27.0), (36.0, 27.0), (-36.0, 27.0)],
                        "prev_tool_diameter": 12.0,
                        "z_top": zt,
                        "z_bottom": round(zt - 8.0, 3),
                        "z_step": 4.0,
                        "z_safe": round(zt + 14.0, 3),
                        "fit_arcs": True,
                    },
                ),
            ]

        if spec.add_tap and proj.setups:
            s0 = proj.setups[0]
            drill_id = next((t.id for t in proj.tools if t.category.value == "drill"), proj.tools[0].id)
            s0.operations.append(
                OperationSpec(
                    id="sc_rigid_tap",
                    name="Rigid Tapping M8x1.25",
                    kind=OperationKind.LATHE_TAP,
                    tool_id=drill_id,
                    params={"diameter": 8.0, "pitch": 1.25, "z_start": 2.0, "z_bottom": -12.0, "rpm": 450},
                )
            )

        machine = get_machine_profile(spec.machine_key)
        post = get_postprocessor(spec.postprocessor)
        tps = calculate_project(proj, mesh=loaded.mesh)

        reasons: list[str] = []
        if loaded.volume_mm3 <= 0.0:
            reasons.append("Non-positive B-Rep volume")
        if missing_features:
            reasons.append(f"Missing AFR features: {missing_features}")

        gcode_valid = True
        collision_free = True
        collision_count = 0
        cycles: set[str] = set()

        for s in proj.setups:
            stp = tps[s.id]
            nc = post.post_process(stp, machine, wcs_code=s.wcs.code)
            rep = verify_gcode(nc, dialect=spec.postprocessor, machine=machine)
            cycles.update(rep.cycles_detected)
            if not rep.valid:
                gcode_valid = False
                reasons.append(f"{s.id}: invalid G-code {[i.code for i in rep.issues if i.severity == 'error']}")
            sim = simulate_setup(s, stp, proj, machine, include_mesh=False, n_z=100, n_theta=36)
            if not sim.collision_free:
                collision_free = False
                collision_count += len(sim.collisions)
                reasons.append(f"{s.id}: {len(sim.collisions)} collisions ({sim.collisions[0].code})")

        passed = loaded.volume_mm3 > 0.0 and not missing_features and gcode_valid and collision_free
        sx, sy, sz = loaded.size
        results.append(
            StepCorpusCaseResult(
                case_id=spec.case_id,
                category=spec.category,
                family=spec.family,
                machine_key=spec.machine_key,
                postprocessor=spec.postprocessor,
                passed=passed,
                volume_mm3=round(loaded.volume_mm3, 2),
                bbox_size=(round(float(sx), 3), round(float(sy), 3), round(float(sz), 3)),
                features_found=features_found,
                missing_features=missing_features,
                gcode_valid=gcode_valid,
                collision_free=collision_free,
                collision_count=collision_count,
                cycles_detected=sorted(cycles),
                elapsed_sec=round(time.perf_counter() - t0, 2),
                failure_reasons=reasons,
            )
        )

    passed_cnt = sum(1 for r in results if r.passed)
    report = StepCorpusReport(
        total_cases=len(results),
        passed_cases=passed_cnt,
        all_passed=(passed_cnt == len(results)),
        total_elapsed_sec=round(time.perf_counter() - t0_all, 2),
        cases=results,
    )
    (out / "step_corpus_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
