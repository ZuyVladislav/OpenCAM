"""Milestone 26 PR 1 tests: large-envelope gantry machines and bbox-aware auto machine selection."""

from __future__ import annotations

from pathlib import Path

from opencam.cam.auto_process import auto_select_machine, build_auto_project
from opencam.geometry.analyzer import DetectedTiltedPlane, PartAnalysis
from opencam.models.machine_library import (
    export_machine_enclosure_step,
    export_machine_library_yaml,
    get_industrial_machine_library,
)
from opencam.models.machines import MachineKind, get_machine_profile, list_machine_profiles


def _make_analysis(
    name: str,
    *,
    is_rotational: bool,
    od: float,
    length: float,
    tilted: bool = False,
) -> PartAnalysis:
    tp = (
        [
            DetectedTiltedPlane(
                origin=(0.0, 0.0, length * 0.5),
                normal=(0.0, 0.5, 0.866025),
                tilt_angle_deg=30.0,
                c_angle_deg=90.0,
                width=40.0,
                length=40.0,
                area=1600.0,
                contour_2d=[[-20.0, -20.0], [20.0, -20.0], [20.0, 20.0], [-20.0, 20.0]],
            )
        ]
        if tilted
        else []
    )
    return PartAnalysis(
        part_name=name,
        is_rotational=is_rotational,
        max_outer_diameter=od,
        total_length=length,
        min_z=0.0,
        max_z=length,
        volume_mm3=1000.0,
        estimated_mass_kg_steel=0.008,
        recommended_stock_diameter=od + 4.0,
        tilted_planes=tp,
    )


def test_large_gantry_profiles_and_library_exports(tmp_path: Path) -> None:
    dmu200 = get_machine_profile("dmu200_5axis")
    assert dmu200.kind == MachineKind.MILL_5AXIS
    assert dmu200.supports_5axis_rtcp is True
    assert dmu200.axis_limits.x_max - dmu200.axis_limits.x_min >= 2000.0
    assert dmu200.axis_limits.y_max - dmu200.axis_limits.y_min >= 1800.0
    assert dmu200.axis_limits.z_max - dmu200.axis_limits.z_min >= 2000.0

    mcr = get_machine_profile("okuma_mcr_gantry")
    assert mcr.kind == MachineKind.MILL_3AXIS
    assert mcr.axis_limits.x_max - mcr.axis_limits.x_min >= 2500.0
    assert mcr.axis_limits.y_max - mcr.axis_limits.y_min >= 1800.0

    keys = {m.key for m in list_machine_profiles()}
    assert {"dmu200_5axis", "okuma_mcr_gantry"}.issubset(keys)

    lib = get_industrial_machine_library()
    assert {"dmg_dmu_200_gantry_5axis", "okuma_mcr_gantry_3axis"}.issubset(lib.keys())

    yaml_files = export_machine_library_yaml(tmp_path / "yaml")
    assert (tmp_path / "yaml" / "dmg_dmu_200_gantry_5axis.yaml").exists()
    assert (tmp_path / "yaml" / "okuma_mcr_gantry_3axis.yaml").exists()
    assert len(yaml_files) == len(lib)

    step_fp = export_machine_enclosure_step("dmg_dmu_200_gantry_5axis", tmp_path / "dmu200.step")
    assert step_fp.exists() and step_fp.stat().st_size > 500


def test_auto_select_machine_by_bbox() -> None:
    # Rotational parts
    assert auto_select_machine(_make_analysis("small_bolt", is_rotational=True, od=24.0, length=60.0)) == "haas_sl30"
    assert auto_select_machine(_make_analysis("med_drum", is_rotational=True, od=310.0, length=400.0)) == "mazak_integrex_i200"
    assert auto_select_machine(_make_analysis("giant_ring", is_rotational=True, od=620.0, length=180.0)) == "dmu200_5axis"

    # 3+2 / 5-axis parts
    assert auto_select_machine(_make_analysis("tiny_5x", is_rotational=False, od=70.0, length=30.0, tilted=True)) == "dmu50_5axis"
    assert auto_select_machine(_make_analysis("med_5x", is_rotational=False, od=143.7, length=31.0, tilted=True)) == "haas_umc750_5axis"
    assert auto_select_machine(_make_analysis("large_frame", is_rotational=False, od=448.0, length=20.0, tilted=True)) == "dmu200_5axis"
    assert auto_select_machine(_make_analysis("huge_nist", is_rotational=False, od=1589.5, length=162.0, tilted=True)) == "okuma_mcr_5axis"

    # 3-axis parts
    assert auto_select_machine(_make_analysis("small_plate", is_rotational=False, od=160.0, length=25.0)) == "haas_vf2_mill"
    assert auto_select_machine(_make_analysis("large_plate", is_rotational=False, od=900.0, length=45.0)) == "okuma_mcr_gantry"


def test_build_auto_project_accepts_auto_machine_key() -> None:
    large = _make_analysis("nist_like_frame", is_rotational=False, od=882.6, length=150.0, tilted=True)
    proj = build_auto_project(large, machine_key="auto")
    assert proj.machine_key == "dmu200_5axis"
    assert len(proj.setups) == 1
    assert len(proj.setups[0].operations) >= 2
