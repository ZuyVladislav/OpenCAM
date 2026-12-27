"""Milestone 22: GOST material database, auto cutting-regime derating & rapid G00/cycle optimization."""

from __future__ import annotations

from opencam.cam import optimize_drill_order_tsp, optimize_setup_path
from opencam.cam.path_optimizer import compress_redundant_rapids
from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.models.machines import get_machine_profile
from opencam.models.materials import get_material
from opencam.models.tools import (
    ToolCategory,
    ToolSpec,
    compute_cutting_conditions,
    recommend_safe_cutting_conditions,
)


def test_gost_materials_6_grades_cutting_regimes_and_power_torque_derating() -> None:
    grades = [
        ("steel_45", "Сталь 45"),
        ("steel_40x", "40Х"),
        ("stainless_12x18h10t", "12Х18Н10Т"),
        ("aluminum_d16t", "Д16Т"),
        ("titanium_vt6", "ВТ6"),
        ("cast_iron_sch20", "СЧ20"),
    ]
    endmill = ToolSpec(
        id="t_em12",
        number=1,
        offset=1,
        name="EndMill D12",
        category=ToolCategory.ENDMILL,
        live_tool=True,
        diameter=12.0,
        flutes=4,
        default_vc=180.0,
        default_feed=0.08,
    )
    speeds: dict[str, float] = {}
    for key, marker in grades:
        mat = get_material(key)
        assert marker in mat.gost_grade
        cc = recommend_safe_cutting_conditions(
            endmill,
            material=key,
            max_rpm=8000,
            ap_mm=4.0,
            ae_mm=6.0,
            spindle_power_kw=15.0,
            spindle_torque_limit_nm=95.0,
            target_util_pct=82.0,
        )
        assert cc.surface_speed_m_min > 0.0
        assert cc.rpm > 0
        assert cc.feed_per_min > 0.0
        assert cc.fz_mm_tooth > 0.0
        assert cc.recommended_ap_mm is not None and cc.recommended_ap_mm > 0.0
        assert cc.power_utilization_pct <= 85.0
        assert not cc.spindle_overload
        assert not cc.torque_overload
        speeds[key] = cc.surface_speed_m_min

    # Physical sanity ordering: D16T > Steel 45 > 40X > 12X18H10T > VT6
    assert speeds["aluminum_d16t"] > speeds["steel_45"] > speeds["steel_40x"]
    assert speeds["steel_40x"] > speeds["stainless_12x18h10t"] > speeds["titanium_vt6"]

    # Force heavy cut on 40X with tight spindle power/torque limit -> must detect overload and derate safely
    heavy_raw = compute_cutting_conditions(
        endmill,
        material="steel_40x",
        max_rpm=8000,
        ap_mm=18.0,
        ae_mm=10.0,
        spindle_power_kw=3.0,
        spindle_torque_limit_nm=18.0,
    )
    assert heavy_raw.spindle_overload or heavy_raw.torque_overload
    heavy_safe = recommend_safe_cutting_conditions(
        endmill,
        material="steel_40x",
        max_rpm=8000,
        ap_mm=18.0,
        ae_mm=10.0,
        spindle_power_kw=3.0,
        spindle_torque_limit_nm=18.0,
        target_util_pct=80.0,
    )
    assert heavy_safe.derated is True
    assert heavy_safe.recommended_ap_mm < 18.0
    assert heavy_safe.power_utilization_pct <= 82.0


def test_g00_rapid_compression_and_tsp_cycle_reduction() -> None:
    # 1. Redundant rapid G00 moves compress cleanly
    raw_blocks = [
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=50.0),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=50.0),  # duplicate
        ToolpathBlock(motion=MotionType.RAPID, x=40.0, y=0.0, z=50.0),  # mergeable
        ToolpathBlock(motion=MotionType.RAPID, x=40.0, y=60.0, z=50.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=60.0, z=0.0, feed=600.0),
    ]
    comp, merged = compress_redundant_rapids(raw_blocks)
    assert merged >= 1
    assert len(comp) < len(raw_blocks)

    # 2. TSP drilling order reduces travel distance vs zigzag unoptimized input
    holes = [(0.0, 0.0), (100.0, 80.0), (5.0, 2.0), (98.0, 78.0), (10.0, 5.0), (95.0, 75.0)]
    order = optimize_drill_order_tsp(holes, start_xy=(0.0, 0.0), two_opt=True)
    assert sorted(order) == list(range(len(holes)))

    def _dist(seq: list[int]) -> float:
        d = 0.0
        for i in range(len(seq) - 1):
            a, b = holes[seq[i]], holes[seq[i + 1]]
            d += ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        return d

    assert _dist(order) < _dist(list(range(len(holes)))) * 0.5

    # 3. End-to-end optimize_setup_path shrinks rapid length
    stp = SetupToolpath(
        setup_id="setup_1",
        setup_name="TSP Opt",
        program_number=9220,
        operations=[
            OperationToolpath(
                operation_id="op1",
                operation_name="Rapid Test",
                operation_kind="mill_2d_contour",
                tool_id="t1",
                tool_number=1,
                tool_offset=1,
                blocks=raw_blocks,
            )
        ],
    )
    opt_stp, stats = optimize_setup_path(stp, machine=get_machine_profile("haas_vf2_mill"))
    assert stats.rapids_merged >= 1
    assert len(opt_stp.operations[0].blocks) < len(raw_blocks)
