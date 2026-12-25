"""Unit tests for OpenCAM data models, OpenCASCADE STEP generator/loader, DXF loader, and AFR."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import pytest

from opencam.geometry import (
    FittingParams,
    FlangeParams,
    PocketPlateParams,
    ShaftParams,
    analyze_part,
    generate_fitting_step,
    generate_flange_step,
    generate_pocket_plate_step,
    generate_shaft_step,
    load_dxf_contours,
    load_part,
)
from opencam.models import (
    MachineKind,
    ProjectSpec,
    compute_cutting_conditions,
    default_mill_tool_library,
    default_turnmill_tool_library,
    get_machine_profile,
    list_machine_profiles,
)


def test_machine_profiles_and_tools() -> None:
    machines = list_machine_profiles()
    assert len(machines) >= 4
    haas = get_machine_profile("haas_sl30")
    assert haas.kind == MachineKind.MILL_TURN
    assert haas.supports_c_axis
    assert haas.supports_polar_interpolation

    fanuc = get_machine_profile("fanuc_0itf_turnmill")
    assert fanuc.default_postprocessor == "fanuc"

    siemens = get_machine_profile("sinumerik_840d_turnmill")
    assert siemens.default_postprocessor == "sinumerik"

    vf2 = get_machine_profile("haas_vf2_mill")
    assert vf2.kind == MachineKind.MILL_3AXIS
    assert not vf2.diameter_programming

    tm_tools = default_turnmill_tool_library()
    assert len(tm_tools) >= 8
    drill = tm_tools[0]
    assert drill.tip_height > 1.0

    cond = compute_cutting_conditions(tm_tools[2], material="steel_45", diameter_mm=36.0)
    assert cond.use_css
    assert cond.surface_speed_m_min == pytest.approx(210.0)
    assert cond.feed_per_rev == pytest.approx(0.22)

    mill_tools = default_mill_tool_library()
    assert len(mill_tools) >= 4


def test_project_schema_roundtrip(tmp_path: Path) -> None:
    proj = ProjectSpec(name="Test Project", machine_key="haas_sl30", postprocessor="haas")
    out = proj.save(tmp_path / "sample.ocam.json")
    loaded = ProjectSpec.load(out)
    assert loaded.name == "Test Project"
    assert loaded.machine_key == "haas_sl30"
    assert len(loaded.tools) == len(proj.tools)


def test_fitting_step_generation_and_afr(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fitting_m27.step", FittingParams())
    assert step_path.exists()
    assert step_path.stat().st_size > 10_000

    loaded = load_part(step_path)
    assert loaded.format == "step"
    assert loaded.shape is not None
    assert loaded.volume_mm3 > 10_000.0
    assert loaded.size[2] == pytest.approx(60.0, abs=0.2)

    analysis = analyze_part(loaded)
    assert analysis.is_rotational
    assert analysis.total_length == pytest.approx(60.0, abs=0.2)
    assert analysis.max_outer_diameter >= 36.5  # S32 circumscribed ~36.95
    assert analysis.recommended_stock_diameter == 40.0

    # Verify hex recognition (S32, width 9mm)
    assert len(analysis.hex_features) == 1
    hf = analysis.hex_features[0]
    assert hf.sides == 6
    assert hf.across_flats == pytest.approx(32.0, abs=0.2)
    assert hf.width == pytest.approx(9.0, abs=0.2)

    # Verify M27x1.5 thread recognition
    assert any(t.designation == "M27x1.5" for t in analysis.threads)

    # Verify relief groove and tail groove recognition
    assert len(analysis.grooves) >= 1
    assert any(abs(g.bottom_diameter - 24.8) < 0.3 for g in analysis.grooves)

    # Verify through bore D5 and counterbore D18 recognition
    hole_diams = sorted(h.diameter for h in analysis.holes if h.is_axial)
    assert any(abs(d - 5.0) < 0.2 for d in hole_diams)
    assert any(abs(d - 18.0) < 0.2 for d in hole_diams)
    assert len(analysis.outer_profile) >= 6


def test_shaft_flange_and_pocket_plate_step_generation(tmp_path: Path) -> None:
    shaft_p = generate_shaft_step(tmp_path / "shaft.step", ShaftParams())
    shaft_loaded = load_part(shaft_p)
    shaft_afr = analyze_part(shaft_loaded)
    assert shaft_afr.is_rotational
    assert shaft_afr.total_length == pytest.approx(90.0, abs=0.2)

    flange_p = generate_flange_step(tmp_path / "flange.step", FlangeParams())
    flange_loaded = load_part(flange_p)
    flange_afr = analyze_part(flange_loaded)
    assert flange_afr.max_outer_diameter == pytest.approx(90.0, abs=0.3)
    assert len(flange_afr.holes) >= 2  # center bore + bolt holes

    plate_p = generate_pocket_plate_step(tmp_path / "plate.step", PocketPlateParams())
    plate_loaded = load_part(plate_p)
    plate_afr = analyze_part(plate_loaded)
    assert not plate_afr.is_rotational
    assert plate_afr.recommended_stock_kind == "box"

    # Also test STL reload path via Trimesh
    stl_path = tmp_path / "plate.stl"
    plate_loaded.mesh.export(str(stl_path))
    stl_loaded = load_part(stl_path)
    assert stl_loaded.format == "stl"
    assert len(stl_loaded.mesh.faces) > 100


def test_dxf_contour_import(tmp_path: Path) -> None:
    dxf_path = tmp_path / "contour.dxf"
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_line((0, 0), (20, 0))
    msp.add_line((20, 0), (20, 10))
    msp.add_line((20, 10), (0, 10))
    msp.add_line((0, 10), (0, 0))
    msp.add_circle((10, 5), radius=3.0)
    doc.saveas(str(dxf_path))

    chains = load_dxf_contours(dxf_path)
    assert len(chains) == 2
    assert any(len(c) >= 5 for c in chains)
