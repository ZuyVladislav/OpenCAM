"""Tests for Milestone 37 PR2: Rust BVH 3+2 cutter/holder/trunnion safety filter."""

from __future__ import annotations

from pathlib import Path

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from opencam.cam.auto_process import auto_select_machine
from opencam.service import OpenCAMService


def _write_step(shape, path: Path) -> Path:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(str(path))
    return path


def test_3plus2_bvh_filter_eliminates_overhang_gouge_on_offcenter_part(tmp_path: Path) -> None:
    """Off-center concave block with an angled roof overhang must plan with 0 collisions and 0 gouge > 0.01 mm."""
    # Off-center box in first octant [0..45, 0..30, 0..30] with overhanging step
    base = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 45.0, 30.0, 12.0).Shape()
    tower = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 12.0), 18.0, 30.0, 18.0).Shape()
    fused = BRepAlgoAPI_Fuse(base, tower).Shape()
    # Cut a small recess under the tower corner
    slot = BRepPrimAPI_MakeBox(gp_Pnt(10.0, 8.0, 4.0), 12.0, 14.0, 8.0).Shape()
    part_shape = BRepAlgoAPI_Cut(fused, slot).Shape()

    step_path = _write_step(part_shape, tmp_path / "offcenter_step.step")
    svc = OpenCAMService(workspace_dir=tmp_path / "ws")
    imp = svc.import_part(str(step_path))
    mk = auto_select_machine(svc._parts[imp.part_id].analysis)

    # Force 5-axis trunnion to exercise 3+2 safety filter directly
    plan = svc.plan_operations(imp.part_id, machine_key="dmu50_5axis", postprocessor="sinumerik")
    assert mk in {"haas_vf2_mill", "dmu50_5axis"}
    svc.generate_toolpath(plan.project_id)
    sim = svc.simulate(plan.project_id, include_mesh=False)
    for sr in sim.setups:
        assert len(sr.collisions) == 0, sr.collisions
        assert float(sr.max_gouge_mm or 0.0) <= 0.01
