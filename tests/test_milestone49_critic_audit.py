"""Milestone 49 (PR 1) tests: Independent Critic Cross-Audit for v0.8.17.

Verifies security, DoS resilience, and geometric accuracy edge cases across:
- CAD 2D parametric expression evaluator (`eval_param_expr`): exponent bombs, modulo-by-zero,
  complex roots of negative numbers, NaN/Inf, AST complexity limits, zero `eval()`.
- Fanuc Macro B preprocessor (`expand_macro_b`): exponential recursive `M98 P.. L..` bomb prevention,
  indirect variable addressing `#[#100] = ...`, canonical Fanuc 2-arg `ATAN[y]/[x]`, `IF..THEN` errors.
- G-code-driven 9-controller simulator (`simulate_gcode_kinematic`): full 360-deg `G02/G03 I.. J..`
  circular interpolation (without X/Y words), 180-deg island-preserving arc removal in Rust `TriDexelStock`,
  `G18` XZ turning-plane arcs, and `G41/G42` corner miter bisector compensation.
- Probing & 2D True-Shape Nesting G-code injection guards (`wcs_code` & comment sanitization).
"""

from __future__ import annotations

import json
import time

import pytest
from pydantic import ValidationError

from opencam.cad.sketch import eval_param_expr
from opencam.cam.probing import ProbingOperationSpec, ProbingProgramSpec, generate_probing_program
from opencam.cam.true_shape_nesting import (
    TrueShapeNestingSpec,
    TrueShapePartInput,
    run_true_shape_nesting,
)
from opencam.simulation.gcode_simulator import (
    GCodeSimSpec,
    expand_macro_b,
    simulate_gcode_kinematic,
)


class TestCadSketchExpressionSecurity:
    """Ensure `eval_param_expr` blocks DoS power bombs, complex numbers, % 0, and code injection."""

    @pytest.mark.parametrize(
        "malicious_expr",
        [
            "9**9**9",
            "10.0**1000",
            "2**64",
            "(-4.0)**0.5",
            "10 % 0",
            "10 / 0",
            "sqrt(-9)",
            "nan",
            "inf",
            "__import__('os').system('echo pwn')",
            "[x for x in range(10)]",
            "1 + " * 80 + "1",
        ],
    )
    def test_malicious_or_overflow_expressions_raise_clean_value_error(self, malicious_expr: str) -> None:
        t0 = time.perf_counter()
        with pytest.raises(ValueError):
            eval_param_expr(malicious_expr, {"W": 50.0})
        # Must reject instantaneously (< 50 ms), never hanging CPU
        assert (time.perf_counter() - t0) < 0.1

    def test_valid_engineering_expressions_still_work(self) -> None:
        params = {"W": 80.0, "H": 60.0, "R": 5.0}
        assert eval_param_expr("W / 2 - R", params) == pytest.approx(35.0)
        assert eval_param_expr("sqrt(3**2 + 4**2)", params) == pytest.approx(5.0)
        assert eval_param_expr("round(W % 30, 2)", params) == pytest.approx(20.0)


class TestMacroBSecurityAndCanonicalSyntax:
    """Verify global step cap against exponential M98 recursion, #[expr] indirection, and ATAN[y]/[x]."""

    def test_exponential_m98_subprogram_bomb_is_stopped_instantly(self) -> None:
        nc = """
O1000
M98 P1001 L100
M30

O1001
M98 P1002 L100
M99

O1002
M98 P1003 L100
M99

O1003
#100 = [#100 + 1]
M99
"""
        t0 = time.perf_counter()
        res = expand_macro_b(nc, max_expanded_blocks=300)
        elapsed = time.perf_counter() - t0
        assert not res.valid
        assert elapsed < 0.25
        assert any("limit" in e.lower() for e in res.errors)

    def test_indirect_variable_addressing_and_canonical_fanuc_atan(self) -> None:
        nc = """
O1050
#100 = 510
#[#100] = 25.0
#[#100 + 1] = 25.0
#512 = ATAN[#[511]]/[#[510]]
#513 = ATAN[-10.0]/[-10.0]
G90 G17 G54
G01 X#[#100] Y#[#100 + 1] F400.0
M30
"""
        res = expand_macro_b(nc)
        assert res.valid, res.errors
        assert res.variables["#510"] == pytest.approx(25.0)
        assert res.variables["#511"] == pytest.approx(25.0)
        assert res.variables["#512"] == pytest.approx(45.0)
        assert res.variables["#513"] == pytest.approx(-135.0)
        assert any("X25.0000" in ln and "Y25.0000" in ln for ln in res.expanded_lines)


class TestArcInterpolationAndCutterCompMiter:
    """Verify full 360° G02/G03 circles, island preservation in Tri-Dexel, G18 arcs, and G41 corner miter."""

    def test_full_360_circle_without_xy_carves_ring_and_preserves_center_boss(self) -> None:
        # Start at (12, 0, -4), cut full 360-deg circle around (0, 0) via `G02 I-12.0 J0.0` (no X/Y words!)
        # Tool D=6 (R=3) cuts annular ring R in [9..15], leaving central boss at (0,0) untouched!
        nc = """
%
O6010
G90 G17 G54
G00 X12.0 Y0.0 Z10.0
G01 Z-4.0 F300.0
G02 I-12.0 J0.0 F600.0
G01 Z2.0 F900.0
G00 Z10.0
M30
%
"""
        sim = simulate_gcode_kinematic(
            GCodeSimSpec(
                gcode=nc,
                dialect="fanuc",
                tool_diameter_mm=6.0,
                stock_box=(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0),
                run_tri_dexel=True,
                tri_dexel_resolution=(40, 40, 20),
            )
        )
        assert sim.valid, (sim.issues, sim.collisions)
        assert sim.arcs_count == 1
        # Full circle circumference = 2*pi*12 = 75.4 mm at F600 => > 7.5 seconds!
        assert sim.frame_count >= 30
        assert sim.estimated_time_sec >= 7.0
        assert sim.tri_dexel_summary is not None
        assert sim.tri_dexel_summary["removal_percent"] > 3.0

        # Verify directly on Rust TriDexelStock that center island (0, 0, -2) was NOT sliced by a chord
        import opencam_sim as rs

        td = rs.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 44, 44, 20)
        for i in range(1, len(sim.frames)):
            f0, f1 = sim.frames[i - 1], sim.frames[i]
            td.apply_5axis_sweep(
                [f0.x, f0.y, f0.z],
                [f1.x, f1.y, f1.z],
                list(f0.tool_axis),
                list(f1.tool_axis),
                3.0,
                20.0,
                False,
                f1.motion == "rapid",
                "ring",
                i,
            )
        assert td.is_point_inside(0.0, 0.0, -2.0) is True, "Central boss at (0,0) must remain solid!"
        assert td.is_point_inside(0.0, 12.0, -2.0) is False, "Top of R=12 ring at (0,12) must be cut away!"
        assert td.is_point_inside(-12.0, 0.0, -2.0) is False, "Left of R=12 ring at (-12,0) must be cut away!"
        assert json.loads(td.collisions_json()) == []

    def test_g41_corner_miter_bisector_shifts_both_x_and_y_at_90_deg_corner(self) -> None:
        # Outside climb contour around square: move +X to (20, 0), then -Y to (20, -20) under G41 (R=5):
        # Incoming normal = (0, +1), outgoing normal = (+1, 0) -> 90° outer corner miter = (+5, +5) => (25, +5)!
        nc = """
O6020
G90 G17 G54
G00 X0.0 Y0.0 Z5.0
G01 Z-2.0 F200.0
G41 D1 G01 X20.0 Y0.0 F400.0
G01 X20.0 Y-20.0
G40 G01 X0.0 Y-20.0
M30
"""
        sim = simulate_gcode_kinematic(
            GCodeSimSpec(gcode=nc, dialect="fanuc", tool_diameter_mm=10.0, run_tri_dexel=False)
        )
        assert sim.valid, sim.issues
        corner_fr = next(f for f in sim.frames if f.comp_mode == "G41" and f.y > 0.0)
        assert corner_fr.x == pytest.approx(25.0, abs=0.05)
        assert corner_fr.y == pytest.approx(5.0, abs=0.05)


class TestGcodeInjectionGuards:
    """Verify WCS and comment sanitization in True-Shape Nesting and CNC Probing."""

    def test_true_shape_nesting_rejects_injected_wcs_and_sanitizes_part_id(self) -> None:
        with pytest.raises(ValidationError):
            TrueShapeNestingSpec(wcs_code="G54\nG00 Z-999")

        part = TrueShapePartInput(
            part_id="P1)\nG00 Z-500\n(X",
            polygon=[(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)],
        )
        res = run_true_shape_nesting(TrueShapeNestingSpec(parts=[part], sheet_width_mm=120.0, sheet_height_mm=100.0))
        assert "Z-500" not in res.gcode or all(
            "G00 Z-500" != ln.strip() for ln in res.gcode.splitlines()
        )
        assert res.iso_verification.valid

    def test_probing_sanitizes_operation_labels(self) -> None:
        spec = ProbingProgramSpec(
            system="renishaw",
            target_wcs="G55",
            operations=[
                ProbingOperationSpec(cycle="z_surface", label="TOP)\nM03 S9000\n(HACK"),
            ],
        )
        res = generate_probing_program(spec)
        assert res.verification.valid
        assert res.verification.spindle_safe
        assert not any(ln.strip().startswith("M03") for ln in res.gcode.splitlines())
