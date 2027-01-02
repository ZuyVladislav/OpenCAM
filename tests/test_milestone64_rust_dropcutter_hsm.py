"""Milestone 64 tests: multi-threaded Rust BatchDropCutter & 2D HSM Engagement Angle Engine."""

from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh

from opencam.cam import hsm as hsm_mod
from opencam.cam.rust_accel import (
    HAS_OCL,
    HAS_RUST_DROP_CUTTER,
    HAS_RUST_HSM_ENGAGEMENT,
    compute_hsm_engagement_profile,
    drop_cutter_batch_mesh,
    drop_cutter_mesh_z,
)
from opencam.models.tools import ToolCategory, ToolSpec


def _make_plane_z_eq_x(size: float = 40.0, flip_winding: bool = False) -> trimesh.Trimesh:
    verts = np.array(
        [
            [-size, -size, -size],
            [size, -size, size],
            [size, size, size],
            [-size, size, -size],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 3, 2]] if flip_winding else [[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _make_step_mesh(step_z: float = 10.0, floor_z: float = 0.0, half: float = 30.0) -> trimesh.Trimesh:
    verts = np.array(
        [
            # Lower deck x in [-half, 0]
            [-half, -half, floor_z],
            [0.0, -half, floor_z],
            [0.0, half, floor_z],
            [-half, half, floor_z],
            # Upper deck x in [0, half]
            [0.0, -half, step_z],
            [half, -half, step_z],
            [half, half, step_z],
            [0.0, half, step_z],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            # Vertical step wall at x = 0
            [1, 4, 7],
            [1, 7, 2],
        ],
        dtype=np.int64,
    )
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _make_hemisphere_mesh(radius: float = 18.0, n_rings: int = 24, n_segs: int = 48) -> trimesh.Trimesh:
    verts: list[list[float]] = [[0.0, 0.0, radius]]
    for ir in range(1, n_rings + 1):
        theta = (0.5 * math.pi) * (ir / n_rings)
        r_ring = radius * math.sin(theta)
        z_ring = radius * math.cos(theta)
        for iseg in range(n_segs):
            phi = math.tau * (iseg / n_segs)
            verts.append([r_ring * math.cos(phi), r_ring * math.sin(phi), z_ring])
    faces: list[list[int]] = []
    # Top cap
    for iseg in range(n_segs):
        nxt = (iseg + 1) % n_segs
        faces.append([0, 1 + iseg, 1 + nxt])
    # Quads between rings
    for ir in range(1, n_rings):
        base0 = 1 + (ir - 1) * n_segs
        base1 = 1 + ir * n_segs
        for iseg in range(n_segs):
            nxt = (iseg + 1) % n_segs
            faces.append([base0 + iseg, base1 + iseg, base1 + nxt])
            faces.append([base0 + iseg, base1 + nxt, base0 + nxt])
    return trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=False)


def _make_sculpted_surface_mesh(nx: int = 36, ny: int = 36, span: float = 30.0) -> trimesh.Trimesh:
    xs = np.linspace(-span, span, nx + 1)
    ys = np.linspace(-span, span, ny + 1)
    gx, gy = np.meshgrid(xs, ys)
    # Smooth waves + sharp central ridge + dome
    gz = (
        6.0 * np.exp(-(gx * gx + gy * gy) / 140.0)
        + 2.2 * np.sin(gx * 0.22) * np.cos(gy * 0.18)
        + 3.0 * np.maximum(0.0, 1.0 - np.abs(gx - 8.0) / 4.0)
    )
    verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    faces: list[list[int]] = []
    stride = nx + 1
    for iy in range(ny):
        for ix in range(nx):
            i00 = iy * stride + ix
            i10 = i00 + 1
            i01 = i00 + stride
            i11 = i01 + 1
            faces.append([i00, i10, i11])
            faces.append([i00, i11, i01])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


# ---------------------------------------------------------------------------
# 1. Exact Analytical Drop-Cutter Tests (Z=X, Hemisphere, Step)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_RUST_DROP_CUTTER, reason="Rust opencam_sim drop-cutter extension not loaded")
@pytest.mark.parametrize("flip_winding", [False, True])
def test_analytical_plane_z_eq_x_ball_flat_bullnose(flip_winding: bool) -> None:
    import opencam_sim

    mesh = _make_plane_z_eq_x(size=45.0, flip_winding=flip_winding)
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32).ravel().tolist()
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32).ravel().tolist()
    pts = [(0.0, 0.0), (5.0, -3.0), (-7.5, 4.0)]
    r = 6.0
    cr = 1.75

    # Ball: z_tip(x, y) = x + R * (sqrt(2) - 1)
    z_ball = opencam_sim.rust_drop_cutter_batch(verts, faces, pts, "ball", r, 0.0, -100.0)
    for (px, _), zv in zip(pts, z_ball):
        expected = px + r * (math.sqrt(2.0) - 1.0)
        assert abs(zv - expected) < 1e-9, f"Ball Z=X mismatch at x={px}: got {zv}, expected {expected}"

    # Flat: z_tip(x, y) = x + R
    z_flat = opencam_sim.rust_drop_cutter_batch(verts, faces, pts, "flat", r, 0.0, -100.0)
    for (px, _), zv in zip(pts, z_flat):
        expected = px + r
        assert abs(zv - expected) < 1e-9, f"Flat Z=X mismatch at x={px}: got {zv}, expected {expected}"

    # Bullnose: z_tip(x, y) = x + (R - r) + r * (sqrt(2) - 1)
    z_bull = opencam_sim.rust_drop_cutter_batch(verts, faces, pts, "bullnose", r, cr, -100.0)
    for (px, _), zv in zip(pts, z_bull):
        expected = px + (r - cr) + cr * (math.sqrt(2.0) - 1.0)
        assert abs(zv - expected) < 1e-9, f"Bullnose Z=X mismatch at x={px}: got {zv}, expected {expected}"

    # Monotonic ordering: ball < bullnose < flat on sloped planes
    for zb, zbn, zf in zip(z_ball, z_bull, z_flat):
        assert zb < zbn < zf


def test_hemisphere_ball_flat_bullnose_accuracy() -> None:
    r_sph = 18.0
    mesh = _make_hemisphere_mesh(radius=r_sph, n_rings=32, n_segs=64)
    r_tool = 4.0
    cr = 1.5
    # Sample along radial rays across hemisphere dome
    pts = [(d * math.cos(0.35), d * math.sin(0.35)) for d in np.linspace(0.0, r_sph - 2.0, 25)]

    z_ball = drop_cutter_batch_mesh(mesh, pts, tool_type="ball", radius=r_tool, z_min=-5.0)
    z_flat = drop_cutter_batch_mesh(mesh, pts, tool_type="flat", radius=r_tool, z_min=-5.0)
    z_bull = drop_cutter_batch_mesh(mesh, pts, tool_type="bullnose", radius=r_tool, corner_radius=cr, z_min=-5.0)

    for (px, py), zb, zf, zbn in zip(pts, z_ball, z_flat, z_bull):
        d = math.hypot(px, py)
        # Analytical ball-on-sphere: z_tip = sqrt((R_sph + R_tool)^2 - d^2) - R_tool
        z_ball_exact = math.sqrt((r_sph + r_tool) ** 2 - d * d) - r_tool
        # Analytical flat-on-sphere: z_tip = sqrt(R_sph^2 - max(0, d - R_tool)^2)
        d_flat = max(0.0, d - r_tool)
        z_flat_exact = math.sqrt(max(0.0, r_sph * r_sph - d_flat * d_flat))
        # Faceted sphere chord error is ~0.04 mm (inward chord), so drop height is within 0.06 mm
        assert abs(zb - z_ball_exact) < 0.08, f"Hemisphere ball err at d={d:.2f}: {zb:.4f} vs {z_ball_exact:.4f}"
        assert abs(zf - z_flat_exact) < 0.08, f"Hemisphere flat err at d={d:.2f}: {zf:.4f} vs {z_flat_exact:.4f}"
        assert zb <= zbn + 1e-6 and zbn <= zf + 1e-6


def test_vertical_step_exact_edge_contact() -> None:
    mesh = _make_step_mesh(step_z=10.0, floor_z=0.0, half=30.0)
    r = 5.0
    cr = 2.0
    r1 = r - cr  # 3.0
    xs = [-8.0, -5.0, -4.0, -3.0, -1.5, 0.0, 4.0]
    pts = [(x, 0.0) for x in xs]

    z_ball = drop_cutter_batch_mesh(mesh, pts, tool_type="ball", radius=r, z_min=-10.0)
    z_flat = drop_cutter_batch_mesh(mesh, pts, tool_type="flat", radius=r, z_min=-10.0)
    z_bull = drop_cutter_batch_mesh(mesh, pts, tool_type="bullnose", radius=r, corner_radius=cr, z_min=-10.0)

    for x, zb, zf, zbn in zip(xs, z_ball, z_flat, z_bull):
        if x < -r:
            exp_b, exp_f, exp_bn = 0.0, 0.0, 0.0
        elif x < 0.0:
            d = -x
            exp_b = max(0.0, 10.0 + math.sqrt(max(0.0, r * r - d * d)) - r)
            exp_f = 10.0
            if d <= r1:
                exp_bn = 10.0
            else:
                dr = d - r1
                exp_bn = max(0.0, 10.0 + math.sqrt(max(0.0, cr * cr - dr * dr)) - cr)
        else:
            exp_b, exp_f, exp_bn = 10.0, 10.0, 10.0

        assert abs(zb - exp_b) < 1e-6, f"Step ball mismatch at x={x}: {zb} vs {exp_b}"
        assert abs(zf - exp_f) < 1e-6, f"Step flat mismatch at x={x}: {zf} vs {exp_f}"
        assert abs(zbn - exp_bn) < 1e-6, f"Step bullnose mismatch at x={x}: {zbn} vs {exp_bn}"


# ---------------------------------------------------------------------------
# 2. Zero-Gouge Audit vs Dense Surface Samples & OpenCAMLib Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool_type", "radius", "corner_radius"),
    [
        ("ball", 4.0, 0.0),
        ("flat", 4.0, 0.0),
        ("bullnose", 4.0, 1.5),
    ],
)
def test_zero_gouge_against_dense_surface_and_ocl_parity(
    tool_type: str,
    radius: float,
    corner_radius: float,
) -> None:
    mesh = _make_sculpted_surface_mesh(nx=32, ny=32, span=24.0)
    grid_vals = np.linspace(-18.0, 18.0, 15)
    pts = [(float(x), float(y)) for y in grid_vals for x in grid_vals]

    zs_rust = drop_cutter_batch_mesh(
        mesh,
        pts,
        tool_type=tool_type,
        radius=radius,
        corner_radius=corner_radius,
        z_min=-20.0,
        prefer_rust=True,
    )
    assert len(zs_rust) == len(pts)

    # Dense independent surface point cloud (all vertices + face centroids + edge midpoints)
    v = np.asarray(mesh.vertices, dtype=np.float64)
    tris = v[np.asarray(mesh.faces, dtype=np.int64)]
    dense_pts = np.vstack(
        [
            v,
            tris.mean(axis=1),
            0.5 * (tris[:, 0] + tris[:, 1]),
            0.5 * (tris[:, 1] + tris[:, 2]),
            0.5 * (tris[:, 2] + tris[:, 0]),
        ]
    )
    dx_all = dense_pts[:, 0]
    dy_all = dense_pts[:, 1]
    dz_all = dense_pts[:, 2]
    r2 = radius * radius
    r1 = radius - corner_radius

    max_gouge = 0.0
    for (cx, cy), z_tip in zip(pts, zs_rust):
        d2 = (dx_all - cx) ** 2 + (dy_all - cy) ** 2
        mask = d2 <= r2 - 1e-9
        if not np.any(mask):
            continue
        if tool_type == "ball":
            z_cutter = z_tip + radius - np.sqrt(np.maximum(0.0, r2 - d2[mask]))
        elif tool_type == "flat":
            z_cutter = np.full(np.count_nonzero(mask), z_tip, dtype=np.float64)
        else:
            dist = np.sqrt(d2[mask])
            dr = np.clip(dist - r1, 0.0, corner_radius)
            z_cutter = np.where(
                dist <= r1,
                z_tip,
                z_tip + corner_radius - np.sqrt(np.maximum(0.0, corner_radius * corner_radius - dr * dr)),
            )
        gouge = float(np.max(dz_all[mask] - z_cutter))
        if gouge > max_gouge:
            max_gouge = gouge

    assert max_gouge <= 1e-4, f"Gouge detected for {tool_type}: max_gouge={max_gouge:.6f} mm"

    # Cross-check against OpenCAMLib when installed (f32 vertex quantization tolerance < 1e-4 mm)
    if HAS_OCL:
        zs_ocl = drop_cutter_batch_mesh(
            mesh,
            pts,
            tool_type=tool_type,
            radius=radius,
            corner_radius=corner_radius,
            z_min=-20.0,
            prefer_rust=False,
        )
        max_diff = max(abs(a - b) for a, b in zip(zs_rust, zs_ocl))
        assert max_diff < 5e-4, f"Rust vs OCL mismatch for {tool_type}: max_diff={max_diff:.6f} mm"


def test_hsm_drop_cutter_guard_integration() -> None:
    mesh = _make_step_mesh(step_z=10.0, floor_z=0.0, half=25.0)
    tool = ToolSpec(id="T1", number=1, offset=1, name="D10 Flat", category=ToolCategory.ENDMILL, diameter=10.0)
    pts = [(-8.0, 0.0), (-2.0, 0.0), (5.0, 0.0)]
    zs = hsm_mod._drop_cutter_guard_z(mesh, pts, tool, z_floor=-5.0)
    assert abs(zs[0] - 0.0) < 1e-5
    assert abs(zs[1] - 10.0) < 1e-5
    assert abs(zs[2] - 10.0) < 1e-5

    # Also test ToolSpec bullnose path directly via rust_accel.drop_cutter_mesh_z
    bull_tool = ToolSpec(
        id="T2", number=2, offset=2, name="D10 R2", category=ToolCategory.ENDMILL, diameter=10.0, nose_radius=2.0
    )
    z_bull = drop_cutter_mesh_z(mesh, [(-4.0, 0.0)], bull_tool, z_floor=0.0, use_nose_radius=True)
    assert abs(z_bull[0] - (10.0 + math.sqrt(3.0) - 2.0)) < 1e-5


# ---------------------------------------------------------------------------
# 3. 2D HSM Engagement Angle (90 deg, 180 deg, Corner Spike, Air Cut) & Feed Modulation
# ---------------------------------------------------------------------------


def test_hsm_engagement_180_slot_90_half_and_feed_modulation() -> None:
    stock = (0.0, 80.0, 0.0, 60.0)
    r = 5.0

    # 1. Full slot straight through solid stock -> ~180 deg engagement
    prof_180 = compute_hsm_engagement_profile(
        [(10.0, 30.0), (40.0, 30.0), (70.0, 30.0)],
        tool_radius=r,
        stock_bounds=stock,
        target_engagement_deg=45.0,
        cell_size_mm=0.25,
    )
    if HAS_RUST_HSM_ENGAGEMENT:
        assert prof_180["backend"] == "rust"
    assert len(prof_180["engagement_angles_deg"]) == 2
    assert abs(prof_180["engagement_angles_deg"][0] - 180.0) <= 2.5
    assert prof_180["adaptive_feed_factors"][0] <= 0.30
    assert prof_180["overload_segments"] == 2

    # 2. Half-width side cut along stock boundary y=0 -> ~90 deg engagement
    prof_90 = compute_hsm_engagement_profile(
        [(10.0, 0.0), (60.0, 0.0)],
        tool_radius=r,
        stock_bounds=stock,
        target_engagement_deg=45.0,
        cell_size_mm=0.25,
    )
    assert abs(prof_90["engagement_angles_deg"][0] - 90.0) <= 2.5
    assert prof_180["adaptive_feed_factors"][0] < prof_90["adaptive_feed_factors"][0] < 0.60


def test_hsm_engagement_corner_spike_air_cut_and_python_parity() -> None:
    # Multi-segment pocket path:
    # Seg 0: full slot (10,20)->(40,20) [180 deg]
    # Seg 1: return through cleared slot (40,20)->(10,20) [0 deg air cut]
    # Seg 2: stepover ae = 1.25 mm = 0.25*R up to y=21.25
    # Seg 3: steady side cut along y=21.25 from x=12..30 [~41.4 deg]
    # Seg 4: drive into perpendicular uncut wall at x=40..46 [sharp corner spike > 90 deg!]
    path = [
        (10.0, 20.0),
        (40.0, 20.0),
        (10.0, 20.0),
        (10.0, 21.25),
        (30.0, 21.25),
        (46.0, 21.25),
    ]
    stock = (0.0, 60.0, 0.0, 50.0)

    prof_rust = compute_hsm_engagement_profile(
        path, tool_radius=5.0, stock_bounds=stock, target_engagement_deg=45.0, cell_size_mm=0.25, prefer_rust=True
    )
    prof_py = compute_hsm_engagement_profile(
        path, tool_radius=5.0, stock_bounds=stock, target_engagement_deg=45.0, cell_size_mm=0.25, prefer_rust=False
    )

    eng = prof_rust["engagement_angles_deg"]
    feeds = prof_rust["adaptive_feed_factors"]

    assert abs(eng[0] - 180.0) <= 2.5, f"Seg 0 full slot expected ~180 deg, got {eng[0]}"
    assert eng[1] <= 0.5, f"Seg 1 air repass expected 0 deg, got {eng[1]}"
    assert abs(eng[3] - 41.41) <= 4.5, f"Seg 3 side cut expected ~41.4 deg, got {eng[3]}"
    assert eng[4] > eng[3] + 45.0, f"Seg 4 corner entry should spike engagement: {eng[3]} -> {eng[4]}"

    # Adaptive feed modulation must accelerate air-cut and slow down heavily in corner & full slot
    assert feeds[1] >= 1.75
    assert feeds[3] >= 0.95
    assert feeds[4] < feeds[3] * 0.65
    assert feeds[0] <= 0.30

    # Rust and Python fallback backends must agree closely across all segments
    for a, b in zip(prof_rust["engagement_angles_deg"], prof_py["engagement_angles_deg"]):
        assert abs(a - b) <= 2.0, f"Rust vs Python engagement mismatch: {a} vs {b}"
    for a, b in zip(prof_rust["adaptive_feed_factors"], prof_py["adaptive_feed_factors"]):
        assert abs(a - b) <= 0.05, f"Rust vs Python feed factor mismatch: {a} vs {b}"


# ---------------------------------------------------------------------------
# 4. Negative, Boundary, NaN/Inf & Degenerate Input Guards
# ---------------------------------------------------------------------------


def test_drop_cutter_negative_and_nan_guards() -> None:
    mesh = _make_plane_z_eq_x(size=20.0)

    # Invalid tool parameters must raise ValueError cleanly (no panic)
    for kwargs in [
        {"tool_type": "ball", "radius": 0.0},
        {"tool_type": "flat", "radius": -3.0},
        {"tool_type": "ball", "radius": float("nan")},
        {"tool_type": "flat", "radius": float("inf")},
        {"tool_type": "bullnose", "radius": 5.0, "corner_radius": -0.5},
        {"tool_type": "bullnose", "radius": 5.0, "corner_radius": 6.0},
        {"tool_type": "bullnose", "radius": 5.0, "corner_radius": float("nan")},
        {"tool_type": "unknown_cutter", "radius": 5.0},
        {"tool_type": "ball", "radius": 5.0, "z_min": float("nan")},
    ]:
        with pytest.raises(ValueError):
            drop_cutter_batch_mesh(mesh, [(0.0, 0.0)], **kwargs)

    # NEW-P1-05: Non-finite XY query coordinates MUST be rejected with ValueError (never silently return z_min)
    for bad_xy in [
        [(0.0, 0.0), (float("nan"), 0.0)],
        [(0.0, float("inf"))],
        [(float("-inf"), 0.0)],
    ]:
        with pytest.raises(ValueError):
            drop_cutter_batch_mesh(mesh, bad_xy, tool_type="ball", radius=4.0, z_min=-77.0)
        with pytest.raises(ValueError):
            drop_cutter_batch_mesh(mesh, bad_xy, tool_type="ball", radius=4.0, z_min=-77.0, prefer_rust=False)
    zs = drop_cutter_batch_mesh(mesh, [(0.0, 0.0)], tool_type="ball", radius=4.0, z_min=-77.0)
    assert len(zs) == 1
    assert abs(zs[0] - 4.0 * (math.sqrt(2.0) - 1.0)) < 1e-6

    # Empty points & empty mesh -> safe empty / floor outputs
    assert drop_cutter_batch_mesh(mesh, [], tool_type="ball", radius=4.0, z_min=-10.0) == []
    empty_mesh = trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64), process=False)
    assert drop_cutter_batch_mesh(empty_mesh, [(0.0, 0.0), (1.0, 1.0)], tool_type="flat", radius=4.0, z_min=-12.0) == [
        -12.0,
        -12.0,
    ]


def test_hsm_engagement_negative_and_boundary_guards() -> None:
    pts = [(0.0, 0.0), (20.0, 0.0)]

    for kwargs in [
        {"tool_radius": 0.0},
        {"tool_radius": -2.0},
        {"tool_radius": float("nan")},
        {"tool_radius": 4.0, "target_engagement_deg": 0.0},
        {"tool_radius": 4.0, "target_engagement_deg": 190.0},
        {"tool_radius": 4.0, "cell_size_mm": 0.0},
        {"tool_radius": 4.0, "min_feed_factor": 0.0},
        {"tool_radius": 4.0, "max_feed_factor": 0.5},
        {"tool_radius": 4.0, "stock_bounds": (10.0, 10.0, 0.0, 20.0)},
        {"tool_radius": 4.0, "stock_bounds": (0.0, 20.0, 15.0, 5.0)},
    ]:
        with pytest.raises(ValueError):
            compute_hsm_engagement_profile(pts, **kwargs)

    # Empty / single-point / finite out-of-bounds trajectory points -> 0 panics; NaN/Inf -> ValueError (NEW-P1-05)
    assert compute_hsm_engagement_profile([], tool_radius=4.0)["engagement_angles_deg"] == []
    assert compute_hsm_engagement_profile([(5.0, 5.0)], tool_radius=4.0)["engagement_angles_deg"] == []
    oob = compute_hsm_engagement_profile(
        [(-2000.0, -2000.0), (-1500.0, -2000.0), (2000.0, 2000.0)],
        tool_radius=4.0,
        stock_bounds=(0.0, 20.0, 0.0, 20.0),
    )
    assert len(oob["engagement_angles_deg"]) == 2
    assert all(v == 0.0 for v in oob["engagement_angles_deg"])
    assert oob["air_cut_segments"] == 2
    for bad_pts in [
        [(0.0, 0.0), (float("nan"), 0.0)],
        [(0.0, 0.0), (float("inf"), 5.0)],
    ]:
        with pytest.raises(ValueError):
            compute_hsm_engagement_profile(bad_pts, tool_radius=4.0, stock_bounds=(0.0, 20.0, 0.0, 20.0))
        with pytest.raises(ValueError):
            compute_hsm_engagement_profile(bad_pts, tool_radius=4.0, stock_bounds=(0.0, 20.0, 0.0, 20.0), prefer_rust=False)


def test_re_p0_08_ball_env_z_narrow_bosses_exact_python_and_rust_bdc() -> None:
    """RE-P0-08: _ball_env_z must match exact analytical lift (< 0.001 mm) on R=0.20 and R=0.40 bosses."""
    from opencam.cam.mold_3d import _ball_env_z, surface_fn_from_mesh

    cases = [
        (3.5, 0.45, 0.40, 4.0, 2.900070),
        (3.5, 0.50, 0.20, 4.0, 2.724811),
        (2.5, 0.50, 0.20, 4.0, 3.413593),
    ]
    for cx, cy, rb, h, expected in cases:
        def _surf(x: float, y: float, _cx: float = cx, _cy: float = cy, _rb: float = rb, _h: float = h) -> float:
            return _h if math.hypot(x - _cx, y - _cy) <= _rb else 0.0

        got = _ball_env_z(_surf, 0.0, 0.0, 5.0)
        assert abs(got - expected) < 0.001, (
            f"SurfaceFn ({cx},{cy}) R={rb}: got={got:.6f} != expected={expected:.6f}"
        )

        base = trimesh.creation.box(extents=[20.0, 20.0, 2.0])
        base.apply_translation([0.0, 0.0, -1.0])
        boss = trimesh.creation.cylinder(radius=rb, height=h, sections=128)
        boss.apply_translation([cx, cy, h * 0.5])
        mesh = trimesh.util.concatenate([base, boss])
        got_rust = _ball_env_z(surface_fn_from_mesh(mesh, z_floor=0.0), 0.0, 0.0, 5.0)
        assert abs(got_rust - expected) < 0.001, (
            f"RustBDC ({cx},{cy}) R={rb}: got={got_rust:.6f} != expected={expected:.6f}"
        )

    # Verify Rust BatchDropCutter cache invalidates on in-place vertex coordinate mutation
    box = trimesh.creation.box(extents=[20.0, 20.0, 4.0])
    box.apply_translation([0.0, 0.0, 2.0])
    z1 = drop_cutter_batch_mesh(box, [(0.0, 0.0)], tool_type="flat", radius=2.0, z_min=-5.0)[0]
    assert abs(z1 - 4.0) < 1e-4
    box.vertices[:, 2] += 10.0
    z2 = drop_cutter_batch_mesh(box, [(0.0, 0.0)], tool_type="flat", radius=2.0, z_min=-5.0)[0]
    assert abs(z2 - 14.0) < 1e-4, f"Stale BVH cache after in-place vertex mutation: z2={z2}"


def test_new_p0_06_rust_bvh_5x_in_place_rotation_slerp_aabb() -> None:
    """NEW-P0-06: Rotating 5X sweep in place under 100x100 and 200x200 faces must detect >= 5.0 mm gouge."""
    import json

    import opencam_sim

    seg = [
        (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (-0.8660254037844386, 0.0, 0.5),
            (0.8660254037844386, 0.0, 0.5),
            3.0,
            25.0,
            False,
        )
    ]
    for half in (50.0, 100.0):
        # Horizontal Z=20
        verts_h = [-half, -half, 20.0, half, -half, 20.0, half, half, 20.0, -half, half, 20.0]
        bvh_h = opencam_sim.TriangleBvh(verts_h, [0, 1, 2, 0, 2, 3])
        rep_h = json.loads(bvh_h.check_mill_segments_gouge_json(seg, 0.005))
        assert rep_h["gouge_count"] >= 1 and rep_h["max_gouge_mm"] >= 5.0, f"Horizontal {half*2}: {rep_h}"

        # Sloped Z = 20 + 0.8*X
        verts_s = [
            -half, -half, 20.0 - 0.8 * half,
            half, -half, 20.0 + 0.8 * half,
            half, half, 20.0 + 0.8 * half,
            -half, half, 20.0 - 0.8 * half,
        ]
        bvh_s = opencam_sim.TriangleBvh(verts_s, [0, 1, 2, 0, 2, 3])
        rep_s = json.loads(bvh_s.check_mill_segments_gouge_json(seg, 0.005))
        assert rep_s["gouge_count"] >= 1 and rep_s["max_gouge_mm"] >= 5.0, f"Sloped {half*2}: {rep_s}"


def test_re_p0_07_tridexel_and_voxel_diagonal_and_002mm_grazing_all_grids() -> None:
    """RE-P0-07: Diagonal 0.08mm corner clip and 0.020mm grazing edge G00 must FAIL across 18/36/80 grids."""
    import json

    import opencam_sim

    for nx, ny, nz in [(18, 18, 12), (36, 36, 18), (80, 80, 40)]:
        # 1. Diagonal corner clip (0.080 mm)
        td1 = opencam_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz)
        td1.apply_5axis_sweep(
            [16.05434, 30.90359, -0.1],
            [30.90359, 16.05434, -0.1],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            5.0,
            25.0,
            False,
            True,
            "op",
            1,
        )
        assert len(json.loads(td1.collisions_json())) >= 1, f"TriDexel {nx}x{ny}x{nz} missed 0.08mm diagonal"

        vx1 = opencam_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz)
        vx1.apply_5axis_sweep(
            (16.05434, 30.90359, -0.1),
            (0.0, 0.0, 1.0),
            (30.90359, 16.05434, -0.1),
            (0.0, 0.0, 1.0),
            5.0,
            25.0,
            False,
            True,
            "op",
            1,
        )
        assert len(json.loads(vx1.collisions_json())) >= 1, f"VoxelIpw {nx}x{ny}x{nz} missed 0.08mm diagonal"

        # 2. Grazing edge clip (0.020 mm)
        td2 = opencam_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz)
        td2.apply_5axis_sweep(
            [-35.0, 24.98, -0.1],
            [35.0, 24.98, -0.1],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            5.0,
            25.0,
            False,
            True,
            "op",
            2,
        )
        assert len(json.loads(td2.collisions_json())) >= 1, f"TriDexel {nx}x{ny}x{nz} missed 0.020mm grazing edge"

        vx2 = opencam_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz)
        vx2.apply_5axis_sweep(
            (-35.0, 24.98, -0.1),
            (0.0, 0.0, 1.0),
            (35.0, 24.98, -0.1),
            (0.0, 0.0, 1.0),
            5.0,
            25.0,
            False,
            True,
            "op",
            2,
        )
        assert len(json.loads(vx2.collisions_json())) >= 1, f"VoxelIpw {nx}x{ny}x{nz} missed 0.020mm grazing edge"


def test_new_p1_02_rust_verify_gcode_fast_g93_g84_and_modal_tap() -> None:
    """NEW-P1-02: Rust verify_gcode_fast must track modal G93/G94, S, F, G84 and reject G93+G84/pitch drift."""
    import json

    import opencam_sim

    bad_g93 = "%\nO1001\nG17 G21 G90\nS1500 M03\nG93 G01 X25. F80.\nG84 X30. Y15. Z-10. R3. F500.\nG80\nM30\n%\n"
    rep1 = json.loads(opencam_sim.verify_gcode_fast(bad_g93, "haas"))
    assert rep1["valid"] is False and any("G93" in e for e in rep1["errors"])

    bad_modal = "%\nO1002\nG17 G21 G40 G80 G90 G94\nT03 M06\nS400 M03\nG84 X30. Y15. Z-10. R3. F500.\nX31. F250.\nG80\nM30\n%\n"
    rep2 = json.loads(opencam_sim.verify_gcode_fast(bad_modal, "haas"))
    assert rep2["valid"] is False and any("pitch" in e.lower() for e in rep2["errors"])

