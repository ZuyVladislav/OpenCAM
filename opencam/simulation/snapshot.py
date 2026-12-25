"""Headless PNG snapshot renderer for 2D/3D toolpath & material removal verification reports."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .engine import SimulationResult


def render_simulation_snapshot(
    sim: SimulationResult,
    out_path: str | Path,
    title: Optional[str] = None,
) -> Path:
    """Render a clean, high-contrast dual-pane engineering PNG (2D section + 3D isometric toolpaths)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12.5, 5.4), dpi=140, facecolor="#11161d")
    fig.suptitle(
        title or f"OpenCAM Simulation — {sim.setup_id} ({sim.engine})",
        color="#e6edf3",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )

    # Left subplot: 2D cross-section (lathe) or XY top view (3-axis mill)
    ax1 = fig.add_subplot(1, 2, 1, facecolor="#161d26")
    ax1.tick_params(colors="#9fb0c3", labelsize=8.5)
    for spine in ax1.spines.values():
        spine.set_color("#2c3847")

    if not sim.is_mill_3axis and sim.radial_profile:
        zs = np.array([p[0] for p in sim.radial_profile])
        ro = np.array([p[1] for p in sim.radial_profile])
        ri = np.array([p[2] for p in sim.radial_profile])
        ax1.fill_between(zs, ri, ro, color="#4f86c6", alpha=0.55, label="Machined Stock (Upper)")
        ax1.fill_between(zs, -ro, -ri, color="#4f86c6", alpha=0.35, label="Machined Stock (Lower)")
        ax1.plot(zs, ro, color="#8ec5ff", lw=1.4)
        ax1.plot(zs, -ro, color="#8ec5ff", lw=1.1)
        ax1.plot(zs, ri, color="#ff9f43", lw=1.1, ls="--")
        ax1.plot(zs, -ri, color="#ff9f43", lw=1.1, ls="--")
        ax1.axhline(0.0, color="#526071", lw=0.8, ls="-.")

        # Overlay cutting/rapid toolpaths cleanly (break polyline on rapids and operation switches)
        rap_z, rap_r = [], []
        seg_z, seg_r = [], []
        prev_op = None
        first_cut_label = True

        def _flush_cut() -> None:
            nonlocal first_cut_label
            if len(seg_z) >= 2:
                ax1.plot(
                    seg_z,
                    seg_r,
                    color="#22d3ee",
                    lw=0.85,
                    alpha=0.85,
                    label="Feed G01/G32" if first_cut_label else None,
                )
                first_cut_label = False
            seg_z.clear()
            seg_r.clear()

        for f in sim.frames:
            if f.is_polar:
                _flush_cut()
                continue
            if f.op_id != prev_op:
                _flush_cut()
                prev_op = f.op_id
            if f.motion == "rapid":
                _flush_cut()
                rap_z.append(f.z)
                rap_r.append(f.x)
                # Anchor next feed segment from rapid arrival point
                seg_z.append(f.z)
                seg_r.append(f.x)
            elif f.motion == "drill":
                _flush_cut()
                ax1.plot([0.0, f.z], [0.0, 0.0], color="#facc15", lw=1.2, alpha=0.8)
            else:
                seg_z.append(f.z)
                seg_r.append(f.x)
        _flush_cut()
        if rap_z:
            ax1.scatter(rap_z, rap_r, s=4, color="#f59e0b", alpha=0.5, label="Rapid G00")
        ax1.set_xlabel("Z (mm)", color="#cbd5e1")
        ax1.set_ylabel("Radius X (mm)", color="#cbd5e1")
        ax1.set_title("2D Cross-Section & Turning Toolpaths", color="#e6edf3", fontsize=10)
        ax1.grid(True, color="#233040", lw=0.5)
        ax1.legend(loc="lower left", fontsize=7.5, facecolor="#11161d", edgecolor="#2c3847", labelcolor="#e6edf3")
    else:
        seg_x, seg_y = [], []
        prev_op = None
        first_lbl = True
        for f in sim.frames:
            if f.motion == "rapid" or f.op_id != prev_op:
                if len(seg_x) >= 2:
                    ax1.plot(seg_x, seg_y, color="#22d3ee", lw=0.85, label="Cutting Path" if first_lbl else None)
                    first_lbl = False
                seg_x.clear()
                seg_y.clear()
                prev_op = f.op_id
                if f.motion == "rapid":
                    seg_x.append(f.x)
                    seg_y.append(f.y)
            else:
                seg_x.append(f.x)
                seg_y.append(f.y)
        if len(seg_x) >= 2:
            ax1.plot(seg_x, seg_y, color="#22d3ee", lw=0.85, label="Cutting Path" if first_lbl else None)
        ax1.set_xlabel("X (mm)", color="#cbd5e1")
        ax1.set_ylabel("Y (mm)", color="#cbd5e1")
        ax1.set_title("XY Milling Toolpath Plan", color="#e6edf3", fontsize=10)
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.grid(True, color="#233040", lw=0.5)

    # Right subplot: 3D isometric toolpath & machined surface view
    ax2 = fig.add_subplot(1, 2, 2, projection="3d", facecolor="#161d26")
    ax2.set_facecolor("#161d26")
    ax2.tick_params(colors="#9fb0c3", labelsize=7.5)

    # Plot machined stock 3D wireframe sample
    if sim.mesh_vertices:
        v = np.asarray(sim.mesh_vertices, dtype=np.float64).reshape(-1, 3)
        step = max(1, len(v) // 1800)
        vs = v[::step]
        ax2.scatter(vs[:, 0], vs[:, 1], vs[:, 2], s=1.4, c=vs[:, 2], cmap="Blues", alpha=0.45)

    # Plot 3D toolpath trajectory
    if sim.frames:
        fx = [f.x for f in sim.frames if f.motion != "rapid"]
        fy = [f.y for f in sim.frames if f.motion != "rapid"]
        fz = [f.z for f in sim.frames if f.motion != "rapid"]
        if fx:
            ax2.plot(fx, fy, fz, color="#34d399", lw=0.9, alpha=0.9)

    ax2.set_xlabel("X", color="#cbd5e1", fontsize=8)
    ax2.set_ylabel("Y", color="#cbd5e1", fontsize=8)
    ax2.set_zlabel("Z", color="#cbd5e1", fontsize=8)
    status = "COLLISION-FREE" if sim.collision_free else f"{len(sim.collisions)} COLLISIONS"
    ax2.set_title(
        f"3D Material Removal ({sim.removal_percent:.1f}% removed | {status})",
        color="#34d399" if sim.collision_free else "#f87171",
        fontsize=9.5,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(str(out), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
