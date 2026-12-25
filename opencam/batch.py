"""High-throughput parametric batch CAM generator (STEP -> AFR -> CAM -> Rust Sim -> G-code -> PNG -> Report)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from opencam.cam import build_auto_project, calculate_project
from opencam.geometry import (
    FittingParams,
    ShaftParams,
    analyze_part,
    generate_fitting_step,
    generate_shaft_step,
    load_part,
)
from opencam.models import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import render_simulation_snapshot, simulate_setup


class BatchVariantSpec(BaseModel):
    variant_id: str
    part_family: str = "fitting"  # fitting | shaft
    machine_key: str = "haas_sl30"
    postprocessor: str = "haas"
    hex_bar_stock: bool = False
    engraving_text: str = "OC-01"
    params: dict[str, Any] = Field(default_factory=dict)


class BatchVariantResult(BaseModel):
    variant_id: str
    machine_key: str
    postprocessor: str
    step_file: str
    project_file: str
    nc_files: list[str]
    snapshot_files: list[str]
    total_cycle_time_sec: float
    total_lines: int
    gcode_valid: bool
    collision_free: bool
    elapsed_sec: float


class BatchReport(BaseModel):
    total_variants: int
    succeeded: int
    collision_free_count: int
    gcode_valid_count: int
    total_elapsed_sec: float
    results: list[BatchVariantResult] = Field(default_factory=list)


def default_25_fitting_variants() -> list[BatchVariantSpec]:
    """Generate 25 distinct industrial fitting/shaft variants across HAAS, Fanuc, and Sinumerik controllers."""
    variants: list[BatchVariantSpec] = []
    configs = [
        ("haas_sl30", "haas"),
        ("fanuc_0itf_turnmill", "fanuc"),
        ("sinumerik_840d_turnmill", "sinumerik"),
    ]
    threads = [(24.0, 2.0, 21.8, 30.0), (27.0, 1.5, 24.8, 32.0), (30.0, 2.0, 27.6, 36.0), (22.0, 1.5, 19.8, 27.0), (20.0, 2.5, 17.5, 24.0)]
    for i in range(1, 26):
        machine_key, post = configs[(i - 1) % len(configs)]
        td, tp, gd, hx = threads[(i - 1) % len(threads)]
        length = round(56.0 + (i % 5) * 3.0, 1)
        variants.append(
            BatchVariantSpec(
                variant_id=f"V{i:02d}_M{int(td)}_S{int(hx)}_{post}",
                part_family="fitting",
                machine_key=machine_key,
                postprocessor=post,
                hex_bar_stock=(i % 4 == 0),
                engraving_text=f"OC-{i:02d}",
                params={
                    "total_length": length,
                    "thread_diameter": td,
                    "thread_pitch": tp,
                    "groove_diameter": gd,
                    "hex_across_flats": hx,
                    "counterbore_d": round(min(18.0, td - 8.0), 1),
                },
            )
        )
    return variants


def run_batch(
    variants: list[BatchVariantSpec],
    out_dir: str | Path,
    render_snapshots: bool = True,
) -> BatchReport:
    """Execute end-to-end automated CAM manufacturing pipeline for N parametric variants."""
    t_all = time.perf_counter()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    results: list[BatchVariantResult] = []

    for idx, var in enumerate(variants, start=1):
        t0 = time.perf_counter()
        vdir = root / var.variant_id
        vdir.mkdir(parents=True, exist_ok=True)

        step_path = vdir / f"{var.variant_id}.step"
        if var.part_family == "shaft":
            generate_shaft_step(step_path, ShaftParams(**var.params))
        else:
            generate_fitting_step(step_path, FittingParams(**var.params))

        loaded = load_part(step_path)
        afr = analyze_part(loaded)
        proj = build_auto_project(
            afr,
            part_file=step_path.name,
            machine_key=var.machine_key,
            postprocessor=var.postprocessor,
            hex_bar_stock=var.hex_bar_stock,
            engraving_text=var.engraving_text,
            program_base=1000 + idx * 10 + 1,
        )
        proj_path = proj.save(vdir / f"{var.variant_id}.ocam.json")

        machine = get_machine_profile(var.machine_key)
        post = get_postprocessor(var.postprocessor)
        setup_tps = calculate_project(proj, mesh=loaded.mesh)

        nc_files: list[str] = []
        snap_files: list[str] = []
        total_time = 0.0
        total_lines = 0
        all_valid = True
        all_coll_free = True

        for setup in proj.setups:
            stp = setup_tps[setup.id]
            total_time += stp.total_time_sec
            nc_text = post.post_process(stp, machine, wcs_code=setup.wcs.code)
            nc_path = vdir / f"{var.variant_id}_{setup.id}{post.file_extension}"
            nc_path.write_text(nc_text, encoding="utf-8")
            nc_files.append(nc_path.name)

            rep = verify_gcode(nc_text, dialect=var.postprocessor, machine=machine)
            total_lines += rep.line_count
            if not rep.valid:
                all_valid = False

            sim = simulate_setup(setup, stp, proj, machine, include_mesh=render_snapshots, n_z=160, n_theta=48)
            if not sim.collision_free:
                all_coll_free = False
            if render_snapshots:
                sp = render_simulation_snapshot(
                    sim,
                    vdir / f"{var.variant_id}_{setup.id}.png",
                    title=f"{var.variant_id} — {setup.name} ({var.postprocessor.upper()})",
                )
                snap_files.append(sp.name)

        results.append(
            BatchVariantResult(
                variant_id=var.variant_id,
                machine_key=var.machine_key,
                postprocessor=var.postprocessor,
                step_file=step_path.name,
                project_file=proj_path.name,
                nc_files=nc_files,
                snapshot_files=snap_files,
                total_cycle_time_sec=round(total_time, 2),
                total_lines=total_lines,
                gcode_valid=all_valid,
                collision_free=all_coll_free,
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )
        )

    report = BatchReport(
        total_variants=len(variants),
        succeeded=len(results),
        collision_free_count=sum(1 for r in results if r.collision_free),
        gcode_valid_count=sum(1 for r in results if r.gcode_valid),
        total_elapsed_sec=round(time.perf_counter() - t_all, 3),
        results=results,
    )
    (root / "batch_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _write_markdown_summary(report, root / "batch_report.md")
    return report


def _write_markdown_summary(report: BatchReport, out_path: Path) -> None:
    lines = [
        "# OpenCAM Batch Manufacturing Report",
        "",
        f"- **Variants processed:** {report.succeeded}/{report.total_variants}",
        f"- **G-code verified valid:** {report.gcode_valid_count}/{report.total_variants}",
        f"- **Collision-free simulations:** {report.collision_free_count}/{report.total_variants}",
        f"- **Total wall time:** {report.total_elapsed_sec:.2f} s",
        "",
        "| Variant | Machine | Post | Cycle Time (s) | NC Lines | Valid | Collision-Free |",
        "|---|---|---|---:|---:|:---:|:---:|",
    ]
    for r in report.results:
        lines.append(
            f"| `{r.variant_id}` | `{r.machine_key}` | `{r.postprocessor}` | "
            f"{r.total_cycle_time_sec:.1f} | {r.total_lines} | "
            f"{'PASS' if r.gcode_valid else 'FAIL'} | {'PASS' if r.collision_free else 'WARN'} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_variants_file(path: str | Path) -> list[BatchVariantSpec]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [BatchVariantSpec(**item) for item in raw]
