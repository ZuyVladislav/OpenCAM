"""FastAPI REST API & 3D Web CAM Studio host (shares OpenCAMService and mounts Streamable HTTP MCP)."""

from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from opencam import __version__
from opencam.cam import NestingConfig
from opencam.mcp import OpenCAMMCPServer, create_mcp_router
from opencam.models import (
    CostParameters,
    FeedOptimizerConfig,
    HolderSpec,
    MachineProfile,
    MaterialSpec,
    OperationSpec,
    ProcessTemplateSpec,
    ProjectSpec,
    ToolSpec,
)
from opencam.service import OpenCAMService


def _resolve_frontend_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(sys._MEIPASS) / "frontend"
        if (bundled / "index.html").is_file():
            return bundled
    repo_fe = Path(__file__).resolve().parent.parent.parent / "frontend"
    if (repo_fe / "index.html").is_file():
        return repo_fe
    pkg_fe = Path(__file__).resolve().parent.parent / "_frontend"
    if (pkg_fe / "index.html").is_file():
        return pkg_fe
    return repo_fe


_FRONTEND_DIR = _resolve_frontend_dir()


class GeneratePartRequest(BaseModel):
    family: str = "fitting"
    params: dict[str, Any] = {}


class PlanProjectRequest(BaseModel):
    part_id: str
    machine_key: str = "haas_sl30"
    postprocessor: Optional[str] = None
    hex_bar_stock: bool = False
    engraving_text: str = "OC-2026"
    use_g71: bool = False
    use_g76: bool = False
    use_tnrc: bool = False
    program_base: int = 2021
    optimize_feedrates: bool = False
    feed_optimization: Optional[FeedOptimizerConfig] = None


class FaceOperationRequest(BaseModel):
    setup_id: str = "setup_1"
    face_id: int
    action: Optional[str] = None


class EdgeOperationRequest(BaseModel):
    setup_id: str = "setup_1"
    edge_id: int
    action: Optional[str] = None


class BindGeometryRequest(BaseModel):
    face_id: Optional[int] = None
    edge_id: Optional[int] = None
    face_ids: Optional[list[int]] = None
    edge_chain_ids: Optional[list[int]] = None


class MoveOperationRequest(BaseModel):
    direction: Optional[str] = None
    target_index: Optional[int] = None


class AddOperationRequest(BaseModel):
    kind: str
    name: Optional[str] = None
    tool_id: Optional[str] = None
    after_op_id: Optional[str] = None
    source_op_id: Optional[str] = None
    params: dict[str, Any] = Field(default_factory=dict)


class SuppressOperationRequest(BaseModel):
    enabled: bool


class CuttingCalcRequest(BaseModel):
    tool: ToolSpec
    material: str = "steel_45"
    machine_key: str = "haas_sl30"
    diameter_mm: Optional[float] = Field(default=None, gt=0.0)
    ap_mm: float = Field(default=2.0, gt=0.0)
    ae_mm: Optional[float] = Field(default=None, gt=0.0)
    vc_override: Optional[float] = Field(default=None, gt=0.0)
    feed_override: Optional[float] = Field(default=None, gt=0.0)


class SetupUpdateRequest(BaseModel):
    wcs_code: Optional[str] = None
    material: Optional[str] = None
    stock_kind: Optional[str] = None
    stock_diameter: Optional[float] = None
    stock_width: Optional[float] = None
    stock_depth: Optional[float] = None
    stock_height: Optional[float] = None
    face_allowance: Optional[float] = None
    radial_allowance: Optional[float] = None
    allow_x_pos: Optional[float] = None
    allow_x_neg: Optional[float] = None
    allow_y_pos: Optional[float] = None
    allow_y_neg: Optional[float] = None
    allow_z_top: Optional[float] = None
    allow_z_bottom: Optional[float] = None
    stickout_mm: Optional[float] = None
    chuck_z_limit: Optional[float] = None
    datum_x: Optional[float] = None
    datum_y: Optional[float] = None
    datum_z: Optional[float] = None
    datum_preset: Optional[str] = None
    datum_face_id: Optional[int] = None


class BatchRequest(BaseModel):
    count: int = 5
    render_snapshots: bool = False
    variants: Optional[list[dict[str, Any]]] = None


class LibraryImportRequest(BaseModel):
    content: str
    format: str = "auto"
    merge: bool = True
    strict: bool = False


class PostDefinitionRequest(BaseModel):
    content: Optional[str] = None
    format: str = "auto"
    definition: Optional[dict[str, Any]] = None


class IsoVerifyRequest(BaseModel):
    gcode: str = Field(..., min_length=1)
    dialect: str = "haas"
    machine_key: Optional[str] = None


class PostPreviewRequest(BaseModel):
    setup_id: Optional[str] = None
    postprocessor: Optional[str] = None
    base_dialect: Optional[str] = None
    post_config: dict[str, Any] = Field(default_factory=dict)
    code_replacements: dict[str, str] = Field(default_factory=dict)
    comment_banner: Optional[str] = None
    allow_draft: Any = False


class BackplotRequest(BaseModel):
    gcode: str
    dialect: str = "auto"
    machine_key: Optional[str] = None
    include_mesh: bool = True
    arc_subdiv_deg: float = Field(default=15.0, ge=2.0, le=90.0)
    stock_bounds: Optional[dict[str, float]] = None
    max_call_depth: int = Field(default=16, ge=1, le=64)
    max_expanded_blocks: int = Field(default=50000, ge=100, le=500000)
    reset_g52_on_wcs_change: bool = False


class ApplyTemplateRequest(BaseModel):
    setup_id: Optional[str] = None
    replace_operations: bool = True
    material_override: Optional[str] = None
    adapt_geometry: bool = True


class SwissPlanRequest(BaseModel):
    machine_key: str = "citizen_l20_xii"
    dialect_override: Optional[str] = None
    channels_override: Optional[int] = Field(default=None, ge=2, le=3)
    part_spec: dict[str, Any] = Field(default_factory=dict)


def _strict_bool(
    val: Any,
    default: bool,
    key: str = "flag",
    *,
    strict: bool = False,
    allow_query_true: bool = False,
) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"false", "0", "no", "off", "f", "n", ""}:
            return False
        if allow_query_true and low == "true":
            return True
        if not strict and low in {"true", "1", "yes", "on", "t"}:
            return True
        raise ValueError(f"Parameter '{key}' must be a boolean, got {val!r}")
    raise ValueError(f"Parameter '{key}' must be a boolean, got {type(val).__name__}")


def create_app(
    workspace_dir: str | Path = "out/studio_workspace",
    *,
    service: Optional[OpenCAMService] = None,
) -> FastAPI:
    svc = service if service is not None else OpenCAMService(workspace_dir=workspace_dir)
    mcp_srv = OpenCAMMCPServer(svc)

    app = FastAPI(
        title="OpenCAM Studio API",
        version=__version__,
        description="Open-Source Turning, Milling & Mill-Turn CNC CAM REST API + Streamable HTTP MCP",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = svc

    # Mount Model Context Protocol Streamable HTTP transport at /mcp
    app.include_router(create_mcp_router(mcp_srv))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        from opencam.simulation.engine import HAS_RUST_SIM

        return {
            "status": "ok",
            "version": __version__,
            "rust_sim_enabled": HAS_RUST_SIM,
            "machines": len(svc.list_machines()),
            "postprocessors": len(svc.list_postprocessors()),
        }

    @app.get("/api/machines")
    def api_machines() -> list[dict[str, Any]]:
        return svc.list_machines()

    @app.get("/api/machines/catalog")
    def api_machine_catalog(
        brand: Optional[str] = Query(default=None),
        kind: Optional[str] = Query(default=None),
        controller: Optional[str] = Query(default=None),
        query: Optional[str] = Query(default=None),
        min_x: Optional[float] = Query(default=None),
        min_od: Optional[float] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        return svc.search_machine_catalog(
            brand=brand,
            kind=kind,
            controller=controller,
            query=query,
            min_x=min_x,
            min_od=min_od,
            limit=limit,
            offset=offset,
        )

    @app.post("/api/machines/catalog/{key}/activate")
    def api_machine_catalog_activate(key: str) -> dict[str, Any]:
        try:
            return svc.activate_catalog_machine(key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/machines/builder/templates")
    def api_machine_builder_templates() -> dict[str, str]:
        from opencam.models.machine_builder import machine_builder_templates

        return machine_builder_templates()

    @app.post("/api/machines/builder/validate")
    def api_machine_builder_validate(payload: dict[str, Any]) -> dict[str, Any]:
        from opencam.models.machine_builder import parse_machine_definition_text

        text = str(payload.get("content", ""))
        fmt = str(payload.get("format", "auto"))
        try:
            defn = parse_machine_definition_text(text, fmt=fmt)
            return {
                "valid": True,
                "key": defn.key,
                "name": defn.name,
                "node_count": len(defn.nodes),
                "collision_pair_count": len(defn.collision_pairs),
                "profile": defn.to_machine_profile().model_dump(mode="json"),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/machines/builder/register")
    def api_machine_builder_register(payload: dict[str, Any]) -> dict[str, Any]:
        from opencam.models.machine_builder import parse_machine_definition_text
        from opencam.models.machines import register_custom_machine

        text = str(payload.get("content", ""))
        fmt = str(payload.get("format", "auto"))
        try:
            defn = parse_machine_definition_text(text, fmt=fmt)
            profile = register_custom_machine(defn.to_machine_profile())
            return {"registered": True, "profile": profile.model_dump(mode="json")}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/machines/builder/import-step")
    async def api_machine_builder_import_step(request: Request) -> dict[str, Any]:
        ctype = (request.headers.get("content-type") or "").lower()
        try:
            if "multipart/form-data" in ctype:
                form = await request.form()
                upload = form.get("file")
                if upload is None or not hasattr(upload, "filename"):
                    raise HTTPException(status_code=400, detail="Missing 'file' field in multipart upload")
                orig_name = Path(str(upload.filename or "machine.step")).name
                dest = svc.workspace_dir / f"mach_{uuid.uuid4().hex[:8]}_{orig_name}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                data = await upload.read()
                dest.write_bytes(data)
                return svc.import_step_machine(
                    dest,
                    machine_key=str(form.get("machine_key") or "").strip() or None,
                    machine_name=str(form.get("machine_name") or "").strip() or None,
                    manufacturer=str(form.get("manufacturer") or "Custom STEP"),
                    kind=str(form.get("kind") or "mill_3axis"),
                    default_postprocessor=str(form.get("default_postprocessor") or "fanuc"),
                    include_meshes=True,
                )
            body = await request.json()
            if not isinstance(body, dict) or not body.get("file_path"):
                raise HTTPException(status_code=400, detail="Provide multipart 'file' or JSON 'file_path'")
            return svc.import_step_machine(
                str(body["file_path"]),
                machine_key=body.get("machine_key"),
                machine_name=body.get("machine_name"),
                manufacturer=str(body.get("manufacturer") or "Custom STEP"),
                kind=str(body.get("kind") or "mill_3axis"),
                default_postprocessor=str(body.get("default_postprocessor") or "fanuc"),
                role_overrides=body.get("role_overrides"),
                include_meshes=bool(body.get("include_meshes", True)),
            )
        except HTTPException:
            raise
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/materials")
    def api_materials() -> list[dict[str, Any]]:
        return svc.list_materials()

    @app.post("/api/materials")
    def api_upsert_material(mat: MaterialSpec) -> list[dict[str, Any]]:
        return svc.upsert_library_material(mat)

    @app.delete("/api/materials/{material_key}")
    def api_delete_material(material_key: str) -> list[dict[str, Any]]:
        return svc.delete_library_material(material_key)

    @app.post("/api/cutting-calc")
    def api_cutting_calc(req: CuttingCalcRequest) -> dict[str, Any]:
        try:
            return svc.calculate_cutting_regime(
                tool=req.tool,
                material=req.material,
                machine_key=req.machine_key,
                diameter_mm=req.diameter_mm,
                ap_mm=req.ap_mm,
                ae_mm=req.ae_mm,
                vc_override=req.vc_override,
                feed_override=req.feed_override,
            )
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/libraries/tools")
    def api_lib_tools() -> list[dict[str, Any]]:
        return [t.model_dump() for t in svc.libraries.list_tools()]

    @app.post("/api/libraries/tools")
    def api_lib_upsert_tool(tool: ToolSpec) -> list[dict[str, Any]]:
        return svc.upsert_library_tool(tool)

    @app.post("/api/libraries/tools/batch")
    def api_lib_upsert_tools_batch(tools: list[ToolSpec]) -> list[dict[str, Any]]:
        return svc.upsert_library_tools_batch(tools)

    @app.post("/api/libraries/tools/import")
    def api_lib_import_tools(req: LibraryImportRequest) -> dict[str, Any]:
        try:
            return svc.import_library_tools(
                content=req.content,
                fmt=req.format,
                merge=req.merge,
                strict=req.strict,
            )
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/libraries/tools/export")
    def api_lib_export_tools(fmt: str = Query(default="json", alias="format")) -> PlainTextResponse:
        try:
            payload = svc.export_library_tools(fmt=fmt)
            media = "text/csv" if fmt.strip().lower() == "csv" else "application/json"
            return PlainTextResponse(content=payload, media_type=media)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/tools/export")
    def api_project_export_tools(
        project_id: str,
        fmt: str = Query(default="csv", alias="format"),
    ) -> PlainTextResponse:
        try:
            payload, media, fname = svc.export_project_tools(project_id, fmt=fmt)
            return PlainTextResponse(
                content=payload,
                media_type=media,
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/libraries/tools/{tool_id}")
    def api_lib_delete_tool(tool_id: str) -> list[dict[str, Any]]:
        return svc.delete_library_tool(tool_id)

    @app.get("/api/libraries/holders")
    def api_lib_holders() -> list[dict[str, Any]]:
        return [h.model_dump() for h in svc.libraries.list_holders()]

    @app.post("/api/libraries/holders")
    def api_lib_upsert_holder(holder: HolderSpec) -> list[dict[str, Any]]:
        return svc.upsert_library_holder(holder)

    @app.post("/api/libraries/holders/batch")
    def api_lib_upsert_holders_batch(holders: list[HolderSpec]) -> list[dict[str, Any]]:
        return svc.upsert_library_holders_batch(holders)

    @app.post("/api/libraries/holders/import")
    def api_lib_import_holders(req: LibraryImportRequest) -> dict[str, Any]:
        try:
            return svc.import_library_holders(
                content=req.content,
                fmt=req.format,
                merge=req.merge,
                strict=req.strict,
            )
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/libraries/holders/export")
    def api_lib_export_holders(fmt: str = Query(default="json", alias="format")) -> PlainTextResponse:
        try:
            payload = svc.export_library_holders(fmt=fmt)
            media = "text/csv" if fmt.strip().lower() == "csv" else "application/json"
            return PlainTextResponse(content=payload, media_type=media)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/libraries/holders/{holder_id}")
    def api_lib_delete_holder(holder_id: str) -> list[dict[str, Any]]:
        return svc.delete_library_holder(holder_id)

    @app.get("/api/libraries/machines")
    def api_lib_machines() -> list[dict[str, Any]]:
        return svc.list_machines()

    @app.post("/api/libraries/machines")
    def api_lib_upsert_machine(machine: MachineProfile) -> list[dict[str, Any]]:
        return svc.upsert_library_machine(machine)

    @app.delete("/api/libraries/machines/{machine_key}")
    def api_lib_delete_machine(machine_key: str) -> list[dict[str, Any]]:
        return svc.delete_library_machine(machine_key)

    @app.get("/api/libraries/templates")
    def api_lib_templates() -> list[dict[str, Any]]:
        return svc.list_library_templates()

    @app.post("/api/libraries/templates")
    def api_lib_save_or_upsert_template(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        try:
            if "project_id" in payload and payload.get("project_id"):
                name = str(payload.get("name") or "").strip()
                if not name:
                    raise ValueError("Template 'name' is required when saving from a project")
                return svc.save_project_as_template(
                    project_id=str(payload["project_id"]),
                    name=name,
                    setup_id=payload.get("setup_id"),
                    template_id=payload.get("id") or payload.get("template_id"),
                    description=str(payload.get("description") or ""),
                    category=payload.get("category"),
                    tags=payload.get("tags"),
                )
            tpl = ProcessTemplateSpec.model_validate(payload)
            return svc.upsert_library_template(tpl)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/libraries/templates/{template_id}")
    def api_lib_delete_template(template_id: str) -> list[dict[str, Any]]:
        try:
            return svc.delete_library_template(template_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/postprocessors")
    def api_postprocessors() -> list[dict[str, Any]]:
        return svc.list_postprocessors()

    @app.get("/api/postprocessors/definitions")
    def api_postprocessor_definitions() -> list[dict[str, Any]]:
        return svc.list_post_definitions()

    @app.post("/api/postprocessors/definitions")
    def api_upsert_postprocessor_definition(req: PostDefinitionRequest) -> dict[str, Any]:
        try:
            if req.content is not None:
                return svc.upsert_post_definition(req.content, fmt=req.format)
            if req.definition is not None:
                return svc.upsert_post_definition(req.definition)
            raise ValueError("Provide either 'content' (YAML/JSON text) or 'definition' object")
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/postprocessors/definitions/{key}")
    def api_delete_postprocessor_definition(key: str) -> list[dict[str, Any]]:
        return svc.delete_post_definition(key)

    @app.get("/api/postprocessors/definitions/{key}/export")
    def api_export_postprocessor_definition(
        key: str,
        fmt: str = Query(default="yaml", alias="format"),
    ) -> PlainTextResponse:
        try:
            content, media, fname = svc.export_post_definition(key, fmt=fmt)
            return PlainTextResponse(
                content=content,
                media_type=media,
                headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/postprocessors/presets")
    def api_postprocessor_presets() -> dict[str, dict[str, Any]]:
        return svc.list_post_config_presets()

    @app.post("/api/gcode/verify-iso")
    def api_verify_iso_gcode(req: IsoVerifyRequest) -> dict[str, Any]:
        """Run independent ISO-6983 / RS-274D modal, arc-geometry, and axis-limit verification."""
        from opencam.models.machines import get_machine_profile
        from opencam.postprocessors.iso_verifier import verify_iso6983

        machine = None
        if req.machine_key:
            try:
                machine = get_machine_profile(req.machine_key)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        report = verify_iso6983(req.gcode, dialect=req.dialect, machine=machine)
        return report.model_dump()

    @app.post("/api/gcode/backplot")
    def api_backplot_gcode(req: BackplotRequest) -> dict[str, Any]:
        """Independently parse raw NC G-code text, reconstruct 3D toolpath frames, validate arcs & build optional Dexel mesh."""
        try:
            res = svc.backplot_gcode(
                req.gcode,
                dialect=req.dialect,
                machine_key=req.machine_key,
                include_mesh=req.include_mesh,
                arc_subdiv_deg=req.arc_subdiv_deg,
                stock_bounds=req.stock_bounds,
                max_call_depth=req.max_call_depth,
                max_expanded_blocks=req.max_expanded_blocks,
                reset_g52_on_wcs_change=req.reset_g52_on_wcs_change,
            )
            return res.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/parts/upload")
    async def api_upload_part(file: UploadFile = File(...)) -> dict[str, Any]:
        suffix = Path(file.filename or "part.step").suffix.lower()
        nc_exts = {".nc", ".mpf", ".eia", ".min", ".h"}
        if suffix in nc_exts:
            raw_bytes = await file.read()
            gcode_text = raw_bytes.decode("utf-8", errors="replace")
            if not gcode_text.strip():
                raise HTTPException(status_code=422, detail="Uploaded NC file is empty")
            bp = svc.backplot_gcode(
                gcode_text,
                dialect="auto",
                include_mesh=True,
                filename=file.filename,
            )
            return {
                "kind": "gcode_backplot",
                "filename": Path(file.filename or "program.nc").name,
                "gcode": gcode_text,
                "backplot": bp.model_dump(),
            }
        if suffix not in {".step", ".stp", ".stl", ".obj", ".ply", ".dxf", ".stcp"}:
            raise HTTPException(status_code=400, detail=f"Unsupported CAD/NC format '{suffix}'")
        dest = svc.workspace_dir / f"upload_{uuid.uuid4().hex[:8]}_{Path(file.filename or 'part').name}"
        with dest.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        try:
            if suffix == ".stcp":
                rep = svc.inspect_stcp_file(dest)
                if rep.container_signature == "unknown" and rep.zlib_streams_found == 0:
                    raise ValueError("Invalid or corrupted .stcp container (unknown signature, 0 zlib streams)")
                return {"kind": "stcp", "inspection": rep.model_dump()}
            return svc.import_part(dest).model_dump()
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/parts/generate")
    def api_generate_part(req: GeneratePartRequest) -> dict[str, Any]:
        try:
            return svc.generate_reference_part(family=req.family, params=req.params).model_dump()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/parts/{part_id}/mesh")
    def api_part_mesh(part_id: str) -> dict[str, Any]:
        try:
            return svc.get_part_mesh_payload(part_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/plan")
    def api_plan_project(req: PlanProjectRequest) -> dict[str, Any]:
        try:
            return svc.plan_operations(
                part_id=req.part_id,
                machine_key=req.machine_key,
                postprocessor=req.postprocessor,
                hex_bar_stock=req.hex_bar_stock,
                engraving_text=req.engraving_text,
                use_g71=req.use_g71,
                use_g76=req.use_g76,
                use_tnrc=req.use_tnrc,
                program_base=req.program_base,
                optimize_feedrates=req.optimize_feedrates,
                feed_optimization=req.feed_optimization,
            ).model_dump()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}")
    def api_get_project(project_id: str) -> dict[str, Any]:
        try:
            return svc.get_project(project_id).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/import")
    def api_import_project(project: ProjectSpec) -> dict[str, Any]:
        return svc.register_project(project).model_dump()

    @app.put("/api/projects/{project_id}")
    def api_update_project(project_id: str, project: ProjectSpec) -> dict[str, Any]:
        try:
            return svc.update_project(project_id, project).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.put("/api/projects/{project_id}/setups/{setup_id}")
    def api_update_setup(project_id: str, setup_id: str, req: SetupUpdateRequest) -> dict[str, Any]:
        try:
            return svc.update_setup_config(
                project_id=project_id,
                setup_id=setup_id,
                wcs_code=req.wcs_code,
                material=req.material,
                stock_kind=req.stock_kind,
                stock_diameter=req.stock_diameter,
                stock_width=req.stock_width,
                stock_depth=req.stock_depth,
                stock_height=req.stock_height,
                face_allowance=req.face_allowance,
                radial_allowance=req.radial_allowance,
                allow_x_pos=req.allow_x_pos,
                allow_x_neg=req.allow_x_neg,
                allow_y_pos=req.allow_y_pos,
                allow_y_neg=req.allow_y_neg,
                allow_z_top=req.allow_z_top,
                allow_z_bottom=req.allow_z_bottom,
                stickout_mm=req.stickout_mm,
                chuck_z_limit=req.chuck_z_limit,
                datum_x=req.datum_x,
                datum_y=req.datum_y,
                datum_z=req.datum_z,
                datum_preset=req.datum_preset,
                datum_face_id=req.datum_face_id,
            ).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/operations/from-face")
    def api_add_operation_from_face(project_id: str, req: FaceOperationRequest) -> dict[str, Any]:
        try:
            return svc.add_operation_from_face(
                project_id=project_id,
                setup_id=req.setup_id,
                face_id=req.face_id,
                action=req.action,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/operations/from-edge")
    def api_add_operation_from_edge(project_id: str, req: EdgeOperationRequest) -> dict[str, Any]:
        try:
            return svc.add_operation_from_edge(
                project_id=project_id,
                setup_id=req.setup_id,
                edge_id=req.edge_id,
                action=req.action,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/bind-geometry")
    def api_bind_geometry_to_operation(
        project_id: str,
        setup_id: str,
        op_id: str,
        req: BindGeometryRequest,
    ) -> dict[str, Any]:
        try:
            return svc.bind_geometry_to_operation(
                project_id=project_id,
                setup_id=setup_id,
                op_id=op_id,
                face_id=req.face_id,
                edge_id=req.edge_id,
                face_ids=req.face_ids,
                edge_chain_ids=req.edge_chain_ids,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/move")
    def api_move_operation(
        project_id: str,
        setup_id: str,
        op_id: str,
        req: MoveOperationRequest,
    ) -> dict[str, Any]:
        try:
            return svc.move_operation(
                project_id=project_id,
                setup_id=setup_id,
                op_id=op_id,
                direction=req.direction,
                target_index=req.target_index,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/operations")
    def api_add_operation(
        project_id: str,
        setup_id: str,
        req: AddOperationRequest,
    ) -> dict[str, Any]:
        try:
            return svc.add_operation(
                project_id=project_id,
                setup_id=setup_id,
                kind=req.kind,
                name=req.name,
                tool_id=req.tool_id,
                after_op_id=req.after_op_id,
                source_op_id=req.source_op_id,
                params=req.params,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/clone")
    def api_clone_operation(
        project_id: str,
        setup_id: str,
        op_id: str,
    ) -> dict[str, Any]:
        try:
            return svc.clone_operation(project_id=project_id, setup_id=setup_id, op_id=op_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/suppress")
    def api_suppress_operation(
        project_id: str,
        setup_id: str,
        op_id: str,
        req: SuppressOperationRequest,
    ) -> dict[str, Any]:
        try:
            return svc.set_operation_enabled(
                project_id=project_id,
                setup_id=setup_id,
                op_id=op_id,
                enabled=req.enabled,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}")
    def api_delete_operation(
        project_id: str,
        setup_id: str,
        op_id: str,
    ) -> dict[str, Any]:
        try:
            return svc.delete_operation(project_id=project_id, setup_id=setup_id, op_id=op_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/calculate")
    def api_calculate(project_id: str, setup_id: Optional[str] = None) -> dict[str, Any]:
        try:
            return svc.generate_toolpath(project_id, setup_id=setup_id).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/recalculate")
    def api_recalculate_operation(
        project_id: str,
        setup_id: str,
        op_id: str,
        updated_op: Optional[OperationSpec] = Body(default=None),
    ) -> dict[str, Any]:
        try:
            return svc.recalculate_operation(
                project_id=project_id,
                setup_id=setup_id,
                op_id=op_id,
                updated_op=updated_op,
            ).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.put("/api/projects/{project_id}/feed-optimization")
    def api_update_feed_optimization(project_id: str, config: FeedOptimizerConfig) -> dict[str, Any]:
        try:
            return svc.update_feed_optimization(project_id, config).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/apply-template/{template_id}")
    def api_apply_template(
        project_id: str,
        template_id: str,
        req: Optional[ApplyTemplateRequest] = Body(default=None),
    ) -> dict[str, Any]:
        try:
            r = req if req is not None else ApplyTemplateRequest()
            return svc.apply_template(
                project_id=project_id,
                template_id=template_id,
                setup_id=r.setup_id,
                replace_operations=r.replace_operations,
                material_override=r.material_override,
                adapt_geometry=r.adapt_geometry,
            ).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/nest")
    def api_nest_project(
        project_id: str,
        config: Optional[NestingConfig] = Body(default=None),
    ) -> dict[str, Any]:
        try:
            return svc.nest_project(project_id=project_id, config=config).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/economics")
    def api_project_economics(
        project_id: str,
        batch_size: int = Query(default=100, ge=1, le=1_000_000),
        machine_hourly_rate: float = Query(default=65.0, gt=0.0),
        setup_hourly_rate: float = Query(default=55.0, gt=0.0),
        setup_time_min_per_setup: float = Query(default=25.0, ge=0.0),
        part_load_unload_sec: float = Query(default=18.0, ge=0.0),
        tool_change_time_sec: float = Query(default=5.0, ge=0.0),
        material_price_per_kg: Optional[float] = Query(default=None, gt=0.0),
        scrap_allowance_pct: float = Query(default=2.0, ge=0.0, le=50.0),
        currency: str = Query(default="USD"),
        setup_id: Optional[str] = None,
    ) -> dict[str, Any]:
        try:
            params = CostParameters(
                batch_size=batch_size,
                machine_hourly_rate=machine_hourly_rate,
                setup_hourly_rate=setup_hourly_rate,
                setup_time_min_per_setup=setup_time_min_per_setup,
                part_load_unload_sec=part_load_unload_sec,
                tool_change_time_sec=tool_change_time_sec,
                material_price_per_kg=material_price_per_kg,
                scrap_allowance_pct=scrap_allowance_pct,
                currency=currency,
            )
            return svc.get_manufacturing_economics(
                project_id, cost_params=params, setup_id=setup_id
            ).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/setup-sheet", response_model=None)
    def api_setup_sheet(
        project_id: str,
        fmt: str = Query(default="html", alias="format"),
        setup_id: Optional[str] = None,
        lang: str = Query(default="en"),
        paper: str = Query(default="a4_landscape"),
        batch_size: int = Query(default=100, ge=1, le=1_000_000),
        machine_hourly_rate: float = Query(default=65.0, gt=0.0),
        currency: str = Query(default="USD"),
    ) -> Any:
        try:
            c_params = CostParameters(
                batch_size=batch_size,
                machine_hourly_rate=machine_hourly_rate,
                currency=currency,
            )
            res = svc.generate_setup_sheet(
                project_id,
                fmt=fmt,
                setup_id=setup_id,
                lang=lang,
                paper=paper,
                cost_params=c_params,
            )
            if isinstance(res, str):
                return HTMLResponse(content=res)
            return res.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/multichannel/{setup_id}/gantt")
    def api_multichannel_gantt(
        project_id: str,
        setup_id: str,
        ch2_azimuth_deg: float = Query(default=180.0),
        min_clearance_mm: float = Query(default=1.5),
    ) -> dict[str, Any]:
        try:
            return svc.get_multichannel_gantt(
                project_id,
                setup_id,
                ch2_azimuth_deg=ch2_azimuth_deg,
                min_clearance_mm=min_clearance_mm,
            ).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/multichannel/{setup_id}/balance")
    def api_multichannel_balance(
        project_id: str,
        setup_id: str,
        ch2_azimuth_deg: float = Query(default=180.0),
        min_clearance_mm: float = Query(default=1.5),
        apply_result: bool = Query(default=True),
    ) -> dict[str, Any]:
        try:
            return svc.balance_multichannel_setup(
                project_id,
                setup_id,
                ch2_azimuth_deg=ch2_azimuth_deg,
                min_clearance_mm=min_clearance_mm,
                apply_result=apply_result,
            ).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/simulate")
    def api_simulate(project_id: str, setup_id: Optional[str] = None) -> dict[str, Any]:
        try:
            return svc.simulate(project_id, setup_id=setup_id, include_mesh=True).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/simulation/{setup_id}")
    def api_simulation_payload(project_id: str, setup_id: str) -> dict[str, Any]:
        try:
            return svc.get_simulation_payload(project_id, setup_id).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/simulation/{setup_id}/deviation")
    def api_simulation_deviation(
        project_id: str,
        setup_id: str,
        tolerance_mm: float = 0.08,
    ) -> dict[str, Any]:
        try:
            return svc.get_deviation_map(project_id, setup_id, tolerance_mm=tolerance_mm)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/simulation/{setup_id}/step/{frame_idx}")
    def api_simulation_step_mesh(project_id: str, setup_id: str, frame_idx: int) -> dict[str, Any]:
        """Compute progressive material-removal 3D mesh at any exact animation frame (server-side Rust Dexel)."""
        try:
            return svc.get_simulation_step_mesh(project_id, setup_id, frame_idx, include_geometry=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/gcode")
    def api_postprocess(
        project_id: str,
        setup_id: Optional[str] = None,
        postprocessor: Optional[str] = None,
        preset: Optional[str] = None,
        arc_format: Optional[str] = None,
        retract_mode: Optional[str] = None,
        use_line_numbers: Optional[bool] = None,
        line_number_step: Optional[int] = None,
        hsm_smoothing_enabled: Optional[bool] = None,
        force_decimal_point: Optional[bool] = None,
        tool_change_style: Optional[str] = None,
        coolant_on_code: Optional[str] = None,
        coolant_off_code: Optional[str] = None,
        allow_draft: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        try:
            draft_flag = _strict_bool(
                allow_draft, False, "allow_draft", strict=True, allow_query_true=True
            )
            overrides = {
                "arc_format": arc_format,
                "retract_mode": retract_mode,
                "use_line_numbers": use_line_numbers,
                "line_number_step": line_number_step,
                "hsm_smoothing_enabled": hsm_smoothing_enabled,
                "force_decimal_point": force_decimal_point,
                "tool_change_style": tool_change_style,
                "coolant_on_code": coolant_on_code,
                "coolant_off_code": coolant_off_code,
            }
            p_cfg = {k: v for k, v in overrides.items() if v is not None}
            return svc.postprocess(
                project_id,
                setup_id=setup_id,
                postprocessor=postprocessor,
                post_config=p_cfg or None,
                preset=preset,
                allow_draft=draft_flag,
            ).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/gcode/preview")
    def api_preview_gcode(project_id: str, req: PostPreviewRequest) -> dict[str, Any]:
        try:
            draft_flag = _strict_bool(req.allow_draft, False, "allow_draft", strict=True)
            return svc.preview_postprocess(
                project_id,
                setup_id=req.setup_id,
                postprocessor=req.postprocessor,
                base_dialect=req.base_dialect,
                post_config=req.post_config,
                code_replacements=req.code_replacements,
                comment_banner=req.comment_banner,
                allow_draft=draft_flag,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/gcode/{setup_id}/download")
    def api_download_gcode(
        project_id: str,
        setup_id: str,
        postprocessor: Optional[str] = None,
        preset: Optional[str] = None,
        arc_format: Optional[str] = None,
        retract_mode: Optional[str] = None,
        use_line_numbers: Optional[bool] = None,
        line_number_step: Optional[int] = None,
        hsm_smoothing_enabled: Optional[bool] = None,
        force_decimal_point: Optional[bool] = None,
        tool_change_style: Optional[str] = None,
        coolant_on_code: Optional[str] = None,
        coolant_off_code: Optional[str] = None,
        allow_draft: Optional[str] = Query(default=None),
    ) -> PlainTextResponse:
        try:
            draft_flag = _strict_bool(
                allow_draft, False, "allow_draft", strict=True, allow_query_true=True
            )
            overrides = {
                "arc_format": arc_format,
                "retract_mode": retract_mode,
                "use_line_numbers": use_line_numbers,
                "line_number_step": line_number_step,
                "hsm_smoothing_enabled": hsm_smoothing_enabled,
                "force_decimal_point": force_decimal_point,
                "tool_change_style": tool_change_style,
                "coolant_on_code": coolant_on_code,
                "coolant_off_code": coolant_off_code,
            }
            p_cfg = {k: v for k, v in overrides.items() if v is not None}
            res = svc.postprocess(
                project_id,
                setup_id=setup_id,
                postprocessor=postprocessor,
                post_config=p_cfg or None,
                preset=preset,
                allow_draft=draft_flag,
            )
            if not res.setups:
                raise HTTPException(status_code=404, detail=f"Setup '{setup_id}' not found")
            s = res.setups[0]
            if (s.release_gate != "PASS" or not res.all_valid) and not draft_flag:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": "RELEASE_GATE_BLOCKED",
                        "release_gate": s.release_gate,
                        "reasons": s.release_gate_reasons,
                        "hint": "Pass allow_draft=true only for unverified draft inspection.",
                    },
                )
            fname = f"{project_id}_{setup_id}{s.file_extension}"
            headers = {
                "Content-Disposition": f'attachment; filename="{fname}"',
                "X-OpenCAM-Release-Gate": str(s.release_gate),
            }
            if draft_flag and s.release_gate != "PASS":
                headers["X-OpenCAM-Draft-Export"] = "true"
            return PlainTextResponse(content=s.gcode, headers=headers)
        except HTTPException:
            raise
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/swiss/presets")
    def api_swiss_presets() -> list[dict[str, Any]]:
        return svc.list_swiss_presets()

    @app.post("/api/swiss/plan-and-post")
    def api_swiss_plan_and_post(req: SwissPlanRequest) -> dict[str, Any]:
        try:
            return svc.plan_and_post_swiss(
                req.part_spec,
                machine_key=req.machine_key,
                dialect_override=req.dialect_override,
                channels_override=req.channels_override,
            ).model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/swiss/simulate")
    def api_swiss_simulate(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.simulate_swiss_multichannel(
                dict(req.get("channel_programs") or {}),
                dialect=str(req.get("dialect") or "citizen"),
                bar_diameter_mm=float(req.get("bar_diameter_mm", 16.0)),
                part_length_mm=float(req.get("part_length_mm", 58.0)),
                guide_bushing_enabled=_strict_bool(req.get("guide_bushing_enabled"), True, "guide_bushing_enabled"),
                guide_bushing_z_mm=float(req.get("guide_bushing_z_mm", 2.0)),
                max_stickout_mm=float(req["max_stickout_mm"]) if req.get("max_stickout_mm") is not None else None,
                material=str(req.get("material") or "steel_45"),
                safety_clearance_mm=float(req.get("safety_clearance_mm", 2.0)),
            ).model_dump()
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/impeller-5axis")
    def api_impeller_5axis(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_impeller_5axis(req).model_dump()
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/port-5axis")
    def api_port_5axis(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_port_5axis(req).model_dump()
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/wire-edm-4axis")
    def api_wire_edm_4axis(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_wire_edm_4axis(req).model_dump()
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/wire-edm-4axis/simulate-3d")
    def api_wire_edm_4axis_simulate_3d(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.simulate_wire_edm_3d(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/surface-comp-3d")
    def api_surface_comp_3d(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_surface_comp_3d(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/laser-plasma-5axis")
    def api_laser_plasma_5axis(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_laser_plasma_5axis(req).model_dump()
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/gear-skiving")
    def api_gear_skiving(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_gear_skiving(req).model_dump()
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/robotics/catalog")
    def api_robotics_catalog(
        brand: Optional[str] = Query(default=None),
        controller: Optional[str] = Query(default=None),
    ) -> list[dict[str, Any]]:
        return svc.list_robotics_catalog(brand=brand, controller=controller)

    @app.post("/api/robotics/kinematics/solve")
    def api_robotics_solve_kinematics(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            robot_key = str(req.get("robot_key") or "kuka_kr60_3")
            poses = list(req.get("poses") or [])
            return svc.solve_robotics_kinematics(
                robot_key,
                poses,
                external_axes=req.get("external_axes"),
                tool_length_mm=float(req.get("tool_length_mm", 140.0)),
                optimize_redundancy=_strict_bool(req.get("optimize_redundancy"), True, "optimize_redundancy"),
                avoid_singularities=_strict_bool(req.get("avoid_singularities"), True, "avoid_singularities"),
                custom_robot=req.get("custom_robot"),
                wrist_singularity_threshold_deg=float(req.get("wrist_singularity_threshold_deg", 8.0)),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/robotics/custom-kinematics/solve")
    def api_robotics_custom_kinematics_solve(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            custom_robot = dict(req.get("custom_robot") or {})
            poses = list(req.get("poses") or [])
            return svc.solve_robotics_custom_dh(
                custom_robot,
                poses,
                external_axes=req.get("external_axes"),
                tool_length_mm=float(req.get("tool_length_mm", 140.0)),
                tool_radius_mm=float(req.get("tool_radius_mm", 24.0)),
                obstacle_boxes=req.get("obstacle_boxes"),
                optimize_redundancy=_strict_bool(req.get("optimize_redundancy"), True, "optimize_redundancy"),
                avoid_singularities=_strict_bool(req.get("avoid_singularities"), True, "avoid_singularities"),
                wrist_singularity_threshold_deg=float(req.get("wrist_singularity_threshold_deg", 8.0)),
                check_collisions=_strict_bool(req.get("check_collisions"), True, "check_collisions"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/robotics/reachability")
    def api_robotics_reachability(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            robot_key = str(req.get("robot_key") or "kuka_kr60_3")
            center = tuple(float(v) for v in req.get("center_mm", [1100.0, 0.0, 650.0]))
            span = tuple(float(v) for v in req.get("span_mm", [900.0, 900.0, 600.0]))
            grid = tuple(int(v) for v in req.get("grid_counts", [5, 5, 4]))
            ori = tuple(float(v) for v in req.get("tool_orientation_deg", [0.0, 180.0, 0.0]))
            return svc.compute_robotics_reachability(
                robot_key,
                center_mm=(center[0], center[1], center[2]),
                span_mm=(span[0], span[1], span[2]),
                grid_counts=(grid[0], grid[1], grid[2]),
                tool_orientation_deg=(ori[0], ori[1], ori[2]),
                tool_length_mm=float(req.get("tool_length_mm", 140.0)),
                external_axes=req.get("external_axes"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError, IndexError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/robotics/check-collisions")
    def api_robotics_check_collisions(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            robot_key = str(req.get("robot_key") or "kuka_kr60_3")
            j_traj = list(req.get("joint_trajectory") or [])
            return svc.check_robotics_collisions(
                robot_key,
                j_traj,
                e1_trajectory_mm=req.get("e1_trajectory_mm"),
                external_axes=req.get("external_axes"),
                tool_length_mm=float(req.get("tool_length_mm", 140.0)),
                tool_radius_mm=float(req.get("tool_radius_mm", 24.0)),
                obstacle_boxes=req.get("obstacle_boxes"),
                check_self_collision=_strict_bool(req.get("check_self_collision"), True, "check_self_collision"),
                custom_robot=req.get("custom_robot"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/robotics/plan-and-post")
    def api_robotics_plan_and_post(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.plan_and_post_robotics(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/robotics/waam-thermal")
    def api_robotics_waam_thermal(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.plan_waam_thermal_and_overhang(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/robotics/verify-program")
    def api_robotics_verify_program(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            code = str(req.get("code") or "")
            dialect = str(req.get("dialect") or "krl")
            return svc.verify_robotics_program(
                code,
                dialect,
                secondary_files=req.get("secondary_files"),
            )
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/cad/presets")
    def api_cad_presets() -> list[dict[str, Any]]:
        return svc.list_cad_presets()

    @app.post("/api/cad/build")
    def api_cad_build(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            doc = req.get("document") if isinstance(req.get("document"), dict) else (req if "features" in req else None)
            return svc.build_cad_model(doc, preset_key=req.get("preset_key"))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cad/export")
    def api_cad_export(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            doc = req.get("document") if isinstance(req.get("document"), dict) else (req if "features" in req else None)
            return svc.export_cad_model(
                doc,
                preset_key=req.get("preset_key"),
                fmt=str(req.get("format") or "step"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cad/to-cam")
    def api_cad_to_cam(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            doc = req.get("document") if isinstance(req.get("document"), dict) else (req if "features" in req else None)
            return svc.cad_to_cam_project(
                doc,
                preset_key=req.get("preset_key"),
                machine_key=str(req.get("machine_key") or "auto"),
                postprocessor=req.get("postprocessor"),
                material=str(req.get("material") or "steel_45"),
                auto_calculate=_strict_bool(req.get("auto_calculate"), True, "auto_calculate"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/physics/analyze")
    def api_physics_analyze(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.analyze_cutting_physics(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/physics/optimize-load")
    def api_physics_optimize_load(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.optimize_cutting_load(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/probing/systems")
    def api_probing_systems() -> list[dict[str, Any]]:
        return svc.list_probing_systems()

    @app.post("/api/probing/generate")
    def api_probing_generate(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_probing_program(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/nesting/true-shape")
    def api_nesting_true_shape(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.run_true_shape_nesting(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/gcode/macro-expand")
    def api_gcode_macro_expand(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.expand_gcode_macro_b(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/gcode/simulate")
    def api_gcode_simulate(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.simulate_gcode_kinematic(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/adaptive-clearing")
    def api_cam_adaptive_clearing(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_adaptive_clearing(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/ipw-rest-machining")
    def api_cam_ipw_rest_machining(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.generate_multistage_ipw_rest(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cad/step-doctor")
    def api_cad_step_doctor(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.run_step_doctor(req)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cad/projections-2d")
    def api_cad_projections_2d(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.export_2d_projections(req)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cimco/inspect")
    def api_cimco_inspect(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.cimco_inspect_nc(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cimco/import-file")
    async def api_cimco_import_file(
        file: UploadFile = File(...),
        dialect: str = Query(default="auto"),
        material_key: str = Query(default="steel_45"),
        tool_diameter_mm: float = Query(default=10.0),
        run_tri_dexel: bool = Query(default=True),
    ) -> dict[str, Any]:
        try:
            raw = await file.read()
            text = raw.decode("utf-8", errors="replace")
            return svc.cimco_inspect_nc(
                {
                    "gcode": text,
                    "filename": file.filename or "uploaded.nc",
                    "dialect": dialect,
                    "material_key": material_key,
                    "tool_diameter_mm": tool_diameter_mm,
                    "run_tri_dexel": run_tri_dexel,
                }
            )
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cimco/diff")
    def api_cimco_diff(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.cimco_diff_nc(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cimco/live-edit")
    def api_cimco_live_edit(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.cimco_live_edit_nc(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/tooling/iso1832/catalog")
    def api_iso1832_catalog(
        iso_group: Optional[str] = Query(default=None),
        interface_type: Optional[str] = Query(default=None),
        operation_kind: Optional[str] = Query(default=None),
        query: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        return svc.get_iso1832_catalog(
            iso_group=iso_group,
            interface_type=interface_type,
            operation_kind=operation_kind,
            query=query,
        )

    @app.post("/api/tooling/iso1832/recommend")
    def api_iso1832_recommend(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.recommend_iso1832_tooling(req)
        except (ValueError, TypeError, KeyError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/tooling/iso1832/collision-check")
    def api_iso1832_collision_check(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.check_iso1832_holder_collision(req)
        except (ValueError, TypeError, KeyError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/tooling/iso1832/export")
    def api_iso1832_export(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.export_iso1832_toolset(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/tooling/iso1832/import")
    def api_iso1832_import(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.import_iso1832_toolset(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/tutorials")
    def api_list_tutorials(category: Optional[str] = Query(default=None)) -> dict[str, Any]:
        return svc.list_tutorials(category=category)

    @app.post("/api/tutorials/{tutorial_id}/run")
    def api_run_tutorial(tutorial_id: str) -> dict[str, Any]:
        try:
            return svc.run_tutorial(tutorial_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/entry-point")
    def api_set_entry_point(
        project_id: str,
        setup_id: str,
        op_id: str,
        req: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        try:
            return svc.set_operation_entry_point(project_id, setup_id, op_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/setups/{setup_id}/keep-out-zones")
    def api_list_keep_out_zones(project_id: str, setup_id: str) -> dict[str, Any]:
        try:
            return svc.list_keep_out_zones(project_id, setup_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/keep-out-zones")
    def api_upsert_keep_out_zone(
        project_id: str,
        setup_id: str,
        req: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        try:
            return svc.upsert_keep_out_zone(project_id, setup_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/projects/{project_id}/setups/{setup_id}/keep-out-zones/{zone_id}")
    def api_delete_keep_out_zone(project_id: str, setup_id: str, zone_id: str) -> dict[str, Any]:
        try:
            return svc.delete_keep_out_zone(project_id, setup_id, zone_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/ipw-transfer")
    def api_transfer_ipw_g54_g55(
        project_id: str,
        req: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        try:
            return svc.transfer_ipw_g54_to_g55(project_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cad/hole-cap")
    def api_cad_hole_cap(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.apply_hole_caps(req)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/5axis-tilt-rewind")
    def api_5axis_tilt_rewind(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.run_5axis_tilt_rewind(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/cam/boring-bar-check")
    def api_boring_bar_check(req: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            return svc.check_boring_bar(req)
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/trim-segments")
    def api_trim_toolpath_segments(
        project_id: str,
        setup_id: str,
        op_id: str,
        req: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        try:
            return svc.trim_operation_toolpath_segments(project_id, setup_id, op_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/parts/{part_id}/topology")
    def api_get_part_topology(
        part_id: str,
        include_triangles: bool = Query(default=True),
    ) -> dict[str, Any]:
        try:
            return svc.get_part_topology(part_id, include_triangles=include_triangles)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/parts/{part_id}/topology/select-chain")
    def api_select_part_edge_chain(
        part_id: str,
        req: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        try:
            return svc.select_part_edge_chain(
                part_id,
                seed_edge_id=int(req.get("seed_edge_id", 0)),
                mode=str(req.get("mode") or "tangent"),
                max_angle_deg=float(req.get("max_angle_deg", 25.0)),
                preferred_face_id=int(req["preferred_face_id"]) if req.get("preferred_face_id") is not None else None,
                endpoint_tol_mm=float(req.get("endpoint_tol_mm", 0.25)),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/fixtures/presets")
    def api_fixture_presets() -> list[dict[str, Any]]:
        return svc.list_fixture_presets()

    @app.get("/api/projects/{project_id}/setups/{setup_id}/fixture-assembly")
    def api_get_fixture_assembly(project_id: str, setup_id: str) -> dict[str, Any]:
        try:
            return svc.get_fixture_assembly(project_id, setup_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/fixture-assembly/components")
    def api_upsert_fixture_component(
        project_id: str,
        setup_id: str,
        req: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        try:
            return svc.upsert_fixture_component(project_id, setup_id, req)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/projects/{project_id}/setups/{setup_id}/fixture-assembly/components/{component_id}")
    def api_delete_fixture_component(
        project_id: str,
        setup_id: str,
        component_id: str,
    ) -> dict[str, Any]:
        try:
            return svc.delete_fixture_component(project_id, setup_id, component_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/fixture-assembly/snap")
    def api_snap_fixture_component(
        project_id: str,
        setup_id: str,
        req: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        try:
            return svc.snap_fixture_component_in_setup(
                project_id,
                setup_id,
                component_id=str(req.get("component_id") or ""),
                mode=str(req.get("mode") or "mate_to_table"),
                side=str(req.get("side") or "auto"),
                face_id=int(req["face_id"]) if req.get("face_id") is not None else None,
                clearance_mm=float(req.get("clearance_mm", 0.0)),
                table_z_mm=float(req["table_z_mm"]) if req.get("table_z_mm") is not None else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/setups/{setup_id}/fixture-assembly/check-collisions")
    def api_check_fixture_assembly_collisions(
        project_id: str,
        setup_id: str,
        req: dict[str, Any] = Body(default_factory=dict),
    ) -> dict[str, Any]:
        try:
            return svc.check_fixture_assembly_collisions_in_setup(
                project_id,
                setup_id,
                safety_margin_mm=float(req.get("safety_margin_mm", 0.5)),
                tool_radius_mm=float(req["tool_radius_mm"]) if req.get("tool_radius_mm") is not None else None,
                holder_radius_mm=float(req["holder_radius_mm"]) if req.get("holder_radius_mm") is not None else None,
                custom_frames=req.get("custom_frames"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/batch")
    def api_batch(req: BatchRequest) -> dict[str, Any]:
        try:
            batch_dir = svc.workspace_dir / f"batch_{uuid.uuid4().hex[:8]}"
            rep = svc.batch_variants(
                out_dir=batch_dir,
                variants=req.variants,
                count=req.count,
                render_snapshots=req.render_snapshots,
            )
            return rep.model_dump()
        except (ValueError, TypeError, ValidationError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    if _FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(str(_FRONTEND_DIR / "index.html"))

    return app


app = create_app()
