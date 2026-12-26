"""Model Context Protocol (MCP) server for OpenCAM (`opencam-mcp`).

Implements the open Model Context Protocol specification over JSON-RPC 2.0 with dual transports:
- `stdio` (newline-delimited JSON-RPC over stdin/stdout)
- `Streamable HTTP` (POST `/mcp` JSON-RPC endpoint, standalone or mounted into FastAPI)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from opencam import __version__
from opencam.cam import NestingConfig
from opencam.models import CostParameters
from opencam.service import OpenCAMService
from opencam.simulation.backplotter import SUPPORTED_BACKPLOT_DIALECTS

MCP_PROTOCOL_VERSION = "2025-03-26"


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "cam_import_step",
            "description": "Import a STEP/STL/DXF CAD file and run Automatic Feature Recognition (AFR: diameters, shoulders, grooves, ISO threads, hex flats, axial holes).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to .step/.stp/.stl/.dxf CAD file"},
                },
                "required": ["file_path"],
            },
        },
        {
            "name": "cam_generate_reference_part",
            "description": "Generate a clean parametric STEP benchmark part (fitting, shaft, flange, or pocket_plate) and run AFR.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "family": {
                        "type": "string",
                        "enum": ["fitting", "shaft", "flange", "pocket_plate"],
                        "default": "fitting",
                    },
                    "params": {"type": "object", "description": "Optional parametric dimension overrides"},
                    "out_path": {"type": "string", "description": "Optional output STEP file path"},
                },
            },
        },
        {
            "name": "cam_plan_operations",
            "description": "Build a complete multi-setup CNC process plan (.ocam.json) from an imported part_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Part identifier returned by cam_import_step"},
                    "machine_key": {"type": "string", "default": "haas_sl30"},
                    "postprocessor": {
                        "type": "string",
                        "description": "Controller postprocessor key (haas, fanuc, sinumerik, heidenhain, mazak, okuma, brother, syntec, or custom YAML key)",
                    },
                    "hex_bar_stock": {"type": "boolean", "default": False},
                    "engraving_text": {"type": "string", "default": "OC-2026"},
                    "use_g71": {"type": "boolean", "default": False},
                    "use_g76": {"type": "boolean", "default": False},
                    "use_tnrc": {"type": "boolean", "default": False},
                    "optimize_feedrates": {"type": "boolean", "default": False},
                    "program_base": {"type": "integer", "default": 2021},
                },
                "required": ["part_id"],
            },
        },
        {
            "name": "cam_generate_toolpath",
            "description": "Calculate CLData toolpaths (turning, grooving, threading, drilling, C-axis polar milling, 2.5D/3D OpenCAMLib milling) for a project.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "description": "Optional single setup filter"},
                },
                "required": ["project_id"],
            },
        },
        {
            "name": "cam_simulate",
            "description": "Run 3D Dexel material removal simulation and collision detection (rapid-in-stock, chuck collision), optionally rendering PNG previews.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "render_png_dir": {"type": "string", "description": "Optional directory for PNG verification snapshots"},
                },
                "required": ["project_id"],
            },
        },
        {
            "name": "cam_postprocess",
            "description": "Postprocess CLData into verified CNC G-code (.nc/.mpf/.eia/.min/.h) for any built-in or declarative YAML controller.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "postprocessor": {
                        "type": "string",
                        "description": "Postprocessor key (haas, fanuc, sinumerik, heidenhain, mazak, okuma, brother, syntec, or custom YAML key)",
                    },
                    "out_dir": {"type": "string", "description": "Optional directory to write NC files"},
                },
                "required": ["project_id"],
            },
        },
        {
            "name": "cam_backplot_gcode",
            "description": "Independently parse raw CNC G-code text or an NC file, reconstruct 3D toolpath frames, expand subprograms, validate arcs, and optionally compute a Rust Dexel stock removal mesh.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "gcode": {"type": "string", "description": "Raw NC G-code program text (provide gcode or file_path)"},
                    "file_path": {"type": "string", "description": "Optional path to an NC file to read and backplot"},
                    "dialect": {
                        "type": "string",
                        "enum": ["auto", *SUPPORTED_BACKPLOT_DIALECTS],
                        "default": "auto",
                    },
                    "machine_key": {"type": "string", "description": "Optional machine profile key"},
                    "include_mesh": {"type": "boolean", "default": False},
                    "arc_subdiv_deg": {"type": "number", "default": 15.0, "minimum": 2.0, "maximum": 90.0},
                    "max_call_depth": {"type": "integer", "default": 16, "minimum": 1, "maximum": 64},
                    "max_expanded_blocks": {"type": "integer", "default": 50000, "minimum": 100, "maximum": 500000},
                    "reset_g52_on_wcs_change": {"type": "boolean", "default": False},
                },
            },
        },
        {
            "name": "cam_estimate_economics",
            "description": "Calculate Extended Taylor tool life (Vc * T^n * f^a * ap^b = C), Palmgren-Miner edge wear, and single-part / batch manufacturing cost report.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "description": "Optional single setup filter"},
                    "batch_size": {"type": "integer", "default": 100, "minimum": 1, "maximum": 1000000},
                    "machine_hourly_rate": {"type": "number", "default": 65.0, "exclusiveMinimum": 0},
                    "setup_hourly_rate": {"type": "number", "default": 55.0, "exclusiveMinimum": 0},
                    "setup_time_min_per_setup": {"type": "number", "default": 25.0, "minimum": 0},
                    "part_load_unload_sec": {"type": "number", "default": 18.0, "minimum": 0},
                    "tool_change_time_sec": {"type": "number", "default": 5.0, "minimum": 0},
                    "material_price_per_kg": {"type": "number", "exclusiveMinimum": 0},
                    "scrap_allowance_pct": {"type": "number", "default": 2.0, "minimum": 0, "maximum": 50},
                    "currency": {"type": "string", "default": "USD"},
                    "tool_cost_overrides": {"type": "object"},
                },
                "required": ["project_id"],
            },
        },
        {
            "name": "cam_generate_setup_sheet",
            "description": "Generate a printable CNC shop-floor setup sheet (HTML or structured JSON) with tool list, WCS, cycle times, and Taylor Economics.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "format": {"type": "string", "enum": ["html", "json"], "default": "html"},
                    "setup_id": {"type": "string"},
                    "lang": {"type": "string", "enum": ["en", "ru"], "default": "en"},
                    "paper": {"type": "string", "enum": ["a4_landscape", "a4_portrait"], "default": "a4_landscape"},
                    "batch_size": {"type": "integer", "default": 100, "minimum": 1, "maximum": 1000000},
                    "machine_hourly_rate": {"type": "number", "default": 65.0, "exclusiveMinimum": 0},
                    "currency": {"type": "string", "default": "USD"},
                    "out_path": {"type": "string", "description": "Optional output file path to save the setup sheet"},
                },
                "required": ["project_id"],
            },
        },
        {
            "name": "cam_nest_project",
            "description": "Nest a project setup onto a multi-part fixture plate in single_wcs or multi_wcs mode with tool-change consolidation and NC verification.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "part_count": {"type": "integer", "default": 4, "minimum": 1, "maximum": 64},
                    "fill_sheet": {"type": "boolean", "default": False},
                    "sheet_width_mm": {"type": "number", "default": 400.0, "exclusiveMinimum": 0},
                    "sheet_depth_mm": {"type": "number", "default": 300.0, "exclusiveMinimum": 0},
                    "margin_x_mm": {"type": "number", "default": 10.0, "minimum": 0},
                    "margin_y_mm": {"type": "number", "default": 10.0, "minimum": 0},
                    "clearance_mm": {"type": "number", "default": 12.0, "minimum": 0},
                    "layout_mode": {"type": "string", "enum": ["grid", "compact_2d"], "default": "grid"},
                    "allowed_rotations_deg": {"type": "array", "items": {"type": "integer"}},
                    "output_mode": {"type": "string", "enum": ["single_wcs", "multi_wcs"], "default": "multi_wcs"},
                    "base_wcs": {"type": "string", "default": "G54"},
                    "consolidate_tools": {"type": "boolean", "default": True},
                    "z_safe_mm": {"type": "number", "default": 50.0, "exclusiveMinimum": 0},
                    "postprocessor": {"type": "string"},
                    "run_backplot": {"type": "boolean", "default": True},
                    "out_dir": {"type": "string", "description": "Optional directory to write the nested NC program"},
                },
                "required": ["project_id"],
            },
        },
        {
            "name": "cam_apply_template",
            "description": "Apply a reusable Machining Knowledge Base process template to a project setup with Kienzle regime recalculation and optional AFR geometry adaptation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "template_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "replace_operations": {"type": "boolean", "default": True},
                    "material_override": {"type": "string"},
                    "adapt_geometry": {"type": "boolean", "default": True},
                },
                "required": ["project_id", "template_id"],
            },
        },
        {
            "name": "cam_batch_variants",
            "description": "Run automated batch CAM generation (STEP -> AFR -> toolpaths -> simulation -> verified G-code -> PNG snapshots -> report) for N parametric variants.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "out_dir": {"type": "string"},
                    "count": {"type": "integer", "default": 5, "minimum": 1, "maximum": 25},
                    "variants": {"type": "array", "items": {"type": "object"}},
                    "render_snapshots": {"type": "boolean", "default": True},
                },
                "required": ["out_dir"],
            },
        },
        {
            "name": "cam_list_machines",
            "description": "List available built-in CNC machine kinematic profiles.",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "cam_list_postprocessors",
            "description": "List available clean-room CNC postprocessors (HAAS, Fanuc, Sinumerik, Heidenhain, Mazak, Okuma, Brother, Syntec, and custom YAML definitions).",
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "cam_inspect_stcp",
            "description": "Read-only inspection of .stcp container metadata (machine type and operations list).",
            "inputSchema": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
    ]


class OpenCAMMCPServer:
    """Protocol-compliant JSON-RPC 2.0 dispatcher for OpenCAM MCP tools."""

    def __init__(self, service: Optional[OpenCAMService] = None) -> None:
        self.service = service or OpenCAMService()
        self.tools = _tool_definitions()

    def handle_request(self, payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Process one JSON-RPC 2.0 message. Returns None for notifications without id."""
        req_id = payload.get("id")
        method = payload.get("method", "")
        params = payload.get("params") or {}

        if method == "notifications/initialized":
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": "opencam-mcp",
                        "version": __version__,
                    },
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tools}
            elif method == "resources/list":
                result = {
                    "resources": [
                        {
                            "uri": "opencam://machines",
                            "name": "CNC Machine Profiles",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "opencam://postprocessors",
                            "name": "CNC Postprocessors",
                            "mimeType": "application/json",
                        },
                        {
                            "uri": "opencam://templates",
                            "name": "Machining Process Templates",
                            "mimeType": "application/json",
                        },
                    ]
                }
            elif method == "resources/read":
                uri = params.get("uri", "")
                if uri == "opencam://machines":
                    text = json.dumps(self.service.list_machines(), indent=2)
                elif uri == "opencam://postprocessors":
                    text = json.dumps(self.service.list_postprocessors(), indent=2)
                elif uri == "opencam://templates":
                    text = json.dumps(self.service.list_library_templates(), indent=2)
                else:
                    raise ValueError(f"Unknown resource URI: {uri}")
                result = {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
            elif method == "tools/call":
                name = str(params.get("name", ""))
                args = params.get("arguments") or {}
                data = self._dispatch_tool(name, args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(data, indent=2)}],
                    "structuredContent": data,
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            if req_id is None:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except (ValueError, TypeError, ValidationError) as exc:
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
        except Exception as exc:
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    @staticmethod
    def _req_str(args: dict[str, Any], key: str) -> str:
        val = args.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            raise ValueError(f"Missing required parameter '{key}'")
        return str(val)

    @staticmethod
    def _opt_str(args: dict[str, Any], key: str, default: str) -> str:
        val = args.get(key)
        return default if val is None else str(val)

    @staticmethod
    def _opt_bool(args: dict[str, Any], key: str, default: bool) -> bool:
        val = args.get(key)
        return default if val is None else bool(val)

    @staticmethod
    def _opt_int(args: dict[str, Any], key: str, default: int) -> int:
        val = args.get(key)
        if val is None:
            return default
        if isinstance(val, bool):
            raise ValueError(f"Parameter '{key}' must be an integer, not boolean")
        return int(val)

    @staticmethod
    def _opt_float(args: dict[str, Any], key: str, default: float) -> float:
        val = args.get(key)
        if val is None:
            return default
        if isinstance(val, bool):
            raise ValueError(f"Parameter '{key}' must be a number, not boolean")
        return float(val)

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        if not isinstance(args, dict):
            raise ValueError("Tool 'arguments' must be a JSON object")
        s = self.service
        if name == "cam_import_step":
            return s.import_part(self._req_str(args, "file_path")).model_dump()
        if name == "cam_generate_reference_part":
            return s.generate_reference_part(
                family=self._opt_str(args, "family", "fitting"),
                params=args.get("params"),
                out_path=args.get("out_path"),
            ).model_dump()
        if name == "cam_plan_operations":
            return s.plan_operations(
                part_id=self._req_str(args, "part_id"),
                machine_key=self._opt_str(args, "machine_key", "haas_sl30"),
                postprocessor=args.get("postprocessor"),
                hex_bar_stock=self._opt_bool(args, "hex_bar_stock", False),
                engraving_text=self._opt_str(args, "engraving_text", "OC-2026"),
                use_g71=self._opt_bool(args, "use_g71", False),
                use_g76=self._opt_bool(args, "use_g76", False),
                use_tnrc=self._opt_bool(args, "use_tnrc", False),
                optimize_feedrates=self._opt_bool(args, "optimize_feedrates", False),
                program_base=self._opt_int(args, "program_base", 2021),
            ).model_dump()
        if name == "cam_generate_toolpath":
            return s.generate_toolpath(
                project_id=self._req_str(args, "project_id"),
                setup_id=args.get("setup_id"),
            ).model_dump()
        if name == "cam_simulate":
            return s.simulate(
                project_id=self._req_str(args, "project_id"),
                setup_id=args.get("setup_id"),
                render_png_dir=args.get("render_png_dir"),
                include_mesh=False,
            ).model_dump()
        if name == "cam_postprocess":
            return s.postprocess(
                project_id=self._req_str(args, "project_id"),
                setup_id=args.get("setup_id"),
                postprocessor=args.get("postprocessor"),
                out_dir=args.get("out_dir"),
            ).model_dump()
        if name == "cam_backplot_gcode":
            gcode_text = args.get("gcode")
            file_path = args.get("file_path")
            filename_hint: Optional[str] = None
            if (not gcode_text or not str(gcode_text).strip()) and file_path:
                p = Path(str(file_path))
                if not p.is_file():
                    raise ValueError(f"NC file not found: {p}")
                gcode_text = p.read_text(encoding="utf-8", errors="replace")
                filename_hint = p.name
            if not gcode_text or not str(gcode_text).strip():
                raise ValueError("Provide non-empty 'gcode' text or an existing 'file_path'")
            return s.backplot_gcode(
                str(gcode_text),
                dialect=self._opt_str(args, "dialect", "auto"),
                machine_key=args.get("machine_key"),
                include_mesh=self._opt_bool(args, "include_mesh", False),
                arc_subdiv_deg=self._opt_float(args, "arc_subdiv_deg", 15.0),
                stock_bounds=args.get("stock_bounds"),
                max_call_depth=self._opt_int(args, "max_call_depth", 16),
                max_expanded_blocks=self._opt_int(args, "max_expanded_blocks", 50000),
                reset_g52_on_wcs_change=self._opt_bool(args, "reset_g52_on_wcs_change", False),
                filename=filename_hint,
            ).model_dump()
        if name == "cam_estimate_economics":
            project_id = self._req_str(args, "project_id")
            cost_fields: dict[str, Any] = {}
            for key in (
                "batch_size",
                "machine_hourly_rate",
                "setup_hourly_rate",
                "setup_time_min_per_setup",
                "part_load_unload_sec",
                "tool_change_time_sec",
                "material_price_per_kg",
                "scrap_allowance_pct",
                "currency",
                "tool_cost_overrides",
            ):
                if key in args and args[key] is not None:
                    cost_fields[key] = args[key]
            if "currency" in cost_fields:
                cost_fields["currency"] = str(cost_fields["currency"]).strip().upper()
            cost_params = CostParameters(**cost_fields)
            return s.get_manufacturing_economics(
                project_id=project_id,
                cost_params=cost_params,
                setup_id=args.get("setup_id"),
            ).model_dump()
        if name == "cam_generate_setup_sheet":
            project_id = self._req_str(args, "project_id")
            fmt = self._opt_str(args, "format", "html").strip().lower()
            lang = self._opt_str(args, "lang", "en").strip().lower()
            paper = self._opt_str(args, "paper", "a4_landscape").strip().lower()
            currency = self._opt_str(args, "currency", "USD").strip().upper()
            cost_params = CostParameters(
                batch_size=self._opt_int(args, "batch_size", 100),
                machine_hourly_rate=self._opt_float(args, "machine_hourly_rate", 65.0),
                currency=currency,
            )
            res = s.generate_setup_sheet(
                project_id=project_id,
                fmt=fmt,
                setup_id=args.get("setup_id"),
                lang=lang,
                paper=paper,
                cost_params=cost_params,
            )
            out_file: Optional[str] = None
            out_path = args.get("out_path")
            if isinstance(res, str):
                if out_path:
                    p_out = Path(str(out_path))
                    p_out.parent.mkdir(parents=True, exist_ok=True)
                    p_out.write_text(res, encoding="utf-8")
                    out_file = str(p_out)
                return {
                    "project_id": project_id,
                    "format": "html",
                    "lang": lang,
                    "paper": paper,
                    "currency": currency,
                    "output_file": out_file,
                    "html_length": len(res),
                    "html": res,
                }
            data_dump = res.model_dump()
            if out_path:
                p_out = Path(str(out_path))
                p_out.parent.mkdir(parents=True, exist_ok=True)
                p_out.write_text(res.model_dump_json(indent=2), encoding="utf-8")
                out_file = str(p_out)
            return {
                "project_id": project_id,
                "format": "json",
                "lang": lang,
                "paper": paper,
                "currency": currency,
                "output_file": out_file,
                "setup_sheet": data_dump,
            }
        if name == "cam_nest_project":
            project_id = self._req_str(args, "project_id")
            cfg_fields: dict[str, Any] = {}
            for key in (
                "setup_id",
                "part_count",
                "fill_sheet",
                "sheet_width_mm",
                "sheet_depth_mm",
                "margin_x_mm",
                "margin_y_mm",
                "clearance_mm",
                "layout_mode",
                "allowed_rotations_deg",
                "output_mode",
                "base_wcs",
                "consolidate_tools",
                "z_safe_mm",
                "part_width_mm",
                "part_depth_mm",
                "tool_change_time_sec",
                "postprocessor",
                "run_backplot",
            ):
                if key in args and args[key] is not None:
                    cfg_fields[key] = args[key]
            cfg = NestingConfig(**cfg_fields)
            res = s.nest_project(project_id=project_id, config=cfg)
            payload = res.model_dump()
            out_dir = args.get("out_dir")
            if out_dir:
                proj = s.get_project(project_id)
                post_obj, _ = s._resolve_postprocessor(cfg.postprocessor or proj.postprocessor)
                p_out = Path(str(out_dir)) / f"{project_id}_{res.setup_id}_nested{post_obj.file_extension}"
                p_out.parent.mkdir(parents=True, exist_ok=True)
                p_out.write_text(res.gcode, encoding="utf-8")
                payload["output_file"] = str(p_out)
            return payload
        if name == "cam_apply_template":
            project_id = self._req_str(args, "project_id")
            template_id = self._req_str(args, "template_id")
            return s.apply_template(
                project_id=project_id,
                template_id=template_id,
                setup_id=args.get("setup_id"),
                replace_operations=self._opt_bool(args, "replace_operations", True),
                material_override=args.get("material_override"),
                adapt_geometry=self._opt_bool(args, "adapt_geometry", True),
            ).model_dump()
        if name == "cam_batch_variants":
            return s.batch_variants(
                out_dir=self._req_str(args, "out_dir"),
                variants=args.get("variants"),
                count=self._opt_int(args, "count", 5),
                render_snapshots=self._opt_bool(args, "render_snapshots", True),
            ).model_dump()
        if name == "cam_list_machines":
            return {"machines": s.list_machines()}
        if name == "cam_list_postprocessors":
            return {"postprocessors": s.list_postprocessors()}
        if name == "cam_inspect_stcp":
            return s.inspect_stcp_file(self._req_str(args, "file_path")).model_dump()
        raise ValueError(f"Unknown MCP tool: {name}")

    def run_stdio(self) -> int:
        """Run MCP server over stdio transport (newline-delimited JSON-RPC 2.0)."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_request(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        return 0


def create_mcp_router(mcp_server: OpenCAMMCPServer) -> APIRouter:
    """Create a FastAPI APIRouter implementing Streamable HTTP MCP transport (`/mcp`)."""
    router = APIRouter(tags=["MCP"])

    @router.post("/mcp")
    async def mcp_endpoint(request: Request) -> JSONResponse:
        body = await request.json()
        if isinstance(body, list):
            responses = [r for item in body if (r := mcp_server.handle_request(item)) is not None]
            return JSONResponse(content=responses)
        resp = mcp_server.handle_request(body)
        if resp is None:
            return JSONResponse(content={}, status_code=202)
        return JSONResponse(content=resp)

    @router.get("/mcp/health")
    async def mcp_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "server": "opencam-mcp",
            "version": __version__,
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "tools": [t["name"] for t in mcp_server.tools],
        }

    return router


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opencam-mcp", description="OpenCAM Model Context Protocol (MCP) server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8761)
    parser.add_argument("--workspace", default="out/mcp_workspace")
    args = parser.parse_args(argv)

    server = OpenCAMMCPServer(OpenCAMService(workspace_dir=args.workspace))
    if args.transport == "stdio":
        return server.run_stdio()

    import uvicorn
    from fastapi import FastAPI

    app = FastAPI(title="OpenCAM MCP Server", version=__version__)
    app.include_router(create_mcp_router(server))
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
