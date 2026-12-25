"""Model Context Protocol (MCP) server for OpenCAM (`opencam-mcp`).

Implements the open Model Context Protocol specification over JSON-RPC 2.0 with dual transports:
- `stdio` (newline-delimited JSON-RPC over stdin/stdout)
- `Streamable HTTP` (POST `/mcp` JSON-RPC endpoint, standalone or mounted into FastAPI)
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from opencam import __version__
from opencam.service import OpenCAMService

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
                    "postprocessor": {"type": "string", "enum": ["haas", "fanuc", "sinumerik"]},
                    "hex_bar_stock": {"type": "boolean", "default": False},
                    "engraving_text": {"type": "string", "default": "OC-2026"},
                    "use_g71": {"type": "boolean", "default": False},
                    "use_g76": {"type": "boolean", "default": False},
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
            "description": "Postprocess CLData into verified CNC G-code (.nc/.mpf) for HAAS, Fanuc, or Sinumerik controllers.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "postprocessor": {"type": "string", "enum": ["haas", "fanuc", "sinumerik"]},
                    "out_dir": {"type": "string", "description": "Optional directory to write .nc/.mpf files"},
                },
                "required": ["project_id"],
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
            "description": "List available clean-room CNC postprocessors (HAAS, Fanuc, Sinumerik).",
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
                    ]
                }
            elif method == "resources/read":
                uri = params.get("uri", "")
                if uri == "opencam://machines":
                    text = json.dumps(self.service.list_machines(), indent=2)
                elif uri == "opencam://postprocessors":
                    text = json.dumps(self.service.list_postprocessors(), indent=2)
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
        except Exception as exc:
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        s = self.service
        if name == "cam_import_step":
            return s.import_part(args["file_path"]).model_dump()
        if name == "cam_generate_reference_part":
            return s.generate_reference_part(
                family=args.get("family", "fitting"),
                params=args.get("params"),
                out_path=args.get("out_path"),
            ).model_dump()
        if name == "cam_plan_operations":
            return s.plan_operations(
                part_id=args["part_id"],
                machine_key=args.get("machine_key", "haas_sl30"),
                postprocessor=args.get("postprocessor"),
                hex_bar_stock=bool(args.get("hex_bar_stock", False)),
                engraving_text=str(args.get("engraving_text", "OC-2026")),
                use_g71=bool(args.get("use_g71", False)),
                use_g76=bool(args.get("use_g76", False)),
                program_base=int(args.get("program_base", 2021)),
            ).model_dump()
        if name == "cam_generate_toolpath":
            return s.generate_toolpath(
                project_id=args["project_id"],
                setup_id=args.get("setup_id"),
            ).model_dump()
        if name == "cam_simulate":
            return s.simulate(
                project_id=args["project_id"],
                setup_id=args.get("setup_id"),
                render_png_dir=args.get("render_png_dir"),
                include_mesh=False,
            ).model_dump()
        if name == "cam_postprocess":
            return s.postprocess(
                project_id=args["project_id"],
                setup_id=args.get("setup_id"),
                postprocessor=args.get("postprocessor"),
                out_dir=args.get("out_dir"),
            ).model_dump()
        if name == "cam_batch_variants":
            return s.batch_variants(
                out_dir=args["out_dir"],
                variants=args.get("variants"),
                count=int(args.get("count", 5)),
                render_snapshots=bool(args.get("render_snapshots", True)),
            ).model_dump()
        if name == "cam_list_machines":
            return {"machines": s.list_machines()}
        if name == "cam_list_postprocessors":
            return {"postprocessors": s.list_postprocessors()}
        if name == "cam_inspect_stcp":
            return s.inspect_stcp_file(args["file_path"]).model_dump()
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
