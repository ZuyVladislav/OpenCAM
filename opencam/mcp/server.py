"""Model Context Protocol (MCP) server for OpenCAM (`opencam-mcp`).

Implements the open Model Context Protocol specification over JSON-RPC 2.0 with dual transports:
- `stdio` (newline-delimited JSON-RPC over stdin/stdout)
- `Streamable HTTP` (POST `/mcp` JSON-RPC endpoint, standalone or mounted into FastAPI)

Provides 100% parity with all OpenCAM REST `/api/*` endpoints via `REST_TO_MCP_MAP`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from opencam import __version__
from opencam.cam import NestingConfig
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
from opencam.simulation.backplotter import SUPPORTED_BACKPLOT_DIALECTS

MCP_PROTOCOL_VERSION = "2025-03-26"

# Complete 1-to-1 mapping from every REST (METHOD, path) endpoint to its MCP tool name.
REST_TO_MCP_MAP: dict[tuple[str, str], str] = {
    ("GET", "/api/health"): "cam_health",
    ("GET", "/api/machines"): "cam_list_machines",
    ("GET", "/api/machines/catalog"): "cam_machine_catalog_search",
    ("POST", "/api/machines/catalog/{key}/activate"): "cam_machine_catalog_activate",
    ("GET", "/api/machines/builder/templates"): "cam_machine_builder_templates",
    ("POST", "/api/machines/builder/validate"): "cam_machine_builder_validate",
    ("POST", "/api/machines/builder/register"): "cam_machine_builder_register",
    ("POST", "/api/machines/builder/import-step"): "cam_machine_builder_import_step",
    ("GET", "/api/materials"): "cam_list_materials",
    ("POST", "/api/materials"): "cam_upsert_material",
    ("DELETE", "/api/materials/{material_key}"): "cam_delete_material",
    ("POST", "/api/cutting-calc"): "cam_cutting_calc",
    ("GET", "/api/libraries/tools"): "cam_lib_list_tools",
    ("POST", "/api/libraries/tools"): "cam_lib_upsert_tool",
    ("POST", "/api/libraries/tools/batch"): "cam_lib_upsert_tools_batch",
    ("POST", "/api/libraries/tools/import"): "cam_lib_import_tools",
    ("GET", "/api/libraries/tools/export"): "cam_lib_export_tools",
    ("DELETE", "/api/libraries/tools/{tool_id}"): "cam_lib_delete_tool",
    ("GET", "/api/libraries/holders"): "cam_lib_list_holders",
    ("POST", "/api/libraries/holders"): "cam_lib_upsert_holder",
    ("POST", "/api/libraries/holders/batch"): "cam_lib_upsert_holders_batch",
    ("POST", "/api/libraries/holders/import"): "cam_lib_import_holders",
    ("GET", "/api/libraries/holders/export"): "cam_lib_export_holders",
    ("DELETE", "/api/libraries/holders/{holder_id}"): "cam_lib_delete_holder",
    ("GET", "/api/libraries/machines"): "cam_lib_list_machines",
    ("POST", "/api/libraries/machines"): "cam_lib_upsert_machine",
    ("DELETE", "/api/libraries/machines/{machine_key}"): "cam_lib_delete_machine",
    ("GET", "/api/libraries/templates"): "cam_lib_list_templates",
    ("POST", "/api/libraries/templates"): "cam_lib_save_or_upsert_template",
    ("DELETE", "/api/libraries/templates/{template_id}"): "cam_lib_delete_template",
    ("GET", "/api/postprocessors"): "cam_list_postprocessors",
    ("GET", "/api/postprocessors/definitions"): "cam_list_post_definitions",
    ("POST", "/api/postprocessors/definitions"): "cam_upsert_post_definition",
    ("DELETE", "/api/postprocessors/definitions/{key}"): "cam_delete_post_definition",
    ("GET", "/api/postprocessors/definitions/{key}/export"): "cam_export_post_definition",
    ("GET", "/api/postprocessors/presets"): "cam_list_post_presets",
    ("POST", "/api/gcode/verify-iso"): "cam_verify_iso_gcode",
    ("POST", "/api/gcode/backplot"): "cam_backplot_gcode",
    ("POST", "/api/gcode/macro-expand"): "cam_expand_macro_b",
    ("POST", "/api/gcode/simulate"): "cam_simulate_gcode",
    ("POST", "/api/parts/upload"): "cam_import_step",
    ("POST", "/api/parts/generate"): "cam_generate_reference_part",
    ("GET", "/api/parts/{part_id}/mesh"): "cam_get_part_mesh",
    ("GET", "/api/parts/{part_id}/topology"): "cam_get_part_topology",
    ("POST", "/api/parts/{part_id}/topology/select-chain"): "cam_select_edge_chain",
    ("GET", "/api/fixtures/presets"): "cam_fixture_presets",
    ("GET", "/api/projects/{project_id}/setups/{setup_id}/fixture-assembly"): "cam_get_fixture_assembly",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/fixture-assembly/components"): "cam_upsert_fixture_component",
    ("DELETE", "/api/projects/{project_id}/setups/{setup_id}/fixture-assembly/components/{component_id}"): "cam_delete_fixture_component",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/fixture-assembly/snap"): "cam_snap_fixture_component",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/fixture-assembly/check-collisions"): "cam_check_fixture_assembly_collisions",
    ("POST", "/api/projects/plan"): "cam_plan_operations",
    ("GET", "/api/projects/{project_id}"): "cam_get_project",
    ("POST", "/api/projects/import"): "cam_import_project",
    ("PUT", "/api/projects/{project_id}"): "cam_update_project",
    ("PUT", "/api/projects/{project_id}/setups/{setup_id}"): "cam_update_setup",
    ("POST", "/api/projects/{project_id}/operations/from-face"): "cam_add_operation_from_face",
    ("POST", "/api/projects/{project_id}/operations/from-edge"): "cam_add_operation_from_edge",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/bind-geometry"): "cam_bind_geometry_to_operation",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/move"): "cam_move_operation",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations"): "cam_add_operation",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/clone"): "cam_clone_operation",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/suppress"): "cam_suppress_operation",
    ("DELETE", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}"): "cam_delete_operation",
    ("POST", "/api/projects/{project_id}/calculate"): "cam_generate_toolpath",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/recalculate"): "cam_recalculate_operation",
    ("PUT", "/api/projects/{project_id}/feed-optimization"): "cam_update_feed_optimization",
    ("POST", "/api/projects/{project_id}/apply-template/{template_id}"): "cam_apply_template",
    ("POST", "/api/projects/{project_id}/nest"): "cam_nest_project",
    ("GET", "/api/projects/{project_id}/economics"): "cam_estimate_economics",
    ("GET", "/api/projects/{project_id}/setup-sheet"): "cam_generate_setup_sheet",
    ("GET", "/api/projects/{project_id}/multichannel/{setup_id}/gantt"): "cam_multichannel_gantt",
    ("POST", "/api/projects/{project_id}/multichannel/{setup_id}/balance"): "cam_multichannel_balance",
    ("POST", "/api/projects/{project_id}/simulate"): "cam_simulate",
    ("GET", "/api/projects/{project_id}/simulation/{setup_id}"): "cam_get_simulation_payload",
    ("GET", "/api/projects/{project_id}/simulation/{setup_id}/deviation"): "cam_get_deviation_map",
    ("GET", "/api/projects/{project_id}/simulation/{setup_id}/step/{frame_idx}"): "cam_simulation_step_mesh",
    ("GET", "/api/projects/{project_id}/gcode"): "cam_postprocess",
    ("POST", "/api/projects/{project_id}/gcode/preview"): "cam_preview_postprocess",
    ("GET", "/api/projects/{project_id}/gcode/{setup_id}/download"): "cam_download_gcode",
    ("GET", "/api/projects/{project_id}/tools/export"): "cam_export_project_tools",
    ("GET", "/api/swiss/presets"): "cam_swiss_presets",
    ("POST", "/api/swiss/plan-and-post"): "cam_swiss_plan_and_post",
    ("POST", "/api/swiss/simulate"): "cam_swiss_simulate",
    ("POST", "/api/cam/impeller-5axis"): "cam_generate_impeller_5axis",
    ("POST", "/api/cam/port-5axis"): "cam_generate_port_5axis",
    ("POST", "/api/cam/wire-edm-4axis"): "cam_generate_wire_edm_4axis",
    ("POST", "/api/cam/wire-edm-4axis/simulate-3d"): "cam_simulate_wire_edm_3d",
    ("POST", "/api/cam/surface-comp-3d"): "cam_generate_surface_comp_3d",
    ("POST", "/api/cam/laser-plasma-5axis"): "cam_generate_laser_plasma_5axis",
    ("POST", "/api/cam/gear-skiving"): "cam_generate_gear_skiving",
    ("POST", "/api/cam/adaptive-clearing"): "cam_adaptive_clearing",
    ("POST", "/api/cam/ipw-rest-machining"): "cam_ipw_rest_machining",
    ("POST", "/api/cad/step-doctor"): "cam_step_doctor",
    ("POST", "/api/cad/projections-2d"): "cam_cad_projections_2d",
    ("POST", "/api/cimco/inspect"): "cam_cimco_inspect",
    ("POST", "/api/cimco/import-file"): "cam_cimco_import_file",
    ("POST", "/api/cimco/diff"): "cam_cimco_diff",
    ("POST", "/api/cimco/live-edit"): "cam_cimco_live_edit",
    ("GET", "/api/tooling/iso1832/catalog"): "cam_iso1832_catalog",
    ("POST", "/api/tooling/iso1832/recommend"): "cam_iso1832_recommend",
    ("POST", "/api/tooling/iso1832/collision-check"): "cam_iso1832_collision_check",
    ("POST", "/api/tooling/iso1832/export"): "cam_iso1832_export",
    ("POST", "/api/tooling/iso1832/import"): "cam_iso1832_import",
    ("GET", "/api/tutorials"): "cam_list_tutorials",
    ("POST", "/api/tutorials/{tutorial_id}/run"): "cam_run_tutorial",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/entry-point"): "cam_set_entry_point",
    ("GET", "/api/projects/{project_id}/setups/{setup_id}/keep-out-zones"): "cam_list_keep_out_zones",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/keep-out-zones"): "cam_upsert_keep_out_zone",
    ("DELETE", "/api/projects/{project_id}/setups/{setup_id}/keep-out-zones/{zone_id}"): "cam_delete_keep_out_zone",
    ("POST", "/api/projects/{project_id}/ipw-transfer"): "cam_transfer_ipw_g54_g55",
    ("POST", "/api/cad/hole-cap"): "cam_hole_cap",
    ("POST", "/api/cam/5axis-tilt-rewind"): "cam_5axis_tilt_rewind",
    ("POST", "/api/cam/boring-bar-check"): "cam_boring_bar_check",
    ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/trim-segments"): "cam_trim_toolpath_segments",
    ("GET", "/api/robotics/catalog"): "cam_robotics_catalog",
    ("POST", "/api/robotics/kinematics/solve"): "cam_robotics_solve_kinematics",
    ("POST", "/api/robotics/custom-kinematics/solve"): "cam_robotics_custom_kinematics_solve",
    ("POST", "/api/robotics/reachability"): "cam_robotics_reachability",
    ("POST", "/api/robotics/check-collisions"): "cam_robotics_check_collisions",
    ("POST", "/api/robotics/plan-and-post"): "cam_robotics_plan_and_post",
    ("POST", "/api/robotics/waam-thermal"): "cam_robotics_waam_thermal",
    ("POST", "/api/robotics/verify-program"): "cam_robotics_verify_program",
    ("GET", "/api/cad/presets"): "cam_cad_presets",
    ("POST", "/api/cad/build"): "cam_cad_build",
    ("POST", "/api/cad/export"): "cam_cad_export",
    ("POST", "/api/cad/to-cam"): "cam_cad_to_cam",
    ("POST", "/api/physics/analyze"): "cam_physics_analyze",
    ("POST", "/api/physics/optimize-load"): "cam_physics_optimize_load",
    ("GET", "/api/probing/systems"): "cam_probing_systems",
    ("POST", "/api/probing/generate"): "cam_probing_generate",
    ("POST", "/api/nesting/true-shape"): "cam_true_shape_nesting",
    ("POST", "/api/batch"): "cam_batch_variants",
}


def _schema(props: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    s: dict[str, Any] = {"type": "object", "properties": props or {}}
    if required:
        s["required"] = required
    return s


def _tool_definitions() -> list[dict[str, Any]]:
    post_override_props: dict[str, Any] = {
        "preset": {"type": "string"},
        "arc_format": {"type": "string", "enum": ["R", "IJK"]},
        "retract_mode": {"type": "string"},
        "use_line_numbers": {"type": "boolean"},
        "line_number_step": {"type": "integer"},
        "hsm_smoothing_enabled": {"type": "boolean"},
        "force_decimal_point": {"type": "boolean"},
        "tool_change_style": {"type": "string"},
        "coolant_on_code": {"type": "string"},
        "coolant_off_code": {"type": "string"},
    }
    return [
        # --- System & Discovery ---
        {
            "name": "cam_health",
            "description": "Return OpenCAM engine version, Rust simulation availability, and counts of machines and postprocessors.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_list_machines",
            "description": "List available built-in and user CNC machine kinematic profiles.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_list_postprocessors",
            "description": "List available clean-room CNC postprocessors (HAAS, Fanuc, Sinumerik, Heidenhain, Mazak, Okuma, Brother, Syntec, Balt-System, and custom YAML definitions).",
            "inputSchema": _schema(),
        },
        # --- Machine Catalog (500+ Digital Twins) & Machine Builder ---
        {
            "name": "cam_machine_catalog_search",
            "description": "Search and filter the modular catalog of 500+ CNC machine digital twins by brand, kind, controller, travels, or keyword.",
            "inputSchema": _schema(
                {
                    "brand": {"type": "string"},
                    "kind": {"type": "string"},
                    "controller": {"type": "string"},
                    "query": {"type": "string"},
                    "min_x": {"type": "number"},
                    "min_od": {"type": "number"},
                    "limit": {"type": "integer", "default": 50, "minimum": 1, "maximum": 500},
                    "offset": {"type": "integer", "default": 0, "minimum": 0},
                }
            ),
        },
        {
            "name": "cam_machine_catalog_activate",
            "description": "Activate any digital twin from the 500+ CNC machine catalog, generating its MachineProfile, YAML definition, and 3D kinematic tree.",
            "inputSchema": _schema(
                {"key": {"type": "string", "description": "Catalog machine key (e.g. 'stan_500v_5x', 'haas_umc750_ss')"}},
                required=["key"],
            ),
        },
        {
            "name": "cam_machine_builder_templates",
            "description": "Return starter YAML templates for the OpenCAM Machine Builder (3-axis, 5-axis trunnion, mill-turn).",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_machine_builder_validate",
            "description": "Validate a custom YAML/JSON CNC machine definition and return its kinematic node/collision summary.",
            "inputSchema": _schema(
                {
                    "content": {"type": "string", "description": "YAML or JSON machine definition text"},
                    "format": {"type": "string", "enum": ["auto", "yaml", "json"], "default": "auto"},
                },
                required=["content"],
            ),
        },
        {
            "name": "cam_machine_builder_register",
            "description": "Validate and register a custom YAML/JSON CNC machine profile into the active runtime registry.",
            "inputSchema": _schema(
                {
                    "content": {"type": "string", "description": "YAML or JSON machine definition text"},
                    "format": {"type": "string", "enum": ["auto", "yaml", "json"], "default": "auto"},
                },
                required=["content"],
            ),
        },
        {
            "name": "cam_machine_builder_import_step",
            "description": "Import a custom STEP machine assembly (.step/.stp), extract solid bodies into a 3D kinematic collision tree, and register the digital twin.",
            "inputSchema": _schema(
                {
                    "file_path": {"type": "string", "description": "Path to .step/.stp machine assembly file"},
                    "machine_key": {"type": "string"},
                    "machine_name": {"type": "string"},
                    "manufacturer": {"type": "string", "default": "Custom STEP"},
                    "kind": {"type": "string", "default": "mill_3axis"},
                    "default_postprocessor": {"type": "string", "default": "fanuc"},
                    "role_overrides": {"type": "object"},
                    "include_meshes": {"type": "boolean", "default": False},
                },
                required=["file_path"],
            ),
        },
        # --- Materials & Cutting Calculator ---
        {
            "name": "cam_list_materials",
            "description": "List all built-in GOST/DIN/AISI and custom workpiece materials with Kienzle kc1.1 constants.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_upsert_material",
            "description": "Create or update a custom workpiece material specification in the user library.",
            "inputSchema": _schema(
                {"material": {"type": "object", "description": "MaterialSpec JSON object"}},
                required=["material"],
            ),
        },
        {
            "name": "cam_delete_material",
            "description": "Delete a custom material from the user library by material_key.",
            "inputSchema": _schema({"material_key": {"type": "string"}}, required=["material_key"]),
        },
        {
            "name": "cam_cutting_calc",
            "description": "Calculate recommended Vc, RPM, feedrate, MRR, Kienzle cutting force, spindle torque, and power load.",
            "inputSchema": _schema(
                {
                    "tool": {"type": "object", "description": "ToolSpec JSON object"},
                    "material": {"type": "string", "default": "steel_45"},
                    "machine_key": {"type": "string", "default": "haas_sl30"},
                    "diameter_mm": {"type": "number", "exclusiveMinimum": 0},
                    "ap_mm": {"type": "number", "default": 2.0, "exclusiveMinimum": 0},
                    "ae_mm": {"type": "number", "exclusiveMinimum": 0},
                    "vc_override": {"type": "number", "exclusiveMinimum": 0},
                    "feed_override": {"type": "number", "exclusiveMinimum": 0},
                },
                required=["tool"],
            ),
        },
        # --- Libraries CRUD: Tools, Holders, Machines, Templates ---
        {
            "name": "cam_lib_list_tools",
            "description": "List all tools in the persistent user tool library.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_lib_upsert_tool",
            "description": "Create or update a ToolSpec in the user tool library.",
            "inputSchema": _schema({"tool": {"type": "object"}}, required=["tool"]),
        },
        {
            "name": "cam_lib_upsert_tools_batch",
            "description": "Batch create or update multiple ToolSpec records in the user tool library.",
            "inputSchema": _schema(
                {"tools": {"type": "array", "items": {"type": "object"}}},
                required=["tools"],
            ),
        },
        {
            "name": "cam_lib_import_tools",
            "description": "Import tools into the user library from JSON or CSV text.",
            "inputSchema": _schema(
                {
                    "content": {"type": "string"},
                    "format": {"type": "string", "default": "auto"},
                    "merge": {"type": "boolean", "default": True},
                    "strict": {"type": "boolean", "default": False},
                },
                required=["content"],
            ),
        },
        {
            "name": "cam_lib_export_tools",
            "description": "Export the user tool library as JSON or CSV text.",
            "inputSchema": _schema({"format": {"type": "string", "enum": ["json", "csv"], "default": "json"}}),
        },
        {
            "name": "cam_lib_delete_tool",
            "description": "Delete a tool from the user tool library by tool_id.",
            "inputSchema": _schema({"tool_id": {"type": "string"}}, required=["tool_id"]),
        },
        {
            "name": "cam_lib_list_holders",
            "description": "List all tool holders (BT40/HSK-A63/VDI/BMT) in the user library.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_lib_upsert_holder",
            "description": "Create or update a HolderSpec in the user holder library.",
            "inputSchema": _schema({"holder": {"type": "object"}}, required=["holder"]),
        },
        {
            "name": "cam_lib_upsert_holders_batch",
            "description": "Batch create or update multiple HolderSpec records in the user library.",
            "inputSchema": _schema(
                {"holders": {"type": "array", "items": {"type": "object"}}},
                required=["holders"],
            ),
        },
        {
            "name": "cam_lib_import_holders",
            "description": "Import tool holders into the user library from JSON or CSV text.",
            "inputSchema": _schema(
                {
                    "content": {"type": "string"},
                    "format": {"type": "string", "default": "auto"},
                    "merge": {"type": "boolean", "default": True},
                    "strict": {"type": "boolean", "default": False},
                },
                required=["content"],
            ),
        },
        {
            "name": "cam_lib_export_holders",
            "description": "Export the user holder library as JSON or CSV text.",
            "inputSchema": _schema({"format": {"type": "string", "enum": ["json", "csv"], "default": "json"}}),
        },
        {
            "name": "cam_lib_delete_holder",
            "description": "Delete a holder from the user library by holder_id.",
            "inputSchema": _schema({"holder_id": {"type": "string"}}, required=["holder_id"]),
        },
        {
            "name": "cam_lib_list_machines",
            "description": "List all built-in and user-library CNC machines.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_lib_upsert_machine",
            "description": "Create or update a MachineProfile in the user machine library.",
            "inputSchema": _schema({"machine": {"type": "object"}}, required=["machine"]),
        },
        {
            "name": "cam_lib_delete_machine",
            "description": "Delete a custom machine from the user library by machine_key.",
            "inputSchema": _schema({"machine_key": {"type": "string"}}, required=["machine_key"]),
        },
        {
            "name": "cam_lib_list_templates",
            "description": "List all reusable Machining Knowledge Base process templates.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_lib_save_or_upsert_template",
            "description": "Save an existing project setup as a reusable process template (provide project_id + name) or upsert a ProcessTemplateSpec object directly.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "name": {"type": "string"},
                    "template_id": {"type": "string"},
                    "description": {"type": "string"},
                    "category": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "template": {"type": "object", "description": "Direct ProcessTemplateSpec JSON object"},
                }
            ),
        },
        {
            "name": "cam_lib_delete_template",
            "description": "Delete a custom process template from the user library by template_id.",
            "inputSchema": _schema({"template_id": {"type": "string"}}, required=["template_id"]),
        },
        # --- Postprocessor Builder & G-code Audit ---
        {
            "name": "cam_list_post_definitions",
            "description": "List all declarative YAML/JSON custom postprocessor definitions.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_upsert_post_definition",
            "description": "Create or update a declarative postprocessor definition from YAML/JSON text or JSON object.",
            "inputSchema": _schema(
                {
                    "content": {"type": "string"},
                    "format": {"type": "string", "enum": ["auto", "yaml", "json"], "default": "auto"},
                    "definition": {"type": "object"},
                }
            ),
        },
        {
            "name": "cam_delete_post_definition",
            "description": "Delete a declarative custom postprocessor definition by key.",
            "inputSchema": _schema({"key": {"type": "string"}}, required=["key"]),
        },
        {
            "name": "cam_export_post_definition",
            "description": "Export a built-in or custom postprocessor definition as YAML or JSON.",
            "inputSchema": _schema(
                {
                    "key": {"type": "string"},
                    "format": {"type": "string", "enum": ["yaml", "json"], "default": "yaml"},
                },
                required=["key"],
            ),
        },
        {
            "name": "cam_list_post_presets",
            "description": "List all built-in PostProcessorConfig shop-floor presets.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_verify_iso_gcode",
            "description": "Run independent ISO-6983 / RS-274D modal, arc-geometry, G41/G42, and axis-limit verification on raw G-code.",
            "inputSchema": _schema(
                {
                    "gcode": {"type": "string"},
                    "dialect": {"type": "string", "default": "haas"},
                    "machine_key": {"type": "string"},
                },
                required=["gcode"],
            ),
        },
        {
            "name": "cam_backplot_gcode",
            "description": "Independently parse raw CNC G-code text or an NC file, reconstruct 3D toolpath frames, expand subprograms, validate arcs, and optionally compute a Rust Dexel stock removal mesh.",
            "inputSchema": _schema(
                {
                    "gcode": {"type": "string", "description": "Raw NC G-code program text (provide gcode or file_path)"},
                    "file_path": {"type": "string", "description": "Optional path to an NC file to read and backplot"},
                    "dialect": {
                        "type": "string",
                        "enum": ["auto", *SUPPORTED_BACKPLOT_DIALECTS],
                        "default": "auto",
                    },
                    "machine_key": {"type": "string"},
                    "include_mesh": {"type": "boolean", "default": False},
                    "arc_subdiv_deg": {"type": "number", "default": 15.0, "minimum": 2.0, "maximum": 90.0},
                    "stock_bounds": {"type": "object"},
                    "max_call_depth": {"type": "integer", "default": 16, "minimum": 1, "maximum": 64},
                    "max_expanded_blocks": {"type": "integer", "default": 50000, "minimum": 100, "maximum": 500000},
                    "reset_g52_on_wcs_change": {"type": "boolean", "default": False},
                }
            ),
        },
        # --- CAD Parts & Geometry ---
        {
            "name": "cam_import_step",
            "description": "Import a STEP/STL/OBJ/PLY/DXF CAD file and run Automatic Feature Recognition (AFR: diameters, shoulders, grooves, ISO threads, hex flats, holes, pockets, bosses, fillets, chamfers).",
            "inputSchema": _schema(
                {"file_path": {"type": "string", "description": "Path to .step/.stp/.stl/.dxf CAD file"}},
                required=["file_path"],
            ),
        },
        {
            "name": "cam_generate_reference_part",
            "description": "Generate a clean parametric STEP benchmark part (fitting, shaft, flange, pocket_plate, sculpted_mold, multi_face_prism, or impeller_cone) and run AFR.",
            "inputSchema": _schema(
                {
                    "family": {
                        "type": "string",
                        "enum": [
                            "fitting",
                            "shaft",
                            "flange",
                            "pocket_plate",
                            "sculpted_mold",
                            "multi_face_prism",
                            "impeller_cone",
                        ],
                        "default": "fitting",
                    },
                    "params": {"type": "object"},
                    "out_path": {"type": "string"},
                }
            ),
        },
        {
            "name": "cam_get_part_mesh",
            "description": "Return triangulated 3D mesh, B-Rep edge polylines, and face/edge catalog for an imported part_id.",
            "inputSchema": _schema(
                {
                    "part_id": {"type": "string"},
                    "include_geometry": {"type": "boolean", "default": False, "description": "Include full vertex/index arrays"},
                },
                required=["part_id"],
            ),
        },
        # --- Projects, Setups & Interactive B-Rep / Operation CRUD ---
        {
            "name": "cam_plan_operations",
            "description": "Build a complete multi-setup CNC process plan (.ocam.json) from an imported part_id.",
            "inputSchema": _schema(
                {
                    "part_id": {"type": "string"},
                    "machine_key": {"type": "string", "default": "haas_sl30"},
                    "postprocessor": {"type": "string"},
                    "hex_bar_stock": {"type": "boolean", "default": False},
                    "engraving_text": {"type": "string", "default": "OC-2026"},
                    "use_g71": {"type": "boolean", "default": False},
                    "use_g76": {"type": "boolean", "default": False},
                    "use_tnrc": {"type": "boolean", "default": False},
                    "optimize_feedrates": {"type": "boolean", "default": False},
                    "feed_optimization": {"type": "object"},
                    "program_base": {"type": "integer", "default": 2021},
                },
                required=["part_id"],
            ),
        },
        {
            "name": "cam_get_project",
            "description": "Retrieve the complete ProjectSpec JSON (setups, tools, operations, metadata) by project_id.",
            "inputSchema": _schema({"project_id": {"type": "string"}}, required=["project_id"]),
        },
        {
            "name": "cam_import_project",
            "description": "Register an existing ProjectSpec JSON document into the active session.",
            "inputSchema": _schema({"project": {"type": "object"}}, required=["project"]),
        },
        {
            "name": "cam_update_project",
            "description": "Replace/update an active ProjectSpec JSON document by project_id.",
            "inputSchema": _schema(
                {"project_id": {"type": "string"}, "project": {"type": "object"}},
                required=["project_id", "project"],
            ),
        },
        {
            "name": "cam_update_setup",
            "description": "Update setup WCS (G54..G59), material, stock dimensions, per-side allowances, stickout, or G54 datum origin.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "wcs_code": {"type": "string"},
                    "material": {"type": "string"},
                    "stock_kind": {"type": "string"},
                    "stock_diameter": {"type": "number"},
                    "stock_width": {"type": "number"},
                    "stock_depth": {"type": "number"},
                    "stock_height": {"type": "number"},
                    "face_allowance": {"type": "number"},
                    "radial_allowance": {"type": "number"},
                    "allow_x_pos": {"type": "number"},
                    "allow_x_neg": {"type": "number"},
                    "allow_y_pos": {"type": "number"},
                    "allow_y_neg": {"type": "number"},
                    "allow_z_top": {"type": "number"},
                    "allow_z_bottom": {"type": "number"},
                    "stickout_mm": {"type": "number"},
                    "chuck_z_limit": {"type": "number"},
                    "datum_x": {"type": "number"},
                    "datum_y": {"type": "number"},
                    "datum_z": {"type": "number"},
                    "datum_preset": {"type": "string"},
                    "datum_face_id": {"type": "integer"},
                },
                required=["project_id", "setup_id"],
            ),
        },
        {
            "name": "cam_add_operation_from_face",
            "description": "Create a CAM operation automatically from a picked B-Rep face_id (face, pocket, contour, hole, 3+2 tilted plane).",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "default": "setup_1"},
                    "face_id": {"type": "integer"},
                    "action": {"type": "string"},
                },
                required=["project_id", "face_id"],
            ),
        },
        {
            "name": "cam_add_operation_from_edge",
            "description": "Create a CAM operation (chamfer, deburr, contour) automatically from a picked B-Rep edge_id.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "default": "setup_1"},
                    "edge_id": {"type": "integer"},
                    "action": {"type": "string"},
                },
                required=["project_id", "edge_id"],
            ),
        },
        {
            "name": "cam_bind_geometry_to_operation",
            "description": "Bind or constrain an existing operation to picked B-Rep face_id(s) or edge/chain IDs (supports Shift+Click multi-face and tangent/loop edge chains).",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "op_id": {"type": "string"},
                    "face_id": {"type": "integer"},
                    "edge_id": {"type": "integer"},
                    "face_ids": {"type": "array", "items": {"type": "integer"}},
                    "edge_chain_ids": {"type": "array", "items": {"type": "integer"}},
                },
                required=["project_id", "setup_id", "op_id"],
            ),
        },
        {
            "name": "cam_add_operation",
            "description": "Add a new CAM operation (including Rest Machining from source_op_id) to a project setup.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "kind": {"type": "string"},
                    "name": {"type": "string"},
                    "tool_id": {"type": "string"},
                    "after_op_id": {"type": "string"},
                    "source_op_id": {"type": "string"},
                    "params": {"type": "object"},
                },
                required=["project_id", "setup_id", "kind"],
            ),
        },
        {
            "name": "cam_clone_operation",
            "description": "Clone an existing operation inside a project setup.",
            "inputSchema": _schema(
                {"project_id": {"type": "string"}, "setup_id": {"type": "string"}, "op_id": {"type": "string"}},
                required=["project_id", "setup_id", "op_id"],
            ),
        },
        {
            "name": "cam_move_operation",
            "description": "Reorder an operation inside a project setup by direction ('up'/'down') or target_index.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "op_id": {"type": "string"},
                    "direction": {"type": "string", "enum": ["up", "down"]},
                    "target_index": {"type": "integer"},
                },
                required=["project_id", "setup_id", "op_id"],
            ),
        },
        {
            "name": "cam_suppress_operation",
            "description": "Enable or suppress (deactivate) an operation in a project setup.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "op_id": {"type": "string"},
                    "enabled": {"type": "boolean"},
                },
                required=["project_id", "setup_id", "op_id", "enabled"],
            ),
        },
        {
            "name": "cam_delete_operation",
            "description": "Delete an operation from a project setup.",
            "inputSchema": _schema(
                {"project_id": {"type": "string"}, "setup_id": {"type": "string"}, "op_id": {"type": "string"}},
                required=["project_id", "setup_id", "op_id"],
            ),
        },
        {
            "name": "cam_generate_toolpath",
            "description": "Calculate CLData toolpaths (turning, grooving, threading, drilling, C-axis polar milling, 2.5D/3D/5-axis milling) for a project.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_recalculate_operation",
            "description": "Recalculate a single operation with sibling CLData caching, optionally applying updated OperationSpec parameters.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "op_id": {"type": "string"},
                    "updated_op": {"type": "object"},
                },
                required=["project_id", "setup_id", "op_id"],
            ),
        },
        {
            "name": "cam_update_feed_optimization",
            "description": "Configure intelligent feedrate optimization (pre-corner braking, concave arc compensation, air-cut speedup) on a project.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "config": {"type": "object", "description": "FeedOptimizerConfig JSON object"},
                },
                required=["project_id", "config"],
            ),
        },
        {
            "name": "cam_apply_template",
            "description": "Apply a reusable Machining Knowledge Base process template to a project setup with Kienzle regime recalculation and optional AFR geometry adaptation.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "template_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "replace_operations": {"type": "boolean", "default": True},
                    "material_override": {"type": "string"},
                    "adapt_geometry": {"type": "boolean", "default": True},
                },
                required=["project_id", "template_id"],
            ),
        },
        {
            "name": "cam_nest_project",
            "description": "Nest a project setup onto a multi-part fixture plate in single_wcs or multi_wcs mode with tool-change consolidation and NC verification.",
            "inputSchema": _schema(
                {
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
                    "out_dir": {"type": "string"},
                },
                required=["project_id"],
            ),
        },
        # --- Economics, Setup Sheet & Multi-Channel ---
        {
            "name": "cam_estimate_economics",
            "description": "Calculate Extended Taylor tool life (Vc * T^n * f^a * ap^b = C), Palmgren-Miner edge wear, and single-part / batch manufacturing cost report.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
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
                required=["project_id"],
            ),
        },
        {
            "name": "cam_generate_setup_sheet",
            "description": "Generate a printable CNC shop-floor setup sheet (HTML or structured JSON) with tool list, WCS, cycle times, and Taylor Economics.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "format": {"type": "string", "enum": ["html", "json"], "default": "html"},
                    "setup_id": {"type": "string"},
                    "lang": {"type": "string", "enum": ["en", "ru"], "default": "en"},
                    "paper": {"type": "string", "enum": ["a4_landscape", "a4_portrait"], "default": "a4_landscape"},
                    "batch_size": {"type": "integer", "default": 100, "minimum": 1, "maximum": 1000000},
                    "machine_hourly_rate": {"type": "number", "default": 65.0, "exclusiveMinimum": 0},
                    "currency": {"type": "string", "default": "USD"},
                    "out_path": {"type": "string"},
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_multichannel_gantt",
            "description": "Compute dual-turret / multi-channel WAITM synchronization Gantt chart and turret-to-turret clearance report.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "ch2_azimuth_deg": {"type": "number", "default": 180.0},
                    "min_clearance_mm": {"type": "number", "default": 1.5},
                },
                required=["project_id", "setup_id"],
            ),
        },
        {
            "name": "cam_multichannel_balance",
            "description": "Auto-balance operations across dual-turret channels with WAITM sync marks and collision clearance verification.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "ch2_azimuth_deg": {"type": "number", "default": 180.0},
                    "min_clearance_mm": {"type": "number", "default": 1.5},
                    "apply_result": {"type": "boolean", "default": True},
                },
                required=["project_id", "setup_id"],
            ),
        },
        # --- Simulation, Deviation & Progressive Step ---
        {
            "name": "cam_simulate",
            "description": "Run 3D Dexel/Voxel material removal simulation and BVH collision detection, optionally rendering PNG previews.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "render_png_dir": {"type": "string"},
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_get_simulation_payload",
            "description": "Retrieve detailed simulation result (frames, collisions, deviation summary, kinematic assembly) for a setup.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "include_mesh": {"type": "boolean", "default": False},
                    "include_frames": {"type": "boolean", "default": False},
                },
                required=["project_id", "setup_id"],
            ),
        },
        {
            "name": "cam_get_deviation_map",
            "description": "Compute 3D Gouge / In-Tolerance / Rest Stock deviation map (IPW vs target STEP) at a requested tolerance_mm.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "tolerance_mm": {"type": "number", "default": 0.08, "exclusiveMinimum": 0},
                    "include_vertex_colors": {"type": "boolean", "default": False},
                },
                required=["project_id", "setup_id"],
            ),
        },
        {
            "name": "cam_simulation_step_mesh",
            "description": "Compute progressive Live IPW material-removal 3D stock state at an exact animation frame_idx.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "frame_idx": {"type": "integer", "minimum": 0},
                    "include_geometry": {"type": "boolean", "default": False},
                },
                required=["project_id", "setup_id", "frame_idx"],
            ),
        },
        # --- Postprocessing, Live Preview, Download & Tool Export ---
        {
            "name": "cam_postprocess",
            "description": "Postprocess CLData into verified CNC G-code (.nc/.mpf/.eia/.min/.h) for any built-in or declarative YAML controller.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "postprocessor": {"type": "string"},
                    "out_dir": {"type": "string"},
                    "allow_draft": {"type": "boolean", "default": False},
                    **post_override_props,
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_preview_postprocess",
            "description": "Preview live G-code output and ISO-6983 verification for in-flight Postprocessor Builder configuration edits.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "postprocessor": {"type": "string"},
                    "base_dialect": {"type": "string"},
                    "post_config": {"type": "object"},
                    "code_replacements": {"type": "object"},
                    "comment_banner": {"type": "string"},
                    "allow_draft": {"type": "boolean", "default": False},
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_download_gcode",
            "description": "Generate and return downloadable NC program text and suggested filename for a specific setup_id.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "postprocessor": {"type": "string"},
                    "out_path": {"type": "string"},
                    "allow_draft": {"type": "boolean", "default": False},
                    **post_override_props,
                },
                required=["project_id", "setup_id"],
            ),
        },
        {
            "name": "cam_export_project_tools",
            "description": "Export the project's active tool table as CSV or JSON.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "format": {"type": "string", "enum": ["csv", "json"], "default": "csv"},
                },
                required=["project_id"],
            ),
        },
        # --- Swiss-Type Multi-Channel Automatic Lathes ---
        {
            "name": "cam_swiss_presets",
            "description": "List Swiss-Type multi-channel sliding-headstock lathe presets (Citizen Cincom, Star SR, Tsugami, Sinumerik 3-channel).",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_swiss_plan_and_post",
            "description": "Plan 2- or 3-channel Swiss-Type turning with guide bushing, gang tool post, sub-spindle pickoff & 3D IPW transfer CH1->CH2, synchronization Gantt, and verified multi-channel NC programs ($1/$2/$3).",
            "inputSchema": _schema(
                {
                    "machine_key": {"type": "string", "default": "citizen_l20_xii"},
                    "dialect_override": {"type": "string", "enum": ["citizen", "star", "tsugami", "sinumerik"]},
                    "channels_override": {"type": "integer", "enum": [2, 3]},
                    "part_spec": {"type": "object", "description": "SwissPartSpec JSON fields (bar_diameter_mm, part_length_mm, guide_bushing_enabled, turned_steps, cross_holes, back_drill_diameter_mm, etc.)"},
                }
            ),
        },
        {
            "name": "cam_swiss_simulate",
            "description": "Simulate 2-3CH Swiss-Type NC programs ($1/$2/$3) for sync marks (WAITM/!L/M210), deadlocks, dynamic channel-to-channel collisions, and physical guide-bushing deflection/clearance.",
            "inputSchema": _schema(
                {
                    "channel_programs": {"type": "object", "description": "Map of channel keys ('$1', '$2', '$3') to NC program strings"},
                    "dialect": {"type": "string", "enum": ["citizen", "star", "tsugami", "sinumerik"], "default": "citizen"},
                    "bar_diameter_mm": {"type": "number", "default": 16.0},
                    "part_length_mm": {"type": "number", "default": 58.0},
                    "guide_bushing_enabled": {"type": "boolean", "default": True},
                    "guide_bushing_z_mm": {"type": "number", "default": 2.0},
                    "max_stickout_mm": {"type": "number"},
                    "material": {"type": "string", "default": "steel_45"},
                    "safety_clearance_mm": {"type": "number", "default": 2.0},
                },
                required=["channel_programs"],
            ),
        },
        # --- 5-Axis Impeller / Blisk & Port Machining ---
        {
            "name": "cam_generate_impeller_5axis",
            "description": "Generate collision-free 5-axis impeller/blisk toolpaths with main & splitter blades, narrowed subchannel roughing, blade_flank/swarf finishing, hub finish & root fillet verified via Rust TriangleBvh, TriDexelStock & 5X auto-tilt/rewind.",
            "inputSchema": _schema(
                {
                    "spec": {"type": "object", "description": "ImpellerSpec JSON fields (blade_count, splitter_blades, splitter_start_ratio, flank_mode, tool_taper_half_angle_deg, root_fillet_radius_mm, enable_tridexel_verify, dialect, etc.)"},
                }
            ),
        },
        {
            "name": "cam_generate_port_5axis",
            "description": "Generate dual-end 5-axis curved internal port / cylinder-head machining toolpath (inlet + outlet spiral halves with overlap) audited for shank collisions via Rust TriangleBvh.",
            "inputSchema": _schema(
                {
                    "spec": {"type": "object", "description": "PortMachiningSpec JSON fields (port_length_mm, bend_angle_deg, inlet/throat/outlet radii, tool_diameter_mm, shank_diameter_mm, overlap_mm, dialect)"},
                }
            ),
        },
        # --- Special Shop Strategies (4X Wire EDM, 5X Laser/Plasma, Gear Skiving) ---
        {
            "name": "cam_generate_wire_edm_4axis",
            "description": "Generate 4-axis XYUV Wire EDM synchronized upper/lower contour path with taper, tabs, skim passes, and Fanuc/AgieCharmilles/Mitsubishi/Sodick postprocessing.",
            "inputSchema": _schema(
                {
                    "spec": {"type": "object", "description": "WireEdm4AxisSpec JSON fields (lower_contour, upper_contour, z_upper_mm, taper_deg, skim_passes, tab_width_mm, sync_mode, dialect)"},
                }
            ),
        },
        {
            "name": "cam_simulate_wire_edm_3d",
            "description": "Simulate 4-axis XYUV Wire EDM in 3D: ruled cut surface between XY and UV guides, workpiece/slug split meshes, exact slug volume & center of mass, glue-tab retention vs free slug drop, taper & U/V axis limit verification.",
            "inputSchema": _schema(
                {
                    "spec": {"type": "object", "description": "WireEdm4AxisSpec JSON fields"},
                    "cut_tabs": {"type": "boolean", "default": False, "description": "Cut retention tabs to simulate free slug drop"},
                }
            ),
        },
        {
            "name": "cam_generate_surface_comp_3d",
            "description": "Generate 3D/5X finishing NC with 3D surface-normal cutter radius compensation (Fanuc/Haas G41.2/G42.2 I/J/K D, Sinumerik CUT3DF A4/B4/C4, Heidenhain LN NX/NY/NZ) + G40 cancel, ISO-6983 audit & normal-offset simulation.",
            "inputSchema": _schema(
                {
                    "mode": {"type": "string", "enum": ["3d_spiral", "3d_steep_shallow", "5axis_flowline"], "default": "3d_spiral"},
                    "dialect": {"type": "string", "enum": ["fanuc", "haas", "sinumerik", "heidenhain"], "default": "fanuc"},
                    "comp_3d_side": {"type": "string", "enum": ["left", "right"], "default": "left"},
                    "tool_diameter_mm": {"type": "number", "default": 10.0},
                    "comp_3d_radius_mm": {"type": "number"},
                    "surface_amplitude_mm": {"type": "number", "default": 8.0},
                }
            ),
        },
        {
            "name": "cam_generate_laser_plasma_5axis",
            "description": "Generate 5-axis surface-normal Laser/Plasma cutting toolpath (tube cutout, dome, cone, freeform) with pierce dwell, standoff, and corner power modulation.",
            "inputSchema": _schema(
                {
                    "spec": {"type": "object", "description": "LaserPlasma5AxisSpec JSON fields (process, surface_kind, surface_radius_mm, cutout_radius_mm, standoff_mm, pierce_height_mm, cut_power_w, assist_gas, dialect)"},
                }
            ),
        },
        {
            "name": "cam_generate_gear_skiving",
            "description": "Compute GOST 13755-81 involute gear geometry (external/internal, spur/helical) and generate synchronized multi-pass 5-axis/mill-turn Gear Skiving NC code.",
            "inputSchema": _schema(
                {
                    "spec": {"type": "object", "description": "GearSkivingSpec JSON fields (module_mm, teeth_work, teeth_tool, helix_angle_work_deg, helix_angle_tool_deg, profile_shift_x, internal, face_width_mm, radial_passes, dialect)"},
                }
            ),
        },
        # --- Industrial Robotics CAM (6-8 Axis Kinematics, Reachability & Collision) ---
        {
            "name": "cam_robotics_catalog",
            "description": "List industrial 6-axis robots from the parametric YAML catalog (KUKA, ABB, Fanuc, Yaskawa, UR) with DH parameters and external axis limits.",
            "inputSchema": _schema(
                {
                    "brand": {"type": "string"},
                    "controller": {"type": "string", "enum": ["krl", "rapid", "fanuc_ls", "inform", "urscript"]},
                }
            ),
        },
        {
            "name": "cam_robotics_solve_kinematics",
            "description": "Solve 6-8X robot DH inverse kinematics (standard/custom DH, E1/E2 rail/turntable or 2-axis Tilt-Rotary Positioner) with damped wrist singularity avoidance.",
            "inputSchema": _schema(
                {
                    "robot_key": {"type": "string", "default": "kuka_kr60_3"},
                    "poses": {"type": "array", "items": {"type": "object"}},
                    "external_axes": {"type": "object"},
                    "custom_robot": {"type": "object"},
                    "tool_length_mm": {"type": "number", "default": 140.0},
                    "optimize_redundancy": {"type": "boolean", "default": True},
                    "avoid_singularities": {"type": "boolean", "default": True},
                    "wrist_singularity_threshold_deg": {"type": "number", "default": 8.0},
                },
                required=["poses"],
            ),
        },
        {
            "name": "cam_robotics_custom_kinematics_solve",
            "description": "Solve non-standard 6-8X DH robot kinematics (non-orthogonal axes, offset wrists, custom base/tool frames, 2-axis E1+E2 tilt-rotary positioner) with damped singularity redistribution & Rust TriangleBvh collision audit.",
            "inputSchema": _schema(
                {
                    "custom_robot": {"type": "object", "description": "CustomRobotDHConfig JSON fields (dh, base_frame_pose, tool_frame_pose, joint_limits_deg, link_radii_mm)"},
                    "poses": {"type": "array", "items": {"type": "object"}},
                    "external_axes": {"type": "object"},
                    "tool_length_mm": {"type": "number", "default": 140.0},
                    "tool_radius_mm": {"type": "number", "default": 24.0},
                    "obstacle_boxes": {"type": "array", "items": {"type": "object"}},
                    "optimize_redundancy": {"type": "boolean", "default": True},
                    "avoid_singularities": {"type": "boolean", "default": True},
                    "wrist_singularity_threshold_deg": {"type": "number", "default": 8.0},
                    "check_collisions": {"type": "boolean", "default": True},
                },
                required=["poses"],
            ),
        },
        {
            "name": "cam_robotics_reachability",
            "description": "Compute 3D workspace reachability and Yoshikawa manipulability map for an industrial robot.",
            "inputSchema": _schema(
                {
                    "robot_key": {"type": "string", "default": "kuka_kr60_3"},
                    "center_mm": {"type": "array", "items": {"type": "number"}},
                    "span_mm": {"type": "array", "items": {"type": "number"}},
                    "grid_counts": {"type": "array", "items": {"type": "integer"}},
                    "tool_orientation_deg": {"type": "array", "items": {"type": "number"}},
                    "tool_length_mm": {"type": "number", "default": 140.0},
                    "external_axes": {"type": "object"},
                }
            ),
        },
        {
            "name": "cam_robotics_check_collisions",
            "description": "Audit 6-8X robot link capsules against cell fixtures/obstacles and self via native Rust TriangleBvh.",
            "inputSchema": _schema(
                {
                    "robot_key": {"type": "string", "default": "kuka_kr60_3"},
                    "joint_trajectory": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                    "e1_trajectory_mm": {"type": "array", "items": {"type": "number"}},
                    "external_axes": {"type": "object"},
                    "tool_length_mm": {"type": "number", "default": 140.0},
                    "tool_radius_mm": {"type": "number", "default": 24.0},
                    "obstacle_boxes": {"type": "array", "items": {"type": "object"}},
                    "check_self_collision": {"type": "boolean", "default": True},
                },
                required=["joint_trajectory"],
            ),
        },
        {
            "name": "cam_robotics_plan_and_post",
            "description": "Generate 6-8X robotic manufacturing toolpath (milling, welding with weave, WAAM/DED, grinding, painting), solve DH IK with singularity avoidance, audit Rust BVH collisions, and post to KUKA KRL / ABB RAPID / Fanuc LS / Yaskawa INFORM / URScript.",
            "inputSchema": _schema(
                {
                    "spec": {"type": "object", "description": "RoboticsProcessSpec JSON fields (robot_key, process, dialect, external_axes, workpiece_center_mm, waam_layers, weave_amplitude_mm, include_reachability_map, etc.)"},
                }
            ),
        },
        {
            "name": "cam_robotics_waam_thermal",
            "description": "Analytical 5-axis WAAM/DED thermal interpass control (Q=eta*U*I/v, radiation+convection+conduction cooling, automatic G04 P.. / WAIT SEC cooling dwells) and support-free overhang detection/5X tilt compensation.",
            "inputSchema": _schema(
                {
                    "spec": {"type": "object", "description": "WaamThermalOverhangSpec JSON fields (alloy, layers, arc_voltage_v, arc_current_a, max_interpass_temp_c, wall_flare_angle_deg, max_overhang_deg, cnc_dialect, etc.)"},
                }
            ),
        },
        {
            "name": "cam_robotics_verify_program",
            "description": "Independently verify generated robot controller code (KUKA KRL, ABB RAPID, Fanuc LS, Yaskawa INFORM, URScript) for structure, motion commands, quaternion norm, and balanced I/O.",
            "inputSchema": _schema(
                {
                    "code": {"type": "string"},
                    "dialect": {"type": "string", "enum": ["krl", "rapid", "fanuc_ls", "inform", "urscript"]},
                    "secondary_files": {"type": "object"},
                },
                required=["code", "dialect"],
            ),
        },
        # --- Built-in Parametric 2D/3D CAD Modeler (OpenCASCADE) ---
        {
            "name": "cam_cad_presets",
            "description": "List built-in parametric 2D/3D CAD modeler presets (flange bracket, revolved stepped shaft, pocketed housing, clamp fixture).",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_cad_build",
            "description": "Solve 2D parametric sketch constraints and evaluate 3D OpenCASCADE feature tree (Extrude, Cut, Revolve, Fillet, Chamfer, Hole, Boolean, Patterns) into B-Rep metrics and WebGL mesh.",
            "inputSchema": _schema(
                {
                    "preset_key": {"type": "string"},
                    "document": {"type": "object", "description": "CadDocument JSON with parameters, sketches, and 3D features"},
                }
            ),
        },
        {
            "name": "cam_cad_export",
            "description": "Build parametric CAD model and export to STEP, IGES, or STL.",
            "inputSchema": _schema(
                {
                    "preset_key": {"type": "string"},
                    "document": {"type": "object"},
                    "format": {"type": "string", "enum": ["step", "iges", "stl"], "default": "step"},
                }
            ),
        },
        {
            "name": "cam_cad_to_cam",
            "description": "One-click CAD-to-CAM bridge: build OpenCASCADE B-Rep from parametric document, export STEP, import into OpenCAM, run AFR, plan operations, and calculate toolpaths.",
            "inputSchema": _schema(
                {
                    "preset_key": {"type": "string"},
                    "document": {"type": "object"},
                    "machine_key": {"type": "string", "default": "auto"},
                    "postprocessor": {"type": "string"},
                    "material": {"type": "string", "default": "steel_45"},
                    "auto_calculate": {"type": "boolean", "default": True},
                }
            ),
        },
        # --- Cutting Physics (Kienzle / Tool Deflection / Altintas SLD / Constant-Load Feed) ---
        {
            "name": "cam_physics_analyze",
            "description": "Compute Kienzle cutting forces (kc1.1/mc), spindle torque/power, cantilever tool deflection (F*L^3/3EI), and Altintas-Budak chatter Stability Lobe Diagram (SLD) with sweet-spot RPM.",
            "inputSchema": _schema(
                {
                    "material_key": {"type": "string", "default": "steel_45"},
                    "process_kind": {"type": "string", "enum": ["milling", "turning"], "default": "milling"},
                    "milling_mode": {"type": "string", "enum": ["climb", "conventional"], "default": "climb"},
                    "tool_diameter_mm": {"type": "number", "default": 12.0},
                    "flutes": {"type": "integer", "default": 4},
                    "overhang_mm": {"type": "number", "default": 45.0},
                    "tool_material": {"type": "string", "enum": ["carbide", "hss", "cermet", "steel_shank"], "default": "carbide"},
                    "ap_mm": {"type": "number", "default": 4.0},
                    "ae_mm": {"type": "number", "default": 4.8},
                    "vc_m_min": {"type": "number"},
                    "rpm": {"type": "number"},
                    "fz_mm": {"type": "number", "default": 0.06},
                    "spindle_max_power_kw": {"type": "number", "default": 15.0},
                    "spindle_max_torque_nm": {"type": "number", "default": 95.0},
                    "spindle_max_rpm": {"type": "number", "default": 12000.0},
                    "max_deflection_mm": {"type": "number", "default": 0.025},
                }
            ),
        },
        {
            "name": "cam_physics_optimize_load",
            "description": "Optimize per-segment feedrate for constant cutting load (iMachining/VoluMill style) enforcing Kienzle force, spindle power, torque, and tool-deflection ceilings.",
            "inputSchema": _schema(
                {
                    "physics": {"type": "object"},
                    "target_force_n": {"type": "number"},
                    "max_power_load_pct": {"type": "number", "default": 80.0},
                    "max_deflection_mm": {"type": "number"},
                    "min_feed_scale": {"type": "number", "default": 0.35},
                    "max_feed_scale": {"type": "number", "default": 2.2},
                    "segments": {"type": "array", "items": {"type": "object"}},
                }
            ),
        },
        # --- CNC Probing & 2D True-Shape Nesting ---
        {
            "name": "cam_probing_systems",
            "description": "List supported CNC probing systems (Renishaw, Sinumerik, Heidenhain, Blum, Balt-System) and WCS alignment cycles.",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_probing_generate",
            "description": "Generate and independently verify a CNC touch-probe inspection and G54-G59 WCS auto-alignment program.",
            "inputSchema": _schema(
                {
                    "system": {
                        "type": "string",
                        "enum": ["renishaw", "sinumerik", "heidenhain", "blum", "baltsystem"],
                        "default": "renishaw",
                    },
                    "target_wcs": {"type": "string", "default": "G54"},
                    "probe_tool_number": {"type": "integer", "default": 99},
                    "stylus_ball_diameter_mm": {"type": "number", "default": 6.0},
                    "z_safe_mm": {"type": "number", "default": 60.0},
                    "operations": {"type": "array", "items": {"type": "object"}},
                }
            ),
        },
        {
            "name": "cam_true_shape_nesting",
            "description": "Run 2D True-Shape Polygonal Nesting (NFP/Clipper2) with gap, rotation, KIM %, micro-tabs, and ISO-6983 verified batch laser/plasma/milling NC.",
            "inputSchema": _schema(
                {
                    "sheet_width_mm": {"type": "number", "default": 400.0},
                    "sheet_height_mm": {"type": "number", "default": 250.0},
                    "margin_mm": {"type": "number", "default": 8.0},
                    "part_gap_mm": {"type": "number", "default": 4.0},
                    "kerf_mm": {"type": "number", "default": 0.3},
                    "rotation_step_deg": {"type": "integer", "default": 90},
                    "process_kind": {"type": "string", "enum": ["laser", "plasma", "milling"], "default": "laser"},
                    "tabs_per_part": {"type": "integer", "default": 2},
                    "tab_width_mm": {"type": "number", "default": 3.0},
                    "preset_key": {"type": "string", "default": "l_brackets"},
                    "parts": {"type": "array", "items": {"type": "object"}},
                }
            ),
        },
        # --- Batch & Legacy Inspection ---
        {
            "name": "cam_batch_variants",
            "description": "Run automated batch CAM generation (STEP -> AFR -> toolpaths -> simulation -> verified G-code -> PNG snapshots -> report) for N parametric variants.",
            "inputSchema": _schema(
                {
                    "out_dir": {"type": "string"},
                    "count": {"type": "integer", "default": 5, "minimum": 1, "maximum": 25},
                    "variants": {"type": "array", "items": {"type": "object"}},
                    "render_snapshots": {"type": "boolean", "default": True},
                },
                required=["out_dir"],
            ),
        },
        {
            "name": "cam_expand_macro_b",
            "description": "Expand Fanuc Macro B expressions (#1..#33, #100..#531, IF/GOTO/THEN, WHILE/DO/END, G65) into plain ISO G-code.",
            "inputSchema": _schema(
                {
                    "gcode": {"type": "string"},
                    "initial_vars": {"type": "object"},
                    "max_steps": {"type": "integer", "default": 8000, "minimum": 100, "maximum": 100000},
                },
                required=["gcode"],
            ),
        },
        {
            "name": "cam_simulate_gcode",
            "description": "G-code-driven kinematic & 5X Tri-Dexel IPW simulator across all 9 CNC controllers (G41/G42, G43.4 RTCP, CYCLE800, PLANE SPATIAL, TRAORI, M128, G81-G84, M98/M99, Fanuc Macro B).",
            "inputSchema": _schema(
                {
                    "gcode": {"type": "string"},
                    "dialect": {"type": "string", "default": "auto"},
                    "tool_diameter_mm": {"type": "number", "default": 10.0},
                    "tool_flute_length_mm": {"type": "number", "default": 28.0},
                    "is_ball_end": {"type": "boolean", "default": False},
                    "run_tri_dexel": {"type": "boolean", "default": True},
                    "stock_box": {"type": "array", "items": {"type": "number"}},
                    "tri_dexel_resolution": {"type": "array", "items": {"type": "integer"}},
                    "target_vertices": {"type": "array", "items": {"type": "number"}},
                    "target_normals": {"type": "array", "items": {"type": "number"}},
                    "deviation_tolerance_mm": {"type": "number", "default": 0.005},
                    "initial_variables": {"type": "object"},
                },
                required=["gcode"],
            ),
        },
        {
            "name": "cam_adaptive_clearing",
            "description": "Generate HSM trochoidal/adaptive pocket clearing with engagement angle <= 45-60 deg and Kienzle cutting-physics coupling.",
            "inputSchema": _schema(
                {
                    "pocket_width_mm": {"type": "number", "default": 80.0},
                    "pocket_height_mm": {"type": "number", "default": 56.0},
                    "pocket_polygon": {"type": "array"},
                    "tool_diameter_mm": {"type": "number", "default": 12.0},
                    "max_engagement_deg": {"type": "number", "default": 45.0},
                    "material_key": {"type": "string", "default": "steel_45"},
                    "z_bottom_mm": {"type": "number", "default": -12.0},
                    "stepdown_mm": {"type": "number", "default": 6.0},
                    "dialect": {"type": "string", "default": "fanuc"},
                }
            ),
        },
        {
            "name": "cam_ipw_rest_machining",
            "description": "Generate progressive multi-tool 3D IPW rest machining (e.g. D20 -> D10 -> D4) with Rust Tri-Dexel IPW carry-over and zero air-cutting.",
            "inputSchema": _schema(
                {
                    "tool_diameters_mm": {"type": "array", "items": {"type": "number"}},
                    "pocket_polygon": {"type": "array"},
                    "material_key": {"type": "string", "default": "steel_45"},
                    "z_bottom_mm": {"type": "number", "default": -10.0},
                    "stepdown_mm": {"type": "number", "default": 5.0},
                    "dialect": {"type": "string", "default": "fanuc"},
                    "use_rust_tridexel": {"type": "boolean", "default": True},
                }
            ),
        },
        {
            "name": "cam_step_doctor",
            "description": "Diagnose and heal broken STEP B-Rep geometry using OpenCASCADE ShapeFix_Shape and adaptive BRepBuilderAPI_Sewing.",
            "inputSchema": _schema(
                {
                    "file_path": {"type": "string"},
                    "part_id": {"type": "string"},
                    "step_content": {"type": "string"},
                    "preset_key": {"type": "string"},
                    "unify_same_domain": {"type": "boolean", "default": False},
                }
            ),
        },
        {
            "name": "cam_cad_projections_2d",
            "description": "Generate ESKD 3-view 2D orthographic engineering projections with automatic dimensions in SVG and DXF.",
            "inputSchema": _schema(
                {
                    "file_path": {"type": "string"},
                    "part_id": {"type": "string"},
                    "preset_key": {"type": "string"},
                    "part_name": {"type": "string"},
                }
            ),
        },
        {
            "name": "cam_cimco_inspect",
            "description": "CIMCO Edit / VERICUT Light mode: backplot any external .nc/.tap/.mpf/.h across 9 controllers with bidirectional line<->3D-segment index, live telemetry (X/Y/Z/A/B/C, F, S, T, kW, Macro B #100..), and Rust 5X Tri-Dexel.",
            "inputSchema": _schema(
                {
                    "gcode": {"type": "string"},
                    "filename": {"type": "string", "default": "program.nc"},
                    "dialect": {"type": "string", "default": "auto"},
                    "material_key": {"type": "string", "default": "steel_45"},
                    "tool_diameter_mm": {"type": "number", "default": 10.0},
                    "tool_flute_length_mm": {"type": "number"},
                    "stock_box": {"type": "array", "items": {"type": "number"}},
                    "target_vertices": {"type": "array", "items": {"type": "number"}},
                    "target_indices": {"type": "array", "items": {"type": "integer"}},
                    "target_normals": {"type": "array", "items": {"type": "number"}},
                    "deviation_tolerance_mm": {"type": "number", "default": 0.05},
                    "run_tri_dexel": {"type": "boolean", "default": True},
                },
                required=["gcode"],
            ),
        },
        {
            "name": "cam_cimco_import_file",
            "description": "Import and backplot an external .nc/.tap/.mpf/.h file from disk in CIMCO Light mode.",
            "inputSchema": _schema(
                {
                    "file_path": {"type": "string"},
                    "dialect": {"type": "string", "default": "auto"},
                    "material_key": {"type": "string", "default": "steel_45"},
                    "tool_diameter_mm": {"type": "number", "default": 10.0},
                    "run_tri_dexel": {"type": "boolean", "default": True},
                },
                required=["file_path"],
            ),
        },
        {
            "name": "cam_cimco_diff",
            "description": "Compare two NC programs (G-code Diff): unified line diff, cycle-time delta, cutting/rapid length delta, peak kW delta, and 3D spatial trajectory deviation.",
            "inputSchema": _schema(
                {
                    "gcode_a": {"type": "string"},
                    "gcode_b": {"type": "string"},
                    "label_a": {"type": "string", "default": "Ревизия A"},
                    "label_b": {"type": "string", "default": "Ревизия B"},
                    "dialect_a": {"type": "string", "default": "auto"},
                    "dialect_b": {"type": "string", "default": "auto"},
                    "material_key": {"type": "string", "default": "steel_45"},
                },
                required=["gcode_a", "gcode_b"],
            ),
        },
        {
            "name": "cam_cimco_live_edit",
            "description": "Live-edit NC G-code in interactive debugger with instant 3D backplot recalculation, ISO-6983 audit, cycle-time/collision deltas (TriDexelStock), and bidirectional cursor_line <-> 3D segment telemetry.",
            "inputSchema": _schema(
                {
                    "gcode": {"type": "string"},
                    "previous_gcode": {"type": "string"},
                    "cursor_line": {"type": "integer", "minimum": 1},
                    "filename": {"type": "string", "default": "live_edit.nc"},
                    "dialect": {"type": "string", "default": "auto"},
                    "material_key": {"type": "string", "default": "steel_45"},
                    "tool_diameter_mm": {"type": "number", "default": 10.0},
                    "tool_flute_length_mm": {"type": "number"},
                    "comp_3d_radius_mm": {"type": "number"},
                    "stock_box": {"type": "array", "items": {"type": "number"}},
                    "target_vertices": {"type": "array", "items": {"type": "number"}},
                    "target_indices": {"type": "array", "items": {"type": "integer"}},
                    "target_normals": {"type": "array", "items": {"type": "number"}},
                    "deviation_tolerance_mm": {"type": "number", "default": 0.05},
                    "run_tri_dexel": {"type": "boolean", "default": True},
                },
                required=["gcode"],
            ),
        },
        # --- ISO-1832 Indexable Inserts & 3D Holders ---
        {
            "name": "cam_iso1832_catalog",
            "description": "Query the parametric YAML catalog of ISO-1832 inserts (CNMG/WNMG/DCMT/VNMG/APMT/SPMT/CCMT) and 3D holders (BT40/HSK-A63/VDI40/CAPTO C6).",
            "inputSchema": _schema(
                {
                    "iso_group": {"type": "string"},
                    "interface_type": {"type": "string"},
                    "operation_kind": {"type": "string"},
                    "query": {"type": "string"},
                }
            ),
        },
        {
            "name": "cam_hole_cap",
            "description": "Detect internal cylindrical holes in a STEP solid and add thin technological caps to prevent 3D milling plunge.",
            "inputSchema": _schema(
                {
                    "step_path": {"type": "string"},
                    "project_id": {"type": "string"},
                    "min_hole_diameter_mm": {"type": "number", "default": 1.0},
                    "max_hole_diameter_mm": {"type": "number", "default": 80.0},
                    "cap_thickness_mm": {"type": "number", "default": 0.5},
                    "axis_filter": {"type": "string", "enum": ["all", "z_only"], "default": "all"},
                    "export_capped_step": {"type": "boolean", "default": True},
                }
            ),
        },
        {
            "name": "cam_5axis_tilt_rewind",
            "description": "Run collision-free 5-axis tool-axis auto-tilt and A/B/C rotary-limit rewind & retract on a project operation.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "operation_id": {"type": "string"},
                    "max_tilt_change_deg": {"type": "number", "default": 60.0},
                    "max_step_deg": {"type": "number", "default": 12.0},
                    "safety_margin_mm": {"type": "number", "default": 0.75},
                    "enable_rewind_retract": {"type": "boolean", "default": True},
                    "rewind_retract_distance_mm": {"type": "number", "default": 15.0},
                    "max_rotary_jump_deg": {"type": "number", "default": 90.0},
                },
                ["project_id"],
            ),
        },
        {
            "name": "cam_boring_bar_check",
            "description": "Check boring bar shank clearance, radial retract space, and L/D chatter ratio inside an internal bore.",
            "inputSchema": _schema(
                {
                    "min_bore_diameter_mm": {"type": "number"},
                    "bore_depth_mm": {"type": "number"},
                    "shank_diameter_mm": {"type": "number"},
                    "overhang_mm": {"type": "number"},
                    "tool_diameter_mm": {"type": "number", "default": 12.0},
                    "min_radial_clearance_mm": {"type": "number", "default": 0.75},
                    "max_ld_ratio": {"type": "number", "default": 5.0},
                },
                ["min_bore_diameter_mm", "bore_depth_mm"],
            ),
        },
        {
            "name": "cam_trim_toolpath_segments",
            "description": "Manually trim/remove selected toolpath segments (by block indices or 3D bounding box) with safe rapid reconnect bridges.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "operation_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["indices", "box", "contour_plane"], "default": "indices"},
                    "block_indices": {"type": "array", "items": {"type": "integer"}},
                    "box_min": {"type": "array", "items": {"type": "number"}},
                    "box_max": {"type": "array", "items": {"type": "number"}},
                    "face_indices": {"type": "array", "items": {"type": "integer"}},
                    "edge_indices": {"type": "array", "items": {"type": "integer"}},
                    "safe_retract_z": {"type": "number"},
                    "reconnect_rapid": {"type": "boolean", "default": True},
                },
                ["project_id", "setup_id", "operation_id"],
            ),
        },
        # --- Interactive 3D B-Rep Topology, Edge Chains & Multi-STEP Fixture Assembly ---
        {
            "name": "cam_get_part_topology",
            "description": "Return full B-Rep topological map of a CAD part: faces (face_id, surface_type, normal, area, triangle range, adjacent edges) and edges (edge_id, curve_type, polyline, adjacent faces).",
            "inputSchema": _schema(
                {
                    "part_id": {"type": "string"},
                    "include_triangles": {"type": "boolean", "default": True},
                },
                required=["part_id"],
            ),
        },
        {
            "name": "cam_select_edge_chain",
            "description": "Auto-collect a tangent-continuous edge chain (`tangent`) or closed contour loop (`loop`) starting from `seed_edge_id` on a B-Rep part.",
            "inputSchema": _schema(
                {
                    "part_id": {"type": "string"},
                    "seed_edge_id": {"type": "integer"},
                    "mode": {"type": "string", "enum": ["tangent", "loop"], "default": "tangent"},
                    "max_angle_deg": {"type": "number", "default": 25.0},
                    "preferred_face_id": {"type": "integer"},
                    "endpoint_tol_mm": {"type": "number", "default": 0.25},
                },
                required=["part_id", "seed_edge_id"],
            ),
        },
        {
            "name": "cam_fixture_presets",
            "description": "List built-in 3D workholding presets (machine vise, fixed/movable jaws, 3-jaw chuck, M12 strap clamp, jig plate, step block).",
            "inputSchema": _schema(),
        },
        {
            "name": "cam_get_fixture_assembly",
            "description": "Get the multi-component 3D fixture assembly (meshes, pos_mm, rot_deg, AABBs) saved on a setup.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "default": "setup_1"},
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_upsert_fixture_component",
            "description": "Add a new 3D fixture component (from built-in preset or external STEP file/content) or update an existing component's pos_mm/rot_deg transform.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "default": "setup_1"},
                    "component": {"type": "object", "description": "Fixture component payload (id, name, preset_key, step_path, step_content, pos_mm, rot_deg, dimensions_mm, enabled)"},
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_delete_fixture_component",
            "description": "Delete a 3D fixture component from a setup's fixture assembly.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "default": "setup_1"},
                    "component_id": {"type": "string"},
                },
                required=["project_id", "component_id"],
            ),
        },
        {
            "name": "cam_snap_fixture_component",
            "description": "Snap a 3D fixture component using `mate_to_table`, `clamp_to_stock`, or `snap_to_part_face` (by B-Rep face_id).",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "default": "setup_1"},
                    "component_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["mate_to_table", "clamp_to_stock", "snap_to_part_face"], "default": "mate_to_table"},
                    "side": {"type": "string", "default": "auto"},
                    "face_id": {"type": "integer"},
                    "clearance_mm": {"type": "number", "default": 0.0},
                    "table_z_mm": {"type": "number"},
                },
                required=["project_id", "component_id", "mode"],
            ),
        },
        {
            "name": "cam_check_fixture_assembly_collisions",
            "description": "Compile all enabled 3D fixture components into a unified Rust MachineCollisionTree guard layer + per-component BVH and audit active toolpath collisions.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string", "default": "setup_1"},
                    "safety_margin_mm": {"type": "number", "default": 0.5},
                    "tool_radius_mm": {"type": "number"},
                    "holder_radius_mm": {"type": "number"},
                    "custom_frames": {"type": "array", "items": {"type": "object"}},
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_iso1832_recommend",
            "description": "Auto-select optimal ISO-1832 insert, 3D holder (BT40/HSK-A63/VDI40/CAPTO C6), and GOST cutting parameters via Kienzle force/deflection physics.",
            "inputSchema": _schema(
                {
                    "material_key": {"type": "string", "default": "steel_45"},
                    "operation_kind": {"type": "string", "default": "turning_rough"},
                    "interface_type": {"type": "string"},
                    "tool_diameter_mm": {"type": "number", "default": 32.0},
                    "flutes": {"type": "integer", "default": 4},
                    "overhang_mm": {"type": "number", "default": 45.0},
                }
            ),
        },
        {
            "name": "cam_iso1832_collision_check",
            "description": "Bind exact 3D holder geometry (BT40/HSK-A63/VDI40/CAPTO C6) to Rust MachineCollisionTree and verify poses against workpiece and fixtures.",
            "inputSchema": _schema(
                {
                    "holder_key": {"type": "string", "default": "bt40_er32_70"},
                    "tool_diameter_mm": {"type": "number", "default": 16.0},
                    "tool_overhang_mm": {"type": "number", "default": 40.0},
                    "safety_margin_mm": {"type": "number", "default": 0.5},
                    "obstacles": {"type": "array", "items": {"type": "object"}},
                    "poses": {"type": "array", "items": {"type": "object"}},
                }
            ),
        },
        {
            "name": "cam_iso1832_export",
            "description": "Export ISO-1832 insert + 3D holder assemblies to portable .tools.json or .csv format.",
            "inputSchema": _schema(
                {
                    "format": {"type": "string", "enum": ["tools_json", "csv"], "default": "tools_json"},
                    "items": {"type": "array", "items": {"type": "object"}},
                },
                required=["items"],
            ),
        },
        {
            "name": "cam_iso1832_import",
            "description": "Import and validate portable .tools.json or .csv ISO-1832 toolset files.",
            "inputSchema": _schema(
                {
                    "content": {"type": "string"},
                    "format": {"type": "string", "enum": ["auto", "tools_json", "csv"], "default": "auto"},
                },
                required=["content"],
            ),
        },
        # --- 10 Built-in End-to-End Tutorial Projects ---
        {
            "name": "cam_list_tutorials",
            "description": "List all 10 built-in end-to-end tutorial projects (Turning, Mill-Turn C-Axis, 3+2, 5X RTCP, Swiss-Type, Wire EDM, Robotics, CAD->CAM, HSM Adaptive+Rest, True-Shape Nesting).",
            "inputSchema": _schema({"category": {"type": "string"}}),
        },
        {
            "name": "cam_run_tutorial",
            "description": "Execute any of the 10 built-in end-to-end tutorial projects from STEP/CAD through simulation to verified NC/Robot code.",
            "inputSchema": _schema(
                {"tutorial_id": {"type": "string", "description": "Tutorial ID (e.g. 't01_turning_shaft' .. 't10_true_shape_nesting')"}},
                required=["tutorial_id"],
            ),
        },
        # --- Manual Shop-Floor 3D Editing (Entry Point, Keep-Out Clamps, G54->G55 IPW Transfer) ---
        {
            "name": "cam_set_entry_point",
            "description": "Set a manual 3D entry point (X, Y, Z) and lead-in mode (helical/ramp/arc/direct) on an operation and recalculate toolpath & G-code.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "op_id": {"type": "string"},
                    "entry_x": {"type": "number"},
                    "entry_y": {"type": "number"},
                    "entry_z": {"type": "number"},
                    "safe_z": {"type": "number"},
                    "lead_mode": {"type": "string", "enum": ["helical", "ramp", "arc", "direct"], "default": "helical"},
                },
                required=["project_id", "setup_id", "op_id", "entry_x", "entry_y"],
            ),
        },
        {
            "name": "cam_list_keep_out_zones",
            "description": "List all 3D clamp/vise keep-out volumes configured on a setup.",
            "inputSchema": _schema(
                {"project_id": {"type": "string"}, "setup_id": {"type": "string"}},
                required=["project_id", "setup_id"],
            ),
        },
        {
            "name": "cam_upsert_keep_out_zone",
            "description": "Add or update a 3D clamp/vise keep-out zone and automatically reroute toolpaths around it (lift_over or detour_xy).",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "id": {"type": "string", "default": "clamp_1"},
                    "name": {"type": "string", "default": "Прижим 1"},
                    "bmin": {"type": "array", "items": {"type": "number"}},
                    "bmax": {"type": "array", "items": {"type": "number"}},
                    "clearance_mm": {"type": "number", "default": 3.0},
                    "avoid_mode": {"type": "string", "enum": ["lift_over", "detour_xy"], "default": "lift_over"},
                },
                required=["project_id", "setup_id", "bmin", "bmax"],
            ),
        },
        {
            "name": "cam_delete_keep_out_zone",
            "description": "Remove a 3D clamp/vise keep-out zone from a setup and recalculate toolpath.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "setup_id": {"type": "string"},
                    "zone_id": {"type": "string"},
                },
                required=["project_id", "setup_id", "zone_id"],
            ),
        },
        {
            "name": "cam_transfer_ipw_g54_g55",
            "description": "Transfer real 3D Rust Tri-Dexel IPW material state from Setup 1 (G54) to Setup 2 (G55) across a 180-deg part flip.",
            "inputSchema": _schema(
                {
                    "project_id": {"type": "string"},
                    "source_setup_id": {"type": "string", "default": "setup_1"},
                    "target_setup_id": {"type": "string", "default": "setup_2"},
                    "flip_axis": {"type": "string", "enum": ["X", "Y"], "default": "X"},
                    "source_wcs": {"type": "string", "default": "G54"},
                    "target_wcs": {"type": "string", "default": "G55"},
                },
                required=["project_id"],
            ),
        },
        {
            "name": "cam_inspect_stcp",
            "description": "Read-only inspection of .stcp container metadata (machine type and operations list).",
            "inputSchema": _schema({"file_path": {"type": "string"}}, required=["file_path"]),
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
                        {"uri": "opencam://machines", "name": "CNC Machine Profiles", "mimeType": "application/json"},
                        {"uri": "opencam://materials", "name": "Workpiece Materials (GOST/DIN/AISI)", "mimeType": "application/json"},
                        {"uri": "opencam://postprocessors", "name": "CNC Postprocessors", "mimeType": "application/json"},
                        {"uri": "opencam://templates", "name": "Machining Process Templates", "mimeType": "application/json"},
                        {"uri": "opencam://tools", "name": "User Tool Library", "mimeType": "application/json"},
                        {"uri": "opencam://holders", "name": "User Holder Library", "mimeType": "application/json"},
                    ]
                }
            elif method == "resources/read":
                uri = params.get("uri", "")
                if uri == "opencam://machines":
                    text = json.dumps(self.service.list_machines(), indent=2)
                elif uri == "opencam://materials":
                    text = json.dumps(self.service.list_materials(), indent=2)
                elif uri == "opencam://postprocessors":
                    text = json.dumps(self.service.list_postprocessors(), indent=2)
                elif uri == "opencam://templates":
                    text = json.dumps(self.service.list_library_templates(), indent=2)
                elif uri == "opencam://tools":
                    text = json.dumps([t.model_dump() for t in self.service.libraries.list_tools()], indent=2)
                elif uri == "opencam://holders":
                    text = json.dumps([h.model_dump() for h in self.service.libraries.list_holders()], indent=2)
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
        except (ValueError, TypeError, ValidationError, KeyError) as exc:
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
    def _opt_bool(args: dict[str, Any], key: str, default: bool, *, strict: bool = False) -> bool:
        val = args.get(key)
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in {"false", "0", "no", "off", "f", "n", ""}:
                return False
            if not strict and low in {"true", "1", "yes", "on", "t"}:
                return True
            raise ValueError(f"Parameter '{key}' must be a boolean, got string {val!r}")
        raise ValueError(f"Parameter '{key}' must be a boolean, got {type(val).__name__}")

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
        res = float(val)
        if not math.isfinite(res):
            raise ValueError(f"Parameter '{key}' must be a finite number")
        return res

    @staticmethod
    def _req_float(args: dict[str, Any], key: str) -> float:
        val = args.get(key)
        if val is None or isinstance(val, bool):
            raise ValueError(f"Missing or invalid required numeric parameter '{key}'")
        res = float(val)
        if not math.isfinite(res):
            raise ValueError(f"Parameter '{key}' must be a finite number")
        return res

    @staticmethod
    def _extract_post_config_overrides(args: dict[str, Any]) -> Optional[dict[str, Any]]:
        keys = (
            "arc_format",
            "retract_mode",
            "use_line_numbers",
            "line_number_step",
            "hsm_smoothing_enabled",
            "force_decimal_point",
            "tool_change_style",
            "coolant_on_code",
            "coolant_off_code",
        )
        cfg = {k: args[k] for k in keys if k in args and args[k] is not None}
        return cfg or None

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        if not isinstance(args, dict):
            raise ValueError("Tool 'arguments' must be a JSON object")
        s = self.service

        # --- System & Discovery ---
        if name == "cam_health":
            from opencam.simulation.engine import HAS_RUST_SIM

            return {
                "status": "ok",
                "version": __version__,
                "rust_sim_enabled": HAS_RUST_SIM,
                "machines": len(s.list_machines()),
                "postprocessors": len(s.list_postprocessors()),
            }
        if name == "cam_list_machines":
            return {"machines": s.list_machines()}
        if name == "cam_list_postprocessors":
            return {"postprocessors": s.list_postprocessors()}

        # --- Machine Catalog (500+ Digital Twins) & Machine Builder ---
        if name == "cam_machine_catalog_search":
            return s.search_machine_catalog(
                brand=args.get("brand"),
                kind=args.get("kind"),
                controller=args.get("controller"),
                query=args.get("query"),
                min_x=args.get("min_x"),
                min_od=args.get("min_od"),
                limit=self._opt_int(args, "limit", 50),
                offset=self._opt_int(args, "offset", 0),
            )
        if name == "cam_machine_catalog_activate":
            return s.activate_catalog_machine(self._req_str(args, "key"))
        if name == "cam_machine_builder_templates":
            from opencam.models.machine_builder import machine_builder_templates

            return {"templates": machine_builder_templates()}
        if name == "cam_machine_builder_validate":
            from opencam.models.machine_builder import parse_machine_definition_text

            defn = parse_machine_definition_text(
                self._req_str(args, "content"), fmt=self._opt_str(args, "format", "auto")
            )
            return {
                "valid": True,
                "key": defn.key,
                "name": defn.name,
                "node_count": len(defn.nodes),
                "collision_pair_count": len(defn.collision_pairs),
                "profile": defn.to_machine_profile().model_dump(mode="json"),
            }
        if name == "cam_machine_builder_register":
            from opencam.models.machine_builder import parse_machine_definition_text
            from opencam.models.machines import register_custom_machine

            defn = parse_machine_definition_text(
                self._req_str(args, "content"), fmt=self._opt_str(args, "format", "auto")
            )
            profile = register_custom_machine(defn.to_machine_profile())
            return {"registered": True, "profile": profile.model_dump(mode="json")}
        if name == "cam_machine_builder_import_step":
            return s.import_step_machine(
                self._req_str(args, "file_path"),
                machine_key=args.get("machine_key"),
                machine_name=args.get("machine_name"),
                manufacturer=self._opt_str(args, "manufacturer", "Custom STEP"),
                kind=self._opt_str(args, "kind", "mill_3axis"),
                default_postprocessor=self._opt_str(args, "default_postprocessor", "fanuc"),
                role_overrides=args.get("role_overrides"),
                include_meshes=self._opt_bool(args, "include_meshes", False),
            )

        # --- Materials & Cutting Calculator ---
        if name == "cam_list_materials":
            return {"materials": s.list_materials()}
        if name == "cam_upsert_material":
            mat_raw = args.get("material")
            if not isinstance(mat_raw, dict):
                raise ValueError("Missing required object parameter 'material'")
            return {"materials": s.upsert_library_material(MaterialSpec.model_validate(mat_raw))}
        if name == "cam_delete_material":
            return {"materials": s.delete_library_material(self._req_str(args, "material_key"))}
        if name == "cam_cutting_calc":
            tool_raw = args.get("tool")
            if not isinstance(tool_raw, dict):
                raise ValueError("Missing required object parameter 'tool'")
            return s.calculate_cutting_regime(
                tool=ToolSpec.model_validate(tool_raw),
                material=self._opt_str(args, "material", "steel_45"),
                machine_key=self._opt_str(args, "machine_key", "haas_sl30"),
                diameter_mm=args.get("diameter_mm"),
                ap_mm=self._opt_float(args, "ap_mm", 2.0),
                ae_mm=args.get("ae_mm"),
                vc_override=args.get("vc_override"),
                feed_override=args.get("feed_override"),
            )

        # --- Libraries CRUD ---
        if name == "cam_lib_list_tools":
            return {"tools": [t.model_dump() for t in s.libraries.list_tools()]}
        if name == "cam_lib_upsert_tool":
            t_raw = args.get("tool")
            if not isinstance(t_raw, dict):
                raise ValueError("Missing required object parameter 'tool'")
            return {"tools": s.upsert_library_tool(ToolSpec.model_validate(t_raw))}
        if name == "cam_lib_upsert_tools_batch":
            t_list = args.get("tools")
            if not isinstance(t_list, list):
                raise ValueError("Missing required array parameter 'tools'")
            return {"tools": s.upsert_library_tools_batch([ToolSpec.model_validate(x) for x in t_list])}
        if name == "cam_lib_import_tools":
            return s.import_library_tools(
                content=self._req_str(args, "content"),
                fmt=self._opt_str(args, "format", "auto"),
                merge=self._opt_bool(args, "merge", True),
                strict=self._opt_bool(args, "strict", False),
            )
        if name == "cam_lib_export_tools":
            fmt = self._opt_str(args, "format", "json").strip().lower()
            return {"format": fmt, "content": s.export_library_tools(fmt=fmt)}
        if name == "cam_lib_delete_tool":
            return {"tools": s.delete_library_tool(self._req_str(args, "tool_id"))}

        if name == "cam_lib_list_holders":
            return {"holders": [h.model_dump() for h in s.libraries.list_holders()]}
        if name == "cam_lib_upsert_holder":
            h_raw = args.get("holder")
            if not isinstance(h_raw, dict):
                raise ValueError("Missing required object parameter 'holder'")
            return {"holders": s.upsert_library_holder(HolderSpec.model_validate(h_raw))}
        if name == "cam_lib_upsert_holders_batch":
            h_list = args.get("holders")
            if not isinstance(h_list, list):
                raise ValueError("Missing required array parameter 'holders'")
            return {"holders": s.upsert_library_holders_batch([HolderSpec.model_validate(x) for x in h_list])}
        if name == "cam_lib_import_holders":
            return s.import_library_holders(
                content=self._req_str(args, "content"),
                fmt=self._opt_str(args, "format", "auto"),
                merge=self._opt_bool(args, "merge", True),
                strict=self._opt_bool(args, "strict", False),
            )
        if name == "cam_lib_export_holders":
            fmt = self._opt_str(args, "format", "json").strip().lower()
            return {"format": fmt, "content": s.export_library_holders(fmt=fmt)}
        if name == "cam_lib_delete_holder":
            return {"holders": s.delete_library_holder(self._req_str(args, "holder_id"))}

        if name == "cam_lib_list_machines":
            return {"machines": s.list_machines()}
        if name == "cam_lib_upsert_machine":
            m_raw = args.get("machine")
            if not isinstance(m_raw, dict):
                raise ValueError("Missing required object parameter 'machine'")
            return {"machines": s.upsert_library_machine(MachineProfile.model_validate(m_raw))}
        if name == "cam_lib_delete_machine":
            return {"machines": s.delete_library_machine(self._req_str(args, "machine_key"))}

        if name == "cam_lib_list_templates":
            return {"templates": s.list_library_templates()}
        if name == "cam_lib_save_or_upsert_template":
            if args.get("project_id"):
                return s.save_project_as_template(
                    project_id=self._req_str(args, "project_id"),
                    name=self._req_str(args, "name"),
                    setup_id=args.get("setup_id"),
                    template_id=args.get("template_id") or args.get("id"),
                    description=self._opt_str(args, "description", ""),
                    category=args.get("category"),
                    tags=args.get("tags"),
                )
            tpl_raw = args.get("template")
            if not isinstance(tpl_raw, dict):
                raise ValueError("Provide either 'project_id' + 'name' or a 'template' object")
            return s.upsert_library_template(ProcessTemplateSpec.model_validate(tpl_raw))
        if name == "cam_lib_delete_template":
            return {"templates": s.delete_library_template(self._req_str(args, "template_id"))}

        # --- Postprocessor Builder & G-code Verification ---
        if name == "cam_list_post_definitions":
            return {"definitions": s.list_post_definitions()}
        if name == "cam_upsert_post_definition":
            if args.get("content") is not None:
                return s.upsert_post_definition(str(args["content"]), fmt=self._opt_str(args, "format", "auto"))
            if isinstance(args.get("definition"), dict):
                return s.upsert_post_definition(args["definition"])
            raise ValueError("Provide either 'content' (YAML/JSON text) or 'definition' object")
        if name == "cam_delete_post_definition":
            return {"definitions": s.delete_post_definition(self._req_str(args, "key"))}
        if name == "cam_export_post_definition":
            fmt = self._opt_str(args, "format", "yaml").strip().lower()
            content, media, fname = s.export_post_definition(self._req_str(args, "key"), fmt=fmt)
            return {"format": fmt, "media_type": media, "filename": fname, "content": content}
        if name == "cam_list_post_presets":
            return {"presets": s.list_post_config_presets()}
        if name == "cam_verify_iso_gcode":
            from opencam.models.machines import get_machine_profile
            from opencam.postprocessors.iso_verifier import verify_iso6983

            mkey = args.get("machine_key")
            mach = get_machine_profile(str(mkey)) if mkey else None
            return verify_iso6983(
                self._req_str(args, "gcode"),
                dialect=self._opt_str(args, "dialect", "haas"),
                machine=mach,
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

        # --- CAD Parts & Geometry ---
        if name == "cam_import_step":
            return s.import_part(self._req_str(args, "file_path")).model_dump()
        if name == "cam_generate_reference_part":
            return s.generate_reference_part(
                family=self._opt_str(args, "family", "fitting"),
                params=args.get("params"),
                out_path=args.get("out_path"),
            ).model_dump()
        if name == "cam_get_part_mesh":
            payload = s.get_part_mesh_payload(self._req_str(args, "part_id"))
            if not self._opt_bool(args, "include_geometry", False):
                faces = payload.get("faces", [])
                edges = payload.get("edges", [])
                return {
                    "part_id": payload.get("part_id"),
                    "vertex_count": len(payload.get("vertices", [])) // 3,
                    "triangle_count": len(payload.get("indices", [])) // 3,
                    "face_count": len(faces),
                    "edge_count": len(edges),
                    "bbox_min": payload.get("bbox_min"),
                    "bbox_max": payload.get("bbox_max"),
                    "faces": faces,
                    "edges": edges,
                }
            return payload

        # --- Projects, Setups & Operation CRUD ---
        if name == "cam_plan_operations":
            fo_raw = args.get("feed_optimization")
            fo_cfg = FeedOptimizerConfig.model_validate(fo_raw) if isinstance(fo_raw, dict) else None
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
                feed_optimization=fo_cfg,
                program_base=self._opt_int(args, "program_base", 2021),
            ).model_dump()
        if name == "cam_get_project":
            return s.get_project(self._req_str(args, "project_id")).model_dump()
        if name == "cam_import_project":
            p_raw = args.get("project")
            if not isinstance(p_raw, dict):
                raise ValueError("Missing required object parameter 'project'")
            return s.register_project(ProjectSpec.model_validate(p_raw)).model_dump()
        if name == "cam_update_project":
            p_raw = args.get("project")
            if not isinstance(p_raw, dict):
                raise ValueError("Missing required object parameter 'project'")
            return s.update_project(self._req_str(args, "project_id"), ProjectSpec.model_validate(p_raw)).model_dump()
        if name == "cam_update_setup":
            setup_keys = (
                "wcs_code",
                "material",
                "stock_kind",
                "stock_diameter",
                "stock_width",
                "stock_depth",
                "stock_height",
                "face_allowance",
                "radial_allowance",
                "allow_x_pos",
                "allow_x_neg",
                "allow_y_pos",
                "allow_y_neg",
                "allow_z_top",
                "allow_z_bottom",
                "stickout_mm",
                "chuck_z_limit",
                "datum_x",
                "datum_y",
                "datum_z",
                "datum_preset",
                "datum_face_id",
            )
            kwargs = {k: args[k] for k in setup_keys if k in args and args[k] is not None}
            return s.update_setup_config(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._req_str(args, "setup_id"),
                **kwargs,
            ).model_dump()
        if name == "cam_add_operation_from_face":
            return s.add_operation_from_face(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._opt_str(args, "setup_id", "setup_1"),
                face_id=self._opt_int(args, "face_id", 0),
                action=args.get("action"),
            )
        if name == "cam_add_operation_from_edge":
            return s.add_operation_from_edge(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._opt_str(args, "setup_id", "setup_1"),
                edge_id=self._opt_int(args, "edge_id", 0),
                action=args.get("action"),
            )
        if name == "cam_bind_geometry_to_operation":
            return s.bind_geometry_to_operation(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._req_str(args, "setup_id"),
                op_id=self._req_str(args, "op_id"),
                face_id=args.get("face_id"),
                edge_id=args.get("edge_id"),
                face_ids=args.get("face_ids"),
                edge_chain_ids=args.get("edge_chain_ids"),
            )
        if name == "cam_add_operation":
            return s.add_operation(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._req_str(args, "setup_id"),
                kind=self._req_str(args, "kind"),
                name=args.get("name"),
                tool_id=args.get("tool_id"),
                after_op_id=args.get("after_op_id"),
                source_op_id=args.get("source_op_id"),
                params=args.get("params") or {},
            )
        if name == "cam_clone_operation":
            return s.clone_operation(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._req_str(args, "setup_id"),
                op_id=self._req_str(args, "op_id"),
            )
        if name == "cam_move_operation":
            return s.move_operation(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._req_str(args, "setup_id"),
                op_id=self._req_str(args, "op_id"),
                direction=args.get("direction"),
                target_index=args.get("target_index"),
            )
        if name == "cam_suppress_operation":
            if "enabled" not in args:
                raise ValueError("Missing required boolean parameter 'enabled'")
            return s.set_operation_enabled(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._req_str(args, "setup_id"),
                op_id=self._req_str(args, "op_id"),
                enabled=self._opt_bool(args, "enabled", True),
            )
        if name == "cam_delete_operation":
            return s.delete_operation(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._req_str(args, "setup_id"),
                op_id=self._req_str(args, "op_id"),
            )
        if name == "cam_generate_toolpath":
            return s.generate_toolpath(
                project_id=self._req_str(args, "project_id"),
                setup_id=args.get("setup_id"),
            ).model_dump()
        if name == "cam_recalculate_operation":
            upd_raw = args.get("updated_op")
            upd_op = OperationSpec.model_validate(upd_raw) if isinstance(upd_raw, dict) else None
            return s.recalculate_operation(
                project_id=self._req_str(args, "project_id"),
                setup_id=self._req_str(args, "setup_id"),
                op_id=self._req_str(args, "op_id"),
                updated_op=upd_op,
            ).model_dump()
        if name == "cam_update_feed_optimization":
            cfg_raw = args.get("config")
            if not isinstance(cfg_raw, dict):
                raise ValueError("Missing required object parameter 'config'")
            return s.update_feed_optimization(
                self._req_str(args, "project_id"),
                FeedOptimizerConfig.model_validate(cfg_raw),
            ).model_dump()
        if name == "cam_apply_template":
            return s.apply_template(
                project_id=self._req_str(args, "project_id"),
                template_id=self._req_str(args, "template_id"),
                setup_id=args.get("setup_id"),
                replace_operations=self._opt_bool(args, "replace_operations", True),
                material_override=args.get("material_override"),
                adapt_geometry=self._opt_bool(args, "adapt_geometry", True),
            ).model_dump()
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

        # --- Economics, Setup Sheet & Multi-Channel ---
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
        if name == "cam_multichannel_gantt":
            return s.get_multichannel_gantt(
                self._req_str(args, "project_id"),
                self._req_str(args, "setup_id"),
                ch2_azimuth_deg=self._opt_float(args, "ch2_azimuth_deg", 180.0),
                min_clearance_mm=self._opt_float(args, "min_clearance_mm", 1.5),
            ).model_dump()
        if name == "cam_multichannel_balance":
            return s.balance_multichannel_setup(
                self._req_str(args, "project_id"),
                self._req_str(args, "setup_id"),
                ch2_azimuth_deg=self._opt_float(args, "ch2_azimuth_deg", 180.0),
                min_clearance_mm=self._opt_float(args, "min_clearance_mm", 1.5),
                apply_result=self._opt_bool(args, "apply_result", True),
            ).model_dump()

        # --- Simulation, Deviation & Progressive Step ---
        if name == "cam_simulate":
            return s.simulate(
                project_id=self._req_str(args, "project_id"),
                setup_id=args.get("setup_id"),
                render_png_dir=args.get("render_png_dir"),
                include_mesh=False,
            ).model_dump()
        if name == "cam_get_simulation_payload":
            sim = s.get_simulation_payload(
                self._req_str(args, "project_id"),
                self._req_str(args, "setup_id"),
            )
            dump = sim.model_dump()
            if not self._opt_bool(args, "include_mesh", False):
                dump["vertex_count"] = len(dump.get("mesh_vertices", [])) // 3
                dump["triangle_count"] = len(dump.get("mesh_indices", [])) // 3
                dump["mesh_vertices"] = []
                dump["mesh_indices"] = []
            if not self._opt_bool(args, "include_frames", False):
                dump["frame_count"] = len(dump.get("frames", []))
                dump["frames"] = []
            return dump
        if name == "cam_get_deviation_map":
            res = s.get_deviation_map(
                self._req_str(args, "project_id"),
                self._req_str(args, "setup_id"),
                tolerance_mm=self._opt_float(args, "tolerance_mm", 0.08),
            )
            if not self._opt_bool(args, "include_vertex_colors", False) and isinstance(res.get("deviation_map"), dict):
                res = dict(res)
                dm = dict(res["deviation_map"])
                dm["vertex_colors"] = []
                res["deviation_map"] = dm
            return res
        if name == "cam_simulation_step_mesh":
            return s.get_simulation_step_mesh(
                self._req_str(args, "project_id"),
                self._req_str(args, "setup_id"),
                self._opt_int(args, "frame_idx", 0),
                include_geometry=self._opt_bool(args, "include_geometry", False),
            )

        # --- Postprocessing, Live Preview, Download & Tool Export ---
        if name == "cam_postprocess":
            return s.postprocess(
                project_id=self._req_str(args, "project_id"),
                setup_id=args.get("setup_id"),
                postprocessor=args.get("postprocessor"),
                out_dir=args.get("out_dir"),
                post_config=self._extract_post_config_overrides(args),
                preset=args.get("preset"),
                allow_draft=self._opt_bool(args, "allow_draft", False, strict=True),
            ).model_dump()
        if name == "cam_preview_postprocess":
            return s.preview_postprocess(
                self._req_str(args, "project_id"),
                setup_id=args.get("setup_id"),
                postprocessor=args.get("postprocessor"),
                base_dialect=args.get("base_dialect"),
                post_config=args.get("post_config"),
                code_replacements=args.get("code_replacements"),
                comment_banner=args.get("comment_banner"),
                allow_draft=self._opt_bool(args, "allow_draft", False, strict=True),
            )
        if name == "cam_download_gcode":
            project_id = self._req_str(args, "project_id")
            setup_id = self._req_str(args, "setup_id")
            allow_draft = self._opt_bool(args, "allow_draft", False, strict=True)
            res = s.postprocess(
                project_id,
                setup_id=setup_id,
                postprocessor=args.get("postprocessor"),
                post_config=self._extract_post_config_overrides(args),
                preset=args.get("preset"),
                allow_draft=allow_draft,
            )
            if not res.setups:
                raise KeyError(f"Setup '{setup_id}' not found")
            st = res.setups[0]
            if (st.release_gate != "PASS" or not res.all_valid) and not allow_draft:
                raise ValueError(
                    f"RELEASE_GATE_BLOCKED ({st.release_gate}): "
                    f"{'; '.join(st.release_gate_reasons[:5]) or 'NC verification failed'}. "
                    "Pass allow_draft=true only for unverified draft inspection."
                )
            fname = f"{project_id}_{setup_id}{st.file_extension}"
            out_path = args.get("out_path")
            out_file: Optional[str] = None
            if out_path:
                p_out = Path(str(out_path))
                p_out.parent.mkdir(parents=True, exist_ok=True)
                p_out.write_text(st.gcode, encoding="utf-8")
                out_file = str(p_out)
            return {
                "project_id": project_id,
                "setup_id": setup_id,
                "filename": fname,
                "dialect": st.dialect,
                "release_gate": st.release_gate,
                "draft_export": bool(allow_draft and st.release_gate != "PASS"),
                "output_file": out_file,
                "gcode": st.gcode,
            }
        if name == "cam_export_project_tools":
            fmt = self._opt_str(args, "format", "csv").strip().lower()
            payload, media, fname = s.export_project_tools(self._req_str(args, "project_id"), fmt=fmt)
            return {"format": fmt, "media_type": media, "filename": fname, "content": payload}

        # --- Swiss-Type Multi-Channel ---
        if name == "cam_swiss_presets":
            return s.list_swiss_presets()
        if name == "cam_swiss_plan_and_post":
            ch_ov = args.get("channels_override")
            return s.plan_and_post_swiss(
                args.get("part_spec") or {},
                machine_key=self._opt_str(args, "machine_key", "citizen_l20_xii"),
                dialect_override=args.get("dialect_override"),
                channels_override=int(ch_ov) if ch_ov is not None else None,
            ).model_dump()
        if name == "cam_swiss_simulate":
            return s.simulate_swiss_multichannel(
                dict(args.get("channel_programs") or {}),
                dialect=self._opt_str(args, "dialect", "citizen"),
                bar_diameter_mm=float(args.get("bar_diameter_mm", 16.0)),
                part_length_mm=float(args.get("part_length_mm", 58.0)),
                guide_bushing_enabled=self._opt_bool(args, "guide_bushing_enabled", True),
                guide_bushing_z_mm=float(args.get("guide_bushing_z_mm", 2.0)),
                max_stickout_mm=float(args["max_stickout_mm"]) if args.get("max_stickout_mm") is not None else None,
                material=self._opt_str(args, "material", "steel_45"),
                safety_clearance_mm=float(args.get("safety_clearance_mm", 2.0)),
            ).model_dump()

        # --- 5-Axis Impeller / Port Machining ---
        if name == "cam_generate_impeller_5axis":
            spec_arg = args.get("spec") if isinstance(args.get("spec"), dict) else args
            return s.generate_impeller_5axis(spec_arg).model_dump()
        if name == "cam_generate_port_5axis":
            spec_arg = args.get("spec") if isinstance(args.get("spec"), dict) else args
            return s.generate_port_5axis(spec_arg).model_dump()

        # --- Special Shop Strategies ---
        if name == "cam_generate_wire_edm_4axis":
            spec_arg = args.get("spec") if isinstance(args.get("spec"), dict) else args
            return s.generate_wire_edm_4axis(spec_arg).model_dump()
        if name == "cam_simulate_wire_edm_3d":
            spec_arg = dict(args.get("spec")) if isinstance(args.get("spec"), dict) else dict(args)
            raw_ct = args.get("cut_tabs", spec_arg.pop("cut_tabs", False))
            cut_tabs = self._opt_bool({"cut_tabs": raw_ct}, "cut_tabs", False)
            return s.simulate_wire_edm_3d(spec_arg, cut_tabs=cut_tabs)
        if name == "cam_generate_surface_comp_3d":
            return s.generate_surface_comp_3d(args)
        if name == "cam_generate_laser_plasma_5axis":
            spec_arg = args.get("spec") if isinstance(args.get("spec"), dict) else args
            return s.generate_laser_plasma_5axis(spec_arg).model_dump()
        if name == "cam_generate_gear_skiving":
            spec_arg = args.get("spec") if isinstance(args.get("spec"), dict) else args
            return s.generate_gear_skiving(spec_arg).model_dump()

        # --- Industrial Robotics CAM ---
        if name == "cam_robotics_catalog":
            return s.list_robotics_catalog(brand=args.get("brand"), controller=args.get("controller"))
        if name == "cam_robotics_solve_kinematics":
            return s.solve_robotics_kinematics(
                self._opt_str(args, "robot_key", "kuka_kr60_3"),
                list(args.get("poses") or []),
                external_axes=args.get("external_axes"),
                tool_length_mm=float(args.get("tool_length_mm", 140.0)),
                optimize_redundancy=self._opt_bool(args, "optimize_redundancy", True),
                avoid_singularities=self._opt_bool(args, "avoid_singularities", True),
                custom_robot=args.get("custom_robot"),
                wrist_singularity_threshold_deg=float(args.get("wrist_singularity_threshold_deg", 8.0)),
            )
        if name == "cam_robotics_custom_kinematics_solve":
            return s.solve_robotics_custom_dh(
                dict(args.get("custom_robot") or {}),
                list(args.get("poses") or []),
                external_axes=args.get("external_axes"),
                tool_length_mm=float(args.get("tool_length_mm", 140.0)),
                tool_radius_mm=float(args.get("tool_radius_mm", 24.0)),
                obstacle_boxes=args.get("obstacle_boxes"),
                optimize_redundancy=self._opt_bool(args, "optimize_redundancy", True),
                avoid_singularities=self._opt_bool(args, "avoid_singularities", True),
                wrist_singularity_threshold_deg=float(args.get("wrist_singularity_threshold_deg", 8.0)),
                check_collisions=self._opt_bool(args, "check_collisions", True),
            )
        if name == "cam_robotics_reachability":
            center = tuple(float(v) for v in args.get("center_mm", [1100.0, 0.0, 650.0]))
            span = tuple(float(v) for v in args.get("span_mm", [900.0, 900.0, 600.0]))
            grid = tuple(int(v) for v in args.get("grid_counts", [5, 5, 4]))
            ori = tuple(float(v) for v in args.get("tool_orientation_deg", [0.0, 180.0, 0.0]))
            return s.compute_robotics_reachability(
                self._opt_str(args, "robot_key", "kuka_kr60_3"),
                center_mm=(center[0], center[1], center[2]),
                span_mm=(span[0], span[1], span[2]),
                grid_counts=(grid[0], grid[1], grid[2]),
                tool_orientation_deg=(ori[0], ori[1], ori[2]),
                tool_length_mm=float(args.get("tool_length_mm", 140.0)),
                external_axes=args.get("external_axes"),
            )
        if name == "cam_robotics_check_collisions":
            return s.check_robotics_collisions(
                self._opt_str(args, "robot_key", "kuka_kr60_3"),
                list(args.get("joint_trajectory") or []),
                e1_trajectory_mm=args.get("e1_trajectory_mm"),
                external_axes=args.get("external_axes"),
                tool_length_mm=float(args.get("tool_length_mm", 140.0)),
                tool_radius_mm=float(args.get("tool_radius_mm", 24.0)),
                obstacle_boxes=args.get("obstacle_boxes"),
                check_self_collision=self._opt_bool(args, "check_self_collision", True),
                custom_robot=args.get("custom_robot"),
            )

        if name == "cam_robotics_plan_and_post":
            spec_arg = args.get("spec") if isinstance(args.get("spec"), dict) else args
            return s.plan_and_post_robotics(spec_arg)
        if name == "cam_robotics_waam_thermal":
            spec_arg = args.get("spec") if isinstance(args.get("spec"), dict) else args
            return s.plan_waam_thermal_and_overhang(spec_arg)
        if name == "cam_robotics_verify_program":
            return s.verify_robotics_program(
                self._req_str(args, "code"),
                self._opt_str(args, "dialect", "krl"),
                secondary_files=args.get("secondary_files"),
            )

        # --- Built-in Parametric 2D/3D CAD Modeler ---
        if name == "cam_cad_presets":
            return s.list_cad_presets()
        if name == "cam_cad_build":
            doc = args.get("document") if isinstance(args.get("document"), dict) else None
            return s.build_cad_model(doc, preset_key=args.get("preset_key"))
        if name == "cam_cad_export":
            doc = args.get("document") if isinstance(args.get("document"), dict) else None
            return s.export_cad_model(
                doc,
                preset_key=args.get("preset_key"),
                fmt=self._opt_str(args, "format", "step"),
            )
        if name == "cam_cad_to_cam":
            doc = args.get("document") if isinstance(args.get("document"), dict) else None
            return s.cad_to_cam_project(
                doc,
                preset_key=args.get("preset_key"),
                machine_key=self._opt_str(args, "machine_key", "auto"),
                postprocessor=args.get("postprocessor"),
                material=self._opt_str(args, "material", "steel_45"),
                auto_calculate=self._opt_bool(args, "auto_calculate", True),
            )

        # --- Cutting Physics ---
        if name == "cam_physics_analyze":
            return s.analyze_cutting_physics(args)
        if name == "cam_physics_optimize_load":
            return s.optimize_cutting_load(args)

        # --- CNC Probing & 2D True-Shape Nesting ---
        if name == "cam_probing_systems":
            return s.list_probing_systems()
        if name == "cam_probing_generate":
            return s.generate_probing_program(args)
        if name == "cam_true_shape_nesting":
            return s.run_true_shape_nesting(args)

        # --- G-code-Driven 9-Controller Kinematic Simulator + Macro B + 5X Tri-Dexel ---
        if name == "cam_expand_macro_b":
            return s.expand_gcode_macro_b(args)
        if name == "cam_simulate_gcode":
            return s.simulate_gcode_kinematic(args)

        # --- HSM Adaptive Clearing, Multistage IPW Rest, STEP Doctor & 2D Projections ---
        if name == "cam_adaptive_clearing":
            return s.generate_adaptive_clearing(args)
        if name == "cam_ipw_rest_machining":
            return s.generate_multistage_ipw_rest(args)
        if name == "cam_step_doctor":
            return s.run_step_doctor(args)
        if name == "cam_cad_projections_2d":
            return s.export_2d_projections(args)

        # --- CIMCO Edit / VERICUT Light Mode ---
        if name == "cam_cimco_inspect":
            return s.cimco_inspect_nc(args)
        if name == "cam_cimco_import_file":
            return s.cimco_import_nc_file(
                self._req_str(args, "file_path"),
                dialect=self._opt_str(args, "dialect", "auto"),
                material_key=self._opt_str(args, "material_key", "steel_45"),
                tool_diameter_mm=self._opt_float(args, "tool_diameter_mm", 10.0),
                run_tri_dexel=self._opt_bool(args, "run_tri_dexel", True),
            )
        if name == "cam_cimco_diff":
            return s.cimco_diff_nc(args)
        if name == "cam_cimco_live_edit":
            return s.cimco_live_edit_nc(args)

        # --- ISO-1832 Indexable Inserts & 3D Holders ---
        if name == "cam_iso1832_catalog":
            return s.get_iso1832_catalog(
                iso_group=args.get("iso_group"),
                interface_type=args.get("interface_type"),
                operation_kind=args.get("operation_kind"),
                query=args.get("query"),
            )
        if name == "cam_iso1832_recommend":
            return s.recommend_iso1832_tooling(args)
        if name == "cam_iso1832_collision_check":
            return s.check_iso1832_holder_collision(args)
        if name == "cam_iso1832_export":
            return s.export_iso1832_toolset(args)
        if name == "cam_iso1832_import":
            return s.import_iso1832_toolset(args)

        # --- 10 Built-in End-to-End Tutorial Projects ---
        if name == "cam_list_tutorials":
            return s.list_tutorials(category=args.get("category"))
        if name == "cam_run_tutorial":
            return s.run_tutorial(self._req_str(args, "tutorial_id"))

        # --- Manual Shop-Floor 3D Editing ---
        if name == "cam_set_entry_point":
            ep_payload: dict[str, Any] = {
                "entry_x": self._req_float(args, "entry_x"),
                "entry_y": self._req_float(args, "entry_y"),
                "entry_z": args.get("entry_z"),
                "safe_z": args.get("safe_z"),
                "lead_mode": self._opt_str(args, "lead_mode", "helical"),
            }
            if "allow_draft" in args:
                ep_payload["allow_draft"] = args["allow_draft"]
            return s.set_operation_entry_point(
                self._req_str(args, "project_id"),
                self._req_str(args, "setup_id"),
                self._req_str(args, "op_id"),
                ep_payload,
            )
        if name == "cam_list_keep_out_zones":
            return s.list_keep_out_zones(self._req_str(args, "project_id"), self._req_str(args, "setup_id"))
        if name == "cam_upsert_keep_out_zone":
            payload = {k: v for k, v in args.items() if k not in {"project_id", "setup_id"}}
            return s.upsert_keep_out_zone(self._req_str(args, "project_id"), self._req_str(args, "setup_id"), payload)
        if name == "cam_delete_keep_out_zone":
            return s.delete_keep_out_zone(
                self._req_str(args, "project_id"),
                self._req_str(args, "setup_id"),
                self._req_str(args, "zone_id"),
            )
        if name == "cam_transfer_ipw_g54_g55":
            payload = {k: v for k, v in args.items() if k != "project_id"}
            return s.transfer_ipw_g54_to_g55(self._req_str(args, "project_id"), payload)

        # --- Batch & Legacy Inspection ---
        if name == "cam_batch_variants":
            return s.batch_variants(
                out_dir=self._req_str(args, "out_dir"),
                variants=args.get("variants"),
                count=self._opt_int(args, "count", 5),
                render_snapshots=self._opt_bool(args, "render_snapshots", True),
            ).model_dump()
        if name == "cam_hole_cap":
            return s.apply_hole_caps(args)
        if name == "cam_5axis_tilt_rewind":
            return s.run_5axis_tilt_rewind(args)
        if name == "cam_boring_bar_check":
            return s.check_boring_bar(args)
        if name == "cam_trim_toolpath_segments":
            return s.trim_operation_toolpath_segments(
                self._req_str(args, "project_id"),
                self._req_str(args, "setup_id"),
                self._req_str(args, "operation_id"),
                args,
            )
        if name == "cam_get_part_topology":
            return s.get_part_topology(
                self._req_str(args, "part_id"),
                include_triangles=self._opt_bool(args, "include_triangles", True),
            )
        if name == "cam_select_edge_chain":
            return s.select_part_edge_chain(
                self._req_str(args, "part_id"),
                seed_edge_id=self._opt_int(args, "seed_edge_id", 0),
                mode=self._opt_str(args, "mode", "tangent"),
                max_angle_deg=float(args.get("max_angle_deg", 25.0)),
                preferred_face_id=int(args["preferred_face_id"]) if args.get("preferred_face_id") is not None else None,
                endpoint_tol_mm=float(args.get("endpoint_tol_mm", 0.25)),
            )
        if name == "cam_fixture_presets":
            return s.list_fixture_presets()
        if name == "cam_get_fixture_assembly":
            return s.get_fixture_assembly(
                self._req_str(args, "project_id"),
                self._opt_str(args, "setup_id", "setup_1"),
            )
        if name == "cam_upsert_fixture_component":
            comp_arg = args.get("component") if isinstance(args.get("component"), dict) else args
            return s.upsert_fixture_component(
                self._req_str(args, "project_id"),
                self._opt_str(args, "setup_id", "setup_1"),
                comp_arg,
            )
        if name == "cam_delete_fixture_component":
            return s.delete_fixture_component(
                self._req_str(args, "project_id"),
                self._opt_str(args, "setup_id", "setup_1"),
                self._req_str(args, "component_id"),
            )
        if name == "cam_snap_fixture_component":
            return s.snap_fixture_component_in_setup(
                self._req_str(args, "project_id"),
                self._opt_str(args, "setup_id", "setup_1"),
                component_id=self._req_str(args, "component_id"),
                mode=self._opt_str(args, "mode", "mate_to_table"),
                side=self._opt_str(args, "side", "auto"),
                face_id=int(args["face_id"]) if args.get("face_id") is not None else None,
                clearance_mm=float(args.get("clearance_mm", 0.0)),
                table_z_mm=float(args["table_z_mm"]) if args.get("table_z_mm") is not None else None,
            )
        if name == "cam_check_fixture_assembly_collisions":
            return s.check_fixture_assembly_collisions_in_setup(
                self._req_str(args, "project_id"),
                self._opt_str(args, "setup_id", "setup_1"),
                safety_margin_mm=float(args.get("safety_margin_mm", 0.5)),
                tool_radius_mm=float(args["tool_radius_mm"]) if args.get("tool_radius_mm") is not None else None,
                holder_radius_mm=float(args["holder_radius_mm"]) if args.get("holder_radius_mm") is not None else None,
                custom_frames=args.get("custom_frames"),
            )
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
            "tool_count": len(mcp_server.tools),
            "rest_parity_count": len(REST_TO_MCP_MAP),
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
