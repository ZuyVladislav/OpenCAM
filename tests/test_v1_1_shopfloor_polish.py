"""Comprehensive tests for Milestone v1.1:
- Tool & holder library import/export drivers (CSV / JSON / ISO 13399 XML)
- Declarative YAML/JSON postprocessor definitions
- 5-axis collision & rotary-limit inspector (backend simulation + API + offline Studio UI)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.models import (
    HolderSpec,
    MachineProfile,
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    ToolCategory,
    UserLibraryStore,
    WorkpieceCoordinateSystem,
    default_mill_tool_library,
    export_holders_csv,
    export_tools_csv,
    get_machine_profile,
    import_holders,
    import_tools,
)
from opencam.models.cldata import (
    CoolantMode,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    ToolpathBlock,
)
from opencam.postprocessors import (
    DeclarativePostDefinition,
    DeclarativePostProcessor,
    dump_post_definition_yaml,
    load_post_definition_file,
    parse_post_definition_text,
)
from opencam.postprocessors.declarative import _parse_simple_yaml
from opencam.simulation.engine import SimulationFrame, simulate_setup
from opencam.simulation.kinematics import check_rotary_and_axis_limits

_REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Tool & Holder Import / Export Drivers (CSV / JSON / ISO 13399 XML)
# ---------------------------------------------------------------------------

def test_tool_import_json_csv_roundtrip_and_iso13399_aliases(tmp_path: Path) -> None:
    iso_json = json.dumps(
        {
            "cutting_tools": [
                {
                    "ITEM_ID": "ISO_EM_10",
                    "tool_number": 11,
                    "designation": "Carbide Endmill D10 4F",
                    "CUTTING_ITEM_TYPE": "solid_endmill",
                    "parameters": {
                        "DC": 10.0,
                        "RE": 0.5,
                        "NOF": 4,
                        "LCF": 26.0,
                        "OAL": 72.0,
                        "DCONMS": 10.0,
                    },
                    "vc": 180.0,
                    "feed": 0.08,
                },
                {
                    "id": "ISO_DR_6_8",
                    "number": 12,
                    "name": "Carbide Drill D6.8",
                    "type": "twist_drill",
                    "DC": 6.8,
                    "SIG": 140.0,
                    "LCF": 34.0,
                    "OAL": 79.0,
                },
            ]
        }
    )
    res = import_tools(iso_json, fmt="auto", strict=True)
    assert res.detected_format == "json"
    assert res.imported_count == 2
    assert res.skipped_count == 0
    em, dr = res.tools
    assert em.id == "ISO_EM_10"
    assert em.category == ToolCategory.ENDMILL
    assert em.live_tool is True
    assert em.diameter == 10.0 and em.nose_radius == 0.5 and em.flutes == 4
    assert em.flute_length == 26.0 and em.overall_length == 72.0
    assert dr.category == ToolCategory.DRILL
    assert dr.tip_angle_deg == 140.0 and dr.live_tool is False

    # Lossless CSV export -> re-import round-trip + UserLibraryStore persistence
    csv_text = export_tools_csv(res.tools)
    res2 = import_tools(csv_text, fmt="csv", strict=True)
    assert res2.imported_count == 2
    assert [t.model_dump() for t in res2.tools] == [t.model_dump() for t in res.tools]

    store = UserLibraryStore(tmp_path / "lib")
    store.upsert_tools_batch(res2.tools)
    reloaded = UserLibraryStore(tmp_path / "lib").list_tools()
    by_id = {t.id: t for t in reloaded}
    assert "ISO_EM_10" in by_id and by_id["ISO_EM_10"].flutes == 4
    assert "ISO_DR_6_8" in by_id and by_id["ISO_DR_6_8"].tip_angle_deg == 140.0


def test_tool_and_holder_import_semicolon_csv_and_iso13399_xml() -> None:
    semicolon_csv = (
        "\ufeffid;number;name;category;DC;RE;LCF;OAL;vc;feed\n"
        "CSV_T1;14;VNMG Finish;vnmg;12,0;0,4;18,0;65,0;240;0,12\n"
        "\n"
        "CSV_T2;15;Ball Mill D6;ball_nose;6,0;3,0;16,0;60,0;210;0,06\n"
    )
    res_csv = import_tools(semicolon_csv, fmt="auto", strict=True)
    assert res_csv.detected_format == "csv"
    assert res_csv.imported_count == 2
    assert res_csv.tools[0].category == ToolCategory.TURNING_FINISH
    assert res_csv.tools[0].nose_radius == pytest.approx(0.4)
    assert res_csv.tools[1].category == ToolCategory.BALLMILL
    assert res_csv.tools[1].diameter == pytest.approx(6.0)

    iso_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <GTC xmlns="urn:iso:std:iso:13399">
      <CuttingTool id="XML_EM12" designation="ISO13399 Endmill D12">
        <Parameter name="CUTTING_ITEM_TYPE" value="end_mill"/>
        <Parameter name="DC" value="12.0"/>
        <Parameter name="RE" value="1.0"/>
        <Parameter name="NOF" value="5"/>
        <Parameter name="LCF" value="30.0"/>
        <Parameter name="OAL" value="83.0"/>
      </CuttingTool>
      <AdaptiveItem id="XML_HSK63" designation="HSK63A Shrink Slim L90">
        <Parameter name="ADINTMS" value="HSK63A"/>
        <Parameter name="LPR" value="90.0"/>
        <Parameter name="BD" value="46.0"/>
        <Parameter name="DCONWS" value="24.0"/>
        <Parameter name="RPMX" value="24000"/>
      </AdaptiveItem>
    </GTC>
    """
    t_res = import_tools(iso_xml, fmt="auto", strict=True)
    assert t_res.detected_format == "iso13399_xml"
    assert t_res.imported_count == 1
    assert t_res.tools[0].id == "XML_EM12"
    assert t_res.tools[0].diameter == 12.0 and t_res.tools[0].flutes == 5

    h_res = import_holders(iso_xml, fmt="iso13399_xml", strict=True)
    assert h_res.imported_count == 1
    h = h_res.holders[0]
    assert h.id == "XML_HSK63"
    assert h.taper == "HSK-A63"
    assert h.gauge_length_mm == 90.0 and h.body_diameter_mm == 46.0 and h.max_rpm == 24000

    # Holder CSV export -> re-import round-trip
    h_csv = export_holders_csv(h_res.holders)
    h_res2 = import_holders(h_csv, fmt="csv", strict=True)
    assert h_res2.holders[0].model_dump() == h.model_dump()


def test_import_validation_guards_and_xxe_rejection() -> None:
    # Empty payload rejected
    with pytest.raises(ValueError, match="empty"):
        import_tools("   ")

    # XXE / DOCTYPE rejected
    xxe_xml = '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><GTC/>'
    with pytest.raises(ValueError, match="Unsafe XML"):
        import_tools(xxe_xml, fmt="iso13399_xml")
    with pytest.raises(ValueError, match="Unsafe XML"):
        import_holders(xxe_xml, fmt="iso13399_xml")

    # Mixed valid + invalid records: strict=False collects errors cleanly, strict=True raises
    mixed_json = json.dumps(
        [
            {"id": "OK_1", "number": 1, "name": "Good Endmill", "category": "endmill", "diameter": 8.0},
            {"id": "BAD_DIAM", "number": 2, "name": "Zero Diam", "category": "endmill", "diameter": -5.0},
            {"id": "BAD_LEN", "number": 3, "name": "Flute>OAL", "category": "endmill", "diameter": 10.0, "flute_length": 90.0, "overall_length": 60.0},
            {"id": "BAD_NUM", "number": 150, "name": "Bad Num", "category": "endmill", "diameter": 10.0},
            {"id": "BAD_NAN", "number": 4, "name": "NaN Diam", "category": "endmill", "diameter": "NaN"},
        ]
    )
    partial = import_tools(mixed_json, fmt="json", strict=False)
    assert partial.imported_count == 1
    assert partial.skipped_count == 4
    assert [e.raw_id for e in partial.errors] == ["BAD_DIAM", "BAD_LEN", "BAD_NUM", "BAD_NAN"]

    with pytest.raises(ValueError, match="failed validation"):
        import_tools(mixed_json, fmt="json", strict=True)

    # Holder proportion and RPM guards
    bad_holders = json.dumps(
        [
            {"id": "H_BAD_COLLET", "taper": "BT40", "gauge_length_mm": 70, "body_diameter_mm": 30, "collet_diameter_mm": 55},
            {"id": "H_BAD_RPM", "taper": "BT40", "gauge_length_mm": 70, "body_diameter_mm": 40, "max_rpm": 200},
        ]
    )
    h_partial = import_holders(bad_holders, fmt="json", strict=False)
    assert h_partial.imported_count == 0
    assert h_partial.skipped_count == 2


# ---------------------------------------------------------------------------
# 2. Declarative YAML / JSON Postprocessor Definitions
# ---------------------------------------------------------------------------

def test_declarative_post_yaml_json_and_fallback_parser(tmp_path: Path) -> None:
    yaml_text = """
# Shop-specific HAAS ST-20Y through-spindle coolant profile
key: haas_st20y_tsc
name: HAAS ST-20Y TSC Shop Post
base_dialect: haas
base_preset: haas_ngc_lathe
file_extension: .nc
comment_banner: "Shop Floor Test (Серия 01)"
config:
  use_line_numbers: true
  line_number_start: 100
  line_number_step: 5
  retract_mode: G53
  program_header_lines:
    - "G103 P1"
  program_footer_lines:
    - "M31"
code_replacements:
  M08: M88
  M09: M89
"""
    # Verify both standard loader AND dependency-free fallback YAML parser directly
    fallback_dict = _parse_simple_yaml(yaml_text)
    assert fallback_dict["key"] == "haas_st20y_tsc"
    assert fallback_dict["config"]["use_line_numbers"] is True
    assert fallback_dict["config"]["line_number_start"] == 100
    assert fallback_dict["config"]["program_header_lines"] == ["G103 P1"]
    assert fallback_dict["code_replacements"] == {"M08": "M88", "M09": "M89"}

    defn = parse_post_definition_text(yaml_text, fmt="yaml")
    assert defn.key == "haas_st20y_tsc"
    assert defn.base_dialect == "haas"
    assert defn.file_extension == ".nc"

    # Dump YAML -> save to file -> reload via load_post_definition_file
    dumped = dump_post_definition_yaml(defn)
    f_yaml = tmp_path / "haas_st20y_tsc.yaml"
    f_yaml.write_text(dumped, encoding="utf-8")
    reloaded = load_post_definition_file(f_yaml)
    assert reloaded.model_dump() == defn.model_dump()

    # Run postprocessor directly on a minimal SetupToolpath
    machine = get_machine_profile("haas_sl30")
    stp = SetupToolpath(
        setup_id="setup_1",
        setup_name="Setup 1",
        program_number=3101,
        operations=[
            OperationToolpath(
                operation_id="op1",
                operation_name="Face",
                operation_kind="face",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.COMMENT, comment="Keep M08 inside comment"),
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, spindle_speed=1500),
                    ToolpathBlock(motion=MotionType.RAPID, x=22.0, z=2.0, coolant=CoolantMode.FLOOD),
                    ToolpathBlock(motion=MotionType.LINEAR, x=0.0, z=0.0, feed=0.2),
                    ToolpathBlock(motion=MotionType.RAPID, x=22.0, z=5.0, coolant=CoolantMode.OFF),
                ],
            )
        ],
    )
    post = DeclarativePostProcessor(defn)
    gcode = post.post_process(stp, machine, wcs_code="G54")
    assert "G103 P1" in gcode
    assert "M88" in gcode
    assert "M89" in gcode
    assert "N100 " in gcode
    assert "(Shop Floor Test Seriya 01)" in gcode
    assert "(Keep M08 inside comment)" in gcode
    # Ensure raw M08 was replaced outside comments
    exec_lines = [ln for ln in gcode.splitlines() if not ln.strip().startswith("(")]
    assert not any(re.search(r"(?<![A-Z0-9])M08(?![A-Z0-9])", ln) for ln in exec_lines)


def test_declarative_post_validation_rejects_bad_inputs() -> None:
    # Reserved built-in key forbidden
    with pytest.raises(ValueError, match="reserved"):
        DeclarativePostDefinition(key="haas", name="Override HAAS", base_dialect="haas")

    # Invalid key characters
    with pytest.raises(ValueError, match="Invalid postprocessor key"):
        DeclarativePostDefinition(key="99 Bad Key", name="Bad", base_dialect="fanuc")

    # Invalid extension
    with pytest.raises(ValueError, match="file_extension"):
        DeclarativePostDefinition(key="my_post", name="Bad Ext", base_dialect="fanuc", file_extension="nc")

    # Unknown preset
    with pytest.raises(ValueError, match="Unknown base_preset"):
        DeclarativePostDefinition(key="my_post", name="Bad Preset", base_dialect="fanuc", base_preset="does_not_exist")

    # Tabs in YAML indentation rejected by fallback parser
    with pytest.raises(ValueError, match="tabs"):
        _parse_simple_yaml("key: test\n\tname: bad\n")


# ---------------------------------------------------------------------------
# 3. 5-Axis Collision & Rotary-Limit Inspector (Backend + API + Studio UI)
# ---------------------------------------------------------------------------

def test_rotary_limit_checker_groups_contiguous_excursions() -> None:
    machine = get_machine_profile("haas_umc750_5axis")  # b_min=-35, b_max=120
    frames = [
        SimulationFrame(op_id="op_5ax", op_name="5-Axis", tool_number=2, motion="linear", x=0, y=0, z=20, b=10.0),
        SimulationFrame(op_id="op_5ax", op_name="5-Axis", tool_number=2, motion="linear", x=5, y=0, z=20, b=-40.0),
        SimulationFrame(op_id="op_5ax", op_name="5-Axis", tool_number=2, motion="linear", x=10, y=0, z=20, b=-52.5),
        SimulationFrame(op_id="op_5ax", op_name="5-Axis", tool_number=2, motion="linear", x=15, y=0, z=20, b=-41.0),
        SimulationFrame(op_id="op_5ax", op_name="5-Axis", tool_number=2, motion="linear", x=20, y=0, z=20, b=15.0),
        SimulationFrame(op_id="op_5ax", op_name="5-Axis", tool_number=2, motion="linear", x=25, y=0, z=20, b=128.0),
    ]
    issues = check_rotary_and_axis_limits(frames, machine)
    assert len(issues) == 2

    first, second = issues
    assert first["code"] == "ROTARY_LIMIT_EXCEEDED"
    assert first["frame_index"] == 1
    assert first["frame_end_index"] == 3
    assert first["x"] == 10.0  # Peak excursion at frame 2 (b=-52.5)
    assert "-52.50" in first["message"]

    assert second["code"] == "ROTARY_LIMIT_EXCEEDED"
    assert second["frame_index"] == 5
    assert second["frame_end_index"] == 5
    assert "128.00" in second["message"]

    # Clean within-limits trajectory yields 0 issues
    clean = [
        SimulationFrame(op_id="op_ok", op_name="OK", tool_number=2, motion="linear", x=0, y=0, z=20, b=25.0, c=450.0)
    ]
    assert check_rotary_and_axis_limits(clean, machine) == []

    # Non-continuous C axis rejects |C| > 360
    mill3 = get_machine_profile("haas_vf2_mill")  # c_continuous=False
    bad_c = [SimulationFrame(op_id="op_c", op_name="C", tool_number=1, motion="linear", x=0, y=0, z=10, c=410.0)]
    c_issues = check_rotary_and_axis_limits(bad_c, mill3)
    assert len(c_issues) == 1 and "C=410.00" in c_issues[0]["message"]


def test_5axis_simulation_emits_axis_limits_and_frame_indexed_rotary_violations() -> None:
    machine: MachineProfile = get_machine_profile("haas_umc750_5axis")
    tools = default_mill_tool_library()
    ball = next(t for t in tools if t.id == "M03_BALL_6")
    setup = SetupSpec(
        id="setup_5ax_lim",
        name="5-Axis Limit Test",
        program_number=5101,
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=30.0),
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=30.0),
        operations=[
            OperationSpec(
                id="op_overtilt",
                name="Over-Tilted Pass",
                kind=OperationKind.MILL_5AXIS_SURFACE,
                tool_id=ball.id,
            )
        ],
    )
    project = ProjectSpec(
        name="5Ax Limit Project",
        machine_key=machine.key,
        postprocessor="haas",
        tools=tools,
        setups=[setup],
    )
    stp = SetupToolpath(
        setup_id=setup.id,
        setup_name=setup.name,
        program_number=5101,
        operations=[
            OperationToolpath(
                operation_id="op_overtilt",
                operation_name="Over-Tilted Pass",
                operation_kind=OperationKind.MILL_5AXIS_SURFACE.value,
                tool_id=ball.id,
                tool_number=ball.number,
                tool_offset=ball.offset,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=45.0, b=0.0, c=0.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=32.0, b=-20.0, c=0.0, feed=600.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=32.0, b=-48.0, c=10.0, feed=600.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=0.0, z=32.0, b=-50.0, c=20.0, feed=600.0),
                    ToolpathBlock(motion=MotionType.RAPID, x=20.0, y=0.0, z=45.0, b=0.0, c=0.0),
                ],
            )
        ],
    )
    sim = simulate_setup(setup, stp, project, machine, include_mesh=False)
    assert sim.axis_limits is not None
    assert sim.axis_limits["b_min"] == -35.0 and sim.axis_limits["b_max"] == 120.0
    assert sim.collision_free is False
    rotary_issues = [c for c in sim.collisions if c.code == "ROTARY_LIMIT_EXCEEDED"]
    assert len(rotary_issues) == 1
    assert rotary_issues[0].frame_index is not None
    assert rotary_issues[0].frame_end_index is not None
    assert 0 <= rotary_issues[0].frame_index <= rotary_issues[0].frame_end_index < len(sim.frames)


# ---------------------------------------------------------------------------
# 4. End-to-End API & Offline Studio Frontend Contract
# ---------------------------------------------------------------------------

def test_v1_1_api_endpoints_and_offline_studio_inspector(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_v11")
    client = TestClient(app)

    # 1. Tool & Holder import/export REST API
    tool_csv = "id,number,name,category,DC,LCF,OAL\nAPI_EM_8,22,API Endmill D8,endmill,8.0,22.0,63.0\n"
    r_imp_t = client.post("/api/libraries/tools/import", json={"content": tool_csv, "format": "csv", "merge": True})
    assert r_imp_t.status_code == 200, r_imp_t.text
    assert r_imp_t.json()["imported_count"] == 1
    r_exp_t = client.get("/api/libraries/tools/export?format=csv")
    assert r_exp_t.status_code == 200 and "API_EM_8" in r_exp_t.text

    holder_json = json.dumps(
        [HolderSpec(id="API_H_BT40", name="API BT40 Slim", taper="BT40", gauge_length_mm=75.0).model_dump()]
    )
    r_imp_h = client.post("/api/libraries/holders/import", json={"content": holder_json, "format": "json"})
    assert r_imp_h.status_code == 200, r_imp_h.text
    assert r_imp_h.json()["imported_count"] == 1
    r_exp_h = client.get("/api/libraries/holders/export?format=json")
    assert r_exp_h.status_code == 200 and "API_H_BT40" in r_exp_h.text

    # Strict invalid import returns 422
    r_bad = client.post("/api/libraries/tools/import", json={"content": "[]", "format": "bad_fmt"})
    assert r_bad.status_code == 422

    # 2. Declarative YAML postprocessor end-to-end through REST G-code generation & verification
    yaml_post = """
key: shop_fanuc_custom
name: Shop Fanuc 0i-TF Custom
base_dialect: fanuc
base_preset: fanuc_0itf
comment_banner: "CUSTOM SHOP PROFILE"
config:
  use_line_numbers: true
  line_number_start: 10
  line_number_step: 10
code_replacements:
  M08: M50
"""
    r_def = client.post("/api/postprocessors/definitions", json={"content": yaml_post, "format": "yaml"})
    assert r_def.status_code == 200, r_def.text
    assert r_def.json()["definition"]["key"] == "shop_fanuc_custom"

    posts = client.get("/api/postprocessors").json()
    custom_entry = next((p for p in posts if p["key"] == "shop_fanuc_custom"), None)
    assert custom_entry is not None and custom_entry["declarative"] is True

    pid = client.post("/api/parts/generate", json={"family": "shaft"}).json()["part_id"]
    proj_id = client.post(
        "/api/projects/plan",
        json={"part_id": pid, "machine_key": "fanuc_0itf_turnmill", "postprocessor": "shop_fanuc_custom"},
    ).json()["project_id"]
    client.post(f"/api/projects/{proj_id}/calculate")
    gc_resp = client.get(f"/api/projects/{proj_id}/gcode?setup_id=setup_1&postprocessor=shop_fanuc_custom")
    assert gc_resp.status_code == 200, gc_resp.text
    s1 = gc_resp.json()["setups"][0]
    assert s1["verification"]["valid"] is True, s1["verification"]["issues"]
    assert "(CUSTOM SHOP PROFILE)" in s1["gcode"]
    assert "N10 " in s1["gcode"]

    # Setup sheet also works cleanly with declarative postprocessor
    sheet_r = client.get(f"/api/projects/{proj_id}/setup-sheet?format=json")
    assert sheet_r.status_code == 200, sheet_r.text

    # Delete custom post definition
    r_del = client.delete("/api/postprocessors/definitions/shop_fanuc_custom")
    assert r_del.status_code == 200
    assert all(d["key"] != "shop_fanuc_custom" for d in r_del.json())

    # 3. Verify simulation payload exposes axis_limits & Studio UI stays 100% offline with new inspector elements
    sim_resp = client.get(f"/api/projects/{proj_id}/simulation/setup_1")
    assert sim_resp.status_code == 200
    assert "axis_limits" in sim_resp.json()

    index_html = (_REPO_ROOT / "frontend/index.html").read_text(encoding="utf-8")
    for elem_id in ("simCollisionTrack", "btnPrevIssue", "btnNextIssue", "postDefUpload"):
        assert elem_id in index_html, f"Missing Studio UI element #{elem_id}"

    for js_rel in ("frontend/js/viewport3d.js", "frontend/js/panels.js", "frontend/js/main.js"):
        src = (_REPO_ROOT / js_rel).read_text(encoding="utf-8")
        assert "http://" not in src and "https://" not in src, f"External URL found in {js_rel}"
    assert "highlightCollisionPoint" in (_REPO_ROOT / "frontend/js/viewport3d.js").read_text(encoding="utf-8")
    assert "ROTARY_LIMIT_EXCEEDED" in (_REPO_ROOT / "frontend/js/panels.js").read_text(encoding="utf-8")
    assert "/api/libraries/tools/import" in (_REPO_ROOT / "frontend/js/panels.js").read_text(encoding="utf-8")
    assert "/api/postprocessors/definitions" in (_REPO_ROOT / "frontend/js/main.js").read_text(encoding="utf-8")
