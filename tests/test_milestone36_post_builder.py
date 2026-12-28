"""Tests for Milestone 36: Studio Postprocessor Builder, live preview & YAML/JSON profile export."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.postprocessors import (
    PostProcessorConfig,
    apply_post_config_transforms,
    parse_post_definition_text,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_post_config_transforms_decimal_coolant_and_tool_change() -> None:
    sample = "\n".join(
        [
            "%",
            "O1001 (TEST PART X10. M08)",
            "G90 G17 G40 G49 G80",
            "T01 M06",
            "G54 G00 X10. Y-5.5",
            "G43 H01 Z50. M08",
            "G01 Z0. F120.",
            "G68.2 X0. Y0. Z0. I0. J45. K0.",
            "M09",
            "M30",
            "%",
        ]
    )

    cfg = PostProcessorConfig(
        force_decimal_point=False,
        tool_change_style="M06_T",
        coolant_on_code="M88",
        coolant_off_code="M89",
    )
    out = apply_post_config_transforms(sample, cfg, dialect="fanuc")

    # Comment must be untouched
    assert "O1001 (TEST PART X10. M08)" in out
    # Tool change reformatted
    assert "M06 T01" in out
    assert "T01 M06" not in out
    # Coolant replaced
    assert "M88" in out
    assert "M89" in out
    assert "\nM09\n" not in out
    # Trailing decimal point removed from integers, preserved on fractional and G-codes
    assert "X10 Y-5.5" in out
    assert "Z50 M88" in out
    assert "Z0 F120" in out
    assert "G68.2 X0 Y0 Z0 I0 J45 K0" in out

    # Lathe 4-digit tool change style and suppressed coolant
    cfg2 = PostProcessorConfig(
        tool_change_style="T_4DIGIT",
        coolant_on_code="",
        coolant_off_code="",
    )
    out2 = apply_post_config_transforms(sample, cfg2, dialect="fanuc")
    assert "T0101" in out2
    assert "M08" not in out2.replace("(TEST PART X10. M08)", "")
    assert "\nM09\n" not in out2


def test_post_builder_live_preview_and_yaml_json_export(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "pocket_plate"})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]

    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    )
    assert plan.status_code == 200
    project_id = plan.json()["project_id"]

    # Live preview with custom header/footer, M88/M89, M06_T, no trailing dot, IJ arcs, G53 retract, N10
    preview = client.post(
        f"/api/projects/{project_id}/gcode/preview",
        json={
            "setup_id": "setup_1",
            "base_dialect": "fanuc",
            "post_config": {
                "arc_format": "IJ",
                "retract_mode": "G53",
                "use_line_numbers": True,
                "line_number_start": 10,
                "line_number_step": 10,
                "force_decimal_point": False,
                "tool_change_style": "M06_T",
                "coolant_on_code": "M88",
                "coolant_off_code": "M89",
                "program_header_lines": ["G17 G40 G49 G80 G90", "(SHOP SAFETY HEADER)"],
                "program_footer_lines": ["G53 G00 Z0", "(SHOP FOOTER)"],
            },
        },
    )
    assert preview.status_code == 200, preview.text
    pdata = preview.json()
    gcode = pdata["gcode"]
    assert "(SHOP SAFETY HEADER)" in gcode
    assert "(SHOP FOOTER)" in gcode
    assert "M06 T" in gcode
    assert "M88" in gcode
    assert "M89" in gcode
    assert "G53" in gcode
    assert re.search(r"(?m)^N10\s+", gcode)
    # No integer coordinates with trailing dot outside comments
    code_only = "\n".join(re.sub(r"\([^)]*\)", "", ln) for ln in gcode.splitlines())
    assert not re.search(r"[XYZABCUVWRIJKFSPQ]-?\d+\.(?!\d)", code_only)
    assert pdata["iso_verification"]["valid"] is True, pdata["iso_verification"]

    # Save declarative profile and round-trip export in YAML and JSON
    save = client.post(
        "/api/postprocessors/definitions",
        json={
            "definition": {
                "key": "shop_fanuc_custom",
                "name": "Fanuc 0i Shop #1",
                "base_dialect": "fanuc",
                "config": {
                    "arc_format": "IJ",
                    "retract_mode": "G53",
                    "use_line_numbers": True,
                    "force_decimal_point": False,
                    "tool_change_style": "M06_T",
                    "coolant_on_code": "M88",
                    "coolant_off_code": "M89",
                    "program_header_lines": ["G17 G40 G49 G80 G90"],
                },
            }
        },
    )
    assert save.status_code == 200, save.text

    exp_yaml = client.get("/api/postprocessors/definitions/shop_fanuc_custom/export?format=yaml")
    assert exp_yaml.status_code == 200
    parsed_yaml = parse_post_definition_text(exp_yaml.text, fmt="yaml")
    assert parsed_yaml.key == "shop_fanuc_custom"
    assert parsed_yaml.config.force_decimal_point is False
    assert parsed_yaml.config.tool_change_style == "M06_T"
    assert parsed_yaml.config.coolant_on_code == "M88"

    exp_json = client.get("/api/postprocessors/definitions/shop_fanuc_custom/export?format=json")
    assert exp_json.status_code == 200
    parsed_json = json.loads(exp_json.text)
    assert parsed_json["key"] == "shop_fanuc_custom"
    assert parsed_json["config"]["coolant_off_code"] == "M89"

    # Export synthesized profile from built-in dialect
    exp_builtin = client.get("/api/postprocessors/definitions/sinumerik/export?format=yaml")
    assert exp_builtin.status_code == 200
    parsed_builtin = parse_post_definition_text(exp_builtin.text, fmt="yaml")
    assert parsed_builtin.base_dialect == "sinumerik"


def test_post_builder_studio_dom_ids_present() -> None:
    html = (_REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    required_ids = [
        "btnTogglePostBuilder",
        "postBuilderBox",
        "pbKey",
        "pbName",
        "pbDialect",
        "pbToolChange",
        "pbCoolantOn",
        "pbCoolantOff",
        "pbLineStep",
        "pbDecimalPoint",
        "pbEmitM01",
        "pbHeader",
        "pbFooter",
        "btnPbSave",
        "btnPbExportYaml",
        "btnPbExportJson",
        "btnPbReset",
    ]
    for dom_id in required_ids:
        assert f'id="{dom_id}"' in html, f"Missing DOM ID #{dom_id} in frontend/index.html"
