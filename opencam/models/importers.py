"""Validated CSV, JSON, and ISO 13399 XML import/export drivers for ToolSpec and HolderSpec libraries."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from .tools import HolderSpec, ToolCategory, ToolSpec

ImportFormat = Literal["auto", "json", "csv", "iso13399_xml"]


class ImportIssue(BaseModel):
    """Single validation or parsing issue discovered while importing a catalog record."""

    index: int = Field(ge=0, description="0-based record index (or 1-based CSV row offset for table rows)")
    field: Optional[str] = None
    raw_id: Optional[str] = None
    message: str


class ToolImportResult(BaseModel):
    """Structured result of importing cutting tools from CSV, JSON, or ISO 13399 XML."""

    detected_format: str
    imported_count: int = 0
    skipped_count: int = 0
    tools: list[ToolSpec] = Field(default_factory=list)
    errors: list[ImportIssue] = Field(default_factory=list)


class HolderImportResult(BaseModel):
    """Structured result of importing tool holders from CSV, JSON, or ISO 13399 XML."""

    detected_format: str
    imported_count: int = 0
    skipped_count: int = 0
    holders: list[HolderSpec] = Field(default_factory=list)
    errors: list[ImportIssue] = Field(default_factory=list)


_CATEGORY_ALIASES: dict[str, ToolCategory] = {
    "turning_rough": ToolCategory.TURNING_ROUGH,
    "rough_turn": ToolCategory.TURNING_ROUGH,
    "cnmg": ToolCategory.TURNING_ROUGH,
    "wnmg": ToolCategory.TURNING_ROUGH,
    "turning_finish": ToolCategory.TURNING_FINISH,
    "finish_turn": ToolCategory.TURNING_FINISH,
    "vnmg": ToolCategory.TURNING_FINISH,
    "dnmg": ToolCategory.TURNING_FINISH,
    "dcmt": ToolCategory.TURNING_FINISH,
    "grooving": ToolCategory.GROOVING,
    "groove": ToolCategory.GROOVING,
    "grooving_insert": ToolCategory.GROOVING,
    "parting": ToolCategory.PARTING,
    "cutoff": ToolCategory.PARTING,
    "cut_off": ToolCategory.PARTING,
    "threading": ToolCategory.THREADING,
    "thread": ToolCategory.THREADING,
    "threading_insert": ToolCategory.THREADING,
    "boring": ToolCategory.BORING,
    "boring_bar": ToolCategory.BORING,
    "drill": ToolCategory.DRILL,
    "twist_drill": ToolCategory.DRILL,
    "carbide_drill": ToolCategory.DRILL,
    "tap": ToolCategory.TAP,
    "rigid_tap": ToolCategory.TAP,
    "endmill": ToolCategory.ENDMILL,
    "end_mill": ToolCategory.ENDMILL,
    "solid_endmill": ToolCategory.ENDMILL,
    "flat_endmill": ToolCategory.ENDMILL,
    "mill": ToolCategory.ENDMILL,
    "ballmill": ToolCategory.BALLMILL,
    "ball_mill": ToolCategory.BALLMILL,
    "ball_nose": ToolCategory.BALLMILL,
    "engraver": ToolCategory.ENGRAVER,
    "engraving": ToolCategory.ENGRAVER,
    "spot_drill": ToolCategory.ENGRAVER,
}

_LIVE_CATEGORIES = {
    ToolCategory.ENDMILL,
    ToolCategory.BALLMILL,
    ToolCategory.ENGRAVER,
}

_TOOL_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "id": ("id", "tool_id", "item_id", "cutter_id", "code", "gtc_id"),
    "number": ("number", "tool_number", "t_number", "t", "pocket", "tool_no"),
    "offset": ("offset", "offset_number", "h_offset", "d_offset", "comp_offset"),
    "turret_station": ("turret_station", "station", "slot"),
    "name": ("name", "designation", "description", "title", "label"),
    "category": ("category", "type", "tool_type", "cutting_item_type", "iso_class"),
    "live_tool": ("live_tool", "driven", "is_live", "rotating"),
    "diameter": ("diameter", "dc", "cutting_diameter", "cutting_diameter_mm", "d", "dia"),
    "nose_radius": ("nose_radius", "re", "corner_radius", "corner_radius_mm", "r_nose"),
    "width": ("width", "cw", "cutting_width", "cutting_width_mm", "insert_width"),
    "flutes": ("flutes", "nof", "zefp", "num_flutes", "teeth"),
    "tip_angle_deg": ("tip_angle_deg", "sig", "point_angle", "point_angle_deg", "tip_angle"),
    "lead_angle_deg": ("lead_angle_deg", "kapr", "entering_angle", "entering_angle_deg", "kr"),
    "clearance_angle_deg": ("clearance_angle_deg", "an", "clearance_angle"),
    "thread_angle_deg": ("thread_angle_deg", "thread_angle", "profile_angle"),
    "flute_length": ("flute_length", "lcf", "apmx", "cut_length", "flute_length_mm"),
    "overall_length": ("overall_length", "oal", "lf", "total_length", "overall_length_mm"),
    "holder_size": ("holder_size", "dconms", "shank_diameter", "shank_mm"),
    "holder_id": ("holder_id", "adaptive_item_id", "holder"),
    "hand": ("hand", "cutting_hand", "iso_hand"),
    "default_vc": ("default_vc", "vc", "surface_speed", "cutting_speed"),
    "default_feed": ("default_feed", "feed", "fn", "fz", "feed_rate"),
    "comment": ("comment", "notes", "remark"),
}

_HOLDER_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "id": ("id", "holder_id", "item_id", "adaptive_item_id", "code", "gtc_id"),
    "name": ("name", "designation", "description", "title", "label"),
    "taper": ("taper", "adintms", "interface", "spindle_interface", "coupling"),
    "gauge_length_mm": ("gauge_length_mm", "gauge_length", "lpr", "lbx", "projection_length", "length_mm"),
    "body_diameter_mm": ("body_diameter_mm", "body_diameter", "bd", "dconms", "outer_diameter_mm"),
    "collet_diameter_mm": ("collet_diameter_mm", "collet_diameter", "dconws", "bd2", "nose_diameter_mm"),
    "max_rpm": ("max_rpm", "rpmx", "max_speed", "speed_limit"),
}

_UNSAFE_XML_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _norm_key(key: str) -> str:
    cleaned = key.strip().lstrip("\ufeff").lower()
    cleaned = re.sub(r"[\s\-/]+", "_", cleaned)
    return cleaned


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _pick_alias(record: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for alias in aliases:
        if alias in record:
            val = record[alias]
            if val is not None and (not isinstance(val, str) or val.strip() != ""):
                return val
    return None


def _parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"1", "true", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "no", "n", "off", ""}:
            return False
    return default


def _parse_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Field '{field_name}' expects a number, got boolean")
    try:
        s = str(value).strip().replace(",", ".")
        num = float(s)
    except Exception as exc:
        raise ValueError(f"Field '{field_name}' is not a valid float: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Field '{field_name}' must be finite, got {value!r}")
    return num


def _parse_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Field '{field_name}' expects an integer, got boolean")
    num = _parse_float(value, field_name)
    if abs(num - round(num)) > 1e-6:
        raise ValueError(f"Field '{field_name}' expects an integer, got {value!r}")
    return int(round(num))


def _normalize_category(raw: Any) -> ToolCategory:
    if isinstance(raw, ToolCategory):
        return raw
    if raw is None:
        return ToolCategory.ENDMILL
    s = _norm_key(str(raw))
    if s in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[s]
    # Partial match for ISO 13399 classification strings
    for key, cat in _CATEGORY_ALIASES.items():
        if key in s:
            return cat
    raise ValueError(
        f"Unsupported tool category {raw!r}. Supported: {', '.join(c.value for c in ToolCategory)}"
    )


def _normalize_taper(raw: Any) -> str:
    if raw is None:
        return "BT40"
    s = str(raw).strip().upper()
    if not s:
        return "BT40"
    compact = s.replace(" ", "").replace("_", "-")
    if compact in {"HSK63A", "HSK-63A", "HSKA63"}:
        return "HSK-A63"
    if compact in {"HSK100A", "HSK-100A", "HSKA100"}:
        return "HSK-A100"
    return compact


def _detect_format(content: str, fmt: ImportFormat) -> str:
    if fmt != "auto":
        return fmt
    stripped = content.lstrip("\ufeff").strip()
    if not stripped:
        raise ValueError("Import content is empty")
    if stripped.startswith(("{", "[")):
        return "json"
    if stripped.startswith("<"):
        return "iso13399_xml"
    return "csv"


def _parse_json_records(content: str, entity_kind: Literal["tools", "holders"]) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(content.lstrip("\ufeff"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON catalog: {exc}") from exc

    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        container_keys = (
            ("tools", "cutting_tools", "items", "tool_assemblies")
            if entity_kind == "tools"
            else ("holders", "adaptive_items", "items")
        )
        items = None
        for ck in container_keys:
            if ck in parsed and isinstance(parsed[ck], list):
                items = parsed[ck]
                break
        if items is None:
            # Allow importing a single JSON object record
            items = [parsed]
    else:
        raise ValueError("JSON catalog must be a list of objects or an object containing a list")

    records: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            records.append({"__invalid_record__": item})
            continue
        flat: dict[str, Any] = {}
        # Flatten nested ISO 13399 style {"parameters": {"DC": 10.0, ...}} or {"iso13399": {...}}
        for k, v in item.items():
            nk = _norm_key(str(k))
            if nk in {"parameters", "iso13399", "gtc", "geometry", "properties"} and isinstance(v, dict):
                for pk, pv in v.items():
                    flat[_norm_key(str(pk))] = pv
            else:
                flat[nk] = v
        records.append(flat)
    return records


def _parse_csv_records(content: str) -> list[dict[str, Any]]:
    text = content.lstrip("\ufeff").strip()
    if not text:
        return []
    first_line = text.splitlines()[0]
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("CSV catalog is missing a header row")
    records: list[dict[str, Any]] = []
    for row in reader:
        if row is None:
            continue
        cleaned = {_norm_key(k): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k is not None}
        if not any(str(v or "").strip() for v in cleaned.values()):
            continue
        records.append(cleaned)
    return records


def _parse_iso13399_xml_records(content: str, entity_kind: Literal["tools", "holders"]) -> list[dict[str, Any]]:
    raw = content.lstrip("\ufeff").strip()
    if _UNSAFE_XML_RE.search(raw):
        raise ValueError("Unsafe XML declarations (DOCTYPE/ENTITY) are forbidden in ISO 13399 catalogs")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid ISO 13399 XML catalog: {exc}") from exc

    tool_tags = {"cuttingtool", "tool", "toolassembly", "cuttingitem"}
    holder_tags = {"adaptiveitem", "holder", "toolholder"}
    target_tags = tool_tags if entity_kind == "tools" else holder_tags
    param_tags = {"parameter", "property", "dimension", "feature", "gtcparameter"}

    # Collect top-level matching entities without double-counting nested sub-components
    # (e.g. a <CuttingItem> nested inside a <CuttingTool> belongs to that tool, not a separate record).
    elements: list[ET.Element] = []

    def _collect(node: ET.Element) -> None:
        tag = _strip_ns(node.tag).lower()
        if tag in target_tags:
            elements.append(node)
            return
        for ch in node:
            _collect(ch)

    _collect(root)

    def _extract_param(node: ET.Element) -> Optional[tuple[str, str]]:
        pname = (
            node.attrib.get("name")
            or node.attrib.get("code")
            or node.attrib.get("id")
            or node.attrib.get("symbol")
        )
        pval = node.attrib.get("value")
        if pval is None and node.text and node.text.strip():
            pval = node.text.strip()
        if pname and pval is not None:
            return _norm_key(pname), pval.strip()
        return None

    def _walk_fields(node: ET.Element, rec: dict[str, Any], *, inherit_only: bool = False) -> None:
        for child in node:
            ctag = _strip_ns(child.tag).lower()
            if entity_kind == "tools" and ctag in holder_tags:
                # Link nested AdaptiveItem/Holder ID to tool without leaking holder dimensions into tool fields
                if not _pick_alias(rec, _TOOL_FIELD_ALIASES["holder_id"]):
                    h_id = (
                        child.attrib.get("id")
                        or child.attrib.get("item_id")
                        or child.attrib.get("gtc_id")
                        or child.attrib.get("code")
                    )
                    if h_id and h_id.strip():
                        rec["holder_id"] = h_id.strip()
                continue
            if entity_kind == "tools" and ctag in tool_tags:
                # Nested <CuttingItem> / <CuttingTool> inside <ToolAssembly>: inherit missing geometry only
                for attr_k, attr_v in child.attrib.items():
                    nk = _norm_key(_strip_ns(attr_k))
                    if nk not in {"id", "item_id", "gtc_id", "code", "name", "designation", "title"}:
                        rec.setdefault(nk, attr_v.strip())
                _walk_fields(child, rec, inherit_only=True)
                continue
            if ctag in param_tags:
                kv = _extract_param(child)
                if kv is not None:
                    if inherit_only:
                        rec.setdefault(kv[0], kv[1])
                    else:
                        rec[kv[0]] = kv[1]
            elif len(child) == 0 and child.text and child.text.strip():
                nk = _norm_key(ctag)
                if inherit_only:
                    rec.setdefault(nk, child.text.strip())
                else:
                    rec[nk] = child.text.strip()
            else:
                _walk_fields(child, rec, inherit_only=inherit_only)

    records: list[dict[str, Any]] = []
    for elem in elements:
        rec: dict[str, Any] = {}
        for attr_k, attr_v in elem.attrib.items():
            rec[_norm_key(_strip_ns(attr_k))] = attr_v.strip()
        _walk_fields(elem, rec, inherit_only=False)
        records.append(rec)
    return records


def _build_tool_spec(rec: dict[str, Any], index: int) -> ToolSpec:
    if "__invalid_record__" in rec:
        raise ValueError("Record must be a JSON object/mapping")

    raw_id = _pick_alias(rec, _TOOL_FIELD_ALIASES["id"])
    raw_num = _pick_alias(rec, _TOOL_FIELD_ALIASES["number"])
    number = _parse_int(raw_num, "number") if raw_num is not None else min(99, index + 1)
    if not (1 <= number <= 99):
        raise ValueError(f"Tool number must be within 1..99, got {number}")

    raw_offset = _pick_alias(rec, _TOOL_FIELD_ALIASES["offset"])
    offset = _parse_int(raw_offset, "offset") if raw_offset is not None else number
    if not (1 <= offset <= 99):
        raise ValueError(f"Tool offset must be within 1..99, got {offset}")

    raw_station = _pick_alias(rec, _TOOL_FIELD_ALIASES["turret_station"])
    station = _parse_int(raw_station, "turret_station") if raw_station is not None else min(24, number)
    if not (1 <= station <= 24):
        raise ValueError(f"Turret station must be within 1..24, got {station}")

    tool_id = str(raw_id).strip() if raw_id is not None else f"IMP_T{number:02d}_{index + 1}"
    if not tool_id:
        raise ValueError("Tool 'id' cannot be empty")

    category = _normalize_category(_pick_alias(rec, _TOOL_FIELD_ALIASES["category"]))

    raw_name = _pick_alias(rec, _TOOL_FIELD_ALIASES["name"])
    name = str(raw_name).strip() if raw_name is not None else f"{category.value} T{number:02d}"
    if not name:
        raise ValueError("Tool 'name' cannot be empty")

    raw_live = _pick_alias(rec, _TOOL_FIELD_ALIASES["live_tool"])
    live_tool = _parse_bool(raw_live, default=(category in _LIVE_CATEGORIES))

    raw_diam = _pick_alias(rec, _TOOL_FIELD_ALIASES["diameter"])
    diameter = _parse_float(raw_diam, "diameter") if raw_diam is not None else 10.0
    if not (0.0 < diameter <= 500.0):
        raise ValueError(f"Tool diameter must be in (0, 500] mm, got {diameter}")

    raw_re = _pick_alias(rec, _TOOL_FIELD_ALIASES["nose_radius"])
    nose_radius = _parse_float(raw_re, "nose_radius") if raw_re is not None else (0.0 if category == ToolCategory.DRILL else 0.4)
    if not (0.0 <= nose_radius <= 50.0):
        raise ValueError(f"Tool nose_radius must be in [0, 50] mm, got {nose_radius}")

    raw_width = _pick_alias(rec, _TOOL_FIELD_ALIASES["width"])
    width = _parse_float(raw_width, "width") if raw_width is not None else 2.0
    if not (0.0 < width <= 100.0):
        raise ValueError(f"Tool width must be in (0, 100] mm, got {width}")

    raw_flutes = _pick_alias(rec, _TOOL_FIELD_ALIASES["flutes"])
    flutes = _parse_int(raw_flutes, "flutes") if raw_flutes is not None else 2
    if not (1 <= flutes <= 24):
        raise ValueError(f"Tool flutes must be in 1..24, got {flutes}")

    raw_tip = _pick_alias(rec, _TOOL_FIELD_ALIASES["tip_angle_deg"])
    tip_angle = _parse_float(raw_tip, "tip_angle_deg") if raw_tip is not None else 118.0
    if not (10.0 <= tip_angle < 180.0):
        raise ValueError(f"Tool tip_angle_deg must be in [10, 180), got {tip_angle}")

    raw_lead = _pick_alias(rec, _TOOL_FIELD_ALIASES["lead_angle_deg"])
    lead_angle = _parse_float(raw_lead, "lead_angle_deg") if raw_lead is not None else 95.0

    raw_clr = _pick_alias(rec, _TOOL_FIELD_ALIASES["clearance_angle_deg"])
    clearance = _parse_float(raw_clr, "clearance_angle_deg") if raw_clr is not None else 5.0

    raw_thd = _pick_alias(rec, _TOOL_FIELD_ALIASES["thread_angle_deg"])
    thread_angle = _parse_float(raw_thd, "thread_angle_deg") if raw_thd is not None else 60.0

    raw_lcf = _pick_alias(rec, _TOOL_FIELD_ALIASES["flute_length"])
    flute_len = _parse_float(raw_lcf, "flute_length") if raw_lcf is not None else 30.0
    if not (0.0 < flute_len <= 600.0):
        raise ValueError(f"Tool flute_length must be in (0, 600] mm, got {flute_len}")

    raw_oal = _pick_alias(rec, _TOOL_FIELD_ALIASES["overall_length"])
    oal = _parse_float(raw_oal, "overall_length") if raw_oal is not None else max(65.0, flute_len + 20.0)
    if not (0.0 < oal <= 1000.0):
        raise ValueError(f"Tool overall_length must be in (0, 1000] mm, got {oal}")
    if flute_len > oal:
        raise ValueError(f"Tool flute_length ({flute_len} mm) cannot exceed overall_length ({oal} mm)")

    raw_hsize = _pick_alias(rec, _TOOL_FIELD_ALIASES["holder_size"])
    holder_size = _parse_float(raw_hsize, "holder_size") if raw_hsize is not None else max(diameter, 12.0)
    if not (0.0 < holder_size <= 250.0):
        raise ValueError(f"Tool holder_size must be in (0, 250] mm, got {holder_size}")

    raw_hid = _pick_alias(rec, _TOOL_FIELD_ALIASES["holder_id"])
    holder_id = str(raw_hid).strip() if raw_hid is not None else None

    raw_hand = _pick_alias(rec, _TOOL_FIELD_ALIASES["hand"])
    hand = str(raw_hand).strip().upper()[:1] if raw_hand is not None else "R"
    if hand not in {"R", "L", "N"}:
        raise ValueError(f"Tool hand must be R, L, or N, got {raw_hand!r}")

    raw_vc = _pick_alias(rec, _TOOL_FIELD_ALIASES["default_vc"])
    default_vc = _parse_float(raw_vc, "default_vc") if raw_vc is not None else 200.0
    if not (0.0 < default_vc <= 3000.0):
        raise ValueError(f"Tool default_vc must be in (0, 3000] m/min, got {default_vc}")

    raw_feed = _pick_alias(rec, _TOOL_FIELD_ALIASES["default_feed"])
    default_feed = _parse_float(raw_feed, "default_feed") if raw_feed is not None else 0.18
    if not (0.0 < default_feed <= 50.0):
        raise ValueError(f"Tool default_feed must be in (0, 50], got {default_feed}")

    raw_comment = _pick_alias(rec, _TOOL_FIELD_ALIASES["comment"])
    comment = str(raw_comment).strip() if raw_comment is not None else None

    return ToolSpec(
        id=tool_id,
        number=number,
        offset=offset,
        turret_station=station,
        name=name,
        category=category,
        live_tool=live_tool,
        diameter=round(diameter, 4),
        nose_radius=round(nose_radius, 4),
        width=round(width, 4),
        flutes=flutes,
        tip_angle_deg=round(tip_angle, 2),
        lead_angle_deg=round(lead_angle, 2),
        clearance_angle_deg=round(clearance, 2),
        thread_angle_deg=round(thread_angle, 2),
        flute_length=round(flute_len, 3),
        overall_length=round(oal, 3),
        holder_size=round(holder_size, 3),
        holder_id=holder_id or None,
        hand=hand,
        default_vc=round(default_vc, 2),
        default_feed=round(default_feed, 4),
        comment=comment or None,
    )


def _build_holder_spec(rec: dict[str, Any], index: int) -> HolderSpec:
    if "__invalid_record__" in rec:
        raise ValueError("Record must be a JSON object/mapping")

    raw_id = _pick_alias(rec, _HOLDER_FIELD_ALIASES["id"])
    holder_id = str(raw_id).strip() if raw_id is not None else f"IMP_H{index + 1:02d}"
    if not holder_id:
        raise ValueError("Holder 'id' cannot be empty")

    taper = _normalize_taper(_pick_alias(rec, _HOLDER_FIELD_ALIASES["taper"]))
    raw_name = _pick_alias(rec, _HOLDER_FIELD_ALIASES["name"])
    name = str(raw_name).strip() if raw_name is not None else f"{taper} Holder {holder_id}"
    if not name:
        raise ValueError("Holder 'name' cannot be empty")

    raw_gl = _pick_alias(rec, _HOLDER_FIELD_ALIASES["gauge_length_mm"])
    gauge_len = _parse_float(raw_gl, "gauge_length_mm") if raw_gl is not None else 65.0
    if not (10.0 < gauge_len <= 500.0):
        raise ValueError(f"Holder gauge_length_mm must be in (10, 500] mm, got {gauge_len}")

    raw_bd = _pick_alias(rec, _HOLDER_FIELD_ALIASES["body_diameter_mm"])
    body_d = _parse_float(raw_bd, "body_diameter_mm") if raw_bd is not None else 42.0
    if not (8.0 < body_d <= 300.0):
        raise ValueError(f"Holder body_diameter_mm must be in (8, 300] mm, got {body_d}")

    raw_cd = _pick_alias(rec, _HOLDER_FIELD_ALIASES["collet_diameter_mm"])
    collet_d = _parse_float(raw_cd, "collet_diameter_mm") if raw_cd is not None else min(28.0, body_d)
    if not (4.0 < collet_d <= 250.0):
        raise ValueError(f"Holder collet_diameter_mm must be in (4, 250] mm, got {collet_d}")
    if collet_d > body_d * 1.25:
        raise ValueError(
            f"Holder collet_diameter_mm ({collet_d} mm) disproportionately exceeds body_diameter_mm ({body_d} mm)"
        )

    raw_rpm = _pick_alias(rec, _HOLDER_FIELD_ALIASES["max_rpm"])
    max_rpm = _parse_int(raw_rpm, "max_rpm") if raw_rpm is not None else 12000
    if not (500 < max_rpm <= 100000):
        raise ValueError(f"Holder max_rpm must be in (500, 100000], got {max_rpm}")

    return HolderSpec(
        id=holder_id,
        name=name,
        taper=taper,
        gauge_length_mm=round(gauge_len, 3),
        body_diameter_mm=round(body_d, 3),
        collet_diameter_mm=round(collet_d, 3),
        max_rpm=max_rpm,
    )


def import_tools(
    content: str,
    fmt: ImportFormat = "auto",
    strict: bool = False,
) -> ToolImportResult:
    """Parse and validate cutting tool definitions from CSV, JSON, or ISO 13399 XML."""
    detected = _detect_format(content, fmt)
    if detected == "json":
        records = _parse_json_records(content, "tools")
    elif detected == "csv":
        records = _parse_csv_records(content)
    elif detected == "iso13399_xml":
        records = _parse_iso13399_xml_records(content, "tools")
    else:
        raise ValueError(f"Unsupported tool import format '{fmt}'")

    tools: list[ToolSpec] = []
    errors: list[ImportIssue] = []
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records):
        raw_id = str(_pick_alias(rec, _TOOL_FIELD_ALIASES["id"]) or "") or None if isinstance(rec, dict) else None
        try:
            spec = _build_tool_spec(rec, idx)
            if spec.id in seen_ids:
                errors.append(
                    ImportIssue(
                        index=idx,
                        field="id",
                        raw_id=spec.id,
                        message=f"Duplicate tool id '{spec.id}' in import payload",
                    )
                )
                continue
            seen_ids.add(spec.id)
            tools.append(spec)
        except (ValueError, ValidationError) as exc:
            errors.append(ImportIssue(index=idx, raw_id=raw_id, message=str(exc)))

    if strict and errors:
        detail = "; ".join(f"[{e.index}] {e.message}" for e in errors[:5])
        raise ValueError(f"Tool import failed validation ({len(errors)} error(s)): {detail}")

    return ToolImportResult(
        detected_format=detected,
        imported_count=len(tools),
        skipped_count=len(errors),
        tools=tools,
        errors=errors,
    )


def import_holders(
    content: str,
    fmt: ImportFormat = "auto",
    strict: bool = False,
) -> HolderImportResult:
    """Parse and validate tool holder definitions from CSV, JSON, or ISO 13399 XML."""
    detected = _detect_format(content, fmt)
    if detected == "json":
        records = _parse_json_records(content, "holders")
    elif detected == "csv":
        records = _parse_csv_records(content)
    elif detected == "iso13399_xml":
        records = _parse_iso13399_xml_records(content, "holders")
    else:
        raise ValueError(f"Unsupported holder import format '{fmt}'")

    holders: list[HolderSpec] = []
    errors: list[ImportIssue] = []
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records):
        raw_id = str(_pick_alias(rec, _HOLDER_FIELD_ALIASES["id"]) or "") or None if isinstance(rec, dict) else None
        try:
            spec = _build_holder_spec(rec, idx)
            if spec.id in seen_ids:
                errors.append(
                    ImportIssue(
                        index=idx,
                        field="id",
                        raw_id=spec.id,
                        message=f"Duplicate holder id '{spec.id}' in import payload",
                    )
                )
                continue
            seen_ids.add(spec.id)
            holders.append(spec)
        except (ValueError, ValidationError) as exc:
            errors.append(ImportIssue(index=idx, raw_id=raw_id, message=str(exc)))

    if strict and errors:
        detail = "; ".join(f"[{e.index}] {e.message}" for e in errors[:5])
        raise ValueError(f"Holder import failed validation ({len(errors)} error(s)): {detail}")

    return HolderImportResult(
        detected_format=detected,
        imported_count=len(holders),
        skipped_count=len(errors),
        holders=holders,
        errors=errors,
    )


_TOOL_CSV_COLUMNS = [
    "id", "number", "offset", "turret_station", "name", "category", "live_tool",
    "diameter", "nose_radius", "width", "flutes", "tip_angle_deg", "lead_angle_deg",
    "clearance_angle_deg", "thread_angle_deg", "flute_length", "overall_length",
    "holder_size", "holder_id", "hand", "default_vc", "default_feed", "comment",
]

_HOLDER_CSV_COLUMNS = [
    "id", "name", "taper", "gauge_length_mm", "body_diameter_mm", "collet_diameter_mm", "max_rpm",
]


def export_tools_csv(tools: list[ToolSpec]) -> str:
    """Serialize ToolSpec items to a lossless UTF-8 CSV table."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_TOOL_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for t in tools:
        row = t.model_dump(mode="json")
        writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in _TOOL_CSV_COLUMNS})
    return buf.getvalue()


def export_holders_csv(holders: list[HolderSpec]) -> str:
    """Serialize HolderSpec items to a lossless UTF-8 CSV table."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_HOLDER_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for h in holders:
        row = h.model_dump(mode="json")
        writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in _HOLDER_CSV_COLUMNS})
    return buf.getvalue()
