"""Declarative YAML/JSON postprocessor definition loader and runtime wrapper."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from opencam.models.cldata import SetupToolpath
from opencam.models.machines import MachineProfile

from .base import (
    POST_CONFIG_PRESETS,
    PostProcessor,
    PostProcessorConfig,
    apply_post_config_transforms,
    find_unsafe_nc_injection,
    get_post_config_preset,
    get_postprocessor,
    sanitize_comment,
)

BaseDialect = Literal["haas", "fanuc", "sinumerik", "heidenhain", "mazak", "okuma", "brother", "syntec", "baltsystem"]
_RESERVED_KEYS = {"haas", "fanuc", "sinumerik", "heidenhain", "mazak", "okuma", "brother", "syntec", "baltsystem"}
_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_DEFAULT_EXT_BY_DIALECT: dict[str, str] = {
    "haas": ".nc",
    "fanuc": ".nc",
    "sinumerik": ".mpf",
    "heidenhain": ".h",
    "mazak": ".eia",
    "okuma": ".min",
    "brother": ".nc",
    "syntec": ".nc",
    "baltsystem": ".nc",
}


class DeclarativePostDefinition(BaseModel):
    """Shop-configurable postprocessor profile defined declaratively in YAML or JSON."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(description="Unique machine postprocessor key (e.g. 'haas_st20y_tsc')")
    name: str = Field(min_length=2, max_length=120)
    base_dialect: BaseDialect = "haas"
    base_preset: Optional[str] = Field(default=None, description="Optional preset from POST_CONFIG_PRESETS")
    file_extension: Optional[str] = Field(default=None, description="Output extension, e.g. '.nc', '.mpf', '.eia'")
    description: Optional[str] = None
    machine_key: Optional[str] = None
    config: PostProcessorConfig = Field(default_factory=PostProcessorConfig)
    code_replacements: dict[str, str] = Field(
        default_factory=dict,
        description="Token-boundary NC code substitutions outside comments (e.g. {'M08': 'M88'})",
    )
    comment_banner: Optional[str] = Field(
        default=None,
        description="Optional sanitized shop header comment injected near top of program",
    )

    @field_validator("key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        norm = v.strip().lower()
        if norm in _RESERVED_KEYS:
            raise ValueError(f"Postprocessor key '{norm}' is reserved for a built-in dialect")
        if not _KEY_RE.match(norm):
            raise ValueError(
                f"Invalid postprocessor key '{v}'. Use 2-64 lowercase chars [a-z0-9_-] starting with a letter."
            )
        return norm

    @field_validator("file_extension")
    @classmethod
    def _validate_ext(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        if not s.startswith(".") or len(s) > 12 or not re.match(r"^\.[A-Za-z0-9]+$", s):
            raise ValueError(f"Invalid file_extension '{v}'. Expected e.g. '.nc', '.mpf', '.h', '.eia'.")
        return s.lower()

    @field_validator("base_preset")
    @classmethod
    def _validate_preset(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        k = v.strip().lower()
        if k not in POST_CONFIG_PRESETS:
            raise ValueError(f"Unknown base_preset '{v}'. Available: {sorted(POST_CONFIG_PRESETS)}")
        return k

    @field_validator("code_replacements")
    @classmethod
    def _validate_replacements(cls, v: dict[str, str]) -> dict[str, str]:
        num_only_re = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
        # Standard Heidenhain / shop spindle+coolant combined aliases that preserve spindle direction (CW->CW, CCW->CCW)
        safe_spindle_coolant_pairs = {("M3", "M13"), ("M03", "M13"), ("M4", "M14"), ("M04", "M14")}
        cleaned: dict[str, str] = {}
        for src, dst in v.items():
            s_src = str(src).strip()
            s_dst = str(dst).strip()
            if not s_src:
                raise ValueError("code_replacements cannot contain an empty source token")
            if "\n" in s_src or "\r" in s_src or "\n" in s_dst or "\r" in s_dst or ";" in s_dst:
                raise ValueError("code_replacements keys/values must be single-line tokens without ';'")
            if num_only_re.match(s_src) or num_only_re.match(s_dst):
                raise ValueError(f"code_replacements cannot rewrite bare numeric literals: '{s_src}' -> '{s_dst}'")
            if (s_src.upper(), s_dst.upper()) in safe_spindle_coolant_pairs:
                cleaned[s_src] = s_dst
                continue
            bad_src = find_unsafe_nc_injection(s_src, allow_header_modals=False)
            bad_dst = find_unsafe_nc_injection(s_dst, allow_header_modals=False)
            if bad_src is not None or bad_dst is not None:
                raise ValueError(
                    f"code_replacements cannot modify or inject motion/coordinate/offset/unit/macro tokens: "
                    f"'{s_src}' -> '{s_dst}' ({bad_src or bad_dst})"
                )
            cleaned[s_src] = s_dst
        return cleaned

    @model_validator(mode="after")
    def _apply_defaults(self) -> "DeclarativePostDefinition":
        if self.file_extension is None:
            self.file_extension = _DEFAULT_EXT_BY_DIALECT[self.base_dialect]
        return self

    def resolved_config(self, runtime_override: Optional[PostProcessorConfig] = None) -> PostProcessorConfig:
        """Merge base_preset -> declarative config -> optional runtime overrides."""
        base = get_post_config_preset(self.base_preset) if self.base_preset else PostProcessorConfig()
        merged = base.model_dump()
        # Overlay explicit declarative config fields
        decl_dump = self.config.model_dump()
        for field_name in self.config.model_fields_set:
            merged[field_name] = decl_dump[field_name]
        # If constructed from dict/model without fields_set tracking, still apply non-default values
        if not self.config.model_fields_set:
            default_dump = PostProcessorConfig().model_dump()
            for k, val in decl_dump.items():
                if val != default_dump[k]:
                    merged[k] = val

        if runtime_override is not None:
            rt_dump = runtime_override.model_dump()
            for k in runtime_override.model_fields_set:
                # Keep declarative headers/footers unless runtime explicitly provided replacements
                if k in {"program_header_lines", "program_footer_lines"} and not rt_dump[k]:
                    continue
                merged[k] = rt_dump[k]
        return PostProcessorConfig(**merged)


def _replace_outside_comments(line: str, replacements: dict[str, str], dialect: str) -> str:
    """Apply single-pass token-boundary replacements only to executable NC segments, never corrupting comments."""
    if not replacements:
        return line
    stripped = line.strip()
    if not stripped or stripped.startswith(";"):
        return line

    sorted_keys = sorted(replacements.keys(), key=len, reverse=True)
    pat = re.compile(
        "|".join(rf"(?<![A-Za-z0-9_.]){re.escape(src)}(?![A-Za-z0-9_.])" for src in sorted_keys)
    )

    def _sub_code(segment: str) -> str:
        return pat.sub(lambda m: replacements[m.group(0)], segment)

    if dialect in {"sinumerik", "heidenhain"}:
        if ";" in line:
            idx = line.index(";")
            return _sub_code(line[:idx]) + line[idx:]
        return _sub_code(line)

    # Haas / Fanuc / Mazak: preserve every parenthesized comment "(...)" while rewriting all code segments
    parts = re.split(r"(\([^)]*\))", line)
    for i in range(0, len(parts), 2):
        if parts[i]:
            parts[i] = _sub_code(parts[i])
    return "".join(parts)


def _format_banner_line(banner: str, dialect: str) -> str:
    clean = sanitize_comment(banner)
    if dialect in {"sinumerik", "heidenhain"}:
        return f"; {clean}"
    return f"({clean})"


class DeclarativePostProcessor(PostProcessor):
    """Runtime PostProcessor driven by a DeclarativePostDefinition without custom Python code."""

    def __init__(self, definition: DeclarativePostDefinition) -> None:
        self.definition = definition
        self.key = definition.key
        self.display_name = definition.name
        self.file_extension = definition.file_extension or _DEFAULT_EXT_BY_DIALECT[definition.base_dialect]
        self.base_dialect = definition.base_dialect

    def post_process(
        self,
        setup_tp: SetupToolpath,
        machine: MachineProfile,
        wcs_code: str = "G54",
        config: Optional[PostProcessorConfig] = None,
    ) -> str:
        base_post = get_postprocessor(self.definition.base_dialect)
        eff_cfg = self.definition.resolved_config(runtime_override=config)
        # For Heidenhain Klartext, inject comment_banner via program_header_lines so BEGIN PGM remains block 0
        # and sequential block numbering (0, 1, 2, ...) stays intact.
        inject_banner_post = bool(self.definition.comment_banner)
        if self.definition.comment_banner and self.definition.base_dialect == "heidenhain":
            eff_cfg = eff_cfg.model_copy(
                update={
                    "program_header_lines": [
                        self.definition.comment_banner,
                        *eff_cfg.program_header_lines,
                    ]
                }
            )
            inject_banner_post = False

        raw_gcode = base_post.post_process(setup_tp, machine, wcs_code=wcs_code, config=eff_cfg)
        raw_gcode = apply_post_config_transforms(raw_gcode, eff_cfg, dialect=self.definition.base_dialect)

        lines = raw_gcode.splitlines()
        if self.definition.code_replacements:
            lines = [
                _replace_outside_comments(ln, self.definition.code_replacements, self.definition.base_dialect)
                for ln in lines
            ]

        if inject_banner_post and self.definition.comment_banner:
            banner_line = _format_banner_line(self.definition.comment_banner, self.definition.base_dialect)
            # Insert right after % / O-program header or Sinumerik ; _N_ header line
            insert_at = 0
            for idx, ln in enumerate(lines[:4]):
                s = re.sub(r"^(?:N\d+|\d+)\s+", "", ln.strip())
                if s == "%" or s.startswith(("O", "BEGIN PGM", "; _N_")):
                    insert_at = idx + 1
            lines.insert(insert_at, banner_line)

        return "\n".join(lines) + ("\n" if raw_gcode.endswith("\n") else "")


# ---- Dependency-free YAML subset parser (used when PyYAML is not installed) ----

def _split_yaml_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escape = False
    for ch in inner:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == "," and not in_single and not in_double:
            items.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _find_yaml_colon(content: str) -> int:
    in_single = False
    in_double = False
    escape = False
    for idx, ch in enumerate(content):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_double:
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(content) or content[idx + 1].isspace():
                return idx
    return -1


def _parse_yaml_scalar(token: str) -> Any:
    s = token.strip()
    if s == "" or s in {"null", "Null", "NULL", "~"}:
        return None
    if s in {"true", "True", "TRUE"}:
        return True
    if s in {"false", "False", "FALSE"}:
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s.startswith('"'):
            try:
                return json.loads(s)
            except Exception:
                return s[1:-1]
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in _split_yaml_flow_items(inner)]
    if s.startswith("{") and s.endswith("}"):
        try:
            return json.loads(s)
        except Exception:
            pass
    try:
        if re.fullmatch(r"[+-]?\d+", s):
            return int(s)
        if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", s):
            return float(s)
    except ValueError:
        pass
    return s


def _strip_yaml_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_simple_yaml(text: str) -> Any:
    """Clean, dependency-free parser for standard YAML mappings, nested dicts, and sequences."""
    raw_lines: list[tuple[int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if "\t" in raw[: len(raw) - len(raw.lstrip(" \t"))]:
            raise ValueError(f"YAML indentation error on line {lineno}: tabs are not allowed")
        cleaned = _strip_yaml_inline_comment(raw)
        stripped = cleaned.strip()
        if not stripped:
            continue
        if stripped == "---":
            continue
        if stripped == "...":
            break
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        raw_lines.append((indent, cleaned.lstrip(" ")))

    if not raw_lines:
        return {}

    def _is_seq_line(content: str) -> bool:
        return content.startswith("- ") or content == "-"

    def _parse_block(start: int, base_indent: int) -> tuple[Any, int]:
        if _is_seq_line(raw_lines[start][1]):
            arr: list[Any] = []
            idx = start
            while idx < len(raw_lines):
                ind, content = raw_lines[idx]
                if ind < base_indent:
                    break
                if ind != base_indent or not _is_seq_line(content):
                    break
                rest = content[2:].strip() if content.startswith("- ") else ""
                if rest:
                    arr.append(_parse_yaml_scalar(rest))
                    idx += 1
                else:
                    if idx + 1 < len(raw_lines) and raw_lines[idx + 1][0] > base_indent:
                        sub, idx = _parse_block(idx + 1, raw_lines[idx + 1][0])
                        arr.append(sub)
                    else:
                        arr.append(None)
                        idx += 1
            return arr, idx

        mapping: dict[str, Any] = {}
        idx = start
        while idx < len(raw_lines):
            ind, content = raw_lines[idx]
            if ind < base_indent:
                break
            if ind > base_indent:
                raise ValueError(f"Unexpected YAML indentation near '{content}'")
            colon_idx = _find_yaml_colon(content)
            if colon_idx < 0:
                raise ValueError(f"Expected 'key: value' mapping entry near '{content}'")
            key_raw = content[:colon_idx]
            val_raw = content[colon_idx + 1 :]
            key = str(_parse_yaml_scalar(key_raw.strip()))
            val_str = val_raw.strip()
            if val_str:
                mapping[key] = _parse_yaml_scalar(val_str)
                idx += 1
            else:
                if idx + 1 < len(raw_lines):
                    next_ind, next_content = raw_lines[idx + 1]
                    if next_ind > base_indent or (next_ind == base_indent and _is_seq_line(next_content)):
                        sub, idx = _parse_block(idx + 1, next_ind)
                        mapping[key] = sub
                        continue
                mapping[key] = None
                idx += 1
        return mapping, idx

    result, _ = _parse_block(0, raw_lines[0][0])
    return result


def parse_post_definition_text(
    content: str,
    fmt: Literal["auto", "json", "yaml"] = "auto",
) -> DeclarativePostDefinition:
    """Parse a YAML or JSON declarative postprocessor definition into a validated model."""
    text = content.lstrip("\ufeff").strip()
    if not text:
        raise ValueError("Declarative postprocessor definition is empty")

    detected = fmt
    if fmt == "auto":
        detected = "json" if text.startswith("{") else "yaml"

    if detected == "json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON postprocessor definition: {exc}") from exc
    elif detected == "yaml":
        if importlib.util.find_spec("yaml") is not None:
            import yaml

            try:
                data = yaml.safe_load(text)
            except Exception as exc:
                raise ValueError(f"Invalid YAML postprocessor definition: {exc}") from exc
        else:
            data = _parse_simple_yaml(text)
    else:
        raise ValueError(f"Unsupported postprocessor definition format '{fmt}'")

    if not isinstance(data, dict):
        raise ValueError("Declarative postprocessor definition must be a mapping/object")
    return DeclarativePostDefinition.model_validate(data)


def load_post_definition_file(path: str | Path) -> DeclarativePostDefinition:
    """Load and validate a declarative postprocessor definition from a .yaml/.yml/.json file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    ext = p.suffix.lower()
    fmt: Literal["auto", "json", "yaml"] = "json" if ext == ".json" else ("yaml" if ext in {".yaml", ".yml"} else "auto")
    return parse_post_definition_text(text, fmt=fmt)


def dump_post_definition_yaml(defn: DeclarativePostDefinition) -> str:
    """Serialize a DeclarativePostDefinition into clean, human-readable YAML."""
    data = defn.model_dump(exclude_none=True)

    def _emit_scalar(val: Any) -> str:
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, (int, float)):
            return str(val)
        s = str(val)
        needs_quote = (
            not s
            or s != s.strip()
            or any(ch in s for ch in (":", "#", "{", "}", "[", "]", '"', "'", "\n", "\r"))
            or s[0] in ("-", "?", "!", "&", "*", "@", "%", "`", "|", ">", ",")
            or s.lower() in {"true", "false", "null", "yes", "no", "on", "off", "~"}
            or bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s))
        )
        if needs_quote:
            return json.dumps(s, ensure_ascii=False)
        return s

    lines: list[str] = []

    def _emit(obj: dict[str, Any], indent: int = 0) -> None:
        pad = " " * indent
        for k, v in obj.items():
            if isinstance(v, dict):
                if not v:
                    lines.append(f"{pad}{k}: {{}}")
                else:
                    lines.append(f"{pad}{k}:")
                    _emit(v, indent + 2)
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{pad}{k}: []")
                else:
                    lines.append(f"{pad}{k}:")
                    for item in v:
                        lines.append(f"{pad}  - {_emit_scalar(item)}")
            else:
                lines.append(f"{pad}{k}: {_emit_scalar(v)}")

    _emit(data)
    return "\n".join(lines) + "\n"
