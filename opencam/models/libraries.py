"""Persistent user-customizable CNC libraries (tools, holders, machine kinematics, materials)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from .machines import MachineProfile, list_machine_profiles
from .materials import MaterialSpec, list_materials
from .templates import ProcessTemplateSpec, default_process_templates
from .tools import (
    HolderSpec,
    ToolSpec,
    default_holder_library,
    default_mill_tool_library,
    default_turnmill_tool_library,
)

T = TypeVar("T", bound=BaseModel)


class UserLibraryStore:
    """Disk-backed JSON store for custom user tool, holder, machine, and material libraries."""

    def __init__(self, base_dir: str | Path) -> None:
        self.dir = Path(base_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._tools_path = self.dir / "tools.json"
        self._holders_path = self.dir / "holders.json"
        self._machines_path = self.dir / "machines.json"
        self._materials_path = self.dir / "materials.json"
        self._post_defs_path = self.dir / "post_definitions.json"
        self._templates_path = self.dir / "templates.json"

    def _load_list(self, path: Path, model_cls: type[T], defaults: list[T]) -> list[T]:
        if not path.exists():
            self._save_list(path, defaults)
            return list(defaults)
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [model_cls.model_validate(item) for item in raw]

    def _save_list(self, path: Path, items: list[BaseModel]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [item.model_dump() for item in items]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Tools ----
    def list_tools(self) -> list[ToolSpec]:
        defaults = default_turnmill_tool_library() + default_mill_tool_library()
        return self._load_list(self._tools_path, ToolSpec, defaults)

    def upsert_tool(self, tool: ToolSpec) -> list[ToolSpec]:
        items = [t for t in self.list_tools() if t.id != tool.id]
        items.append(tool)
        self._save_list(self._tools_path, items)
        return items

    def upsert_tools_batch(self, tools: list[ToolSpec]) -> list[ToolSpec]:
        by_id = {t.id: t for t in self.list_tools()}
        for t in tools:
            by_id[t.id] = t
        items = list(by_id.values())
        self._save_list(self._tools_path, items)
        return items

    def delete_tool(self, tool_id: str) -> list[ToolSpec]:
        items = [t for t in self.list_tools() if t.id != tool_id]
        self._save_list(self._tools_path, items)
        return items

    # ---- Holders ----
    def list_holders(self) -> list[HolderSpec]:
        return self._load_list(self._holders_path, HolderSpec, default_holder_library())

    def upsert_holder(self, holder: HolderSpec) -> list[HolderSpec]:
        items = [h for h in self.list_holders() if h.id != holder.id]
        items.append(holder)
        self._save_list(self._holders_path, items)
        return items

    def upsert_holders_batch(self, holders: list[HolderSpec]) -> list[HolderSpec]:
        by_id = {h.id: h for h in self.list_holders()}
        for h in holders:
            by_id[h.id] = h
        items = list(by_id.values())
        self._save_list(self._holders_path, items)
        return items

    def delete_holder(self, holder_id: str) -> list[HolderSpec]:
        items = [h for h in self.list_holders() if h.id != holder_id]
        self._save_list(self._holders_path, items)
        return items

    # ---- Machines ----
    def list_machines(self) -> list[MachineProfile]:
        return self._load_list(self._machines_path, MachineProfile, list_machine_profiles())

    def upsert_machine(self, machine: MachineProfile) -> list[MachineProfile]:
        items = [m for m in self.list_machines() if m.key != machine.key]
        items.append(machine)
        self._save_list(self._machines_path, items)
        return items

    def delete_machine(self, machine_key: str) -> list[MachineProfile]:
        items = [m for m in self.list_machines() if m.key != machine_key]
        self._save_list(self._machines_path, items)
        return items

    # ---- Materials ----
    def list_materials(self) -> list[MaterialSpec]:
        return self._load_list(self._materials_path, MaterialSpec, list_materials())

    def upsert_material(self, mat: MaterialSpec) -> list[MaterialSpec]:
        items = [m for m in self.list_materials() if m.key != mat.key]
        items.append(mat)
        self._save_list(self._materials_path, items)
        return items

    def delete_material(self, material_key: str) -> list[MaterialSpec]:
        items = [m for m in self.list_materials() if m.key != material_key]
        self._save_list(self._materials_path, items)
        return items

    # ---- Declarative Postprocessor Definitions ----
    def list_post_definitions(self) -> list[Any]:
        from opencam.postprocessors.declarative import DeclarativePostDefinition

        if not self._post_defs_path.exists():
            return []
        raw = json.loads(self._post_defs_path.read_text(encoding="utf-8"))
        return [DeclarativePostDefinition.model_validate(item) for item in raw]

    def upsert_post_definition(self, defn: Any) -> list[Any]:
        from opencam.postprocessors.declarative import DeclarativePostDefinition

        validated = (
            defn
            if isinstance(defn, DeclarativePostDefinition)
            else DeclarativePostDefinition.model_validate(defn)
        )
        items = [d for d in self.list_post_definitions() if d.key != validated.key]
        items.append(validated)
        self._save_list(self._post_defs_path, items)
        return items

    def delete_post_definition(self, key: str) -> list[Any]:
        norm = key.strip().lower()
        items = [d for d in self.list_post_definitions() if d.key != norm]
        self._save_list(self._post_defs_path, items)
        return items

    # ---- Process Templates (Machining Knowledge Base) ----
    def list_templates(self) -> list[ProcessTemplateSpec]:
        return self._load_list(self._templates_path, ProcessTemplateSpec, default_process_templates())

    def get_template(self, template_id: str) -> ProcessTemplateSpec:
        norm = template_id.strip().lower()
        for tpl in self.list_templates():
            if tpl.id.lower() == norm:
                return tpl
        raise KeyError(f"Process template '{template_id}' not found")

    def upsert_template(self, template: ProcessTemplateSpec) -> list[ProcessTemplateSpec]:
        norm = template.id.strip().lower()
        items = [t for t in self.list_templates() if t.id.lower() != norm]
        items.append(template)
        self._save_list(self._templates_path, items)
        return items

    def delete_template(self, template_id: str) -> list[ProcessTemplateSpec]:
        norm = template_id.strip().lower()
        existing = self.list_templates()
        items = [t for t in existing if t.id.lower() != norm]
        if len(items) == len(existing):
            raise KeyError(f"Process template '{template_id}' not found")
        self._save_list(self._templates_path, items)
        return items
