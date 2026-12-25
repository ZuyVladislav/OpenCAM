"""License consistency and packaging metadata checks (Apache-2.0 across Python, Rust, Frontend, Desktop)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_apache_2_license_and_manifest_consistency() -> None:
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic
    assert "Version 2.0, January 2004" in lic
    assert "Copyright 2026 Vladislav Zyuzin" in lic
    assert "generated generated" not in lic

    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Open CASCADE Technology" in notice
    assert "OpenCAMLib" in notice
    assert "Clipper2" in notice

    tp = (ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert "LGPL-2.1" in tp
    assert "Three.js" in tp

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license = "Apache-2.0"' in pyproject

    sim_cargo = (ROOT / "crates" / "opencam-sim" / "Cargo.toml").read_text(encoding="utf-8")
    assert 'license = "Apache-2.0"' in sim_cargo

    desk_cargo = (ROOT / "desktop" / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
    assert 'license = "Apache-2.0"' in desk_cargo

    pkg = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert pkg["license"] == "Apache-2.0"
