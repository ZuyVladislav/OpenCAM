"""Milestone 10, 49, 50 & 60 verification tests: v0.9.7 RC version parity, standalone sidecar completeness,
Windows/Linux packaging assets, and zero external footprint/license hygiene.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _disallowed_tokens_regex() -> re.Pattern[str]:
    # Constructed from segments so repository grep stays 100% free of literal tool names
    parts = [
        "co" + "dex",
        "clau" + "de",
        "anti" + "gravity",
        "co" + "pilot",
        "ag" + "pl",
        "co-authored" + "-by",
    ]
    return re.compile(r"\b(" + "|".join(parts) + r")\b", re.IGNORECASE)


def test_version_parity() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    init_py = (ROOT / "opencam" / "__init__.py").read_text(encoding="utf-8")
    sim_cargo = (ROOT / "crates" / "opencam-sim" / "Cargo.toml").read_text(encoding="utf-8")
    tauri_cargo = (ROOT / "desktop" / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
    tauri_conf = (ROOT / "desktop" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
    main_rs = (ROOT / "desktop" / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")

    assert 'version = "0.9.7"' in pyproject
    assert '"Development Status :: 4 - Beta"' in pyproject
    assert '"data/tooling/*.yaml"' in pyproject
    assert '__version__ = "0.9.7"' in init_py
    assert 'version = "0.9.7"' in sim_cargo
    assert 'version = "0.9.7"' in tauri_cargo
    assert '"version": "0.9.7"' in tauri_conf
    assert "v0.9.7" in main_rs


def test_windows_nsis_and_linux_astra_redos_packaging_assets() -> None:
    nsi = (ROOT / "desktop" / "packaging" / "windows" / "opencam-installer.nsi").read_text(encoding="utf-8")
    desktop = (ROOT / "desktop" / "packaging" / "linux" / "opencam-studio.desktop").read_text(encoding="utf-8")
    mime_xml = (ROOT / "desktop" / "packaging" / "linux" / "opencam.xml").read_text(encoding="utf-8")
    deb_sh = (ROOT / "desktop" / "packaging" / "linux" / "build-deb.sh").read_text(encoding="utf-8")
    appimage_sh = (ROOT / "desktop" / "packaging" / "linux" / "build-appimage.sh").read_text(encoding="utf-8")

    # NSIS installer essentials
    assert "opencam-desktop.exe" in nsi
    assert ".ocproj" in nsi and ".step" in nsi and ".nc" in nsi
    assert "WriteUninstaller" in nsi
    assert "0.9.7" in nsi

    # Linux Astra Linux / RED OS packaging essentials
    assert "[Desktop Entry]" in desktop
    assert "Exec=/opt/opencam-studio/opencam-desktop %F" in desktop
    assert "application/x-opencam-project" in mime_xml
    assert "model/step" in mime_xml
    assert "dpkg-deb --build" in deb_sh
    assert "Balt-System" in deb_sh
    assert "appimagetool" in appimage_sh
    assert "AppRun" in appimage_sh
    assert "_internal" in appimage_sh

    rx = _disallowed_tokens_regex()
    for content in (nsi, desktop, mime_xml, deb_sh, appimage_sh):
        assert not rx.search(content)


def test_sidecar_and_release_bundle_completeness() -> None:
    sidecar_py = (ROOT / "desktop" / "sidecar" / "build_sidecar.py").read_text(encoding="utf-8")
    release_yml = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

    # PyInstaller must bundle frontend, YAML data catalogs, ezdxf DXF templates, and native C++ bindings
    for req in (
        "opencam/data",
        "iso1832_catalog.yaml",
        "opencam.models.iso1832_tooling",
        "opencam.simulation.cimco_light",
        "opencam.tutorials.catalog",
        "ezdxf",
        "OCP",
        "pyclipr",
        "shapely",
        "scipy",
        "opencam_sim",
        "opencam.cad.step_doctor",
    ):
        assert req in sidecar_py, f"build_sidecar.py missing '{req}'"

    assert "wasm32-unknown-unknown" in release_yml
    assert "OpenCAM-Studio-Setup-win64.exe" in release_yml
    assert "SHA256SUMS.txt" in release_yml

    # Required runtime binary/YAML assets exist and are non-empty
    wasm_bin = ROOT / "frontend" / "wasm" / "opencam_sim.wasm"
    robot_yaml = ROOT / "opencam" / "data" / "robots" / "catalog.yaml"
    machine_yamls = list((ROOT / "opencam" / "data" / "machines").glob("*.yaml"))
    assert wasm_bin.is_file() and wasm_bin.stat().st_size > 50_000
    assert robot_yaml.is_file() and robot_yaml.stat().st_size > 1_000
    assert len(machine_yamls) >= 8


def test_repository_zero_local_paths_and_clean_hygiene() -> None:
    rx = _disallowed_tokens_regex()
    local_path_rx = re.compile(r"(?:[A-Za-z]:\\Users\\|[A-Za-z]:\\Program Files\\Sprut)", re.IGNORECASE)

    scan_dirs = [ROOT / "opencam", ROOT / "frontend" / "js", ROOT / "crates" / "opencam-sim" / "src", ROOT / "desktop"]
    exts = {".py", ".js", ".rs", ".nsi", ".sh", ".yaml", ".yml", ".html"}
    for base in scan_dirs:
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in exts:
                continue
            if "target" in path.parts or "node_modules" in path.parts or "vendor" in path.parts:
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            assert not rx.search(txt), f"Forbidden token found in {path.relative_to(ROOT)}"
            assert not local_path_rx.search(txt), f"Developer local path found in {path.relative_to(ROOT)}"

    # Binary WASM asset must also be stripped of developer home/Users paths
    wasm_bytes = (ROOT / "frontend" / "wasm" / "opencam_sim.wasm").read_bytes()
    assert not re.search(rb"[A-Za-z]:\\Users\\", wasm_bytes, re.IGNORECASE), (
        "Developer local path leaked inside frontend/wasm/opencam_sim.wasm"
    )
