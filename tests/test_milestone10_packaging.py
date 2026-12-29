"""Milestone 10 verification tests: v0.8.14 version parity and Windows/Linux packaging assets."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_version_parity() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    init_py = (ROOT / "opencam" / "__init__.py").read_text(encoding="utf-8")
    sim_cargo = (ROOT / "crates" / "opencam-sim" / "Cargo.toml").read_text(encoding="utf-8")
    tauri_cargo = (ROOT / "desktop" / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
    tauri_conf = (ROOT / "desktop" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
    main_rs = (ROOT / "desktop" / "src-tauri" / "src" / "main.rs").read_text(encoding="utf-8")

    assert 'version = "0.8.14"' in pyproject
    assert '__version__ = "0.8.14"' in init_py
    assert 'version = "0.8.14"' in sim_cargo
    assert 'version = "0.8.14"' in tauri_cargo
    assert '"version": "0.8.14"' in tauri_conf
    assert "v0.8.14" in main_rs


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
    assert "0.8.14" in nsi

    # Linux Astra Linux / RED OS packaging essentials
    assert "[Desktop Entry]" in desktop
    assert "Exec=/opt/opencam-studio/opencam-desktop %F" in desktop
    assert "application/x-opencam-project" in mime_xml
    assert "model/step" in mime_xml
    assert "dpkg-deb --build" in deb_sh
    assert "Balt-System" in deb_sh
    assert "appimagetool" in appimage_sh
    assert "AppRun" in appimage_sh

    # Zero forbidden AI traces or GPL markers in packaging metadata
    for content in (nsi, desktop, mime_xml, deb_sh, appimage_sh):
        low = content.lower()
        assert not re.search(r"\b(codex|claude|antigravity|copilot|agpl)\b", low)
