"""Integrity tests for Wave W8 open-source community documentation and GitHub templates."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

_REQUIRED_DOCS = [
    "README.md",
    "ROADMAP.md",
    "ARCHITECTURE.md",
    "CONTRIBUTING.md",
    ".github/pull_request_template.md",
]

_ISSUE_TEMPLATES = [
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/ISSUE_TEMPLATE/postprocessor_request.yml",
]

_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")
_ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/Users/|/home/|file://)", re.IGNORECASE)
_PRIVATE_MARKER_RE = re.compile(
    r"\b(?:generated\s+(?:by|with)\s+(?:an?\s+)?ai|signed-off-by:\s*bot)\b",
    re.IGNORECASE,
)


def _check_yaml_file(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    if importlib.util.find_spec("yaml") is not None:
        import yaml

        data = yaml.safe_load(raw)
        assert isinstance(data, dict), f"{path.name} must parse to a YAML mapping"
        return data

    # Fallback structural check if PyYAML is unavailable
    assert ":" in raw and "\t" not in raw, f"{path.name} has invalid YAML indentation/syntax"
    keys = {
        line.split(":", 1)[0].strip()
        for line in raw.splitlines()
        if line and not line.startswith((" ", "-", "#")) and ":" in line
    }
    return {k: True for k in keys}


def test_required_oss_files_exist() -> None:
    for rel in [*_REQUIRED_DOCS, *_ISSUE_TEMPLATES]:
        target = _REPO_ROOT / rel
        assert target.is_file(), f"Missing required OSS file: {rel}"
        assert target.stat().st_size > 100, f"File looks unexpectedly small: {rel}"


def test_issue_templates_yaml_valid() -> None:
    cfg = _check_yaml_file(_REPO_ROOT / ".github/ISSUE_TEMPLATE/config.yml")
    assert "blank_issues_enabled" in cfg
    assert "contact_links" in cfg

    for rel in _ISSUE_TEMPLATES[1:]:
        data = _check_yaml_file(_REPO_ROOT / rel)
        assert "name" in data, f"{rel} missing 'name'"
        assert "description" in data, f"{rel} missing 'description'"
        assert "body" in data, f"{rel} missing 'body'"


def test_relative_markdown_links_resolve() -> None:
    md_files = ["README.md", "ROADMAP.md", "ARCHITECTURE.md", "CONTRIBUTING.md"]
    for rel in md_files:
        doc = _REPO_ROOT / rel
        content = doc.read_text(encoding="utf-8")
        # Strip fenced code blocks before scanning links
        no_code = re.sub(r"```.*?```", "", content, flags=re.DOTALL)
        for target in _MD_LINK_RE.findall(no_code):
            t = target.strip()
            if not t or t.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (doc.parent / t).resolve()
            assert resolved.exists(), f"Broken link in {rel}: '{t}'"


def test_docs_content_and_privacy_clean() -> None:
    readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for ref in ("ARCHITECTURE.md", "ROADMAP.md", "CONTRIBUTING.md", "PRODUCTION_MATRIX.md"):
        assert ref in readme, f"README.md missing reference to {ref}"
    assert "Setup Sheet" in readme
    assert "single-operation recalculation" in readme

    arch = (_REPO_ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for layer in (
        "opencam/geometry",
        "opencam/cam",
        "crates/opencam-sim",
        "opencam/postprocessors",
        "opencam/reports/setup_sheet.py",
        "opencam/service.py",
        "Apache-2.0",
        "LGPL-2.1",
    ):
        assert layer in arch, f"ARCHITECTURE.md missing '{layer}'"

    roadmap = (_REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "Good First Issues" in roadmap
    assert "Production 1.0" in roadmap
    assert "Experimental" in roadmap

    for rel in [*_REQUIRED_DOCS, *_ISSUE_TEMPLATES]:
        text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _ABS_PATH_RE.search(text) is None, f"Absolute local path found in {rel}"
        assert _PRIVATE_MARKER_RE.search(text) is None, f"Unexpected marker found in {rel}"


def test_studio_ui_lists_all_five_postprocessors() -> None:
    index_html = (_REPO_ROOT / "frontend/index.html").read_text(encoding="utf-8")
    state_js = (_REPO_ROOT / "frontend/js/state.js").read_text(encoding="utf-8")
    main_js = (_REPO_ROOT / "frontend/js/main.js").read_text(encoding="utf-8")

    for opt in ('value="haas"', 'value="fanuc"', 'value="sinumerik"', 'value="heidenhain"', 'value="mazak"'):
        assert opt in index_html, f"Missing postprocessor option {opt} in index.html"
    assert 'value="heidenhain_tnc640_5axis"' in index_html
    assert 'value="mazak_integrex_i200"' in index_html
    assert '"heidenhain_tnc640_5axis"' in state_js
    assert 'postSel.value = "heidenhain"' in main_js
    assert 'postSel.value = "mazak"' in main_js
