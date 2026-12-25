"""Clean-room read-only `.stcp` project container inspector and migrator to open `.ocam.json`.

Reads standard zlib-compressed XML metadata streams embedded inside `.stcp` container files
without using any proprietary binaries, DLLs, or vendor schemas.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

from pydantic import BaseModel, Field

from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockSpec,
)


class StcpOperationSummary(BaseModel):
    name: str
    op_type: str
    mapped_kind: str
    tool_number: int = 1


class StcpInspectionReport(BaseModel):
    file_name: str
    file_size_bytes: int
    container_signature: str
    zlib_streams_found: int
    xml_streams_found: int
    detected_machine: str = "unknown"
    operations: list[StcpOperationSummary] = Field(default_factory=list)


_OP_TYPE_MAP: dict[str, OperationKind] = {
    "TLatheFaceMachining": OperationKind.LATHE_FACE,
    "TLatheODTurning": OperationKind.LATHE_OD_ROUGH,
    "TLatheODFinishing": OperationKind.LATHE_OD_FINISH,
    "TLatheIDTurning": OperationKind.LATHE_ID_BORE,
    "TLatheODGrooving": OperationKind.LATHE_OD_GROOVE,
    "TLatheODThreading": OperationKind.LATHE_OD_THREAD,
    "LatheHoleMachiningOp": OperationKind.LATHE_DRILL,
    "TST2DContouringOp": OperationKind.MILL_2D_CONTOUR,
    "TST2DPocketingOp": OperationKind.MILL_2D_POCKET,
}


def _scan_zlib_streams(data: bytes, max_streams: int = 120) -> list[bytes]:
    streams: list[bytes] = []
    pos = 0
    while len(streams) < max_streams:
        idx = data.find(b"\x78\x9c", pos)
        if idx == -1:
            break
        try:
            dec = zlib.decompress(data[idx:])
            streams.append(dec)
        except Exception:
            pass
        pos = idx + 2
    return streams


def inspect_stcp(path: str | Path) -> StcpInspectionReport:
    """Inspect a `.stcp` container file and extract open machine/operation metadata."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    data = p.read_bytes()

    sig = "unknown"
    if b"STFilesInStreamStorage" in data[:64]:
        sig = "STFilesInStreamStorageZM"
    elif data[:2] == b"PK":
        sig = "ZIP"

    streams = _scan_zlib_streams(data)
    xml_streams = 0
    detected_machine = "unknown"
    ops: list[StcpOperationSummary] = []

    for blob in streams:
        head = blob[:200].lstrip(b"\xef\xbb\xbf \t\r\n")
        if not head.startswith(b"<?xml"):
            continue
        xml_streams += 1
        text = blob.decode("utf-8", errors="replace")

        # Detect machine root tag
        m_root = re.search(r"<([A-Za-z0-9_]+)\s+Version=", text[:300])
        if m_root and detected_machine == "unknown":
            detected_machine = m_root.group(1)

        # Parse operation nodes when present
        if any(k in text for k in _OP_TYPE_MAP):
            try:
                root = ET.fromstring(text.lstrip("\ufeff"))
                for elem in root.iter():
                    tag = elem.tag
                    op_type = elem.attrib.get("Type") or elem.attrib.get("type") or tag
                    if op_type in _OP_TYPE_MAP:
                        name = elem.attrib.get("Caption") or elem.attrib.get("Name") or op_type
                        ops.append(
                            StcpOperationSummary(
                                name=name,
                                op_type=op_type,
                                mapped_kind=_OP_TYPE_MAP[op_type].value,
                            )
                        )
            except ET.ParseError:
                for op_key, mapped in _OP_TYPE_MAP.items():
                    if op_key in text:
                        ops.append(
                            StcpOperationSummary(
                                name=op_key,
                                op_type=op_key,
                                mapped_kind=mapped.value,
                            )
                        )

    return StcpInspectionReport(
        file_name=p.name,
        file_size_bytes=len(data),
        container_signature=sig,
        zlib_streams_found=len(streams),
        xml_streams_found=xml_streams,
        detected_machine=detected_machine,
        operations=ops,
    )


def stcp_to_ocam_project(path: str | Path) -> ProjectSpec:
    """Convert inspected `.stcp` metadata into an editable open `.ocam.json` project skeleton."""
    rep = inspect_stcp(path)
    machine_key = "haas_sl30"
    post = "haas"
    low = rep.detected_machine.lower()
    if "sinumerik" in low or "maxturn" in low:
        machine_key = "sinumerik_840d_turnmill"
        post = "sinumerik"
    elif "fanuc" in low or "mori" in low:
        machine_key = "fanuc_0itf_turnmill"
        post = "fanuc"

    tool_by_kind = {
        OperationKind.LATHE_FACE: "T03_OD_ROUGH",
        OperationKind.LATHE_OD_ROUGH: "T03_OD_ROUGH",
        OperationKind.LATHE_OD_FINISH: "T04_OD_FINISH",
        OperationKind.LATHE_ID_BORE: "T09_BORING_12",
        OperationKind.LATHE_OD_GROOVE: "T07_GROOVE_2",
        OperationKind.LATHE_OD_THREAD: "T08_THREAD_60",
        OperationKind.LATHE_DRILL: "T01_DRILL_5",
        OperationKind.MILL_2D_CONTOUR: "T05_ENDMILL_10",
        OperationKind.MILL_2D_POCKET: "T05_ENDMILL_10",
    }

    op_specs: list[OperationSpec] = []
    for idx, op in enumerate(rep.operations, start=1):
        kind = OperationKind(op.mapped_kind)
        op_specs.append(
            OperationSpec(
                id=f"imported_op_{idx:02d}",
                name=op.name,
                kind=kind,
                tool_id=tool_by_kind.get(kind, "T03_OD_ROUGH"),
            )
        )

    return ProjectSpec(
        name=f"Migrated — {Path(path).stem}",
        machine_key=machine_key,
        postprocessor=post,
        setups=[
            SetupSpec(
                id="setup_1",
                name="Imported Setup 1",
                stock=StockSpec(),
                operations=op_specs,
            )
        ],
        metadata={"imported_from_stcp": rep.model_dump()},
    )
