"""STEP Doctor (OpenCASCADE B-Rep Healing) & 2D Engineering Projections Exporter (DXF / SVG).

Implements two CAD interoperability and drafting pipelines on OpenCASCADE (`OCP`):
1. `diagnose_and_heal_step`:
   - Inspects STEP/STP B-Rep integrity (`BRepCheck_Analyzer`, free boundary edges via
     `ShapeAnalysis_FreeBounds`, solid/shell/face/edge counts, bounding box and volume).
   - Recovers malformed STEP ASCII text (NaN/Inf sanitization, missing `END-ISO-10303-21;` terminator)
     when the strict reader fails.
   - Applies progressive OpenCASCADE healing: `ShapeFix_Shape` (wire/face/shell/solid/same-parameter),
     adaptive-tolerance `BRepBuilderAPI_Sewing` (`1e-3 -> 1e-2 -> 0.05 -> 0.1 mm`),
     `ShapeFix_Shell`, `BRepBuilderAPI_MakeSolid`, `ShapeFix_Solid`, and exports a clean AP214 `.step`.
2. `export_2d_projections_dxf_svg`:
   - Generates ESKD 1st-angle 3-view orthographic projections (Front / Top / Left Side) using
     OpenCASCADE `HLRBRep_Algo` + `HLRBRep_HLRToShape` (visible + hidden dashed edges, with
     B-Rep edge fallback) and automatic overall + cylindrical diameter dimensions (`Ø...`).
   - Exports both publication-grade SVG and layered AutoCAD DXF (`ezdxf`: `VISIBLE`, `HIDDEN`,
     `DIMENSIONS`, `FRAME`).
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Literal, Optional

import ezdxf
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------
StepHealthStatus = Literal["healthy", "healed", "partial", "unrecoverable"]


class StepHealthMetrics(BaseModel):
    """B-Rep topological and geometric health snapshot before or after healing."""

    readable: bool = False
    valid_brep: bool = False
    solids: int = 0
    shells: int = 0
    faces: int = 0
    edges: int = 0
    free_edges: int = 0
    volume_mm3: float = 0.0
    bbox_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)


class StepDoctorResult(BaseModel):
    """Full diagnosis and OpenCASCADE healing report for a STEP file."""

    status: StepHealthStatus
    input_path: str
    healed_step_path: Optional[str] = None
    healed_step_bytes: int = 0
    before: StepHealthMetrics
    after: StepHealthMetrics
    actions_applied: list[str] = Field(default_factory=list)
    issues_found: list[str] = Field(default_factory=list)
    healed_step_content_preview: str = ""


class ProjectionDimension(BaseModel):
    """Single automatically detected linear or diameter engineering dimension."""

    view: Literal["front", "top", "side"]
    kind: Literal["linear_h", "linear_v", "diameter"]
    label: str
    value_mm: float
    x0: float
    y0: float
    x1: float
    y1: float


class ProjectionViewData(BaseModel):
    """2D polyline geometry for one orthographic view (visible + hidden edges)."""

    name: Literal["front", "top", "side"]
    title_ru: str
    width_mm: float
    height_mm: float
    visible_polylines: list[list[tuple[float, float]]] = Field(default_factory=list)
    hidden_polylines: list[list[tuple[float, float]]] = Field(default_factory=list)
    dimensions: list[ProjectionDimension] = Field(default_factory=list)


class Projections2DResult(BaseModel):
    """Output of ESKD 3-view 2D engineering drawing generation in SVG and DXF."""

    valid: bool
    part_name: str
    bbox_mm: tuple[float, float, float]
    detected_diameters_mm: list[float] = Field(default_factory=list)
    views: list[ProjectionViewData] = Field(default_factory=list)
    total_visible_curves: int = 0
    total_hidden_curves: int = 0
    dimensions_count: int = 0
    svg_content: str = ""
    dxf_content: str = ""
    svg_path: Optional[str] = None
    dxf_path: Optional[str] = None


# ---------------------------------------------------------------------------
# OpenCASCADE B-Rep Inspection & Healing Helpers
# ---------------------------------------------------------------------------
def _bbox_minmax(box: Any) -> tuple[float, float, float, float, float, float]:
    """Read (xmin, ymin, zmin, xmax, ymax, zmax) from OCP Bnd_Box safely across OCP 7.7 & 7.8+."""
    pmin = box.CornerMin()
    pmax = box.CornerMax()
    return (
        float(pmin.X()),
        float(pmin.Y()),
        float(pmin.Z()),
        float(pmax.X()),
        float(pmax.Y()),
        float(pmax.Z()),
    )


def _topods_cast(kind: str, shape: Any) -> Any:
    from OCP.TopoDS import TopoDS

    fn = getattr(TopoDS, f"{kind}_s", None) or getattr(TopoDS, kind)
    return fn(shape)


def _inspect_ocp_shape(shape: Any) -> StepHealthMetrics:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    if shape is None or shape.IsNull():
        return StepHealthMetrics(readable=False)

    def _count(kind: Any) -> int:
        exp = TopExp_Explorer(shape, kind)
        n = 0
        while exp.More():
            n += 1
            exp.Next()
        return n

    solids = _count(TopAbs_SOLID)
    shells = _count(TopAbs_SHELL)
    faces = _count(TopAbs_FACE)
    edges = _count(TopAbs_EDGE)

    free_edges = 0
    if faces > 0:
        try:
            fb = ShapeAnalysis_FreeBounds(shape)
            for comp in (fb.GetClosedWires(), fb.GetOpenWires()):
                if comp is not None and not comp.IsNull():
                    eexp = TopExp_Explorer(comp, TopAbs_EDGE)
                    while eexp.More():
                        free_edges += 1
                        eexp.Next()
        except Exception:
            free_edges = 0
        if free_edges == 0 and solids == 0 and shells == 0:
            # Disconnected loose faces have no shared shell topology -> all boundary edges are unstitched
            free_edges = edges

    valid_brep = False
    try:
        valid_brep = bool(BRepCheck_Analyzer(shape, True).IsValid())
    except Exception:
        valid_brep = False

    vol = 0.0
    try:
        props = GProp_GProps()
        vol_fn = getattr(BRepGProp, "VolumeProperties_s", None) or BRepGProp.VolumeProperties
        vol_fn(shape, props)
        vol = abs(float(props.Mass()))
    except Exception:
        vol = 0.0

    bbox_tuple = (0.0, 0.0, 0.0)
    try:
        box = Bnd_Box()
        add_opt = getattr(BRepBndLib, "AddOptimal_s", None) or getattr(BRepBndLib, "AddOptimal", None)
        add_std = getattr(BRepBndLib, "Add_s", None) or BRepBndLib.Add
        if add_opt is not None:
            add_opt(shape, box, True, False)
        else:
            add_std(shape, box)
        if not box.IsVoid():
            xmin, ymin, zmin, xmax, ymax, zmax = _bbox_minmax(box)
            bbox_tuple = (
                round(max(0.0, xmax - xmin), 3),
                round(max(0.0, ymax - ymin), 3),
                round(max(0.0, zmax - zmin), 3),
            )
    except Exception:
        bbox_tuple = (0.0, 0.0, 0.0)

    return StepHealthMetrics(
        readable=faces > 0 or edges > 0,
        valid_brep=valid_brep,
        solids=solids,
        shells=shells,
        faces=faces,
        edges=edges,
        free_edges=free_edges,
        volume_mm3=round(vol, 3),
        bbox_mm=bbox_tuple,
    )


def _read_step_shape(path: Path) -> Any:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        return None
    n_roots = reader.TransferRoots()
    if n_roots <= 0:
        return None
    shape = reader.OneShape()
    if shape is None or shape.IsNull():
        return None
    return shape


def _sanitize_step_ascii(raw: str) -> tuple[str, list[str]]:
    """Repair common STEP AP203/AP214 ASCII corruption patterns before re-parsing."""
    actions: list[str] = []
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    # Strip non-ASCII / NUL control bytes inside STEP tokens
    if "\x00" in text:
        text = text.replace("\x00", "")
        actions.append("strip_nul_bytes")

    # Replace NaN / Inf coordinate tokens with 0.0
    if re.search(r"\b(?:NAN|INF|-INF|\+INF|1\.#IND|1\.#QNAN)\b", text, re.IGNORECASE):
        text = re.sub(r"\b(?:NAN|INF|-INF|\+INF|1\.#IND|1\.#QNAN)\b", "0.0", text, flags=re.IGNORECASE)
        actions.append("sanitize_nan_inf_coords")

    # Ensure ISO-10303-21 header & footer terminators exist if truncated
    up = text.upper()
    if "ISO-10303-21;" in up and "END-ISO-10303-21;" not in up:
        if "ENDSEC;" not in up[-120:]:
            text = text.rstrip() + "\nENDSEC;\nEND-ISO-10303-21;\n"
        else:
            text = text.rstrip() + "\nEND-ISO-10303-21;\n"
        actions.append("append_missing_end_iso_10303_21")

    return text, actions


def _recover_wireframe_to_solid(shape: Any, extrude_mm: float = 2.0) -> tuple[Any, list[str]]:
    """Recover a 2D planar wireframe STEP (faces=0, edges>=1) into a valid closed 3D solid plate."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    from OCP.GProp import GProp_GProps
    from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Solid, ShapeFix_Wire
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_SOLID, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer

    edges_list: list[Any] = []
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        edges_list.append(_topods_cast("Edge", exp.Current()))
        exp.Next()
    if not edges_list:
        return None, []

    # Step 1: Collect existing wires or assemble closed wires from edges (OCP 7.7/7.8 safe)
    candidate_wires: list[Any] = []
    wexp = TopExp_Explorer(shape, TopAbs_WIRE)
    while wexp.More():
        candidate_wires.append(_topods_cast("Wire", wexp.Current()))
        wexp.Next()

    if not candidate_wires:
        open_edges: list[tuple[Any, tuple[float, float, float], tuple[float, float, float]]] = []
        for ed in edges_list:
            try:
                c = BRepAdaptor_Curve(ed)
                p0 = c.Value(c.FirstParameter())
                p1 = c.Value(c.LastParameter())
                pt0 = (float(p0.X()), float(p0.Y()), float(p0.Z()))
                pt1 = (float(p1.X()), float(p1.Y()), float(p1.Z()))
                dist = ((pt0[0] - pt1[0]) ** 2 + (pt0[1] - pt1[1]) ** 2 + (pt0[2] - pt1[2]) ** 2) ** 0.5
                if dist < 0.05:
                    mw = BRepBuilderAPI_MakeWire(ed)
                    if mw.IsDone():
                        candidate_wires.append(mw.Wire())
                else:
                    open_edges.append((ed, pt0, pt1))
            except Exception:
                continue

        # Chain open edges greedily into closed loops (tolerance 0.1 mm)
        used = [False] * len(open_edges)
        for i in range(len(open_edges)):
            if used[i]:
                continue
            used[i] = True
            chain_edges = [open_edges[i][0]]
            start_pt = open_edges[i][1]
            cur_end = open_edges[i][2]
            for _ in range(len(open_edges)):
                if ((cur_end[0] - start_pt[0]) ** 2 + (cur_end[1] - start_pt[1]) ** 2 + (cur_end[2] - start_pt[2]) ** 2) ** 0.5 < 0.1:
                    break
                best_j = -1
                best_d = 0.15
                next_end = cur_end
                for j in range(len(open_edges)):
                    if used[j]:
                        continue
                    _, a, b = open_edges[j]
                    da = ((cur_end[0] - a[0]) ** 2 + (cur_end[1] - a[1]) ** 2 + (cur_end[2] - a[2]) ** 2) ** 0.5
                    db = ((cur_end[0] - b[0]) ** 2 + (cur_end[1] - b[1]) ** 2 + (cur_end[2] - b[2]) ** 2) ** 0.5
                    if da < best_d:
                        best_d = da
                        best_j = j
                        next_end = b
                    if db < best_d:
                        best_d = db
                        best_j = j
                        next_end = a
                if best_j < 0:
                    break
                used[best_j] = True
                chain_edges.append(open_edges[best_j][0])
                cur_end = next_end
            mw = BRepBuilderAPI_MakeWire()
            for ce in chain_edges:
                mw.Add(ce)
            if mw.IsDone():
                w = mw.Wire()
                sfw = ShapeFix_Wire()
                sfw.Load(w)
                sfw.FixReorder()
                sfw.FixConnected(0.1)
                sfw.FixClosed(0.1)
                candidate_wires.append(sfw.Wire())

    # Step 2: Convert closed planar wires into faces sorted by area
    faces_with_area: list[tuple[float, Any]] = []
    for wire in candidate_wires:
        try:
            mk_face = BRepBuilderAPI_MakeFace(wire, True)
            if mk_face.IsDone():
                face = mk_face.Face()
                sff = ShapeFix_Face(face)
                sff.Perform()
                face = sff.Face()
                props = GProp_GProps()
                surf_fn = getattr(BRepGProp, "SurfaceProperties_s", None) or BRepGProp.SurfaceProperties
                surf_fn(face, props)
                area = abs(float(props.Mass()))
                if area > 1e-4:
                    faces_with_area.append((area, face))
        except Exception:
            continue

    if not faces_with_area:
        return None, []

    faces_with_area.sort(key=lambda item: item[0], reverse=True)
    box = Bnd_Box()
    add_std = getattr(BRepBndLib, "Add_s", None) or BRepBndLib.Add
    add_std(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = _bbox_minmax(box)
    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
    if dz <= dx and dz <= dy:
        vec = gp_Vec(0.0, 0.0, extrude_mm)
    elif dy <= dx and dy <= dz:
        vec = gp_Vec(0.0, extrude_mm, 0.0)
    else:
        vec = gp_Vec(extrude_mm, 0.0, 0.0)

    outer_face = faces_with_area[0][1]
    base_solid = BRepPrimAPI_MakePrism(outer_face, vec).Shape()

    holes_cut = 0
    for _, inner_face in faces_with_area[1:]:
        try:
            inner_solid = BRepPrimAPI_MakePrism(inner_face, vec).Shape()
            cut_op = BRepAlgoAPI_Cut(base_solid, inner_solid)
            if cut_op.IsDone():
                cut_shape = cut_op.Shape()
                if cut_shape is not None and not cut_shape.IsNull():
                    base_solid = cut_shape
                    holes_cut += 1
        except Exception:
            pass

    try:
        sexp = TopExp_Explorer(base_solid, TopAbs_SOLID)
        if sexp.More():
            sfs = ShapeFix_Solid(_topods_cast("Solid", sexp.Current()))
            sfs.Perform()
            base_solid = sfs.Solid()
    except Exception:
        pass

    acts = [
        f"WireframeToFaces({len(edges_list)} edges -> {len(faces_with_area)} planar faces)",
        f"MakePrism(extrude={extrude_mm:g}mm, holes_cut={holes_cut})",
    ]
    return base_solid, acts


def diagnose_and_heal_step(
    step_path: str | Path,
    *,
    output_dir: Optional[str | Path] = None,
    sewing_tolerances: tuple[float, ...] = (1e-3, 1e-2, 0.05, 0.1),
    unify_same_domain: bool = False,
    extrude_wireframe_mm: float = 2.0,
) -> StepDoctorResult:
    """Diagnose a STEP file and heal broken B-Rep topology using OpenCASCADE ShapeFix & Sewing."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Shell, ShapeFix_Solid
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer

    src = Path(step_path)
    if not src.exists():
        raise FileNotFoundError(f"STEP file not found: {src}")

    out_dir = Path(output_dir) if output_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    actions: list[str] = []
    issues: list[str] = []

    shape = _read_step_shape(src)
    if shape is None:
        issues.append("Primary STEPControl_Reader failed to parse file.")
        raw_text = src.read_text(encoding="utf-8", errors="ignore")
        sanitized, san_actions = _sanitize_step_ascii(raw_text)
        if san_actions:
            tmp_san = out_dir / f"{src.stem}_sanitized.step"
            tmp_san.write_text(sanitized, encoding="utf-8")
            actions.extend(san_actions)
            shape = _read_step_shape(tmp_san)

    if shape is None:
        empty_m = StepHealthMetrics(readable=False)
        return StepDoctorResult(
            status="unrecoverable",
            input_path=str(src),
            before=empty_m,
            after=empty_m,
            actions_applied=actions,
            issues_found=issues + ["No transferable B-Rep entities found in STEP file."],
        )

    before = _inspect_ocp_shape(shape)
    if not before.valid_brep:
        issues.append("BRepCheck_Analyzer reported invalid topology/geometry.")
    if before.solids == 0 and before.faces > 0:
        issues.append(f"Open surface/shell model without closed solids ({before.faces} faces, 0 solids).")
    if before.faces == 0 and before.edges > 0:
        issues.append(f"2D wireframe/sketch-only STEP ({before.edges} edges, 0 faces, 0 solids).")
    if before.faces == 0 and before.edges == 0:
        issues.append("Empty STEP container (0 faces, 0 edges).")
    if before.free_edges > 0:
        issues.append(f"Detected {before.free_edges} free/unstitched boundary edges.")
    if before.volume_mm3 < 1e-6 and before.faces > 0:
        issues.append("Zero or degenerate solid volume detected.")

    # Already completely healthy? Still allow clean re-export if requested
    if before.valid_brep and before.solids >= 1 and before.free_edges == 0 and before.volume_mm3 > 1e-4:
        healed_path = out_dir / f"{src.stem}_healed.step"
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        w_stat = writer.Write(str(healed_path))
        if w_stat == IFSelect_RetDone and healed_path.exists():
            preview = healed_path.read_text(encoding="utf-8", errors="ignore")[:600]
            return StepDoctorResult(
                status="healthy",
                input_path=str(src),
                healed_step_path=str(healed_path),
                healed_step_bytes=healed_path.stat().st_size,
                before=before,
                after=before,
                actions_applied=actions or ["verified_healthy_no_repair_needed"],
                issues_found=issues,
                healed_step_content_preview=preview,
            )

    cur_shape = shape

    # Stage 1: ShapeFix_Shape (wires, edges, faces, shells, solids, pcurves, same-parameter)
    try:
        sf = ShapeFix_Shape(cur_shape)
        sf.SetPrecision(1e-3)
        sf.SetMinTolerance(1e-5)
        sf.SetMaxTolerance(0.1)
        sf.FixSolidMode = 1
        sf.FixFreeShellMode = 1
        sf.FixFreeFaceMode = 1
        sf.FixFreeWireMode = 1
        sf.FixSameParameterMode = 1
        sf.Perform()
        fixed = sf.Shape()
        if fixed is not None and not fixed.IsNull():
            cur_shape = fixed
            actions.append("ShapeFix_Shape(wires/faces/shells/same_parameter)")
    except Exception as exc:
        issues.append(f"ShapeFix_Shape warning: {exc}")

    mid = _inspect_ocp_shape(cur_shape)

    # Stage 2: Adaptive-tolerance BRepBuilderAPI_Sewing + Solid reconstruction if open shells or free edges remain
    if (mid.solids == 0 or mid.free_edges > 0 or not mid.valid_brep) and mid.faces > 0:
        best_shape = cur_shape
        best_metrics = mid
        for tol in sewing_tolerances:
            try:
                sewer = BRepBuilderAPI_Sewing(tol)
                sewer.SetTolerance(tol)
                sewer.SetMinTolerance(tol * 0.05)
                sewer.SetMaxTolerance(min(1.0, tol * 5.0))
                sewer.SetNonManifoldMode(False)
                fexp = TopExp_Explorer(cur_shape, TopAbs_FACE)
                face_added = 0
                while fexp.More():
                    sewer.Add(fexp.Current())
                    face_added += 1
                    fexp.Next()
                if face_added == 0:
                    break
                sewer.Perform()
                sewed = sewer.SewedShape()
                if sewed is None or sewed.IsNull():
                    continue

                # Attempt to close each sewed shell into a properly oriented B-Rep solid
                candidate = sewed
                she = TopExp_Explorer(sewed, TopAbs_SHELL)
                built_solids = []
                while she.More():
                    sh = _topods_cast("Shell", she.Current())
                    sfix_sh = ShapeFix_Shell(sh)
                    sfix_sh.Perform()
                    sh_fixed = sfix_sh.Shell()
                    mk_solid = BRepBuilderAPI_MakeSolid(sh_fixed)
                    if mk_solid.IsDone():
                        sol = mk_solid.Solid()
                        sfix_sol = ShapeFix_Solid(sol)
                        sfix_sol.FixShellOrientationMode = 1
                        sfix_sol.Perform()
                        built_solids.append(sfix_sol.Solid())
                    she.Next()

                if len(built_solids) == 1:
                    candidate = built_solids[0]
                elif len(built_solids) > 1:
                    from OCP.BRep import BRep_Builder
                    from OCP.TopoDS import TopoDS_Compound

                    comp = TopoDS_Compound()
                    builder = BRep_Builder()
                    builder.MakeCompound(comp)
                    for bs in built_solids:
                        builder.Add(comp, bs)
                    candidate = comp

                cand_m = _inspect_ocp_shape(candidate)
                # Prefer solid creation, fewer free edges, and valid B-Rep
                better = (
                    (cand_m.valid_brep and not best_metrics.valid_brep)
                    or (cand_m.solids > best_metrics.solids and cand_m.free_edges <= best_metrics.free_edges)
                    or (cand_m.free_edges < best_metrics.free_edges)
                )
                if better:
                    best_shape = candidate
                    best_metrics = cand_m
                    actions.append(f"BRepBuilderAPI_Sewing(tol={tol:g})+MakeSolid")
                if best_metrics.valid_brep and best_metrics.solids >= 1 and best_metrics.free_edges == 0:
                    break
            except Exception:
                continue
        cur_shape = best_shape

    # Stage 2.5: 2D Wireframe-to-Solid Recovery (when STEP contains only 2D sketch curves, 0 faces)
    if mid.faces == 0 and mid.edges > 0 and extrude_wireframe_mm > 0.0:
        try:
            wf_solid, wf_acts = _recover_wireframe_to_solid(cur_shape, extrude_mm=extrude_wireframe_mm)
            if wf_solid is not None:
                wf_m = _inspect_ocp_shape(wf_solid)
                if wf_m.solids >= 1 and wf_m.faces > 0:
                    cur_shape = wf_solid
                    actions.extend(wf_acts)
        except Exception as exc:
            issues.append(f"Wireframe recovery warning: {exc}")

    # Stage 3: Optional UnifySameDomain
    if unify_same_domain:
        try:
            usd = ShapeUpgrade_UnifySameDomain(cur_shape, True, True, False)
            usd.Build()
            u_shape = usd.Shape()
            if u_shape is not None and not u_shape.IsNull():
                u_m = _inspect_ocp_shape(u_shape)
                if u_m.faces > 0 and (u_m.valid_brep or not _inspect_ocp_shape(cur_shape).valid_brep):
                    cur_shape = u_shape
                    actions.append("ShapeUpgrade_UnifySameDomain")
        except Exception:
            pass

    after = _inspect_ocp_shape(cur_shape)
    healed_path = out_dir / f"{src.stem}_healed.step"
    healed_bytes = 0
    preview = ""
    try:
        writer = STEPControl_Writer()
        writer.Transfer(cur_shape, STEPControl_AsIs)
        if writer.Write(str(healed_path)) == IFSelect_RetDone and healed_path.exists():
            healed_bytes = healed_path.stat().st_size
            preview = healed_path.read_text(encoding="utf-8", errors="ignore")[:600]
            actions.append("export_healed_step_ap214")
    except Exception as exc:
        issues.append(f"STEP export warning: {exc}")

    if after.valid_brep and after.solids >= 1 and after.free_edges == 0:
        status: StepHealthStatus = "healed"
    elif (
        after.free_edges < before.free_edges
        or after.solids > before.solids
        or (after.valid_brep and not before.valid_brep)
        or (after.readable and not before.readable)
    ):
        status = "partial"
    elif after.readable and after.faces > 0:
        status = "partial"
    else:
        status = "unrecoverable"

    return StepDoctorResult(
        status=status,
        input_path=str(src),
        healed_step_path=str(healed_path) if healed_bytes > 0 else None,
        healed_step_bytes=healed_bytes,
        before=before,
        after=after,
        actions_applied=actions,
        issues_found=issues,
        healed_step_content_preview=preview,
    )


# ---------------------------------------------------------------------------
# 2D Orthographic Projections (HLRBRep_Algo) -> SVG & Layered DXF (ezdxf)
# ---------------------------------------------------------------------------
def _discretize_compound_edges_2d(compound: Any, deflection: float = 0.08) -> list[list[tuple[float, float]]]:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_UniformDeflection
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer

    if compound is None or compound.IsNull():
        return []
    polylines: list[list[tuple[float, float]]] = []
    exp = TopExp_Explorer(compound, TopAbs_EDGE)
    while exp.More():
        edge = _topods_cast("Edge", exp.Current())
        try:
            curve = BRepAdaptor_Curve(edge)
            discr = GCPnts_UniformDeflection(curve, deflection)
            if discr.IsDone() and discr.NbPoints() >= 2:
                pts: list[tuple[float, float]] = []
                for idx in range(1, discr.NbPoints() + 1):
                    p = curve.Value(discr.Parameter(idx))
                    pts.append((round(float(p.X()), 3), round(float(p.Y()), 3)))
                if len(pts) >= 2:
                    polylines.append(pts)
        except Exception:
            pass
        exp.Next()
    return polylines


def _project_shape_hlr_view(
    shape: Any,
    view_name: Literal["front", "top", "side"],
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Compute exact 2D visible and hidden lines via OpenCASCADE HLRBRep_Algo."""
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape

    # Define ESKD projection axes:
    # front: looking along +Y (horizontal=X, vertical=Z) -> gp_Ax2(origin, Z_view=(0,-1,0), X_view=(1,0,0))
    # top:   looking along -Z (horizontal=X, vertical=Y) -> gp_Ax2(origin, Z_view=(0,0,1), X_view=(1,0,0))
    # side:  looking along +X (horizontal=Y, vertical=Z) -> gp_Ax2(origin, Z_view=(-1,0,0), X_view=(0,1,0))
    if view_name == "front":
        ax2 = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, -1, 0), gp_Dir(1, 0, 0))
    elif view_name == "top":
        ax2 = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0))
    else:
        ax2 = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(-1, 0, 0), gp_Dir(0, 1, 0))

    visible: list[list[tuple[float, float]]] = []
    hidden: list[list[tuple[float, float]]] = []
    try:
        hlr = HLRBRep_Algo()
        hlr.Add(shape)
        hlr.Projector(HLRAlgo_Projector(ax2))
        hlr.Update()
        hlr.Hide()
        h2s = HLRBRep_HLRToShape(hlr)
        for comp in (h2s.VCompound(), h2s.OutLineVCompound()):
            visible.extend(_discretize_compound_edges_2d(comp))
        for comp in (h2s.HCompound(), h2s.OutLineHCompound()):
            hidden.extend(_discretize_compound_edges_2d(comp))
    except Exception:
        pass

    # Fallback: directly project B-Rep edges onto view plane if HLR returned empty
    if not visible:
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GCPnts import GCPnts_UniformDeflection
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer

        exp = TopExp_Explorer(shape, TopAbs_EDGE)
        while exp.More():
            try:
                curve = BRepAdaptor_Curve(_topods_cast("Edge", exp.Current()))
                discr = GCPnts_UniformDeflection(curve, 0.25)
                if discr.IsDone() and discr.NbPoints() >= 2:
                    pts: list[tuple[float, float]] = []
                    for i in range(1, discr.NbPoints() + 1):
                        p = curve.Value(discr.Parameter(i))
                        if view_name == "front":
                            pts.append((round(float(p.X()), 3), round(float(p.Z()), 3)))
                        elif view_name == "top":
                            pts.append((round(float(p.X()), 3), round(float(p.Y()), 3)))
                        else:
                            pts.append((round(float(p.Y()), 3), round(float(p.Z()), 3)))
                    if len(pts) >= 2:
                        visible.append(pts)
            except Exception:
                pass
            exp.Next()

    return visible, hidden


def _detect_cylindrical_diameters(shape: Any) -> list[float]:
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    diams: set[float] = set()
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        try:
            surf = BRepAdaptor_Surface(_topods_cast("Face", exp.Current()))
            if surf.GetType() == GeomAbs_Cylinder:
                r = float(surf.Cylinder().Radius())
                if 0.4 <= r <= 2000.0:
                    diams.add(round(r * 2.0, 2))
        except Exception:
            pass
        exp.Next()
    return sorted(diams)


def _normalize_view_polylines(
    vis: list[list[tuple[float, float]]],
    hid: list[list[tuple[float, float]]],
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]], float, float]:
    all_pts = [pt for pl in (vis + hid) for pt in pl]
    if not all_pts:
        return [], [], 0.0, 0.0
    minx = min(p[0] for p in all_pts)
    maxx = max(p[0] for p in all_pts)
    miny = min(p[1] for p in all_pts)
    maxy = max(p[1] for p in all_pts)
    w = max(0.0, maxx - minx)
    h = max(0.0, maxy - miny)
    n_vis = [[(round(x - minx, 3), round(y - miny, 3)) for x, y in pl] for pl in vis]
    n_hid = [[(round(x - minx, 3), round(y - miny, 3)) for x, y in pl] for pl in hid]
    return n_vis, n_hid, round(w, 2), round(h, 2)


def export_2d_projections_dxf_svg(
    *,
    step_path: Optional[str | Path] = None,
    shape: Any = None,
    part_name: str = "Деталь OpenCAM",
    output_dir: Optional[str | Path] = None,
) -> Projections2DResult:
    """Build ESKD 3-view 2D engineering projections with dimensions and export to SVG + DXF."""
    if shape is None:
        if not step_path:
            raise ValueError("Provide either step_path or OpenCASCADE shape.")
        src = Path(step_path)
        if not src.exists():
            raise FileNotFoundError(f"STEP file not found: {src}")
        shape = _read_step_shape(src)
        if shape is None:
            raise ValueError(f"Unable to read valid B-Rep geometry from {src}")
        if part_name == "Деталь OpenCAM":
            part_name = src.stem

    metrics = _inspect_ocp_shape(shape)
    diameters = _detect_cylindrical_diameters(shape)

    view_specs: list[tuple[Literal["front", "top", "side"], str]] = [
        ("front", "Вид спереди (X-Z)"),
        ("top", "Вид сверху (X-Y)"),
        ("side", "Вид слева (Y-Z)"),
    ]
    views: list[ProjectionViewData] = []
    for vname, vtitle in view_specs:
        raw_v, raw_h = _project_shape_hlr_view(shape, vname)
        nv, nh, vw, vh = _normalize_view_polylines(raw_v, raw_h)
        dims: list[ProjectionDimension] = []
        if vw > 0.1:
            dims.append(
                ProjectionDimension(
                    view=vname,
                    kind="linear_h",
                    label=f"{vw:.1f}",
                    value_mm=vw,
                    x0=0.0,
                    y0=vh,
                    x1=vw,
                    y1=vh,
                )
            )
        if vh > 0.1:
            dims.append(
                ProjectionDimension(
                    view=vname,
                    kind="linear_v",
                    label=f"{vh:.1f}",
                    value_mm=vh,
                    x0=vw,
                    y0=0.0,
                    x1=vw,
                    y1=vh,
                )
            )
        if vname == "top" and diameters:
            for d_idx, d_val in enumerate(diameters[:3]):
                dims.append(
                    ProjectionDimension(
                        view="top",
                        kind="diameter",
                        label=f"Ø{d_val:g}",
                        value_mm=d_val,
                        x0=vw * 0.5,
                        y0=vh * 0.5,
                        x1=vw + 8.0,
                        y1=vh - 4.0 - d_idx * 8.0,
                    )
                )
        views.append(
            ProjectionViewData(
                name=vname,
                title_ru=vtitle,
                width_mm=vw,
                height_mm=vh,
                visible_polylines=nv,
                hidden_polylines=nh,
                dimensions=dims,
            )
        )

    v_front, v_top, v_side = views[0], views[1], views[2]
    gap = max(24.0, max(metrics.bbox_mm) * 0.28)
    margin = max(20.0, max(metrics.bbox_mm) * 0.22)

    # ESKD 1st-angle layout in standard Y-up drawing coordinates (mm):
    # Top view at bottom-left, Front view above Top view, Side view to the right of Front view
    ox_top, oy_top = margin, margin
    ox_front, oy_front = margin, margin + v_top.height_mm + gap
    ox_side, oy_side = margin + v_front.width_mm + gap, oy_front

    sheet_w = max(120.0, ox_side + v_side.width_mm + margin + 20.0)
    sheet_h = max(100.0, oy_front + v_front.height_mm + margin + 18.0)

    offsets = {"front": (ox_front, oy_front), "top": (ox_top, oy_top), "side": (ox_side, oy_side)}

    # --- Build layered DXF via ezdxf (R2010) ---
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    doc.layers.add("VISIBLE", color=7, lineweight=50)
    doc.layers.add("HIDDEN", color=8, linetype="DASHED", lineweight=25)
    doc.layers.add("DIMENSIONS", color=5, lineweight=18)
    doc.layers.add("FRAME", color=7, lineweight=35)
    if "DASHED" not in doc.linetypes:
        doc.linetypes.add("DASHED", pattern=[0.6, 0.4, -0.2])

    # Outer ESKD drawing border & title block
    msp.add_lwpolyline(
        [(0, 0), (sheet_w, 0), (sheet_w, sheet_h), (0, sheet_h), (0, 0)],
        dxfattribs={"layer": "FRAME"},
    )
    tb_w, tb_h = min(sheet_w * 0.42, 95.0), 14.0
    msp.add_lwpolyline(
        [(sheet_w - tb_w, 0), (sheet_w, 0), (sheet_w, tb_h), (sheet_w - tb_w, tb_h), (sheet_w - tb_w, 0)],
        dxfattribs={"layer": "FRAME"},
    )
    msp.add_text(
        f"OpenCAM 2D: {part_name} | {metrics.bbox_mm[0]:.1f}x{metrics.bbox_mm[1]:.1f}x{metrics.bbox_mm[2]:.1f} mm",
        dxfattribs={"layer": "FRAME", "height": 2.8, "insert": (sheet_w - tb_w + 3.0, 5.0)},
    )

    for v in views:
        ox, oy = offsets[v.name]
        for pl in v.visible_polylines:
            pts = [(ox + x, oy + y) for x, y in pl]
            msp.add_lwpolyline(pts, dxfattribs={"layer": "VISIBLE"})
        for pl in v.hidden_polylines:
            pts = [(ox + x, oy + y) for x, y in pl]
            msp.add_lwpolyline(pts, dxfattribs={"layer": "HIDDEN"})
        # View title
        msp.add_text(
            v.title_ru,
            dxfattribs={"layer": "DIMENSIONS", "height": 3.0, "insert": (ox, oy - 6.0)},
        )
        # Dimension lines & text
        dim_off = max(6.0, max(metrics.bbox_mm) * 0.08)
        for dm in v.dimensions:
            if dm.kind == "linear_h":
                y_dim = oy + dm.y0 + dim_off
                msp.add_line((ox + dm.x0, oy + dm.y0), (ox + dm.x0, y_dim + 1.5), dxfattribs={"layer": "DIMENSIONS"})
                msp.add_line((ox + dm.x1, oy + dm.y1), (ox + dm.x1, y_dim + 1.5), dxfattribs={"layer": "DIMENSIONS"})
                msp.add_line((ox + dm.x0, y_dim), (ox + dm.x1, y_dim), dxfattribs={"layer": "DIMENSIONS"})
                msp.add_text(
                    dm.label,
                    dxfattribs={
                        "layer": "DIMENSIONS",
                        "height": 2.8,
                        "insert": (ox + 0.5 * (dm.x0 + dm.x1) - 4.0, y_dim + 1.5),
                    },
                )
            elif dm.kind == "linear_v":
                x_dim = ox + dm.x0 + dim_off
                msp.add_line((ox + dm.x0, oy + dm.y0), (x_dim + 1.5, oy + dm.y0), dxfattribs={"layer": "DIMENSIONS"})
                msp.add_line((ox + dm.x1, oy + dm.y1), (x_dim + 1.5, oy + dm.y1), dxfattribs={"layer": "DIMENSIONS"})
                msp.add_line((x_dim, oy + dm.y0), (x_dim, oy + dm.y1), dxfattribs={"layer": "DIMENSIONS"})
                msp.add_text(
                    dm.label,
                    dxfattribs={
                        "layer": "DIMENSIONS",
                        "height": 2.8,
                        "insert": (x_dim + 1.8, oy + 0.5 * (dm.y0 + dm.y1)),
                    },
                )
            elif dm.kind == "diameter":
                msp.add_line((ox + dm.x0, oy + dm.y0), (ox + dm.x1, oy + dm.y1), dxfattribs={"layer": "DIMENSIONS"})
                msp.add_text(
                    dm.label,
                    dxfattribs={"layer": "DIMENSIONS", "height": 2.8, "insert": (ox + dm.x1 + 1.2, oy + dm.y1)},
                )

    dxf_buf = io.StringIO()
    doc.write(dxf_buf)
    dxf_text = dxf_buf.getvalue()

    # --- Build crisp engineering SVG (Y flipped down for browser/print rendering) ---
    svg_w, svg_h = 840.0, 580.0
    scale = min((svg_w - 40.0) / sheet_w, (svg_h - 40.0) / sheet_h)
    pad_x = (svg_w - sheet_w * scale) * 0.5
    pad_y = (svg_h - sheet_h * scale) * 0.5

    def _sx(x: float) -> float:
        return round(pad_x + x * scale, 2)

    def _sy(y: float) -> float:
        return round(pad_y + (sheet_h - y) * scale, 2)

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w:.0f} {svg_h:.0f}" width="{svg_w:.0f}" height="{svg_h:.0f}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<rect x="{_sx(0)}" y="{_sy(sheet_h)}" width="{sheet_w * scale:.2f}" height="{sheet_h * scale:.2f}" fill="none" stroke="#111827" stroke-width="1.6"/>',
    ]
    for v in views:
        ox, oy = offsets[v.name]
        # Hidden dashed lines first
        for pl in v.hidden_polylines:
            d_str = " ".join(
                f"{'M' if i == 0 else 'L'}{_sx(ox + x)},{_sy(oy + y)}" for i, (x, y) in enumerate(pl)
            )
            svg_parts.append(
                f'<path d="{d_str}" fill="none" stroke="#64748b" stroke-width="0.9" stroke-dasharray="4 3"/>'
            )
        # Visible solid lines
        for pl in v.visible_polylines:
            d_str = " ".join(
                f"{'M' if i == 0 else 'L'}{_sx(ox + x)},{_sy(oy + y)}" for i, (x, y) in enumerate(pl)
            )
            svg_parts.append(f'<path d="{d_str}" fill="none" stroke="#0f172a" stroke-width="1.5"/>')
        # View title
        svg_parts.append(
            f'<text x="{_sx(ox)}" y="{_sy(oy - 5.5)}" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#334155" font-weight="600">{v.title_ru}</text>'
        )
        # Dimensions
        dim_off = max(6.0, max(metrics.bbox_mm) * 0.08)
        for dm in v.dimensions:
            if dm.kind == "linear_h":
                yd = oy + dm.y0 + dim_off
                svg_parts.append(
                    f'<line x1="{_sx(ox + dm.x0)}" y1="{_sy(oy + dm.y0)}" x2="{_sx(ox + dm.x0)}" y2="{_sy(yd + 1.5)}" stroke="#1d4ed8" stroke-width="0.8"/>'
                )
                svg_parts.append(
                    f'<line x1="{_sx(ox + dm.x1)}" y1="{_sy(oy + dm.y1)}" x2="{_sx(ox + dm.x1)}" y2="{_sy(yd + 1.5)}" stroke="#1d4ed8" stroke-width="0.8"/>'
                )
                svg_parts.append(
                    f'<line x1="{_sx(ox + dm.x0)}" y1="{_sy(yd)}" x2="{_sx(ox + dm.x1)}" y2="{_sy(yd)}" stroke="#1d4ed8" stroke-width="1.0"/>'
                )
                svg_parts.append(
                    f'<text x="{_sx(ox + 0.5 * (dm.x0 + dm.x1))}" y="{_sy(yd + 1.6)}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#1d4ed8">{dm.label}</text>'
                )
            elif dm.kind == "linear_v":
                xd = ox + dm.x0 + dim_off
                svg_parts.append(
                    f'<line x1="{_sx(ox + dm.x0)}" y1="{_sy(oy + dm.y0)}" x2="{_sx(xd + 1.5)}" y2="{_sy(oy + dm.y0)}" stroke="#1d4ed8" stroke-width="0.8"/>'
                )
                svg_parts.append(
                    f'<line x1="{_sx(ox + dm.x1)}" y1="{_sy(oy + dm.y1)}" x2="{_sx(xd + 1.5)}" y2="{_sy(oy + dm.y1)}" stroke="#1d4ed8" stroke-width="0.8"/>'
                )
                svg_parts.append(
                    f'<line x1="{_sx(xd)}" y1="{_sy(oy + dm.y0)}" x2="{_sx(xd)}" y2="{_sy(oy + dm.y1)}" stroke="#1d4ed8" stroke-width="1.0"/>'
                )
                svg_parts.append(
                    f'<text x="{_sx(xd + 2.0)}" y="{_sy(oy + 0.5 * (dm.y0 + dm.y1))}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#1d4ed8">{dm.label}</text>'
                )
            elif dm.kind == "diameter":
                svg_parts.append(
                    f'<line x1="{_sx(ox + dm.x0)}" y1="{_sy(oy + dm.y0)}" x2="{_sx(ox + dm.x1)}" y2="{_sy(oy + dm.y1)}" stroke="#0284c7" stroke-width="0.9"/>'
                )
                svg_parts.append(
                    f'<text x="{_sx(ox + dm.x1 + 1.5)}" y="{_sy(oy + dm.y1)}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#0284c7" font-weight="600">{dm.label}</text>'
                )

    # Title block in bottom-right of SVG
    svg_parts.append(
        f'<rect x="{_sx(sheet_w - tb_w)}" y="{_sy(tb_h)}" width="{tb_w * scale:.2f}" height="{tb_h * scale:.2f}" fill="#f8fafc" stroke="#111827" stroke-width="1.2"/>'
    )
    svg_parts.append(
        f'<text x="{_sx(sheet_w - tb_w + 3.0)}" y="{_sy(5.5)}" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" fill="#0f172a" font-weight="600">{part_name} — {metrics.bbox_mm[0]:.1f}×{metrics.bbox_mm[1]:.1f}×{metrics.bbox_mm[2]:.1f} мм</text>'
    )
    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts)

    svg_path_str: Optional[str] = None
    dxf_path_str: Optional[str] = None
    if output_dir is not None:
        od = Path(output_dir)
        od.mkdir(parents=True, exist_ok=True)
        safe_stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", part_name).strip("_") or "drawing"
        sp = od / f"{safe_stem}_2d.svg"
        dp = od / f"{safe_stem}_2d.dxf"
        sp.write_text(svg_text, encoding="utf-8")
        dp.write_text(dxf_text, encoding="utf-8")
        svg_path_str = str(sp)
        dxf_path_str = str(dp)

    tot_vis = sum(len(v.visible_polylines) for v in views)
    tot_hid = sum(len(v.hidden_polylines) for v in views)
    tot_dim = sum(len(v.dimensions) for v in views)

    return Projections2DResult(
        valid=tot_vis > 0 and len(dxf_text) > 100 and "<svg" in svg_text,
        part_name=part_name,
        bbox_mm=metrics.bbox_mm,
        detected_diameters_mm=diameters,
        views=views,
        total_visible_curves=tot_vis,
        total_hidden_curves=tot_hid,
        dimensions_count=tot_dim,
        svg_content=svg_text,
        dxf_content=dxf_text,
        svg_path=svg_path_str,
        dxf_path=dxf_path_str,
    )


class HoleCapSpec(BaseModel):
    """Technological cap closing an internal cylindrical hole for 3D surface milling."""

    model_config = ConfigDict(allow_inf_nan=False)

    hole_id: str
    center: tuple[float, float, float]
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    diameter_mm: float = Field(gt=0.0, le=5000.0)
    depth_mm: float = Field(gt=0.0, le=5000.0)
    kind: Literal["through", "blind"] = "through"
    cap_thickness_mm: float = Field(default=0.5, gt=0.0, le=100.0)
    z_top: float = 0.0


class HoleCapResult(BaseModel):
    """Result of automatic hole detection and technological capping."""

    source_path: str
    capped_path: Optional[str] = None
    holes_detected: int = 0
    holes_capped: int = 0
    caps: list[HoleCapSpec] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def detect_and_cap_holes_step(
    step_path: str | Path,
    *,
    output_path: Optional[str | Path] = None,
    min_hole_diameter_mm: float = 1.0,
    max_hole_diameter_mm: float = 80.0,
    cap_thickness_mm: float = 0.5,
    axis_filter: Literal["all", "z_only"] = "all",
    recess_mm: float = 0.02,
) -> HoleCapResult:
    """Detect internal cylindrical holes in a STEP solid and add thin technological caps.

    Prevents 3D ball-nose / DropCutter passes from plunging into through/blind holes.
    Uses OpenCASCADE B-Rep face inspection and writes a compound STEP when `output_path` is provided.
    """
    import math

    for pname, pval in (
        ("min_hole_diameter_mm", min_hole_diameter_mm),
        ("max_hole_diameter_mm", max_hole_diameter_mm),
        ("cap_thickness_mm", cap_thickness_mm),
        ("recess_mm", recess_mm),
    ):
        if pval is None or not math.isfinite(float(pval)):
            raise ValueError(f"Invalid or non-finite {pname} in detect_and_cap_holes_step")
    min_d = float(min_hole_diameter_mm)
    max_d = float(max_hole_diameter_mm)
    cap_t_in = float(cap_thickness_mm)
    rec_in = float(recess_mm)
    if min_d <= 0.0 or max_d <= 0.0 or min_d > max_d or max_d > 5000.0:
        raise ValueError("Hole diameter bounds must satisfy 0 < min_hole_diameter_mm <= max_hole_diameter_mm <= 5000.")
    if cap_t_in < 0.05 or cap_t_in > 100.0:
        raise ValueError("cap_thickness_mm must be between 0.05 and 100.0 mm.")
    if rec_in < 0.0 or rec_in > 50.0:
        raise ValueError("recess_mm must be between 0.0 and 50.0 mm.")
    if axis_filter not in {"all", "z_only"}:
        raise ValueError(f"Invalid axis_filter '{axis_filter}'; expected 'all' or 'z_only'.")

    src = Path(step_path)
    if src.suffix.lower() not in {".step", ".stp"}:
        raise ValueError("STEP source file must have .step or .stp extension.")
    if not src.is_file():
        raise FileNotFoundError(f"STEP file not found: {src.name}")

    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Builder
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound

    shape = _read_step_shape(src)

    grouped: list[dict[str, Any]] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = _topods_cast("Face", exp.Current())
        exp.Next()
        try:
            surf = BRepAdaptor_Surface(face)
            if surf.GetType() != GeomAbs_Cylinder:
                continue
            cyl = surf.Cylinder()
            radius = float(cyl.Radius())
            diam = 2.0 * radius
            if diam < float(min_hole_diameter_mm) or diam > float(max_hole_diameter_mm):
                continue
            # Internal cylindrical holes typically have REVERSED orientation relative to outward cylinder normal
            if face.Orientation() != TopAbs_REVERSED:
                continue
            ax = cyl.Axis()
            loc = ax.Location()
            d_vec = ax.Direction()
            dx, dy, dz = float(d_vec.X()), float(d_vec.Y()), float(d_vec.Z())
            if dz < -1e-6 or (abs(dz) <= 1e-6 and (dx < -1e-6 or (abs(dx) <= 1e-6 and dy < 0.0))):
                dx, dy, dz = -dx, -dy, -dz
            if axis_filter == "z_only" and abs(dz) < 0.96:
                continue
            fb = Bnd_Box()
            BRepBndLib.Add_s(face, fb)
            fx0, fy0, fz0, fx1, fy1, fz1 = _bbox_minmax(fb)
            # Compute exact axial extent [t_lo, t_hi] along cylinder axis from face UV bounds
            u0, u1 = surf.FirstUParameter(), surf.LastUParameter()
            v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
            p_v0 = surf.Value(0.5 * (u0 + u1), v0)
            p_v1 = surf.Value(0.5 * (u0 + u1), v1)
            lx0, ly0, lz0 = float(loc.X()), float(loc.Y()), float(loc.Z())
            t0 = (float(p_v0.X()) - lx0) * dx + (float(p_v0.Y()) - ly0) * dy + (float(p_v0.Z()) - lz0) * dz
            t1 = (float(p_v1.X()) - lx0) * dx + (float(p_v1.Y()) - ly0) * dy + (float(p_v1.Z()) - lz0) * dz
            t_lo_f, t_hi_f = min(t0, t1), max(t0, t1)
            depth_span = max(
                t_hi_f - t_lo_f,
                abs((fx1 - fx0) * dx + (fy1 - fy0) * dy + (fz1 - fz0) * dz),
                abs(fz1 - fz0) if abs(dz) > 0.7 else 0.0,
            )
            if depth_span < max(0.3, 0.25 * radius):
                continue
            cx, cy, cz = lx0, ly0, lz0
            # Project onto plane perpendicular to axis to group coaxial split half-cylinders
            matched = None
            for g in grouped:
                adot = abs(g["axis"][0] * dx + g["axis"][1] * dy + g["axis"][2] * dz)
                if adot < 0.98:
                    continue
                if abs(g["diam"] - diam) > 0.25:
                    continue
                vx, vy, vz = cx - g["loc"][0], cy - g["loc"][1], cz - g["loc"][2]
                proj = vx * g["axis"][0] + vy * g["axis"][1] + vz * g["axis"][2]
                perp = math.sqrt(max(0.0, vx * vx + vy * vy + vz * vz - proj * proj))
                if perp < 0.35:
                    matched = g
                    break
            if matched is not None:
                gx, gy, gz = matched["axis"]
                p_a = (lx0 + t_lo_f * dx, ly0 + t_lo_f * dy, lz0 + t_lo_f * dz)
                p_b = (lx0 + t_hi_f * dx, ly0 + t_hi_f * dy, lz0 + t_hi_f * dz)
                ta = (p_a[0] - matched["loc"][0]) * gx + (p_a[1] - matched["loc"][1]) * gy + (p_a[2] - matched["loc"][2]) * gz
                tb = (p_b[0] - matched["loc"][0]) * gx + (p_b[1] - matched["loc"][1]) * gy + (p_b[2] - matched["loc"][2]) * gz
                matched["t_min"] = min(matched["t_min"], ta, tb)
                matched["t_max"] = max(matched["t_max"], ta, tb)
                matched["z_min"] = min(matched["z_min"], fz0)
                matched["z_max"] = max(matched["z_max"], fz1)
                matched["bmin"] = (min(matched["bmin"][0], fx0), min(matched["bmin"][1], fy0), min(matched["bmin"][2], fz0))
                matched["bmax"] = (max(matched["bmax"][0], fx1), max(matched["bmax"][1], fy1), max(matched["bmax"][2], fz1))
                matched["faces"] += 1
            else:
                grouped.append(
                    {
                        "loc": (cx, cy, cz),
                        "axis": (dx, dy, dz),
                        "diam": diam,
                        "radius": radius,
                        "t_min": t_lo_f,
                        "t_max": t_hi_f,
                        "z_min": fz0,
                        "z_max": fz1,
                        "bmin": (fx0, fy0, fz0),
                        "bmax": (fx1, fy1, fz1),
                        "faces": 1,
                    }
                )
        except Exception:
            continue

    caps: list[HoleCapSpec] = []
    cap_shapes: list[Any] = []
    cap_t = max(0.05, float(cap_thickness_mm))
    rec = max(0.0, float(recess_mm))
    notes: list[str] = []

    try:
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Lin
        from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
        from OCP.TopAbs import TopAbs_OUT

        _has_clf = True
        _solid_clf = BRepClass3d_SolidClassifier(shape) if grouped else None
        _ray_inter = None
        if grouped:
            _ray_inter = IntCurvesFace_ShapeIntersector()
            _ray_inter.Load(shape, 1e-5)
    except Exception:
        _has_clf = False
        _solid_clf = None
        _ray_inter = None

    def _end_is_open(pt: tuple[float, float, float], tol: float = 1e-4) -> bool:
        if not _has_clf or _solid_clf is None:
            return True
        try:
            _solid_clf.Perform(gp_Pnt(pt[0], pt[1], pt[2]), tol)
            return _solid_clf.State() == TopAbs_OUT
        except Exception:
            return True

    def _ray_end_is_open(
        p_end: tuple[float, float, float],
        out_dir: tuple[float, float, float],
        depth_mm: float,
        radius_mm: float,
    ) -> bool:
        """Exact B-Rep ray + solid-classifier test catching thin blind bottoms down to micron scale."""
        d_in = min(0.2, max(0.02, depth_mm * 0.25))
        cap_window = d_in + max(0.5, radius_mm * 0.6)
        ray_len = max(depth_mm * 4.0, 200.0)
        # Orthonormal basis perpendicular to out_dir for 5-ray aperture check
        odx, ody, odz = out_dir
        ref = (0.0, 0.0, 1.0) if abs(odz) < 0.9 else (1.0, 0.0, 0.0)
        ux = ref[1] * odz - ref[2] * ody
        uy = ref[2] * odx - ref[0] * odz
        uz = ref[0] * ody - ref[1] * odx
        ul = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        ux, uy, uz = ux / ul, uy / ul, uz / ul
        vx = ody * uz - odz * uy
        vy = odz * ux - odx * uz
        vz = odx * uy - ody * ux
        r_off = radius_mm * 0.5
        offsets = (
            (0.0, 0.0, 0.0),
            (ux * r_off, uy * r_off, uz * r_off),
            (-ux * r_off, -uy * r_off, -uz * r_off),
            (vx * r_off, vy * r_off, vz * r_off),
            (-vx * r_off, -vy * r_off, -vz * r_off),
        )
        if _ray_inter is not None:
            for ox, oy, oz in offsets:
                try:
                    sx = p_end[0] + ox - odx * d_in
                    sy = p_end[1] + oy - ody * d_in
                    sz = p_end[2] + oz - odz * d_in
                    _ray_inter.Perform(gp_Lin(gp_Pnt(sx, sy, sz), gp_Dir(odx, ody, odz)), 0.0, ray_len)
                    if _ray_inter.IsDone() and _ray_inter.NbPnt() > 0:
                        ws = sorted(
                            float(_ray_inter.WParameter(i))
                            for i in range(1, _ray_inter.NbPnt() + 1)
                            if float(_ray_inter.WParameter(i)) >= d_in - 1e-4
                        )
                        if ws and ws[0] <= cap_window:
                            if len(ws) >= 2 and (ws[1] - ws[0]) > 1e-6:
                                mid_w = 0.5 * (ws[0] + ws[1])
                                mp = (sx + odx * mid_w, sy + ody * mid_w, sz + odz * mid_w)
                                if not _end_is_open(mp, tol=min(1e-5, 0.25 * (ws[1] - ws[0]))):
                                    return False
                                if ws[0] <= d_in + 0.05:
                                    return False
                            else:
                                bw = ws[0] + 0.01
                                bp = (sx + odx * bw, sy + ody * bw, sz + odz * bw)
                                if not _end_is_open(bp, tol=1e-5):
                                    return False
                except Exception:
                    pass
        probe_step = min(0.25, max(0.05, depth_mm * 0.1))
        return _end_is_open(
            (p_end[0] + probe_step * odx, p_end[1] + probe_step * ody, p_end[2] + probe_step * odz)
        )

    for idx, g in enumerate(grouped, 1):
        ax = g["axis"]
        loc_g = g["loc"]
        t_min_g, t_max_g = float(g["t_min"]), float(g["t_max"])
        depth = max(0.5, t_max_g - t_min_g)
        p_lo = (loc_g[0] + t_min_g * ax[0], loc_g[1] + t_min_g * ax[1], loc_g[2] + t_min_g * ax[2])
        p_hi = (loc_g[0] + t_max_g * ax[0], loc_g[1] + t_max_g * ax[1], loc_g[2] + t_max_g * ax[2])
        rad_g = float(g["radius"])

        lo_open = _ray_end_is_open(p_lo, (-ax[0], -ax[1], -ax[2]), depth, rad_g)
        hi_open = _ray_end_is_open(p_hi, (ax[0], ax[1], ax[2]), depth, rad_g)
        is_through = bool(lo_open and hi_open)
        kind: Literal["through", "blind"] = "through" if is_through else "blind"

        # Place cap on the actual open entry end (never at the blind bottom or mid-axis!)
        if lo_open and not hi_open:
            # Entry is at p_lo (e.g. bottom-opening blind hole); outward entry normal is -ax
            entry_pt = p_lo
            out_dir = (-ax[0], -ax[1], -ax[2])
        else:
            # Entry is at p_hi (top-opening blind hole or through hole along +ax)
            entry_pt = p_hi
            out_dir = (ax[0], ax[1], ax[2])

        top_x = entry_pt[0] - rec * out_dir[0]
        top_y = entry_pt[1] - rec * out_dir[1]
        top_z = entry_pt[2] - rec * out_dir[2]

        base_x = top_x - cap_t * out_dir[0]
        base_y = top_y - cap_t * out_dir[1]
        base_z = top_z - cap_t * out_dir[2]

        cap_ax2 = gp_Ax2(gp_Pnt(base_x, base_y, base_z), gp_Dir(out_dir[0], out_dir[1], out_dir[2]))
        cap_solid = BRepPrimAPI_MakeCylinder(cap_ax2, float(g["radius"]), cap_t).Shape()
        cap_shapes.append(cap_solid)

        caps.append(
            HoleCapSpec(
                hole_id=f"hole_cap_{idx}",
                center=(round(top_x, 3), round(top_y, 3), round(top_z, 3)),
                axis=(round(out_dir[0], 5), round(out_dir[1], 5), round(out_dir[2], 5)),
                diameter_mm=round(float(g["diam"]), 3),
                depth_mm=round(float(depth), 3),
                kind=kind,
                cap_thickness_mm=round(cap_t, 3),
                z_top=round(top_z, 3),
            )
        )

    capped_path_str: Optional[str] = None
    if output_path is not None and cap_shapes:
        builder = BRep_Builder()
        comp = TopoDS_Compound()
        builder.MakeCompound(comp)
        builder.Add(comp, shape)
        for cs in cap_shapes:
            builder.Add(comp, cs)
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        writer = STEPControl_Writer()
        writer.Transfer(comp, STEPControl_AsIs)
        status = writer.Write(str(out_p))
        if status == IFSelect_RetDone:
            capped_path_str = str(out_p)
            notes.append(f"Exported capped STEP with {len(cap_shapes)} hole cap(s) to {out_p.name}.")
        else:
            notes.append("STEPControl_Writer returned non-OK status while exporting capped STEP.")
    elif not caps:
        notes.append("No internal cylindrical holes matching diameter/axis filter were detected.")

    return HoleCapResult(
        source_path=str(src),
        capped_path=capped_path_str,
        holes_detected=len(grouped),
        holes_capped=len(caps),
        caps=caps,
        notes=notes,
    )


def apply_hole_caps_to_mesh(mesh: Any, caps: list[HoleCapSpec], *, sections: int = 24) -> Any:
    """Overlay thin cylindrical cap discs onto a `trimesh.Trimesh` for gouge-free 3D DropCutter milling."""
    import math

    import numpy as np
    import trimesh

    if not caps:
        return mesh
    parts = [mesh]
    for cap in caps:
        if not (
            math.isfinite(float(cap.diameter_mm))
            and math.isfinite(float(cap.cap_thickness_mm))
            and all(math.isfinite(float(v)) for v in cap.center)
            and all(math.isfinite(float(v)) for v in cap.axis)
        ):
            raise ValueError("Non-finite HoleCapSpec parameters in apply_hole_caps_to_mesh")
        r = max(0.25, float(cap.diameter_mm) * 0.5)
        h = max(0.05, float(cap.cap_thickness_mm))
        cyl = trimesh.creation.cylinder(radius=r, height=h, sections=max(12, int(sections)))
        ax = np.asarray(cap.axis, dtype=np.float64)
        norm = float(np.linalg.norm(ax))
        if norm > 1e-9:
            ax = ax / norm
        else:
            ax = np.array([0.0, 0.0, 1.0])
        rot = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], ax)
        cyl.apply_transform(rot)
        center = np.asarray(cap.center, dtype=np.float64) - 0.5 * h * ax
        cyl.apply_translation(center)
        parts.append(cyl)
    return trimesh.util.concatenate(parts)
