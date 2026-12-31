"""OpenCAM open project file schema (.ocam.json)."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from .cldata import FeedOptimizerConfig
from .fixture_assembly import FixtureAssemblySpec
from .tools import CuttingConditions, ToolSpec, default_turnmill_tool_library


class StockKind(str, Enum):
    CYLINDER = "cylinder"
    HEX_BAR = "hex_bar"
    BOX = "box"


class StockSpec(BaseModel):
    kind: StockKind = StockKind.CYLINDER
    diameter: float = Field(default=40.0, gt=0.0, description="Outer diameter (mm) for cylinder, or across-flats S (mm) for hex_bar")
    length: float = Field(default=82.0, gt=0.0)
    width: float = Field(default=100.0, gt=0.0, description="Box X width (mm)")
    depth: float = Field(default=100.0, gt=0.0, description="Box Y depth (mm)")
    height: float = Field(default=30.0, gt=0.0, description="Box Z height (mm)")
    face_allowance: float = Field(default=1.0, ge=0.0)
    radial_allowance: float = Field(default=0.0, ge=0.0)
    allow_x_pos: float = Field(default=0.0, ge=0.0)
    allow_x_neg: float = Field(default=0.0, ge=0.0)
    allow_y_pos: float = Field(default=0.0, ge=0.0)
    allow_y_neg: float = Field(default=0.0, ge=0.0)
    allow_z_top: float = Field(default=0.0, ge=0.0)
    allow_z_bottom: float = Field(default=0.0, ge=0.0)
    stickout_mm: Optional[float] = Field(default=None, gt=0.0)
    inner_diameter: float = Field(default=0.0, ge=0.0)
    hex_phase_deg: float = Field(default=0.0, description="Hex bar rotation around Z in degrees (0 = corners at k*60 deg)")
    material: str = "steel_45"


class WorkpieceCoordinateSystem(BaseModel):
    code: str = "G54"
    origin_z: float = 0.0
    datum_x: float = 0.0
    datum_y: float = 0.0
    datum_z: float = 0.0
    datum_preset: str = "default"
    part_z_length: float = 60.0
    flipped: bool = False
    chuck_z_limit: float = -45.0


class OperationKind(str, Enum):
    LATHE_FACE = "lathe_face"
    LATHE_OD_ROUGH = "lathe_od_rough"
    LATHE_OD_FINISH = "lathe_od_finish"
    LATHE_ID_BORE = "lathe_id_bore"
    LATHE_OD_GROOVE = "lathe_od_groove"
    LATHE_PARTING = "lathe_parting"
    LATHE_OD_THREAD = "lathe_od_thread"
    LATHE_DRILL = "lathe_drill"
    LATHE_TAP = "lathe_tap"
    MILL_2D_CONTOUR = "mill_2d_contour"
    MILL_2D_POCKET = "mill_2d_pocket"
    MILL_CHAMFER = "mill_chamfer"
    MILL_HSM_ADAPTIVE = "mill_hsm_adaptive"
    MILL_REST_MACHINING = "mill_rest_machining"
    MILL_PLUNGE_ROUGH = "mill_plunge_rough"
    MILL_TROCHOIDAL_SLOT = "mill_trochoidal_slot"
    MILL_3D_PENCIL = "mill_3d_pencil"
    MILLTURN_HEX_C_AXIS = "millturn_hex_c_axis"
    MILLTURN_ENGRAVE_C_AXIS = "millturn_engrave_c_axis"
    MILL_CURVED_ENGRAVE = "mill_curved_engrave"
    MILLTURN_RADIAL_DRILL = "millturn_radial_drill"
    MILLTURN_BAXIS_FEATURE = "millturn_baxis_feature"
    MILL_3D_DROPCUTTER = "mill_3d_dropcutter"
    MILL_3D_WATERLINE = "mill_3d_waterline"
    MILL_3D_CONSTANT_SCALLOP = "mill_3d_constant_scallop"
    MILL_3PLUS2_INDEXED = "mill_3plus2_indexed"
    MILL_5AXIS_SURFACE = "mill_5axis_surface"
    MILL_5AXIS_SWARF = "mill_5axis_swarf"
    MILL_5AXIS_IMPELLER_BLADE = "mill_5axis_impeller_blade"
    MILL_5AXIS_PORT_MACHINING = "mill_5axis_port_machining"
    LATHE_SUBSPINDLE_TRANSFER = "lathe_subspindle_transfer"
    MULTICHANNEL_PINCH_TURN = "multichannel_pinch_turn"
    SWISS_GUIDE_BUSHING_TURN = "swiss_guide_bushing_turn"
    SWISS_PICKOFF_PARTING = "swiss_pickoff_parting"
    WIRE_EDM_4AXIS_XYUV = "wire_edm_4axis_xyuv"
    LASER_PLASMA_5AXIS = "laser_plasma_5axis"
    GEAR_SKIVING_GOST13755 = "gear_skiving_gost13755"


class OperationSpec(BaseModel):
    id: str
    name: str
    kind: OperationKind
    enabled: bool = True
    tool_id: str
    channel: int = Field(default=1, ge=1, le=3)
    cutting: Optional[CuttingConditions] = None
    params: dict[str, Any] = Field(default_factory=dict)


class SetupSpec(BaseModel):
    id: str
    name: str
    program_number: int = 2021
    wcs: WorkpieceCoordinateSystem = Field(default_factory=WorkpieceCoordinateSystem)
    stock: StockSpec = Field(default_factory=StockSpec)
    operations: list[OperationSpec] = Field(default_factory=list)
    fixture_boxes: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional custom 3D obstacle/fixture AABB boxes [{name, bmin, bmax}] for 5-axis collision avoidance & BVH simulation",
    )
    fixture_assembly: Optional[FixtureAssemblySpec] = Field(
        default=None,
        description="Optional multi-component 3D STEP/preset fixture assembly saved with the setup",
    )


class ProjectSpec(BaseModel):
    """Top-level OpenCAM project serialized as .ocam.json."""

    schema_version: str = "1.0"
    name: str = "Untitled OpenCAM Project"
    part_file: Optional[str] = None
    machine_key: str = "haas_sl30"
    postprocessor: str = "haas"
    post_config: dict[str, Any] = Field(default_factory=dict)
    feed_optimization: FeedOptimizerConfig = Field(default_factory=FeedOptimizerConfig)
    units: str = "mm"
    tools: list[ToolSpec] = Field(default_factory=default_turnmill_tool_library)
    setups: list[SetupSpec] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_tool(self, tool_id: str) -> ToolSpec:
        for t in self.tools:
            if t.id == tool_id:
                return t
        raise KeyError(f"Tool '{tool_id}' not found in project library")

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ProjectSpec":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
