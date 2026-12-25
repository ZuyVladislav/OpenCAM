from .auto_process import build_auto_project
from .engine import calculate_operation, calculate_project, calculate_setup
from .five_axis import solve_5axis_ik, split_setup_by_channel
from .hsm import (
    compute_rest_machining_regions,
    fit_arcs_to_blocks,
    generate_hsm_adaptive_pocket_toolpath,
    generate_rest_machining_toolpath,
)
from .milling import (
    compute_constant_scallop_stepover,
    generate_3d_constant_scallop_toolpath,
    generate_curved_engraving_toolpath,
    project_polylines_to_curved_surface,
)

__all__ = [
    "build_auto_project",
    "calculate_operation",
    "calculate_project",
    "calculate_setup",
    "compute_constant_scallop_stepover",
    "compute_rest_machining_regions",
    "fit_arcs_to_blocks",
    "generate_3d_constant_scallop_toolpath",
    "generate_curved_engraving_toolpath",
    "generate_hsm_adaptive_pocket_toolpath",
    "generate_rest_machining_toolpath",
    "project_polylines_to_curved_surface",
    "solve_5axis_ik",
    "split_setup_by_channel",
]
