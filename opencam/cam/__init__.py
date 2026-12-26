from .auto_process import build_auto_project
from .engine import calculate_operation, calculate_project, calculate_setup
from .feed_optimizer import (
    FeedOptimizationStats,
    FeedOptimizerConfig,
    OperationFeedOptSummary,
    aggregate_feed_optimization_stats,
    optimize_operation_feedrates,
    optimize_setup_feedrates,
)
from .five_axis import (
    ToolAxisOptimizationConfig,
    ToolAxisOptimizationReport,
    generate_millturn_baxis_feature_toolpath,
    optimize_5axis_tool_axes,
    solve_5axis_ik,
    solve_5axis_ik_within_limits,
    split_setup_by_channel,
)
from .hsm import (
    compute_rest_machining_regions,
    detect_concave_pencil_chains,
    fit_arcs_to_blocks,
    generate_3d_pencil_toolpath,
    generate_hsm_adaptive_pocket_toolpath,
    generate_plunge_roughing_toolpath,
    generate_rest_machining_toolpath,
    generate_trochoidal_slot_toolpath,
)
from .milling import (
    compute_constant_scallop_stepover,
    generate_3d_constant_scallop_toolpath,
    generate_curved_engraving_toolpath,
    project_polylines_to_curved_surface,
)

__all__ = [
    "FeedOptimizationStats",
    "FeedOptimizerConfig",
    "OperationFeedOptSummary",
    "ToolAxisOptimizationConfig",
    "ToolAxisOptimizationReport",
    "aggregate_feed_optimization_stats",
    "build_auto_project",
    "calculate_operation",
    "calculate_project",
    "calculate_setup",
    "compute_constant_scallop_stepover",
    "compute_rest_machining_regions",
    "detect_concave_pencil_chains",
    "fit_arcs_to_blocks",
    "generate_3d_constant_scallop_toolpath",
    "generate_3d_pencil_toolpath",
    "generate_curved_engraving_toolpath",
    "generate_hsm_adaptive_pocket_toolpath",
    "generate_millturn_baxis_feature_toolpath",
    "generate_plunge_roughing_toolpath",
    "generate_rest_machining_toolpath",
    "generate_trochoidal_slot_toolpath",
    "optimize_5axis_tool_axes",
    "optimize_operation_feedrates",
    "optimize_setup_feedrates",
    "project_polylines_to_curved_surface",
    "solve_5axis_ik",
    "solve_5axis_ik_within_limits",
    "split_setup_by_channel",
]
