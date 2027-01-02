//! CAM toolpath strategy dispatcher (`milling`, `turning`, `five_axis`, `swiss`, `wire_edm`, `waam`).

pub mod five_axis;
pub mod milling;
pub mod swiss;
pub mod turning;
pub mod waam;
pub mod wire_edm;

use crate::model::{ClOperation, MachineConfig, StockSpec, StrategyRequest, ToolSpec, TriMesh};

/// Plan a CAM operation into CLData blocks with full pre-flight safety checks.
pub fn plan_operation(
    operation: &StrategyRequest,
    tool: &ToolSpec,
    stock: &StockSpec,
    machine: &MachineConfig,
    part_mesh: Option<&TriMesh>,
) -> Result<ClOperation, String> {
    if !tool.diameter.is_finite() || tool.diameter <= 0.0 {
        return Err(format!("Invalid tool diameter: {}", tool.diameter));
    }
    match operation {
        StrategyRequest::Face { .. }
        | StrategyRequest::Profile { .. }
        | StrategyRequest::Pocket { .. }
        | StrategyRequest::Drill { .. }
        | StrategyRequest::Tap { .. }
        | StrategyRequest::Raster3D { .. }
        | StrategyRequest::Waterline3D { .. }
        | StrategyRequest::Nest2D { .. } => {
            milling::plan_milling(operation, tool, stock, part_mesh)
        }
        StrategyRequest::TurnRough { .. }
        | StrategyRequest::TurnFinish { .. }
        | StrategyRequest::TurnGroove { .. }
        | StrategyRequest::TurnThread { .. }
        | StrategyRequest::TurnBoring { .. } => {
            turning::plan_turning(operation, tool, stock, machine)
        }
        StrategyRequest::FiveAxisSwarf { .. } => {
            five_axis::plan_five_axis(operation, tool, machine)
        }
    }
}
