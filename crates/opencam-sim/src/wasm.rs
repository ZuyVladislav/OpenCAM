//! Zero-dependency WebAssembly C-ABI exports for real-time 60 FPS Three.js material removal.
//!
//! Compile with:
//! `cargo build --target wasm32-unknown-unknown --release --features wasm`

#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use crate::dexel::{LatheDexelStock, MeshData, MillDexelStock};
use crate::machine_tree::{MachineCollisionTree, MachinePose};
use crate::tri_dexel::TriDexelStock;
use crate::voxel_ipw::{ToolSweep5Axis, VoxelIpwStock};

pub struct WasmTriDexelHandle {
    stock: TriDexelStock,
    mesh: MeshData,
}

pub struct WasmMachineTreeHandle {
    tree: MachineCollisionTree,
    last_json: Vec<u8>,
    last_matrices: Vec<f32>,
}

pub struct WasmLatheHandle {
    stock: LatheDexelStock,
    mesh: MeshData,
}

pub struct WasmMillHandle {
    stock: MillDexelStock,
    mesh: MeshData,
}

pub struct WasmVoxelHandle {
    stock: VoxelIpwStock,
    mesh: MeshData,
}

#[no_mangle]
pub extern "C" fn wasm_lathe_create(
    z_min: f64,
    z_max: f64,
    stock_r: f64,
    inner_r: f64,
    is_hex_bar: u32,
    n_z: u32,
    n_theta: u32,
) -> *mut WasmLatheHandle {
    let stock = LatheDexelStock::new(
        z_min,
        z_max,
        stock_r,
        inner_r,
        is_hex_bar != 0,
        n_z as usize,
        n_theta as usize,
    );
    let mesh = stock.to_mesh_arrays();
    Box::into_raw(Box::new(WasmLatheHandle { stock, mesh }))
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_free(ptr: *mut WasmLatheHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_turn(
    ptr: *mut WasmLatheHandle,
    r0: f64,
    z0: f64,
    r1: f64,
    z1: f64,
    nose_r: f64,
    is_rapid: u32,
    is_internal: u32,
    chuck_z_limit: f64,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_turning_segment(
            r0,
            z0,
            r1,
            z1,
            nose_r,
            is_rapid != 0,
            is_internal != 0,
            chuck_z_limit,
            "wasm",
            0,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_drill(
    ptr: *mut WasmLatheHandle,
    z_start: f64,
    z_bottom: f64,
    drill_r: f64,
    tip_angle_deg: f64,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_drill(z_start, z_bottom, drill_r, tip_angle_deg);
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_polar_mill(
    ptr: *mut WasmLatheHandle,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
    tool_r: f64,
    is_rapid: u32,
    chuck_z_limit: f64,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_polar_mill_segment(
            x0,
            y0,
            z0,
            x1,
            y1,
            z1,
            tool_r,
            is_rapid != 0,
            chuck_z_limit,
            "wasm_polar",
            0,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_flip_for_setup2(ptr: *mut WasmLatheHandle, part_z_length: f64) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.flip_for_setup2(part_z_length);
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_rebuild_mesh(ptr: *mut WasmLatheHandle) -> u32 {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.mesh = h.stock.to_mesh_arrays();
        h.mesh.vertices.len() as u32
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_vertices_ptr(ptr: *const WasmLatheHandle) -> *const f32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.mesh.vertices.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_vertices_len(ptr: *const WasmLatheHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.mesh.vertices.len() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_indices_ptr(ptr: *const WasmLatheHandle) -> *const u32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.mesh.indices.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_indices_len(ptr: *const WasmLatheHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.mesh.indices.len() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_lathe_removed_percent(ptr: *const WasmLatheHandle) -> f64 {
    unsafe {
        ptr.as_ref().map_or(0.0, |h| {
            let init = h.stock.initial_volume_mm3.max(1.0);
            let cur = h.stock.current_volume_mm3();
            ((init - cur).max(0.0) / init) * 100.0
        })
    }
}

#[no_mangle]
pub extern "C" fn wasm_mill_create(
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    z_min: f64,
    z_max: f64,
    nx: u32,
    ny: u32,
) -> *mut WasmMillHandle {
    let stock = MillDexelStock::new(x_min, x_max, y_min, y_max, z_min, z_max, nx as usize, ny as usize);
    let mesh = stock.to_mesh_arrays();
    Box::into_raw(Box::new(WasmMillHandle { stock, mesh }))
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mill_free(ptr: *mut WasmMillHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mill_cut(
    ptr: *mut WasmMillHandle,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
    tool_r: f64,
    is_ball: u32,
    is_rapid: u32,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_mill_segment(
            x0,
            y0,
            z0,
            x1,
            y1,
            z1,
            tool_r,
            is_ball != 0,
            is_rapid != 0,
            "wasm_mill",
            0,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mill_rebuild_mesh(ptr: *mut WasmMillHandle) -> u32 {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.mesh = h.stock.to_mesh_arrays();
        h.mesh.vertices.len() as u32
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mill_vertices_ptr(ptr: *const WasmMillHandle) -> *const f32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.mesh.vertices.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mill_vertices_len(ptr: *const WasmMillHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.mesh.vertices.len() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mill_indices_ptr(ptr: *const WasmMillHandle) -> *const u32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.mesh.indices.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mill_indices_len(ptr: *const WasmMillHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.mesh.indices.len() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mill_removed_percent(ptr: *const WasmMillHandle) -> f64 {
    unsafe {
        ptr.as_ref().map_or(0.0, |h| {
            let init = h.stock.initial_volume_mm3.max(1.0);
            ((h.stock.removed_volume_mm3.max(0.0) / init) * 100.0).clamp(0.0, 100.0)
        })
    }
}

#[no_mangle]
pub extern "C" fn wasm_voxel_create_box(
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    z_min: f64,
    z_max: f64,
    nx: u32,
    ny: u32,
    nz: u32,
) -> *mut WasmVoxelHandle {
    let stock = VoxelIpwStock::new_box(
        x_min,
        x_max,
        y_min,
        y_max,
        z_min,
        z_max,
        nx as usize,
        ny as usize,
        nz as usize,
    );
    let mesh = stock.to_mesh_arrays();
    Box::into_raw(Box::new(WasmVoxelHandle { stock, mesh }))
}

#[no_mangle]
pub extern "C" fn wasm_voxel_create_cylinder(
    z_min: f64,
    z_max: f64,
    stock_r: f64,
    nx: u32,
    ny: u32,
    nz: u32,
) -> *mut WasmVoxelHandle {
    let stock = VoxelIpwStock::new_cylinder(z_min, z_max, stock_r, nx as usize, ny as usize, nz as usize);
    let mesh = stock.to_mesh_arrays();
    Box::into_raw(Box::new(WasmVoxelHandle { stock, mesh }))
}

#[no_mangle]
pub extern "C" fn wasm_voxel_create_hex(
    z_min: f64,
    z_max: f64,
    apothem: f64,
    hex_phase_deg: f64,
    nx: u32,
    ny: u32,
    nz: u32,
) -> *mut WasmVoxelHandle {
    let stock = VoxelIpwStock::new_hex_bar_with_phase(
        z_min,
        z_max,
        apothem,
        hex_phase_deg,
        nx as usize,
        ny as usize,
        nz as usize,
    );
    let mesh = stock.to_mesh_arrays();
    Box::into_raw(Box::new(WasmVoxelHandle { stock, mesh }))
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_free(ptr: *mut WasmVoxelHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_sweep(
    ptr: *mut WasmVoxelHandle,
    x0: f64,
    y0: f64,
    z0: f64,
    ax0: f64,
    ay0: f64,
    az0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
    ax1: f64,
    ay1: f64,
    az1: f64,
    tool_r: f64,
    flute_len: f64,
    is_ball: u32,
    is_rapid: u32,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_5axis_sweep(
            ToolSweep5Axis {
                p0: [x0, y0, z0],
                axis0: [ax0, ay0, az0],
                p1: [x1, y1, z1],
                axis1: [ax1, ay1, az1],
                tool_radius: tool_r.max(0.15),
                flute_length: flute_len.max(4.0),
                is_ball: is_ball != 0,
                is_rapid: is_rapid != 0,
            },
            "wasm_voxel",
            0,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_turn(
    ptr: *mut WasmVoxelHandle,
    r0: f64,
    z0: f64,
    r1: f64,
    z1: f64,
    nose_r: f64,
    is_rapid: u32,
    is_internal: u32,
    chuck_z_limit: f64,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_turning_segment(
            r0,
            z0,
            r1,
            z1,
            nose_r,
            is_rapid != 0,
            is_internal != 0,
            chuck_z_limit,
            "wasm_voxel_turn",
            0,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_drill(
    ptr: *mut WasmVoxelHandle,
    z_start: f64,
    z_bottom: f64,
    drill_r: f64,
    tip_angle_deg: f64,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_drill(z_start, z_bottom, drill_r, tip_angle_deg);
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_polar_mill(
    ptr: *mut WasmVoxelHandle,
    x0: f64,
    y0: f64,
    z0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
    tool_r: f64,
    is_rapid: u32,
    chuck_z_limit: f64,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_polar_mill_segment(
            x0,
            y0,
            z0,
            x1,
            y1,
            z1,
            tool_r,
            is_rapid != 0,
            chuck_z_limit,
            "wasm_voxel_polar",
            0,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_rebuild_mesh(ptr: *mut WasmVoxelHandle) -> u32 {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.mesh = h.stock.to_mesh_arrays();
        h.mesh.vertices.len() as u32
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_vertices_ptr(ptr: *const WasmVoxelHandle) -> *const f32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.mesh.vertices.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_vertices_len(ptr: *const WasmVoxelHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.mesh.vertices.len() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_indices_ptr(ptr: *const WasmVoxelHandle) -> *const u32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.mesh.indices.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_indices_len(ptr: *const WasmVoxelHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.mesh.indices.len() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_voxel_removed_percent(ptr: *const WasmVoxelHandle) -> f64 {
    unsafe {
        ptr.as_ref().map_or(0.0, |h| {
            let init = h.stock.initial_volume_mm3.max(1.0);
            ((h.stock.removed_volume_mm3.max(0.0) / init) * 100.0).clamp(0.0, 100.0)
        })
    }
}

#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn wasm_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, len);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_machine_tree_create(
    spec_json_ptr: *const u8,
    spec_json_len: usize,
) -> *mut WasmMachineTreeHandle {
    if spec_json_ptr.is_null() || spec_json_len == 0 {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { std::slice::from_raw_parts(spec_json_ptr, spec_json_len) };
    let Ok(json_str) = std::str::from_utf8(bytes) else {
        return std::ptr::null_mut();
    };
    let Ok(tree) = MachineCollisionTree::from_json(json_str) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(WasmMachineTreeHandle {
        tree,
        last_json: Vec::new(),
        last_matrices: Vec::new(),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn wasm_machine_tree_free(ptr: *mut WasmMachineTreeHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_machine_tree_node_count(ptr: *const WasmMachineTreeHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.tree.node_count() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_machine_tree_check_pose(
    ptr: *mut WasmMachineTreeHandle,
    x: f64,
    y: f64,
    z: f64,
    w: f64,
    a_deg: f64,
    b_deg: f64,
    c_deg: f64,
    active_station: u32,
    safety_margin_mm: f64,
) -> u32 {
    if let Some(h) = unsafe { ptr.as_mut() } {
        let pose = MachinePose {
            x,
            y,
            z,
            w,
            a_deg,
            b_deg,
            c_deg,
            active_station: active_station as usize,
            op_id: String::new(),
            frame_index: 0,
        };
        let rep = h.tree.check_pose(&pose, safety_margin_mm);
        h.last_json = serde_json::to_vec(&rep).unwrap_or_default();
        rep.collisions.len() as u32
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_machine_tree_last_json_ptr(ptr: *const WasmMachineTreeHandle) -> *const u8 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.last_json.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_machine_tree_last_json_len(ptr: *const WasmMachineTreeHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.last_json.len() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_machine_tree_world_matrices(
    ptr: *mut WasmMachineTreeHandle,
    x: f64,
    y: f64,
    z: f64,
    w: f64,
    a_deg: f64,
    b_deg: f64,
    c_deg: f64,
    active_station: u32,
) -> u32 {
    if let Some(h) = unsafe { ptr.as_mut() } {
        let pose = MachinePose {
            x,
            y,
            z,
            w,
            a_deg,
            b_deg,
            c_deg,
            active_station: active_station as usize,
            op_id: String::new(),
            frame_index: 0,
        };
        h.last_matrices = h.tree.world_matrices_flat(&pose);
        h.last_matrices.len() as u32
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_machine_tree_matrices_ptr(ptr: *const WasmMachineTreeHandle) -> *const f32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.last_matrices.as_ptr()) }
}

// --- 5-Axis Orthogonal Tri-Dexel IPW (X/Y/Z multi-span, zero undercut blind spots) ---

#[no_mangle]
pub extern "C" fn wasm_tridexel_create_box(
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    z_min: f64,
    z_max: f64,
    nx: u32,
    ny: u32,
    nz: u32,
) -> *mut WasmTriDexelHandle {
    let stock = TriDexelStock::new_box(
        x_min,
        x_max,
        y_min,
        y_max,
        z_min,
        z_max,
        nx as usize,
        ny as usize,
        nz as usize,
    );
    let mesh = stock.to_mesh_arrays();
    Box::into_raw(Box::new(WasmTriDexelHandle { stock, mesh }))
}

#[no_mangle]
pub unsafe extern "C" fn wasm_tridexel_free(ptr: *mut WasmTriDexelHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_tridexel_sweep(
    ptr: *mut WasmTriDexelHandle,
    x0: f64,
    y0: f64,
    z0: f64,
    ax0: f64,
    ay0: f64,
    az0: f64,
    x1: f64,
    y1: f64,
    z1: f64,
    ax1: f64,
    ay1: f64,
    az1: f64,
    tool_r: f64,
    flute_len: f64,
    is_ball: u32,
    is_rapid: u32,
) {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.stock.apply_5axis_sweep(
            ToolSweep5Axis {
                p0: [x0, y0, z0],
                p1: [x1, y1, z1],
                axis0: [ax0, ay0, az0],
                axis1: [ax1, ay1, az1],
                tool_radius: tool_r,
                flute_length: flute_len,
                is_ball: is_ball != 0,
                is_rapid: is_rapid != 0,
            },
            "wasm_5x",
            0,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_tridexel_rebuild_mesh(ptr: *mut WasmTriDexelHandle) -> u32 {
    if let Some(h) = unsafe { ptr.as_mut() } {
        h.mesh = h.stock.to_mesh_arrays();
        h.mesh.vertices.len() as u32
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_tridexel_vertices_ptr(ptr: *const WasmTriDexelHandle) -> *const f32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.mesh.vertices.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_tridexel_indices_ptr(ptr: *const WasmTriDexelHandle) -> *const u32 {
    unsafe { ptr.as_ref().map_or(std::ptr::null(), |h| h.mesh.indices.as_ptr()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_tridexel_indices_len(ptr: *const WasmTriDexelHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.mesh.indices.len() as u32) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_tridexel_removed_percent(ptr: *const WasmTriDexelHandle) -> f64 {
    unsafe { ptr.as_ref().map_or(0.0, |h| h.stock.removal_percent()) }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_tridexel_undercut_rays(ptr: *const WasmTriDexelHandle) -> u32 {
    unsafe { ptr.as_ref().map_or(0, |h| h.stock.undercut_rays_count() as u32) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wasm_tridexel_5axis_undercut_removal() {
        unsafe {
            let th = wasm_tridexel_create_box(-20.0, 20.0, -20.0, 20.0, 0.0, 30.0, 24, 24, 20);
            assert!(!th.is_null());
            assert_eq!(wasm_tridexel_removed_percent(th), 0.0);
            wasm_tridexel_sweep(
                th, -22.0, 0.0, 15.0, 1.0, 0.0, 0.0, 22.0, 0.0, 15.0, 1.0, 0.0, 0.0, 4.0, 12.0, 0, 0,
            );
            let vlen = wasm_tridexel_rebuild_mesh(th);
            assert!(vlen > 200);
            assert!(wasm_tridexel_indices_len(th) > 200);
            assert!(wasm_tridexel_removed_percent(th) > 2.0);
            assert!(wasm_tridexel_undercut_rays(th) > 10);
            wasm_tridexel_free(th);
        }
    }

    #[test]
    fn test_wasm_mill_and_voxel_progressive_removal() {
        unsafe {
            let mh = wasm_mill_create(-40.0, 40.0, -30.0, 30.0, 0.0, 20.0, 40, 32);
            assert!(!mh.is_null());
            assert_eq!(wasm_mill_removed_percent(mh), 0.0);
            wasm_mill_cut(mh, -20.0, 0.0, 14.0, 20.0, 0.0, 14.0, 6.0, 0, 0);
            let vlen = wasm_mill_rebuild_mesh(mh);
            assert!(vlen > 100);
            assert!(wasm_mill_indices_len(mh) > 100);
            assert!(wasm_mill_removed_percent(mh) > 0.5);
            wasm_mill_free(mh);

            let vh = wasm_voxel_create_box(-30.0, 30.0, -30.0, 30.0, 0.0, 30.0, 24, 24, 20);
            assert!(!vh.is_null());
            let init_pct = wasm_voxel_removed_percent(vh);
            // Tilted 3+2 pass cutting diagonally into top face
            wasm_voxel_sweep(
                vh,
                -15.0,
                0.0,
                22.0,
                0.5,
                0.0,
                0.866,
                15.0,
                0.0,
                22.0,
                0.5,
                0.0,
                0.866,
                6.0,
                25.0,
                0,
                0,
            );
            let vvlen = wasm_voxel_rebuild_mesh(vh);
            assert!(vvlen > 100);
            assert!(wasm_voxel_indices_len(vh) > 100);
            let after_pct = wasm_voxel_removed_percent(vh);
            assert!(after_pct > init_pct + 0.5, "Expected voxel removal, got {init_pct} -> {after_pct}");
            wasm_voxel_free(vh);
        }
    }
}
