//! Zero-dependency WebAssembly C-ABI exports for real-time 60 FPS Three.js material removal.
//!
//! Compile with:
//! `cargo build --target wasm32-unknown-unknown --release --features wasm`

#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use crate::dexel::{LatheDexelStock, MeshData, MillDexelStock};

pub struct WasmLatheHandle {
    stock: LatheDexelStock,
    mesh: MeshData,
}

pub struct WasmMillHandle {
    stock: MillDexelStock,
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
