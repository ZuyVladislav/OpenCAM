#![forbid(unsafe_code)]
//! Native standalone OpenCAM v2.0 Pure Rust CLI + HTTP/REST/MCP Server (0% Python).

use std::io::Read;
use std::net::SocketAddr;

use opencam_core::model::{ControllerKind, PlanAndPostRequest, ReleaseGateStatus};
use opencam_core::server::build_router;
use opencam_core::{
    list_controllers, plan_and_post, step_to_gcode, step_to_gcode_multi, StepToGcodeOptions,
    ENGINE_NAME, ENGINE_VERSION,
};

fn print_usage() {
    println!(
        "{ENGINE_NAME} v{ENGINE_VERSION} (0% Python)\n\
         Usage:\n\
         \topencam-server [--host 127.0.0.1] [--port 8765]\n\
         \topencam-server --health-check\n\
         \topencam-server --controllers\n\
         \topencam-server --plan-stdin\n\
         \topencam-server --step-to-gcode <file.step> [--controller fanuc|all] [--out-dir <dir>]"
    );
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8765;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                print_usage();
                return;
            }
            "--health-check" => {
                let out = serde_json::json!({
                    "status": "ok",
                    "engine": ENGINE_NAME,
                    "version": ENGINE_VERSION,
                    "python_required": false,
                    "openbrep_enabled": true,
                    "controllers_count": list_controllers().len()
                });
                println!("{out}");
                return;
            }
            "--controllers" => {
                let out = serde_json::to_string_pretty(&list_controllers())
                    .unwrap_or_else(|_| "[]".to_string());
                println!("{out}");
                return;
            }
            "--step-to-gcode" => {
                let Some(path) = args.get(i + 1) else {
                    eprintln!("Missing STEP file path after --step-to-gcode");
                    std::process::exit(2);
                };
                let mut ctrl_arg = "fanuc".to_string();
                let mut out_dir: Option<String> = None;
                let mut j = i + 2;
                while j < args.len() {
                    if args[j] == "--controller" {
                        if let Some(c) = args.get(j + 1) {
                            ctrl_arg = c.clone();
                            j += 1;
                        }
                    } else if args[j] == "--out-dir" {
                        if let Some(d) = args.get(j + 1) {
                            out_dir = Some(d.clone());
                            j += 1;
                        }
                    }
                    j += 1;
                }
                let raw = match std::fs::read(path) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("Failed to read '{path}': {e}");
                        std::process::exit(2);
                    }
                };
                let opts = StepToGcodeOptions {
                    include_mesh_preview: false,
                    ..StepToGcodeOptions::default()
                };
                if ctrl_arg.eq_ignore_ascii_case("all") {
                    match step_to_gcode_multi(&raw, &ControllerKind::ALL, &opts) {
                        Ok(list) => {
                            if let Some(ref dir) = out_dir {
                                let _ = std::fs::create_dir_all(dir);
                                for r in &list {
                                    if !r.gcode.is_empty() {
                                        let c = ControllerKind::parse_loose(&r.controller)
                                            .unwrap_or(ControllerKind::Fanuc);
                                        let fp = std::path::Path::new(dir)
                                            .join(format!("{}{}", r.controller, c.file_extension()));
                                        let _ = std::fs::write(fp, &r.gcode);
                                    }
                                }
                            }
                            println!(
                                "{}",
                                serde_json::to_string(&list).unwrap_or_else(|_| "[]".to_string())
                            );
                        }
                        Err(e) => {
                            eprintln!("{e}");
                            std::process::exit(1);
                        }
                    }
                } else {
                    match step_to_gcode(&raw, &ctrl_arg, &opts) {
                        Ok(r) => {
                            println!(
                                "{}",
                                serde_json::to_string(&r).unwrap_or_else(|_| "{}".to_string())
                            );
                            if r.release_gate == ReleaseGateStatus::Fail {
                                std::process::exit(1);
                            }
                        }
                        Err(e) => {
                            eprintln!("{e}");
                            std::process::exit(1);
                        }
                    }
                }
                return;
            }
            "--batch-step-list" => {
                let (Some(list_path), Some(out_dir)) = (args.get(i + 1), args.get(i + 2)) else {
                    eprintln!("Usage: opencam-server --batch-step-list <list.txt> <out_dir>");
                    std::process::exit(2);
                };
                let list_txt = match std::fs::read_to_string(list_path) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("Failed to read list '{list_path}': {e}");
                        std::process::exit(2);
                    }
                };
                let _ = std::fs::create_dir_all(out_dir);
                let opts = StepToGcodeOptions {
                    include_mesh_preview: false,
                    include_edges: false,
                    ..StepToGcodeOptions::default()
                };
                let t_total = std::time::Instant::now();
                let paths_vec: Vec<String> = list_txt
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
                let n_workers = 4usize.min(paths_vec.len().max(1));
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                let out_slots: std::sync::Mutex<Vec<Option<serde_json::Value>>> =
                    std::sync::Mutex::new(vec![None; paths_vec.len()]);

                std::thread::scope(|s| {
                    for _ in 0..n_workers {
                        s.spawn(|| loop {
                            let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if idx >= paths_vec.len() {
                                break;
                            }
                            let p = &paths_vec[idx];
                            let path_obj = std::path::Path::new(p);
                            let stem = path_obj
                                .file_stem()
                                .and_then(|st| st.to_str())
                                .unwrap_or("part")
                                .to_string();
                            let t_part = std::time::Instant::now();
                            let rec = match std::fs::read(path_obj) {
                                Err(e) => serde_json::json!({
                                    "part_id": stem,
                                    "error": format!("read error: {e}"),
                                    "controllers": []
                                }),
                                Ok(raw) => match step_to_gcode_multi(&raw, &ControllerKind::ALL, &opts) {
                                    Ok(list) => {
                                        let part_dir = std::path::Path::new(out_dir).join(&stem);
                                        let _ = std::fs::create_dir_all(&part_dir);
                                        let mut ctrl_rows = Vec::with_capacity(list.len());
                                        for r in &list {
                                            let c = ControllerKind::parse_loose(&r.controller)
                                                .unwrap_or(ControllerKind::Fanuc);
                                            let nc_file =
                                                format!("{}{}", r.controller, c.file_extension());
                                            if !r.gcode.is_empty() {
                                                let _ =
                                                    std::fs::write(part_dir.join(&nc_file), &r.gcode);
                                            }
                                            ctrl_rows.push(serde_json::json!({
                                                "controller": r.controller,
                                                "nc_file": nc_file,
                                                "machining_mode": r.machining_mode,
                                                "release_gate": r.release_gate,
                                                "collisions": r.collisions,
                                                "gouges": r.gouges,
                                                "gcode_lines": r.gcode.lines().count(),
                                                "cycle_time_sec": r.cycle_time_sec,
                                                "elapsed_ms": r.elapsed_ms,
                                                "fail_reasons": r.gate_report.fail_reasons,
                                                "operations": r.operations,
                                            }));
                                        }
                                        let afr_part_type = list
                                            .first()
                                            .map(|r| r.afr_summary.part_type.clone())
                                            .unwrap_or_default();
                                        let holes_count = list
                                            .first()
                                            .map(|r| r.afr_summary.holes_count)
                                            .unwrap_or(0);
                                        let step_healed = list
                                            .first()
                                            .map(|r| r.afr_summary.step_healed)
                                            .unwrap_or(false);
                                        serde_json::json!({
                                            "part_id": stem,
                                            "part_type": afr_part_type,
                                            "holes_count": holes_count,
                                            "step_healed": step_healed,
                                            "part_elapsed_ms": (t_part.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                                            "controllers": ctrl_rows,
                                        })
                                    }
                                    Err(e) => serde_json::json!({
                                        "part_id": stem,
                                        "error": e,
                                        "part_elapsed_ms": (t_part.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
                                        "controllers": []
                                    }),
                                },
                            };
                            if let Ok(mut guard) = out_slots.lock() {
                                guard[idx] = Some(rec);
                            }
                        });
                    }
                });
                let records: Vec<serde_json::Value> = out_slots
                    .into_inner()
                    .unwrap_or_default()
                    .into_iter()
                    .flatten()
                    .collect();
                let total_ms = (t_total.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                let summary = serde_json::json!({
                    "engine": ENGINE_NAME,
                    "version": ENGINE_VERSION,
                    "python_required": false,
                    "parts_count": records.len(),
                    "total_elapsed_ms": total_ms,
                    "records": records
                });
                let summary_path = std::path::Path::new(out_dir).join("rust_batch_summary.json");
                let _ = std::fs::write(
                    &summary_path,
                    serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".to_string()),
                );
                println!(
                    "{{\"parts\":{},\"total_elapsed_ms\":{},\"summary\":\"{}\"}}",
                    records.len(),
                    total_ms,
                    summary_path.display()
                );
                return;
            }
            "--plan-stdin" => {
                let mut input = String::new();
                if let Err(e) = std::io::stdin().read_to_string(&mut input) {
                    eprintln!("Failed to read stdin: {e}");
                    std::process::exit(2);
                }
                let req: PlanAndPostRequest = match serde_json::from_str(&input) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Invalid JSON request: {e}");
                        std::process::exit(2);
                    }
                };
                match plan_and_post(&req) {
                    Ok(resp) => {
                        println!(
                            "{}",
                            serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string())
                        );
                        if resp.release_gate == ReleaseGateStatus::Fail && !resp.draft_allowed {
                            std::process::exit(1);
                        }
                    }
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(2);
                    }
                }
                return;
            }
            "--host" => {
                if let Some(v) = args.get(i + 1) {
                    host = v.clone();
                    i += 1;
                }
            }
            "--port" => {
                if let Some(v) = args.get(i + 1) {
                    if let Ok(p) = v.parse::<u16>() {
                        port = p;
                    }
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let addr: SocketAddr = match format!("{host}:{port}").parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Invalid bind address '{host}:{port}': {e}");
            std::process::exit(2);
        }
    };

    let app = build_router();
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed to bind {addr}: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "{{\"status\":\"listening\",\"engine\":\"{ENGINE_NAME}\",\"version\":\"{ENGINE_VERSION}\",\"python_required\":false,\"addr\":\"{addr}\"}}"
    );

    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("Server error: {e}");
        std::process::exit(1);
    }
}
