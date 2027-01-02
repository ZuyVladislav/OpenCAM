#![forbid(unsafe_code)]
//! Native standalone OpenCAM v2.0 Pure Rust CLI + HTTP/REST/MCP Server (0% Python).

use std::io::Read;
use std::net::SocketAddr;

use opencam_core::model::PlanAndPostRequest;
use opencam_core::server::build_router;
use opencam_core::{list_controllers, plan_and_post, ENGINE_NAME, ENGINE_VERSION};

fn print_usage() {
    println!(
        "{ENGINE_NAME} v{ENGINE_VERSION} (0% Python)\n\
         Usage:\n\
         \topencam-server [--host 127.0.0.1] [--port 8765]\n\
         \topencam-server --health-check\n\
         \topencam-server --controllers\n\
         \topencam-server --plan-stdin"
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
                        if resp.release_gate == opencam_core::model::ReleaseGateStatus::Fail
                            && !resp.draft_allowed
                        {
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
