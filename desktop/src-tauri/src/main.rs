//! OpenCAM Studio Desktop Launcher (Apache-2.0)
//!
//! Standalone native Rust desktop wrapper (zero Electron bloat, zero manual Python/venv required):
//! - Links directly against `opencam-sim` for sub-millisecond offline G-code verification (`--verify`)
//! - Auto-discovers bundled standalone `opencam-server` sidecar binary beside the executable
//! - Supports end-to-end automated `--smoke-test` verifying live HTTP health + CAD part generation
//! - Launches the local OpenCAM FastAPI + Three.js + Rust WASM Studio in a frameless native app window.

use opencam_sim::verify_gcode_json;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::Duration;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn wait_for_port(port: u16, attempts: usize) -> bool {
    for _ in 0..attempts {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return true;
        }
        thread::sleep(Duration::from_millis(250));
    }
    false
}

fn find_free_port(preferred: u16) -> u16 {
    if TcpListener::bind(("127.0.0.1", preferred)).is_ok() {
        return preferred;
    }
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", 0)) {
        if let Ok(addr) = listener.local_addr() {
            return addr.port();
        }
    }
    preferred
}

fn find_bundled_sidecar() -> Option<PathBuf> {
    let exe = env::current_exe().ok()?;
    let dir = exe.parent()?;
    #[cfg(target_os = "windows")]
    let names = [
        dir.join("opencam-server").join("opencam-server.exe"),
        dir.join("sidecar").join("opencam-server.exe"),
        dir.join("opencam-server.exe"),
    ];
    #[cfg(not(target_os = "windows"))]
    let names = [
        dir.join("opencam-server").join("opencam-server"),
        dir.join("sidecar").join("opencam-server"),
        dir.join("opencam-server"),
    ];
    names.into_iter().find(|p| p.exists())
}

fn find_dev_venv_python() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let rel = PathBuf::from(".venv").join("Scripts").join("python.exe");
    #[cfg(not(target_os = "windows"))]
    let rel = PathBuf::from(".venv").join("bin").join("python");

    if rel.is_file() {
        return Some(rel);
    }
    if let Ok(exe) = env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..6 {
            if let Some(dir) = cur {
                let cand = dir.join(&rel);
                if cand.is_file() {
                    return Some(cand);
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    None
}

fn kill_process_tree(child: &mut Child) {
    #[cfg(target_os = "windows")]
    {
        let pid_str = child.id().to_string();
        let mut tk = Command::new("taskkill");
        tk.args(["/F", "/T", "/PID", &pid_str])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        let _ = tk.status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn spawn_backend_ext(port: u16, quiet_stdio: bool) -> Result<(Child, String), String> {
    let make_stdio = || {
        if quiet_stdio {
            Stdio::null()
        } else {
            Stdio::inherit()
        }
    };
    if let Some(sidecar) = find_bundled_sidecar() {
        let mut cmd = Command::new(&sidecar);
        cmd.args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .stdout(make_stdio())
            .stderr(make_stdio());
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn bundled sidecar '{}': {e}", sidecar.display()))?;
        return Ok((child, format!("bundled-sidecar ({})", sidecar.display())));
    }

    let py_resolved = env::var("OPENCAM_PYTHON")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(find_dev_venv_python);
    let (py_cmd, repo_root) = match py_resolved {
        Some(p) => {
            // Derive repo root above `.venv/{Scripts,bin}/python` so relative data/frontend assets resolve from any cwd
            let root = p
                .parent()
                .and_then(|d| d.parent())
                .and_then(|d| d.parent())
                .map(PathBuf::from);
            (p.to_string_lossy().into_owned(), root)
        }
        None => ("python".to_string(), None),
    };
    let mut cmd = Command::new(&py_cmd);
    cmd.args([
        "-m",
        "opencam.cli",
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
    ])
    .stdout(make_stdio())
    .stderr(make_stdio());
    if let Some(ref root) = repo_root {
        if root.is_dir() {
            cmd.current_dir(root);
        }
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let child = cmd
        .spawn()
        .map_err(|e| format!("Could not spawn OpenCAM backend via '{py_cmd}': {e}"))?;
    Ok((child, format!("python-dev ({py_cmd})")))
}

fn spawn_backend(port: u16) -> Result<(Child, String), String> {
    spawn_backend_ext(port, false)
}

fn http_request(port: u16, method: &str, path: &str, body: Option<&str>) -> Result<String, String> {
    let mut stream =
        TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("connect failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write failed: {e}"))?;
    let mut buf = Vec::new();
    stream
        .read_to_end(&mut buf)
        .map_err(|e| format!("read failed: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn run_smoke_test() -> i32 {
    let port = find_free_port(18760);
    println!("[SMOKE] Starting OpenCAM backend on 127.0.0.1:{port} ...");
    let (mut child, mode) = match spawn_backend_ext(port, true) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[SMOKE FAIL] {e}");
            return 1;
        }
    };
    println!("[SMOKE] Backend mode: {mode}");

    let mut exit_code = 0;
    if !wait_for_port(port, 80) {
        eprintln!("[SMOKE FAIL] Backend did not listen on port {port} within 20s");
        exit_code = 1;
    } else {
        match http_request(port, "GET", "/api/health", None) {
            Ok(resp) if resp.contains("\"status\":\"ok\"") => {
                println!("[SMOKE] GET /api/health -> OK");
            }
            Ok(resp) => {
                eprintln!("[SMOKE FAIL] Unexpected /api/health response: {resp}");
                exit_code = 1;
            }
            Err(e) => {
                eprintln!("[SMOKE FAIL] /api/health error: {e}");
                exit_code = 1;
            }
        }
        if exit_code == 0 {
            match http_request(
                port,
                "POST",
                "/api/parts/generate",
                Some(r#"{"family":"fitting"}"#),
            ) {
                Ok(resp) if resp.contains("\"part_id\"") => {
                    println!("[SMOKE] POST /api/parts/generate (OpenCASCADE STEP) -> OK");
                }
                Ok(resp) => {
                    eprintln!("[SMOKE FAIL] Unexpected /api/parts/generate response: {resp}");
                    exit_code = 1;
                }
                Err(e) => {
                    eprintln!("[SMOKE FAIL] /api/parts/generate error: {e}");
                    exit_code = 1;
                }
            }
        }
        // Verify bundled WASM, YAML catalogs (910 machines + 8 robots + ISO-1832 tooling), 10 E2E tutorials, ezdxf R2010 2D DXF/SVG, and Macro B + Tri-Dexel
        let extra_checks: [(&str, &str, Option<&str>, &str, &str); 7] = [
            ("GET", "/static/wasm/opencam_sim.wasm", None, "200 OK", "Bundled Rust WASM binary"),
            ("GET", "/api/machines/catalog?limit=3", None, "\"total\"", "910-Machine YAML catalog"),
            ("GET", "/api/robotics/catalog", None, "\"krl\"", "Robotics YAML catalog"),
            ("GET", "/api/tooling/iso1832/catalog", None, "\"CNMG\"", "ISO-1832 & 3D Holders YAML catalog"),
            ("GET", "/api/tutorials", None, "\"count\":10", "10 End-to-End Tutorials gallery"),
            ("POST", "/api/cad/projections-2d", Some(r#"{"preset_key":"flange_bracket"}"#), "\"dxf_content\"", "OpenCASCADE HLR + ezdxf R2010 2D"),
            ("POST", "/api/gcode/simulate", Some(r##"{"gcode":"#100=10\nG90 G17 G54\nG00 X0 Y0 Z10\nG01 X#100 Y0 Z-2 F400\nG01 Z2 F800\nM30","dialect":"fanuc","run_tri_dexel":true,"tri_dexel_resolution":[16,16,12]}"##), "\"tri_dexel_used\":true", "G-code Sim + Macro B + Rust Tri-Dexel"),
        ];
        for (method, path, payload, needle, label) in extra_checks {
            if exit_code != 0 {
                break;
            }
            match http_request(port, method, path, payload) {
                Ok(resp) if resp.contains(needle) => {
                    println!("[SMOKE] {method} {path} ({label}) -> OK");
                }
                Ok(resp) => {
                    let preview: String = resp.chars().take(240).collect();
                    eprintln!("[SMOKE FAIL] {label} ({path}) missing '{needle}': {preview}");
                    exit_code = 1;
                }
                Err(e) => {
                    eprintln!("[SMOKE FAIL] {label} ({path}) error: {e}");
                    exit_code = 1;
                }
            }
        }
    }

    kill_process_tree(&mut child);
    if exit_code == 0 {
        println!("[SMOKE PASS] Standalone OpenCAM Studio verified end-to-end.");
    }
    exit_code
}

fn open_app_window(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let edge_candidates = [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        ];
        for browser in edge_candidates {
            if std::path::Path::new(browser).exists()
                && Command::new(browser).arg(format!("--app={url}")).spawn().is_ok()
            {
                return;
            }
        }
        let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();

    // Offline Rust G-code verification CLI mode: `opencam-desktop --verify file.nc [haas|fanuc|sinumerik]`
    if args.len() >= 3 && args[1] == "--verify" {
        let dialect = args.get(3).map(String::as_str).unwrap_or("haas");
        match fs::read_to_string(&args[2]) {
            Ok(content) => {
                let report_json = verify_gcode_json(&content, dialect);
                println!("{report_json}");
                let is_valid = serde_json::from_str::<serde_json::Value>(&report_json)
                    .ok()
                    .and_then(|v| v.get("valid").and_then(|b| b.as_bool()))
                    .unwrap_or(false);
                std::process::exit(if is_valid { 0 } else { 2 });
            }
            Err(e) => {
                eprintln!("Failed to read '{}': {e}", args[2]);
                std::process::exit(1);
            }
        }
    }

    if args.len() >= 2 && args[1] == "--smoke-test" {
        std::process::exit(run_smoke_test());
    }

    if args.len() >= 2 && (args[1] == "--version" || args[1] == "-V") {
        println!("OpenCAM Studio Desktop v0.9.8 (Apache-2.0)");
        return;
    }

    let preferred_port: u16 = env::var("OPENCAM_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8760);
    let port = if wait_for_port(preferred_port, 1) {
        preferred_port
    } else {
        find_free_port(preferred_port)
    };
    let url = format!("http://127.0.0.1:{port}");

    println!("Starting OpenCAM Studio Desktop v0.9.8 on {url} ...");
    let mut server_child = if !wait_for_port(port, 1) {
        match spawn_backend(port) {
            Ok((child, mode)) => {
                println!("Launched backend via {mode}");
                Some(child)
            }
            Err(err) => {
                eprintln!("{err}");
                None
            }
        }
    } else {
        None
    };

    if wait_for_port(port, 60) {
        open_app_window(&url);
    } else {
        eprintln!("Backend did not respond on {url}; open manually once running.");
    }

    if let Some(ref mut child) = server_child {
        let _ = child.wait();
    }
}
