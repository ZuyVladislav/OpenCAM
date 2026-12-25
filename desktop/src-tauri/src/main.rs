//! OpenCAM Studio Desktop Launcher (Apache-2.0)
//!
//! Lightweight native Rust desktop wrapper (no Electron bloat):
//! - Links directly against `opencam-sim` for sub-millisecond offline G-code verification
//! - Launches the local OpenCAM FastAPI + Three.js + Rust WASM Studio and opens a frameless native app window.

use opencam_sim::verify_gcode_json;
use std::env;
use std::fs;
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

fn wait_for_port(port: u16, attempts: usize) -> bool {
    for _ in 0..attempts {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return true;
        }
        thread::sleep(Duration::from_millis(250));
    }
    false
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

    // Fast offline Rust G-code verification CLI mode: `opencam-desktop --verify file.nc [haas|fanuc|sinumerik]`
    if args.len() >= 3 && args[1] == "--verify" {
        let dialect = args.get(3).map(String::as_str).unwrap_or("haas");
        match fs::read_to_string(&args[2]) {
            Ok(content) => {
                println!("{}", verify_gcode_json(&content, dialect));
                return;
            }
            Err(e) => {
                eprintln!("Failed to read '{}': {e}", args[2]);
                std::process::exit(1);
            }
        }
    }

    if args.len() >= 2 && (args[1] == "--version" || args[1] == "-V") {
        println!("OpenCAM Studio Desktop v0.7.0-beta.0 (Apache-2.0)");
        return;
    }

    let port: u16 = env::var("OPENCAM_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8760);
    let url = format!("http://127.0.0.1:{port}");

    println!("Starting OpenCAM Studio Desktop on {url} ...");
    let mut server_child = if !wait_for_port(port, 1) {
        let py = env::var("OPENCAM_PYTHON").unwrap_or_else(|_| "python".to_string());
        match Command::new(&py)
            .args(["-m", "opencam.cli", "serve", "--host", "127.0.0.1", "--port", &port.to_string()])
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
        {
            Ok(child) => Some(child),
            Err(err) => {
                eprintln!("Could not spawn OpenCAM backend via '{py}': {err}");
                None
            }
        }
    } else {
        None
    };

    if wait_for_port(port, 40) {
        open_app_window(&url);
    } else {
        eprintln!("Backend did not respond on {url}; open manually once running.");
    }

    if let Some(ref mut child) = server_child {
        let _ = child.wait();
    }
}
