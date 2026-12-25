//! OpenCAM Studio Desktop entry scaffold (Tauri 2 ready, links directly to `opencam-sim`).

use opencam_sim::verify_gcode_json;

fn main() {
    let sample = "%\nO1000\nG00 X40. Z5.\nM30\n%\n";
    let report = verify_gcode_json(sample, "haas");
    println!("OpenCAM Studio Desktop runtime initialized (opencam-sim verifier ready: {report})");
}
