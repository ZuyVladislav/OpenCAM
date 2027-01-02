# Contributing to OpenCAM

Thank you for helping build an open-source turning, milling, mill-turn, and simulation CAM platform.

Before picking a task, check [ROADMAP.md](ROADMAP.md) for modular **Good First Issues / Help Wanted** items and [ARCHITECTURE.md](ARCHITECTURE.md) for layer responsibilities.

---

## Local Development Setup

### Prerequisites
- **Python** 3.10 - 3.12
- **Rust** stable toolchain (`rustup`, with `clippy`, `rustfmt`, and target `wasm32-unknown-unknown`)
- **Node.js** (optional, for syntax-checking ES modules in `frontend/js/`)
- Linux headless OpenGL/X11 libs when running OpenCASCADE in containers:
  ```bash
  sudo apt-get install -y libgl1 libxrender1 libxext6 libglu1-mesa
  ```

### 1. Python Virtual Environment

```bash
git clone https://github.com/ZuyVladislav/OpenCAM.git
cd OpenCAM

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip maturin
pip install -e ".[full,dev]"
```

> Use `pip install -e ".[dev]"` if you want a lightweight setup without optional `cadquery-ocp` / `opencamlib` packages.

### 2. Native Rust Simulation Engine (`opencam-sim`)

Build and install the PyO3 extension directly into `.venv`:

```bash
# Editable/fast dev install:
maturin develop --features python --manifest-path crates/opencam-sim/Cargo.toml

# Or release wheel (matches CI):
maturin build --release --features python --manifest-path crates/opencam-sim/Cargo.toml --out dist-wheels
pip install --force-reinstall dist-wheels/*.whl
```

Verify the native extension loads:

```bash
python -c "import opencam_sim; print('Exports:', dir(opencam_sim))"
```

### 3. WebAssembly Live-Cutting Module (Optional)

If you modify `crates/opencam-sim/src/wasm.rs` or simulation geometry kernels:

```bash
rustup target add wasm32-unknown-unknown
cargo build --manifest-path crates/opencam-sim/Cargo.toml --target wasm32-unknown-unknown --release --features wasm
```

Copy the compiled artifact from `crates/opencam-sim/target/wasm32-unknown-unknown/release/opencam_sim.wasm` to `frontend/wasm/opencam_sim.wasm`.

### 4. Running OpenCAM Studio Locally

```bash
opencam serve --host 127.0.0.1 --port 8760
# Open http://127.0.0.1:8760 in your browser
```

---

## Verification Commands (Run Before Opening a PR)

```bash
# Python lint & full test suite
ruff check opencam tests
pytest -v

# Rust unit tests & strict Clippy (native + WASM)
cargo test --manifest-path crates/opencam-sim/Cargo.toml
cargo clippy --manifest-path crates/opencam-sim/Cargo.toml --all-targets -- -D warnings
cargo clippy --manifest-path crates/opencam-sim/Cargo.toml --target wasm32-unknown-unknown --features wasm -- -D warnings

# Optional frontend syntax check
node --check frontend/js/main.js
node --check frontend/js/panels.js
node --check frontend/js/viewport3d.js
node --check frontend/js/gcode_sync.js
node --check frontend/js/state.js
```

---

## License Hygiene & Clean-Room Policy

OpenCAM is licensed under **Apache-2.0**. Every pull request must preserve license clarity:

1. **Zero GPL/AGPL code:** Do not vendor, copy, or add required dependencies licensed under GPL or AGPL. Dynamically linked optional LGPL-2.1 libraries (such as OpenCASCADE and OpenCAMLib) must remain optional and clearly attributed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
2. **Clean-room postprocessors:** Implement new CNC postprocessors (`opencam/postprocessors/`) strictly from public controller programming manuals (ISO 6983 / RS-274D and vendor public documentation). Do not copy proprietary postprocessor templates or vendor sample binaries.
3. **Offline-first frontend:** Do not introduce external CDN URLs, remote fonts, or analytics scripts in `frontend/` or `opencam/reports/`.
4. **No private paths or fixtures:** Keep test fixtures synthetic and parametric (or public-domain). Never commit machine-local absolute paths, credentials, or confidential client files.

---

## Commit Convention & Pull Requests

Use Conventional Commits:
- `feat(cam): ...` — new CAM strategy or geometry feature
- `feat(post): ...` — new postprocessor dialect or cycle support
- `fix(sim): ...` — simulation, Dexel/Voxel, or collision fix
- `feat(ui,reports): ...` — Studio UI or Setup Sheet improvements
- `docs: ...` — documentation and GitHub templates
- `test: ...` — regression or Safety Gate test additions

### Pull Request Checklist
- Keep PRs focused on one logical change.
- Add or update automated tests in `tests/` (or Rust `#[test]` units in `crates/opencam-sim/`).
- Confirm `ruff check opencam tests`, `pytest`, and (for Rust changes) `cargo test` + `cargo clippy -- -D warnings` pass.
- Update [PRODUCTION_MATRIX.md](PRODUCTION_MATRIX.md) or [ROADMAP.md](ROADMAP.md) if a capability changes maturity level.

---

## Contributor License Agreement (CLA)

Before a pull request from an external contributor can be merged, the author must sign our lightweight [Individual Contributor License Agreement (CLA.md)](CLA.md) (based on Apache ICLA v2.2).

You only need to sign once by posting this comment on your pull request:

```text
I have read the CLA Document and I hereby sign the CLA
```
