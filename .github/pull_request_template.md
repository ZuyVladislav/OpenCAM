## Summary

<!-- Briefly describe what changed and why. Link related issues (e.g. Closes #123). -->

## Scope

- [ ] CAM / Geometry (`opencam/cam`, `opencam/geometry`)
- [ ] Rust / WASM Simulation (`crates/opencam-sim`)
- [ ] Postprocessors / Verifier (`opencam/postprocessors`)
- [ ] Studio UI / Reports (`frontend/`, `opencam/reports/`)
- [ ] Docs / GitHub Templates

## Checklist

- [ ] Focused, minimal diff matching repository conventions.
- [ ] Added or updated automated tests (`tests/` and/or Rust `#[test]`).
- [ ] `ruff check opencam tests` passes with 0 errors.
- [ ] `pytest` passes locally.
- [ ] If Rust files changed: `cargo test --manifest-path crates/opencam-sim/Cargo.toml` and `cargo clippy ... -- -D warnings` pass.
- [ ] If frontend/report files changed: 0 external CDN/network URLs added (strict offline compliance).
- [ ] **License & clean-room check:** 0 GPL/AGPL code or dependencies; postprocessors implemented from public controller manuals only.
- [ ] **Privacy check:** No local absolute paths, credentials, or confidential CAD/client files committed.
- [ ] **CLA:** I have read [CLA.md](CLA.md) and agree to sign it (comment `I have read the CLA Document and I hereby sign the CLA` on this PR if this is my first contribution).
