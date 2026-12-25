/**
 * Zero-dependency WebAssembly bridge for Rust `opencam-sim` Dexel 3D real-time material removal.
 */
export class WasmStockSimulator {
  constructor(instance) {
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    this.handle = 0;
    this.mode = null; // "lathe" | "mill"
    this.appliedFrame = -1;
    this.config = null;
  }

  static async load(wasmUrl = "/static/wasm/opencam_sim.wasm") {
    const resp = await fetch(wasmUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch WASM simulator: ${resp.status}`);
    }
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new WasmStockSimulator(instance);
  }

  dispose() {
    if (!this.handle) return;
    if (this.mode === "lathe") {
      this.exports.wasm_lathe_free(this.handle);
    } else if (this.mode === "mill") {
      this.exports.wasm_mill_free(this.handle);
    }
    this.handle = 0;
    this.appliedFrame = -1;
  }

  initLathe(cfg) {
    this.dispose();
    this.mode = "lathe";
    this.config = cfg;
    this.handle = this.exports.wasm_lathe_create(
      cfg.zMin,
      cfg.zMax,
      cfg.stockRadius,
      cfg.innerRadius || 0.0,
      cfg.isHexBar ? 1 : 0,
      cfg.nZ || 180,
      cfg.nTheta || 54
    );
    this.appliedFrame = -1;
  }

  initMill(cfg) {
    this.dispose();
    this.mode = "mill";
    this.config = cfg;
    this.handle = this.exports.wasm_mill_create(
      cfg.xMin,
      cfg.xMax,
      cfg.yMin,
      cfg.yMax,
      cfg.zMin,
      cfg.zMax,
      cfg.nx || 90,
      cfg.ny || 72
    );
    this.appliedFrame = -1;
  }

  /**
   * Advance (or rewind & replay) the Rust WASM Dexel workpiece cleanly to `targetFrame`.
   */
  stepToFrame(frames, targetFrame) {
    if (!this.handle || !frames || !frames.length) return null;
    const clamped = Math.max(0, Math.min(frames.length - 1, targetFrame));

    // Rewind if scrubbing backward
    if (clamped < this.appliedFrame) {
      if (this.mode === "lathe") this.initLathe(this.config);
      else this.initMill(this.config);
    }

    const startIdx = this.appliedFrame + 1;
    for (let i = startIdx; i <= clamped; i++) {
      const f = frames[i];
      const prev = i > 0 && frames[i - 1].op_id === f.op_id ? frames[i - 1] : f;
      const isRapid = f.motion === "rapid" ? 1 : 0;

      if (this.mode === "lathe") {
        const chuck = this.config.chuckZLimit ?? -55.0;
        if (f.motion === "drill") {
          this.exports.wasm_lathe_drill(
            this.handle,
            Math.max(this.config.zMax, 2.0),
            f.z,
            f.tool_radius || 2.5,
            f.tip_angle_deg || 118.0
          );
        } else if (f.is_polar) {
          this.exports.wasm_lathe_polar_mill(
            this.handle,
            prev.x,
            prev.c || prev.y || 0,
            prev.z,
            f.x,
            f.c || f.y || 0,
            f.z,
            f.tool_radius || 5.0,
            isRapid,
            chuck
          );
        } else {
          this.exports.wasm_lathe_turn(
            this.handle,
            prev.x,
            prev.z,
            f.x,
            f.z,
            f.nose_radius || 0.4,
            isRapid,
            f.is_internal ? 1 : 0,
            chuck
          );
        }
      } else if (this.mode === "mill") {
        this.exports.wasm_mill_cut(
          this.handle,
          prev.x,
          prev.y,
          prev.z,
          f.x,
          f.y,
          f.z,
          f.tool_radius || 6.0,
          f.is_ball ? 1 : 0,
          isRapid
        );
      }
    }

    this.appliedFrame = clamped;
    return this.extractMesh();
  }

  extractMesh() {
    if (!this.handle) return null;
    const isLathe = this.mode === "lathe";
    if (isLathe) {
      this.exports.wasm_lathe_rebuild_mesh(this.handle);
    } else {
      this.exports.wasm_mill_rebuild_mesh(this.handle);
    }
    const vPtr = isLathe
      ? this.exports.wasm_lathe_vertices_ptr(this.handle)
      : this.exports.wasm_mill_vertices_ptr(this.handle);
    const vLen = isLathe
      ? this.exports.wasm_lathe_vertices_len(this.handle)
      : this.exports.wasm_mill_vertices_len(this.handle);
    const iPtr = isLathe
      ? this.exports.wasm_lathe_indices_ptr(this.handle)
      : this.exports.wasm_mill_indices_ptr(this.handle);
    const iLen = isLathe
      ? this.exports.wasm_lathe_indices_len(this.handle)
      : this.exports.wasm_mill_indices_len(this.handle);

    // Copy views safely out of WASM linear memory (memory can grow on subsequent calls)
    const vertices = new Float32Array(this.memory.buffer, vPtr, vLen).slice();
    const indices = new Uint32Array(this.memory.buffer, iPtr, iLen).slice();
    const removedPercent = isLathe ? this.exports.wasm_lathe_removed_percent(this.handle) : 0;
    return { vertices, indices, removedPercent };
  }
}
