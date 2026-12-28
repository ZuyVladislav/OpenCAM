/**
 * Zero-dependency WebAssembly bridge for Rust `opencam-sim` Dexel 3D real-time material removal.
 */
export class WasmStockSimulator {
  constructor(instance) {
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    this.handle = 0;
    this.mode = null; // "lathe" | "mill" | "voxel"
    this.appliedFrame = -1;
    this.appliedTimeSec = -1;
    this._hadPartialTimeStep = false;
    this._cachedSchedule = null;
    this._appliedAlpha = null;
    this._timeIndex = 0;
    this._lastMesh = null;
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
    } else if (this.mode === "voxel" && this.exports.wasm_voxel_free) {
      this.exports.wasm_voxel_free(this.handle);
    }
    this.handle = 0;
    this.appliedFrame = -1;
    this.appliedTimeSec = -1;
    this._hadPartialTimeStep = false;
    this._appliedAlpha = null;
    this._timeIndex = 0;
    this._lastMesh = null;
  }

  hasVoxelSupport() {
    return typeof this.exports?.wasm_voxel_create_box === "function";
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
    this.appliedTimeSec = -1;
    this._hadPartialTimeStep = false;
    this._appliedAlpha = null;
    this._timeIndex = 0;
    this._lastMesh = null;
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
    this.appliedTimeSec = -1;
    this._hadPartialTimeStep = false;
    this._appliedAlpha = null;
    this._timeIndex = 0;
    this._lastMesh = null;
  }

  initVoxel(cfg) {
    this.dispose();
    if (!this.hasVoxelSupport()) {
      // Fallback to mill heightfield if running an older WASM build
      return this.initMill({
        xMin: cfg.xMin ?? -(cfg.stockRadius || 30),
        xMax: cfg.xMax ?? (cfg.stockRadius || 30),
        yMin: cfg.yMin ?? -(cfg.stockRadius || 30),
        yMax: cfg.yMax ?? (cfg.stockRadius || 30),
        zMin: cfg.zMin ?? 0,
        zMax: cfg.zMax ?? 30,
        nx: 72,
        ny: 60,
      });
    }
    this.mode = "voxel";
    this.config = cfg;
    const nx = cfg.nx || 38;
    const ny = cfg.ny || 38;
    const nz = cfg.nz || 28;
    const kind = String(cfg.stockKind || "box").toLowerCase();
    if (kind === "cylinder") {
      this.handle = this.exports.wasm_voxel_create_cylinder(
        cfg.zMin,
        cfg.zMax,
        cfg.stockRadius || 25.0,
        nx,
        ny,
        nz
      );
    } else if (kind === "hex_bar") {
      this.handle = this.exports.wasm_voxel_create_hex(
        cfg.zMin,
        cfg.zMax,
        cfg.stockRadius || 25.0,
        cfg.hexPhaseDeg || 0.0,
        nx,
        ny,
        nz
      );
    } else {
      this.handle = this.exports.wasm_voxel_create_box(
        cfg.xMin,
        cfg.xMax,
        cfg.yMin,
        cfg.yMax,
        cfg.zMin,
        cfg.zMax,
        nx,
        ny,
        nz
      );
    }
    this.appliedFrame = -1;
    this.appliedTimeSec = -1;
    this._hadPartialTimeStep = false;
    this._appliedAlpha = null;
    this._timeIndex = 0;
    this._lastMesh = null;
  }

  _reinitCurrent() {
    if (this.mode === "lathe") this.initLathe(this.config);
    else if (this.mode === "voxel") this.initVoxel(this.config);
    else this.initMill(this.config);
  }

  _applySingleFrame(f, prev, frac = 1.0, startFrac = 0.0) {
    const a0 = Math.max(0.0, Math.min(1.0, startFrac));
    const a1 = Math.max(a0, Math.min(1.0, frac));
    if (a1 <= a0 + 1e-9 && a0 > 0.0) return false;
    const sx = prev.x + (f.x - prev.x) * a0;
    const sy = prev.y + (f.y - prev.y) * a0;
    const sz = prev.z + (f.z - prev.z) * a0;
    const sc = (prev.c || prev.y || 0) + ((f.c || f.y || 0) - (prev.c || prev.y || 0)) * a0;
    const tx = prev.x + (f.x - prev.x) * a1;
    const ty = prev.y + (f.y - prev.y) * a1;
    const tz = prev.z + (f.z - prev.z) * a1;
    const tc = (prev.c || prev.y || 0) + ((f.c || f.y || 0) - (prev.c || prev.y || 0)) * a1;
    const isRapid = f.motion === "rapid" ? 1 : 0;

    if (this.mode === "lathe") {
      const chuck = this.config.chuckZLimit ?? -55.0;
      if (f.motion === "drill") {
        const zTop = Math.max(this.config.zMax, 2.0);
        const zStart = zTop + (f.z - zTop) * a0;
        const zCur = zTop + (f.z - zTop) * a1;
        this.exports.wasm_lathe_drill(
          this.handle,
          Math.max(zStart, zCur),
          Math.min(zStart, zCur),
          f.tool_radius || 2.5,
          f.tip_angle_deg || 118.0
        );
        return true;
      } else if (f.is_polar) {
        this.exports.wasm_lathe_polar_mill(
          this.handle,
          sx,
          sc,
          sz,
          tx,
          tc,
          tz,
          f.tool_radius || 5.0,
          isRapid,
          chuck
        );
        return !isRapid;
      } else {
        this.exports.wasm_lathe_turn(
          this.handle,
          sx,
          sz,
          tx,
          tz,
          f.nose_radius || 0.4,
          isRapid,
          f.is_internal ? 1 : 0,
          chuck
        );
        return !isRapid;
      }
    } else if (this.mode === "voxel") {
      if (isRapid) return false;
      const isMillVoxel = Boolean(this.config.isMill !== false);
      if (isMillVoxel) {
        const ax0 = prev.ax ?? f.ax ?? 0.0;
        const ay0 = prev.ay ?? f.ay ?? 0.0;
        const az0 = prev.az ?? f.az ?? 1.0;
        const ax1 = f.ax ?? ax0;
        const ay1 = f.ay ?? ay0;
        const az1 = f.az ?? az0;
        const fluteLen = this.config.fluteLength || 28.0;
        this.exports.wasm_voxel_sweep(
          this.handle,
          sx,
          sy,
          sz,
          ax0,
          ay0,
          az0,
          tx,
          ty,
          tz,
          ax1,
          ay1,
          az1,
          f.tool_radius || 5.0,
          fluteLen,
          f.is_ball ? 1 : 0,
          0
        );
        return true;
      }
      const chuck = this.config.chuckZLimit ?? -55.0;
      if (f.motion === "drill") {
        const zTop = Math.max(this.config.zMax, 2.0);
        const zStart = zTop + (f.z - zTop) * a0;
        const zCur = zTop + (f.z - zTop) * a1;
        this.exports.wasm_voxel_drill(
          this.handle,
          Math.max(zStart, zCur),
          Math.min(zStart, zCur),
          f.tool_radius || 2.5,
          f.tip_angle_deg || 118.0
        );
        return true;
      } else if (f.is_polar) {
        this.exports.wasm_voxel_polar_mill(
          this.handle,
          sx,
          sc,
          sz,
          tx,
          tc,
          tz,
          f.tool_radius || 5.0,
          0,
          chuck
        );
        return true;
      } else if (Math.abs(f.ax || 0) > 1e-3 || Math.abs(f.ay || 0) > 1e-3) {
        this.exports.wasm_voxel_sweep(
          this.handle,
          sx,
          sy,
          sz,
          prev.ax ?? f.ax ?? 0.0,
          prev.ay ?? f.ay ?? 0.0,
          prev.az ?? f.az ?? 1.0,
          tx,
          ty,
          tz,
          f.ax ?? 0.0,
          f.ay ?? 0.0,
          f.az ?? 1.0,
          f.tool_radius || 4.0,
          this.config.fluteLength || 24.0,
          f.is_ball ? 1 : 0,
          0
        );
        return true;
      } else {
        this.exports.wasm_voxel_turn(
          this.handle,
          sx,
          sz,
          tx,
          tz,
          f.nose_radius || 0.4,
          0,
          f.is_internal ? 1 : 0,
          chuck
        );
        return true;
      }
    } else if (this.mode === "mill") {
      if (isRapid) return false;
      this.exports.wasm_mill_cut(
        this.handle,
        sx,
        sy,
        sz,
        tx,
        ty,
        tz,
        f.tool_radius || 6.0,
        f.is_ball ? 1 : 0,
        0
      );
      return true;
    }
    return false;
  }

  _getOrBuildSchedule(frames, frameTimings) {
    if (
      this._cachedSchedule &&
      this._cachedSchedule.frames === frames &&
      this._cachedSchedule.frameTimings === frameTimings &&
      this._cachedSchedule.length === frames.length
    ) {
      return this._cachedSchedule;
    }
    // Build per-(channel, op_id) predecessor links so interleaved CH1/CH2 moves never cross-contaminate
    const lastByChanOp = new Map();
    const prevList = new Array(frames.length);
    const items = new Array(frames.length);
    for (let i = 0; i < frames.length; i++) {
      const f = frames[i];
      const ch = Number(f.channel || 1);
      const key = `${ch}::${f.op_id}`;
      prevList[i] = lastByChanOp.has(key) ? lastByChanOp.get(key) : f;
      lastByChanOp.set(key, f);
      const timing = frameTimings?.[i];
      const tStart = timing != null ? Number(timing.tStart) : Number(f.t_start_sec ?? f.t_sec ?? 0);
      const tEnd = timing != null ? Number(timing.tEnd) : Number(f.t_sec ?? tStart);
      items[i] = { idx: i, tStart, tEnd };
    }
    // Order chronologically by completion time so both turrets remove stock in exact cycle sequence
    items.sort((a, b) => (a.tEnd - b.tEnd) || (a.tStart - b.tStart) || (a.idx - b.idx));
    this._cachedSchedule = { frames, frameTimings, length: frames.length, prevList, items };
    return this._cachedSchedule;
  }

  /**
   * Synchronize Rust WASM Dexel stock removal to exact dual-turret cycle time `tSec`,
   * honoring real event durations, per-channel history (CH1/CH2), and WAITM sync barriers.
   * Uses incremental forward slicing [prevAlpha -> nextAlpha] for O(1) amortized playback ticks.
   */
  stepToTime(frames, tSec, frameTimings = null) {
    if (!this.handle || !frames || !frames.length) return null;
    const targetT = Math.max(0.0, Number(tSec || 0));
    const sched = this._getOrBuildSchedule(frames, frameTimings);
    const { prevList, items } = sched;

    // Rewind cleanly only when scrubbing backward or on initial call after a reset/mode switch
    const needReset =
      targetT < this.appliedTimeSec - 1e-9 ||
      this.appliedTimeSec < 0 ||
      !this._appliedAlpha ||
      this._appliedAlpha.length !== items.length;
    if (needReset) {
      this._reinitCurrent();
      this._appliedAlpha = new Float64Array(items.length);
      this._timeIndex = 0;
    }

    const applied = this._appliedAlpha;
    let hadPartial = false;
    let didCut = needReset;
    // Advance index past items that are already 100% applied
    while (this._timeIndex < items.length && applied[this._timeIndex] >= 1.0 - 1e-9) {
      this._timeIndex++;
    }

    for (let k = this._timeIndex; k < items.length; k++) {
      const prevA = applied[k];
      if (prevA >= 1.0 - 1e-9) continue;
      const { idx, tStart, tEnd } = items[k];
      if (tStart > targetT + 1e-6) {
        // Still waiting at a WAITM barrier or scheduled later
        continue;
      }
      if (tEnd <= targetT + 1e-6) {
        if (this._applySingleFrame(frames[idx], prevList[idx], 1.0, prevA)) didCut = true;
        applied[k] = 1.0;
      } else {
        // Active in-progress cut at exact time targetT (incremental slice [prevA -> alpha])
        const span = Math.max(tEnd - tStart, 1e-6);
        const alpha = Math.max(prevA, Math.min(1.0, (targetT - tStart) / span));
        if (alpha > prevA + 1e-6 || prevA === 0.0) {
          if (this._applySingleFrame(frames[idx], prevList[idx], alpha, prevA)) didCut = true;
          applied[k] = alpha;
        }
        hadPartial = true;
      }
    }

    this.appliedTimeSec = targetT;
    this._hadPartialTimeStep = hadPartial;
    this.appliedFrame = -1;
    if (!didCut && this._lastMesh) return this._lastMesh;
    return this.extractMesh();
  }

  /**
   * Advance (or rewind & replay) the Rust WASM Dexel/Voxel workpiece cleanly to `targetFrame`.
   */
  stepToFrame(frames, targetFrame) {
    if (!this.handle || !frames || !frames.length) return null;
    const clamped = Math.max(0, Math.min(frames.length - 1, targetFrame));

    // Rewind if scrubbing backward
    const needReset = clamped < this.appliedFrame;
    if (needReset) {
      this._reinitCurrent();
    }

    let didCut = needReset || !this._lastMesh;
    const startIdx = this.appliedFrame + 1;
    for (let i = startIdx; i <= clamped; i++) {
      const f = frames[i];
      const prev = i > 0 && frames[i - 1].op_id === f.op_id ? frames[i - 1] : f;
      if (this._applySingleFrame(f, prev, 1.0, 0.0)) {
        didCut = true;
      }
    }

    this.appliedFrame = clamped;
    if (!didCut && this._lastMesh) return { ...this._lastMesh, unchanged: true };
    return this.extractMesh();
  }

  extractMesh() {
    if (!this.handle) return null;
    let vPtr = 0;
    let vLen = 0;
    let iPtr = 0;
    let iLen = 0;
    let removedPercent = 0;

    if (this.mode === "lathe") {
      this.exports.wasm_lathe_rebuild_mesh(this.handle);
      vPtr = this.exports.wasm_lathe_vertices_ptr(this.handle);
      vLen = this.exports.wasm_lathe_vertices_len(this.handle);
      iPtr = this.exports.wasm_lathe_indices_ptr(this.handle);
      iLen = this.exports.wasm_lathe_indices_len(this.handle);
      removedPercent = this.exports.wasm_lathe_removed_percent(this.handle);
    } else if (this.mode === "voxel") {
      this.exports.wasm_voxel_rebuild_mesh(this.handle);
      vPtr = this.exports.wasm_voxel_vertices_ptr(this.handle);
      vLen = this.exports.wasm_voxel_vertices_len(this.handle);
      iPtr = this.exports.wasm_voxel_indices_ptr(this.handle);
      iLen = this.exports.wasm_voxel_indices_len(this.handle);
      removedPercent = this.exports.wasm_voxel_removed_percent
        ? this.exports.wasm_voxel_removed_percent(this.handle)
        : 0;
    } else {
      this.exports.wasm_mill_rebuild_mesh(this.handle);
      vPtr = this.exports.wasm_mill_vertices_ptr(this.handle);
      vLen = this.exports.wasm_mill_vertices_len(this.handle);
      iPtr = this.exports.wasm_mill_indices_ptr(this.handle);
      iLen = this.exports.wasm_mill_indices_len(this.handle);
      removedPercent = this.exports.wasm_mill_removed_percent
        ? this.exports.wasm_mill_removed_percent(this.handle)
        : 0;
    }

    // Copy views safely out of WASM linear memory (memory can grow on subsequent calls)
    const vertices = new Float32Array(this.memory.buffer, vPtr, vLen).slice();
    const indices = new Uint32Array(this.memory.buffer, iPtr, iLen).slice();
    this._lastMesh = {
      vertices,
      indices,
      removedPercent: Number(removedPercent || 0),
      mode: this.mode,
      unchanged: false,
    };
    return this._lastMesh;
  }
}
