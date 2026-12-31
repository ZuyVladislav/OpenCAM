//! Full 3D Hierarchical Machine Digital Twin & Collision Tree (`MachineCollisionTree`).
//!
//! Evaluates SE(3) forward kinematics from the machine bed through linear/rotary joints
//! (X/Y/Z/W/A/B/C + turret indexing) and performs fast broad-phase AABB + exact 3D SAT OBB
//! and TriangleBvh collision checks across all configured non-adjacent machine link pairs:
//! bed, enclosure, table, A/B/C cradles, spindle head, turret + neighbor station tools,
//! sub-spindle, tailstock, steady rest, fixture, workpiece, and active tool.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::bvh::{v_add, v_cross, v_dot, v_sub, Aabb, TriangleBvh, Vec3};

/// 4x4 row-major rigid transform matrix in SE(3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    pub m: [[f64; 4]; 4],
}

impl Mat4 {
    #[inline]
    pub fn identity() -> Self {
        Self {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    #[inline]
    pub fn translate(tx: f64, ty: f64, tz: f64) -> Self {
        let mut r = Self::identity();
        r.m[0][3] = tx;
        r.m[1][3] = ty;
        r.m[2][3] = tz;
        r
    }

    #[inline]
    pub fn rot_x(deg: f64) -> Self {
        let rad = deg.to_radians();
        let (s, c) = rad.sin_cos();
        Self {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c, -s, 0.0],
                [0.0, s, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    #[inline]
    pub fn rot_y(deg: f64) -> Self {
        let rad = deg.to_radians();
        let (s, c) = rad.sin_cos();
        Self {
            m: [
                [c, 0.0, s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    #[inline]
    pub fn rot_z(deg: f64) -> Self {
        let rad = deg.to_radians();
        let (s, c) = rad.sin_cos();
        Self {
            m: [
                [c, -s, 0.0, 0.0],
                [s, c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    #[inline]
    pub fn from_euler_xyz_translation(rot_deg: [f64; 3], t: [f64; 3]) -> Self {
        let mut r = Self::rot_z(rot_deg[2])
            .mul(&Self::rot_y(rot_deg[1]))
            .mul(&Self::rot_x(rot_deg[0]));
        r.m[0][3] = t[0];
        r.m[1][3] = t[1];
        r.m[2][3] = t[2];
        r
    }

    #[inline]
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                out[i][j] = self.m[i][0] * rhs.m[0][j]
                    + self.m[i][1] * rhs.m[1][j]
                    + self.m[i][2] * rhs.m[2][j]
                    + self.m[i][3] * rhs.m[3][j];
            }
        }
        Self { m: out }
    }

    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        [
            self.m[0][0] * p[0] + self.m[0][1] * p[1] + self.m[0][2] * p[2] + self.m[0][3],
            self.m[1][0] * p[0] + self.m[1][1] * p[1] + self.m[1][2] * p[2] + self.m[1][3],
            self.m[2][0] * p[0] + self.m[2][1] * p[1] + self.m[2][2] * p[2] + self.m[2][3],
        ]
    }

    #[inline]
    pub fn axis_x(&self) -> Vec3 {
        [self.m[0][0], self.m[1][0], self.m[2][0]]
    }

    #[inline]
    pub fn axis_y(&self) -> Vec3 {
        [self.m[0][1], self.m[1][1], self.m[2][1]]
    }

    #[inline]
    pub fn axis_z(&self) -> Vec3 {
        [self.m[0][2], self.m[1][2], self.m[2][2]]
    }

    /// Fast inverse for rigid SE(3) transforms: R^-1 = R^T, t^-1 = -R^T * t.
    #[inline]
    pub fn invert_rigid(&self) -> Self {
        let tx = self.m[0][3];
        let ty = self.m[1][3];
        let tz = self.m[2][3];
        let r00 = self.m[0][0];
        let r01 = self.m[1][0];
        let r02 = self.m[2][0];
        let r10 = self.m[0][1];
        let r11 = self.m[1][1];
        let r12 = self.m[2][1];
        let r20 = self.m[0][2];
        let r21 = self.m[1][2];
        let r22 = self.m[2][2];
        Self {
            m: [
                [r00, r01, r02, -(r00 * tx + r01 * ty + r02 * tz)],
                [r10, r11, r12, -(r10 * tx + r11 * ty + r12 * tz)],
                [r20, r21, r22, -(r20 * tx + r21 * ty + r22 * tz)],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Column-major 16 f32 array compatible directly with Three.js `Matrix4.fromArray()`.
    pub fn to_col_major_f32(&self) -> [f32; 16] {
        [
            self.m[0][0] as f32,
            self.m[1][0] as f32,
            self.m[2][0] as f32,
            self.m[3][0] as f32,
            self.m[0][1] as f32,
            self.m[1][1] as f32,
            self.m[2][1] as f32,
            self.m[3][1] as f32,
            self.m[0][2] as f32,
            self.m[1][2] as f32,
            self.m[2][2] as f32,
            self.m[3][2] as f32,
            self.m[0][3] as f32,
            self.m[1][3] as f32,
            self.m[2][3] as f32,
            self.m[3][3] as f32,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    #[default]
    Fixed,
    LinearX,
    LinearY,
    LinearZ,
    LinearW,
    RotaryA,
    RotaryB,
    RotaryC,
    TurretIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
    Bed,
    Enclosure,
    Table,
    CradleA,
    CradleB,
    RotaryC,
    SpindleHead,
    Turret,
    TurretNeighborTool,
    #[serde(alias = "subspindle")]
    SubSpindle,
    Tailstock,
    SteadyRest,
    Fixture,
    Workpiece,
    ActiveTool,
    #[default]
    Custom,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LocalBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl LocalBox {
    #[inline]
    pub fn normalized(&self) -> Self {
        Self {
            min: [
                self.min[0].min(self.max[0]),
                self.min[1].min(self.max[1]),
                self.min[2].min(self.max[2]),
            ],
            max: [
                self.min[0].max(self.max[0]),
                self.min[1].max(self.max[1]),
                self.min[2].max(self.max[2]),
            ],
        }
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        let n = self.normalized();
        [
            0.5 * (n.min[0] + n.max[0]),
            0.5 * (n.min[1] + n.max[1]),
            0.5 * (n.min[2] + n.max[2]),
        ]
    }

    #[inline]
    pub fn half_extents(&self) -> Vec3 {
        let n = self.normalized();
        [
            0.5 * (n.max[0] - n.min[0]),
            0.5 * (n.max[1] - n.min[1]),
            0.5 * (n.max[2] - n.min[2]),
        ]
    }
}

fn default_scale() -> f64 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_turret_stations() -> usize {
    12
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineLinkSpec {
    pub id: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub role: NodeRole,
    #[serde(default)]
    pub joint: JointKind,
    #[serde(default)]
    pub origin_mm: [f64; 3],
    #[serde(default)]
    pub rotation_deg: [f64; 3],
    #[serde(default = "default_scale")]
    pub joint_scale: f64,
    #[serde(default = "default_turret_stations")]
    pub turret_stations: usize,
    #[serde(default)]
    pub station_index: Option<usize>,
    #[serde(default)]
    pub boxes: Vec<LocalBox>,
    #[serde(default)]
    pub mesh_vertices: Vec<f32>,
    #[serde(default)]
    pub mesh_indices: Vec<u32>,
    #[serde(default = "default_true")]
    pub collidable: bool,
    #[serde(default)]
    pub color_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionPairRule {
    pub node_a: String,
    pub node_b: String,
    #[serde(default)]
    pub code: String,
    #[serde(default)]
    pub min_clearance_mm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineTreeSpec {
    #[serde(default)]
    pub machine_key: String,
    pub nodes: Vec<MachineLinkSpec>,
    #[serde(default)]
    pub collision_pairs: Vec<CollisionPairRule>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MachinePose {
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub y: f64,
    #[serde(default)]
    pub z: f64,
    #[serde(default)]
    pub w: f64,
    #[serde(default)]
    pub a_deg: f64,
    #[serde(default)]
    pub b_deg: f64,
    #[serde(default)]
    pub c_deg: f64,
    #[serde(default)]
    pub active_station: usize,
    #[serde(default)]
    pub op_id: String,
    #[serde(default)]
    pub frame_index: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineTreeCollisionEvent {
    pub severity: String,
    pub code: String,
    pub node_a: String,
    pub node_b: String,
    pub role_a: NodeRole,
    pub role_b: NodeRole,
    pub penetration_mm: f64,
    pub contact_point: [f64; 3],
    pub operation_id: String,
    pub frame_index: usize,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachinePoseCheckReport {
    pub collision_free: bool,
    pub min_clearance_mm: f64,
    pub collisions: Vec<MachineTreeCollisionEvent>,
}

/// World-space oriented bounding box for exact 3D SAT collision checks.
#[derive(Debug, Clone, Copy)]
struct WorldObb {
    center: Vec3,
    axes: [Vec3; 3],
    half: Vec3,
    aabb: Aabb,
}

impl WorldObb {
    fn from_local_box(bx: LocalBox, tf: &Mat4, pad: f64) -> Self {
        let lc = bx.center();
        let he = bx.half_extents();
        let half = [
            (he[0] + pad).max(0.05),
            (he[1] + pad).max(0.05),
            (he[2] + pad).max(0.05),
        ];
        let center = tf.transform_point(lc);
        let ax = tf.axis_x();
        let ay = tf.axis_y();
        let az = tf.axis_z();
        let ex = ax[0].abs() * half[0] + ay[0].abs() * half[1] + az[0].abs() * half[2];
        let ey = ax[1].abs() * half[0] + ay[1].abs() * half[1] + az[1].abs() * half[2];
        let ez = ax[2].abs() * half[0] + ay[2].abs() * half[1] + az[2].abs() * half[2];
        let aabb = Aabb {
            min: [center[0] - ex, center[1] - ey, center[2] - ez],
            max: [center[0] + ex, center[1] + ey, center[2] + ez],
        };
        Self {
            center,
            axes: [ax, ay, az],
            half,
            aabb,
        }
    }
}

/// Exact 3D Separating Axis Theorem (SAT) OBB vs OBB test.
/// Returns `Ok(penetration_mm)` when overlapping, or `Err(separation_mm)` when disjoint.
fn sat_obb_vs_obb(a: &WorldObb, b: &WorldObb) -> Result<(f64, Vec3), f64> {
    let t = v_sub(b.center, a.center);
    let mut min_pen = f64::INFINITY;
    let mut max_sep = 0.0_f64;

    let mut test_axis = |raw_axis: Vec3| -> bool {
        let len_sq = v_dot(raw_axis, raw_axis);
        if len_sq < 1e-12 {
            return true;
        }
        let inv_l = 1.0 / len_sq.sqrt();
        let axis = [
            raw_axis[0] * inv_l,
            raw_axis[1] * inv_l,
            raw_axis[2] * inv_l,
        ];
        let ra = a.half[0] * v_dot(axis, a.axes[0]).abs()
            + a.half[1] * v_dot(axis, a.axes[1]).abs()
            + a.half[2] * v_dot(axis, a.axes[2]).abs();
        let rb = b.half[0] * v_dot(axis, b.axes[0]).abs()
            + b.half[1] * v_dot(axis, b.axes[1]).abs()
            + b.half[2] * v_dot(axis, b.axes[2]).abs();
        let dist = v_dot(t, axis).abs();
        let overlap = (ra + rb) - dist;
        if overlap <= 0.0 {
            let sep = -overlap;
            if sep > max_sep {
                max_sep = sep;
            }
            return false;
        }
        if overlap < min_pen {
            min_pen = overlap;
        }
        true
    };

    for &ax in &a.axes {
        if !test_axis(ax) {
            return Err(max_sep);
        }
    }
    for &bx in &b.axes {
        if !test_axis(bx) {
            return Err(max_sep);
        }
    }
    for &ax in &a.axes {
        for &bx in &b.axes {
            if !test_axis(v_cross(ax, bx)) {
                return Err(max_sep);
            }
        }
    }

    let contact = [
        0.5 * (a.center[0] + b.center[0]),
        0.5 * (a.center[1] + b.center[1]),
        0.5 * (a.center[2] + b.center[2]),
    ];
    Ok((min_pen.max(0.0), contact))
}

/// Test a LocalBox (transformed by `tf_a`) against a TriangleBvh (transformed by `tf_b`).
fn obb_vs_mesh_bvh(
    bx: LocalBox,
    tf_a: &Mat4,
    bvh_b: &TriangleBvh,
    tf_b: &Mat4,
    pad: f64,
) -> Result<(f64, Vec3), f64> {
    // Express box A's principal capsule along its longest local axis in node B's local space.
    let inv_b = tf_b.invert_rigid();
    let rel = inv_b.mul(tf_a);
    let lc = bx.center();
    let he = bx.half_extents();

    let (long_idx, r1, r2) = if he[0] >= he[1] && he[0] >= he[2] {
        (0, he[1], he[2])
    } else if he[1] >= he[0] && he[1] >= he[2] {
        (1, he[0], he[2])
    } else {
        (2, he[0], he[1])
    };
    let eff_radius = (r1.max(r2) + pad).max(0.1);
    let half_seg = (he[long_idx] - eff_radius * 0.5).max(0.0);
    let mut d = [0.0; 3];
    d[long_idx] = half_seg;

    let p0_local = rel.transform_point(v_sub(lc, d));
    let p1_local = rel.transform_point(v_add(lc, d));
    let hit = bvh_b.check_capsule_collision(p0_local, p1_local, eff_radius);
    if hit.hit {
        let cp_world = tf_b.transform_point(hit.contact_point);
        return Ok((hit.penetration_mm.max(0.01), cp_world));
    }

    // Approximate separation from center to mesh
    let c_local = rel.transform_point(lc);
    let (d_center, _) = bvh_b.nearest_surface_distance(c_local);
    let bounding_r = (he[0] * he[0] + he[1] * he[1] + he[2] * he[2]).sqrt() + pad;
    Err((d_center - bounding_r).max(0.0))
}

struct RuntimeNode {
    spec: MachineLinkSpec,
    parent_idx: Option<usize>,
    static_tf: Mat4,
    bvh: Option<TriangleBvh>,
}

struct RuntimePair {
    idx_a: usize,
    idx_b: usize,
    code: String,
    min_clearance_mm: f64,
}

fn default_collision_code(a: NodeRole, b: NodeRole) -> &'static str {
    let has = |r: NodeRole| a == r || b == r;
    if has(NodeRole::TurretNeighborTool) {
        "TURRET_NEIGHBOR_COLLISION"
    } else if has(NodeRole::Tailstock) {
        "TAILSTOCK_COLLISION"
    } else if has(NodeRole::SteadyRest) {
        "STEADY_REST_COLLISION"
    } else if has(NodeRole::SubSpindle) {
        "SUBSPINDLE_COLLISION"
    } else if has(NodeRole::Enclosure) || has(NodeRole::Bed) {
        "ENCLOSURE_COLLISION"
    } else if (has(NodeRole::CradleA) || has(NodeRole::CradleB) || has(NodeRole::RotaryC))
        && has(NodeRole::SpindleHead)
    {
        "CRADLE_HEAD_COLLISION"
    } else if has(NodeRole::SpindleHead) && (has(NodeRole::Table) || has(NodeRole::Fixture)) {
        "HEAD_TABLE_COLLISION"
    } else {
        "MACHINE_NODE_COLLISION"
    }
}

/// Complete hierarchical CNC machine digital twin collision evaluator.
pub struct MachineCollisionTree {
    pub machine_key: String,
    nodes: Vec<RuntimeNode>,
    id_to_idx: HashMap<String, usize>,
    topo_order: Vec<usize>,
    pairs: Vec<RuntimePair>,
}

impl MachineCollisionTree {
    pub fn from_spec(spec: MachineTreeSpec) -> Result<Self, String> {
        let mut id_to_idx = HashMap::with_capacity(spec.nodes.len());
        for (i, n) in spec.nodes.iter().enumerate() {
            if id_to_idx.insert(n.id.clone(), i).is_some() {
                return Err(format!("Duplicate machine node id '{}'", n.id));
            }
        }

        let mut nodes = Vec::with_capacity(spec.nodes.len());
        for n in &spec.nodes {
            let parent_idx = match &n.parent_id {
                Some(pid) => Some(
                    *id_to_idx
                        .get(pid)
                        .ok_or_else(|| format!("Node '{}' references missing parent '{}'", n.id, pid))?,
                ),
                None => None,
            };
            let static_tf = Mat4::from_euler_xyz_translation(n.rotation_deg, n.origin_mm);
            let bvh = if !n.mesh_vertices.is_empty() && !n.mesh_indices.is_empty() {
                Some(TriangleBvh::build(&n.mesh_vertices, &n.mesh_indices))
            } else {
                None
            };
            nodes.push(RuntimeNode {
                spec: n.clone(),
                parent_idx,
                static_tf,
                bvh,
            });
        }

        // Topological sort (parents always evaluated before children) + cycle detection
        let n_len = nodes.len();
        let mut state = vec![0u8; n_len]; // 0=unvisited, 1=visiting, 2=done
        let mut topo_order = Vec::with_capacity(n_len);
        fn dfs(
            u: usize,
            nodes: &[RuntimeNode],
            state: &mut [u8],
            order: &mut Vec<usize>,
        ) -> Result<(), String> {
            if state[u] == 2 {
                return Ok(());
            }
            if state[u] == 1 {
                return Err(format!("Kinematic cycle detected at node '{}'", nodes[u].spec.id));
            }
            state[u] = 1;
            if let Some(p) = nodes[u].parent_idx {
                dfs(p, nodes, state, order)?;
            }
            state[u] = 2;
            order.push(u);
            Ok(())
        }
        for i in 0..n_len {
            dfs(i, &nodes, &mut state, &mut topo_order)?;
        }

        // Build collision pairs (explicit if supplied, otherwise smart non-adjacent pairs)
        let mut pairs = Vec::new();
        if !spec.collision_pairs.is_empty() {
            for pr in &spec.collision_pairs {
                let ia = *id_to_idx
                    .get(&pr.node_a)
                    .ok_or_else(|| format!("Unknown collision pair node '{}'", pr.node_a))?;
                let ib = *id_to_idx
                    .get(&pr.node_b)
                    .ok_or_else(|| format!("Unknown collision pair node '{}'", pr.node_b))?;
                let code = if pr.code.is_empty() {
                    default_collision_code(nodes[ia].spec.role, nodes[ib].spec.role).to_string()
                } else {
                    pr.code.clone()
                };
                pairs.push(RuntimePair {
                    idx_a: ia,
                    idx_b: ib,
                    code,
                    min_clearance_mm: pr.min_clearance_mm.max(0.0),
                });
            }
        } else {
            // Auto-generate meaningful non-adjacent pairs across independent kinematic branches
            for i in 0..n_len {
                if !nodes[i].spec.collidable {
                    continue;
                }
                for j in (i + 1)..n_len {
                    if !nodes[j].spec.collidable {
                        continue;
                    }
                    if nodes[i].parent_idx == Some(j) || nodes[j].parent_idx == Some(i) {
                        continue;
                    }
                    let ra = nodes[i].spec.role;
                    let rb = nodes[j].spec.role;
                    // Skip static-vs-static and tool-vs-workpiece (handled by Dexel/Voxel IPW)
                    if (ra == NodeRole::Bed && rb == NodeRole::Enclosure)
                        || (ra == NodeRole::Enclosure && rb == NodeRole::Bed)
                        || (ra == NodeRole::ActiveTool && rb == NodeRole::Workpiece)
                        || (ra == NodeRole::Workpiece && rb == NodeRole::ActiveTool)
                        || (ra == NodeRole::Fixture && rb == NodeRole::Workpiece)
                        || (ra == NodeRole::Workpiece && rb == NodeRole::Fixture)
                    {
                        continue;
                    }
                    // Only check pairs where at least one node is a moving or active hazard role
                    let is_hazard = |r: NodeRole| {
                        matches!(
                            r,
                            NodeRole::SpindleHead
                                | NodeRole::Turret
                                | NodeRole::TurretNeighborTool
                                | NodeRole::SubSpindle
                                | NodeRole::Tailstock
                                | NodeRole::SteadyRest
                                | NodeRole::CradleA
                                | NodeRole::CradleB
                                | NodeRole::RotaryC
                        )
                    };
                    if !is_hazard(ra) && !is_hazard(rb) {
                        continue;
                    }
                    pairs.push(RuntimePair {
                        idx_a: i,
                        idx_b: j,
                        code: default_collision_code(ra, rb).to_string(),
                        min_clearance_mm: 0.0,
                    });
                }
            }
        }

        Ok(Self {
            machine_key: spec.machine_key,
            nodes,
            id_to_idx,
            topo_order,
            pairs,
        })
    }

    pub fn from_json(spec_json: &str) -> Result<Self, String> {
        let spec: MachineTreeSpec =
            serde_json::from_str(spec_json).map_err(|e| format!("Invalid machine tree JSON: {e}"))?;
        Self::from_spec(spec)
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    pub fn node_ids(&self) -> Vec<String> {
        self.nodes.iter().map(|n| n.spec.id.clone()).collect()
    }

    pub fn add_node_mesh(
        &mut self,
        node_id: &str,
        vertices: &[f32],
        indices: &[u32],
    ) -> Result<(), String> {
        let idx = *self
            .id_to_idx
            .get(node_id)
            .ok_or_else(|| format!("Unknown node id '{node_id}'"))?;
        self.nodes[idx].bvh = Some(TriangleBvh::build(vertices, indices));
        Ok(())
    }

    fn joint_transform(node: &MachineLinkSpec, pose: &MachinePose) -> Mat4 {
        let s = node.joint_scale;
        match node.joint {
            JointKind::Fixed => Mat4::identity(),
            JointKind::LinearX => Mat4::translate(pose.x * s, 0.0, 0.0),
            JointKind::LinearY => Mat4::translate(0.0, pose.y * s, 0.0),
            JointKind::LinearZ => Mat4::translate(0.0, 0.0, pose.z * s),
            JointKind::LinearW => Mat4::translate(0.0, 0.0, pose.w * s),
            JointKind::RotaryA => Mat4::rot_x(pose.a_deg * s),
            JointKind::RotaryB => Mat4::rot_y(pose.b_deg * s),
            JointKind::RotaryC => Mat4::rot_z(pose.c_deg * s),
            JointKind::TurretIndex => {
                let stations = node.turret_stations.max(1) as f64;
                let angle = -(pose.active_station as f64) * (360.0 / stations) * s;
                Mat4::rot_z(angle)
            }
        }
    }

    pub fn compute_world_transforms(&self, pose: &MachinePose) -> Vec<Mat4> {
        let mut world = vec![Mat4::identity(); self.nodes.len()];
        for &idx in &self.topo_order {
            let n = &self.nodes[idx];
            let local = n.static_tf.mul(&Self::joint_transform(&n.spec, pose));
            world[idx] = match n.parent_idx {
                Some(p) => world[p].mul(&local),
                None => local,
            };
        }
        world
    }

    pub fn world_matrices_flat(&self, pose: &MachinePose) -> Vec<f32> {
        let world = self.compute_world_transforms(pose);
        let mut flat = Vec::with_capacity(world.len() * 16);
        for tf in &world {
            flat.extend_from_slice(&tf.to_col_major_f32());
        }
        flat
    }

    pub fn check_pose(&self, pose: &MachinePose, safety_margin_mm: f64) -> MachinePoseCheckReport {
        let world = self.compute_world_transforms(pose);
        let pad_base = safety_margin_mm.max(0.0);

        // Precompute world OBBs per node (cheap, avoids recomputing across pairs)
        let node_obbs: Vec<Vec<WorldObb>> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                n.spec
                    .boxes
                    .iter()
                    .map(|&bx| WorldObb::from_local_box(bx, &world[i], 0.0))
                    .collect()
            })
            .collect();

        let mut collisions = Vec::new();
        let mut min_clearance = f64::INFINITY;

        for pair in &self.pairs {
            let na = &self.nodes[pair.idx_a];
            let nb = &self.nodes[pair.idx_b];

            // Skip turret neighbor tool if it IS the currently active station
            if na.spec.role == NodeRole::TurretNeighborTool
                && na.spec.station_index == Some(pose.active_station)
            {
                continue;
            }
            if nb.spec.role == NodeRole::TurretNeighborTool
                && nb.spec.station_index == Some(pose.active_station)
            {
                continue;
            }

            let margin = pad_base + pair.min_clearance_mm;
            let mut best_hit: Option<(f64, Vec3)> = None;
            let mut pair_sep = f64::INFINITY;

            // 1. OBB vs OBB across all local box primitives
            for obb_a in &node_obbs[pair.idx_a] {
                let a_pad = if margin > 0.0 {
                    WorldObb {
                        center: obb_a.center,
                        axes: obb_a.axes,
                        half: [
                            obb_a.half[0] + margin * 0.5,
                            obb_a.half[1] + margin * 0.5,
                            obb_a.half[2] + margin * 0.5,
                        ],
                        aabb: obb_a.aabb.expanded(margin * 0.5),
                    }
                } else {
                    *obb_a
                };
                for obb_b in &node_obbs[pair.idx_b] {
                    let b_pad = if margin > 0.0 {
                        WorldObb {
                            center: obb_b.center,
                            axes: obb_b.axes,
                            half: [
                                obb_b.half[0] + margin * 0.5,
                                obb_b.half[1] + margin * 0.5,
                                obb_b.half[2] + margin * 0.5,
                            ],
                            aabb: obb_b.aabb.expanded(margin * 0.5),
                        }
                    } else {
                        *obb_b
                    };

                    if !a_pad.aabb.intersects_aabb(b_pad.aabb.min, b_pad.aabb.max) {
                        // Lower-bound separation from world AABBs
                        let dx = (a_pad.aabb.min[0] - b_pad.aabb.max[0])
                            .max(b_pad.aabb.min[0] - a_pad.aabb.max[0])
                            .max(0.0);
                        let dy = (a_pad.aabb.min[1] - b_pad.aabb.max[1])
                            .max(b_pad.aabb.min[1] - a_pad.aabb.max[1])
                            .max(0.0);
                        let dz = (a_pad.aabb.min[2] - b_pad.aabb.max[2])
                            .max(b_pad.aabb.min[2] - a_pad.aabb.max[2])
                            .max(0.0);
                        let d_aabb = (dx * dx + dy * dy + dz * dz).sqrt();
                        if d_aabb < pair_sep {
                            pair_sep = d_aabb;
                        }
                        continue;
                    }

                    match sat_obb_vs_obb(&a_pad, &b_pad) {
                        Ok((pen, cp)) => {
                            if best_hit.is_none_or(|(p, _)| pen > p) {
                                best_hit = Some((pen, cp));
                            }
                        }
                        Err(sep) => {
                            if sep < pair_sep {
                                pair_sep = sep;
                            }
                        }
                    }
                }
            }

            // 2. TriangleBvh vs OBB if either node carries a custom CAD/STEP mesh
            if best_hit.is_none() {
                if let Some(ref bvh_b) = nb.bvh {
                    for &bx_a in &na.spec.boxes {
                        match obb_vs_mesh_bvh(bx_a, &world[pair.idx_a], bvh_b, &world[pair.idx_b], margin) {
                            Ok((pen, cp)) => {
                                if best_hit.is_none_or(|(p, _)| pen > p) {
                                    best_hit = Some((pen, cp));
                                }
                            }
                            Err(sep) => {
                                if sep < pair_sep {
                                    pair_sep = sep;
                                }
                            }
                        }
                    }
                }
                if best_hit.is_none() {
                    if let Some(ref bvh_a) = na.bvh {
                        for &bx_b in &nb.spec.boxes {
                            match obb_vs_mesh_bvh(bx_b, &world[pair.idx_b], bvh_a, &world[pair.idx_a], margin) {
                                Ok((pen, cp)) => {
                                    if best_hit.is_none_or(|(p, _)| pen > p) {
                                        best_hit = Some((pen, cp));
                                    }
                                }
                                Err(sep) => {
                                    if sep < pair_sep {
                                        pair_sep = sep;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some((pen, cp)) = best_hit {
                if -pen < min_clearance {
                    min_clearance = -pen;
                }
                collisions.push(MachineTreeCollisionEvent {
                    severity: "error".into(),
                    code: pair.code.clone(),
                    node_a: na.spec.id.clone(),
                    node_b: nb.spec.id.clone(),
                    role_a: na.spec.role,
                    role_b: nb.spec.role,
                    penetration_mm: (pen * 100.0).round() / 100.0,
                    contact_point: [
                        (cp[0] * 100.0).round() / 100.0,
                        (cp[1] * 100.0).round() / 100.0,
                        (cp[2] * 100.0).round() / 100.0,
                    ],
                    operation_id: pose.op_id.clone(),
                    frame_index: pose.frame_index,
                    message: format!(
                        "Machine kinematic collision [{}]: '{}' collided with '{}' (penetration {:.2} mm)",
                        pair.code, na.spec.id, nb.spec.id, pen
                    ),
                });
            } else if pair_sep < min_clearance {
                min_clearance = pair_sep;
            }
        }

        if !min_clearance.is_finite() {
            min_clearance = 9999.0;
        }

        MachinePoseCheckReport {
            collision_free: collisions.is_empty(),
            min_clearance_mm: (min_clearance * 100.0).round() / 100.0,
            collisions,
        }
    }

    /// Estimate adaptive continuous-sweep linear step (<= 0.5 * active tool radius) from tree geometry.
    fn adaptive_linear_step_mm(&self) -> f64 {
        let mut min_r = f64::INFINITY;
        for node in &self.nodes {
            if node.spec.role == NodeRole::ActiveTool {
                for bx in &node.spec.boxes {
                    let he = bx.half_extents();
                    let r = he[0].min(he[1]);
                    if r > 1e-4 && r < min_r {
                        min_r = r;
                    }
                }
            }
        }
        if min_r.is_finite() {
            (min_r * 0.5).clamp(0.25, 2.5)
        } else {
            1.5
        }
    }

    /// Evaluate a full trajectory of poses in one native Rust call with continuous swept
    /// sub-sampling (<= 0.5*R linear, <= 3 deg rotary) between consecutive frames so obstacles
    /// between adjacent waypoints are never skipped. Deduplicates by (op_id, code, node_a, node_b).
    pub fn check_trajectory_batch(
        &self,
        poses: &[MachinePose],
        safety_margin_mm: f64,
    ) -> MachinePoseCheckReport {
        let mut all_collisions = Vec::new();
        let mut seen: HashSet<(String, String, String, String)> = HashSet::new();
        let mut global_min_clearance = f64::INFINITY;
        let lin_step = self.adaptive_linear_step_mm();
        let ang_step = 3.0_f64;

        let mut record_pose = |pose: &MachinePose| {
            let rep = self.check_pose(pose, safety_margin_mm);
            if rep.min_clearance_mm < global_min_clearance {
                global_min_clearance = rep.min_clearance_mm;
            }
            for ev in rep.collisions {
                let key = (
                    ev.operation_id.clone(),
                    ev.code.clone(),
                    ev.node_a.clone(),
                    ev.node_b.clone(),
                );
                if seen.insert(key) {
                    all_collisions.push(ev);
                }
            }
        };

        for (idx, pose) in poses.iter().enumerate() {
            if idx > 0 {
                let prev = &poses[idx - 1];
                if prev.active_station == pose.active_station && prev.op_id == pose.op_id {
                    let dx = pose.x - prev.x;
                    let dy = pose.y - prev.y;
                    let dz = pose.z - prev.z;
                    let dw = pose.w - prev.w;
                    let dist = (dx * dx + dy * dy + dz * dz + dw * dw).sqrt();
                    let da = (pose.a_deg - prev.a_deg).abs();
                    let db = (pose.b_deg - prev.b_deg).abs();
                    let dc = (pose.c_deg - prev.c_deg).abs();
                    let max_ang = da.max(db).max(dc);
                    let n_lin = (dist / lin_step).ceil() as usize;
                    let n_ang = (max_ang / ang_step).ceil() as usize;
                    let n_sub = n_lin.max(n_ang).clamp(1, 2048);
                    for s in 1..n_sub {
                        let t = s as f64 / n_sub as f64;
                        let mid = MachinePose {
                            x: prev.x + t * dx,
                            y: prev.y + t * dy,
                            z: prev.z + t * dz,
                            w: prev.w + t * dw,
                            a_deg: prev.a_deg + t * (pose.a_deg - prev.a_deg),
                            b_deg: prev.b_deg + t * (pose.b_deg - prev.b_deg),
                            c_deg: prev.c_deg + t * (pose.c_deg - prev.c_deg),
                            active_station: pose.active_station,
                            op_id: pose.op_id.clone(),
                            frame_index: pose.frame_index,
                        };
                        record_pose(&mid);
                    }
                }
            }
            record_pose(pose);
        }

        if !global_min_clearance.is_finite() {
            global_min_clearance = 9999.0;
        }

        MachinePoseCheckReport {
            collision_free: all_collisions.is_empty(),
            min_clearance_mm: (global_min_clearance * 100.0).round() / 100.0,
            collisions: all_collisions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_turnmill_tree() -> MachineCollisionTree {
        let spec = MachineTreeSpec {
            machine_key: "test_turnmill".into(),
            nodes: vec![
                MachineLinkSpec {
                    id: "bed".into(),
                    parent_id: None,
                    role: NodeRole::Bed,
                    joint: JointKind::Fixed,
                    origin_mm: [0.0, 0.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    joint_scale: 1.0,
                    turret_stations: 12,
                    station_index: None,
                    boxes: vec![LocalBox {
                        min: [-400.0, -300.0, -250.0],
                        max: [400.0, 300.0, -210.0],
                    }],
                    mesh_vertices: vec![],
                    mesh_indices: vec![],
                    collidable: true,
                    color_hex: "#4a5568".into(),
                },
                MachineLinkSpec {
                    id: "workpiece".into(),
                    parent_id: Some("bed".into()),
                    role: NodeRole::Workpiece,
                    joint: JointKind::RotaryC,
                    origin_mm: [0.0, 0.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    joint_scale: 1.0,
                    turret_stations: 12,
                    station_index: None,
                    boxes: vec![LocalBox {
                        min: [-25.0, -25.0, -60.0],
                        max: [25.0, 25.0, 0.0],
                    }],
                    mesh_vertices: vec![],
                    mesh_indices: vec![],
                    collidable: true,
                    color_hex: "#a0aec0".into(),
                },
                MachineLinkSpec {
                    id: "tailstock".into(),
                    parent_id: Some("bed".into()),
                    role: NodeRole::Tailstock,
                    joint: JointKind::Fixed,
                    origin_mm: [0.0, 0.0, 80.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    joint_scale: 1.0,
                    turret_stations: 12,
                    station_index: None,
                    boxes: vec![LocalBox {
                        min: [-25.0, -25.0, 0.0],
                        max: [25.0, 25.0, 60.0],
                    }],
                    mesh_vertices: vec![],
                    mesh_indices: vec![],
                    collidable: true,
                    color_hex: "#64748b".into(),
                },
                MachineLinkSpec {
                    id: "steady_rest".into(),
                    parent_id: Some("bed".into()),
                    role: NodeRole::SteadyRest,
                    joint: JointKind::Fixed,
                    origin_mm: [0.0, 0.0, -30.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    joint_scale: 1.0,
                    turret_stations: 12,
                    station_index: None,
                    boxes: vec![LocalBox {
                        min: [32.0, -18.0, -8.0],
                        max: [70.0, 18.0, 8.0],
                    }],
                    mesh_vertices: vec![],
                    mesh_indices: vec![],
                    collidable: true,
                    color_hex: "#475569".into(),
                },
                MachineLinkSpec {
                    id: "subspindle".into(),
                    parent_id: Some("bed".into()),
                    role: NodeRole::SubSpindle,
                    joint: JointKind::LinearW,
                    origin_mm: [0.0, 0.0, 180.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    joint_scale: 1.0,
                    turret_stations: 12,
                    station_index: None,
                    boxes: vec![LocalBox {
                        min: [-45.0, -45.0, 0.0],
                        max: [45.0, 45.0, 65.0],
                    }],
                    mesh_vertices: vec![],
                    mesh_indices: vec![],
                    collidable: true,
                    color_hex: "#334155".into(),
                },
                MachineLinkSpec {
                    id: "turret_x".into(),
                    parent_id: Some("bed".into()),
                    role: NodeRole::Custom,
                    joint: JointKind::LinearX,
                    origin_mm: [0.0, 0.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    joint_scale: 1.0,
                    turret_stations: 12,
                    station_index: None,
                    boxes: vec![],
                    mesh_vertices: vec![],
                    mesh_indices: vec![],
                    collidable: false,
                    color_hex: "#334155".into(),
                },
                MachineLinkSpec {
                    id: "turret_body".into(),
                    parent_id: Some("turret_x".into()),
                    role: NodeRole::Turret,
                    joint: JointKind::LinearZ,
                    origin_mm: [95.0, 0.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    joint_scale: 1.0,
                    turret_stations: 12,
                    station_index: None,
                    boxes: vec![LocalBox {
                        min: [-20.0, -35.0, -18.0],
                        max: [20.0, 35.0, 18.0],
                    }],
                    mesh_vertices: vec![],
                    mesh_indices: vec![],
                    collidable: true,
                    color_hex: "#1e293b".into(),
                },
                MachineLinkSpec {
                    id: "turret_neighbor_t2".into(),
                    parent_id: Some("turret_body".into()),
                    role: NodeRole::TurretNeighborTool,
                    joint: JointKind::Fixed,
                    origin_mm: [-20.0, 18.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    joint_scale: 1.0,
                    turret_stations: 12,
                    station_index: Some(2),
                    boxes: vec![LocalBox {
                        min: [-65.0, -6.0, -6.0],
                        max: [0.0, 6.0, 6.0],
                    }],
                    mesh_vertices: vec![],
                    mesh_indices: vec![],
                    collidable: true,
                    color_hex: "#94a3b8".into(),
                },
            ],
            collision_pairs: vec![],
        };
        MachineCollisionTree::from_spec(spec).unwrap()
    }

    #[test]
    fn test_machine_tree_safe_and_all_collision_types() {
        let tree = sample_turnmill_tree();
        assert_eq!(tree.node_count(), 8);
        assert!(tree.pair_count() >= 5);

        // 1. Safe retracted pose: 0 collisions
        let safe = tree.check_pose(
            &MachinePose {
                x: 80.0,
                z: 20.0,
                w: 0.0,
                active_station: 1,
                op_id: "op_safe".into(),
                ..Default::default()
            },
            0.0,
        );
        assert!(safe.collision_free, "Expected safe pose, got: {:?}", safe.collisions);
        assert!(safe.min_clearance_mm > 5.0);

        // 2. Neighbor boring bar on station 2 plunges into workpiece when station 1 feeds close in X!
        let hit_neighbor = tree.check_pose(
            &MachinePose {
                x: 10.0,
                z: -10.0,
                w: 0.0,
                active_station: 1,
                op_id: "op_od".into(),
                ..Default::default()
            },
            0.0,
        );
        assert!(
            hit_neighbor
                .collisions
                .iter()
                .any(|c| c.code == "TURRET_NEIGHBOR_COLLISION"),
            "Expected TURRET_NEIGHBOR_COLLISION, got: {:?}",
            hit_neighbor.collisions
        );

        // 3. When station 2 IS the active station, its neighbor-tool node is skipped cleanly
        let active_t2 = tree.check_pose(
            &MachinePose {
                x: 40.0,
                z: 20.0,
                w: 0.0,
                active_station: 2,
                op_id: "op_t2".into(),
                ..Default::default()
            },
            0.0,
        );
        assert!(active_t2.collision_free);

        // 4. Tailstock collision when turret moves to Z=+95 near centerline
        let hit_tail = tree.check_pose(
            &MachinePose {
                x: -70.0,
                z: 95.0,
                w: 0.0,
                active_station: 1,
                op_id: "op_tail".into(),
                ..Default::default()
            },
            0.0,
        );
        assert!(
            hit_tail.collisions.iter().any(|c| c.code == "TAILSTOCK_COLLISION"),
            "Expected TAILSTOCK_COLLISION, got: {:?}",
            hit_tail.collisions
        );

        // 5. Steady rest collision when turret moves into steady rest at Z=-30, X=-25
        let hit_steady = tree.check_pose(
            &MachinePose {
                x: -35.0,
                z: -30.0,
                w: 0.0,
                active_station: 1,
                op_id: "op_steady".into(),
                ..Default::default()
            },
            0.0,
        );
        assert!(
            hit_steady.collisions.iter().any(|c| c.code == "STEADY_REST_COLLISION"),
            "Expected STEADY_REST_COLLISION, got: {:?}",
            hit_steady.collisions
        );

        // 6. Subspindle advances via W=-200 and collides with workpiece
        let hit_sub = tree.check_pose(
            &MachinePose {
                x: 80.0,
                z: 20.0,
                w: -200.0,
                active_station: 1,
                op_id: "op_sub".into(),
                ..Default::default()
            },
            0.0,
        );
        assert!(
            hit_sub.collisions.iter().any(|c| c.code == "SUBSPINDLE_COLLISION"),
            "Expected SUBSPINDLE_COLLISION, got: {:?}",
            hit_sub.collisions
        );

        // 7. World matrices flat output has 16 * node_count floats
        let mats = tree.world_matrices_flat(&MachinePose::default());
        assert_eq!(mats.len(), tree.node_count() * 16);
    }
}
