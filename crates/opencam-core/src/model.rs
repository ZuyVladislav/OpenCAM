//! Core domain models for OpenCAM v2.0 Pure Rust CAM kernel.

use opencam_sim::HsmEngagementProfile;
use serde::{Deserialize, Serialize};

/// Supported industrial CNC controllers (9 built-in postprocessors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControllerKind {
    Fanuc,
    Haas,
    Sinumerik,
    Heidenhain,
    Mazak,
    Okuma,
    Syntec,
    Brother,
    #[serde(alias = "balt_system", alias = "nc210", alias = "nc310")]
    Baltsystem,
}

impl ControllerKind {
    pub const ALL: [ControllerKind; 9] = [
        ControllerKind::Fanuc,
        ControllerKind::Haas,
        ControllerKind::Sinumerik,
        ControllerKind::Heidenhain,
        ControllerKind::Mazak,
        ControllerKind::Okuma,
        ControllerKind::Syntec,
        ControllerKind::Brother,
        ControllerKind::Baltsystem,
    ];

    pub fn key(self) -> &'static str {
        match self {
            Self::Fanuc => "fanuc",
            Self::Haas => "haas",
            Self::Sinumerik => "sinumerik",
            Self::Heidenhain => "heidenhain",
            Self::Mazak => "mazak",
            Self::Okuma => "okuma",
            Self::Syntec => "syntec",
            Self::Brother => "brother",
            Self::Baltsystem => "baltsystem",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Fanuc => "Fanuc 0i-MF / 0i-TF / 31i-B",
            Self::Haas => "Haas NGC (VF / UMC / ST)",
            Self::Sinumerik => "Siemens Sinumerik 840D sl",
            Self::Heidenhain => "Heidenhain TNC 640 / iTNC 530",
            Self::Mazak => "Mazak SmoothX / Integrex (EIA/ISO)",
            Self::Okuma => "Okuma OSP-P300 (M / L / MULTUS)",
            Self::Syntec => "Syntec 22MA / 22TA",
            Self::Brother => "Brother Speedio (CNC-C00/D00)",
            Self::Baltsystem => "Balt-System NC-210 / NC-310",
        }
    }

    pub fn file_extension(self) -> &'static str {
        match self {
            Self::Fanuc | Self::Haas | Self::Syntec | Self::Brother | Self::Baltsystem => ".nc",
            Self::Sinumerik => ".mpf",
            Self::Heidenhain => ".h",
            Self::Mazak => ".eia",
            Self::Okuma => ".min",
        }
    }

    pub fn parse_loose(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fanuc" | "fanuc_0i" | "fanuc_31i" => Ok(Self::Fanuc),
            "haas" | "haas_ngc" => Ok(Self::Haas),
            "sinumerik" | "siemens" | "840d" | "sinumerik_840d" => Ok(Self::Sinumerik),
            "heidenhain" | "tnc" | "tnc640" | "itnc530" => Ok(Self::Heidenhain),
            "mazak" | "smoothx" | "integrex" => Ok(Self::Mazak),
            "okuma" | "osp" | "osp_p300" => Ok(Self::Okuma),
            "syntec" | "syntec_22ma" | "syntec_22ta" => Ok(Self::Syntec),
            "brother" | "speedio" => Ok(Self::Brother),
            "baltsystem" | "balt_system" | "balt-system" | "nc210" | "nc-210" | "nc310" => {
                Ok(Self::Baltsystem)
            }
            other => Err(format!(
                "Unknown controller '{other}'; supported: fanuc, haas, sinumerik, heidenhain, mazak, okuma, syntec, brother, baltsystem"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControllerInfo {
    pub key: String,
    pub display_name: String,
    pub file_extension: String,
    pub rigid_tap_syntax: String,
    pub rtcp_syntax: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MachineKind {
    #[default]
    #[serde(rename = "mill_3axis", alias = "mill3_axis", alias = "mill_3x")]
    Mill3Axis,
    #[serde(rename = "mill_5axis", alias = "mill5_axis", alias = "mill_5x")]
    Mill5Axis,
    #[serde(rename = "lathe_2axis", alias = "lathe2_axis", alias = "lathe")]
    Lathe2Axis,
    MillTurn,
}

impl MachineKind {
    pub fn is_mill(self) -> bool {
        matches!(self, Self::Mill3Axis | Self::Mill5Axis)
    }

    pub fn is_turning(self) -> bool {
        matches!(self, Self::Lathe2Axis | Self::MillTurn)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FiveAxisKinematics {
    #[default]
    #[serde(rename = "trunnion_ac", alias = "trunnion_a_c")]
    TrunnionAC,
    #[serde(rename = "head_table_bc", alias = "head_table_b_c")]
    HeadTableBC,
    #[serde(rename = "table_table_bc", alias = "table_table_b_c")]
    TableTableBC,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisLimits {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    pub a_min_deg: f64,
    pub a_max_deg: f64,
    pub b_min_deg: f64,
    pub b_max_deg: f64,
    pub c_min_deg: f64,
    pub c_max_deg: f64,
}

impl Default for AxisLimits {
    fn default() -> Self {
        Self {
            x_min: -500.0,
            x_max: 500.0,
            y_min: -400.0,
            y_max: 400.0,
            z_min: -400.0,
            z_max: 300.0,
            a_min_deg: -110.0,
            a_max_deg: 110.0,
            b_min_deg: -110.0,
            b_max_deg: 110.0,
            c_min_deg: -360.0,
            c_max_deg: 360.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineConfig {
    #[serde(default)]
    pub kind: MachineKind,
    #[serde(default)]
    pub kinematics: FiveAxisKinematics,
    #[serde(default)]
    pub diameter_programming: bool,
    #[serde(default = "default_max_rpm")]
    pub max_rpm: u32,
    #[serde(default = "default_chuck_z")]
    pub chuck_z_face: f64,
    #[serde(default)]
    pub axis_limits: AxisLimits,
    /// Optional serialized `opencam_sim::MachineTreeSpec` JSON for full digital-twin collision check.
    #[serde(default)]
    pub machine_tree_spec_json: Option<String>,
}

fn default_max_rpm() -> u32 {
    12000
}
fn default_chuck_z() -> f64 {
    -60.0
}

impl Default for MachineConfig {
    fn default() -> Self {
        Self {
            kind: MachineKind::Mill3Axis,
            kinematics: FiveAxisKinematics::TrunnionAC,
            diameter_programming: false,
            max_rpm: default_max_rpm(),
            chuck_z_face: default_chuck_z(),
            axis_limits: AxisLimits::default(),
            machine_tree_spec_json: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolType {
    #[default]
    FlatEndmill,
    BallEndmill,
    BullnoseEndmill,
    FaceMill,
    Drill,
    Tap,
    TurningOd,
    BoringBar,
    GrooveParting,
    Threading,
}

impl ToolType {
    pub fn is_ball(self) -> bool {
        matches!(self, Self::BallEndmill)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    #[serde(default = "default_tool_num")]
    pub number: u32,
    #[serde(default = "default_tool_num")]
    pub offset: u32,
    #[serde(default)]
    pub tool_type: ToolType,
    #[serde(default = "default_tool_diam")]
    pub diameter: f64,
    #[serde(default)]
    pub corner_radius: f64,
    #[serde(default = "default_flute_len")]
    pub flute_length: f64,
    #[serde(default)]
    pub shank_diameter: Option<f64>,
    #[serde(default)]
    pub overhang: Option<f64>,
    #[serde(default)]
    pub holder_radius: f64,
    #[serde(default)]
    pub holder_length: f64,
    #[serde(default = "default_flutes")]
    pub flutes: u32,
    #[serde(default)]
    pub pitch: f64,
    #[serde(default = "default_true")]
    pub right_hand: bool,
    #[serde(default = "default_tool_name")]
    pub name: String,
}

fn default_tool_num() -> u32 {
    1
}
fn default_tool_diam() -> f64 {
    10.0
}
fn default_flute_len() -> f64 {
    25.0
}
fn default_flutes() -> u32 {
    4
}
fn default_true() -> bool {
    true
}
fn default_tool_name() -> String {
    "T01 Endmill D10".to_string()
}

impl Default for ToolSpec {
    fn default() -> Self {
        Self {
            number: 1,
            offset: 1,
            tool_type: ToolType::FlatEndmill,
            diameter: 10.0,
            corner_radius: 0.0,
            flute_length: 25.0,
            shank_diameter: None,
            overhang: None,
            holder_radius: 0.0,
            holder_length: 0.0,
            flutes: 4,
            pitch: 0.0,
            right_hand: true,
            name: default_tool_name(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum StockSpec {
    Box {
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        z_min: f64,
        z_max: f64,
    },
    Cylinder {
        z_min: f64,
        z_max: f64,
        outer_radius: f64,
        #[serde(default)]
        inner_radius: f64,
    },
    HexBar {
        z_min: f64,
        z_max: f64,
        apothem: f64,
        #[serde(default)]
        phase_deg: f64,
    },
}

impl Default for StockSpec {
    fn default() -> Self {
        Self::Box {
            x_min: -50.0,
            x_max: 50.0,
            y_min: -50.0,
            y_max: 50.0,
            z_min: -20.0,
            z_max: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriMesh {
    pub vertices: Vec<f32>,
    pub indices: Vec<u32>,
}

impl TriMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.len() < 9 || self.indices.len() < 3
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProfileSide {
    #[default]
    Outside,
    Inside,
    OnLine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CutterComp {
    #[default]
    None,
    LeftG41,
    RightG42,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PocketMode {
    #[default]
    Concentric,
    Trochoidal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EntryMode {
    #[default]
    Helix,
    Ramp,
    Plunge,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FiveAxisPoint {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    /// Unit tool axis vector `(i, j, k)` pointing from tip toward spindle.
    pub i: f64,
    pub j: f64,
    pub k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NestPartSpec {
    pub name: String,
    pub contour: Vec<[f64; 2]>,
    #[serde(default = "default_qty")]
    pub quantity: usize,
}

fn default_qty() -> usize {
    1
}

/// High-level CAM strategy request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum StrategyRequest {
    Face {
        z_top: f64,
        z_bottom: f64,
        #[serde(default = "default_stepover")]
        stepover: f64,
        #[serde(default = "default_doc")]
        doc: f64,
        #[serde(default = "default_feed")]
        feed: f64,
        #[serde(default = "default_rpm")]
        rpm: u32,
        #[serde(default = "default_clearance")]
        clearance_z: f64,
        #[serde(default = "default_face_margin")]
        stock_margin: f64,
    },
    Profile {
        contour: Vec<[f64; 2]>,
        z_top: f64,
        z_bottom: f64,
        #[serde(default = "default_doc")]
        doc: f64,
        #[serde(default)]
        side: ProfileSide,
        #[serde(default)]
        compensation: CutterComp,
        #[serde(default = "default_lead_r")]
        lead_in_radius: f64,
        #[serde(default = "default_feed")]
        feed: f64,
        #[serde(default = "default_plunge")]
        plunge_feed: f64,
        #[serde(default = "default_rpm")]
        rpm: u32,
        #[serde(default = "default_clearance")]
        clearance_z: f64,
        #[serde(default)]
        finish_allowance: f64,
    },
    Pocket {
        contour: Vec<[f64; 2]>,
        #[serde(default)]
        islands: Vec<Vec<[f64; 2]>>,
        z_top: f64,
        z_bottom: f64,
        #[serde(default = "default_doc")]
        doc: f64,
        #[serde(default = "default_stepover")]
        stepover: f64,
        #[serde(default)]
        mode: PocketMode,
        #[serde(default)]
        entry: EntryMode,
        #[serde(default = "default_true")]
        adaptive_hsm: bool,
        #[serde(default = "default_eng_deg")]
        target_engagement_deg: f64,
        #[serde(default = "default_feed")]
        feed: f64,
        #[serde(default = "default_plunge")]
        plunge_feed: f64,
        #[serde(default = "default_rpm")]
        rpm: u32,
        #[serde(default = "default_clearance")]
        clearance_z: f64,
    },
    Drill {
        holes: Vec<[f64; 2]>,
        z_top: f64,
        z_bottom: f64,
        #[serde(default = "default_r_plane")]
        r_plane: f64,
        #[serde(default)]
        peck_q: Option<f64>,
        #[serde(default = "default_plunge")]
        feed: f64,
        #[serde(default = "default_drill_rpm")]
        rpm: u32,
        #[serde(default = "default_clearance")]
        clearance_z: f64,
    },
    Tap {
        holes: Vec<[f64; 2]>,
        z_top: f64,
        z_bottom: f64,
        #[serde(default = "default_r_plane")]
        r_plane: f64,
        pitch: f64,
        #[serde(default = "default_tap_rpm")]
        rpm: u32,
        #[serde(default = "default_true")]
        right_hand: bool,
        #[serde(default = "default_clearance")]
        clearance_z: f64,
    },
    #[serde(rename = "raster_3d", alias = "raster3_d", alias = "raster3d")]
    Raster3D {
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        z_min: f64,
        #[serde(default = "default_3d_stepover")]
        stepover: f64,
        #[serde(default = "default_3d_sample")]
        sample_step: f64,
        #[serde(default = "default_feed")]
        feed: f64,
        #[serde(default = "default_rpm")]
        rpm: u32,
        #[serde(default = "default_clearance")]
        clearance_z: f64,
        #[serde(default)]
        allowance: f64,
    },
    #[serde(rename = "waterline_3d", alias = "waterline3_d", alias = "waterline3d")]
    Waterline3D {
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        z_top: f64,
        z_bottom: f64,
        #[serde(default = "default_doc")]
        z_step: f64,
        #[serde(default = "default_3d_sample")]
        grid_step: f64,
        #[serde(default = "default_feed")]
        feed: f64,
        #[serde(default = "default_rpm")]
        rpm: u32,
        #[serde(default = "default_clearance")]
        clearance_z: f64,
        #[serde(default)]
        allowance: f64,
    },
    TurnRough {
        /// Turning profile as `[(radius_mm, z_mm), ...]` sorted from front (+Z) to back (-Z).
        profile_rz: Vec<[f64; 2]>,
        stock_radius: f64,
        z_start: f64,
        #[serde(default = "default_doc")]
        doc: f64,
        #[serde(default = "default_retract_r")]
        retract: f64,
        #[serde(default = "default_allow_x")]
        allowance_x: f64,
        #[serde(default = "default_allow_z")]
        allowance_z: f64,
        #[serde(default = "default_turn_feed")]
        feed: f64,
        #[serde(default = "default_css")]
        css_m_min: f64,
        #[serde(default = "default_turn_max_rpm")]
        max_rpm: u32,
        #[serde(default = "default_turn_clear_x")]
        clearance_x: f64,
        #[serde(default = "default_turn_clear_z")]
        clearance_z: f64,
    },
    TurnFinish {
        profile_rz: Vec<[f64; 2]>,
        #[serde(default = "default_turn_finish_feed")]
        feed: f64,
        #[serde(default = "default_css")]
        css_m_min: f64,
        #[serde(default = "default_turn_max_rpm")]
        max_rpm: u32,
        #[serde(default = "default_turn_clear_x")]
        clearance_x: f64,
        #[serde(default = "default_turn_clear_z")]
        clearance_z: f64,
    },
    TurnGroove {
        z_start: f64,
        z_end: f64,
        outer_radius: f64,
        inner_radius: f64,
        #[serde(default = "default_groove_w")]
        groove_width: f64,
        #[serde(default = "default_retract_r")]
        peck: f64,
        #[serde(default = "default_turn_finish_feed")]
        feed: f64,
        #[serde(default = "default_drill_rpm")]
        rpm: u32,
        #[serde(default)]
        is_parting: bool,
        #[serde(default = "default_turn_clear_x")]
        clearance_x: f64,
        #[serde(default = "default_turn_clear_z")]
        clearance_z: f64,
    },
    TurnThread {
        z_start: f64,
        z_end: f64,
        major_radius: f64,
        pitch: f64,
        #[serde(default)]
        depth: Option<f64>,
        #[serde(default = "default_thread_passes")]
        passes: u32,
        #[serde(default = "default_spring_passes")]
        spring_passes: u32,
        #[serde(default = "default_drill_rpm")]
        rpm: u32,
        #[serde(default)]
        internal: bool,
        #[serde(default = "default_turn_clear_x")]
        clearance_x: f64,
        #[serde(default = "default_turn_clear_z")]
        clearance_z: f64,
    },
    TurnBoring {
        bore_profile_rz: Vec<[f64; 2]>,
        min_bore_diameter: f64,
        bore_depth: f64,
        z_start: f64,
        #[serde(default = "default_retract_r")]
        doc: f64,
        #[serde(default = "default_allow_x")]
        allowance_x: f64,
        #[serde(default = "default_allow_z")]
        allowance_z: f64,
        #[serde(default = "default_turn_finish_feed")]
        feed: f64,
        #[serde(default = "default_drill_rpm")]
        rpm: u32,
        #[serde(default = "default_boring_clearance")]
        min_radial_clearance: f64,
        #[serde(default = "default_max_ld")]
        max_ld_ratio: f64,
        #[serde(default = "default_retract_r")]
        retract_radial: f64,
        #[serde(default = "default_turn_clear_z")]
        clearance_z: f64,
    },
    FiveAxisSwarf {
        points: Vec<FiveAxisPoint>,
        #[serde(default = "default_true")]
        rtcp: bool,
        #[serde(default = "default_clearance")]
        retract_clearance_z: f64,
        #[serde(default = "default_max_rot_step")]
        max_rotary_step_deg: f64,
        #[serde(default = "default_feed")]
        feed: f64,
        #[serde(default = "default_rpm")]
        rpm: u32,
        #[serde(default)]
        use_inverse_time_g93: bool,
    },
    #[serde(rename = "nest_2d", alias = "nest2_d", alias = "nest2d")]
    Nest2D {
        sheet_width: f64,
        sheet_height: f64,
        parts: Vec<NestPartSpec>,
        #[serde(default = "default_nest_spacing")]
        spacing: f64,
        z_top: f64,
        z_bottom: f64,
        #[serde(default = "default_doc")]
        doc: f64,
        #[serde(default = "default_feed")]
        feed: f64,
        #[serde(default = "default_plunge")]
        plunge_feed: f64,
        #[serde(default = "default_rpm")]
        rpm: u32,
        #[serde(default = "default_clearance")]
        clearance_z: f64,
    },
}

fn default_stepover() -> f64 {
    4.0
}
fn default_doc() -> f64 {
    2.0
}
fn default_feed() -> f64 {
    600.0
}
fn default_plunge() -> f64 {
    180.0
}
fn default_rpm() -> u32 {
    6000
}
fn default_drill_rpm() -> u32 {
    1200
}
fn default_tap_rpm() -> u32 {
    400
}
fn default_clearance() -> f64 {
    25.0
}
fn default_face_margin() -> f64 {
    2.0
}
fn default_lead_r() -> f64 {
    2.5
}
fn default_eng_deg() -> f64 {
    45.0
}
fn default_r_plane() -> f64 {
    3.0
}
fn default_3d_stepover() -> f64 {
    2.0
}
fn default_3d_sample() -> f64 {
    1.5
}
fn default_retract_r() -> f64 {
    1.0
}
fn default_allow_x() -> f64 {
    0.4
}
fn default_allow_z() -> f64 {
    0.15
}
fn default_turn_feed() -> f64 {
    0.25
}
fn default_turn_finish_feed() -> f64 {
    0.12
}
fn default_css() -> f64 {
    180.0
}
fn default_turn_max_rpm() -> u32 {
    2500
}
fn default_turn_clear_x() -> f64 {
    40.0
}
fn default_turn_clear_z() -> f64 {
    5.0
}
fn default_groove_w() -> f64 {
    3.0
}
fn default_thread_passes() -> u32 {
    6
}
fn default_spring_passes() -> u32 {
    2
}
fn default_boring_clearance() -> f64 {
    0.75
}
fn default_max_ld() -> f64 {
    5.0
}
fn default_max_rot_step() -> f64 {
    30.0
}
fn default_nest_spacing() -> f64 {
    4.0
}

/// Low-level cutter location (CLData) block emitted by strategies and consumed by postprocessors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClBlock {
    pub motion: ClMotion,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub z: Option<f64>,
    pub a: Option<f64>,
    pub b: Option<f64>,
    pub c: Option<f64>,
    pub i: Option<f64>,
    pub j: Option<f64>,
    pub k: Option<f64>,
    pub r: Option<f64>,
    pub tool_axis: Option<[f64; 3]>,
    pub feed: Option<f64>,
    pub feed_mode: Option<String>,
    pub spindle_rpm: Option<f64>,
    pub spindle_css: bool,
    pub max_rpm: Option<u32>,
    pub spindle_cw: bool,
    pub tool_number: Option<u32>,
    pub tool_offset: Option<u32>,
    pub coolant_on: Option<bool>,
    pub comment: Option<String>,
    pub wcs_code: Option<String>,
    pub drill_data: Option<DrillCycleData>,
    pub tap_data: Option<TapCycleData>,
    pub rough_turn_data: Option<RoughTurnCycleData>,
    pub thread_data: Option<ThreadCycleData>,
}

impl ClBlock {
    pub fn empty(motion: ClMotion) -> Self {
        Self {
            motion,
            x: None,
            y: None,
            z: None,
            a: None,
            b: None,
            c: None,
            i: None,
            j: None,
            k: None,
            r: None,
            tool_axis: None,
            feed: None,
            feed_mode: None,
            spindle_rpm: None,
            spindle_css: false,
            max_rpm: None,
            spindle_cw: true,
            tool_number: None,
            tool_offset: None,
            coolant_on: None,
            comment: None,
            wcs_code: None,
            drill_data: None,
            tap_data: None,
            rough_turn_data: None,
            thread_data: None,
        }
    }

    pub fn comment(text: impl Into<String>) -> Self {
        let mut b = Self::empty(ClMotion::Comment);
        b.comment = Some(text.into());
        b
    }

    pub fn rapid(x: Option<f64>, y: Option<f64>, z: Option<f64>) -> Self {
        let mut b = Self::empty(ClMotion::Rapid);
        b.x = x;
        b.y = y;
        b.z = z;
        b
    }

    pub fn linear(x: Option<f64>, y: Option<f64>, z: Option<f64>, feed: Option<f64>) -> Self {
        let mut b = Self::empty(ClMotion::Linear);
        b.x = x;
        b.y = y;
        b.z = z;
        b.feed = feed;
        b
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClMotion {
    Comment,
    WorkOffset,
    ToolChange,
    SpindleOn,
    SpindleStop,
    Coolant,
    Rapid,
    Linear,
    ArcCw,
    ArcCcw,
    DrillCycle,
    TapCycle,
    RoughTurnCycle,
    ThreadCycle,
    CompOnLeft,
    CompOnRight,
    CompOff,
    RtcpOn,
    RtcpOff,
    TiltedPlaneOn,
    TiltedPlaneOff,
    HsmOn,
    HsmOff,
    FeedMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrillCycleData {
    pub z_bottom: f64,
    pub r_plane: f64,
    pub peck_q: Option<f64>,
    pub feed: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TapCycleData {
    pub z_bottom: f64,
    pub r_plane: f64,
    pub pitch: f64,
    pub rpm: u32,
    pub right_hand: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoughTurnCycleData {
    pub profile_rz: Vec<[f64; 2]>,
    pub depth_of_cut: f64,
    pub retract: f64,
    pub allowance_x: f64,
    pub allowance_z: f64,
    pub feed: f64,
    pub is_type2: bool,
    pub pocket_count: usize,
    pub is_internal: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadCycleData {
    pub z_start: f64,
    pub z_end: f64,
    pub target_radius: f64,
    pub pitch: f64,
    pub thread_depth: f64,
    pub passes: u32,
    pub spring_passes: u32,
    pub internal: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClOperation {
    pub id: String,
    pub name: String,
    pub tool: ToolSpec,
    pub blocks: Vec<ClBlock>,
    pub warnings: Vec<String>,
    pub fail_reasons: Vec<String>,
    pub hsm_profile: Option<HsmEngagementProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClProgram {
    pub program_number: u32,
    pub setup_name: String,
    pub wcs_code: String,
    pub operations: Vec<ClOperation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostOptions {
    #[serde(default = "default_wcs")]
    pub wcs_code: String,
    #[serde(default = "default_prog_num")]
    pub program_number: u32,
    #[serde(default = "default_setup_name")]
    pub setup_name: String,
    #[serde(default = "default_chord_tol")]
    pub arc_chord_tol_mm: f64,
    #[serde(default)]
    pub use_line_numbers: bool,
    #[serde(default = "default_line_start")]
    pub line_number_start: u32,
    #[serde(default = "default_line_step")]
    pub line_number_step: u32,
    #[serde(default)]
    pub custom_header_lines: Vec<String>,
    #[serde(default)]
    pub custom_footer_lines: Vec<String>,
    /// For Heidenhain RTCP: emit M128/M129 (default true) vs FUNCTION TCPM.
    #[serde(default = "default_true")]
    pub heidenhain_use_m128: bool,
}

fn default_wcs() -> String {
    "G54".to_string()
}
fn default_prog_num() -> u32 {
    1001
}
fn default_setup_name() -> String {
    "OPENCAM_V2_SETUP".to_string()
}
fn default_chord_tol() -> f64 {
    0.002
}
fn default_line_start() -> u32 {
    10
}
fn default_line_step() -> u32 {
    10
}

impl Default for PostOptions {
    fn default() -> Self {
        Self {
            wcs_code: default_wcs(),
            program_number: default_prog_num(),
            setup_name: default_setup_name(),
            arc_chord_tol_mm: default_chord_tol(),
            use_line_numbers: false,
            line_number_start: 10,
            line_number_step: 10,
            custom_header_lines: Vec::new(),
            custom_footer_lines: Vec::new(),
            heidenhain_use_m128: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReleaseGateStatus {
    Pass,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseGateReport {
    pub status: ReleaseGateStatus,
    pub syntax_valid: bool,
    pub syntax_errors: Vec<String>,
    pub motion_blocks: usize,
    pub first_block_checked: bool,
    pub bvh_gouge_count: usize,
    pub bvh_max_gouge_mm: f64,
    pub stock_collisions: Vec<String>,
    pub machine_collisions: Vec<String>,
    pub removed_volume_mm3: f64,
    pub removal_percent: f64,
    pub fail_reasons: Vec<String>,
    pub warnings: Vec<String>,
}

/// Unified request for planning, postprocessing, and mandatory fail-closed ReleaseGate verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanAndPostRequest {
    pub controller: String,
    #[serde(default)]
    pub machine: MachineConfig,
    #[serde(default)]
    pub tool: ToolSpec,
    #[serde(default)]
    pub stock: StockSpec,
    /// Optional 3D target part mesh for 3D DropCutter and TriangleBvh gouge detection.
    #[serde(default)]
    pub part_mesh: Option<TriMesh>,
    /// Optional fixture obstacle mesh checked by TriangleBvh.
    #[serde(default)]
    pub fixture_mesh: Option<TriMesh>,
    pub operation: StrategyRequest,
    #[serde(default)]
    pub post_options: PostOptions,
    /// Explicit draft override; when false (default), any ReleaseGate FAIL blanks `gcode = ""`.
    #[serde(default)]
    pub allow_draft: bool,
    /// Optional gouge tolerance in mm for TriangleBvh verification (default 0.02 mm).
    #[serde(default = "default_gouge_tol")]
    pub gouge_tolerance_mm: f64,
    /// Optional target turning OD profile `[(r, z), ...]` for LatheDexelStock part gouge check.
    #[serde(default)]
    pub turning_target_profile_rz: Option<Vec<[f64; 2]>>,
}

fn default_gouge_tol() -> f64 {
    0.02
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanAndPostResponse {
    pub engine: String,
    pub python_required: bool,
    pub controller: String,
    pub release_gate: ReleaseGateStatus,
    pub draft_allowed: bool,
    pub gcode: String,
    pub gate_report: ReleaseGateReport,
    pub hsm_profile: Option<HsmEngagementProfile>,
    pub setup_sheet_json: serde_json::Value,
    pub setup_sheet_html: String,
    pub warnings: Vec<String>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulateGCodeRequest {
    pub gcode: String,
    #[serde(default = "default_ctrl_str")]
    pub controller: String,
    #[serde(default)]
    pub machine: MachineConfig,
    #[serde(default)]
    pub tool: ToolSpec,
    #[serde(default)]
    pub stock: StockSpec,
    #[serde(default)]
    pub part_mesh: Option<TriMesh>,
    #[serde(default)]
    pub fixture_mesh: Option<TriMesh>,
    #[serde(default = "default_gouge_tol")]
    pub gouge_tolerance_mm: f64,
    #[serde(default)]
    pub turning_target_profile_rz: Option<Vec<[f64; 2]>>,
}

fn default_ctrl_str() -> String {
    "fanuc".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulateGCodeResponse {
    pub engine: String,
    pub python_required: bool,
    pub controller: String,
    pub release_gate: ReleaseGateStatus,
    pub gate_report: ReleaseGateReport,
    pub backplot_segments: usize,
    pub bounding_box_min: [f64; 3],
    pub bounding_box_max: [f64; 3],
    pub elapsed_ms: f64,
}
