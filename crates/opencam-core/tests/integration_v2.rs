//! Comprehensive unit & integration test suite for OpenCAM v2.0 Pure Rust (`opencam-core`).

use opencam_core::brep::{
    mesh_box, mesh_hemisphere_boss, parse_obj, parse_stl, BrepLoader, BrepRegistry,
};
use opencam_core::dxf::{extract_closed_contours, parse_dxf, write_dxf_r2010, DxfEntity};
use opencam_core::model::{
    ControllerKind, CutterComp, EntryMode, FiveAxisKinematics, FiveAxisPoint, MachineConfig,
    MachineKind, NestPartSpec, PlanAndPostRequest, PocketMode, PostOptions, ProfileSide,
    ReleaseGateStatus, SimulateGCodeRequest, StockSpec, StrategyRequest, ToolSpec, ToolType,
    TriMesh,
};
use opencam_core::offset2d::{
    generate_concentric_pocket_rings, generate_helical_entry, generate_ramp_entry,
    generate_trochoidal_pocket_paths, nest_parts_2d, offset_polygon, polygons_overlap, signed_area,
    simplify_polygon, OffsetJoin,
};
use opencam_core::posts::validate_post_options;
use opencam_core::strategies::five_axis::{
    check_rotary_limits_and_pole, forward_tool_axis, inverse_rotary_angles, RotaryAngles,
};
use opencam_core::{list_controllers, plan_and_post, simulate_gcode};

fn square(x0: f64, y0: f64, size: f64) -> Vec<[f64; 2]> {
    vec![
        [x0, y0],
        [x0 + size, y0],
        [x0 + size, y0 + size],
        [x0, y0 + size],
    ]
}

#[test]
fn test_offset2d_inset_outset_cleanup_pockets_and_nesting() {
    let sq = square(0.0, 0.0, 100.0);
    let outset = offset_polygon(&sq, 5.0, OffsetJoin::Miter);
    assert_eq!(outset.len(), 1);
    let area_out = signed_area(&outset[0]).abs();
    assert!(
        (area_out - 12100.0).abs() < 25.0,
        "Expected ~12100 mm^2 outset area, got {area_out}"
    );

    let inset = offset_polygon(&sq, -5.0, OffsetJoin::Round);
    assert_eq!(inset.len(), 1);
    let area_in = signed_area(&inset[0]).abs();
    assert!(
        (area_in - 8100.0).abs() < 40.0,
        "Expected ~8100 mm^2 inset area, got {area_in}"
    );

    // Self-intersecting bowtie cleanup
    let bowtie = vec![[0.0, 0.0], [20.0, 20.0], [20.0, 0.0], [0.0, 20.0]];
    let cleaned = simplify_polygon(&bowtie);
    assert!(
        cleaned.len() == 2,
        "Bowtie must split into 2 simple triangles, got {}",
        cleaned.len()
    );

    // Concentric pocket with central island
    let island = square(35.0, 35.0, 30.0);
    let rings = generate_concentric_pocket_rings(&sq, std::slice::from_ref(&island), 4.0, 3.0);
    assert!(rings.len() >= 4, "Expected >=4 concentric rings, got {}", rings.len());

    // Trochoidal pocket
    let tro = generate_trochoidal_pocket_paths(&sq, &[island], 4.0, 2.0);
    assert!(!tro.is_empty(), "Expected non-empty trochoidal paths");

    // Helical and ramp entries
    let helix = generate_helical_entry(50.0, 50.0, 3.0, 0.5, -6.0, 3.0);
    assert!(helix.len() > 24);
    assert!((helix.last().unwrap()[2] - (-6.0)).abs() < 1e-6);

    let ramp = generate_ramp_entry(&sq, 0.5, -5.0, 3.5);
    assert!(ramp.len() >= 2);
    assert!((ramp.last().unwrap()[2] - (-5.0)).abs() < 1e-6);

    // 2D sheet nesting (6 parts with spacing, zero overlaps)
    let parts = vec![
        NestPartSpec {
            name: "PlateA".to_string(),
            contour: square(0.0, 0.0, 40.0),
            quantity: 3,
        },
        NestPartSpec {
            name: "BracketB".to_string(),
            contour: vec![[0.0, 0.0], [50.0, 0.0], [50.0, 25.0], [0.0, 25.0]],
            quantity: 3,
        },
    ];
    let layout = nest_parts_2d(200.0, 150.0, &parts, 4.0);
    assert_eq!(layout.placements.len(), 6, "All 6 parts must fit on 200x150 sheet");
    assert!(layout.unplaced_parts.is_empty());
    assert!(layout.utilization_percent > 20.0);
    for i in 0..layout.placements.len() {
        for j in (i + 1)..layout.placements.len() {
            assert!(
                !polygons_overlap(
                    &layout.placements[i].placed_contour,
                    &layout.placements[j].placed_contour
                ),
                "Nested parts {i} and {j} must not overlap"
            );
        }
    }
}

#[test]
fn test_brep_loader_trait_and_stl_obj_json_loaders() {
    struct MockOpenBrepStepLoader;
    impl BrepLoader for MockOpenBrepStepLoader {
        fn loader_name(&self) -> &'static str {
            "openbrep_step"
        }
        fn supports_extension(&self, ext: &str) -> bool {
            ext.eq_ignore_ascii_case("step") || ext.eq_ignore_ascii_case("stp")
        }
        fn load_mesh(&self, _bytes: &[u8], _deflection: f64) -> Result<TriMesh, String> {
            Ok(mesh_box(-10.0, 10.0, -10.0, 10.0, -5.0, 0.0))
        }
    }

    let mut reg = BrepRegistry::new_with_builtins();
    reg.register(Box::new(MockOpenBrepStepLoader));
    let step_mesh = reg.load_by_extension("step", b"ISO-10303-21;", 0.02).unwrap();
    assert_eq!(step_mesh.triangle_count(), 12);

    // ASCII STL
    let ascii_stl = "\
solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 10 0 0
      vertex 0 10 0
    endloop
  endfacet
endsolid tri";
    let m_ascii = parse_stl(ascii_stl.as_bytes()).unwrap();
    assert_eq!(m_ascii.triangle_count(), 1);

    // Binary STL (1 triangle = 84 + 50 bytes)
    let mut bin = vec![0u8; 84 + 50];
    bin[80..84].copy_from_slice(&1u32.to_le_bytes());
    let coords: [f32; 9] = [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0, 0.0];
    for (i, v) in coords.iter().enumerate() {
        let off = 84 + 12 + i * 4;
        bin[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    let m_bin = parse_stl(&bin).unwrap();
    assert_eq!(m_bin.triangle_count(), 1);

    // OBJ with quad fan triangulation
    let obj = "v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\nf 1 2 3 4\n";
    let m_obj = parse_obj(obj).unwrap();
    assert_eq!(m_obj.triangle_count(), 2);

    // JSON mesh
    let json_bytes = serde_json::to_vec(&m_obj).unwrap();
    let m_json = reg.load_by_extension("json", &json_bytes, 0.01).unwrap();
    assert_eq!(m_json.triangle_count(), 2);
}

#[test]
fn test_all_9_controllers_tapping_and_milling_pass_release_gate() {
    let controllers = list_controllers();
    assert_eq!(controllers.len(), 9);

    for ctrl in ControllerKind::ALL {
        let req = PlanAndPostRequest {
            controller: ctrl.key().to_string(),
            machine: MachineConfig::default(),
            tool: ToolSpec {
                number: 3,
                offset: 3,
                tool_type: ToolType::Tap,
                diameter: 8.0,
                flute_length: 25.0,
                pitch: 1.25,
                name: "M8x1.25 Tap".to_string(),
                ..Default::default()
            },
            stock: StockSpec::Box {
                x_min: -50.0,
                x_max: 50.0,
                y_min: -50.0,
                y_max: 50.0,
                z_min: -25.0,
                z_max: 0.0,
            },
            part_mesh: None,
            fixture_mesh: None,
            operation: StrategyRequest::Tap {
                holes: vec![[15.0, 10.0], [-15.0, 10.0]],
                z_top: 0.0,
                z_bottom: -14.0,
                r_plane: 3.0,
                pitch: 1.25,
                rpm: 400,
                right_hand: true,
                clearance_z: 25.0,
            },
            post_options: PostOptions::default(),
            allow_draft: false,
            gouge_tolerance_mm: 0.02,
            turning_target_profile_rz: None,
        };
        let resp = plan_and_post(&req).unwrap();
        assert_eq!(
            resp.release_gate,
            ReleaseGateStatus::Pass,
            "Controller {} tapping failed gate: {:?}",
            ctrl.key(),
            resp.gate_report.fail_reasons
        );
        assert!(!resp.gcode.is_empty());
        assert!(!resp.python_required);
        assert!(resp.setup_sheet_html.contains("GOST"));

        // Verify dialect-specific rigid tapping signatures
        match ctrl {
            ControllerKind::Fanuc | ControllerKind::Mazak | ControllerKind::Okuma | ControllerKind::Syntec => {
                assert!(resp.gcode.contains("M29 S400"), "{} missing M29 S400", ctrl.key());
                assert!(resp.gcode.contains("G84") && resp.gcode.contains("F500."), "{} missing G84 F500.", ctrl.key());
            }
            ControllerKind::Haas => {
                assert!(resp.gcode.contains("S400 M03"));
                assert!(resp.gcode.contains("G84") && resp.gcode.contains("F500."));
            }
            ControllerKind::Sinumerik => {
                assert!(resp.gcode.contains("CYCLE84(") && resp.gcode.contains("1.25,0,400,400"));
            }
            ControllerKind::Heidenhain => {
                assert!(resp.gcode.contains("TOOL CALL") && resp.gcode.contains("CYCL DEF 207"));
            }
            ControllerKind::Brother => {
                assert!(resp.gcode.contains("G77") && resp.gcode.contains("I1.25") && resp.gcode.contains("S400"));
            }
            ControllerKind::Baltsystem => {
                assert!(resp.gcode.contains("G97 S400 M03") && resp.gcode.contains("G84") && resp.gcode.contains("F500."));
            }
        }
    }
}

#[test]
fn test_3d_raster_and_waterline_dropcutter_and_hsm_pocket() {
    let dome = mesh_hemisphere_boss(40.0, -10.0, 20.0, 12, 24);
    let req_3d = PlanAndPostRequest {
        controller: "fanuc".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec {
            number: 2,
            offset: 2,
            tool_type: ToolType::BallEndmill,
            diameter: 8.0,
            corner_radius: 4.0,
            flute_length: 25.0,
            name: "Ball D8".to_string(),
            ..Default::default()
        },
        stock: StockSpec::Box {
            x_min: -40.0,
            x_max: 40.0,
            y_min: -40.0,
            y_max: 40.0,
            z_min: -15.0,
            z_max: 12.0,
        },
        part_mesh: Some(dome.clone()),
        fixture_mesh: None,
        operation: StrategyRequest::Raster3D {
            x_min: -25.0,
            x_max: 25.0,
            y_min: -25.0,
            y_max: 25.0,
            z_min: -10.0,
            stepover: 5.0,
            sample_step: 4.0,
            feed: 800.0,
            rpm: 8000,
            clearance_z: 30.0,
            allowance: 0.15,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.05,
        turning_target_profile_rz: None,
    };
    let resp_3d = plan_and_post(&req_3d).unwrap();
    assert_eq!(
        resp_3d.release_gate,
        ReleaseGateStatus::Pass,
        "3D Raster DropCutter must be gouge-free: {:?}",
        resp_3d.gate_report.fail_reasons
    );
    assert_eq!(resp_3d.gate_report.bvh_gouge_count, 0);

    // HSM Adaptive Pocket with RustHsmEngagement
    let req_pocket = PlanAndPostRequest {
        controller: "haas".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec {
            number: 1,
            offset: 1,
            tool_type: ToolType::FlatEndmill,
            diameter: 8.0,
            flute_length: 25.0,
            ..Default::default()
        },
        stock: StockSpec::Box {
            x_min: -50.0,
            x_max: 50.0,
            y_min: -50.0,
            y_max: 50.0,
            z_min: -20.0,
            z_max: 0.0,
        },
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::Pocket {
            contour: square(-30.0, -25.0, 60.0),
            islands: vec![square(-6.0, -6.0, 12.0)],
            z_top: 0.0,
            z_bottom: -4.0,
            doc: 2.0,
            stepover: 3.0,
            mode: PocketMode::Concentric,
            entry: EntryMode::Helix,
            adaptive_hsm: true,
            target_engagement_deg: 45.0,
            feed: 600.0,
            plunge_feed: 180.0,
            rpm: 6000,
            clearance_z: 20.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    };
    let resp_p = plan_and_post(&req_pocket).unwrap();
    assert_eq!(
        resp_p.release_gate,
        ReleaseGateStatus::Pass,
        "Pocket failed: {:?}",
        resp_p.gate_report.fail_reasons
    );
    let hsm = resp_p.hsm_profile.expect("RustHsmEngagement profile must be populated");
    assert!(!hsm.adaptive_feed_factors.is_empty());
    assert!(hsm.max_engagement_deg > 0.0);

    // Profile with G41 cutter compensation & arc lead-in
    let req_prof = PlanAndPostRequest {
        controller: "fanuc".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec::default(),
        stock: StockSpec::Box {
            x_min: -50.0,
            x_max: 50.0,
            y_min: -50.0,
            y_max: 50.0,
            z_min: -15.0,
            z_max: 0.0,
        },
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::Profile {
            contour: square(-20.0, -20.0, 40.0),
            z_top: 0.0,
            z_bottom: -4.0,
            doc: 2.0,
            side: ProfileSide::Outside,
            compensation: CutterComp::LeftG41,
            lead_in_radius: 3.0,
            feed: 500.0,
            plunge_feed: 150.0,
            rpm: 5000,
            clearance_z: 20.0,
            finish_allowance: 0.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    };
    let resp_prof = plan_and_post(&req_prof).unwrap();
    assert_eq!(resp_prof.release_gate, ReleaseGateStatus::Pass);
    assert!(resp_prof.gcode.contains("G41") && resp_prof.gcode.contains("G40"));
    assert!(resp_prof.gcode.contains("G02") || resp_prof.gcode.contains("G03"));
}

#[test]
fn test_turning_g71_type2_g76_and_boring_bar_d12_in_d10_blocked() {
    let lathe_machine = MachineConfig {
        kind: MachineKind::Lathe2Axis,
        diameter_programming: true,
        chuck_z_face: -60.0,
        ..Default::default()
    };
    let cyl_stock = StockSpec::Cylinder {
        z_min: -55.0,
        z_max: 0.0,
        outer_radius: 25.0,
        inner_radius: 0.0,
    };

    // 1. G71 Type II concave pocket turning on Fanuc & Sinumerik (CYCLE95)
    let concave_profile = vec![
        [12.0, 0.0],
        [12.0, -10.0],
        [18.0, -12.0],
        [14.0, -22.0], // concave dip -> Type II!
        [20.0, -30.0],
        [20.0, -45.0],
    ];
    for ctrl in ["fanuc", "sinumerik", "okuma", "baltsystem"] {
        let req = PlanAndPostRequest {
            controller: ctrl.to_string(),
            machine: lathe_machine.clone(),
            tool: ToolSpec {
                number: 1,
                offset: 1,
                tool_type: ToolType::TurningOd,
                diameter: 12.0,
                corner_radius: 0.4,
                name: "CNMG 120404".to_string(),
                ..Default::default()
            },
            stock: cyl_stock.clone(),
            part_mesh: None,
            fixture_mesh: None,
            operation: StrategyRequest::TurnRough {
                profile_rz: concave_profile.clone(),
                stock_radius: 25.0,
                z_start: 0.0,
                doc: 1.5,
                retract: 0.8,
                allowance_x: 0.4,
                allowance_z: 0.15,
                feed: 0.25,
                css_m_min: 180.0,
                max_rpm: 2500,
                clearance_x: 35.0,
                clearance_z: 5.0,
            },
            post_options: PostOptions::default(),
            allow_draft: false,
            gouge_tolerance_mm: 0.05,
            turning_target_profile_rz: None,
        };
        let resp = plan_and_post(&req).unwrap();
        assert_eq!(
            resp.release_gate,
            ReleaseGateStatus::Pass,
            "Turning rough failed on {ctrl}: {:?}",
            resp.gate_report.fail_reasons
        );
        if ctrl == "sinumerik" {
            assert!(resp.gcode.contains("CYCLE95("));
        } else if ctrl == "fanuc" {
            assert!(resp.gcode.contains("G71 U") && resp.gcode.contains("TYPE II"));
        } else if ctrl == "okuma" {
            assert!(resp.gcode.contains("G85 N100"));
        }
    }

    // 2. CRITICAL NEGATIVE TEST: D12 boring bar in D10 bore -> MUST FAIL & blank gcode
    // Even with an EMPTY bore_profile_rz (proving check executes BEFORE any early return)!
    let bad_bore_req = PlanAndPostRequest {
        controller: "fanuc".to_string(),
        machine: lathe_machine,
        tool: ToolSpec {
            number: 4,
            offset: 4,
            tool_type: ToolType::BoringBar,
            diameter: 12.0,
            shank_diameter: None,
            name: "S12K-SCLCR06 Boring Bar D12".to_string(),
            ..Default::default()
        },
        stock: StockSpec::Cylinder {
            z_min: -50.0,
            z_max: 0.0,
            outer_radius: 25.0,
            inner_radius: 5.0, // D10 bore
        },
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::TurnBoring {
            bore_profile_rz: vec![], // empty profile must NOT bypass boring bar check!
            min_bore_diameter: 10.0,
            bore_depth: 20.0,
            z_start: 0.0,
            doc: 0.5,
            allowance_x: 0.2,
            allowance_z: 0.1,
            feed: 0.1,
            rpm: 1200,
            min_radial_clearance: 0.75,
            max_ld_ratio: 5.0,
            retract_radial: 0.5,
            clearance_z: 5.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    };
    let bad_resp = plan_and_post(&bad_bore_req).unwrap();
    assert_eq!(bad_resp.release_gate, ReleaseGateStatus::Fail);
    assert!(
        bad_resp.gcode.is_empty(),
        "Fail-closed gate MUST blank gcode on D12 boring bar in D10 bore"
    );
    assert!(bad_resp
        .gate_report
        .fail_reasons
        .iter()
        .any(|r| r.contains("BORING_BAR_COLLISION")));
}

#[test]
fn test_five_axis_kinematics_pole_guard_rewind_and_rtcp() {
    let lim = MachineConfig::default().axis_limits;

    // Pole conflict check: B=0 with nonzero A on HeadTableBC must fail
    let pole_bad = check_rotary_limits_and_pole(
        FiveAxisKinematics::HeadTableBC,
        RotaryAngles {
            a_deg: 15.0,
            b_deg: 0.0,
            c_deg: 0.0,
        },
        &lim,
    );
    assert!(pole_bad.is_err());
    assert!(pole_bad.unwrap_err().contains("FIVE_AXIS_POLE_CONFLICT"));

    // Forward / inverse kinematics round-trip
    let target_axis = [0.35, -0.25, 0.9027735];
    let (sol, _) = inverse_rotary_angles(
        FiveAxisKinematics::TrunnionAC,
        target_axis,
        RotaryAngles::default(),
        &lim,
    )
    .unwrap();
    let fk = forward_tool_axis(FiveAxisKinematics::TrunnionAC, sol);
    let dot = fk[0] * target_axis[0] + fk[1] * target_axis[1] + fk[2] * target_axis[2];
    assert!(dot > 0.9999, "5X FK/IK mismatch: dot={dot}");

    // Simultaneous 5X with sharp C-jump triggering safe rewind & retract on Fanuc, Sinumerik, Heidenhain
    let machine_5x = MachineConfig {
        kind: MachineKind::Mill5Axis,
        kinematics: FiveAxisKinematics::TrunnionAC,
        ..Default::default()
    };
    let pts = vec![
        FiveAxisPoint { x: 10.0, y: 0.0, z: 5.0, i: 0.0, j: -0.5, k: 0.8660254 },
        FiveAxisPoint { x: 15.0, y: 0.0, z: 5.0, i: 0.5, j: 0.0, k: 0.8660254 }, // 90 deg C jump -> rewind!
        FiveAxisPoint { x: 20.0, y: 0.0, z: 5.0, i: 0.5, j: 0.1, k: 0.8602325 },
    ];
    for (ctrl, rtcp_tok) in [("fanuc", "G43.4"), ("sinumerik", "TRAORI"), ("heidenhain", "M128")] {
        let req = PlanAndPostRequest {
            controller: ctrl.to_string(),
            machine: machine_5x.clone(),
            tool: ToolSpec {
                number: 5,
                offset: 5,
                tool_type: ToolType::BallEndmill,
                diameter: 6.0,
                flute_length: 25.0,
                ..Default::default()
            },
            stock: StockSpec::Box {
                x_min: -40.0,
                x_max: 40.0,
                y_min: -40.0,
                y_max: 40.0,
                z_min: -20.0,
                z_max: 0.0,
            },
            part_mesh: None,
            fixture_mesh: None,
            operation: StrategyRequest::FiveAxisSwarf {
                points: pts.clone(),
                rtcp: true,
                retract_clearance_z: 30.0,
                max_rotary_step_deg: 40.0,
                feed: 500.0,
                rpm: 8000,
                use_inverse_time_g93: true,
            },
            post_options: PostOptions::default(),
            allow_draft: false,
            gouge_tolerance_mm: 0.02,
            turning_target_profile_rz: None,
        };
        let resp = plan_and_post(&req).unwrap();
        assert_eq!(
            resp.release_gate,
            ReleaseGateStatus::Pass,
            "5X RTCP failed on {ctrl}: {:?}",
            resp.gate_report.fail_reasons
        );
        assert!(resp.gcode.contains(rtcp_tok), "{ctrl} missing {rtcp_tok}");
        assert!(resp.warnings.iter().any(|w| w.contains("rewind")));
    }

    // Out-of-limit 5X tilt must NEVER return hazardous trajectory
    let mut tight_m = machine_5x;
    tight_m.axis_limits.a_min_deg = -10.0;
    tight_m.axis_limits.a_max_deg = 10.0;
    let bad_5x = PlanAndPostRequest {
        controller: "fanuc".to_string(),
        machine: tight_m,
        tool: ToolSpec::default(),
        stock: StockSpec::default(),
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::FiveAxisSwarf {
            points: vec![
                FiveAxisPoint { x: 0.0, y: 0.0, z: 5.0, i: 0.0, j: 0.0, k: 1.0 },
                FiveAxisPoint { x: 10.0, y: 0.0, z: 5.0, i: 0.866, j: 0.0, k: 0.5 }, // 60 deg tilt > 10 deg limit!
            ],
            rtcp: true,
            retract_clearance_z: 25.0,
            max_rotary_step_deg: 30.0,
            feed: 400.0,
            rpm: 6000,
            use_inverse_time_g93: false,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    };
    let bad_5x_resp = plan_and_post(&bad_5x).unwrap();
    assert_eq!(bad_5x_resp.release_gate, ReleaseGateStatus::Fail);
    assert!(bad_5x_resp.gcode.is_empty());
}

#[test]
fn test_release_gate_negative_gouge_single_block_g93_g84_and_injection() {
    let part = mesh_box(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0);

    // 1. Single-block G00 directly inside part mesh -> MUST be caught (first_block_checked = true)
    let single_block_nc = "%\nO1001\nG17 G21 G40 G49 G80 G90 G94\nG00 X0. Y0. Z-5.\nM30\n%\n";
    let sim1 = simulate_gcode(&SimulateGCodeRequest {
        gcode: single_block_nc.to_string(),
        controller: "fanuc".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec::default(),
        stock: StockSpec::Box {
            x_min: -30.0,
            x_max: 30.0,
            y_min: -30.0,
            y_max: 30.0,
            z_min: -10.0,
            z_max: 0.0,
        },
        part_mesh: Some(part.clone()),
        fixture_mesh: None,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    })
    .unwrap();
    assert_eq!(sim1.release_gate, ReleaseGateStatus::Fail);
    assert!(sim1.gate_report.first_block_checked);
    assert!(sim1.gate_report.bvh_gouge_count > 0);

    // 2. G93 active during G84 rigid tapping -> MUST fail ReleaseGate
    let bad_g93_g84 = "%\nO1002\nG17 G21 G40 G49 G80 G90\nS400 M03\nG93 G01 X10. F50.\nG84 X20. Y10. Z-10. R3. F500.\nG80\nM30\n%\n";
    let sim2 = simulate_gcode(&SimulateGCodeRequest {
        gcode: bad_g93_g84.to_string(),
        controller: "haas".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec::default(),
        stock: StockSpec::default(),
        part_mesh: None,
        fixture_mesh: None,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    })
    .unwrap();
    assert_eq!(sim2.release_gate, ReleaseGateStatus::Fail);
    assert!(!sim2.gate_report.syntax_valid);

    // 3. Plan-and-post gouge into part_mesh -> blanks gcode when allow_draft=false, returns gcode when allow_draft=true
    let mut gouging_req = PlanAndPostRequest {
        controller: "fanuc".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec::default(),
        stock: StockSpec::Box {
            x_min: -30.0,
            x_max: 30.0,
            y_min: -30.0,
            y_max: 30.0,
            z_min: -10.0,
            z_max: 0.0,
        },
        part_mesh: Some(part),
        fixture_mesh: None,
        operation: StrategyRequest::Face {
            z_top: 0.0,
            z_bottom: -5.0, // deliberately gouges 5 mm into the part box Z[-10..0]!
            stepover: 6.0,
            doc: 5.0,
            feed: 500.0,
            rpm: 5000,
            clearance_z: 20.0,
            stock_margin: 2.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    };
    let res_blocked = plan_and_post(&gouging_req).unwrap();
    assert_eq!(res_blocked.release_gate, ReleaseGateStatus::Fail);
    assert!(res_blocked.gcode.is_empty(), "ReleaseGate must blank gcode on gouge!");
    assert!(res_blocked.gate_report.bvh_gouge_count > 0);

    gouging_req.allow_draft = true;
    let res_draft = plan_and_post(&gouging_req).unwrap();
    assert_eq!(res_draft.release_gate, ReleaseGateStatus::Fail);
    assert!(!res_draft.gcode.is_empty(), "allow_draft=true must return draft gcode while keeping FAIL status");

    // 4. Coordinate & multiline injection rejection
    let bad_wcs = PostOptions {
        wcs_code: "G54\nG00 Z-500.".to_string(),
        ..Default::default()
    };
    assert!(validate_post_options(&bad_wcs).is_err());

    let bad_hdr = PostOptions {
        custom_header_lines: vec!["G00 X100. Z-50.".to_string()],
        ..Default::default()
    };
    assert!(validate_post_options(&bad_hdr).is_err());
}

#[test]
fn test_dxf_r2010_roundtrip_and_contour_stitching() {
    let rect = square(10.0, 20.0, 50.0);
    let extra = vec![
        DxfEntity::Circle {
            layer: "HOLES".to_string(),
            center: [35.0, 45.0],
            radius: 5.0,
        },
        // 4 loose LINE segments forming a second closed square [100..120, 0..20]
        DxfEntity::Line { layer: "OUT".to_string(), start: [100.0, 0.0], end: [120.0, 0.0] },
        DxfEntity::Line { layer: "OUT".to_string(), start: [120.0, 0.0], end: [120.0, 20.0] },
        DxfEntity::Line { layer: "OUT".to_string(), start: [120.0, 20.0], end: [100.0, 20.0] },
        DxfEntity::Line { layer: "OUT".to_string(), start: [100.0, 20.0], end: [100.0, 0.0] },
    ];
    let dxf_str = write_dxf_r2010(&[rect], &extra);
    assert!(dxf_str.contains("AC1024"));
    assert!(dxf_str.contains("LWPOLYLINE"));

    let doc = parse_dxf(&dxf_str).unwrap();
    assert_eq!(doc.entities.len(), 6);
    let contours = extract_closed_contours(&doc, 0.002, 0.05);
    assert_eq!(
        contours.len(),
        3,
        "Expected 3 closed contours (LWPOLYLINE + CIRCLE + stitched 4 LINEs), got {}",
        contours.len()
    );
}

#[cfg(feature = "server")]
#[tokio::test]
async fn test_axum_http_and_mcp_endpoints_including_422_gouge() {
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use opencam_core::server::build_router;
    use serde_json::{json, Value};
    use tower::ServiceExt;

    let app = build_router();

    // 1. GET /api/health
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/api/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert_eq!(body["engine"], "opencam-core-rust");
    assert_eq!(body["python_required"], false);
    assert_eq!(body["controllers"].as_array().unwrap().len(), 9);

    // 2. POST /api/v2/plan_and_post (gouging part -> MUST return HTTP 422 & gcode == "")
    let part = mesh_box(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0);
    let bad_req = json!({
        "controller": "fanuc",
        "part_mesh": part,
        "stock": {"shape": "box", "x_min": -30.0, "x_max": 30.0, "y_min": -30.0, "y_max": 30.0, "z_min": -10.0, "z_max": 0.0},
        "operation": {
            "strategy": "face",
            "z_top": 0.0,
            "z_bottom": -4.0,
            "stepover": 6.0,
            "doc": 4.0,
            "feed": 500.0,
            "rpm": 5000
        }
    });
    let resp_422 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v2/plan_and_post")
                .header("content-type", "application/json")
                .body(Body::from(bad_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_422.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body_422: Value =
        serde_json::from_slice(&to_bytes(resp_422.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert_eq!(body_422["release_gate"], "FAIL");
    assert_eq!(body_422["gcode"], "");

    // 3. POST /api/v2/dxf/contours
    let dxf_req = json!({
        "contours": [square(0.0, 0.0, 30.0)],
        "emit_dxf": true
    });
    let resp_dxf = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v2/dxf/contours")
                .header("content-type", "application/json")
                .body(Body::from(dxf_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_dxf.status(), StatusCode::OK);
    let body_dxf: Value =
        serde_json::from_slice(&to_bytes(resp_dxf.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert!(body_dxf["dxf_r2010"].as_str().unwrap().contains("AC1024"));

    // 4. POST /mcp (tools/list + tools/call)
    let mcp_list = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}});
    let resp_mcp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header("content-type", "application/json")
                .body(Body::from(mcp_list.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_mcp.status(), StatusCode::OK);
    let body_mcp: Value =
        serde_json::from_slice(&to_bytes(resp_mcp.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert!(body_mcp["result"]["tools"].as_array().unwrap().len() >= 4);

    let mcp_call = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": { "name": "opencam_list_controllers", "arguments": {} }
    });
    let resp_call = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header("content-type", "application/json")
                .body(Body::from(mcp_call.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_call.status(), StatusCode::OK);
    let body_call: Value =
        serde_json::from_slice(&to_bytes(resp_call.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    assert_eq!(body_call["result"]["isError"], false);
    assert_eq!(
        body_call["result"]["structuredContent"]["controllers"]
            .as_array()
            .unwrap()
            .len(),
        9
    );
}

#[test]
fn test_waterline3d_trochoidal_nest2d_and_turning_suite() {
    // 1. Waterline3D on hemisphere boss
    let dome = mesh_hemisphere_boss(40.0, -10.0, 18.0, 12, 24);
    let wl_req = PlanAndPostRequest {
        controller: "haas".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec {
            number: 6,
            offset: 6,
            tool_type: ToolType::BallEndmill,
            diameter: 6.0,
            corner_radius: 3.0,
            flute_length: 25.0,
            ..Default::default()
        },
        stock: StockSpec::Box {
            x_min: -40.0,
            x_max: 40.0,
            y_min: -40.0,
            y_max: 40.0,
            z_min: -15.0,
            z_max: 10.0,
        },
        part_mesh: Some(dome),
        fixture_mesh: None,
        operation: StrategyRequest::Waterline3D {
            x_min: -24.0,
            x_max: 24.0,
            y_min: -24.0,
            y_max: 24.0,
            z_top: 6.0,
            z_bottom: -6.0,
            z_step: 4.0,
            grid_step: 2.0,
            feed: 700.0,
            rpm: 9000,
            clearance_z: 25.0,
            allowance: 0.2,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.15,
        turning_target_profile_rz: None,
    };
    let wl_resp = plan_and_post(&wl_req).unwrap();
    assert_eq!(
        wl_resp.release_gate,
        ReleaseGateStatus::Pass,
        "Waterline3D failed: {:?}",
        wl_resp.gate_report.fail_reasons
    );
    assert!(!wl_resp.gcode.is_empty());

    // 2. Trochoidal pocket + Ramp entry
    let tro_req = PlanAndPostRequest {
        controller: "mazak".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec {
            number: 7,
            offset: 7,
            tool_type: ToolType::FlatEndmill,
            diameter: 6.0,
            flute_length: 25.0,
            ..Default::default()
        },
        stock: StockSpec::Box {
            x_min: -40.0,
            x_max: 40.0,
            y_min: -40.0,
            y_max: 40.0,
            z_min: -20.0,
            z_max: 0.0,
        },
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::Pocket {
            contour: square(-25.0, -20.0, 50.0),
            islands: vec![],
            z_top: 0.0,
            z_bottom: -3.0,
            doc: 3.0,
            stepover: 1.5,
            mode: PocketMode::Trochoidal,
            entry: EntryMode::Ramp,
            adaptive_hsm: true,
            target_engagement_deg: 40.0,
            feed: 800.0,
            plunge_feed: 200.0,
            rpm: 8000,
            clearance_z: 20.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    };
    let tro_resp = plan_and_post(&tro_req).unwrap();
    assert_eq!(tro_resp.release_gate, ReleaseGateStatus::Pass);
    assert!(tro_resp.gcode.contains("G05 P2") && tro_resp.gcode.contains("G05 P0"));

    // 3. Nest2D end-to-end plan_and_post
    let nest_req = PlanAndPostRequest {
        controller: "syntec".to_string(),
        machine: MachineConfig::default(),
        tool: ToolSpec {
            number: 8,
            offset: 8,
            diameter: 6.0,
            ..Default::default()
        },
        stock: StockSpec::Box {
            x_min: 0.0,
            x_max: 200.0,
            y_min: 0.0,
            y_max: 120.0,
            z_min: -10.0,
            z_max: 0.0,
        },
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::Nest2D {
            sheet_width: 200.0,
            sheet_height: 120.0,
            parts: vec![NestPartSpec {
                name: "Gusset".to_string(),
                contour: square(0.0, 0.0, 35.0),
                quantity: 4,
            }],
            spacing: 8.0,
            z_top: 0.0,
            z_bottom: -4.0,
            doc: 4.0,
            feed: 600.0,
            plunge_feed: 150.0,
            rpm: 6000,
            clearance_z: 20.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    };
    let nest_resp = plan_and_post(&nest_req).unwrap();
    assert_eq!(nest_resp.release_gate, ReleaseGateStatus::Pass);
    assert!(nest_resp.gcode.contains("NEST_2D_4PARTS"));

    // 4. Turning Groove, Thread G76, Finish, and SAFE Boring (D8 bar in D16 bore)
    let lathe_m = MachineConfig {
        kind: MachineKind::Lathe2Axis,
        diameter_programming: true,
        chuck_z_face: -60.0,
        ..Default::default()
    };
    let cyl = StockSpec::Cylinder {
        z_min: -55.0,
        z_max: 0.0,
        outer_radius: 25.0,
        inner_radius: 8.0, // D16 pre-drilled bore
    };
    let th_resp = plan_and_post(&PlanAndPostRequest {
        controller: "fanuc".to_string(),
        machine: lathe_m.clone(),
        tool: ToolSpec {
            number: 5,
            offset: 5,
            tool_type: ToolType::Threading,
            diameter: 12.0,
            ..Default::default()
        },
        stock: cyl.clone(),
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::TurnThread {
            z_start: 0.0,
            z_end: -20.0,
            major_radius: 15.0,
            pitch: 1.5,
            depth: None,
            passes: 6,
            spring_passes: 2,
            rpm: 800,
            internal: false,
            clearance_x: 35.0,
            clearance_z: 5.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    })
    .unwrap();
    assert_eq!(th_resp.release_gate, ReleaseGateStatus::Pass);
    assert!(th_resp.gcode.contains("G76") && th_resp.gcode.contains("G97 S800"));

    let grv_resp = plan_and_post(&PlanAndPostRequest {
        controller: "haas".to_string(),
        machine: lathe_m.clone(),
        tool: ToolSpec {
            number: 6,
            offset: 6,
            tool_type: ToolType::GrooveParting,
            diameter: 3.0,
            ..Default::default()
        },
        stock: cyl.clone(),
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::TurnGroove {
            z_start: -15.0,
            z_end: -19.0,
            outer_radius: 25.0,
            inner_radius: 18.0,
            groove_width: 3.0,
            peck: 2.0,
            feed: 0.08,
            rpm: 900,
            is_parting: false,
            clearance_x: 35.0,
            clearance_z: 5.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    })
    .unwrap();
    assert_eq!(grv_resp.release_gate, ReleaseGateStatus::Pass);

    let safe_bore = plan_and_post(&PlanAndPostRequest {
        controller: "fanuc".to_string(),
        machine: lathe_m,
        tool: ToolSpec {
            number: 9,
            offset: 9,
            tool_type: ToolType::BoringBar,
            diameter: 8.0,
            shank_diameter: Some(8.0),
            overhang: Some(30.0),
            ..Default::default()
        },
        stock: cyl,
        part_mesh: None,
        fixture_mesh: None,
        operation: StrategyRequest::TurnBoring {
            bore_profile_rz: vec![[9.5, 0.0], [9.5, -20.0]],
            min_bore_diameter: 16.0,
            bore_depth: 20.0,
            z_start: 0.0,
            doc: 0.75,
            allowance_x: 0.2,
            allowance_z: 0.1,
            feed: 0.12,
            rpm: 1200,
            min_radial_clearance: 0.75,
            max_ld_ratio: 5.0,
            retract_radial: 0.5,
            clearance_z: 5.0,
        },
        post_options: PostOptions::default(),
        allow_draft: false,
        gouge_tolerance_mm: 0.05,
        turning_target_profile_rz: None,
    })
    .unwrap();
    assert_eq!(
        safe_bore.release_gate,
        ReleaseGateStatus::Pass,
        "Safe D8 boring bar in D16 bore must PASS: {:?}",
        safe_bore.gate_report.fail_reasons
    );
}

#[test]
fn test_machine_collision_tree_blocks_release_gate() {
    // Minimal MachineTreeSpec where head/tool collides with table when Z <= 0
    let tree_json = serde_json::json!({
        "machine_key": "test_mill_3x",
        "nodes": [
            {
                "id": "table",
                "parent_id": null,
                "role": "table",
                "joint": "fixed",
                "origin_mm": [0.0, 0.0, 0.0],
                "boxes": [{"min": [-100.0, -100.0, -20.0], "max": [100.0, 100.0, 0.0]}]
            },
            {
                "id": "spindle_tool",
                "parent_id": "table",
                "role": "active_tool",
                "joint": "linear_z",
                "origin_mm": [0.0, 0.0, 0.0],
                "boxes": [{"min": [-5.0, -5.0, 0.0], "max": [5.0, 5.0, 20.0]}]
            }
        ],
        "collision_pairs": [
            {"node_a": "table", "node_b": "spindle_tool", "code": "TOOL_TABLE_CRASH", "min_clearance_mm": 0.5}
        ]
    })
    .to_string();

    let m_tree = MachineConfig {
        machine_tree_spec_json: Some(tree_json),
        ..Default::default()
    };

    // Moving tool to Z=-5 plunges spindle_tool box directly into table box -> MACHINE_COLLISION!
    let nc_hit = "%\nO1009\nG17 G21 G40 G49 G80 G90 G94\nG00 X0. Y0. Z25.\nG01 Z-5. F200.\nG00 Z25.\nM30\n%\n";
    let sim = simulate_gcode(&SimulateGCodeRequest {
        gcode: nc_hit.to_string(),
        controller: "fanuc".to_string(),
        machine: m_tree,
        tool: ToolSpec::default(),
        stock: StockSpec::Box {
            x_min: -50.0,
            x_max: 50.0,
            y_min: -50.0,
            y_max: 50.0,
            z_min: -30.0,
            z_max: -10.0,
        },
        part_mesh: None,
        fixture_mesh: None,
        gouge_tolerance_mm: 0.02,
        turning_target_profile_rz: None,
    })
    .unwrap();
    assert_eq!(sim.release_gate, ReleaseGateStatus::Fail);
    assert!(
        !sim.gate_report.machine_collisions.is_empty(),
        "MachineCollisionTree must flag table/tool collision: {:?}",
        sim.gate_report
    );
}

