//! End-to-end integration tests for OpenCAM v2.0 Pure Rust `openbrep` + `opencam-sim` +
//! `opencam-core` (`STEP -> G-code`, `CAD -> G-code`, Swiss 2CH, Wire EDM 4X, WAAM 5X,
//! multi-tool & turning `ReleaseGate`, and Axum HTTP/MCP `/api/v2/step_to_gcode`).

use openbrep::{
    boolean_cut, export_solid_to_step_bytes, extrude, make_box, make_cylinder, revolve_polyline,
    Contour2D, Frame3D, Sketch2D, Vec3,
};
use opencam_core::brep::BrepRegistry;
use opencam_core::gate::verify_final_gcode_with_tools;
use opencam_core::model::{
    ControllerKind, MachineConfig, MachineKind, ReleaseGateStatus, StockSpec, ToolSpec, ToolType,
};
use opencam_core::step_pipeline::{
    cad_to_gcode, step_to_gcode, step_to_gcode_multi, CadContour2D, CadNodeSpec, CadToGcodeRequest,
    StepToGcodeOptions,
};
use opencam_core::strategies::swiss::{plan_swiss_2ch, SwissDialect, SwissPartSpec};
use opencam_core::strategies::waam::{plan_waam_5axis, WaamDialect, WaamSpec};
use opencam_core::strategies::wire_edm::{
    plan_wire_edm_4axis, point_in_polygon, WireEdmDialect, WireEdmSpec,
};

fn build_synthetic_stepped_shaft_step() -> Vec<u8> {
    // Stepped shaft with front boss D24, mid flange D40, and OD groove D30 -> rotational AFR
    let prof = vec![
        [0.0, 0.0],
        [12.0, 0.0],
        [12.0, 15.0],
        [20.0, 15.0],
        [20.0, 25.0],
        [15.0, 25.0],
        [15.0, 31.0],
        [20.0, 31.0],
        [20.0, 48.0],
        [0.0, 48.0],
    ];
    let solid = revolve_polyline(&prof, 360.0, Frame3D::from_axes(Vec3::ZERO, None, None))
        .expect("revolve shaft");
    export_solid_to_step_bytes(&solid).expect("export shaft step")
}

fn build_synthetic_prismatic_plate_with_holes_step() -> Vec<u8> {
    let outer = Contour2D::rectangle(0.0, 0.0, 80.0, 60.0, 0.0, 0.0).unwrap();
    let mut sk = Sketch2D::on_xy(0.0, outer);
    sk.add_hole(Contour2D::circle(-20.0, -12.0, 4.0).unwrap());
    sk.add_hole(Contour2D::circle(20.0, 12.0, 4.0).unwrap());
    let plate = extrude(&sk, 16.0, 1.0, false).expect("extrude plate");
    export_solid_to_step_bytes(&plate).expect("export plate step")
}

#[test]
fn test_openbrep_step_loader_builtin() {
    let box_solid = make_box(40.0, 30.0, 15.0, Frame3D::from_axes(Vec3::ZERO, None, None)).unwrap();
    let step_bytes = export_solid_to_step_bytes(&box_solid).unwrap();
    let reg = BrepRegistry::new_with_builtins();
    assert!(reg.registered_names().contains(&"openbrep_step"));
    let mesh = reg.load_by_extension("step", &step_bytes, 0.1).unwrap();
    assert!(mesh.triangle_count() >= 12);
}

#[test]
fn test_step_to_gcode_rotational_all_9_controllers() {
    let step_bytes = build_synthetic_stepped_shaft_step();
    let opts = StepToGcodeOptions::default();
    let results = step_to_gcode_multi(&step_bytes, &ControllerKind::ALL, &opts)
        .expect("step_to_gcode_multi rotational");
    assert_eq!(results.len(), 9);

    for res in &results {
        assert!(!res.python_required);
        assert!(res.afr_summary.is_rotational, "shaft must be recognized as rotational");
        assert_eq!(
            res.release_gate,
            ReleaseGateStatus::Pass,
            "Controller {} failed ReleaseGate: {:?}",
            res.controller,
            res.gate_report.fail_reasons
        );
        assert_eq!(res.collisions, 0, "Controller {} collisions", res.controller);
        assert_eq!(res.gouges, 0, "Controller {} gouges", res.controller);
        assert!(!res.gcode.is_empty());
        assert!(res.setup_sheet_html.contains("<!DOCTYPE html>"));
        assert!(res.mesh_preview.as_ref().map(|m| m.triangle_count).unwrap_or(0) > 10);
        assert!(res.cycle_time_sec > 0.0);
        assert!(!res.tool_list.is_empty());
        if res.controller == "heidenhain" {
            assert_eq!(res.machining_mode, "milling_3x");
            assert!(res.gcode.contains("BEGIN PGM"));
        } else {
            assert_eq!(res.machining_mode, "turning");
        }
    }
}

#[test]
fn test_step_to_gcode_prismatic_with_holes_all_9_controllers() {
    let step_bytes = build_synthetic_prismatic_plate_with_holes_step();
    let opts = StepToGcodeOptions::default();
    let results = step_to_gcode_multi(&step_bytes, &ControllerKind::ALL, &opts)
        .expect("step_to_gcode_multi prismatic");
    assert_eq!(results.len(), 9);

    for res in &results {
        assert_eq!(res.machining_mode, "milling_3x");
        assert!(
            res.afr_summary.holes_count >= 2,
            "Expected >= 2 AFR holes on prismatic plate, got {}",
            res.afr_summary.holes_count
        );
        assert_eq!(
            res.release_gate,
            ReleaseGateStatus::Pass,
            "Controller {} failed ReleaseGate: {:?}",
            res.controller,
            res.gate_report.fail_reasons
        );
        assert_eq!(res.collisions, 0);
        assert_eq!(res.gouges, 0);
        assert!(
            res.gcode.contains("G81")
                || res.gcode.contains("G83")
                || res.gcode.contains("CYCLE81")
                || res.gcode.contains("CYCLE83")
                || res.gcode.contains("CYCL DEF 200"),
            "Controller {} missing drilling cycle for recognized AFR holes",
            res.controller
        );
    }
}

#[test]
fn test_cad_to_gcode_boolean_cut_fillet_and_revolve() {
    // 1. Boolean cut: block minus central vertical cylinder -> milled plate with bore
    let cut_req = CadToGcodeRequest {
        cad: CadNodeSpec::Cut {
            a: Box::new(CadNodeSpec::Box {
                sx: 60.0,
                sy: 50.0,
                sz: 15.0,
                origin: Some([-30.0, -25.0, 0.0]),
                axis: None,
            }),
            b: Box::new(CadNodeSpec::Cylinder {
                radius: 8.0,
                height: 20.0,
                origin: Some([0.0, 0.0, -2.0]),
                axis: None,
            }),
        },
        controller: "fanuc".to_string(),
        options: StepToGcodeOptions::default(),
        include_step_text: true,
    };
    let res_cut = cad_to_gcode(&cut_req).expect("cad_to_gcode boolean_cut");
    assert_eq!(res_cut.release_gate, ReleaseGateStatus::Pass);
    assert_eq!(res_cut.collisions, 0);
    assert_eq!(res_cut.gouges, 0);
    assert!(res_cut
        .exported_step_text
        .as_deref()
        .unwrap_or("")
        .contains("ISO-10303-21"));

    // 2. Filleted box -> Sinumerik 840D
    let fillet_req = CadToGcodeRequest {
        cad: CadNodeSpec::Fillet {
            target: Box::new(CadNodeSpec::Box {
                sx: 50.0,
                sy: 40.0,
                sz: 12.0,
                origin: None,
                axis: None,
            }),
            radius: 2.0,
            edge_filter: "top".to_string(),
        },
        controller: "sinumerik".to_string(),
        options: StepToGcodeOptions::default(),
        include_step_text: false,
    };
    let res_fillet = cad_to_gcode(&fillet_req).expect("cad_to_gcode fillet");
    assert_eq!(res_fillet.release_gate, ReleaseGateStatus::Pass);
    assert_eq!(res_fillet.collisions, 0);
    assert_eq!(res_fillet.gouges, 0);
    assert!(res_fillet.gcode.contains(";_N_P"));

    // 3. Parametric extrude with hole -> Heidenhain
    let ext_req = CadToGcodeRequest {
        cad: CadNodeSpec::Extrude {
            outer: CadContour2D::Rect {
                cx: 0.0,
                cy: 0.0,
                width: 70.0,
                height: 50.0,
                corner_fillet: 3.0,
                corner_chamfer: 0.0,
            },
            holes: vec![CadContour2D::Circle {
                cx: 0.0,
                cy: 0.0,
                radius: 5.0,
            }],
            height: 14.0,
            direction_sign: 1.0,
            symmetric: false,
            z_offset: 0.0,
        },
        controller: "heidenhain".to_string(),
        options: StepToGcodeOptions::default(),
        include_step_text: false,
    };
    let res_ext = cad_to_gcode(&ext_req).expect("cad_to_gcode extrude");
    assert_eq!(res_ext.release_gate, ReleaseGateStatus::Pass);
    assert!(res_ext.gcode.contains("BEGIN PGM"));
}

#[test]
fn test_swiss_2ch_positive_rpm_ch2_clamp_and_pickoff_checks() {
    for dialect in [
        SwissDialect::Citizen,
        SwissDialect::Star,
        SwissDialect::Tsugami,
        SwissDialect::Sinumerik,
    ] {
        let spec = SwissPartSpec {
            dialect,
            ..SwissPartSpec::default()
        };
        let res = plan_swiss_2ch(&spec);
        assert!(
            res.valid,
            "Swiss {dialect:?} failed unexpectedly: {:?}",
            res.fail_reasons
        );
        assert!(res.pickoff.ch1_positive_rpm);
        assert!(res.pickoff.ch2_positive_rpm);
        assert!(res.pickoff.ch2_clamped_before_parting);
        assert!(res.pickoff.pickoff_coord_valid);
        assert!(res.pickoff.sync_barriers_matched);
        assert!(!res.ch1_gcode.is_empty());
        assert!(!res.ch2_gcode.is_empty());
    }

    // Negative 1: Zero spindle RPM on CH1 or CH2 must FAIL closed
    let bad_rpm = SwissPartSpec {
        sub_spindle_rpm: 0,
        ..SwissPartSpec::default()
    };
    let r1 = plan_swiss_2ch(&bad_rpm);
    assert!(!r1.valid);
    assert!(r1.combined_gcode.is_empty());
    assert!(r1.fail_reasons.iter().any(|f| f.contains("ZERO_RPM")));

    // Negative 2: Missing CH2 collet clamp before parting must FAIL closed
    let no_clamp = SwissPartSpec {
        sub_collet_clamp_enabled: false,
        ..SwissPartSpec::default()
    };
    let r2 = plan_swiss_2ch(&no_clamp);
    assert!(!r2.valid);
    assert!(r2.combined_gcode.is_empty());
    assert!(r2.fail_reasons.iter().any(|f| f.contains("CLAMP")));

    // Negative 3: Unsafe pickoff Z colliding with parting blade must FAIL closed
    let def_swiss = SwissPartSpec::default();
    let bad_grip = SwissPartSpec {
        grip_z_mm: Some(def_swiss.part_length_mm - 0.3),
        ..def_swiss
    };
    let r3 = plan_swiss_2ch(&bad_grip);
    assert!(!r3.valid);
    assert!(r3.combined_gcode.is_empty());
    assert!(r3.fail_reasons.iter().any(|f| f.contains("COLLET_BLADE_COLLISION")));
}

#[test]
fn test_wire_edm_4axis_outward_local_retract_no_contour_intrusion() {
    // Non-convex L-shaped contour to verify strictly outward retracts never enter interior
    let l_shape = vec![
        [-20.0, -20.0],
        [20.0, -20.0],
        [20.0, 0.0],
        [0.0, 0.0],
        [0.0, 20.0],
        [-20.0, 20.0],
    ];
    for dialect in [
        WireEdmDialect::Fanuc,
        WireEdmDialect::Agiecharmilles,
        WireEdmDialect::Mitsubishi,
        WireEdmDialect::Sodick,
    ] {
        let spec = WireEdmSpec {
            name: "L-Punch".to_string(),
            lower_contour: l_shape.clone(),
            upper_contour: None,
            z_lower_mm: 0.0,
            z_upper_mm: 25.0,
            taper_deg: 2.0,
            max_taper_deg: 30.0,
            u_limit_mm: 60.0,
            v_limit_mm: 60.0,
            wire_diameter_mm: 0.25,
            spark_gap_mm: 0.015,
            skim_passes: 2,
            tab_width_mm: 1.2,
            local_retract_mm: 0.6,
            dialect,
        };
        let res = plan_wire_edm_4axis(&spec);
        assert!(res.valid, "Wire EDM {dialect:?} failed: {:?}", res.fail_reasons);
        assert!(res.outward_retracts_verified);
        for chk in &res.retract_checks {
            assert!(chk.outside_contour && chk.segment_clear);
            assert!(
                !point_in_polygon(chk.retract_point, &l_shape),
                "Retract point {:?} intruded into part contour!",
                chk.retract_point
            );
        }
        assert!(res.gcode.contains("M00"));
    }

    // Negative: excessive taper angle must fail closed
    let bad_taper = WireEdmSpec {
        name: "BadTaper".to_string(),
        lower_contour: l_shape,
        upper_contour: None,
        z_lower_mm: 0.0,
        z_upper_mm: 30.0,
        taper_deg: 38.0,
        max_taper_deg: 30.0,
        u_limit_mm: 60.0,
        v_limit_mm: 60.0,
        wire_diameter_mm: 0.25,
        spark_gap_mm: 0.015,
        skim_passes: 1,
        tab_width_mm: 1.0,
        local_retract_mm: 0.5,
        dialect: WireEdmDialect::Fanuc,
    };
    let r_bad = plan_wire_edm_4axis(&bad_taper);
    assert!(!r_bad.valid);
    assert!(r_bad.gcode.is_empty());
    assert!(r_bad.fail_reasons.iter().any(|f| f.contains("TAPER_EXCEEDED")));
}

#[test]
fn test_waam_5axis_thermal_interpass_and_overhang_control() {
    // Positive: 35 deg flare triggers auto 5X tilt (>= 10 deg) and thermal dwell keeps T <= 220 C
    let spec = WaamSpec {
        layers: 6,
        wall_flare_angle_deg: 35.0,
        max_overhang_deg: 25.0,
        auto_5x_overhang_tilt: true,
        max_interpass_temp_c: 220.0,
        dialect: WaamDialect::Fanuc,
        ..WaamSpec::default()
    };
    let res = plan_waam_5axis(&spec);
    assert!(res.valid, "WAAM 5X failed: {:?}", res.fail_reasons);
    assert!(res.support_free_ok);
    assert!(res.interpass_controlled_ok);
    assert!(res.max_5x_tilt_applied_deg >= 10.0 - 1e-3);
    assert!(res.gcode.contains("G43.4") && res.gcode.contains("G49"));
    assert!(res.gcode.contains("G04 P"));

    // Negative 1: Overhang without 5X tilt -> FAIL closed
    let mut no_tilt = spec.clone();
    no_tilt.auto_5x_overhang_tilt = false;
    let r_oh = plan_waam_5axis(&no_tilt);
    assert!(!r_oh.valid);
    assert!(r_oh.gcode.is_empty());
    assert!(r_oh.fail_reasons.iter().any(|f| f.contains("WAAM_OVERHANG_EXCEEDED")));

    // Negative 2: Uncontrolled thermal buildup (zero cooling dwell budget) -> FAIL closed
    let overheat = WaamSpec {
        layers: 10,
        arc_current_a: 320.0,
        max_interpass_temp_c: 100.0,
        base_interlayer_dwell_sec: 0.0,
        max_cooling_dwell_sec: 0.0,
        ..WaamSpec::default()
    };
    let r_hot = plan_waam_5axis(&overheat);
    assert!(!r_hot.valid);
    assert!(r_hot.gcode.is_empty());
    assert!(r_hot.fail_reasons.iter().any(|f| f.contains("WAAM_OVERHEAT")));
}

#[test]
fn test_release_gate_negative_turning_gouge_and_multitool_drill_gouge() {
    // 1. Turning gouge: target shaft has radius R=15 mm, but G-code cuts down to X20.0 (R=10 mm)!
    let machine = MachineConfig {
        kind: MachineKind::Lathe2Axis,
        diameter_programming: true,
        chuck_z_face: -60.0,
        ..MachineConfig::default()
    };
    let stock = StockSpec::Cylinder {
        z_min: -60.0,
        z_max: 1.0,
        outer_radius: 20.0,
        inner_radius: 0.0,
    };
    let tool = ToolSpec {
        number: 1,
        offset: 1,
        tool_type: ToolType::TurningOd,
        diameter: 12.0,
        corner_radius: 0.4,
        ..ToolSpec::default()
    };
    let bad_lathe_nc = "\
%
O2001 (GOUGE TURNING TEST)
G18 G21 G40 G80 G99
T0101
G97 S1200 M03
G00 X44. Z3.
G01 X20. Z0. F0.2
G01 Z-30. F0.2
G01 X44. F0.3
G00 Z5.
M05
G53 G00 X0.
G53 G00 Z0.
M30
%
";
    let target_prof = vec![[15.0, 0.0], [15.0, -30.0]];
    let (rep, _) = verify_final_gcode_with_tools(
        bad_lathe_nc,
        ControllerKind::Fanuc,
        &machine,
        &[tool],
        &stock,
        None,
        None,
        Some(&target_prof),
        0.02,
        &[],
        &[],
    );
    assert_eq!(rep.status, ReleaseGateStatus::Fail);
    assert!(
        rep.fail_reasons.iter().any(|r| r.contains("LATHE_PART_GOUGE")),
        "Expected LATHE_PART_GOUGE in {:?}",
        rep.fail_reasons
    );

    // 2. Multi-tool drill gouge into solid plate (no hole at X=0, Y=0)
    let solid_block = make_box(
        40.0,
        40.0,
        15.0,
        Frame3D::from_axes(Vec3::new(-20.0, -20.0, -15.0), None, None),
    )
    .unwrap();
    let solid_step = export_solid_to_step_bytes(&solid_block).unwrap();
    let mesh = BrepRegistry::new_with_builtins()
        .load_by_extension("step", &solid_step, 0.1)
        .unwrap();
    let mill_machine = MachineConfig::default();
    let mill_stock = StockSpec::Box {
        x_min: -25.0,
        x_max: 25.0,
        y_min: -25.0,
        y_max: 25.0,
        z_min: -17.0,
        z_max: 1.0,
    };
    let t1 = ToolSpec {
        number: 1,
        offset: 1,
        tool_type: ToolType::FaceMill,
        diameter: 20.0,
        ..ToolSpec::default()
    };
    let t2 = ToolSpec {
        number: 2,
        offset: 2,
        tool_type: ToolType::Drill,
        diameter: 8.0,
        flute_length: 30.0,
        ..ToolSpec::default()
    };
    let bad_drill_nc = "\
%
O2002 (DRILL GOUGE SOLID)
G17 G21 G40 G49 G80 G90 G94
T02 M06
G54 G00 X0. Y0.
G43 H02 Z20.
S1500 M03
G81 X0. Y0. Z-10. R3. F150.
G80
G00 Z20.
M05
G49
G53 G00 Z0.
M30
%
";
    let (rep2, _) = verify_final_gcode_with_tools(
        bad_drill_nc,
        ControllerKind::Fanuc,
        &mill_machine,
        &[t1, t2],
        &mill_stock,
        Some(&mesh),
        None,
        None,
        0.02,
        &[],
        &[],
    );
    assert_eq!(rep2.status, ReleaseGateStatus::Fail);
    assert!(rep2.bvh_gouge_count > 0);
}

#[cfg(feature = "server")]
#[tokio::test]
async fn test_http_v2_step_to_gcode_cad_to_gcode_and_mcp_cam_v2() {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use opencam_core::server::build_router;
    use serde_json::{json, Value};
    use tower::ServiceExt;

    let app = build_router();
    let shaft_step = build_synthetic_stepped_shaft_step();

    // 1. Raw STEP bytes POST /api/v2/step_to_gcode?controller=sinumerik
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v2/step_to_gcode?controller=sinumerik")
                .header("content-type", "application/octet-stream")
                .body(Body::from(shaft_step.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap();
    let j: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["release_gate"], "PASS");
    assert_eq!(j["controller"], "sinumerik");
    assert_eq!(j["collisions"], 0);
    assert_eq!(j["gouges"], 0);
    assert!(j["gcode"].as_str().unwrap().contains("CYCLE95"));

    // 2. JSON step_text POST /api/v2/step_to_gcode (Fanuc)
    let step_text = String::from_utf8(shaft_step).unwrap();
    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v2/step_to_gcode")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "step_text": step_text,
                        "controller": "fanuc"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    let body2 = axum::body::to_bytes(resp2.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap();
    let j2: Value = serde_json::from_slice(&body2).unwrap();
    assert_eq!(j2["release_gate"], "PASS");
    assert!(j2["gcode"].as_str().unwrap().contains("G71"));

    // 3. POST /api/v2/cad_to_gcode (boolean_cut)
    let resp3 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v2/cad_to_gcode")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "controller": "haas",
                        "cad": {
                            "op": "boolean_cut",
                            "a": { "op": "box", "sx": 60.0, "sy": 40.0, "sz": 14.0, "origin": [-30.0, -20.0, 0.0] },
                            "b": { "op": "cylinder", "radius": 6.0, "height": 20.0, "origin": [0.0, 0.0, -2.0] }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp3.status(), StatusCode::OK);
    let body3 = axum::body::to_bytes(resp3.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap();
    let j3: Value = serde_json::from_slice(&body3).unwrap();
    assert_eq!(j3["release_gate"], "PASS");
    assert_eq!(j3["controller"], "haas");

    // 4. MCP tools/list & tools/call cam_v2_step_to_gcode
    let plate_step = String::from_utf8(build_synthetic_prismatic_plate_with_holes_step()).unwrap();
    let mcp_call = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {
                            "name": "cam_v2_step_to_gcode",
                            "arguments": {
                                "step_text": plate_step,
                                "controller": "okuma"
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mcp_call.status(), StatusCode::OK);
    let body4 = axum::body::to_bytes(mcp_call.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap();
    let j4: Value = serde_json::from_slice(&body4).unwrap();
    assert_eq!(j4["result"]["isError"], false);
    assert_eq!(j4["result"]["structuredContent"]["release_gate"], "PASS");
    assert_eq!(j4["result"]["structuredContent"]["controller"], "okuma");

    // Verify boolean_cut via openbrep direct call also stays consistent
    let a = make_box(40.0, 40.0, 12.0, Frame3D::from_axes(Vec3::ZERO, None, None)).unwrap();
    let b = make_cylinder(
        5.0,
        16.0,
        Frame3D::from_axes(Vec3::new(20.0, 20.0, -2.0), None, None),
    )
    .unwrap();
    let cut_s = boolean_cut(&a, &b).unwrap();
    let cut_step = export_solid_to_step_bytes(&cut_s).unwrap();
    let cut_res = step_to_gcode(&cut_step, "mazak", &StepToGcodeOptions::default()).unwrap();
    assert_eq!(cut_res.release_gate, ReleaseGateStatus::Pass);
}
