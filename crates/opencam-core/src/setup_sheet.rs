//! GOST-compliant CNC Setup Sheet generator (JSON + clean technical HTML, 0% Python).

use serde::{Deserialize, Serialize};

use crate::model::{
    ClProgram, ControllerKind, MachineConfig, ReleaseGateReport, ReleaseGateStatus, StockSpec,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupSheetToolRow {
    pub tool_number: u32,
    pub tool_offset: u32,
    pub name: String,
    pub diameter_mm: f64,
    pub flute_length_mm: f64,
    pub operation_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupSheetDocument {
    pub standard: String,
    pub engine: String,
    pub program_number: u32,
    pub setup_name: String,
    pub controller: String,
    pub wcs_code: String,
    pub machine_kind: String,
    pub stock_summary: String,
    pub release_gate: ReleaseGateStatus,
    pub motion_blocks: usize,
    pub removed_volume_mm3: f64,
    pub removal_percent: f64,
    pub tools: Vec<SetupSheetToolRow>,
    pub fail_reasons: Vec<String>,
    pub warnings: Vec<String>,
}

fn stock_summary(stock: &StockSpec) -> String {
    match *stock {
        StockSpec::Box {
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            z_max,
        } => format!(
            "Box {:.1} x {:.1} x {:.1} mm (X[{:.1}..{:.1}] Y[{:.1}..{:.1}] Z[{:.1}..{:.1}])",
            x_max - x_min,
            y_max - y_min,
            z_max - z_min,
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            z_max
        ),
        StockSpec::Cylinder {
            z_min,
            z_max,
            outer_radius,
            inner_radius,
        } => format!(
            "Cylinder D{:.1} x L{:.1} mm (ID={:.1} mm)",
            outer_radius * 2.0,
            z_max - z_min,
            inner_radius * 2.0
        ),
        StockSpec::HexBar {
            z_min,
            z_max,
            apothem,
            ..
        } => format!(
            "Hex Bar S{:.1} x L{:.1} mm",
            apothem * 2.0,
            z_max - z_min
        ),
    }
}

pub fn build_setup_sheet(
    program: &ClProgram,
    controller: ControllerKind,
    machine: &MachineConfig,
    stock: &StockSpec,
    gate: &ReleaseGateReport,
) -> (SetupSheetDocument, String) {
    let tools: Vec<SetupSheetToolRow> = program
        .operations
        .iter()
        .map(|op| SetupSheetToolRow {
            tool_number: op.tool.number,
            tool_offset: op.tool.offset,
            name: op.tool.name.clone(),
            diameter_mm: op.tool.diameter,
            flute_length_mm: op.tool.flute_length,
            operation_name: op.name.clone(),
        })
        .collect();

    let doc = SetupSheetDocument {
        standard: "GOST 3.1404-86 / CNC Setup Sheet".to_string(),
        engine: "opencam-core-rust".to_string(),
        program_number: program.program_number,
        setup_name: program.setup_name.clone(),
        controller: controller.display_name().to_string(),
        wcs_code: program.wcs_code.clone(),
        machine_kind: format!("{:?}", machine.kind),
        stock_summary: stock_summary(stock),
        release_gate: gate.status,
        motion_blocks: gate.motion_blocks,
        removed_volume_mm3: gate.removed_volume_mm3,
        removal_percent: gate.removal_percent,
        tools,
        fail_reasons: gate.fail_reasons.clone(),
        warnings: gate.warnings.clone(),
    };

    let html = render_gost_html(&doc);
    (doc, html)
}

fn esc_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn render_gost_html(doc: &SetupSheetDocument) -> String {
    let gate_label = match doc.release_gate {
        ReleaseGateStatus::Pass => "PASS",
        ReleaseGateStatus::Fail => "FAIL",
    };

    let mut rows = String::new();
    for (idx, t) in doc.tools.iter().enumerate() {
        rows.push_str(&format!(
            "<tr><td>{}</td><td>T{:02} / H{:02}</td><td>{}</td><td>{:.2}</td><td>{:.1}</td><td>{}</td></tr>\n",
            idx + 1,
            t.tool_number,
            t.tool_offset,
            esc_html(&t.name),
            t.diameter_mm,
            t.flute_length_mm,
            esc_html(&t.operation_name)
        ));
    }

    let mut notes = String::new();
    if !doc.fail_reasons.is_empty() {
        notes.push_str("<h3>ReleaseGate Blockers</h3><ul>");
        for r in &doc.fail_reasons {
            notes.push_str(&format!("<li>{}</li>", esc_html(r)));
        }
        notes.push_str("</ul>");
    }
    if !doc.warnings.is_empty() {
        notes.push_str("<h3>Technological Warnings</h3><ul>");
        for w in &doc.warnings {
            notes.push_str(&format!("<li>{}</li>", esc_html(w)));
        }
        notes.push_str("</ul>");
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Карта наладки ЧПУ O{prog:04} — {setup}</title>
<style>
body {{ font-family: "Times New Roman", serif; background: #ffffff; color: #000000; margin: 20px; }}
h1 {{ font-size: 16pt; margin: 0 0 8px 0; text-transform: uppercase; }}
h2 {{ font-size: 12pt; margin: 14px 0 6px 0; }}
table {{ width: 100%; border-collapse: collapse; margin-bottom: 12px; font-size: 10.5pt; }}
th, td {{ border: 1px solid #000000; padding: 4px 6px; text-align: left; vertical-align: top; }}
th {{ font-weight: bold; }}
</style>
</head>
<body>
<h1>Технологическая карта наладки ЧПУ ({std})</h1>
<table>
<tr><th>Программа</th><td>O{prog:04} ({setup})</td><th>Стойка ЧПУ</th><td>{ctrl}</td></tr>
<tr><th>Нулевая точка (WCS)</th><td>{wcs}</td><th>Тип станка</th><td>{mkind}</td></tr>
<tr><th>Заготовка</th><td colspan="3">{stock}</td></tr>
<tr><th>Статус ReleaseGate</th><td><strong>{gate}</strong></td><th>Съём металла</th><td>{rem_vol:.1} мм³ ({rem_pct:.1}%), кадров: {blks}</td></tr>
</table>
<h2>Ведомость режущего инструмента и переходов</h2>
<table>
<thead><tr><th>№</th><th>Инструмент</th><th>Наименование</th><th>D, мм</th><th>L реж., мм</th><th>Переход</th></tr></thead>
<tbody>
{rows}</tbody>
</table>
{notes}
</body>
</html>
"#,
        prog = doc.program_number,
        setup = esc_html(&doc.setup_name),
        std = esc_html(&doc.standard),
        ctrl = esc_html(&doc.controller),
        wcs = esc_html(&doc.wcs_code),
        mkind = esc_html(&doc.machine_kind),
        stock = esc_html(&doc.stock_summary),
        gate = gate_label,
        rem_vol = doc.removed_volume_mm3,
        rem_pct = doc.removal_percent,
        blks = doc.motion_blocks,
        rows = rows,
        notes = notes
    )
}
