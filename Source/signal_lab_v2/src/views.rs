use crate::protocol::{Analysis, Chart, Table};
use crate::theme::{self, ACCENT, EDGE, INK, MUTED, SURFACE};
use eframe::egui::{self, Id, RichText, TextureHandle, Vec2};
use egui_plot::{AxisHints, Legend, Line, Plot, PlotImage, PlotPoint, PlotPoints, Points, VLine};
use serde_json::Value;
use std::collections::HashMap;

pub const PAGES: [(&str, &str); 14] = [
    ("overview", "Overview"),
    ("explorer", "Dataset Explorer"),
    ("quality", "Data Quality"),
    ("operations", "Signal Operations"),
    ("convolution", "Convolution Lab"),
    ("filter", "Digital Filter Lab"),
    ("frequency", "Frequency Analysis"),
    ("features", "Feature Analysis"),
    ("pca", "PCA Visualization"),
    ("specific", "Dataset-Specific"),
    ("drift", "Drift Compensation"),
    ("models", "Classification & Reg."),
    ("validation", "Validation Center"),
    ("export", "Export Results"),
];

pub const NAVIGATION: [(&str, &[&str]); 6] = [
    ("Overview", &["overview"]),
    ("Dataset", &["explorer", "quality", "specific"]),
    (
        "Pemrosesan",
        &["operations", "convolution", "filter", "frequency"],
    ),
    ("Analisis", &["features", "pca", "drift", "models"]),
    ("Validation Center", &["validation"]),
    ("Export Results", &["export"]),
];

pub fn page_label(page: &str) -> &str {
    PAGES
        .iter()
        .find(|(id, _)| *id == page)
        .map_or(page, |(_, label)| *label)
}

pub fn status(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).color(MUTED).size(13.0));
}

pub fn number(value: Option<f64>) -> String {
    match value {
        Some(x) if x.abs() >= 10_000. || (x != 0. && x.abs() < 0.0001) => format!("{x:.4e}"),
        Some(x) => format!("{x:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into(),
        None => "—".into(),
    }
}

pub fn metrics(ui: &mut egui::Ui, analysis: &Analysis) {
    for (key, value) in &analysis.metrics {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(key.replace('_', " ")).size(12.0).color(MUTED));
            ui.label(RichText::new(number(*value)).strong().color(INK));
        });
    }
}

pub fn filter_metrics(ui: &mut egui::Ui, analysis: &Analysis) {
    let items = [
        ("Residual RMSE", "residual_rmse", ACCENT),
        ("Rasio kekasaran", "roughness_ratio", INK),
        ("Perubahan AUC (%)", "auc_change_pct", INK),
    ];
    egui::Frame::new()
        .fill(SURFACE)
        .stroke(egui::Stroke::new(1.0_f32, EDGE))
        .corner_radius(8)
        .inner_margin(egui::Margin::symmetric(14, 9))
        .show(ui, |ui| {
            ui.columns(items.len(), |columns| {
                for (ui, (label, key, color)) in columns.iter_mut().zip(items) {
                    status(ui, label);
                    ui.label(
                        RichText::new(number(analysis.metrics.get(key).copied().flatten()))
                            .color(color)
                            .size(20.)
                            .strong(),
                    );
                }
            });
        });
}

fn cell(value: &Value) -> String {
    match value {
        Value::Null => "—".into(),
        Value::String(text) => text.to_owned(),
        Value::Number(n) if n.is_f64() => number(n.as_f64()),
        _ => value.to_string(),
    }
}

pub fn table(ui: &mut egui::Ui, table: &Table) {
    theme::card().show(ui, |ui| {
        ui.label(RichText::new(&table.name).strong().size(17.));
        status(
            ui,
            &format!(
                "{} dari {} baris · ekspor mencakup semua baris",
                table.rows.len(),
                table.total
            ),
        );
        egui::ScrollArea::both()
            .id_salt(("table", &table.name))
            .max_height(420.)
            .show(ui, |ui| {
                egui::Grid::new(("grid", &table.name))
                    .striped(true)
                    .spacing([15., 7.])
                    .show(ui, |ui| {
                        for header in &table.columns {
                            ui.label(RichText::new(header).strong());
                        }
                        ui.end_row();
                        for row in &table.rows {
                            for value in row {
                                ui.label(cell(value));
                            }
                            ui.end_row();
                        }
                    });
            });
    });
}

pub fn chart(
    ui: &mut egui::Ui,
    chart: &Chart,
    height: f32,
    salt: u64,
    textures: &mut HashMap<String, TextureHandle>,
) {
    theme::card().show(ui, |ui| {
        ui.label(RichText::new(&chart.title).strong().size(17.));
        let mut plot = Plot::new((salt, &chart.title))
            .height(height)
            .custom_x_axes(vec![AxisHints::new_x()
                .label(&chart.xlabel)
                .label_spacing(54.0..=55.0)])
            .custom_y_axes(vec![AxisHints::new_y()
                .label(&chart.ylabel)
                .label_spacing(26.0..=27.0)])
            .grid_spacing(24.0..=400.0)
            .show_axes(true)
            .show_grid(true);
        if chart.xlabel.starts_with("Sumbu (") {
            plot = plot.link_axis(Id::new((salt, "rekaman")), [true, false]);
        }
        if !chart.series.is_empty() {
            plot = plot.legend(Legend::default());
        }
        plot.show(ui, |plot_ui| {
            if let Some(heat) = &chart.heatmap {
                let texture = textures.entry(chart.title.clone()).or_insert_with(|| {
                    plot_ui.ctx().load_texture(
                        &chart.title,
                        egui::ColorImage::from_rgb([heat.width, heat.height], &heat.rgb),
                        egui::TextureOptions::NEAREST,
                    )
                });
                let [x0, x1, y0, y1] = heat.extent;
                plot_ui.image(PlotImage::new(
                    texture.id(),
                    PlotPoint::new((x0 + x1) / 2., (y0 + y1) / 2.),
                    Vec2::new((x1 - x0) as f32, (y1 - y0) as f32),
                ));
            }
            for series in &chart.series {
                let color = theme::trace_color(&series.color);
                let points = series.points.iter().map(|point| match point {
                    [Some(x), Some(y)] => [*x, *y],
                    _ => [f64::NAN, f64::NAN],
                });
                if chart.kind == "scatter" || series.label == "Spike" {
                    let data: PlotPoints = points
                        .filter(|p| p[0].is_finite() && p[1].is_finite())
                        .collect();
                    plot_ui.points(
                        Points::new(data)
                            .name(&series.label)
                            .color(color)
                            .radius(3.4_f32),
                    );
                } else {
                    let data: Vec<[f64; 2]> = points.collect();
                    for segment in data
                        .split(|p| !p[0].is_finite() || !p[1].is_finite())
                        .filter(|s| !s.is_empty())
                    {
                        if segment.len() == 1 {
                            plot_ui.points(
                                Points::new(PlotPoints::from(segment.to_vec()))
                                    .name(&series.label)
                                    .color(color),
                            );
                        } else {
                            plot_ui.line(
                                Line::new(segment.to_vec())
                                    .name(&series.label)
                                    .color(color)
                                    .width(1.6_f32),
                            );
                        }
                    }
                }
            }
            for (x, phase) in &chart.marks {
                plot_ui.vline(VLine::new(*x).name(phase).color(MUTED));
            }
        });
        if let Some(heat) = &chart.heatmap {
            status(ui, &format!("Skala Viridis · {}", heat.scale));
        }
    });
}
