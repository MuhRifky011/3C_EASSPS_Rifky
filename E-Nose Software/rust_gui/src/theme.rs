use eframe::egui::{self, Color32, Stroke, Vec2};

pub const INK: Color32 = Color32::from_rgb(232, 238, 244);
pub const MUTED: Color32 = Color32::from_rgb(174, 186, 199);
pub const ACCENT: Color32 = Color32::from_rgb(141, 189, 235);
const ACCENT_INK: Color32 = Color32::from_rgb(16, 29, 43);
pub const SELECTED: Color32 = Color32::from_rgb(39, 55, 72);
pub const GROUND: Color32 = Color32::from_rgb(20, 23, 26);
pub const SECONDARY: Color32 = Color32::from_rgb(26, 30, 34);
pub const SURFACE: Color32 = Color32::from_rgb(30, 35, 40);
const FIELD: Color32 = Color32::from_rgb(38, 45, 52);
pub const EDGE: Color32 = Color32::from_rgb(63, 73, 83);
const FIELD_EDGE: Color32 = Color32::from_rgb(116, 135, 155);
pub const ERROR: Color32 = Color32::from_rgb(255, 160, 161);
pub const WARNING: Color32 = Color32::from_rgb(255, 203, 148);
pub const WARNING_SURFACE: Color32 = Color32::from_rgb(56, 42, 31);

pub fn setup(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.override_text_color = Some(INK);
    style.visuals.panel_fill = GROUND;
    style.visuals.window_fill = SURFACE;
    style.visuals.extreme_bg_color = GROUND;
    style.visuals.faint_bg_color = SECONDARY;
    style.visuals.hyperlink_color = ACCENT;
    style.visuals.error_fg_color = ERROR;
    style.visuals.warn_fg_color = WARNING;
    style.visuals.selection.bg_fill = SELECTED;
    style.visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    style.visuals.widgets.inactive.bg_fill = FIELD;
    style.visuals.widgets.inactive.weak_bg_fill = FIELD;
    style.visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, FIELD_EDGE);
    style.visuals.widgets.hovered.bg_fill = SELECTED;
    style.visuals.widgets.hovered.weak_bg_fill = SELECTED;
    style.visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    style.visuals.widgets.active.bg_fill = SELECTED;
    style.visuals.widgets.active.weak_bg_fill = SELECTED;
    style.visuals.widgets.active.bg_stroke = Stroke::new(1.6_f32, ACCENT);
    style.visuals.widgets.open.bg_fill = SELECTED;
    style.visuals.widgets.open.weak_bg_fill = SELECTED;
    style.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, EDGE);
    style.visuals.widgets.noninteractive.fg_stroke.color = INK;
    style.visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(6);
    style.visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(6);
    style.visuals.widgets.active.corner_radius = egui::CornerRadius::same(6);
    style.visuals.widgets.open.corner_radius = egui::CornerRadius::same(6);
    style
        .text_styles
        .insert(egui::TextStyle::Heading, egui::FontId::proportional(26.0));
    style
        .text_styles
        .insert(egui::TextStyle::Body, egui::FontId::proportional(15.0));
    style.spacing.button_padding = Vec2::new(11.0, 6.0);
    style.spacing.item_spacing = Vec2::new(12.0, 8.0);
    ctx.set_style(style);
}

pub fn card() -> egui::Frame {
    egui::Frame::new()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0_f32, EDGE))
        .inner_margin(egui::Margin::same(15))
        .corner_radius(9)
}

pub fn primary(label: &str) -> egui::Button<'_> {
    egui::Button::new(egui::RichText::new(label).strong().color(ACCENT_INK))
        .fill(ACCENT)
        .min_size(Vec2::new(0.0, 34.0))
}

pub fn trace_color(text: &str) -> Color32 {
    // Translate the worker's white-export colors for the on-screen plot.
    let rgb = match u32::from_str_radix(text.trim_start_matches('#'), 16) {
        Ok(0x59696b) => 0xa4b0be, // Raw
        Ok(0x245d92) => 0x85c3f2, // Cleaned
        Ok(0x086b64) => 0x75c8b3, // Filtered
        Ok(0xa85120) => 0xf2ac76, // Residual
        Ok(0x97363b) => 0xf0858c, // Outlier
        Ok(0x784675) => 0xc6a3d7,
        Ok(0x526868) => 0x91bac2,
        Ok(0x484a82) => 0xaaa4de,
        Ok(rgb) => rgb,
        Err(_) => return ACCENT,
    };
    Color32::from_rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
}
