use crate::theme::ACCENT;
use eframe::egui::{self, Color32, Pos2, Rect, TextureHandle, Vec2};

const ART: &[u8; 384 * 384 * 4] = include_bytes!(concat!(env!("OUT_DIR"), "/brand-384.rgba"));
const ICON: &[u8; 64 * 64 * 4] = include_bytes!(concat!(env!("OUT_DIR"), "/brand-64.rgba"));

pub fn artwork(ctx: &egui::Context) -> TextureHandle {
    ctx.load_texture(
        "E-Nose artwork",
        egui::ColorImage::from_rgba_unmultiplied([384, 384], ART),
        egui::TextureOptions::LINEAR,
    )
}

pub fn mark(ui: &mut egui::Ui, texture: &TextureHandle) {
    ui.image((texture.id(), Vec2::splat(34.0)));
}

pub fn overview_background(ui: &egui::Ui, texture: &TextureHandle, height: f32) {
    let width = ui.available_width();
    if width < 520.0 {
        return;
    }

    let area = Rect::from_min_size(ui.cursor().min, Vec2::new(width, height));
    let side = height - 4.0;
    let image_rect = Rect::from_min_size(
        Pos2::new(area.right() - side - 16.0, area.top() + 2.0),
        Vec2::splat(side),
    );
    ui.painter().with_clip_rect(area).image(
        texture.id(),
        image_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::from_white_alpha(172),
    );
}

pub fn window_icon() -> egui::IconData {
    egui::IconData {
        rgba: ICON.to_vec(),
        width: 64,
        height: 64,
    }
}

pub fn connected(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.0, ACCENT);
}
