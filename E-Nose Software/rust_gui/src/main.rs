#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod icons;
mod protocol;
mod theme;
mod views;

fn main() -> eframe::Result {
    app::run()
}
