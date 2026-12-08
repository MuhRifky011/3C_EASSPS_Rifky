use crate::icons;
use crate::protocol::{self, Analysis, Dataset, Detail, Event, ImportReport, Named, Worker};
use crate::theme::{
    self, ACCENT, EDGE, ERROR, INK, MUTED, SECONDARY, SELECTED, SURFACE, WARNING, WARNING_SURFACE,
};
use crate::views::{self, NAVIGATION};
use eframe::egui::{self, RichText, TextureHandle, Vec2};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;

const EDITION: &str = "E-Nose Signal Processing";

#[derive(Serialize)]
struct Options {
    dataset: String,
    page: String,
    method: String,
    record: usize,
    channel: usize,
    other_channel: usize,
    filter: String,
    window: usize,
    sigma: f64,
    polyorder: usize,
    order: usize,
    cutoff: f64,
    cutoff_high: f64,
    zero_phase: bool,
    hampel_sigma: f64,
    baseline: String,
    baseline_n: usize,
    correct_spikes: bool,
    exposure_start: usize,
    recovery_start: usize,
    weight: f64,
    kernel: String,
    mode: String,
    boundary: String,
    window_type: String,
    nfft: usize,
    segment: usize,
    overlap: f64,
    folds: usize,
    neighbors: usize,
    alpha: f64,
    feature_bins: usize,
    records_limit: usize,
    channels_limit: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            dataset: "beef".into(),
            page: "overview".into(),
            method: "".into(),
            record: 0,
            channel: 0,
            other_channel: 1,
            filter: "gaussian".into(),
            window: 11,
            sigma: 2.,
            polyorder: 2,
            order: 4,
            cutoff: 0.05,
            cutoff_high: 0.15,
            zero_phase: true,
            hampel_sigma: 3.,
            baseline: "none".into(),
            baseline_n: 10,
            correct_spikes: true,
            exposure_start: 0,
            recovery_start: 0,
            weight: 0.5,
            kernel: "0.25, 0.5, 0.25".into(),
            mode: "same".into(),
            boundary: "reflect".into(),
            window_type: "hann".into(),
            nfft: 0,
            segment: 128,
            overlap: 0.5,
            folds: 5,
            neighbors: 3,
            alpha: 1.,
            feature_bins: 4,
            records_limit: 0,
            channels_limit: 0,
        }
    }
}

pub struct Workstation {
    open_frames: u8,
    worker: Option<Worker>,
    connected: bool,
    datasets: Vec<Dataset>,
    filters: Vec<Named>,
    detail: Detail,
    analysis: Option<Analysis>,
    export_result: Option<(u64, String)>,
    exported: Option<Value>,
    opts: Options,
    generation: u64,
    active: u64,
    clock: u64,
    busy: bool,
    reading: bool,
    importing: bool,
    pick_requested: bool,
    preview_after_import: bool,
    import_feedback: Option<(String, Vec<String>)>,
    message: String,
    error: bool,
    show_navigation: bool,
    inspector: bool,
    table_view: bool,
    table_index: usize,
    explorer_query: String,
    plot_view: usize,
    brand_artwork: TextureHandle,
    textures: HashMap<String, TextureHandle>,
}

impl Workstation {
    pub fn new(ctx: &egui::Context) -> Self {
        theme::setup(ctx);
        Self {
            open_frames: 0,
            worker: None,
            connected: false,
            datasets: Vec::new(),
            filters: Vec::new(),
            detail: Detail::default(),
            analysis: None,
            export_result: None,
            exported: None,
            opts: Options::default(),
            generation: 0,
            active: 0,
            clock: 0,
            busy: false,
            reading: false,
            importing: false,
            pick_requested: false,
            preview_after_import: false,
            import_feedback: None,
            message: "Menyiapkan mesin Python…".into(),
            error: false,
            show_navigation: true,
            inspector: true,
            table_view: false,
            table_index: 0,
            explorer_query: String::new(),
            plot_view: 0,
            brand_artwork: icons::artwork(ctx),
            textures: HashMap::new(),
        }
    }

    fn item(&self) -> Option<&Dataset> {
        self.datasets
            .iter()
            .find(|item| item.id == self.opts.dataset)
    }

    fn allowed(&self, page: &str) -> bool {
        matches!(page, "overview" | "export")
            || self
                .item()
                .is_some_and(|item| item.capabilities.iter().any(|id| id == page))
    }

    fn methods(&self) -> Vec<(&'static str, &'static str)> {
        match self.opts.page.as_str() {
            "operations" => vec![
                ("add", "Penjumlahan"),
                ("subtract", "Pengurangan"),
                ("multiply", "Perkalian"),
                ("weighted", "Bobot"),
                ("difference", "Selisih sampel"),
                ("derivative", "Turunan per satuan sumbu"),
                ("autocorrelation", "Autokorelasi"),
            ],
            "frequency" => {
                let mut methods = vec![("fft", "FFT berjendela"), ("dft", "DFT manual")];
                if self.opts.dataset != "explosives" {
                    methods.push(("welch", "Welch PSD"));
                    if self.opts.dataset != "staircase" && self.detail.unit != "V" {
                        methods.push(("stft", "STFT"));
                    }
                }
                methods
            }
            "drift" => vec![
                ("additive", "Additive"),
                ("ratio", "Ratio"),
                ("affine", "Affine"),
            ],
            "models" => [("lda", "LDA"), ("knn", "k-NN"), ("ridge", "Ridge")]
                .into_iter()
                .filter(|(id, _)| {
                    self.item()
                        .is_some_and(|d| d.outcome.iter().any(|available| available == id))
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    fn use_page(&mut self, page: &str) {
        if self.opts.page == page || !self.allowed(page) {
            return;
        }
        self.opts.page = page.into();
        self.table_view = false;
        self.table_index = 0;
        self.plot_view = 0;
        if !self.reading && !self.importing {
            self.active = 0;
            self.busy = false;
            self.error = false;
            self.message = "Siap".into();
        }
        if page != "export" {
            self.analysis = None;
        }
        if page != "explorer" {
            self.preview_after_import = false;
        }
        self.opts.method = self.methods().first().map_or("", |(id, _)| id).into();
    }

    fn request(&mut self, body: Value) {
        if !self.connected {
            return;
        }
        self.clock += 1;
        self.active = self.clock;
        let mut body = body;
        body["request_id"] = json!(self.active);
        body["dataset_generation"] = json!(self.generation);
        self.error = false;
        self.busy = self
            .worker
            .as_ref()
            .is_some_and(|worker| worker.requests.send(body).is_ok());
        if !self.busy {
            self.message = "Koneksi Python terputus.".into();
            self.error = true;
        }
    }

    fn describe(&mut self) {
        self.message = "Membuka rekaman…".into();
        self.request(
            json!({"action":"describe","dataset":self.opts.dataset,"record":self.opts.record}),
        );
        self.reading = self.busy;
    }

    fn change_dataset(&mut self, id: String) {
        if self.importing || self.opts.dataset == id {
            return;
        }
        self.preview_after_import = false;
        self.opts.dataset = id;
        self.generation += 1;
        self.detail = Detail::default();
        self.analysis = None;
        self.export_result = None;
        self.exported = None;
        self.opts.record = 0;
        self.opts.channel = 0;
        self.opts.other_channel = 1;
        self.opts.exposure_start = 0;
        self.opts.recovery_start = 0;
        self.opts.filter = "gaussian".into();
        if !self.allowed(&self.opts.page) {
            self.use_page("overview");
        } else {
            self.opts.method = self.methods().first().map_or("", |(id, _)| id).into();
        }
        self.describe();
    }

    fn change_record(&mut self, index: usize) {
        if self.importing || index == self.opts.record {
            return;
        }
        self.preview_after_import = false;
        self.opts.record = index;
        self.analysis = None;
        self.opts.channel = 0;
        self.opts.other_channel = 1;
        self.opts.exposure_start = 0;
        self.opts.recovery_start = 0;
        self.describe();
    }

    fn analyze(&mut self) {
        self.message = "Menghitung dengan Python…".into();
        self.request(json!({"action":"analyze","options":self.opts}));
    }

    fn open_dataset(&mut self, id: String) {
        self.change_dataset(id);
        self.use_page("explorer");
        if self.detail.channels.is_empty() && !self.reading {
            self.describe();
        }
    }

    fn can_import(&self) -> bool {
        self.connected && !self.busy
    }

    #[cfg(windows)]
    fn choose_files(&mut self, frame: &eframe::Frame) {
        if let Some(paths) = rfd::FileDialog::new()
            .set_title("Tambah dataset eksternal")
            .set_parent(frame)
            .add_filter("Dataset CSV / XLSX / ZIP", &["csv", "xlsx", "zip"])
            .pick_files()
        {
            self.import_feedback = None;
            self.message = "Menyiapkan impor dataset…".into();
            self.request(json!({"action":"import","paths":paths}));
            self.importing = self.busy;
        }
    }

    #[cfg(not(windows))]
    fn choose_files(&mut self, _frame: &eframe::Frame) {
        self.import_feedback = Some(("Pemilih berkas tersedia di Windows.".into(), Vec::new()));
    }

    fn finish_import(&mut self, report: ImportReport) {
        self.datasets = report.datasets;
        let added = report
            .imported
            .iter()
            .filter(|item| !item.duplicate)
            .count();
        let mut message = match report.imported.first() {
            Some(item) if report.imported.len() == 1 && item.duplicate => {
                format!("{} sudah ada · {} rekaman", item.name, item.records)
            }
            Some(item) if report.imported.len() == 1 => {
                format!("{} ditambahkan · {} rekaman", item.name, item.records)
            }
            Some(_) => format!(
                "{added} dataset ditambahkan · {} sudah ada",
                report.imported.len() - added
            ),
            None => "Impor belum menghasilkan dataset.".into(),
        };
        if report.module_datasets > 0 {
            let modules = format!("{} dataset modul tersedia", report.module_datasets);
            message = if report.imported.is_empty() {
                modules
            } else {
                format!("{message} · {modules}")
            };
        }
        self.import_feedback = Some((message, report.warnings));
        if let Some(first) = report.imported.first() {
            self.open_dataset(first.id.clone());
            if self.reading {
                self.preview_after_import = true;
            } else if !self.detail.channels.is_empty() {
                self.analyze();
            }
        } else if report.module_datasets > 0 {
            self.message = "Pilih dataset modul dari daftar.".into();
        } else {
            self.message = "Periksa detail impor.".into();
        }
    }

    fn apply_event(&mut self, event: Event) {
        if event.event == "ready" {
            self.connected = true;
            self.datasets = event.datasets;
            self.filters = event.filters;
            let dataset = self
                .item()
                .filter(|item| item.available)
                .or_else(|| self.datasets.iter().find(|item| item.available));
            if let Some(dataset) = dataset {
                self.opts.dataset = dataset.id.clone();
                self.describe();
            } else {
                self.opts.dataset.clear();
                self.message = "Belum ada dataset.".into();
                self.error = false;
            }
            return;
        }
        if event.event == "disconnected" {
            self.connected = false;
            self.busy = false;
            self.reading = false;
            self.importing = false;
            self.preview_after_import = false;
            self.error = true;
            self.message = event.message;
            return;
        }
        if !protocol::current_event(&event, self.generation, self.active) {
            return;
        }
        self.busy = event.event == "progress";
        if !self.busy {
            self.reading = false;
            self.importing = false;
        }
        match event.event.as_str() {
            "progress" => self.message = event.message,
            "describe" => match serde_json::from_value(event.value) {
                Ok(detail) => {
                    self.detail = detail;
                    self.message = "Rekaman siap".into();
                    let methods = self.methods();
                    if !methods.is_empty() && !methods.iter().any(|(id, _)| *id == self.opts.method)
                    {
                        self.opts.method = methods[0].0.into();
                    }
                    if std::mem::take(&mut self.preview_after_import)
                        && self.opts.page == "explorer"
                    {
                        self.analyze();
                    }
                }
                Err(error) => self.incompatible(&error),
            },
            "analyze" => match serde_json::from_value::<Analysis>(event.value) {
                Ok(analysis) => {
                    self.export_result = Some((event.request_id, analysis.title.clone()));
                    self.table_view = analysis.plots.is_empty();
                    self.table_index = preferred_table(&analysis, &self.opts.page);
                    self.plot_view = 0;
                    self.textures.clear();
                    self.analysis = Some(analysis);
                    self.message = "Analisis selesai".into();
                }
                Err(error) => self.incompatible(&error),
            },
            "export" => {
                self.exported = Some(event.value);
                self.message = "Ekspor selesai".into();
            }
            "import" => match serde_json::from_value(event.value) {
                Ok(report) => self.finish_import(report),
                Err(error) => self.incompatible(&error),
            },
            "error" => {
                self.preview_after_import = false;
                self.message = event.message;
                self.error = true;
            }
            _ => {}
        }
    }

    fn incompatible(&mut self, error: &serde_json::Error) {
        self.error = true;
        self.message = format!("Data worker tidak cocok. {error}");
    }

    fn header(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("header")
            .frame(
                egui::Frame::new()
                    .fill(SURFACE)
                    .stroke(egui::Stroke::new(1.0_f32, EDGE))
                    .inner_margin(egui::Margin::symmetric(18, 9)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    icons::mark(ui, &self.brand_artwork);
                    ui.label(RichText::new(EDITION).size(21.0).strong().color(INK));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.toggle_value(&mut self.inspector, "Parameter").changed() {
                            ctx.request_repaint();
                        }
                        ui.toggle_value(&mut self.show_navigation, "Modul")
                            .on_hover_text("Tampilkan atau sembunyikan navigasi atas");
                        ui.separator();
                        if self.connected {
                            ui.label(RichText::new("Mesin siap").size(13.0).color(ACCENT));
                            icons::connected(ui);
                        } else {
                            views::status(ui, "Mesin Python");
                        }
                    });
                });
                ui.separator();
                let mut next_dataset = None;
                let mut next_record = self.opts.record;
                ui.horizontal_wrapped(|ui| {
                    ui.add_enabled_ui(self.connected && !self.importing, |ui| {
                        ui.horizontal(|ui| {
                            let dataset = self.item().map_or("Pilih dataset", |d| d.name.as_str());
                            labelled(ui, "Dataset");
                            egui::ComboBox::from_id_salt("dataset")
                                .width(219.)
                                .height(360.)
                                .selected_text(short(dataset, 31))
                                .show_ui(ui, |ui| {
                                    for (external, title) in
                                        [(false, "Dataset bawaan"), (true, "Dataset eksternal")]
                                    {
                                        ui.label(RichText::new(title).strong().color(MUTED));
                                        for item in self
                                            .datasets
                                            .iter()
                                            .filter(|item| item.external == external)
                                        {
                                            if ui
                                                .add_enabled(
                                                    item.available,
                                                    egui::Button::new(&item.name)
                                                        .frame(false)
                                                        .selected(item.id == self.opts.dataset),
                                                )
                                                .on_hover_text(&item.description)
                                                .clicked()
                                            {
                                                next_dataset = Some(item.id.clone());
                                                ui.close_menu();
                                            }
                                        }
                                        if !external {
                                            ui.separator();
                                        }
                                    }
                                })
                                .response
                                .on_hover_text(dataset);
                        });
                    });
                    ui.add_enabled_ui(
                        !self.importing && !self.detail.recordings.is_empty(),
                        |ui| {
                            ui.horizontal(|ui| {
                                let record = self
                                    .detail
                                    .recordings
                                    .get(self.opts.record)
                                    .map_or("Pilih rekaman", String::as_str);
                                labelled(ui, "Rekaman");
                                egui::ComboBox::from_id_salt("record")
                                    .width(195.)
                                    .height(360.)
                                    .selected_text(short(record, 27))
                                    .show_ui(ui, |ui| {
                                        for (index, name) in
                                            self.detail.recordings.iter().enumerate()
                                        {
                                            if ui
                                                .selectable_value(&mut next_record, index, name)
                                                .clicked()
                                            {
                                                ui.close_menu();
                                            }
                                        }
                                    })
                                    .response
                                    .on_hover_text(record);
                            });
                        },
                    );
                    ui.separator();
                    ui.add_enabled_ui(self.can_import(), |ui| {
                        ui.menu_button("Tambah dataset", |ui| {
                            if ui.button("Impor CSV / XLSX / ZIP…    Ctrl+O").clicked() {
                                self.pick_requested = true;
                                ui.close_menu();
                            }
                        })
                        .response
                        .on_hover_text("Tambahkan berkas data dari komputer.");
                    });
                    if self.importing {
                        ui.spinner();
                        views::status(ui, "Membaca berkas");
                    }
                });
                if let Some(dataset) = next_dataset {
                    self.change_dataset(dataset);
                } else {
                    self.change_record(next_record);
                }
            });
    }

    fn import_notice(&mut self, ui: &mut egui::Ui) {
        let Some((message, warnings)) = &self.import_feedback else {
            return;
        };
        let mut dismiss = false;
        egui::Frame::new()
            .fill(if warnings.is_empty() {
                SELECTED
            } else {
                WARNING_SURFACE
            })
            .corner_radius(7)
            .inner_margin(egui::Margin::symmetric(12, 7))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(message).color(INK));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        dismiss = ui.small_button("Tutup").clicked();
                    });
                });
                if !warnings.is_empty() {
                    ui.collapsing(format!("Detail impor ({})", warnings.len()), |ui| {
                        for warning in warnings {
                            ui.label(RichText::new(warning).color(WARNING));
                        }
                    });
                }
            });
        if dismiss {
            self.import_feedback = None;
        }
        ui.add_space(7.);
    }

    fn navigation(&mut self, ctx: &egui::Context) {
        if !self.show_navigation {
            return;
        }
        egui::TopBottomPanel::top("modules")
            .frame(
                egui::Frame::new()
                    .fill(SURFACE)
                    .inner_margin(egui::Margin::symmetric(18, 5)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 9.0;
                    for (label, pages) in NAVIGATION {
                        let current = pages.contains(&self.opts.page.as_str());
                        let first_page = pages.iter().copied().find(|page| self.allowed(page));
                        let title = RichText::new(label).color(if current { ACCENT } else { INK });
                        let button = egui::Button::new(title.strong())
                            .min_size(Vec2::new(0.0, 31.0))
                            .frame(true)
                            .selected(current);
                        let response = ui.add_enabled(first_page.is_some(), button);
                        if let Some(page) = first_page.filter(|_| response.clicked() && !current) {
                            self.use_page(page);
                        }
                        response.on_disabled_hover_text(
                            "Bagian ini belum tersedia untuk dataset aktif.",
                        );
                    }
                });
            });
        if let Some((_, pages)) = NAVIGATION
            .iter()
            .find(|(_, pages)| pages.len() > 1 && pages.contains(&self.opts.page.as_str()))
        {
            egui::TopBottomPanel::top("module_pages")
                .frame(
                    egui::Frame::new()
                        .fill(SECONDARY)
                        .inner_margin(egui::Margin::symmetric(18, 5)),
                )
                .show(ctx, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 9.0;
                        for page in *pages {
                            let current = self.opts.page == *page;
                            let title = RichText::new(views::page_label(page))
                                .size(13.0)
                                .color(if current { ACCENT } else { INK });
                            let button = egui::Button::new(title)
                                .min_size(Vec2::new(0.0, 28.0))
                                .frame(true)
                                .selected(current);
                            let response = ui.add_enabled(self.allowed(page), button);
                            if response.clicked() {
                                self.use_page(page);
                            }
                            response.on_disabled_hover_text("Metode dibatasi untuk dataset aktif.");
                        }
                    });
                });
        }
    }

    fn bottom(&self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status")
            .frame(
                egui::Frame::new()
                    .fill(SURFACE)
                    .stroke(egui::Stroke::new(1_f32, EDGE))
                    .inner_margin(egui::Margin::symmetric(14, 7)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let dataset = self.item().map_or("—", |d| d.name.as_str());
                    let channel = self
                        .detail
                        .channels
                        .get(self.opts.channel)
                        .map_or("—", String::as_str);
                    views::status(
                        ui,
                        &format!(
                            "GUI Rust · DSP Python  |  {dataset}  |  {}  |  {channel}  |  {}",
                            short(&self.detail.record, 36),
                            self.detail.unit
                        ),
                    );
                    ui.separator();
                    if self.busy {
                        ui.spinner();
                    }
                    ui.label(
                        RichText::new(short(&self.message, 130))
                            .size(13.)
                            .color(if self.error { ERROR } else { MUTED }),
                    );
                });
            });
    }

    fn setup_controls(&mut self, ui: &mut egui::Ui) {
        let page = self.opts.page.clone();
        let methods = self.methods();
        ui.label(RichText::new("Parameter").size(18.).strong());
        if !self.detail.channels.is_empty() {
            labelled(ui, "Kanal");
            choose_index(ui, "channel", &mut self.opts.channel, &self.detail.channels);
        }
        if !methods.is_empty() {
            labelled(ui, "Metode");
            choose(ui, "method", &mut self.opts.method, &methods);
        }
        if page == "operations"
            && matches!(
                self.opts.method.as_str(),
                "add" | "subtract" | "multiply" | "weighted"
            )
        {
            labelled(ui, "Kanal kedua");
            choose_index(
                ui,
                "other_channel",
                &mut self.opts.other_channel,
                &self.detail.channels,
            );
            if self.opts.method == "weighted" {
                decimal(ui, "Bobot kanal utama", &mut self.opts.weight, 0., 1., 0.01);
            }
        }
        if page == "convolution" {
            labelled(ui, "Koefisien kernel");
            ui.text_edit_singleline(&mut self.opts.kernel);
            labelled(ui, "Mode");
            choose(
                ui,
                "conv_mode",
                &mut self.opts.mode,
                &[("same", "same"), ("full", "full"), ("valid", "valid")],
            );
            labelled(ui, "Batas untuk same");
            choose(
                ui,
                "boundary",
                &mut self.opts.boundary,
                &[("reflect", "Reflect"), ("edge", "Edge"), ("zero", "Zero")],
            );
        }
        if matches!(
            page.as_str(),
            "filter" | "frequency" | "features" | "pca" | "models" | "drift"
        ) {
            let available: Vec<_> = self
                .filters
                .iter()
                .filter(|f| {
                    if self.opts.dataset == "explosives" {
                        matches!(
                            f.id.as_str(),
                            "none"
                                | "moving_average"
                                | "gaussian"
                                | "savgol"
                                | "median"
                                | "hampel"
                                | "trimmed_mean"
                        )
                    } else if self.opts.dataset == "fruit" {
                        !f.id.starts_with("fir-") && !f.id.starts_with("butter-")
                    } else {
                        true
                    }
                })
                .map(|f| (f.id.as_str(), f.name.as_str()))
                .collect();
            labelled(ui, "Filter");
            choose(ui, "filter", &mut self.opts.filter, &available);
            integer(ui, "Jendela", &mut self.opts.window, 3, 301);
            if self.opts.filter == "gaussian" {
                decimal(ui, "Sigma", &mut self.opts.sigma, 0.05, 100., 0.1);
            }
            if self.opts.filter == "savgol" {
                integer(ui, "Orde polinom", &mut self.opts.polyorder, 0, 8);
            }
            if self.opts.filter == "hampel" {
                decimal(
                    ui,
                    "Sigma Hampel",
                    &mut self.opts.hampel_sigma,
                    0.1,
                    20.,
                    0.1,
                );
            }
            if self.opts.filter.starts_with("fir-") || self.opts.filter.starts_with("butter-") {
                decimal(
                    ui,
                    "Cutoff (cycles/sample)",
                    &mut self.opts.cutoff,
                    0.001,
                    0.499,
                    0.002,
                );
                if self.opts.filter.ends_with("bandpass") {
                    decimal(
                        ui,
                        "Cutoff atas",
                        &mut self.opts.cutoff_high,
                        0.001,
                        0.499,
                        0.002,
                    );
                }
                if self.opts.filter.starts_with("butter-") {
                    integer(ui, "Orde Butterworth", &mut self.opts.order, 1, 8);
                }
                ui.checkbox(&mut self.opts.zero_phase, "Fase nol offline");
            }
        }
        if page == "frequency" {
            labelled(ui, "Jendela spektrum");
            choose(
                ui,
                "spectral_window",
                &mut self.opts.window_type,
                &[
                    ("hann", "Hann"),
                    ("hamming", "Hamming"),
                    ("blackman", "Blackman"),
                    ("rectangular", "Rectangular"),
                ],
            );
            if self.opts.method != "dft" {
                integer(ui, "NFFT (0 = otomatis)", &mut self.opts.nfft, 0, 131_072);
            }
            if matches!(self.opts.method.as_str(), "welch" | "stft") {
                integer(ui, "Segmen", &mut self.opts.segment, 4, 8192);
                decimal(ui, "Overlap", &mut self.opts.overlap, 0., 0.99, 0.01);
            }
        }
        if matches!(page.as_str(), "features" | "pca" | "models" | "drift") {
            integer(
                ui,
                "Rekaman (0 = semua)",
                &mut self.opts.records_limit,
                0,
                10000,
            );
            integer(
                ui,
                "Kanal sensor (0 = semua)",
                &mut self.opts.channels_limit,
                0,
                256,
            );
            integer(ui, "Koefisien DFT awal", &mut self.opts.feature_bins, 1, 64);
            if page == "models" {
                integer(ui, "Lipatan GroupKFold", &mut self.opts.folds, 2, 20);
                if self.opts.method == "knn" {
                    integer(ui, "Tetangga", &mut self.opts.neighbors, 1, 49);
                }
                if self.opts.method == "ridge" {
                    decimal(ui, "Alpha", &mut self.opts.alpha, 0., 1000., 0.1);
                }
            }
        }
        ui.collapsing("Cleaning dan fase", |ui| {
            ui.checkbox(&mut self.opts.correct_spikes, "Koreksi spike terisolasi");
            labelled(ui, "Koreksi baseline");
            choose(
                ui,
                "baseline",
                &mut self.opts.baseline,
                &[
                    ("none", "Tanpa koreksi"),
                    ("difference", "Selisih"),
                    ("relative", "Relatif"),
                    ("zscore", "Z-score"),
                ],
            );
            let maximum = self.detail.samples.max(1);
            integer(ui, "Sampel baseline", &mut self.opts.baseline_n, 1, maximum);
            integer(
                ui,
                "Awal paparan (0 = kosong)",
                &mut self.opts.exposure_start,
                0,
                maximum,
            );
            integer(
                ui,
                "Awal recovery (0 = kosong)",
                &mut self.opts.recovery_start,
                0,
                maximum,
            );
        });
        ui.add_space(5.);
        if let Some(result) = &self.analysis {
            if !result.metrics.is_empty() {
                ui.separator();
                ui.label(RichText::new("Signal Metrics").strong());
                views::metrics(ui, result);
            }
        }
    }

    fn overview(&mut self, ui: &mut egui::Ui) {
        let stages = [
            ("explorer", "Jelajahi data"),
            ("quality", "Periksa kualitas"),
            ("filter", "Filter sinyal"),
            ("features", "Ekstrak fitur"),
        ];
        theme::card().show(ui, |ui| {
            let height = 130.0;
            ui.set_min_size(Vec2::new(ui.available_width(), height));
            icons::overview_background(ui, &self.brand_artwork, height);
            ui.add_space(10.0);
            ui.heading("Dataset laboratorium");
            let hint = if self.connected && self.item().is_none() {
                "Impor CSV, XLSX, atau ZIP untuk mulai menganalisis."
            } else {
                "Pilih dataset untuk melihat rekaman dan kanal sensor."
            };
            views::status(ui, hint);
            ui.add_space(7.0);
            ui.horizontal_wrapped(|ui| {
                for (page, name) in stages {
                    if ui
                        .add_enabled(self.allowed(page), egui::Button::new(name))
                        .clicked()
                    {
                        self.use_page(page);
                    }
                }
            });
        });
        let mut selected = None;
        ui.add_space(12.);
        for (external, title) in [(true, "Dataset eksternal"), (false, "Dataset bawaan")] {
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).size(18.).strong());
                if external
                    && ui
                        .add_enabled(
                            self.can_import(),
                            egui::Button::new("Impor CSV / XLSX / ZIP…"),
                        )
                        .clicked()
                {
                    self.pick_requested = true;
                }
            });
            let entries = self
                .datasets
                .iter()
                .filter(|item| item.external == external)
                .collect::<Vec<_>>();
            if entries.is_empty() {
                views::status(
                    ui,
                    if external {
                        "File yang diimpor akan muncul di sini."
                    } else {
                        "Memuat daftar dataset…"
                    },
                );
                ui.add_space(9.);
                continue;
            }
            theme::card().show(ui, |ui| {
                ui.set_min_width(ui.available_width().max(0.));
                for (index, dataset) in entries.iter().enumerate() {
                    if index > 0 {
                        ui.separator();
                    }
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&dataset.name).strong().size(15.));
                            views::status(ui, &dataset.axis);
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    dataset.available && !self.importing,
                                    egui::Button::new("Buka"),
                                )
                                .on_hover_text(&dataset.description)
                                .clicked()
                            {
                                selected = Some(dataset.id.clone());
                            }
                            if dataset.id == self.opts.dataset {
                                ui.label(RichText::new("Aktif").size(12.).color(ACCENT));
                            }
                        });
                    });
                }
            });
            ui.add_space(9.);
        }
        if let Some(id) = selected {
            self.open_dataset(id);
        }
    }

    fn result_page(&mut self, ui: &mut egui::Ui) {
        let page = self.opts.page.clone();
        let label = views::page_label(&page);
        ui.horizontal_wrapped(|ui| {
            ui.heading(label);
            let ready = self.connected && !self.busy && !self.detail.channels.is_empty();
            if ui
                .add_enabled(ready, theme::primary("Jalankan analisis"))
                .clicked()
            {
                self.analyze();
            }
            if self.busy {
                ui.spinner();
            }
        });
        if let Some(item) = self.item() {
            views::status(ui, &item.description);
        }
        if self.error || self.busy {
            ui.label(RichText::new(&self.message).color(if self.error { ERROR } else { MUTED }));
        }
        if self.opts.page == "explorer" && self.detail.recordings.len() > 1 {
            ui.horizontal(|ui| {
                ui.label("Cari rekaman");
                ui.text_edit_singleline(&mut self.explorer_query);
                let mut chosen = self.opts.record;
                if !self.explorer_query.trim().is_empty() {
                    let query = self.explorer_query.to_lowercase();
                    egui::ComboBox::from_id_salt("search_recording")
                        .selected_text("Hasil pencarian")
                        .show_ui(ui, |ui| {
                            for (index, name) in self
                                .detail
                                .recordings
                                .iter()
                                .enumerate()
                                .filter(|(_, name)| name.to_lowercase().contains(&query))
                            {
                                ui.selectable_value(&mut chosen, index, name);
                            }
                        });
                }
                self.change_record(chosen);
            });
        }
        let Some(result) = &self.analysis else {
            ui.add_space(16.);
            theme::card().show(ui, |ui| {
                ui.set_min_width(ui.available_width().max(0.));
                if self.detail.samples > 0 {
                    views::status(
                        ui,
                        &format!(
                            "{} · {} sampel · {} ({})",
                            self.detail.record,
                            self.detail.samples,
                            self.detail.axis,
                            self.detail.unit
                        ),
                    );
                    if !self.detail.environment.is_empty() {
                        views::status(
                            ui,
                            &format!("Kanal lingkungan: {}", self.detail.environment.join(", ")),
                        );
                    }
                } else {
                    views::status(ui, "Pilih rekaman setelah dataset selesai dimuat.");
                }
            });
            return;
        };
        let subtitle = result
            .detail
            .split_once(" · run ")
            .map_or(result.detail.as_str(), |(text, _)| text);
        ui.label(RichText::new(subtitle).size(13.0).color(MUTED))
            .on_hover_text(&result.detail);
        if self.opts.page == "filter" {
            views::filter_metrics(ui, result);
        }
        ui.horizontal_wrapped(|ui| {
            if !result.plots.is_empty() {
                ui.selectable_value(&mut self.table_view, false, "Grafik");
            }
            ui.selectable_value(&mut self.table_view, true, "Tabel");
        });
        if self.table_view {
            let selected = result
                .tables
                .get(self.table_index)
                .map_or("Tabel", |table| table.name.as_str());
            egui::ComboBox::from_id_salt("results_table")
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    for (i, table) in result.tables.iter().enumerate() {
                        ui.selectable_value(&mut self.table_index, i, &table.name);
                    }
                });
            if let Some(table) = result.tables.get(self.table_index) {
                views::table(ui, table);
            }
        } else {
            if self.opts.page == "explorer" {
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.plot_view, 0, "Raw / Cleaned");
                    ui.selectable_value(&mut self.plot_view, 1, "Overlay");
                    ui.selectable_value(&mut self.plot_view, 2, "Stacked");
                });
            }
            for (index, chart) in result.plots.iter().enumerate() {
                if self.opts.page == "explorer"
                    && !match self.plot_view {
                        0 => index == 0,
                        1 => index == 1,
                        _ => index > 1,
                    }
                {
                    continue;
                }
                let single_chart = result.plots.len() == 1
                    || (self.opts.page == "explorer" && self.plot_view != 2);
                let height = if single_chart {
                    (ui.ctx().screen_rect().height() * 0.42).clamp(240.0, 430.0)
                } else if index == 0 {
                    245.
                } else {
                    195.
                };
                views::chart(ui, chart, height, self.active, &mut self.textures);
            }
        }
    }

    fn export_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("Export Results");
        if let Some((id, label)) = &self.export_result {
            ui.label(label);
            views::status(ui, "PNG 300 DPI · SVG · CSV lengkap · JSON ringkasan");
            if ui
                .add_enabled(
                    !self.busy && self.connected,
                    theme::primary("Simpan hasil terakhir"),
                )
                .clicked()
            {
                self.message = "Menulis berkas ekspor…".into();
                self.request(json!({"action":"export","result_id":id}));
            }
        } else {
            views::status(ui, "Jalankan salah satu analisis untuk menyiapkan ekspor.");
        }
        if self.busy || self.error {
            ui.label(&self.message);
        }
        if let Some(exported) = &self.exported {
            ui.separator();
            let path = exported["path"].as_str().unwrap_or_default();
            ui.label(path);
            if ui.button("Salin lokasi").clicked() {
                ui.ctx().copy_text(path.into());
            }
            if let Some(files) = exported["files"].as_array() {
                for file in files {
                    views::status(ui, file.as_str().unwrap_or_default());
                }
            }
        }
    }
}

impl eframe::App for Workstation {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let events: Vec<_> = self
            .worker
            .as_ref()
            .map_or_else(Vec::new, |worker| worker.events.try_iter().collect());
        for event in events {
            self.apply_event(event);
        }
        self.header(ctx);
        self.navigation(ctx);
        self.bottom(ctx);
        let inspect = self.inspector && !matches!(self.opts.page.as_str(), "overview" | "export");
        let wide = ctx.screen_rect().width() >= 1090.;
        if inspect && wide {
            egui::SidePanel::right("inspector")
                .exact_width(256.)
                .resizable(false)
                .frame(
                    egui::Frame::new()
                        .fill(SURFACE)
                        .inner_margin(egui::Margin::same(14)),
                )
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("settings")
                        .show(ui, |ui| self.setup_controls(ui));
                });
        }
        let workspace =
            egui::Frame::central_panel(&ctx.style()).inner_margin(egui::Margin::symmetric(18, 9));
        egui::CentralPanel::default()
            .frame(workspace)
            .show(ctx, |ui| {
                self.import_notice(ui);
                egui::ScrollArea::vertical()
                    .id_salt(("page", self.opts.page.clone()))
                    .show(ui, |ui| {
                        if inspect && !wide {
                            ui.collapsing("Parameter analisis", |ui| self.setup_controls(ui));
                        }
                        match self.opts.page.as_str() {
                            "overview" => self.overview(ui),
                            "export" => self.export_page(ui),
                            _ => self.result_page(ui),
                        }
                    });
            });
        let shortcut = egui::KeyboardShortcut::new(egui::Modifiers::CTRL, egui::Key::O);
        let keyboard_import = ctx.input_mut(|input| input.consume_shortcut(&shortcut));
        let requested = std::mem::take(&mut self.pick_requested);
        if (requested || keyboard_import) && self.can_import() {
            self.choose_files(frame);
        }
        if self.open_frames < 2 {
            self.open_frames += 1;
            ctx.request_repaint();
            if self.open_frames == 2 {
                self.worker = Some(Worker::spawn(ctx.clone()));
            }
        }
    }
}

pub fn run() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1450., 860.])
            .with_min_inner_size([890., 620.])
            .with_icon(icons::window_icon()),
        ..Default::default()
    };
    eframe::run_native(
        EDITION,
        options,
        Box::new(|context| Ok(Box::new(Workstation::new(&context.egui_ctx)))),
    )
}

fn labelled(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(12.).strong().color(MUTED));
}

fn choose(ui: &mut egui::Ui, id: &str, field: &mut String, items: &[(&str, &str)]) {
    let label = items
        .iter()
        .find(|(value, _)| *value == field)
        .map_or("Pilih", |(_, label)| *label);
    egui::ComboBox::from_id_salt(id)
        .width(185.)
        .selected_text(label)
        .show_ui(ui, |ui| {
            for (value, label) in items {
                ui.selectable_value(field, (*value).into(), *label);
            }
        });
}

fn choose_index(ui: &mut egui::Ui, id: &str, field: &mut usize, items: &[String]) {
    egui::ComboBox::from_id_salt(id)
        .width(185.)
        .selected_text(items.get(*field).map_or("Pilih kanal", String::as_str))
        .show_ui(ui, |ui| {
            for (i, label) in items.iter().enumerate() {
                ui.selectable_value(field, i, label);
            }
        });
}

fn integer(ui: &mut egui::Ui, label: &str, field: &mut usize, min: usize, max: usize) {
    ui.horizontal_wrapped(|ui| {
        labelled(ui, label);
        ui.add(egui::DragValue::new(field).range(min..=max));
    });
}

fn decimal(ui: &mut egui::Ui, label: &str, field: &mut f64, min: f64, max: f64, step: f64) {
    ui.horizontal_wrapped(|ui| {
        labelled(ui, label);
        ui.add(egui::DragValue::new(field).range(min..=max).speed(step));
    });
}

fn short(text: &str, max: usize) -> String {
    let mut chars = text.chars();
    let mut label: String = chars.by_ref().take(max).collect();
    if chars.next().is_some() {
        label.push('…');
    }
    label
}

fn preferred_table(analysis: &Analysis, page: &str) -> usize {
    let name = match page {
        "quality" => "Audit",
        "features" => "Fitur",
        "specific" => "Provenansi",
        "validation" => "Validasi numerik",
        "models" => "GroupKFold dan permutasi",
        "filter" => "Rekomendasi",
        _ => "Processed",
    };
    analysis
        .tables
        .iter()
        .position(|table| table.name == name)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::{Dataset, Workstation};
    use crate::views::{NAVIGATION, PAGES};
    use eframe::egui::{self, Pos2, Rect, Vec2};

    #[test]
    fn startup_without_available_datasets_can_import() {
        let ctx = egui::Context::default();
        let mut app = Workstation::new(&ctx);
        let event = serde_json::from_value(serde_json::json!({
            "event": "ready",
            "datasets": [{
                "id": "beef",
                "name": "Beef",
                "axis": "Detik",
                "description": "",
                "capabilities": ["explorer"],
                "outcome": [],
                "available": false
            }]
        }))
        .unwrap();

        app.apply_event(event);

        assert!(app.can_import());
        assert!(app.item().is_none());
        assert!(!app.error);
        assert_eq!(app.clock, 0, "No describe request for unavailable data");
    }

    #[test]
    fn navigation_keeps_each_existing_menu_once() {
        let mut grouped: Vec<_> = NAVIGATION
            .iter()
            .flat_map(|(_, pages)| pages.iter().copied())
            .collect();
        let mut existing: Vec<_> = PAGES.iter().map(|(id, _)| *id).collect();
        grouped.sort_unstable();
        existing.sort_unstable();
        assert_eq!(grouped, existing);
    }

    #[test]
    fn renders_all_workspaces_at_review_sizes() {
        let ctx = egui::Context::default();
        let mut app = Workstation::new(&ctx);
        app.connected = true;
        app.datasets.push(Dataset {
            id: "beef".into(),
            name: "Dataset uji".into(),
            axis: "Detik".into(),
            description: "Data sintetis".into(),
            capabilities: PAGES.iter().map(|(id, _)| id.to_string()).collect(),
            outcome: vec!["ridge".into()],
            available: true,
            external: false,
        });
        app.detail.recordings = vec!["Rekaman 1".into()];
        app.detail.channels = vec!["Sensor 1".into(), "Sensor 2".into()];
        app.detail.samples = 100;
        for size in [[890., 620.], [1366., 768.], [1920., 1080.]] {
            for (page, _) in PAGES {
                app.use_page(page);
                let output = ctx.run(
                    egui::RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::from(size))),
                        ..Default::default()
                    },
                    |ctx| {
                        app.header(ctx);
                        let before = ctx.available_rect();
                        app.navigation(ctx);
                        let after = ctx.available_rect();
                        assert_eq!(
                            before.min.x, after.min.x,
                            "{page} must not take left-side space"
                        );
                        assert!(
                            after.min.y > before.min.y,
                            "{page} navigation belongs at the top"
                        );
                        app.bottom(ctx);
                        egui::CentralPanel::default().show(ctx, |ui| match page {
                            "overview" => app.overview(ui),
                            "export" => app.export_page(ui),
                            _ => app.result_page(ui),
                        });
                    },
                );
                assert!(!output.shapes.is_empty(), "{page} must paint at {size:?}");
            }
        }
    }
}
